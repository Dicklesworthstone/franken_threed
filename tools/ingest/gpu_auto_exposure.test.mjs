import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {
  AUTO_EXPOSURE_VISUAL_PRESET_POLICY,
  AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL,
  AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
  AUTO_EXPOSURE_ADAPT_WGSL,
  BILATERAL_LOCAL_EXPOSURE_WGSL,
  packAutoExposureUniforms,
  computeCenterWeight,
  computeLocalExposureMultiplier,
  createGpuAutoExposure,
} from './gpu_auto_exposure.mjs';
import {buildAnimationOutputWgsl,PASS_CONTACT_WGSL} from './animation_output.mjs';
import {evaluateEonDiffuseBrdf} from './animation_render.mjs';
import {resolveVisualPreset, resolveAgxLook, applyAgxCdlLook} from './visual_preset.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('Punchy keeps shadow detail without lifting black or clipping bright red earlier', () => {
  const look = rgb => applyAgxCdlLook(rgb, 'punchy');
  let previous = -1;
  for (let i = 0; i <= 1024; i++) {
    const x = i / 1024;
    const [r, g, b] = look([x, x, x]);
    assert.ok(r > previous && Math.abs(r - g) + Math.abs(r - b) < 1e-12);
    assert.ok(r >= x ** 1.28 - 1e-12 && r <= x + 1e-12);
    if (x <= 0.03 || x >= 0.75) assert.ok(Math.abs(r - x ** 1.28) < 1e-12);
    previous = r;
  }
  assert.ok(Math.abs(look([0.17, 0.17, 0.17])[0] - 0.17) < 1e-12);
  const red = look([0.32, 0.02, 0.02]);
  assert.ok(red[0] > 0.32 && red[0] < 1 && red[1] === red[2] && red[1] < 0.02);
  const brightRed = look([0.8, 0, 0]);
  assert.ok(Math.abs(brightRed[0] - (0.8 ** 1.28) * (1.25 - 0.25 * 0.2126)) < 1e-12);
  assert.deepEqual(look([65504, 0, 0]), [1, 0, 0]);
  assert.deepEqual(look([65504, 65504, 65504]), [1, 1, 1]);
  for (const agxLook of ['none', 'medium-high', 'punchy']) {
    const shader = buildAnimationOutputWgsl({format: 'bgra8unorm', outputColorSpace: 'srgb', agxLook});
    assert.equal(shader.includes('f3d_punchy_shadow(agx_s,'), agxLook === 'punchy');
  }
});

test('studio and cinematic meter HDR while parity keeps the original output shader', () => {
  assert.equal(AUTO_EXPOSURE_VISUAL_PRESET_POLICY.optInOnly, false);
  assert.equal(AUTO_EXPOSURE_VISUAL_PRESET_POLICY.isParity, false);
  assert.equal(AUTO_EXPOSURE_VISUAL_PRESET_POLICY.allowParityBenchmarkClaim, false);
  assert.equal(resolveVisualPreset('parity').exposure.auto, false);
  assert.equal(resolveVisualPreset('studio').exposure.auto, true);
  assert.equal(resolveVisualPreset('cinematic').exposure.auto, true);

  const parityWgsl = buildAnimationOutputWgsl({format: 'bgra8unorm', outputColorSpace: 'srgb'});
  assert.equal(parityWgsl.includes('auto_exposure'), false);
  const autoWgsl = buildAnimationOutputWgsl({format: 'bgra8unorm', outputColorSpace: 'srgb', autoExposure: true});
  assert.ok(autoWgsl.includes('auto_exposure'));
  assert.ok(autoWgsl.includes('clamp(auto_exposure.x'));
  assert.equal(typeof createGpuAutoExposure, 'function');
});

function outputTestUrl(){
  const url=text=>'data:text/javascript;base64,'+Buffer.from(text).toString('base64');
  const source=file=>readFileSync(new URL(file,import.meta.url),'utf8');
  return url((source('./animation_output.mjs')+'\nexport {createStudioMask};')
    .replace('./gpu_device_loss.mjs',url(source('./gpu_device_loss.mjs')))
    .replace('./visual_preset.mjs',url(source('./visual_preset.mjs')))
    .replace('./gpu_auto_exposure.mjs',url(source('./gpu_auto_exposure.mjs')
      .replace('./gpu_visual_bindings.mjs',url(source('./gpu_visual_bindings.mjs'))))));
}

// Test-only cost trial. Keep the renderer's full clears and normal filter area
// until completed-frame measurements justify enabling a narrower rectangle.
function studioBlurRects(shadow,size){
  const {casters,poses}=shadow;
  if(!casters.length||poses.length!==12*casters.length)return null;
  const lo=[size,size],hi=[0,0];
  for(let i=0;i<casters.length;i++){
    const {x,y,z,dx,dy,dz,primaryRevision,index,indexRevision}=casters[i];
    if(primaryRevision===undefined||(index&&indexRevision===undefined)||
        !(dx>=0&&dy>=0&&dz>=0&&Math.max(Math.abs(x),Math.abs(y),Math.abs(z),dx,dy,dz)<2**80))return null;
    // project_key flips clip Y and the viewport flips it back. Bound both
    // dot products from the actual f32 rows, including cancellation error.
    for(let axis=0;axis<2;axis++){
      const k=12*i+4*axis,a=poses[k],b=poses[k+1],c=poses[k+2],d=poses[k+3];
      const radius=Math.abs(a)*dx+Math.abs(b)*dy+Math.abs(c)*dz;
      const magnitude=Math.abs(a*x)+Math.abs(b*y)+Math.abs(c*z)+Math.abs(d)+radius;
      if(!(Math.max(Math.abs(a),Math.abs(b),Math.abs(c))<2**80&&magnitude<2**20))return null;
      const center=a*x+b*y+c*z+d;
      const extent=radius+(1+magnitude)*2**-20;
      lo[axis]=Math.min(lo[axis],Math.floor((1+center-extent)*size*.5)-1);
      hi[axis]=Math.max(hi[axis],Math.ceil((1+center+extent)*size*.5)+1);
    }
  }
  // The horizontal pass changes only X. The vertical pass reads its whole
  // expansion. Both targets still clear in full, including on disjoint moves.
  const x=Math.max(0,lo[0]-18),w=Math.min(size,hi[0]+18)-x;
  const rectangles=[0,18].map(pad=>{
    const y=Math.max(0,lo[1]-pad);
    return [x,y,w,Math.min(size,hi[1]+pad)-y];
  });
  return rectangles.every(r=>r[2]>0&&r[3]>0)&&rectangles.some(r=>r[2]*r[3]<size*size)?rectangles:null;
}

test('Studio blur bounds enclose projected corners and both filter axes',()=>{
  const b={x:.05,y:-.08,z:.3,dx:.7,dy:.05,dz:.01,primaryRevision:1};
  const shape=(poses,box=b)=>({casters:[box],poses:new Float32Array(poses)});
  for(const tx of [-.9,0,.9])for(const ty of [-.82,.23,.82])for(const scale of [.001,.51,1]){
    const s=shape([.6*scale,.4,-.2,tx,.4*scale,-.6,.2,ty,0,0,1,.1]),p=s.poses;
    const rects=studioBlurRects(s,320);
    assert.ok(rects);
    for(const x of [b.x-b.dx,b.x+b.dx])for(const y of [b.y-b.dy,b.y+b.dy])for(const z of [b.z-b.dz,b.z+b.dz]){
      const project=k=>Math.floor(160*(1+p[k]*x+p[k+1]*y+p[k+2]*z+p[k+3]));
      const clamp=x=>Math.max(0,Math.min(319,x));
      for(const dx of [-18,18])for(const dy of [-18,18]){
        for(const [i,[l,t,w,h]] of rects.entries()){
          const u=clamp(project(0)+dx),v=clamp(project(4)+(i?dy:0));
          assert.ok(l<=u&&u<l+w&&t<=v&&v<t+h);
        }
      }
    }
  }
  for(const v of [NaN,Infinity,2**25])assert.equal(studioBlurRects(shape([1,0,0,v,0,1,0,0,0,0,1,0]),320),null);
  assert.equal(studioBlurRects({casters:[],poses:[]},320),null);
});

test('Studio key projection and both 37-tap filters agree across disjoint, grazing and cached poses',async()=>{
  const session=await launchChromeWebGpuSession();
  try{
    const r=await session.runGpuScript(`async ({device},url)=>{
      ${studioBlurRects}
      const {createStudioMask}=await import(url);
      const original=device.createTexture,targets=[];
      device.createTexture=function(d){
        const t=original.call(this,{...d,usage:d.usage|GPUTextureUsage.COPY_SRC});
        targets.push(t);return t;
      };
      const owners=[createStudioMask(device),createStudioMask(device)];
      const vertex=device.createBuffer({size:36,usage:40});
      device.queue.writeBuffer(vertex,0,new Float32Array([-1,-1,0,1,-1,0,0,1,0]));
      const caster={vertex,count:3,stride:12,offset:0,primaryRevision:1,x:0,y:0,z:0,dx:1,dy:1,dz:0};
      const bytes=1280*320,read=device.createBuffer({size:6*bytes,usage:9});
      const frames=[];
      try{
        for(const [x,y,w,h] of [[0,0,1.3,1.3],[-.7,.8,.18,.12],[.8,-.8,.14,.13],
            [.8,-.8,.14,.13],[.8,-.8,.14,.13],[28.5/160,59.5/160,.003,.003],[.9,.6,.8,.011]]){
          const poses=new Float32Array([w,h*.25,0,x,-w*.42,h,0,y,0,0,0,.4]);
          const shadow={poses,casters:[{...caster}]};
          const calls=[0,0];let bounded=0;
          for(const [i,owner] of owners.entries()){
            const enc=device.createCommandEncoder(),begin=enc.beginRenderPass.bind(enc);
            let rects;
            enc.beginRenderPass=d=>{
              const pass=begin(d);
              if(d.label==='Studio shadow blur'){
                if(i&&!calls[i])rects=studioBlurRects(shadow,320);
                const axis=calls[i]++,rect=rects?.[axis];
                if(rect){pass.setScissorRect(...rect);bounded++;}
              }
              return pass;
            };
            owner.encode(enc,shadow);
            for(let k=3*i;k<3*i+3;k++)enc.copyTextureToBuffer({texture:targets[k]},
              {buffer:read,bytesPerRow:1280,offset:k*bytes},[320,320]);
            device.queue.submit([enc.finish()]);
          }
          await read.mapAsync(GPUMapMode.READ);
          const data=new Uint8Array(read.getMappedRange());
          let diff=-1;
          for(let j=0;j<3*bytes;j++){
            if(j>=2*bytes && j%1280>=640)continue; // r16float row padding
            if(data[j]!==data[j+3*bytes]){diff=j;break;}
          }
          frames.push({calls,bounded,diff,lit:data.subarray(bytes,2*bytes).some(v=>v!==0)});
          read.unmap();
          if(frames.length===4)caster.primaryRevision++;
        }
        return frames;
      }finally{
        device.createTexture=original;read.destroy();vertex.destroy();
        for(const owner of owners)owner.dispose();
      }
    }`,outputTestUrl(),{fresh:true});
    assert.equal(r.ok,true,r.thrown);
    assert.deepEqual(r.gpuErrors,[]);
    assert.deepEqual(r.result.map(f=>f.bounded),[0,2,2,0,2,2,2]);
    for(const [i,f] of r.result.entries()){
      assert.deepEqual(f.calls,i===3?[0,0]:[2,2]);
      assert.equal(f.diff,-1,JSON.stringify({i,f}));
      assert.ok(f.lit,JSON.stringify({i,f}));
    }
  }finally{await session.close();}
});

test('forward daylight switches from analytic clouds to a shared integer lattice without changing the sky',async()=>{
  const moduleUrl=outputTestUrl();
  const session=await launchChromeWebGpuSession();
  try{
    const r=await session.runGpuScript(`async ({device},url)=>{
      const {createGpuAnimationOutput}=await import(url);
      const size=[256,128], make=(format,usage)=>device.createTexture({size,format,usage});
      const source=make('rgba8unorm',6),target=make('rgba16float',17),depth=make('depth24plus',20);
      device.queue.writeTexture({texture:source},new Uint8Array(256*128*4).fill(255),{bytesPerRow:1024},size);
      const enc=device.createCommandEncoder();
      enc.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:depth.createView(),depthLoadOp:'clear',
        depthClearValue:1,depthStoreOp:'store'}}).end();
      device.queue.submit([enc.finish()]);
      const read=device.createBuffer({size:256*128*8,usage:9});
      const build=()=>createGpuAnimationOutput(device,{format:'rgba16float',contactSamples:1,outputColorSpace:'linear'});
      let uploads=0,uses=0;
      const write=device.queue.writeTexture,bind=device.createBindGroup;
      device.queue.writeTexture=function(dst,...args){
        if(dst.texture.label==='Daylight noise')uploads++;
        return write.call(this,dst,...args);
      };
      device.createBindGroup=function(desc){
        if(desc.entries.some(e=>e.binding===11))uses++;
        return bind.call(this,desc);
      };
      try{
        const a=await build(),b=await build();
        const frame={source,target,contactDepth:depth,contactProjection:[.5,0,.25,0,0],
          contactSky:new Float32Array([1,0,0,.1,0,1,0,.3,0,.6,.8,.5,.39,.57,.78,1])};
        const render=async owner=>{
          owner.render(frame);
          const cmd=device.createCommandEncoder();
          cmd.copyTextureToBuffer({texture:target},{buffer:read,bytesPerRow:2048},size);
          device.queue.submit([cmd.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const values=new Float16Array(read.getMappedRange()).slice();
          read.unmap();await owner.whenIdle();return values;
        };
        const before=await render(a),bytes=a.allocatedBytes;
        await render(a);await render(b);a.dispose();
        const after=await render(b);b.dispose();
        let diff=0,min=Infinity,max=0;
        for(let i=0;i<before.length;i++){
          diff=Math.max(diff,Math.abs(before[i]-after[i]));
          if(i%4===0){min=Math.min(min,before[i]);max=Math.max(max,before[i]);}
        }
        return {diff,uploads,uses,bytes,contrast:max-min,disposed:b.allocatedBytes};
      }finally{
        device.queue.writeTexture=write;device.createBindGroup=bind;
        for(const x of [source,target,depth,read])x.destroy();
      }
    }`,moduleUrl,{fresh:true});
    assert.equal(r.ok,true,r.thrown);
    assert.deepEqual(r.gpuErrors,[]);
    assert.equal(r.result.uploads,1);
    assert.equal(r.result.uses,2);
    assert.ok(r.result.bytes>=192*192*4 && r.result.disposed===0);
    assert.ok(r.result.contrast>.1 && r.result.diff<.005,JSON.stringify(r.result));
  }finally{await session.close();}
});

test('contact sectors have uniform local azimuth and occlusion preserves the visible sun',async()=>{
  const session=await launchChromeWebGpuSession();
  try{
    const shader=buildAnimationOutputWgsl({contactSamples:1,format:'rgba8unorm'})+`
      @group(0) @binding(12) var<storage,read_write> result:array<vec4f>;
      @compute @workgroup_size(12)
      fn probe(@builtin(global_invocation_id) id:vec3u){
        let ray=array(vec2f(0),vec2f(2,0),vec2f(-1.7,0.9))[id.y];
        let a=f32(id.x)*0.523598776;
        let sector=normalize(f3d_contact_basis(ray)*vec2f(cos(a),sin(a)));
        // Project the image offset back onto the plane normal to the ray.
        let n=normalize(vec3f(ray,1));
        let local=normalize(vec3f(sector,0)-n*dot(n.xy,sector));
        let sun=array(0.0,0.25,1.0)[id.y];
        var beam=vec3f(0);
        let lit=sky_diffuse(vec3f(0.5),vec3f(0.75),vec3f(sun),&beam);
        let rgb=contact_visibility(lit,beam,vec3f(f32(id.x)/11.0));
        result[id.y*12+id.x]=vec4f(local,rgb.x);
        let level=f3d_bounce_level(vec3f(sun));
        let donor=vec3f(0.2,0.1,-0.1);
        result[36+id.y*12+id.x]=vec4f(f3d_contact_return(donor,level),
          f3d_contact_return(vec3f(0,0,65504),level).b);
      }`;
    const run=await session.runGpuScript(`async({device:d},code)=>{
      const pipe=await d.createComputePipelineAsync({layout:'auto',compute:{module:d.createShaderModule({code}),entryPoint:'probe'}});
      const size=72*16,b=d.createBuffer({size,usage:132}),r=d.createBuffer({size,usage:9});
      const enc=d.createCommandEncoder(),pass=enc.beginComputePass();
      pass.setPipeline(pipe);pass.setBindGroup(0,d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:12,resource:{buffer:b}}]}));
      pass.dispatchWorkgroups(1,3);pass.end();enc.copyBufferToBuffer(b,0,r,0,size);d.queue.submit([enc.finish()]);
      await r.mapAsync(1);const values=Array.from(new Float32Array(r.getMappedRange()));
      r.unmap();b.destroy();r.destroy();return values;
    }`,shader);
    assert.equal(run.ok,true,run.thrown);assert.deepEqual(run.gpuErrors,[]);
    const v=run.result;
    assert.ok(v[144]>v[192] && v[192]>v[240] && v[240]>0);
    for(let i=144;i<288;i+=4){
      assert.equal(v[i],2*v[i+1]);
      assert.equal(v[i+2],0);
      assert.ok(v[i+3]<=1 && v[i+3]>.9);
    }
    for(let i=0;i<36;i++){
      const at=i*4,next=at+(i%12===11?-44:4);
      const dot=v[at]*v[next]+v[at+1]*v[next+1]+v[at+2]*v[next+2];
      assert.ok(Math.abs(dot-Math.sqrt(.75))<1e-5);
      assert.ok(Math.abs(v[at+3]-(.375*(i%12)/11+[0,.125,.5][Math.floor(i/12)]))<1e-6);
    }
  }finally{await session.close();}
});

test('forward contact light rejects depth breaks and transparent donors and tracks reversed Z',async t=>{
  const session=await launchChromeWebGpuSession({requiredFeatures:['subgroups']});
  async function measure(quadContact){
    const codes=[1,4].map(contactSamples=>buildAnimationOutputWgsl({
      format:'rgba8unorm',outputColorSpace:'linear',contactSamples,studioShadows:true,quadContact,
    }));
    codes.push(PASS_CONTACT_WGSL+`
      @group(0) @binding(0) var source:texture_2d<f32>;
      @group(0) @binding(7) var contact_z:texture_depth_2d;
      @fragment fn composed(@builtin(position) p:vec4f)->@location(0) vec4f {
        let projection=mat4x4f(vec4f(1,0,0,0),vec4f(0,2,0,0),vec4f(0,0,-1,-1),vec4f(0,0,-0.1,0));
        return f3dPassLight(textureLoad(source,vec2i(p.xy),0),source,contact_z,
          p.xy/vec2f(textureDimensions(source)),projection,p.xy);
      }`);
    const gpu=await session.runGpuScript(`async ({device},codes)=>{
      const size=[256,128],pixels=new Uint8Array(256*128*4);
      for(let i=0;i<256*128;i++){
        const x=i%256;
        pixels.set(x>=224?[255,0,0,0]:x>=96&&x<128?[255,0,0,255]:[160,160,160,x===92?128:255],4*i);
      }
      const input=device.createTexture({size,format:'rgba8unorm',usage:6});
      const target=device.createTexture({size,format:'rgba8unorm',usage:17});
      const info=device.createBuffer({size:256,usage:72});
      const read=device.createBuffer({size:1024*128,usage:9});
      device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
      const values=[],edges=[],pairs=[],shadows=[],skies=[],roads=[],strips=[],donors=[],lamps=[],contacts=[],floors=[];
      const mask=device.createTexture({size:[1,1],format:'rgba8unorm',usage:6});
      const heights=device.createTexture({size:[32,32],format:'r16float',usage:6});
      const keyValues=[],authored=[],folds=[],pans=[],joins=[];
      const shifts=[-37,-40,-42,-43,-44,-46,-49],wallShifts=[0,-51,-53,-55,-56,-57,-58,-59,-60,-61,-62];
      const walls=[],blockedSky=[],partial=[],sunlit=[],grazing=[],faded=[],transfers=[],steps=[];
      const stone=pixels.slice();
      new Uint32Array(stone.buffer).fill(0xffa0a0a0);
      const rolls=[[0,1],[0,-1],[1,0],[-1,0],[-Math.SQRT1_2,Math.SQRT1_2]];
      for(const count of [1,4]){
        const depth=device.createTexture({size,sampleCount:count,format:'depth32float',usage:20});
        const module=device.createShaderModule({code:codes[count===1?0:1]});
        const pipeline=await device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vertex_main'},
          fragment:{module,entryPoint:'fragment_main',targets:[{format:'rgba8unorm'}]}});
        const composed=count===1 && await device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vertex_main'},
          fragment:{module:device.createShaderModule({code:codes[2]}),entryPoint:'composed',targets:[{format:'rgba8unorm'}]}});
        const composeGroup=composed && device.createBindGroup({layout:composed.getBindGroupLayout(0),entries:[
          {binding:0,resource:input.createView()},{binding:7,resource:depth.createView()}]});
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
          {binding:0,resource:input.createView()},{binding:1,resource:{buffer:info}},{binding:7,resource:depth.createView()},
          {binding:8,resource:mask.createView()},{binding:9,resource:device.createSampler()},
          {binding:10,resource:heights.createView()}]});
        for(const sign of [1,-1]){
          const fragment=device.createShaderModule({code:
            '@fragment fn scene(@builtin(position) p:vec4f'+(count===4?',@builtin(sample_index) s:u32':'')+')->@builtin(frag_depth) f32 {'+
            'let x=floor(p.x); var z=0.5; if(x<64.0){z+=0.005*x;} '+
            // Opposite halves of the depth samples, then a fully clear pixel.
            (count===4?'if(p.y<1 && (x==2 || (x==0 && s<2u) || (x==1 && s>=2u))){discard;} ':'if(p.y<1 && x==2){discard;} ')+
            // A distant plane rising by 3/8 of a depth step per pixel on
            // each axis. A one-sided slope repeatedly sees flat terraces.
            'if(x>=36 && x<68){z=1.0-(256.0-floor((x+floor(p.y))*0.375))/16777216.0;} '+
            'if((x>=96 && x<128) || x>=224){z-=0.015625;} if(x>=160 && x<192){z-=0.375;} '+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // Each row has one of the 16 coverage masks. Include a depth
            // crease behind it so a different quad contribution is visible.
            '@fragment fn masks(@builtin(position) p:vec4f'+(count===4?',@builtin(sample_index) s:u32':'')+')->@builtin(frag_depth) f32 {'+
            'if((u32(p.y)&(1u<<'+(count===4?'s':'0u')+'))==0u && u32(p.x)%4u<2u){discard;}'+
            'let z=select(.5,.484375,p.x>=96 && p.x<128);'+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // A thin foreground strip is too far away in view space to
            // occlude the receiver locally, yet cuts the red return.
            '@fragment fn strip(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
            'let z=select(select(.5,.484375,p.x>=96 && p.x<128),.2,p.x>=92 && p.x<96);'+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // Two planes meet at a 2:1 slope, at pixel centers and
            // displaced a quarter pixel horizontally.
            [0,1].map(k=>
              '@fragment fn diagonal'+k+'(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
              'let u=(128.-floor(p.x))/128.;let v=(floor(p.y)-64.+'+(k?'.125':'0.')+')/64.;'+
              'let z=clamp(.75-max(u,v),.05,.98);'+
              (sign===1?'return z;}':'return 1.0-z;}')).join('')+
            // At (176,64) the polished plane reflects to the left, towards
            // the red object at (112,64). Only clear depth below the pair.
            '@fragment fn pair(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
            'var z=1.0; if(p.y<80 && p.x>=96 && p.x<128){z=.98;} '+
            'if(p.y<80 && p.x>=160 && p.x<192){z=.98-.02*(p.x-176.5)/128.0;} '+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // A receding face at a crease can see a red strip three pixels
            // beyond it. The strip stays behind the tangent of the flat face.
            [0,1,2,3,4,5].map(k=>
              '@fragment fn fold'+k+'(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
              'let r=floor(p.'+(k%2?'y':'x')+')-'+((k%2?64:128)+(k<2?1:0))+'.0;'+
              'let z='+(k>=4?'.5+.001*r': 'select(.5+.004*max(0.,r+1.),.501,r>=3 && r<12)')+';'+
              (sign===1?'return z;}':'return 1.0-z;}')).join('')+
            '@fragment fn sky()->@builtin(frag_depth) f32 {return '+(sign===1?'1.0':'0.0')+';} '+
            // Sample zero sees the far wall. The resolve also contains a
            // foreground rail at the other samples.
            (count===4?'@fragment fn partial(@builtin(position) p:vec4f,@builtin(sample_index) s:u32)->@builtin(frag_depth) f32 {'+
              'let z=select(1.0-(floor(p.y)+0.5-64.0)/1024.0,select(.9921875,.75,s!=0u),p.y<64);'+
              (sign===1?'return z;}':'return 1.0-z;}'):'')+
            // A level road 0.8 units below the eye facing an open blue sky.
            '@fragment fn road(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
            'let z=1.0-max(0.0,floor(p.y)+0.5-64.0)/1024.0;'+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // Reflected wall beyond the road and a much closer red ledge.
            '@fragment fn ledge(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
            'let z=select(1.0-(floor(p.y)+0.5-64.0)/1024.0,select(.9921875,.75,p.y<57),p.y<64);'+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // Translate the lens and horizon by whole pixels. The same wet
            // patch sees the same ray while its sky projection leaves the frame.
            // The wall switch follows the daylight payload. lens.w is cloud opacity.
            '@group(0) @binding(0) var<uniform> camera:array<vec4f,11>;'+
            '@fragment fn pan(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
            'let origin=vec2f(256,128)*(0.5+camera[2].yz);'+
            'let y=dot((floor(p.xy)+0.5-origin)*vec2f(-1,1),camera[4].xy);'+
            'let z=select(1.0-max(0.0,y)/1024.0,.9921875,y<0 && camera[10].x>0.0);'+
            (sign===1?'return z;}':'return 1.0-z;}')+
            // Depth evaluated 3/8 of a pixel above the pixel-centre ray.
            '@fragment fn offset_road(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {'+
            'let z=1.0-max(0.0,floor(p.y)+0.125-64.0)/1024.0;'+
            (sign===1?'return z;}':'return 1.0-z;}')});
          const depthPass=entryPoint=>device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vertex_main'},
            fragment:{module:fragment,entryPoint,targets:[]},multisample:{count},
            depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'always'}});
          const fill=await depthPass('scene'),pair=await depthPass('pair'),road=await depthPass('road');
          const offsetRoad=await depthPass('offset_road'),sky=await depthPass('sky');
          const ledge=await depthPass('ledge'),pan=await depthPass('pan');
          const panGroup=device.createBindGroup({layout:pan.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:info}}]});
          // No pool, covering water, water behind the wall, water off to one side.
          const cases=[[0,0,0],[0,0,0,null,null,'fade'],[1,.6,0],[1,.4,0],[1,.6,2]];
          const masks=await depthPass('masks');
          let ordinary;
          for(let i=0;i<=8;i++){
            cases.push([0,i/8,0,null,masks,'horizon'],[9,i/8,1,null,masks,'horizon']);
          }
          const strip=await depthPass('strip');
          cases.push([0,0,0,null,fill,'transfer'],[0,0,0,null,strip,'transfer'],[0,0,0,null,strip,'translucent']);
          for(const k of [0,1])cases.push([0,0,0,null,await depthPass('diagonal'+k),'diagonal']);
          if(composed && sign===1)cases.push([6,0,0]);
          for(let k=0;k<6;k++){
            const fold=await depthPass('fold'+k);
            cases.push([0,0,k,null,fold,'crease']);
            if(composed && sign===1)cases.push([6,0,k,null,fold,'crease']);
          }
          // At x=144 the linear inverse depth is 0.5. Check alignment,
          // foreground occlusion and an extinguished core independently.
          cases.push([4,.5,32],[4,.25,32],[4,.5,1]);
          // Mirror a nearby red donor on a depthless receiver. Move only
          // the quad bounds, then put the floor below the reflected ray.
          cases.push([5,.6,0,null,pair],[5,.6,2,null,pair],[5,2,0,null,pair]);
          if(count===4)cases.push([-1,0,0]);
          // Same ray through a shifted lens, then rotate the camera by 90°.
          cases.push([2,0,0],[2,1,0],[2,0,1]);
          // Matching receiver, displaced plane, and outside the footprint.
          cases.push([3,0,0],[3,.6,0],[3,0,40],[3,0,0,null,offsetRoad]);
          // Same paving, subpixel depth offset and a quarter-turn of the road.
          cases.push([3,0,0,null,road,[0,1]],[3,0,0,null,offsetRoad,[0,1]],[3,0,0,null,road,[1,0]]);
          cases.push([3,0,0,null,ledge],[3,0,1,null,ledge]);
          if(count===4){
            const split=await depthPass('partial');
            cases.push([3,0,0,null,split,'split'],[3,0,1,null,split,'split']);
          }
          for(const roll of rolls)for(const dy of shifts)cases.push([3,0,0,null,pan,null,dy,roll]);
          for(const dy of wallShifts)cases.push([3,0,0,null,pan,'wall',dy]);
          // The HDR source already includes the authored sky. Toggle the
          // source hue without changing the sun or the receiver.
          cases.push([8,0,0,null,sky],[8,0,1,null,sky],[8,1,0,null,sky],[8,1,1,null,sky]);
          // The projection has left the image. An unrelated border color
          // cannot stand in for the missing authored environment.
          for(const hue of [0,1])cases.push([8,1,hue,null,sky,null,-48]);
          // A diffuse face sees a dimmer synthetic key under a cloud.
          // Hiding only the authored sun disc leaves that key unchanged.
          cases.push([9,0,1],[9,0,0],[9,.95,1]);
          // Polished, rough, then the red donor outside its declared bounds.
          cases.push([-2,1,-1.25],[-2,0,-1.25],[-2,1,4]);
          // A solid occluder split across blur bands must cast the same
          // shadow as the same coverage concentrated in a single band.
          for(const bands of [[0,0,0,0],[255,0,0,0],[0,127,128,0],[0,0,0,255]])cases.push([-2,0,-1.25,bands]);
          // Empty, coplanar (1/8), above (1/2), outside the projected square.
          cases.push([7,0,0],[7,0x3000,0],[7,0x3800,0],[7,0x3800,10]);
          for(const [active,depthScale,offset,bands,depthPipeline,axis,dy=0,[a,b]=[0,1]] of cases){
            // Roll the camera around the viewing axis and keep the same
            // local camera ray (16.5,-20.5,-128) at a texel center.
            const x=a===0?144:(a>0?255:0)-Math.round(a*(84+dy));
            const y=b===0?84:(b<0?127:0)+Math.round(b*(84+dy));
            const lensX=(x+0.5-16.5*b+20.5*a)/256-0.5, lensY=(y+0.5-16.5*a-20.5*b)/128-0.5;
            const crease=(offset%2?64:128)+(offset<2?1:0);
            if(axis==='diagonal')device.queue.writeTexture({texture:input},stone,{bytesPerRow:1024},size);
            if(axis==='translucent'){
              const colors=pixels.slice();
              for(let y=0;y<128;y++)for(let x=92;x<96;x++)colors[4*(256*y+x)+3]=128;
              device.queue.writeTexture({texture:input},colors,{bytesPerRow:1024},size);
            }
            if(axis==='crease'){
              const colors=pixels.slice();
              for(let i=0;i<256*128;i++){
                const r=(offset%2?i>>8:i%256)-crease;
                colors.set(r>=3&&r<12?[255,0,0,255]:[160,160,160,255],4*i);
              }
              device.queue.writeTexture({texture:input},colors,{bytesPerRow:1024},size);
            }
            if(active===8 || axis==='split'){
              const colors=pixels.slice();
              for(let i=0;i<256*(64+dy);i++)colors.set(offset?[20,20,235,255]:[235,20,20,255],4*i);
              device.queue.writeTexture({texture:input},colors,{bytesPerRow:1024},size);
            }
            if(depthPipeline===pan){
              const colors=axis==='wall'?stone.slice():stone;
              if(axis==='wall')for(let i=0;i<256*(64+dy);i++)colors.set([0,0,255,255],i*4);
              device.queue.writeTexture({texture:input},colors,{bytesPerRow:1024},size);
            }
            if(depthPipeline===ledge){
              const colors=pixels.slice();
              for(let i=0;i<256*64;i++)colors.set(i<256*57 && offset?[255,0,0,255]:[0,0,255,255],i*4);
              device.queue.writeTexture({texture:input},colors,{bytesPerRow:1024},size);
              // Keep the same world-space paving in both cases.
            }
            if(bands)device.queue.writeTexture({texture:mask},new Uint8Array(bands),{},[1,1]);
            if(active===7)device.queue.writeTexture({texture:heights},
              new Uint16Array(32*32).fill(depthScale),{bytesPerRow:64},[32,32]);
            device.queue.writeBuffer(info,0,new Float32Array(axis==='horizon'?
              [1,0,0,0,sign,0,0,active?3:0,.5,0,0,active?0:depthScale,1,0,0,1,0,1,0,.5,1,.000001,0,1,1,.000001,0,1,1,.5,.25,1,depthScale,0]:
              active===9?
              [1,0,0,0,sign,0,0,3,.5,0,0,0,1,0,0,1,0,1,0,.5,0,.6,.8,offset,0,.6,.8,offset,1,.5,depthScale,0,0,0]:
              active===8?
              [1,0,0,0,sign,0,0,3,.5,0,dy/128,.1,0,-.8,-5,.1,0,1,0,2,1,0,0,1,0,.6,-.8,depthScale,depthScale,depthScale,0,0,0,1]:
              active===7?
              [1,0,0,0,sign,0,0,-1,.5,0,0,.125,offset,-1,-.2,.1,0,1,0,2,1,0,0,1,0,0,0,1]:
              active===5?
              [1,0,0,0,sign,0,0,5,.5,0,0,0,0,1,0,depthScale,.1,0,0,offset,0,0,.1,0,.1,0,0,0]:
              active===4?
              [offset,0,0,0,sign,0,0,4,.5,0,0,0,144.5/256,64.5/128,depthScale,1,1,0,0,0]:
              active===3?
              [1,0,0,0,sign,0,0,2,.5,lensX,lensY,0,b,-a,0,.1,a,b,0,0,0,1,0,.5,.14,.5,.9,1,depthPipeline===ledge||axis==='split'?0:offset,0,-.8+depthScale,.3,0,0,10,10,
                ...(Array.isArray(axis)?[...axis,5,40]:[0,0,0,0]),axis==='wall'?1:0]:
              active===2?
              [1,0,0,0,sign,0,0,2,.5,depthScale/256,0,0,1-offset,0,offset,.1,0,1,0,.3,0,.6,.8,.5,160/255,160/255,160/255,1,0,0,0,0]:
              active===-2?
              [1,0,0,0,sign,0,0,-2,.5,48.5/256,0,bands ? .1 : 0,-1.25,-1,-5,.1,0,1,0,2,1,0,0,1,
               160/255,160/255,160/255,1,0,0,0,0,1.25,0,1,1,depthScale,depthScale,depthScale,2,offset,0,1,1,0,0,0,2]:
              active<0?
              [1,0,0,0,sign,0,0,-1,.5,0,0,0,0,-1,-8,.1,0,1,0,2,1,0,0,1,160/255,160/255,160/255,1]:
              [1,0,0,0,sign,0,0,active,0.5,0.125,-0.25,axis==='fade' ? .5 : 0,
              1,0,0,0,0,1,0,0,offset,0,-1,-depthScale]));
            const enc=device.createCommandEncoder();
            const pre=enc.beginRenderPass({colorAttachments:[],depthStencilAttachment:{
              view:depth.createView(),depthLoadOp:'clear',depthClearValue:sign===1?1:0,depthStoreOp:'store'}});
            pre.setPipeline(depthPipeline??(active===-2?pair:active===3?road:fill));
            if(depthPipeline===pan)pre.setBindGroup(0,panGroup);
            pre.draw(3);pre.end();
            const pass=enc.beginRenderPass({colorAttachments:[{view:target.createView(),loadOp:'clear',storeOp:'store'}]});
            pass.setPipeline(active===6?composed:pipeline);pass.setBindGroup(0,active===6?composeGroup:group);pass.draw(3);pass.end();
            enc.copyTextureToBuffer({texture:target},{buffer:read,bytesPerRow:1024},size);
            device.queue.submit([enc.finish()]);await read.mapAsync(1);
            const data=new Uint8Array(read.getMappedRange());
            if((active===0 || active===6) && !axis){
              // Two flat receivers either side of the red strip. A fixed
              // angle per lane makes every other scanline too dark.
              for(const x of [94,95,128,129]){
                let even=0,odd=0;
                for(let y=16;y<112;y+=2){
                  even+=data[4*(256*y+x)+1];
                  odd+=data[4*(256*(y+1)+x)+1];
                }
                const mean=(even+odd)/96;
                let variance=0;
                for(let y=16;y<112;y++)variance+=(data[4*(256*y+x)+1]-mean)**2;
                steps.push({count,sign,active,x,mean,band:(even-odd)/48,variance:variance/96});
              }
            }
            if(axis==='horizon'){
              if(!active)ordinary=data.slice();
              else{
                const i=data.findIndex((value,i)=>value!==ordinary[i]);
                if(i!==-1)throw Error('Neutral sky mismatch '+JSON.stringify({count,sign,depthScale,
                  x:(i>>2)%256,y:i>>10,mask:(i>>10)&15,channel:i%4,expected:ordinary[i],actual:data[i]}));
              }
            }else if(axis==='diagonal'){
              // Compare the same untextured surface on successive pixels
              // along the join. A fabricated third normal draws a dark line.
              let first=0,second=0;
              for(let y=50;y<78;y++){
                const i=4*(256*y+128-2*(y-64));
                first+=data[i];second+=data[i+4];
              }
              joins.push([first/28,second/28]);
              device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(axis==='transfer'||axis==='translucent'){
              const rgb=[0,0,0];
              for(let y=16;y<112;y++)for(let c=0;c<3;c++)rgb[c]+=data[4*(256*y+90)+c]/96;
              transfers.push(rgb);
              if(axis==='translucent')device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(axis==='crease'){
              const row=[];
              for(const pos of [crease-1,crease])for(const c of [0,1]){
                let sum=0;
                for(let j=16;j<112;j++)sum+=data[4*(offset%2?pos*256+j+64:j*256+pos)+c];
                row.push(sum/96);
              }
              folds.push({count,sign,active,offset,row});
              device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(active===8){
              const rgb=y=>Array.from(data.slice(4*(y*256+144),4*(y*256+144)+3));
              if(dy)blockedSky.push(rgb(84+dy));
              else authored.push([rgb(43),rgb(84)]);
              device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(active===9)sunlit.push(data[4*(256*90+144)+1]);
            else if(active===7)keyValues.push(data[4*(256*64+144)+1]);
            else if(active===6){
              for(const x of [20,92,94,158,222]){
                let sum=0;
                for(let y=16;y<112;y++)sum+=data[4*(256*y+x)+1];
                contacts.push(sum/96);
              }
            }else if(active===5)floors.push(data[4*(256*80+112)]);
            else if(active===4)lamps.push(data[4*(256*64+140)]);
            else if(axis==='fade'){
              let green=0;
              for(let y=16;y<112;y++)green+=data[4*(256*y+94)+1];
              faded.push(green/96);
            }else if(axis==='split'){
              partial.push(Array.from(data.slice(4*(256*84+144),4*(256*84+144)+3)));
              device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(depthPipeline===pan){
              (axis==='wall'?walls:pans).push([0,1,2].map(c=>data[4*(256*y+x)+c]));
              device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(depthPipeline===ledge){
              donors.push(Array.from(data.slice(4*(256*84+144),4*(256*84+144)+3)));
              device.queue.writeTexture({texture:input},pixels,{bytesPerRow:1024},size);
            }else if(axis){
              const course=y=>Array.from(data.slice(4*(256*y+130),4*(256*y+210)));
              strips.push(course(117));
              grazing.push(course(76));
            }else if(active===3)roads.push([0,1,2].map(c=>data[4*(256*84+144)+c]));
            else if(active===2)skies.push([data[0],data[4],data[8],data[4*(256*64+52)],data[4*(256*64+92)]]);
            else if(bands)shadows.push(data[4*(256*90+144)+1]);
            else if(active===-2){
              const rgb=(x,y)=>Array.from(data.slice((256*y+x)*4,(256*y+x)*4+3));
              pairs.push([rgb(176,64),rgb(112,90)[1],rgb(144,90)[1],rgb(176,90)[1]]);
            }else if(active<0)edges.push([data[0],data[4],data[8]]);
            else values.push([20,92,94,158,222,224,52].map(x=>[0,1,2,3].map(c=>{
              let sum=0;for(let y=16;y<112;y++)sum+=data[4*(256*y+x)+c];
              return sum/96;
            })));
            read.unmap();
          }
        }
        depth.destroy();
      }
      for(const resource of [input,target,info,read,mask,heights])resource.destroy();
      return {values,edges,pairs,shadows,skies,roads,strips,grazing,faded,donors,lamps,contacts,floors,keyValues,authored,folds,pans,pathLength:shifts.length*rolls.length,walls,wallShifts,partial,blockedSky,sunlit,transfers,steps,joins};
    }`,codes);
    assert.equal(gpu.ok,true,JSON.stringify(gpu));
    const {values,edges,pairs,shadows,skies,roads,strips}=gpu.result;
    assert.equal(gpu.result.joins.length,8);
    for(const [a,b] of gpu.result.joins){
      assert.ok(a>124 && a<140 && Math.abs(a-b)<5,JSON.stringify({a,b}));
    }
    assert.equal(gpu.result.steps.length,20);
    // Independent polar integration of the step at dz=4 with 1024
    // angles and 256 radial strata. The red donor returns no green.
    const forward={94:92.85,95:83.41,128:59.91,129:68.53};
    const composed={94:115.25,95:106.94,128:96.38,129:104.74};
    for(const step of gpu.result.steps){
      const reference=step.active===6?composed:forward;
      assert.ok(Math.abs(step.band)<2,JSON.stringify(step));
      assert.ok(Math.abs(step.mean-reference[step.x])<3,JSON.stringify(step));
    }
    assert.equal(gpu.result.transfers.length,12);
    for(let i=0;i<12;i+=3){
      const [open,blocked,translucent]=gpu.result.transfers.slice(i,i+3);
      assert.ok(open[0]>blocked[0]+.1,JSON.stringify({open,blocked}));
      assert.deepEqual(open.slice(1),blocked.slice(1),'intervening strip preserves geometric occlusion');
      assert.deepEqual(translucent,open,'translucent middle samples do not block color transfer');
    }
    assert.equal(gpu.result.folds.length,30);
    for(const {offset,row} of gpu.result.folds){
      const [red,green,otherRed,otherGreen]=row;
      assert.deepEqual([red,green],[160,160]);
      if(offset<4)assert.ok(otherRed>otherGreen+5 && otherGreen<150,JSON.stringify(row));
      else assert.deepEqual([otherRed,otherGreen],[160,160]);
    }
    assert.equal(gpu.result.sunlit.length,12);
    for(let i=0;i<12;i+=3){
      const [clear,hidden,covered]=gpu.result.sunlit.slice(i,i+3);
      assert.equal(clear,hidden);
      assert.ok(covered<clear-30,JSON.stringify(gpu.result.sunlit));
    }
    assert.equal(gpu.result.authored.length,16);
    for(let i=0;i<16;i+=2){
      const [[redSky,red],[blueSky,blue]]=gpu.result.authored.slice(i,i+2);
      assert.deepEqual(redSky,[235,20,20]);
      assert.deepEqual(blueSky,[20,20,235]);
      assert.ok(red[0]>blue[0]+8 && blue[2]>red[2]+8,JSON.stringify({red,blue}));
    }
    assert.equal(gpu.result.keyValues.length,16);
    for(let i=0;i<16;i+=4){
      const [empty,level,above,outside]=gpu.result.keyValues.slice(i,i+4);
      assert.deepEqual([level,outside],[empty,empty]);
      assert.ok(above<empty-25,JSON.stringify(gpu.result.keyValues));
    }
    const [tilt,alpha,contact,far,hole]=gpu.result.contacts;
    assert.deepEqual([tilt,alpha,far,hole],[160,160,160,160]);
    assert.ok(contact<154,JSON.stringify(gpu.result.contacts));
    assert.deepEqual(gpu.result.lamps,Array(4).fill([255,160,160]).flat());
    for(let i=0;i<12;i+=3){
      assert.ok(gpu.result.floors[i]<255,JSON.stringify(gpu.result.floors));
      assert.deepEqual(gpu.result.floors.slice(i+1,i+3),[255,255]);
    }
    assert.equal(gpu.result.donors.length,8);
    for(let i=0;i<8;i+=2){
      const [r,,b]=gpu.result.donors[i];
      assert.ok(b>r,JSON.stringify(gpu.result.donors));
      assert.deepEqual(gpu.result.donors[i+1],gpu.result.donors[i],'reject foreground at a wet reflection edge');
    }
    const {grazing}=gpu.result;
    assert.equal(grazing.length,12);
    assert.equal(strips.length,12);
    for(let i=0;i<strips.length;i+=3){
      assert.deepEqual(strips[i],strips[i+1],'sample placement must not move the paving');
      assert.notDeepEqual(strips[i],strips[i+2],'rotating the slab must rotate its courses');
      // The atmospheric veil uses sampled depth, even when the paving
      // intersection is fixed. Compare like placements across Z modes and MSAA.
      assert.deepEqual(grazing.slice(i,i+3),grazing.slice(0,3),'stable distant courses across depth modes');
      assert.ok(new Set(grazing[i].filter((_,j)=>j%4===1)).size>4,'retain low-frequency weathering');
    }
    const {pans,pathLength,walls,wallShifts,partial,blockedSky}=gpu.result;
    assert.equal(partial.length,4);
    assert.equal(blockedSky.length,8);
    for(let i=0;i<8;i+=2)assert.deepEqual(blockedSky[i],blockedSky[i+1],'no offscreen authored sky proxy');
    for(let i=0;i<4;i+=2)assert.deepEqual(partial[i],partial[i+1],'reject mixed foreground color in a 4x resolve');
    assert.equal(walls.length,4*wallShifts.length);
    assert.equal(pans.length,4*pathLength);
    assert.equal(roads.length,16);
    for(let i=0;i<16;i+=4){
      const [r,g,b]=roads[i];
      assert.ok(r<g && g<b,JSON.stringify(roads));
      const path=pans.slice(i/4*pathLength,(i/4+1)*pathLength);
      for(const pixel of path)assert.deepEqual(pixel,roads[i],JSON.stringify({count:i<8?1:4,path}));
      const wall=walls.slice(i/4*wallShifts.length,(i/4+1)*wallShifts.length);
      assert.ok(wall[0][2]>wall[0][0],JSON.stringify(wall));
      assert.deepEqual(wall[1],wall[0],'supported wall remains stable until the filter reaches the border');
      assert.deepEqual(wall.at(-1),roads[i]);
      for(const pixel of wall)for(let c=0;c<3;c++){
        // A fade to bare stone overshoots both the wall and sky.
        assert.ok(pixel[c]>=Math.min(wall[0][c],roads[i][c]) && pixel[c]<=Math.max(wall[0][c],roads[i][c]),
          JSON.stringify(wall));
      }
      assert.deepEqual(roads[i+1],[160,160,160]);
      assert.deepEqual(roads[i+2],roads[i+1]);
      assert.deepEqual(roads[i+3],roads[i],'the same wet patch under a subpixel depth shift');
    }
    assert.equal(skies.length,12);
    for(let i=0;i<12;i+=3){
      const [a,b,sky,distant,transparent]=skies[i];
      assert.notEqual(sky,160);
      // The silver air is cooler and slightly darker than this grey plane.
      assert.ok(Math.abs(distant-157)<=1,JSON.stringify(skies));
      assert.equal(transparent,160);
      assert.notEqual(sky,skies[i+2][2],'world-locked clouds respond to yaw');
      if(i<6)assert.deepEqual([a,b],[160,160]);
      else{
        assert.ok(Math.abs(b-(160+sky)/2)<=1,'only the clear half of the resolve sees sky');
        assert.equal(skies[i+1][1],a,'same ray, opposite covered samples and shifted lens');
      }
    }
    for(const i of [0,6])assert.deepEqual(skies.slice(i,i+3),skies.slice(i+3,i+6));
    assert.equal(shadows.length,16);
    for(let i=0;i<shadows.length;i+=4){
      const [clear,near,split,far]=shadows.slice(i,i+4);
      assert.ok(clear>near+30,JSON.stringify(shadows));
      assert.equal(near,split);
      assert.equal(near,far);
    }
    assert.equal(pairs.length,12);
    for(let i=0;i<pairs.length;i+=3){
      const [[red,green,blue],left,gap,right]=pairs[i];
      assert.ok(red>230 && green<15 && blue<15,JSON.stringify(pairs[i]));
      assert.ok(gap>left+30 && gap>right+30,JSON.stringify(pairs[i]));
      assert.deepEqual(pairs[i+1][0],[160,160,160]);
      assert.deepEqual(pairs[i+2][0],pairs[i+1][0]);
    }
    assert.equal(edges.length,2);
    for(const [a,b,clear] of edges){
      assert.ok(clear>0 && clear<120);
      assert.equal(a,b,'half coverage must not depend on sample zero');
      assert.ok(Math.abs(a-(160+clear)/2)<=1);
    }
    for(const [i,[tilt,alpha,crease,far,clear,hidden,distant]] of values.entries()){
      assert.deepEqual(tilt,[160,160,160,255]);
      assert.deepEqual(distant,tilt);
      assert.deepEqual(alpha,[160,160,160,128]);
      if(i%4===1)assert.deepEqual(crease,tilt,'the straight-view contact is behind the water');
      else assert.ok(crease[0]<155 && crease[0]>crease[1]+5 && crease[1]===crease[2],JSON.stringify(crease));
      assert.deepEqual(far,tilt);
      assert.deepEqual(clear,tilt);
      assert.equal(hidden[3],0);
    }
    assert.equal(values.length,16);
    assert.equal(gpu.result.faded.length,4);
    for(const [i,green] of gpu.result.faded.entries()){
      const crease=values[i*4][2][1];
      assert.ok(Math.abs(green-(160+crease)/2)<=1,'half-weight contact in both depth directions and sample counts');
    }
    for(const i of [0,8])assert.deepEqual(values.slice(i,i+4),values.slice(i+4,i+8));
    // The flat steps have constant irradiance down each column. Compare
    // both filters on this GPU, excluding the separate composition shader.
    return gpu.result.steps.filter(s=>s.active===0).reduce((v,s)=>v+s.variance,0);
  }
  try{
    const portable=await measure(false);
    if(session.features.includes('subgroups')){
      const quad=await measure(true);
      assert.ok(quad<portable,JSON.stringify({quad,portable}));
    }else t.diagnostic('Subgroups unavailable, exercised portable contact only');
  }finally{await session.close();}
});

test('AgX separates extended highlights and metered ACES preserves reflective detail',async()=>{
  const session=await launchChromeWebGpuSession();
  try{
    const codes=[
      {sourceOutput:true}, {sourceOutput:true,extendedHdr:true},
      {}, {autoExposure:true}, {sourceOutput:true,autoExposure:true},
    ].map(options=>({
      code:buildAnimationOutputWgsl({format:'rgba16float',outputColorSpace:'linear',...options}),
      metered:options.autoExposure===true,
      sourceOutput:options.sourceOutput===true,
    }));
    const gpu=await session.runGpuScript(`async ({device},codes)=>{
      const ramp=[0,.05,.18,1,4,16,64,65504].map(x=>[x,x,x,.5]);
      for(let i=0;i<3;i++)for(const x of [.05,2,4,8,16,32,64,128]){
        const pixel=[0,0,0,.25];pixel[i]=x;ramp.push(pixel);
      }
      const size=[ramp.length,1];
      const input=device.createTexture({format:'rgba16float',size,usage:6});
      const target=device.createTexture({format:'rgba16float',size,usage:17});
      const params=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
      const exposure=device.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const read=device.createBuffer({size:256,usage:9});
      device.queue.writeTexture({texture:input},new Float16Array(ramp.flat()),{},size);
      const values=[],aces=[],automatic=[];
      for(const {code,metered,sourceOutput} of codes){
        const module=device.createShaderModule({code});
        const pipeline=await device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vertex_main'},
          fragment:{module,entryPoint:'fragment_main',targets:[{format:'rgba16float'}]}});
        const entries=[{binding:0,resource:input.createView()},{binding:1,resource:{buffer:params}}];
        if(metered)entries.push({binding:2,resource:{buffer:exposure}});
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries});
        async function render(mode,manual,gain){
          const words=new Float32Array([manual,0,0,0]);
          new Uint32Array(words.buffer)[1]=mode;
          device.queue.writeBuffer(params,0,words);
          device.queue.writeBuffer(exposure,0,new Float32Array([gain,0,0,0]));
          const enc=device.createCommandEncoder();
          const pass=enc.beginRenderPass({colorAttachments:[{view:target.createView(),loadOp:'clear',storeOp:'store'}]});
          pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.draw(3);pass.end();
          enc.copyTextureToBuffer({texture:target},{buffer:read,bytesPerRow:256},size);
          device.queue.submit([enc.finish()]);await read.mapAsync(1);
          const pixels=Array.from(new Float16Array(read.getMappedRange(),0,ramp.length*4));read.unmap();
          return ramp.map((_,i)=>pixels.slice(i*4,i*4+4));
        }
        values.push(await render(5,1,1));
        // Hold the Studio gamut transform fixed while exchanging manual and metered gain.
        if(metered && !sourceOutput)for(const [manual,gain] of [[3,1],[.5,1],[1,3],[1,.5],[1,1]]){
          aces.push(await render(4,manual,gain));
        }
        if(metered && !sourceOutput)for(const [mode,gain,manual=1] of [[7,.6],[7,1],[7,2],[5,2],[7,1,0],[7,.6,.5]]){
          automatic.push(await render(mode,manual,gain));
        }
      }
      for(const resource of [read,exposure,params,target,input])resource.destroy();
      return [...values,...aces,...automatic];
    }`,codes);
    assert.equal(gpu.ok,true,JSON.stringify(gpu));
    const [sdr,hdr,plain,metered,meteredSource,manual,dim,boosted,reduced,unit,
      brightView,transition,darkView,explicitDark,blackout,half]=gpu.result;
    assert.deepEqual(brightView[3],[1,1,1,.5], 'white remains white in a bright, ungraded scene');
    assert.ok(transition[3][0] > metered[3][0] && transition[3][0] < 1);
    assert.deepEqual(darkView,explicitDark,'retain full AgX response in a dark scene');
    assert.deepEqual(blackout[3],blackout[0],'the ungraded branch must also honor zero exposure');
    assert.deepEqual(half[3],[.5,.5,.5,.5],'bright views retain the manual multiplier');
    assert.deepEqual(reduced,dim);
    assert.deepEqual(boosted[0],[0,0,0,.5]);
    assert.ok(boosted[1][0]>unit[1][0] && boosted[1][0]>.9*manual[1][0]);
    assert.ok(boosted[3][0]>unit[3][0] && boosted[3][0]<manual[3][0]);
    assert.ok(boosted.flat().every(Number.isFinite));
    for(let i=1;i<8;i++)assert.ok(boosted[i][0]>=boosted[i-1][0]);
    for(let c=0;c<3;c++)for(const pixel of boosted.slice(8*(c+1),8*(c+2))){
      assert.equal(pixel[3],.25);
      assert.equal(pixel[c],Math.max(...pixel.slice(0,3)));
    }
    assert.deepEqual(meteredSource,sdr);
    assert.deepEqual(hdr.slice(0,4),sdr.slice(0,4));
    assert.ok(sdr.flat().every(x=>x<=1));
    for(let i=4;i<8;i++){
      assert.ok(hdr[i][0]>hdr[i-1][0] && hdr[i][0]<=4.93);
      assert.equal(hdr[i][3],.5);
    }
    assert.ok(hdr[5][0]>1 && hdr[7][0]>4.8);
    assert.deepEqual(metered.slice(0,8),plain.slice(0,8));
    for(let c=0;c<3;c++){
      const first=8*(c+1);
      const before=plain.slice(first,first+8),after=metered.slice(first,first+8);
      assert.deepEqual(after[0],before[0]);
      const channel=after.map(pixel=>pixel[c]);
      assert.ok(before.some(pixel=>pixel[c]===1),'fixture must reach the source clamp');
      assert.ok(channel.every(x=>x>=0 && x<1),JSON.stringify(channel));
      for(let i=1;i<=5;i++)assert.ok(channel[i]>channel[i-1],JSON.stringify(channel));
      for(const [i,pixel] of after.entries()){
        assert.equal(pixel[3],.25);
        // At extreme exposures AgX itself converges toward white. Preserve
        // the channel ordering it produced, including the green crossover.
        const rgb=before[i].slice(0,3);
        const peak=rgb.indexOf(Math.max(...rgb));
        assert.equal(Math.max(...pixel.slice(0,3)),pixel[peak]);
      }
    }
  }finally{await session.close();}
});

test('forward glare spreads a bounded HDR source without coloring transparent edges or changing the meter', async t => {
  assert.throws(() => buildAnimationOutputWgsl({sensorGlare:true}), /contact projection/);
  const session=await launchChromeWebGpuSession();
  const url=text=>'data:text/javascript;base64,'+Buffer.from(text).toString('base64');
  const source=file=>readFileSync(new URL(file,import.meta.url),'utf8');
  const moduleUrl=url(source('./gpu_auto_exposure.mjs').replace('./gpu_visual_bindings.mjs',url(source('./gpu_visual_bindings.mjs'))));
  const output=buildAnimationOutputWgsl({format:'rgba8unorm',outputColorSpace:'linear',contactSamples:1,sensorGlare:true});
  const depthless=buildAnimationOutputWgsl({format:'rgba8unorm',outputColorSpace:'linear',autoExposure:true,sensorGlare:true});
  const full=depthless.replace('if(emitter.w>0.0){','{');
  assert.notEqual(full,depthless);
  try {
    const result=await session.evaluate(`(async()=>{
      const {createGpuAutoExposure}=await import("${moduleUrl}");
      const {device,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const meter=await createGpuAutoExposure(device,{compactMeter:true,sensorGlare:true,premultiplied:true});
      const makePipeline=(code,format='rgba8unorm')=>{
        const module=device.createShaderModule({code});
        return device.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vertex_main'},
          fragment:{module,entryPoint:'fragment_main',targets:[{format}]}});
      };
      const forward=await makePipeline(${JSON.stringify(output)});
      const colorOnly=await makePipeline(${JSON.stringify(depthless)});
      const size=[512,288],input=device.createTexture({size,format:'rgba16float',usage:6});
      const depth=device.createTexture({size,format:'depth24plus',usage:4});
      const target=device.createTexture({size,format:'rgba8unorm',usage:17});
      const params=device.createBuffer({size:256,usage:72});
      const read=device.createBuffer({size:2064,usage:9});
      const bind=pipeline=>device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:input.createView()},{binding:1,resource:{buffer:params}},
        {binding:3,resource:meter.glareAtlas.view},{binding:4,resource:meter.glareAtlas.sampler},
        pipeline===forward?{binding:7,resource:depth.createView()}:{binding:2,resource:{buffer:meter.stateBuffer}}]});
      const withDepth=bind(forward),withoutDepth=bind(colorOnly);
      async function sample(active,alpha,centers=null,pipeline=forward,radius=3,projection=null,invalid=0){
        const data=new Uint16Array(512*288*4);
        for(let i=0;i<512*288;i++){
          const x=i%512,y=Math.floor(i/512);
          const lit=centers===null?x>=256:
            y>=144-radius && y<144+radius && centers.some(c=>x>=c-radius && x<c+radius);
          if(lit){data[4*i]=centers?0x5c00:0x5000;data[4*i+1]=centers?0x5800:0x4800;}
          data[4*i+3]=lit?alpha:x===253?0x3800:0x3c00;
        }
        if(invalid)data[4*(144*512+254)]=invalid;
        device.queue.writeTexture({texture:input},data,{bytesPerRow:4096},size);
        const packet=new Float32Array([1,0,0,0,...(projection??[0,0]),Number(active),0,.5,0,.4,0]);
        new Uint32Array(packet.buffer).set([projection?7:0,1,1],1);
        device.queue.writeBuffer(params,0,packet);
        const enc=device.createCommandEncoder();
        meter.dispatchTexture(enc,input,{reset:true,glareEnabled:active});
        const pass=enc.beginRenderPass({colorAttachments:[{view:target.createView(),loadOp:'clear',storeOp:'store'}]});
        pass.setPipeline(pipeline);pass.setBindGroup(0,pipeline===forward?withDepth:withoutDepth);pass.draw(3);pass.end();
        enc.copyTextureToBuffer({texture:target,origin:[0,144]},{buffer:read,bytesPerRow:2048},[512,1]);
        enc.copyBufferToBuffer(meter.stateBuffer,0,read,2048,16);
        device.queue.submit([enc.finish()]);await read.mapAsync(1);
        const range=read.getMappedRange();
        const pixels=[32,250,253,255].map(x=>Array.from(new Uint8Array(range,4*x,4)));
        const shoulder=[240,244,248,250,252,254,255].map(x=>new Uint8Array(range)[4*x]);
        const exposure=new Float32Array(range,2048,1)[0];
        const wings=[200,256,312].map(x=>new Uint8Array(range)[4*x]);
        read.unmap();return {pixels,exposure,shoulder,wings};
      }
      const on=await sample(true,0x3c00),off=await sample(false,0x3c00),hidden=await sample(true,0);
      const half=await sample(0.5,0x3c00);
      // A compact source crossing a workgroup corner. Probe beyond all
      // four pyramid levels, first to its right and then to its left.
      const left=await sample(true,0x3c00,[160]);
      const right=await sample(true,0x3c00,[352]);
      const closed=await sample(true,0x3c00,[]);
      const malformed=[];
      for(const bits of [0x7c00,0x7e00])
        malformed.push(await sample(true,0x3c00,[],forward,3,null,bits));
      const twin=await sample(true,0x3c00,[160,352]);
      const transparent=await sample(true,0,[160]);
      const noDepth=await sample(true,0x3c00,[160],colorOnly);
      const glint=await sample(true,0x3c00,[160],forward,1);
      // Shift the principal point vertically and compare the same lens
      // with a signed depth scale, a lens-only focal length, and no falloff.
      const shifted=[];
      for(const projection of [[-.5,.001],[0,.5],[0,0]])
        shifted.push((await sample(true,0x3c00,null,colorOnly,3,projection)).shoulder);

      // Compare the production composite with all 16 spread taps forced
      // on. Read tile coverage via the atlas's actual TEXTURE_BINDING usage.
      const format='rgba16float';
      const passes=[await makePipeline(${JSON.stringify(depthless)},format),await makePipeline(${JSON.stringify(full)},format)];
      const inspect=device.createComputePipeline({layout:'auto',compute:{entryPoint:'main',module:device.createShaderModule({
        code:'@group(0) @binding(0) var atlas:texture_2d<f32>; @group(0) @binding(1) var<storage,read_write> mask:array<u32>; '+
          '@compute @workgroup_size(16,9) fn main(@builtin(local_invocation_id) p:vec3u){'+
          'mask[p.x+16u*p.y]=u32(textureLoad(atlas,vec2u(368,135)+p.xy,0).w);}'})}});
      const mask=device.createBuffer({size:576,usage:132});
      const group=device.createBindGroup({layout:inspect.getBindGroupLayout(0),entries:[
        {binding:0,resource:meter.glareAtlas.view},{binding:1,resource:{buffer:mask}}]});
      const comparisons=[];
      for(const [w,h] of [[512,288],[288,512],[319,177]]){
        const size=[w,h],stride=Math.ceil(w/32)*256,bytes=h*stride;
        const src=device.createTexture({size,format,usage:6}),dst=device.createTexture({size,format,usage:17});
        const staging=device.createBuffer({size:2*bytes+576,usage:9});
        const entries=passes.map(p=>device.createBindGroup({layout:p.getBindGroupLayout(0),entries:[
          {binding:0,resource:src.createView()},{binding:1,resource:{buffer:params}},{binding:2,resource:{buffer:meter.stateBuffer}},
          {binding:3,resource:meter.glareAtlas.view},{binding:4,resource:meter.glareAtlas.sampler}]}));
        for(const pattern of ['dense','off','dark','below','dim','corner','star','seams','clear']){
          const data=new Uint16Array(w*h*4);
          for(let i=0;i<w*h;i++){
            const u=(i%w+.5)/w,v=(Math.floor(i/w)+.5)/h,x=(h>w?v:u)*256,y=(h>w?u:v)*144;
            const center=Math.abs(x-80)<2 && Math.abs(y-64)<2;
            const edge=(x<2 || x>254) && (y<2 || y>142);
            if(pattern==='dense' || pattern==='off' || (pattern==='dim' && x>102 && x<106 && y>55 && y<57) ||
              (pattern==='corner' && edge))data[4*i+2]=0x4400;
            if(pattern==='below')data[4*i]=0x3ac0;
            if(pattern==='star' && center || pattern==='seams' && Math.abs(x-128)<1 && Math.abs(y-80)<46)data[4*i]=0x6000;
            data[4*i+3]=i%w===6?0x3800:0x3c00;
          }
          const enabled=pattern!=='off';
          device.queue.writeTexture({texture:src},data,{bytesPerRow:w*8},size);
          device.queue.writeBuffer(params,0,new Float32Array([1,0,0,0,0,0,Number(enabled),0]));
          const enc=device.createCommandEncoder();
          meter.dispatchTexture(enc,src,{reset:true,glareEnabled:enabled});
          const probe=enc.beginComputePass();probe.setPipeline(inspect);probe.setBindGroup(0,group);probe.dispatchWorkgroups(1);probe.end();
          enc.copyBufferToBuffer(mask,0,staging,2*bytes,576);
          for(const [i,pipeline] of passes.entries()){
            const pass=enc.beginRenderPass({colorAttachments:[{view:dst.createView(),loadOp:'clear',storeOp:'store'}]});
            pass.setPipeline(pipeline);pass.setBindGroup(0,entries[i]);pass.draw(3);pass.end();
            enc.copyTextureToBuffer({texture:dst},{buffer:staging,offset:i*bytes,bytesPerRow:stride},size);
          }
          device.queue.submit([enc.finish()]);await staging.mapAsync(1);
          const range=staging.getMappedRange(),words=new Uint16Array(range);
          let differences=0;
          for(let y=0;y<h;y++)for(let x=0;x<w*4;x++){
            const p=y*(stride/2)+x;
            if(words[p]!==words[p+bytes/2])differences++;
          }
          comparisons.push({w,h,pattern,differences,tiles:new Uint32Array(range,2*bytes).reduce((a,b)=>a+b,0)});
          staging.unmap();
        }
        src.destroy();dst.destroy();staging.destroy();
      }
      mask.destroy();
      meter.dispose();for(const value of [input,depth,target,params,read])value.destroy();
      return {on,off,hidden,half,left,right,closed,twin,transparent,noDepth,glint,shifted,malformed,comparisons,uncapturedErrors};
    })()`);
    assert.deepEqual(result.uncapturedErrors,[]);
    const {on,off,hidden}=result;
    for(const bad of result.malformed)assert.deepEqual(bad,result.closed,'invalid radiance cannot light its neighbors');
    assert.equal(on.exposure,off.exposure);
    assert.equal(result.half.exposure,on.exposure);
    for(const [i,v] of on.shoulder.entries()) assert.ok(Math.abs(result.half.shoulder[i]*2-v)<=1);
    const [far,outer,edge,inner]=on.pixels;
    assert.deepEqual(far,[0,0,0,255]);
    assert.deepEqual(edge,[0,0,0,128]);
    assert.ok(inner[0]>outer[0] && outer[0]>0 && inner[0]<230);
    assert.deepEqual(on.shoulder,[...on.shoulder].sort((a,b)=>a-b),'continuous rise across packed levels');
    assert.ok(new Set(on.shoulder).size>=5,'the halo has a graded shoulder');
    assert.ok(Math.abs(inner[0]-4*inner[1])<=3 && inner[2]===0);
    assert.deepEqual(hidden.pixels,off.pixels);
    assert.deepEqual(off.pixels[3],far);
    assert.ok(result.left.wings[0]>12 && result.left.wings[2]===0,JSON.stringify(result.left));
    assert.ok(result.right.wings[2]>12 && result.right.wings[0]===0,JSON.stringify(result.right));
    assert.deepEqual(result.noDepth,result.left,'the lens does not depend on a depth attachment');
    const [reversed,lensOnly,flat]=result.shifted;
    assert.deepEqual(lensOnly,reversed);
    assert.ok(lensOnly.some((v,i)=>v<flat[i]),'lens-only frames retain off-axis falloff');
    assert.deepEqual(result.glint.wings,[0,0,0],'a tiny highlight must not project a star across the frame');
    for(const sample of [result.closed,result.twin,result.transparent]){
      assert.deepEqual(sample.wings,[0,0,0],'no stale, midpoint or transparent source');
    }
    assert.equal(result.comparisons.length,27);
    t.diagnostic(JSON.stringify(result.comparisons));
    for(const row of result.comparisons){
      const {differences,tiles,pattern}=row;
      assert.equal(differences,0,JSON.stringify(row));
      const expected={dense:144,off:0,dark:0,below:0,dim:9,corner:16,star:16,clear:0};
      if(pattern==='seams')assert.ok(tiles>16 && tiles<144);
      else assert.equal(tiles,expected[pattern],JSON.stringify(row));
    }
  }finally{await session.close();}
});

test('forward exposure meters visible color independent of canvas coverage', async () => {
  const session=await launchChromeWebGpuSession();
  const url=text=>'data:text/javascript;base64,'+Buffer.from(text).toString('base64');
  const source=file=>readFileSync(new URL(file,import.meta.url),'utf8');
  const moduleUrl=url(source('./gpu_auto_exposure.mjs').replace('./gpu_visual_bindings.mjs',url(source('./gpu_visual_bindings.mjs'))));
  try{
    const result=await session.evaluate(`(async()=>{
      const {createGpuAutoExposure}=await import("${moduleUrl}");
      const {device,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const meter=await createGpuAutoExposure(device,{compactMeter:true,premultiplied:true});
      const input=device.createTexture({format:'rgba8unorm',size:[512,1],usage:6});
      const read=device.createBuffer({size:16,usage:9});
      async function expose(gray,alpha){
        const row=new Uint8Array(2048);
        for(let i=0;i<512;i++)row.set([gray,gray,gray,alpha],i*4);
        device.queue.writeTexture({texture:input},row,{},[512,1]);
        const enc=device.createCommandEncoder();
        meter.dispatchTexture(enc,input,{reset:true});
        enc.copyBufferToBuffer(meter.stateBuffer,0,read,0,16);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(1);
        const value=new Float32Array(read.getMappedRange())[0];
        read.unmap();
        return value;
      }
      const values=[await expose(204,255),await expose(68,85),await expose(255,0)];
      meter.dispose();input.destroy();
      // Two-pixel lights repeating at a multiple of the original grid pitch.
      const stripes=device.createTexture({format:'rgba16float',size:[1600,144],usage:6});
      const compact=await createGpuAutoExposure(device,{compactMeter:true,centerWeighted:true,
        highlightCap:true,minExposure:0.6,maxExposure:3,lowPercent:0.16,highPercent:0.95});
      const pixels=new Uint16Array(1600*144*4), gains=[];
      for(const pitch of [50,64]){
        const phases=[];
        for(const phase of [0,1,2,3,5,8,13,21,34,0]){
          for(let i=0;i<1600;i++){
            const g=(i+phase)%pitch<2?0x4400:0x3000;
            pixels.set([g,g,g,0x3c00],4*i);
          }
          for(let y=1;y<144;y*=2)pixels.copyWithin(y*6400,0,y*6400);
          device.queue.writeTexture({texture:stripes},pixels,{bytesPerRow:12800},[1600,144]);
          const enc=device.createCommandEncoder();
          compact.dispatchTexture(enc,stripes,{reset:true});
          enc.copyBufferToBuffer(compact.stateBuffer,0,read,0,16);
          device.queue.submit([enc.finish()]);
          await read.mapAsync(1);
          phases.push(new Float32Array(read.getMappedRange())[0]);
          read.unmap();
        }
        gains.push(phases);
      }
      compact.dispose();stripes.destroy();read.destroy();
      return {values,gains,uncapturedErrors};
    })()`);
    assert.deepEqual(result.uncapturedErrors,[]);
    assert.ok(result.values[0]<0.5);
    assert.equal(result.values[0],result.values[1]);
    assert.equal(result.values[2],1);
    for(const phases of result.gains){
      assert.equal(phases[0],phases.at(-1));
      assert.ok(Math.log2(Math.max(...phases)/Math.min(...phases))<0.06,String(phases));
    }
    assert.ok(Math.max(...result.gains[0])<Math.min(...result.gains[1]));
  }finally{await session.close();}
});

test('automatic forward iris follows stops across dark and bright steps, holds and cuts',async t=>{
  const session=await launchChromeWebGpuSession();
  const url=text=>'data:text/javascript;base64,'+Buffer.from(text).toString('base64');
  const source=file=>readFileSync(new URL(file,import.meta.url),'utf8');
  const moduleUrl=url(source('./gpu_auto_exposure.mjs').replace('./gpu_visual_bindings.mjs',url(source('./gpu_visual_bindings.mjs'))));
  try{
    const {runs,uncapturedErrors}=await session.evaluate(`(async()=>{
      const {createGpuAutoExposure}=await import("${moduleUrl}");
      const {device,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const meter=await createGpuAutoExposure(device,{compactMeter:true,highlightCap:true,maxExposure:3,sensorGlare:true});
      const input=device.createTexture({format:'rgba16float',size:[16,16],usage:6});
      const read=device.createBuffer({size:1024,usage:9});
      const runs=[];
      async function step(minExposure,start,half,intervals){
        device.queue.writeTexture({texture:input},new Uint16Array(1024).fill(half),{bytesPerRow:128},[16,16]);
        device.queue.writeBuffer(meter.stateBuffer,0,new Float32Array([start]));
        const enc=device.createCommandEncoder();
        let count=0;
        function tick(deltaTime,reset){
          meter.dispatchTexture(enc,input,{reset,deltaTime,minExposure,glareEnabled:false});
          enc.copyBufferToBuffer(meter.stateBuffer,0,read,4*count++,4);
        }
        tick(0,false);
        for(const dt of intervals)tick(dt,false);
        tick(0,true);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(1);
        const gains=Array.from(new Float32Array(read.getMappedRange(),0,count));
        read.unmap();
        runs.push({start:Number.isFinite(start)&&start>0?start:1,intervals,half,gains});
      }
      for(const min of [.08,.6])for(const [from,to] of [[min,0x2800],[3,0x4400]]){
        for(const hz of [30,60,120])await step(min,from,to,Array(hz/2).fill(1/hz));
        await step(min,from,to,[.02,.11,0,.2,.17]);
      }
      for(const bad of [0,-1,NaN,Infinity])await step(.08,bad,0x3000,[.01,.09]);
      await step(.08,3,0,[.125]);
      meter.dispose();input.destroy();read.destroy();
      return {runs,uncapturedErrors};
    })()`);
    assert.deepEqual(uncapturedErrors,[]);
    const first=[];
    for(const {start,intervals,half,gains} of runs){
      const target=gains.at(-1);
      assert.equal(gains[0],Math.fround(start));
      if(half===0x2800)assert.equal(target,3);
      if(half===0x4400)assert.ok(target===Math.fround(.08)||target===Math.fround(.6));
      if(half===0)assert.equal(target,1);
      let ref=start;
      for(const [i,dt] of intervals.entries()){
        const a=1-Math.exp(-dt*(target>ref?2:4));
        ref=half?2**(Math.log2(ref)*(1-a)+Math.log2(target)*a):ref+(target-ref)*a;
        const prev=gains[i],gain=gains[i+1];
        assert.ok(gain>=Math.min(prev,target) && gain<=Math.max(prev,target));
        assert.ok(Math.abs(Math.log2(gain/ref))<2e-5,JSON.stringify({gain,ref,dt,i}));
        if(!dt)assert.equal(gain,prev);
      }
      if(intervals.length===30)first.push(Math.log2(gains[1]/gains[0]));
    }
    t.diagnostic('First frame at 60 Hz in stops '+first.join(', '));
  }finally{await session.close();}
});

test('compact highlight protection limits saturated HDR boosts without dimming neutral scenes or chasing glints', async () => {
  const session=await launchChromeWebGpuSession();
  const url=text=>'data:text/javascript;base64,'+Buffer.from(text).toString('base64');
  const source=file=>readFileSync(new URL(file,import.meta.url),'utf8');
  const moduleUrl=url(source('./gpu_auto_exposure.mjs').replace('./gpu_visual_bindings.mjs',url(source('./gpu_visual_bindings.mjs'))));
  try{
    const result=await session.evaluate(`(async()=>{
      const {createGpuAutoExposure}=await import("${moduleUrl}");
      const {device,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const meter=await createGpuAutoExposure(device,{compactMeter:true,premultiplied:true,maxExposure:3,highlightCap:true});
      const input=device.createTexture({format:'rgba16float',size:[256,1],usage:6});
      const read=device.createBuffer({size:16,usage:9});
      // Linear half floats. A dim surface at 1/32 with a red highlight at white.
      const dark=[0x2800,0x2800,0x2800,0x3c00], red=[0x3c00,0,0,0x3c00];
      async function expose(count,color=red,opts={}){
        const row=new Uint16Array(1024);
        for(let i=0;i<256;i++)row.set(i<count?color:dark,i*4);
        device.queue.writeTexture({texture:input},row,{},[256,1]);
        const enc=device.createCommandEncoder();
        const {passesDispatched}=meter.dispatchTexture(enc,input,{reset:true,...opts});
        if(passesDispatched!==2)throw Error('unexpected extra pass');
        enc.copyBufferToBuffer(meter.stateBuffer,0,read,0,16);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(1);
        const state=Array.from(new Float32Array(read.getMappedRange()));
        read.unmap();
        return state;
      }
      const plain=await expose(16,red,{highlightCap:false}), protectedRed=await expose(16);
      const sweep=[];
      for(let n=0;n<=12;n++)sweep.push((await expose(n))[0]);
      const blue=await expose(16,[0,0,0x4200,0x3c00]), hidden=await expose(16,[0x4200,0,0,0]);
      const neutral=await expose(16,[0x3c00,0x3c00,0x3c00,0x3c00]);
      const dim=await expose(16,[0x3800,0,0,0x3c00]);
      meter.dispose();input.destroy();read.destroy();
      return {plain,protectedRed,blue,hidden,neutral,dim,sweep,uncapturedErrors};
    })()`);
    assert.deepEqual(result.uncapturedErrors,[]);
    const {plain,protectedRed,blue,hidden,neutral,dim,sweep}=result;
    assert.deepEqual(protectedRed.slice(1),plain.slice(1),'luminance, EV and active coverage stay unchanged');
    assert.equal(plain[0],3);
    assert.equal(protectedRed[0],1);
    assert.equal(blue[0],1);
    // Neutral 1.0 already reaches the existing 2.8 luminance shoulder,
    // at the nearest of 255 non-black bins over [-8,4] stops.
    const whiteBin=-8+Math.round(8/12*254)*12/254;
    assert.ok(Math.abs(neutral[0]-2.8/2**whiteBin)<1e-4);
    assert.deepEqual([hidden[0],dim[0],sweep[0],sweep[1]],[3,3,3,3]);
    assert.ok(sweep.every((v,i)=>!i || (v<=sweep[i-1] && Math.log2(sweep[i-1]/v)<0.3)));
  }finally{await session.close();}
});

test('Compute 256-bin Auto-Exposure adapts bright/dim HDR frames, rejects outliers, and respects clamps on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'ae_hist_tex', code: AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL, computeEntryPoints: ['main']},
      {name: 'ae_hist_buf', code: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL, computeEntryPoints: ['main']},
      {name: 'ae_adapt', code: AUTO_EXPOSURE_ADAPT_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const w = 32, h = 32;
    const uBrightReset = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, reset: true})));
    const uDimStep = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, speedUp: 3.0, deltaTime: 0.1, reset: false})));
    const uDimReset = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, reset: true})));
    const uOutlierReset = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, lowPercent: 0.10, highPercent: 0.90, reset: true})));

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const histPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.histBufWgsl }), entryPoint: 'main' },
        });
        const adaptPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.adaptWgsl }), entryPoint: 'main' },
        });
        const uBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const histBuf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const stateBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const colorBuf = device.createBuffer({ size: p.w * p.h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(histBuf, 0, new Uint32Array(256));
        device.queue.writeBuffer(stateBuf, 0, new Float32Array([1.0, 0.18, 0.0, 0.0]));

        async function run(rgba, uBytes) {
          device.queue.writeBuffer(uBuf, 0, new Uint8Array(uBytes));
          device.queue.writeBuffer(colorBuf, 0, new Float32Array(rgba));
          const bg1 = device.createBindGroup({
            layout: histPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: colorBuf } },
              { binding: 2, resource: { buffer: histBuf } },
            ],
          });
          const bg2 = device.createBindGroup({
            layout: adaptPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: histBuf } },
              { binding: 2, resource: { buffer: stateBuf } },
            ],
          });
          const enc = device.createCommandEncoder();
          const p1 = enc.beginComputePass();
          p1.setPipeline(histPipe); p1.setBindGroup(0, bg1); p1.dispatchWorkgroups(Math.ceil(p.w / 16), Math.ceil(p.h / 16), 1); p1.end();
          const p2 = enc.beginComputePass();
          p2.setPipeline(adaptPipe); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(1, 1, 1); p2.end();
          enc.copyBufferToBuffer(stateBuf, 0, readBuf, 0, 16);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const out = Array.from(new Float32Array(readBuf.getMappedRange()));
          readBuf.unmap();
          return out;
        }

        const n = p.w * p.h;
        // 1. Bright scene (luminance = 1.8) -> target exposure = 0.18 / 1.8 = 0.10
        const bright = new Array(n * 4).fill(0);
        for (let i = 0; i < n; i++) { bright[i*4]=1.8; bright[i*4+1]=1.8; bright[i*4+2]=1.8; bright[i*4+3]=1.0; }
        const rBright = await run(bright, p.uBrightReset);

        // 2. Dim scene (luminance = 0.06) stepped smoothly from bright (exposure must move UP gradually, not snap)
        const dim = new Array(n * 4).fill(0);
        for (let i = 0; i < n; i++) { dim[i*4]=0.06; dim[i*4+1]=0.06; dim[i*4+2]=0.06; dim[i*4+3]=1.0; }
        const rDimStep = await run(dim, p.uDimStep);
        const rDimReset = await run(dim, p.uDimReset);

        // 3. Mid-gray scene (0.18) with 5% extreme sun pixels (1000.0) and 25% pure black borders (0.0)
        //    -> black borders ignored (bin 0), top 5% sun pixels trimmed by highPercent=0.90 -> exposure stays ~1.0!
        const outlier = new Array(n * 4).fill(0);
        for (let i = 0; i < n; i++) {
          let v = 0.18;
          if (i < Math.floor(n * 0.25)) v = 0.0;
          else if (i >= Math.floor(n * 0.96)) v = 1000.0;
          outlier[i*4]=v; outlier[i*4+1]=v; outlier[i*4+2]=v; outlier[i*4+3]=1.0;
        }
        const rOutlier = await run(outlier, p.uOutlierReset);

        for (const b of [uBuf, histBuf, stateBuf, readBuf, colorBuf]) b.destroy();
        return { rBright, rDimStep, rDimReset, rOutlier };
      }`,
      {
        histBufWgsl: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
        adaptWgsl: AUTO_EXPOSURE_ADAPT_WGSL,
        w, h, uBrightReset, uDimStep, uDimReset, uOutlierReset,
      },
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {rBright, rDimStep, rDimReset, rOutlier} = gpuRes.result;
    for (const state of [rBright, rDimStep, rDimReset, rOutlier]) assert.ok(state.every(Number.isFinite));
    // Bright: 0.18 / 1.8 = 0.10
    assert.ok(Math.abs(rBright[0] - 0.1) < 0.02, `bright exposure expected ~0.10, got ${rBright[0]}`);
    // Dim step: moves smoothly upward between 0.10 and 3.0
    assert.ok(rDimStep[0] > rBright[0] + 0.3 && rDimStep[0] < rDimReset[0] - 0.5,
      `dim temporal step (${rDimStep[0]}) should interpolate smoothly between ${rBright[0]} and ${rDimReset[0]}`);
    // Dim reset: 0.18 / 0.06 = 3.0
    assert.ok(Math.abs(rDimReset[0] - 3.0) < 0.15, `dim exposure expected ~3.0, got ${rDimReset[0]}`);
    // Outlier rejection: black borders & 4% 1000-nit sun spike must keep exposure close to 1.0
    assert.ok(Math.abs(rOutlier[0] - 1.0) < 0.08, `outlier exposure expected ~1.0, got ${rOutlier[0]}`);
  } finally {
    await session.close();
  }
});

test('F3D-VQ2.20 unit: EON reciprocity/furnace, center-weighted exposure, highlight coverage, bilateral local exposure & AgX CDL looks', async () => {
  // 1. Preset wiring & zero parity WGSL mutation
  const parity = resolveVisualPreset('parity');
  const studio = resolveVisualPreset('studio');
  const cinematic = resolveVisualPreset('cinematic');
  assert.equal(parity.material.diffuseModel, 'lambert');
  assert.equal(parity.material.horizonSpecularOcclusion, false);
  assert.equal(parity.output.agxLook, 'none');
  assert.equal(parity.exposure.centerWeighted, false);
  assert.equal(parity.exposure.localExposure, false);
  assert.equal(studio.material.diffuseModel, 'eon');
  assert.equal(studio.material.horizonSpecularOcclusion, true);
  assert.equal(studio.output.agxLook, 'medium-high');
  assert.equal(studio.exposure.centerWeighted, true);
  assert.equal(studio.exposure.highlightCap, true);
  assert.equal(studio.exposure.localExposure, true);
  assert.equal(cinematic.output.agxLook, 'punchy');
  assert.equal(resolveAgxLook('punchy', 'parity'), 'none');
  assert.equal(resolveAgxLook('none', 'cinematic'), 'none');

  const parityOutWgsl = buildAnimationOutputWgsl({format: 'bgra8unorm', outputColorSpace: 'srgb'});
  assert.equal(parityOutWgsl.includes('local_exp_grid'), false);
  assert.equal(parityOutWgsl.includes('agx_s'), false);
  const punchyLocalWgsl = buildAnimationOutputWgsl({
    format: 'bgra8unorm', outputColorSpace: 'srgb', autoExposure: true, agxLook: 'punchy', localExposure: true,
  });
  assert.ok(punchyLocalWgsl.includes('f3d_apply_local_exposure'));
  assert.ok(punchyLocalWgsl.includes('agx_s'));

  // 2. EON 2025 reciprocity, zero-roughness Lambert identity & white-furnace directional albedo <= 1.0
  const alb = [0.82, 0.45, 0.22];
  const lam = evaluateEonDiffuseBrdf(alb, 0.0, 0.6, 0.4, 0.3);
  for (let c = 0; c < 3; c++) assert.ok(Math.abs(lam[c] - alb[c] / Math.PI) < 1e-6);
  for (const r of [0.25, 0.6, 0.85, 1.0]) {
    const fAB = evaluateEonDiffuseBrdf(alb, r, 0.25, 0.8, 0.35);
    const fBA = evaluateEonDiffuseBrdf(alb, r, 0.8, 0.25, 0.35);
    for (let c = 0; c < 3; c++) assert.ok(Math.abs(fAB[c] - fBA[c]) < 1e-6);
  }
  // Grazing retro-reflection boost on rough plaster (roughness=0.85, L==V at 60 deg from normal -> nl=nv=0.5, lDotV=1)
  const roughRetro = evaluateEonDiffuseBrdf([0.8, 0.8, 0.8], 0.85, 0.5, 0.5, 1.0)[0];
  const lamRetro = 0.8 / Math.PI;
  assert.ok(roughRetro > lamRetro * 1.15, `Rough EON retro-reflection (${roughRetro}) should exceed Lambert (${lamRetro})`);
  // White furnace quadrature <= 1.005
  const Nth = 48, Nph = 48, dth = (Math.PI / 2) / Nth, dph = (2 * Math.PI) / Nph;
  for (const r of [0.5, 0.85, 1.0]) {
    for (const muo of [0.2, 0.5, 0.9]) {
      const sino = Math.sqrt(Math.max(0, 1 - muo * muo));
      let integral = 0;
      for (let i = 0; i < Nth; i++) {
        const th = ((i + 0.5) / Nth) * (Math.PI / 2);
        const mui = Math.cos(th), sini = Math.sin(th);
        for (let j = 0; j < Nph; j++) {
          const ph = ((j + 0.5) / Nph) * 2 * Math.PI;
          integral += evaluateEonDiffuseBrdf([1, 1, 1], r, mui, muo, mui * muo + sini * sino * Math.cos(ph))[0] * mui * sini * dth * dph;
        }
      }
      assert.ok(integral >= 0.985 && integral <= 1.005, `EON white furnace out of bounds: r=${r}, muo=${muo}, E=${integral}`);
    }
  }

  // 3. Radial center weighting & bilateral local exposure bounds
  assert.equal(computeCenterWeight(0.5, 0.5), 4);
  assert.equal(computeCenterWeight(0.0, 0.0), 1);
  assert.equal(computeCenterWeight(0.5, 0.0), 2);
  assert.equal(computeLocalExposureMultiplier(0.0001, -10.0, 0.55), 1.0, 'Pure black must not be lifted');
  assert.ok(computeLocalExposureMultiplier(0.02, Math.log2(0.02), 0.55) > 1.2, 'Dark interior detail should lift');
  assert.ok(computeLocalExposureMultiplier(6.0, Math.log2(6.0), 0.55) < 0.75, 'Bright sunlit window should compress');

  // 4. AgX AscCDL looks monotonicity & exact 0/1 endpoint preservation
  for (const look of ['none', 'medium-high', 'punchy']) {
    const z = applyAgxCdlLook([0, 0, 0], look);
    const w = applyAgxCdlLook([1, 1, 1], look);
    assert.deepEqual(z, [0, 0, 0]);
    assert.deepEqual(w, [1, 1, 1]);
    let prev = -1;
    for (let k = 0; k <= 20; k++) {
      const v = k / 20;
      const out = applyAgxCdlLook([v, v, v], look)[0];
      assert.ok(out >= prev - 1e-6, `AgX look ${look} must be monotonic at ${v}`);
      prev = out;
    }
  }

  // 5. Center weighting resists bright sky and the highlight meter protects windows.
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const histPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.histBufWgsl }), entryPoint: 'main' },
        });
        const adaptPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.adaptWgsl }), entryPoint: 'main' },
        });
        const uBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const histBuf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const stateBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const colorBuf = device.createBuffer({ size: p.w * p.h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(histBuf, 0, new Uint32Array(256));

        async function run(rgba, uBytes) {
          device.queue.writeBuffer(uBuf, 0, new Uint8Array(uBytes));
          device.queue.writeBuffer(colorBuf, 0, new Float32Array(rgba));
          const bg1 = device.createBindGroup({
            layout: histPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: colorBuf } },
              { binding: 2, resource: { buffer: histBuf } },
            ],
          });
          const bg2 = device.createBindGroup({
            layout: adaptPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: histBuf } },
              { binding: 2, resource: { buffer: stateBuf } },
            ],
          });
          const enc = device.createCommandEncoder();
          const p1 = enc.beginComputePass();
          p1.setPipeline(histPipe); p1.setBindGroup(0, bg1); p1.dispatchWorkgroups(2, 2, 1); p1.end();
          const p2 = enc.beginComputePass();
          p2.setPipeline(adaptPipe); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(1, 1, 1); p2.end();
          enc.copyBufferToBuffer(stateBuf, 0, readBuf, 0, 16);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const out = Array.from(new Float32Array(readBuf.getMappedRange()));
          readBuf.unmap();
          return out[0];
        }

        // Top 30% bright sky (luma=4.0), center/bottom 70% dark subject (luma=0.12)
        const skyEdge = new Float32Array(p.w * p.h * 4);
        for (let y = 0; y < p.h; y++) for (let x = 0; x < p.w; x++) {
          const v = y < Math.floor(p.h * 0.30) ? 4.0 : 0.12;
          const o = (y * p.w + x) * 4;
          skyEdge[o] = v; skyEdge[o + 1] = v; skyEdge[o + 2] = v; skyEdge[o + 3] = 1;
        }
        const expUnweighted = await run(skyEdge, p.uUnweighted);
        const expCenterWeighted = await run(skyEdge, p.uCenterWeighted);

        // A sunlit window fills the full highlight band.
        const darkWin = new Float32Array(p.w * p.h * 4);
        for (let y = 0; y < p.h; y++) for (let x = 0; x < p.w; x++) {
          const isWin = y >= 12 && y < 20 && x >= 12 && x < 20; // 64/1024 = 6.25%
          const v = isWin ? 12.0 : 0.04;
          const o = (y * p.w + x) * 4;
          darkWin[o] = v; darkWin[o + 1] = v; darkWin[o + 2] = v; darkWin[o + 3] = 1;
        }
        const expUncapped = await run(darkWin, p.uUncapped);
        const expHighlightCapped = await run(darkWin, p.uHighlightCapped);
        // Add one bright pixel at a time through the old 2% cutoff. Reset the
        // history to expose the target directly, without hiding a jump in time.
        const sweep=[];
        darkWin.fill(0.04);
        for(let i=3;i<darkWin.length;i+=4)darkWin[i]=1;
        for(let i=0;i<=48;i++){
          if(i)darkWin.fill(12,(i-1)*4,i*4-1);
          sweep.push(await run(darkWin,p.uHighlightCapped));
        }

        for (const b of [uBuf, histBuf, stateBuf, readBuf, colorBuf]) b.destroy();
        return { expUnweighted, expCenterWeighted, expUncapped, expHighlightCapped, sweep };
      }`,
      {
        histBufWgsl: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
        adaptWgsl: AUTO_EXPOSURE_ADAPT_WGSL,
        w: 32, h: 32,
        uUnweighted: Array.from(new Uint8Array(packAutoExposureUniforms({width: 32, height: 32, reset: true, centerWeighted: false, highlightCap: false}))),
        uCenterWeighted: Array.from(new Uint8Array(packAutoExposureUniforms({width: 32, height: 32, reset: true, centerWeighted: true, highlightCap: false}))),
        uUncapped: Array.from(new Uint8Array(packAutoExposureUniforms({width: 32, height: 32, reset: true, centerWeighted: false, highlightCap: false, maxExposure: 4.0}))),
        uHighlightCapped: Array.from(new Uint8Array(packAutoExposureUniforms({width: 32, height: 32, reset: true, centerWeighted: false, highlightCap: true, maxExposure: 4.0}))),
      },
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {expUnweighted, expCenterWeighted, expUncapped, expHighlightCapped} = gpuRes.result;
    const {sweep}=gpuRes.result;
    assert.equal(sweep[0],sweep[1],'an isolated glint should not close the iris');
    for(let i=1;i<sweep.length;i++){
      const stops=Math.log2(sweep[i-1]/sweep[i]);
      assert.ok(stops>=-1e-4 && stops<0.14,`${i} bright pixels shifted the target by ${stops} stops`);
    }
    assert.ok(sweep[48]<=0.4,'a large bright patch still constrains the highlights');
    assert.ok(
      expCenterWeighted > expUnweighted * 1.12,
      `Center-weighted exposure (${expCenterWeighted}) should resist top-edge bright sky more than unweighted (${expUnweighted})`,
    );
    assert.ok(
      expHighlightCapped < expUncapped * 0.5 && expHighlightCapped <= 0.6,
      `Highlight cap (${expHighlightCapped}) should protect bright window vs uncapped (${expUncapped})`,
    );
  } finally {
    await session.close();
  }
});
