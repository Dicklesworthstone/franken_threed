import assert from 'node:assert/strict';
import test from 'node:test';
import {runInNewContext} from 'node:vm';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createGpuThreeTextures,createThreeTextureBindings} from './three_textures.mjs';
import {createThreeComputeTextures} from './three_compute_textures.mjs';
import {captureThreeDataMaps} from './three_material_snapshot.mjs';
import {createGpuThreeScene} from './three_scene.mjs';
import {textureDevice} from './fixtures/gpu_texture_device.mjs';
import {foldToksvigNormalVarianceMips, foldToksvigRoughnessScalar, generateCoveragePreservingAlphaMips, generateKaiserMipChain, measureAlphaCoverage} from './asset_conditioning.mjs';
const root=process.env.F3D_THREE_ROOT??path.resolve('upstream/three.js');
const T=await import(pathToFileURL(path.join(root,'build/three.core.js')));
const make=(w=2,h=2,format=T.RGBAFormat)=>{
  const c=format===T.RedFormat?1:format===T.RGFormat?2:4;
  const t=new T.DataTexture(Uint8Array.from({length:w*h*c},(_,i)=>i+1),w,h,format);t.needsUpdate=true;return t;
};
const pool=(d,opts={})=>createGpuThreeTextures(d,{three:T,...opts});

test('sampled texture validation captures issued uploads without future scopes or queue completion', async t => {
  const d = textureDevice(), p = pool(d), texture = make();
  const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return {promise, resolve}; };
  const first = deferred(), later = deferred(), completion = deferred();
  const pop = d.popErrorScope; let nextScope = first.promise;
  d.popErrorScope = () => { const result = pop(), gated = nextScope; nextScope = null; return gated ?? result; };
  d.queue.onSubmittedWorkDone = () => completion.promise;
  t.after(() => { first.resolve(null); later.resolve(null); completion.resolve(); p.dispose(); });
  p.prepare([texture]); const validation = p.validation; let ready = false;
  validation.then(() => { ready = true; });
  nextScope = later.promise; texture.needsUpdate = true; p.update([texture]);
  await new Promise(resolve => setImmediate(resolve)); assert.equal(ready, false);
  first.resolve(null); await validation;
  assert.equal(ready, true);
});

for (const blocked of ['sibling', 'earlier operation']) for (const failedScope of ['validation', 'out-of-memory'])
  test(`sampled texture upload error escapes a pending ${blocked}: ${failedScope}`, async t => {
    const d = textureDevice(), p = pool(d), texture = make();
    p.prepare([texture]); await p.whenIdle();
    const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return {promise, resolve}; };
    const earlier = deferred(), validation = deferred(), memory = deferred(), completion = deferred();
    const pop = d.popErrorScope; let reports = [];
    d.popErrorScope = () => { const result = pop(); return reports.shift() ?? result; };
    d.queue.onSubmittedWorkDone = () => completion.promise;
    t.after(() => { earlier.resolve(null); validation.resolve(null); memory.resolve(null); completion.resolve(); p.dispose(); });
    if (blocked === 'earlier operation') {
      reports = [earlier.promise]; texture.needsUpdate = true; p.update([texture]);
    }
    reports = [memory.promise, validation.promise]; texture.needsUpdate = true; p.update([texture]);
    assert.equal(reports.length, 0); assert.deepEqual(d.scopes, [], 'all scopes pop before waiting');
    let failure, idleFailure;
    const checked = p.validation.catch(error => { failure = error; });
    const waiting = p.whenIdle().catch(error => { idleFailure = error; });
    const failed = failedScope === 'validation' ? validation : memory;
    const sibling = failedScope === 'validation' ? memory : validation;
    if (blocked === 'earlier operation') sibling.resolve(null);
    failed.resolve({message: 'sampled upload rejected'});
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(failure?.code, 'THREE_TEXTURE_DEVICE'); assert.match(failure.message, /sampled upload rejected/);
    assert.equal(idleFailure, failure, 'idle fails without waiting for native completion');
    await Promise.all([checked, waiting]);
    assert.equal(p.failed, true); assert.equal(p.diagnostics.textureBytes, 0);
    assert.equal(p.diagnostics.textures, 0); assert.ok(d.textures.every(value => value.destroyed));
    assert.throws(() => p.binding(texture), error => error === failure);
    earlier.resolve(null); sibling.resolve({message: 'late sibling failure'}); completion.resolve();
    await new Promise(resolve => setImmediate(resolve));
    await assert.rejects(p.whenIdle(), error => error === failure);
    assert.equal(p.diagnostics.textureBytes, 0);
  });

test('requested byte uploads retain image identity and GPU-stale CPU changes',async()=>{
  const d=textureDevice(),p=pool(d),t=make(),image=t.image,data=image.data;
  p.prepare([t]);const b=p.binding(t),before=b.view.texture.levels[0].slice();
  t.image.data.fill(77);p.update([t]);assert.deepEqual(b.view.texture.levels[0],before);assert.equal(d.textureWrites.length,1);
  t.needsUpdate=true;p.update([t]);assert.ok(b.view.texture.levels[0].every(x=>x===77));
  assert.equal(p.binding(t).view,b.view);assert.equal(p.binding(t).sampler,b.sampler);
  assert.equal(t.image,image);assert.equal(t.image.data,data);await p.whenIdle();p.dispose();assert.ok(b.view.texture.destroyed);
});

test('shared source/sampling has one residency while incompatible color/filter domains stay separate',()=>{
  const d=textureDevice(),p=pool(d),a=make(),b=a.clone();
  p.prepare([a,b]);assert.equal(d.textures.length,1);assert.equal(d.textureWrites.length,1);
  assert.equal(p.binding(a).view,p.binding(b).view);
  a.image.data.fill(34);b.needsUpdate=true;p.update([b]);assert.equal(p.binding(a).view.texture.levels[0][0],34);
  const c=a.clone();c.colorSpace=T.SRGBColorSpace;p.prepare([c]);
  assert.notEqual(p.binding(a).view,p.binding(c).view);assert.equal(p.binding(c).view.format,'rgba8unorm-srgb');
  assert.equal(d.textures[1].format,'rgba8unorm');assert.deepEqual(d.textures[1].viewFormats,['rgba8unorm-srgb']);
  a.dispose();assert.equal(d.textures[0].destroyed,false);b.dispose();assert.equal(d.textures[0].destroyed,true);p.dispose();
});

test('clone disposal/recreation changes bindings but never destroys live siblings or source data',()=>{
  const d=textureDevice(),p=pool(d),a=make(),b=a.clone();p.prepare([a,b]);const old=p.binding(a).view;
  a.dispose();assert.throws(()=>p.binding(a),{code:'THREE_TEXTURE_PREPARE'});assert.ok(!old.texture.destroyed);
  p.prepare([a]);assert.equal(p.binding(a).view,old);
  p.retain([a]);assert.equal(p.diagnostics.textures,1);a.dispose();p.prepare([a]);assert.notEqual(p.binding(a).view,old);
  p.dispose();assert.ok(a.image.data.byteLength>0);
});

test('unpack padding and flipY produce exact rows without changing caller pixels',()=>{
  const d=textureDevice(),p=pool(d),t=make(1,2,T.RedFormat);
  t.unpackAlignment=4;t.flipY=true;t.image.data=new Uint8Array([7,99,98,97,8]);
  p.prepare([t]);assert.deepEqual([...p.binding(t).view.texture.levels[0]],[8,7]);
  assert.deepEqual([...t.image.data],[7,99,98,97,8]);assert.equal(d.textureWrites[0].layout.bytesPerRow,1);p.dispose();
});

test('native samplers cover all six min filters, three wrap modes and source anisotropy conditions',()=>{
  const d=textureDevice(),p=pool(d),filters=[T.NearestFilter,T.LinearFilter,T.NearestMipmapNearestFilter,
    T.NearestMipmapLinearFilter,T.LinearMipmapNearestFilter,T.LinearMipmapLinearFilter];
  for(const [i,minFilter] of filters.entries()){
    const t=make(4,4);t.minFilter=minFilter;t.magFilter=T.LinearFilter;t.generateMipmaps=true;t.anisotropy=i===3?1:4;
    t.wrapS=[T.ClampToEdgeWrapping,T.RepeatWrapping,T.MirroredRepeatWrapping][i%3];p.prepare([t]);
    const sampler=p.binding(t).sampler;
    assert.equal(sampler.lodMaxClamp,i<2?0:2);assert.equal(sampler.maxAnisotropy,i===5?4:1);
    assert.equal(sampler.addressModeU,['clamp-to-edge','repeat','mirror-repeat'][i%3]);
  }
  assert.equal(d.mipPipelines.length,1);assert.equal(d.mipPasses.length,12);p.dispose();
});

test('generated sRGB mip passes bind one level at a time and reuse pipelines on live updates',()=>{
  const d=textureDevice(),p=pool(d),t=make(5,3);t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;t.colorSpace=T.SRGBColorSpace;
  p.prepare([t]);assert.equal(p.diagnostics.textureBytes,(15+2+1)*4);
  const [a,b]=d.mipPasses;assert.equal(a.desc.colorAttachments[0].view.baseMipLevel,1);
  assert.equal(a.groups.get(0).entries[0].resource.baseMipLevel,0);assert.equal(a.pipeline.fragment.targets[0].format,'rgba8unorm-srgb');
  assert.equal(b.desc.colorAttachments[0].view.baseMipLevel,2);
  t.needsUpdate=true;p.update([t]);assert.equal(d.mipPasses.length,4);assert.equal(d.mipPipelines.length,1);p.dispose();
});

test('opt-in scene mips use accepted normal pixels and reject incompatible map uses',async()=>{
  for(const rg of [false,true])for(const mode of ['parity','enhanced','differentUV','shared','alias']){
    const d=textureDevice(),scene=new T.Scene(),geometry=new T.PlaneGeometry();
    const normal=make(2,2,rg?T.RGFormat:T.RGBAFormat),rough=make(),map=make();
    for(const t of [normal,rough,map]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
    normal.image.data.set(rg?[255,255,0,0,0,0,255,255]:[255,128,128,255,0,127,127,255,0,127,127,255,255,128,128,255]);
    rough.image.data.set([14,22,32,255,14,22,32,255,14,22,32,255,14,22,32,255]);
    map.image.data.set([255,0,0,255,0,255,0,0,0,255,0,0,255,0,0,255]);
    const material=new T.MeshStandardMaterial({map,alphaTest:.5,normalMap:normal,roughnessMap:rough,metalnessMap:rough});
    if(mode==='differentUV')normal.offset.x=.25;
    if(mode==='shared'||mode==='alias'){
      const other=material.clone();other.normalMap=null;other.alphaTest=0;
      if(mode==='alias'){other.map=map.clone();other.roughnessMap=other.metalnessMap=rough.clone();}
      scene.add(new T.Mesh(geometry,other));
    }
    scene.add(new T.Mesh(geometry,material));
    const bridge=await createGpuThreeScene(d,scene,{three:T,textureTransforms:true,texture:{visualConditioning:mode!=='parity'}});
    try{
      const expected=mode==='enhanced'?[[255,0,0,128],[14,255,32,255]]:mode==='differentUV'?[[255,0,0,128]]:[];
      assert.deepEqual(d.textureWrites.filter(w=>w.destination.mipLevel===1).map(w=>[...w.pixels]),expected,mode);
      assert.equal(bridge.diagnostics.textures.conditionedUploads,expected.length);
      assert.deepEqual([...rough.image.data.slice(0,4)],[14,22,32,255]);
      if(mode==='enhanced'){
        const passes=d.mipPasses.length;
        normal.offset.x=.25;await bridge.prepare();
        assert.equal(d.mipPasses.length,passes+1,'changed UV pairing invalidates the roughness mips');
        normal.offset.x=0;normal.needsUpdate=true;rough.needsUpdate=true;await bridge.prepare();
        assert.equal(bridge.diagnostics.textures.conditionedUploads,3);
        normal.needsUpdate=true;await bridge.prepare();
        assert.equal(d.mipPasses.length,passes+4,'a new normal upload invalidates the earlier roughness result');
        const accepted=d.textureWrites.at(-1).destination.texture;
        assert.equal(d.mipPasses.at(-1).groups.get(0).entries[2].resource.texture,accepted);
        assert.equal(bridge.diagnostics.textures.conditionedUploads,4);
        const before=d.textureWrites.length;
        normal.image.data.fill(255); // CPU-only normal edit cannot feed a later roughness mip
        map.image.data.fill(0);map.addUpdateRange(4,4);map.needsUpdate=true;
        rough.needsUpdate=true;await bridge.prepare();
        assert.equal(d.textureWrites.length,before+2,'partial map and roughness-only update use GPU downsampling');
        assert.equal(bridge.diagnostics.textures.conditionedUploads,5);
        assert.equal(d.mipPasses.at(-1).groups.get(0).entries[2].resource.texture,accepted);
        const stable=d.mipPasses.length;
        await bridge.prepare();
        assert.equal(d.mipPasses.length,stable,'no repeated downsampling on an unchanged frame');
        assert.deepEqual([...d.textureWrites[0].destination.texture.levels[0].slice(0,4)],[255,0,0,255]);
      }
    }finally{bridge.dispose();}
  }
});

test('typed pairs use the queued bytes in either order with callbacks and base-only normals',()=>{
  for(const rg of [false,true])
  for(const baseOnly of [false,true])for(const reverse of [false,true])for(const callbacks of [false,true]){
    const d=textureDevice(),normal=make(4,2,rg?T.RGFormat:T.RGBAFormat),rough=make(4,2);
    const batch=reverse?[rough,normal]:[normal,rough];
    for(const t of batch){
      if(t===normal&&baseOnly)continue;
      t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
    }
    for(let i=0;i<8;i++){
      if(rg)normal.image.data.set(i%2?[51,127]:[204,128],2*i);
      else normal.image.data.set(i%2?[95,127,250,255]:[160,128,250,255],4*i);
      rough.image.data.set([i*24,40,219-i,255],4*i);
    }
    const hints=new Map([[normal,{kind:'normal'}],[rough,{kind:'toksvig-roughness',normalTexture:normal}]]);
    const p=pool(d,{visualConditioning:true,conditioningHints:hints}),seen=[];
    const expected=rg?generateKaiserMipChain(rough.image,{isSrgb:false,wrapX:false,wrapY:false}):
      foldToksvigNormalVarianceMips(normal.image,rough.image,{wrapX:false,wrapY:false,directional:true});
    if(rg)for(const mip of expected.slice(1))for(let i=1;i<mip.data.length;i+=4)mip.data[i]=152;
    if(callbacks)for(const t of batch)t.onUpdate=()=>{
      seen.push(t);
      if(t===rough&&reverse)assert.equal(d.mipPasses.length,2,'ordinary chain precedes callback');
      t.image.data.fill(0);
    };
    try{
      p.prepare(batch);p.update(batch);
      assert.deepEqual(seen,callbacks?batch:[]);
      assert.equal(p.diagnostics.conditionedUploads,1);
      assert.equal(d.mipPasses.length,(baseOnly?0:2)+(callbacks&&reverse?2:0));
      assert.deepEqual(d.textureWrites.filter(w=>w.destination.mipLevel>0).map(w=>w.pixels),
        expected.slice(1).map(m=>m.data));
    }finally{p.dispose();}
  }
});

test('verified identical normal uploads retain ordinary mips but still write the base and notify',()=>{
  for(const webglVersioning of [false,true])for(const rg of [true,false])for(const enhanced of [false,true]){
    const d=textureDevice(),n=make(5,4,rg?T.RGFormat:T.RGBAFormat),r=make(5,4);
    const row=rg?10:20,pitch=rg?16:24;
    n.unpackAlignment=8;n.flipY=r.flipY=true;
    n.image.data=new Uint8Array(pitch*4).fill(128);
    for(const t of [n,r]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n}]]);
    const p=pool(d,{webglVersioning,visualConditioning:enhanced,conditioningHints:hints});
    try{
      p.prepare([n,r]);
      let calls=0;
      n.onUpdate=()=>calls++;
      const before=p.diagnostics;
      n.image.data[row]=7; // Row padding is outside the sampled texture.
      n.needsUpdate=true;p.update([r,n]);
      assert.equal(p.diagnostics.mipPasses-before.mipPasses,enhanced?0:2);
      assert.equal(p.diagnostics.writeCalls-before.writeCalls,1);
      assert.equal(p.binding(n).sourceVersion,n.source.version);
      assert.equal(calls,1);
      const same=p.diagnostics;
      n.image.data[3*pitch+row-(rg?1:2)]=7; // Last direction component, Y or Z.
      n.needsUpdate=true;p.update([n,r]);
      assert.equal(p.diagnostics.mipPasses-same.mipPasses,2,'a visible edit must reduce the normal again');
      assert.equal(p.diagnostics.writeCalls-same.writeCalls,enhanced?3:1);
      assert.equal(calls,2);
      if(!rg){
        const direction=p.diagnostics;
        n.image.data[3*pitch+row-1]=7;
        n.needsUpdate=true;p.update([r,n]);
        assert.equal(p.diagnostics.mipPasses-direction.mipPasses,2,'normal alpha has ordinary mips');
        assert.equal(p.diagnostics.writeCalls-direction.writeCalls,1,'normal alpha leaves roughness intact');
        assert.equal(p.nativeTexture(n).levels[0][row-1],7);
        assert.equal(calls,3);
      }
    }finally{p.dispose();}
  }
});

test('typed single-map updates keep the accepted Kaiser pair across callbacks and material edits',()=>{
  for(const webglVersioning of [false,true])for(const reverse of [false,true]){
    const d=textureDevice(),n=make(8,8,T.RGFormat),r=make(8,8);
    const batch=reverse?[r,n]:[n,r];
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    for(let i=0;i<64;i++){
      n.image.data.set(i<32?(i%2?[191,128]:[64,127]):(i%2?[128,191]:[127,64]),i*2);
      r.image.data.set([76,40,193,255],i*4);
    }
    const hint={kind:'toksvig-roughness',normalTexture:n};
    const hints=new Map([[n,{kind:'normal'}],[r,hint]]);
    const p=pool(d,{webglVersioning,visualConditioning:true,conditioningHints:hints});
    try{
      p.prepare(batch);
      const binding=p.binding(r),tail=()=>[...p.nativeTexture(r).levels[3]];
      assert.deepEqual(tail(),[76,190,193,255]);
      const cold=p.diagnostics;
      r.needsUpdate=n.needsUpdate=true;p.update(batch);
      assert.equal(p.diagnostics.writeCalls,cold.writeCalls+2,'identical pair rewrites only its bases in either order');
      assert.equal(p.diagnostics.mipPasses,cold.mipPasses);
      assert.deepEqual(tail(),[76,190,193,255]);
      if(reverse){
        r.onUpdate=()=>assert.equal(binding.roughnessMode,0,'intermediate levels are ordinary before callbacks');
        r.needsUpdate=n.needsUpdate=true;p.update(batch);
        assert.equal(binding.roughnessMode,1);
        assert.deepEqual(tail(),[76,190,193,255]);
      }
      const events=[];
      n.onUpdate=()=>{events.push(n);n.image.data.fill(128);};
      r.onUpdate=()=>{events.push(r);r.image.data.fill(0);};
      const before=p.diagnostics;
      for(const t of [n,r]){t.needsUpdate=true;p.update(batch);}
      assert.deepEqual(events,[n,r]);
      assert.equal(p.diagnostics.writeCalls,before.writeCalls+2,'only the two requested bases');
      assert.equal(p.diagnostics.mipPasses,before.mipPasses);
      assert.deepEqual(tail(),[76,190,193,255]);
      // The latest normal is still crossed. The callback's flat pixels
      // cannot affect a new roughness upload, even in a separate batch.
      for(let i=0;i<64;i++)r.image.data.set([23,40,174,255],4*i);
      r.needsUpdate=true;p.update([r]);
      assert.deepEqual(tail(),[23,190,174,255]);
      hint.separateVariance=true;
      p.update(batch);
      assert.equal(binding.roughnessMode,2,'a new alpha request uses the accepted opaque pixels');
      assert.deepEqual(tail(),[23,40,174,65]);
      hint.separateVariance=false;p.update(batch);
      assert.deepEqual(tail(),[23,190,174,255]);
      hint.separateVariance=true;
      for(let i=0;i<64;i++)r.image.data.set([23,40,174,255],4*i);
      r.needsUpdate=true;p.update(batch);
      assert.equal(binding.roughnessMode,2);
      assert.deepEqual(tail(),[23,40,174,65]);
      n.needsUpdate=true;p.update([n]);p.update([r]);
      assert.deepEqual(tail(),[23,40,174,255],'only the accepted normal changed');
      n.offset.x=.25;p.update(batch);
      assert.equal(binding.roughnessMode,0);
      n.offset.x=0;p.update(batch);
      assert.equal(binding.roughnessMode,2);
      assert.deepEqual(tail(),[23,40,174,255]);
      const stable=p.diagnostics;p.update(batch);assert.deepEqual(p.diagnostics,stable);
      hint.separateVariance=false;
      for(let i=0;i<64;i++)r.image.data.set([23,40,174,99],4*i);
      r.needsUpdate=true;p.update(batch);
      r.image.data.fill(255);
      hint.separateVariance=true;p.update(batch);
      assert.equal(binding.roughnessMode,1,'pending opaque pixels cannot replace accepted alpha');
      assert.deepEqual(tail(),[23,40,174,99]);
      p.writeTexture(n,texture=>d.queue.writeTexture({texture},new Uint8Array(128),{bytesPerRow:16},[8,8,1]));
      p.update(batch);
      assert.equal(binding.roughnessMode,0,'a native write drops the saved normal');
      r.needsUpdate=true;p.update(batch);
      assert.equal(binding.roughnessMode,0);
    }finally{p.dispose();}
  }
});

test('accepted typed pixels share one budget per owner and retire with their residency',()=>{
  const d=textureDevice(),hints=new Map(),normal=()=>make(8,8,T.RGFormat);
  function packed(n){
    const r=make(8,8);
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    hints.set(n,{kind:'normal'});hints.set(r,{kind:'toksvig-roughness',normalTexture:n});
    return r;
  }
  const n=normal(),a=packed(n),b=packed(n),m=normal(),c=packed(m);
  // Two roughness bases plus one shared RG normal fit exactly.
  const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes:8*(4+4+2)*64});
  const refresh=(r,n,passes)=>{
    const before=p.diagnostics.mipPasses;
    r.needsUpdate=true;p.update([r,n]);
    assert.equal(p.diagnostics.mipPasses-before,passes);
  };
  try{
    p.prepare([a,n,b]);
    for(const r of [a,b,a,b])refresh(r,n,0);
    p.prepare([m,c]);refresh(c,m,3);
    a.dispose();
    // A shared normal still has to stay charged while b uses it.
    m.needsUpdate=c.needsUpdate=true;p.update([m,c]);refresh(c,m,3);
    p.writeTexture(n,t=>d.queue.writeTexture({texture:t},new Uint8Array(128),{bytesPerRow:16},[8,8,1]));
    m.needsUpdate=c.needsUpdate=true;p.update([c,m]);refresh(c,m,0);
    p.update([n,b]);assert.equal(p.binding(b).roughnessMode,0);
  }finally{p.dispose();}
});

test('large pair recovery respects the shared byte limit and yields to accepted bases',()=>{
  const side=129,base=side*side*6;
  let tail=0;
  for(let w=side>>1;w;w>>=1)tail+=w*w*4;
  for(const spare of [tail-1,tail]){
    const d=textureDevice(),hints=new Map();
    const pair=size=>{
      const n=make(size,size,T.RGFormat),r=make(size,size);
      r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
      hints.set(n,{kind:'normal'});hints.set(r,{kind:'toksvig-roughness',normalTexture:n});
      return [n,r];
    };
    const [n,r]=pair(side),[m,s]=pair(8);
    const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes:8*(base+spare)});
    const restore=exact=>{
      n.offset.x=.25;p.update([n,r]);
      assert.equal(p.binding(r).roughnessMode,0);
      const before=p.diagnostics;
      n.offset.x=0;p.update([r,n]);
      assert.equal(p.binding(r).roughnessMode,1);
      assert.equal(p.diagnostics.writeCalls-before.writeCalls,exact?7:0);
      assert.equal(p.diagnostics.mipPasses-before.mipPasses,exact?0:7);
    };
    try{
      p.prepare([r,n]);
      restore(spare===tail);
      p.prepare([m,s]);
      const before=p.diagnostics;
      s.needsUpdate=r.needsUpdate=true;p.update([s,m,r,n]);
      assert.equal(p.diagnostics.writeCalls-before.writeCalls,2,'both bases remained eligible');
      assert.equal(p.diagnostics.mipPasses,before.mipPasses);
      restore(false);
    }finally{p.dispose();}
  }
});

test('retiring a shared normal releases its derived levels before an unrelated live chain',()=>{
  const side=129,tail=4*(4096+1024+256+64+16+4+1);
  for(const retire of ['edit','dispose','native']){
    const d=textureDevice(),hints=new Map();
    const pair=(size,n=make(size,size,T.RGFormat))=>{
      const r=make(size,size);
      r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
      hints.set(n,{kind:'normal'});hints.set(r,{kind:'toksvig-roughness',normalTexture:n});
      return [n,r];
    };
    const [a,b]=pair(side),[n,r]=pair(side),[,s]=pair(side,n);
    // Two RG bases, three RGBA bases and all three derived chains fit.
    // The next pair needs more than one chain's worth of space.
    const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes:8*(16*side*side+3*tail)});
    try{
      p.prepare([a,b,n,r,s]);
      n.needsUpdate=true;p.update([n,r,s]);
      n.offset.x=.5;p.update([n,r,s]);n.offset.x=0;
      const shared=p.diagnostics;
      p.update([n,r,s]);
      assert.equal(p.diagnostics.writeCalls-shared.writeCalls,14,'an identical normal retains both chains');
      if(retire==='edit'){n.image.data.fill(128);n.needsUpdate=true;p.update([n,r,s]);}
      else if(retire==='dispose')n.dispose();
      else p.writeTexture(n,t=>d.queue.writeTexture({texture:t},n.image.data,{bytesPerRow:side*2},[side,side,1]));
      p.prepare(pair(81));
      a.offset.x=.5;p.update([a,b]);a.offset.x=0;
      const before=p.diagnostics;
      p.update([a,b]);
      assert.equal(p.diagnostics.writeCalls-before.writeCalls,7,retire);
      assert.equal(p.diagnostics.mipPasses,before.mipPasses);
    }finally{p.dispose();}
  }
});

test('single-map edits refresh the saved comparison even while pairing is paused',()=>{
  for(const side of [8,129])for(const paused of [false,true]){
    const d=textureDevice(),n=make(side,side,T.RGFormat),r=make(side,side);
    for(const t of [n,r]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
    r.image.data.fill(255);
    const pair={kind:'toksvig-roughness',normalTexture:n,separateVariance:true};
    const hints=new Map([[n,{kind:'normal'}],[r,pair]]);
    const p=pool(d,{visualConditioning:true,conditioningHints:hints});
    try{
      p.prepare([n,r]);
      const binding=p.binding(r);
      for(const changed of [n,r]){
        if(paused)hints.clear();
        changed.image.data.fill(changed===n?128:37);
        changed.needsUpdate=true;p.update([n,r]);
        if(paused){
          assert.equal(binding.roughnessMode,0);
          hints.set(n,{kind:'normal'});hints.set(r,pair);p.update([r,n]);
        }
        assert.equal(binding.roughnessMode,changed===n?2:1);
        if(side===8)assert.deepEqual([...p.nativeTexture(r).levels.at(-1)],Array(4).fill(changed===n?255:37));
        const before=p.diagnostics;
        let calls=0;
        changed.onUpdate=()=>calls++;
        changed.needsUpdate=true;p.update([r,n]);
        assert.equal(calls,1);
        assert.equal(p.diagnostics.writeCalls-before.writeCalls,1);
        assert.equal(p.diagnostics.mipPasses,before.mipPasses);
      }
    }finally{p.dispose();}
  }
});

test('large packed edits touch only changed channels and consume normals only for folded green',()=>{
  const side=129;
  for(const separateVariance of [false,true])for(const repeatNormal of [false,true]){
    const d=textureDevice(),n=make(side,side),r=make(side,side);
    const data=r.image.data=new Uint8Array(side*side*4+1).subarray(1);
    data.fill(255);
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n,separateVariance}]]);
    // With only enough room for the bases, a deferred upload cannot
    // repair lost channels by writing a cached mip chain.
    const p=pool(d,{visualConditioning:true,conditioningHints:hints,
      ...(repeatNormal?{maxTextureBytes:8*side*side*8}:{})});
    try{
      p.prepare([n,r]);
      const binding=p.binding(r);
      for(let mask=1;mask<=(separateVariance?7:15);mask++){
        for(let c=0;c<4;c++)if(mask&(1<<c))data[data.length-4+c]^=31;
        const before=d.mipPasses.length;
        const writes=p.diagnostics.writeCalls;
        if(repeatNormal)n.needsUpdate=true;
        r.needsUpdate=true;p.update([r,n]);
        assert.equal(p.diagnostics.writeCalls-writes,repeatNormal?2:1);
        assert.equal(binding.roughnessMode,separateVariance?2:1);
        assert.equal(d.mipPasses.length-before,7);
        for(const pass of d.mipPasses.slice(before)){
          assert.equal(pass.pipeline.fragment.targets[0].writeMask,mask);
          assert.equal(pass.desc.colorAttachments[0].loadOp,mask===15?'clear':'load');
          assert.equal(pass.groups.get(0).entries.length,!separateVariance&&(mask&2)?3:2);
        }
      }
      // A new direction must still replace the derived channel after a
      // partial write. No authored color should be filtered a second time.
      n.image.data[0]^=127;n.needsUpdate=true;p.update([n,r]);
      assert.equal(d.mipPasses.at(-1).pipeline.fragment.targets[0].writeMask,separateVariance?8:2);
      if(separateVariance){
        for(const alpha of [63,255]){
          data[3]=alpha;r.needsUpdate=true;p.update([r,n]);
          assert.equal(binding.roughnessMode,alpha===255?2:1);
          assert.equal(d.mipPasses.at(-1).pipeline.fragment.targets[0].writeMask,10,'refresh green and alpha');
        }
      }
    }finally{p.dispose();}
  }
});

test('replaying edited packed levels rebuilds cumulative channels and samples normals only for folded green',()=>{
  const side=129,levels=7;
  for(const separateVariance of [false,true])for(const green of [false,true]){
    const d=textureDevice(),n=make(side,side,T.RGFormat),r=make(side,side);
    r.image.data.fill(255);r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n,separateVariance}]]);
    const p=pool(d,{visualConditioning:true,conditioningHints:hints});
    try{
      p.prepare([n,r]);
      const binding=p.binding(r),mode=separateVariance?2:1;
      r.image.data[0]=0;r.needsUpdate=true;p.update([r,n]);
      n.offset.x=1;p.update([n,r]);
      r.image.data[green?1:2]=0;r.needsUpdate=true;p.update([n,r]);
      assert.equal(binding.roughnessMode,0);
      for(const order of [[n,r],[r,n]]){
        const events=[];
        n.onUpdate=()=>events.push(n);
        // The normal can already be current when roughness is uploaded.
        r.onUpdate=()=>{events.push(r);assert.equal(binding.roughnessMode,order[0]===n?mode:0);};
        n.offset.x=0;
        const before=p.diagnostics;
        r.needsUpdate=n.needsUpdate=true;p.update(order);
        assert.deepEqual(events,order);
        assert.equal(binding.roughnessMode,mode);
        assert.equal(p.diagnostics.mipPasses-before.mipPasses,levels);
        assert.equal(p.diagnostics.writeCalls-before.writeCalls,levels+2);
        for(const pass of d.mipPasses.slice(-levels)){
          assert.equal(pass.pipeline.fragment.targets[0].writeMask,green?3:5);
          assert.equal(pass.groups.get(0).entries.length,green&&!separateVariance?3:2);
          assert.equal(pass.desc.colorAttachments[0].loadOp,'load');
        }
        const stable=p.diagnostics;p.update(order);assert.deepEqual(p.diagnostics,stable);
        n.offset.x=1;p.update(order);
      }
    }finally{p.dispose();}
  }
});

test('inactive uploads retain only matching typed pairs and never reuse another normal residency',()=>{
  for(const webglVersioning of [true,false])for(const side of [8,129]){
    const d=textureDevice(),n=make(side,side,T.RGFormat),r=make(side,side);
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    for(let i=3;i<r.image.data.length;i+=4)r.image.data[i]=255;
    const hint={kind:'toksvig-roughness',normalTexture:n,separateVariance:true};
    const hints=new Map([[n,{kind:'normal'}],[r,hint]]);
    const p=pool(d,{webglVersioning,visualConditioning:true,conditioningHints:hints});
    try{
      p.prepare([n,r]);
      const binding=p.binding(r),levels=p.nativeTexture(r).levels.slice(1).map(l=>l.slice());
      const calls=[];
      for(const t of [n,r])t.onUpdate=()=>calls.push(t);
      for(const batch of [[r,n],[n,r]]){
        const active=p.diagnostics;
        hints.clear();n.needsUpdate=r.needsUpdate=true;p.update(batch);
        assert.equal(binding.roughnessMode,0);
        assert.equal(p.diagnostics.mipPasses-active.mipPasses,levels.length,'leave the paired chain once');
        assert.deepEqual(calls.splice(0),batch);
        const paused=p.diagnostics;
        r.needsUpdate=true;p.update(batch);
        assert.equal(p.diagnostics.mipPasses,paused.mipPasses);
        assert.deepEqual(calls.splice(0),[r]);
        hints.set(n,{kind:'normal'});hints.set(r,hint);
        const before=p.diagnostics;
        p.update(batch);
        assert.equal(binding.roughnessMode,2);
        assert.equal(p.diagnostics.mipPasses,before.mipPasses);
        assert.equal(p.diagnostics.writeCalls-before.writeCalls,levels.length);
        assert.deepEqual(p.nativeTexture(r).levels.slice(1),levels);
      }
      hint.separateVariance=false;p.update([n,r]);
      assert.equal(binding.roughnessMode,1);
      hint.separateVariance=true;p.update([r,n]);
      assert.equal(binding.roughnessMode,2);
      n.dispose();n.image.data.fill(128);
      const before=p.diagnostics;
      p.prepare([n,r]);
      assert.equal(p.diagnostics.writeCalls-before.writeCalls,1,'no replay from a disposed normal');
      assert.equal(p.diagnostics.mipPasses-before.mipPasses,levels.length);
    }finally{p.dispose();}
  }
});

test('full GPU pool can fold an edited green from accepted bases until a partial write',()=>{
  const side=129,tail=4*(4096+1024+256+64+16+4+1);
  const d=textureDevice(),n=make(side,side,T.RGFormat),r=make(side,side),fill=make(512,512);
  n.image.data.fill(128);r.image.data.fill(0);
  r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
  const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n}]]);
  const maxTextureBytes=fill.image.data.byteLength+6*side*side+tail;
  const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes});
  try{
    p.prepare([n,r,fill]);
    const binding=p.binding(r),before=p.diagnostics;
    assert.equal(before.textureBytes,maxTextureBytes);
    // The pending alternating slopes would broaden roughness. Only the
    // green edit is uploaded, so the accepted directions are still flat.
    const pending=n.image.data,packed=r.image.data;
    for(let i=0;i<pending.length;i+=2)pending[i]=i&2?51:204;
    for(let i=1;i<packed.length;i+=4)packed[i]=40;
    r.needsUpdate=true;p.update([r,n]);
    assert.equal(binding.roughnessMode,1);
    assert.deepEqual([...p.nativeTexture(r).levels.at(-1)],[0,40,0,0]);
    assert.equal(p.diagnostics.allocations,before.allocations);
    assert.equal(p.diagnostics.mipPasses,before.mipPasses);
    packed.fill(255);
    r.addUpdateRange(0,4);r.needsUpdate=true;p.update([r,n]);
    assert.equal(binding.roughnessMode,0);
    assert.equal(p.diagnostics.mipPasses-before.mipPasses,7);
    assert.equal(p.diagnostics.writeCalls-before.writeCalls,9,'only the partial write follows the complete chain');
  }finally{p.dispose();}
});

test('single-level normals need only the intermediate levels during a roughness refresh',()=>{
  for(const channels of [2,4])for(const spare of [0,6*channels]){
    const d=textureDevice(),n=make(9,1,channels===2?T.RGFormat:T.RGBAFormat),r=make(9,1);
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n}]]);
    const resident=9*channels+(9+4+2+1)*4;
    const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes:resident+spare});
    try{
      p.prepare([n,r]);
      const binding=p.binding(r);
      assert.equal(binding.roughnessMode,1);
      assert.equal(d.textures.length,2,'no temporary GPU storage on the CPU path');
      r.needsUpdate=true;p.update([r,n]);
      assert.equal(binding.roughnessMode,spare?1:0);
      assert.equal(p.diagnostics.textureBytes,resident);
      assert.equal(d.textures.length,spare?3:2);
      assert.equal(d.mipPasses.length,3,'one pass per destination, including the temporary normals');
      if(spare){
        const [base,,tail]=d.textures;
        assert.deepEqual(tail.size,[4,1,1]);
        assert.equal(tail.mipLevelCount,2);
        assert.equal(tail.format,base.format);
        assert.equal(tail.destroyed,true);
        for(const [i,texture,level] of [[0,base,0],[1,tail,0],[2,tail,1]]){
          const view=d.mipPasses[i].groups.get(0).entries[2].resource;
          assert.equal(view.texture,texture);
          assert.equal(view.baseMipLevel,level);
          const pass=d.mipPasses[i];
          assert.equal(pass.desc.colorAttachments.length,i===2?1:2);
          assert.equal(pass.pipeline.fragment.targets.length,pass.desc.colorAttachments.length);
          if(i>0)assert.equal(view,d.mipPasses[i-1].desc.colorAttachments[1].view);
        }
      }
      const before=p.diagnostics;p.update([n,r]);
      assert.deepEqual(p.diagnostics,before,'no repeat allocation or mip work');
      if(spare){
        d.viewError=new Error('failed view');
        n.needsUpdate=true;
        assert.throws(()=>p.update([n,r]),/failed view/);
        assert.equal(d.textures.length,4);
        assert.ok(d.textures.every(t=>t.destroyed));
      }
    }finally{p.dispose();}
  }
});

test('uneven normal means respect the remaining budget and preserve public levels',()=>{
  for(const separateVariance of [false,true])for(const spare of [0,12,24,64]){
    const d=textureDevice(),n=make(20,1,T.RGFormat),r=make(20,1);
    for(const t of [n,r]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
    r.image.data.fill(255);
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n,separateVariance}]]);
    const bytes=(20+10+5+2+1)*6;
    const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes:bytes+spare});
    try{
      p.prepare([n,r]);
      if(separateVariance){
        r.image.data[1]=72;r.needsUpdate=true;p.update([r,n]);
        assert.equal(p.binding(r).roughnessMode,2);
        assert.equal(d.textures.length,2,'changing RGB needs no temporary normal chain');
        assert.equal(d.mipPasses.length,8);
        for(const pass of d.mipPasses.slice(4)){
          assert.equal(pass.groups.get(0).entries.length,2,'no normal sampling');
          assert.equal(pass.pipeline.fragment.targets[0].writeMask,7);
          assert.equal(pass.desc.colorAttachments[0].loadOp,'load');
        }
        // A different accepted normal invalidates the stored variance.
        // Upload it separately so the next reduction uses the GPU path.
        n.image.data[0]^=31;n.needsUpdate=true;p.update([n]);
      }
      const beforeRefresh=d.mipPasses.length;
      r.needsUpdate=true;p.update([r,n]);
      const passes=d.mipPasses.slice(beforeRefresh);
      assert.equal(passes.length,4);
      assert.equal(p.diagnostics.textureBytes,bytes);
      const start=separateVariance?3:2;
      const count=separateVariance?2:7;
      const temp=spare>=count*2;
      assert.equal(d.textures.length,temp?3:2);
      if(temp){
        const tail=d.textures[2];
        assert.equal(tail.destroyed,true);
        assert.equal(tail.mipLevelCount,4-start);
        assert.equal(tail.format,!separateVariance&&spare>=count*4?'rgba8unorm':'rg8unorm');
        assert.ok(tail.levels.reduce((s,data)=>s+data.byteLength,0)<=spare);
      }
      for(const [i,pass] of passes.entries()){
        const input=pass.groups.get(0).entries[2].resource;
        const fromTail=temp&&i>=start;
        assert.equal(input.texture,d.textures[fromTail?2:0]);
        assert.equal(input.baseMipLevel,fromTail?i-start:i);
        assert.equal(pass.desc.colorAttachments.length,temp&&i+1>=start&&i<3?2:1);
      }
      const before=p.diagnostics;p.update([r,n]);assert.deepEqual(p.diagnostics,before);
    }finally{p.dispose();}
  }
});

test('a rejected native write still invalidates pixels that may already have been submitted',()=>{
  const d=textureDevice(),n=make(8,8,T.RGFormat),r=make(8,8);
  r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
  const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n}]]);
  const p=pool(d,{visualConditioning:true,conditioningHints:hints});
  try{
    p.prepare([n,r]);
    const binding=p.binding(r),sentinel=new Error('after write');
    for(const t of [n,r]){
      assert.equal(binding.roughnessMode,1);
      assert.throws(()=>p.writeTexture(t,texture=>{
        const data=new Uint8Array(t.image.data.length);
        d.queue.writeTexture({texture},data,{bytesPerRow:data.length/8},[8,8,1]);
        if(t===n)throw sentinel;
        return Promise.resolve();
      }),error=>t===n?error===sentinel:error.code==='THREE_TEXTURE_OPTIONS');
      assert.equal(p.failed,false);
      assert.equal(p.nativeTexture(t).levels[0][0],0);
      p.update([n,r]);assert.equal(binding.roughnessMode,0);
      n.needsUpdate=r.needsUpdate=true;p.update([n,r]);
      assert.equal(binding.roughnessMode,1);
    }
  }finally{p.dispose();}
});

test('partial source writes and interrupted batches cannot publish stale roughness levels',()=>{
  const d=textureDevice(),n=make(),r=make();
  const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n}]]);
  const p=pool(d,{visualConditioning:true,conditioningHints:hints});
  for(const t of [n,r]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
  try{
    p.prepare([r]);
    assert.equal(d.mipPasses.length,1,'missing normal keeps ordinary chain');
    const stop=new Error('normal upload callback');
    n.onUpdate=()=>{throw stop;};
    r.needsUpdate=true;
    assert.throws(()=>p.prepare([r,n]),e=>e===stop);
    assert.equal(d.mipPasses.length,3,'both chains exist even after a callback exception');
    p.prepare([r,n]);
    assert.equal(p.diagnostics.conditionedUploads,1,'retry uses the acknowledged GPU normal');
    n.onUpdate=null;
    for(const changed of [n,r]){
      const count=p.diagnostics.conditionedUploads;
      changed.addUpdateRange(0,4);changed.needsUpdate=true;
      p.update([r,n]);p.update([r,n]);
      assert.equal(changed.updateRanges.length,0);
      assert.equal(p.diagnostics.conditionedUploads,count);
      assert.equal(d.mipPasses.at(-1).groups.get(0).entries.length,2,'ordinary mip after partial write');
      changed.needsUpdate=true;p.update([r,n]);
      assert.equal(p.diagnostics.conditionedUploads,count+1,'full upload restores the resident pair');
    }
  }finally{p.dispose();}
});

test('separable Kaiser rows keep the scalar filter bytes on odd, mixed-wrap and one-row levels', () => {
  const base={width:7,height:3,data:Uint8Array.from({length:84},(_,i)=>i*59+i*i)};
  // Reference from the per-pixel scalar kernel in db753847.
  const bytes=(isSrgb,wrapX,wrapY)=>generateKaiserMipChain(base,{
    isSrgb,wrapX,wrapY,alphaWeightedRgb:true,radius:2.5,
  }).slice(1).map(m=>[m.width,m.height,...m.data]);
  assert.deepEqual(bytes(true,false,true),[
    [3,1,151,186,107,153,162,149,146,109,111,151,176,107],[1,1,145,166,142,123],
  ]);
  assert.deepEqual(bytes(false,true,false),[
    [3,1,128,162,105,140,150,127,125,109,68,132,158,113],[1,1,116,142,128,121],
  ]);
});

test('recycled Kaiser rows retain the first and last taps across a tall odd image',()=>{
  const base={width:3,height:47,data:Uint8Array.from({length:564},(_,i)=>i*59+i*i)};
  // Full horizontal intermediate at 938cea0e, top, middle, bottom and final texel.
  for(const [wrapY,expected] of [
    [true,[163,107,160,127,120,203,149,123,121,196,118,167,146,158,153,129]],
    [false,[165,122,155,132,120,203,149,123,111,201,122,168,146,158,153,129]],
    ['mirror-repeat',[170,113,152,131,120,203,149,123,111,195,125,163,146,158,153,130]],
  ]){
    const mips=generateKaiserMipChain(base,{wrapX:false,wrapY,alphaWeightedRgb:true});
    const row=mips[1].data;
    assert.deepEqual([...row.slice(0,4),...row.slice(44,48),...row.slice(-4),...mips.at(-1).data],expected);
  }
});

test('bilinear cutout coverage includes repeat seams and clamped half texels', () => {
  const base = {width:8, height:8, data:Uint8Array.from({length:256}, (_,i) => (i >> 2)%8 < 3 ? 255 : 0)};
  for (const wrapX of [false, true]) {
    const error = bilinear => {
      const mip = generateCoveragePreservingAlphaMips(base, {shaderCutoff:true, wrapX, bilinear})[2];
      const a = mip.data[3], b = mip.data[7];
      let hits = 0;
      for (let i = 0; i < 4096; i++) {
        const x = (i + .5)/2048 - .5;
        const t = wrapX ? 1 - Math.abs(1 - Math.abs(x)) : Math.max(0, Math.min(1,x));
        if (a + (b-a)*t >= 127.5) hits++;
      }
      return Math.abs(hits/4096 - 3/8);
    };
    assert.ok(error(true) < .002 && error(false) > .01);
  }
});

test('mirrored Kaiser taps and cutout coverage match a reflected repeat tile',()=>{
  for(const [width,height] of [[8,4],[8,1],[1,8],[4,4]]){
    const data=Uint8Array.from({length:width*height*4},(_,i)=>(i*73+i*i*31+17)%256);
    for(const [mx,my] of [[true,false],[false,true],[true,true]]){
      const w=mx?width*2:width,h=my?height*2:height;
      const tile=new Uint8Array(w*h*4);
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        const i=4*((y<height?y:h-1-y)*width+(x<width?x:w-1-x));
        tile.set(data.subarray(i,i+4),4*(y*w+x));
      }
      for(const filter of [generateKaiserMipChain,generateCoveragePreservingAlphaMips]){
        const actual=filter({width,height,data},{shaderCutoff:true,
          wrapX:mx?'mirror-repeat':'repeat',wrapY:my?'mirror-repeat':'repeat'})[1];
        const ref=filter({width:w,height:h,data:tile},{shaderCutoff:true})[1];
        for(let y=0;y<actual.height;y++){
          const row=4*y*ref.width,n=4*actual.width;
          assert.deepEqual(actual.data.subarray(y*n,(y+1)*n),ref.data.subarray(row,row+n));
        }
      }
    }
  }
});

test('Kaiser overshoot preserves the foreground color along cutout edges',()=>{
  const width=7,height=9,foreground=[96,151,203];
  const data=Uint8Array.from(Array.from({length:width*height},(_,i)=>
    i%width%6<4&&Math.floor(i/width)%7<5?[...foreground,255]:[255,0,0,0]).flat());
  for(const wrapX of ['repeat','mirror-repeat','clamp-to-edge'])for(const isSrgb of [true,false]){
    const levels=generateCoveragePreservingAlphaMips({width,height,data},{
      wrapX,wrapY:'clamp-to-edge',isSrgb,shaderCutoff:true,
    });
    let visible=0;
    for(const mip of levels.slice(1))for(let i=0;i<mip.data.length;i+=4)if(mip.data[i+3]>=128){
      assert.deepEqual([...mip.data.subarray(i,i+3)],foreground);
      visible++;
    }
    assert.ok(visible>0);
  }
});

test('a fully visible low-cutoff mask retains its color even at negative Kaiser lobes',()=>{
  const data=Uint8Array.from(Array.from({length:5},(_,x)=>[96,151,203,x?1:255]).flat());
  for(const isSrgb of [true,false])for(const wrapX of ['clamp-to-edge','repeat','mirror-repeat']){
    const mips=generateCoveragePreservingAlphaMips({width:5,height:1,data},{
      isSrgb,wrapX,alphaTest:1/255,shaderCutoff:true,
    });
    assert.deepEqual(mips[0].data,data);
    for(const mip of mips.slice(1))for(let i=0;i<mip.data.length;i+=4){
      assert.deepEqual([...mip.data.subarray(i,i+3)],[96,151,203]);
      assert.ok(mip.data[i+3]>0);
    }
  }
});

test('offline and live alpha coverage agree on every normalized byte and its next float', () => {
  const ramp={width:256,height:1,data:Uint8Array.from({length:1024},(_,i)=>i>>2)};
  const alpha=new Float32Array(1),bits=new Uint32Array(alpha.buffer);
  for(let i=0;i<=255;i++){
    alpha[0]=i/255;
    assert.equal(measureAlphaCoverage(ramp,alpha[0]),(256-i)/256);
    if(i===255)break;
    bits[0]++;
    assert.equal(measureAlphaCoverage(ramp,alpha[0]),(255-i)/256);
  }
  for(const [alphaTest,below] of [[.75,191],[1,254],[.001,0]]){
    const mask={width:5,height:1,data:Uint8Array.from({length:20},(_,i)=>i===3?0:below)};
    for(const shaderCutoff of [false,true]){
      const levels=generateCoveragePreservingAlphaMips(mask,{alphaTest,shaderCutoff,wrapX:false});
      for(const level of levels){
        assert.equal(measureAlphaCoverage(level,alphaTest),0);
        for(let i=3;i<level.data.length;i+=4)assert.ok(level.data[i]<=below);
      }
    }
  }
});

test('Kaiser ringing cannot cut holes or add islands to a uniform cutout decision', () => {
  for (const wrapX of [false,true]) for (const visible of [false,true]) {
    const data = new Uint8Array(16*4);
    for (let x=0; x<16; x++) data[4*x+3] = visible ? (x<3 ? 128 : 255) : (x<1 ? 0 : 127);
    const mips = generateCoveragePreservingAlphaMips({width:16,height:1,data}, {shaderCutoff:true,wrapX});
    assert.deepEqual(mips[0].data, data);
    for (const mip of mips.slice(1)) for (let i=3; i<mip.data.length; i+=4)
      assert.equal(mip.data[i] >= 128, visible);
  }
});

test('cutout scaling reaches sparse highlights and tiny nonzero cutoffs', () => {
  const data = new Uint8Array(16*16*4);
  data[3] = 255;
  const mip = generateCoveragePreservingAlphaMips({width:16,height:16,data}, {shaderCutoff:true}).at(-2);
  // A single opaque texel at threshold 1/2 covers four identical bilinear
  // patches of area integral(1 - 0.5/x, x=0.5..1) in the source.
  const target = 4*(.5+.5*Math.log(.5))/(16*16);
  let hits = 0;
  const [a,b,c,d] = mip.data.filter((_,i)=>i%4===3);
  for (let y=0; y<256; y++) for (let x=0; x<256; x++) {
    const u=(x+.5)/256, v=(y+.5)/256;
    if ((a+(b-a)*u)*(1-v)+(c+(d-c)*u)*v >= 127.5) hits++;
  }
  assert.ok(Math.abs(hits/65536-target) < .001);
  const stripe = Uint8Array.from({length:8*4}, (_,i)=>i===3 ? 255 : 0);
  const last = generateCoveragePreservingAlphaMips({width:8,height:1,data:stripe}, {shaderCutoff:true,alphaTest:.001}).at(-1);
  assert.equal(last.data[3], 0, 'one passing texel in eight must round to hidden at 1x1');
});

test('cutout search resolves adjacent UNORM transitions around half scale', () => {
  const stripe = [214,156,158,249,253,246,196,9];
  const data = Uint8Array.from(stripe.flatMap(a=>[0,0,0,a]));
  const mip = generateCoveragePreservingAlphaMips({width:8,height:1,data}, {shaderCutoff:true,alphaTest:.25})[1];
  // Only the last texel is below the cutoff. Measure the two crossing
  // segments, including the seam, independently of the area integrator.
  const loss = a => {
    const low = a.at(-1);
    assert.ok(low < 63.75 && a.slice(0,-1).every(v=>v>=63.75));
    return (63.75-low)*(1/(a[0]-low)+1/(a.at(-2)-low))/a.length;
  };
  const result = mip.data.filter((_,i)=>i%4===3);
  assert.ok(Math.abs(loss(stripe)-loss(result)) < .003, String(result));
});

test('rotating a stripe preserves its bilinear silhouette through the 2x2 mip', () => {
  const width=128;
  const coverage=horizontal=>{
    const data=new Uint8Array(width*width*4);
    for(let i=0;i<width*width;i++)
      if((horizontal ? Math.floor(i/width) : i%width)<33)data[4*i+3]=255;
    const mip=generateCoveragePreservingAlphaMips({width,height:width,data},{shaderCutoff:true}).at(-2);
    const a=mip.data[3],b=mip.data[horizontal?11:7];
    return (a-127.5)/(a-b);
  };
  const x=coverage(false),y=coverage(true);
  assert.ok(Math.abs(x-33/128)<.001 && Math.abs(y-33/128)<.001, JSON.stringify({x,y}));
});

test('a central normal splits evenly across fractional footprints on either axis',()=>{
  for(const [width,height] of [[5,1],[1,5],[5,5],[5,3],[3,5]]){
    const size=width*height;
    const normal={width,height,channels:2,data:Uint8Array.from(Array(size).fill([51,127]).flat())};
    normal.data.set([204,128],size-1);
    const rough={width,height,data:Uint8Array.from(Array(size).fill([76,40,193,255]).flat())};
    for(const separateVariance of [false,true]){
      const mips=foldToksvigNormalVarianceMips(normal,rough,{directional:true,separateVariance});
      const tail=mips.at(-1).data;
      if(size===5)assert.deepEqual([...tail],separateVariance?[76,40,193,124]:[76,131,193,255]);
      for(let i=0;i<mips[1].data.length;i+=4)assert.deepEqual(mips[1].data.slice(i,i+4),tail);
    }
  }
});

test('streamed normal rows integrate each destination footprint through the last 1D mip',()=>{
  for(const [nw,nh,width,height] of [[16,4,16,4],[4,16,4,16],[7,9,7,9],[9,7,9,7],[3,2,8,12],[3,9,12,4]]){
    const positive=(x,y)=>(x*3+y*7+x*y)%11<5;
    const data=Uint8Array.from(Array.from({length:nw*nh},(_,i)=>
      positive(i%nw,Math.floor(i/nw))?[204,128]:[51,127]).flat());
    const rough={width,height,data:Uint8Array.from(Array(width*height).fill([21,40,83,255]).flat())};
    const levels=foldToksvigNormalVarianceMips({width:nw,height:nh,channels:2,data},rough,{directional:true});
    const slope2=(153**2+1)/255**2;
    for(const {width:w,height:h,data:bytes} of levels.slice(1)){
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        // Sample an integer subdivision containing every source texel
        // boundary. Opposite slopes have common Z and one variance axis.
        let count=0;
        for(let j=0;j<nh;j++)for(let i=0;i<nw;i++)
          if(positive(Math.floor((x*nw+i)/w),Math.floor((y*nh+j)/h)))count++;
        const len=Math.sqrt(1-slope2+slope2*(2*count/(nw*nh)-1)**2);
        const expected=Math.round(255*foldToksvigRoughnessScalar(40/255,len,.25));
        assert.equal(bytes[4*(y*w+x)+1],expected,`${nw}x${nh} to ${w}x${h}, (${x},${y})`);
      }
    }
  }
});

test('normal moments retain rectangular and odd footprints and distinguish grooves from isotropic noise', () => {
  const x = [160,128,250,255], y = [128,160,250,255];
  const mirror = ([u,v,z,a]) => [255-u,255-v,z,a];
  for (const [width,height] of [[8,2],[5,3],[1,8]]) {
    const image = pixels => ({width,height,data:Uint8Array.from(Array.from({length:width*height},
      (_,i) => pixels[i%pixels.length]).flat())});
    const rough = image([[31,40,52,255]]);
    const calc = (pixels, directional) => foldToksvigNormalVarianceMips(image(pixels),rough,{directional}).at(-1).data;
    const axial = [x,mirror(x)], noise = [...axial,y,mirror(y)];
    const scalar = calc(axial,false), groove = calc(axial,true);
    const residual = width*height%2 ? 1/(width*height) : 0;
    const len = Math.hypot(65*residual,residual,245)/Math.hypot(65,1,245);
    assert.equal(scalar[1],Math.round(255*foldToksvigRoughnessScalar(40/255,len)));
    assert.deepEqual([...calc([x],true)],[31,40,52,255]);
    assert.ok(groove[1] < calc(noise,true)[1] && groove[1] > 40);
    assert.equal(groove[1],calc([y,mirror(y)],true)[1]);
  }
});

test('live alpha coverage follows the first visible UNORM8 texel across cutoff changes',async()=>{
  const d=textureDevice(),scene=new T.Scene(),map=make();
  map.generateMipmaps=true;map.minFilter=T.LinearMipmapLinearFilter;
  const material=new T.MeshBasicMaterial({map,alphaTest:.55});
  scene.add(new T.Mesh(new T.PlaneGeometry(),material));
  const setAlpha=values=>map.image.data.set(values.flatMap(a=>[255,0,0,a]));
  setAlpha([140,140,140,148]);
  const bridge=await createGpuThreeScene(d,scene,{three:T,texture:{visualConditioning:true}});
  try{
    const mipAlpha=()=>{
      const last=d.textureWrites.at(-1);
      assert.equal(last.destination.mipLevel,1);
      return last.pixels[3];
    };
    assert.ok(mipAlpha()<141,'one visible texel out of four rounds to zero at 1x1');
    material.alphaTest=140/255;map.needsUpdate=true;await bridge.prepare();
    assert.equal(mipAlpha(),142,'texels exactly at the cutoff stay visible');
    material.alphaTest=.999;setAlpha([250,255,255,255]);map.needsUpdate=true;await bridge.prepare();
    assert.equal(mipAlpha(),255,'only opaque texels pass a cutoff above 254/255');
    assert.equal(bridge.diagnostics.textures.conditionedUploads,3);
    const other=new T.Mesh(new T.PlaneGeometry(),new T.MeshBasicMaterial({map}));
    scene.add(other);await bridge.prepare();
    assert.equal(d.mipPasses.length,1,'new shared use falls back to ordinary GPU filtering');
    assert.equal(bridge.diagnostics.textures.uploads,3);
    scene.remove(other);map.needsUpdate=true;await bridge.prepare();
    assert.equal(bridge.diagnostics.textures.conditionedUploads,4,'a removed conflict no longer blocks conditioning');
  }finally{bridge.dispose();}
});

test('live masks use accepted pixels across conflicts and retire them on partial writes',()=>{
  const d=textureDevice(),map=make(),hints=new Map(),cut={kind:'alpha-cutout',alphaTest:.5};
  const p=pool(d,{visualConditioning:true,conditioningHints:hints,cutoutSources:new Set([map.source])});
  map.generateMipmaps=true;map.minFilter=T.LinearMipmapLinearFilter;
  map.image.data.set([255,0,0,140,0,255,0,0,255,0,0,140,255,0,0,140]);
  let calls=0;
  map.onUpdate=()=>{calls++;map.image.data.fill(255);};
  try{
    p.prepare([map]);
    hints.set(map,cut);p.update([map]);
    assert.deepEqual([...d.textureWrites.at(-1).pixels],[255,0,0,158]);
    hints.set(map,{...cut,alphaTest:.3});p.update([map]);
    assert.deepEqual([...d.textureWrites.at(-1).pixels],[255,0,0,105]);
    const writes=d.textureWrites.length;
    p.update([map]);
    assert.equal(d.textureWrites.length,writes);
    assert.equal(calls,1);
    map.addUpdateRange(0,4);map.needsUpdate=true;p.update([map]);
    hints.set(map,cut);p.update([map]);
    assert.equal(calls,2);
    assert.equal(d.textureWrites.length,writes+1,'only the partial base update is permitted');
    assert.equal(d.mipPasses.length,2);
  }finally{p.dispose();}
});

test('identical mask reuploads honor callbacks and retire large chains within the owner allowance',()=>{
  const d=textureDevice(),hints=new Map(),side=129;
  const create=()=>{
    const t=make(side,side);
    t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
    hints.set(t,{kind:'alpha-cutout',alphaTest:.5});
    return t;
  };
  const a=create(),b=create();
  let bytes=0;
  for(let w=side;w;w>>=1)bytes+=4*w*w;
  const p=pool(d,{visualConditioning:true,conditioningHints:hints,maxTextureBytes:bytes*8});
  let calls=0;
  a.onUpdate=()=>calls++;
  const refresh=(t,expected)=>{
    const before=p.diagnostics.writeCalls;
    t.needsUpdate=true;p.update([t]);
    assert.equal(p.diagnostics.writeCalls-before,expected);
  };
  try{
    p.prepare([a,b]);
    refresh(a,1);refresh(a,1);assert.equal(calls,3);
    const cut=hints.get(a);
    const active=p.diagnostics;
    hints.delete(a);refresh(a,1);
    assert.equal(p.diagnostics.mipPasses-active.mipPasses,7,'ordinary levels replace the cutout');
    refresh(a,1);
    assert.equal(p.diagnostics.mipPasses-active.mipPasses,7,'ordinary levels are already current');
    const before=p.diagnostics;
    hints.set(a,cut);p.update([a]);
    assert.equal(p.diagnostics.writeCalls-before.writeCalls,7,'restore the original cutout after an ordinary upload');
    assert.equal(p.diagnostics.mipPasses,before.mipPasses);
    refresh(b,8);
    a.image.data[a.image.data.length-1]^=1;refresh(a,8);
    refresh(a,1);refresh(b,8);
    a.addUpdateRange(0,4);refresh(a,1);
    refresh(b,8);refresh(b,1);
  }finally{p.dispose();}
});

test('cloned cutouts share one filtered chain until any consumer disagrees',async()=>{
  for(const reverse of [false,true])for(const webgl of [false,true]){
    const d=textureDevice(),scene=new T.Scene(),geometry=new T.PlaneGeometry(),map=make();
    map.generateMipmaps=true;map.minFilter=T.LinearMipmapLinearFilter;
    map.image.data.set([255,0,0,140,0,255,0,0,255,0,0,140,255,0,0,140]);
    const maps=[map,map.clone(),map.clone()];
    maps[1].offset.x=.25;maps[2].repeat.y=4;
    const leaves=[...maps,maps[1]].map(map=>new T.Mesh(geometry,new T.MeshBasicMaterial({map,alphaTest:.5})));
    const other=leaves.at(-1).material;
    scene.add(...(reverse?leaves.reverse():leaves));
    const bridge=await createGpuThreeScene(d,scene,{three:T,texture:{visualConditioning:true},
      program:webgl?{setLights(){},shaderLibMaterial:()=>false}:null});
    try{
      const counts=()=>[bridge.diagnostics.textures.resources,d.textureWrites.length,d.mipPasses.length];
      assert.deepEqual(counts(),[1,2,0]);
      map.image.data.fill(0);
      for(const cutoff of [.3,0,.3]){
        other.alphaTest=cutoff;await bridge.prepare();
        assert.deepEqual(counts(),[1,2,1]);
      }
      other.alphaTest=.5;await bridge.prepare();await bridge.prepare();
      assert.deepEqual(counts(),[1,3,1]);
      assert.deepEqual([...d.textures[0].levels[1]],[255,0,0,158]);
    }finally{bridge.dispose();}
  }
});

test('WebGL keeps conflicting consumers on the same accepted source until upload',async()=>{
  for(const reverse of [false,true]){
    const d=textureDevice(),scene=new T.Scene(),map=make();
    map.generateMipmaps=true;map.minFilter=T.LinearMipmapLinearFilter;
    map.image.data.set([255,0,0,140,0,255,0,0,255,0,0,140,255,0,0,140]);
    const alias=map.clone(),geometry=new T.PlaneGeometry();
    const leaf=new T.Mesh(geometry,new T.MeshBasicMaterial({map,alphaTest:.5}));
    const solid=new T.Mesh(geometry,new T.MeshBasicMaterial({map:alias}));
    scene.add(...(reverse?[solid,leaf]:[leaf,solid]));
    const bridge=await createGpuThreeScene(d,scene,{three:T,texture:{visualConditioning:true},
      program:{setLights(){},shaderLibMaterial:()=>false}});
    try{
      const before=bridge.diagnostics.textures;
      assert.equal(before.resources,1);
      assert.equal(before.conditionedUploads,0);
      map.image.data.fill(0);
      alias.source=new T.TextureSource({width:2,height:2,data:new Uint8Array(16).fill(255)});
      await bridge.prepare();
      assert.deepEqual(bridge.diagnostics.textures,before);
      alias.needsUpdate=true;await bridge.prepare();
      assert.equal(bridge.diagnostics.textures.resources,2);
      assert.deepEqual([...d.textures[0].levels[1]],[255,0,0,158]);
      const updated=bridge.diagnostics.textures;await bridge.prepare();
      assert.deepEqual(bridge.diagnostics.textures,updated);
    }finally{bridge.dispose();}
  }
});

test('WebGL conditions from accepted wrap modes while UV transforms remain live',()=>{
  for(const reverse of [false,true])for(const match of [false,true]){
    const d=textureDevice(),n=make(2,2,T.RGFormat),r=make(),batch=reverse?[r,n]:[n,r];
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n,separateVariance:true}]]);
    const p=pool(d,{webglVersioning:true,visualConditioning:true,conditioningHints:hints});
    n.wrapS=match?T.ClampToEdgeWrapping:T.MirroredRepeatWrapping;
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;r.image.data.fill(255);
    n.onUpdate=()=>{n.wrapS=match?T.MirroredRepeatWrapping:T.ClampToEdgeWrapping;};
    try{
      p.prepare(batch);n.onUpdate=null;
      const binding=p.binding(r),before=p.diagnostics;
      assert.equal(binding.roughnessMode,match?2:0);
      assert.equal(p.binding(n).samplerDescriptor.addressModeU,match?'clamp-to-edge':'mirror-repeat');
      n.source=new T.TextureSource({...n.image,data:n.image.data.slice()});
      p.update(batch);
      assert.deepEqual(p.diagnostics,before);
      n.needsUpdate=true;p.prepare(batch);
      assert.equal(binding.roughnessMode,match?0:2);
      n.offset.x=.25;p.update(batch);
      assert.equal(binding.roughnessMode,0);
      n.offset.x=0;p.update(batch);
      assert.equal(binding.roughnessMode,match?0:2);
    }finally{p.dispose();}
  }
});

test('padded cutouts use only the active texels for color and coverage',()=>{
  const d=textureDevice(),map=make(1,2),cut={kind:'alpha-cutout',alphaTest:.5};
  map.unpackAlignment=8;map.image.data=Uint8Array.of(255,0,0,255,9,9,9,9,0,255,0,0);
  map.generateMipmaps=true;map.minFilter=T.LinearMipmapLinearFilter;
  const p=pool(d,{visualConditioning:true,conditioningHints:new Map([[map,cut]])});
  try{
    p.prepare([map]);
    assert.equal(p.diagnostics.conditionedUploads,1);
    assert.deepEqual([...d.textures[0].levels[0]],[255,0,0,255,0,255,0,0]);
    assert.deepEqual([...d.textures[0].levels[1]],[255,0,0,128]);
    p.update([map]);
    assert.equal(d.mipPasses.length,0);
    assert.deepEqual(d.textureWrites.map(w=>w.destination.mipLevel),[0,1]);
  }finally{p.dispose();}
});

test('Studio excludes padding, view offsets and trailing storage from packed variance',()=>{
  for(const reverse of [false,true])for(const flipY of [false,true]){
    const d=textureDevice(),n=make(1,2,T.RGFormat),r=make(1,2);
    const batch=reverse?[r,n]:[n,r];
    const hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n,separateVariance:true}]]);
    const p=pool(d,{visualConditioning:true,conditioningHints:hints});
    n.image.data=Uint8Array.of(1,204,128,0,0,51,127).subarray(1);
    n.unpackAlignment=4;
    const pixel=[76,40,193,255];
    r.image.data=Uint8Array.of(7,...pixel,0,0,0,0,...pixel,0,0,0,0).subarray(1);
    r.unpackAlignment=8;
    n.flipY=r.flipY=flipY;
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    try{
      p.prepare(batch);
      assert.equal(p.binding(r).roughnessMode,2);
      assert.deepEqual([...p.nativeTexture(n).levels[0]],flipY?[51,127,204,128]:[204,128,51,127]);
      assert.deepEqual([...p.nativeTexture(r).levels[0]],[...pixel,...pixel]);
      assert.deepEqual([...p.nativeTexture(r).levels[1]],[76,40,193,103]);
      assert.equal(d.mipPasses.length,0);
      r.needsUpdate=true;p.update(batch);
      assert.equal(p.binding(r).roughnessMode,2);
      assert.equal(d.mipPasses.length,1);
    }finally{p.dispose();}
  }
});

test('roughness mips follow normal strength without rereading either source',async()=>{
  const d=textureDevice(),scene=new T.Scene(),normal=make(),rough=make();
  for(const t of [normal,rough]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
  normal.image.data.set([255,128,140,255,0,127,140,255,0,127,140,255,255,128,140,255]);
  rough.image.data.fill(34);
  const m=new T.MeshStandardMaterial({normalMap:normal,roughnessMap:rough,metalnessMap:rough});
  scene.add(new T.Mesh(new T.PlaneGeometry(),m));
  const bridge=await createGpuThreeScene(d,scene,{three:T,texture:{visualConditioning:true}});
  try{
    assert.equal(d.textureWrites.at(-1).pixels[1],255);
    const writes=d.textureWrites.length,passes=d.mipPasses.length;
    m.normalScale.set(1,-1);await bridge.prepare();
    assert.equal(d.mipPasses.length,passes,'axis reflection preserves variance');
    normal.image.data.fill(0);rough.image.data.fill(0);m.normalScale.set(0,0);
    await bridge.prepare();await bridge.prepare();
    assert.equal(d.mipPasses.length,passes+1);
    assert.equal(d.textureWrites.length,writes);
    m.normalScale.set(.25,1);normal.needsUpdate=true;rough.needsUpdate=true;await bridge.prepare();
    assert.equal(bridge.diagnostics.textures.conditionedUploads,1,'non-unit strength uses ordinary mips');
  }finally{bridge.dispose();}
});

test('a single-level normal can become eligible after its upload',async()=>{
  const d=textureDevice(),scene=new T.Scene(),normal=make(),rough=make();
  rough.generateMipmaps=true;rough.minFilter=T.LinearMipmapLinearFilter;
  const m=new T.MeshStandardMaterial({normalMap:normal,roughnessMap:rough,metalnessMap:rough,normalScale:new T.Vector2(0,0)});
  scene.add(new T.Mesh(new T.PlaneGeometry(),m));
  const bridge=await createGpuThreeScene(d,scene,{three:T,texture:{visualConditioning:true}});
  try{
    const writes=d.textureWrites.length;
    assert.equal(bridge.diagnostics.textures.conditionedUploads,0);
    normal.image.data.fill(0);m.normalScale.set(1,1);
    await bridge.prepare();await bridge.prepare();
    assert.equal(bridge.diagnostics.textures.conditionedUploads,1);
    assert.equal(d.textureWrites.length,writes);
    assert.equal(d.textures.length,2,'2x2 only needs the normal base');
  }finally{bridge.dispose();}
});

test('cutout filtering skips vertex-modulated alpha and levels hidden by a nonmip sampler',async()=>{
  const d=textureDevice(),scene=new T.Scene(),map=make(),g=new T.PlaneGeometry();
  map.generateMipmaps=true;map.minFilter=T.LinearMipmapLinearFilter;
  g.setAttribute('color',new T.Float32BufferAttribute(Array(16).fill(.5),4));
  const m=new T.MeshBasicMaterial({map,alphaTest:.5,vertexColors:true});
  scene.add(new T.Mesh(g,m));
  const bridge=await createGpuThreeScene(d,scene,{three:T,texture:{visualConditioning:true}});
  try{
    assert.equal(bridge.diagnostics.textures.conditionedUploads,0);
    m.vertexColors=false;map.minFilter=T.LinearFilter;map.needsUpdate=true;await bridge.prepare();
    assert.equal(bridge.diagnostics.textures.conditionedUploads,0);
    map.minFilter=T.LinearMipmapLinearFilter;map.needsUpdate=true;await bridge.prepare();
    assert.equal(bridge.diagnostics.textures.conditionedUploads,1);
  }finally{bridge.dispose();}
});

test('authored mips are uploaded verbatim with no generated replacement levels',()=>{
  const d=textureDevice(),p=pool(d),t=make(4,2);t.minFilter=T.LinearMipmapLinearFilter;
  t.mipmaps=[t.image,{width:2,height:1,data:new Uint8Array(8).fill(88)},{width:1,height:1,data:new Uint8Array(4).fill(99)}];
  p.prepare([t]);assert.deepEqual(d.textureWrites.map(w=>w.destination.mipLevel),[0,1,2]);assert.equal(d.mipPasses.length,0);
  assert.ok(p.binding(t).view.texture.levels[2].every(x=>x===99));assert.equal(t.generateMipmaps,false);p.dispose();
});

test('WebGL premultiplies encoded RGBA8 before sampling, including flipped padded authored levels',()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning:true}),t=make(1,2);
  const bytes=Uint8Array.of(42,255,24,71,127,11,22,33,44,45,76,21,120,98);
  t.image.data=bytes.subarray(1,13);t.colorSpace=T.SRGBColorSpace;
  t.mipmaps=[t.image,{width:1,height:1,data:Uint8Array.of(255,14,22,0)}];
  t.flipY=true;t.unpackAlignment=8;t.premultiplyAlpha=true;
  const original=bytes.slice();p.prepare([t]);
  const storage=p.nativeTexture(t);
  assert.deepEqual([...storage.levels[0]],[21,35,9,120,127,11,35,127]);
  assert.deepEqual([...storage.levels[1]],[0,0,0,0]);
  assert.equal(p.binding(t).view.format,'rgba8unorm-srgb');
  assert.deepEqual(bytes,original);assert.equal(d.mipPasses.length,0);
  t.dispose();assert.ok(storage.destroyed);p.prepare([t]);
  assert.deepEqual(p.nativeTexture(t).levels,storage.levels);p.dispose();
});

test('WebGL premultiplies only requested padded row pixels and native WebGPU keeps raw bytes',()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning:true}),t=make(3,2);
  const bytes=new Uint8Array(30).fill(255);
  t.image.data=bytes.subarray(1,29);t.unpackAlignment=8;t.premultiplyAlpha=true;
  p.prepare([t]);const pixels=p.nativeTexture(t).levels[0];
  t.image.data.fill(0);t.image.data.set([253,3,128,128],20);
  t.addUpdateRange(16,4);t.needsUpdate=true;p.update([t]);
  const expected=new Uint8Array(24).fill(255);expected.set([126,1,64,128],16);
  assert.deepEqual(pixels,expected);assert.deepEqual(t.updateRanges,[]);
  assert.deepEqual(d.textureWrites.at(-1).destination.origin,[1,1,0]);
  assert.deepEqual([...d.textureWrites.at(-1).pixels],[126,1,64,128]);
  const native=pool(d,{nativeMedia:true});native.prepare([t]);
  assert.deepEqual(native.nativeTexture(t).levels[0],t.image.data.slice(0,24));
  assert.deepEqual([...t.image.data.slice(20,24)],[253,3,128,128]);
  native.dispose();p.dispose();
});

for(const foreign of [false,true])
test(`canvas byte views share queued row history with ordinary bytes and retain native upload semantics (foreign=${foreign})`,()=>{
  const d=textureDevice(),snapshots=createThreeComputeTextures({storage:{async whenIdle(){},validateDispatch(){}},
    poolFactory:options=>pool(d,{...options,webglVersioning:true})});
  const Bytes=foreign?runInNewContext('Uint8ClampedArray'):Uint8ClampedArray;
  const t=make(2,1),leases=[],original=new Bytes(12).subarray(2,10);
  if(foreign){
    assert.equal(original instanceof Uint8ClampedArray,false);
    Object.defineProperty(original,Symbol.toStringTag,{get(){throw Error('unexpected tag read');}});
    Object.defineProperty(original,'constructor',{get(){throw Error('unexpected constructor read');}});
  }
  original.set([255,128,1,64,85,80,75,255]);t.premultiplyAlpha=true;
  const capture=(data,start)=>{
    t.image.data=data;t.clearUpdateRanges();if(start!==undefined)t.addUpdateRange(start,4);
    t.needsUpdate=true;leases.push(snapshots.captureBinding({texture:t,isSampledTexture:true}));
  };
  try{
    capture(original);
    capture(Uint8Array.of(99,99,99,99,40,60,80,255),4);
    original.set([250,10,200,128,0,0,0,0]);capture(original,0);
    const native=pool(d,{nativeMedia:true});native.prepare([t]);
    assert.deepEqual([...native.nativeTexture(t).levels[0]],[...original]);
    assert.deepEqual(t.updateRanges,[{start:0,count:4}]);native.dispose();
    original.fill(7);
    const levels=leases.map(lease=>[...snapshots.resolve(lease).texture.levels[0]]);
    assert.deepEqual(levels,[[64,32,0,64,85,80,75,255],[64,32,0,64,40,60,80,255],[125,5,100,128,40,60,80,255]]);
    assert.deepEqual(t.updateRanges,[]);assert.ok(original.every(v=>v===7));
  }finally{for(const lease of leases)snapshots.release(lease);snapshots.dispose();}
});

test('clamped byte admission retains storage and component checks',()=>{
  const d=textureDevice(),p=pool(d),t=make();
  const foreign=runInNewContext(`[new Uint8ClampedArray(new SharedArrayBuffer(16)),
    new Uint8ClampedArray(new ArrayBuffer(16,{maxByteLength:32})),new Uint8ClampedArray(16),
    Object.defineProperty(new Uint16Array(16),Symbol.toStringTag,{value:'Uint8ClampedArray'})]`);
  structuredClone(foreign[2].buffer,{transfer:[foreign[2].buffer]});
  for(const data of [new Uint8ClampedArray(15),new Uint8ClampedArray(new SharedArrayBuffer(16)),
    new Uint8ClampedArray(new ArrayBuffer(16,{maxByteLength:32})),...foreign]){
    t.image.data=data;assert.throws(()=>p.prepare([t]),{code:'THREE_TEXTURE_STORAGE'});
  }
  t.type=T.FloatType;t.image.data=new Uint8ClampedArray(64);
  assert.throws(()=>p.prepare([t]),{code:'THREE_TEXTURE_STORAGE'});assert.equal(d.textures.length,0);p.dispose();
});

test('queued data maps use one upload per generation and keep public source aliases and disposal',()=>{
  const d=textureDevice(),a=make(2,1),b=a.clone(),history=new WeakMap();
  const basic=new T.MeshBasicMaterial({map:a}),lit=new T.MeshStandardMaterial({emissiveMap:b});
  const mesh=new T.Mesh(),frame={objects:new Map([[mesh,[basic,lit]]]),materials:new Map([[basic,basic],[lit,lit]])};
  const nodes={fixedGeometries:new Map([[mesh,{}]])};
  const capture=bytes=>captureThreeDataMaps(T,frame,nodes,history,bytes,true);
  let active;
  const p=pool(d,{webglVersioning:true,queuedDataMap:t=>active.get(t)});
  try{
    assert.throws(()=>capture(7),{code:'THREE_MATERIAL_SNAPSHOT_LIMIT'});
    const first=capture(16);
    for(const [tex,{publication}] of first)history.set(tex,publication);
    a.offset.x=.5;
    a.image.data.fill(99);
    const other=capture(0);
    assert.equal(other.get(a).publication,first.get(a).publication);
    assert.equal(first.get(a).view.offset.x,0);
    assert.equal(other.get(a).view.offset.x,.5);
    b.needsUpdate=true;
    const next=capture(8);
    a.image.data.fill(77);
    active=first;p.prepare([a,b]);
    const resident=p.binding(a).view.texture;
    assert.equal(p.binding(b).view.texture,resident);
    assert.deepEqual([...resident.levels[0]],[1,2,3,4,5,6,7,8]);
    active=other;p.update([a,b]);assert.equal(d.textureWrites.length,1);
    active=next;p.update([a,b]);assert.equal(d.textureWrites.length,2);
    assert.deepEqual([...resident.levels[0]],Array(8).fill(99));
    a.dispose();assert.equal(resident.destroyed,false);
    b.dispose();assert.equal(resident.destroyed,true);
    assert.equal(p.diagnostics.textureBytes,0);
  }finally{p.dispose();}
});

test('queued shared ORM and normal maps condition only matching per-draw UVs and pixels',()=>{
  for(const webgl of [false,true])for(const reversed of [false,true]){
    const n=make(4,2),r=make(4,2),batch=reversed?[r,n]:[n,r];
    r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
    for(let i=0;i<8;i++){
      n.image.data.set(i%2?[95,127,250,255]:[160,128,250,255],4*i);
      r.image.data.set([i*24,40,219-i,255],4*i);
    }
    const expected=foldToksvigNormalVarianceMips(n.image,r.image,{wrapX:false,wrapY:false,directional:true});
    const m=new T.MeshStandardMaterial({normalMap:n,roughnessMap:r,aoMap:r,metalnessMap:r}),mesh=new T.Mesh();
    const frame={objects:new Map([[mesh,[m,m]]]),materials:new Map([[m,m]])},history=new WeakMap();
    const capture=bytes=>captureThreeDataMaps(T,frame,{fixedGeometries:new Map([[mesh,{}]])},history,bytes,webgl);
    assert.throws(()=>capture(63),{code:'THREE_MATERIAL_SNAPSHOT_LIMIT'});
    const paired=capture(64);
    assert.equal(paired.size,2);
    for(const [map,{publication}] of paired)history.set(map,publication);
    n.channel=1;
    const split=capture(0);
    r.channel=1;n.offset.x=.25;
    const shifted=capture(0);
    r.offset.x=.25;
    const aligned=capture(0);
    n.image.data.fill(0);n.needsUpdate=true;n.offset.x=.5;r.image.data.fill(0);
    const d=textureDevice(),hints=new Map([[n,{kind:'normal'}],[r,{kind:'toksvig-roughness',normalTexture:n}]]);
    let active=paired;
    const p=pool(d,{webglVersioning:webgl,webgpuMaps:!webgl,visualConditioning:true,conditioningHints:hints,
      queuedDataMap:t=>active.get(t)});
    try{
      p.prepare(batch);
      const binding=p.binding(r);
      assert.equal(binding.roughnessMode,1);
      assert.deepEqual(d.textureWrites.filter(w=>w.destination.mipLevel>0).map(w=>w.pixels),expected.slice(1).map(m=>m.data));
      for(const [draw,mode] of [[split,0],[shifted,0],[aligned,1]]){
        active=draw;p.update(batch);assert.equal(binding.roughnessMode,mode);
      }
      assert.equal(p.diagnostics.uploads,2);
    }finally{p.dispose();}
  }
});

test('queued physical maps skip dormant lobes and accessors without touching their upload budget',()=>{
  const mesh=new T.Mesh(),m=new T.MeshPhysicalMaterial({clearcoatMap:make(),specularColorMap:make(),sheenColorMap:make()});
  Object.defineProperty(m,'alphaMap',{get(){assert.fail('read material accessor');}});
  const frame={objects:new Map([[mesh,m]]),materials:new Map([[m,m]])};
  const capture=(bytes,gl)=>captureThreeDataMaps(T,frame,{fixedGeometries:new Map([[mesh,{}]])},new WeakMap(),bytes,gl);
  assert.deepEqual([...capture(16,true).keys()],[m.specularColorMap]);
  m.clearcoat=.4;
  assert.deepEqual([...capture(32,false).keys()],[m.specularColorMap,m.clearcoatMap]);
  m.sheen=1;
  assert.deepEqual([...capture(48,true).keys()],[m.specularColorMap,m.clearcoatMap,m.sheenColorMap]);
});

test('fixed WebGPU maps keep per-texture pixels and per-material samplers across shared Source updates',()=>{
  const d=textureDevice(),p=pool(d,{webgpuMaps:true}),a=make(2,1),b=a.clone();
  const mesh=new T.Mesh(),slot={object:mesh,material:mesh.material,field:'baseColorTexture'};
  try{
    p.prepare([a,b]);
    const original=p.binding(a,slot),other=p.binding(b);
    assert.notEqual(original.view,other.view);
    a.image.data.fill(99);
    a.wrapS=T.RepeatWrapping;
    b.needsUpdate=true;
    p.update([a,b]);
    assert.equal(p.binding(a,slot).sampler,original.sampler);
    assert.deepEqual([...original.view.texture.levels[0]],[1,2,3,4,5,6,7,8]);
    assert.deepEqual([...other.view.texture.levels[0]],Array(8).fill(99));
    const next={...slot,object:new T.Mesh(),material:new T.MeshBasicMaterial()};
    const replacement=p.binding(a,next);
    assert.equal(replacement.view,original.view);
    assert.equal(replacement.samplerDescriptor.addressModeU,'repeat');
    assert.equal(p.binding(a,slot).samplerDescriptor.addressModeU,'clamp-to-edge');
    slot.material.needsUpdate=true;
    assert.equal(p.binding(a,slot).sampler,replacement.sampler);
    assert.equal(d.textureWrites.length,3);
    a.dispose();assert.equal(original.view.texture.destroyed,true);
    assert.equal(other.view.texture.destroyed,false);
    p.prepare([a]);assert.deepEqual([...p.binding(a,slot).view.texture.levels[0]],Array(8).fill(99));
  }finally{p.dispose();}
});

test('fixed WebGPU nearest wrapping follows the render object through uploads and texture swaps',()=>{
  for(const filter of [T.NearestFilter,T.LinearFilter]){
    const p=pool(textureDevice(),{webgpuMaps:true}),a=make(2,1),b=make(2,1);
    const material=new T.MeshBasicMaterial({map:a});
    const one={object:new T.Mesh(),material,field:'map'},two={...one,object:new T.Mesh()};
    const wrap=slot=>p.binding(material.map,slot).samplerDescriptor.addressModeU;
    const first=filter===T.NearestFilter?'clamp-to-edge':'repeat';
    try{
      a.magFilter=a.minFilter=b.magFilter=b.minFilter=filter;
      b.wrapS=T.RepeatWrapping;
      p.prepare([a,b]);
      const original=p.binding(a,one);
      a.wrapS=T.RepeatWrapping;a.needsUpdate=true;p.update([a]);
      assert.equal(p.binding(a,one).view,original.view);
      assert.equal(p.binding(a).sampler.addressModeU,'repeat');
      assert.equal(wrap(one),first);
      assert.equal(wrap(two),'repeat');
      material.map=b;
      assert.equal(wrap(one),first);
      assert.equal(wrap(two),'repeat');
      b.dispose();p.prepare([b]);
      assert.equal(wrap(one),first);
      assert.equal(wrap(two),'repeat');
      material.needsUpdate=true;
      assert.equal(wrap(one),'repeat');
      if(filter===T.LinearFilter){
        // The older program still samples through a sampler, even when
        // the new mesh starts with the very same nearest filtering.
        b.magFilter=b.minFilter=T.NearestFilter;b.needsUpdate=true;p.update([b]);
        assert.equal(wrap(one),'repeat');
        assert.equal(wrap(two),'repeat');
        b.wrapS=T.ClampToEdgeWrapping;b.needsUpdate=true;p.update([b]);
        assert.equal(wrap(one),'clamp-to-edge');
        assert.equal(wrap(two),'repeat');
      }
      assert.equal(p.diagnostics.allocations,3);
    }finally{p.dispose();}
  }
});

test('queued data maps skip off-camera owners and hooks without advancing accessors',()=>{
  const mesh=new T.Mesh(),tex=make(),m=new T.MeshBasicMaterial({map:tex});
  const frame={objects:new Map([[mesh,m]]),materials:new Map([[m,m]])};
  const capture=visible=>captureThreeDataMaps(T,frame,{fixedGeometries:new Map([[mesh,visible?{}:null]])},new WeakMap(),0,true);
  assert.equal(capture(false),undefined);
  tex.onUpdate=()=>assert.fail('user callback ran at capture');
  assert.equal(capture(true),undefined);
  tex.onUpdate=null;
  Object.defineProperty(tex,'offset',{get(){assert.fail('UV accessor ran at capture');}});
  assert.equal(capture(true),undefined);
});

test('RGBA partial ranges preserve source rounding/coalescing and unrequested pixels',()=>{
  const d=textureDevice(),p=pool(d),t=make(4,2);p.prepare([t]);const data=p.binding(t).view.texture.levels[0],before=data.slice();
  t.image.data.fill(66);t.addUpdateRange(8,4);t.addUpdateRange(3,4);const first=t.updateRanges[1];t.needsUpdate=true;p.update([t]);
  assert.equal(first.count,9);assert.equal(t.updateRanges.length,0);
  assert.deepEqual([...data.slice(0,12)],Array(12).fill(66));assert.deepEqual(data.slice(12),before.slice(12));
  assert.deepEqual(d.textureWrites.at(-1).size,[3,1,1]);p.dispose();
});

test('initial partial upload starts from native zero storage and zero ranges publish no pixels',()=>{
  const d=textureDevice(),p=pool(d),t=make(2,2);t.addUpdateRange(4,4);p.prepare([t]);
  assert.deepEqual([...p.binding(t).view.texture.levels[0]],[0,0,0,0,5,6,7,8,0,0,0,0,0,0,0,0]);
  const before=d.textureWrites.length;t.addUpdateRange(4,0);t.needsUpdate=true;p.update([t]);assert.equal(d.textureWrites.length,before);assert.equal(t.updateRanges.length,0);p.dispose();
});

test('onUpdate ordering follows source-before-callback and texture-after-callback acknowledgment',()=>{
  const d=textureDevice(),p=pool(d),t=make();let calls=0;
  t.onUpdate=source=>{assert.equal(source,t);calls++;assert.equal(p.binding(t).sourceVersion,t.source.version);t.needsUpdate=true;};
  p.prepare([t]);assert.equal(calls,1);assert.equal(p.binding(t).version,t.version);
  p.update([t]);assert.equal(calls,1,'callback-issued texture version is acknowledged, not replayed');assert.equal(d.textureWrites.length,1);
  // A later requested upload makes the changed source visible.
  t.onUpdate=null;t.needsUpdate=true;p.update([t]);assert.equal(d.textureWrites.length,2);p.dispose();
});

test('callback exceptions do not become native failure or replay the successful source upload',()=>{
  const d=textureDevice(),p=pool(d),t=make(),sentinel={};let calls=0;t.onUpdate=()=>{calls++;throw sentinel;};
  assert.throws(()=>p.prepare([t]),e=>e===sentinel);assert.equal(p.failed,false);assert.equal(d.textureWrites.length,1);
  p.update([t]);assert.equal(calls,1);assert.equal(p.binding(t).version,t.version);p.dispose();
});

for(const webglVersioning of [false,true])test(`source texture callbacks cannot poison upload validation (WebGL versioning: ${webglVersioning})`,async()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning}),t=make(),foreign={message:'source-owned GPU error'},uncaptured=[];
  d.pushErrorScope=filter=>d.scopes.push({filter,error:null});
  d.popErrorScope=()=>Promise.resolve(d.scopes.pop().error);
  const allocate=d.createBuffer;
  d.createBuffer=descriptor=>{
    if(descriptor.usage!==0)return allocate(descriptor);
    const scope=d.scopes.findLast(scope=>scope.filter==='validation');
    if(scope)scope.error??=foreign;else uncaptured.push(foreign);
    return {destroy(){}};
  };
  const sourceOperation=()=>d.createBuffer({size:4,usage:0});
  let callbacks=0;
  t.onUpdate=source=>{
    assert.equal(source,t);callbacks++;
    assert.equal(p.binding(t).sourceVersion,t.source.version,'source acknowledges before callback');
    sourceOperation();
  };
  const clear=t.clearUpdateRanges;
  t.clearUpdateRanges=function(){sourceOperation();return clear.call(this);};
  p.prepare([t]);await p.whenIdle();
  const before=p.nativeTexture(t).levels[0].slice();
  t.image.data.fill(99);t.addUpdateRange(4,4);t.needsUpdate=true;p.update([t]);await p.whenIdle();
  assert.equal(p.failed,false);assert.equal(callbacks,2);assert.equal(uncaptured.length,3);
  assert.ok(uncaptured.every(error=>error===foreign));assert.deepEqual(d.scopes,[]);
  const after=p.nativeTexture(t).levels[0];
  assert.deepEqual(after.slice(0,4),before.slice(0,4));assert.deepEqual([...after.slice(4,8)],[99,99,99,99]);
  assert.deepEqual(after.slice(8),before.slice(8));
  assert.equal(p.binding(t).version,t.version,'texture acknowledges after callback');p.dispose();
});

test('source image getters run outside native validation scopes without calling custom byte views',async()=>{
  const d=textureDevice(),p=pool(d),t=make(),image=t.image,width=image.width,data=image.data;
  let dimensions=0,views=0;
  Object.defineProperty(image,'width',{get(){dimensions++;assert.equal(d.scopes.length,0);return width;}});
  const subarray=data.subarray;
  data.subarray=function(...args){views++;assert.equal(d.scopes.length,0);return subarray.apply(this,args);};
  p.prepare([t]);await p.whenIdle();
  data.fill(53);t.addUpdateRange(4,4);t.needsUpdate=true;p.update([t]);await p.whenIdle();
  assert.ok(dimensions>1);assert.equal(views,0,'pinned GL upload does not call source subarray');assert.equal(p.failed,false);
  assert.deepEqual([...p.nativeTexture(t).levels[0].slice(4,8)],[53,53,53,53]);p.dispose();
});

test('a failed second texture scope push closes the installed scope before terminal cleanup',()=>{
  const d=textureDevice(),p=pool(d),failure=new Error('scope setup failed');
  d.pushErrorScope=filter=>{if(filter==='out-of-memory')throw failure;d.scopes.push(filter);};
  assert.throws(()=>p.prepare([make()]),error=>error===failure);
  assert.deepEqual(d.scopes,[]);assert.equal(d.textures.length,0);assert.equal(p.diagnostics.textureBytes,0);
  assert.equal(p.failed,true);p.dispose();
});

test('explicit native sampled writes retain validation and synchronous callback error semantics',async()=>{
  const d=textureDevice(),p=pool(d),t=make(),sentinel=new Error('native write callback');
  p.prepare([t]);await p.whenIdle();
  assert.throws(()=>p.writeTexture(t,()=>{throw sentinel;}),error=>error===sentinel);
  assert.equal(p.failed,false);await p.validation;
  d.scopeError={message:'invalid sampled copy'};
  p.writeTexture(t,texture=>d.queue.writeTexture({texture},new Uint8Array(16),{bytesPerRow:8},[2,2,1]));
  await assert.rejects(p.whenIdle(),{code:'THREE_TEXTURE_DEVICE'});
  assert.equal(p.failed,true);assert.equal(p.diagnostics.textureBytes,0);assert.ok(d.textures.every(texture=>texture.destroyed));p.dispose();
});

test('all image/range and aggregate-budget admission completes before device effects',()=>{
  const d=textureDevice(),p=pool(d,{maxTextureBytes:32,maxTextures:2}),a=make(),b=make();b.image.data=new Uint8Array(1);
  assert.throws(()=>p.prepare([a,b]),{code:'THREE_TEXTURE_STORAGE'});assert.equal(d.textures.length,0);
  b.image.data=new Uint8Array(16);p.prepare([a,b]);assert.equal(p.diagnostics.textureBytes,32);
  const c=make();assert.throws(()=>p.prepare([c]),{code:'THREE_TEXTURE_LIMIT'});assert.equal(d.textures.length,2);
  a.image.data.fill(99);a.needsUpdate=true;b.addUpdateRange(7,8);b.needsUpdate=true;
  const writes=d.textureWrites.length;assert.throws(()=>p.update([a,b]),{code:'THREE_TEXTURE_RANGE'});assert.equal(d.textureWrites.length,writes);
  b.clearUpdateRanges();p.update([a,b]);p.dispose();
});

test('sampling or source shape changes require preparation and respect peak storage budgets',()=>{
  const d=textureDevice(),p=pool(d,{maxTextureBytes:32}),t=make();p.prepare([t]);const old=p.binding(t).view;
  t.wrapS=T.RepeatWrapping;t.needsUpdate=true;assert.throws(()=>p.update([t]),{code:'THREE_TEXTURE_PREPARE'});
  p.prepare([t]);assert.ok(old.texture.destroyed);assert.equal(p.binding(t).sampler.addressModeU,'repeat');assert.equal(p.diagnostics.textureBytes,16);
  t.image=make(4,2).image;t.needsUpdate=true;assert.throws(()=>p.prepare([t]),{code:'THREE_TEXTURE_LIMIT'});
  assert.equal(p.diagnostics.textureBytes,16);t.dispose();p.prepare([t]);assert.equal(p.diagnostics.textureBytes,32);p.dispose();
});

test('unsupported sources, missing readiness and incomplete pyramids fail explicitly',()=>{
  const d=textureDevice(),p=pool(d);
  const cases=[t=>{t.version=0;},t=>{t.source.dataReady=false;},t=>{t.type=T.FloatType;},
    t=>{t.minFilter=T.LinearMipmapLinearFilter;},t=>{t.anisotropy=17;},t=>{t.premultiplyAlpha=true;t.format=T.RGBAIntegerFormat;},
    t=>{t.colorSpace='display-p3';},t=>{t.image.data=new Uint8Array(new SharedArrayBuffer(16));},
    t=>{t.mipmaps=[{width:3,height:2,data:new Uint8Array(24)}];},t=>{t.flipY=true;t.addUpdateRange(4,8);}];
  for(const change of cases){const t=make();change(t);assert.throws(()=>p.prepare([t]));}
  assert.equal(d.textures.length,0);p.dispose();assert.throws(()=>p.update([]),{code:'THREE_TEXTURE_DISPOSED'});
});

test('decoded external copies preserve explicit flip, alpha and transfer/view choices without decoding',()=>{
  const prior=globalThis.ImageData;globalThis.ImageData=class {constructor(){this.width=2;this.height=2;this.colorSpace='srgb';}};
  try{
    const d=textureDevice(),p=pool(d),image=new ImageData(),t=new T.Texture(image);t.needsUpdate=true;t.premultiplyAlpha=true;t.colorSpace=T.SRGBColorSpace;
    p.prepare([t]);const copy=d.externalCopies[0];assert.equal(copy.source.source,image);assert.equal(copy.source.flipY,true);
    assert.equal(copy.destination.premultipliedAlpha,true);assert.equal(copy.destination.colorSpace,'srgb');
    assert.equal(p.binding(t).view.format,'rgba8unorm-srgb');assert.equal(d.mipPasses.length,1);
    p.update([t]);assert.equal(d.externalCopies.length,1);t.needsUpdate=true;p.update([t]);assert.equal(d.externalCopies.length,2);p.dispose();assert.equal(t.image,image);
  }finally{if(prior===undefined)delete globalThis.ImageData;else globalThis.ImageData=prior;}
});

test('another window’s bitmap keeps decoded orientation and rejects forged image brands',ctx=>{
  const prior=globalThis.ImageBitmap;
  ctx.after(()=>{if(prior===undefined)delete globalThis.ImageBitmap;else globalThis.ImageBitmap=prior;});
  globalThis.ImageBitmap=class {
    #width=2;
    get width(){return this.#width;}
  };
  const image=new ImageBitmap();
  Object.setPrototypeOf(image,{width:2,height:2});
  assert.equal(image instanceof ImageBitmap,false);
  const d=textureDevice(),p=pool(d,{webglVersioning:true});
  ctx.after(()=>p.dispose());
  const texture=new T.Texture(image);
  texture.premultiplyAlpha=true;texture.needsUpdate=true;
  p.prepare([texture]);
  const copy=d.externalCopies[0];
  assert.equal(copy.source.source,image);
  assert.equal(copy.source.flipY,false);
  assert.equal(copy.destination.premultipliedAlpha,false);
  for(const fake of [{width:2,height:2,[Symbol.toStringTag]:'ImageBitmap'},
    Object.create(ImageBitmap.prototype,{width:{value:2},height:{value:2}})]){
    const invalid=new T.Texture(fake);invalid.needsUpdate=true;
    assert.throws(()=>p.prepare([invalid]),{code:'THREE_TEXTURE_SOURCE'});
  }
});

test('WebGL bitmap uploads keep decoded orientation and alpha, including on warm reuse',()=>{
  const prior=globalThis.ImageBitmap;globalThis.ImageBitmap=class {constructor(w=2){this.width=w;this.height=w;}};
  try{
    const d=textureDevice(),p=pool(d,{webglVersioning:true});
    for(const flipY of [true,false])for(const premultiplyAlpha of [true,false]){
      const image=new ImageBitmap(),t=new T.Texture(image);
      t.flipY=flipY;t.premultiplyAlpha=premultiplyAlpha;t.needsUpdate=true;
      const alias=t.clone(),before=d.externalCopies.length;
      p.prepare([t,alias]);
      const copy=d.externalCopies.at(-1);
      assert.equal(copy.source.source,image);assert.equal(copy.source.flipY,false);
      assert.equal(copy.destination.premultipliedAlpha,false);
      assert.equal(t.flipY,flipY);assert.equal(t.premultiplyAlpha,premultiplyAlpha);
      image.width=0; // the caller released its bitmap after the upload
      p.update([t,alias]);assert.equal(d.externalCopies.length,before+1);
      t.needsUpdate=true;assert.throws(()=>p.prepare([t]),{code:'THREE_TEXTURE_VALUE'});
    }
    const closed=new T.Texture(new ImageBitmap(0));closed.flipY=false;closed.needsUpdate=true;assert.throws(()=>p.prepare([closed]));
    p.dispose();
  }finally{if(prior===undefined)delete globalThis.ImageBitmap;else globalThis.ImageBitmap=prior;}
});

test('a bitmap captured from a mutable canvas keeps the canvas transforms beside an authored bitmap mip',()=>{
  const prior=globalThis.ImageBitmap;globalThis.ImageBitmap=class {constructor(size){this.width=this.height=size;}};
  try{
    const imageSnapshots=new WeakMap(),d=textureDevice(),p=pool(d,{imageSnapshots});
    const canvas={},capture=new ImageBitmap(2),tail=new ImageBitmap(1);
    imageSnapshots.set(canvas,capture);
    const t=new T.Texture(canvas);t.mipmaps=[canvas,tail];t.premultiplyAlpha=true;t.needsUpdate=true;
    p.prepare([t]);
    assert.deepEqual(d.externalCopies.map(({source,destination})=>
      [source.source,source.flipY,destination.premultipliedAlpha,destination.mipLevel]),
    [[capture,true,true,0],[tail,false,false,1]]);
    assert.equal(t.generateMipmaps,false);p.dispose();
  }finally{if(prior===undefined)delete globalThis.ImageBitmap;else globalThis.ImageBitmap=prior;}
});

for(const stage of ['textureError','viewError','samplerError','textureWriteError','mipError'])test(`native ${stage} retires all allocations`,async()=>{
  const d=textureDevice(),p=pool(d),t=make();t.generateMipmaps=true;const e=Error(stage);d[stage]=e;
  assert.throws(()=>p.prepare([t]),x=>x===e);assert.equal(p.failed,true);assert.equal(p.diagnostics.textureBytes,0);
  assert.ok(d.textures.every(t=>t.destroyed));await assert.rejects(p.whenIdle(),x=>x===e);p.dispose();
});

test('scope rejection, device loss and stalled completion dispose terminate owner waits',async()=>{
  for(const kind of ['scope','loss','dispose']){
    const d=textureDevice(),p=pool(d),t=make();p.prepare([t]);await p.whenIdle();
    if(kind==='scope'){d.scopeError={message:'bad texture'};t.needsUpdate=true;p.update([t]);}
    else if(kind==='loss')d.lose();else{d.completion=new Promise(()=>{});const wait=p.whenIdle();p.dispose();await assert.rejects(wait,{code:'THREE_TEXTURE_DISPOSED'});}
    if(kind!=='dispose'){await assert.rejects(p.whenIdle());assert.ok(p.failed);}
    assert.ok(d.textures.every(t=>t.destroyed));assert.equal(p.diagnostics.textureBytes,0);p.dispose();
  }
});

// Execute the complete unchanged pinned source uploader, not a reimplementation
// of its merge loop. The GL boundary below records byte transfers only.
test('differential upload histories match the retained r186 WebGLTextures implementation',async()=>{
  const {WebGLTextures}=await import(pathToFileURL(path.join(root,'src/renderers/webgl/WebGLTextures.js')));
  const {WebGLProperties}=await import(pathToFileURL(path.join(root,'src/renderers/webgl/WebGLProperties.js')));
  let bound,next=1;const parameters=new Map(),buffers=[];
  const gl=new Proxy({TEXTURE0:0,createTexture(){const t={parameters:new Map()};buffers.push(t);return t;},deleteTexture(t){t.destroyed=true;},
    texParameteri(_target,key,value){bound.parameters.set(key,value);},generateMipmap(){}},
    {get(o,k){if(!(k in o))o[k]=next++;return o[k];}});
  const properties=WebGLProperties();
  const state={activeTexture(){},bindTexture(_target,t){bound=t;},pixelStorei(k,v){parameters.set(k,v);},getParameter:k=>parameters.get(k)??0,
    texStorage2D(_target,_levels,_format,w,h){bound.width=w;bound.data=new Uint8Array(w*h*4);},
    texSubImage2D(_target,_level,x,y,w,h,_format,_type,data){
      const row=parameters.get(gl.UNPACK_ROW_LENGTH)||w,skipX=parameters.get(gl.UNPACK_SKIP_PIXELS)||0,skipY=parameters.get(gl.UNPACK_SKIP_ROWS)||0;
      for(let iy=0;iy<h;iy++)bound.data.set(data.subarray(((skipY+iy)*row+skipX)*4,((skipY+iy)*row+skipX+w)*4),((y+iy)*bound.width+x)*4);
    }};
  const uploader=new WebGLTextures(gl,{has:()=>false},state,properties,{maxTextures:16,maxTextureSize:8192},
    {convert:value=>value===T.RGBAFormat?gl.RGBA:value===T.UnsignedByteType?gl.UNSIGNED_BYTE:value},{memory:{textures:0}});
  const a=make(8,4),b=make(8,4),d=textureDevice(),p=pool(d,{webglVersioning:true}),calls=[[],[]];
  a.onUpdate=t=>calls[0].push([t.version,t.source.version,t.updateRanges.length]);
  b.onUpdate=t=>calls[1].push([t.version,t.source.version,t.updateRanges.length]);
  p.prepare([a]);uploader.setTexture2D(b,0);
  let seed=0x5ced;const random=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%n;};
  for(let frame=0;frame<80;frame++){
    for(let i=0;i<a.image.data.length;i++)a.image.data[i]=b.image.data[i]=random(256);
    // Sampler edits are sometimes unrequested; both pixels and parameters
    // must stay at their accepted versions until a later source upload.
    if(frame%7===0)a.wrapS=b.wrapS=frame%14===0?T.RepeatWrapping:T.ClampToEdgeWrapping;
    if(frame%11===0)a.magFilter=b.magFilter=frame%22===0?T.LinearFilter:T.NearestFilter;
    if(frame%3!==0){
      for(let n=0;n<3;n++){
        const y=random(4),x=random(6),count=random(3)*4,start=(y*8+x)*4;
        a.addUpdateRange(start,count);b.addUpdateRange(start,count);
      }
      a.needsUpdate=true;b.needsUpdate=true;
    }
    p.prepare([a]);uploader.setTexture2D(b,0);
    const expected=properties.get(b).__webglTexture;
    assert.deepEqual(p.binding(a).view.texture.levels[0],expected.data,`frame ${frame}`);
    assert.equal(p.binding(a).samplerDescriptor.addressModeU,expected.parameters.get(gl.TEXTURE_WRAP_S)===gl.REPEAT?'repeat':'clamp-to-edge');
    assert.equal(p.binding(a).samplerDescriptor.magFilter,expected.parameters.get(gl.TEXTURE_MAG_FILTER)===gl.LINEAR?'linear':'nearest');
    assert.deepEqual(a.updateRanges,b.updateRanges);assert.deepEqual(calls[0],calls[1]);
  }
  b.dispose();assert.ok(buffers[0].destroyed);p.dispose();
});

test('half-float and float DataTextures upload exact bytes; float32 linear filtering needs float32-filterable',()=>{
  const d=textureDevice(),p=pool(d);
  const half=new T.DataTexture(new Uint16Array([0x3c00,0x3800,0,0x7bff, 0x3c00,0x3c00,0x3c00,0x3c00]),2,1,T.RGBAFormat,T.HalfFloatType);half.needsUpdate=true;
  const rg=new T.DataTexture(new Float32Array([1,2,3,4]),2,1,T.RGFormat,T.FloatType);rg.needsUpdate=true;
  p.prepare([half,rg]);
  assert.equal(p.binding(half).view.format,'rgba16float');assert.equal(p.binding(rg).view.format,'rg32float');
  assert.equal(p.binding(rg).sampleType,'unfilterable-float','nearest float32 without the feature');
  assert.deepEqual([...p.binding(half).view.texture.levels[0]],[0x00,0x3c,0x00,0x38,0,0,0xff,0x7b,0x00,0x3c,0x00,0x3c,0x00,0x3c,0x00,0x3c],'half bit patterns uploaded unchanged');
  assert.deepEqual([...new Float32Array(p.binding(rg).view.texture.levels[0].buffer)],[1,2,3,4]);
  const linear=new T.DataTexture(new Float32Array(4),1,1,T.RGBAFormat,T.FloatType);linear.magFilter=T.LinearFilter;linear.needsUpdate=true;
  assert.throws(()=>p.prepare([linear]),{code:'THREE_TEXTURE_SAMPLER'});
  const srgb=new T.DataTexture(new Uint16Array(4),1,1,T.RGBAFormat,T.HalfFloatType);srgb.colorSpace=T.SRGBColorSpace;srgb.needsUpdate=true;
  assert.throws(()=>p.prepare([srgb]),{code:'THREE_TEXTURE_COLOR'});
  p.dispose();
});

const rgbaStorageTypes = [
  ['UnsignedByteType', Uint8Array, false, 'UNSIGNED_BYTE'],
  ['HalfFloatType', Uint16Array, false, 'HALF_FLOAT'],
  ['FloatType', Float32Array, false, 'FLOAT'],
  ['ByteType', Int8Array, true, 'BYTE'], ['UnsignedByteType', Uint8Array, true, 'UNSIGNED_BYTE'],
  ['ShortType', Int16Array, true, 'SHORT'], ['UnsignedShortType', Uint16Array, true, 'UNSIGNED_SHORT'],
  ['IntType', Int32Array, true, 'INT'], ['UnsignedIntType', Uint32Array, true, 'UNSIGNED_INT'],
];
for (const flipY of [false,true]) for (const [name, Kind, integral, glType] of rgbaStorageTypes)
test(`partial ${flipY ? 'flipped ' : ''}${integral ? 'integer ' : ''}${name} uploads and queued captures match pinned source bytes and histories`, async t => {
  const {WebGLTextures} = await import(pathToFileURL(path.join(root, 'src/renderers/webgl/WebGLTextures.js')));
  const {WebGLProperties} = await import(pathToFileURL(path.join(root, 'src/renderers/webgl/WebGLProperties.js')));
  const bpc = Kind.BYTES_PER_ELEMENT, width = 3, height = 3, pitch = Math.ceil(width * 4 * bpc / 8) * 8;
  const makeTexture = () => {
    // A nonzero source-view offset and padded byte rows expose accidental
    // mixing of component, pixel and byte offsets, including 16/32-bit storage.
    const data = new Kind(pitch * height / bpc + 6).subarray(2, -4);
    const texture = new T.DataTexture(data, width, height, integral ? T.RGBAIntegerFormat : T.RGBAFormat, T[name]);
    texture.unpackAlignment = 8; texture.flipY = flipY; texture.needsUpdate = true; return texture;
  };
  const a = makeTexture(), b = makeTexture(), captured = makeTexture(), d = textureDevice(), p = pool(d, {webglVersioning: true});
  const capturedDevice = textureDevice(), snapshots = createThreeComputeTextures({storage: {async whenIdle() {}, validateDispatch() {}},
    poolFactory: options => pool(capturedDevice, {...options, webglVersioning: true})});
  const bytes = texture => new Uint8Array(texture.image.data.buffer, texture.image.data.byteOffset, texture.image.data.byteLength);
  const parameters = new Map(), uploads = [], properties = WebGLProperties();
  let bound, next = 1;
  const gl = new Proxy({TEXTURE0: 0, createTexture: () => ({}), deleteTexture() {}, texParameteri() {}, generateMipmap() {}},
    {get(object, key) { if (!(key in object)) object[key] = next++; return object[key]; }});
  const state = {activeTexture() {}, bindTexture(_target, texture) { bound = texture; },
    pixelStorei(key, value) { parameters.set(key, value); }, getParameter: key => parameters.get(key) ?? 0,
    texStorage2D(_target, _levels, _format, w, h) { bound.width = w; bound.data = new Uint8Array(w * h * 4 * bpc); },
    texSubImage2D(_target, _level, x, y, w, h, _format, _type, data) {
      const row = parameters.get(gl.UNPACK_ROW_LENGTH) || w;
      const stride = Math.ceil(row * 4 * bpc / parameters.get(gl.UNPACK_ALIGNMENT)) * parameters.get(gl.UNPACK_ALIGNMENT);
      const start = (parameters.get(gl.UNPACK_SKIP_ROWS) || 0) * stride + (parameters.get(gl.UNPACK_SKIP_PIXELS) || 0) * 4 * bpc;
      const source = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      for (let iy = 0; iy < h; iy++) bound.data.set(source.subarray(start + iy * stride, start + iy * stride + w * 4 * bpc),
        ((y + iy) * bound.width + x) * 4 * bpc);
      if (w) uploads.push({origin: [x, y, 0], size: [w, h, 1]});
    }};
  const uploader = new WebGLTextures(gl, {has: () => false, get: () => null}, state, properties,
    {maxTextures: 16, maxTextureSize: 8192},
    {convert: value => value === T[name] ? gl[glType] : value === a.format ? integral ? gl.RGBA_INTEGER : gl.RGBA : value},
    {memory: {textures: 0}});
  t.after(() => { a.dispose(); b.dispose(); captured.dispose(); p.dispose(); snapshots.dispose(); });
  const callbacks = [[], [], []];
  for (const [index, texture] of [a, b, captured].entries()) texture.onUpdate = source =>
    callbacks[index].push([source.version, source.source.version, source.updateRanges.length]);
  const consume = () => {
    p.prepare([a]); uploader.setTexture2D(b, 0);
    assert.deepEqual(p.nativeTexture(a).levels[0], properties.get(b).__webglTexture.data);
    const lease = snapshots.captureBinding({texture: captured, isSampledTexture: true});
    try { assert.deepEqual(snapshots.resolve(lease).texture.levels[0], properties.get(b).__webglTexture.data); }
    finally { snapshots.release(lease); }
    assert.deepEqual(d.textureWrites.map(write => ({origin: write.destination.origin ?? [0, 0, 0], size: write.size})), uploads);
    assert.deepEqual(a.updateRanges, b.updateRanges); assert.deepEqual(callbacks[0], callbacks[1]);
    assert.deepEqual(captured.updateRanges, b.updateRanges); assert.deepEqual(callbacks[2], callbacks[1]);
  };
  for (const texture of [a, b, captured]) { bytes(texture).fill(0x37); texture.addUpdateRange(16, 4); }
  consume(); assert.ok(p.nativeTexture(a).levels[0].slice(0, width * 4 * bpc).every(value => value === 0));
  for (let frame = 0; frame < 18; frame++) {
    for (const texture of [a, b, captured]) {
      const data = bytes(texture);
      for (let i = 0; i < data.length; i++) data[i] = (frame * 29 + i * 17) & 255;
      texture.addUpdateRange(24, 0); texture.addUpdateRange(4, 4); texture.addUpdateRange(0, 3);
      texture.addUpdateRange(20, 4);
      // Unrequested edits and ranges remain CPU-only until the next request.
      if (frame % 3 !== 0) texture.needsUpdate = true;
    }
    consume();
  }
  const before = d.textureWrites.length;
  for (const texture of [a, b, captured]) { texture.addUpdateRange(4, 0); texture.needsUpdate = true; }
  consume(); assert.equal(d.textureWrites.length, before);
  const queued = [], sourceVersions = [];
  for (const [value, start] of [[0x51, 4], [0x72, 28]]) {
    for (const texture of [b, captured]) {
      bytes(texture).fill(value); texture.clearUpdateRanges(); texture.addUpdateRange(start, 4); texture.needsUpdate = true;
    }
    queued.push(snapshots.captureBinding({texture: captured, isSampledTexture: true}));
    uploader.setTexture2D(b, 0); sourceVersions.push(properties.get(b).__webglTexture.data.slice());
  }
  bytes(captured).fill(0x99);
  try {
    for (const [index, lease] of queued.entries())
      assert.deepEqual(snapshots.resolve(lease).texture.levels[0], sourceVersions[index], 'queued uploads preserve each accepted source version');
  } finally { for (const lease of queued) snapshots.release(lease); }
  assert.ok(bytes(captured).every(value => value === 0x99), 'capturing does not rewrite caller pixels');
});

for (const [name, Kind, integral] of rgbaStorageTypes)
test(`partial ${integral ? 'integer ' : ''}${name} ignores source subarray and species hooks`, () => {
  const bpc = Kind.BYTES_PER_ELEMENT, data = new Kind(16).subarray(2, 14);
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  for (let i = 0; i < bytes.length; i++) bytes[i] = i * 13 + 7;
  data.subarray = () => { throw new Error('source subarray must not execute'); };
  Object.defineProperty(data, 'constructor', {get() { throw new Error('source species must not execute'); }});
  const texture = new T.DataTexture(data, 3, 1, integral ? T.RGBAIntegerFormat : T.RGBAFormat, T[name]);
  texture.addUpdateRange(4, 4); texture.needsUpdate = true;
  const d = textureDevice(), p = pool(d, {webglVersioning: true});
  p.prepare([texture]);
  const expected = new Uint8Array(12 * bpc); expected.set(bytes.subarray(4 * bpc, 8 * bpc), 4 * bpc);
  assert.deepEqual(p.nativeTexture(texture).levels[0], expected); assert.deepEqual(texture.updateRanges, []);
  p.dispose();
  const snapshots=createThreeComputeTextures({storage:{async whenIdle(){},validateDispatch(){}},
    poolFactory:options=>pool(d,{...options,webglVersioning:true})});
  for(const partial of [true,false]){
    if(partial)texture.addUpdateRange(4,4);
    texture.needsUpdate=true;
    const lease=snapshots.captureBinding({texture,isSampledTexture:true});
    try{assert.deepEqual(snapshots.resolve(lease).texture.levels[0],partial?expected:bytes);}
    finally{snapshots.release(lease);}
  }
  snapshots.dispose();
});

for (const [name, Kind, integral] of rgbaStorageTypes)
test(`native ${integral ? 'integer ' : ''}${name} uploads keep the source full-upload range contract`, () => {
  const d = textureDevice(), p = pool(d, {nativeMedia: true});
  const data = new Kind(16), texture = new T.DataTexture(data, 2, 2, integral ? T.RGBAIntegerFormat : T.RGBAFormat, T[name]);
  const bytes = new Uint8Array(data.buffer); bytes.fill(0x31); texture.needsUpdate = true;
  p.prepare([texture]); bytes.fill(0x57); texture.addUpdateRange(4, 4); texture.needsUpdate = true; p.update([texture]);
  assert.deepEqual(p.nativeTexture(texture).levels[0], bytes);
  assert.deepEqual(texture.updateRanges, [{start: 4, count: 4}], 'WebGPUTextureUtils does not consume ranges');
  assert.deepEqual(d.textureWrites.at(-1).size, [2, 2, 1]); p.dispose();
});

test('automatic WebGL textures keep accepted sampling and shared GPU pixels until needsUpdate',()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning:true}),a=make(),b=a.clone();
  let scan=null;
  const frames=new Set(),bindings=createThreeTextureBindings(d,{three:T,textures:new Map(),autoTextures:true,ownedTextures:()=>p,
    get textureScan(){return scan;},pendingTextures:new WeakSet(),frameTextures:frames,
    fail(code,message){throw Object.assign(new Error(message),{code:'THREE_SCENE_'+code});}});
  p.prepare([a,b]);const first=bindings.binding(a),pixels=first.view.texture.levels[0].slice();
  a.image.data.fill(77);a.wrapS=T.RepeatWrapping;a.magFilter=T.LinearFilter;a.minFilter=T.LinearFilter;
  assert.equal(bindings.binding(a).view,first.view);assert.equal(bindings.binding(a).sampler,first.sampler);
  scan=new Set();const inspected=bindings.binding(a);
  assert.equal(inspected.samplerDescriptor.addressModeU,'clamp-to-edge');
  assert.equal(inspected.samplerDescriptor.magFilter,'nearest');
  p.prepare(scan);scan=null;p.update([a,b]);
  assert.deepEqual(first.view.texture.levels[0],pixels);assert.equal(d.textureWrites.length,1);assert.equal(d.textures.length,1);
  b.needsUpdate=true;p.update([b]);
  assert.ok(first.view.texture.levels[0].every(value=>value===77),'a requested alias upload updates their shared GPU image');
  assert.equal(bindings.binding(a).sampler,first.sampler,'another alias upload does not publish this Texture sampler edit');
  a.needsUpdate=true;
  assert.throws(()=>bindings.binding(a),{code:'THREE_SCENE_PREPARE'});
  p.prepare([a]);const current=bindings.binding(a);
  assert.notEqual(current.view,first.view);assert.equal(current.samplerDescriptor.addressModeU,'repeat');
  assert.equal(current.samplerDescriptor.magFilter,'linear');assert.equal(current.samplerDescriptor.minFilter,'linear');
  assert.equal(bindings.binding(b).view,first.view);assert.equal(first.view.texture.destroyed,false);
  assert.ok(frames.has(a));bindings.dispose();p.dispose();
});

test('WebGL upload versions retain prior source dimensions and mips across unrequested replacements',()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning:true}),texture=make(4,4);
  p.prepare([texture]);const first=p.binding(texture),pixels=first.view.texture.levels[0].slice();
  texture.source=new T.TextureSource({width:2,height:2,data:new Uint8Array(16).fill(91)});
  texture.mipmaps=[texture.image,{width:1,height:1,data:new Uint8Array(4).fill(37)}];
  texture.minFilter=T.NearestMipmapNearestFilter;
  p.update([texture]);p.prepare([texture]);
  assert.equal(p.binding(texture).view,first.view);assert.deepEqual(first.view.texture.levels[0],pixels);
  assert.equal(p.inspect(texture).width,4);assert.equal(p.inspect(texture).levels,1);
  assert.equal(d.textureWrites.length,1);assert.equal(d.textures.length,1);
  texture.needsUpdate=true;p.prepare([texture]);const second=p.binding(texture);
  assert.notEqual(second.view,first.view);assert.equal(second.view.texture.size[0],2);
  assert.deepEqual(second.view.texture.levels.map(level=>[...level]),[Array(16).fill(91),Array(4).fill(37)]);
  texture.mipmaps[0].data.fill(63);texture.wrapT=T.MirroredRepeatWrapping;texture.dispose();
  p.prepare([texture]);const recreated=p.binding(texture);
  assert.notEqual(recreated.view,second.view);assert.equal(recreated.samplerDescriptor.addressModeV,'mirror-repeat');
  assert.ok(recreated.view.texture.levels[0].every(value=>value===63));p.dispose();
});

test('WebGL accepted descriptor history preserves callback acknowledgment and failed-upload recovery',()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning:true}),texture=make();let calls=0;
  texture.onUpdate=source=>{
    calls++;assert.equal(source,texture);assert.equal(p.binding(source).sourceVersion,source.source.version);
    source.wrapS=T.RepeatWrapping;source.source=new T.TextureSource({width:2,height:2,data:new Uint8Array(16).fill(69)});source.needsUpdate=true;
  };
  p.prepare([texture]);const first=p.binding(texture);
  assert.equal(first.samplerDescriptor.addressModeU,'clamp-to-edge');assert.equal(first.version,texture.version);
  p.update([texture]);p.prepare([texture]);
  assert.equal(calls,1);assert.equal(d.textureWrites.length,1);assert.equal(p.binding(texture).view,first.view);
  texture.onUpdate=null;texture.needsUpdate=true;p.prepare([texture]);
  assert.equal(p.binding(texture).samplerDescriptor.addressModeU,'repeat');
  assert.ok(p.binding(texture).view.texture.levels[0].every(value=>value===69));
  const failed=make(),sentinel={};let failures=0;failed.onUpdate=()=>{failures++;throw sentinel;};
  assert.throws(()=>p.prepare([failed]),error=>error===sentinel);assert.equal(p.failed,false);
  const writes=d.textureWrites.length;p.update([failed]);
  assert.equal(failures,1);assert.equal(d.textureWrites.length,writes);
  failed.wrapS=T.MirroredRepeatWrapping;
  assert.equal(p.binding(failed).samplerDescriptor.addressModeU,'clamp-to-edge');p.dispose();
});

// Execute the pinned uploader and VideoTexture. These media and GPU boundaries
// record frame admission/parameters only; browser decoding and pixels are not run.
test('WebGL video frame and sampler histories match the retained r186 source',async()=>{
  const {WebGLTextures}=await import(pathToFileURL(path.join(root,'src/renderers/webgl/WebGLTextures.js')));
  const {WebGLProperties}=await import(pathToFileURL(path.join(root,'src/renderers/webgl/WebGLProperties.js')));
  class Video {
    constructor(callbacks=true,width=4,height=2,frame=1){
      Object.assign(this,{width,height,videoWidth:width,videoHeight:height,readyState:2,HAVE_CURRENT_DATA:2,
        frame,requests:0,cancellations:0,callbacks:new Map()});
      if(callbacks)this.requestVideoFrameCallback=fn=>{const id=++this.requests;this.callbacks.set(id,fn);return id;};
    }
    notify(){const callbacks=[...this.callbacks.values()];this.callbacks.clear();for(const fn of callbacks)fn();}
    cancelVideoFrameCallback(id){this.cancellations++;this.callbacks.delete(id);}
  }
  const previous=globalThis.HTMLVideoElement;globalThis.HTMLVideoElement=Video;
  const d=textureDevice(),p=pool(d,{webglVersioning:true}),copies=[],writes=[],allocations=[],parameters=new Map();
  const copy=d.queue.copyExternalImageToTexture;
  d.queue.copyExternalImageToTexture=(source,destination,size)=>{
    copy(source,destination,size);
    copies.push({frame:source.source.frame,size:size.slice(0,2),flipY:source.flipY});
  };
  let bound,next=1;
  const gl=new Proxy({TEXTURE0:0,createTexture(){const t={parameters:new Map()};allocations.push(t);return t;},
    deleteTexture(t){t.destroyed=true;},texParameteri(_target,key,value){bound.parameters.set(key,value);},
    generateMipmap(){}},{get(o,k){if(!(k in o))o[k]=next++;return o[k];}});
  const properties=WebGLProperties(),info={memory:{textures:0},render:{frame:0}};
  const state={activeTexture(){},bindTexture(_target,t){bound=t;},pixelStorei(key,value){parameters.set(key,value);},
    texImage2D(...args){const video=args.at(-1);
      writes.push({frame:video.frame,size:[video.videoWidth,video.videoHeight],flipY:parameters.get(gl.UNPACK_FLIP_Y_WEBGL)});}};
  const uploader=new WebGLTextures(gl,{has:()=>false},state,properties,{maxTextures:16,maxTextureSize:8192},
    {convert:value=>value===T.RGBAFormat?gl.RGBA:value===T.UnsignedByteType?gl.UNSIGNED_BYTE:value},info);
  const av=new Video(),bv=new Video(),a=new T.VideoTexture(av),b=new T.VideoTexture(bv);
  const wrap=value=>value===gl.REPEAT?'repeat':value===gl.MIRRORED_REPEAT?'mirror-repeat':'clamp-to-edge';
  const consume=()=>{
    info.render.frame++;p.prepare([a]);uploader.setTexture2D(b,0);
    assert.deepEqual(copies,writes);assert.deepEqual([a.version,a.source.version],[b.version,b.source.version]);
    const actual=p.binding(a).samplerDescriptor,expected=properties.get(b).__webglTexture.parameters;
    assert.equal(actual.addressModeU,wrap(expected.get(gl.TEXTURE_WRAP_S)));
    assert.equal(actual.addressModeV,wrap(expected.get(gl.TEXTURE_WRAP_T)));
    assert.equal(actual.magFilter,expected.get(gl.TEXTURE_MAG_FILTER)===gl.LINEAR?'linear':'nearest');
  };
  try{
    uploader.setTexture2D(b,0);assert.throws(()=>p.prepare([a]),{code:'THREE_TEXTURE_NOT_READY'});
    assert.equal(a.version,0);assert.equal(b.version,0);assert.equal(allocations.length,0);
    assert.equal(d.textures.length,0);assert.equal(copies.length,0);assert.equal(writes.length,0);
    av.notify();bv.notify();consume();const first=p.binding(a);
    // A replacement Source and edited sampling remain invisible without a version.
    const nextA=new Video(true,8,4,2),nextB=new Video(true,8,4,2);
    a.source=new T.TextureSource(nextA);b.source=new T.TextureSource(nextB);
    a.wrapS=b.wrapS=T.RepeatWrapping;a.magFilter=b.magFilter=T.NearestFilter;a.flipY=b.flipY=false;
    consume();assert.equal(p.binding(a).view,first.view);assert.equal(copies.length,1);
    a.needsUpdate=true;b.needsUpdate=true;consume();
    assert.deepEqual(p.binding(a).view.texture.size,[8,4,1]);assert.equal(copies.length,2);
    // The live fallback hook requests its own version before the source upload.
    a.image=new Video(false,2,2,3);b.image=new Video(false,2,2,3);
    a.wrapT=b.wrapT=T.MirroredRepeatWrapping;consume();const fallback=p.binding(a);
    assert.equal(copies.length,3);assert.deepEqual(fallback.view.texture.size,[2,2,1]);
    // Switching back to rVFC keeps that newly accepted fallback descriptor.
    a.image=new Video(true,4,2,4);b.image=new Video(true,4,2,4);
    a.wrapS=b.wrapS=T.ClampToEdgeWrapping;consume();
    assert.equal(p.binding(a).view,fallback.view);assert.equal(copies.length,3);
    a.needsUpdate=true;b.needsUpdate=true;consume();assert.equal(copies.length,4);
    assert.equal(av.requests,2);assert.equal(bv.requests,2);
    assert.equal(nextA.requests+nextB.requests+a.image.requests+b.image.requests,0);
    assert.equal(av.cancellations+bv.cancellations,0);
  }finally{p.dispose();if(previous===undefined)delete globalThis.HTMLVideoElement;else globalThis.HTMLVideoElement=previous;}
});

test('WebGL2 immutable-storage textures admit mipmap minFilters with generateMipmaps=false or partial mips and clamp LOD',()=>{
  const d=textureDevice(),p=pool(d,{webglVersioning:true});
  const tiffLike=make(4,4);
  tiffLike.minFilter=T.LinearMipmapLinearFilter;
  tiffLike.generateMipmaps=false;
  p.prepare([tiffLike]);
  assert.equal(p.binding(tiffLike).view.texture.levels.length,1);
  assert.equal(p.binding(tiffLike).sampler.lodMaxClamp,0);

  const partial=make(4,4);
  partial.minFilter=T.LinearMipmapLinearFilter;
  partial.generateMipmaps=false;
  partial.mipmaps=[partial.image,{width:2,height:2,data:new Uint8Array(16)}];
  p.prepare([partial]);
  assert.equal(p.binding(partial).view.texture.levels.length,2);
  assert.equal(p.binding(partial).sampler.lodMaxClamp,1);

  const tooDeep=make(2,2);
  tooDeep.minFilter=T.LinearMipmapLinearFilter;
  tooDeep.generateMipmaps=false;
  tooDeep.mipmaps=[tooDeep.image,{width:1,height:1,data:new Uint8Array(4)},{width:1,height:1,data:new Uint8Array(4)}];
  assert.throws(()=>p.prepare([tooDeep]),{code:'THREE_TEXTURE_MIPS'});
  p.dispose();

  // Standalone (webglVersioning: false) continues to reject incomplete pyramids.
  const strictD=textureDevice(),strict=pool(strictD);
  const strictTex=make(4,4);
  strictTex.minFilter=T.LinearMipmapLinearFilter;
  strictTex.generateMipmaps=false;
  assert.throws(()=>strict.prepare([strictTex]),{code:'THREE_TEXTURE_MIPS'});
  strict.dispose();
});
