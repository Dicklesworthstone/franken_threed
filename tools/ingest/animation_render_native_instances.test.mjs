import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createGpuBufferGeometry,createGpuInstanceAttributes,instanceAttributesSnapshot} from './gpu_buffer_geometry.mjs';
import {createGpuAnimationRenderer} from './animation_render.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {shadowReceiverPlanes} from './three_shadows.mjs';
const T=await import(pathToFileURL(path.join(process.env.F3D_THREE_ROOT??path.resolve('upstream/three.js'),'build/three.core.js')));
const I=()=>new T.Matrix4().elements;
const frame=draws=>({draws,colorView:{},depthView:{},viewProjection:I()});
function fixture(n=4,indexed=false){
  const d=geometryDevice(),g=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute([-.2,-.3,.5,.2,-.3,.5,0,.3,.5],3));
  if(indexed)g.setIndex([0,1,2]);
  const s=new T.InstancedMesh(g,new T.MeshBasicMaterial(),n);
  s.setColorAt(0,new T.Color(.5,.25,1));
  return {d,g,s,gpu:createGpuBufferGeometry(d,g),instances:createGpuInstanceAttributes(d,s)};
}
for(const instancing of [false,true])for(const renderBundles of [false,true])for(const indexed of [false,true])
  test(`native instance streams draw without duplication (${instancing}/${renderBundles}/${indexed})`,async()=>{
    const f=fixture(1024,indexed),{d,s,gpu,instances}=f;
    const r=await createGpuAnimationRenderer(d,{instancing,renderBundles,maxDraws:1});
    const before=d.buffers.length,m=await r.addMesh(gpu,{instances,vertexColors:false});
    assert.equal(d.buffers.length,before,'registration must not duplicate geometry/instance buffers');
    s.getMatrixAt=()=>{throw new Error('per-instance CPU traversal');};
    r.render(frame([m]));const draw=d.snapshots.at(-1)[0],stream=instanceAttributesSnapshot(instances,d);
    assert.deepEqual(draw.args,indexed?[3,1024,0,0,0]:[3,1024,0,0]);
    assert.deepEqual([...draw.streams.values()],[gpu.vertexBuffer,...stream.vertexBuffers]);
    assert.equal(m.instanceCount,1024);assert.equal(r.drawCount,1);assert.equal(r.drawCallCount,1);
    assert.deepEqual(draw.groups.get(0).offsets,[0]);
    assert.equal(draw.groups.get(0).group.layout.entries[0].buffer.type,'uniform');
    assert.deepEqual(draw.pipeline.vertex.buffers.slice(-2).map(x=>x.stepMode),['instance','instance']);
    const shader=draw.pipeline.vertex.module.code;
    assert.match(shader,/@location\(5\) instance_0: vec4<f32>/);assert.match(shader,/@location\(9\) instance_color: vec3<f32>/);
    assert.match(shader,/out.color.rgb \* instance_color/);assert.doesNotMatch(shader,/@location\(4\) color:/);
    assert.match(shader,/clip_from_local \* instance_position/);assert.doesNotMatch(shader,/instance_draws\[/);
    r.render(frame([m]));if(renderBundles)assert.equal(r.bundleDiagnostics.reuses,1);
    await r.whenIdle();r.dispose();assert.equal(instances.disposed,false);assert.equal(gpu.disposed,false);
    assert.ok(stream.vertexBuffers.every(b=>!b.destroyed));instances.dispose();gpu.dispose();
  });

for(const renderBundles of [false,true])test(`mixed automatic/native draws keep independent packet offsets (${renderBundles})`,async()=>{
  const {d,s,gpu,instances}=fixture(3,true);d.limits.minUniformBufferOffsetAlignment=512;
  const r=await createGpuAnimationRenderer(d,{instancing:true,renderBundles,maxDraws:6});
  const ordinary=await r.addMesh(gpu),native=await r.addMesh(gpu,{instances});
  const inputs=[ordinary,ordinary,native,native,ordinary,ordinary].map((mesh,i)=>({mesh,baseColor:[i/10,1,1,1]}));
  r.render(frame(inputs));const draws=d.snapshots.at(-1);
  assert.deepEqual(draws.map(x=>x.args),[[3,2,0,0,0],[3,3,0,0,0],[3,3,0,0,0],[3,2,0,0,4]]);
  assert.deepEqual(draws.map(x=>x.groups.get(0).offsets),[[],[1024],[1536],[]]);
  const buffers=draws.map(x=>x.groups.get(0).group.entries[0].resource.buffer);
  assert.ok(buffers.every(x=>x===buffers[0]),'one arena, no extra packet buffer');
  for(let i=0;i<6;i++)assert.equal(new Float32Array(draws[0].contents.get(buffers[0]).buffer)[i*128+16],Math.fround(i/10));
  s.count=0;r.render(frame(inputs));assert.equal(d.snapshots.at(-1)[1].args[1],0);
  s.count=2;r.render(frame(inputs));assert.equal(d.snapshots.at(-1)[2].args[1],2);
  assert.equal(r.drawCount,6);assert.equal(r.drawCallCount,4);
  if(renderBundles)assert.equal(r.bundleDiagnostics.builds,3,'native count is a recorded command parameter');
  await r.whenIdle();r.dispose();instances.dispose();gpu.dispose();
});

for(const renderBundles of [false,true])test(`native instance streams retain source ordinals with external fixed slots (${renderBundles})`,async t=>{
  const {d,gpu,instances}=fixture(3,true);let freed=0;
  const r=await createGpuAnimationRenderer(d,{instancing:true,renderBundles,maxDraws:4,
    createUniformPageAllocator:()=>{let offset=512;return {
      addPages(capacities){assert.deepEqual([...capacities],[1024]);},
      begin(){offset=512;},allocate(size){const selected=offset;offset+=size;return {pageIndex:0,offset:selected};},
      dispose(){freed++;},
    };}});
  t.after(()=>{r.dispose();instances.dispose();gpu.dispose();});
  const native=await r.addMesh(gpu,{instances});
  for(const tint of [.25,.75])r.render(frame([{mesh:native,baseColor:[tint,1,1,1]},native]));
  await r.whenIdle();
  for(const [index,draws]of d.snapshots.entries()){
    assert.deepEqual(draws.map(draw=>draw.args),[[3,3,0,0,0],[3,3,0,0,0]],'source matrix streams start at instance zero');
    assert.deepEqual(draws.map(draw=>draw.groups.get(0).offsets),[[512],[768]]);
    const buffer=draws[0].groups.get(0).group.entries[0].resource.buffer;
    assert.equal(new Float32Array(draws[0].contents.get(buffer).buffer)[128+16],[.25,.75][index]);
  }
  if(renderBundles)assert.deepEqual([r.bundleDiagnostics.builds,r.bundleDiagnostics.reuses],[1,1]);
  r.dispose();assert.equal(freed,1);
});

test('native color trial charges submitted vertices and keeps original ordinals across a split',async t=>{
  for(const indexed of [false,true])for(const renderBundles of [false,true]){
    const d=geometryDevice(),g=new T.BufferGeometry(),xyz=[-.2,-.3,.5,.2,-.3,.5,0,.3,.5];
    g.setAttribute('position',new T.Float32BufferAttribute(indexed?xyz:Array(300).fill(xyz).flat(),3));
    if(indexed)g.setIndex(Array(300).fill([0,1,2]).flat());
    const s=new T.InstancedMesh(g,new T.MeshBasicMaterial(),3072);
    s.setColorAt(0,new T.Color());
    for(let i=0;i<s.count;i++)s.instanceMatrix.array[i*16+12]=[0,9,23].includes(i>>>7)?0:8;
    const gpu=createGpuBufferGeometry(d,g),instances=createGpuInstanceAttributes(d,s);
    const r=await createGpuAnimationRenderer(d,{renderBundles,visualQuality:{trialInstanceGaps:true}});
    t.after(()=>{r.dispose();gpu.dispose();instances.dispose();});
    const mesh=await r.addMesh(gpu,{instances});
    const draw=(trimInstances=true,count=900)=>{
      r.render(frame([{mesh,trimInstances,count}]));
      assert.equal(r.drawCount,1);
      return d.snapshots.at(-1).map(d=>d.args);
    };
    const args=(base,n=128,first=0,count=900)=>indexed?[count,n,first,0,base]:[count,n,first,base];
    const expected=[args(0),args(1152),args(2944)];
    assert.deepEqual(draw(),expected);
    assert.deepEqual(draw(),expected);
    if(renderBundles)assert.equal(r.bundleDiagnostics.reuses,1);
    assert.deepEqual(draw(false),[args(0,3072)]);
    assert.deepEqual(draw(true,144),[args(0,3072,0,144)]);
    g.setDrawRange(6,144);gpu.update();
    assert.deepEqual(draw(),[args(0,3072,6,144)]);
    g.setDrawRange(6,894);gpu.update();
    assert.deepEqual(draw(),[0,1152,2944].map(first=>args(first,128,6,894)));
    await r.whenIdle();
  }
});

test('fitted sun bounds preserve original ordinals, partial GPU uploads and bundle identity',async t=>{
  const {d,s,gpu,instances}=fixture(12288,true);
  const depth=await createGpuAnimationRenderer(d,{format:null,renderBundles:true});
  t.after(()=>{depth.dispose();gpu.dispose();instances.dispose();});
  const mesh=await depth.addMesh(gpu,{instances});
  const clip=new T.Matrix4().makeScale(2,1,1).elements;
  const planes=shadowReceiverPlanes(T,clip,I(),1024,3);
  assert.ok(planes[2]>.55 && planes[2]<.56);
  assert.equal(shadowReceiverPlanes(T,Array(16).fill(0),I(),1024,3),null);
  const render=receiverPlanes=>{
    depth.render({depthView:{},viewProjection:I(),draws:[{mesh,trimInstances:true}],receiverPlanes});
    return d.snapshots.at(-1).map(d=>[d.args[4],d.args[1]]);
  };
  const move=(at,x,n=16)=>{
    const m=new T.Matrix4().makeTranslation(x,0,0);
    for(let i=at;i<at+n;i++)s.setMatrixAt(i,m);
  };
  move(0,.8,s.count);
  for(const i of [0,64,192])move(i,0);
  s.instanceMatrix.needsUpdate=true;instances.update();
  const expected=[[0,16],[64,16],[192,16]];
  assert.deepEqual(render(planes),expected);
  assert.deepEqual(render(planes),expected);
  assert.equal(depth.bundleDiagnostics.reuses,1);
  move(0,.8); // CPU only. The depth map must still see this block.
  move(64,.8);move(128,.74); // just inside the PCSS margin
  s.instanceMatrix.addUpdateRange(64*16,80*16);
  s.instanceMatrix.needsUpdate=true;instances.update();
  assert.deepEqual(render(planes),[[0,16],[128,16],[192,16]]);
  assert.deepEqual(render(null),[[0,s.count]]);
  await depth.whenIdle();
});

test('each depth view selects its own original instance range independently of the color pass',async t=>{
  const {d,s,gpu,instances}=fixture(768,true);
  for(let i=0;i<s.count;i++)s.setMatrixAt(i,new T.Matrix4().makeTranslation(3*(Math.floor(i/128)-1),0,0));
  s.instanceMatrix.needsUpdate=true;instances.update();
  const color=await createGpuAnimationRenderer(d,{renderBundles:true});
  const depth=await createGpuAnimationRenderer(d,{format:null,renderBundles:true});
  t.after(()=>{color.dispose();depth.dispose();gpu.dispose();instances.dispose();});
  const mesh=await color.addMesh(gpu,{instances}),caster=await depth.addMesh(gpu,{instances});
  color.render(frame([{mesh,trimInstances:true}]));
  for(const x of [6,9]){
    const viewProjection=new T.Matrix4().makeTranslation(-x,0,0).elements;
    depth.render({depthView:{},viewProjection,draws:[{mesh:caster,trimInstances:true}]});
  }
  color.render(frame([{mesh,trimInstances:true}]));
  assert.deepEqual(d.snapshots.map(p=>p[0].args),[128,384,512,128].map(i=>[3,128,0,0,i]));
  await color.whenIdle();await depth.whenIdle();
});

test('source byte versions and partial instance uploads survive queued old/new submissions and bundle reuse',async()=>{
  const {d,s,gpu,instances}=fixture(),r=await createGpuAnimationRenderer(d,{instancing:true,renderBundles:true});
  const m=await r.addMesh(gpu,{instances}),matrix=instanceAttributesSnapshot(instances,d).vertexBuffers[0];
  r.render(frame([m]));
  s.instanceMatrix.array[12]=.75;s.instanceMatrix.array[13]=.5;instances.update();r.render(frame([m]));
  assert.equal(new Float32Array(d.snapshots.at(-1)[0].contents.get(matrix).buffer)[12],0,'unrequested CPU edit');
  s.instanceMatrix.addUpdateRange(12,1);s.instanceMatrix.needsUpdate=true;instances.update();r.render(frame([m]));
  let bytes=new Float32Array(d.snapshots.at(-1)[0].contents.get(matrix).buffer);
  assert.equal(bytes[12],.75);assert.equal(bytes[13],0,'partial upload must not expose CPU neighbor');
  assert.equal(new Float32Array(d.snapshots[0][0].contents.get(matrix).buffer)[12],0,'earlier submission history');
  assert.equal(r.bundleDiagnostics.builds,1);assert.equal(r.bundleDiagnostics.reuses,2);
  s.dispose();assert.throws(()=>r.render(frame([m])),{code:'GEOMETRY_GPU_RELEASED'});
  instances.update();r.render(frame([m]));assert.notEqual(d.snapshots.at(-1)[0].streams.get(1),matrix);
  assert.equal(r.bundleDiagnostics.builds,2);await r.whenIdle();r.dispose();instances.dispose();gpu.dispose();
});

for(const shading of ['unlit','lambert','phong','toon','metallic-roughness'])
  test(`source instancing reaches ${shading} shader variants`,async()=>{
    const {d,g,s,gpu,instances}=fixture();
    g.setAttribute('normal',new T.Float32BufferAttribute([0,0,1,0,0,1,0,0,1],3));
    g.setAttribute('tangent',new T.Float32BufferAttribute([1,0,0,1,1,0,0,1,1,0,0,1],4));
    g.setAttribute('uv',new T.Float32BufferAttribute([0,0,1,0,.5,1],2));gpu.update();
    s.setMatrixAt(0,new T.Matrix4().makeRotationY(.25).scale(new T.Vector3(2,3,.5)));s.instanceMatrix.needsUpdate=true;instances.update();
    const r=await createGpuAnimationRenderer(d,{instancing:true,shadows:true,environment:true});
    const m=await r.addMesh(gpu,{instances,shading,...(shading==='unlit'?{}:{normalTexture:{view:{},sampler:{}}})});
    r.render({...frame([m]),lighting:{cameraPosition:[0,0,3],lights:[]}});
    const shader=d.snapshots.at(-1)[0].pipeline.vertex.module.code;
    assert.match(shader,/let instance_matrix/);assert.doesNotMatch(shader,/instance_draws\[/);
    if(shading!=='unlit'){
      assert.match(shader,/instance_basis \* \(normal \/ vec3<f32>\(dot\(instance_0.xyz/);
      assert.match(shader,/world_from_local \* vec4<f32>\(instance_basis \* tangent.xyz/);
      assert.match(shader,/world_from_local \* instance_position/);
      assert.ok(d.pipelines.filter(p=>p.label.includes('~')).every(p=>p.vertex.buffers.at(-1).stepMode==='instance'));
    }
    await r.whenIdle();r.dispose();instances.dispose();gpu.dispose();
  });

test('native layouts and active counts fail closed before frame uploads, and can be re-registered',async()=>{
  const {d,s,gpu,instances}=fixture(),r=await createGpuAnimationRenderer(d,{instancing:true}),m=await r.addMesh(gpu,{instances});
  await assert.rejects(r.addMesh(gpu,{instances:{}}),{code:'GEOMETRY_GPU_SHAPE'});
  const foreign=await createGpuAnimationRenderer(geometryDevice());
  await assert.rejects(foreign.addMesh(gpu,{instances}),{code:'GEOMETRY_GPU_DEVICE'});foreign.dispose();
  const writes=d.writes.length;s.count=5;
  assert.throws(()=>r.render(frame([m])),{code:'GEOMETRY_GPU_SHAPE'});assert.equal(d.writes.length,writes);s.count=4;
  s.instanceColor=null;instances.update();const after=d.writes.length;
  assert.throws(()=>r.render(frame([m])),{code:'ANIMATION_RENDER_GEOMETRY'});assert.equal(d.writes.length,after);
  const replacement=await r.addMesh(gpu,{instances});r.render(frame([replacement]));
  assert.doesNotMatch(d.snapshots.at(-1)[0].pipeline.vertex.module.code,/instance_color/);
  assert.equal(r.failed,false);await r.whenIdle();r.dispose();instances.dispose();gpu.dispose();
});

test('instance layout changes during asynchronous registration do not publish stale mesh handles',async()=>{
  const {d,s,gpu,instances}=fixture(),r=await createGpuAnimationRenderer(d),pending=[];
  d.createRenderPipelineAsync=desc=>new Promise(resolve=>pending.push(()=>resolve(desc)));
  const building=r.addMesh(gpu,{instances});assert.ok(pending.length);
  s.instanceColor=null;instances.update();for(const resolve of pending)resolve();
  await assert.rejects(building,{code:'ANIMATION_RENDER_GEOMETRY'});assert.equal(r.meshCount,0);
  r.dispose();instances.dispose();gpu.dispose();
});

test('native source attribute locations obey the actual device slot limit',async()=>{
  const {d,s,gpu,instances}=fixture(),r=await createGpuAnimationRenderer(d);
  d.limits.maxVertexAttributes=9;
  await assert.rejects(r.addMesh(gpu,{instances}),{code:'ANIMATION_RENDER_LIMIT'});
  s.instanceColor=null;instances.update();const mesh=await r.addMesh(gpu,{instances});
  r.render(frame([mesh]));await r.whenIdle();r.dispose();instances.dispose();gpu.dispose();
});
