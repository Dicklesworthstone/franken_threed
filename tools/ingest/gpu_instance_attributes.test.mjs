import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createGpuBufferGeometry,bufferGeometrySnapshot,createGpuInstanceAttributes,instanceAttributesSnapshot} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
import {buildStaticShadowSignature} from './three_shadows.mjs';
const root=process.env.F3D_THREE_ROOT??path.resolve('upstream/three.js');
const T=await import(pathToFileURL(path.join(root,'build/three.core.js')));
const {WebGLAttributes}=await import(pathToFileURL(path.join(root,'src/renderers/webgl/WebGLAttributes.js')));
const source=(n=4)=>new T.InstancedMesh(new T.BufferGeometry(),new T.MeshBasicMaterial(),n);
test('solid shadow depth tracks resident instance matrices independently of RGB uploads',t=>{
  const d=geometryDevice(),s=source(),m=s.instanceMatrix;
  s.setColorAt(0,new T.Color(1,0,0));
  const instances=createGpuInstanceAttributes(d,s);
  t.after(()=>instances.dispose());
  const frame={viewProjection:new T.Matrix4().elements},mesh={};
  const signature=(previous,solidDepth=true,extra={})=>buildStaticShadowSignature(frame,
    [{mesh,worldMatrix:frame.viewProjection,...extra}],()=>({instances,solidDepth}),previous);
  const original=signature(),mask=signature(null,false),hashed=signature(null,true,{hashedAlpha:true});
  m.array[12]=8;
  s.instanceColor.array[0]=0;
  s.instanceColor.addUpdateRange(0,1);s.instanceColor.needsUpdate=true;
  instances.update();
  assert.equal(signature(original),original,'pending CPU transform and published RGB');
  assert.notEqual(signature(mask,false),mask);
  assert.notEqual(signature(hashed,true,{hashedAlpha:true}),hashed);
  m.addUpdateRange(12,1);m.needsUpdate=true;instances.update();
  const moved=signature(original);
  assert.notEqual(moved,original,'partial matrix publication');
  s.count--;
  assert.notEqual(signature(moved),moved,'tail change without an upload');
  s.count++;
  s.instanceMatrix=m.clone();s.instanceMatrix.array[12]=0;
  instances.update();
  const replaced=signature(moved);
  assert.notEqual(replaced,moved);
  s.instanceMatrix=m;instances.update();
  assert.notEqual(signature(replaced),replaced,'return to a resident attribute');
  s.dispose();instances.update();
  assert.notEqual(signature(moved),moved,'new residency');
  const fresh=signature();
  m.array[12]=3;m.needsUpdate=true;
  m.onUpload(()=>{throw Error('after matrix write');});
  assert.throws(()=>instances.update(),/after matrix write/);
  assert.notEqual(signature(fresh),fresh,'a failed callback cannot undo an issued write');
});
test('growing instance ranges reuse resident blocks and retest every view including interior islands',t=>{
  const d=geometryDevice(),s=source(3072),m=s.instanceMatrix;
  s.geometry=new T.BoxGeometry();
  const x=i=>16*i+12,clip=new T.Matrix4().elements;
  for(let i=0;i<s.count;i++)m.array[x(i)]=8;
  const g=createGpuBufferGeometry(d,s.geometry),shape=bufferGeometrySnapshot(g,d);
  const owner=createGpuInstanceAttributes(d,s),other=createGpuInstanceAttributes(d,s);
  t.after(()=>{owner.dispose();other.dispose();g.dispose();});
  function range(n,view=clip,stream=owner){
    s.count=n;
    return instanceAttributesSnapshot(stream,d).visibleInstances(shape,view,0,n)??{first:0,count:n};
  }
  for(let i=1;i<=24;i++)assert.equal(range(i*128).count,0);
  assert.equal(owner.diagnostics.instanceRefits,24);
  assert.equal(owner.shadowBytes-owner.bufferBytes,24*49);
  assert.equal(range(3072,new T.Matrix4().makeTranslation(-8,0,0).elements).count,3072);
  assert.equal(owner.diagnostics.instanceRefits,24);
  function publish(...ids){
    for(const i of ids)m.addUpdateRange(x(i),1);
    m.needsUpdate=true;owner.update();
  }
  for(const block of [0,9,23])for(let i=0;i<128;i++)m.array[x(block*128+i)]=0;
  for(const block of [0,9,23])m.addUpdateRange(block*128*16,128*16);
  publish();
  assert.equal(range(3072).count,3072);
  assert.equal(range(3072,clip,other).count,0);
  // Expose each block as the last block to ask the real visibility
  // predicate directly. Missing all three probes cannot exclude block 9.
  for(const [block,end] of [[4,128],[12,1280],[20,1280],[23,3072]])
    assert.equal(range((block+1)*128).count,end);
  assert.equal(range(513).count,128);
  m.array[x(512)]=0;owner.update();
  assert.equal(range(513).count,128);
  publish(513);assert.equal(range(513).count,128);
  publish(512);assert.equal(range(513).count,513);
  assert.equal(range(512).count,128);
  assert.equal(range(640).count,640);
  assert.equal(range(3072).count,3072);
  assert.equal(range(3072,clip,other).count,0);
  const limited=createGpuInstanceAttributes(d,s,{maxBytes:3072*64+3*49});
  t.after(()=>limited.dispose());
  assert.equal(range(256,clip,limited).count,128);
  assert.equal(range(384,clip,limited).count,128);
  assert.equal(limited.shadowBytes-limited.bufferBytes,3*49);
  assert.equal(range(512,clip,limited).count,512,'decline when another block would exceed the budget');
  assert.equal(range(384,clip,limited).count,128);
  assert.equal(limited.diagnostics.instanceRefits,3);
});

test('interior range trial never infers a missing block from a probe or a stale view',t=>{
  const d=geometryDevice(),s=source(300*128),m=s.instanceMatrix;
  s.geometry=new T.BoxGeometry();
  const g=createGpuBufferGeometry(d,s.geometry),shape=bufferGeometrySnapshot(g,d);
  const owner=createGpuInstanceAttributes(d,s),eye=new T.Matrix4().elements;
  t.after(()=>{owner.dispose();g.dispose();});
  function field(n,visible){
    s.count=n;
    for(let i=0;i<n;i++)m.array[16*i+12]=visible.includes(i>>>7)?0:8;
    m.needsUpdate=true;owner.update();
  }
  function select(vertices=2901,clip=eye){
    return instanceAttributesSnapshot(owner,d).visibleInstances(shape,clip,0,s.count,null,vertices);
  }
  field(3072,[0,9,23]);
  assert.equal(select(144),null);
  assert.deepEqual(select().spans,[0,128,1152,128,2944,128]);
  assert.deepEqual(select(2901,new T.Matrix4().makeTranslation(-8,0,0).elements),{first:128,count:2816});
  for(const count of [NaN,Infinity,-1,.5,Number.MAX_SAFE_INTEGER])assert.equal(select(count),null);
  field(3072,[0,4,9,12,20,23]);
  const before=owner.diagnostics.instanceRefits;
  assert.equal(select(),null);
  assert.equal(owner.diagnostics.instanceRefits-before,5,'dense probes stop after both ends and three samples');
  field(1024,[0,3,4,5,6,7]);
  assert.equal(select(1024),null);
  assert.deepEqual(select(1025).spans,[0,128,384,640]);
  field(1025,[0,3,4,5,6,7,8]);
  assert.equal(select(),null,'less than one quarter saved');
  field(1024,[0,2,3,4,5,6,7]);
  assert.equal(select(),null,'keep one-block holes');
  field(3072,[10,13,14,15,16,17]);
  assert.deepEqual(select(1024),{first:1280,count:1024},'charge after end trimming');
  field(3072,[]);
  assert.deepEqual(select(),{first:0,count:0});
  field(3072,[3]);
  assert.deepEqual(select(),{first:384,count:128});
  field(3071,[0,4,9,14,18,23]);
  assert.deepEqual(select().spans,[0,128,512,128,1152,128,1792,1279]);
  field(300*128,[0,210,288,299]);
  assert.deepEqual(select().spans,[0,128,210*128,90*128],'a scan cap keeps the tail');
  m.array[16*12*128+12]=NaN;
  m.needsUpdate=true;owner.update();
  assert.equal(select(),null);
  let seed=211;
  for(let run=0;run<48;run++){
    const visible=[];
    for(let i=0;i<32;i++)if((seed=(Math.imul(seed,1664525)+1013904223)>>>0)<0x50000000)visible.push(i);
    field(4095-run,visible);
    const choice=select();
    if(!choice)continue;
    const spans=choice.spans??[choice.first,choice.count];
    assert.ok(spans.length<=8 && spans.length%2===0);
    for(let i=0;i<spans.length;i+=2){
      assert.ok(spans[i]>=(i?spans[i-2]+spans[i-1]:0) && spans[i]+spans[i+1]<=s.count);
    }
    for(const b of visible)for(let j=b*128;j<Math.min(s.count,(b+1)*128);j++)
      assert.ok(spans.some((x,i)=>!(i%2) && j>=x && j<x+spans[i+1]));
  }
});

test('instance block bounds follow resident matrix and position bytes, including partial writes',()=>{
  const d=geometryDevice(), s=source(513);
  s.geometry=new T.BoxGeometry();
  s.setColorAt(0,new T.Color());
  for(let i=0;i<513;i++)s.instanceMatrix.array[i*16+12]=5;
  const owner=createGpuInstanceAttributes(d,s), gpu=createGpuBufferGeometry(d,s.geometry);
  const clip=new T.Matrix4().elements, matrix=s.instanceMatrix;
  const range=()=>{
    const inst=instanceAttributesSnapshot(owner,d);
    return inst.visibleInstances(bufferGeometrySnapshot(gpu,d),clip,0,inst.instanceCount)??{first:0,count:s.count};
  };
  for(const count of [0,1,127,128,129,512,513]){
    s.count=count;
    assert.deepEqual(range(),{first:0,count:0});
  }
  const refits=owner.diagnostics.instanceRefits;
  matrix.array[12]=0;
  s.instanceColor.needsUpdate=true;
  owner.update();
  assert.equal(range().count,0);
  assert.equal(owner.diagnostics.instanceRefits,refits);
  // One accepted span touches two blocks. A CPU-only edit in a third
  // remains invisible. One box just touches the right clip plane.
  matrix.array[16*127+12]=1.5;
  matrix.array[16*128+12]=0;
  matrix.array[16*512+12]=0;
  matrix.addUpdateRange(16*127+12,17);matrix.needsUpdate=true;owner.update();
  assert.deepEqual(range(),{first:0,count:256});
  assert.equal(owner.diagnostics.instanceRefits,refits+2);
  matrix.array[16*127+12]=5;
  matrix.addUpdateRange(16*127+12,1);matrix.needsUpdate=true;
  matrix.onUpload(()=>{throw Error('after write');});
  assert.throws(()=>owner.update(),/after write/);
  assert.deepEqual(range(),{first:128,count:128});
  matrix.onUpload(()=>{});
  matrix.addUpdateRange(16*512+12,1);owner.update();
  assert.deepEqual(range(),{first:128,count:385});
  s.count=129;assert.deepEqual(range(),{first:128,count:1});
  s.count=513;assert.deepEqual(range(),{first:128,count:385});
  const pos=s.geometry.attributes.position;
  for(let i=0;i<pos.count;i++)pos.setX(i,pos.getX(i)-5);
  gpu.update();assert.equal(range().first,128);
  pos.needsUpdate=true;gpu.update();
  assert.deepEqual(range(),{first:0,count:512});
  matrix.array[0]=NaN;matrix.needsUpdate=true;owner.update();
  assert.deepEqual(range(),{first:0,count:513});
  assert.equal(owner.shadowBytes-owner.bufferBytes,5*49);
  s.dispose();assert.equal(owner.shadowBytes,0);
  assert.throws(range,{code:'GEOMETRY_GPU_RELEASED'});
  owner.dispose();gpu.dispose();
});

test('instance culling follows large resident position changes without exposing pending edits',t=>{
  const d=geometryDevice(),s=source(513),history=createWebGLInstanceHistory({geometry:true});
  const pos=new T.BufferAttribute(new Float32Array(6000*3),3);
  s.geometry.setAttribute('position',pos).setIndex([0,1,2]);
  for(let i=128;i<513;i++)s.instanceMatrix.array[i*16+12]=5;
  const gpu=createGpuBufferGeometry(d,s.geometry,{sceneOwnedBuffers:true,instanceHistory:history});
  const owner=createGpuInstanceAttributes(d,s),clip=new T.Matrix4().elements;
  t.after(()=>{owner.dispose();gpu.dispose();history.dispose();});
  const range=()=>instanceAttributesSnapshot(owner,d).visibleInstances(bufferGeometrySnapshot(gpu,d),clip,0,s.count);
  assert.deepEqual(range(),{first:0,count:128});
  for(let i=0;i<3;i++)pos.setX(i,-5);
  gpu.update();assert.deepEqual(range(),{first:0,count:128});
  pos.needsUpdate=true;gpu.update();
  assert.deepEqual(range(),{first:128,count:385});
});

test('late instance color storage takes precedence over cached range bounds',()=>{
  const d=geometryDevice(),s=source(513),maxBytes=513*(64+12);
  s.geometry=new T.BoxGeometry();
  const gpu=createGpuBufferGeometry(d,s.geometry),owner=createGpuInstanceAttributes(d,s,{maxBytes});
  const clip=new T.Matrix4().makeTranslation(5,0,0).elements;
  const range=()=>instanceAttributesSnapshot(owner,d).visibleInstances(bufferGeometrySnapshot(gpu,d),clip,0,s.count);
  assert.deepEqual(range(),{first:0,count:0});
  assert.equal(owner.shadowBytes-owner.bufferBytes,5*49);
  s.setColorAt(0,new T.Color());
  owner.update();
  assert.equal(owner.bufferBytes,maxBytes);
  assert.equal(owner.shadowBytes,maxBytes);
  assert.equal(range(),null,'draw all instances when bounds no longer fit');
  owner.dispose();gpu.dispose();
});

test('shear, reflection, perspective and reversed depth guard clip boundaries',()=>{
  const device=geometryDevice(),s=source(513),matrix=new T.Matrix4();
  s.geometry=new T.BoxGeometry();s.geometry.computeBoundingBox();
  const geometry=createGpuBufferGeometry(device,s.geometry),shape=bufferGeometrySnapshot(geometry,device);
  for(let i=0;i<s.count;i++){
    matrix.makeScale(-1.5,.5,2);
    matrix.elements[4]=3;
    matrix.setPosition(i-256,.05*i-12,0);
    s.setMatrixAt(i,matrix);
  }
  const gpu=createGpuInstanceAttributes(device,s),instance=instanceAttributesSnapshot(gpu,device);
  const frustum=new T.Frustum(),box=new T.Box3(),object=new T.Matrix4().makeRotationY(.3);
  for(const reverse of [false,true])for(const x of [-256,-128,0,127,255,800]){
    const clip=new T.Matrix4().makePerspective(-.1,.1,.1,-.1,.1,150,T.WebGPUCoordinateSystem,reverse)
      .multiply(new T.Matrix4().makeTranslation(-x,0,-30)).multiply(object);
    frustum.setFromProjectionMatrix(clip,T.WebGPUCoordinateSystem,reverse);
    const span=instance.visibleInstances(shape,new Float32Array(clip.elements),0,s.count);
    assert.ok(span);
    for(let i=0;i<s.count;i++){
      s.getMatrixAt(i,matrix);
      if(frustum.intersectsBox(box.copy(s.geometry.boundingBox).applyMatrix4(matrix)))
        assert.ok(i>=span.first && i<span.first+span.count);
    }
  }
  assert.equal(instance.visibleInstances(shape,new Float32Array(16).fill(NaN),0,s.count),null);
  assert.equal(instance.visibleInstances(null,matrix.elements,0,s.count),null);
  gpu.dispose();geometry.dispose();
});

test('resident block query contains every intersecting r186 box across moving H5 views',t=>{
  const d=geometryDevice(),s=source(10000),m=new T.Matrix4(),bounds=new T.Box3(),frustum=new T.Frustum();
  s.geometry=new T.BoxGeometry();s.geometry.computeBoundingBox();
  const gpu=createGpuBufferGeometry(d,s.geometry),shape=bufferGeometrySnapshot(gpu,d);
  const owner=createGpuInstanceAttributes(d,s,{sceneOwnedBuffers:true});
  const camera=new T.PerspectiveCamera(60,1,.1,100);
  camera.coordinateSystem=T.WebGPUCoordinateSystem;
  const vp=new T.Matrix4(),clip=new Float32Array(16),excluded=[];
  let refitMs=0,warmMs=0;
  for(const aspect of [16/9,1,9/16]){
    camera.aspect=aspect;camera.updateProjectionMatrix();
    let skipped=0;
    for(let frame=0;frame<26;frame++){
      const time=frame;
      camera.position.set(Math.sin(time/4)*10,8+Math.cos(time/2)*2,Math.cos(time/4)*10);
      camera.lookAt(-8*Math.sin(time/4),0,-8*Math.cos(time/2));camera.up.x=Math.sin(time/400);
      camera.updateMatrixWorld();
      vp.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
      clip.set(vp.elements);frustum.setFromProjectionMatrix(vp,T.WebGPUCoordinateSystem);
      for(let i=0;i<s.count;i++){
        const seed=(i*16807%21401)/21401;
        m.makeScale(1,2,1).setPosition(49.5-Math.floor(i/100),Math.abs(Math.sin(time*2+3*seed)),49.5-i%100);
        s.setMatrixAt(i,m);
      }
      s.instanceMatrix.needsUpdate=true;owner.update();
      const stream=instanceAttributesSnapshot(owner,d);
      const start=performance.now();
      const result=stream.visibleInstances(shape,clip,0,s.count);
      const mid=performance.now();
      const again=stream.visibleInstances(shape,clip,0,s.count);
      warmMs+=performance.now()-mid;refitMs+=mid-start;
      assert.deepEqual(again,result);
      if(!result)continue;
      skipped+=s.count-result.count;
      const matrices=new Float32Array(stream.vertexBuffers[0].data);
      for(let i=0;i<s.count;i++){
        if(i>=result.first && i<result.first+result.count)continue;
        m.fromArray(matrices,16*i);
        bounds.copy(s.geometry.boundingBox).applyMatrix4(m);
        assert.ok(!frustum.intersectsBox(bounds),[aspect,frame,i]);
      }
    }
    assert.ok(skipped>0);excluded.push(skipped);
  }
  t.diagnostic(JSON.stringify({excluded,refitMs,warmMs,bytes:owner.shadowBytes-owner.bufferBytes}));
  owner.dispose();gpu.dispose();
});

function oracle(){
  let bound;
  return WebGLAttributes({createBuffer:()=>({}),bindBuffer(_t,b){bound=b;},
    bufferData(_t,a){bound.bytes=new Uint8Array(a.buffer,a.byteOffset,a.byteLength).slice();},
    bufferSubData(_t,offset,a,start=0,count=0){
      bound.bytes.set(new Uint8Array(a.buffer,a.byteOffset+4*start,4*(count||a.length-start)),offset);
    },deleteBuffer(b){b.deleted=true;}});
}
const contents=(owner,d)=>instanceAttributesSnapshot(owner,d).vertexBuffers.map(b=>new Uint8Array(b.data));

test('instance matrices and colors follow the complete pinned WebGLAttributes uploader over 80 frames',async()=>{
  const a=source(),b=source(),d=geometryDevice(),gl=oracle();
  a.setColorAt(0,new T.Color());b.setColorAt(0,new T.Color());
  const events=[[],[]];
  for(const [i,s] of [a,b].entries())for(const field of ['instanceMatrix','instanceColor']){
    s[field].addUpdateRange(0,1);
    s[field].onUpload(function(){events[i].push([field,this.version,this.updateRanges.map(r=>({...r}))]);});
  }
  const owner=createGpuInstanceAttributes(d,a),buffers=instanceAttributesSnapshot(owner,d).vertexBuffers;
  for(const field of ['instanceMatrix','instanceColor'])gl.update(b[field],0);
  let state=8128;const random=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state;};
  for(let frame=0;frame<80;frame++){
    for(const field of ['instanceMatrix','instanceColor']){
      const x=a[field],y=b[field];
      for(let i=0;i<x.array.length;i++)x.array[i]=y.array[i]=(random()%1000)/100;
      x.clearUpdateRanges();y.clearUpdateRanges();
      if(frame%4){
        // Initial full upload, source +1 gap merging, zero-length tail uploads,
        // unrelated CPU changes and no-upload frames all retain their histories.
        if(frame%3)for(const start of [5,3,2])for(const z of [x,y])z.addUpdateRange(start,frame%5?1:0);
        x.needsUpdate=true;y.needsUpdate=true;
      }
    }
    a.count=frame%5;owner.update();
    for(const [i,field] of ['instanceMatrix','instanceColor'].entries()){
      gl.update(b[field],0);
      assert.deepEqual(contents(owner,d)[i],gl.get(b[field]).buffer.bytes,`${frame}/${field}`);
      assert.deepEqual(a[field].updateRanges,b[field].updateRanges);
    }
    assert.deepEqual(events[0],events[1]);
    assert.equal(instanceAttributesSnapshot(owner,d).instanceCount,a.count);
    assert.deepEqual(instanceAttributesSnapshot(owner,d).vertexBuffers,buffers);
  }
  assert.equal(owner.bufferBytes,4*(64+12));assert.equal(owner.shadowBytes,owner.bufferBytes);
  await owner.whenIdle();owner.dispose();
});

test('instances are branded, device-bound and independent from shared source geometry lifetime',()=>{
  const d=geometryDevice(),s=source(),owner=createGpuInstanceAttributes(d,s),first=owner.vertexBuffer;
  assert.throws(()=>instanceAttributesSnapshot({},d),{code:'GEOMETRY_GPU_SHAPE'});
  assert.throws(()=>instanceAttributesSnapshot(owner,geometryDevice()),{code:'GEOMETRY_GPU_DEVICE'});
  s.geometry.dispose();assert.equal(first.destroyed,false);
  s.dispose();assert.equal(first.destroyed,true);assert.equal(owner.bufferBytes,0);
  assert.throws(()=>instanceAttributesSnapshot(owner,d),{code:'GEOMETRY_GPU_RELEASED'});
  s.instanceMatrix.array[12]=7;owner.update();assert.notEqual(owner.vertexBuffer,first);
  assert.equal(new Float32Array(owner.vertexBuffer.data)[12],7);assert.equal(owner.disposed,false);
  owner.dispose();assert.equal(s.instanceMatrix.array[12],7);
});

test('live counts are bounded and do not upload, resize or repack instance storage',()=>{
  const d=geometryDevice(),s=source(),owner=createGpuInstanceAttributes(d,s),count=d.writes.length;
  for(const value of [0,4,1,3]){s.count=value;assert.equal(instanceAttributesSnapshot(owner,d).instanceCount,value);}
  assert.equal(d.writes.length,count);
  for(const value of [-1,5,Infinity,1.5]){
    s.count=value;assert.throws(()=>instanceAttributesSnapshot(owner,d),{code:'GEOMETRY_GPU_SHAPE'});
    assert.throws(()=>owner.update(),{code:'GEOMETRY_GPU_SHAPE'});assert.equal(d.writes.length,count);
  }
  s.count=0;owner.dispose();
});

test('matrix and color admission, budget and resize failures happen before either stream uploads',()=>{
  const d=geometryDevice(),s=source(),owner=createGpuInstanceAttributes(d,s,{maxBytes:304,maxAttributes:2});
  s.instanceMatrix.array[12]=8;s.instanceMatrix.needsUpdate=true;
  s.instanceColor=new T.InstancedBufferAttribute(new Float32Array(9),3);
  let n=d.writes.length;
  assert.throws(()=>owner.update(),{code:'GEOMETRY_GPU_SHAPE'});assert.equal(d.writes.length,n);
  s.instanceColor=new T.InstancedBufferAttribute(new Float32Array(12).fill(1),3);owner.update();
  assert.equal(new Float32Array(owner.vertexBuffer.data)[12],8);assert.equal(owner.bufferBytes,304);
  s.instanceMatrix=new T.InstancedBufferAttribute(new Float32Array(64),16);
  n=d.writes.length;assert.throws(()=>owner.update(),{code:'GEOMETRY_GPU_LIMIT'});assert.equal(d.writes.length,n);
  assert.equal(owner.failed,false);owner.dispose();
});

test('instance shape refuses silent divisors, quantization, per-instance morphs and malformed storage',()=>{
  for(const mutate of [s=>s.instanceMatrix.meshPerAttribute=2,s=>s.instanceMatrix.normalized=true,
      s=>s.instanceMatrix.array=new Uint32Array(64),s=>s.instanceMatrix.count=3,
      s=>s.morphTexture={},s=>s.instanceMatrix=new T.BufferAttribute(new Float32Array(64),16)]){
    const d=geometryDevice(),s=source();mutate(s);
    assert.throws(()=>createGpuInstanceAttributes(d,s));assert.equal(d.writes.length,0);assert.equal(d.buffers.length,0);
  }
});

test('instance upload callback exceptions retain successful writes and source version ordering',()=>{
  const s=source(),d=geometryDevice(),owner=createGpuInstanceAttributes(d,s),a=s.instanceMatrix;
  const error=new Error('callback');a.array[12]=9;a.addUpdateRange(12,1);a.needsUpdate=true;
  a.onUpload(()=>{throw error;});assert.throws(()=>owner.update(),e=>e===error);
  assert.equal(new Float32Array(owner.vertexBuffer.data)[12],9);assert.equal(a.updateRanges.length,0);
  a.array[13]=8;a.onUpload(()=>{});owner.update();assert.equal(new Float32Array(owner.vertexBuffer.data)[13],8);
  assert.equal(owner.failed,false);owner.dispose();
});

test('instance ownership observes queue failure, source disposal and device loss',async()=>{
  for(const mode of ['write','scope','completion','loss']){
    const d=geometryDevice(),s=source(),owner=createGpuInstanceAttributes(d,s);await owner.whenIdle();
    if(mode==='loss')d.lose();
    else if(mode==='completion'){d.completion=Promise.reject(new Error('queue'));d.completion.catch(()=>{});}
    else {s.instanceMatrix.needsUpdate=true;
      if(mode==='write'){d.writeError=new Error('write');assert.throws(()=>owner.update(),/write/);}
      else {d.scopeError={message:'validation'};owner.update();}}
    await assert.rejects(owner.whenIdle());assert.equal(owner.failed,true);assert.equal(owner.bufferBytes,0);
    assert.ok(d.buffers.every(b=>b.destroyed));owner.dispose();
  }
});

test('disposal settles an instance wait even if the borrowed queue never completes',async()=>{
  const d=geometryDevice(),s=source(),owner=createGpuInstanceAttributes(d,s);
  d.completion=new Promise(()=>{});const waiting=owner.whenIdle();owner.dispose();
  await assert.rejects(waiting,{code:'GEOMETRY_GPU_DISPOSED'});
});
