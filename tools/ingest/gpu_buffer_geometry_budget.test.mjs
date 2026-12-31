import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createGpuBufferGeometry,bufferGeometrySnapshot,createGpuResidencyAccount,createGpuProgramGeometry,programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
import {createThreePassGeometry} from './three_pass_geometry.mjs';
import {createThreePassInstances} from './three_pass_instances.mjs';
const T=await import(pathToFileURL(path.join(process.env.F3D_THREE_ROOT??path.resolve('upstream/three.js'),'build/three.core.js')));
const geometry=()=>new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute([0,0,0,1,0,0,0,1,0],3));

test('secondary-view spans read only the selected resident interleaved positions and indices',t=>{
  const d=geometryDevice(),g=new T.BufferGeometry();
  const data=new T.InterleavedBuffer(new Float32Array([91,0,0,0,92,1,0,0,93,0,2,0,94,0,0,7]),4);
  g.setAttribute('position',new T.InterleavedBufferAttribute(data,3,1));
  g.setIndex([0,1,2,0,2,3]);
  const gpu=createGpuBufferGeometry(d,g);
  t.after(()=>gpu.dispose());
  const sample=()=>{gpu.update();return bufferGeometrySnapshot(gpu,d);};
  const before=sample();
  assert.equal(before.copyPrimaryFloats,null);
  assert.deepEqual(before.samplePositionSpan(0,3),[1,2,0]);
  assert.deepEqual(before.samplePositionSpan(3,3),[0,2,7]);
  assert.equal(before.samplePositionSpan(-1,3),null);
  assert.equal(before.samplePositionSpan(1,6),null);
  data.array[5]=12;g.index.array[2]=3;
  assert.deepEqual(sample().samplePositionSpan(0,3),[1,2,0]);
  data.addUpdateRange(5,1);data.needsUpdate=true;
  const moved=sample();
  assert.ok(moved.primaryRevision>before.primaryRevision);
  assert.deepEqual(moved.samplePositionSpan(0,3),[12,2,0]);
  g.index.needsUpdate=true;
  assert.deepEqual(sample().samplePositionSpan(0,3),[12,0,7]);
  g.index.array[2]=4;g.index.needsUpdate=true;
  assert.equal(sample().samplePositionSpan(0,3),null);
});

for(const stride of [3,4])test(`large stride-${stride} positions keep resident queries through private span uploads`,t=>{
  const d=geometryDevice(),g=new T.BufferGeometry(),history=createWebGLInstanceHistory({geometry:true});
  const array=new Float32Array(6000*stride+1).subarray(1),offset=stride-3;
  const data=offset?new T.InterleavedBuffer(array,stride):new T.BufferAttribute(array,3);
  g.setAttribute('position',offset?new T.InterleavedBufferAttribute(data,3,offset):data);
  g.setIndex([0,1,2]);
  array[offset+stride]=1;array[offset+2*stride+1]=2;
  const options={sceneOwnedBuffers:true,instanceHistory:history};
  const a=createGpuBufferGeometry(d,g,options),b=createGpuBufferGeometry(d,g,options);
  t.after(()=>{a.dispose();b.dispose();history.dispose();});
  const before=bufferGeometrySnapshot(a,d),bytes=a.diagnostics.uploadedBytes,allocations=a.diagnostics.allocations;
  array[offset+stride]=7;
  array[offset+2*stride+1]=99; // outside the requested range
  data.addUpdateRange(offset+stride,1);data.needsUpdate=true;
  data.onUpload(()=>{throw Error('after position write');});
  assert.throws(()=>a.update(),/after position write/);
  const moved=bufferGeometrySnapshot(a,d);
  assert.deepEqual(moved.samplePositionSpan(0,3),[7,2,0]);
  assert.ok(moved.primaryRevision>before.primaryRevision);
  assert.equal(moved.positionBounds(0,1,0).top,2);
  assert.equal(a.diagnostics.uploadedBytes-bytes,4);
  assert.deepEqual(bufferGeometrySnapshot(b,d).samplePositionSpan(0,3),[1,2,0]);
  data.onUpload(()=>{});
  a.update();b.update();
  for(const gpu of [a,b]){
    const current=bufferGeometrySnapshot(gpu,d);
    assert.deepEqual(current.samplePositionSpan(0,3),[7,99,0]);
    if(!offset){
      const copy=new Float32Array(9);
      assert.equal(current.copyPrimaryFloats(copy),true);
      assert.deepEqual(copy,array.slice(0,9));
    }
    assert.equal(gpu.diagnostics.allocations,allocations);
  }
  const settled=a.diagnostics.uploadedBytes;
  data.needsUpdate=true;a.update();
  assert.equal(a.diagnostics.uploadedBytes,settled);
});

test('dense unindexed size estimate includes the last complete triangle and ignores the tail',t=>{
  const d=geometryDevice(),g=new T.BufferGeometry();
  const array=new Float32Array(3*(60000+1));
  array[0]=-5;array.set([1,2,3,90,90,90],array.length-6);
  g.setAttribute('position',new T.BufferAttribute(array,3));
  const gpu=createGpuBufferGeometry(d,g);
  t.after(()=>gpu.dispose());
  assert.deepEqual(bufferGeometrySnapshot(gpu,d).samplePositionSpan(0,60001),[6,2,3]);
});

test('queued geometry keeps its live buffer without sharing writes or retaining a replacement',()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true});
  const views=createThreePassGeometry(T,history),a=g.attributes.position;
  const packet=views.capture(views.inspect(g,20),new Map([[a,history.capture(a)]]));
  packet.install();
  const gpu=createGpuBufferGeometry(d,packet.view,{sceneOwnedBuffers:true,instanceHistory:history,maxBytes:108});
  const queued=gpu.vertexBuffer;
  a.array[0]=4;a.needsUpdate=true;
  views.live(g);gpu.update();
  const live=gpu.vertexBuffer;
  assert.notEqual(live,queued);
  const writes=d.writes.length;
  a.array[0]=12; // Unrequested edit must stay private to the CPU.
  for(let i=0;i<3;i++){
    const finish=history.beginPrivateSubmission();
    packet.install();gpu.update({maxAdditionalBytes:0});
    assert.equal(gpu.vertexBuffer,queued);
    assert.equal(new Float32Array(queued.data)[0],0);
    finish();
    assert.equal(live.destroyed,false);
    views.live(g);gpu.update({maxAdditionalBytes:0});
    assert.equal(gpu.vertexBuffer,live);
    assert.equal(new Float32Array(live.data)[0],4);
  }
  assert.equal(d.writes.length,writes);
  assert.equal(gpu.bufferBytes,72);
  g.setAttribute('position',geometry().attributes.position);
  views.live(g);gpu.update();
  assert.equal(live.destroyed,true);
  assert.equal(queued.destroyed,false);
  assert.equal(gpu.bufferBytes,72);
  packet.release();g.dispose();
  assert.equal(gpu.bufferBytes,0);
  assert.ok(d.buffers.every(buffer=>buffer.destroyed));
  gpu.dispose();views.dispose();history.dispose();
});

test('live geometry can take over a queued buffer only after the last packet and submission',()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true});
  const views=createThreePassGeometry(T,history),a=new T.BufferAttribute(new Float32Array(30000),3);
  g.setAttribute('position',a);a.array[0]=3;a.array[29999]=-0;
  const capture=()=>views.capture(views.inspect(g,20),new Map([[a,history.capture(a)]]));
  const first=capture(),second=capture();
  first.install();
  const gpu=createGpuBufferGeometry(d,first.view,{sceneOwnedBuffers:true,instanceHistory:history,
    maxBytes:a.array.byteLength,maxAttributes:1});
  const buffer=gpu.vertexBuffer,privatePosition=first.view.attributes.position;
  const finish=history.beginPrivateSubmission(),nested=history.beginPrivateSubmission();
  const live=()=>{views.live(g);gpu.update({maxAdditionalBytes:0});};
  a.array[0]=9; // No request. The accepted position is still 3.
  first.release();first.release();
  assert.throws(live,{code:'GEOMETRY_GPU_LIMIT'});
  second.install();second.release();nested();
  assert.throws(live,{code:'GEOMETRY_GPU_LIMIT'});
  assert.equal(privatePosition.array[0],3);
  finish();
  const again=capture();
  assert.throws(live,{code:'GEOMETRY_GPU_LIMIT'});
  again.release();
  const end=history.beginPrivateSubmission();
  let calls=0;
  a.onUpload(()=>calls++);
  live();
  assert.equal(gpu.vertexBuffer,buffer);assert.equal(d.buffers.length,1);
  assert.equal(privatePosition.array,null,'released private storage must not pin the first frame');
  assert.equal(d.writes.length,1);assert.equal(calls,0);
  a.array[2]=12;a.addUpdateRange(2,1);a.needsUpdate=true;live();
  const values=new Float32Array(buffer.data);
  assert.deepEqual([...values.slice(0,3)],[3,0,12]);assert.equal(values[29999],-0);
  assert.equal(calls,1);assert.equal(a.updateRanges.length,0);
  assert.equal(gpu.bufferBytes,a.array.byteLength);
  a.onUpload(T.BufferAttribute.prototype.onUploadCallback);
  const later=capture();later.install();
  assert.equal(later.view.attributes.position,privatePosition);
  assert.deepEqual([...privatePosition.array.slice(0,3)],[3,0,12]);
  later.release();
  end();g.dispose();assert.equal(gpu.bufferBytes,0);assert.equal(buffer.destroyed,true);
  gpu.dispose();views.dispose();history.dispose();
});

for(const Index of [Uint16Array,Uint32Array])test(`released indexed geometry keeps accepted vertex and ${Index.name} bytes across live updates`,()=>{
  const d=geometryDevice(),g=geometry().setIndex(new T.BufferAttribute(new Index([0,1,2]),1));
  const history=createWebGLInstanceHistory({geometry:true}),views=createThreePassGeometry(T,history);
  const a=g.attributes.position,index=g.index;
  const packet=views.capture(views.inspect(g,40),new Map([[a,history.capture(a)],[index,history.capture(index)]]));
  packet.install();
  const gpu=createGpuBufferGeometry(d,packet.view,{sceneOwnedBuffers:true,instanceHistory:history,maxAttributes:2});
  const queued=bufferGeometrySnapshot(gpu,d),bytes=gpu.bufferBytes;
  const positionRevision=queued.primaryRevision;
  assert.ok(Number.isInteger(positionRevision));
  const live=()=>{views.live(g);gpu.update({maxAdditionalBytes:0});return bufferGeometrySnapshot(gpu,d);};
  const finish=history.beginPrivateSubmission();
  packet.release();
  assert.throws(live,{code:'GEOMETRY_GPU_LIMIT'});
  finish();
  let callbacks=0;
  index.onUpload(()=>callbacks++);
  a.array[0]=9;index.array[0]=2; // Neither CPU edit was requested.
  const next=live();
  assert.equal(next.vertexBuffers[0],queued.vertexBuffers[0]);
  assert.equal(next.primaryRevision,positionRevision,'switching owners preserves the resident position revision');
  assert.equal(next.indexBuffer,queued.indexBuffer);
  assert.equal(next.indexRevision,queued.indexRevision);
  assert.equal(d.writes.length,2);assert.equal(callbacks,0);
  assert.equal(next.readIndex(0),0);
  const xyz=new Float32Array(9);
  assert.ok(next.copyPrimaryFloats(xyz));assert.equal(xyz[0],0);
  index.array[1]=0;index.addUpdateRange(1,1);index.needsUpdate=true;
  const changed=live();
  assert.ok(changed.indexRevision>next.indexRevision);
  assert.equal(changed.primaryRevision,positionRevision,'an index write cannot change the position revision');
  assert.deepEqual([...new Index(changed.indexBuffer.data,0,3)],[0,0,2]);
  assert.equal(changed.readIndex(1),0);assert.equal(callbacks,1);
  assert.equal(d.writes.length,3);assert.equal(gpu.bufferBytes,bytes);
  index.onUpload(T.BufferAttribute.prototype.onUploadCallback);
  const capture=()=>views.capture(views.inspect(g,40),new Map([[a,history.capture(a)],[index,history.capture(index)]]));
  const nextPacket=capture();nextPacket.install();
  const end=history.beginPrivateSubmission();
  assert.throws(()=>gpu.update({maxAdditionalBytes:0}),{code:'GEOMETRY_GPU_LIMIT'});
  end();gpu.update({maxAdditionalBytes:0});nextPacket.release();
  assert.equal(live().indexBuffer,queued.indexBuffer);
  assert.equal(d.writes.length,3,'re-preparation must not rewrite the same image');
  // The first packet is now older than the accepted live index image.
  const old=capture();
  index.array[2]=1;index.addUpdateRange(2,1);index.needsUpdate=true;
  const newer=capture();old.install();
  assert.throws(()=>gpu.update({maxAdditionalBytes:0}),{code:'GEOMETRY_GPU_LIMIT'});
  old.release();newer.install();gpu.update({maxAdditionalBytes:0});newer.release();
  const replayed=live();
  assert.deepEqual([...new Index(replayed.indexBuffer.data,0,3)],[0,0,1]);
  assert.equal(d.writes.length,4);assert.ok(replayed.indexRevision>changed.indexRevision);
  g.dispose();assert.equal(gpu.bufferBytes,0);assert.ok(d.buffers.every(b=>b.destroyed));
  gpu.dispose();views.dispose();history.dispose();
});

test('an installed but unsubmitted index image cannot stand in for resident bytes',()=>{
  const d=geometryDevice(),g=geometry().setIndex([0,1,2]),a=g.attributes.position,index=g.index;
  const history=createWebGLInstanceHistory({geometry:true}),views=createThreePassGeometry(T,history);
  const capture=()=>views.capture(views.inspect(g,40),new Map([[a,history.capture(a)],[index,history.capture(index)]]));
  const first=capture();first.install();
  const gpu=createGpuBufferGeometry(d,first.view,{sceneOwnedBuffers:true,instanceHistory:history});
  const buffer=bufferGeometrySnapshot(gpu,d).indexBuffer;
  first.release();
  index.array[1]=2;index.needsUpdate=true;
  const skipped=capture();skipped.install();skipped.release();
  index.array[1]=0;
  views.live(g);gpu.update({maxAdditionalBytes:0});
  assert.equal(bufferGeometrySnapshot(gpu,d).indexBuffer,buffer);
  assert.deepEqual([...new Uint16Array(buffer.data,0,3)],[0,2,2]);
  assert.equal(d.writes.length,3);
  gpu.dispose();views.dispose();history.dispose();
});

for(const edit of [null,'position','normal'])test(`queued material reuses only idle live buffers with a current shadow (edit=${edit})`,()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true});
  const views=createThreePassGeometry(T,history),a=new T.BufferAttribute(new Float32Array(30000),3);
  g.setAttribute('position',a);
  const stale=edit==='normal';
  if(stale)g.setAttribute('normal',a.clone());
  const attributes=Object.values(g.attributes);
  const capture=()=>views.capture(views.inspect(g,20*attributes.length),new Map(attributes.map(attr=>[attr,history.capture(attr)])));
  capture().release();
  const gpu=createGpuBufferGeometry(d,views.live(g),{sceneOwnedBuffers:true,instanceHistory:history,maxAttributes:attributes.length});
  const buffer=gpu.vertexBuffer;
  for(const attr of attributes){attr.array[0]=2;attr.needsUpdate=true;}
  gpu.update();
  if(edit){
    const attr=g.attributes[edit];
    attr.array[1]=3;attr.needsUpdate=true;gpu.update();
  }
  const writes=d.writes.length;
  const packet=capture();packet.install();
  a.array[0]=7; // Neither the queued draw nor a later live draw may see this.
  const update=()=>gpu.update({maxAdditionalBytes:0}),finish=history.beginPrivateSubmission();
  assert.throws(update,{code:'GEOMETRY_GPU_LIMIT'});
  finish();
  if(stale)assert.throws(update,{code:'GEOMETRY_GPU_LIMIT'});
  else update();
  packet.release();views.live(g);update();
  assert.equal(d.buffers.length,attributes.length);assert.equal(gpu.vertexBuffer,buffer);
  assert.equal(d.writes.length,writes);
  assert.equal(new Float32Array(buffer.data)[1],edit==='position'?3:0);
  assert.equal(new Float32Array(buffer.data)[0],2);assert.equal(a.array[0],7);
  gpu.dispose();views.dispose();history.dispose();
});

test('an upload hook can queue a later draw while live streams take over released buffers',()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true});
  const views=createThreePassGeometry(T,history),a=g.attributes.position,b=a.clone();
  g.setAttribute('normal',b);
  const shape=views.inspect(g,40),accepted=new Map([[a,history.capture(a)],[b,history.capture(b)]]);
  const packet=views.capture(shape,accepted);packet.install();
  const gpu=createGpuBufferGeometry(d,packet.view,{sceneOwnedBuffers:true,instanceHistory:history});
  packet.release();
  let later;
  a.onUpload(()=>{later=views.capture(shape,accepted);});
  a.array[0]=8;a.needsUpdate=true;
  b.array[1]=9;b.array[2]=7;b.addUpdateRange(2,1);b.needsUpdate=true;
  views.live(g);gpu.update({maxAdditionalBytes:0});
  const live=bufferGeometrySnapshot(gpu,d).vertexBuffers;
  assert.equal(d.buffers.length,2);
  assert.deepEqual([...new Float32Array(live[1].data).slice(0,3)],[0,0,7]);
  later.install();gpu.update();
  const queued=bufferGeometrySnapshot(gpu,d).vertexBuffers;
  assert.equal(new Float32Array(queued[0].data)[0],0);
  assert.equal(new Float32Array(queued[1].data)[2],0);
  assert.equal(new Float32Array(live[0].data)[0],8);
  assert.equal(new Float32Array(live[1].data)[2],7);
  later.release();gpu.dispose();views.dispose();history.dispose();
});

test('large live program replacements keep the idle slots and replay the complete accepted images',t=>{
  const d=geometryDevice(),g=geometry(),passes=createThreePassInstances(T),{history}=passes;
  const program=['position','normal'].map((name,location)=>({name,location,locations:1,components:3,scalar:'float'}));
  const stream=(value,tail=0)=>{
    const a=new T.BufferAttribute(new Float32Array(30000),3);
    a.array[0]=value;a.array[29999]=tail;return a;
  };
  const a=stream(3,-0),b=stream(4,77),c=stream(5),e=stream(6);
  const select=(p,n)=>g.setAttribute('position',p).setAttribute('normal',n);
  g.setDrawRange(0,3);
  const gpu=createGpuProgramGeometry(d,select(a,b),program,{sceneOwnedBuffers:true,instanceHistory:history});
  t.after(()=>{gpu.dispose();passes.dispose();});
  const read=()=>programGeometrySnapshot(gpu,d).vertexBuffers;
  const first=read(),words=slot=>new Float32Array(first[slot].data);
  function replace(p,n){
    const finish=history.beginPrivateSubmission();
    try{
      select(p,n);gpu.update({maxAdditionalBytes:0});
      read().forEach((buffer,i)=>assert.equal(buffer,first[i]));
    }finally{finish();}
  }
  a.array[0]=12;b.array[0]=13;
  replace(c,e);
  assert.deepEqual([words(0)[0],words(0)[29999],words(1)[0],words(1)[29999]],[5,0,6,0]);
  b.array[1]=14;b.addUpdateRange(1,1);b.needsUpdate=true;
  replace(a,b);
  assert.deepEqual([words(0)[0],words(0)[29999],words(1)[0],words(1)[1],words(1)[29999]],[3,-0,4,14,77]);
  assert.equal(b.updateRanges.length,0);assert.equal(d.buffers.length,2);assert.equal(gpu.bufferBytes,240000);

  // A previously captured reader or an active nested draw keeps its bytes.
  for(const nested of [false,true]){
    const old=read()[0],expected=old.data.slice(0);
    const finish=history.beginPrivateSubmission(),end=nested?history.beginPrivateSubmission():null;
    if(!nested)read();
    select(nested?a:c,b);
    assert.throws(()=>gpu.update({maxAdditionalBytes:0}),{code:'GEOMETRY_GPU_LIMIT'});
    gpu.update();assert.notEqual(read()[0],old);
    assert.deepEqual(old.data,expected);end?.();assert.equal(old.destroyed,false);
    finish();assert.equal(old.destroyed,true);
  }
  const end=history.beginPrivateSubmission();
  select(new T.BufferAttribute(new Float32Array(30003),3),new T.BufferAttribute(new Float32Array(30003),3));
  assert.throws(()=>gpu.update({maxAdditionalBytes:0}),{code:'GEOMETRY_GPU_LIMIT'});
  end();
  // A later slot's hook can read the earlier slot and abort the update.
  const old=read(),finish=history.beginPrivateSubmission(),failure=Error('upload aborted');
  let observed;
  select(stream(7),stream(8).onUpload(()=>{observed=new Float32Array(read()[0].data)[0];throw failure;}));
  assert.throws(()=>gpu.update(),error=>error===failure);
  assert.equal(observed,3);assert.equal(read()[0],old[0]);
  g.attributes.normal.onUpload(T.BufferAttribute.prototype.onUploadCallback);
  gpu.update();finish();
  assert.deepEqual(read().map(buffer=>new Float32Array(buffer.data)[0]),[7,8]);
  g.dispose();assert.equal(gpu.bufferBytes,0);assert.ok(d.buffers.every(buffer=>buffer.destroyed));
});

test('scene replacements retire after submission and replay only accepted attribute bytes',()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true,maxBytes:72,maxAttributes:2});
  let calls=0;
  const a=g.attributes.position.onUpload(()=>calls++), b=geometry().attributes.position.onUpload(()=>calls++);
  const gpu=createGpuBufferGeometry(d,g,{sceneOwnedBuffers:true,instanceHistory:history,maxBytes:144});
  const finish=history.beginPrivateSubmission(), nested=history.beginPrivateSubmission();
  const swap=attribute=>{g.setAttribute('position',attribute);gpu.update();};
  swap(b);
  a.array[0]=11; // No upload request. A new GPU allocation must still see zero.
  swap(a);
  assert.equal(new Float32Array(gpu.vertexBuffer.data)[0],0);
  assert.equal(calls,2);
  swap(b);
  nested();
  assert.equal(gpu.bufferBytes,144);
  assert.ok(d.buffers.every(x=>!x.destroyed));
  finish();
  assert.equal(gpu.bufferBytes,36);
  assert.equal(gpu.diagnostics.residentAttributes,1);
  assert.deepEqual(d.buffers.map(x=>x.destroyed),[true,true,true,false]);
  a.array[2]=13;a.addUpdateRange(2,1);a.needsUpdate=true;
  swap(a);
  assert.deepEqual([...new Float32Array(gpu.vertexBuffer.data).slice(0,3)],[0,0,13]);
  assert.equal(calls,3);assert.equal(a.updateRanges.length,0);
  assert.equal(history.bytes,72,'both source attributes are still reachable');
  assert.throws(()=>history.capture(geometry().attributes.position),{code:'GEOMETRY_GPU_HISTORY'});
  gpu.dispose();history.dispose();assert.equal(history.bytes,0);
});

test('reselecting a released CPU array restores the accepted image without replaying onUpload',()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true});
  let calls=0;
  const a=g.attributes.position.onUpload(function(){this.array=null;calls++;});
  const gpu=createGpuBufferGeometry(d,g,{sceneOwnedBuffers:true,instanceHistory:history,maxBytes:72});
  const original=gpu.vertexBuffer;
  g.setAttribute('position',geometry().attributes.position);gpu.update();
  assert.equal(original.destroyed,true);
  g.setAttribute('position',a);gpu.update();
  assert.notEqual(gpu.vertexBuffer,original);
  assert.deepEqual(gpu.vertexBuffer.data,original.data);
  assert.equal(a.array,null);assert.equal(calls,1);
  a.needsUpdate=true;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_STORAGE'});
  gpu.dispose();history.dispose();
});

test('an overflow stream retains its private history and budget while its source can return',()=>{
  const d=geometryDevice(),g=geometry(),history=createWebGLInstanceHistory({geometry:true,maxBytes:36,maxAttributes:1});
  const a=g.attributes.position,b=geometry().attributes.position;
  const account=createGpuResidencyAccount();
  const gpu=createGpuBufferGeometry(d,g,{account,sceneOwnedBuffers:true,instanceHistory:history,maxBytes:72});
  assert.equal(account.canReplay(gpu),true);
  g.setAttribute('position',b);gpu.update();
  assert.equal(account.canReplay(gpu),false,'the overflow stream owns its only copy');
  const saved=gpu.vertexBuffer;
  g.setAttribute('position',a);gpu.update();
  assert.equal(account.canReplay(gpu),false,'detached overflow streams can still return');
  assert.equal(history.bytes,36);assert.equal(gpu.bufferBytes,72);
  b.array[0]=9;
  g.setAttribute('position',geometry().attributes.position);
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_LIMIT'});
  g.setAttribute('position',b);gpu.update();
  assert.equal(gpu.vertexBuffer,saved);
  assert.equal(new Float32Array(saved.data)[0],0);
  assert.throws(()=>history.capture(b),{code:'GEOMETRY_GPU_HISTORY'});
  gpu.dispose();history.dispose();assert.equal(saved.destroyed,true);
});

test('initial additional-byte admission precedes buffers, writes and upload callbacks',()=>{
  for(const allowance of [0,35,-1,1.5,Infinity,NaN]){
    const d=geometryDevice(),g=geometry();let calls=0;g.attributes.position.onUpload(()=>calls++);
    assert.throws(()=>createGpuBufferGeometry(d,g,{maxInitialBytes:allowance}));
    assert.equal(d.buffers.length,0);assert.equal(d.writes.length,0);assert.equal(calls,0);
  }
});

test('zero growth budget admits existing uploads but rejects a later stream before any effects',async()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g,{maxBytes:108,maxInitialBytes:36});
  const p=g.attributes.position;let calls=0;p.onUpload(()=>calls++);
  p.array[0]=.25;p.addUpdateRange(0,1);p.needsUpdate=true;
  gpu.update({maxAdditionalBytes:0});assert.equal(calls,1);assert.equal(gpu.bufferBytes,36);
  p.array[0]=.5;p.addUpdateRange(0,1);p.needsUpdate=true;
  g.setAttribute('normal',new T.Float32BufferAttribute([0,0,1,0,0,1,0,0,1],3));
  const writes=d.writes.length;
  assert.throws(()=>gpu.update({maxAdditionalBytes:35}),{code:'GEOMETRY_GPU_LIMIT'});
  assert.equal(d.writes.length,writes);assert.equal(d.buffers.length,1);assert.equal(calls,1);
  assert.deepEqual(p.updateRanges,[{start:0,count:1}]);assert.equal(gpu.failed,false);
  gpu.update({maxAdditionalBytes:36});assert.equal(gpu.bufferBytes,72);assert.equal(calls,2);
  assert.equal(new Float32Array(d.buffers[0].data)[0],.5);assert.equal(p.updateRanges.length,0);
  await gpu.whenIdle();gpu.dispose();
});

test('per-call growth allowance resets, counts retained replacements and charges recreation after disposal',async()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g,{maxBytes:108,maxInitialBytes:36});
  const old=bufferGeometrySnapshot(gpu,d).vertexBuffers[0];
  g.setAttribute('position',new T.Float32BufferAttribute([0,0,0,2,0,0,0,2,0],3));
  assert.throws(()=>gpu.update({maxAdditionalBytes:0}),{code:'GEOMETRY_GPU_LIMIT'});
  gpu.update();assert.equal(gpu.bufferBytes,72,'source identity history remains charged');
  assert.equal(old.destroyed,false,'replacement does not pretend old residency is free');
  g.dispose();assert.equal(gpu.bufferBytes,0);assert.equal(old.destroyed,true);
  const writes=d.writes.length;
  assert.throws(()=>gpu.update({maxAdditionalBytes:0}),{code:'GEOMETRY_GPU_LIMIT'});
  assert.equal(d.writes.length,writes);gpu.update({maxAdditionalBytes:36});assert.equal(gpu.bufferBytes,36);
  await gpu.whenIdle();gpu.dispose();
});
