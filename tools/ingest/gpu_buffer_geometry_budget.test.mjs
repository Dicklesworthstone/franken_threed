import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createGpuBufferGeometry,bufferGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
import {createThreePassGeometry} from './three_pass_geometry.mjs';
const T=await import(pathToFileURL(path.join(process.env.F3D_THREE_ROOT??path.resolve('upstream/three.js'),'build/three.core.js')));
const geometry=()=>new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute([0,0,0,1,0,0,0,1,0],3));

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
  const gpu=createGpuBufferGeometry(d,g,{sceneOwnedBuffers:true,instanceHistory:history,maxBytes:72});
  g.setAttribute('position',b);gpu.update();
  const saved=gpu.vertexBuffer;
  g.setAttribute('position',a);gpu.update();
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
