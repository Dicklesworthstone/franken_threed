import assert from 'node:assert/strict';
import {test} from 'node:test';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {createGpuBufferGeometry,createGpuResidencyAccount,bufferGeometrySnapshot,createGpuInstanceAttributes,instanceAttributesSnapshot,createGpuProgramGeometry,programGeometrySnapshot,declareImmutableGeometrySource,replaceImmutableProgramGeometry} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
const root = process.env.F3D_THREE_ROOT ?? path.resolve('upstream/three.js');
const {BufferAttribute,BufferGeometry,InterleavedBuffer,InterleavedBufferAttribute,Float16BufferAttribute,DynamicDrawUsage,InstancedMesh} = await import(pathToFileURL(path.join(root,'build/three.core.js')));
const {WebGLAttributes} = await import(pathToFileURL(path.join(root,'src/renderers/webgl/WebGLAttributes.js')));
const {default: Attributes} = await import(pathToFileURL(path.join(root,'src/renderers/common/Attributes.js')));
const {default: WebGPUAttributeUtils} = await import(pathToFileURL(path.join(root,'src/renderers/webgpu/utils/WebGPUAttributeUtils.js')));
const {AttributeType} = await import(pathToFileURL(path.join(root,'src/renderers/common/Constants.js')));
const attribute=(values,width=3,C=Float32Array)=>new BufferAttribute(new C(values),width);
const geometry=()=>new BufferGeometry().setAttribute('position',attribute([0,0,0, 1,0,0, 0,1,0]));
const bytes=b=>[...new Uint8Array(b.data)];
function deferred(){let resolve;const promise=new Promise(done=>{resolve=done;});return {promise,resolve};}
function glReplica() {
  let bound;
  const gl={createBuffer:()=>({data:new ArrayBuffer(0)}),bindBuffer(_t,b){bound=b;},
    bufferData(_t,array){bound.data=array.buffer.slice(array.byteOffset,array.byteOffset+array.byteLength);},
    bufferSubData(_t,offset,array,start=0,count=0){
      const n=count===0?array.length-start:count;
      new Uint8Array(bound.data).set(new Uint8Array(array.buffer,array.byteOffset+start*array.BYTES_PER_ELEMENT,n*array.BYTES_PER_ELEMENT),offset);
    },deleteBuffer(b){b.deleted=true;}};
  return WebGLAttributes(gl);
}
function same(actual, expected) {
  const a=bytes(actual), b=bytes(expected); assert.deepEqual(a.slice(0,b.length),b);
  assert.ok(a.slice(b.length).every(v=>v===0),'alignment tail');
}

const matrixProgram=[{name:'instanceMatrix',location:0,locations:4,components:4,scalar:'float'},
  {name:'position',location:4,locations:1,components:3,scalar:'float'}];
function matrixSource(count=1024){
  const g=geometry(), matrix=new InstancedMesh(g,undefined,count).instanceMatrix;
  g.setAttribute('instanceMatrix',matrix);
  return g;
}
test('large private program matrices send only changed columns and cull using accepted values',()=>{
  const d=geometryDevice(),g=matrixSource(),a=g.attributes.instanceMatrix,n=a.count;
  const gl=glReplica(),ref=a.clone(),expected=new Uint32Array(ref.array.buffer),live=new Uint32Array(a.array.buffer);
  const options={sceneOwnedBuffers:true,instanceHistory:createWebGLInstanceHistory({geometry:true})};
  gl.update(ref,1);
  const gpu=createGpuProgramGeometry(d,g,matrixProgram,options);
  const shape=programGeometrySnapshot(gpu,d),[basis,position,last]=shape.vertexBuffers;
  assert.deepEqual(shape.layouts.map(l=>[l.arrayStride,l.attributes.map(a=>a.shaderLocation)]),[[48,[0,1,2]],[12,[4]],[16,[3]]]);
  assert.equal(gpu.bufferBytes,n*64+position.size);
  const clip=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  const visible=()=>programGeometrySnapshot(gpu,d).programInstances(clip,n,0);
  const compare=()=>{
    const actual=new Uint32Array(n*16),b=new Uint32Array(basis.data),t=new Uint32Array(last.data);
    for(let i=0;i<n;i++){
      actual.set(b.subarray(i*12,i*12+12),i*16);
      actual.set(t.subarray(i*4,i*4+4),i*16+12);
    }
    assert.deepEqual(actual,new Uint32Array(gl.get(ref).buffer.data));
  };
  const update=(...ranges)=>{
    expected.set(live);d.writes.length=0;
    for(const x of [a,ref]){
      for(const [start,count] of ranges)x.addUpdateRange(start,count);
      x.needsUpdate=true;
    }
    gl.update(ref,1);gpu.update();compare();
  };
  compare();assert.equal(visible(),null);
  for(let i=0;i<n;i++)a.array[i*16+13]=10;
  update();
  assert.deepEqual(d.writes.map(w=>[w.buffer===last,w.offset,w.input.length]),[[true,4,n*16-12]]);
  assert.equal(visible().count,0);
  a.array[13]=0;live[1]=0x80000000;live[39]=0x7fc02345;
  update([1,1],[39,1]);assert.ok(d.writes.every(w=>w.buffer===basis));
  assert.equal(visible(),null,'nonfinite basis prevents culling');
  live[39]=0;update([39,1]);
  assert.equal(visible().count,0,'unrequested translation stays GPU-stale');
  live[11]=0x80000000;live[16]=0x40800000;
  update([11,6],[39,1]);assert.ok(visible().count>0);
  update();assert.equal(d.writes.length,0);
  a.array[n*16-3]=20;update([n*16-4,0]);
  gpu.dispose();options.instanceHistory.dispose();assert.ok(d.buffers.every(b=>b.destroyed));
});

test('matrix column streams respect slot limits, ownership and partial allocation failure',()=>{
  for(const mode of ['slots','defaults','public','webgpu','small','allocation']){
    const d=geometryDevice(),g=matrixSource(mode==='small'?256:1024);
    const inputs=[...matrixProgram],options={sceneOwnedBuffers:mode!=='public'};
    if(mode==='slots')d.limits.maxVertexBuffers=2;
    if(mode==='defaults'){
      d.limits.maxVertexBuffers=3;
      inputs.push({name:'normal',location:5,locations:1,components:3,scalar:'float'});
    }
    if(mode==='webgpu')options.attributeTypes='webgpu';
    if(mode==='allocation'){
      const create=d.createBuffer;
      d.createBuffer=desc=>{
        if(desc.size===16384)throw Error('second stream');
        return create(desc);
      };
      assert.throws(()=>createGpuProgramGeometry(d,g,inputs,options),/second stream/);
      assert.ok(d.buffers.length&&d.buffers.every(b=>b.destroyed));assert.deepEqual(d.scopes,[]);
      continue;
    }
    const gpu=createGpuProgramGeometry(d,g,inputs,options),shape=programGeometrySnapshot(gpu,d);
    assert.equal(shape.layouts[0].arrayStride,64);assert.equal(shape.vertexBuffers.length,2);
    assert.deepEqual(new Float32Array(shape.vertexBuffers[0].data),g.attributes.instanceMatrix.array);
    gpu.dispose();
  }
});

test('matrix column streams share only accepted bytes across callbacks and lagging programs',()=>{
  const d=geometryDevice(),g=matrixSource(),a=g.attributes.instanceMatrix;
  const history=createWebGLInstanceHistory({geometry:true}),options={instanceHistory:history,sceneOwnedBuffers:true};
  const first=createGpuProgramGeometry(d,g,matrixProgram,options);
  const other=createGpuProgramGeometry(d,g,matrixProgram,options);
  let calls=0;
  a.onUpload(()=>{calls++;a.array[13]=99;});
  a.array[13]=4;a.needsUpdate=true;first.update();other.update();
  const height=gpu=>new Float32Array(programGeometrySnapshot(gpu,d).vertexBuffers[2].data)[1];
  assert.equal(height(first),4);assert.equal(height(other),4);assert.equal(calls,1);
  a.onUpload(()=>{throw Error('after writes');});
  a.array[13]=7;a.addUpdateRange(13,1);a.needsUpdate=true;
  assert.throws(()=>first.update(),/after writes/);
  assert.equal(a.updateRanges.length,0);assert.equal(height(first),7);
  a.onUpload(()=>{});a.array[13]=12;other.update();first.update();
  assert.equal(height(first),12);assert.equal(height(other),12);
  first.dispose();other.dispose();history.dispose();
});

test('matrix column streams keep the registered layout across capacity changes and release',()=>{
  for(const counts of [[1024,200,0,1025],[200,1024,0,200]]){
    const d=geometryDevice(),g=matrixSource(counts[0]);
    const gpu=createGpuProgramGeometry(d,g,matrixProgram,{sceneOwnedBuffers:true});
    const signature=programGeometrySnapshot(gpu,d).signature;
    for(const n of counts.slice(1)){
      const attr=matrixSource(n).attributes.instanceMatrix;
      g.setAttribute('instanceMatrix',attr);
      gpu.update();
      const current=programGeometrySnapshot(gpu,d);
      assert.equal(current.signature,signature);assert.equal(current.instanceCapacity,n);
      gpu.release();
    }
    gpu.dispose();
  }
});

test('mirror filtering follows resident normals including interleaved partial edits',()=>{
  const d=geometryDevice(), g=geometry();
  const data=new InterleavedBuffer(new Float32Array([1,0,0,1, 2,0,0,1, 3,0,0,1]),4);
  g.setAttribute('normal',new InterleavedBufferAttribute(data,3,1));
  const gpu=createGpuBufferGeometry(d,g);
  const constant=()=>bufferGeometrySnapshot(gpu,d).constantNormal();
  assert.equal(constant(),true);
  data.array[9]=1;
  gpu.update();
  assert.equal(constant(),true);
  data.addUpdateRange(9,1);data.needsUpdate=true;
  gpu.update();
  assert.equal(constant(),false);
  gpu.dispose();
});

test('live program draws capture their own range and revisions while reading only uploaded vertices and indices',()=>{
  const d=geometryDevice(),g=geometry().setIndex([0,1,2]);
  const gpu=createGpuProgramGeometry(d,g,[{name:'position',location:0,locations:1,components:3,scalar:'float'}]);
  const draw=()=>programGeometrySnapshot(gpu,d),first=draw();
  assert.equal(first.source,g);
  assert.equal(first.instanceCapacity,Infinity);assert.equal(first.instanced,false);
  g.setDrawRange(1,2);
  g.index.array[0]=2;g.attributes.position.array[3]=4;
  gpu.update();
  const pending=draw();
  assert.deepEqual(first.drawRange,{first:0,count:3});
  assert.deepEqual(pending.drawRange,{first:1,count:2});
  assert.equal(pending.readIndex(0),0);
  assert.equal(pending.primaryRevision,first.primaryRevision);
  assert.equal(pending.indexRevision,first.indexRevision);
  assert.equal(new Float32Array(pending.vertexBuffers[0].data)[3],1);
  g.index.needsUpdate=g.attributes.position.needsUpdate=true;
  gpu.update();
  const uploaded=draw();
  assert.equal(uploaded.readIndex(0),2);
  assert.equal(new Float32Array(uploaded.vertexBuffers[0].data)[3],4);
  assert.ok(uploaded.primaryRevision>pending.primaryRevision);
  assert.ok(uploaded.indexRevision>pending.indexRevision);
  gpu.dispose();
});

function nativeAttributeOracle(){
  const records=new WeakMap(),backend={device:geometryDevice(),get(attribute){
    let record=records.get(attribute);if(!record){record={};records.set(attribute,record);}return record;
  }};
  const utils=new WebGPUAttributeUtils(backend);
  backend.createAttribute=attribute=>utils.createAttribute(attribute,32|8);
  backend.updateAttribute=attribute=>utils.updateAttribute(attribute);
  return {source:new Attributes(backend,{createAttribute(){}}),backend,utils};
}
test('immutable WebGPU programs keep r186 normalized vertex formats, padding and replacement bytes',t=>{
  const d=geometryDevice(),{source,backend,utils}=nativeAttributeOracle();
  const rows=[[Int16Array,3],[Uint16Array,2],[Int8Array,2],[Uint8Array,3],[Int16Array,4],[Uint8Array,4]];
  const program=rows.map(([,components],location)=>({name:location?'input'+location:'position',location,components,locations:1,scalar:'float'}));
  function capture(seed){
    const g=declareImmutableGeometrySource(new BufferGeometry());
    rows.forEach(([Type,size],i)=>{
      const array=new Type(3*size+1).subarray(1);
      array.set([-32768,32767,-128,127,255,seed]);
      g.setAttribute(program[i].name,new BufferAttribute(array,size,true));
    });
    return g;
  }
  const initial=capture(17),next=capture(39);
  const gpu=createGpuProgramGeometry(d,initial,program,{attributeTypes:'webgpu',sceneOwnedBuffers:true});
  t.after(()=>gpu.dispose());
  const compare=g=>{
    const attributes=program.map(({name})=>g.attributes[name].clone());
    for(const a of attributes)source.update(a,AttributeType.VERTEX);
    const shape=programGeometrySnapshot(gpu,d);
    assert.deepEqual(shape.layouts,utils.createShaderVertexBuffers({getAttributes:()=>attributes}));
    attributes.forEach((a,i)=>same(shape.vertexBuffers[i],backend.get(a).buffer));
    const bytes=attributes.reduce((n,a)=>n+backend.get(a).buffer.size,0);
    assert.equal(gpu.bufferBytes,bytes);
    assert.equal(gpu.shadowBytes,bytes);
  };
  compare(initial);
  assert.equal(replaceImmutableProgramGeometry(gpu,d,next),true);
  compare(next);
  assert.equal(initial.attributes.position.array[5],17);
});
for(const count of [36,12288])for(const Type of [Uint8Array,Uint16Array,Uint32Array])
test(`private depth and color draws share immutable ${Type.name} indices until a replacement, count=${count}`,t=>{
  const d=geometryDevice(),indices=new Type(count).fill(1);
  indices[1]=Type===Uint16Array?65535:Type===Uint8Array?255:2;
  const capture=a=>declareImmutableGeometrySource(geometry().setIndex(new BufferAttribute(a,1)));
  const create=(topology='triangles')=>{
    const gpu=createGpuProgramGeometry(d,capture(indices),[{name:'position',location:0,locations:1,components:3,scalar:'float'}],
      {attributeTypes:'webgpu',topology,sceneOwnedBuffers:true,account:createGpuResidencyAccount()});
    t.after(()=>gpu.dispose());
    return gpu;
  };
  const depth=create(),color=create(),draw=gpu=>programGeometrySnapshot(gpu,d);
  const first=draw(depth),original=first.indexBuffer;
  assert.equal(first.indexFormat,'uint32');
  assert.ok(draw(color).indexBuffer===original);
  assert.equal(d.writes.filter(w=>w.buffer===original).length,1);
  assert.equal(first.readIndex(1),Type===Uint16Array?0xffffffff:indices[1]);
  if(Type===Uint16Array){
    const lines=draw(create('lines'));
    assert.ok(lines.indexBuffer!==original);
    assert.equal(lines.indexFormat,'uint16');
    assert.equal(lines.readIndex(1),65535);
  }
  const next=indices.slice();next[0]=2;
  assert.ok(replaceImmutableProgramGeometry(color,d,capture(next)));
  const changed=draw(color);
  assert.ok(changed.indexBuffer!==original);
  assert.equal(changed.readIndex(0),2);
  assert.equal(new Uint32Array(changed.indexBuffer.data)[0],2);
  assert.equal(first.readIndex(0),1);
  assert.equal(new Uint32Array(original.data)[0],1);
  depth.dispose();
  assert.equal(original.destroyed,true);
  assert.equal(changed.indexBuffer.destroyed,false);
});
test('private skin index streams share only the same integer conversion',t=>{
  const d=geometryDevice(),joints=new Uint32Array([2,3,4,5,6,7,8,9,0,1,0,0]);
  const capture=array=>declareImmutableGeometrySource(new BufferGeometry().setAttribute('skinIndex',new BufferAttribute(array,4)));
  const create=scalar=>{
    const program=[{name:'skinIndex',location:0,components:4,locations:1,scalar}];
    const gpu=createGpuProgramGeometry(d,capture(joints),program,
      {attributeTypes:'webgpu',sceneOwnedBuffers:true,account:createGpuResidencyAccount()});
    t.after(()=>gpu.dispose());
    return gpu;
  };
  const a=create('uint'),b=create('uint'),original=a.vertexBuffer;
  assert.equal(b.vertexBuffer,original);
  assert.equal(d.writes.length,1);
  assert.notEqual(create('int').vertexBuffer,original);
  const asFloat=create('float').vertexBuffer;
  assert.notEqual(asFloat,original);
  assert.equal(new Float32Array(asFloat.data)[0],2);
  const next=joints.slice();next[0]=8;
  assert.ok(replaceImmutableProgramGeometry(b,d,capture(next)));
  assert.equal(new Uint32Array(b.vertexBuffer.data)[0],8);
  assert.equal(new Uint32Array(original.data)[0],2);
});
function sceneVertex(t,device,array,{account=createGpuResidencyAccount(),location=0,normalized=array instanceof Int16Array,maxBytes}={}){
  const capture=a=>declareImmutableGeometrySource(new BufferGeometry().setAttribute('position',new BufferAttribute(a,3,normalized)));
  const program=[{name:'position',location,components:3,locations:1,scalar:'float'}];
  const gpu=createGpuProgramGeometry(device,capture(array),program,{attributeTypes:'webgpu',sceneOwnedBuffers:true,account,maxBytes});
  t.after(()=>gpu.dispose());
  return {gpu,account,replace:a=>replaceImmutableProgramGeometry(gpu,device,capture(a))};
}
for(const count of [24,8192])for(const Type of [Float32Array,Int16Array])
test(`private scene compilations share one ${Type.name} vertex upload until a generation changes, count=${count}`,t=>{
  const d=geometryDevice(),a=new Type(3*count).fill(7),next=a.slice();
  const first=sceneVertex(t,d,a),other=sceneVertex(t,d,a,{location:2}),last=sceneVertex(t,d,a);
  const original=first.gpu.vertexBuffer;
  assert.equal(d.buffers.length,1);
  assert.equal(d.writes.length,1);
  assert.ok(other.gpu.vertexBuffer===original&&last.gpu.vertexBuffer===original);
  assert.equal(other.gpu.diagnostics.allocations,0);
  assert.equal(other.account.bytes,original.size);
  assert.throws(()=>sceneVertex(t,d,a,{maxBytes:original.size-1}),{code:'GEOMETRY_GPU_LIMIT'});
  assert.ok(sceneVertex(t,geometryDevice(),a).gpu.vertexBuffer!==original);
  if(Type===Int16Array)assert.ok(sceneVertex(t,d,a,{normalized:false}).gpu.vertexBuffer!==original);
  first.gpu.dispose();
  assert.equal(first.account.bytes,0);
  assert.equal(original.destroyed,false);
  next[0]=31;next[1]=0;
  assert.ok(other.replace(next));
  assert.ok(other.gpu.vertexBuffer!==original);
  assert.equal(other.gpu.diagnostics.allocations,1);
  assert.deepEqual([...new Type(other.gpu.vertexBuffer.data,0,3)],[31,0,7]);
  assert.deepEqual([...new Type(original.data,0,3)],[7,7,7]);
  last.gpu.dispose();
  assert.equal(original.destroyed,true);
  assert.equal(other.gpu.vertexBuffer.destroyed,false);
  assert.ok(sceneVertex(t,d,a).gpu.vertexBuffer!==original);
});
test('private scene compilations follow pending vertex validation even after the first scene retires',async t=>{
  const d=geometryDevice(),array=new Float32Array(3*8192).fill(1);
  d.scopeError={message:'initial upload failed'};
  const first=sceneVertex(t,d,array);
  d.scopeError=null;
  const second=sceneVertex(t,d,array);
  first.gpu.dispose();
  await assert.rejects(second.gpu.whenIdle(),/initial upload failed/);
  assert.equal(second.account.failed,true);
  assert.ok(d.buffers.every(buffer=>buffer.destroyed));
});
test('a failed private scene split leaves the surviving GPU vertex allocation and its bytes intact',t=>{
  const d=geometryDevice(),array=new Float32Array(3*8192).fill(3);
  const first=sceneVertex(t,d,array),second=sceneVertex(t,d,array),original=first.gpu.vertexBuffer;
  const next=array.slice();next[0]=6;
  d.allocateError=new Error('split allocation failed');
  assert.throws(()=>first.replace(next),/split allocation failed/);
  assert.equal(first.account.bytes,0);
  assert.equal(second.account.failed,false);
  assert.ok(second.gpu.vertexBuffer===original&&!original.destroyed);
  assert.equal(new Float32Array(original.data)[0],3);
  // The final owner can update in place. The old key must no longer resolve.
  assert.ok(second.replace(next));
  assert.equal(new Float32Array(original.data)[0],6);
  d.allocateError=null;
  const fresh=sceneVertex(t,d,array).gpu.vertexBuffer;
  assert.ok(fresh!==original);
  assert.equal(new Float32Array(fresh.data)[0],3);
});
test('pinned native upload oracle never reads onUploadCallback for ordinary or interleaved attributes',()=>{
  for(const interleaved of [false,true]){
    const d=geometryDevice(),{source,backend}=nativeAttributeOracle(),g=geometry(),o=geometry();
    if(interleaved)for(const input of [g,o]){
      const data=new InterleavedBuffer(new Float32Array(18).fill(.25),6);
      input.setAttribute('position',new InterleavedBufferAttribute(data,3,0));
    }
    const a=g.attributes.position,b=o.attributes.position,owner=value=>value.isInterleavedBufferAttribute?value.data:value;
    for(const attribute of [a,b])Object.defineProperty(owner(attribute),'onUploadCallback',{
      get(){assert.fail('pinned native attribute uploads leave this WebGL-only property inert');},
    });
    const gpu=createGpuBufferGeometry(d,g,{sourceAttributeCallbacks:false});source.update(b,AttributeType.VERTEX);
    same(gpu.vertexBuffer,backend.get(owner(b)).buffer);
    for(const attribute of [a,b])owner(attribute).array.fill(7);
    gpu.update();source.update(b,AttributeType.VERTEX);same(gpu.vertexBuffer,backend.get(owner(b)).buffer);
    for(const attribute of [a,b]){owner(attribute).addUpdateRange(3,1);owner(attribute).needsUpdate=true;}
    gpu.update();source.update(b,AttributeType.VERTEX);same(gpu.vertexBuffer,backend.get(owner(b)).buffer);
    assert.equal(new Float32Array(gpu.vertexBuffer.data)[3],7);
    assert.notEqual(new Float32Array(gpu.vertexBuffer.data)[0],7,'unrequested CPU bytes remain stale');
    assert.equal(owner(a).updateRanges.length,0);assert.equal(owner(b).updateRanges.length,0);gpu.dispose();
  }
});

for (const kind of ['position','interleaved','program','instances']) for (const change of ['sparse','empty','dynamic'])
  test(`pinned native upload oracle: ${kind} ${change} preserves the requested image`, t => {
    const d=geometryDevice(), {source,backend}=nativeAttributeOracle();
    function inputs(){
      if(kind==='instances'){
        const mesh=new InstancedMesh(geometry(),undefined,2);
        return [mesh,mesh.instanceMatrix,mesh.instanceMatrix];
      }
      const g=geometry();
      if(kind==='interleaved')g.setAttribute('position',new InterleavedBufferAttribute(new InterleavedBuffer(new Float32Array(18),6),3,0));
      const a=g.attributes.position;
      return [g,a,a.data??a];
    }
    const [g,,a]=inputs(), [,attr,b]=inputs(), options={sourceAttributeCallbacks:false};
    const gpu=kind==='instances'?createGpuInstanceAttributes(d,g,options):kind==='program'?
      createGpuProgramGeometry(d,g,[{name:'position',location:0,locations:1,components:3,scalar:'float'}],{attributeTypes:'webgpu'}):
      createGpuBufferGeometry(d,g,options);
    t.after(()=>gpu.dispose());
    source.update(attr,AttributeType.VERTEX);
    const expected=backend.get(b).buffer;
    same(gpu.vertexBuffer,expected);
    for(const owner of [a,b]){
      owner.array.fill(12);
      if(change==='dynamic')owner.setUsage(DynamicDrawUsage);
      else owner.needsUpdate=true;
      if(change==='empty')owner.addUpdateRange(1,0);
      else {owner.addUpdateRange(4,1);owner.addUpdateRange(2,1);}
    }
    const ranges=a.updateRanges.slice();
    for(const owner of [a,b])Object.defineProperty(owner.updateRanges,Symbol.iterator,{
      value(){assert.fail('r186 visits ranges by index');},
    });
    source.update(attr,AttributeType.VERTEX);gpu.update();
    same(gpu.vertexBuffer,expected);
    assert.deepEqual(a.updateRanges,b.updateRanges);
    assert.deepEqual(ranges.map(r=>[r.start,r.count]),change==='empty'?[[1,0]]:[[4,1],[2,1]]);
    if(change==='dynamic'){
      for(const owner of [a,b])owner.array[1]=-0;
      source.update(attr,AttributeType.VERTEX);gpu.update();
      same(gpu.vertexBuffer,expected);
    }
  });

for (const Type of [Uint8Array,Uint16Array]) test(`pinned native upload oracle: padded normalized ${Type.name} updates cover whole vertices`, t=>{
  const make=()=>new BufferAttribute(new Type(9),3,true);
  const a=make(),b=make(),{source,backend}=nativeAttributeOracle(),max=Type===Uint8Array?255:65535;
  const gpu=createGpuBufferGeometry(geometryDevice(),geometry().setAttribute('position',a),{sourceAttributeCallbacks:false});
  t.after(()=>gpu.dispose());
  source.update(b,AttributeType.VERTEX);
  for(const [start,count,value] of [[4,1,17],[2,2,31],[7,0,253]]){
    for(const owner of [a,b]){
      owner.array.fill(value);owner.addUpdateRange(start,count);owner.needsUpdate=true;
    }
    source.update(b,AttributeType.VERTEX);gpu.update();
    const words=new Type(backend.get(b).buffer.data);
    const expected=Float32Array.from(words.filter((_,i)=>i%4!==3),v=>v/max);
    assert.deepEqual(new Float32Array(gpu.vertexBuffer.data),expected);
  }
});

test('pinned native upload oracle: ranges cleared by one renderer leave a full update for the next', t=>{
  const g=geometry(),a=g.attributes.position,b=geometry().attributes.position;
  const copies=[0,1].map(()=>{
    const gpu=createGpuBufferGeometry(geometryDevice(),g,{sourceAttributeCallbacks:false});
    t.after(()=>gpu.dispose());
    const {source,backend}=nativeAttributeOracle();
    source.update(b,AttributeType.VERTEX);
    return ()=>{source.update(b,AttributeType.VERTEX);gpu.update();same(gpu.vertexBuffer,backend.get(b).buffer);};
  });
  for(const owner of [a,b]){
    owner.array.fill(7);owner.addUpdateRange(0,1);owner.addUpdateRange(2,1);owner.needsUpdate=true;
  }
  for(const update of copies)update();
});

test('pinned upload oracle: stale CPU edits, source +1 coalescing, callbacks, empty-range remainder',async()=>{
  const d=geometryDevice(), source=geometry(), oracle=geometry(), gl=glReplica();
  const a=source.attributes.position, b=oracle.attributes.position;
  a.addUpdateRange(2,1); b.addUpdateRange(2,1);
  const seen=[[],[]];
  a.onUpload(function(){seen[0].push(this.updateRanges.map(r=>({...r})));});
  b.onUpload(function(){seen[1].push(this.updateRanges.map(r=>({...r})));});
  const gpu=createGpuBufferGeometry(d,source); gl.update(b,0);
  const resident=gpu.vertexBuffer; same(resident,gl.get(b).buffer);
  assert.equal(a.updateRanges.length,1,'first upload does not clear ranges');
  a.clearUpdateRanges(); b.clearUpdateRanges();
  for(let i=0;i<9;i++)a.array[i]=b.array[i]=10+i;
  gpu.update(); gl.update(b,0); same(resident,gl.get(b).buffer);
  assert.equal(d.writes.length,1,'no upload without version change');
  for(const attr of [a,b]) {attr.addUpdateRange(4,1);attr.addUpdateRange(2,1);attr.needsUpdate=true;}
  const oldRange=a.updateRanges[1];
  gpu.update();gl.update(b,0);same(resident,gl.get(b).buffer);
  assert.equal(oldRange.count,3,'pinned source includes the one-element gap');
  assert.equal(new Float32Array(resident.data)[3],13);
  assert.equal(new Float32Array(resident.data)[0],0,'unrequested CPU value remains stale');
  for(const attr of [a,b]){attr.addUpdateRange(7,0);attr.needsUpdate=true;}
  gpu.update();gl.update(b,0);same(resident,gl.get(b).buffer);
  assert.equal(new Float32Array(resident.data)[8],18);
  assert.deepEqual(seen[0],seen[1]); assert.equal(gpu.vertexBuffer,resident);
  await gpu.whenIdle();gpu.dispose();
});

test('scene-owned full uploads compare float bits against each resident, including outside the draw range', () => {
  const d = geometryDevice(), g = new BufferGeometry();
  const backing = new Float32Array(30001), array = backing.subarray(1);
  const bits = new Uint32Array(array.buffer, array.byteOffset, array.length);
  const position = new BufferAttribute(array, 3);
  let callbacks = 0;
  position.onUpload(() => callbacks++);
  g.setAttribute('position', position).setDrawRange(0, 3);
  const history = createWebGLInstanceHistory({geometry: true});
  const options = {instanceHistory: history, sceneOwnedBuffers: true};
  const a = createGpuBufferGeometry(d, g, options), b = createGpuBufferGeometry(d, g, options);
  const writes = () => d.writes.splice(0).map(({offset, input}) => [offset, input.byteLength]);
  assert.deepEqual(writes(), [], 'fresh scene buffers already contain positive zeros');
  assert.equal(callbacks, 1, 'the initial request runs the source callback once across replicas');
  assert.equal(a.bufferBytes, array.byteLength);
  assert.equal(b.bufferBytes, array.byteLength);

  bits[2] = 0x80000000; // -0 is a different upload from +0.
  bits[4] = 0x7fc00001;
  position.needsUpdate = true; a.update();
  assert.deepEqual(writes(), [[8, 12]]);
  bits[4] = 0x7fc00002;
  position.needsUpdate = true; a.update();
  assert.deepEqual(writes(), [[16, 4]]);
  const tail = array.length - 1;
  bits[tail] = 0x80808080;
  position.addUpdateRange(tail, 1);
  position.needsUpdate = true; a.update();
  assert.deepEqual(writes(), [[tail * 4, 4]]);
  bits[tail] = 0; // No version: a lagging destination must see the accepted bytes.
  b.update();
  assert.deepEqual(writes(), [[8, (tail - 1) * 4]]);
  const resident = new Uint32Array(b.vertexBuffer.data);
  assert.equal(resident[2], 0x80000000);
  assert.equal(resident[4], 0x7fc00002);
  assert.equal(resident[tail], 0x80808080);
  assert.equal(callbacks, 4);

  bits[tail] = resident[tail];
  position.needsUpdate = true; a.update(); b.update();
  assert.deepEqual(writes(), []);
  assert.equal(callbacks, 5, 'a no-change full request still acknowledges the source upload');
  a.dispose(); b.dispose(); history.dispose();
});

test('a shorter accepted image clears the old resident tail after a partial upload and a lagging draw', () => {
  const d = geometryDevice(), g = new BufferGeometry(), array = new Float32Array(30000);
  const words = new Uint32Array(array.buffer), tail = words.length - 1;
  const position = new BufferAttribute(array, 3), history = createWebGLInstanceHistory({geometry: true});
  const options = {sceneOwnedBuffers: true, instanceHistory: history};
  g.setAttribute('position', position).setDrawRange(0, 3);
  array[0] = 1;
  const a = createGpuBufferGeometry(d, g, options);
  const b = createGpuBufferGeometry(d, g, options);
  words[tail] = 0x80000000;
  position.addUpdateRange(tail, 1);
  position.needsUpdate = true;
  a.update();
  const prior = history.capture(position);
  assert.equal(new Uint32Array(a.vertexBuffer.data)[tail], 0x80000000);
  words[tail] = 0;
  words[20] = 0x7fc00021;
  position.needsUpdate = true;
  const next = history.capture(position);
  assert.equal(history.acceptedWordEnd(next), 21);
  words[tail] = 0x7fc00022; // Still unrequested.
  d.writes.length = 0;
  b.update();
  // Hand A's idle physical buffer to a queued view with a new owner.
  // Its source revision restarts, but the old negative zero must be cleared.
  const buffer = a.vertexBuffer, queued = new BufferAttribute(next, 3);
  history.markPrivateGeometry(g);
  history.markPrivate(queued, position);
  g.setAttribute('position', queued);
  a.update();
  assert.equal(a.vertexBuffer, buffer);
  assert.deepEqual(d.writes.map(w => [w.offset, w.input.byteLength]), [[80, 4], [80, (tail - 19) * 4]]);
  for (const gpu of [a, b]) assert.deepEqual(new Uint32Array(gpu.vertexBuffer.data), new Uint32Array(next.buffer));
  assert.equal(new Uint32Array(prior.buffer)[tail], 0x80000000);
  a.dispose(); b.dispose(); history.dispose();
});

test('first private upload preserves raw words outside the draw range and leaves the range list live', () => {
  for (const shared of [false, true]) {
    const d = geometryDevice(), g = new BufferGeometry();
    const array = new Float32Array(30001).subarray(1);
    const words = new Uint32Array(array.buffer, array.byteOffset, array.length);
    words[5] = 0x80000000;
    words[123] = 0x7fc00021;
    const position = new BufferAttribute(array, 3);
    g.setAttribute('position', position).setDrawRange(0, 3);
    position.addUpdateRange(8, 1);
    let callbacks = 0;
    position.onUpload(() => { callbacks++; });
    const history = shared ? createWebGLInstanceHistory({geometry: true}) : null;
    const gpu = createGpuBufferGeometry(d, g, {sceneOwnedBuffers: true, instanceHistory: history});
    const resident = new Uint32Array(gpu.vertexBuffer.data);
    assert.deepEqual(resident, words);
    assert.deepEqual(d.writes.map(w => [w.offset, w.input.byteLength]), [[20, (124 - 5) * 4]]);
    assert.equal(gpu.diagnostics.uploadedBytes, (124 - 5) * 4);
    assert.deepEqual(position.updateRanges, [{start: 8, count: 1}]);
    words[123] = 0;
    array[8] = 2;
    position.needsUpdate = true;
    gpu.update();
    assert.equal(resident[123], 0x7fc00021);
    assert.equal(resident[8], words[8]);
    assert.equal(callbacks, 2);
    assert.equal(position.updateRanges.length, 0);
    gpu.dispose(); history?.dispose();
  }
});

test('throwing first upload callbacks retry both empty and nonempty private writes', () => {
  for (const initial of [0, 1]) {
    const d = geometryDevice(), g = geometry();
    const gpu = createGpuBufferGeometry(d, g, {sceneOwnedBuffers: true});
    const next = attribute(30000);
    next.array[100] = initial;
    g.setAttribute('position', next);
    const failure = new Error('initial callback');
    next.onUpload(() => { throw failure; });
    assert.throws(() => gpu.update(), error => error === failure);
    assert.equal(d.writes.length, 1 + initial);
    const resident = d.buffers.at(-1);
    assert.equal(new Float32Array(resident.data)[100], initial);
    next.array[100] = 1 - initial;
    next.onUpload(() => {});
    gpu.update();
    assert.equal(gpu.vertexBuffer, resident);
    assert.deepEqual(new Float32Array(resident.data), next.array);
    gpu.dispose();
  }
});

test('scene upload history preserves queued images, synchronous snapshots and retry after a failed span', () => {
  const d = geometryDevice(), g = new BufferGeometry(), array = new Float32Array(30000);
  const position = new BufferAttribute(array, 3);
  g.setAttribute('position', position);
  const history = createWebGLInstanceHistory({geometry: true});
  const options = {instanceHistory: history, sceneOwnedBuffers: true};
  const first = createGpuBufferGeometry(d, g, options), second = createGpuBufferGeometry(d, g, options);
  const queued = history.capture(position);
  array[2] = 1; position.needsUpdate = true; first.update();
  // The queue consumes our accepted words synchronously. Changes to source
  // storage during the device call belong to a later version.
  const originalWrite = d.queue.writeBuffer;
  d.queue.writeBuffer = (...args) => {
    array[2] = 99;
    return originalWrite(...args);
  };
  array[2] = 2; position.needsUpdate = true; first.update();
  d.queue.writeBuffer = originalWrite;
  second.update();
  assert.equal(queued[2], 0);
  assert.equal(new Float32Array(second.vertexBuffer.data)[2], 2);

  // A native failure retires only that destination. A surviving one retries
  // against the last accepted image, even if the source reverted meanwhile.
  d.writeError = new Error('span upload failed');
  array[2] = 3; position.needsUpdate = true;
  assert.throws(() => first.update(), /span upload failed/);
  d.writeError = null; array[2] = 2;
  const before = d.writes.length;
  second.update();
  assert.equal(d.writes.length, before);
  assert.equal(history.capture(position)[2], 2);
  assert.equal(queued[2], 0);
  first.dispose(); second.dispose(); history.dispose();
});

test('a full update restores externally modified bytes on a publicly borrowed geometry buffer', () => {
  const d = geometryDevice(), array = new Float32Array(30000);
  const position = new BufferAttribute(array, 3);
  const g = new BufferGeometry().setAttribute('position', position), gpu = createGpuBufferGeometry(d, g);
  assert.equal(gpu.diagnostics.uploadedBytes, array.byteLength);
  d.queue.writeBuffer(gpu.vertexBuffer, 80, new Uint32Array([0xdeadbeef]));
  position.needsUpdate = true; gpu.update();
  assert.equal(new Uint32Array(gpu.vertexBuffer.data)[20], 0);
  assert.equal(d.writes.at(-1).input.byteLength, array.byteLength);
  gpu.dispose();
});

test('shared WebGL history sends sparse edits to a current buffer and repairs a lagging one', () => {
  const device = geometryDevice(), source = geometry(), position = source.attributes.position;
  const history = createWebGLInstanceHistory({geometry: true});
  const options = {instanceHistory: history};
  const first = createGpuBufferGeometry(device, source, options);
  const second = createGpuBufferGeometry(device, source, options);
  const expected = geometry().attributes.position, gl = glReplica();
  gl.update(expected, 0);
  const upload = (handle, ranges) => {
    const before = device.writes.length;
    for (const attribute of [position, expected]) {
      for (const [start, count] of ranges) attribute.addUpdateRange(start, count);
      attribute.needsUpdate = true;
    }
    handle.update();
    gl.update(expected, 0);
    same(handle.vertexBuffer, gl.get(expected).buffer);
    return device.writes.slice(before).map(write => [write.offset, write.input.length]);
  };
  position.array.fill(9);
  expected.array.fill(9);
  assert.deepEqual(upload(first, [[2, 1], [4, 1], [7, 0]]), [[8, 12], [28, 8]]);
  // The second residency missed both ranges. A fresh edit alone cannot catch it up.
  assert.deepEqual(upload(second, [[1, 1]]), [[0, 36]]);
  assert.deepEqual(upload(second, [[5, 1]]), [[20, 4]]);
  first.update();
  same(first.vertexBuffer, gl.get(expected).buffer);
  assert.equal(device.writes.at(-1).input.length, 36);
  assert.equal(new Float32Array(first.vertexBuffer.data)[0], 0);
  first.dispose(); second.dispose(); history.dispose();
});

test('private dynamic index uploads retain stale neighbors and notify on identical full requests', t => {
  for (const Type of [Uint16Array, Uint32Array]) {
    const d = geometryDevice(), g = geometry();
    const array = new Type(12290).subarray(2);
    array.set([0, 1, 2]);
    let calls = 0;
    g.setIndex(new BufferAttribute(array, 1).onUpload(() => calls++));
    g.setDrawRange(0, 3);
    const gpu = createGpuBufferGeometry(d, g, {sceneOwnedBuffers: true});
    t.after(() => gpu.dispose());
    const update = () => { g.index.needsUpdate = true; gpu.update(); };
    d.writes.length = 0;
    update();
    assert.equal(d.writes.length, 0);
    assert.equal(calls, 2);
    array[101] = 1;
    update();
    const offset = 101 * array.BYTES_PER_ELEMENT & ~3;
    assert.deepEqual(d.writes.map(w => [w.offset, w.input.byteLength]), [[offset, 4]]);
    array[101] = 2;
    array[100] = 1;
    g.index.addUpdateRange(100, 1);
    update();
    const resident = new Type(bufferGeometrySnapshot(gpu, d).indexBuffer.data);
    assert.deepEqual([resident[100], resident[101]], [1, 1]);
    update();
    assert.equal(resident[101], 2);
    assert.equal(calls, 5);
  }
});

test('Uint16 partial uploads fill alignment gaps from GPU history, not CPU arrays',async()=>{
  const d=geometryDevice(),g=geometry(),o=geometry(),gl=glReplica();
  g.setIndex(attribute([0,1,2,0,2,1],1,Uint16Array));o.setIndex(attribute([0,1,2,0,2,1],1,Uint16Array));
  const gpu=createGpuBufferGeometry(d,g);gl.update(o.index,0);
  const before=bufferGeometrySnapshot(gpu,d).indexBuffer;
  g.index.array.set([2,0,1,2,1,0]);o.index.array.set(g.index.array);
  for(const attr of [g.index,o.index]){attr.addUpdateRange(1,1);attr.needsUpdate=true;}
  gpu.update();gl.update(o.index,0);same(before,gl.get(o.index).buffer);
  assert.deepEqual([...new Uint16Array(before.data)],[0,0,2,0,2,1]);
  assert.equal(d.writes.at(-1).input.length,4);
  assert.equal(d.writes.at(-1).offset,0);
  await gpu.whenIdle();gpu.dispose();
});

test('interleaved positions and normals share one allocation, upload and callback',async()=>{
  const d=geometryDevice(),g=new BufferGeometry(),data=new InterleavedBuffer(new Float32Array(18).fill(1),6);
  g.setAttribute('normal',new InterleavedBufferAttribute(data,3,3));
  g.setAttribute('position',new InterleavedBufferAttribute(data,3,0));
  let calls=0;data.onUpload(()=>calls++);
  const gpu=createGpuBufferGeometry(d,g), snap=bufferGeometrySnapshot(gpu,d);
  assert.equal(snap.layouts.length,1);assert.equal(snap.layouts[0].arrayStride,24);
  assert.deepEqual(snap.layouts[0].attributes.map(a=>a.shaderLocation),[0,1]);
  assert.equal(d.buffers.length,1);assert.equal(calls,1);
  data.array[4]=7;data.addUpdateRange(4,1);data.needsUpdate=true;gpu.update();
  assert.equal(d.writes.length,2);assert.equal(calls,2);
  assert.equal(new Float32Array(gpu.vertexBuffer.data)[4],7);await gpu.whenIdle();gpu.dispose();
});

test('callbacks acknowledge their final version, never their post-upload CPU edits',()=>{
  const d=geometryDevice(),g=geometry(),o=geometry(),gl=glReplica();
  const change=function(){this.array[0]=77;this.needsUpdate=true;};
  g.attributes.position.onUpload(change);o.attributes.position.onUpload(change);
  const gpu=createGpuBufferGeometry(d,g);gl.update(o.attributes.position,0);
  gpu.update();gl.update(o.attributes.position,0);same(gpu.vertexBuffer,gl.get(o.attributes.position).buffer);
  assert.equal(d.writes.length,1);assert.equal(new Float32Array(gpu.vertexBuffer.data)[0],0);gpu.dispose();
});

for (const refresh of [false, true])
test(`released storage keeps the version acknowledged after onUpload (refresh=${refresh})`,()=>{
  const d=geometryDevice(),g=geometry(),o=geometry(),gl=glReplica();
  const position=g.attributes.position, reference=o.attributes.position;
  const gpu=refresh ? createGpuBufferGeometry(d,g) : null;
  if(refresh)gl.update(reference,0);
  for(const a of [position,reference]){
    if(refresh){a.array[1]=17;a.addUpdateRange(1,1);a.needsUpdate=true;}
    a.onUpload(function(){
      this.needsUpdate=true;
      if(refresh)structuredClone(this.array,{transfer:[this.array.buffer]});
      else this.array=null;
    });
  }
  const resident=gpu??createGpuBufferGeometry(d,g);
  if(refresh)resident.update();
  gl.update(reference,0);
  gl.update(reference,0);resident.update();
  assert.equal(position.version,gl.get(reference).version);
  same(resident.vertexBuffer,gl.get(reference).buffer);
  assert.equal(d.writes.length,refresh?2:1);
  assert.throws(()=>createGpuBufferGeometry(geometryDevice(),g),{code:'GEOMETRY_GPU_STORAGE'});
  position.needsUpdate=true;
  assert.throws(()=>resident.update(),{code:'GEOMETRY_GPU_STORAGE'});
  resident.dispose();
});

test('throwing update callback preserves writes, cleared ranges and unacknowledged version',()=>{
  const d=geometryDevice(),g=geometry(),o=geometry(),gl=glReplica(),gpu=createGpuBufferGeometry(d,g);gl.update(o.attributes.position,0);
  const failure=new Error('callback');
  for(const a of [g.attributes.position,o.attributes.position]){a.array[0]=22;a.addUpdateRange(0,1);a.needsUpdate=true;a.onUpload(()=>{throw failure;});}
  assert.throws(()=>gpu.update(),e=>e===failure);assert.throws(()=>gl.update(o.attributes.position,0),e=>e===failure);
  assert.equal(gpu.failed,false);same(gpu.vertexBuffer,gl.get(o.attributes.position).buffer);
  assert.equal(g.attributes.position.updateRanges.length,0);
  for(const a of [g.attributes.position,o.attributes.position]){a.array[8]=88;a.onUpload(()=>{});}
  gpu.update();gl.update(o.attributes.position,0);same(gpu.vertexBuffer,gl.get(o.attributes.position).buffer);
  assert.equal(new Float32Array(gpu.vertexBuffer.data)[8],88);gpu.dispose();
});

for (const sharedHistory of [false, true])
test(`source upload callbacks cannot leak their GPU errors into geometry scopes (shared history: ${sharedHistory})`,async()=>{
  const d=geometryDevice(),g=geometry(),p=g.attributes.position;
  const uncaptured=[],foreign={message:'unrelated source callback validation'};
  d.pushErrorScope=filter=>d.scopes.push({filter,error:null});
  d.popErrorScope=()=>Promise.resolve(d.scopes.pop().error);
  const report=()=>{
    const scope=d.scopes.findLast(scope=>scope.filter==='validation');
    if(scope)scope.error??=foreign;else uncaptured.push(foreign);
  };
  const allocate=d.createBuffer;
  d.createBuffer=descriptor=>{
    // A real GPUDevice reports invalid source-owned API calls to the active
    // validation scope or uncapturederror; neither belongs to this uploader.
    if(descriptor.usage===0){report();return {destroy(){}};}
    return allocate(descriptor);
  };
  const callback=()=>d.createBuffer({size:4,usage:0});
  p.onUpload(callback);
  const clear=p.clearUpdateRanges;
  p.clearUpdateRanges=function(){callback();return clear.call(this);};
  const history=sharedHistory?createWebGLInstanceHistory({geometry:true}):null;
  const gpu=createGpuBufferGeometry(d,g,{instanceHistory:history});
  await gpu.whenIdle();
  p.array[0]=8;p.array[3]=9;p.addUpdateRange(3,1);p.needsUpdate=true;
  gpu.update();await gpu.whenIdle();
  assert.equal(gpu.failed,false);assert.equal(uncaptured.length,3);
  assert.ok(uncaptured.every(error=>error===foreign));assert.deepEqual(d.scopes,[]);
  assert.equal(new Float32Array(gpu.vertexBuffer.data)[0],0,'unrequested CPU edit remains stale');
  assert.equal(new Float32Array(gpu.vertexBuffer.data)[3],9,'requested upload still commits before its callback');
  gpu.dispose();history?.dispose();
});

test('a failed second error-scope push unwinds the first without issuing geometry work',()=>{
  const d=geometryDevice(),failure=new Error('scope installation failed');
  d.pushErrorScope=filter=>{
    if(filter==='out-of-memory')throw failure;
    d.scopes.push(filter);
  };
  assert.throws(()=>createGpuBufferGeometry(d,geometry()),error=>error===failure);
  assert.deepEqual(d.scopes,[]);assert.equal(d.buffers.length,0);assert.equal(d.writes.length,0);
});

test('independent replicas consume public ranges with separate GPU histories',()=>{
  const a=geometryDevice(),b=geometryDevice(),g=geometry(),x=createGpuBufferGeometry(a,g),y=createGpuBufferGeometry(b,g);
  const p=g.attributes.position;p.array.fill(9);p.addUpdateRange(0,1);p.needsUpdate=true;
  x.update();y.update();
  assert.deepEqual([...new Float32Array(x.vertexBuffer.data)],[9,0,0,1,0,0,0,1,0]);
  assert.deepEqual([...new Float32Array(y.vertexBuffer.data)],Array(9).fill(9));
  assert.throws(()=>bufferGeometrySnapshot(x,b),{code:'GEOMETRY_GPU_DEVICE'});x.dispose();y.dispose();
});

test('failed setup releases buffers without masking shape, upload or listener errors', () => {
  const d = geometryDevice(), account = createGpuResidencyAccount();
  assert.throws(() => createGpuBufferGeometry(d, undefined, {account}), {code: 'GEOMETRY_GPU_SHAPE'});
  for (const upload of [true, false]) {
    const g = geometry(), failure = new Error('setup failed');
    let removals = 0;
    g.removeEventListener = () => { removals++; throw Error('failed detach'); };
    if (upload) g.attributes.position.onUpload(() => { throw failure; });
    else g.addEventListener = () => { throw failure; };
    assert.throws(() => createGpuBufferGeometry(d, g, {account}), error => error === failure);
    assert.equal(removals, upload ? 0 : 1);
    assert.equal(account.bytes, 0);
    assert.ok(d.buffers.at(-1).destroyed);
  }
});

test('throwing listener removal still closes residency and interrupts an outstanding GPU wait', async () => {
  const d = geometryDevice(), account = createGpuResidencyAccount(), fence = deferred();
  const g = geometry().setAttribute('normal', attribute(9)), failure = new Error('detach failed');
  const gpu = createGpuBufferGeometry(d, g, {account});
  d.completion = fence.promise;
  const idle = gpu.whenIdle();
  let removals = 0;
  g.removeEventListener = () => { removals++; throw failure; };
  try {
    assert.equal(account.bytes, 72);
    assert.throws(() => gpu.dispose(), error => error === failure);
    assert.equal(gpu.bufferBytes, 0);
    assert.equal(account.bytes, 0);
    assert.ok(d.buffers.every(buffer => buffer.destroyed));
    gpu.dispose();
    assert.equal(removals, 1);
    await assert.rejects(idle, {code: 'GEOMETRY_GPU_DISPOSED'});
  } finally { fence.resolve(); await idle.catch(() => {}); }
});

test('source disposal releases residency and later use recreates it without changing source identity',()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g),old=gpu.vertexBuffer,p=g.attributes.position;
  g.dispose();assert.equal(old.destroyed,true);assert.equal(gpu.disposed,false);assert.equal(gpu.bufferBytes,0);
  assert.throws(()=>bufferGeometrySnapshot(gpu,d),{code:'GEOMETRY_GPU_RELEASED'});
  p.array[0]=8;gpu.update();assert.notEqual(gpu.vertexBuffer,old);assert.equal(g.attributes.position,p);
  assert.equal(new Float32Array(gpu.vertexBuffer.data)[0],8);assert.equal(gpu.diagnostics.generation,1);
  gpu.dispose();gpu.dispose();assert.equal(gpu.disposed,true);assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_DISPOSED'});
});

test('replacement attributes can resize while resident source resizing is refused before writes',()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g),before=d.writes.length;
  const p=g.attributes.position;p.array=new Float32Array(18);p.count=6;p.needsUpdate=true;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_RESIZE'});assert.equal(d.writes.length,before);assert.equal(gpu.failed,false);
  g.setAttribute('position',attribute(18));gpu.update();assert.equal(gpu.vertexCount,6);assert.equal(gpu.diagnostics.allocations,2);
  gpu.dispose();
});

test('admission budgets and invalid late attributes have no upload side effects',()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g,{maxBytes:36,maxAttributes:1});
  const p=g.attributes.position;p.array[0]=3;p.needsUpdate=true;
  g.setAttribute('normal',attribute(9));const count=d.writes.length;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_LIMIT'});assert.equal(d.writes.length,count);
  g.deleteAttribute('normal');gpu.update();assert.equal(new Float32Array(gpu.vertexBuffer.data)[0],3);
  p.addUpdateRange(8,2);p.needsUpdate=true;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_SHAPE'});assert.equal(gpu.failed,false);gpu.dispose();
});

test('spatial queries copy resident instance matrices, preserving partial writes and retirement',async t=>{
  const {InstancedMesh,MeshStandardMaterial}=await import(pathToFileURL(path.join(root,'build/three.core.js')));
  const d=geometryDevice(), object=new InstancedMesh(geometry(),new MeshStandardMaterial(),2);
  const gpu=createGpuInstanceAttributes(d,object), attribute=object.instanceMatrix;
  t.after(()=>gpu.dispose());
  const values=new Float32Array(32);
  const read=()=>instanceAttributesSnapshot(gpu,d).copyPrimaryFloats(values);
  attribute.array[12]=5;
  attribute.array[28]=9;
  gpu.update();
  assert.ok(read());
  assert.deepEqual([values[12],values[28]],[0,0]);
  attribute.addUpdateRange(28,1);
  attribute.needsUpdate=true;
  gpu.update();
  assert.ok(read());
  assert.deepEqual([values[12],values[28]],[0,9]);
  values[28]=0;
  assert.ok(read());
  assert.equal(values[28],9);
  const snapshot=instanceAttributesSnapshot(gpu,d);
  assert.equal(instanceAttributesSnapshot(gpu,d),snapshot);
  assert.ok(Object.isFrozen(snapshot));
  object.count=1;
  assert.equal(instanceAttributesSnapshot(gpu,d).instanceCount,1);
  assert.equal(snapshot.instanceCount,2);
  object.count=3;
  assert.throws(()=>instanceAttributesSnapshot(gpu,d),{code:'GEOMETRY_GPU_SHAPE'});
  assert.equal(snapshot.copyPrimaryFloats(new Float32Array(33)),false);
  gpu.release();
  assert.throws(()=>instanceAttributesSnapshot(gpu,d),{code:'GEOMETRY_GPU_RELEASED'});
  assert.equal(snapshot.copyPrimaryFloats(values),false);
});

test('draw ranges are read at consumption time without uploading CPU arrays',()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g);
  const before=bufferGeometrySnapshot(gpu,d);
  assert.equal(bufferGeometrySnapshot(gpu,d),before);
  assert.ok(Object.isFrozen(before)&&Object.isFrozen(before.drawRange));
  g.setDrawRange(-0,Infinity);
  assert.ok(Object.is(bufferGeometrySnapshot(gpu,d).drawRange.first,-0));
  g.setDrawRange(1,1);assert.deepEqual(bufferGeometrySnapshot(gpu,d).drawRange,{first:1,count:1});
  g.setDrawRange(7,Infinity);
  const disjoint=bufferGeometrySnapshot(gpu,d);
  assert.deepEqual(disjoint.drawRange,{first:3,count:0});
  g.setDrawRange(3,Infinity);
  const touching=bufferGeometrySnapshot(gpu,d);
  assert.deepEqual(touching.drawRange,disjoint.drawRange);
  assert.equal(disjoint.drawRangePastEnd,true);
  assert.equal(touching.drawRangePastEnd,false);
  assert.equal(bufferGeometrySnapshot(gpu,d),touching);
  assert.deepEqual(before.drawRange,{first:0,count:3});
  assert.equal(d.writes.length,1);gpu.dispose();
});

test('draws in a throwing upload see the new resident revision without changing prior draws',t=>{
  const d=geometryDevice(),g=geometry().setIndex([0,1,2]),gpu=createGpuBufferGeometry(d,g);
  t.after(()=>gpu.dispose());
  for(const [attribute,key] of [[g.attributes.position,'primaryRevision'],[g.index,'indexRevision']]){
    const before=bufferGeometrySnapshot(gpu,d),revision=before[key];
    let during;
    attribute.array[0]=2;attribute.needsUpdate=true;
    attribute.onUpload(()=>{during=bufferGeometrySnapshot(gpu,d);throw new Error('after write');});
    assert.throws(()=>gpu.update(),/after write/);
    assert.ok(during[key]>revision);
    assert.equal(before[key],revision);
    assert.equal(bufferGeometrySnapshot(gpu,d)[key],during[key]);
    attribute.onUpload(()=>{});gpu.update();
    assert.notEqual(bufferGeometrySnapshot(gpu,d),during);
  }
});

test('native failures and device loss terminate and retire allocations',async()=>{
  for(const failure of ['write','scope','loss']){
    const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g);await gpu.whenIdle();
    if(failure==='loss')d.lose();
    else {g.attributes.position.needsUpdate=true;if(failure==='write')d.writeError=new Error('queue');else d.scopeError={message:'validation'};
      if(failure==='write')assert.throws(()=>gpu.update(),/queue/);else gpu.update();}
    await assert.rejects(gpu.whenIdle());assert.equal(gpu.failed,true);assert.equal(gpu.bufferBytes,0);
    assert.ok(d.buffers.every(b=>b.destroyed));gpu.dispose();
  }
});

test('empty geometry owns legal padded storage and a zero draw range',()=>{
  const d=geometryDevice(),g=new BufferGeometry().setAttribute('position',attribute(0)),gpu=createGpuBufferGeometry(d,g);
  assert.equal(gpu.vertexCount,0);assert.equal(gpu.bufferBytes,4);assert.equal(d.writes.length,0);
  assert.deepEqual(bufferGeometrySnapshot(gpu,d).drawRange,{first:0,count:0});gpu.dispose();
});

test('an earlier upload callback replaces a later same-sized view at source ordering',()=>{
  const d=geometryDevice(),g=geometry();g.setAttribute('normal',attribute(9));
  const gpu=createGpuBufferGeometry(d,g);
  g.attributes.position.onUpload(()=>{g.attributes.normal.array=new Float32Array(9).fill(8);g.attributes.normal.needsUpdate=true;});
  g.attributes.position.needsUpdate=true;gpu.update();
  const normal=bufferGeometrySnapshot(gpu,d).vertexBuffers[1];
  assert.deepEqual([...new Float32Array(normal.data)],Array(9).fill(8));gpu.dispose();
});

test('queue completion failures are terminal rather than a successful reusable residency',async()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g);
  const error=new Error('completion');d.completion=Promise.reject(error);d.completion.catch(()=>{});
  await assert.rejects(gpu.whenIdle(),e=>e===error);assert.equal(gpu.failed,true);assert.equal(gpu.bufferBytes,0);gpu.dispose();
});


test('rejected error scopes terminate residency even before whenIdle is called',async()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g);await gpu.whenIdle();
  const error=new Error('scope rejected');
  d.popErrorScope=()=>{d.scopes.pop();return Promise.reject(error);};
  g.attributes.position.needsUpdate=true;gpu.update();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(gpu.failed,true);assert.equal(gpu.bufferBytes,0);
  assert.throws(()=>gpu.update(),e=>e===error);gpu.dispose();
});

for (const stalled of ['sibling', 'earlier', 'both']) for (const failedScope of [0, 1])
test(`known geometry scope ${failedScope} errors release uploads blocked by ${stalled} validation`,async()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g);await gpu.whenIdle();
  const earlier=deferred(),sibling=deferred(),failure=deferred(),fence=deferred();
  if(stalled==='sibling')earlier.resolve(null);
  if(stalled==='earlier')sibling.resolve(null);
  const reports=[earlier.promise,Promise.resolve(null)];
  d.popErrorScope=()=>{assert.ok(d.scopes.pop());return reports.shift()??Promise.resolve(null);};
  d.completion=fence.promise;
  g.attributes.position.needsUpdate=true;gpu.update();
  reports.push(...(failedScope===0?[failure.promise,sibling.promise]:[sibling.promise,failure.promise]));
  g.attributes.position.needsUpdate=true;gpu.update();
  const owned=d.buffers.slice();for(const buffer of owned){buffer.destroys=0;buffer.destroy=()=>{buffer.destroyed=true;buffer.destroys++;};}
  let outcome,replacement;
  const idle=gpu.whenIdle().then(()=>{outcome={status:'fulfilled'};},error=>{outcome={status:'rejected',error};});
  try{
    failure.resolve({message:'known geometry upload failure'});
    await new Promise(resolve=>setImmediate(resolve));
    assert.ok(outcome,'a known upload error must stop waiting for sibling scopes, earlier uploads and queue completion');
    assert.equal(outcome.status,'rejected');assert.equal(outcome.error.code,'GEOMETRY_GPU_DEVICE');
    assert.match(outcome.error.message,/known geometry upload failure/);
    assert.equal(gpu.failed,true);assert.equal(gpu.bufferBytes,0);assert.equal(gpu.shadowBytes,0);
    assert.equal(gpu.diagnostics.residentAttributes,0);assert.deepEqual(d.scopes,[]);
    assert.ok(owned.every(buffer=>buffer.destroys===1));
    assert.throws(()=>gpu.update(),error=>error===outcome.error);

    replacement=createGpuBufferGeometry(d,g);const fresh=d.buffers.slice(owned.length);
    gpu.dispose();earlier.resolve({message:'late earlier failure'});sibling.resolve({message:'late sibling failure'});
    fence.resolve();await new Promise(resolve=>setImmediate(resolve));
    assert.equal(replacement.failed,false);assert.ok(fresh.every(buffer=>!buffer.destroyed));
    assert.ok(owned.every(buffer=>buffer.destroys===1),'late scope completion cannot release buffers twice');
    await replacement.whenIdle();
  }finally{
    earlier.resolve(null);sibling.resolve(null);failure.resolve(null);fence.resolve();
    gpu.dispose();replacement?.dispose();await idle;
  }
});

test('successful geometry uploads still wait for every scope, earlier upload and queue completion',async()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g);await gpu.whenIdle();
  const earlier=deferred(),invalid=deferred(),oom=deferred(),fence=deferred();
  const reports=[earlier.promise,Promise.resolve(null),invalid.promise,oom.promise];
  d.popErrorScope=()=>{assert.ok(d.scopes.pop());return reports.shift()??Promise.resolve(null);};d.completion=fence.promise;
  g.attributes.position.needsUpdate=true;gpu.update();g.attributes.position.needsUpdate=true;gpu.update();
  let completed=false;const idle=gpu.whenIdle().then(()=>{completed=true;});
  try{
    invalid.resolve(null);await new Promise(resolve=>setImmediate(resolve));assert.equal(completed,false);
    oom.resolve(null);await new Promise(resolve=>setImmediate(resolve));assert.equal(completed,false);
    earlier.resolve(null);await new Promise(resolve=>setImmediate(resolve));assert.equal(completed,false);
    fence.resolve();await idle;assert.equal(completed,true);assert.equal(gpu.failed,false);
    assert.equal(gpu.bufferBytes,36);assert.ok(d.buffers.every(buffer=>!buffer.destroyed));
  }finally{
    earlier.resolve(null);invalid.resolve(null);oom.resolve(null);fence.resolve();await idle;gpu.dispose();
  }
});

test('source counts cannot outgrow stale residency and unsupported deformation inputs are explicit',()=>{
  const d=geometryDevice(),g=geometry(),gpu=createGpuBufferGeometry(d,g),p=g.attributes.position;
  p.array=new Float32Array(18);p.count=6;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_SHAPE'});
  assert.equal(gpu.vertexCount,3);assert.equal(gpu.failed,false);
  g.setAttribute('position',attribute(18));gpu.update();assert.equal(gpu.vertexCount,6);
  g.morphAttributes={position:[attribute(18)]};
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_SHAPE'});
  g.morphAttributes={};g.isInstancedBufferGeometry=true;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_SHAPE'});gpu.dispose();
});

test('normalized/integer/half sources upload the GL float-attribute conversion; ranges stay element-exact',()=>{
  const d=geometryDevice(), g=geometry(), f32=b=>[...new Float32Array(b.data)];
  const color=new BufferAttribute(new Uint8Array([255,0,128,255, 0,51,255,0, 1,2,3,4]),4,true);
  const uv=new BufferAttribute(new Int16Array([-32768,32767, 0,-1, 16384,-16384]),2,true);
  const normal=new BufferAttribute(new Int8Array([1,-2,3, 4,5,-6, 7,8,9]),3); // not normalized: values as floats
  g.setAttribute('color',color).setAttribute('uv',uv).setAttribute('normal',normal);
  const gpu=createGpuBufferGeometry(d,g),snap=bufferGeometrySnapshot(gpu,d);
  const buffer=name=>snap.vertexBuffers[snap.layouts.findIndex(l=>l.attributes.some(a=>a.shaderLocation===({normal:1,uv:3,color:4})[name]))];
  assert.deepEqual(f32(buffer('color')),[1,0,128/255,1, 0,0.2,1,0, 1/255,2/255,3/255,4/255].map(Math.fround));
  assert.deepEqual(f32(buffer('uv')),[-1,1, 0,-1/32767, 16384/32767,-16384/32767].map(Math.fround),'signed: max(c/32767,-1)');
  assert.deepEqual(f32(buffer('normal')),[1,-2,3,4,5,-6,7,8,9]);
  for(const l of snap.layouts)for(const a of l.attributes)assert.match(a.format,/^float32x[234]$/);
  // A source range uploads only its converted elements; GPU-stale edits stay stale.
  color.array[0]=0;color.array[5]=255;color.addUpdateRange(5,1);color.needsUpdate=true;gpu.update();
  const c=f32(buffer('color'));assert.equal(c[5],1);assert.equal(c[0],1,'outside the range stays GPU-stale');
  // Halves decode exactly, including subnormals, infinities and signed zero.
  const half=new Float16BufferAttribute(new Uint16Array(9),3);
  half.setXYZ(0,0.5,-2,65504);half.setXYZ(1,2**-24,-0,Infinity);half.setXYZ(2,1/3,0,0);half.array[5]=0x7c00; // toHalfFloat clamps Infinity; store the raw bits
  const h=new BufferGeometry().setAttribute('position',half);
  const hs=bufferGeometrySnapshot(createGpuBufferGeometry(d,h),d);
  const hv=f32(hs.vertexBuffers[0]);
  assert.deepEqual(hv.slice(0,6),[0.5,-2,65504,2**-24,-0,Infinity]);assert.ok(Object.is(hv[4],-0));
  assert.equal(hv[6],Math.fround(0.333251953125));
  // Changing normalization of a resident stream is a new layout, not an in-place patch.
  color.normalized=false;color.needsUpdate=true;assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_FORMAT'});
});

for(const transfer of [false,true])
test(`onUpload(disposeArray): released arrays stay drawable until a newer version needs data (transfer=${transfer})`,()=>{
  const d=geometryDevice(),g=geometry(),position=g.attributes.position;
  position.onUpload(function(){
    if(transfer)structuredClone(this.array,{transfer:[this.array.buffer]});
    else this.array=null;
  });
  const gpu=createGpuBufferGeometry(d,g);
  if(transfer)assert.equal(position.array.byteLength,0);
  else assert.equal(position.array,null,'callback ran after the upload');
  gpu.update();gpu.update();
  assert.equal(bufferGeometrySnapshot(gpu,d).vertexCount,3);
  assert.throws(()=>createGpuBufferGeometry(geometryDevice(),g),{code:'GEOMETRY_GPU_STORAGE'});
  position.needsUpdate=true;
  assert.throws(()=>gpu.update(),{code:'GEOMETRY_GPU_STORAGE'});
});
