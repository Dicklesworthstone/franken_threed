import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {before,test} from 'node:test';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {specializeGeometryBounds} from './geometry_bounds_specialization.mjs';
import {buildApplication} from './build_application.mjs';
import * as reference from '../../upstream/three.js/build/three.core.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
const exports={Box3:'math/Box3.js',Vector3:'math/Vector3.js',BufferGeometry:'core/BufferGeometry.js',
  BufferAttribute:'core/BufferAttribute.js',Float32BufferAttribute:'core/BufferAttribute.js',
  Int8BufferAttribute:'core/BufferAttribute.js',Uint8BufferAttribute:'core/BufferAttribute.js',
  Uint8ClampedBufferAttribute:'core/BufferAttribute.js',Int16BufferAttribute:'core/BufferAttribute.js',
  Uint16BufferAttribute:'core/BufferAttribute.js',Int32BufferAttribute:'core/BufferAttribute.js',
  Uint32BufferAttribute:'core/BufferAttribute.js',
  Float16BufferAttribute:'core/BufferAttribute.js',InterleavedBuffer:'core/InterleavedBuffer.js',
  InterleavedBufferAttribute:'core/InterleavedBufferAttribute.js',Mesh:'objects/Mesh.js',
  MeshBasicMaterial:'materials/MeshBasicMaterial.js',Raycaster:'core/Raycaster.js',
  Frustum:'math/Frustum.js',Matrix4:'math/Matrix4.js',PerspectiveCamera:'cameras/PerspectiveCamera.js'};
async function fixture(core,options={}) {
  const entry='\0geometry-bounds-fixture',plugin=marchingCubesRollupPlugin(options);
  const source=(core?'export {'+Object.keys(exports).join(',')+'} from '+JSON.stringify(path.join(upstream,'build/three.core.js'))+';':
    Object.entries(exports).map(([name,file])=>'export {'+name+'} from '+JSON.stringify(path.join(upstream,'src',file))+';').join('\n'))+
    'export {geometryBoundsDiagnostics as diagnostics} from '+JSON.stringify('\0f3d-geometry-bounds-adapter')+';'+
    (options.rustInstanceBounds?'export {InstancedMesh,Sphere} from '+JSON.stringify(path.join(upstream,'build/three.core.js'))+';'+
      'export {installRustInstanceBounds} from '+JSON.stringify('\0f3d-geometry-bounds-adapter')+';':'');
  const bundle=await rollup({input:entry,plugins:[{name:'bounds-fixture',resolveId(id){return id===entry?id:null;},
    load(id){return id===entry?source:null;}},plugin]});
  try {
    const {output}=await bundle.generate({format:'es'}),code=output[0].code;
    return {api:await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),code,
      report:plugin.api.getGeometryBoundsReport(),core};
  }finally{await bundle.close();}
}
let fixtures;
before(async()=>{fixtures=[await fixture(false),await fixture(true)];});
const boxValues=box=>[...box.min.toArray(),...box.max.toArray()];
test('instance sphere prefix preserves H5 rows, public identities and earlier escaped temporaries',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const pkg=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
  const wasm=await import(pathToFileURL(path.join(pkg,'f3d_runtime.js')));
  if(!wasm.f3d_instance_sphere_prefix)return t.skip('older runtime package');
  await wasm.default({module_or_path:fs.readFileSync(path.join(pkg,'f3d_runtime_bg.wasm'))});
  const {api}=await fixture(true,{rustInstanceBounds:true,enabledKernels:new Set(['geometryBounds','matrixMultiplication'])});
  const count=10000;
  function make(T){
    const g=new T.BufferGeometry();
    g.boundingSphere=new T.Sphere(new T.Vector3(),1);
    const mesh=new T.InstancedMesh(g,new T.MeshBasicMaterial(),count);
    const backing=new Float32Array(count*16+2).fill(19);
    backing.set(mesh.instanceMatrix.array,1);
    mesh.instanceMatrix.array=backing.subarray(1,-1);
    // Borrow the same private objects an application override can retain.
    const read=T.InstancedMesh.prototype.getMatrixAt,union=T.Sphere.prototype.union,sub=T.Vector3.prototype.subVectors;
    const vectors=new Set();let matrix,temp;
    T.InstancedMesh.prototype.getMatrixAt=function(i,m){matrix=m;return read.call(this,i,m);};
    T.Sphere.prototype.union=function(s){temp=s;return union.call(this,s);};
    T.Vector3.prototype.subVectors=function(a,b){vectors.add(this);return sub.call(this,a,b);};
    try{
      mesh.count=2;mesh.instanceMatrix.array[28]=4;
      mesh.computeBoundingSphere();
    }finally{
      T.InstancedMesh.prototype.getMatrixAt=read;T.Sphere.prototype.union=union;T.Vector3.prototype.subVectors=sub;
    }
    assert.equal(vectors.size,2);
    const sphere=mesh.boundingSphere,center=sphere.center;
    return {mesh,values(){
      assert.equal(mesh.boundingSphere,sphere);assert.equal(sphere.center,center);
      assert.equal(backing[0],19);assert.equal(backing.at(-1),19);
      return [...center.toArray(),sphere.radius,...temp.center.toArray(),temp.radius,
        ...matrix.elements,...[...vectors].flatMap(v=>v.toArray()),mesh.instanceMatrix.version];
    }};
  }
  const actual=make(api),expected=make(reference);
  assert.equal(api.installRustInstanceBounds({}),false);
  assert.ok(api.installRustInstanceBounds(wasm));
  const compare=(n,edit)=>{
    for(const {mesh} of [actual,expected]){
      mesh.count=n;edit?.(mesh,mesh.instanceMatrix.array);mesh.computeBoundingSphere();
    }
    assert.deepEqual(actual.values(),expected.values());
    assert.deepEqual(actual.mesh.instanceMatrix.array,expected.mesh.instanceMatrix.array);
  };
  compare(4,(_,m)=>{m[44]=m[60]=2;});
  assert.equal(api.diagnostics(actual.mesh).rustInstances,1,JSON.stringify(api.diagnostics(actual.mesh)));
  compare(count,(mesh,m)=>{
    mesh.geometry.boundingSphere.center.set(.125,-.25,.375);
    for(let i=0;i<count;i++){
      const p=16*i;
      m[p]=i%2?-1:1;m[p+1]=i/100000;m[p+5]=2;m[p+11]=.025;
      m[p+12]=49.5-Math.floor(i/100);m[p+13]=Math.abs(Math.sin(i));m[p+14]=49.5-i%100;
    }
  });
  assert.equal(api.diagnostics(actual.mesh).rustInstances,count);
  compare(1);compare(0);
  compare(3,(_,m)=>{m[0]=NaN;});
  assert.equal(api.diagnostics(actual.mesh).wasmCalls,2);

  for(const mode of ['callback','proxy','getter','alias','float64','custom-start','throw']){
    const run=T=>{
      const geometry=new T.BufferGeometry(),mesh=new T.InstancedMesh(geometry,new T.MeshBasicMaterial(),4);
      geometry.boundingSphere=new T.Sphere(new T.Vector3(),1);
      const target=mesh.boundingSphere=new T.Sphere(),trace=[];
      mesh.instanceMatrix.array[28]=4;
      const read=mesh.getMatrixAt,source=geometry.boundingSphere,begin=target.makeEmpty;
      if(mode==='callback'||mode==='throw')mesh.getMatrixAt=function(i,m){
        trace.push([i,target.radius]);if(i===2&&mode==='throw')throw new Error('stop');
        return read.call(this,i,m);
      };
      if(mode==='proxy')source.center=new Proxy(source.center,{
        get(object,key){trace.push(key);return object[key];},
        getOwnPropertyDescriptor(){assert.fail('speculative descriptor on proxy');},
        getPrototypeOf(){assert.fail('speculative prototype on proxy');},
      });
      if(mode==='getter')Object.defineProperty(source.center,'x',{get(){trace.push(target.radius);return trace.length;}});
      if(mode==='alias')target.center=source.center;
      if(mode==='float64')mesh.instanceMatrix.array=new Float64Array(mesh.instanceMatrix.array);
      if(mode==='custom-start')target.makeEmpty=function(){trace.push('begin');begin.call(this);this.radius=12;};
      if(mode==='throw')assert.throws(()=>mesh.computeBoundingSphere(),/stop/);
      else mesh.computeBoundingSphere();
      if(T===api)assert.equal(api.diagnostics(mesh).wasmCalls,0,mode);
      return [trace,...target.center.toArray(),target.radius];
    };
    assert.deepEqual(run(api),run(reference),mode);
  }
});
test('instanced picking resumes after early hits with live rows and bounded Wasm input',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const pkg=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
  const wasm=await import(pathToFileURL(path.join(pkg,'f3d_runtime.js')));
  if(!wasm.f3d_instance_ray_prefix)return t.skip('older runtime package');
  await wasm.default({module_or_path:fs.readFileSync(path.join(pkg,'f3d_runtime_bg.wasm'))});
  const {api}=await fixture(true,{rustInstanceBounds:true,rustInstanceRaycast:true,
    enabledKernels:new Set(['geometryBounds','matrixMultiplication'])});
  let copied=0,calls=0;
  api.installRustInstanceBounds({...wasm,f3d_instance_ray_prefix(rows,query){
    copied+=rows.length/16;calls++;
    return wasm.f3d_instance_ray_prefix(rows,query);
  }});
  function run(T,mode){
    const geometry=new T.BufferGeometry();
    geometry.setAttribute('position',new T.Float32BufferAttribute([-1,-1,0,1,-1,0,0,1,0],3));
    const count=1024,mesh=new T.InstancedMesh(geometry,new T.MeshBasicMaterial({side:2}),count);
    const caster=new T.Raycaster(new T.Vector3(0,0,5),new T.Vector3(0,0,-1));
    const rows=mesh.instanceMatrix.array,hits=[],trace=[];
    for(let i=0;i<count;i++)rows[i*16+12]=i===1||mode==='dense'?0:30;
    const read=mesh.getMatrixAt;
    hits.push=function(hit){
      trace.push(hit.instanceId);
      if(hit.instanceId===1){
        rows[850*16+12]=0;
        if(mode==='override')mesh.getMatrixAt=function(i,m){
          trace.push(-i);
          if(i===400)throw Error('stop at 400');
          return read.call(this,i,m);
        };
      }
      return Array.prototype.push.call(this,hit);
    };
    mesh.computeBoundingSphere();
    const before=T===api?api.diagnostics(mesh).wasmCalls:0;
    copied=calls=0;
    if(mode==='override')assert.throws(()=>caster.intersectObject(mesh,false,hits),/stop at 400/);
    else caster.intersectObject(mesh,false,hits);
    if(T===api){
      const skipped=api.diagnostics(mesh).rustRayMisses??0;
      assert.equal(api.diagnostics(mesh).wasmCalls-before,calls);
      assert.ok(calls<=1+Math.ceil(Math.log2(count)),'bounded rechecks even when no rows were skipped');
      assert.ok(copied<=count*2,'at most two matrix sweeps, including dense hit sets');
      if(mode==='move')assert.ok(skipped>750,'the early hit left the sparse suffix in JS: '+skipped);
      else assert.equal(skipped,0);
    }
    return [trace,hits.map(h=>[h.object===mesh,h.instanceId,h.faceIndex,h.distance,h.point.toArray()])];
  }
  for(const mode of ['move','dense','override'])assert.deepEqual(run(api,mode),run(reference,mode),mode);
  // An application packaged with only the sphere prefix keeps the complete
  // source loop, including the same write from inside intersects.push.
  assert.ok(api.installRustInstanceBounds({f3d_instance_sphere_prefix:wasm.f3d_instance_sphere_prefix}));
  assert.deepEqual(run(api,'sphere-only'),run(reference,'sphere-only'));
});
test('instanced picking skips only witnessed misses and resumes before any hit or user access',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const pkg=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
  const wasm=await import(pathToFileURL(path.join(pkg,'f3d_runtime.js')));
  if(!wasm.f3d_instance_ray_prefix)return t.skip('older runtime package');
  await wasm.default({module_or_path:fs.readFileSync(path.join(pkg,'f3d_runtime_bg.wasm'))});
  const {api}=await fixture(true,{rustInstanceBounds:true,rustInstanceRaycast:true,
    enabledKernels:new Set(['geometryBounds','matrixMultiplication'])});
  api.installRustInstanceBounds(wasm);
  function run(T,mode){
    const geometry=new T.BufferGeometry();
    geometry.setAttribute('position',new T.Float32BufferAttribute([-1,-1,0,1,-1,0,0,1,0],3));
    geometry.setAttribute('uv',new T.Float32BufferAttribute([0,0,1,0,.5,1],2));
    const mesh=new T.InstancedMesh(geometry,new T.MeshBasicMaterial({side:2}),8);
    const caster=new T.Raycaster(new T.Vector3(0,0,5),new T.Vector3(0,0,-1));
    const rows=mesh.instanceMatrix.array,trace=[];
    for(let i=0;i<mesh.count;i++){
      rows[16*i]=i%2?-1:1;
      rows[16*i+12]=i===0?-30:i<6||mode==='miss'?30:0;
    }
    mesh.visible=false;
    mesh.computeBoundingSphere();
    const original=T.Mesh.prototype.raycast;
    let world;
    T.Mesh.prototype.raycast=function(...args){world=this.matrixWorld;return original.apply(this,args);};
    try{caster.intersectObject(mesh);}finally{T.Mesh.prototype.raycast=original;}
    if(mode==='changed')rows[2*16+12]=0;
    if(mode==='accessor'){
      const origin=caster.ray.origin;
      Object.defineProperty(caster.ray,'origin',{get(){trace.push(world.elements[12]);return origin;}});
    }
    if(mode==='callback'||mode==='throw'){
      const read=mesh.getMatrixAt;
      mesh.getMatrixAt=function(i,matrix){
        trace.push([i,matrix.elements[12],world.elements[12]]);
        if(i===3){
          if(mode==='throw')throw Error('at 3');
          rows[4*16+12]=0;
        }
        return read.call(this,i,matrix);
      };
    }
    const target=[];
    if(mode==='mutate-on-hit')target.push=function(hit){
      trace.push([hit.instanceId,world.elements[12]]);rows[7*16+12]=30;
      return Array.prototype.push.call(this,hit);
    };
    if(mode==='throw')assert.throws(()=>caster.intersectObject(mesh,false,target),/at 3/);
    else caster.intersectObject(mesh,false,target);
    if(T===api)assert.equal(api.diagnostics(mesh).rustRayMisses??0,
      mode==='miss'?6:mode==='ties'||mode==='mutate-on-hit'?4:0,mode);
    return [trace,world.toArray(),target.map(h=>[h.object===mesh,h.instanceId,h.faceIndex,h.distance,
      h.point.toArray(),h.uv.toArray(),h.face.normal.toArray()])];
  }
  for(const mode of ['ties','miss','changed','mutate-on-hit','accessor','callback','throw'])
    assert.deepEqual(run(api,mode),run(reference,mode),mode);
});
const same=(actual,expected)=>{
  assert.equal(actual.length,expected.length);
  for(let i=0;i<actual.length;i++)assert.ok(Object.is(actual[i],expected[i]),'component '+i+': '+actual[i]+' != '+expected[i]);
};
const points=[-2.125,1.25,0,3.5,-4.25,2.125,0.5,0.25,-6.125,1.75,3.25,4.5];
const attribute=(api,values=points,Type=Float32Array,size=3)=>new api.BufferAttribute(new Type(values),size);
const interleaved=(api,values=points,Type=Float32Array,stride=7,offset=2)=>{
  const count=values.length/3*stride;
  // The source JSON writer views whole backing buffers as Uint32 words.
  // Keep byte-sized fixtures exportable while retaining nonzero subview offsets.
  const storage=new Type(Math.ceil((count+6)*Type.BYTES_PER_ELEMENT/4)*4/Type.BYTES_PER_ELEMENT).fill(777);
  const array=storage.subarray(3,3+count);
  for(let i=0;i<values.length;i+=3)array.set(values.slice(i,i+3),i/3*stride+offset);
  return new api.InterleavedBufferAttribute(new api.InterleavedBuffer(array,stride),3,offset);
};

test('previously refused source bounds scan lowers in both source and core builds without changing methods',()=>{
  const source=fs.readFileSync(path.join(upstream,'src/math/Box3.js'),'utf8');
  const generic=specializeNumericModule(source,{loopIslands:true});
  assert.equal(generic.report.loopIslands.candidates.find(item=>item.sourceSpan.line===90).route,'retained-js');
  assert.equal(specializeGeometryBounds(source+'\n// changed source').changed,false);
  const geometrySource=fs.readFileSync(path.join(upstream,'src/core/BufferGeometry.js'),'utf8');
  const radius=specializeNumericModule(geometrySource,{loopIslands:true});
  for(const line of [782,799])assert.equal(radius.report.loopIslands.candidates.find(item=>item.sourceSpan.line===line).route,'retained-js');
  for(const {api,report,core}of fixtures) {
    assert.equal(report.compiledModules,core?1:2);assert.equal(report.accelerationClaim,false);
    const compiled=report.modules.filter(item=>item.compiledMethods.length);
    assert.deepEqual(compiled.flatMap(item=>item.compiledMethods).sort(),['Box3.setFromBufferAttribute','BufferGeometry.computeBoundingSphere']);
    assert.ok(compiled.every(item=>item.sourceDerived && item.wasmBytes>0));
    const actual=new api.Box3(),expected=new reference.Box3(),min=actual.min,max=actual.max,method=actual.setFromBufferAttribute;
    assert.equal(method.name,'setFromBufferAttribute');assert.equal(method.length,1);
    assert.equal(actual.setFromBufferAttribute(attribute(api)),actual);expected.setFromBufferAttribute(attribute(reference));
    same(boxValues(actual),boxValues(expected));assert.equal(actual.min,min);assert.equal(actual.max,max);assert.equal(actual.setFromBufferAttribute,method);
    assert.deepEqual(api.diagnostics(actual),{wasmCalls:1,fallbackCalls:0,lastFailure:null});
  }
});

test('f32/f64, item strides, empty inputs, signed zeros and exceptional values preserve source results',()=>{
  for(const {api}of fixtures)for(const Type of [Float32Array,Float64Array])for(const size of [3,4,7]) {
    for(const input of [[],[0,-0,0,-0,0,-0],points,[Infinity,2,-Infinity,-Infinity,-3,Infinity],[NaN,1,2,4,5,6]]) {
      const values=[];for(let i=0;i<input.length;i+=3)values.push(...input.slice(i,i+3),...Array(size-3).fill(777));
      const actual=new api.Box3(),expected=new reference.Box3();
      actual.setFromBufferAttribute(attribute(api,values,Type,size));expected.setFromBufferAttribute(attribute(reference,values,Type,size));
      same(boxValues(actual),boxValues(expected));
      assert.equal(api.diagnostics(actual).wasmCalls,input.some(Number.isNaN)?0:1);
    }
  }
});

test('interleaved bounds use guarded record offsets without changing source arrays or public identities',()=>{
  for(const {api}of fixtures)for(const Type of [Float32Array,Float64Array])for(const stride of [3,7]) {
    for(const values of [[],[0,-0,0,-0,0,-0],points,[Infinity,2,-Infinity,-Infinity,-3,Infinity],[NaN,1,2,4,5,6]]) {
      const a=interleaved(api,values,Type,stride,stride===3?0:2),b=interleaved(reference,values,Type,stride,stride===3?0:2);
      const actual=new api.Box3(),expected=new reference.Box3(),min=actual.min,max=actual.max;
      const storage=a.data,array=storage.array,bytes=new Uint8Array(array.buffer).slice();
      assert.equal(actual.setFromBufferAttribute(a),actual);expected.setFromBufferAttribute(b);
      same(boxValues(actual),boxValues(expected));assert.equal(actual.min,min);assert.equal(actual.max,max);
      assert.equal(a.data,storage);assert.equal(storage.array,array);assert.deepEqual(new Uint8Array(array.buffer),bytes);
      assert.equal(api.diagnostics(actual).wasmCalls,values.some(Number.isNaN)?0:1);
    }
  }
});

const quantizedTypes=[
  [Int8Array,-128,127],[Uint8Array,0,255],[Uint8ClampedArray,0,255],
  [Int16Array,-32768,32767],[Uint16Array,0,65535],
  [Int32Array,-2147483648,2147483647],[Uint32Array,0,4294967295],
  [Float32Array,-2.125,3.5],
];
test('quantized boxes and spheres run native source decoding for all integer types and attribute layouts',()=>{
  for(const {api}of fixtures)for(const [Type,min,max]of quantizedTypes)for(const normalized of [false,true])
    for(const layout of ['contiguous','typed-class','interleaved']) {
      const values=[min,max,0,max,1,min,-1,0,2,Math.trunc(max/2),min,1];
      const make=lib=>{
        const g=new lib.BufferGeometry();let a;
        if(layout==='interleaved')a=interleaved(lib,values,Type,8,3);
        else if(layout==='typed-class')a=new lib[Type.name.replace('Array','BufferAttribute')](values,3);
        else {
          const storage=new Type(values.length+6).fill(7),view=storage.subarray(3,3+values.length);
          view.set(values);a=new lib.BufferAttribute(view,3);
        }
        a.normalized=normalized;g.setAttribute('position',a);return g;
      };
      const actual=make(api),expected=make(reference),position=actual.attributes.position,array=position.array;
      const bytes=new Uint8Array(array.buffer).slice(),version=position.isInterleavedBufferAttribute?position.data.version:position.version;
      for(const g of [actual,expected]){g.computeBoundingBox();g.computeBoundingSphere();}
      same(boxValues(actual.boundingBox),boxValues(expected.boundingBox));
      same(actual.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
      assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius),Type.name+' '+layout);
      assert.equal(position.array,array);assert.deepEqual(new Uint8Array(array.buffer),bytes);
      assert.equal(position.isInterleavedBufferAttribute?position.data.version:position.version,version);
      assert.deepEqual(api.diagnostics(actual.boundingBox),{wasmCalls:1,fallbackCalls:0,lastFailure:null});
      assert.deepEqual(api.diagnostics(actual),{wasmCalls:1,fallbackCalls:0,lastFailure:null});
    }
});

test('quantized relative and absolute morph bounds preserve mixed normalized storage and shared record lanes',()=>{
  for(const {api}of fixtures)for(const [Position,min,max]of quantizedTypes)
    for(const Morph of [Float64Array,Int8Array,Uint16Array])for(const relative of [false,true])for(const shared of [false,true]) {
      const make=lib=>{
        const g=new lib.BufferGeometry(),position=interleaved(lib,[min,0,max,max,1,min,-1,2,3],Position,9,1);
        position.normalized=true;
        let morph;
        if(shared) {
          for(let i=0;i<3;i++)position.data.array.set([i-1,2,1],i*9+5);
          morph=new lib.InterleavedBufferAttribute(position.data,3,5,false);
        }else {
          morph=interleaved(lib,[-2,1,0,1,2,-1,0,-1,2],Morph,6,2);
          morph.normalized=Morph!==Float64Array;
        }
        g.setAttribute('position',position);g.morphAttributes.position=[morph];g.morphTargetsRelative=relative;return g;
      };
      const actual=make(api),expected=make(reference);
      for(let frame=0;frame<2;frame++) {
        for(const g of [actual,expected]) {
          const a=g.attributes.position,m=g.morphAttributes.position[0];
          a.data.array[1]=frame?1:min;m.data.array[m.offset+2]=frame?-1:1;
          g.computeBoundingBox();g.computeBoundingSphere();
        }
        same(boxValues(actual.boundingBox),boxValues(expected.boundingBox));
        same(actual.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
        assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius));
        assert.deepEqual(actual.toJSON().data.boundingSphere,expected.toJSON().data.boundingSphere);
      }
      assert.deepEqual(api.diagnostics(actual),{wasmCalls:4,fallbackCalls:0,lastFailure:null});
      assert.equal(api.diagnostics(actual.boundingBox).wasmCalls,2);
    }
});

test('normalized constructor and interleaved array hooks retain exact source calls and exception boundaries',()=>{
  for(const {api}of fixtures)for(const mode of ['own-constructor','constructor-getter','prototype-constructor','global-constructor','array-getter','max-getter','iterator-close','throw']) {
    const logs=[[],[]],make=lib=>({box:new lib.Box3(),attribute:interleaved(lib,points.map(v=>v*1000),Int16Array)});
    const actual=make(api),expected=make(reference);let current=0,restore=()=>{};
    for(const item of [actual,expected])item.attribute.normalized=true;
    for(const [i,item]of [actual,expected].entries()) {
      const values=item.attribute.array;
      if(mode==='own-constructor')Object.defineProperty(values,'constructor',{value:Float32Array});
      if(mode==='constructor-getter'||mode==='throw') {
        let calls=0;
        Object.defineProperty(values,'constructor',{get(){logs[i].push('constructor');
          if(mode==='throw' && ++calls===5)throw new RangeError('decode stopped');return Int16Array;}});
      }
      if(mode==='array-getter')Object.defineProperty(item.attribute,'array',{get(){logs[i].push('array');return values;}});
    }
    if(mode==='prototype-constructor') {
      const original=Object.getOwnPropertyDescriptor(Int16Array.prototype,'constructor');
      Object.defineProperty(Int16Array.prototype,'constructor',{configurable:true,get(){logs[current].push('prototype');return Int16Array;}});
      restore=()=>Object.defineProperty(Int16Array.prototype,'constructor',original);
    }
    if(mode==='global-constructor') {
      const original=Object.getOwnPropertyDescriptor(globalThis,'Float32Array');
      Object.defineProperty(globalThis,'Float32Array',{configurable:true,get(){logs[current].push('global');return original.value;}});
      restore=()=>Object.defineProperty(globalThis,'Float32Array',original);
    }
    if(mode==='max-getter') {
      const original=Object.getOwnPropertyDescriptor(Math,'max');
      Object.defineProperty(Math,'max',{configurable:true,get(){logs[current].push('max');return original.value;}});
      restore=()=>Object.defineProperty(Math,'max',original);
    }
    if(mode==='iterator-close') {
      const proto=Object.getPrototypeOf(Object.getPrototypeOf([][Symbol.iterator]()));
      const original=Object.getOwnPropertyDescriptor(proto,'return'),uint=globalThis.Uint32Array;
      Object.defineProperty(proto,'return',{configurable:true,value(){logs[current].push('iterator-close');return {done:true};}});
      globalThis.Uint32Array=Float32Array;
      restore=()=>{
        globalThis.Uint32Array=uint;
        if(original)Object.defineProperty(proto,'return',original);else Reflect.deleteProperty(proto,'return');
      };
    }
    try {
      for(let i=0;i<2;i++) {
        const item=[actual,expected][i];current=i;
        if(mode==='throw')assert.throws(()=>item.box.setFromBufferAttribute(item.attribute),{name:'RangeError',message:'decode stopped'});
        else item.box.setFromBufferAttribute(item.attribute);
      }
    }finally{restore();}
    same(boxValues(actual.box),boxValues(expected.box));assert.deepEqual(logs[0],logs[1],mode);
    if(mode==='iterator-close')assert.deepEqual(logs[0],[]);
    assert.equal(api.diagnostics(actual.box).wasmCalls,0,mode);
  }
});

test('unsupported normalized Float64, half floats and shared integer storage retain the original route',()=>{
  for(const {api}of fixtures)for(const mode of ['float64','half','shared']) {
    const make=lib=>{
      const box=new lib.Box3();let a;
      if(mode==='half')a=new lib.Float16BufferAttribute([0x3c00,0x4000,0x4200,0x4400,0x4500,0x4600],3);
      else if(mode==='float64')a=new lib.BufferAttribute(new Float64Array(points),3,true);
      else {const array=new Int16Array(new SharedArrayBuffer(12));array.set([-32768,0,32767,12,24,36]);a=new lib.BufferAttribute(array,3,true);}
      return {box,a};
    };
    const actual=make(api),expected=make(reference);
    for(const value of [actual,expected]) {
      if(mode==='float64')assert.throws(()=>value.box.setFromBufferAttribute(value.a),/Invalid component type/);
      else value.box.setFromBufferAttribute(value.a);
    }
    same(boxValues(actual.box),boxValues(expected.box));assert.equal(api.diagnostics(actual.box).wasmCalls,0);
  }
});

test('interleaved ordinary and morph bounds retain independent storage layouts and live shared records',()=>{
  for(const {api}of fixtures)for(const relative of [false,true])for(const layout of ['base','morph','both','shared'])
    for(const Position of [Float32Array,Float64Array])for(const Morph of [Float32Array,Float64Array]) {
      const make=lib=>{
        const g=new lib.BufferGeometry(),morphValues=points.map((value,i)=>value/3+(i%3-1)/7);
        const position=layout==='morph'?attribute(lib,points,Position):interleaved(lib,points,Position,10,1);
        let morph=layout==='base'?attribute(lib,morphValues,Morph):interleaved(lib,morphValues,Morph,6,3);
        if(layout==='shared') {
          for(let i=0;i<morphValues.length;i+=3)position.data.array.set(morphValues.slice(i,i+3),i/3*10+6);
          morph=new lib.InterleavedBufferAttribute(position.data,3,6);
        }
        g.setAttribute('position',position);g.morphAttributes.position=[morph];g.morphTargetsRelative=relative;return g;
      };
      const actual=make(api),expected=make(reference);let box,sphere,center;
      for(let frame=0;frame<3;frame++) {
        for(const g of [actual,expected]) {
          g.attributes.position.setX(0,g.attributes.position.getX(0)+0.375);
          g.morphAttributes.position[0].setZ(1,g.morphAttributes.position[0].getZ(1)-0.125);
          g.computeBoundingBox();g.computeBoundingSphere();
        }
        if(!box){box=actual.boundingBox;sphere=actual.boundingSphere;center=sphere.center;}
        assert.equal(actual.boundingBox,box);assert.equal(actual.boundingSphere,sphere);assert.equal(sphere.center,center);
        same(boxValues(box),boxValues(expected.boundingBox));same(center.toArray(),expected.boundingSphere.center.toArray());
        assert.ok(Object.is(sphere.radius,expected.boundingSphere.radius));
        assert.deepEqual(actual.attributes.position.array,expected.attributes.position.array);
        assert.deepEqual(actual.morphAttributes.position[0].array,expected.morphAttributes.position[0].array);
      }
      assert.deepEqual(api.diagnostics(actual),{wasmCalls:6,fallbackCalls:0,lastFailure:null});
      assert.equal(api.diagnostics(box).wasmCalls,3);
    }
});

test('live geometry edits and absolute/relative morph bounds keep public box/sphere state and export current',()=>{
  for(const {api}of fixtures)for(const relative of [false,true]) {
    const make=lib=>{
      const geometry=new lib.BufferGeometry();geometry.setAttribute('position',attribute(lib));
      geometry.morphAttributes.position=[attribute(lib,points.map((v,i)=>v*0.5+(i%3-1)*2)),attribute(lib,points.map(v=>v*-0.25))];
      geometry.morphTargetsRelative=relative;return geometry;
    };
    const actual=make(api),expected=make(reference);let box,min,max,sphere,center;
    for(let frame=0;frame<12;frame++) {
      for(const geometry of [actual,expected]) {
        geometry.attributes.position.array[frame%points.length]+=0.375;
        geometry.morphAttributes.position[0].array[(frame+3)%points.length]-=0.125;
        geometry.computeBoundingBox();geometry.computeBoundingSphere();
      }
      if(!box){box=actual.boundingBox;min=box.min;max=box.max;sphere=actual.boundingSphere;center=sphere.center;}
      assert.equal(actual.boundingBox,box);assert.equal(box.min,min);assert.equal(box.max,max);
      assert.equal(actual.boundingSphere,sphere);assert.equal(sphere.center,center);
      same(boxValues(box),boxValues(expected.boundingBox));same(center.toArray(),expected.boundingSphere.center.toArray());
      assert.ok(Object.is(sphere.radius,expected.boundingSphere.radius));
      assert.deepEqual(actual.toJSON().data.boundingSphere,expected.toJSON().data.boundingSphere);
    }
    assert.equal(api.diagnostics(box).wasmCalls,12);
    assert.equal(api.diagnostics(actual).wasmCalls,36);
  }
});

test('the source makeEmpty prefix runs exactly once and preserves custom numeric starting bounds',()=>{
  for(const {api}of fixtures) {
    const actual=new api.Box3(),expected=new reference.Box3(),logs=[[],[]];
    for(const [i,box]of [actual,expected].entries())box.makeEmpty=function(){logs[i].push('empty');this.min.set(-99,-88,-77);this.max.set(66,55,44);return this;};
    actual.setFromBufferAttribute(attribute(api));expected.setFromBufferAttribute(attribute(reference));
    same(boxValues(actual),boxValues(expected));assert.deepEqual(logs[0],logs[1]);assert.equal(logs[0].length,1);
    assert.equal(api.diagnostics(actual).wasmCalls,1);
  }
});

test('escaped private scratch state is materialized and aliased/public vectors keep source recurrence',()=>{
  for(const {api}of fixtures) {
    const actual=new api.Box3(),expected=new reference.Box3(),scratch=[];
    for(const [i,lib,box]of [[0,api,actual],[1,reference,expected]]) {
      const original=lib.Vector3.prototype.fromBufferAttribute;
      try {lib.Vector3.prototype.fromBufferAttribute=function(...args){scratch[i]=this;return original.apply(this,args);};
        box.setFromBufferAttribute(attribute(lib));
      }finally{lib.Vector3.prototype.fromBufferAttribute=original;}
    }
    actual.setFromBufferAttribute(attribute(api,points.slice().reverse()));expected.setFromBufferAttribute(attribute(reference,points.slice().reverse()));
    same(scratch[0].toArray(),scratch[1].toArray());assert.equal(api.diagnostics(actual).wasmCalls,1);
    actual.min=scratch[0];expected.min=scratch[1];
    actual.setFromBufferAttribute(attribute(api));expected.setFromBufferAttribute(attribute(reference));
    same(boxValues(actual),boxValues(expected));same(scratch[0].toArray(),scratch[1].toArray());
    assert.equal(api.diagnostics(actual).wasmCalls,1);
  }
});

test('subclass attributes and proxies preserve original getters and no extra effects',()=>{
  for(const {api}of fixtures)for(const mode of ['subclass','attribute-proxy','box-proxy','getter']) {
    const logs=[[],[]];
    function make(lib,i) {
      let value=attribute(lib),box=new lib.Box3();
      if(mode==='subclass'){class Custom extends lib.BufferAttribute{getX(index){logs[i].push(index);return super.getX(index)+1;}}value=new Custom(new Float32Array(points),3);}
      if(mode==='attribute-proxy')value=new Proxy(value,{get(target,key,receiver){logs[i].push(String(key));return Reflect.get(target,key,receiver);},getOwnPropertyDescriptor(){throw new Error('speculative descriptor');}});
      if(mode==='box-proxy')box=new Proxy(box,{get(target,key,receiver){logs[i].push(String(key));return Reflect.get(target,key,receiver);},getOwnPropertyDescriptor(){throw new Error('speculative descriptor');}});
      if(mode==='getter'){const array=value.array;Object.defineProperty(value,'array',{get(){logs[i].push('array');return array;}});}
      return {box,value};
    }
    const actual=make(api,0),expected=make(reference,1);
    actual.box.setFromBufferAttribute(actual.value);expected.box.setFromBufferAttribute(expected.value);
    assert.deepEqual(logs[0],logs[1],mode);same(boxValues(actual.box),boxValues(expected.box));
    assert.equal(api.diagnostics(actual.box).wasmCalls,0,mode);
  }
});

test('interleaved accessors, changed count prototypes and unwitnessed storage preserve source effects',()=>{
  for(const {api}of fixtures)for(const mode of ['count','prototype-count','data','offset','array','stride','buffer-count','buffer-proxy','method','unwitnessed']) {
    const logs=[[],[]],restores=[];
    function make(lib,i) {
      const value=interleaved(lib),box=new lib.Box3(),storage=value.data;
      const hook=(owner,key)=>{const current=owner[key];Object.defineProperty(owner,key,{configurable:true,get(){logs[i].push(key);return current;}});};
      if(['data','offset','count'].includes(mode))hook(value,mode);
      if(['array','stride','buffer-count'].includes(mode))hook(storage,mode==='buffer-count'?'count':mode);
      if(mode==='prototype-count') {
        const proto=lib.InterleavedBufferAttribute.prototype,original=Object.getOwnPropertyDescriptor(proto,'count');
        Object.defineProperty(proto,'count',{configurable:true,get(){logs[i].push('count');return original.get.call(this);}});
        restores.push(()=>Object.defineProperty(proto,'count',original));
      }
      if(mode==='buffer-proxy')value.data=new Proxy(storage,{get(target,key,receiver){logs[i].push(String(key));return Reflect.get(target,key,receiver);},
        getOwnPropertyDescriptor(){throw new Error('speculative storage descriptor');}});
      if(mode==='method'){const original=value.getX;value.getX=function(index){logs[i].push(index);return original.call(this,index);};}
      if(mode==='unwitnessed')value.data={array:storage.array,stride:storage.stride,count:storage.count};
      return {box,value};
    }
    try {
      const actual=make(api,0),expected=make(reference,1);
      actual.box.setFromBufferAttribute(actual.value);expected.box.setFromBufferAttribute(expected.value);
      same(boxValues(actual.box),boxValues(expected.box));assert.deepEqual(logs[0],logs[1],mode);
      assert.equal(api.diagnostics(actual.box).wasmCalls,0,mode);
    }finally{for(const restore of restores)restore();}
  }
});

test('changed methods, Math and throwing attribute access retain source partial writes and call order',()=>{
  for(const {api}of fixtures)for(const mode of ['expand','min','math','throw']) {
    const actual=new api.Box3(),expected=new reference.Box3(),a=attribute(api),b=attribute(reference),logs=[[],[]];
    const originalMin=Math.min;
    try {
      for(const [i,box,values]of [[0,actual,a],[1,expected,b]]) {
        if(mode==='expand'){const original=box.expandByPoint;box.expandByPoint=function(v){logs[i].push(v.x);return original.call(this,v);};}
        if(mode==='min'){const original=box.min.min;box.min.min=function(v){logs[i].push(v.x);return original.call(this,v);};}
        if(mode==='throw'){const original=values.getX;values.getX=function(index){logs[i].push(index);if(index===2)throw new Error('source stop');return original.call(this,index);};}
      }
      let log;
      if(mode==='math')Math.min=function(...args){log.push(args);return originalMin(...args);};
      log=logs[0];if(mode==='throw')assert.throws(()=>actual.setFromBufferAttribute(a),/source stop/);else actual.setFromBufferAttribute(a);
      log=logs[1];if(mode==='throw')assert.throws(()=>expected.setFromBufferAttribute(b),/source stop/);else expected.setFromBufferAttribute(b);
      assert.deepEqual(logs[0],logs[1]);same(boxValues(actual),boxValues(expected));assert.equal(api.diagnostics(actual).wasmCalls,0);
    }finally{Math.min=originalMin;}
  }
});

test('geometry bounds feed retained Mesh raycasts and frustum decisions after live vertex updates',()=>{
  for(const {api}of fixtures) {
    function make(lib){const geometry=new lib.BufferGeometry();geometry.setAttribute('position',attribute(lib,[-1,-1,0,1,-1,0,0,1,0]));
      const mesh=new lib.Mesh(geometry,new lib.MeshBasicMaterial());mesh.position.z=-5;mesh.updateMatrixWorld();
      const camera=new lib.PerspectiveCamera(60,1,0.1,20);camera.updateMatrixWorld();
      const frustum=new lib.Frustum().setFromProjectionMatrix(new lib.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse));
      return {mesh,ray:new lib.Raycaster(new lib.Vector3(),new lib.Vector3(0,0,-1)),frustum};}
    const actual=make(api),expected=make(reference);
    for(const shift of [0,10,-10,0.5]) {
      for(const item of [actual,expected]){item.mesh.geometry.attributes.position.array[0]=shift-1;item.mesh.geometry.computeBoundingBox();item.mesh.geometry.computeBoundingSphere();}
      assert.equal(actual.frustum.intersectsObject(actual.mesh),expected.frustum.intersectsObject(expected.mesh));
      assert.deepEqual(actual.ray.intersectObject(actual.mesh).map(hit=>[hit.distance,hit.point.toArray(),hit.faceIndex]),
        expected.ray.intersectObject(expected.mesh).map(hit=>[hit.distance,hit.point.toArray(),hit.faceIndex]));
    }
    assert.equal(api.diagnostics(actual.mesh.geometry.boundingBox).wasmCalls,4);
    assert.equal(api.diagnostics(actual.mesh.geometry).wasmCalls,4);
  }
});

test('radius and morph scans preserve source f64 reductions across mixed storage and independent strides',()=>{
  for(const {api}of fixtures)for(const Position of [Float32Array,Float64Array])for(const Morph of [Float32Array,Float64Array])
    for(const relative of [false,true])for(const stride of [3,5]) {
      const make=lib=>{
        const g=new lib.BufferGeometry(),values=[];
        for(let i=0;i<points.length;i+=3)values.push(...points.slice(i,i+3),...Array(stride-3).fill(111));
        g.setAttribute('position',attribute(lib,values,Position,stride));
        g.morphAttributes.position=[attribute(lib,points.map((v,i)=>v/3+(i%3-1)/7),Morph)];
        g.morphTargetsRelative=relative;return g;
      };
      const actual=make(api),expected=make(reference);
      for(let frame=0;frame<3;frame++) {
        for(const g of [actual,expected]){g.attributes.position.array[0]+=frame/17;g.computeBoundingSphere();}
        same(actual.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
        assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius));
      }
      assert.deepEqual(api.diagnostics(actual),{wasmCalls:6,fallbackCalls:0,lastFailure:null});
    }
});

test('radius reduction leaves final sqrt and public radius setters at their original source boundaries',()=>{
  for(const {api}of fixtures) {
    const make=lib=>{const g=new lib.BufferGeometry();g.setAttribute('position',attribute(lib));g.computeBoundingSphere();return g;};
    const actual=make(api),expected=make(reference),logs=[[],[]],sqrt=Math.sqrt;
    try {
      let log;
      Math.sqrt=function(value){log.push(['sqrt',value]);return sqrt(value);};
      for(const [i,g]of [actual,expected].entries()) {
        let value=g.boundingSphere.radius;
        Object.defineProperty(g.boundingSphere,'radius',{configurable:true,get(){return value;},set(next){logs[i].push(['radius',next,...g.boundingSphere.center.toArray()]);value=next;}});
        log=logs[i];g.attributes.position.array[0]-=2;g.computeBoundingSphere();
      }
      assert.deepEqual(logs[0],logs[1]);assert.equal(logs[0].length,2);assert.equal(api.diagnostics(actual).wasmCalls,2);
      for(const g of [actual,expected])Object.defineProperty(g.boundingSphere,'radius',{configurable:true,set(){throw new Error('radius publication');}});
      log=[];assert.throws(()=>actual.computeBoundingSphere(),/radius publication/);assert.throws(()=>expected.computeBoundingSphere(),/radius publication/);
      assert.equal(api.diagnostics(actual).wasmCalls,3,'a source publication error never replays the native scan');
    }finally{Math.sqrt=sqrt;}
  }
});

test('morph-list and relative-mode getters observe each original boundary between native scans',()=>{
  for(const {api}of fixtures) {
    const logs=[[],[]];
    function make(lib,i) {
      const g=new lib.BufferGeometry();g.setAttribute('position',attribute(lib));
      const morphs=[attribute(lib,points.map(v=>v/3)),attribute(lib,points.map(v=>v/-4))];let reads=0;
      g.morphAttributes.position=morphs;
      Object.defineProperty(g,'morphTargetsRelative',{get(){
        logs[i].push(['relative',...g.boundingSphere.center.toArray()]);
        g.attributes.position.array[0]+=0.125;return true;
      }});
      const first=morphs[0];Object.defineProperty(morphs,'0',{get(){
        logs[i].push(['morph',++reads,...g.boundingSphere.center.toArray()]);
        first.array[1]+=0.25;return first;
      }});
      return g;
    }
    const actual=make(api,0),expected=make(reference,1);
    actual.computeBoundingSphere();expected.computeBoundingSphere();
    assert.deepEqual(logs[0],logs[1]);same(actual.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
    assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius));
    assert.equal(api.diagnostics(actual).wasmCalls,3);
  }
});

test('radius scratch and relative offsets remain observable, including centers aliased to escaped vectors',()=>{
  for(const {api}of fixtures)for(const alias of ['none','scratch','offset']) {
    const escaped=[{},{}],make=lib=>{const g=new lib.BufferGeometry();g.setAttribute('position',attribute(lib));
      g.morphAttributes.position=[attribute(lib,points.map(v=>v/3))];g.morphTargetsRelative=true;return g;};
    const actual=make(api),expected=make(reference);
    for(const [i,lib,g]of [[0,api,actual],[1,reference,expected]]) {
      const distance=lib.Vector3.prototype.distanceToSquared,add=lib.Vector3.prototype.add;
      try {
        lib.Vector3.prototype.distanceToSquared=function(v){escaped[i].scratch=v;return distance.call(this,v);};
        lib.Vector3.prototype.add=function(v){escaped[i].offset=v;return add.call(this,v);};
        g.computeBoundingSphere();
      }finally{lib.Vector3.prototype.distanceToSquared=distance;lib.Vector3.prototype.add=add;}
      if(alias!=='none')g.boundingSphere.center=escaped[i][alias];
    }
    for(const g of [actual,expected]){g.attributes.position.array[0]-=0.75;g.computeBoundingSphere();}
    same(actual.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
    same(escaped[0].scratch.toArray(),escaped[1].scratch.toArray());same(escaped[0].offset.toArray(),escaped[1].offset.toArray());
    assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius));
    assert.equal(api.diagnostics(actual).wasmCalls,alias==='none'?2:alias==='offset'?1:0);
  }
});

test('radius method hooks and partial throws preserve source calls without speculative reads or stores',()=>{
  for(const {api}of fixtures)for(const mode of ['method','getter','throw']) {
    const logs=[[],[]],make=lib=>{const g=new lib.BufferGeometry();g.setAttribute('position',attribute(lib));g.computeBoundingSphere();return g;};
    const actual=make(api),expected=make(reference),before=api.diagnostics(actual).wasmCalls;
    for(const [i,g]of [actual,expected].entries()) {
      const center=g.boundingSphere.center,original=center.distanceToSquared;let calls=0;
      const hook=function(v){logs[i].push(v.toArray());if(mode==='throw' && ++calls===2)throw new Error('distance stop');return original.call(this,v);};
      if(mode==='getter')Object.defineProperty(center,'distanceToSquared',{get(){logs[i].push('getter');return hook;}});
      else center.distanceToSquared=hook;
    }
    for(const g of [actual,expected])if(mode==='throw')assert.throws(()=>g.computeBoundingSphere(),/distance stop/);else g.computeBoundingSphere();
    assert.deepEqual(logs[0],logs[1]);assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius));
    assert.equal(api.diagnostics(actual).wasmCalls,before);
  }
});

test('empty and nonfinite radius inputs, normalized attributes and shared storage preserve source results',()=>{
  const errors=[[],[]],error=console.error;let messages;
  try {
    console.error=(...args)=>messages.push(args[0]);
    for(const {api}of fixtures)for(const mode of ['empty','infinite','nan','normalized','shared']) {
      const make=lib=>{const g=new lib.BufferGeometry();let values=attribute(lib,mode==='empty'?[]:points,Float64Array);
        if(mode==='infinite')values.array[0]=Infinity;if(mode==='nan')values.array[0]=NaN;
        if(mode==='normalized')values=new lib.BufferAttribute(new Int16Array(points.map(v=>v*1000)),3,true);
        if(mode==='shared'){const data=new Float64Array(new SharedArrayBuffer(points.length*8));data.set(points);values=new lib.BufferAttribute(data,3);}
        g.setAttribute('position',values);return g;};
      const actual=make(api),expected=make(reference);errors[0].length=errors[1].length=0;
      messages=errors[0];actual.computeBoundingSphere();messages=errors[1];expected.computeBoundingSphere();
      same(actual.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
      assert.ok(Object.is(actual.boundingSphere.radius,expected.boundingSphere.radius));assert.deepEqual(errors[0],errors[1]);
      if(mode!=='empty')assert.equal(api.diagnostics(actual).wasmCalls,mode==='normalized'?1:0);
    }
  }finally{console.error=error;}
});

test('one-page scans carry bounds across records without invoking public array hooks',async()=>{
  const {api}=await fixture(true,{maxMemoryPages:1,maxIterations:12000});
  for(const count of [5455,5456,11000,12001]) {
    const values=Float32Array.from({length:count*3},(_,i)=>i%137-40);
    values[1]=-250;values[values.length-1]=600;
    const a=attribute(api,values),box=new api.Box3();
    for(const key of ['buffer','byteOffset','constructor','subarray'])Object.defineProperty(a.array,key,{
      get(){throw new Error('window used public '+key);},
    });
    box.setFromBufferAttribute(a);
    same(boxValues(box),boxValues(new reference.Box3().setFromBufferAttribute(attribute(reference,values))));
    const calls=count>12000?0:Math.ceil(count/5455);
    assert.equal(api.diagnostics(box).wasmCalls,calls);
    assert.equal(api.diagnostics(box).fallbackCalls,calls?0:1);
    if(count===11000) {
      a.array[values.length-1]=values[values.length-1]=NaN;
      box.setFromBufferAttribute(a);
      same(boxValues(box),boxValues(new reference.Box3().setFromBufferAttribute(attribute(reference,values))));
      assert.equal(api.diagnostics(box).lastFailure,'GEOMETRY_BOUNDS_NAN');
    }
  }
});

test('one-page relative and absolute morph radii retain independent strides, normalization and final extremes',async()=>{
  const {api}=await fixture(false,{maxMemoryPages:1});
  const values=Float64Array.from({length:7000*3},(_,i)=>i%17-8);
  for(const relative of [true,false]) {
    const make=lib=>{
      const g=new lib.BufferGeometry(),p=interleaved(lib,values,Int16Array,5,1);
      p.normalized=true;
      g.setAttribute('position',p);
      const m=interleaved(lib,values,Float64Array,7,3);
      m.setXYZ(0,-50,1,0);m.setXYZ(6999,20,90,-110);
      g.morphAttributes.position=[m];g.morphTargetsRelative=relative;
      g.computeBoundingBox();g.computeBoundingSphere();return g;
    };
    const g=make(api),expected=make(reference);
    same(boxValues(g.boundingBox),boxValues(expected.boundingBox));
    same(g.boundingSphere.center.toArray(),expected.boundingSphere.center.toArray());
    assert.equal(g.boundingSphere.radius,expected.boundingSphere.radius);
    assert.equal(api.diagnostics(g.boundingBox).wasmCalls,2);
    assert.equal(api.diagnostics(g).wasmCalls,2+(relative?8:6));
    assert.equal(api.diagnostics(g).fallbackCalls,0);
  }
});

test('work-budget exhaustion and a fresh no-Wasm module resume the original complete scan',async()=>{
  const budget=await fixture(false,{maxIterations:1}),actual=new budget.api.Box3(),expected=new reference.Box3();
  actual.setFromBufferAttribute(attribute(budget.api));expected.setFromBufferAttribute(attribute(reference));same(boxValues(actual),boxValues(expected));
  assert.equal(budget.api.diagnostics(actual).wasmCalls,0);assert.equal(budget.api.diagnostics(actual).fallbackCalls,1);
  const g=new budget.api.BufferGeometry(),eg=new reference.BufferGeometry();g.setAttribute('position',attribute(budget.api));eg.setAttribute('position',attribute(reference));
  g.computeBoundingSphere();eg.computeBoundingSphere();assert.equal(g.boundingSphere.radius,eg.boundingSphere.radius);
  assert.deepEqual(budget.api.diagnostics(g),{wasmCalls:0,fallbackCalls:1,lastFailure:'KERNEL_EXECUTION_FAILED'});
  const quantized=[budget.api,reference].map(lib=>{
    const value=new lib.BufferGeometry();value.setAttribute('position',new lib.Int16BufferAttribute([-32768,0,32767,12,24,36,-7,9,-11],3,true));
    value.computeBoundingBox();value.computeBoundingSphere();return value;
  });
  same(boxValues(quantized[0].boundingBox),boxValues(quantized[1].boundingBox));
  assert.equal(quantized[0].boundingSphere.radius,quantized[1].boundingSphere.radius);
  assert.deepEqual(budget.api.diagnostics(quantized[0]),{wasmCalls:0,fallbackCalls:1,lastFailure:'KERNEL_EXECUTION_FAILED'});
  assert.deepEqual(budget.api.diagnostics(quantized[0].boundingBox),{wasmCalls:0,fallbackCalls:1,lastFailure:'KERNEL_EXECUTION_FAILED'});
  const wasm=globalThis.WebAssembly;let api;
  try {globalThis.WebAssembly=undefined;api=await import('data:text/javascript;base64,'+Buffer.from(fixtures[0].code+'\n// no Wasm realm bootstrap').toString('base64'));}
  finally{globalThis.WebAssembly=wasm;}
  const box=new api.Box3();box.setFromBufferAttribute(attribute(api));same(boxValues(box),boxValues(expected));assert.equal(api.diagnostics(box).wasmCalls,0);
  const noWasm=new api.BufferGeometry();noWasm.setAttribute('position',attribute(api));noWasm.computeBoundingSphere();
  assert.equal(noWasm.boundingSphere.radius,eg.boundingSphere.radius);assert.equal(api.diagnostics(noWasm).wasmCalls,0);
});

test('ordinary application build ships native bounds through the existing opt-in compilation path',async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-geometry-bounds-')),entry=path.join(root,'entry.mjs');
  fs.writeFileSync(entry,"import {BufferGeometry,Float32BufferAttribute} from 'three';export function frame(values){const g=new BufferGeometry();g.setAttribute('position',new Float32BufferAttribute(values,3));g.computeBoundingBox();g.computeBoundingSphere();return g;}"+
    'export {geometryBoundsDiagnostics as diagnostics} from '+JSON.stringify('\0f3d-geometry-bounds-adapter')+';');
  const result=await buildApplication(entry,path.join(root,'dist'),{specializeNumeric:true,packageRootUrl:pathToFileURL(upstream+path.sep).href});
  assert.equal(result.numericSpecialization.libraryKernels.geometryBounds.compiledModules,1);
  const api=await import(pathToFileURL(path.join(result.outDir,result.entryFiles[0]))),geometry=api.frame(points);
  same(boxValues(geometry.boundingBox),boxValues(new reference.Box3().setFromBufferAttribute(attribute(reference))));
  assert.equal(api.diagnostics(geometry.boundingBox).wasmCalls,1);
  assert.equal(api.diagnostics(geometry).wasmCalls,1);
});
