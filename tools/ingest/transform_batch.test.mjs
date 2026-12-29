import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {before,test} from 'node:test';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {specializeTransformBatch} from './transform_batch_specialization.mjs';
import {specializeMatrixMultiply} from './matrix_multiply_specialization.mjs';
import {specializeMarchingCubesBase} from './marching_cubes_specialization.mjs';
import * as reference from '../../upstream/three.js/build/three.core.js';
import {BundleGroup as ReferenceBundleGroup} from '../../upstream/three.js/build/three.webgpu.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
async function fixture({testIdentity,...options}={},withBundleGroup=false) {
  const entry='\0transform-batch-fixture',plugin=marchingCubesRollupPlugin(options);
  const reports=[];
  // Include the real non-derived allocation witness with these two transforms.
  // Unrelated asset, geometry and animation compilers stay outside this fixture;
  // transform_batch_application.test.mjs still runs the complete production build.
  plugin.transform=(code,id)=>{
    if(!code.includes('class Matrix4') && !code.includes('class BundleGroup'))return null;
    const matrix=specializeMatrixMultiply(code,{...options,runtimeModule:'\0f3d-matrix-multiply-adapter'});
    const batch=specializeTransformBatch(code,{...options,runtimeModule:'\0f3d-transform-batch-adapter'});
    const base=specializeMarchingCubesBase(code,{runtimeModule:'\0f3d-marching-cubes-adapter'});
    if(!matrix.changed && !batch.changed)return null;
    if(batch.report)reports.push({id,...batch.report});
    let transformed=code;
    for(const edit of [...matrix.edits,...batch.edits,...(base.edits??[])].sort((a,b)=>b.start-a.start))
      transformed=transformed.slice(0,edit.start)+edit.text+transformed.slice(edit.end);
    return {code:matrix.header+batch.header+(base.header??'')+transformed+matrix.tail+batch.tail,map:null};
  };
  const source='export {Object3D,Group,Scene,Bone,Mesh,InstancedMesh,Matrix4,Euler,Vector3,Quaternion,BufferGeometry,MeshBasicMaterial,Camera,SkinnedMesh,Light,AmbientLight,DirectionalLight,HemisphereLight,LightProbe,PointLight,RectAreaLight,SpotLight,Line,LineLoop,LineSegments,Points,Sprite,LOD} from '+
    JSON.stringify(path.join(upstream,'build/three.core.js'))+';'+
    (withBundleGroup?'export {BundleGroup} from '+JSON.stringify(path.join(upstream,'build/three.webgpu.js'))+';':'')+
    'export {transformBatchDiagnostics as diagnostics,installRustTransformBatch} from '+JSON.stringify('\0f3d-transform-batch-adapter')+';'+
    'export {matrixMultiplyDiagnostics as matrixDiagnostics} from '+JSON.stringify('\0f3d-matrix-multiply-adapter')+';';
  const bundle=await rollup({input:entry,plugins:[{name:'transform-fixture',
    resolveId(id){return id===entry?id:null;},load(id){return id===entry?source:null;}},plugin]});
  try{
    const result=await bundle.generate({format:'es'});
    return {api:await import('data:text/javascript;base64,'+Buffer.from(result.output[0].code).toString('base64')+
      (testIdentity?'#'+testIdentity:'')),
      report:{compiledModules:reports.length,modules:reports,accelerationClaim:false}};
  }finally{await bundle.close();}
}
let native,limited;
before(async()=>{native=await fixture();limited=await fixture({maxIterations:1});});
function fill(matrix,seed=0){for(let i=0;i<16;i++)matrix.elements[i]=((i*5+seed)%23-11)/7;return matrix;}
function group(api,count=3,Bundle=api.Group){
  const parent=new Bundle(),geometry=new api.BufferGeometry(),material=new api.MeshBasicMaterial();
  for(let i=0;i<count;i++){
    const child=new api.Mesh(geometry,material);
    child.position.set(i/7,2-i/9,-1);child.rotation.set(i/11,0.7,-0.2);child.scale.set(-2,0.3+i/100,1.2);
    parent.add(child);
  }
  return parent;
}
function same(actual,expected){
  assert.deepEqual(actual.matrix.elements,expected.matrix.elements);
  assert.deepEqual(actual.matrixWorld.elements,expected.matrixWorld.elements);
  assert.equal(actual.matrixWorldNeedsUpdate,expected.matrixWorldNeedsUpdate);
  assert.equal(actual.children.length,expected.children.length);
  for(let i=0;i<actual.children.length;i++)same(actual.children[i],expected.children[i]);
}
function configureManual(parent){
  parent.matrixAutoUpdate=false;parent.matrixWorldNeedsUpdate=false;fill(parent.matrix,4);fill(parent.matrixWorld,8);
}
function subtree(api){
  const root=new api.Scene(),left=new api.Group(),right=new api.Object3D();
  left.add(new api.Mesh(new api.BufferGeometry(),new api.MeshBasicMaterial()),new api.Bone());
  left.children[1].add(new api.Object3D());right.add(new api.Group());root.add(left,right);
  let index=0;
  root.traverse(node=>{
    const i=index++;node.position.set(i/3,1-i/7,-2);node.rotation.set(i/11,0.7,-i/13);
    node.scale.set(i===3?0:-2,0.4+i/9,1.3);
  });
  return root;
}

// Host ABI fixture only: reconstruct the packed inputs as unmodified source
// objects so adapter tests do not duplicate the matrix arithmetic under test.
// The optional generated-runtime test below executes the actual Rust export.
function referenceTransaction(state,parent,force){
  const output=new Float64Array(state),owner=new reference.Object3D(),nodes=[];
  owner.matrixAutoUpdate=false;owner.matrixWorldAutoUpdate=false;owner.matrixWorld.fromArray(parent);
  for(let offset=0;offset<state.length;offset+=51){
    const node=new reference.Object3D(),p=state[offset+45];
    node.matrixAutoUpdate=state[offset]===1;node.matrixWorldAutoUpdate=state[offset+1]===1;
    node.matrixWorldNeedsUpdate=state[offset+2]===1;
    node.position.fromArray(state,offset+3);node.quaternion.fromArray(state,offset+6);node.scale.fromArray(state,offset+10);
    node.matrix.fromArray(state,offset+13);node.matrixWorld.fromArray(state,offset+29);
    if(state[offset+47])node.pivot=new reference.Vector3().fromArray(state,offset+48);
    (p<0?owner:nodes[p]).add(node);nodes.push(node);
    output[offset+46]=node.matrixAutoUpdate||node.matrixWorldNeedsUpdate||(p<0?force:output[p*51+46])?1:0;
  }
  owner.updateMatrixWorld(force);
  for(const [i,node]of nodes.entries()){
    const offset=i*51;
    output[offset+2]=node.matrixWorldNeedsUpdate?1:0;
    output.set(node.matrix.elements,offset+13);output.set(node.matrixWorld.elements,offset+29);
  }
  return output;
}

test('shared Rust registration adopts warm source batches and preserves cache repair and object identity',async()=>{
  const {api}=await fixture({testIdentity:'rust-adoption'}),actual=subtree(api),expected=subtree(reference),calls=[];
  const advance=()=>{actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);};
  advance();advance();assert.equal(api.diagnostics(actual).wasmCalls,1);
  assert.equal(api.installRustTransformBatch({}),false);
  const runtime={f3d_update_transform_batch(state,parent,force){
    assert.ok(state instanceof Float64Array);assert.ok(parent instanceof Float64Array);
    assert.equal(typeof force,'boolean');calls.push(state.length/51);
    for(let i=46;i<state.length;i+=51)assert.ok(state[i]===0 || state[i]===1,'Rust requires a force flag in every row');
    return referenceTransaction(state,parent,force);
  }};
  assert.equal(api.installRustTransformBatch(runtime),true);
  assert.equal(api.installRustTransformBatch(runtime),true);
  assert.throws(()=>api.installRustTransformBatch({f3d_update_transform_batch(){}}),/one application runtime/);
  const matrices=[];actual.traverse(node=>matrices.push([node,node.matrix,node.matrix.elements,node.matrixWorld,node.matrixWorld.elements]));
  advance();advance();assert.deepEqual(calls,[6]);
  for(const root of [actual,expected])root.children[0].matrixWorld.elements[7]=93;
  advance();assert.deepEqual(calls,[6]);assert.equal(api.diagnostics(actual).repairedMatrixCells,1);
  for(const root of [actual,expected])root.children[1].position.x+=2;
  advance();assert.deepEqual(calls,[6,2]);
  const stats=api.diagnostics(actual);
  assert.equal(stats.rustWasmCalls,2);assert.equal(stats.rustObjects,8);
  assert.equal(stats.implementationOwner,'rust-wasm-f3d-scene');
  for(const [node,matrix,local,world,elements]of matrices){
    assert.equal(node.matrix,matrix);assert.equal(matrix.elements,local);
    assert.equal(node.matrixWorld,world);assert.equal(world.elements,elements);
  }
});

test('shared Rust sparse rows use the cached parent and preserve independent branches in one transaction',async()=>{
  const {api}=await fixture({testIdentity:'rust-sparse'}),actual=subtree(api),expected=subtree(reference),calls=[];
  let trap=false;
  api.installRustTransformBatch({f3d_update_transform_batch(state,parent,force){
    const rows=[];
    for(let i=0;i<state.length;i+=51)rows.push([state[i],state[i+45]]);
    calls.push(rows);
    if(trap)throw new Error('failed compact call');
    return referenceTransaction(state,parent,force);
  }});
  function advance(edit){
    for(const [root,T] of [[actual,api],[expected,reference]]){
      edit?.(root.children[0],root.children[1],T);
      root.updateWorldMatrix(false,true,true);
    }
    same(actual,expected);
  }
  advance();
  advance((left,right,T)=>{
    left.matrixWorld.elements[12]=1e9; left.children[0].pivot=new T.Vector3(1,-2,3);
    right.children[0].matrix.elements[5]=NaN;
  });
  assert.deepEqual(calls[1],[[1,-1]]);
  assert.equal(api.diagnostics(actual).repairedMatrixCells,2);
  advance((left,right)=>{left.children[0].pivot.x=-0;right.children[0].scale.x=-0;});
  assert.deepEqual(calls[2],[[1,-1],[0,-1],[1,1]]);
  advance((left,right)=>{left.children[1].position.y+=1;right.children[0].scale.x=0;});
  assert.deepEqual(calls[3],[[1,-1],[1,0],[0,-1],[1,2]]);
  advance();assert.equal(calls.length,4);
  assert.equal(api.diagnostics(actual).rustParentRows,2);
  advance((left,right)=>{left.children[0].position.z-=3;right.rotation.x+=1;});
  assert.deepEqual(calls[4],[[1,-1],[0,-1],[1,1],[1,2]]);
  trap=true;advance(left=>{left.children[0].pivot=null;});
  assert.equal(api.diagnostics(actual).lastFailure,'TRANSFORM_BATCH_EXECUTION');
  trap=false;advance();assert.equal(calls.at(-1).length,6,'discard the failed transaction cache');
  advance((left,right)=>{right.add(left.children[0]);});advance();
  assert.equal(api.diagnostics(actual).fallbackCalls,1);
});

test('Rust ABI batches retain manual world boundaries, pivots and both public entry points',async()=>{
  const {api}=await fixture({testIdentity:'rust-manual'});
  api.installRustTransformBatch({f3d_update_transform_batch:referenceTransaction});
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(let seed=0;seed<8;seed++)for(const force of [false,true]){
    const actual=subtree(api),expected=subtree(reference);
    for(const [root,types]of [[actual,api],[expected,reference]]){
      configureManual(root);let index=0;
      root.traverse(node=>{
        if(node===root)return;
        const i=index++,flags=(seed+i*5)%8;
        node.matrixAutoUpdate=!!(flags&1);node.matrixWorldAutoUpdate=!!(flags&2);node.matrixWorldNeedsUpdate=!!(flags&4);
        node.quaternion.set(i/7,-i/11,1,2);node.pivot=new types.Vector3(i/3,1e16,-0);
        fill(node.matrix,seed+i);fill(node.matrixWorld,seed+i+11);
      });
      if(method==='updateMatrixWorld')root.updateMatrixWorld(force);else root.updateWorldMatrix(false,true,force);
    }
    same(actual,expected);assert.equal(api.diagnostics(actual).rustWasmCalls,1);
  }
});

test('automatic Rust output is transactional and pivots still take the full ABI',async()=>{
  const {api}=await fixture({testIdentity:'automatic-refusal'}),root=group(api),expected=group(reference);
  let compact=0,full=0;
  const wasm={
    f3d_update_transform_batch(...args){full++;return referenceTransaction(...args);},
    f3d_update_automatic_transforms(state){compact++;state.fill(42);return new Float64Array(95);}
  };
  api.installRustTransformBatch(wasm);
  assert.throws(()=>api.installRustTransformBatch({...wasm,f3d_update_automatic_transforms:null}),/one application runtime/);
  root.updateMatrixWorld();expected.updateMatrixWorld();same(root,expected);
  assert.deepEqual([compact,full,api.diagnostics(root).fallbackCalls],[1,0,1]);
  root.children[2].pivot=new api.Vector3(3,2,1);expected.children[2].pivot=new reference.Vector3(3,2,1);
  root.updateMatrixWorld();expected.updateMatrixWorld();same(root,expected);
  assert.deepEqual([compact,full,api.diagnostics(root).rustObjects],[1,1,3]);
  assert.equal(api.diagnostics(root).rustAutomaticObjects,undefined);
});

test('Rust transactions publish before callbacks and repack following spans after mutations',async()=>{
  const {api}=await fixture({testIdentity:'rust-spans'}),counts=[],traces=[[],[]];
  api.installRustTransformBatch({f3d_update_transform_batch(state,parent,force){
    counts.push(state.length/51);return referenceTransaction(state,parent,force);
  }});
  const actual=group(api,7),expected=group(reference,7);
  for(const [index,root]of [actual,expected].entries()){
    const child=root.children[2],update=child.updateMatrixWorld;
    child.updateMatrixWorld=function(...args){
      traces[index].push([...root.children[0].matrixWorld.elements]);
      root.children[5].position.x+=13;
      return update.apply(this,args);
    };
    root.updateMatrixWorld();
  }
  same(actual,expected);assert.deepEqual(traces[0],traces[1]);
  assert.deepEqual(counts,[2,4]);assert.equal(api.diagnostics(actual).rustObjects,6);
});

test('Rust transaction failures discard output and retain original synchronous updates',async()=>{
  for(const failure of ['trap','shape','type']){
    const {api}=await fixture({testIdentity:'rust-failure-'+failure}),actual=subtree(api),expected=subtree(reference);
    api.installRustTransformBatch({f3d_update_transform_batch(state){
      state[29]=123456;
      if(failure==='trap')throw new Error('fixture trap');
      if(failure==='shape')return new Float64Array(state.length-1);
      return Array.from(state);
    }});
    actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,0);
    assert.equal(api.diagnostics(actual).lastFailure,'TRANSFORM_BATCH_EXECUTION');
  }
  const {api}=await fixture({testIdentity:'rust-budget',maxIterations:1}),actual=subtree(api),expected=subtree(reference);
  let calls=0;api.installRustTransformBatch({f3d_update_transform_batch(){calls++;throw new Error('must not enter');}});
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);assert.equal(calls,0);
});

test('late typed-array copy hooks retain source updates before entering the shared Rust ABI',async()=>{
  const {api}=await fixture({testIdentity:'rust-platform-hooks'});
  let entries=0;
  api.installRustTransformBatch({f3d_update_transform_batch(state,parent,force){
    entries++;return referenceTransaction(state,parent,force);
  }});
  const warm=group(api);warm.updateMatrixWorld();
  assert.equal(api.diagnostics(warm).rustWasmCalls,1);assert.equal(entries,1);
  const typedPrototype=Object.getPrototypeOf(Float64Array.prototype);
  const hooks=[
    [globalThis,'Float64Array'],[globalThis,'Uint8Array'],
    [Float64Array,Symbol.hasInstance],[Uint8Array,Symbol.hasInstance],
    [Float64Array,Symbol.species],[Uint8Array,Symbol.species],
    [Object.getPrototypeOf(Float64Array),Symbol.species],
    ...['set','subarray','slice','buffer','byteLength','byteOffset','length'].map(key=>[typedPrototype,key]),
    ...['byteLength','detached','resizable'].map(key=>[ArrayBuffer.prototype,key]),
  ];
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const [target,key]of hooks){
    const actual=group(api),expected=group(reference),saved=Object.getOwnPropertyDescriptor(target,key);
    for(const root of [actual,expected]){
      root.children[1].matrixAutoUpdate=false;root.children[1].matrixWorldNeedsUpdate=true;
      fill(root.children[1].matrix,7);
    }
    let callbacks=0;
    try{
      Object.defineProperty(target,key,{configurable:true,get(){callbacks++;throw new Error('unexpected copy hook');}});
      if(method==='updateMatrixWorld')actual.updateMatrixWorld(true);else actual.updateWorldMatrix(false,true,true);
    }finally{if(saved)Object.defineProperty(target,key,saved);else delete target[key];}
    if(method==='updateMatrixWorld')expected.updateMatrixWorld(true);else expected.updateWorldMatrix(false,true,true);
    same(actual,expected);assert.equal(callbacks,0,String(key));assert.equal(entries,1,String(key));
    assert.deepEqual(api.diagnostics(actual),{
      wasmCalls:0,objects:0,fallbackCalls:1,lastFailure:'TRANSFORM_BATCH_PLATFORM'});
  }
});

test('generated shared Rust transform export matches pinned source with synchronous materialization',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE && 'Set F3D_TEST_RUNTIME_PACKAGE to the generated runtime package'},async t=>{
  const root=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
  const wasm=await import(pathToFileURL(path.join(root,'f3d_runtime.js')).href);
  const instance=await wasm.default({module_or_path:fs.readFileSync(path.join(root,'f3d_runtime_bg.wasm'))});
  assert.ok(instance.memory instanceof WebAssembly.Memory);
  const {api}=await fixture({testIdentity:'compiled-rust'},true);
  const transfers=[],compact=wasm.f3d_update_automatic_transforms,into=wasm.f3d_update_automatic_transforms_into;
  const bases=wasm.f3d_automatic_identity_bases_into;
  const replyBytes=into?200:256,storage=new Set();
  let truncate=false;
  const measure=fn=>(state,parent,...args)=>{
    const result=fn(state,parent,...args);
    if(fn===bases){
      assert.equal(parent,state.buffer);
      transfers.push([state.byteLength,0,result?.byteLength??0]);
      if(!result)return result;
    }else transfers.push([state.byteLength,parent.byteLength,result.byteLength]);
    if(fn===into || fn===bases){
      assert.equal(result.buffer,state.buffer);
      storage.add(result.buffer);
    }
    if(truncate){truncate=false;return result.subarray(1);}
    return result;
  };
  assert.equal(api.installRustTransformBatch({f3d_update_transform_batch:measure(wasm.f3d_update_transform_batch),
    f3d_automatic_identity_bases_into:bases&&measure(bases),
    f3d_update_automatic_transforms_into:into&&measure(into),
    f3d_update_automatic_transforms:compact&&measure(compact)}),true);
  const actual=group(api,4000,api.BundleGroup),expected=group(reference,4000,ReferenceBundleGroup);
  const scene=new api.Scene(),refScene=new reference.Scene();
  for(const [root,branch,types]of [[scene,actual,api],[refScene,expected,reference]]){
    branch.add(new types.InstancedMesh(new types.BufferGeometry(),new types.MeshBasicMaterial(),10));
    root.add(new types.DirectionalLight(),branch);
  }
  for(const i of [null,1999,3999]){
    if(i!==null)for(const branch of [actual,expected])branch.children[i].rotation.z+=0.125;
    scene.updateMatrixWorld();refScene.updateMatrixWorld();same(scene,refScene);
  }
  for(const branch of [actual,expected])for(let i=0;i<4000;i++)branch.children[i].rotation.y+=.01;
  scene.updateMatrixWorld();refScene.updateMatrixWorld();same(scene,refScene);
  // The fourth, optional argument in the generated binding opts into sharing.
  // Older packages ignore it and still send the entire world matrix.
  const sharedBytes=into?.length===4?72:replyBytes;
  const dense=bases?[4003*56,0,4003*72]:[4003*(compact?88:408),128,4003*(compact?sharedBytes:408)];
  const single=bases?[56,0,72]:compact?[88,128,sharedBytes]:[408,128,408];
  assert.deepEqual(transfers,[dense,single,single,dense]);
  if(into){
    assert.equal(storage.size,1,'one private packet serves dense and sparse transactions');
    if(bases)assert.equal([...storage][0].byteLength,4003*72);
    const row=new Float64Array(11);row[10]=-1;
    row.fill(1,6,10);
    const identity=new Float64Array(new reference.Matrix4().elements);
    const buffer=new ArrayBuffer(replyBytes);
    assert.equal(into(row,identity,buffer).byteLength,replyBytes,'existing callers keep both matrices');
    assert.equal(into(row,identity,buffer,true).byteLength,sharedBytes);
    row[0]=-0;
    const full=into(row,identity,buffer,true);
    assert.equal(full.byteLength,replyBytes);
    assert.ok(Object.is(full[21],0));
    const short=new ArrayBuffer(replyBytes-8);new Uint8Array(short).fill(17);
    assert.throws(()=>into(row,new Float64Array(16),short),/transform reply too small/);
    assert.ok(new Uint8Array(short).every(byte=>byte===17));
  }
  t.diagnostic(JSON.stringify({rows:4003,automatic:!!compact,dense,single,bytes:dense[0]+dense[1]+dense[2]}));
  assert.equal(api.diagnostics(scene).rustWasmCalls,4);
  assert.equal(api.diagnostics(scene).rustObjects,8008);
  assert.equal(api.diagnostics(scene).rustAutomaticObjects,compact?8008:undefined);
  const local=actual.children[20].matrix.elements,world=actual.children[20].matrixWorld.elements;
  assert.notEqual(local,world);
  local[1]=NaN;world[15]=-0;
  assert.equal(local[15],1);
  scene.updateMatrixWorld();refScene.updateMatrixWorld();same(scene,refScene);
  assert.equal(transfers.length,4);assert.equal(api.diagnostics(scene).repairedMatrixCells,2);
  if(bases){
    assert.equal(api.diagnostics(scene).rustIdentityBasisObjects,8008);
    const sparse=new api.Scene(),oracle=new reference.Scene();
    for(const [root,types]of [[sparse,api],[oracle,reference]]){
      root.add(group(types,5),group(types,5));
      root.updateMatrixWorld();
    }
    function edited(change,...expected){
      const start=transfers.length;
      for(const root of [sparse,oracle]){
        change(...root.children);root.updateMatrixWorld();
      }
      same(sparse,oracle);
      assert.deepEqual(transfers.slice(start),expected);
    }
    edited((a,b)=>{
      a.matrixWorld.elements[12]=55; // overwritten from the unchanged parent cache
      a.children[2].rotation.x+=.04;b.children[4].rotation.y+=.02;
    },[2*56,0,2*72]);
    assert.equal(api.diagnostics(sparse).repairedMatrixCells,1);
    edited((a,b)=>{a.position.x=b.position.x=2;},[12*88,128,12*replyBytes]);
    const pair=(a,b)=>{a.children[0].position.x+=1;b.children[0].position.x-=1;};
    edited(pair,[2*88,128,2*replyBytes]);
    edited((a,b)=>{b.position.y=1;},[6*88,128,6*replyBytes]);
    edited(pair,[3*408,128,3*408]);
    assert.equal(api.diagnostics(sparse).rustParentRows,1);
    // The second parent's packet index is now zero, not its preorder slot.
    edited((a,b)=>{b.position.set(0,0,0);},[6*56,0,6*72]);
    // The translated and identity parents now have different cached layouts.
    // Neither public matrix edit may become a child's inherited transform.
    edited((a,b)=>{
      a.matrix.elements[12]=41;b.matrixWorld.elements[12]=42;
      pair(a,b);
    },[3*408,128,3*408]);
    assert.equal(api.diagnostics(sparse).repairedMatrixCells,3);
    edited((a,b)=>{b.children[4].position.z=-0;},[88,128,replyBytes]);
    edited((a,b)=>{b.children[3].scale.x=-0;},[56,0,0],[88,128,replyBytes]);
    // The pivot changes its whole branch. Once cached, neither edits to a
    // sibling nor edits below that parent need to send the pivot again.
    const pivotBranch=[6*408,128,6*408];
    edited(a=>{a.rotation.z=.25;a.pivot=a.position.clone().set(3,-2,1);},pivotBranch);
    edited((a,b)=>{a.matrixWorld.elements[12]=73;b.children[2].position.y++;},[56,0,72]);
    edited(a=>{a.matrixWorld.elements[13]=74;a.children[0].position.x++;},[88,128,replyBytes]);
    assert.equal(api.diagnostics(sparse).repairedMatrixCells,5);
    edited(a=>{a.pivot.y=-0;},pivotBranch);
    assert.equal(api.diagnostics(sparse).fallbackCalls,0);
    const short=new ArrayBuffer(64);
    new Uint8Array(short).fill(19);
    assert.equal(bases(new Float64Array([0,0,0,1,1,1,1]),short),undefined);
    assert.ok(new Uint8Array(short).every(v=>v===19));
    for(const value of [-0,NaN,Infinity,-Infinity]){
      for(const key of ['position','scale']){
        const a=group(api),b=group(reference),start=transfers.length;
        for(const root of [a,b]){
          root.children[2][key].x=value;
          root.updateMatrixWorld();
        }
        same(a,b);
        const calls=transfers.slice(start);
        assert.equal(calls.length,key==='scale'?2:1);
        if(key==='scale')assert.deepEqual(calls[0],[3*56,0,0]);
        assert.deepEqual(calls.at(-1).slice(0,2),[3*88,128]);
        assert.equal(api.diagnostics(a).rustIdentityBasisObjects,undefined);
      }
    }
    const a=group(api),b=group(reference);
    for(const root of [a,b])root.children[0].add(new root.constructor());
    for(const root of [a,b])root.updateMatrixWorld();
    same(a,b);
    assert.deepEqual(transfers.at(-1).slice(0,2),[4*88,128],'the intermediate parent is not identity');
    truncate=true;
    const x=group(api),y=group(reference);
    x.updateMatrixWorld();y.updateMatrixWorld();same(x,y);
    assert.equal(api.diagnostics(x).lastFailure,'TRANSFORM_BATCH_EXECUTION');
    assert.equal(api.diagnostics(x).rustIdentityBasisObjects,undefined);
  }
  if(compact){
    for(const method of ['updateMatrixWorld','updateWorldMatrix']){
      const start=transfers.length,n=128,seen=[[],[]];
      const scenes=[segmentedTree(api,'Object3D',n),segmentedTree(reference,'Object3D',n)];
      for(const [i,{root,before,barrier,after}] of scenes.entries()){
        for(const node of before){
          node.position.y=1;node.rotation.set(0,0,0);node.scale.set(1,1,1);
        }
        const update=barrier[method];
        barrier[method]=function(...args){
          seen[i].push(before.at(-1).matrixWorld.elements[12]);
          root.matrixWorld.elements[12]=9;
          after[0].position.x=3;
          return update.apply(this,args);
        };
        updateSubtree(root,method);
      }
      same(scenes[0].root,scenes[1].root);
      assert.deepEqual(seen,[[1+(n-1)/3],[1+(n-1)/3]]);
      assert.equal(scenes[0].after[0].matrixWorld.elements[12],12);
      assert.deepEqual(transfers.slice(start),[bases?[n*56,0,n*72]:[n*88,128,n*sharedBytes],[n*88,128,n*replyBytes]],method);
      assert.equal(api.diagnostics(scenes[0].root).rustAutomaticObjects,2*n);
      // Only one run can own the scratch space. Keep the callback before
      // the suffix and let the compact path acquire its resident rows.
      for(const {root,before} of scenes)root.remove(...before);
      for(let frame=0;frame<2;frame++)for(const {root} of scenes)updateSubtree(root,method);
      const warm=transfers.length;
      for(const {root,after} of scenes){
        after[1].matrix.elements[12]=NaN;
        updateSubtree(root,method);
      }
      same(scenes[0].root,scenes[1].root);
      assert.equal(transfers.length,warm);
      assert.equal(api.diagnostics(scenes[0].root).repairedMatrixCells,1);
    }
    const root=subtree(api),ref=subtree(reference);
    function advance(edit,...expectedTransfers){
      const start=transfers.length;
      for(const owner of [root,ref]){
        edit(owner);owner.updateWorldMatrix(false,true,true);
      }
      same(root,ref);assert.deepEqual(transfers.slice(start),expectedTransfers);
    }
    const six=[6*88,128,6*replyBytes];
    advance(configureManual,six);
    // Two siblings and a grandchild use the cached left-hand world. Its
    // public edit must be repaired before callers can see the new results.
    advance(({children:[left]})=>{
      left.matrixWorld.elements[8]=1e10;
      left.children[0].position.z+=3;left.children[1].scale.y=-0;
    },[3*88,128,3*replyBytes]);
    assert.equal(api.diagnostics(root).repairedMatrixCells,1);
    // Separate unchanged parents still require an extra read-only row.
    advance(({children:[left,right]})=>{
      left.children[0].position.x++;right.children[0].rotation.y+=.2;
    },[3*408,128,3*408]);
    assert.equal(api.diagnostics(root).rustParentRows,1);
    advance(({children:[,right]})=>{right.scale.x=0;},[2*88,128,2*replyBytes]);
    assert.equal(api.diagnostics(root).rustAutomaticObjects,11);
    // A malformed single-row reply keeps the source loop. That loop calls
    // the left child's own three-row transaction exactly once.
    truncate=true;
    advance(({children:[left]})=>{left.children[0].position.x++;},[88,128,replyBytes],[3*88,128,3*replyBytes]);
    assert.equal(api.diagnostics(root).lastFailure,'TRANSFORM_BATCH_EXECUTION');
    assert.equal(api.diagnostics(root.children[0]).rustAutomaticObjects,3);
    advance(()=>{},six);
    assert.equal(api.diagnostics(root).fallbackCalls,1);
    assert.equal(api.diagnostics(root).rustAutomaticObjects,17);
  }
  for(const value of [-0,0,1e16,NaN,Infinity,-Infinity]){
    const actual=subtree(api),expected=subtree(reference);
    for(const root of [actual,expected]){
      configureManual(root);
      root.children[0].position.x=value;
      root.updateWorldMatrix(false,true,false);
    }
    same(actual,expected);
    assert.equal(api.diagnostics(actual).rustAutomaticObjects,compact?6:undefined);
    for(const [scene,types]of [[actual,api],[expected,reference]]){
      scene.children[0].pivot=new types.Vector3(value,1,-0);
      scene.children[0].quaternion.set(1,1,0,0);scene.children[0].scale.set(-1,.5,0);
      scene.children[1].matrixAutoUpdate=false;fill(scene.children[1].matrix,7);
      scene.updateWorldMatrix(false,true,true);
    }
    same(actual,expected);assert.equal(api.diagnostics(actual).rustWasmCalls,2);
    assert.equal(api.diagnostics(actual).rustAutomaticObjects,compact?6:undefined);
  }
  assert.equal(sharedInputs(api).rustWasmCalls,2);
});

test('built-core pin remains exact and source modules require their Matrix4 input',()=>{
  const source=fs.readFileSync(path.join(upstream,'build/three.core.js'),'utf8');
  assert.equal(specializeTransformBatch(source+'\n// changed').changed,false);
  assert.equal(specializeTransformBatch(fs.readFileSync(path.join(upstream,'src/core/Object3D.js'),'utf8')).changed,false);
  assert.equal(native.report.compiledModules,1);assert.equal(native.report.accelerationClaim,false);
  assert.equal(native.report.modules[0].sourceDerived,true);
  assert.equal(native.report.modules[0].scope,'guarded-ordinary-subtrees');
  assert.deepEqual(native.report.modules[0].compiledMethods,['Object3D.updateMatrixWorld','Object3D.updateWorldMatrix']);
  assert.ok(native.report.modules[0].wasmBytes>0);
});

test('nested Groups, Meshes and Bones propagate current parent matrices in one source-derived transaction',()=>{
  const {api}=native,actual=subtree(api),expected=subtree(reference),identities=[];
  actual.traverse(node=>identities.push([node,node.matrix,node.matrix.elements,node.matrixWorld,node.matrixWorld.elements,
    node.position,node.quaternion,node.scale]));
  for(let frame=0;frame<3;frame++){
    for(const root of [actual,expected]){
      root.children[0].rotation.y+=0.2;root.children[0].children[1].position.x-=0.3;
      root.updateMatrixWorld();
    }
    same(actual,expected);
    // The rotating left branch has four rows. The right branch stays put.
    assert.deepEqual(api.diagnostics(actual),{wasmCalls:frame+1,objects:6+4*frame,fallbackCalls:0,lastFailure:null});
  }
  for(const [node,matrix,elements,world,worldElements,position,quaternion,scale]of identities){
    assert.equal(node.matrix,matrix);assert.equal(matrix.elements,elements);
    assert.equal(node.matrixWorld,world);assert.equal(world.elements,worldElements);
    assert.equal(node.position,position);assert.equal(node.quaternion,quaternion);assert.equal(node.scale,scale);
    if(node!==actual)assert.equal(api.diagnostics(node).wasmCalls,0);
  }
});

test('mixed subtree flags keep inherited force local even when an ancestor world matrix is manual',()=>{
  const {api}=native;
  for(let seed=0;seed<24;seed++)for(const force of [undefined,false,true]){
    const actual=subtree(api),expected=subtree(reference);
    for(const root of [actual,expected]){
      configureManual(root);
      let index=0;
      root.traverse(node=>{
        if(node===root)return;
        const flags=(seed+index*5)%8;
        node.matrixAutoUpdate=!!(flags&1);node.matrixWorldAutoUpdate=!!(flags&2);node.matrixWorldNeedsUpdate=!!(flags&4);
        fill(node.matrix,seed+index);fill(node.matrixWorld,seed+index+11);index++;
      });
    }
    actual.updateMatrixWorld(force);expected.updateMatrixWorld(force);same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,1);
  }
  const actual=subtree(api),expected=subtree(reference);
  for(const root of [actual,expected]){
    let index=0;
    root.traverse(node=>{configureManual(node);fill(node.matrixWorld,++index);});
    root.children[0].matrixWorldNeedsUpdate=true;root.children[0].matrixWorldAutoUpdate=false;
  }
  const staleParent=[...actual.children[0].matrixWorld.elements],cleanSibling=[...actual.children[1].matrixWorld.elements];
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.deepEqual(actual.children[0].matrixWorld.elements,staleParent);
  assert.deepEqual(actual.children[1].matrixWorld.elements,cleanSibling);
  assert.equal(api.diagnostics(actual).wasmCalls,1);
});

test('a single-child chain is batched and add/remove/reparent edits rebuild source traversal on the next call',()=>{
  const {api}=native,actual=new api.Group(),expected=new reference.Group();
  for(const [root,types]of [[actual,api],[expected,reference]]){
    let parent=root;
    for(let i=0;i<64;i++){
      const child=new types.Group();child.position.set(i/3,1,-1);child.rotation.y=i/31;
      parent.add(child);parent=child;
    }
  }
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.deepEqual(api.diagnostics(actual),{wasmCalls:1,objects:64,fallbackCalls:0,lastFailure:null});
  const a=subtree(api),b=subtree(reference);
  const operations=[
    (root,types)=>root.children[1].add(new types.Object3D()),
    root=>root.children[1].add(root.children[0].children[0]),
    root=>root.children[0].remove(root.children[0].children[0]),
    (root,types)=>root.children[0].add(new types.Group()),
  ];
  let frames=0,objects=0;
  for(const edit of operations){
    edit(a,api);edit(b,reference);a.updateMatrixWorld();b.updateMatrixWorld();same(a,b);
    // Only the reparent keeps the resident row count. The first group is
    // still at row zero with the same parent and local inputs.
    let size=0;
    a.traverse(node=>{if(node!==a)size++;});
    objects+=size-(frames===1?1:0);
    assert.deepEqual(api.diagnostics(a),{wasmCalls:++frames,objects,fallbackCalls:0,lastFailure:null});
  }
});

test('H1 scene batches its light, BundleGroup, 4000 Mesh children and InstancedMesh in one world update',async()=>{
  const {api}=await fixture({},true),actual=group(api,4000,api.BundleGroup),expected=group(reference,4000,ReferenceBundleGroup);
  const instanced=new api.InstancedMesh(new api.BufferGeometry(),new api.MeshBasicMaterial(),10);
  const refInstanced=new reference.InstancedMesh(new reference.BufferGeometry(),new reference.MeshBasicMaterial(),10);
  actual.add(instanced);expected.add(refInstanced);
  const scene=new api.Scene(),refScene=new reference.Scene();
  scene.add(new api.DirectionalLight(),actual);
  refScene.add(new reference.DirectionalLight(),expected);
  const identities=actual.children.map(child=>[child.matrix,child.matrix.elements,child.matrixWorld,child.matrixWorld.elements,
    child.position,child.rotation,child.quaternion,child.scale]);
  const matrix=new api.Matrix4(),rotation=new api.Matrix4(),refMatrix=new reference.Matrix4(),refRotation=new reference.Matrix4();
  for(let frame=0;frame<3;frame++){
    for(let i=0;i<4000;i++){
      actual.children[i].rotation.set(frame/31,i/73,-frame/41);
      expected.children[i].rotation.set(frame/31,i/73,-frame/41);
    }
    for(let i=0;i<10;i++){
      rotation.makeRotationFromEuler(new api.Euler(frame/71,(i+1)/100,-i/83));
      refRotation.makeRotationFromEuler(new reference.Euler(frame/71,(i+1)/100,-i/83));
      instanced.getMatrixAt(i,matrix);refInstanced.getMatrixAt(i,refMatrix);
      matrix.multiply(rotation);refMatrix.multiply(refRotation);
      instanced.setMatrixAt(i,matrix);refInstanced.setMatrixAt(i,refMatrix);
    }
    scene.updateMatrixWorld();refScene.updateMatrixWorld();same(scene,refScene);
    assert.deepEqual(instanced.instanceMatrix.array,refInstanced.instanceMatrix.array);
    assert.deepEqual(api.diagnostics(scene),{wasmCalls:frame+1,objects:4003+4000*frame,fallbackCalls:0,lastFailure:null});
  }
  // H1's static control leaves every source transform unchanged, including
  // the scene's light and the InstancedMesh in its BundleGroup.
  scene.updateMatrixWorld();refScene.updateMatrixWorld();same(scene,refScene);
  assert.deepEqual(api.diagnostics(scene),{
    wasmCalls:3,objects:4003+4000*2,reusedCalls:1,repairedMatrixCells:0,fallbackCalls:0,lastFailure:null,
  });
  for(const g of [actual,expected]){
    g.children[23].matrix.elements[2]=NaN;
    g.children[171].matrixWorld.elements[3]=-7;
    g.children[0].matrixWorldNeedsUpdate=true;
  }
  scene.updateWorldMatrix(false,true,true);refScene.updateWorldMatrix(false,true,true);same(scene,refScene);
  assert.equal(api.diagnostics(scene).reusedCalls,2);
  assert.equal(api.diagnostics(scene).repairedMatrixCells,2);
  const before=api.diagnostics(scene).objects;
  for(const g of [actual,expected]){
    g.children[166].position.x+=1;
    g.children[400].matrixWorld.elements[12]=NaN;
    g.children[20].matrix.elements[0]=-77;
    g.children[23].matrixWorldNeedsUpdate=true;
  }
  scene.updateMatrixWorld();refScene.updateMatrixWorld();same(scene,refScene);
  assert.equal(api.diagnostics(scene).wasmCalls,4);
  assert.equal(api.diagnostics(scene).objects-before,1);
  assert.equal(api.diagnostics(scene).repairedMatrixCells,4);
  for(let i=0;i<actual.children.length;i++){
    const child=actual.children[i];
    const current=[child.matrix,child.matrix.elements,child.matrixWorld,child.matrixWorld.elements,
      child.position,child.rotation,child.quaternion,child.scale];
    for(let j=0;j<current.length;j++)assert.equal(current[j],identities[i][j]);
    assert.equal(api.matrixDiagnostics(child.matrixWorld).wasmCalls,0);
  }
});

test('a single camera light leaves the scene batch available for matrix repairs and sparse edits',()=>{
  const {api}=native,actual=group(api,4),expected=group(reference,4),camera=new api.Camera();
  camera.add(new api.DirectionalLight());
  actual.updateMatrixWorld();expected.updateMatrixWorld();
  camera.updateMatrixWorld();
  for(const root of [actual,expected]){
    root.children[0].matrixWorld.elements[12]=-17;
    root.updateMatrixWorld();
  }
  same(actual,expected);
  assert.equal(api.diagnostics(actual).reusedCalls,1);
  assert.equal(api.diagnostics(actual).repairedMatrixCells,1);
  camera.updateWorldMatrix(false,true);
  for(const root of [actual,expected]){
    root.children[1].position.z+=2;
    root.updateWorldMatrix(false,true);
  }
  same(actual,expected);
  assert.equal(api.diagnostics(actual).objects,5);
});

test('a second owner rejected after filling a row invalidates the previous transform inputs',()=>{
  const {api}=native,actual=group(api,2),expected=group(reference,2),other=group(api,2);
  actual.updateMatrixWorld();expected.updateMatrixWorld();
  other.children[0].position.x=73;
  Object.defineProperty(other.children[1].position,'x',{get:()=>4});
  other.updateMatrixWorld();
  // A stale cache would treat 73 from the rejected batch as already applied.
  for(const root of [actual,expected]){root.children[0].position.x=73;root.updateMatrixWorld();}
  same(actual,expected);
});

test('sparse transform indices survive earlier rows, pivot edits and transitions to manual worlds',()=>{
  const {api}=native,actual=subtree(api),expected=subtree(reference);
  function advance(rows,edit){
    const before=api.diagnostics(actual).objects;
    for(const [root,types] of [[actual,api],[expected,reference]]){
      edit(root.children[0],root.children[1],types);
      root.updateWorldMatrix(false,true,true);
    }
    same(actual,expected);
    assert.equal(api.diagnostics(actual).objects-before,rows);
    assert.equal(api.diagnostics(actual).fallbackCalls,0);
  }
  advance(6,(left,right,T)=>{left.children[0].pivot=new T.Vector3(1,2,3);});
  // Rows 1, 2, 3 and 5 use indices stored in rows 0..3. Writing inherited
  // force to row 1 would overwrite the next index before it is read.
  advance(4,(left,right)=>{
    left.children[0].pivot.y=-7;
    left.children[1].scale.x=-3;
    right.children[0].position.z=-0;
  });
  advance(2,(left,right)=>{
    left.children[0].pivot=null;
    right.children[0].position.z=0;
  });
  advance(6,(left,right)=>{
    left.children[0].position.y+=1;
    right.matrixWorldAutoUpdate=false;
    right.matrixWorld.makeTranslation(3,4,5);
  });
  advance(6,(left,right)=>{right.matrixWorldAutoUpdate=true;});
  advance(0,()=>{});
});

test('an equal-pose child replacement repairs only the new public matrices',()=>{
  const {api}=native,actual=group(api),expected=group(reference);
  const advance=()=>{actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);};
  advance();
  const removed=actual.children.at(-1);
  for(const [root,T] of [[actual,api],[expected,reference]]){
    const old=root.children.at(-1),next=new T.Object3D();
    next.position.copy(old.position);next.quaternion.copy(old.quaternion);next.scale.copy(old.scale);
    root.remove(old);root.add(next);
    old.matrix.elements[0]=71;old.matrixWorld.elements[7]=-77;old.matrixWorldNeedsUpdate=true;
  }
  advance();
  assert.equal(api.diagnostics(actual).reusedCalls,1);
  assert.ok(api.diagnostics(actual).repairedMatrixCells>0);
  for(const root of [actual,expected])root.children.at(-1).position.set(-3,4,8);
  advance();
  assert.equal(removed.matrix.elements[0],71);
  assert.equal(removed.matrixWorld.elements[7],-77);
  assert.equal(removed.matrixWorldNeedsUpdate,true);
});

test('static reuse repairs every local and world cell independently and clears the repair flags',()=>{
  const {api}=native,actual=group(api),expected=group(reference);
  const advance=()=>{actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);};
  advance();
  for(let i=0;i<16;i++){
    for(const root of [actual,expected]){
      const a=root.children[0],b=root.children[1];
      a.matrix.elements[i]=i===3?-0:NaN;
      b.matrixWorld.elements[15-i]=i===0?NaN:42;
      a.matrixWorldNeedsUpdate=true;
    }
    advance();
    assert.equal(api.diagnostics(actual).repairedMatrixCells,(i+1)*2);
    advance();
    assert.equal(api.diagnostics(actual).repairedMatrixCells,(i+1)*2);
  }
  assert.equal(api.diagnostics(actual).wasmCalls,1);
  assert.equal(api.diagnostics(actual).reusedCalls,32);
});

test('static transform reuse checks signed zeros, parent matrices, topology and public write guards',()=>{
  const {api}=native,actual=subtree(api),expected=subtree(reference);
  const advance=()=>{actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);};
  const roots=[actual,expected];
  for(const root of roots)root.children[0].position.x=0;
  advance();advance();
  assert.equal(api.diagnostics(actual).reusedCalls,1);
  for(const root of roots)root.children[0].position.x=-0;
  advance();assert.equal(api.diagnostics(actual).wasmCalls,2);
  for(const root of roots)root.position.y+=1;
  advance();assert.equal(api.diagnostics(actual).wasmCalls,3);
  for(const root of roots)root.children[1].add(root.children[0].children[0]);
  advance();assert.equal(api.diagnostics(actual).wasmCalls,4);
  for(const root of roots){
    const node=root.children[1];node.matrixAutoUpdate=false;
    node.matrix.makeTranslation(5,6,7);
  }
  advance();advance();assert.equal(api.diagnostics(actual).wasmCalls,6);
  for(const root of roots)root.children[1].matrixAutoUpdate=true;
  advance();advance();assert.equal(api.diagnostics(actual).reusedCalls,2);
  for(const root of roots){
    root.children[0].position.z+=2;
    const barrier=root.children[1];const update=barrier.updateMatrix;
    barrier.updateMatrix=function(){return update.call(this);};
  }
  advance();
  for(const root of roots)delete root.children[1].updateMatrix;
  const afterBarrier=api.diagnostics(actual);
  advance();
  assert.equal(api.diagnostics(actual).wasmCalls,afterBarrier.wasmCalls+1);
  assert.equal(api.diagnostics(actual).reusedCalls,afterBarrier.reusedCalls);
  for(const root of roots)Object.defineProperty(root.children[1].matrixWorld.elements,0,{writable:false});
  assert.throws(()=>actual.updateMatrixWorld(),TypeError);
  assert.throws(()=>expected.updateMatrixWorld(),TypeError);
  same(actual,expected);
});

test('all 24 manual flags/force combinations retain projective math and sibling-local force',()=>{
  const {api}=native;
  for(const automatic of [false,true])for(const worldAutomatic of [false,true])for(const dirty of [false,true])
    for(const force of [undefined,false,true]){
      const actual=group(api),expected=group(reference);
      for(const parent of [actual,expected]){
        configureManual(parent);
        for(let i=0;i<parent.children.length;i++){
          const child=parent.children[i];child.matrixAutoUpdate=automatic;child.matrixWorldAutoUpdate=worldAutomatic;
          child.matrixWorldNeedsUpdate=dirty;fill(child.matrix,i+2);fill(child.matrixWorld,i+7);
        }
      }
      actual.updateMatrixWorld(force);expected.updateMatrixWorld(force);same(actual,expected);
      assert.equal(api.diagnostics(actual).wasmCalls,1);
    }
  const actual=group(api),expected=group(reference);
  for(const parent of [actual,expected]){
    configureManual(parent);
    for(let i=0;i<parent.children.length;i++){
      const child=parent.children[i];child.matrixAutoUpdate=false;child.matrixWorldNeedsUpdate=i===0;
      fill(child.matrix,i+3);fill(child.matrixWorld,i+12);
    }
  }
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.equal(api.diagnostics(actual).wasmCalls,1);
  for(const parent of [actual,expected])parent.matrixWorldNeedsUpdate=true;
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.equal(api.diagnostics(actual).wasmCalls,2);
});

test('manual read-only channels are not written or probed through unused updateMatrix getters',()=>{
  const {api}=native,actual=group(api),expected=group(reference);
  let callbacks=0;
  for(const parent of [actual,expected]){
    configureManual(parent);
    for(const child of parent.children){
      child.matrixAutoUpdate=false;child.matrixWorldAutoUpdate=false;
      Object.defineProperty(child,'matrixWorldNeedsUpdate',{value:false,writable:false});
      Object.freeze(child.matrix.elements);Object.freeze(child.matrixWorld.elements);
      Object.defineProperty(child,'updateMatrix',{get(){callbacks++;throw new Error('unused getter');}});
    }
  }
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.equal(callbacks,0);assert.equal(api.diagnostics(actual).wasmCalls,1);
});

test('parent effects and authored Euler callbacks retain order, identities and current clone/serialization state',()=>{
  const {api}=native,actual=group(api),expected=group(reference),actualTrace=[],expectedTrace=[];
  for(const [parent,trace]of [[actual,actualTrace],[expected,expectedTrace]]){
    const original=parent.updateMatrix;
    parent.updateMatrix=function(){trace.push('parent');this.children[0].position.x+=2;return original.call(this);};
    for(let i=0;i<parent.children.length;i++){
      const child=parent.children[i],callback=child.rotation._onChangeCallback;
      child.rotation._onChangeCallback=function(){trace.push('euler:'+i);return callback.call(this);};
      child.rotation.set(0.4,i/7,-0.8);
    }
  }
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.deepEqual(actualTrace,expectedTrace);assert.equal(actualTrace.filter(x=>x==='parent').length,1);
  assert.equal(api.diagnostics(actual).wasmCalls,1);
  assert.deepEqual(actual.children[0].clone().matrix.elements,expected.children[0].clone().matrix.elements);
  assert.deepEqual(actual.children[0].toJSON().object.matrix,expected.children[0].toJSON().object.matrix);
});

test('observable methods, getters and proxy allocations retain source effects before guarded later spans',()=>{
  const {api}=native;
  const cases=[
    (p,trace)=>{const child=p.children[0],method=child.updateMatrixWorld;Object.defineProperty(child,'updateMatrixWorld',{get(){trace.push('method');return method;}});},
    (p,trace)=>{const child=p.children[0];child.matrix=new Proxy(child.matrix,{get(target,key,receiver){trace.push('matrix:'+String(key));return Reflect.get(target,key,receiver);},getOwnPropertyDescriptor(target,key){trace.push('descriptor:'+String(key));return Reflect.getOwnPropertyDescriptor(target,key);}});},
    (p,trace)=>{const child=p.children[0];child.matrix.elements=new Proxy(child.matrix.elements,{get(target,key,receiver){trace.push('elements:'+String(key));return Reflect.get(target,key,receiver);},getOwnPropertyDescriptor(target,key){trace.push('descriptor:'+String(key));return Reflect.getOwnPropertyDescriptor(target,key);}});},
    (p,trace)=>{const child=p.children[0],value=child.quaternion._x;Object.defineProperty(child.quaternion,'_x',{get(){trace.push('quat');return value;}});},
    (p,trace)=>{const children=p.children;p.children=new Proxy(children,{get(target,key,receiver){trace.push('children:'+String(key));return Reflect.get(target,key,receiver);},getOwnPropertyDescriptor(target,key){trace.push('descriptor:'+String(key));return Reflect.getOwnPropertyDescriptor(target,key);}});},
    (p,trace)=>{const child=p.children[0],method=child.updateMatrix;child.updateMatrix=function(){trace.push('override');return method.call(this);};}
  ];
  for(const [index,prepare]of cases.entries()){
    const actual=group(api),expected=group(reference),a=[],b=[];prepare(actual,a);prepare(expected,b);
    actual.updateMatrixWorld();expected.updateMatrixWorld();
    assert.deepEqual(a,b);
    assert.equal(api.diagnostics(actual).wasmCalls,index===4?0:1);
    assert.equal(api.diagnostics(actual).objects,index===4?0:2);
    for(let i=0;i<actual.children.length;i++)assert.deepEqual(actual.children[i].matrixWorld.elements,expected.children[i].matrixWorld.elements);
  }
});

test('deep observable hooks refuse the ancestor transaction before effects and retain original DFS observations',()=>{
  const {api}=native;
  const cases=[
    (root,trace)=>{
      const child=root.children[0].children[1].children[0],method=child.updateMatrixWorld;
      child.updateMatrixWorld=function(force){
        trace.push(['deep',force,...root.children[0].children[0].matrixWorld.elements]);
        root.children[1].position.x+=2;return method.call(this,force);
      };
    },
    (root,trace)=>{
      const child=root.children[1].children[0],value=child.matrix;
      Object.defineProperty(child,'matrix',{get(){trace.push(['matrix',...root.children[0].matrixWorld.elements]);return value;}});
    },
    (root,trace)=>{
      const branch=root.children[0].children[1],child=branch.children[0];
      branch.children[0]=new Proxy(child,{
        get(target,key,receiver){trace.push('get:'+String(key));return Reflect.get(target,key,receiver);},
        getOwnPropertyDescriptor(target,key){trace.push('descriptor:'+String(key));return Reflect.getOwnPropertyDescriptor(target,key);},
      });
    },
  ];
  for(const [index,prepare]of cases.entries()){
    const actual=subtree(api),expected=subtree(reference),a=[],b=[];
    prepare(actual,a);prepare(expected,b);actual.updateMatrixWorld();expected.updateMatrixWorld();
    assert.deepEqual(a,b);assert.equal(api.diagnostics(actual).wasmCalls,1);
    assert.equal(api.diagnostics(actual).objects,index===1?4:2);
    same(actual,expected);
  }
});

function sharedInputs(api){
  const actual=group(api,8),expected=group(reference,8);
  for(const root of [actual,expected]){
    const [first,second,third]=root.children;
    for(const key of ['position','quaternion','scale'])Object.defineProperty(second,key,{value:first[key]});
    third.pivot=first.position;
    root.updateMatrixWorld();
  }
  same(actual,expected);
  assert.equal(api.diagnostics(actual).objects,8);
  for(const root of [actual,expected]){
    const [first]=root.children;
    first.position.set(-0,.5,2);first.scale.x=-3;first.quaternion.set(.5,.5,.5,.5);
    root.updateWorldMatrix(false,true);
  }
  same(actual,expected);
  const stats=api.diagnostics(actual);
  assert.equal(stats.wasmCalls,2);
  assert.equal(stats.objects,11,'refresh both readers and the shared pivot');
  assert.equal(stats.fallbackCalls,0);
  return stats;
}

test('read-only transform inputs can share rows, and callbacks separate their snapshots',()=>{
  const {api}=native;
  sharedInputs(api);
  const actual=group(api,5),expected=group(reference,5);
  for(const root of [actual,expected]){
    const [first,,middle]=root.children,update=middle.updateMatrixWorld;
    for(const child of root.children)Object.defineProperty(child,'position',{value:first.position});
    middle.updateMatrixWorld=function(force){first.position.x+=7;return update.call(this,force);};
    root.updateMatrixWorld();
  }
  same(actual,expected);
  assert.equal(actual.children[0].matrix.elements[12],0);
  assert.equal(actual.children[4].matrix.elements[12],7);
  assert.equal(api.diagnostics(actual).objects,4);
  assert.equal(api.diagnostics(actual).wasmCalls,2);
});

test('deep and cross-branch aliases split only for shared destinations or invalid topology',()=>{
  const {api}=native;
  const cases=[
    root=>{root.children[1].children[0].matrixWorld=root.children[0].children[0].matrixWorld;},
    root=>{root.children[0].children[1].children[0].matrix.elements=root.children[0].matrix.elements;},
    root=>{Object.defineProperty(root.children[1].children[0],'scale',{value:root.children[0].children[0].scale});},
    root=>{root.children[0].children[1].children[0].parent=null;},
    root=>{root.children[1].children[0]=root.children[0].children[0];},
  ];
  for(const [index,prepare]of cases.entries()){
    const actual=subtree(api),expected=subtree(reference);prepare(actual,api);prepare(expected,reference);
    actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,[2,1,1,1,1][index]);
    assert.equal(api.diagnostics(actual).objects,[6,2,6,2,4][index]);
  }
});

test('parent/sibling matrix aliases, duplicate children and wrong parents stay outside the same transaction',()=>{
  const {api}=native;
  const cases=[
    p=>{p.children[0].matrixWorld=p.children[0].matrix;},
    p=>{p.children[0].matrix.elements=p.children[1].matrix.elements;},
    p=>{p.children[1].matrixWorld.elements=p.children[0].matrixWorld.elements;},
    p=>{p.children[0].matrixWorld=p.matrixWorld;},
    p=>{p.children[1]=p.children[0];},
    p=>{p.children[0].parent=null;}
  ];
  for(const prepare of cases){
    const actual=group(api),expected=group(reference);prepare(actual);prepare(expected);
    actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,1);
    assert.equal(api.diagnostics(actual).objects,2);
  }
});

test('a refused destination and partial retries do not mark the next full traversal',()=>{
  const {api}=native,actual=group(api,5),expected=group(reference,5);
  for(const root of [actual,expected]){
    const [first,,,later]=root.children,independent=later.matrixWorld.elements;
    later.matrixWorld.elements=first.matrix.elements;
    root.updateMatrixWorld();
    later.matrixWorld.elements=independent;
  }
  same(actual,expected);
  const partial=api.diagnostics(actual);
  assert.equal(partial.wasmCalls,2);
  assert.equal(partial.fallbackCalls,1);
  for(const root of [actual,expected]){
    root.position.z++;
    root.updateMatrixWorld();
    const local=root.children[0].matrix;
    local.multiplyMatrices(local,local);
  }
  same(actual,expected);
  assert.equal(api.diagnostics(actual).objects,partial.objects+5);
  assert.equal(api.diagnostics(actual).wasmCalls,partial.wasmCalls+1);
  assert.equal(api.matrixDiagnostics(actual.children[0].matrix).wasmCalls,1);
});

test('kernel budget failure and read-only output preserve original writes and exception order',()=>{
  const actual=group(limited.api),expected=group(reference);
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.equal(limited.api.diagnostics(actual).wasmCalls,0);assert.equal(limited.api.diagnostics(actual).fallbackCalls,1);
  const broken=group(native.api),refBroken=group(reference);
  for(const parent of [broken,refBroken])Object.defineProperty(parent.children[1].matrix.elements,'5',{writable:false});
  assert.throws(()=>broken.updateMatrixWorld(),TypeError);assert.throws(()=>refBroken.updateMatrixWorld(),TypeError);
  same(broken,refBroken);assert.equal(native.api.diagnostics(broken).wasmCalls,0);
});

test('subtree budget exhaustion and a late unwritable descendant preserve source publication and exceptions',()=>{
  const actual=subtree(limited.api),expected=subtree(reference),trace=[];
  const original=actual.updateMatrix;
  actual.updateMatrix=function(){trace.push('owner');return original.call(this);};
  actual.updateMatrixWorld();expected.updateMatrixWorld();same(actual,expected);
  assert.deepEqual(trace,['owner']);
  assert.deepEqual(limited.api.diagnostics(actual),{
    wasmCalls:0,objects:0,fallbackCalls:1,lastFailure:'KERNEL_EXECUTION_FAILED'});
  const broken=subtree(native.api),refBroken=subtree(reference);
  for(const root of [broken,refBroken])Object.defineProperty(root.children[1].children[0].matrix.elements,'5',{writable:false});
  assert.throws(()=>broken.updateMatrixWorld(),TypeError);assert.throws(()=>refBroken.updateMatrixWorld(),TypeError);
  same(broken,refBroken);assert.equal(native.api.diagnostics(broken).wasmCalls,1);
  assert.equal(native.api.diagnostics(broken).objects,4);
});

test('late Error dispatch and inherited error setters cannot run inside a budget-failure fallback',()=>{
  const {api}=limited;
  for(const [target,key]of [[Error,Symbol.hasInstance],[Error.prototype,'code'],[Error.prototype,'name']]){
    const actual=group(api),expected=group(reference),saved=Object.getOwnPropertyDescriptor(target,key);
    let callbacks=0;
    const replacement=target===Error
      ?{configurable:true,value(){callbacks++;Object.defineProperty(actual.children[0].matrix.elements,'5',{writable:false});return false;}}
      :{configurable:true,get(){callbacks++;return 'changed';},set(){callbacks++;throw new Error('unexpected inherited setter');}};
    try{Object.defineProperty(target,key,replacement);actual.updateMatrixWorld();}
    finally{if(saved)Object.defineProperty(target,key,saved);else delete target[key];}
    expected.updateMatrixWorld();same(actual,expected);
    assert.equal(callbacks,0);assert.deepEqual(api.diagnostics(actual),{
      wasmCalls:0,objects:0,fallbackCalls:1,lastFailure:'TRANSFORM_BATCH_PLATFORM'});
  }
});

const updateSubtree=(root,method,force)=>method==='updateWorldMatrix'
  ?root.updateWorldMatrix(false,true,force):root.updateMatrixWorld(force);

test('both public subtree entry points apply live pivots with exact r186 arithmetic and stable public identities',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix']){
    const actual=subtree(api),expected=subtree(reference),identities=[];
    for(const [root,types]of [[actual,api],[expected,reference]]){
      let i=0;root.traverse(node=>{node.pivot=new types.Vector3(i/7,-i/11,++i/5);});
    }
    actual.traverse(node=>identities.push([node,node.matrix,node.matrix.elements,node.matrixWorld,node.matrixWorld.elements,node.pivot]));
    for(let frame=0;frame<4;frame++){
      for(const [root,types]of [[actual,api],[expected,reference]]){
        root.children[0].rotation.z+=0.3;
        root.children[0].pivot.y-=1;
        root.children[1].pivot=frame%2?new types.Vector3(-3,2,0):null;
        assert.equal(updateSubtree(root,method),undefined);
      }
      same(actual,expected);assert.equal(api.diagnostics(actual).wasmCalls,frame+1);
      assert.deepEqual(actual.children[0].toJSON().object.matrix,expected.children[0].toJSON().object.matrix);
      assert.deepEqual(actual.children[0].toJSON().object.pivot,expected.children[0].toJSON().object.pivot);
      assert.deepEqual(actual.children[0].clone().matrix.elements,expected.children[0].clone().matrix.elements);
      assert.deepEqual(actual.children[0].getWorldPosition(new api.Vector3()).toArray(),
        expected.children[0].getWorldPosition(new reference.Vector3()).toArray());
    }
    for(const [node,matrix,local,world,elements,pivot]of identities){
      assert.equal(node.matrix,matrix);assert.equal(matrix.elements,local);
      assert.equal(node.matrixWorld,world);assert.equal(world.elements,elements);
      if(node!==actual.children[1])assert.equal(node.pivot,pivot);
    }
  }
});

test('pivot arithmetic preserves signed zeros and exceptional Numbers without adding unused pivot reads',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const value of [-0,0,NaN,Infinity,-Infinity,1e200]){
    const actual=group(api),expected=group(reference);
    for(const [root,types]of [[actual,api],[expected,reference]]){
      root.children[0].pivot=new types.Vector3(value,0,-0);
      root.children[1].pivot=new types.Vector3(-2,3,4);root.children[1].scale.set(-1,0,2);
      root.children[2].matrixAutoUpdate=false;
      Object.defineProperty(root.children[2],'pivot',{get(){throw new Error('unused pivot');}});
      updateSubtree(root,method,true);
    }
    same(actual,expected);assert.equal(api.diagnostics(actual).wasmCalls,1);
  }
});

test('selective updates retain ancestor and owner effects once, without touching unrequested siblings',()=>{
  const {api}=native;
  for(const updateParents of [false,true,1])for(const updateChildren of [false,true,1])for(const force of [false,true]){
    const actual=subtree(api),expected=subtree(reference),traces=[[],[]];
    for(const [index,root]of [actual,expected].entries()){
      const branch=root.children[0],updateParent=root.updateMatrix,updateBranch=branch.updateMatrix;
      root.updateMatrix=function(){traces[index].push('parent');branch.position.x+=2;return updateParent.call(this);};
      branch.updateMatrix=function(){traces[index].push('branch');branch.children[1].position.y-=3;return updateBranch.call(this);};
      branch.updateWorldMatrix(updateParents,updateChildren,force);
    }
    same(actual,expected);assert.deepEqual(traces[0],traces[1]);
    assert.deepEqual(traces[0],updateParents===true?['parent','branch']:['branch']);
    assert.equal(api.diagnostics(actual).wasmCalls,0);
    assert.equal(api.diagnostics(actual.children[0]).wasmCalls,updateChildren===true?1:0);
    assert.deepEqual(actual.children[1].matrixWorld.elements,new api.Matrix4().elements);
  }
});

test('selective updates preserve per-branch force, manual matrices and changing parent topology',()=>{
  const {api}=native;
  for(let seed=0;seed<8;seed++)for(const force of [undefined,false,true]){
    const actual=subtree(api),expected=subtree(reference);
    for(const [root,types]of [[actual,api],[expected,reference]]){
      configureManual(root);let i=0;
      root.traverse(node=>{
        if(node===root)return;const flags=(seed+i++)%8;
        node.matrixAutoUpdate=!!(flags&1);node.matrixWorldAutoUpdate=!!(flags&2);node.matrixWorldNeedsUpdate=!!(flags&4);
        node.pivot=new types.Vector3(i,-i/2,i/3);fill(node.matrix,i);fill(node.matrixWorld,11+i);
      });
      root.updateWorldMatrix(false,true,force);
    }
    same(actual,expected);assert.equal(api.diagnostics(actual).wasmCalls,1);
    for(const root of [actual,expected]){
      root.children[1].add(root.children[0].children[0]);
      root.children[1].rotation.x+=0.2;root.updateWorldMatrix(true,true,force);
    }
    same(actual,expected);assert.equal(api.diagnostics(actual).wasmCalls,2);
  }
});

test('selective descendant methods and pivot hooks fall back before observable source effects',()=>{
  const {api}=native;
  const cases=[
    (root,types,trace)=>{const child=root.children[0],method=child.updateWorldMatrix;
      Object.defineProperty(child,'updateWorldMatrix',{get(){trace.push('method');return method;}});},
    (root,types,trace)=>{const child=root.children[0].children[1],method=child.updateWorldMatrix;
      child.updateWorldMatrix=function(...args){trace.push(['override',...args]);root.children[1].position.x++;return method.apply(this,args);};},
    (root,types,trace)=>{const child=root.children[0],pivot=new types.Vector3(1,2,3);
      Object.defineProperty(child,'pivot',{get(){trace.push('pivot');return pivot;}});},
    (root,types,trace)=>{const pivot=new types.Vector3(1,2,3);Object.defineProperty(pivot,'x',{get(){trace.push('x');return 2;}});
      root.children[1].pivot=pivot;},
    (root,types,trace)=>{root.children[1].pivot=new Proxy(new types.Vector3(1,2,3),{
      get(target,key,receiver){trace.push(String(key));return Reflect.get(target,key,receiver);},
      getOwnPropertyDescriptor(target,key){trace.push('descriptor:'+String(key));return Reflect.getOwnPropertyDescriptor(target,key);}});},
    root=>{root.children[0].pivot=root.children[1].position;},
    root=>{root.children[0].children[0].matrix.elements=root.children[1].matrix.elements;},
  ];
  for(const [index,prepare]of cases.entries()){
    const actual=subtree(api),expected=subtree(reference),traces=[[],[]];
    prepare(actual,api,traces[0]);prepare(expected,reference,traces[1]);
    actual.updateWorldMatrix(true,true);expected.updateWorldMatrix(true,true);
    assert.deepEqual(traces[0],traces[1]);same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,index<6?1:2);
    assert.equal(api.diagnostics(actual).objects,[2,2,2,4,4,6,6][index]);
  }
  // Only the selected traversal method matters. An unused hook is not read.
  for(const method of ['updateMatrixWorld','updateWorldMatrix']){
    const actual=subtree(api),expected=subtree(reference),unused=method==='updateMatrixWorld'?'updateWorldMatrix':'updateMatrixWorld';
    for(const root of [actual,expected])Object.defineProperty(root.children[0],unused,{get(){throw new Error('unused traversal');}});
    updateSubtree(actual,method);updateSubtree(expected,method);same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,1);
  }
});

test('selective budget and late pivot failures preserve partial source updates with no replay',()=>{
  const actual=subtree(limited.api),expected=subtree(reference);
  actual.updateWorldMatrix(true,true);expected.updateWorldMatrix(true,true);same(actual,expected);
  assert.equal(limited.api.diagnostics(actual).wasmCalls,0);
  assert.equal(limited.api.diagnostics(actual).lastFailure,'KERNEL_EXECUTION_FAILED');
  for(const failure of ['pivot','matrix']){
    const broken=subtree(native.api),referenceBroken=subtree(reference),traces=[[],[]];
    for(const [index,root]of [broken,referenceBroken].entries()){
      const original=root.updateMatrix;
      root.updateMatrix=function(){traces[index].push('owner');return original.call(this);};
      const child=root.children[1].children[0];
      if(failure==='pivot')Object.defineProperty(child,'pivot',{get(){traces[index].push('pivot');throw new Error('pivot failure');}});
      else Object.defineProperty(child.matrix.elements,'5',{writable:false});
      assert.throws(()=>root.updateWorldMatrix(true,true),failure==='pivot'?/pivot failure/:TypeError);
    }
    assert.deepEqual(traces[0],traces[1]);same(broken,referenceBroken);assert.equal(native.api.diagnostics(broken).wasmCalls,1);
    assert.equal(native.api.diagnostics(broken).objects,4);
  }
});

test('ordinary lights, primitives and LOD retain one whole-scene transform transaction',()=>{
  const {api}=native;
  const kinds=['Light','AmbientLight','DirectionalLight','HemisphereLight','LightProbe','PointLight','RectAreaLight','SpotLight',
    'Line','LineLoop','LineSegments','Points','Sprite','LOD'];
  for(const kind of kinds)for(const method of ['updateMatrixWorld','updateWorldMatrix']) {
    const make=library=>{
      const scene=new library.Scene(),child=new library[kind](),leaf=new library.Object3D();
      scene.add(new library.Mesh(new library.BufferGeometry(),new library.MeshBasicMaterial()),child);child.add(leaf);
      let i=0;scene.traverse(node=>{
        node.position.set(++i/7,-i/11,2);node.rotation.set(i/13,-0.4,0.2);node.scale.set(-1,0.7,2);
        node.pivot=new library.Vector3(0.4,1,-0.3);
      });
      leaf.matrixAutoUpdate=false;leaf.matrix.makeTranslation(2,-1,3);
      return scene;
    };
    const actual=make(api),expected=make(reference),elements=actual.children[1].matrixWorld.elements;
    for(let frame=0;frame<3;frame++) {
      for(const root of [actual,expected]) {
        root.children[1].position.z+=0.2;root.children[1].pivot.x-=0.1;
        if(method==='updateMatrixWorld')root.updateMatrixWorld(frame===1);
        else root.updateWorldMatrix(false,true,frame===1);
      }
      same(actual,expected);
      assert.equal(api.diagnostics(actual).wasmCalls,frame+1,kind+' '+method);
      assert.equal(api.diagnostics(actual).fallbackCalls,0,kind+' '+method);
      assert.equal(actual.children[1].matrixWorld.elements,elements);
    }
  }
});

test('changed light methods and opaque primitive prototypes retain source effects once',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const failure of ['override','opaque']) {
    const traces=[[],[]],roots=[];
    for(const [index,library]of [api,reference].entries()) {
      const scene=new library.Scene(),child=failure==='override'?new library.PointLight():new library.LineSegments();
      child.position.set(3,-2,1);scene.add(new library.Object3D(),child);roots.push(scene);
      if(failure==='override') {
        const original=child[method];
        Object.defineProperty(child,method,{get(){
          traces[index].push('method');return function(...args){
            traces[index].push('call');return original.apply(this,args);
          };
        }});
      }else {
        const parent=Object.getPrototypeOf(child);
        Object.setPrototypeOf(child,new Proxy(parent,{
          get(target,key,receiver){traces[index].push(String(key));return Reflect.get(target,key,receiver);},
          getOwnPropertyDescriptor(){throw new Error('Unknown prototype must not be inspected');},
          getPrototypeOf(){throw new Error('Unknown prototype must not be traversed');},
        }));
      }
      if(method==='updateMatrixWorld')scene.updateMatrixWorld();else scene.updateWorldMatrix(false,true);
    }
    same(roots[0],roots[1]);assert.deepEqual(traces[0],traces[1]);
    if(failure==='override')assert.deepEqual(traces[0],['method','call']);
    assert.equal(api.diagnostics(roots[0]).wasmCalls,0);
    assert.equal(api.diagnostics(roots[0]).lastFailure,'TRANSFORM_BATCH_GUARD');
  }
});

test('camera and skinned-mesh world-update side effects stay on their original route',()=>{
  const {api}=native;
  for(const kind of ['Camera','SkinnedMesh'])for(const method of ['updateMatrixWorld','updateWorldMatrix']) {
    const roots=[api,reference].map(library=>{
      const scene=new library.Scene(),child=new library[kind]();
      child.position.set(3,-2,1);child.rotation.set(0.3,-0.4,0.1);
      scene.add(new library.Object3D(),child);
      if(method==='updateMatrixWorld')scene.updateMatrixWorld();else scene.updateWorldMatrix(false,true);
      return scene;
    });
    same(roots[0],roots[1]);assert.equal(api.diagnostics(roots[0]).wasmCalls,0);
    assert.equal(api.diagnostics(roots[0]).lastFailure,'TRANSFORM_BATCH_GUARD');
    const field=kind==='Camera'?'matrixWorldInverse':'bindMatrixInverse';
    assert.deepEqual(roots[0].children[1][field].elements,roots[1].children[1][field].elements);
  }
});

function segmentedTree(library,kind='Object3D',count=4){
  const root=new library.Scene(),before=[],after=[],barrier=new library[kind]();
  for(const list of [before,after])for(let i=0;i<count;i++){
    const node=new library.Object3D();node.position.set(i/3+1,-i/7,2);
    node.rotation.set(i/11,-0.2,0.4);node.scale.set(-1,2,0.5);list.push(node);
  }
  barrier.position.set(2,-3,1);barrier.scale.set(1.5,2,0.7);
  root.add(...before,barrier,...after);
  return {root,before,barrier,after,captured:root.children};
}

test('camera-adjacent transform spans retain sparse repairs and yield to a newly installed hook',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const first of [true,false]){
    const scenes=[segmentedTree(api,'Camera'),segmentedTree(reference,'Camera')],traces=[[],[]];
    for(const [i,{root,before,after,barrier}]of scenes.entries()){
      const rows=first?after:before,original=barrier[method];
      root.remove(...(first?before:after));
      barrier[method]=function(...args){
        traces[i].push(['camera',rows[1].matrixWorld.elements[12]]);
        return original.apply(this,args);
      };
      updateSubtree(root,method);
      rows[0].matrixWorld.elements[12]=-9;
      updateSubtree(root,method);
      rows[1].position.x+=10;
      updateSubtree(root,method);
      const hook=rows[2][method];
      rows[2][method]=function(...args){
        traces[i].push(['hook',rows[1].matrixWorld.elements[12]]);
        rows[3].position.x+=5;
        return hook.apply(this,args);
      };
      updateSubtree(root,method);
    }
    same(scenes[0].root,scenes[1].root);assert.deepEqual(traces[0],traces[1]);
    assert.equal(traces[0].filter(([name])=>name==='hook').length,1);
    const stats=api.diagnostics(scenes[0].root);
    assert.equal(stats.repairedMatrixCells,1);
    assert.equal(stats.reusedCalls,1);
    assert.equal(stats.objects,4+1+2);
    for(const {root,barrier,before,after} of scenes){
      root.remove(barrier);
      delete (first?after:before)[2][method];
      root.children.reverse();
      updateSubtree(root,method);
    }
    same(scenes[0].root,scenes[1].root);
    assert.equal(api.diagnostics(scenes[0].root).fallbackCalls,stats.fallbackCalls);
  }
});

test('segmented batches keep large ordinary spans around Camera and SkinnedMesh source updates',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const kind of ['Camera','SkinnedMesh']){
    const actual=segmentedTree(api,kind,128),expected=segmentedTree(reference,kind,128);
    for(const [scene,library]of [[actual,api],[expected,reference]])
      scene.barrier.add(new library.Object3D(),new library.Object3D());
    const identities=actual.captured.map(node=>[node,node.matrix,node.matrix.elements,node.matrixWorld,node.matrixWorld.elements]);
    for(let frame=0;frame<2;frame++){
      for(const scene of [actual,expected]){
        scene.root.position.x+=3;scene.barrier.rotation.y+=0.2;
        updateSubtree(scene.root,method);
      }
      same(actual.root,expected.root);
      const field=kind==='Camera'?'matrixWorldInverse':'bindMatrixInverse';
      assert.deepEqual(actual.barrier[field].elements,expected.barrier[field].elements);
      assert.equal(api.diagnostics(actual.root).wasmCalls,2*(frame+1));
      assert.equal(api.diagnostics(actual.root).objects,256*(frame+1));
      assert.equal(api.diagnostics(actual.barrier).wasmCalls,frame+1,'Native post-super work follows its batched children');
    }
    for(const [node,matrix,local,world,elements]of identities){
      assert.equal(node.matrix,matrix);assert.equal(matrix.elements,local);
      assert.equal(node.matrixWorld,world);assert.equal(world.elements,elements);
    }
  }
});

test('segmented batches materialize before hooks and reread later transforms, parent matrices and topology',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix']){
    const scenes=[segmentedTree(api),segmentedTree(reference)],traces=[[],[]];
    for(const [index,scene]of scenes.entries()){
      const library=index===0?api:reference,{root,before,barrier,after}=scene;
      after[0].add(new library.Object3D());after[1].add(new library.Object3D());
      const original=barrier[method];
      barrier[method]=function(...args){
        traces[index].push([args,before.map(node=>node.matrixWorld.elements.slice()),before.map(node=>node.matrixWorldNeedsUpdate)]);
        root.matrixWorld.elements[12]+=50;root.matrixWorldNeedsUpdate=true;
        after[0].position.x+=7;after[0].add(after[1].children[0]);
        [root.children[5],root.children[6]]=[root.children[6],root.children[5]];
        const replacement=new library.Object3D();replacement.position.y=9;replacement.parent=root;root.children[7]=replacement;
        return original.apply(this,args);
      };
      updateSubtree(root,method);
    }
    same(scenes[0].root,scenes[1].root);assert.deepEqual(traces[0],traces[1]);
    assert.equal(traces[0].length,1);assert.equal(scenes[0].root.matrixWorldNeedsUpdate,true);
    assert.equal(api.diagnostics(scenes[0].root).wasmCalls,2);
    assert.equal(api.diagnostics(scenes[0].root).objects,10);
  }
});

test('a callback can replace the shared prototype between two already visited sibling spans',()=>{
  for(const library of [native.api,reference]){
    const root=group(library,6), barrier=root.children[2], trace=[];
    const proto=library.Mesh.prototype, original=barrier.updateMatrixWorld;
    barrier.updateMatrixWorld=function(...args){
      const indices=root.children;
      Object.defineProperty(proto,'updateMatrixWorld',{configurable:true,value:function(...values){
        trace.push(indices.indexOf(this));return original.apply(this,values);
      }});
      return original.apply(this,args);
    };
    try{
      root.updateMatrixWorld();
      assert.deepEqual(trace,[3,4,5]);
      delete barrier.updateMatrixWorld;
      trace.length=0;root.updateMatrixWorld();
      assert.deepEqual(trace,[0,1,2,3,4,5], 'later frames observe the same live replacement');
    }finally{delete proto.updateMatrixWorld;}
  }
});

test('segmented batches preserve the captured child array and count across callback mutations',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const change of ['append','shrink','replace-array','index-getter']){
    const scenes=[segmentedTree(api),segmentedTree(reference)],traces=[[],[]];
    for(const [index,scene]of scenes.entries()){
      const library=index===0?api:reference,{root,barrier,after,captured}=scene,original=barrier[method];
      barrier[method]=function(...args){
        traces[index].push('hook');
        if(change==='append'){
          const added=new library.Object3D();added.position.x=100;root.add(added);scene.added=added;
        }else if(change==='shrink')root.remove(after[3]);
        else if(change==='replace-array')root.children=[];
        else Object.defineProperty(captured,'5',{configurable:true,get(){traces[index].push('index');return after[0];}});
        return original.apply(this,args);
      };
      if(change==='shrink')assert.throws(()=>updateSubtree(root,method),TypeError);
      else updateSubtree(root,method);
    }
    same(scenes[0].root,scenes[1].root);assert.deepEqual(traces[0],traces[1]);
    for(let i=0;i<scenes[0].captured.length;i++)same(scenes[0].captured[i],scenes[1].captured[i]);
    assert.equal(traces[0].filter(value=>value==='hook').length,1);
    assert.equal(api.diagnostics(scenes[0].root).wasmCalls,2,method+' '+change);
    if(change==='append')assert.deepEqual(scenes[0].added.matrixWorld.elements,new api.Matrix4().elements,
      'Children appended beyond the original cached length are not visited');
  }
});

test('segmented batches preserve sibling-local force and exact fallback call arguments',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const force of [undefined,false,true]){
    const scenes=[segmentedTree(api),segmentedTree(reference)],traces=[[],[]];
    for(const [index,scene]of scenes.entries()){
      const {root,before,barrier}=scene;configureManual(root);
      let i=0;root.traverse(node=>{
        if(node===root)return;node.matrixAutoUpdate=false;node.matrixWorldNeedsUpdate=false;
        fill(node.matrix,++i);fill(node.matrixWorld,20+i);
      });
      before[0].matrixWorldNeedsUpdate=true;
      const original=barrier[method];barrier[method]=function(...args){
        traces[index].push(args);return original.apply(this,args);
      };
      updateSubtree(root,method,force);
    }
    same(scenes[0].root,scenes[1].root);assert.deepEqual(traces[0],traces[1]);
    if(force!==true)assert.deepEqual(scenes[0].after[0].matrixWorld.elements,fill(new api.Matrix4(),26).elements);
    assert.equal(api.diagnostics(scenes[0].root).wasmCalls,2);
  }
});

test('segmented exceptions keep prior commits and stop before unvisited children without replay',()=>{
  const {api}=native;
  for(const method of ['updateMatrixWorld','updateWorldMatrix'])for(const failure of ['hook','readonly']){
    const scenes=[segmentedTree(api),segmentedTree(reference)],traces=[[],[]];
    for(const [index,scene]of scenes.entries()){
      const {root,before,barrier,after}=scene,owner=root.updateMatrix,original=barrier[method];
      root.updateMatrix=function(){traces[index].push('owner');return owner.call(this);};
      barrier[method]=function(...args){
        traces[index].push(['hook',before[3].matrixWorld.elements.slice()]);
        if(failure==='hook')throw new Error('source barrier');return original.apply(this,args);
      };
      if(failure==='readonly')Object.defineProperty(after[2].matrix.elements,'5',{writable:false});
      assert.throws(()=>updateSubtree(root,method),failure==='hook'?/source barrier/:TypeError);
    }
    same(scenes[0].root,scenes[1].root);assert.deepEqual(traces[0],traces[1]);
    assert.equal(traces[0].length,2);
    assert.equal(api.diagnostics(scenes[0].root).wasmCalls,failure==='hook'?1:2);
    assert.deepEqual(scenes[0].after[3].matrixWorld.elements,new api.Matrix4().elements);
  }
});

test('segmented kernel budget failure retains earlier spans and executes the remaining source once',async()=>{
  const {api}=await fixture({maxIterations:4});
  for(const method of ['updateMatrixWorld','updateWorldMatrix']){
    const scenes=[segmentedTree(api,'Object3D',2),segmentedTree(reference,'Object3D',2)],traces=[[],[]];
    for(const [index,scene]of scenes.entries()){
      const library=index===0?api:reference,{root,before,barrier}=scene,owner=root.updateMatrix,original=barrier[method];
      for(let i=0;i<20;i++){const child=new library.Object3D();child.position.x=i+10;root.add(child);}
      root.updateMatrix=function(){traces[index].push('owner');return owner.call(this);};
      barrier[method]=function(...args){
        traces[index].push(['hook',before[1].matrixWorld.elements.slice()]);return original.apply(this,args);
      };
      updateSubtree(root,method);
    }
    same(scenes[0].root,scenes[1].root);assert.deepEqual(traces[0],traces[1]);
    assert.deepEqual(api.diagnostics(scenes[0].root),{
      wasmCalls:1,objects:2,fallbackCalls:1,lastFailure:'KERNEL_EXECUTION_FAILED'});
  }
});

test('resident row reuse handles pivot removal, manual matrices and a growing then shrinking hierarchy',()=>{
  const {api}=native,actual=group(api),expected=group(reference);
  for(let frame=0;frame<4;frame++){
    for(const [root,types]of [[actual,api],[expected,reference]]){
      if(frame===1)root.children[0].add(...group(types,170).children.slice());
      if(frame===3)root.children[0].clear();
      const child=root.children[0];
      child.pivot=frame%2===0?new types.Vector3(5,-2,3):null;
      child.matrixAutoUpdate=frame!==2;
      child.matrixWorldAutoUpdate=frame!==1;
      fill(child.matrix,frame+3);fill(child.matrixWorld,frame+7);
      root.updateMatrixWorld(true);
    }
    same(actual,expected);
    assert.equal(api.diagnostics(actual).wasmCalls,frame+1);
  }
});
