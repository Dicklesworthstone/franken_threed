import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {before,test} from 'node:test';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {buildApplication} from './build_application.mjs';
import {specializeInstancedMatrixBase,specializeInstancedMatrixLoops} from './instanced_matrix_update_specialization.mjs';
import * as reference from '../../upstream/three.js/build/three.core.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
const html=fs.readFileSync(path.join(upstream,'examples/webgpu_performance_renderbundle.html'),'utf8');
const moduleSource=html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
let originalLoop;
walk.simple(acorn.parse(moduleSource,{ecmaVersion:'latest',sourceType:'module'}),{FunctionDeclaration(node){
  if(node.id.name==='animateMeshes'){
    const loop=node.body.body.filter(statement=>statement.type==='ForStatement')[1];
    originalLoop=moduleSource.slice(loop.start,loop.end);
  }
}});
assert.ok(originalLoop);
const original=new Function('instancedMesh','rotationSpeeds','rotationMatrix','instanceMatrix',originalLoop+
  '\ninstancedMesh.instanceMatrix.needsUpdate=true;');
const renamed=`for(let slot=0;slot<instances.count;++slot){turn.makeRotationFromEuler(speeds[slot]);
  instances.getMatrixAt(slot,temp);temp.premultiply(turn);instances.setMatrixAt(slot,temp);}`;
const reverse=new Function('instances','speeds','turn','temp',renamed);
const interleaved=(await fs.promises.readFile(path.join(upstream,'examples/webgl_buffergeometry_instancing_interleaved.html'),'utf8'))
  .match(/<script type="module">([\s\S]*?)<\/script>/)[1];
const sharedLoop=interleaved.match(/for \( let i = 0, il = instances;[\s\S]*?mesh\.instanceMatrix\.needsUpdate = true;/)[0];
const batchPages=['webgl','webgpu'].map(backend=>{
  const page=fs.readFileSync(path.join(upstream,'examples',backend+'_mesh_batch.html'),'utf8');
  const source=page.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
  let loop;
  walk.simple(acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'}),{ForStatement(node){
    const body=source.slice(node.start,node.end);
    if(body.includes('mesh.getMatrixAt('))loop=body;
  }});
  assert.ok(loop);
  return {backend,source,loop};
});
const batchCode=batchPages.map(({backend,loop})=>'export function '+backend+'(mesh,ids,matrix,loopNum){'+loop+'}').join('\n')+
  '\nexport function pre(mesh,ids,matrix,loopNum){'+batchPages[0].loop.replace('matrix.multiply','matrix.premultiply')+'}';
const batchReference=await import('data:text/javascript;base64,'+Buffer.from(batchCode).toString('base64'));
function sharedOriginal(mesh,instances,tmpM,currentM){
  for(let i=0,il=instances;i<il;i++){
    mesh.getMatrixAt(i,currentM);
    currentM.multiply(tmpM);
    mesh.setMatrixAt(i,currentM);
  }
  mesh.instanceMatrix.needsUpdate=true;
}
function sharedPre(mesh,frame,tmp){
  for(let slot=0;slot<mesh.count;++slot){
    mesh.getMatrixAt(slot,tmp);
    tmp.premultiply(frame);
    mesh.setMatrixAt(slot,tmp);
  }
}
const constructorsSource=`function selectedConstructors(trace){
  class Example{constructor(value=17){trace.push('construct');this.value=value;}}
  function argument(){trace.push('argument');return 23;}
  const first=new [Example][0]().value;
  const second=new [Example][0](argument()).value;
  const nested=new [[Example][0]][0](29).value;
  return [first,second,nested];
}`;
const sourceConstructors=new Function('return ('+constructorsSource+')')();
async function fixture(options={},escaped=false,extra=''){
  const entry='\0instance-update-fixture',plugin=marchingCubesRollupPlugin(options);
  let code='import * as T from '+JSON.stringify(path.join(upstream,'build/three.core.js'))+';export {T};\n'+
    'export {instancedMatrixUpdateDiagnostics as diagnostics} from '+JSON.stringify('\0f3d-instanced-matrix-update-adapter')+';\n'+
    'export {matrixMultiplyDiagnostics as multiplyDiagnostics} from '+JSON.stringify('\0f3d-matrix-multiply-adapter')+';\n';
  if(!options.enabledKernels?.has('instanceTranslationOnly'))code+=
    'export function speeds(count){const list=[];for(let i=0;i<count;i++)list.push(new T.Euler((i+1)/107,(i+2)/211,-(i+3)/307,["XYZ","YXZ","ZXY","ZYX","YZX","XZY"][i%6]));return list;}\n'+
    'export function update(instancedMesh,rotationSpeeds,rotationMatrix,instanceMatrix){'+originalLoop+'\ninstancedMesh.instanceMatrix.needsUpdate=true;}\n'+
    'export function shared(mesh,instances,tmpM,currentM){'+sharedLoop+'}\n'+
    'export '+sharedPre.toString()+'\n'+
    'export function reverse(instances,speeds,turn,temp){'+renamed+'}\nexport '+constructorsSource;
  code+=extra;
  if(escaped)code='export const __f3d_instance_update_try_l\\u006fop=17,__f3d_instance_update_arr\\u0061y=23;\n'+
    code.replaceAll('instancedMesh','__f3d_instance_update_inp\\u0075ts_0');
  const bundle=await rollup({input:entry,plugins:[{name:'instance-update-fixture',resolveId:id=>id===entry?id:null,
    load:id=>id===entry?code:null},plugin],onwarn(warning,warn){if(warning.code!=='CIRCULAR_DEPENDENCY')warn(warning);}});
  try{
    const result=await bundle.generate({format:'es'});
    return {api:await import('data:text/javascript;base64,'+Buffer.from(result.output[0].code).toString('base64')),
      report:plugin.api.getInstancedMatrixUpdatesReport()};
  }finally{await bundle.close();}
}
let compiled,limited;
before(async()=>{compiled=await fixture({maxMemoryPages:2});limited=await fixture({maxIterations:1});});
const makeSpeeds=(T,count)=>Array.from({length:count},(_,i)=>new T.Euler((i+1)/107,(i+2)/211,-(i+3)/307,
  ['XYZ','YXZ','ZXY','ZYX','YZX','XZY'][i%6]));
function state(T,speeds,count){
  const mesh=new T.InstancedMesh(new T.BufferGeometry(),new T.MeshBasicMaterial(),count),initial=new T.Matrix4();
  for(let i=0;i<count;i++){
    for(let j=0;j<16;j++)initial.elements[j]=(j%5===0?1:0)+(i+1)*(j+1)/200;
    mesh.setMatrixAt(i,initial);
  }
  return {mesh,speeds,rotation:new T.Matrix4(),scratch:new T.Matrix4()};
}
function pair(count=10,api=compiled.api){return {api,
  actual:state(api.T,api.speeds(count),count),expected:state(reference,makeSpeeds(reference,count),count)};}
const args=f=>[f.mesh,f.speeds,f.rotation,f.scratch];
function same(a,b){
  assert.deepEqual(a.mesh.instanceMatrix.array,b.mesh.instanceMatrix.array);
  assert.deepEqual(a.rotation.elements,b.rotation.elements);assert.deepEqual(a.scratch.elements,b.scratch.elements);
  assert.equal(a.mesh.instanceMatrix.version,b.mesh.instanceMatrix.version);
  assert.deepEqual(a.speeds.map(value=>value.toArray()),b.speeds.map(value=>value.toArray()));
}
function advance(f){f.api.update(...args(f.actual));original(...args(f.expected));same(f.actual,f.expected);}

test('unchanged H1 instance loop and renamed premultiply shape derive arithmetic from the pinned core',()=>{
  const source=fs.readFileSync(path.join(upstream,'build/three.core.js'),'utf8');
  assert.equal(specializeInstancedMatrixBase(source+'\n// modified').changed,false);
  assert.equal(specializeInstancedMatrixLoops(moduleSource,{runtimeModule:'./runtime.mjs'}).report.compiledLoops,1);
  assert.equal(compiled.report.compiledModules,1);assert.equal(compiled.report.compiledLoops,4);
  assert.equal(compiled.report.accelerationClaim,false);
  const kernel=compiled.report.modules.find(record=>record.kind==='pinned-instanced-matrix-kernel');
  assert.ok(kernel.wasmBytes>0);assert.deepEqual(kernel.retainedMath,['cos','sin']);
});

test('r186 interleaved loop keeps one shared matrix and 1023 full projective rows in two pages',()=>{
  const {report}=specializeInstancedMatrixLoops(interleaved,{runtimeModule:'./runtime.mjs'});
  assert.equal(report.compiledLoops,1);assert.equal(report.loops[0].mode,'shared');
  assert.deepEqual(report.loops[0].retainedMath,[]);
  const f=pair(1023),a=f.actual,b=f.expected;
  for(const side of [a,b]){
    side.mesh.count=9; // The cached source limit can differ from the current draw count.
    for(let i=0;i<16;i++)side.rotation.elements[i]=(i-3)/37;
    side.rotation.elements[7]=-0;
    Object.freeze(side.rotation.elements);
  }
  const scratch=a.scratch.elements,storage=a.mesh.instanceMatrix.array;
  f.api.shared(a.mesh,1023,a.rotation,a.scratch);
  sharedOriginal(b.mesh,1023,b.rotation,b.scratch);same(a,b);
  assert.equal(a.scratch.elements,scratch);assert.equal(a.mesh.instanceMatrix.array,storage);
  assert.equal(f.api.diagnostics(a.mesh).instances,1023);
  assert.equal(f.api.multiplyDiagnostics(a.scratch).wasmCalls,0);
  for(const side of [a,b])side.mesh.instanceMatrix.array=new Float64Array(side.mesh.instanceMatrix.array);
  f.api.sharedPre(a.mesh,a.rotation,a.scratch);
  sharedPre(b.mesh,b.rotation,b.scratch);same(a,b);
  assert.deepEqual(f.api.diagnostics(a.mesh),{wasmCalls:2,instances:1032,reusedRotations:0,fallbackCalls:0,lastFailure:null});
});

const dynamicPage=fs.readFileSync(path.join(upstream,'examples/webgl_instancing_dynamic.html'),'utf8')
  .match(/<script type="module">([\s\S]*?)<\/script>/)[1];
const dynamicLoop=dynamicPage.slice(dynamicPage.indexOf('for ( let i = 0; i < mesh.count;'),dynamicPage.indexOf('mesh.computeBoundingSphere();'));
const motion=`
export function animationData(){const seeds=[],animation={t:0};return {seeds,animation};}
export function tintData(current,next){return {bases:[],colors:[current,next]};}
export function translate(mesh,dummy,seeds,time,animation,baseColors,colors,color){
  const currentColorIndex=0,nextColorIndex=1,maxDistance=75;
  ${dynamicLoop}
}`;
const motionSource=await import('data:text/javascript;base64,'+Buffer.from(motion).toString('base64'));
let motionFixture;
// Ask for diagnostics only in this fixture. A diagnostic import in an
// ordinary application deliberately keeps the entire adapter reachable.
const motionApi=()=>motionFixture??=fixture({maxMemoryPages:2,enabledKernels:new Set([
  'matrixMultiplication','transformBatches','instancedMatrixUpdates','instanceTranslationOnly','instanceTint','eulerUpdates','eulerWitnessesOnly',
])},false,motion).then(({api,report})=>{
  assert.equal(report.compiledModules,0);
  return api;
});
function motionPair(api,count){
  return [[api,api.T],[motionSource,reference]].map(([mod,T])=>{
    const mesh=new T.InstancedMesh(new T.BufferGeometry(),new T.MeshBasicMaterial(),count);
    const dummy=new T.Object3D(),{seeds,animation}=mod.animationData();
    const {bases,colors}=mod.tintData(new T.Color(0xff00ff),new T.Color(0xffff00)),color=new T.Color();
    for(let i=0;i<count;i++){
      dummy.position.set(i%100-49.5,0,(i%97)-48);dummy.scale.set(1,2,1);dummy.updateMatrix();
      mesh.setMatrixAt(i,dummy.matrix);mesh.setColorAt(i,color);bases.push(0x102030+i);seeds.push(i/103);
    }
    dummy.matrixWorldNeedsUpdate=false;
    return {mesh,dummy,seeds,animation,bases,colors,color,run:time=>mod.translate(mesh,dummy,seeds,time,animation,bases,colors,color),
      state:()=>[mesh.instanceMatrix.array,mesh.instanceMatrix.version,mesh.instanceColor.array,mesh.instanceColor.version,
        dummy.position.toArray(),dummy.quaternion.toArray(),dummy.rotation.toArray(),dummy.scale.toArray(),
        dummy.matrix.elements,dummy.matrixWorldNeedsUpdate,color.toArray()]};
  });
}
test('H5 translation keeps its diagonal prefix during a tint and leaves final scratch to source',async()=>{
  const result=specializeInstancedMatrixLoops(dynamicPage,{runtimeModule:'./runtime.mjs'});
  assert.equal(result.report?.loops[0].mode,'translation');
  assert.equal(result.report.loops[0].fallback,'original-loop-from-first-unpublished-index');
  assert.equal(result.report.loops[0].retainedTint,'distance');
  const api=await motionApi();
  const [a,b]=motionPair(api,10000),matrix=a.dummy.matrix,storage=a.mesh.instanceMatrix.array;
  const stats=()=>api.diagnostics(a.mesh);
  for(const [time,t] of [[0,0],[2.5,0],[3,0.5],[4,0]]){
    a.animation.t=b.animation.t=t;
    a.run(time);b.run(time);assert.deepEqual(a.state(),b.state());
    assert.equal(a.dummy.matrix,matrix);assert.equal(a.mesh.instanceMatrix.array,storage);
  }
  assert.equal(stats().instances,4*9999);assert.equal(stats().wasmCalls,4);assert.equal(stats().fallbackCalls,0);
});

test('H5 resumes around sparse non-diagonal rows and rereads seeds, tint and count after source effects',async()=>{
  const api=await motionApi();
  for(const [mode,instances] of Object.entries({rotate:1021,seed:897,tint:897,throw:383,dense:383,
    reenter:897+2*255,shrink:383,replace:897,early:867})){
    const [a,b]=motionPair(api,1024),traces=[];
    for(const f of [a,b]){
      const trace=[],rows=f.mesh.instanceMatrix.array;
      traces.push(trace);f.animation.t=.7;
      if(mode==='rotate'||mode==='dense'){
        for(let i=384;i<1024;i+=mode==='dense'?1:1024)rows[i*16+1]=.125;
      }else{
        const array=mode==='tint'?f.bases:f.seeds,index=mode==='early'?0:384,value=array[index];
        Object.defineProperty(array,index,{get(){
          trace.push([f.dummy.matrixWorldNeedsUpdate,f.dummy.matrix.toArray(),f.color.toArray(),
            rows[383*16+13],rows[384*16+13],rows[385*16+13]]);
          if(mode==='throw')throw Error('at 384');
          if(mode==='reenter'){f.mesh.count=256;f.run(.3);}
          if(mode==='replace')f.mesh.instanceMatrix.array=rows.slice();
          f.mesh.count=mode==='shrink'?64:900;f.seeds[778]=-3;f.bases[821]=0x109982;
          f.animation.t=.4;
          return value;
        }});
      }
      if(mode==='throw')assert.throws(()=>f.run(.75),/at 384/);
      else f.run(.75);
    }
    assert.deepEqual(traces[0],traces[1],mode);
    if(mode==='reenter')assert.equal(traces[0].length,2,'H5 reads the same seed on both sides of the multiplication');
    assert.deepEqual(a.state(),b.state(),mode);
    const stats=api.diagnostics(a.mesh);
    assert.equal(stats.instances,instances,mode);
    assert.ok(stats.fallbackCalls<=1+Math.ceil((1024-384)/32),mode);
  }
});

test('distance tint uses unrounded coordinates and reads the live palette on every call',async()=>{
  const api=await motionApi(),[a,b]=motionPair(api,4);
  const y=Math.abs(Math.sin(1.5));
  assert.ok(y<Math.fround(y));
  for(const f of [a,b]){
    f.mesh.instanceMatrix.array[12]=f.mesh.instanceMatrix.array[14]=0;
    f.animation.t=y/75;
    f.run(.75);
    assert.ok(f.mesh.instanceColor.array[1]>0);
    f.colors.reverse();f.bases[0]=0xffffff;
    f.run(.75);
    assert.equal(f.mesh.instanceColor.array[1],0);
  }
  assert.deepEqual(a.state(),b.state());
  assert.equal(api.diagnostics(a.mesh).instances,6);
});

test('a tint accessor, override, aliased upload, or late exception keeps all preceding source effects',async()=>{
  const api=await motionApi();
  for(const change of [
    f=>{f.mesh.instanceColor.array=f.mesh.instanceMatrix.array.subarray(8,32);},
    f=>{const set=f.mesh.setColorAt;f.mesh.setColorAt=function(i,c){f.seeds[6]+=1;return set.call(this,i,c);};},
    f=>{const set=f.color.setHex;f.color.setHex=function(hex){f.seeds[6]+=1;return set.call(this,hex);};},
    f=>{Object.defineProperty(f.colors[1],'r',{get(){f.seeds[6]+=1;return 1;}});},
    f=>{Object.defineProperty(f.bases,6,{get(){throw Error('late tint');}});},
  ]){
    const [a,b]=motionPair(api,8);
    for(const f of [a,b]){
      f.animation.t=1;f.run(0);change(f);
      try{f.run(2.5);}catch(error){assert.match(error.message,/late tint/);f.threw=true;}
    }
    assert.equal(a.threw,b.threw);assert.deepEqual(a.state(),b.state());assert.deepEqual(a.seeds,b.seeds);
    assert.equal(api.diagnostics(a.mesh).instances,7);assert.equal(api.diagnostics(a.mesh).fallbackCalls,1);
  }
});

test('a change in the working color conversion cannot observe future instance rows',async()=>{
  const api=await motionApi(),[a,b]=motionPair(api,8);
  for(const [f,T] of [[a,api.T],[b,reference]]){
    const management=T.ColorManagement,convert=management.convert;
    f.animation.t=1;f.run(0);
    management.convert=function(...args){f.seeds[7]+=f.mesh.instanceMatrix.array[6*16+13];return convert.apply(this,args);};
    try{f.run(.75);}finally{management.convert=convert;}
  }
  assert.deepEqual(a.state(),b.state());assert.deepEqual(a.seeds,b.seeds);
  assert.equal(api.diagnostics(a.mesh).lastFailure,'INSTANCE_TINT_GUARD');
});

test('translation keeps prior scratch writes visible to the last seed getter and preserves its exception',async()=>{
  const api=await motionApi(),pair=motionPair(api,7);
  for(const f of pair){
    const trace=[];
    Object.defineProperty(f.seeds,6,{get(){
      trace.push([f.dummy.matrixWorldNeedsUpdate,f.mesh.instanceMatrix.array[13]]);
      throw new Error('last seed');
    }});
    assert.throws(()=>f.run(0.75),/last seed/);
    assert.deepEqual(trace,[[true,Math.fround(Math.abs(Math.sin(1.5)))]]);
    assert.equal(f.mesh.instanceMatrix.version,0);
  }
  assert.deepEqual(pair[0].state(),pair[1].state());
  assert.equal(api.diagnostics(pair[0].mesh).instances,0);
});

test('translation rechecks callback identity, storage, pivots and signed diagonal rows before publishing',async()=>{
  const api=await motionApi();
  for(const change of [
    f=>{f.mesh.instanceMatrix.array[16*6+5]=-2;},
    f=>{f.mesh.instanceMatrix.array[16*5+2]=-0;},
    f=>{f.mesh.instanceMatrix.array[16*7+10]=0;},
    f=>{f.mesh.instanceMatrix.array=new Float64Array(f.mesh.instanceMatrix.array);},
    (f,T)=>{f.dummy.pivot=new T.Vector3(2,1,4);},
    f=>{const q=f.dummy.quaternion,original=q._onChangeCallback;
      q._onChange(()=>{f.seeds[6]+=1;original();});},
    f=>{Object.defineProperty(f.animation,'t',{get(){f.seeds[4]+=2;return 0;}});},
  ]){
    const [a,b]=motionPair(api,8);
    a.run(0.25);b.run(0.25);change(a,api.T);change(b,reference);
    a.run(1.75);b.run(1.75);
    assert.deepEqual(a.state(),b.state());assert.deepEqual(a.seeds,b.seeds);
    assert.equal(api.diagnostics(a.mesh).instances,7);assert.equal(api.diagnostics(a.mesh).fallbackCalls,1);
  }
});

test('translation compiles renamed numeric expressions but refuses effectful inputs and shadowed math',async()=>{
  const renamed=motion.replaceAll('dummy','scratch').replaceAll('seeds','keys')
    .replace('return {keys,animation}', 'return {seeds:keys,animation}')
    .replace('position.y = Math.abs( Math.sin( ( time + keys[ i ] ) * 2 + keys[ i ] ) )','position.z = keys[i] / time');
  const match=code=>specializeInstancedMatrixLoops(code,{runtimeModule:'./runtime.mjs'});
  assert.equal(match(renamed).report.loops[0].axis,'z');
  for(const change of [motion.replace('f <=','f <'),motion.replace('nextColor );','currentColor );'),
    motion.replace('mesh.setColorAt( i, color );','notify(); mesh.setColorAt( i, color );'),
    motion.replace('const f =','const f = log() +'),motion.replace('baseColors[ i ]','baseColors[ i+1 ]')])
    assert.equal(match(change).report.loops[0].retainedTint,undefined);
  for(const code of ['const Math=other;'+motion,motion.replace('seeds[ i ]','nextSeed()'),
    motion.replace('dummy.updateMatrix();','notify(dummy);dummy.updateMatrix();'),
    motion.replace('animation.t > 0','animation.t++ > 0'),motion.replace('dummy.scale','mesh.scale')])
    assert.equal(match(code).changed,false);
  const {api}=await fixture({maxIterations:4},false,renamed);
  for(const count of [4,5]){
    const [a]=motionPair(api,count);
    a.run(0.125);
    for(let i=0;i<count;i++)assert.equal(a.mesh.instanceMatrix.array[16*i+14],Math.fround(a.seeds[i]/0.125));
    assert.equal(api.diagnostics(a.mesh).instances,count===4?3:0);
  }
});

test('the complete r186 interleaved frame fits bounded windows and requests one upload',()=>{
  const count=Number(interleaved.match(/const instances = (\d+);/)[1]);
  assert.equal(count,5000);
  const f=pair(count),a=f.actual,b=f.expected;
  for(const side of [a,b]){
    side.mesh.count=7;
    const attribute=side.mesh.instanceMatrix,backing=new Float32Array(count*16+2).fill(-19);
    backing.set(attribute.array,1);attribute.array=backing.subarray(1,-1);
    side.rotation.makeRotationY(.137);
  }
  const storage=a.mesh.instanceMatrix.array,version=a.mesh.instanceMatrix.version;
  f.api.shared(a.mesh,count,a.rotation,a.scratch);
  sharedOriginal(b.mesh,count,b.rotation,b.scratch);same(a,b);
  assert.equal(a.mesh.instanceMatrix.array,storage);
  assert.equal(a.mesh.instanceMatrix.version,version+1);
  assert.equal(new Float32Array(storage.buffer)[0],-19);
  assert.equal(new Float32Array(storage.buffer).at(-1),-19);
  assert.deepEqual(f.api.diagnostics(a.mesh),{wasmCalls:5,instances:count,reusedRotations:0,fallbackCalls:0,lastFailure:null});
  assert.equal(f.api.multiplyDiagnostics(a.scratch).wasmCalls,0);
});

test('split Euler premultiply preserves the final full-precision row and invalidates resident keys',()=>{
  const f=pair(1261),a=f.actual,b=f.expected;
  for(const side of [a,b]){
    side.mesh.instanceMatrix.array=new Float64Array(side.mesh.instanceMatrix.array);
    side.mesh.count=630;
  }
  advance(f);advance(f);
  const before=f.api.diagnostics(a.mesh);
  for(const side of [a,b]){
    side.mesh.count=1261;
    side.speeds[630].x=-0;side.speeds[1259].y=Infinity;
  }
  f.api.reverse(...args(a));reverse(...args(b));same(a,b);
  assert.equal(f.api.diagnostics(a.mesh).wasmCalls,before.wasmCalls+3);
  a.mesh.count=b.mesh.count=630;
  advance(f);
  assert.equal(f.api.diagnostics(a.mesh).reusedRotations,before.reusedRotations);
  advance(f);
  assert.equal(f.api.diagnostics(a.mesh).reusedRotations,before.reusedRotations+630);
});

test('split updates recheck live storage size, precision and Euler prototypes each frame',()=>{
  const f=pair(639),a=f.actual,b=f.expected;
  for(const Type of [Float32Array,Float64Array]){
    for(const side of [a,b])side.mesh.instanceMatrix.array=new Type(side.mesh.instanceMatrix.array);
    const storage=a.mesh.instanceMatrix.array;
    for(const count of [631,639,639,632]){
      for(const side of [a,b]){
        side.mesh.count=count;
        side.speeds[count-1].y-=.125;
      }
      advance(f);
      assert.equal(a.mesh.instanceMatrix.array,storage);
    }
  }
  assert.equal(f.api.diagnostics(a.mesh).wasmCalls,16);
  const prototypes=[f.api.T.Euler.prototype,reference.Euler.prototype],calls=[0,0];
  const descriptors=prototypes.map(proto=>Object.getOwnPropertyDescriptor(proto,'order'));
  try{
    prototypes.forEach((proto,i)=>Object.defineProperty(proto,'order',{...descriptors[i],get(){
      calls[i]++;return descriptors[i].get.call(this);
    }}));
    advance(f);
    assert.ok(calls[0]>=632);assert.equal(calls[0],calls[1]);
    assert.equal(f.api.diagnostics(a.mesh).wasmCalls,16);
  }finally{
    prototypes.forEach((proto,i)=>Object.defineProperty(proto,'order',descriptors[i]));
  }
  advance(f);
  assert.equal(f.api.diagnostics(a.mesh).wasmCalls,18);
});

test('a late Euler accessor observes exactly one source prefix after a speculative window',()=>{
  const f=pair(633),a=f.actual,b=f.expected,traces=[[],[]];
  advance(f);
  for(const [index,side] of [a,b].entries()){
    Object.defineProperty(side.speeds,631,{get(){
      traces[index].push([side.mesh.instanceMatrix.array[0],side.mesh.instanceMatrix.array[630*16],side.scratch.elements[0]]);
      throw new Error('stop at 631');
    }});
  }
  assert.throws(()=>f.api.update(...args(a)),/stop at 631/);
  assert.throws(()=>original(...args(b)),/stop at 631/);
  assert.equal(traces[0].length,1);assert.deepEqual(traces[0],traces[1]);
  assert.deepEqual(a.mesh.instanceMatrix.array,b.mesh.instanceMatrix.array);
  assert.deepEqual(a.scratch.elements,b.scratch.elements);assert.deepEqual(a.rotation.elements,b.rotation.elements);
  assert.equal(a.mesh.instanceMatrix.version,b.mesh.instanceMatrix.version);
  assert.deepEqual(f.api.diagnostics(a.mesh),{wasmCalls:3,instances:633,reusedRotations:0,
    fallbackCalls:1,lastFailure:'INSTANCE_MATRIX_GUARD'});
});

test('windowing cannot multiply the source iteration budget',async()=>{
  const {api}=await fixture({maxMemoryPages:1,maxIterations:511});
  const f=pair(512,api),a=f.actual,b=f.expected;
  a.rotation.makeTranslation(.5,1,2);b.rotation.makeTranslation(.5,1,2);
  api.shared(a.mesh,512,a.rotation,a.scratch);sharedOriginal(b.mesh,512,b.rotation,b.scratch);same(a,b);
  advance(f);
  assert.deepEqual(api.diagnostics(a.mesh),{wasmCalls:0,instances:0,reusedRotations:0,
    fallbackCalls:2,lastFailure:'INSTANCE_MATRIX_ITERATION_LIMIT'});
});

test('both pinned mesh_batch pages select indexed matrix updates from source syntax',()=>{
  for(const {backend,source} of batchPages){
    const {report}=specializeInstancedMatrixLoops(source,{runtimeModule:'./runtime.mjs'});
    assert.equal(report?.compiledLoops,1,backend);
    assert.equal(report.loops[0].mode,'indexed');
    assert.deepEqual(report.loops[0].retainedMath,[]);
  }
  for(const changed of [batchCode.replaceAll('ids[ i ]','ids[ i + 1 ]'),
    batchCode.replaceAll('mesh.setMatrixAt( id','mesh.setMatrixAt( i'),
    batchCode.replaceAll('mesh.getMatrixAt','observe();mesh.getMatrixAt')])
    assert.equal(specializeInstancedMatrixLoops(changed,{runtimeModule:'./runtime.mjs'}).changed,false);
});

async function indexedFixture(entryPoint){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-indexed-')),entry=path.join(root,'entry.mjs'),out=path.join(root,'out');
  fs.writeFileSync(entry,`import {BatchedMesh,MeshBasicMaterial,BoxGeometry,Matrix4} from '${entryPoint}';
    export const T={BatchedMesh,MeshBasicMaterial,BoxGeometry,Matrix4};
    export {instancedMatrixUpdateDiagnostics as diagnostics} from "\\0f3d-instanced-matrix-update-adapter";
    export {matrixMultiplyDiagnostics as multiplyDiagnostics} from "\\0f3d-matrix-multiply-adapter";
    export function list(){return [];}
    ${batchCode}`);
  const built=await buildApplication(entry,out,{specializeNumeric:{maxMemoryPages:1},packageRootUrl:pathToFileURL(upstream).href});
  return {api:await import(pathToFileURL(path.join(out,built.entryFiles[0])).href),
    report:built.numericSpecialization.libraryKernels.instancedMatrixUpdates};
}
function batchState(T,count,list=()=>[]){
  const mesh=new T.BatchedMesh(count+1,24,36,new T.MeshBasicMaterial()),ids=list(),matrix=new T.Matrix4();
  const geometry=mesh.addGeometry(new T.BoxGeometry()),factors=mesh.userData.rotationSpeeds=list();
  for(let i=0;i<=count;i++){
    const id=mesh.addInstance(geometry);
    mesh.setMatrixAt(id,matrix.makeTranslation(1+i/71,-i,2));
    if(i===1)continue;
    ids.unshift(id);
    const factor=new T.Matrix4().makeRotationX((i+1)/19);
    factor.elements[7]=i/113;factor.elements[12]=-3;
    factors.push(factor);
  }
  mesh.deleteInstance(1);
  return {mesh,ids,matrix,geometry,factors,texture:mesh._matricesTexture};
}
function sameBatch(a,b){
  assert.deepEqual(a.texture.image.data,b.texture.image.data);
  assert.equal(a.texture.version,b.texture.version);
  assert.equal(a.texture.source.version,b.texture.source.version);
  assert.deepEqual(a.matrix.elements,b.matrix.elements);
}
test('indexed r186 updates preserve sparse IDs, reassigned slots, texture versions and final scratch across pages',async()=>{
  const {api,report}=await indexedFixture('three/webgpu'),a=batchState(api.T,513,api.list),b=batchState(reference,513);
  const storage=a.texture.image.data,elements=a.matrix.elements;
  assert.equal(report.modules.find(module=>module.kind==='pinned-instanced-matrix-kernel').indexedMatrixLayout.bytesPerInstance,256);
  for(const name of ['webgl','webgpu','pre']){
    if(name==='webgpu')for(const side of [a,b]){
      const id=side.mesh.addInstance(side.geometry);assert.equal(id,1);
      side.ids[256]=id;side.factors[512].elements[3]=.125;
    }
    const version=a.texture.version,sourceVersion=a.texture.source.version;
    api[name](a.mesh,a.ids,a.matrix,513);batchReference[name](b.mesh,b.ids,b.matrix,513);
    sameBatch(a,b);
    assert.equal(a.texture.image.data,storage);assert.equal(a.matrix.elements,elements);
    assert.equal(a.texture.version,version+513);assert.equal(a.texture.source.version,sourceVersion+513);
  }
  assert.deepEqual(api.diagnostics(a.mesh),{wasmCalls:9,instances:1539,reusedRotations:0,fallbackCalls:0,lastFailure:null});
  assert.equal(api.multiplyDiagnostics(a.matrix).wasmCalls,0);
});

test('indexed refusals retain source observations, duplicate dependencies and deleted-slot partial effects',async()=>{
  const {api}=await indexedFixture('three');
  for(const mode of ['duplicate','deleted','alias','accessor','proxy','image','override','upload']){
    const a=batchState(api.T,258,api.list),b=batchState(reference,258),traces=[[],[]];
    for(const [which,side] of [a,b].entries()){
      const {mesh,ids,matrix,factors,texture}=side,trace=traces[which];
      if(mode==='duplicate')ids[257]=ids[0];
      if(mode==='deleted')ids[257]=1;
      if(mode==='alias')factors[257]=matrix;
      if(mode==='accessor')Object.defineProperty(ids,257,{get(){trace.push(texture.version);return 0;}});
      if(mode==='proxy')mesh.userData.rotationSpeeds=new Proxy(factors,{
        get(target,key){trace.push(key);return target[key];},
        getOwnPropertyDescriptor(){assert.fail('speculative proxy probe');},
      });
      if(mode==='image')texture.image=new Proxy(texture.image,{
        get(target,key){trace.push(key);return target[key];},
        getOwnPropertyDescriptor(){assert.fail('speculative image probe');},
      });
      if(mode==='override'){
        const set=mesh.setMatrixAt;
        mesh.setMatrixAt=function(id,m){trace.push([id,texture.version,m.elements[0]]);return set.call(this,id,m);};
      }
      if(mode==='upload')Object.defineProperty(texture.source,'needsUpdate',{set(value){trace.push([value,texture.version]);}});
      const run=()=>[api,batchReference][which].webgl(mesh,ids,matrix,258);
      if(mode==='deleted')assert.throws(run,/Invalid instanceId 1/);else run();
    }
    sameBatch(a,b);assert.deepEqual(traces[0],traces[1],mode);
    assert.equal(api.diagnostics(a.mesh).fallbackCalls,1,mode);
    assert.equal(api.diagnostics(a.mesh).instances,0,mode);
  }
});

test('switching layouts with equal byte lengths invalidates cached Euler coefficients',()=>{
  const f=pair(12),a=f.actual,b=f.expected;
  a.mesh.count=b.mesh.count=8;
  advance(f);advance(f);
  assert.equal(f.api.diagnostics(a.mesh).reusedRotations,8);
  // 8 Euler rows and 12 shared rows plus their factor both use 208 doubles.
  f.api.shared(a.mesh,12,a.rotation,a.scratch);sharedOriginal(b.mesh,12,b.rotation,b.scratch);same(a,b);
  advance(f);
  assert.equal(f.api.diagnostics(a.mesh).reusedRotations,8);
  assert.equal(f.api.diagnostics(a.mesh).wasmCalls,4);
});

test('shared updates preserve empty loops, aliases, partial effects and failed kernel fallback',()=>{
  for(const mode of ['empty','alias','throw','budget']){
    const f=pair(5,mode==='budget'?limited.api:compiled.api),a=f.actual,b=f.expected;
    function run(side,update){
      const calls=[];
      if(mode==='alias')side.scratch.elements=side.rotation.elements;
      if(mode==='throw'){
        const write=side.mesh.setMatrixAt;
        side.mesh.setMatrixAt=function(i,m){
          calls.push(i);if(i===2)throw new Error('stop');
          return write.call(this,i,m);
        };
      }
      const invoke=()=>update(side.mesh,mode==='empty'?0:5,side.rotation,side.scratch);
      if(mode==='throw')assert.throws(invoke,/stop/);else invoke();
      return calls;
    }
    assert.deepEqual(run(a,f.api.shared),run(b,sharedOriginal));same(a,b);
    const stats=f.api.diagnostics(a.mesh);
    assert.equal(stats.wasmCalls,0);assert.equal(stats.fallbackCalls,mode==='empty'?0:1);
  }
});

test('explicit limits ignore mesh.count and a live count getter runs only at source comparisons',()=>{
  const f=pair(5),a=f.actual,b=f.expected;
  for(const side of [a,b]){
    side.reads=0;
    Object.defineProperty(side.mesh,'count',{get(){return ++side.reads<=2?5:2;}});
    side.rotation.makeTranslation(1,2,3);
  }
  f.api.shared(a.mesh,5,a.rotation,a.scratch);
  sharedOriginal(b.mesh,5,b.rotation,b.scratch);same(a,b);
  assert.equal(a.reads,0);assert.equal(f.api.diagnostics(a.mesh).wasmCalls,1);
  f.api.sharedPre(a.mesh,a.rotation,a.scratch);
  sharedPre(b.mesh,b.rotation,b.scratch);same(a,b);
  assert.equal(a.reads,3);assert.equal(a.reads,b.reads);
  assert.equal(f.api.diagnostics(a.mesh).fallbackCalls,1);
});

test('shared loop capture refuses side effects, rebound index names and extra statements',()=>{
  const wrap=loop=>'function frame(mesh,instances,tmpM,currentM){'+loop+'}';
  for(const source of [sharedLoop,wrap(sharedLoop.replace('il = instances','il = next()')),
    wrap(sharedLoop.replace('il = instances','il = il')),wrap(sharedLoop.replace('tmpM','il')),
    wrap(sharedLoop.replace('currentM.multiply','observe();currentM.multiply'))])
    assert.equal(specializeInstancedMatrixLoops(source,{runtimeModule:'./runtime.mjs'}).changed,false);
});

test('the H1 update uses one transaction, preserves every instance, final scratch state, identities and upload version',()=>{
  const f=pair(),a=f.actual,identity=[a.mesh.instanceMatrix,a.mesh.instanceMatrix.array,a.rotation,a.rotation.elements,a.scratch,a.scratch.elements];
  for(let i=0;i<5;i++){
    advance(f);assert.deepEqual(f.api.diagnostics(a.mesh),{wasmCalls:i+1,instances:(i+1)*10,reusedRotations:i*10,fallbackCalls:0,lastFailure:null});
  }
  assert.deepEqual([a.mesh.instanceMatrix,a.mesh.instanceMatrix.array,a.rotation,a.rotation.elements,a.scratch,a.scratch.elements],identity);
  assert.equal(f.api.multiplyDiagnostics(a.scratch).wasmCalls,0,'no per-instance multiply bridge crossings');
});

test('escaped instance loop imports and capture names remain distinct on Wasm and source paths',async()=>{
  const {api}=await fixture({},true),f=pair(6,api);
  assert.equal(api.__f3d_instance_update_try_loop,17);
  assert.equal(api.__f3d_instance_update_array,23);
  advance(f);
  assert.equal(api.diagnostics(f.actual.mesh).wasmCalls,1);
  for(const side of [f.actual,f.expected])side.speeds=side.speeds.slice();
  advance(f);
  assert.equal(api.diagnostics(f.actual.mesh).fallbackCalls,1);
});

test('630 projective matrices fit two pages with cached and changed Euler rotations',()=>{
  const kernel=compiled.report.modules.find(record=>record.kind==='pinned-instanced-matrix-kernel');
  assert.equal(kernel.bytesPerInstance,208);
  const f=pair(630);
  for(const side of [f.actual,f.expected]){
    side.mesh.instanceMatrix.array=new Float64Array(side.mesh.instanceMatrix.array);
    side.mesh.instanceMatrix.array[3]=-0;
    side.mesh.instanceMatrix.array[16+12]=Infinity;
    side.mesh.instanceMatrix.array[2*16+15]=-Infinity;
  }
  advance(f);advance(f);
  assert.equal(f.api.diagnostics(f.actual.mesh).reusedRotations,630);
  for(const side of [f.actual,f.expected]){
    side.speeds[629].order='XYZ';side.speeds[629].set(-0,0,-0);
    // All sixteen public scratch cells are observed, including the seven
    // homogeneous constants omitted from each packed row.
    side.rotation.elements.fill(NaN);side.scratch.elements.fill(NaN);
  }
  f.api.reverse(...args(f.actual));reverse(...args(f.expected));same(f.actual,f.expected);
  assert.deepEqual(f.api.diagnostics(f.actual.mesh),{
    wasmCalls:3,instances:1890,reusedRotations:1259,fallbackCalls:0,lastFailure:null,
  });
});

test('literal allocation witnesses preserve new-expression precedence for array-selected constructors',()=>{
  const trace=[],sourceTrace=[];
  assert.deepEqual(compiled.api.selectedConstructors(trace),sourceConstructors(sourceTrace));
  assert.deepEqual(compiled.api.selectedConstructors([]),[17,23,29]);assert.deepEqual(trace,sourceTrace);
});

test('cached rotations follow live speed values, signed zero, Euler order and source-visible edits',()=>{
  const f=pair(9),last=8;
  for(const side of [f.actual,f.expected])side.speeds[last].x=0;
  advance(f);
  for(const side of [f.actual,f.expected]){
    side.speeds[1].order='YZX';
    side.speeds[3].z+=1;
    side.speeds[last].x=-0;
    side.mesh.instanceMatrix.array[0]=123.5;
    side.rotation.elements.fill(17);
    side.scratch.elements.fill(-42);
  }
  advance(f);
  assert.equal(f.api.diagnostics(f.actual.mesh).reusedRotations,6);
  // An observed speed makes the entire source loop run. The earlier dirty
  // key must not survive this failed preparation with its old matrix.
  for(const side of [f.actual,f.expected]){
    side.speeds[0].x+=.25;
    Object.defineProperty(side.speeds[5],'x',{get(){return this._x;},configurable:true});
  }
  advance(f);
  for(const side of [f.actual,f.expected])delete side.speeds[5].x;
  advance(f);
  assert.equal(f.api.diagnostics(f.actual.mesh).reusedRotations,6);
  f.api.reverse(...args(f.actual));reverse(...args(f.expected));same(f.actual,f.expected);
  assert.equal(f.api.diagnostics(f.actual.mesh).reusedRotations,15);
});

test('all Euler orders, projective matrices, premultiply and Float64 instance storage retain Number results',()=>{
  const f=pair(30);
  for(const side of [f.actual,f.expected])side.mesh.instanceMatrix.array=new Float64Array(side.mesh.instanceMatrix.array);
  for(let i=0;i<4;i++){f.api.reverse(...args(f.actual));reverse(...args(f.expected));same(f.actual,f.expected);}
  assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,4);
  for(const side of [f.actual,f.expected]){
    side.speeds[0]._x=-0;side.speeds[1]._y=NaN;side.speeds[2]._z=Infinity;
    side.mesh.instanceMatrix.array[50]=-Infinity;
  }
  advance(f);assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,5);
});

test('current counts and Euler values are recaptured while zero iterations preserve both scratch matrices',()=>{
  const f=pair(12);
  for(const count of [3,0,12,7]){
    for(const side of [f.actual,f.expected]){side.mesh.count=count;side.speeds[0].x+=.125;}
    advance(f);
  }
  assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,3);assert.equal(f.api.diagnostics(f.actual.mesh).instances,22);
});

test('resident rotations survive mesh switches and are rebuilt when the Wasm row layout changes',()=>{
  const a=pair(17),b=pair(17),large=pair(317);
  advance(a);
  for(const side of [b.actual,b.expected])side.mesh.instanceMatrix.array[4]=19.75;
  advance(b);
  assert.equal(b.api.diagnostics(b.actual.mesh).reusedRotations,17);
  // A 317-row kernel spans more than one Wasm page. Returning to the
  // previous row count must not revive keys for overwritten/detached rows.
  advance(large);
  advance(b);
  assert.equal(b.api.diagnostics(b.actual.mesh).reusedRotations,17);
  advance(b);
  assert.equal(b.api.diagnostics(b.actual.mesh).reusedRotations,34);
});

test('unknown arrays, proxy wrappers and getters retain exactly the source observations',()=>{
  for(const mode of ['mesh','speeds','speed','component','slot','count']){
    const f=pair(4),traces=[[],[]];
    for(const [which,side]of [f.actual,f.expected].entries()){
      const wrap=object=>new Proxy(object,{get(target,key,receiver){traces[which].push(String(key));return Reflect.get(target,key,receiver);},
        getOwnPropertyDescriptor(){assert.fail('guard inspected a proxy');}});
      if(mode==='mesh')side.mesh=wrap(side.mesh);
      if(mode==='speeds')side.speeds=wrap(side.speeds);
      if(mode==='speed')side.speeds[1]=wrap(side.speeds[1]);
      if(mode==='component')Object.defineProperty(side.speeds[1],'x',{get(){traces[which].push('x');return .25;}});
      if(mode==='slot'){const speed=side.speeds[1];Object.defineProperty(side.speeds,1,{get(){traces[which].push('slot');return speed;}});}
      if(mode==='count')Object.defineProperty(side.mesh,'count',{get(){traces[which].push('count');return 4;}});
    }
    f.api.update(...args(f.actual));original(...args(f.expected));
    assert.deepEqual(traces[0],traces[1]);same(f.actual,f.expected);
  }
  const f=pair();f.actual.speeds=[...f.actual.speeds];advance(f);
  assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,0);
});

test('overridden methods retain callback order, reentry and source intermediate instance writes',()=>{
  const f=pair(4),traces=[[],[]];
  for(const [which,side]of [f.actual,f.expected].entries()){
    const originalSet=side.mesh.setMatrixAt;let inside=false;
    side.mesh.setMatrixAt=function(index,matrix){
      traces[which].push([index,this.instanceMatrix.array[0],matrix.elements[0]]);
      const result=originalSet.call(this,index,matrix);
      if(index===0&&!inside){inside=true;const count=this.count;this.count=1;
        (which===0?f.api.update:original)(...args(side));this.count=count;inside=false;}
      return result;
    };
  }
  advance(f);assert.deepEqual(traces[0],traces[1]);assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,0);
});

test('aliased scratch objects or elements keep the original matrix read/write order',()=>{
  for(const alias of ['object','elements']){
    const f=pair(4);
    for(const side of [f.actual,f.expected]){
      if(alias==='object')side.rotation=side.scratch;else side.rotation.elements=side.scratch.elements;
    }
    advance(f);assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,0);
  }
});

test('invalid later input and nonwritable scratch cells retain source partial updates and errors',()=>{
  for(const mode of ['missing-speed','nonwritable','accessor-error']){
    const f=pair(4);
    for(const side of [f.actual,f.expected]){
      if(mode==='missing-speed')side.speeds.length=2;
      if(mode==='nonwritable')Object.defineProperty(side.rotation.elements,8,{writable:false});
      if(mode==='accessor-error')Object.defineProperty(side.speeds[2],'x',{get(){throw new Error('authored read error');}});
    }
    assert.throws(()=>f.api.update(...args(f.actual)));assert.throws(()=>original(...args(f.expected)));
    assert.deepEqual(f.actual.mesh.instanceMatrix.array,f.expected.mesh.instanceMatrix.array);
    assert.deepEqual(f.actual.scratch.elements,f.expected.scratch.elements);assert.deepEqual(f.actual.rotation.elements,f.expected.rotation.elements);
    assert.equal(f.actual.mesh.instanceMatrix.version,f.expected.mesh.instanceMatrix.version);
    assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,0);
  }
});

test('native budget failures fall back once without publishing speculative output',()=>{
  const f=pair(4,limited.api);advance(f);
  assert.equal(f.api.diagnostics(f.actual.mesh).wasmCalls,0);assert.equal(f.api.diagnostics(f.actual.mesh).fallbackCalls,1);
  assert.equal(f.api.diagnostics(f.actual.mesh).lastFailure,'KERNEL_EXECUTION_FAILED');
});

test('unproved method sequences, escaping induction variables and global captures keep source loops',()=>{
  const wrap=body=>'function update(instancedMesh,rotationSpeeds,rotationMatrix,instanceMatrix){'+body+'}';
  for(const code of [originalLoop,wrap(originalLoop.replace('let i = 0','var i = 0')),
    wrap(originalLoop.replace('instanceMatrix.multiply( rotationMatrix );','observe(instanceMatrix);')),
    wrap(originalLoop.replace('i ++','i += 2')),wrap(originalLoop)+'\neval(source);'])
    assert.equal(specializeInstancedMatrixLoops(code,{runtimeModule:'./runtime.mjs'}).changed,false);
});
