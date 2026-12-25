import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {before,test} from 'node:test';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {specializeEulerUpdateBase,eulerUpdateSourceRole,specializeEulerUpdateLoops} from './euler_update_specialization.mjs';
import {specializeInstancedMatrixLoops} from './instanced_matrix_update_specialization.mjs';
import {analyzeModuleAst} from './ast_analyzer.mjs';
import {buildApplication} from './build_application.mjs';
import * as reference from '../../upstream/three.js/src/Three.Core.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
const source=name=>fs.readFileSync(path.join(upstream,'src',name),'utf8');
const loop=`for(let i=0;i<group.children.length;i++){
  const child=group.children[i];const speed=child.userData.speed;
  child.rotation.set(child.rotation.x+speed.x,child.rotation.y+speed.y,child.rotation.z+speed.z);
}`;
const updateReference=new Function('group',loop);
test('velocity assignments report only the written axes and reject dependent updates',()=>{
  const wrap=body=>'function step(root,api,dt){for(let i=0;i<api.count;i++){const item=root.children[i];'+
    'const speed=item.userData.velocity;'+body+'}}';
  const code=wrap('item.rotation.z-=dt*speed.x;item.rotation["x"]+=speed.y/dt;');
  const facts=analyzeModuleAst(code,'file:///step.js');
  assert.deepEqual(facts.updateCandidates.map(c=>[c.inputs,c.writes]),[
    [['root','dt','api'],['rotation.x','rotation.z','quaternion']]]);
  const [plan]=specializeEulerUpdateLoops(code,{runtimeModule:'host'}).report.loops;
  assert.deepEqual(plan.operations,[0,1,0,1,1,4,2,0,1]);
  assert.deepEqual(plan.scales,['divide','none','premultiply']);
  for(const body of ['item.rotation.x+=speed.x;item.rotation.x-=speed.z;',
    'item.rotation.y+=speed.x;item.rotation.z+=item.rotation.y;',
    'item.rotation.y+=speed.y;observe(item);','item.rotation.y+=speed.z*i;',
    'item.rotation.x+=speed.x;item.rotation.z+=other.y;',
    'item.rotation.set(item.rotation.x+speed.x,item.rotation.y+speed.y,item.rotation.z+speed.z);observe(item);']){
    assert.equal(specializeEulerUpdateLoops(wrap(body),{runtimeModule:'host'}).changed,false,body);
    assert.deepEqual(analyzeModuleAst(wrap(body),'file:///step.js').updateCandidates,[],body);
  }
});
test('inspection and both emitters retain updates with visible capture hazards',()=>{
  const matrices='for(let j=0;j<mesh.count;j++){mesh.getMatrixAt(j,tmp);tmp.multiply(delta);mesh.setMatrixAt(j,tmp);}';
  for(const [kind,body,emit] of [['euler',loop,specializeEulerUpdateLoops],['instanced-matrix',matrices,specializeInstancedMatrixLoops]]){
    const update=body.replaceAll(kind==='euler'?'group':'mesh','subject');
    for(const [setup,reason,site] of [
      ['const subject=new Proxy(raw,{});','proxy-wrapper','new Proxy(raw,{})'],
      ['const subject=new globalThis.Proxy(raw,{});','proxy-wrapper','new globalThis.Proxy(raw,{})'],
      ['function Proxy(){} const subject=new Proxy(raw,{});'],
      ['const globalThis=other;const subject=new globalThis.Proxy(raw,{});globalThis.Reflect.get(subject,key);'],
      ['const subject=raw; subject.updateMatrixWorld=hook;','replaced-method','subject.updateMatrixWorld=hook'],
      ['const subject=raw; subject.updateWorldMatrix=hook;','replaced-method','subject.updateWorldMatrix=hook'],
      ['const subject=raw; for(const item of subject.children) item.updateMatrixWorld=hook;','replaced-method','item.updateMatrixWorld=hook'],
      ['const subject=raw; for(const item of unrelated.children) item.updateMatrixWorld=hook;'],
      ['const subject=raw;const kids=subject.children;for(const {position:p} of kids) publish(p);','captured-mutable-alias','position:p'],
      ['const subject=raw; const p=subject.children[0]["position"];publish(p);','captured-mutable-alias','subject.children[0]["position"]'],
      ['const subject=raw;publish(subject.children[0]?.rotation);','captured-mutable-alias','subject.children[0]?.rotation'],
      ['const subject=raw;const child=subject.children["0"];publish(child.position);','captured-mutable-alias','child.position'],
      ['const subject=raw;const child=subject.children.at(0);publish(child.position);','captured-mutable-alias','child.position'],
      ['const subject=raw;const read=()=>subject.children[0].position;','captured-mutable-alias','subject.children[0].position'],
      ['const subject=raw;function read(){return subject.children[0].position;}','captured-mutable-alias','subject.children[0].position'],
      ['const subject=raw;const read=()=>subject.children[0]?.position.x;'],
      ['const subject=raw; const {rotation:r}=subject.children[0];publish(r);','captured-mutable-alias','rotation:r'],
      ['const subject=raw; let p;({["position"]:p}=subject.children[0]);publish(p);','captured-mutable-alias','["position"]:p'],
      ['const subject=raw; const {children:[kid]}=subject;kid.rotation.set=hook;','replaced-method','kid.rotation.set=hook'],
      ['const subject=raw; const kids=subject.children;const kid=kids[0];publish(kid.matrix);','captured-mutable-alias','kid.matrix'],
      ['const subject=raw; const {position:{x}}=subject.children[0];publish(x);'],
      ['const subject=raw; function f(subject){const {rotation}=subject;publish(rotation);}'],
      ['const subject=raw; function observe(){eval("subject");}','opaque-eval','eval("subject")'],
      ['const subject=raw; function observe(){(0,eval)("subject");}'],
      ['const subject=raw; Reflect.get(subject,key);','reflective-access','Reflect.get(subject,key)'],
      ['const subject=raw; globalThis.Reflect.get(subject,key);','reflective-access','globalThis.Reflect.get(subject,key)'],
      ['const subject=raw; const other=subject; Object.defineProperty(other,"set",desc);','reflective-access','Object.defineProperty(other,"set",desc)'],
      ['const subject=raw; function f(subject){subject.updateMatrixWorld=hook;} {const subject=new Proxy(raw,{});}'],
    ]){
      const code='function step(raw,tmp,delta){'+setup+update+'}';
      const facts=analyzeModuleAst(code,'file:///step.js');
      const result=emit(code,{runtimeModule:'host'});
      assert.equal(result.changed,!reason,kind+' '+setup);
      assert.equal(facts.updateCandidates.length,reason?0:1);
      assert.equal(facts.updateRefusals.length,reason?1:0);
      if(!reason)continue;
      const [hit]=facts.updateRefusals;
      assert.deepEqual([hit.kind,hit.reason,code.slice(hit.start,hit.end),hit.loop_start],[kind,reason,site,code.indexOf(update)]);
      assert.deepEqual(result.edits,[]);
    }
  }
  const html=fs.readFileSync(path.join(upstream,'examples/webgpu_performance_renderbundle.html'),'utf8');
  const script=html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
  const facts=analyzeModuleAst(script,'file:///h1.js');
  assert.deepEqual(facts.updateCandidates.map(site=>site.kind),['euler','instanced-matrix']);
  assert.deepEqual(facts.updateRefusals,[]);
});
let serial=0;
async function fixture({modified=null,maxIterations,withCore=false}={}) {
  const entry='\0source-euler-update',plugin=marchingCubesRollupPlugin(maxIterations===undefined?{}:{maxIterations});
  const imports=[['Object3D','core/Object3D'],['Group','objects/Group'],['Euler','math/Euler'],['Quaternion','math/Quaternion']]
    .map(([name,file])=>'export {'+name+'} from '+JSON.stringify(path.join(upstream,'src',file+'.js'))+';').join('\n');
  const body=imports+(withCore?'export {Object3D as CoreObject3D,Group as CoreGroup,Euler as CoreEuler} from '+
    JSON.stringify(path.join(upstream,'build/three.core.js'))+';':'')+
    'export {eulerUpdateDiagnostics as diagnostics,installRustEulerUpdate} from '+JSON.stringify('\0f3d-euler-update-adapter')+';'+
    'export function update(group){'+loop+'}';
  const bundle=await rollup({input:entry,plugins:[{name:'source-euler-fixture',
    resolveId(id){return id===entry?id:null;},load(id){return id===entry?body:null;},
    transform(code,id){
      if(modified && id.endsWith('/src/math/'+modified+'.js'))return {code:code+'\n'+modified+' = new Proxy('+modified+
        ', {getOwnPropertyDescriptor(...args){globalThis.__f3dEulerSourceProbes++;return Reflect.getOwnPropertyDescriptor(...args);}});',map:null};
      return null;
    }},plugin],onwarn(warning,warn){if(warning.code!=='CIRCULAR_DEPENDENCY')warn(warning);}});
  try {
    const output=await bundle.generate({format:'es'});
    const code=output.output[0].code+'\n// source Euler fixture '+serial++;
    return {api:await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),
      report:plugin.api.getEulerUpdatesReport()};
  } finally {await bundle.close();}
}
function group(api,count=36) {
  const root=new api.Group(),orders=['XYZ','YXZ','ZXY','ZYX','YZX','XZY'];
  for(let i=0;i<count;i++) {
    const child=new api.Object3D();child.rotation.set(i/17-.3,i/23+.7,-i/37,orders[i%6]);
    child.userData.speed=new api.Euler((i+1)/107,(i+2)/211,-(i+3)/307);root.add(child);
  }
  return root;
}
const snapshot=root=>root.children.map(child=>[child.rotation.toArray(),child.quaternion.toArray()]);
function advance(api,actual,expected) {
  api.update(actual);updateReference(expected);assert.deepEqual(snapshot(actual),snapshot(expected));
}
function foreignObject(api,trace) {
  const parent=Object.getPrototypeOf(api.Object3D);
  class ReturningParent extends parent {
    constructor(...args) {
      super(...args);
      return new Proxy(this,{
        get(target,key,receiver) {
          trace.push('get:'+String(key));
          return Reflect.get(target,key,receiver);
        },
        getOwnPropertyDescriptor(target,key) {
          trace.push('descriptor:'+String(key));
          return Reflect.getOwnPropertyDescriptor(target,key);
        },
      });
    }
  }
  Object.setPrototypeOf(api.Object3D,ReturningParent);
  try {return new api.Object3D();}
  finally {Object.setPrototypeOf(api.Object3D,parent);}
}
let compiled,limited;
before(async()=>{compiled=await fixture();limited=await fixture({maxIterations:1});});

test('source Euler kernels require the exact Object3D and both actual numeric dependencies',()=>{
  const object=source('core/Object3D.js'),eulerSource=source('math/Euler.js'),quaternionSource=source('math/Quaternion.js');
  for(const [text,role] of [[object,'Object3D'],[eulerSource,'Euler'],[quaternionSource,'Quaternion']])
    assert.equal(eulerUpdateSourceRole(text),role);
  assert.equal(specializeEulerUpdateBase(object).changed,false);
  for(const options of [{eulerSource,quaternionSource:quaternionSource+'\n'},
    {eulerSource:eulerSource+'\n',quaternionSource},{eulerSource}, {quaternionSource}])
    assert.equal(specializeEulerUpdateBase(object,options).changed,false);
  assert.equal(specializeEulerUpdateBase(object+'\n',{eulerSource,quaternionSource}).changed,false);
  assert.equal(compiled.report.compiledModules,1);assert.equal(compiled.report.compiledLoops,1);
  assert.equal(compiled.report.modules.find(entry=>entry.kind==='pinned-euler-kernel').role,'Object3D');
  assert.equal(compiled.report.accelerationClaim,false);
});

test('split source imports can share the Rust quaternion batch and still refuse an observable callback',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const pkg=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
  const wasm=await import(pathToFileURL(path.join(pkg,'f3d_runtime.js')).href);
  if(!wasm.f3d_euler_quaternions_into)return t.skip('older runtime package');
  await wasm.default({module_or_path:fs.readFileSync(path.join(pkg,'f3d_runtime_bg.wasm'))});
  const {api}=await fixture(),actual=group(api),expected=group(reference);
  assert.ok(api.installRustEulerUpdate(wasm));
  advance(api,actual,expected);
  const calls=[[],[]];
  for(const [i,root] of [actual,expected].entries()){
    const e=root.children[17].rotation,original=e._onChangeCallback;
    e._onChange(()=>{calls[i].push(root.children[0].rotation.y);original();});
  }
  advance(api,actual,expected);
  assert.deepEqual(calls[0],calls[1]);assert.equal(calls[0].length,1);
  assert.equal(api.diagnostics(actual).rustObjects,36);
  assert.equal(api.diagnostics(actual).fallbackCalls,1);
});

test('source-module objects execute one native transaction and retain all six Euler orders and public identity',()=>{
  const {api}=compiled,actual=group(api),expected=group(reference);
  const identities=actual.children.map(child=>[child.rotation,child.quaternion,child.userData.speed]);
  for(let frame=0;frame<4;frame++)advance(api,actual,expected);
  assert.equal(api.diagnostics(actual).wasmCalls,4);assert.equal(api.diagnostics(actual).objects,144);
  assert.equal(api.diagnostics(actual).fallbackCalls,0);
  for(let i=0;i<identities.length;i++)assert.deepEqual(
    [actual.children[i].rotation,actual.children[i].quaternion,actual.children[i].userData.speed],identities[i]);
  for(const root of [actual,expected]) {
    root.children.reverse();root.children[0].userData.speed.x=.75;
    root.children[1].userData.speed=root.children[0].userData.speed;
    root.children[2].userData.speed.y=NaN;root.children[3].rotation.x=-0;
  }
  advance(api,actual,expected);assert.equal(api.diagnostics(actual).wasmCalls,5);
});

test('independent source and bundled owners retain separate native contracts',async()=>{
  const {api}=await fixture({withCore:true});
  assert.notEqual(api.Object3D,api.CoreObject3D);
  const actual=group(api,4),expected=group(reference,4),foreign=new api.CoreObject3D(),ordinary=new reference.Object3D();
  foreign.userData.speed=new api.CoreEuler(.3,.4,.5);ordinary.userData.speed=new reference.Euler(.3,.4,.5);
  actual.add(foreign);expected.add(ordinary);advance(api,actual,expected);
  assert.equal(api.diagnostics(actual).wasmCalls,0);assert.equal(api.diagnostics(actual).lastFailure,'EULER_UPDATE_GUARD');
  const core=group({Group:api.CoreGroup,Object3D:api.CoreObject3D,Euler:api.CoreEuler},4);
  advance(api,core,group(reference,4));assert.equal(api.diagnostics(core).wasmCalls,1);
  actual.remove(foreign);expected.remove(ordinary);advance(api,actual,expected);
  assert.equal(api.diagnostics(actual).wasmCalls,1);
});

test('modified imported classes remain source-owned without probing replacement constructors',async()=>{
  globalThis.__f3dEulerSourceProbes=0;
  try {
    for(const modified of ['Euler','Quaternion']) {
      const {api}=await fixture({modified}),actual=group(api,4),expected=group(reference,4);
      advance(api,actual,expected);assert.equal(api.diagnostics(actual).wasmCalls,0);
      assert.equal(api.diagnostics(actual).lastFailure,'EULER_UPDATE_GUARD');
    }
    assert.equal(globalThis.__f3dEulerSourceProbes,0);
  } finally {delete globalThis.__f3dEulerSourceProbes;}
});

test('a superclass-returned Proxy retains source Euler reads without speculative descriptor probes',()=>{
  const {api}=compiled,actual=group(api,3),expected=group(reference,3),traces=[[],[]];
  for(const [index,root] of [actual,expected].entries()) {
    const T=index===0?api:reference,node=foreignObject(T,traces[index]);
    node.rotation.set(.2,-.4,.7);
    node.userData.speed=new T.Euler(.03,-.02,.01);
    root.add(node);
  }
  traces[0].length=0;traces[1].length=0;
  api.update(actual);updateReference(expected);
  assert.deepEqual(traces[0],traces[1]);
  assert.deepEqual(traces[0],['get:userData','get:rotation','get:rotation','get:rotation','get:rotation']);
  assert.deepEqual(snapshot(actual),snapshot(expected));
  assert.equal(api.diagnostics(actual).wasmCalls,0);
  assert.equal(api.diagnostics(actual).fallbackCalls,1);
  assert.equal(api.diagnostics(actual).lastFailure,'EULER_UPDATE_GUARD');
});

test('source-module callbacks, aliases and exhausted native budgets preserve original effects',()=>{
  for(const mode of ['callback','alias','budget']) {
    const api=mode==='budget'?limited.api:compiled.api,actual=group(api,4),expected=group(reference,4),traces=[[],[]];
    for(const [index,root] of [actual,expected].entries()) {
      if(mode==='alias')root.children[1].userData.speed=root.children[0].rotation;
      if(mode==='callback') {
        const rotation=root.children[0].rotation,original=rotation._onChangeCallback;
        rotation._onChange(()=>{traces[index].push(rotation.x);original();root.children[1].userData.speed.x+=.125;});
      }
    }
    advance(api,actual,expected);assert.deepEqual(traces[0],traces[1]);
    assert.equal(api.diagnostics(actual).wasmCalls,0);assert.equal(api.diagnostics(actual).fallbackCalls,1);
  }
});

test('production source-import builds keep Euler updates after relocation with and without Wasm',async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-source-euler-')),entry=path.join(root,'application.mjs'),out=path.join(root,'built');
  const body=`export function run(){const group=new Group();
    for(let i=0;i<12;i++){const child=new Object3D();child.rotation.set(i/19,.2,-.3);
      child.userData.speed=i%2?new Vector3(.01,i/37,-.2):new Euler(.01,i/37,-.2);group.add(child);}
    ${loop}
    const dt=.03125;group.children.reverse();${loop.replace('speed.x','speed.x*dt').replace('speed.y','dt*speed.y').replace('speed.z','speed.z/dt')}
    return group.children.map(child=>[child.rotation.toArray(),child.quaternion.toArray()]);}`;
  fs.writeFileSync(entry,`import {Group} from 'three/src/objects/Group.js';
    import {Object3D} from 'three/src/core/Object3D.js';import {Euler} from 'three/src/math/Euler.js';import {Vector3} from 'three/src/math/Vector3.js';${body}`);
  const built=await buildApplication(entry,out,{specializeNumeric:true,packageRootUrl:pathToFileURL(upstream+path.sep).href});
  const report=JSON.parse(fs.readFileSync(path.join(out,built.numericSpecialization.reportFile),'utf8'));
  assert.equal(report.libraryKernels.eulerUpdates.compiledModules,1);
  assert.equal(report.libraryKernels.eulerUpdates.compiledLoops,2);
  assert.equal(report.libraryKernels.eulerUpdates.modules.find(record=>record.kind==='pinned-euler-kernel').role,'Object3D');
  const oracle=await import('data:text/javascript;base64,'+Buffer.from(`import {Group,Object3D,Euler,Vector3} from ${JSON.stringify(
    pathToFileURL(path.join(upstream,'src/Three.Core.js')).href)};${body}`).toString('base64'));
  const relocated=path.join(root,'relocated');fs.renameSync(out,relocated);fs.renameSync(entry,path.join(root,'original-application.mjs'));
  const module=pathToFileURL(path.join(relocated,built.entryFiles[0])).href,expected=oracle.run();
  for(const wasm of [true,false]) {
    const run=spawnSync(process.execPath,['--input-type=module','-e',
      `${wasm?'':'globalThis.WebAssembly=undefined;'}const api=await import(${JSON.stringify(module)});console.log(JSON.stringify(api.run()));`],{encoding:'utf8'});
    assert.equal(run.status,0,run.stderr);assert.deepEqual(JSON.parse(run.stdout),expected);
  }
});
