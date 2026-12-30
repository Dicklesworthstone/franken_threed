import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {before,test} from 'node:test';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {rollup} from 'rollup';
import {analyzeModuleAst} from './ast_analyzer.mjs';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {specializeEulerUpdateBase,specializeEulerUpdateLoops} from './euler_update_specialization.mjs';
import {createEulerUpdatePlan} from './euler_update_adapter.mjs';
import * as reference from '../../upstream/three.js/build/three.core.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
const html=fs.readFileSync(path.join(upstream,'examples/webgpu_performance_renderbundle.html'),'utf8');
const moduleSource=html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
let originalLoop;
walk.simple(acorn.parse(moduleSource,{ecmaVersion:'latest',sourceType:'module'}),{FunctionDeclaration(node){
  if(node.id.name==='animateMeshes'){
    const loop=node.body.body.find(statement=>statement.type==='ForStatement');
    originalLoop=moduleSource.slice(loop.start,loop.end);
  }
}});
assert.ok(originalLoop);
const sourceUpdate=new Function('group','api',originalLoop);
const mixedLoop=`for(let slot=0;slot<bound;++slot){
  const piece=assembly.children[slot];
  const velocity=piece.userData.angularVelocity;
  piece.rotation.set(piece.rotation.z-velocity.y,piece.rotation.x*velocity.z,piece.rotation.y/velocity.x);
}`;
const sourceMixed=new Function('assembly','bound',mixedLoop);
const childrenLoop=`for(let i=0;i<group.children.length;i++){
  const node=group.children[i];const delta=node.userData.rotationSpeed;
  node.rotation.set(node.rotation.x+delta.x,node.rotation.y+delta.y,node.rotation.z+delta.z);
}`;
const scaledLoop=`for(let i=0;i<group.children.length;i++){
  const child=group.children[i];
  const speed=child.userData.rotationSpeed;
  child.rotation.set(child.rotation.z+speed.x*dt,child.rotation.y-dt*speed.x,child.rotation.x+speed.z/dt);
}`;
const sourceScaled=new Function('group','dt',scaledLoop);
const axesLoop=`for(let i=0;i<count;i++){
  const item=group.children[i];
  const v=item.userData.rotationSpeed;
  item.rotation.z-=dt*v.x;
  item.rotation.x+=v.z/dt;
}`;
const sourceAxes=new Function('group','count','dt',axesLoop);
const axisExamples=['webgl_postprocessing_taa','webgl_postprocessing_ssaa','webgl_materials_physical_clearcoat',
  'webgpu_caustics','webgpu_volume_caustics'].map(name=>{
  const page=fs.readFileSync(path.join(upstream,'examples',name+'.html'),'utf8');
  const source=page.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
  const loops=[],iterate=name.endsWith('caustics');
  walk.simple(acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'}),{[iterate?'ForOfStatement':'ForStatement'](node){
    const text=source.slice(node.start,node.end);
    if(text.includes(iterate?'mesh.rotation.':'child.rotation.'))loops.push(text);
  }});
  assert.equal(loops.length,1,name);
  const root=iterate?'gltf':name.endsWith('clearcoat')?'group':'scene';
  return {name,source,code:'export function '+name+'('+root+'){'+loops[0]+'}'};
});
const lists=['webgpu_instance_uniform','webgpu_materials','webgpu_materialx_noise'].map(name=>{
  const html=fs.readFileSync(path.join(upstream,'examples',name+'.html'),'utf8');
  const source=html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
  const array=name==='webgpu_materialx_noise'?'spheres':'objects';
  const loops=[];
  walk.simple(acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'}),{ForStatement(node){
    const body=source.slice(node.start,node.end);
    if(body.includes('.rotation.')&&body.includes(array+'.length'))loops.push(body);
  }});
  assert.equal(loops.length,1,name);
  return {name,source,loop:loops[0],code:`export function ${name}(items) {
    const ${array}=[]; ${array}.push(...items); ${loops[0]} return ${array};
  }`};
});
// Run the original bodies as ESM under the same strict semantics as their pages.
const axisSource=[...axisExamples,...lists].map(example=>example.code).join('\n')+
  'export function rotateList(objects){'+lists[0].loop+'}'+
  'export function spin(rows,dt,bind){bind?.(value=>dt=value);for(let child of rows){'+scaledLoop.slice(scaledLoop.indexOf('const speed='))+'}';
const axisReference=await import('data:text/javascript;base64,'+Buffer.from(axisSource).toString('base64'));
async function fixture(options={}){
  const entry='\0euler-update-fixture',plugin=marchingCubesRollupPlugin(options);
  const text='export {Object3D,Group,Mesh,Vector3,Euler,Quaternion,BufferGeometry,MeshBasicMaterial} from '+
    JSON.stringify(path.join(upstream,'build/three.core.js'))+';'+
    'export {eulerUpdateDiagnostics as diagnostics,installRustEulerUpdate} from '+JSON.stringify('\0f3d-euler-update-adapter')+';'+
    'let group;const api={count:0};export function update(next,count){group=next;api.count=count;'+originalLoop+'}\n'+
    'export function mixed(assembly,bound){'+mixedLoop+'}\n'+
    'export function all(group){'+childrenLoop+'}\n'+
    'export function scaled(group,dt){'+scaledLoop+'}\n'+
    'export function axes(group,count,dt){'+axesLoop+'}\n'+
    'export function scaledRows(rows,dt){'+scaledLoop.replaceAll('group.children','rows')
      .replace('i=0;i<rows.length','i=0,n=rows.length;i<n')+'}\n'+
    'export function controls(){return api;}'+axisSource;
  const bundle=await rollup({input:entry,plugins:[{name:'euler-update-fixture',resolveId(id){return id===entry?id:null;},
    load(id){return id===entry?text:null;}},plugin],onwarn(warning,warn){if(warning.code!=='CIRCULAR_DEPENDENCY')warn(warning);}});
  try{
    const result=await bundle.generate({format:'es'});
    return {api:await import('data:text/javascript;base64,'+Buffer.from(result.output[0].code).toString('base64')),
      report:plugin.api.getEulerUpdatesReport()};
  }finally{await bundle.close();}
}
let compiled,limited;
before(async()=>{compiled=await fixture({maxMemoryPages:4});limited=await fixture({maxIterations:1});});
function group(api,count=4){
  const root=new api.Group(),geometry=new api.BufferGeometry(),material=new api.MeshBasicMaterial();
  const orders=['XYZ','YXZ','ZXY','ZYX','YZX','XZY'];
  for(let i=0;i<count;i++){
    const child=new api.Mesh(geometry,material);child.rotation.set(i/17-.3,i/23+.7,-i/37,orders[i%orders.length]);
    child.userData.rotationSpeed=new api.Euler((i+1)/107,(i+2)/211,-(i+3)/307);
    child.userData.angularVelocity=child.userData.rotationSpeed;root.add(child);
  }
  return root;
}
function same(a,b){
  assert.equal(a.children.length,b.children.length);
  for(let i=0;i<a.children.length;i++){
    const actual=a.children[i],expected=b.children[i];
    assert.deepEqual(actual.rotation.toArray(),expected.rotation.toArray());
    assert.deepEqual(actual.quaternion.toArray(),expected.quaternion.toArray());
    assert.deepEqual(actual.matrix.elements,expected.matrix.elements);
    assert.equal(actual.matrixWorldNeedsUpdate,expected.matrixWorldNeedsUpdate);
  }
}
function pair(api=compiled.api,count=4){return {api,actual:group(api,count),expected:group(reference,count)};}
function advance(f,count=f.actual.children.length){f.api.update(f.actual,count);sourceUpdate(f.expected,{count});same(f.actual,f.expected);}

test('only pinned core arithmetic registers the Euler kernel and the unchanged H1 loop is structurally admitted',()=>{
  const source=fs.readFileSync(path.join(upstream,'build/three.core.js'),'utf8');
  assert.equal(specializeEulerUpdateBase(source+'\n// application edit').changed,false);
  assert.equal(specializeEulerUpdateBase(fs.readFileSync(path.join(upstream,'src/core/Object3D.js'),'utf8')).changed,false);
  assert.equal(compiled.report.compiledModules,1);assert.equal(compiled.report.compiledLoops,8+axisExamples.length+lists.length);
  assert.equal(compiled.report.accelerationClaim,false);
  const kernel=compiled.report.modules.find(record=>record.kind==='pinned-euler-kernel');
  assert.ok(kernel.wasmBytes>0);assert.equal(kernel.bytesPerObject,56);assert.deepEqual(kernel.retainedMath,['cos','sin']);
  assert.equal(specializeEulerUpdateLoops(moduleSource,{runtimeModule:'./runtime.mjs'}).report.compiledLoops,1);
});

async function rustFixture(t,options){
  const pkg=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
  const wasm=await import(pathToFileURL(path.join(pkg,'f3d_runtime.js')).href);
  if(!wasm.f3d_euler_quaternions_into)return t.skip('older runtime package');
  await wasm.default({module_or_path:fs.readFileSync(path.join(pkg,'f3d_runtime_bg.wasm'))});
  return {wasm,...await fixture(options)};
}
test('one application Wasm call assembles all H1 quaternions from exact host trig',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const loaded=await rustFixture(t,{maxMemoryPages:4,maxIterations:4000});if(!loaded)return;
  const {api,wasm}=loaded,f=pair(api,4001);
  assert.equal(api.installRustEulerUpdate({}),false);
  advance(f,1); // A generated call before the lazy application runtime is ready.
  const packets=[];
  const entry={f3d_euler_quaternions_into(state,reply){
    assert.equal(reply.buffer,state.buffer);
    packets.push([state.length,reply.length,state.buffer]);
    return wasm.f3d_euler_quaternions_into(state,reply);
  }};
  assert.ok(api.installRustEulerUpdate(entry));
  assert.throws(()=>api.installRustEulerUpdate(wasm),/one application runtime/);
  advance(f);
  assert.equal(api.diagnostics(f.actual).lastFailure,'EULER_UPDATE_ITERATION_LIMIT');
  assert.equal(packets.length,0);
  advance(f,4000);advance(f,4000);
  assert.deepEqual(packets.map(([n,m])=>[n,m]),[[28000,16000],[28000,16000]]);
  assert.equal(packets[0][2],packets[1][2]);
  assert.deepEqual(api.diagnostics(f.actual),{wasmCalls:3,objects:8001,rustWasmCalls:2,rustObjects:8000,
    implementationOwner:'rust-wasm-f3d-math',fallbackCalls:1,lastFailure:null});
  const {actual,expected}=pair(api,12);
  for(const root of [actual,expected]){
    root.children[0].rotation.z=-0;
    root.children[1].userData.rotationSpeed.y=Infinity;
    root.children[2].userData.rotationSpeed.z=NaN;
  }
  api.mixed(actual,12);sourceMixed(expected,12);same(actual,expected);
  api.scaled(actual,-.75);sourceScaled(expected,-.75);same(actual,expected);
  api.axes(actual,12,.5);sourceAxes(expected,12,.5);same(actual,expected);
  for(const {name} of axisExamples){
    api[name](actual);axisReference[name](expected);same(actual,expected);
  }
  assert.equal(api.diagnostics(actual).rustObjects,12*(3+axisExamples.length));
  const reply=new Float64Array(8).fill(17);
  const bad=new Float64Array(14);bad[13]=.5;
  assert.throws(()=>wasm.f3d_euler_quaternions_into(bad,reply),/invalid Euler order/);
  assert.throws(()=>wasm.f3d_euler_quaternions_into(bad.subarray(0,7),reply),/invalid Euler reply/);
  assert.ok(reply.every(value=>value===17));
});

test('a failed second Rust packet resumes the source at the first uncommitted row',
  {skip:!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const loaded=await rustFixture(t,{maxMemoryPages:1,maxIterations:5000});if(!loaded)return;
  const {api,wasm}=loaded;
  const f=pair(api,1500);
  let calls=0;
  api.installRustEulerUpdate({f3d_euler_quaternions_into(state,reply){
    if(++calls===2)throw new Error('injected before publication');
    return wasm.f3d_euler_quaternions_into(state,reply);
  }});
  const rows=Math.floor((65536-9*8)/56);
  advance(f);
  assert.equal(calls,2);
  assert.equal(api.diagnostics(f.actual).rustObjects,rows);
  assert.equal(api.diagnostics(f.actual).lastFailure,'EULER_UPDATE_EXECUTION');
});

for(const rust of [false,true])test('a live H1 callback separates two ordinary '+(rust?'Rust':'generated')+' Euler packets',
  {skip:rust&&!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const loaded=rust?await rustFixture(t,{maxMemoryPages:4,maxIterations:5000}):compiled;
  if(!loaded)return;
  const {api}=loaded;
  if(rust)api.installRustEulerUpdate(loaded.wasm);
  const f=pair(api,4000),events=[[],[]],control={count:4000};
  for(const [side,root] of [f.actual,f.expected].entries()){
    const rows=root.children,angle=rows[1274].rotation,original=angle._onChangeCallback;
    angle._onChange(()=>{
      events[side].push([rows[1273].rotation.x,angle.y,rows[1275].rotation.z]);
      original();
      rows[1275].userData.rotationSpeed=rows[1273].rotation;
      (side?control:api.controls()).count=3900;
    });
  }
  api.update(f.actual,4000);sourceUpdate(f.expected,control);
  same(f.actual,f.expected);assert.deepEqual(events[0],events[1]);assert.equal(events[0].length,1);
  const stats=api.diagnostics(f.actual);
  assert.equal(stats.wasmCalls,2);assert.equal(stats.objects,3899);assert.equal(stats.fallbackCalls,1);
  if(rust)assert.equal(stats.rustObjects,3899);
});

test('a reentrant first row and a throwing getter bracket only the committed Euler prefix',()=>{
  const {actual,expected,api}=pair(compiled.api,512),events=[[],[]],error=Error('late velocity');
  for(const [side,root] of [actual,expected].entries()){
    const rows=root.children,angle=rows[0].rotation,original=angle._onChangeCallback;
    angle._onChange(()=>{
      original();angle._onChange(original);
      if(side)sourceUpdate(root,{count:2});
      else {api.update(root,2);api.controls().count=512;}
      events[side].push(rows[1].rotation.x);
    });
    Object.defineProperty(rows[301].userData,'rotationSpeed',{get(){
      events[side].push(rows[300].rotation.z,rows[302].rotation.y);
      throw error;
    }});
    assert.throws(()=>side?sourceUpdate(root,{count:512}):api.update(root,512),e=>e===error);
  }
  same(actual,expected);assert.deepEqual(events[0],events[1]);assert.equal(events[0].length,3);
  assert.equal(api.diagnostics(actual).objects,2+301-32);
});

test('pinned per-axis rotation loops publish only the changed angles and preserve the final quaternion',()=>{
  for(const {name,source} of axisExamples){
    const {api,actual,expected}=pair(compiled.api,12);
    for(const root of [actual,expected]){
      root.children[0].rotation.z=-0;
      root.children[1].rotation.x=-0;
      root.children[2].rotation.y=Infinity;
    }
    for(let frame=0;frame<2;frame++){
      api[name](actual);axisReference[name](expected);same(actual,expected);
    }
    assert.equal(api.diagnostics(actual).wasmCalls,2,name);
    assert.equal(specializeEulerUpdateLoops(source,{runtimeModule:'./runtime.mjs'}).report.compiledLoops,1);
  }
});

test('inspect and codegen agree on both pinned caustics loops and reject nonlocal or asynchronous iteration',()=>{
  for(const {source,name} of axisExamples.filter(item=>item.name.endsWith('caustics'))){
    const {updateCandidates}=analyzeModuleAst(source,name);
    assert.deepEqual(updateCandidates.map(c=>[c.inputs,c.writes]),[[['gltf'],['rotation.y','quaternion']]]);
    assert.equal(specializeEulerUpdateLoops(source).report.loops[0].iterate,true);
  }
  const loop='for (const node of rows) node.rotation.z += .1;';
  for(const code of [loop,'let rows; '+loop.replace('node of rows','rows of rows'),
    'let rows; '+loop.replace('const','var'),'let rows; '+loop.replace('for','for await'),
    'let rows; '+loop.replace('rows','getRows()'),'let rows; '+loop.replace('node of','{node} of'),
    'let rows; const alias=rows[0].rotation; '+loop]){
    assert.equal(analyzeModuleAst(code,'app.mjs').updateCandidates.length,0,code);
    assert.equal(specializeEulerUpdateLoops(code).changed,false,code);
  }
});

test('for-of uses live membership and preserves custom iteration without speculative reads',()=>{
  for(const kind of ['ordinary','iterator','proxy','alias']){
    const {api,actual,expected}=pair(),events=[[],[]];
    for(const [i,root] of [actual,expected].entries()){
      const children=root.children,app=i?axisReference:api;
      let rows=children;
      if(kind==='proxy')rows=new Proxy(children,{
        get(target,key){events[i].push(key);return target[key];},
        getOwnPropertyDescriptor(){throw Error('speculative descriptor');},
      });
      if(kind==='iterator')Object.defineProperty(rows,Symbol.iterator,{get(){
        events[i].push('iterator');return function*(){yield this[2];yield this[0];yield this[2];};
      }});
      if(kind==='alias')rows[2]=rows[1];
      app.spin(rows,.25);children.reverse();children.pop();app.spin(rows,-.75);
    }
    assert.deepEqual(events[0],events[1]);same(actual,expected);
    assert.equal(api.diagnostics(actual.children).wasmCalls,kind==='ordinary'?2:0,kind);
  }
});

test('three pinned array loops use the Euler kernel with either cached or live length',()=>{
  for(const {source,name} of lists){
    const result=specializeEulerUpdateLoops(source,{runtimeModule:'./runtime.mjs'});
    assert.equal(result.report?.compiledLoops,1,name);
    const {api,actual,expected}=pair(compiled.api,18);
    const rows=api[name](actual.children);
    axisReference[name](expected.children);
    same(actual,expected);
    assert.ok(rows.every((object,i)=>object===actual.children[i]));
    assert.equal(api.diagnostics(rows).wasmCalls,1,name);
  }
});

test('array loops retain index reads, proxies and duplicate mutations in source order',()=>{
  for(const kind of ['proxy','getter','duplicate']){
    const {api,actual,expected}=pair(),events=[[],[]];
    for(const [i,root] of [actual,expected].entries()){
      let rows=root.children;
      const second=rows[1];
      if(kind==='proxy')rows=new Proxy(rows,{
        get(target,key){events[i].push(key);return target[key];},
        getOwnPropertyDescriptor(){throw Error('speculative descriptor');},
      });
      if(kind==='getter')Object.defineProperty(rows,1,{get(){
        events[i].push(rows[0].rotation.x);return second;
      }});
      if(kind==='duplicate')rows[1]=rows[0];
      (i?axisReference:api).rotateList(rows);
    }
    assert.deepEqual(events[0],events[1]);
    same(actual,expected);
    assert.equal(api.diagnostics(actual.children).wasmCalls,0);
  }
});

test('velocity plans ignore inherited literal increments',()=>{
  const metadata=specializeEulerUpdateLoops(moduleSource,{runtimeModule:'./runtime.mjs'}).report.loops[0];
  Object.setPrototypeOf(metadata,{get constants(){throw new Error('unexpected application getter');}});
  createEulerUpdatePlan(metadata);
});

test('4000 source H1 mesh updates fit four Wasm pages and preserve Euler/quaternion identity',()=>{
  const f=pair(compiled.api,4000),identities=f.actual.children.map(child=>[child.rotation,child.quaternion,child.userData.rotationSpeed]);
  for(let frame=0;frame<3;frame++){
    advance(f);assert.deepEqual(f.api.diagnostics(f.actual),{wasmCalls:frame+1,objects:4000*(frame+1),fallbackCalls:0,lastFailure:null});
  }
  for(let i=0;i<identities.length;i++)assert.deepEqual(
    [f.actual.children[i].rotation,f.actual.children[i].quaternion,f.actual.children[i].userData.rotationSpeed],identities[i]);
});

const fourPageRows=Math.floor((4*65536-9*8)/56);

test('a changed array iterator next runs once per live row plus exhaustion',()=>{
  const {api,actual,expected}=pair(),proto=Object.getPrototypeOf([].values()),next=proto.next;
  let calls=0;
  proto.next=function(){calls++;return next.call(this);};
  try{api.spin(actual.children,.5);}finally{proto.next=next;}
  assert.equal(calls,actual.children.length+1);
  assert.equal(api.diagnostics(actual.children).wasmCalls,0);
  axisReference.spin(expected.children,.5);same(actual,expected);
});

for(const rust of [false,true])test('one live iterator spans three '+(rust?'Rust':'generated')+' Euler packets',
  {skip:rust&&!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const loaded=rust?await rustFixture(t,{maxMemoryPages:4,maxIterations:4001}):compiled;
  if(!loaded)return;
  const {api,actual,expected}=pair(loaded.api,4000),events=[[],[]];
  if(rust)api.installRustEulerUpdate(loaded.wasm);
  for(const [side,root] of [actual,expected].entries()){
    const rows=root.children,angle=rows[1300].rotation,original=angle._onChangeCallback;
    const extra=group(side?reference:api,1).children[0],later=rows[2300];
    let changeStep;
    angle._onChange(()=>{
      original();events[side].push(rows[1299].rotation.x);
      changeStep(-.5);
      rows[1301].userData.rotationSpeed=rows[1299].rotation;
      rows.push(extra);
    });
    Object.defineProperty(rows,2300,{configurable:true,get(){
      events[side].push(rows[2299].rotation.z);return later;
    }});
    (side?axisReference:api).spin(rows,.25,change=>{changeStep=change;});
    Object.defineProperty(rows,2300,{value:later,writable:true});
  }
  same(actual,expected);assert.deepEqual(events[0],events[1]);assert.equal(events[0].length,2);
  assert.equal(actual.children.length,4001);
  const stats=api.diagnostics(actual.children);
  assert.equal(stats.wasmCalls,3);assert.equal(stats.objects,3999);assert.equal(stats.fallbackCalls,2);
  if(rust)assert.equal(stats.rustObjects,3999);
});

test('a caustics callback replacing children cannot redirect the active iterator',()=>{
  const {api,actual,expected}=pair(compiled.api,400),lists=[];
  for(const [side,root] of [actual,expected].entries()){
    const rows=root.children,angle=rows[160].rotation,original=angle._onChangeCallback;
    const replacement=group(side?reference:api,400).children;
    angle._onChange(()=>{original();root.children=replacement;});
    (side?axisReference:api).webgpu_caustics(root);
    lists.push({children:rows});
  }
  same(actual,expected);same(lists[0],lists[1]);
  assert.equal(api.diagnostics(actual).objects,399);
});

test('a late for-of getter sees the committed prefix, extends the list and closes the iterator on throw',()=>{
  const {api,actual,expected}=pair(compiled.api,fourPageRows+1),events=[[],[]];
  const proto=Object.getPrototypeOf([].values()),original=Object.getOwnPropertyDescriptor(proto,'return');
  for(const [i,root] of [actual,expected].entries()){
    const rows=root.children,last=rows[fourPageRows],extra=group(i?reference:api,1).children[0];
    const notify=extra.rotation._onChangeCallback;
    extra.rotation._onChange(()=>{notify();throw Error('appended row');});
    Object.defineProperty(rows,fourPageRows,{configurable:true,get(){
      events[i].push(rows[0].rotation.y);
      Object.defineProperty(rows,fourPageRows,{value:last,writable:true});
      rows.push(extra);
      Object.defineProperty(proto,'return',{configurable:true,value(){events[i].push('close');return {};}});
      return last;
    }});
    let failure;
    try{(i?axisReference:api).webgpu_caustics(root);}catch(error){failure=error;}
    finally{if(original)Object.defineProperty(proto,'return',original);else Reflect.deleteProperty(proto,'return');}
    assert.equal(failure?.message,'appended row');
  }
  same(actual,expected);assert.deepEqual(events[0],events[1]);
  assert.deepEqual(events[0],[actual.children[0].rotation.y,'close']);
  assert.deepEqual(api.diagnostics(actual),{wasmCalls:1,objects:fourPageRows,fallbackCalls:1,lastFailure:'EULER_UPDATE_GUARD'});
});

test('a late array getter resumes once and preserves the cached bound when it appends a mesh',()=>{
  const {api,actual,expected}=pair(compiled.api,fourPageRows+2),events=[[],[]];
  for(const [i,root] of [actual,expected].entries()){
    const rows=root.children,next=rows[fourPageRows],added=group(i?reference:api,1).children[0];
    Object.defineProperty(rows,fourPageRows,{configurable:true,get(){
      events[i].push(rows[0].rotation.toArray());
      Object.defineProperty(rows,fourPageRows,{value:next,writable:true});
      rows.push(added);
      return next;
    }});
    const before=added.rotation.toArray();
    (i?axisReference:api).rotateList(rows);
    assert.deepEqual(added.rotation.toArray(),before);
  }
  same(actual,expected);
  assert.equal(events[0].length,1);assert.deepEqual(events[0],events[1]);
  assert.deepEqual(api.diagnostics(actual.children),{wasmCalls:1,objects:fourPageRows,fallbackCalls:1,lastFailure:'EULER_UPDATE_GUARD'});
});

for(const rust of [false,true])test('the cached r186 length survives a callback between '+(rust?'Rust':'generated')+' Euler packets',
  {skip:rust&&!process.env.F3D_TEST_RUNTIME_PACKAGE},async t=>{
  const loaded=rust?await rustFixture(t,{maxMemoryPages:4,maxIterations:4001}):compiled;
  if(!loaded)return;
  const {api,actual,expected}=pair(loaded.api,4000),events=[[],[]];
  if(rust)api.installRustEulerUpdate(loaded.wasm);
  for(const [i,root] of [actual,expected].entries()){
    const rows=root.children,angle=rows[1950].rotation,original=angle._onChangeCallback;
    angle._onChange(()=>{
      original();
      events[i].push([rows[1949].rotation.x,angle.y,rows[1951].rotation.x]);
      if(events[i].length===1){
        root.add(group(i?reference:api,1).children[0]);
        // The first row is already committed. It must no longer select the
        // registration for the next packet, even if replaced by a wrapper.
        rows[0]=Object.create(rows[0]);
        rows[2700].rotation.z+=.25;
      }
    });
    (i?axisReference:api).rotateList(rows);
  }
  same(actual,expected);assert.deepEqual(events[0],events[1]);assert.equal(events[0].length,2);
  assert.equal(actual.children.length,4001);
  const stats=api.diagnostics(actual.children);
  assert.equal(stats.wasmCalls,2);assert.equal(stats.objects,3999);assert.equal(stats.fallbackCalls,1);
  if(rust)assert.equal(stats.rustObjects,3999);
});

test('a leading list accessor runs once and leaves ordinary indexed rows eligible',()=>{
  const {api,actual,expected}=pair(compiled.api,400),events=[[],[]];
  for(const [i,root] of [actual,expected].entries()){
    const rows=root.children,first=rows[0];
    Object.defineProperty(rows,0,{configurable:true,get(){
      events[i].push(rows[32].rotation.x);
      rows[32].rotation.z+=.25;
      return first;
    }});
    (i?axisReference:api).rotateList(rows);
    Object.defineProperty(rows,0,{value:first,writable:true});
  }
  same(actual,expected);assert.deepEqual(events[0],events[1]);assert.equal(events[0].length,1);
  const stats=api.diagnostics(actual.children);
  assert.equal(stats.fallbackCalls,1);assert.equal(stats.wasmCalls,1);assert.equal(stats.objects,368);
});

test('cached Euler loops read a throwing length once and still reach a removed last row',()=>{
  let reads=0;
  assert.throws(()=>compiled.api.rotateList({get length(){reads++;throw Error('length');}}),/length/);
  assert.equal(reads,1);
  const {api,actual,expected}=pair(compiled.api,300);
  for(const [i,root] of [actual,expected].entries()){
    const rows=root.children,angle=rows[120].rotation,original=angle._onChangeCallback;
    angle._onChange(()=>{original();rows.length=299;});
    assert.throws(()=>(i?axisReference:api).rotateList(rows),TypeError);
  }
  same(actual,expected);assert.equal(api.diagnostics(actual.children).objects,120);
});

test('array admission requires a matching list and an effect-free length initializer',()=>{
  const source='function step(renamed){'+lists[0].loop.replaceAll('objects','renamed')+'}';
  const admit=code=>specializeEulerUpdateLoops(code,{runtimeModule:'./runtime.mjs'}).changed;
  assert.equal(admit(source),true);
  for(const code of [
    source.replace('renamed.length','other.length'),source.replace('renamed.length','read()'),
    source.replace('renamed.length','renamed.length, extra = effect()'),
    source.replace('i < l','i < renamed.length'),source.replace('step(renamed)','step()'),
    source.replace('l = renamed.length','renamed = renamed.length').replace('i < l','i < renamed')
  ])assert.equal(admit(code),false,code);
});

test('a cached-length alias of H1 children rechecks membership and velocity every frame',()=>{
  const {api,actual,expected}=pair(compiled.api,23);
  for(const dt of [.125,-2]){
    for(const root of [actual,expected]){
      root.children.reverse();
      root.children[0].userData.rotationSpeed.z=dt;
    }
    api.scaledRows(actual.children,dt);sourceScaled(expected,dt);same(actual,expected);
  }
  assert.equal(api.diagnostics(actual.children).wasmCalls,2);
});

test('observable setters and duplicate children retain each per-axis update in source order',()=>{
  const {name}=axisExamples[0],run=axisReference[name];
  for(const mode of ['setter','duplicate','readonly']){
    const {api,actual,expected}=pair(),calls=[[],[]];
    for(const [i,root] of [actual,expected].entries()){
      const rotation=root.children[1].rotation;
      if(mode==='duplicate')root.children[2]=root.children[1];
      if(mode==='readonly')Object.defineProperty(rotation,'_y',{writable:false});
      if(mode==='setter')Object.defineProperty(rotation,'y',{
        get(){return this._y;},
        set(y){calls[i].push([this.x,this.y,root.children[1].quaternion.toArray()]);this._y=y;this._onChangeCallback();},
      });
    }
    if(mode==='readonly'){
      assert.throws(()=>api[name](actual),TypeError);
      assert.throws(()=>run(expected),TypeError);
    }else{api[name](actual);run(expected);}
    same(actual,expected);assert.deepEqual(calls[0],calls[1]);
    assert.equal(api.diagnostics(actual).fallbackCalls,1);
  }
});

test('a throwing second axis callback sees both intermediate rotations after one committed chunk',()=>{
  const {name}=axisExamples[0],{api,actual,expected}=pair(compiled.api,fourPageRows+2),calls=[[],[]];
  for(const [i,root] of [actual,expected].entries()){
    const child=root.children[fourPageRows],notify=child.rotation._onChangeCallback;
    child.rotation._onChange(()=>{
      notify();
      calls[i].push([root.children[0].rotation.x,child.rotation.toArray(),child.quaternion.toArray()]);
      if(calls[i].length===2)throw new Error('second axis');
    });
  }
  assert.throws(()=>api[name](actual),/second axis/);assert.throws(()=>axisReference[name](expected),/second axis/);
  same(actual,expected);assert.deepEqual(calls[0],calls[1]);
  assert.deepEqual(api.diagnostics(actual),{wasmCalls:1,objects:fourPageRows,fallbackCalls:1,lastFailure:'EULER_UPDATE_GUARD'});
});

test('repeated axes, computed increments and intervening observations retain their original loops',()=>{
  for(const body of ['m.rotation.x+=1;m.rotation.x-=2;', 'm.rotation.y+=step();', 'm.rotation.x+=1;read(m);m.rotation.z-=2;']){
    const source='function frame(g){for(let i=0;i<g.children.length;i++){const m=g.children[i];'+body+'}}';
    assert.equal(specializeEulerUpdateLoops(source,{runtimeModule:'./runtime.mjs'}).changed,false);
  }
});

test('H1 rows beyond the memory limit run in order across shared workspaces',()=>{
  const f=pair(compiled.api,fourPageRows+3);
  for(const root of [f.actual,f.expected]){
    // The last chunk must use the value that the first chunk just published.
    root.children[fourPageRows].userData.rotationSpeed=root.children[0].rotation;
    // A repeated target on the other side of the boundary executes twice.
    root.children[fourPageRows+1]=root.children[2];
  }
  for(let frame=1;frame<=2;frame++){
    advance(f);
    assert.deepEqual(f.api.diagnostics(f.actual),{
      wasmCalls:2*frame,objects:(fourPageRows+3)*frame,fallbackCalls:0,lastFailure:null,
    });
  }
});

test('H1 keeps one iteration budget across pages before publishing any objects',async()=>{
  const {api}=await fixture({maxMemoryPages:1,maxIterations:4000});
  const f=pair(api,4001);
  advance(f);
  assert.deepEqual(api.diagnostics(f.actual),{
    wasmCalls:0,objects:0,fallbackCalls:1,lastFailure:'EULER_UPDATE_ITERATION_LIMIT',
  });
  advance(f,4000);
  assert.deepEqual(api.diagnostics(f.actual),{wasmCalls:4,objects:4000,fallbackCalls:1,lastFailure:null});
  advance(f);
  assert.deepEqual(api.diagnostics(f.actual),{
    wasmCalls:4,objects:4000,fallbackCalls:2,lastFailure:'EULER_UPDATE_ITERATION_LIMIT',
  });
});

test('a late effect resumes the original suffix once, with the live control bound',()=>{
  const f=pair(compiled.api,fourPageRows+4),calls=[[],[]],expectedControl={count:f.actual.children.length};
  for(const [index,root] of [f.actual,f.expected].entries()){
    const rotation=root.children[fourPageRows+1].rotation,original=rotation._onChangeCallback;
    const control=index===0?f.api.controls():expectedControl;
    rotation._onChange(()=>{
      calls[index].push([root.children[0].rotation.x,root.children[fourPageRows].rotation.y]);
      original();control.count=fourPageRows+2;
    });
  }
  f.api.update(f.actual,f.actual.children.length);sourceUpdate(f.expected,expectedControl);
  same(f.actual,f.expected);assert.deepEqual(calls[0],calls[1]);assert.equal(calls[0].length,1);
  assert.deepEqual(f.api.diagnostics(f.actual),{
    wasmCalls:1,objects:fourPageRows,fallbackCalls:1,lastFailure:'EULER_UPDATE_GUARD',
  });
});

test('renamed source loops, cross-axis arithmetic and all six Euler orders retain exact public values',()=>{
  const f=pair(compiled.api,30);
  for(let frame=0;frame<4;frame++){
    f.api.mixed(f.actual,30);sourceMixed(f.expected,30);same(f.actual,f.expected);
  }
  assert.equal(f.api.diagnostics(f.actual).wasmCalls,4);
  for(const root of [f.actual,f.expected]){
    root.children[0].rotation._x=-0;root.children[0].userData.rotationSpeed._x=0;
    root.children[1].userData.rotationSpeed._y=NaN;root.children[2].userData.rotationSpeed._z=Infinity;
  }
  advance(f);
});

test('frame-scaled updates reread the step each call and preserve operand order across axes',()=>{
  const f=pair(compiled.api,30);
  for(const dt of [.25,-2,-0,Infinity,NaN]){
    f.api.scaled(f.actual,dt);sourceScaled(f.expected,dt);same(f.actual,f.expected);
  }
  assert.equal(f.api.diagnostics(f.actual).wasmCalls,5);
  assert.equal(f.api.diagnostics(f.actual).objects,150);
});

test('pinned Vector3 and Euler velocities may mix in one frame-scaled transaction',()=>{
  const f=pair(compiled.api,30);
  for(const [api,root] of [[f.api,f.actual],[reference,f.expected]]){
    const shared=new api.Vector3(-.5,.375,4);
    for(let i=0;i<root.children.length;i+=2)root.children[i].userData.rotationSpeed=shared;
  }
  f.api.scaled(f.actual,.25);sourceScaled(f.expected,.25);same(f.actual,f.expected);
  advance(f);
  assert.equal(f.api.diagnostics(f.actual).wasmCalls,2);assert.equal(f.api.diagnostics(f.actual).objects,60);
});

test('partial velocity updates retain the untouched axis, order, and out-of-bound children',()=>{
  const {api,actual,expected}=pair(compiled.api,13);
  for(const [classes,root] of [[api,actual],[reference,expected]]){
    root.children[0].rotation.y=-0;
    root.children[1].rotation.y=NaN;
    const shared=new classes.Vector3(.1,-2,.75);
    for(let i=0;i<12;i+=2)root.children[i].userData.rotationSpeed=shared;
  }
  for(const dt of [.25,-2,-0,Infinity,NaN]){
    api.axes(actual,12,dt);sourceAxes(expected,12,dt);same(actual,expected);
    assert.ok(Object.is(actual.children[0].rotation.y,-0));
  }
  assert.equal(api.diagnostics(actual).objects,60);
});

test('a velocity that aliases a target or coerces the step preserves sequential axis effects',()=>{
  for(const kind of ['self','later','earlier','coercion']){
    const {api,actual,expected}=pair(),traces=[[],[]];
    for(const [index,root] of [actual,expected].entries()){
      const child=root.children[1];
      const dt=kind==='coercion'?{valueOf(){traces[index].push(child.rotation.z);return traces[index].length;}}:.5;
      if(kind!=='coercion')child.userData.rotationSpeed=root.children[{self:1,later:2,earlier:0}[kind]].rotation;
      (index?sourceAxes:api.axes)(root,4,dt);
    }
    same(actual,expected);
    assert.deepEqual(traces[0],traces[1]);
    assert.equal(api.diagnostics(actual).wasmCalls,0,kind);
  }
});

test('foreign and accessor-backed Vector3 velocities preserve source observations',()=>{
  for(const mode of ['proxy','getter','coercion']){
    const f=pair(),calls=[0,0];
    for(const [index,[api,root]] of [[f.api,f.actual],[reference,f.expected]].entries()){
      const speed=new api.Vector3(.125,.25,-1);
      if(mode==='getter')Object.defineProperty(speed,'x',{get(){calls[index]++;return .75;}});
      if(mode==='coercion')speed.x={valueOf(){calls[index]++;return .5;}};
      root.children[1].userData.rotationSpeed=mode==='proxy'?new Proxy(speed,{
        get(target,key){calls[index]++;return Reflect.get(target,key);},
        getOwnPropertyDescriptor(){assert.fail('probed foreign velocity');},
      }):speed;
    }
    f.api.scaled(f.actual,.5);sourceScaled(f.expected,.5);same(f.actual,f.expected);
    assert.deepEqual(calls,mode==='proxy'?[3,3]:[2,2]);
    assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }
});

test('a coercing frame step keeps the original per-axis reads and effects',()=>{
  const f=pair(),calls=[0,0];
  const scale=index=>({valueOf(){return ++calls[index]/10;}});
  f.api.scaled(f.actual,scale(0));sourceScaled(f.expected,scale(1));same(f.actual,f.expected);
  assert.deepEqual(calls,[12,12]);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
});

test('loop-local and observable frame step expressions stay in the original loop',()=>{
  for(const step of ['i','child','speed','clock.delta','now()','unknownGlobal']){
    const source='function frame(group,clock,now){'+scaledLoop.replaceAll('dt',step)+'}';
    assert.equal(specializeEulerUpdateLoops(source,{runtimeModule:'./runtime.mjs'}).changed,false,step);
  }
});

test('current membership, count and shared read-only speed inputs are guarded afresh',()=>{
  const f=pair();advance(f,2);
  for(const root of [f.actual,f.expected]){
    root.children.reverse();root.children[1].userData.rotationSpeed=root.children[0].userData.rotationSpeed;
  }
  f.api.all(f.actual);new Function('group',childrenLoop)(f.expected);same(f.actual,f.expected);
  assert.deepEqual(f.api.diagnostics(f.actual),{wasmCalls:2,objects:6,fallbackCalls:0,lastFailure:null});
});

test('zero-trip and unusual numeric bounds preserve source behavior without speculative publication',()=>{
  for(const count of [0,-1,NaN,2.5]){
    const f=pair();advance(f,count);
    assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }
  const source='function update(){let count=0;'+childrenLoop.replace('group.children.length','count')+'let group;}';
  const result=specializeEulerUpdateLoops(source,{runtimeModule:'./runtime.mjs'});
  assert.equal(result.changed,true);
  // Input reads are caught independently of dispatch, so an unobserved TDZ
  // capture on a zero-trip source loop does not become an application error.
  const body=result.edits.find(edit=>edit.start!==edit.end).text;
  new Function('tryNative','let count=0;'+body.replace(/__f3d_euler_try_loop/g,'tryNative')+'let group;')(()=>assert.fail());
});

test('duplicate targets and speed aliases to earlier, later or current outputs keep source-order updates',()=>{
  for(const mode of ['duplicate','earlier','later','self']){
    const f=pair();
    for(const root of [f.actual,f.expected]){
      if(mode==='duplicate')root.children[1]=root.children[0];
      if(mode==='earlier')root.children[1].userData.rotationSpeed=root.children[0].rotation;
      if(mode==='later')root.children[0].userData.rotationSpeed=root.children[1].rotation;
      if(mode==='self')root.children[0].userData.rotationSpeed=root.children[0].rotation;
    }
    advance(f);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }
  const f=pair();
  for(const root of [f.actual,f.expected])Object.defineProperty(root.children[1],'quaternion',{value:root.children[0].quaternion});
  advance(f);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
});

test('getters and Proxy wrappers are observed only by the original loop, never by the guards',()=>{
  for(const mode of ['child','speed','component','children-slot']){
    const f=pair(),traces=[[],[]];
    for(const [index,root]of [f.actual,f.expected].entries()){
      if(mode==='child')root.children[1]=new Proxy(root.children[1],{get(target,key,receiver){traces[index].push(String(key));return Reflect.get(target,key,receiver);},
        getOwnPropertyDescriptor(){assert.fail('guard inspected an unwitnessed proxy');}});
      if(mode==='speed')root.children[1].userData.rotationSpeed=new Proxy(root.children[1].userData.rotationSpeed,
        {get(target,key,receiver){traces[index].push(String(key));return Reflect.get(target,key,receiver);},
          getOwnPropertyDescriptor(){assert.fail('guard inspected an unwitnessed proxy');}});
      if(mode==='component')Object.defineProperty(root.children[1].userData.rotationSpeed,'x',
        {get(){traces[index].push('x');return .25;}});
      if(mode==='children-slot'){
        const child=root.children[1];Object.defineProperty(root.children,1,{get(){traces[index].push('slot');return child;}});
      }
    }
    advance(f);assert.deepEqual(traces[0],traces[1]);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }
});

test('replaced source callbacks retain reentry and the exact intermediate update sequence',()=>{
  const f=pair(),traces=[[],[]],control={count:4};
  const expectedUpdate=(root,count)=>{control.count=count;sourceUpdate(root,control);};
  for(const [index,root]of [f.actual,f.expected].entries()){
    const rotation=root.children[0].rotation,original=rotation._onChangeCallback;let inside=false;
    rotation._onChange(()=>{
      traces[index].push(rotation.x);original();
      if(!inside){inside=true;(index===0?f.api.update:expectedUpdate)(root,1);inside=false;}
    });
  }
  f.api.update(f.actual,4);expectedUpdate(f.expected,4);same(f.actual,f.expected);assert.deepEqual(traces[0],traces[1]);
  assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);assert.equal(f.api.diagnostics(f.actual).fallbackCalls,2);
});

test('nonwritable later cells and invalid counts preserve original partial effects and errors',()=>{
  for(const invalidCount of [false,true]){
    const f=pair();
    if(!invalidCount)for(const root of [f.actual,f.expected])Object.defineProperty(root.children[2].rotation,'_y',{writable:false});
    const count=invalidCount?5:4;
    assert.throws(()=>f.api.update(f.actual,count),TypeError);
    assert.throws(()=>sourceUpdate(f.expected,{count}),TypeError);
    same(f.actual,f.expected);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }
});

test('native budget failure publishes nothing before the original loop executes once',()=>{
  const f=pair(limited.api);advance(f);
  assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);assert.equal(f.api.diagnostics(f.actual).fallbackCalls,1);
  assert.equal(f.api.diagnostics(f.actual).lastFailure,'KERNEL_EXECUTION_FAILED');
});

test('each admission starts fresh after a late alias refusal and after moving a mesh between groups',()=>{
  const a=pair(),b=pair();
  for(const [first,second] of [[a.actual,b.actual],[a.expected,b.expected]]){
    const moved=first.children[1];
    // Quaternion also has a transform-numeric allocation witness. Making its
    // public components own data values must not hide its identity as an output.
    for(const key of ['x','y','z'])Object.defineProperty(moved.quaternion,key,{value:.125,configurable:true});
    first.children.at(-1).userData.rotationSpeed=moved.quaternion;
    second.children[1].userData.rotationSpeed=first.children[0].userData.rotationSpeed;
  }
  advance(a);assert.equal(a.api.diagnostics(a.actual).wasmCalls,0);
  advance(b);assert.equal(b.api.diagnostics(b.actual).wasmCalls,1);
  for(const [first,second] of [[a.actual,b.actual],[a.expected,b.expected]]){
    first.children.at(-1).userData.rotationSpeed=second.children[1].userData.rotationSpeed;
    second.add(first.children[1]);
  }
  advance(a);advance(b);advance(a);
  assert.equal(a.api.diagnostics(a.actual).wasmCalls,2);
  assert.equal(b.api.diagnostics(b.actual).wasmCalls,2);
});

test('control accessors keep their source read/write frequency and do not gain guard observations',()=>{
  const f=pair(),control=f.api.controls(),original=Object.getOwnPropertyDescriptor(control,'count'),traces=[[],[]];
  const expectedControl={};
  for(const [index,object]of [control,expectedControl].entries()){
    let current=0;Object.defineProperty(object,'count',{configurable:true,
      get(){traces[index].push('get');return current;},set(value){traces[index].push('set');current=value;}});
  }
  try{
    f.api.update(f.actual,4);expectedControl.count=4;sourceUpdate(f.expected,expectedControl);same(f.actual,f.expected);
    assert.deepEqual(traces[0],traces[1]);assert.deepEqual(traces[0],['set','get','get','get','get','get']);
    assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }finally{Object.defineProperty(control,'count',original);}
});

test('replaced source methods preserve effects that change a later row input',()=>{
  for(const method of ['set','setFromEuler']){
    const f=pair(),traces=[[],[]];
    for(const [index,root]of [f.actual,f.expected].entries()){
      const target=method==='set'?root.children[0].rotation:root.children[0].quaternion,original=target[method];
      target[method]=function(...args){
        traces[index].push(method);root.children[1].userData.rotationSpeed.x+=.125;
        return Reflect.apply(original,this,args);
      };
    }
    advance(f);assert.deepEqual(traces[0],traces[1]);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }
});

test('changed trigonometric functions and Wasm constructors retain source execution without speculative calls',()=>{
  const f=pair(),cos=Math.cos;let calls=0;
  try{
    Math.cos=value=>{calls++;return cos(value);};advance(f);
    assert.equal(calls,24);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }finally{Math.cos=cos;}
  const Module=WebAssembly.Module;let initialized=0;
  try{
    WebAssembly.Module=function(...args){initialized++;return new Module(...args);};advance(f);
    assert.equal(initialized,0);assert.equal(f.api.diagnostics(f.actual).wasmCalls,0);
  }finally{WebAssembly.Module=Module;}
});

test('effectful, shadowed and unresolved source variants are left untouched',()=>{
  const base='function frame(group,count){'+childrenLoop.replace('group.children.length','count')+'}';
  for(const source of [
    base.replace('node.rotation.set(', 'effect();node.rotation.set('),
    base.replace('let i=0','var i=0'),
    base.replace('const node=group.children[i]','const group=group.children[i]').replaceAll('node.rotation','group.rotation').replace('node.userData','group.userData'),
    base.replace('const node=group.children[i]','const i=group.children[i]').replaceAll('node.rotation','i.rotation').replace('node.userData','i.userData'),
    base.replace('const delta=node.userData.rotationSpeed','const i=node.userData.rotationSpeed').replaceAll('delta.','i.'),
    base.replace('group,count','group').replaceAll('count','unresolved'),
    base+';eval("0");',
  ])assert.equal(specializeEulerUpdateLoops(source,{runtimeModule:'./runtime.mjs'}).changed,false,source);
});

test('escaped source bindings keep their identity in generated imports, captures and resume initializers',async()=>{
  const groupName='__f3d_euler_inp\\u0075ts_0',indexName='__f3d_euler_res\\u0075me_0';
  const source='const __f3d_euler_try_l\\u006fop=17;export function update('+groupName+'){'+
    childrenLoop.replace(/\bgroup\b/g,groupName).replace(/\bi\b/g,indexName)+
    'return __f3d_euler_try_l\\u006fop;}';
  const runtime='data:text/javascript,'+encodeURIComponent(
    'export const createEulerUpdatePlan=()=>({}),tryEulerUpdateLoop=()=>0,registerEulerUpdateData=x=>x;');
  const result=specializeEulerUpdateLoops(source,{runtimeModule:runtime});
  assert.equal(result.report.compiledLoops,1);
  let code=source;
  for(const edit of [...result.edits].sort((a,b)=>b.start-a.start))
    code=code.slice(0,edit.start)+edit.text+code.slice(edit.end);
  const compiled=await import('data:text/javascript,'+encodeURIComponent(result.header+code));
  const actual=group(reference),expected=group(reference);
  assert.equal(compiled.update(actual),17);sourceUpdate(expected,{count:expected.children.length});same(actual,expected);
});

test('shared resident rows adopt the operands of each call site and recheck overridden classes on the next frame',()=>{
  const {api,actual,expected}=pair(compiled.api,12);
  for(const count of [12,12,5,12]){
    api.mixed(actual,count);sourceMixed(expected,count);same(actual,expected);
    api.scaled(actual,0.75);sourceScaled(expected,0.75);same(actual,expected);
  }
  assert.equal(api.diagnostics(actual).wasmCalls,8);
  const calls=[0,0],prototypes=[api.Euler.prototype,reference.Euler.prototype];
  const original=prototypes.map(proto=>Object.getOwnPropertyDescriptor(proto,'x'));
  try{
    for(let i=0;i<2;i++)Object.defineProperty(prototypes[i],'x',{...original[i],
      get(){calls[i]++;return original[i].get.call(this);}});
    api.scaled(actual,0.5);sourceScaled(expected,0.5);same(actual,expected);
    assert.ok(calls[0]>0);assert.equal(calls[0],calls[1]);
    assert.equal(api.diagnostics(actual).wasmCalls,8);
  }finally{
    for(let i=0;i<2;i++)Object.defineProperty(prototypes[i],'x',original[i]);
  }
  api.scaled(actual,0.5);sourceScaled(expected,0.5);same(actual,expected);
  assert.equal(api.diagnostics(actual).wasmCalls,9);
});
