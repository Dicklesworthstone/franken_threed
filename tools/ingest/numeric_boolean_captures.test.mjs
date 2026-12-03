/** Live primitive capture profiles and transaction guards at ordinary call/loop boundaries. */
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {compileNumericCandidate} from './numeric_candidate.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {buildApplication} from './build_application.mjs';
import {createNumericDispatch, dispatchNumericCall, numericDispatchDiagnostics} from './numeric_dispatch.mjs';

const runtimeModule = new URL('./numeric_dispatch.mjs', import.meta.url).href;
let sequence = 0;
const load = source => import('data:text/javascript;base64,' + Buffer.from(source + '\n// capture ' + sequence++).toString('base64'));
async function application(source, options = {}) {
  const result = specializeNumericModule(source, {runtimeModule, ...options});
  return {...result, module:await load(result.code), reference:await load(source)};
}
function observe(t) {
  const Native = WebAssembly.Instance, counts = {calls:0};
  WebAssembly.Instance = function (...args) {
    const instance = Reflect.construct(Native, args);
    return {exports:{memory:instance.exports.memory, run(...values){counts.calls++;return instance.exports.run(...values);}}};
  };
  t.after(() => { WebAssembly.Instance = Native; });
  return counts;
}
function compare(app, Type, flag) {
  app.module.configure(flag); app.reference.configure(flag);
  const a = new Type([2,3]), expected = a.slice();
  assert.equal(app.module.run(a), app.reference.run(expected));
  assert.deepEqual(a, expected);
}
const MODULE_FLAG = [
  'let enabled=true;',
  'function integrate(value){return enabled===true ? value+1 : enabled ? value+2 : value;}',
  'function update(a){for(let i=0;i<a.length;i++)a[i]=integrate(a[i]);}',
  'export const run=a=>update(a);',
  'export const configure=value=>{enabled=value;};',
].join('\n');

test('live helper captures keep strict Number and Boolean variants across changing bindings', async t => {
  const counts = observe(t), app = await application(MODULE_FLAG);
  const candidate = app.report.candidates.find(item=>item.functionName==='update');
  assert.deepEqual(candidate.helperCaptures, ['enabled']);
  assert.deepEqual(candidate.helperCaptureKinds, ['scalar']);
  assert.equal(candidate.parameterTypes.at(-1), 'f64');
  assert.ok(candidate.variants.some(variant=>variant.parameterTypes.at(-1)==='boolean'));
  for (const Type of [Float32Array,Float64Array])
    for (const value of [false,true,0,1,-0,NaN]) compare(app,Type,value);
  assert.equal(counts.calls,12);
  for (const value of [new Boolean(true),{},'yes',undefined]) compare(app,Float64Array,value);
  assert.equal(counts.calls,12);
});

test('a Boolean helper environment is attempted even when Number capture compilation refuses', async t => {
  const counts=observe(t), source=[
    'let enabled=true;',
    'function step(a,i){let active=enabled;if(active)a[i]+=1;active=false;return active;}',
    'function update(a){for(let i=0;i<a.length;i++)step(a,i);}',
    'export const run=a=>update(a);export const configure=value=>{enabled=value;};',
  ].join('\n');
  const app=await application(source);
  assert.equal(app.report.candidates.find(item=>item.functionName==='update').parameterTypes.at(-1),'boolean');
  for(const Type of [Float32Array,Float64Array])for(const value of [true,false,0,1])compare(app,Type,value);
  assert.equal(counts.calls,4);
});

test('read-only callback inputs select native Boolean variants without lifting surrounding effects', async t => {
  const counts=observe(t), source=[
    'export function run(a,enabled,events){events.push("before");',
    'for(let i=0;i<a.length;i++){const active=enabled;if(active)a[i]+=1;}',
    'events.push(["after",...a]);}',
  ].join('\n');
  const app=await application(source,{loopIslands:true});
  const regions=app.report.loopIslands.candidates.filter(item=>item.route==='guarded-loop-wasm');
  assert.equal(regions.length,1);
  assert.ok(regions[0].variants.some(variant=>variant.parameterTypes.includes('boolean')));
  for(const Type of [Float32Array,Float64Array])for(const flag of [true,false,0,1]){
    const a=new Type([2,3]),b=a.slice(),events=[],expected=[];
    app.module.run(a,flag,events);app.reference.run(b,flag,expected);
    assert.deepEqual(a,b);assert.deepEqual(events,expected);
  }
  assert.equal(counts.calls,8);
});

test('read-only Boolean inputs coexist with transactional Number and Boolean outer state', async t => {
  const counts=observe(t), source=[
    'export function make(a,events){let total=0,touched=false;',
    'return {frame(enabled){events.push("before");',
    'for(let i=0;i<a.length;i++){if(enabled){a[i]+=1;total+=a[i];touched=true;}}',
    'events.push([total,touched]);return [total,touched];},read(){return [total,touched];}};}',
  ].join('\n');
  const app=await application(source,{loopIslands:true});
  const region=app.report.loopIslands.candidates.find(item=>item.route==='guarded-loop-wasm');
  assert.deepEqual(Object.fromEntries(region.scalarOutputs.map((name,i)=>[name,region.scalarOutputKinds[i]])),
    {total:'number',touched:'boolean'});
  for(const Type of [Float32Array,Float64Array]){
    const a=new Type([1,2]),b=a.slice(),events=[],expected=[];
    const actual=app.module.make(a,events),original=app.reference.make(b,expected);
    for(const flag of [true,false,0,1]){
      assert.deepEqual(actual.frame(flag),original.frame(flag));assert.deepEqual(actual.read(),original.read());
      assert.deepEqual(a,b);assert.deepEqual(events,expected);
    }
  }
  assert.equal(counts.calls,8);
});

test('initialization guards reread direct flags and both mutable scalar kinds without repacking state', async t => {
  const counts=observe(t), source=[
    'export function make(a,events){let enabled=true,total=0,touched=false;',
    'return {frame(){events.push("before");',
    'for(let i=0;i<a.length;i++){if(enabled){a[i]+=touched?2:1;total+=a[i];touched=true;}}',
    'events.push([total,touched]);return [total,touched];},',
    'configure(flag,sum,seen){enabled=flag;total=sum;touched=seen;},read(){return [enabled,total,touched];}};}',
  ].join('\n');
  // Change each capture family independently: another changed slot must not
  // hide a missing Number or Boolean state comparison.
  for(const changed of [[false,0,false],[true,7,false],[true,0,true],[false,7,true]]){
    const app=await application(source,{loopIslands:true});
    const a=new Float64Array([1,2]),b=a.slice(),events=[],expected=[];
    const actual=app.module.make(a,events),original=app.reference.make(b,expected);
    const Native=WebAssembly.Module;let initialized=0;
    function Module(...args){
      initialized++;actual.configure(...changed);
      return Reflect.construct(Native,args);
    }
    Object.setPrototypeOf(Module,Native);original.configure(...changed);
    const before=counts.calls;
    try{WebAssembly.Module=Module;assert.deepEqual(actual.frame(),original.frame());}
    finally{WebAssembly.Module=Native;}
    assert.equal(initialized,1);assert.equal(counts.calls,before);
    assert.deepEqual(actual.read(),original.read());assert.deepEqual(a,b);assert.deepEqual(events,expected);
    actual.configure(true,7,false);original.configure(true,7,false);
    assert.deepEqual(actual.frame(),original.frame());assert.deepEqual(a,b);assert.deepEqual(events,expected);
    assert.equal(counts.calls,before+1);
  }
});

test('helper-captured Boolean families revalidate outer state even without direct Boolean inputs', async t => {
  const counts=observe(t), source=[
    'let enabled=true;function step(x){return enabled?x+1:x;}',
    'export function make(a,events){let total=0,touched=false;',
    'return {frame(){events.push("before");',
    'for(let i=0;i<a.length;i++){a[i]=step(a[i])+(touched?2:1);total+=a[i];touched=true;}',
    'events.push([total,touched]);return [total,touched];},',
    'configure(sum,seen){total=sum;touched=seen;},read(){return [total,touched];}};}',
  ].join('\n');
  for(const changed of [[7,false],[0,true]]){
    const app=await application(source,{loopIslands:true});
    const region=app.report.loopIslands.candidates.find(item=>item.route==='guarded-loop-wasm');
    assert.deepEqual(region.helperCaptures,['enabled']);
    assert.ok(region.variants.some(variant=>variant.parameterTypes.at(-1)==='boolean'));
    assert.ok(region.variants.every(variant=>variant.parameterTypes.slice(0,-1).every(type=>type.endsWith('[]'))));
    const a=new Float64Array([1,2]),b=a.slice(),events=[],expected=[];
    const actual=app.module.make(a,events),original=app.reference.make(b,expected);
    const Native=WebAssembly.Module;let initialized=0;
    function Module(...args){initialized++;actual.configure(...changed);return Reflect.construct(Native,args);}
    Object.setPrototypeOf(Module,Native);original.configure(...changed);
    const before=counts.calls;
    try{WebAssembly.Module=Module;assert.deepEqual(actual.frame(),original.frame());}
    finally{WebAssembly.Module=Native;}
    assert.equal(initialized,1);assert.equal(counts.calls,before);
    assert.deepEqual(actual.read(),original.read());assert.deepEqual(a,b);assert.deepEqual(events,expected);
    assert.deepEqual(actual.frame(),original.frame());assert.deepEqual(a,b);assert.deepEqual(events,expected);
    assert.equal(counts.calls,before+1);
  }
});

test('read-only loop flag changes at instantiation fall back before any native writes', async t => {
  const counts=observe(t), source=[
    'export function make(a,events){let enabled=true;',
    'return {frame(){events.push("before");for(let i=0;i<a.length;i++)if(enabled)a[i]+=1;events.push("after");},',
    'configure(value){enabled=value;}};}',
  ].join('\n');
  const app=await application(source,{loopIslands:true});
  const a=new Float64Array([1,2]),b=a.slice(),events=[],expected=[];
  const actual=app.module.make(a,events),original=app.reference.make(b,expected);
  const Native=WebAssembly.Module;
  function Module(...args){actual.configure(false);return Reflect.construct(Native,args);}
  Object.setPrototypeOf(Module,Native);original.configure(false);
  try{WebAssembly.Module=Module;actual.frame();}
  finally{WebAssembly.Module=Native;}
  original.frame();assert.deepEqual(a,b);assert.deepEqual(events,expected);assert.equal(counts.calls,0);
});

test('hidden scalar capture guards distinguish true from one after memory growth and preserve original arity', () => {
  const source='function update(a,flag){for(let i=0;i<a.length;i++)if(flag===true)a[i]+=1;}';
  const numeric=compileNumericCandidate(source,{parameterTypes:['f64[]','f64']});
  const boolean=compileNumericCandidate(source,{parameterTypes:['f64[]','boolean']});
  let flag=true,calls=0,arity;
  function target(a){calls++;arity=arguments.length;for(let i=0;i<a.length;i++)if(flag===true)a[i]+=1;}
  const token=createNumericDispatch(target,numeric.wasm,[{parameterTypes:['f64[]','boolean'],bytes:boolean.wasm}],
    null,true,{parameterCount:1,captureCount:1,captureKinds:['scalar'],resolve:()=>[flag]});
  const a=new Float64Array(10000),grow=WebAssembly.Memory.prototype.grow;
  try{
    WebAssembly.Memory.prototype.grow=function(...args){flag=1;return Reflect.apply(grow,this,args);};
    dispatchNumericCall(token,target,[a]);
  }finally{WebAssembly.Memory.prototype.grow=grow;}
  assert.ok(a.every(value=>value===0));assert.equal(calls,1);assert.equal(arity,1);
  let stats=numericDispatchDiagnostics(token);
  const attempted=stats.variants.find(variant=>variant.kernel?.lastGuardFailure==='KERNEL_CAPTURE_BINDING');
  assert.ok(attempted);assert.equal(attempted.kernel.wasmCalls,0);
  dispatchNumericCall(token,target,[a]);flag=true;dispatchNumericCall(token,target,[a]);
  assert.ok(a.every(value=>value===1));assert.equal(calls,1);
  assert.throws(()=>createNumericDispatch(target,numeric.wasm,
    [{parameterTypes:['f64[]','f64[]'],bytes:numeric.wasm}],null,true,
    {parameterCount:1,captureCount:1,captureKinds:['scalar'],resolve:()=>[flag]}),TypeError);
});

test('capture writes and TDZ preserve original execution', async t => {
  const counts=observe(t), source=[
    'export function run(a,events){events.push("before");',
    'for(let i=0;i<a.length;i++)if(enabled)a[i]+=1;',
    'let enabled=true;events.push("after");}',
  ].join('\n');
  const app=await application(source,{loopIslands:true});
  const a=new Float64Array(),events=[],expected=[];
  app.module.run(a,events);app.reference.run(a,expected);assert.deepEqual(events,expected);
  const data=new Float64Array([1]),original=data.slice();
  assert.throws(()=>app.module.run(data,[]),ReferenceError);assert.throws(()=>app.reference.run(original,[]),ReferenceError);
  assert.deepEqual(data,original);assert.equal(counts.calls,0);
  const writes=await application([
    'let enabled=true;function step(x){enabled=!enabled;return enabled?x+1:x;}',
    'function update(a){for(let i=0;i<a.length;i++)a[i]=step(a[i]);}',
    'export const run=a=>update(a);',
  ].join('\n'),{loopIslands:true});
  const b=new Float64Array([1,2]),c=b.slice();writes.module.run(b);writes.reference.run(c);
  assert.deepEqual(b,c);assert.equal(counts.calls,0);
});

test('relocated lazy applications keep live imported flags on native and cold no-Wasm paths', async () => {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-boolean-captures-'));
  const source=path.join(root,'source'),output=path.join(root,'built'),moved=path.join(root,'relocated');
  fs.mkdirSync(source);fs.writeFileSync(path.join(root,'package.json'),'{"type":"module"}');
  fs.writeFileSync(path.join(source,'flags.mjs'),'export let enabled=true;export const configure=value=>{enabled=value;};');
  fs.writeFileSync(path.join(source,'entry.mjs'),'export {configure} from "./flags.mjs";export const load=()=>import("./update.mjs");');
  fs.writeFileSync(path.join(source,'update.mjs'),[
    'import {enabled} from "./flags.mjs";',
    'function step(x){return enabled===true?x+1:enabled?x+2:x;}',
    'function update(a){for(let i=0;i<a.length;i++)a[i]=step(a[i]);}',
    'export function frame(a,events){events.push("before");update(a);events.push(["after",...a]);}',
  ].join('\n'));
  const built=await buildApplication(path.join(source,'entry.mjs'),output,{specializeNumeric:true});
  assert.ok(built.numericSpecialization.compiledKernels>0);fs.cpSync(output,moved,{recursive:true});
  const candidate=pathToFileURL(path.join(moved,built.entryFiles[0])).href;
  const reference=pathToFileURL(path.join(source,'entry.mjs')).href;
  const script=[
    'import assert from "node:assert/strict";const disabled=process.argv[1]==="disabled";let calls=0;',
    'if(disabled)globalThis.WebAssembly=undefined;else{const Native=WebAssembly.Instance;WebAssembly.Instance=function(...args){',
    'const instance=Reflect.construct(Native,args);return {exports:{memory:instance.exports.memory,run(...values){calls++;return instance.exports.run(...values);}}};};}',
    'const actual=await import(process.argv[2]),expected=await import(process.argv[3]),aModule=await actual.load(),bModule=await expected.load();',
    'for(const Type of [Float32Array,Float64Array]){const a=new Type([1,2]),b=a.slice(),events=[],trace=[];',
    'for(const flag of [false,true,0,1]){actual.configure(flag);expected.configure(flag);aModule.frame(a,events);bModule.frame(b,trace);assert.deepEqual(a,b);assert.deepEqual(events,trace);}}',
    'assert.equal(calls,disabled?0:8);console.log(JSON.stringify({calls,disabled}));',
  ].join('\n');
  for(const mode of ['native','disabled']){
    const child=spawnSync(process.execPath,['--max-old-space-size=384','--input-type=module','-e',script,mode,candidate,reference],
      {encoding:'utf8',timeout:30000});
    assert.equal(child.status,0,child.stderr+child.stdout);
    assert.deepEqual(JSON.parse(child.stdout),{calls:mode==='native'?8:0,disabled:mode==='disabled'});
  }
});
