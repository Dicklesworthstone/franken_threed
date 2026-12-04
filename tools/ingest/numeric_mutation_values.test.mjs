/** Source-valued mutations run inside real Wasm and retain source transactions. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import test from 'node:test';
import {compileNumericCandidate} from './numeric_candidate.mjs';
import {NumericKernelCompileError} from './numeric_kernel.mjs';
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {buildApplication} from './build_application.mjs';

const original = source => Function(`'use strict';return (${source});`)();
const same = (actual,expected) => {
  assert.equal(actual.length,expected.length);
  for(let i=0;i<actual.length;i++)assert.ok(Object.is(actual[i],expected[i]),
    `element ${i}: ${actual[i]} versus ${expected[i]}, including zero sign`);
};
const compile = (source,parameterTypes,options={}) => compileNumericCandidate(source,{parameterTypes,...options});
const values = [-0,0,1,-1,0.5,-0.5,127,255,32767,65535,2147483647,4294967295,
  16777216,Number.MAX_SAFE_INTEGER,Number.MIN_VALUE,Number.MAX_VALUE,Infinity,-Infinity,NaN];

test('geometry cursor writes and comma-valued accumulation retain original counts and untouched output',()=>{
  const source=`function write(out,input){let cursor=0,total=0;
    for(let i=0;i<input.length;i++){out[cursor++]=input[i];out[cursor++]=(total+=input[i],total);}
    return cursor;}`;
  const artifact=compile(source,['f64[]','f64[]']);
  const kernel=instantiateNumericKernel(artifact.wasm),input=new Float64Array([2,3,-1]);
  const actual=new Float64Array(9).fill(91),expected=actual.slice();
  assert.equal(kernel.run(actual,input),original(source)(expected,input));same(actual,expected);
  same(actual,[2,2,3,5,-1,4,91,91,91]);
  assert.deepEqual(WebAssembly.Module.imports(new WebAssembly.Module(artifact.wasm)),[]);
  assert.equal(kernel.diagnostics.wasmCalls,1);assert.equal(kernel.diagnostics.fallbackCalls,0);
});

for(const operator of ['++','--'])for(const prefix of [true,false])
test(`scalar ${prefix?'prefix':'postfix'} ${operator} preserves source Number result`,()=>{
  const update=prefix?`${operator}x`:`x${operator}`;
  const source=`function update(out,x){for(let i=0;i<out.length;i++)out[i]=${update};return x;}`;
  const artifact=compile(source,['f64[]','f64']),kernel=instantiateNumericKernel(artifact.wasm);
  for(const x of values){
    const a=new Float64Array(3),b=a.slice();
    assert.ok(Object.is(kernel.run(a,x),original(source)(b,x)));same(a,b);
  }
  assert.equal(kernel.diagnostics.wasmCalls,values.length);
});

const mutate=`function mutate(out,a,i){const before=a[i];
  out[i*5]=a[i]++;out[i*5+1]=++a[i];out[i*5+2]=(a[i]=before+0.5);
  out[i*5+3]=(a[i]+=1);out[i*5+4]=(a[i]=-0);}`;
for(const [ArrayType,type] of [[Float64Array,'f64[]'],[Float32Array,'f32[]'],
  [Int8Array,'i8[]'],[Uint8Array,'u8[]'],[Uint8ClampedArray,'u8c[]'],
  [Int16Array,'i16[]'],[Uint16Array,'u16[]'],[Int32Array,'i32[]'],[Uint32Array,'u32[]']])
for(const helper of [false,true])
test(`${ArrayType.name} ${helper?'helper':'root'} mutation returns the Number before storage conversion`,()=>{
  const body=mutate.slice(mutate.indexOf('{')+1,-1);
  const source=`function update(out,a){for(let i=0;i<a.length;i++){${helper?'mutate(out,a,i);':body}}}`;
  const helpers=helper?new Map([['mutate',mutate]]):new Map();
  const artifact=compile(source,['f64[]',type],{generalControl:true,helperSources:helpers});
  const kernel=instantiateNumericKernel(artifact.wasm);
  const a=new ArrayType(values),b=a.slice(),out=new Float64Array(a.length*5),expected=out.slice();
  const reference=Function(`${helper?mutate:''};return (${source});`)();
  reference(expected,b);kernel.run(out,a);same(out,expected);same(a,b);
  assert.equal(kernel.diagnostics.wasmCalls,1);assert.equal(kernel.diagnostics.fallbackCalls,0);
});

test('computed mutation targets and nested compound RHS effects execute once in order',()=>{
  const source=`function update(a,trace){let cursor=0;for(let k=0;k<1;k++){
    a[cursor++]+=(a[cursor++]=5,++a[0]);
    trace[0]=(cursor+=2);trace[1]=cursor;trace[2]=(cursor*=cursor++);trace[3]=cursor;
  }return cursor;}`;
  const artifact=compile(source,['f64[]','f64[]'],{generalControl:true});
  const kernel=instantiateNumericKernel(artifact.wasm),a=new Float64Array([3,7]),b=a.slice();
  const trace=new Float64Array(4),expected=trace.slice();
  assert.equal(kernel.run(a,trace),original(source)(b,expected));same(a,b);same(trace,expected);
  same(a,[7,5]);same(trace,[4,4,16,16]);assert.equal(kernel.diagnostics.wasmCalls,1);
});

for(const operator of ['+=','-=','*=','/=','%=','**=','&=','|=','^=','<<=','>>=','>>>='])
test(`${operator} expressions retain the unconverted Number in root and helper assignments`,()=>{
  const helper=`function change(a,index,n){return a[index] ${operator} n;}`;
  const source=`function update(out,a,n){for(let i=0;i<a.length;i++){
    out[i*2]=(a[i] ${operator} n);out[i*2+1]=change(a,i,n);}}`;
  const artifact=compile(source,['f64[]','f32[]','f64'],{generalControl:true,helperSources:new Map([['change',helper]])});
  const kernel=instantiateNumericKernel(artifact.wasm),reference=Function(`${helper};return (${source});`)();
  for(const n of [0,-0,1.5,-3,Infinity,NaN]){
    const a=new Float32Array(values),b=a.slice(),out=new Float64Array(a.length*2),expected=out.slice();
    reference(expected,b,n);kernel.run(out,a,n);same(out,expected);same(a,b);
  }
  assert.equal(kernel.diagnostics.wasmCalls,6);assert.equal(kernel.diagnostics.fallbackCalls,0);
});

test('source helper call arguments and Math operands observe each prior mutation',()=>{
  const helper='function join(a,b,c){return a*100+b*10+c;}';
  const source=`function update(a){let cursor=0;for(let i=0;i<a.length;i++){
    a[i]=join(cursor++,++cursor,(cursor+=2))+Math.max(cursor++,++cursor,(cursor+=2));
  }return cursor;}`;
  const artifact=compile(source,['f64[]'],{allowMath:true,helperSources:new Map([['join',helper]])});
  const kernel=instantiateNumericKernel(artifact.wasm,{resolveMath:()=>Math});
  const a=new Float64Array(3),b=a.slice(),reference=Function(`${helper};return (${source});`)();
  assert.equal(kernel.run(a),reference(b));same(a,b);assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('assignments and increments in convergence predicates preserve each test and iteration',()=>{
  const source=`function converge(out,error,epsilon){let count=0;
    while((error=error*0.5)>epsilon){out[count++]=error;}
    out[count]=(count+=1,error);return count;}`;
  const artifact=compile(source,['f64[]','f64','f64'],{generalControl:true});
  const kernel=instantiateNumericKernel(artifact.wasm),a=new Float64Array(12).fill(-7),b=a.slice();
  assert.equal(kernel.run(a,64,0.5),original(source)(b,64,0.5));same(a,b);
  assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('overlapping views retain ordered postfix reads and writes',()=>{
  const source='function update(out,input){let cursor=0;for(let i=0;i<out.length;i++)out[i]=input[cursor++]++;return cursor;}';
  const artifact=compile(source,['f64[]','f64[]']);
  const kernel=instantiateNumericKernel(artifact.wasm,{preserveAliasing:true});
  for(const [start,end] of [[0,1],[1,0],[0,0]]){
    const a=new Float64Array([1,2,3,4,5]),b=a.slice();
    assert.equal(kernel.run(a.subarray(start,start+4),a.subarray(end,end+4)),
      original(source)(b.subarray(start,start+4),b.subarray(end,end+4)));same(a,b);
  }
  assert.equal(kernel.diagnostics.wasmCalls,3);assert.equal(kernel.diagnostics.fallbackCalls,0);
});

test('short-circuit mutation preserves skipped bytes and exposes no partial late bounds work',()=>{
  const source='function update(out,input){let cursor=0;for(let i=0;i<out.length;i++)out[i]=out[i]||(input[cursor++]++);return cursor;}';
  const artifact=compile(source,['f64[]','f64[]']);
  let calls=0;const reference=original(source),kernel=instantiateNumericKernel(artifact.wasm,
    {fallback(...args){calls++;return reference(...args);}});
  const skipped=new Float64Array([3,4]),empty=new Float64Array();
  assert.equal(kernel.run(skipped,empty),0);same(skipped,[3,4]);assert.equal(calls,0);
  const a=new Float64Array([0,0,0]),b=a.slice(),input=new Float64Array([2]),expected=input.slice();
  assert.equal(kernel.run(a,input),reference(b,expected));same(a,b);same(input,expected);
  assert.equal(input[0],3);assert.equal(calls,1);
  assert.equal(kernel.diagnostics.wasmCalls,1);assert.equal(kernel.diagnostics.fallbackCalls,1);
});

test('work-budget rollback restores initial scalar/array state before the original callback',()=>{
  const source='function update(a,n){while(--n>0)a[0]+=n;return n;}';
  const artifact=compile(source,['f64[]','f64'],{generalControl:true,maxIterations:2});
  let calls=0;const reference=original(source),kernel=instantiateNumericKernel(artifact.wasm,
    {fallback(...args){calls++;return reference(...args);}});
  const a=new Float64Array([1]),b=a.slice();
  assert.equal(kernel.run(a,6),reference(b,6));same(a,b);assert.equal(a[0],16);
  assert.equal(calls,1);assert.equal(kernel.diagnostics.wasmCalls,0);
});

test('guard fallback preserves original accessor reads, writes, coercion and thrown partial effects',()=>{
  const source='function update(out,input){let cursor=0;for(let i=0;i<out.length;i++)out[i]=input[cursor++]++;}';
  const artifact=compile(source,['f64[]','f64[]']);
  const failure=new Error('original getter');let reads=0,writes=0,conversions=0,calls=0,value;
  const input={get 0(){reads++;return {valueOf(){conversions++;return 7;}};},set 0(next){writes++;value=next;},
    get 1(){reads++;throw failure;}};
  const kernel=instantiateNumericKernel(artifact.wasm,{fallback(...args){calls++;return original(source)(...args);}});
  const out=new Float64Array([0,0]);assert.throws(()=>kernel.run(out,input),error=>error===failure);
  same(out,[7,0]);assert.deepEqual([reads,writes,conversions,calls,value],[2,1,1,1,8]);
  assert.equal(kernel.diagnostics.wasmCalls,0);
});

for(const [source,types] of [
  ['function bad(a){const cursor=0;for(let i=0;i<a.length;i++)a[i]=cursor++;}',['f64[]']],
  ['function bad(a,flag){for(let i=0;i<a.length;i++)a[i]=++flag;}',['f64[]','boolean']],
  ['function bad(a,b){for(let i=0;i<a.length;i++)a[i]=(a=b);}', ['f64[]','f64[]']],
  ['function bad(a){for(let i=0;i<a.length;i++)a[i]=object.value++;}', ['f64[]']],
])test(`non-Number or unowned mutation retains source: ${source}`,()=>{
  assert.throws(()=>compile(source,types,{generalControl:true}),NumericKernelCompileError);
});

test('captured callback cursors materialize after native execution and original fallback',async t=>{
  const source=`export function create(a){let cursor=0,total=0;return {tick(input){
    for(let i=0;i<input.length;i++)a[cursor++]=(total+=input[i]);return [cursor,total];
  },read(){return [cursor,total];}};}`;
  const runtimeModule=new URL('./numeric_dispatch.mjs',import.meta.url).href;
  const result=specializeNumericModule(source,{loopIslands:true,runtimeModule});
  assert.equal(result.report.loopIslands.candidates.filter(item=>item.route==='guarded-loop-wasm').length,1);
  const Native=WebAssembly.Instance;let nativeCalls=0;
  t.after(()=>{WebAssembly.Instance=Native;});
  WebAssembly.Instance=function(...args){const instance=Reflect.construct(Native,args);
    return {exports:{memory:instance.exports.memory,run(...values){nativeCalls++;return instance.exports.run(...values);}}};};
  const load=code=>import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
  const actual=await load(result.code),reference=await load(source),a=new Float64Array(5),b=a.slice();
  const c=actual.create(a),r=reference.create(b);
  for(const input of [new Float64Array([1,2]),new Float32Array([3]),new Float64Array([4,5,6])]){
    assert.deepEqual(c.tick(input),r.tick(input));assert.deepEqual(c.read(),r.read());same(a,b);
  }
  assert.equal(nativeCalls,3,'includes the last private attempt whose bounds failure retains the original loop');
});

test('ordinary source builds retain native geometry writers after relocation and without Wasm',async t=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-mutation-values-'));
  const source=`export function write(out,input){let cursor=0;for(let i=0;i<input.length;i++){
    out[cursor++]=input[i];out[cursor++]=(input[i]**2);}return cursor;}
    export function run(out,input){const count=write(out,input);return {count};}`;
  const entry=path.join(root,'source.mjs');fs.writeFileSync(entry,source);
  const build=await buildApplication(entry,path.join(root,'build'),{specializeNumeric:true});
  assert.ok(build.numericSpecialization.compiledKernels>0);
  const relocated=path.join(root,'relocated');fs.renameSync(build.outDir,relocated);
  fs.renameSync(entry,path.join(root,'source-unavailable.mjs'));
  const url=pathToFileURL(path.join(relocated,build.entryFiles[0])).href;
  const Native=WebAssembly.Instance;let nativeCalls=0;
  t.after(()=>{WebAssembly.Instance=Native;});
  WebAssembly.Instance=function(...args){const instance=Reflect.construct(Native,args);
    return {exports:{memory:instance.exports.memory,run(...values){nativeCalls++;return instance.exports.run(...values);}}};};
  const module=await import(url),out=new Float32Array(6),input=new Float32Array([2,3,4]);
  assert.deepEqual(module.run(out,input),{count:6});same(out,[2,4,3,9,4,16]);assert.equal(nativeCalls,1);
  const retained=spawnSync(process.execPath,['--input-type=module','--eval',
    `globalThis.WebAssembly=undefined;const {run}=await import(${JSON.stringify(url)});
      const a=new Float32Array(6),input=new Float32Array([2,3,4]);console.log(JSON.stringify({...run(a,input),array:[...a]}));`],
    {encoding:'utf8'});
  assert.equal(retained.status,0,retained.stderr);
  assert.deepEqual(JSON.parse(retained.stdout),{count:6,array:[2,4,3,9,4,16]});
});
