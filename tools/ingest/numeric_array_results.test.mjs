/** Whole numeric writers return the exact source argument after publication. */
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
const compile = (source, parameterTypes, options = {}) => {
  const artifact = compileNumericCandidate(source, {parameterTypes, ...options});
  assert.equal(WebAssembly.validate(artifact.wasm), true);
  assert.equal(artifact.manifest.resultType, 'array');
  return artifact;
};
const layouts = [[Float64Array,'f64[]'],[Float32Array,'f32[]'],[Int8Array,'i8[]'],
  [Uint8Array,'u8[]'],[Uint8ClampedArray,'u8c[]'],[Int16Array,'i16[]'],
  [Uint16Array,'u16[]'],[Int32Array,'i32[]'],[Uint32Array,'u32[]']];

for (const [Type, type] of layouts) test(`${Type.name} writer returns the unchanged destination object from real Wasm`, () => {
  const source = 'function write(out,input){for(let i=0;i<out.length;i++)out[i]=input[i]/2;return out;}';
  const artifact = compile(source, [type,type]), kernel = instantiateNumericKernel(artifact.wasm);
  assert.equal(artifact.manifest.resultParameter, 0);
  assert.deepEqual(WebAssembly.Module.imports(new WebAssembly.Module(artifact.wasm)), []);
  for (const values of [[],[-0,0,1,-1,0.5,255,65535,Infinity,-Infinity,NaN]]) {
    const input = new Type(values), out = new Type(input.length), expected = out.slice();
    original(source)(expected,input);
    assert.equal(kernel.run(out,input), out);
    assert.deepEqual(out, expected);
  }
  assert.equal(kernel.diagnostics.wasmCalls, 2);
  assert.equal(kernel.diagnostics.fallbackCalls, 0);
});

test('borrowed results preserve argument identity even when two distinct views have the same packed pointer', () => {
  const source = 'function write(out,input){for(let i=0;i<out.length;i++)out[i]+=input[i];return input;}';
  const artifact = compile(source, ['f64[]','f64[]']);
  assert.equal(artifact.manifest.resultParameter, 1);
  const kernel = instantiateNumericKernel(artifact.wasm, {preserveAliasing:true});
  for (const [start,end] of [[0,0],[0,1],[1,0]]) {
    const data = new Float64Array([1,2,3,4,5]), expected = data.slice();
    const out = data.subarray(start,start+4), input = data.subarray(end,end+4);
    assert.notEqual(out,input);
    original(source)(expected.subarray(start,start+4),expected.subarray(end,end+4));
    assert.equal(kernel.run(out,input),input);
    assert.deepEqual(data,expected);
  }
  assert.equal(kernel.diagnostics.wasmCalls,3);
});

test('early returns, guarded methods and closed void helpers publish before returning the original argument', () => {
  const helper = 'function scale(out,input){for(let i=0;i<out.length;i++)out[i]=input[i]*2;}';
  const source = 'function write(out,input,skip){if(skip)return out;scale(out,input);out.fill(7,1,2);return out;}';
  const artifact = compile(source,['f64[]','f64[]','boolean'],{helperSources:new Map([['scale',helper]])});
  const kernel = instantiateNumericKernel(artifact.wasm);
  const out = new Float64Array([1,2,3]), input = new Float64Array([4,5,6]);
  assert.equal(kernel.run(out,input,true),out);assert.deepEqual([...out],[1,2,3]);
  assert.equal(kernel.run(out,input,false),out);assert.deepEqual([...out],[8,7,12]);
  assert.equal(kernel.diagnostics.wasmCalls,2);
  const identity = instantiateNumericKernel(compile('function identity(input){return input;}',['f64[]']).wasm);
  assert.equal(identity.run(input),input);assert.equal(identity.diagnostics.wasmCalls,1);
});

test('discarded and forwarded helper results close whole graphs with reordered arguments and exact view identities', () => {
  const helperSources=new Map([
    ['write','function write(out,input){for(let i=0;i<out.length;i++)out[i]+=input[i];return out;}'],
    ['forward','function forward(input,out,skip){if(skip)return out;return write(out,input);}'],
    ['chain','function chain(out,input,skip){forward(input,out,skip);return forward(input,out,skip);}'],
  ]);
  const source='function update(input,out,skip){return chain(out,input,skip);}';
  const reference=Function([...helperSources.values()].join('\n')+'\nreturn ('+source+');')();
  for(const [Type,type] of layouts){
    const artifact=compile(source,[type,type,'boolean'],{helperSources});
    assert.equal(artifact.manifest.resultParameter,1);
    assert.deepEqual(artifact.helpers.map(({name,resultType,resultParameter})=>({name,resultType,resultParameter})),[
      {name:'chain',resultType:'array',resultParameter:0},
      {name:'forward',resultType:'array',resultParameter:1},
      {name:'write',resultType:'array',resultParameter:0},
    ]);
    const kernel=instantiateNumericKernel(artifact.wasm,{preserveAliasing:true});
    for(const skip of [false,true]){
      const data=new Type([1,2,3]),expected=data.slice();
      const input=new Type(data.buffer),out=new Type(data.buffer);
      assert.notEqual(input,out);
      reference(new Type(expected.buffer),new Type(expected.buffer),skip);
      assert.equal(kernel.run(input,out,skip),out);assert.deepEqual(data,expected);
    }
    assert.equal(kernel.diagnostics.wasmCalls,2);assert.equal(kernel.diagnostics.fallbackCalls,0);
  }
});

test('forwarded result calls evaluate scalar arguments once from left to right within the shared transaction', () => {
  const helperSources=new Map([
    ['next','function next(trace){trace[0]+=1;return trace[0];}'],
    ['write','function write(input,out,left,right){for(let i=0;i<out.length;i++)out[i]+=input[i]+left*10+right;return out;}'],
    ['forward','function forward(out,input,left,right){return write(input,out,left,right);}'],
  ]);
  const source='function update(out,input,trace){return forward(out,input,next(trace),next(trace));}';
  const reference=Function([...helperSources.values()].join('\n')+'\nreturn ('+source+');')();
  let fallbacks=0;
  const kernel=instantiateNumericKernel(compile(source,['f64[]','f64[]','f64[]'],{helperSources}).wasm,
    {fallback(...args){fallbacks++;assert.deepEqual([...args[0]],[7,8]);assert.equal(args[2][0],0);return reference(...args);}});
  for(const input of [new Float64Array([1,2]),new Float64Array([1])]){
    const out=new Float64Array([7,8]),expected=out.slice(),trace=new Float64Array([0]),expectedTrace=trace.slice();
    reference(expected,input,expectedTrace);
    assert.equal(kernel.run(out,input,trace),out);assert.deepEqual(out,expected);assert.deepEqual(trace,expectedTrace);
    assert.equal(trace[0],2);
  }
  assert.equal(fallbacks,1);assert.equal(kernel.diagnostics.wasmCalls,1);assert.equal(kernel.diagnostics.fallbackCalls,1);
});

test('discarded borrowed helper results can consume local views without escaping their identity', () => {
  const helperSources=new Map([['write','function write(out){out[0]+=2;return out;}']]);
  const source='function update(out){const view=out.subarray(1);write(view);return out;}';
  const kernel=instantiateNumericKernel(compile(source,['f64[]'],{helperSources}).wasm),out=new Float64Array([3,4]);
  assert.equal(kernel.run(out),out);assert.deepEqual([...out],[3,6]);assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('helper result forwarding refuses reference escapes, rebinding, shadowing and Number coercions', () => {
  for(const body of ['if(flag)return out;return input;','out=input;return out;',
    '{const out=input;return out;}return out;','const view=out;return view;','return out.subarray(0);']){
    const helperSources=new Map([['choose',`function choose(out,input,flag){${body}}`]]);
    assert.throws(()=>compileNumericCandidate('function update(out,input,flag){return choose(out,input,flag);}',
      {parameterTypes:['f64[]','f64[]','f64'],helperSources}),NumericKernelCompileError);
  }
  const helperSources=new Map([['keep','function keep(out){return out;}']]);
  for(const body of ['return keep(out)+1;','return keep(out)?1:0;','const view=keep(out);return out;',
    'const view=out;return keep(view);','return keep(out.subarray(0));','out=input;return keep(out);'])
    assert.throws(()=>compileNumericCandidate(`function update(out,input){${body}}`,
      {parameterTypes:['f64[]','f64[]'],helperSources}),NumericKernelCompileError);
});

test('late bounds and work-budget refusal execute the original once with no private stores published', () => {
  for (const [source,types,args,options] of [
    ['function write(out,input){for(let i=0;i<out.length;i++)out[i]+=input[i];return out;}',
      ['f64[]','f64[]'],[new Float64Array([7,8,9]),new Float64Array([2])],{}],
    ['function write(out,n){for(let i=0;i<n;i++)out[0]+=i;return out;}',
      ['f64[]','f64'],[new Float64Array([7]),6],{maxIterations:2}],
  ]) {
    const before=args[0].slice(), expected=args[0].slice(), reference=original(source);
    reference(expected,args[1]);let calls=0;
    const kernel=instantiateNumericKernel(compile(source,types,options).wasm,{fallback(...values){
      calls++;assert.equal(values[0],args[0]);assert.deepEqual(values[0],before);return reference(...values);
    }});
    assert.equal(kernel.run(...args),args[0]);assert.deepEqual(args[0],expected);
    assert.equal(calls,1);assert.equal(kernel.diagnostics.wasmCalls,0);
    assert.equal(kernel.diagnostics.fallbackCalls,1);assert.equal(kernel.diagnostics.copiedBytes,0);
  }
});

test('ordinary objects retain original identity, getter order, exceptions and source partial effects', () => {
  const source='function write(out,input){for(let i=0;i<out.length;i++)out[i]+=input[i];return out;}';
  let calls=0,reads=0;const reference=original(source);
  const kernel=instantiateNumericKernel(compile(source,['f64[]','f64[]']).wasm,
    {fallback(...args){calls++;return reference(...args);}});
  const plain=[3,4];assert.equal(kernel.run(plain,[1,2]),plain);assert.deepEqual(plain,[4,6]);
  const failure=new Error('original getter'),out=new Float64Array([3,4]);
  const input={get 0(){reads++;return 2;},get 1(){reads++;throw failure;}};
  assert.throws(()=>kernel.run(out,input),error=>error===failure);
  assert.deepEqual([...out],[5,4]);assert.equal(reads,2);assert.equal(calls,2);
  assert.equal(kernel.diagnostics.wasmCalls,0);assert.equal(kernel.diagnostics.fallbackCalls,2);
});

for (const body of [
  'if(flag)return a;return b;', 'if(flag)return 1;return a;',
  'if(flag)return true;return a;', 'a=b;return a;',
  '{const a=b;return a;}return a;', 'const view=a;return view;',
  'return a.subarray(0);',
]) test(`unproven array identity retains the source: ${body}`, () => {
  assert.throws(()=>compileNumericCandidate(`function write(a,b,flag){${body}}`,
    {parameterTypes:['f64[]','f64[]','f64']}),NumericKernelCompileError);
});

function changeManifest(artifact, update) {
  const manifest=structuredClone(artifact.manifest);update(manifest);
  const u32=value=>{const bytes=[];do{const byte=value&127;value>>>=7;bytes.push(byte|(value?128:0));}while(value);return bytes;};
  let offset=8,start;
  while(offset<artifact.wasm.length){start=offset;const id=artifact.wasm[offset++];let size=0,shift=0,byte;
    do{byte=artifact.wasm[offset++];size+=(byte&127)*2**shift;shift+=7;}while(byte&128);
    if(id===0)break;offset+=size;
  }
  const name=new TextEncoder().encode('f3d.numeric-kernel');
  const content=[...u32(name.length),...name,...new TextEncoder().encode(JSON.stringify(manifest))];
  return new Uint8Array([...artifact.wasm.subarray(0,start),0,...u32(content.length),...content]);
}

test('borrowed result metadata and returned tags are validated before any store is published', () => {
  const source='function write(out,input,n){out[0]+=n;return out;}';
  const artifact=compile(source,['f64[]','f64[]','f64']);
  for(const value of [undefined,null,-1,0.5,2,3,'0'])
    assert.throws(()=>instantiateNumericKernel(changeManifest(artifact,m=>{m.resultParameter=value;})),{code:'KERNEL_ABI_MISMATCH'});
  assert.throws(()=>instantiateNumericKernel(changeManifest(artifact,m=>{m.resultType='f64';})),{code:'KERNEL_ABI_MISMATCH'});
  const wrong=changeManifest(artifact,m=>{m.resultParameter=1;});
  const out=new Float64Array([3]),input=new Float64Array([8]);
  assert.throws(()=>instantiateNumericKernel(wrong).run(out,input,2),{code:'KERNEL_ABI_MISMATCH'});
  assert.deepEqual([...out],[3]);let calls=0;
  const retained=instantiateNumericKernel(wrong,{fallback(...args){calls++;assert.equal(out[0],3);return original(source)(...args);}});
  assert.equal(retained.run(out,input,2),out);assert.deepEqual([...out],[5]);assert.equal(calls,1);
  assert.equal(retained.diagnostics.wasmCalls,0);assert.equal(retained.diagnostics.fallbackCalls,1);
});

test('production builds preserve fluent array results after relocation and on cold no-Wasm startup', async t => {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-array-results-'));
  const source=`function copy(out,input){for(let i=0;i<out.length;i++)out[i]=input[i]*2;return out;}
    function forward(input,out){return copy(out,input);}
    export function write(out,input){return forward(input,out);}
    export function run(out,input){return write(out,input).fill(11,1,2);}`;
  const candidate=specializeNumericModule(source).report.candidates.find(item=>item.functionName==='write');
  assert.equal(candidate.route,'guarded-numeric-wasm');assert.equal(candidate.resultType,'array');
  assert.deepEqual(candidate.scalarHelpers.map(item=>[item.name,item.resultType]),[['forward','array'],['copy','array']]);
  const entry=path.join(root,'source.mjs');fs.writeFileSync(entry,source);
  const built=await buildApplication(entry,path.join(root,'built'),{specializeNumeric:true});
  assert.ok(built.numericSpecialization.compiledKernels>0);
  const relocated=path.join(root,'relocated');fs.renameSync(built.outDir,relocated);
  fs.renameSync(entry,path.join(root,'source-unavailable.mjs'));
  const url=pathToFileURL(path.join(relocated,built.entryFiles[0])).href;
  const Native=WebAssembly.Instance;let calls=0;
  t.after(()=>{WebAssembly.Instance=Native;});
  WebAssembly.Instance=function(...args){const instance=Reflect.construct(Native,args);
    return {exports:{memory:instance.exports.memory,run(...values){calls++;return instance.exports.run(...values);}}};};
  const module=await import(url),out=new Float32Array(3),input=new Float32Array([2,3,4]);
  assert.equal(module.run(out,input),out);assert.deepEqual([...out],[4,11,8]);assert.equal(calls,1);
  const plain=[0,0,0];assert.equal(module.run(plain,[2,3,4]),plain);assert.deepEqual(plain,[4,11,8]);assert.equal(calls,1);
  const retained=spawnSync(process.execPath,['--max-old-space-size=512','--input-type=module','--eval',
    `globalThis.WebAssembly=undefined;const {run}=await import(${JSON.stringify(url)});
      const out=new Float32Array(3),input=new Float32Array([2,3,4]);
      console.log(JSON.stringify({identity:run(out,input)===out,values:[...out]}));`],{encoding:'utf8'});
  assert.equal(retained.status,0,retained.stderr);
  assert.deepEqual(JSON.parse(retained.stdout),{identity:true,values:[4,11,8]});
});
