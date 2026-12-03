/** Strict Boolean call boundaries, closed helpers and ordinary application flags. */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {compileNumericCandidate} from './numeric_candidate.mjs';
import {compileNumericKernel, NumericKernelCompileError} from './numeric_kernel.mjs';
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {buildApplication} from './build_application.mjs';

const runtime = new URL('./numeric_dispatch.mjs', import.meta.url).href;
const layout = Type => Type === Float32Array ? 'f32[]' : Type === Uint32Array ? 'u32[]' : 'f64[]';
function compile(fn, parameterTypes, options = {}) {
  const artifact = compileNumericCandidate(typeof fn === 'string' ? fn : fn.toString(), {parameterTypes, ...options});
  assert.equal(WebAssembly.validate(artifact.wasm), true);
  return artifact;
}
function compare(kernel, reference, args) {
  const expected = args.map(value => ArrayBuffer.isView(value) ? value.slice() : value);
  assert.equal(kernel.run(...args), reference(...expected));
  assert.deepEqual(args, expected);
}
async function application(source, options = {}) {
  const result = specializeNumericModule(source, {runtimeModule:runtime, ...options});
  return {...result, module:await import('data:text/javascript;base64,' + Buffer.from(result.code).toString('base64'))};
}
function observeWasm(t) {
  const Native = WebAssembly.Instance, counts = {calls:0};
  WebAssembly.Instance = function (...args) {
    const instance = Reflect.construct(Native, args);
    return {exports:{memory:instance.exports.memory, run(...values){counts.calls++;return instance.exports.run(...values);}}};
  };
  t.after(() => { WebAssembly.Instance = Native; });
  return counts;
}

function update(a, enabled) {
  let active = enabled;
  for (let i=0; i<a.length; i++) {
    if (active) a[i] += 1 / 3;
    active = false;
  }
  return active;
}

test('strict Boolean parameters preserve false, true, lexical mutations and mixed-type equality in real Wasm', () => {
  for (const Type of [Float32Array, Float64Array, Uint32Array]) {
    const artifact = compile(update, [layout(Type),'boolean']);
    assert.deepEqual(artifact.manifest.parameters[1], {name:'enabled',type:'boolean',read:false,write:false});
    assert.deepEqual(artifact.manifest.lengthParameters, [0]);
    assert.equal(artifact.manifest.resultType, 'boolean');
    const kernel = instantiateNumericKernel(artifact.wasm);
    for (const enabled of [false,true]) for (const values of [[],[2,3],[NaN,-0]])
      compare(kernel, update, [new Type(values),enabled]);
    assert.equal(kernel.diagnostics.wasmCalls, 6);
    assert.equal(kernel.diagnostics.fallbackCalls, 0);
  }
  function scalar(enabled) {
    const original = enabled;
    while (enabled) enabled = false;
    return enabled === false && original !== 1 && original !== 0;
  }
  const artifact = compile(scalar, ['boolean']);
  assert.deepEqual(artifact.manifest.lengthParameters, []);
  const kernel = instantiateNumericKernel(artifact.wasm);
  for (const enabled of [false,true]) assert.equal(kernel.run(enabled), scalar(enabled));
  assert.equal(kernel.diagnostics.wasmCalls, 2);
});

test('non-Boolean public values fail before publication without coercion; fallback receives the original value once', () => {
  const artifact = compile(update, ['f64[]','boolean']);
  const kernel = instantiateNumericKernel(artifact.wasm);
  const coercion = {valueOf(){throw new Error('coerced');},toString(){throw new Error('coerced');}};
  for (const enabled of [0,1,NaN,-0,undefined,null,'',coercion,new Boolean(true)]) {
    const data = new Float64Array([2,3]);
    assert.throws(() => kernel.run(data,enabled), {code:'KERNEL_SCALAR_TYPE'});
    assert.deepEqual([...data], [2,3]);
  }
  assert.equal(kernel.diagnostics.wasmCalls, 0);
  assert.equal(kernel.diagnostics.copiedBytes, 0);
  let calls=0, received;
  const retained = instantiateNumericKernel(artifact.wasm, {fallback(...args){calls++;received=args[1];return update(...args);}});
  for (const enabled of [0,1,coercion]) {
    compare(retained, update, [new Float64Array([2,3]),enabled]);
    assert.equal(received, enabled);
  }
  assert.equal(calls, 3);
  assert.equal(retained.diagnostics.wasmCalls, 0);
});

test('Boolean helper signatures propagate through nested calls, callbacks and guarded typed-array methods', () => {
  const helpers = new Map([
    ['flip','function flip(flag){flag=!flag;return flag;}'],
    ['adjust',`function adjust(a,flag){
      if(flag)a.fill(2);
      a.forEach((value,index,view)=>{let active=flag;if(active)view[index]+=1/3;active=false;});
      return flip(flip(flag));
    }`],
  ]);
  const source = `function run(a,enabled){
    let active=adjust(a,enabled);{const active=3;a[0]+=active;}
    a.forEach((enabled,index)=>{if(enabled>0)a[index]+=1;});
    return active&&flip(false);
  }`;
  const reference = Function([...helpers.values()].join('\n')+'\nreturn ('+source+');')();
  for (const Type of [Float32Array,Float64Array]) {
    const artifact = compile(source, [layout(Type),'boolean'], {helperSources:helpers});
    assert.ok(artifact.manifest.typedArrayMethods.includes('fill'));
    assert.ok(artifact.helpers.some(helper => helper.parameterTypes.includes('boolean')));
    const kernel = instantiateNumericKernel(artifact.wasm);
    for (const enabled of [false,true]) compare(kernel, reference, [new Type([1,2]),enabled]);
    assert.equal(kernel.diagnostics.wasmCalls, 2);
    assert.equal(kernel.diagnostics.fallbackCalls, 0);
  }
});

test('Boolean flags share transactional rollback and invocation fuel with every array effect', () => {
  function run(a,enabled,limit){a[0]+=1;let active=enabled,count=0;while(active){a[0]+=1;count++;active=count<limit;}return active;}
  let fallbacks=0;
  const artifact = compile(run, ['f64[]','boolean','f64'], {maxIterations:2});
  const kernel = instantiateNumericKernel(artifact.wasm, {fallback(...args){fallbacks++;return run(...args);}});
  compare(kernel, run, [new Float64Array([1]),true,5]);
  compare(kernel, run, [new Float64Array([1]),false,5]);
  compare(kernel, run, [new Float64Array([1]),true,1]);
  assert.equal(fallbacks, 1);
  assert.equal(kernel.diagnostics.wasmCalls, 2);
  assert.equal(kernel.diagnostics.fallbackCalls, 1);
});

test('Boolean signatures reject implicit numeric coercion, type changes, TDZ and explicitly disabled control', () => {
  for (const body of ['return enabled+1;','enabled=0;return enabled;','enabled++;return enabled;',
    'a[0]=enabled;return enabled;','{let enabled=enabled;return enabled;}']) {
    assert.throws(() => compile(`function run(a,enabled){${body}}`, ['f64[]','boolean']), NumericKernelCompileError);
    assert.throws(() => compile('function run(a,enabled){return helper(a,enabled);}', ['f64[]','boolean'],
      {helperSources:new Map([['helper',`function helper(a,enabled){${body}}`]])}), NumericKernelCompileError);
  }
  for (const option of ['generalControl','checkedIndexing','structuredLoops'])
    assert.throws(() => compile(update, ['f64[]','boolean'], {[option]:false}), NumericKernelCompileError);
  assert.throws(() => compileNumericKernel(update.toString(), {parameterTypes:['f64[]','boolean']}), {code:'INVALID_KERNEL_ABI'});
});

test('ordinary application flags compile even when the Number primary refuses, and preserve Number fallback', async t => {
  const counts = observeWasm(t);
  const app = await application(`${update.toString()}\nexport const run=(a,enabled)=>update(a,enabled);`);
  assert.equal(app.report.compiledKernels, 1);
  assert.deepEqual(app.report.candidates[0].parameterTypes, ['f64[]','boolean']);
  assert.ok(app.report.candidates[0].variants.some(variant => variant.parameterTypes[0] === 'f32[]'));
  for (const Type of [Float32Array,Float64Array]) for (const enabled of [true,false,0,1]) {
    const data=new Type([2,3]),expected=data.slice();
    assert.equal(app.module.run(data,enabled),update(expected,enabled));
    assert.deepEqual(data,expected);
  }
  assert.equal(counts.calls, 4);
});

test('existing Number primaries coexist with strict Boolean variants and bounded helper-forwarded profiles', async t => {
  const counts = observeWasm(t);
  const app = await application(`function update(a,enabled){for(let i=0;i<a.length;i++){if(enabled)a[i]+=1;}}
    export const run=(a,enabled)=>update(a,enabled);`);
  assert.deepEqual(app.report.candidates[0].parameterTypes, ['f64[]','f64']);
  assert.ok(app.report.candidates[0].variants.some(variant => variant.parameterTypes[1] === 'boolean'));
  for (const Type of [Float32Array,Float64Array]) for (const enabled of [true,false,0,1,NaN]) {
    const data=new Type([2]);app.module.run(data,enabled);
    assert.equal(data[0], enabled ? 3 : 2);
  }
  assert.equal(counts.calls, 10);
  const delegated = await application(`function iterate(a,enabled){let active=enabled;for(let i=0;i<a.length;i++){if(active)a[i]+=1;active=false;}return active;}
    function forward(a,enabled){return iterate(a,enabled);}
    export const run=(a,enabled)=>forward(a,enabled);`);
  const data=new Float64Array([1]);assert.equal(delegated.module.run(data,true),false);assert.equal(data[0],2);
  assert.equal(counts.calls, 11);
  const params=Array.from({length:20},(_,i)=>'flag'+i);
  const many=specializeNumericModule(`function many(a,${params}){for(let i=0;i<a.length;i++)if(${params.join('||')})a[i]+=1;}
    export const run=(a,...flags)=>many(a,...flags);`);
  const candidate=many.report.candidates.find(item=>item.functionName==='many');
  assert.equal(candidate.route,'guarded-numeric-wasm');
  assert.ok(candidate.variants.length<=17);
  assert.ok(candidate.variants.some(variant=>variant.parameterTypes.slice(1).every(type=>type==='boolean')));
});

test('Boolean public profiles keep lifted Number captures guarded and never alter their ABI tail', async t => {
  const counts=observeWasm(t);
  const app=await application(`let gain=2;function scale(value){return value*gain;}
    function update(a,enabled){let active=enabled;for(let i=0;i<a.length;i++){if(active)a[i]=scale(a[i]);active=false;}return active;}
    export const run=(a,enabled)=>update(a,enabled);export const configure=value=>{gain=value;};`);
  const candidate=app.report.candidates.find(item=>item.functionName==='update');
  assert.deepEqual(candidate.helperCaptures,['gain']);
  assert.ok(candidate.variants.every(variant=>variant.parameterTypes.at(-1)==='f64'));
  const data=new Float64Array([3]);assert.equal(app.module.run(data,true),false);assert.equal(data[0],6);
  app.module.configure(true);assert.equal(app.module.run(data,true),false);assert.equal(data[0],6);
  assert.equal(counts.calls,1);
});

test('relocated lazy application executes Boolean arguments natively and retains exact cold no-Wasm behavior', async () => {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-boolean-parameters-'));
  const source=path.join(root,'source'),output=path.join(root,'built'),moved=path.join(root,'relocated');
  fs.mkdirSync(source);fs.writeFileSync(path.join(root,'package.json'),'{"type":"module"}');
  fs.writeFileSync(path.join(source,'entry.mjs'),`export const load=()=>import('./update.mjs');`);
  fs.writeFileSync(path.join(source,'update.mjs'),`${update.toString()}
    export function make(a,events){return enabled=>{events.push('before');const result=update(a,enabled);events.push(['after',result,...a]);return result;};}`);
  const built=await buildApplication(path.join(source,'entry.mjs'),output,{specializeNumeric:true});
  assert.ok(built.numericSpecialization.compiledKernels>0);
  assert.equal(built.numericSpecialization.accelerated,false);
  fs.cpSync(output,moved,{recursive:true});
  const entry=pathToFileURL(path.join(moved,built.entryFiles[0])).href;
  const reference=pathToFileURL(path.join(source,'update.mjs')).href;
  const script=`import assert from 'node:assert/strict';const disabled=process.argv[1]==='disabled';let calls=0;
    if(disabled)globalThis.WebAssembly=undefined;else{const Native=WebAssembly.Instance;WebAssembly.Instance=function(...args){
      const instance=Reflect.construct(Native,args);return{exports:{memory:instance.exports.memory,run(...values){calls++;return instance.exports.run(...values);}}};};}
    const candidate=await(await import(${JSON.stringify(entry)})).load(),reference=await import(${JSON.stringify(reference)});
    for(const Type of [Float32Array,Float64Array]){const a=new Type([2,3]),b=a.slice(),events=[],expected=[];
      const run=candidate.make(a,events),original=reference.make(b,expected);
      for(const enabled of [true,false,0,1]){assert.equal(run(enabled),original(enabled));assert.deepEqual(a,b);}assert.deepEqual(events,expected);}
    assert.equal(calls,disabled?0:4);console.log(JSON.stringify({calls,disabled}));`;
  for(const mode of ['native','disabled']){
    const child=spawnSync(process.execPath,['--max-old-space-size=384','--input-type=module','-e',script,mode],{encoding:'utf8',timeout:30000});
    assert.equal(child.status,0,child.stderr+child.stdout);
    assert.deepEqual(JSON.parse(child.stdout),{calls:mode==='native'?4:0,disabled:mode==='disabled'});
  }
});
