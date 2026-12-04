/** Real Wasm loops with exact retained host Number operators, not fmod approximations. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import test from 'node:test';
import {compileNumericKernel} from './numeric_kernel.mjs';
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {buildApplication} from './build_application.mjs';
import {buildNumericKernel} from './numeric_kernel_build.mjs';

const original = source => Function(`'use strict';return (${source});`)();
const same = (actual, expected) => {
  assert.equal(actual.length, expected.length);
  for (let i=0; i<actual.length; i++) assert.ok(Object.is(actual[i], expected[i]),
    `element ${i}: ${actual[i]} versus ${expected[i]}, including zero sign`);
};
const edges = [NaN, Infinity, -Infinity, 0, -0, Number.MIN_VALUE, -Number.MIN_VALUE,
  Number.MAX_VALUE, -Number.MAX_VALUE, Number.EPSILON, -Number.EPSILON,
  0.5, -0.5, 1, -1, 2, -2, 3, -3, 2 ** 31, -(2 ** 31), 2 ** 32 + 1,
  Number.MAX_SAFE_INTEGER, -Number.MAX_SAFE_INTEGER, 2 ** 53, -(2 ** 53),
  2 ** 1023, 2 ** -1022, 0.1, -0.1];

for (const operator of ['%', '**']) for (const ArrayType of [Float64Array, Float32Array]) {
  test(`${operator} matches source Number edges and ${ArrayType.name} store rounding`, () => {
    const type = ArrayType === Float64Array ? 'f64[]' : 'f32[]';
    const source = `function update(out,left,right){for(let i=0;i<out.length;i++)out[i]=left[i] ${operator} right[i];}`;
    const artifact = compileNumericKernel(source, {parameterTypes:[type, type, type]});
    const kernel = instantiateNumericKernel(artifact.wasm);
    const left = [], right = [];
    for (const a of edges) for (const b of edges) { left.push(a); right.push(b); }
    // Deterministic bit patterns include finite exponent/subnormal combinations
    // where x - trunc(x / y) * y either overflows or loses the true remainder.
    let seed = 0x63ca9f13;
    const bits = new DataView(new ArrayBuffer(8));
    const sample = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; bits.setUint32(0, seed);
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; bits.setUint32(4, seed);
      return bits.getFloat64(0);
    };
    for (let i=0; i<1200; i++) { left.push(sample()); right.push(sample()); }
    const a = new ArrayType(left), b = new ArrayType(right);
    const actual = new ArrayType(a.length), expected = actual.slice();
    original(source)(expected, a, b); kernel.run(actual, a, b); same(actual, expected);
    const name = operator === '%' ? 'remainder' : 'power';
    assert.deepEqual(artifact.manifest.operatorImports, [name]);
    assert.equal(artifact.manifest.operatorSemantics, 'ecmascript-number-operators-v1');
    assert.equal(artifact.manifest.mathIntrinsics, undefined);
    assert.deepEqual(WebAssembly.Module.imports(new WebAssembly.Module(artifact.wasm)),
      [{module:'f3d.numeric', name, kind:'function'}]);
    assert.ok(Object.isFrozen(kernel.manifest.operatorImports));
    assert.equal(kernel.diagnostics.wasmCalls, 1); assert.equal(kernel.diagnostics.fallbackCalls, 0);
  });
}

test('root/helper operators link with Math imports and preserve scalar compound assignments', () => {
  const source = `function update(a,n){for(let i=0;i<a.length;i++)a[i]=shape(a[i],n)+Math.sin(a[i]);}`;
  const helper = `function shape(x,n){x%=n;x**=3;return (x**2)%n;}`;
  const artifact = compileNumericKernel(source, {parameterTypes:['f64[]','f64'], allowMath:true,
    helperSources:new Map([['shape',helper]])});
  const kernel = instantiateNumericKernel(artifact.wasm, {resolveMath:() => Math});
  const expected = new Float64Array(edges), actual = expected.slice();
  const reference = Function(`${helper};return (${source});`)();
  reference(expected, 3); kernel.run(actual, 3); same(actual, expected);
  assert.deepEqual(artifact.manifest.operatorImports, ['power','remainder']);
  assert.deepEqual(artifact.manifest.mathImports, ['sin']);
  assert.deepEqual(WebAssembly.Module.imports(new WebAssembly.Module(artifact.wasm)), [
    {module:'f3d.math', name:'sin', kind:'function'},
    {module:'f3d.numeric', name:'power', kind:'function'},
    {module:'f3d.numeric', name:'remainder', kind:'function'},
  ]);
  assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('computed compound targets and effectful helper operands run once in source order', () => {
  const pick = 'function pick(trace){trace[0]=trace[0]*10+1;return 0;}';
  const rhs = 'function rhs(out,trace){trace[0]=trace[0]*10+2;out[0]=99;return 2;}';
  const finish = 'function finish(out,trace){out[pick(trace)]%=rhs(out,trace);}';
  const source = 'function update(out,trace){for(let i=0;i<out.length;i++)out[pick(trace)]**=rhs(out,trace);finish(out,trace);}';
  const artifact = compileNumericKernel(source, {parameterTypes:['f64[]','f64[]'], generalControl:true,
    helperSources:new Map([['pick',pick],['rhs',rhs],['finish',finish]])});
  const kernel = instantiateNumericKernel(artifact.wasm, {preserveAliasing:true});
  const reference = Function(`${pick}${rhs}${finish};return (${source});`)();
  for (const aliased of [false,true]) {
    const actual = new Float64Array([3]), expected = actual.slice();
    const trace = aliased ? actual : new Float64Array([0]);
    const expectedTrace = aliased ? expected : trace.slice();
    reference(expected,expectedTrace); kernel.run(actual,trace);
    same(actual,expected); same(trace,expectedTrace);
    if (!aliased) {assert.equal(trace[0],1212); assert.equal(actual[0],1);}
  }
  assert.equal(kernel.diagnostics.wasmCalls,2); assert.equal(kernel.diagnostics.fallbackCalls,0);
});

test('operator expressions preserve lazy branches and abort staging before exactly one fallback', () => {
  const source = 'function update(a,index){for(let i=0;i<a.length;i++)a[i]=(a[i]||a[index]**2)%3;}';
  const artifact = compileNumericKernel(source, {parameterTypes:['f64[]','f64'], generalControl:true});
  let fallbackCalls=0;
  const reference=original(source), kernel=instantiateNumericKernel(artifact.wasm,
    {fallback(...args){fallbackCalls++;return reference(...args);}});
  const skipped=new Float64Array([2,4]); kernel.run(skipped,-1); same(skipped,[2,1]);
  assert.equal(fallbackCalls,0);
  const a=new Float64Array([4,0,5]), expected=a.slice();reference(expected,-1);kernel.run(a,-1);
  same(a,expected); assert.equal(fallbackCalls,1);
  assert.equal(kernel.diagnostics.wasmCalls,1); assert.equal(kernel.diagnostics.fallbackCalls,1);
});

test('numeric input guards preserve source coercion count and partial effects on fallback', () => {
  const source='function update(a,n){for(let i=0;i<a.length;i++){a[i]**=n;a[i]%=n;}}';
  const artifact=compileNumericKernel(source,{parameterTypes:['f64[]','f64']});
  let calls=0, conversions=0;
  const failure=new Error('original conversion'), scalar={valueOf(){if(++conversions===3)throw failure;return 2;}};
  const kernel=instantiateNumericKernel(artifact.wasm,{fallback(...args){calls++;return original(source)(...args);}});
  const actual=new Float64Array([3,4]);
  assert.throws(()=>kernel.run(actual,scalar),error=>error===failure);
  same(actual,[1,4]); assert.equal(calls,1); assert.equal(conversions,3);
  assert.equal(kernel.diagnostics.wasmCalls,0);
});

test('Number operators remain independent of replaced global and lexical Math bindings', () => {
  const source='function update(a,Math){for(let i=0;i<a.length;i++)a[i]=(a[i]**Math)%3;}';
  const artifact=compileNumericKernel(source,{parameterTypes:['f64[]','f64']});
  const kernel=instantiateNumericKernel(artifact.wasm), descriptor=Object.getOwnPropertyDescriptor(globalThis,'Math');
  let reads=0;
  try {
    Object.defineProperty(globalThis,'Math',{configurable:true,get(){reads++;throw new Error('Math must not be read');}});
    const a=new Float64Array([2,3,-0]);kernel.run(a,3);same(a,[2,0,-0]);
  } finally {Object.defineProperty(globalThis,'Math',descriptor);}
  assert.equal(reads,0); assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('integer output conversion follows Number operators instead of integer arithmetic', () => {
  const source='function update(out,a,n){for(let i=0;i<out.length;i++){out[i]=a[i]**n;out[i]%=3;}}';
  for (const [ArrayType,type] of [[Int32Array,'i32[]'],[Uint8ClampedArray,'u8c[]']]) {
    const artifact=compileNumericKernel(source,{parameterTypes:[type,'f64[]','f64'],generalControl:true});
    const kernel=instantiateNumericKernel(artifact.wasm), a=new Float64Array(edges);
    for(const n of [-3,0.5,3,2**31]){
      const actual=new ArrayType(a.length),expected=actual.slice();
      original(source)(expected,a,n);kernel.run(actual,a,n);same(actual,expected);
    }
    assert.equal(kernel.diagnostics.wasmCalls,4);
  }
});

test('captured callback loops preserve wrapping state, branch effects and native execution', async t => {
  const source=`export function create(a,trace){let phase=0;return {tick(n){
    trace.push('before');for(let i=0;i<a.length;i++){phase=(phase+1)%n;a[i]=phase**2;}
    trace.push(phase);return phase;}};}`;
  const result=specializeNumericModule(source,{loopIslands:true,
    runtimeModule:new URL('./numeric_dispatch.mjs',import.meta.url).href});
  const islands=result.report.loopIslands.candidates.filter(item=>item.route==='guarded-loop-wasm');
  assert.equal(islands.length,1);assert.deepEqual(islands[0].operatorImports,['power','remainder']);
  const Native=WebAssembly.Instance;let calls=0;
  t.after(()=>{WebAssembly.Instance=Native;});
  WebAssembly.Instance=function(...args){const instance=Reflect.construct(Native,args);
    return {exports:{memory:instance.exports.memory,run(...values){calls++;return instance.exports.run(...values);}}};};
  const load=code=>import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
  const candidate=await load(result.code),reference=await load(source);
  const a=new Float64Array(5),b=a.slice(),trace=[],expectedTrace=[];
  const c=candidate.create(a,trace),r=reference.create(b,expectedTrace);
  for(const n of [3,5,0]){assert.ok(Object.is(c.tick(n),r.tick(n)));same(a,b);}
  assert.deepEqual(trace,expectedTrace);assert.equal(calls,3);
});

test('automatic dispatch and relocated applications retain operator kernels and no-Wasm fallback', async () => {
  const source=`export function wrap(a,n){for(let i=0;i<a.length;i++)a[i]=((a[i]**2)%n+n)%n;}
    export function run(a,n){wrap(a,n);return a[0];}`;
  const runtimeUrl=new URL('./numeric_dispatch.mjs',import.meta.url).href;
  const transformed=specializeNumericModule(source,{runtimeModule:runtimeUrl});
  assert.equal(transformed.changed,true);
  assert.deepEqual(transformed.report.candidates.find(candidate=>candidate.route==='guarded-numeric-wasm').operatorImports,
    ['power','remainder']);
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-number-operators-'));
  const tokens=[...transformed.code.matchAll(/var (__f3d_numeric_token_\d+) =/g)].map(match=>match[1]);
  const observation=`\nimport {numericDispatchDiagnostics as stats} from ${JSON.stringify(runtimeUrl)};
    export const diagnostics=()=>[${tokens.map(token=>`stats(${token})`).join(',')}];`;
  fs.writeFileSync(path.join(root,'direct.mjs'),transformed.code+observation);
  const app=await import(pathToFileURL(path.join(root,'direct.mjs')).href), a=new Float64Array([5,-3]);
  assert.equal(app.run(a,7),4);same(a,[4,2]);
  assert.equal(app.diagnostics()[0].kernel.wasmCalls,1);
  fs.writeFileSync(path.join(root,'source.mjs'),source);
  const build=await buildApplication(path.join(root,'source.mjs'),path.join(root,'build'),{specializeNumeric:true});
  const relocated=path.join(root,'relocated');fs.renameSync(build.outDir,relocated);
  fs.renameSync(path.join(root,'source.mjs'),path.join(root,'source-unavailable.mjs'));
  const url=pathToFileURL(path.join(relocated,build.entryFiles[0])).href;
  const emitted=await import(url), b=new Float32Array([5,-3]);assert.equal(emitted.run(b,7),4);same(b,[4,2]);
  const retained=spawnSync(process.execPath,['--input-type=module','--eval',
    `globalThis.WebAssembly=undefined;const {run}=await import(${JSON.stringify(url)});const a=new Float64Array([5,-3]);
      console.log(JSON.stringify({value:run(a,7),array:[...a]}));`],{encoding:'utf8'});
  assert.equal(retained.status,0,retained.stderr);
  assert.deepEqual(JSON.parse(retained.stdout),{value:4,array:[4,2]});
});

test('explicit kernel packages retain frozen operator metadata and execution after relocation', async () => {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-number-package-'));
  const entry=path.join(root,'source.mjs');
  fs.writeFileSync(entry,'export function update(a,n){for(let i=0;i<a.length;i++){a[i]**=2;a[i]%=n;}}');
  const result=buildNumericKernel(entry,path.join(root,'build'),{parameterTypes:['f64[]','f64']});
  const relocated=path.join(root,'relocated');fs.renameSync(result.outDir,relocated);
  const module=await import(pathToFileURL(path.join(relocated,'kernel.mjs')).href);
  const kernel=await module.createKernel();
  assert.deepEqual(kernel.manifest.operatorImports,['power','remainder']);
  assert.ok(Object.isFrozen(kernel.manifest.operatorImports));
  const a=new Float64Array([5,-3]);kernel.run(a,7);same(a,[4,2]);
  assert.equal(kernel.diagnostics.wasmCalls,1);
});
