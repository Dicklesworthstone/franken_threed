/** Actual linked/relocated applications and native Wasm, not a mock compiler. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {test} from 'node:test';
import {rollup} from 'rollup';
import {buildApplication} from './build_application.mjs';
import {numericKernelRollupPlugin} from './numeric_rollup.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';

const FACTORY=`export function createUpdater(attribute, velocity, events) {
  const update=function frame(dt) {
    events.push('before'); const positions=attribute.array;
    for(let i=0;i<positions.length;i++)positions[i]+=velocity[i]*dt;
    attribute.needsUpdate=true; events.push('after'); return attribute;
  };
  return {update,alias:update,replaceVelocity(value){velocity=value;}};
}`;
function fixture(files={'entry.mjs':FACTORY}) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-loop-app-')),source=path.join(root,'src');
  fs.mkdirSync(source); fs.writeFileSync(path.join(root,'package.json'),'{"type":"module"}');
  for(const [name,code] of Object.entries(files)) {
    const file=path.join(source,name); fs.mkdirSync(path.dirname(file),{recursive:true}); fs.writeFileSync(file,code);
  }
  return {root,source,entry:path.join(source,'entry.mjs'),out:path.join(root,'dist')};
}
function observe(t) {
  const Native=WebAssembly.Instance,counts={instances:0,calls:0};
  t.after(()=>{WebAssembly.Instance=Native;});
  WebAssembly.Instance=function(...args) {
    const instance=Reflect.construct(Native,args); counts.instances++;
    return {exports:{memory:instance.exports.memory,run(...values){counts.calls++;return instance.exports.run(...values);}}};
  };
  return counts;
}
const importEntry=result=>import(pathToFileURL(path.join(result.outDir,result.entryFiles[0])));
const hash=value=>crypto.createHash('sha256').update(value).digest('hex');

test('relocated normalization callbacks compile numeric short circuits and retain source upload effects',async t=>{
  const counts=observe(t),app=fixture({
    'entry.mjs':"export const load=()=>import('./normalize.mjs');",
    'length.mjs':"export function divisor(x,y,z){return Math.sqrt(x*x+y*y+z*z)||1;}",
    'normalize.mjs':`import {divisor} from './length.mjs';
      export function createNormalizer(attribute,events){
        let weight=1;
        const frame=function normalize(gain){
          events.push('before');const out=attribute.array;
          for(let i=0;i<out.length;i+=3){
            const x=out[i],y=out[i+1],z=out[i+2],length=divisor(x,y,z);
            const scale=weight&&(gain||1);
            out[i]=x/length*scale;out[i+1]=y/length*scale;out[i+2]=z/length*scale;
          }
          attribute.needsUpdate=true;events.push('after');return attribute;
        };
        return {frame,alias:frame,setWeight(value){weight=value;}};
      }`,
  });
  const result=await buildApplication(app.entry,app.out,{specializeNumeric:true});
  assert.equal(result.numericSpecialization.compiledLoopIslands,1);
  const candidate=result.numericSpecialization.units.flatMap(unit=>unit.loopIslands?.candidates??[])
    .find(item=>item.route==='guarded-loop-wasm');
  assert.deepEqual(candidate.mathIntrinsics,['sqrt']);
  const moved=path.join(app.root,'relocated');fs.renameSync(app.out,moved);
  const entry=await import(pathToFileURL(path.join(moved,result.entryFiles[0])));
  const module=await entry.load(),reference=await import(pathToFileURL(path.join(app.source,'normalize.mjs')));
  const seed=[0,-0,0,3,4,0,-3,0,4,1e-300,-1e-300,0,Infinity,-0,1,NaN,2,3];
  for(const Storage of [Float32Array,Float64Array]) {
    const attribute={array:null},expected={array:null},trace=[],expectedTrace=[];
    const actual=module.createNormalizer(attribute,trace),original=reference.createNormalizer(expected,expectedTrace);
    assert.equal(actual.frame,actual.alias);assert.equal(actual.frame.name,'normalize');
    for(const [gain,weight] of [[0,1],[-0,1],[NaN,1],[2,0],[-1,-0],[1/3,2]]) {
      attribute.array=new Storage(seed);expected.array=new Storage(seed);
      actual.setWeight(weight);original.setWeight(weight);
      assert.equal(actual.frame(gain),attribute);assert.equal(original.frame(gain),expected);
      assert.deepEqual(attribute.array,expected.array);
    }
    assert.equal(attribute.needsUpdate,true);assert.deepEqual(trace,expectedTrace);
  }
  assert.deepEqual(counts,{instances:2,calls:12});
  const native=globalThis.WebAssembly;
  try {
    globalThis.WebAssembly=undefined;
    const chunk=result.chunks.find(chunk=>chunk.isDynamicEntry);
    const fallback=await import(pathToFileURL(path.join(moved,chunk.fileName)).href+'?without-wasm');
    const attribute={array:new Float64Array(seed)},expected={array:new Float64Array(seed)},trace=[],expectedTrace=[];
    fallback.createNormalizer(attribute,trace).frame(0);
    reference.createNormalizer(expected,expectedTrace).frame(0);
    assert.deepEqual(attribute.array,expected.array);assert.deepEqual(trace,expectedTrace);
    assert.equal(attribute.needsUpdate,true);assert.equal(counts.calls,12);
  } finally {globalThis.WebAssembly=native;}
});

test('ordinary application builds compile closure updates and preserve real attribute upload boundaries',async t=>{
  const counts=observe(t),app=fixture(),result=await buildApplication(app.entry,app.out,{specializeNumeric:true});
  const report=result.numericSpecialization;
  assert.equal(report.compiledKernels,1);assert.equal(report.compiledLoopIslands,1);
  assert.equal(report.rewrittenCalls,0);assert.equal(report.runtimeAssets.length,2);assert.equal(report.accelerated,false);
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(app.out,report.reportFile),'utf8')),report);
  for(const asset of report.runtimeAssets) {
    assert.equal(hash(fs.readFileSync(path.join(app.out,asset.fileName))),asset.sha256);
    assert.ok(asset.fileName.includes(asset.sha256.slice(0,20)));
  }
  const module=await importEntry(result),reference=await import(pathToFileURL(app.entry));
  assert.deepEqual(Object.keys(module),['createUpdater']);assert.equal(counts.instances,0);
  const data=new Float32Array([0,-0,1,-1,Infinity,-Infinity,NaN]),expected=data.slice();
  const a={array:data,needsUpdate:false},b={array:expected,needsUpdate:false},actualTrace=[],expectedTrace=[];
  const actual=module.createUpdater(a,new Float32Array([1,-1,3,4,0,0,0]),actualTrace);
  const original=reference.createUpdater(b,new Float32Array([1,-1,3,4,0,0,0]),expectedTrace);
  assert.equal(actual.update,actual.alias);assert.equal(actual.update.name,'frame');assert.equal(actual.update.length,1);
  for(let frame=0;frame<120;frame++) {
    assert.equal(actual.update(1/60),a);original.update(1/60);assert.deepEqual(data,expected);
  }
  assert.equal(a.needsUpdate,true);assert.deepEqual(actualTrace,expectedTrace);
  assert.deepEqual(counts,{instances:1,calls:120});
});

test('dynamic callback chunks survive relocation and use fresh independent closures',async t=>{
  const counts=observe(t),app=fixture({'entry.mjs':`export const load=()=>import('./lazy.mjs');`,'lazy.mjs':FACTORY});
  const result=await buildApplication(app.entry,app.out,{specializeNumeric:true});
  assert.equal(result.numericSpecialization.compiledLoopIslands,1);
  assert.ok(result.chunks.some(chunk=>chunk.isDynamicEntry));
  const moved=path.join(app.root,'relocated');fs.cpSync(app.out,moved,{recursive:true});
  const entry=await import(pathToFileURL(path.join(moved,result.entryFiles[0])));
  const lazy=await entry.load();assert.equal(counts.instances,0);
  const a={array:new Float64Array([1])},b={array:new Float64Array([10])},trace=[];
  const one=lazy.createUpdater(a,new Float64Array([2]),trace),two=lazy.createUpdater(b,new Float64Array([3]),trace);
  one.update(2);two.update(3);one.replaceVelocity(new Float64Array([4]));one.update(1);
  assert.deepEqual([...a.array],[9]);assert.deepEqual([...b.array],[19]);assert.equal(counts.calls,3);
  assert.deepEqual(trace,['before','after','before','after','before','after']);
});

test('relocated procedural animation keeps native transcendental results and callback effects',async t=>{
  const counts=observe(t),app=fixture({
    'entry.mjs':`export const load=()=>import('./lazy.mjs');`,
    'wave.mjs':`export function wave(x){return Math.sin(x)+Math.cos(x);}`,
    'lazy.mjs':`import {wave} from './wave.mjs';
      export function createWave(attribute,phases,events){
        let gain=1;
        const frame=function frame(time){
          events.push('before');const out=attribute.array;
          for(let i=0;i<out.length;i++)
            out[i]=wave(phases[i]+time)*gain+Math.atan2(phases[i],2)+Math.pow(phases[i],2);
          attribute.needsUpdate=true;events.push('after');return attribute;
        };
        return {frame,alias:frame,setGain(value){gain=value;}};
      }`,
  });
  const result=await buildApplication(app.entry,app.out,{specializeNumeric:true});
  assert.equal(result.numericSpecialization.compiledLoopIslands,1);
  assert.equal(result.numericSpecialization.accelerated,false);
  const candidate=result.numericSpecialization.units.flatMap(unit=>unit.loopIslands?.candidates??[])
    .find(item=>item.route==='guarded-loop-wasm');
  assert.deepEqual(candidate.mathImports,['atan2','cos','pow','sin']);
  const relocated=path.join(app.root,'relocated');fs.cpSync(app.out,relocated,{recursive:true});
  const entry=await import(pathToFileURL(path.join(relocated,result.entryFiles[0])));
  const module=await entry.load(),reference=await import(pathToFileURL(path.join(app.source,'lazy.mjs')));
  assert.equal(counts.instances,0);
  for(const Storage of [Float32Array,Float64Array]) {
    const phases=new Storage([0,-0,1,-1,0.5,-0.5,1e20,-1e20,Infinity,-Infinity,NaN]);
    const actual={array:new Storage(phases.length)},expected={array:new Storage(phases.length)};
    const trace=[],referenceTrace=[],wave=module.createWave(actual,phases,trace);
    const original=reference.createWave(expected,phases,referenceTrace);
    assert.equal(wave.frame,wave.alias);assert.equal(wave.frame.name,'frame');assert.equal(wave.frame.length,1);
    for(let frame=0;frame<8;frame++) {
      wave.setGain(frame/3);original.setGain(frame/3);
      assert.equal(wave.frame(frame/60),actual);original.frame(frame/60);
      for(let i=0;i<phases.length;i++)assert.ok(Object.is(actual.array[i],expected.array[i]),`element ${i}`);
    }
    assert.equal(actual.needsUpdate,true);assert.deepEqual(trace,referenceTrace);
  }
  assert.deepEqual(counts,{instances:2,calls:16});
});

test('real Rollup metadata lists only the native loop runtime bindings it actually imports',async()=>{
  const app=fixture(),plugin=numericKernelRollupPlugin(),bundle=await rollup({input:app.entry,plugins:[plugin]});
  try {
    const result=await bundle.generate({format:'es',entryFileNames:'chunks/[name]-[hash].mjs'});
    const chunk=result.output.find(item=>item.type==='chunk'),dispatch=chunk.imports.find(name=>name.includes('numeric-dispatch'));
    assert.ok(dispatch);assert.deepEqual(chunk.importedBindings[dispatch],['createNumericLoopDispatch','dispatchNumericLoop']);
    assert.equal(plugin.api.getReport().compiledLoopIslands,1);
    const repeated=await bundle.generate({format:'es',entryFileNames:'chunks/[name]-[hash].mjs'});
    assert.deepEqual(repeated.output,result.output);
    const mapped=await bundle.generate({format:'es',sourcemap:true});
    assert.equal(plugin.api.getReport().compiledLoopIslands,1);assert.equal(plugin.api.getReport().runtimeAssets.length,2);
    assert.ok(mapped.output.find(item=>item.type==='chunk').map);
  }finally{await bundle.close();}
});

test('explicit loop opt-out and unspecialized builds retain callbacks without native assets',async()=>{
  for(const specializeNumeric of [undefined,{loopIslands:false},{crossModule:false}]) {
    const app=fixture(),result=await buildApplication(app.entry,app.out,{specializeNumeric});
    assert.equal(result.numericSpecialization?.compiledKernels??0,0);
    assert.equal(result.numericSpecialization?.runtimeAssets?.length??0,0);
    const module=await importEntry(result),a={array:new Float64Array([1])};
    module.createUpdater(a,new Float64Array([2]),[]).update(3);assert.equal(a.array[0],7);
  }
  const app=fixture(),result=await buildApplication(app.entry,app.out,{specializeNumeric:{crossModule:false,loopIslands:true}});
  assert.equal(result.numericSpecialization.compiledLoopIslands,1);
});

test('emitted callback traps retain only the original loop, not the surrounding effects',async t=>{
  const counts=observe(t),app=fixture(),result=await buildApplication(app.entry,app.out,{specializeNumeric:{maxIterations:1}});
  const module=await importEntry(result),a={array:new Float64Array([1,2,3])},events=[];
  module.createUpdater(a,new Float64Array([10,20,30]),events).update(1);
  assert.deepEqual([...a.array],[11,22,33]);assert.deepEqual(events,['before','after']);assert.equal(counts.calls,1);
});

test('emitted application imports and calls still work when Wasm is unavailable',async t=>{
  const app=fixture(),result=await buildApplication(app.entry,app.out,{specializeNumeric:true});
  const Native=globalThis.WebAssembly;t.after(()=>{globalThis.WebAssembly=Native;});globalThis.WebAssembly=undefined;
  const module=await importEntry(result),a={array:new Float64Array([1,2])},events=[];
  module.createUpdater(a,new Float64Array([3,4]),events).update(2);
  assert.deepEqual([...a.array],[7,10]);assert.deepEqual(events,['before','after']);assert.equal(a.needsUpdate,true);
});

test('existing CLI specialization option emits working callback islands without an ABI annotation',async t=>{
  const counts=observe(t),app=fixture(),output=path.join(app.root,'build.json');
  const result=spawnSync(process.execPath,[fileURLToPath(new URL('./cli.mjs',import.meta.url)),
    '--entry',app.entry,'--build-app',app.out,'--specialize-numeric','--output',output],{encoding:'utf8',timeout:20000});
  assert.equal(result.status,0,result.stderr);assert.equal(result.signal,null);
  const built=JSON.parse(fs.readFileSync(output,'utf8'));assert.equal(built.numericSpecialization.compiledLoopIslands,1);
  const module=await importEntry(built),a={array:new Float64Array([1])};
  module.createUpdater(a,new Float64Array([2]),[]).update(3);assert.equal(a.array[0],7);assert.equal(counts.calls,1);
});

test('ESM cycles can enter a hoisted callback before its loop token is initialized',async t=>{
  const counts=observe(t),app=fixture({'entry.mjs':`import './early.mjs';
    export function update(a){for(let i=0;i<a.length;i++)a[i]+=2;return a;}`,
    'early.mjs':`import {update} from './entry.mjs';export const early=update(new Float64Array([1]));`});
  const source=fs.readFileSync(app.entry,'utf8'),transformed=specializeNumericModule(source,{loopIslands:true,
    runtimeModule:new URL('./numeric_dispatch.mjs',import.meta.url).href});
  assert.equal(transformed.report.loopIslands.compiledKernels,1);
  fs.mkdirSync(app.out);
  fs.writeFileSync(path.join(app.out,'entry.mjs'),transformed.code);
  fs.copyFileSync(path.join(app.source,'early.mjs'),path.join(app.out,'early.mjs'));
  const module=await import(pathToFileURL(path.join(app.out,'entry.mjs')));
  const early=await import(pathToFileURL(path.join(app.out,'early.mjs')));
  assert.deepEqual([...early.early],[3]);assert.equal(counts.calls,0);
  const data=new Float64Array([5]);module.update(data);assert.deepEqual([...data],[7]);assert.equal(counts.calls,1);
});

for(const [name,source] of [
  ['parameter initializer',`export function update(a, unused=(()=>{for(let i=0;i<a.length;i++)a[i]+=__f3d_global_capture_probe;})()) {
    var __f3d_global_capture_probe; return a;
  }`],
  ['switch discriminant',`export const update=a=>{switch((()=>{for(let i=0;i<a.length;i++)a[i]+=__f3d_global_capture_probe;return 0;})()) {
    case 0:let __f3d_global_capture_probe=10;break;
  }return a;};`],
]) test(name+' cannot borrow an invisible declaration to hoist a global getter',async t=>{
  const key='__f3d_global_capture_probe';let reads=0;
  const saved=Object.getOwnPropertyDescriptor(globalThis,key);
  t.after(()=>{if(saved)Object.defineProperty(globalThis,key,saved);else delete globalThis[key];});
  Object.defineProperty(globalThis,key,{get(){return ++reads;},configurable:true});
  const result=specializeNumericModule(source,{loopIslands:true,runtimeModule:new URL('./numeric_dispatch.mjs',import.meta.url).href});
  assert.equal(result.report.loopIslands.compiledKernels,0);
  const module=await import('data:text/javascript;base64,'+Buffer.from(result.code).toString('base64'));
  const a=new Float64Array(3);module.update(a);assert.deepEqual([...a],[1,2,3]);assert.equal(reads,3);
});

test('parameter initializers with real outer captures can execute native loop bodies',async t=>{
  const counts=observe(t),source=`export function update(a, dt, unused=(()=>{for(let i=0;i<a.length;i++)a[i]+=dt;})()) {return a;}`;
  const result=specializeNumericModule(source,{loopIslands:true,runtimeModule:new URL('./numeric_dispatch.mjs',import.meta.url).href});
  assert.equal(result.report.loopIslands.compiledKernels,1);
  const module=await import('data:text/javascript;base64,'+Buffer.from(result.code).toString('base64'));
  const a=new Float64Array([1,2]);module.update(a,3);assert.deepEqual([...a],[4,5]);assert.equal(counts.calls,1);
});

test('serialized worker templates (.toString / Blob worker) stay byte-for-byte uninstrumented while normal loops compile',async t=>{
  const counts=observe(t);
  const source=`
    export class Loader {
      buildWorkerSource() {
        const fn = Loader.WorkerBody.toString();
        return fn.substring(fn.indexOf('{') + 1, fn.lastIndexOf('}'));
      }
      buildBlobSource(workerFn) {
        return new Blob([workerFn.toString()]);
      }
      buildInlineWorkerSource() {
        return (function () {
          const out = new Float64Array(4);
          for (let i = 0; i < out.length; i++) out[i] = i * 2;
          return out;
        }).toString();
      }
      buildTemplateWorkerSource() {
        return \`(\${templateWorker})()\`;
      }
    }
    function templateWorker() {
      const out = new Float64Array(4);
      for (let i = 0; i < out.length; i++) out[i] = i * 3;
      return out;
    }
    Loader.WorkerBody = function () {
      self.addEventListener('message', () => {});
      function concat(arrays) {
        const result = new Uint8Array(8);
        let offset = 0;
        for (let i = 0; i < arrays.length; i++) {
          result.set(arrays[i], offset);
          offset += arrays[i].byteLength;
        }
        return result;
      }
      return concat;
    };
    export function step(a, dt) {
      for (let i = 0; i < a.length; i++) a[i] += dt;
      return a;
    }
  `;
  const result=specializeNumericModule(source,{loopIslands:true,runtimeModule:new URL('./numeric_dispatch.mjs',import.meta.url).href});
  assert.equal(result.report.loopIslands.compiledKernels,1,'only normal step() loop compiles; serialized WorkerBody loop stays uninstrumented');
  const mod=await import('data:text/javascript;base64,'+Buffer.from(result.code).toString('base64'));
  const workerBody=new mod.Loader().buildWorkerSource();
  assert.doesNotMatch(workerBody,/__f3d_numeric/, 'serialized worker source must contain zero module-scoped numeric runtime identifiers');
  const inlineBody=new mod.Loader().buildInlineWorkerSource();
  assert.doesNotMatch(inlineBody,/__f3d_numeric/, 'inline anonymous .toString() function must stay uninstrumented');
  const tmplBody=new mod.Loader().buildTemplateWorkerSource();
  assert.doesNotMatch(tmplBody,/__f3d_numeric/, 'template-interpolated Blob worker function must stay uninstrumented');
  // Execute the serialized worker body in isolation (no module imports) to prove it runs cleanly!
  const concatFn=new Function('self', workerBody)({addEventListener(){}});
  const out=concatFn([new Uint8Array([1,2]), new Uint8Array([3,4])]);
  assert.deepEqual([...out.slice(0,4)],[1,2,3,4]);
  const a=new Float64Array([1,2]);mod.step(a,3);assert.deepEqual([...a],[4,5]);assert.equal(counts.calls,1);
});
