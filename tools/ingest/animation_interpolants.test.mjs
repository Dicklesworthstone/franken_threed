import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {before,test} from 'node:test';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {specializeAnimationInterpolants} from './animation_interpolants_specialization.mjs';
import {buildApplication} from './build_application.mjs';
import * as reference from '../../upstream/three.js/build/three.core.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
const quaternionName='QuaternionLinearInterpolant';
const names=['LinearInterpolant','CubicInterpolant','BezierInterpolant',quaternionName];
const exports={...Object.fromEntries(names.map(name=>[name,'math/interpolants/'+name+'.js'])),
  AnimationMixer:'animation/AnimationMixer.js',AnimationClip:'animation/AnimationClip.js',
  VectorKeyframeTrack:'animation/tracks/VectorKeyframeTrack.js',NumberKeyframeTrack:'animation/tracks/NumberKeyframeTrack.js',
  QuaternionKeyframeTrack:'animation/tracks/QuaternionKeyframeTrack.js',Quaternion:'math/Quaternion.js',Object3D:'core/Object3D.js'};
const constants=['InterpolateLinear','InterpolateSmooth','InterpolateBezier','LoopOnce','LoopRepeat','LoopPingPong',
  'AdditiveAnimationBlendMode','ZeroSlopeEnding','ZeroCurvatureEnding','WrapAroundEnding'];
async function fixture(core=false,options={},hooks={}) {
  const entry='\0animation-interpolants-fixture',plugin=hooks.specialized===false?null:marchingCubesRollupPlugin(options);
  const quaternionPath=path.join(upstream,'src/math/Quaternion.js');
  const source=(core?`export {${[...Object.keys(exports),...constants]}} from ${JSON.stringify(path.join(upstream,'build/three.core.js'))};`:
    Object.entries(exports).map(([name,file])=>`export {${name}} from ${JSON.stringify(path.join(upstream,'src',file))};`).join('\n')+
    `export {${constants}} from ${JSON.stringify(path.join(upstream,'src/constants.js'))};`)+
    (plugin?`export {animationInterpolantDiagnostics as diagnostics} from ${JSON.stringify('\0f3d-animation-interpolants-adapter')};`:'')+
    (options.rustActionSamples?`export {AnimationAction} from ${JSON.stringify(path.join(upstream,'build/three.core.js'))};
      export {animationActionDiagnostics,installRustActionSamples} from ${JSON.stringify('\0f3d-animation-interpolants-adapter')};`:'');
  const bundle=await rollup({input:entry,plugins:[{name:'interpolation-fixture',resolveId(id) {
    if(id===entry)return id;
    return hooks.quaternionFile && path.basename(id)==='Quaternion.js'?hooks.quaternionFile:null;
  },load(id){return id===entry?source:id===quaternionPath?hooks.quaternionSource??null:null;}},...(plugin?[plugin]:[])]});
  try {
    const {output}=await bundle.generate({format:'es'}),code=output[0].code;
    return {api:await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),code,
      report:plugin?.api.getAnimationInterpolantsReport(),core};
  }finally{await bundle.close();}
}
let fixtures;
before(async()=>{fixtures=[await fixture(),await fixture(true)];});
const bytes=view=>new Uint8Array(view.buffer,view.byteOffset,view.byteLength);
function interpolant(api,name,{Type=Float32Array,Output=Float64Array,stride=name===quaternionName?4:3}={}) {
  const times=new Float32Array([0,.25,1,2]),values=new Type(Array.from({length:stride*4},(_,i)=>Math.sin(i*.7)*3));
  if(name===quaternionName)for(let key=0;key<4;key++)for(let lane=0;lane<stride;lane+=4) {
    const angle=(key+lane*.3)*.7;
    values.set([0,Math.sin(angle),0,Math.cos(angle)],key*stride+lane);
  }
  const value=new api[name](times,values,stride,new Output(stride+2).fill(71));
  if(name==='BezierInterpolant') {
    value.inTangents=new Type(stride*8);value.outTangents=new Float64Array(stride*8);
    for(let key=0;key<4;key++)for(let i=0;i<stride;i++) {
      value.inTangents[(key*stride+i)*2]=times[key]-.1;
      value.inTangents[(key*stride+i)*2+1]=values[key*stride+i]-.4;
      value.outTangents[(key*stride+i)*2]=times[key]+.1;
      value.outTangents[(key*stride+i)*2+1]=values[key*stride+i]+.3;
    }
  }
  return value;
}
function compare(a,b,time) {
  const identity=a.resultBuffer;
  assert.equal(a.evaluate(time),identity);b.evaluate(time);
  assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
  assert.equal(a._cachedIndex,b._cachedIndex);
}

test('exact source/core interpolation bodies compile while edited sources retain their original path',()=>{
  for(const name of names) {
    const source=fs.readFileSync(path.join(upstream,'src/math/interpolants',name+'.js'),'utf8');
    assert.equal(specializeAnimationInterpolants(source+'\n// modified').changed,false);
  }
  for(const {api,report,core}of fixtures) {
    assert.equal(report.compiledModules,core?1:4);assert.equal(report.accelerationClaim,false);
    assert.deepEqual(report.modules.flatMap(m=>m.compiledMethods).sort(),names.map(name=>name+'.interpolate_').sort());
    assert.ok(report.modules.every(m=>m.sourceDerived && m.wasmBytes>0));
    for(const name of names) {assert.equal(api[name].prototype.interpolate_.name,'interpolate_');assert.equal(api[name].prototype.interpolate_.length,4);}
  }
});

test('source interval caches, ending modes, typed output and live track/tangent changes match byte for byte',()=>{
  for(const {api}of fixtures)for(const name of names)for(const Type of [Float32Array,Float64Array])
    for(const Output of [Float32Array,Float64Array,Int8Array,Uint8Array,Uint8ClampedArray,Int16Array,Uint16Array,Int32Array,Uint32Array]) {
      const a=interpolant(api,name,{Type,Output}),b=interpolant(reference,name,{Type,Output});
      const previous=api.diagnostics(api[name]).wasmCalls;
      for(const ending of [api.ZeroSlopeEnding,api.ZeroCurvatureEnding,api.WrapAroundEnding]) {
        a.settings=b.settings={endingStart:ending,endingEnd:ending};
        for(const t of [-1,0,.1,.24,.25,.8,1.4,2,4,1.7,.2,.2])compare(a,b,t);
      }
      a.sampleValues[4]=b.sampleValues[4]=-7.25;compare(a,b,.18);
      a.sampleValues=new Float64Array(a.sampleValues);b.sampleValues=new Float64Array(b.sampleValues);
      if(name==='BezierInterpolant') {
        a.inTangents=new Float64Array(a.inTangents);b.inTangents=new Float64Array(b.inTangents);
        a.outTangents[3]=b.outTangents[3]=8.5;
      }
      compare(a,b,.19);assert.ok(api.diagnostics(api[name]).wasmCalls>previous,name);
    }
});

test('quaternion sign correction, angle thresholds, extrapolation and typed stores preserve source bytes',()=>{
  const pairs=[
    [[0,0,0,1],[0,0,0,1]],
    [[0,.6,0,.8],[-0,-.6,-0,-.8]],
    [[0,0,0,1],[0,Math.sin(.01),0,Math.cos(.01)]],
    [[0,0,0,1],[0,Math.sqrt(1-.9995*.9995),0,.9995]],
    [[Math.sin(.6),0,0,Math.cos(.6)],[0,Math.sin(1.2),0,Math.cos(1.2)]],
    [[0,-0,0,1],[-0,0,-0,1]],
    [[3,0,0,4],[2,0,0,5]],
  ];
  for(const {api}of fixtures)for(const Type of [Float32Array,Float64Array])
    for(const Output of [Float32Array,Float64Array,Int8Array,Uint8Array,Uint8ClampedArray,Int16Array,Uint16Array,Int32Array,Uint32Array])
      for(const pair of pairs) {
        const make=library=>new library[quaternionName](new Float64Array([0,1]),new Type(pair.flat()),4,new Output(7).fill(71));
        const a=make(api),b=make(reference),before=api.diagnostics(api[quaternionName]).wasmCalls;
        for(const time of [-.35,0,.13,.5,1,1.75]) {
          assert.equal(a.interpolate_(1,0,time,1),a.resultBuffer);b.interpolate_(1,0,time,1);
          assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
        }
        assert.equal(api.diagnostics(api[quaternionName]).wasmCalls-before,6);
      }
});

test('multi-quaternion strides retain repeated offset-zero stores and untouched subview tails',()=>{
  for(const {api}of fixtures)for(const stride of [0,4,8,12])for(const Output of [Float32Array,Float64Array,Int16Array]) {
    const make=library=>{
      const value=interpolant(library,quaternionName,{stride,Output});
      if(stride===0)value.sampleValues=new Float32Array([1]);
      const storage=new Output(18).fill(71),result=storage.subarray(3,15);
      // An untouched NaN payload must not refuse the finite active result.
      if(Output===Float64Array)new DataView(storage.buffer).setBigUint64(9*8,0x7ff8000000000042n,true);
      value.resultBuffer=result;return {value,storage};
    };
    const a=make(api),b=make(reference),before=api.diagnostics(api[quaternionName]).wasmCalls;
    a.value.interpolate_(1,0,.13,.25);b.value.interpolate_(1,0,.13,.25);
    assert.deepEqual(bytes(a.storage),bytes(b.storage));assert.equal(api.diagnostics(api[quaternionName]).wasmCalls-before,1);
    if(stride>4) {
      a.value.resultBuffer=a.value.resultBuffer.subarray(0,4);b.value.resultBuffer=b.value.resultBuffer.subarray(0,4);
      a.value.interpolate_(1,0,.19,.25);b.value.interpolate_(1,0,.19,.25);
      assert.deepEqual(bytes(a.storage),bytes(b.storage));assert.equal(api.diagnostics(api[quaternionName]).wasmCalls-before,2);
    }
  }
});

test('overlapping quaternion results retain recurrence across later quaternions in the same sample',()=>{
  for(const {api}of fixtures)for(const mixed of [false,true]) {
    const make=library=>{
      const value=interpolant(library,quaternionName,{stride:8});
      value.resultBuffer=mixed?new Float64Array(value.sampleValues.buffer,16,8):value.sampleValues.subarray(4,12);
      return value;
    };
    const a=make(api),b=make(reference),before=api.diagnostics(api[quaternionName]);
    a.interpolate_(1,0,.13,.25);b.interpolate_(1,0,.13,.25);
    assert.deepEqual(bytes(a.sampleValues),bytes(b.sampleValues));assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
    assert.equal(api.diagnostics(api[quaternionName]).wasmCalls,before.wasmCalls);
    assert.equal(api.diagnostics(api[quaternionName]).fallbackCalls,before.fallbackCalls+1);
  }
});

test('quaternion helper replacements, getters and abrupt second calls retain original partial publication',()=>{
  for(const {api}of fixtures)for(const mode of ['replacement','getter','throw']) {
    const a=interpolant(api,quaternionName,{stride:8}),b=interpolant(reference,quaternionName,{stride:8}),logs=[[],[]];
    const originals=[api,reference].map(owner=>Object.getOwnPropertyDescriptor(owner.Quaternion,'slerpFlat'));
    const before=api.diagnostics(api[quaternionName]);
    try {
      for(const [index,owner]of [api,reference].entries()) {
        const method=function(...args){
          logs[index].push([args[1],args[3],args[5],args[6]]);
          if(mode==='throw'&&logs[index].length===2)throw new Error('second quaternion');
          return Reflect.apply(originals[index].value,this,args);
        };
        Object.defineProperty(owner.Quaternion,'slerpFlat',mode==='getter'?{configurable:true,get(){logs[index].push('get');return method;}}:
          {...originals[index],value:method});
      }
      if(mode==='throw') {
        assert.throws(()=>a.interpolate_(1,0,.13,.25),/second quaternion/);
        assert.throws(()=>b.interpolate_(1,0,.13,.25),/second quaternion/);
      }else {a.interpolate_(1,0,.13,.25);b.interpolate_(1,0,.13,.25);}
    }finally{for(const [index,owner]of [api,reference].entries())Object.defineProperty(owner.Quaternion,'slerpFlat',originals[index]);}
    assert.deepEqual(logs[0],logs[1]);assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
    assert.equal(api.diagnostics(api[quaternionName]).wasmCalls,before.wasmCalls);
    assert.equal(api.diagnostics(api[quaternionName]).fallbackCalls,before.fallbackCalls+1);
  }
});

test('quaternion native and global Math getters preserve source callback counts and order',()=>{
  for(const {api}of fixtures)for(const name of ['acos','sin','sqrt','Math']) {
    const a=interpolant(api,quaternionName),b=interpolant(reference,quaternionName),logs=[[],[]];
    if(name==='sqrt')for(const value of [a,b])value.sampleValues.set([0,0,0,1,0,Math.sin(.01),0,Math.cos(.01)]);
    const owner=name==='Math'?globalThis:Math,original=Object.getOwnPropertyDescriptor(owner,name);
    const before=api.diagnostics(api[quaternionName]);let current=0;
    try {
      Object.defineProperty(owner,name,{configurable:true,get(){logs[current].push(name);return original.value;}});
      a.interpolate_(1,0,.13,.25);current=1;b.interpolate_(1,0,.13,.25);
    }finally{Object.defineProperty(owner,name,original);}
    assert.ok(logs[0].length>0);assert.deepEqual(logs[0],logs[1]);assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
    assert.equal(api.diagnostics(api[quaternionName]).wasmCalls,before.wasmCalls);
    assert.equal(api.diagnostics(api[quaternionName]).fallbackCalls,before.fallbackCalls+1);
  }
});

test('changed quaternion source and frontend helper loading retain the actual imported arithmetic',async()=>{
  const original=fs.readFileSync(path.join(upstream,'src/math/Quaternion.js'),'utf8');
  const modified=original.replace('dst[ dstOffset ] = x0;','dst[ dstOffset ] = x0 + 0.125;');
  const source=fs.readFileSync(path.join(upstream,'src/math/interpolants/QuaternionLinearInterpolant.js'),'utf8');
  assert.equal(specializeAnimationInterpolants(source).changed,false);
  assert.equal(specializeAnimationInterpolants(source,{quaternionSource:modified}).changed,false);
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-quaternion-interpolant-')),quaternionFile=path.join(root,'Quaternion.js');
  fs.writeFileSync(quaternionFile,modified.replace("'./MathUtils.js'",JSON.stringify(path.join(upstream,'src/math/MathUtils.js')))
    .replace("'../utils.js'",JSON.stringify(path.join(upstream,'src/utils.js'))));
  for(const hooks of [{quaternionSource:modified},{quaternionFile}]) {
    const {api,report}=await fixture(false,{},hooks),{api:oracle}=await fixture(false,{},{...hooks,specialized:false});
    const a=interpolant(api,quaternionName,{stride:8}),b=interpolant(oracle,quaternionName,{stride:8});
    compare(a,b,.13);assert.notEqual(a.resultBuffer[0],0);
    assert.equal(api.diagnostics(api[quaternionName]).wasmCalls,0);
    assert.equal(api.diagnostics(api[quaternionName]).fallbackCalls,hooks.quaternionSource?1:0);
    assert.equal(report.modules.some(value=>value.role===quaternionName),!!hooks.quaternionSource);
  }
});

test('property prefixes and proxy receivers preserve original observation order without duplicate reads',()=>{
  for(const {api}of fixtures)for(const name of names) {
    const logs=[[],[]],a=interpolant(api,name),b=interpolant(reference,name);
    a.intervalChanged_(1,0,.25);b.intervalChanged_(1,0,.25);
    const receivers=[a,b].map((value,index)=>new Proxy(value,{get(target,key){logs[index].push(key);return Reflect.get(target,key,target);}}));
    api[name].prototype.interpolate_.call(receivers[0],1,0,.13,.25);
    reference[name].prototype.interpolate_.call(receivers[1],1,0,.13,.25);
    assert.deepEqual(logs[0],logs[1]);assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
  }
});

test('overlapping, shared, proxy and short storage retain source writes and exceptions',()=>{
  for(const {api}of fixtures)for(const name of names)for(const mode of ['overlap','shared','proxy','short','throw']) {
    const logs=[[],[]];
    const prepare=(owner,index)=>{
      const value=interpolant(owner,name);value.intervalChanged_(1,0,.25);
      if(mode==='overlap')value.resultBuffer=value.sampleValues.subarray(1,4);
      if(mode==='shared')value.resultBuffer=new Float64Array(new SharedArrayBuffer(24));
      if(mode==='proxy')value.sampleValues=new Proxy(value.sampleValues,{get(target,key){logs[index].push(key);return Reflect.get(target,key,target);}});
      if(mode==='short')value.resultBuffer=new Float64Array(2);
      if(mode==='throw') {
        value.resultBuffer=[71,71,71];Object.defineProperty(value.resultBuffer,2,{set(v){logs[index].push(v);throw new RangeError('third store');}});
      }
      return value;
    };
    const a=prepare(api,0),b=prepare(reference,1),before=api.diagnostics(api[name]);
    for(const value of [a,b]) {
      if(mode==='throw')assert.throws(()=>value.interpolate_(1,0,.13,.25),{name:'RangeError',message:'third store'});
      else value.interpolate_(1,0,.13,.25);
    }
    assert.deepEqual(logs[0],logs[1]);
    for(let i=0;i<3;i++)assert.ok(Object.is(a.resultBuffer[i],b.resultBuffer[i]));
    assert.equal(api.diagnostics(api[name]).wasmCalls,before.wasmCalls);
  }
});

test('Bezier Math hooks and NaN payloads retain exact source operations before publication',()=>{
  for(const {api}of fixtures) {
    const a=interpolant(api,'BezierInterpolant'),b=interpolant(reference,'BezierInterpolant'),logs=[[],[]];
    const original=Object.getOwnPropertyDescriptor(Math,'abs');let current=0;
    try {
      Object.defineProperty(Math,'abs',{configurable:true,get(){logs[current].push('get');return value=>{logs[current].push(value);return original.value(value);};}});
      a.evaluate(.13);current=1;b.evaluate(.13);assert.deepEqual(logs[0],logs[1]);assert.ok(logs[0].length>0);
      assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
    }finally{Object.defineProperty(Math,'abs',original);}
    for(const name of names) {
      const x=interpolant(api,name,{Type:Float64Array}),y=interpolant(reference,name,{Type:Float64Array});
      x.sampleValues[1]=y.sampleValues[1]=NaN;
      const before=api.diagnostics(api[name]);compare(x,y,.13);
      assert.equal(api.diagnostics(api[name]).wasmCalls,before.wasmCalls);
      assert.equal(api.diagnostics(api[name]).lastFailure,'INTERPOLATION_NAN');
    }
  }
});

test('inherited iterator close hooks are never invoked by native preflight or refused sample ranges',()=>{
  const iteratorPrototype=Object.getPrototypeOf(Object.getPrototypeOf([][Symbol.iterator]()));
  for(const {api}of fixtures)for(const name of names)for(const throwing of [false,true])for(const index of [1,99]) {
    const a=interpolant(api,name),b=interpolant(reference,name);
    a.intervalChanged_(1,0,.25);b.intervalChanged_(1,0,.25);
    const before=api.diagnostics(api[name]),original=Object.getOwnPropertyDescriptor(iteratorPrototype,'return');
    let calls=0,failure;
    try {
      Object.defineProperty(iteratorPrototype,'return',{configurable:true,value(){
        calls++;if(throwing)throw new RangeError('unexpected IteratorClose');return {done:true};
      }});
      a.interpolate_(index,0,.13,.25);b.interpolate_(index,0,.13,.25);
    }catch(error){failure=error;}
    finally {
      if(original)Object.defineProperty(iteratorPrototype,'return',original);
      else Reflect.deleteProperty(iteratorPrototype,'return');
    }
    assert.equal(failure,undefined);assert.equal(calls,0);
    assert.deepEqual(bytes(a.resultBuffer),bytes(b.resultBuffer));
    assert.equal(api.diagnostics(api[name]).wasmCalls,before.wasmCalls);
    assert.equal(api.diagnostics(api[name]).lastFailure,'INTERPOLATION_PLATFORM');
  }
});

function actionPose(T) {
  const root=new T.Object3D(),mixer=new T.AnimationMixer(root),times=new Float32Array([0,.125,.6,1]);
  const tracks=[
    new T.VectorKeyframeTrack('.position',times,[0,-0,0,1,-0,3,2,4,8,4,6,9]),
    new T.QuaternionKeyframeTrack('.quaternion',times,[0,0,0,1,0,.6,0,.8,0,-.6,0,-.8,0,-.6,0,-.8]),
    new T.VectorKeyframeTrack('.scale',times,[1,1,1,1,2,1,2,3,4,3,4,5]),
  ];
  const action=mixer.clipAction(new T.AnimationClip('first',1,tracks)).play(),events=[];
  const read=()=>({time:mixer.time,local:action.time,loop:action._loopCount,events,
    pose:[...root.position,...root.quaternion,...root.scale],
    indices:action._interpolants.map(t=>t._cachedIndex),
    properties:action._propertyBindings.map(b=>[b.cumulativeWeight,b.cumulativeWeightAdditive,...bytes(b.buffer)])});
  return {root,action,tracks,mixer,events,read};
}

const runtime=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE??path.resolve(upstream,'../../out/browser-probe'));
test('packed actions preserve live keys, mixer buffers, loop effects and partial callback writes',
  {skip:!fs.existsSync(path.join(runtime,'f3d_runtime_bg.wasm'))&&'requires f3d-runtime'},async()=>{
  const wasm=await import(pathToFileURL(path.join(runtime,'f3d_runtime.js')));
  wasm.initSync({module:fs.readFileSync(path.join(runtime,'f3d_runtime_bg.wasm'))});
  const {api,report}=await fixture(true,{rustActionSamples:true});
  assert.ok(report.modules[0].actionSamples);
  const stats=()=>api.animationActionDiagnostics(api.AnimationAction);
  const pair=()=>[actionPose(api),actionPose(reference)];
  const run=(poses,dt)=>{
    for(const p of poses)p.mixer.update(dt);
    assert.deepEqual(poses[0].read(),poses[1].read());
  };
  const poses=pair();
  run(poses,.05);assert.equal(stats().rustCalls,0);
  assert.equal(api.installRustActionSamples(wasm),!!wasm.f3d_action_samples_into);
  if(!wasm.f3d_action_samples_into){run(poses,.1);assert.equal(stats().rustCalls,0);return;}
  for(const dt of [.075,.1,.45,-.3,.66,.2]){
    for(const p of poses)p.tracks[0].values[3]+=.125;
    run(poses,dt);
  }
  assert.equal(stats().rustCalls,6,JSON.stringify(stats()));assert.equal(stats().rustTracks,18);
  const two=pair();
  for(const [i,T] of [api,reference].entries()){
    const p=two[i],later=p.mixer.clipAction(new T.AnimationClip('later',1,p.tracks)).setEffectiveWeight(.4).play();
    p.mixer.addEventListener('loop',e=>{p.events.push([e.action.time,e.loopDelta]);later.stop();});
    p.mixer.addEventListener('finished',e=>p.events.push([e.action.time,e.direction]));
  }
  run(two,.75);assert.equal(stats().lastFailure,'ACTION_BINDING');
  run(two,.5);assert.ok(two[0].events.length);
  for(const p of two)p.action.setLoop(api.LoopOnce,1);
  run(two,1.1);assert.equal(two[0].events.at(-1)[1],1);
  const alias=pair();
  for(const p of alias)p.action._interpolants[2].sampleValues=new Float32Array(p.action._propertyBindings[0].buffer.buffer,0,12);
  run(alias,.1);assert.equal(stats().lastFailure,'ACTION_ALIAS');
  const cursors=pair();
  for(const p of cursors)p.action._interpolants[1].evaluate(.7);
  run(cursors,.25);assert.equal(stats().lastFailure,'ACTION_BINDING');
  for(const p of cursors)p.tracks[0].times[1]=.7; // nonmonotone after a live edit
  run(cursors,-.15);assert.equal(stats().lastFailure,null);
  for(const p of cursors)new Uint32Array(p.tracks[0].values.buffer)[0]=0x7fc01234;
  run(cursors,.01);assert.equal(stats().lastFailure,'ACTION_NAN');
  const trapped=pair();
  for(const p of trapped){
    const tracks=p.action._interpolants;
    tracks[1]=new Proxy(tracks[1],{
      getOwnPropertyDescriptor(){throw Error('speculative inspection');},
      get(track,key){if(key==='evaluate')p.events.push(p.action._propertyBindings[0].cumulativeWeight);
        return Reflect.get(track,key);},
      set(track,key,value){return Reflect.set(track,key,value);},
    });
  }
  run(trapped,.125);assert.deepEqual(trapped[0].events,[1]);assert.equal(stats().lastFailure,'ACTION_TRACK');
  const fault=pair(),before=stats().rustCalls;
  for(const p of fault){
    Object.defineProperty(p.action._interpolants[2],'evaluate',{get(){
      p.events.push(p.action._propertyBindings[0].cumulativeWeight);throw Error('late track');
    }});
    assert.throws(()=>p.mixer.update(.02),/late track/);
  }
  assert.deepEqual(fault[0].read(),fault[1].read());assert.deepEqual(fault[0].events,[1]);
  assert.equal(stats().rustCalls,before);
});

function scene(api,stopOnLoop) {
  const root=new api.Object3D();root.opacity=.5;root.morphTargetInfluences=[0,0,0,0];
  const clip=(name,scale,blend)=>{
    const bezier=new api.NumberKeyframeTrack('.opacity',[0,.4,1],[.2,.8,.1],api.InterpolateBezier);
    bezier.settings={inTangents:new Float32Array([-.1,.1,.3,.9,.9,.4]),outTangents:new Float32Array([.1,.6,.6,.5,1.1,0])};
    return new api.AnimationClip(name,1,[new api.VectorKeyframeTrack('.position',[0,.4,1],[0,0,0,2*scale,1,-1,-scale,2,3]),
      new api.VectorKeyframeTrack('.scale',[0,.4,1],[1,1,1,1.1,1.3,.7,.9,1.4,1.2],api.InterpolateSmooth),
      new api.QuaternionKeyframeTrack('.quaternion',[0,.4,1],[0,0,0,1,0,Math.sin(scale*.3),0,Math.cos(scale*.3),
        0,Math.sin(scale*.7),0,Math.cos(scale*.7)]),
      new api.NumberKeyframeTrack('.morphTargetInfluences',[0,1],[0,.2,.3,.4,1,.8,.4,.1]),bezier],blend);
  };
  const mixer=new api.AnimationMixer(root),actions=[clip('base',1),clip('overlay',-.7),clip('additive',.2,api.AdditiveAnimationBlendMode)]
    .map(value=>mixer.clipAction(value)),trace=[];
  actions[0].setLoop(api.LoopRepeat,3).setEffectiveWeight(.6).play();
  actions[1].setLoop(api.LoopPingPong,4).setEffectiveWeight(.4).play();
  actions[2].setLoop(api.LoopOnce,1).setEffectiveWeight(.1).play();actions[2].clampWhenFinished=true;
  const fromArray=root.position.fromArray;
  root.position.fromArray=function(...args){trace.push(['binding',mixer.time,...args[0].slice(args[1],args[1]+3)]);return Reflect.apply(fromArray,this,args);};
  for(const type of ['loop','finished'])mixer.addEventListener(type,event=>{
    trace.push([type,event.action.getClip().name,event.loopDelta??event.direction,mixer.time]);
    if(stopOnLoop && type==='loop' && event.action===actions[0])actions[1].stop();
  });
  return {root,mixer,actions,trace};
}
const snapshot=s=>({position:s.root.position.toArray(),scale:s.root.scale.toArray(),quaternion:s.root.quaternion.toArray(),opacity:s.root.opacity,
  morph:s.root.morphTargetInfluences,time:s.mixer.time,active:s.mixer._nActiveActions,trace:s.trace,
  actions:s.actions.map(a=>[a.time,a.enabled,a.paused,a.getEffectiveWeight(),a.getEffectiveTimeScale(),a._loopCount])});
test('real mixers retain blended vector/quaternion/morph/Bezier tracks, bindings, control changes and event effects',()=>{
  for(const {api}of fixtures)for(const stop of [false,true]) {
    const a=scene(api,stop),b=scene(reference,stop),before=names.map(name=>api.diagnostics(api[name]).wasmCalls);
    for(const [i,dt]of [.1,.2,.3,.5,.15,.8,.6,.7,-.2].entries()) {
      if(i===2)for(const s of [a,b])s.actions[0].crossFadeTo(s.actions[1],.3,true);
      if(i===4)for(const s of [a,b]){s.actions[0].setEffectiveWeight(.7);s.actions[0].getClip().tracks[0].values[4]=2.75;}
      a.mixer.update(dt);b.mixer.update(dt);assert.deepEqual(snapshot(a),snapshot(b));
    }
    assert.ok(a.trace.some(e=>e[0]==='loop'));assert.ok(a.trace.some(e=>e[0]==='finished'));
    for(const [i,name]of names.entries())assert.ok(api.diagnostics(api[name]).wasmCalls>before[i],name);
  }
});

test('native budgets cover active samples; iteration failure resumes the source suffix once',async()=>{
  const small=await fixture(false,{maxMemoryPages:1});
  for(const name of names) {
    const a=interpolant(small.api,name),b=interpolant(reference,name);
    for(const value of [a,b])for(const field of ['sampleValues','resultBuffer',...(name==='BezierInterpolant'?['inTangents','outTangents']:[])]) {
      const large=new Float64Array(20000).fill(71);large.set(value[field]);value[field]=large;
    }
    compare(a,b,.13);assert.equal(small.api.diagnostics(small.api[name]).wasmCalls,1);
  }
  const {api}=await fixture(false,{maxIterations:1});
  for(const name of names) {
    const options=name===quaternionName?{stride:8}:{};
    const a=interpolant(api,name,options),b=interpolant(reference,name,options);compare(a,b,.13);
    assert.equal(api.diagnostics(api[name]).wasmCalls,0);assert.equal(api.diagnostics(api[name]).fallbackCalls,1);
  }
});

test('application builds report the new kernels and retained execution works without WebAssembly',async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-interpolation-')),entry=path.join(root,'main.mjs'),out=path.join(root,'out');
  fs.writeFileSync(entry,`import {LinearInterpolant} from 'three';export const result=[...new LinearInterpolant(new Float32Array([0,1]),new Float32Array([2,7]),1).evaluate(.37)];`);
  const built=await buildApplication(entry,out,{specializeNumeric:true,packageRootUrl:pathToFileURL(upstream+path.sep).href});
  const report=JSON.parse(fs.readFileSync(path.join(out,built.numericSpecialization.reportFile),'utf8'));
  assert.equal(report.libraryKernels.animationInterpolants.compiledModules,1);
  const actual=await import(pathToFileURL(path.join(out,built.entryFiles[0])));
  assert.deepEqual(actual.result,[...new reference.LinearInterpolant(new Float32Array([0,1]),new Float32Array([2,7]),1).evaluate(.37)]);
  const wasm=globalThis.WebAssembly;
  try {
    globalThis.WebAssembly=undefined;
    const api=await import('data:text/javascript;base64,'+Buffer.from(fixtures[1].code+'\n// no Wasm').toString('base64'));
    for(const name of names) {
      compare(interpolant(api,name),interpolant(reference,name),.13);
      assert.equal(api.diagnostics(api[name]).wasmCalls,0);assert.equal(api.diagnostics(api[name]).fallbackCalls,1);
    }
  }finally{globalThis.WebAssembly=wasm;}
});
