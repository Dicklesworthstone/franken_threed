/** One source-ordered interpolation segment. Only its active samples are packed;
 * the complete animation track is never copied for one evaluation. Unknown
 * storage, overlapping output and observable effects resume the source suffix.
 */
import {instantiateNumericKernel,isNumericIntrinsic as native,numericArrayIterationIntact} from './numeric_kernel_runtime.mjs';
import {matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
import {quaternionFlatMethodsIntact,quaternionFlatPreparation} from './quaternion_flat_adapter.mjs';
const host=globalThis,apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf;
const hasOwn=Object.hasOwn,freeze=Object.freeze,integer=Number.isSafeInteger;
const get=WeakMap.prototype.get,set=WeakMap.prototype.set,F64=Float64Array,U8=Uint8Array;
const decode=host.atob,charCode=String.prototype.charCodeAt;
const records=new WeakMap(),classes=new WeakMap();
const data=(object,key)=>{const d=object && descriptor(object,key);return d && hasOwn(d,'value')?d.value:undefined;};
const typed=prototype(F64.prototype),length=descriptor(typed,'length').get,buffer=descriptor(typed,'buffer').get;
const byteOffset=descriptor(typed,'byteOffset').get,byteLength=descriptor(typed,'byteLength').get;
const tag=descriptor(typed,Symbol.toStringTag).get,bufferLength=descriptor(ArrayBuffer.prototype,'byteLength').get;
const resizable=descriptor(ArrayBuffer.prototype,'resizable')?.get,immutable=descriptor(ArrayBuffer.prototype,'immutable')?.get;
const numericTags=['Float64Array','Float32Array','Int8Array','Uint8Array','Uint8ClampedArray','Int16Array','Uint16Array','Int32Array','Uint32Array'];
const wasm=data(host,'WebAssembly'),nativeWasm=wasm && ['Module','Instance','Memory'].every(name=>native(data(wasm,name),name));
const math=data(host,'Math'),mathMethods=['abs','min','max'].map(name=>[name,data(math,name)]);
const nativeMath=mathMethods.every(([name,method])=>native(method,name));
const stats=()=>({wasmCalls:0,fallbackCalls:0,lastFailure:null});

// A single normal-blend action, after its time, event and weight effects.
// Only the first contribution to each property has a pure copy accumulator.
const actionMembers=new WeakSet(),memberHas=WeakSet.prototype.has,memberAdd=WeakSet.prototype.add;
const ArrayClass=Array,F32=Float32Array,finite=Number.isFinite;
const actionStats=new WeakMap();
let rustSamples=null;
export function installRustActionSamples(wasm) {
  const entry=wasm?.f3d_action_samples_into;
  if(typeof entry!=='function')return false;
  if(rustSamples&&rustSamples!==entry)throw Error('ANIMATION_RUNTIME: conflicting action owners');
  rustSamples=entry;return true;
}
export function animationActionDiagnostics(Action) {
  return freeze({...apply(get,actionStats,[Action])});
}
export function registerActionMember(object) {apply(memberAdd,actionMembers,[object]);}
export function createActionList(Ctor,n) {
  const list=new Ctor(n);
  if(Ctor===ArrayClass&&native(Ctor,'Array'))registerActionMember(list);
  return list;
}
const witnessed=o=>apply(memberHas,actionMembers,[o]);
export function createActionDispatch(Action,Base,Linear,Rotation,Mixer,Quaternion,limit) {
  const base=Base.prototype,linear=Linear.prototype,rotation=Rotation.prototype,mixer=Mixer.prototype;
  const evaluate=data(base,'evaluate'),changed=data(base,'intervalChanged_'),accumulate=data(mixer,'accumulate');
  const lerp=data(linear,'interpolate_'),slerp=data(rotation,'interpolate_');
  const counts={rustCalls:0,rustTracks:0,fallbackCalls:0,lastFailure:null};
  apply(set,actionStats,[Action,counts]);
  const decline=reason=>{counts.fallbackCalls++;counts.lastFailure=reason;return false;};
  let packet,reply;
  const trig=new F64(4);
  return function sample(tracks,bindings,t,index,weight){
    if(!rustSamples)return false;
    if(!witnessed(tracks)||!witnessed(bindings)||!finite(t)||!finite(weight)||!(index===0||index===1))
      return decline('ACTION_INPUT');
    const n=data(tracks,'length');
    if(!integer(n)||n<2||n>limit||data(bindings,'length')!==n)return decline('ACTION_COUNT');
    const prepare=quaternionFlatPreparation(Quaternion);
    if(!prepare||!numericArrayIterationIntact()||data(base,'evaluate')!==evaluate||
       data(base,'intervalChanged_')!==changed||data(mixer,'accumulate')!==accumulate||
       data(linear,'interpolate_')!==lerp||data(rotation,'interpolate_')!==slerp)
      return decline('ACTION_METHOD');
    for(const proto of [linear,rotation])if(prototype(proto)!==base||descriptor(proto,'evaluate')||
       descriptor(proto,'intervalChanged_'))return decline('ACTION_METHOD');
    const first=data(tracks,0);
    if(!witnessed(first))return decline('ACTION_TRACK');
    const times=data(first,'parameterPositions'),pp=storage(times),start=data(first,'_cachedIndex');
    if(!pp||prototype(times)!==F32.prototype&&prototype(times)!==F64.prototype||
       descriptor(times,'length')||!integer(start)||start<0||start>pp.count)return decline('ACTION_TIME');
    // Use the pinned interval search once on a private cursor. All tracks
    // must agree on its starting state, including after seeks or key edits.
    const interval=apply(evaluate,{
      parameterPositions:times,_cachedIndex:start,intervalChanged_:changed,
      copySampleValue_(){return null;},
      interpolate_(i,a,time,b){return {i,alpha:(time-a)/(b-a)};},
    },[t]);
    if(!interval||!finite(interval.alpha))return decline('ACTION_TIME');
    const {i,alpha}=interval,inputs=new Set(),outputs=new Set();
    inputs.add(pp.backing);
    try {
      if(!packet||packet.length!==11*n){
        const next=new F64(11*n);
        reply=new F64(next.buffer,0,4*n);packet=next;
      }
      for(let j=0;j<n;j++){
        const track=data(tracks,j),binding=data(bindings,j);
        if(!witnessed(track)||!witnessed(binding)||prototype(binding)!==mixer||
           descriptor(binding,'accumulate')||descriptor(track,'evaluate')||descriptor(track,'intervalChanged_')||
           descriptor(track,'interpolate_')||data(track,'parameterPositions')!==times)return decline('ACTION_TRACK');
        const proto=prototype(track),size=proto===linear?3:proto===rotation?4:0;
        const cached=descriptor(track,'_cachedIndex'),current=descriptor(binding,'cumulativeWeight');
        if(!size||data(track,'valueSize')!==size||data(binding,'valueSize')!==size||
           !cached?.writable||cached.value!==start||
           !current?.writable||current.value!==0)return decline('ACTION_BINDING');
        const values=data(track,'sampleValues'),out=data(binding,'buffer');
        const src=storage(values),dst=storage(out,true);
        if(!src||!dst||src.count<(i+1)*size||dst.count<(index+2)*size||
           data(track,'resultBuffer')!==out||apply(tag,out,[])!=='Float64Array')return decline('ACTION_STORAGE');
        inputs.add(src.backing);
        if(outputs.has(src.backing)||outputs.has(dst.backing)||inputs.has(dst.backing))return decline('ACTION_ALIAS');
        outputs.add(dst.backing);
        const k=11*j,right=i*size,left=right-size;
        packet[k]=size;
        for(let lane=0;lane<size;lane++){packet[k+1+lane]=values[left+lane];packet[k+5+lane]=values[right+lane];}
        if(size===4){
          prepare(values,values,alpha,trig,left,right);
          packet[k+9]=trig[2]/trig[1];packet[k+10]=trig[3]/trig[1];
        }
      }
      if(rustSamples(packet,alpha,reply)!==reply||reply.length!==4*n)return decline('ACTION_REPLY');
      for(let j=0;j<reply.length;j++)if(reply[j]!==reply[j])return decline('ACTION_NAN');
    }catch{return decline('ACTION_EXECUTION');}
    // No callbacks or aliasing can observe the private evaluation above.
    // Commit the incoming and accumulator regions in original track order.
    for(let j=0;j<n;j++){
      const track=tracks[j],binding=bindings[j],out=binding.buffer,size=track.valueSize;
      track._cachedIndex=i;
      for(let lane=0;lane<size;lane++)out[lane]=reply[4*j+lane];
      for(let lane=0;lane<size;lane++)out[(index+1)*size+lane]=out[lane];
      binding.cumulativeWeight=weight;
    }
    counts.rustCalls++;counts.rustTracks+=n;counts.lastFailure=null;return true;
  };
}

export function createAnimationInterpolantDispatch(Class,mode,base64,resolveMath,maxMemoryBytes,Quaternion=null) {
  const token=freeze({}),record={mode,base64,resolveMath,maxMemoryBytes,Quaternion,attempted:false,kernel:null,statistics:stats()};
  apply(set,records,[token,record]);apply(set,classes,[Class,record]);return token;
}
function platform(record) {
  if(!nativeWasm || !numericArrayIterationIntact() || !matrixNumericPlatformIntact())return false;
  // Inlining a pinned helper never authorizes bypassing an application override
  // or getter on the actual Quaternion binding used by the source interpolant.
  if(record.mode==='quaternion' && !quaternionFlatMethodsIntact(record.Quaternion))return false;
  if(record.mode!=='bezier')return true;
  if(!nativeMath || data(host,'Math')!==math)return false;
  for(const [name,method]of mathMethods)if(data(math,name)!==method)return false;
  return record.resolveMath()===math;
}
function storage(view,writable=false) {
  try {
    const type=apply(tag,view,[]);let numeric=false;
    for(let i=0;i<numericTags.length;i++)if(type===numericTags[i]){numeric=true;break;}
    if(!numeric)return null;
    const count=apply(length,view,[]),backing=apply(buffer,view,[]);
    if(!apply(bufferLength,backing,[]) || resizable && apply(resizable,backing,[]) ||
        writable && immutable && apply(immutable,backing,[]))return null;
    return {view,count,backing,offset:apply(byteOffset,view,[]),bytes:apply(byteLength,view,[])};
  }catch{return null;}
}
const span=(input,start,size)=>typeof start==='number' && integer(start) && start>=0 && start<=input.count-size;
const overlaps=(a,b)=>a.backing===b.backing && a.offset<b.offset+b.bytes && b.offset<a.offset+a.bytes;
function inputs(record,result,values,stride,args) {
  if(typeof stride!=='number' || !integer(stride) || stride<0 || stride>record.maxMemoryBytes/80)return null;
  if(record.mode==='quaternion' && stride%4!==0)return null;
  // The pinned quaternion loop always writes offset zero. A wider sample size
  // repeats those four stores and leaves the rest of the result untouched.
  const written=record.mode==='quaternion' && stride>0?4:stride;
  const target=storage(result,true),samples=storage(values);
  if(!target || !samples || target.count<written || overlaps(target,samples))return null;
  const mode=record.mode;
  for(let i=0;i<args.length;i++)if(!(mode==='bezier' && (i===2 || i===3)) && typeof args[i]!=='number')return null;
  let offsets,tangents=null;
  if(mode==='linear'||mode==='quaternion')offsets=[(args[0]-1)*stride,args[0]*stride];
  else if(mode==='gltfCubicSpline') {
    const current=args[0]*(stride*3);
    // Previous value/outgoing tangent and current incoming tangent/value are
    // the only source windows read by the Hermite segment. Unused keyframes
    // and the first/last tangent vectors do not enter the copied transaction.
    offsets=[current-2*stride,current-stride,current,current+stride];
  }
  else if(mode==='cubic')offsets=[args[2],args[1],args[0],args[3]];
  else {
    offsets=[args[1],args[0]];
    const incoming=storage(args[2]),outgoing=storage(args[3]),current=args[4]*stride*2,previous=(args[4]-1)*stride*2;
    if(!incoming || !outgoing || overlaps(target,incoming) || overlaps(target,outgoing) ||
        !span(incoming,current,stride*2) || !span(outgoing,previous,stride*2))return null;
    tangents={incoming,outgoing,current,previous};
  }
  for(const offset of offsets)if(!span(samples,offset,stride))return null;
  return {target,samples,offsets,tangents,written};
}
function kernel(record) {
  if(!record.attempted) {
    record.attempted=true;
    try {
      const binary=apply(decode,host,[record.base64]),bytes=new U8(binary.length);
      for(let i=0;i<binary.length;i++)bytes[i]=apply(charCode,binary,[i]);
      record.kernel=instantiateNumericKernel(bytes,{resolveMath:record.resolveMath});
    }catch{record.failure='INTERPOLATION_INITIALIZATION';}
    record.base64=null;
  }
  return record.kernel;
}
export function tryAnimationInterpolant(token,result,values,stride,...args) {
  const record=apply(get,records,[token]);if(!record)return false;
  const current=record.statistics,fallback=reason=>{current.fallbackCalls++;current.lastFailure=reason;return false;};
  if(!platform(record))return fallback('INTERPOLATION_PLATFORM');
  let input=inputs(record,result,values,stride,args);if(!input)return fallback('INTERPOLATION_STORAGE');
  const runtime=kernel(record);if(!runtime)return fallback(record.failure);
  // Instantiation can encounter host policy hooks; do not reuse a source proof
  // across it. No application code runs while the packed arrays are borrowed.
  if(!platform(record) || !(input=inputs(record,result,values,stride,args)))return fallback('INTERPOLATION_STORAGE');
  let output;
  try {
    output=new F64(input.written);
    // Leave the first glTF incoming-tangent slot empty to preserve the exact
    // source offset expressions at normalized keyframe index 1.
    const first=record.mode==='gltfCubicSpline'?1:0;
    const packed=new F64((input.offsets.length+first)*stride);
    for(let key=0;key<input.offsets.length;key++)for(let i=0;i<stride;i++)
      packed[(key+first)*stride+i]=values[input.offsets[key]+i];
    if(record.mode==='linear'||record.mode==='quaternion'||record.mode==='gltfCubicSpline')
      runtime.run(output,packed,stride,1,args[1],args[2],args[3]);
    else if(record.mode==='cubic')runtime.run(output,packed,stride,2*stride,stride,0,3*stride,...args.slice(4));
    else {
      const incoming=new F64(4*stride),outgoing=new F64(2*stride),t=input.tangents;
      for(let i=0;i<stride*2;i++) {
        incoming[stride*2+i]=t.incoming.view[t.current+i];outgoing[i]=t.outgoing.view[t.previous+i];
      }
      runtime.run(output,packed,stride,stride,0,incoming,outgoing,1,args[5],args[6],args[7]);
    }
  }catch{return fallback(runtime.diagnostics.lastGuardFailure??'INTERPOLATION_EXECUTION');}
  // Different engine NaN payloads must not escape through a typed-buffer alias.
  for(let i=0;i<input.written;i++)if(output[i]!==output[i])return fallback('INTERPOLATION_NAN');
  for(let i=0;i<input.written;i++)result[i]=output[i];
  current.wasmCalls++;current.lastFailure=null;return true;
}
export function animationInterpolantDiagnostics(Class) {
  return freeze({...apply(get,classes,[Class])?.statistics??stats()});
}
