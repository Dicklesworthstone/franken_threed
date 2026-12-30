/** A guarded, synchronous Euler/quaternion transaction for ordinary source
 * objects. Math.sin/cos stay in JS to preserve the engine's exact source values.
 * Packing and identity-preserving publication are included; no speed claim. */
import {instantiateNumericKernel,isNumericIntrinsic as native,numericArrayIterationIntact} from './numeric_kernel_runtime.mjs';
import {matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
import {isTransformChildren,isTransformNumeric} from './transform_batch_adapter.mjs';
import {isNumericObject} from './numeric_objects.mjs';
const host=globalThis,apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf;
const hasOwn=Object.hasOwn,freeze=Object.freeze,create=Object.create,isArray=Array.isArray;
const arrayPrototype=Array.prototype,iteratorKey=Symbol.iterator;
const get=WeakMap.prototype.get,set=WeakMap.prototype.set,has=WeakSet.prototype.has,add=WeakSet.prototype.add;
const F64=Float64Array,U8=Uint8Array,WeakMapType=WeakMap;
const decode=host.atob,charCode=String.prototype.charCodeAt,isInteger=Number.isSafeInteger;
const kernels=new WeakMap(),plans=new WeakMap(),owners=new WeakMap(),numbers=new WeakMap(),sourceClasses=new WeakMap(),dataObjects=new WeakSet(),statistics=new WeakMap();
const own=(object,key)=>{if(object==null)return null;const d=descriptor(object,key);return d && hasOwn(d,'value')?d:null;};
const data=(object,key)=>own(object,key)?.value;
const math=data(host,'Math'),cos=data(math,'cos'),sin=data(math,'sin');
const nativeTrig=native(cos,'cos') && native(sin,'sin');
const wasm=data(host,'WebAssembly');
const nativeWasm=wasm && ['Module','Instance','Memory'].every(name=>native(data(wasm,name),name));
const fields=['_x','_y','_z'],quaternionFields=['_x','_y','_z','_w'];
const lookup=(map,key)=>apply(get,map,[key]);

let rustEuler=null;
export function installRustEulerUpdate(wasm){
  const entry=wasm?.f3d_euler_quaternions_into;
  if(typeof entry!=='function')return false;
  if(rustEuler && rustEuler!==entry)throw new Error('EULER_UPDATE_RUNTIME: one application runtime must own Euler updates');
  rustEuler=entry;
  return true;
}

export function createEulerUpdateKernel(base64,orders,maxMemoryPages,stride,maxIterations){
  const token=freeze({});
  // Instance-only callers still need source class and callback identities.
  if(base64===undefined){apply(set,kernels,[token,{classes:create(null)}]);return token;}
  const capacity=(maxMemoryPages*65536-9*8)/(stride*8);
  apply(set,kernels,[token,{base64,orders,stride,maxIterations,classes:create(null),maxRows:capacity-capacity%1,
    attempted:false,kernel:null,scratch:null}]);
  return token;
}
export function registerEulerUpdateClass(token,name,Class){
  const record=lookup(kernels,token),proto=data(Class,'prototype'),properties=create(null);
  for(const key of ['x','y','z','order','set','setFromEuler'])properties[key]=descriptor(proto,key);
  const entry={name,proto,parent:prototype(proto),properties};
  if(record)record.classes[name]=entry;
  else apply(set,sourceClasses,[Class,entry]);
}
/** An imported constructor is not inspected: only its prior, source-local
 * registration can supply the class contract. Unknown/Proxy imports stay cold. */
export function bindEulerUpdateClass(token,name,Class){
  const record=lookup(kernels,token),entry=lookup(sourceClasses,Class);
  if(record && entry?.name===name)record.classes[name]=entry;
}
export function registerEulerUpdateNumeric(object,token,name,Class=null){
  apply(set,numbers,[object,{record:lookup(kernels,token),name,Class,lastRead:null,lastWrite:null}]);
}
export function registerEulerUpdateOwner(object,rotation,quaternion,callback,token,reverse){
  // Object3D is derived: an altered superclass can return a Proxy as `this`.
  // Only its verified non-derived allocation may authorize descriptor guards.
  if(isNumericObject(object))apply(set,owners,[object,{record:lookup(kernels,token),rotation,quaternion,callback,reverse}]);
}
export function hasSourceQuaternionChange(object){
  const owner=lookup(owners,object);
  return !!owner?.reverse&&data(object,'rotation')===owner.rotation&&data(object,'quaternion')===owner.quaternion&&
    data(owner.quaternion,'_onChangeCallback')===owner.reverse;
}
export function registerEulerUpdateData(object){apply(add,dataObjects,[object]);return object;}
export function isEulerUpdateData(object){return apply(has,dataObjects,[object]);}
export function createEulerUpdatePlan(metadata){
  const token=freeze({}),operations=new F64(9);
  for(let i=0;i<9;i++)operations[i]=metadata.operations[i];
  apply(set,plans,[token,{direct:data(metadata,'direct')===true,boundField:metadata.boundField,childrenBound:metadata.childrenBound===true,
    iterate:data(metadata,'iterate')===true,path:freeze(metadata.path),scales:freeze(metadata.scales),
    constants:freeze(data(metadata,'constants')),operations}]);
  return token;
}
function platform(){return nativeTrig && nativeWasm && matrixNumericPlatformIntact() &&
  data(host,'Math')===math && data(math,'cos')===cos && data(math,'sin')===sin;}
function sameDescriptor(actual,expected){
  if(!actual || !expected)return actual===expected;
  return hasOwn(actual,'value')===hasOwn(expected,'value') && actual.value===expected.value &&
    actual.get===expected.get && actual.set===expected.set;
}
function numeric(object,witness,name,record,writable,classes,values,offset=0){
  if(!witness || witness.name!==name)return null;
  const cls=witness.record?.classes[name]??lookup(sourceClasses,witness.Class);
  if(record && cls!==record.classes[name])return null;
  if(!cls || prototype(object)!==cls.proto)return null;
  // All source witnesses are ordinary allocations. No callback can run during
  // this admission pass, so shared class descriptors need one check per class.
  let checked=lookup(classes,cls);
  if(!checked){
    if(prototype(cls.proto)!==cls.parent)return null;
    if(name==='Euler')for(const key of ['x','y','z']){
      if(!sameDescriptor(descriptor(cls.proto,key),cls.properties[key]))return null;
    }
    const key=name==='Euler'?'set':'setFromEuler';
    checked={__proto__:null,cls,inherited:descriptor(cls.proto,key)};
    apply(set,classes,[cls,checked]);
  }
  if(name==='Euler' && (descriptor(object,'x') || descriptor(object,'y') || descriptor(object,'z')))return null;
  // The kernel completely overwrites each quaternion. Its four writable
  // destinations need proof but their previous numbers need no snapshot.
  const keys=name==='Euler'?fields:quaternionFields;
  for(let i=0;i<keys.length;i++){
    const d=own(object,keys[i]);if(!d || typeof d.value!=='number' || writable && !d.writable)return null;
    if(values)values[offset+i]=d.value;
  }
  return checked;
}
function readVelocity(speed,witness,classes,values){
  // Pinned Vector3 allocations store their public components as own values.
  // Accept only those cells. Replaced accessors must run in the source loop.
  if(isTransformNumeric(speed)){
    const x=data(speed,'x'),y=data(speed,'y'),z=data(speed,'z');
    if(typeof x==='number' && typeof y==='number' && typeof z==='number'){
      values[0]=x;values[1]=y;values[2]=z;return true;
    }
  }
  return !!numeric(speed,witness,'Euler',null,false,classes,values);
}
function method(object,key,proof){
  const value=descriptor(object,key)??proof.inherited,expected=proof.cls.properties[key];
  return !!value && hasOwn(value,'value') && value.value===expected?.value && typeof value.value==='function';
}
function rustWorkspace(record,count){
  // No application identities or Wasm views survive the call. The reply
  // aliases the private packet only after the binding has copied its inputs.
  let scratch=record.scratch;
  if(!scratch || scratch.count<count){
    const state=new F64(count*7);
    scratch=record.scratch={count,state,angles:new F64(count*3),reply:new F64(state.buffer,0,count*4)};
  }
  if(scratch.count===count)return scratch;
  return {state:scratch.state.subarray(0,count*7),angles:scratch.angles,reply:scratch.reply.subarray(0,count*4)};
}
function component(state,offset,ops,axis){
  const left=state[offset+ops[3*axis]],right=state[offset+3+axis],op=ops[3*axis+2];
  return op===0?left+right:op===1?left-right:op===2?left*right:op===3?left/right:left;
}
function rustUpdate({state,count,rust},ops){
  for(let i=0;i<count;i++){
    const p=i*7,a=i*3;
    // A rotation.set argument may read any original axis. Finish all three
    // expressions before reusing the input cells for the host half angles.
    const x=component(state,p,ops,0),y=component(state,p,ops,1),z=component(state,p,ops,2);
    rust.angles[a]=x;rust.angles[a+1]=y;rust.angles[a+2]=z;
    state[p]=cos(x/2);state[p+1]=cos(y/2);state[p+2]=cos(z/2);
    state[p+3]=sin(x/2);state[p+4]=sin(y/2);state[p+5]=sin(z/2);
  }
  return rustEuler(state,rust.reply)===rust.reply;
}
function input(group,bound,plan,scale,start,resume){
  if(typeof scale!=='number')return null;
  // A direct iterator already holds its list in group. For group.children
  // retain the iterated array in the otherwise unused bound slot. A callback
  // can replace the property without redirecting the live iterator.
  const capture=plan.iterate && resume && !plan.direct;
  const children=plan.direct?group:capture && start>0?resume[1]:data(group,'children');
  if(!plan.direct && !isTransformChildren(children))return null;
  // Only probe ordinary witnessed lists. An own iterator (even an accessor)
  // or a custom prototype must be observed by the source for-of exactly once.
  if(plan.iterate && (prototype(children)!==arrayPrototype || descriptor(children,iteratorKey) ||
    !numericArrayIterationIntact()))return null;
  if(capture && start===0)resume[1]=children;
  let count;
  if(plan.childrenBound)count=data(children,'length');
  else if(plan.boundField===null)count=bound;
  else {
    if(!apply(has,dataObjects,[bound]))return null;
    count=data(bound,plan.boundField);
  }
  if(!isInteger(count) || count<start || count>data(children,'length'))return null;
  if(count===start)return {count:0};
  // A callback can replace any committed row. Select a direct list's
  // registration from the current packet, never from the completed prefix.
  const total=count,remaining=total-start,retryStride=32,minRetry=128;
  const root=lookup(owners,plan.direct?data(children,start):group);
  if(!root?.record.stride){
    // Keep the same bounded retry for a leading accessor or foreign object.
    // Only inspect an own data slot and revalidate it after the source runs.
    if(plan.direct && resume && remaining>=minRetry){
      const next=lookup(owners,data(children,start+retryStride));
      if(next?.record.stride && total<=next.record.maxIterations)resume[3]=start+retryStride-1;
    }
    return null;
  }
  count=remaining>root.record.maxRows?root.record.maxRows:remaining;
  const {stride}=root.record;
  let rust=rustEuler && rustWorkspace(root.record,count);
  const workspace=!rust && count && root.record.kernel?.reserveF64(count*stride,plan.operations.length);
  const state=rust?rust.state:workspace?workspace.views[0]:new F64(count*stride);
  // Use the same identity to mark every input and output during this one
  // admission pass. Witnesses only retain an empty token: a removed child
  // cannot keep its former siblings alive. A failed pass needs no cleanup.
  const admission={},entries=[],velocity=new F64(3),classes=new WeakMapType();
  let i=0;
  admit:for(;i<count;i++){
    const child=data(children,start+i),owner=lookup(owners,child);
    if(!owner || owner.record!==root.record ||
      data(child,'rotation')!==owner.rotation || data(child,'quaternion')!==owner.quaternion)break;
    const rotationWitness=lookup(numbers,owner.rotation),quaternionWitness=lookup(numbers,owner.quaternion);
    if(!rotationWitness || !quaternionWitness || rotationWitness.lastRead===admission || rotationWitness.lastWrite===admission ||
      quaternionWitness.lastRead===admission || quaternionWitness.lastWrite===admission)break;
    rotationWitness.lastWrite=admission;quaternionWitness.lastWrite=admission;
    const offset=i*stride,ops=plan.operations;
    const euler=numeric(owner.rotation,rotationWitness,'Euler',root.record,true,classes,state,offset);
    const quaternion=numeric(owner.quaternion,quaternionWitness,'Quaternion',root.record,true,classes,null);
    const order=own(owner.rotation,'_order');
    if(!euler || !quaternion || !order || !order.writable)break;
    if(!method(owner.rotation,'set',euler) || !method(owner.quaternion,'setFromEuler',quaternion)){
      // A shared prototype replacement can affect every remaining child.
      if(!sameDescriptor(euler.inherited,euler.cls.properties.set) ||
         !sameDescriptor(quaternion.inherited,quaternion.cls.properties.setFromEuler))return null;
      break;
    }
    if(data(owner.rotation,'_onChangeCallback')!==owner.callback)break;
    let orderIndex=-1;
    for(let j=0;j<root.record.orders.length;j++)if(order.value===root.record.orders[j]){orderIndex=j;break;}
    if(orderIndex<0)break;
    state[offset+6]=orderIndex;
    entries[i]=owner;
    if(plan.constants){
      for(let j=0;j<3;j++)state[offset+j+3]=plan.constants[j]??0;
      continue;
    }
    let speed=child;
    for(let j=0;j<plan.path.length;j++){
      if(j>0 && !apply(has,dataObjects,[speed]))break admit;
      speed=data(speed,plan.path[j]);
    }
    const speedWitness=lookup(numbers,speed);
    if(speedWitness?.lastWrite===admission || !readVelocity(speed,speedWitness,classes,velocity))break;
    if(speedWitness)speedWitness.lastRead=admission;
    for(let j=0;j<3;j++){
      const delta=velocity[ops[j*3+1]],mode=plan.scales[j];
      const step=mode==='none'?delta:mode==='multiply'?delta*scale:mode==='divide'?delta/scale:scale*delta;
      state[offset+j+3]=step;
    }
  }
  const stopped=i<count;
  if(stopped){
    // Amortize repeated refusals in a dense run of custom rows.
    if(!resume || count<minRetry || total>root.record.maxIterations)return null;
    if(i<retryStride){resume[3]=start+retryStride-1;return null;}
    count=i;
    // The generated loop accepts a prefix count. Rust requires two exact
    // subviews of the already populated packet, with no second admission.
    if(rust)rust=rustWorkspace(root.record,count);
  }
  if(workspace)for(let i=0;i<plan.operations.length;i++)workspace.views[1][i]=plan.operations[i];
  return {record:root.record,workspace,rust,state:rust?rust.state:state,count,total,entries,stopped};
}
function kernel(record){
  if(!record.attempted){
    record.attempted=true;
    try{
      const binary=apply(decode,host,[record.base64]),bytes=new U8(binary.length);
      for(let i=0;i<binary.length;i++)bytes[i]=apply(charCode,binary,[i]);
      record.kernel=instantiateNumericKernel(bytes,{resolveMath:()=>math,residentF64:true});
    }catch{record.failure='EULER_UPDATE_INITIALIZATION';}
    record.base64=null;
  }
  return record.kernel;
}
// Return -1 on completion, otherwise the first iteration still owned by the
// source loop. A runtime failure can occur after earlier chunks have committed.
export function tryEulerUpdateLoop(group,bound,token,scale,start=0,resume=null){
  const plan=lookup(plans,token);
  if(plan?.direct ? !(isTransformChildren(group) || (isEulerUpdateData(group) && isArray(group))) :
    !lookup(owners,group))return start;
  let stats=lookup(statistics,group);
  if(!stats){stats={wasmCalls:0,objects:0,fallbackCalls:0,lastFailure:null};apply(set,statistics,[group,stats]);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return start;};
  if(!plan || !platform())return fallback('EULER_UPDATE_PLATFORM');
  for(;;){
    let prepared,runtime;
    try{
      prepared=input(group,bound,plan,scale,start,resume);if(!prepared)return fallback('EULER_UPDATE_GUARD');
      if(prepared.count===0)return -1;
      // Charge every child once, even when a loop crosses packet boundaries.
      if((start>0 || prepared.rust || prepared.total>prepared.count) && prepared.total>prepared.record.maxIterations)
        return fallback('EULER_UPDATE_ITERATION_LIMIT');
      if(prepared.rust){
        if(!rustUpdate(prepared,plan.operations))return fallback('EULER_UPDATE_WASM_OUTPUT');
      }else{
        const initialized=prepared.record.attempted;
        runtime=kernel(prepared.record);if(!runtime)return fallback(prepared.record.failure);
        if(!platform())return fallback('EULER_UPDATE_PLATFORM');
        if(!initialized && !(prepared=input(group,bound,plan,scale,start,resume)))return fallback('EULER_UPDATE_GUARD');
        if(prepared.workspace)prepared.workspace.run(prepared.count);
        else runtime.run(prepared.state,plan.operations,prepared.count);
      }
    }catch{return fallback(runtime?.diagnostics.lastGuardFailure??'EULER_UPDATE_EXECUTION');}
    // Only a completed chunk publishes. A later alias reads these updated
    // cells just as the source would, and a later getter/callback executes in
    // the original suffix with all preceding effects visible.
    const {rust,state}=prepared,angles=rust?rust.angles:state,quaternions=rust?rust.reply:state;
    for(let i=0;i<prepared.count;i++){
      const entry=prepared.entries[i],offset=rust?i*3:i*prepared.record.stride,q=rust?i*4:offset+3;
      // Opcode 4 reads the original angle for quaternion assembly only.
      for(let j=0;j<3;j++)if(plan.operations[3*j+2]!==4)
        entry.rotation[fields[j]]=angles[offset+j];
      for(let j=0;j<4;j++)entry.quaternion[quaternionFields[j]]=quaternions[q+j];
    }
    if(rust){
      stats.rustWasmCalls=(stats.rustWasmCalls??0)+1;
      stats.rustObjects=(stats.rustObjects??0)+prepared.count;
      stats.implementationOwner='rust-wasm-f3d-math';
    }
    stats.wasmCalls++;stats.objects+=prepared.count;stats.lastFailure=null;
    start+=prepared.count;
    if(prepared.stopped){resume[3]=start;return fallback('EULER_UPDATE_GUARD');}
    if(start===prepared.total)return -1;
  }
}
export function eulerUpdateDiagnostics(group){
  return freeze({...lookup(statistics,group)??{wasmCalls:0,objects:0,fallbackCalls:0,lastFailure:null}});
}

/** Read live angles into caller scratch and return the source rotation order.
 * The caller owns a fresh class map for each callback-free admission pass. */
export function eulerUpdateNumericSnapshot(euler,classes,values){
  const proof=numeric(euler,lookup(numbers,euler),'Euler',null,false,classes,values);
  if(!proof||descriptor(euler,'order'))return null;
  if(!proof.orderChecked){
    if(!sameDescriptor(descriptor(proof.cls.proto,'order'),proof.cls.properties.order))return null;
    proof.orderChecked=true;
  }
  return data(euler,'_order');
}
export function eulerUpdatePlatformIntact(){return platform();}
