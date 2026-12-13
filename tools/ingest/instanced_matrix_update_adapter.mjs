/** Guarded whole-loop instance-matrix updates. Public storage and both scratch
 * Matrix4 objects keep identity; upload requests remain in the source program. */
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {matrixNumericElements} from './matrix_multiply_adapter.mjs';
import {eulerUpdateNumericSnapshot,eulerUpdatePlatformIntact} from './euler_update_adapter.mjs';
import {isNumericObject} from './numeric_objects.mjs';
const host=globalThis,apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf;
const hasOwn=Object.hasOwn,freeze=Object.freeze,create=Object.create,integer=Number.isSafeInteger,same=Object.is;
const get=WeakMap.prototype.get,set=WeakMap.prototype.set,has=WeakSet.prototype.has,add=WeakSet.prototype.add;
const F64=Float64Array,U8=Uint8Array,decode=host.atob,charCode=String.prototype.charCodeAt;
const typed=prototype(F64.prototype),tag=descriptor(typed,Symbol.toStringTag).get;
const length=descriptor(typed,'length').get,buffer=descriptor(typed,'buffer').get;
const byteLength=descriptor(ArrayBuffer.prototype,'byteLength').get,resizable=descriptor(ArrayBuffer.prototype,'resizable')?.get;
const immutable=descriptor(ArrayBuffer.prototype,'immutable')?.get;
const own=(object,key)=>{const d=descriptor(object,key);return d&&hasOwn(d,'value')?d:null;};
const data=(object,key)=>object&&own(object,key)?.value;
const math=data(host,'Math'),cos=data(math,'cos'),sin=data(math,'sin');
const records=new WeakMap(),owners=new WeakMap(),sourceClasses=new WeakMap(),arrays=new WeakSet(),statistics=new WeakMap();
const lookup=(map,key)=>apply(get,map,[key]);
const methods=['makeRotationFromEuler','multiply','premultiply','multiplyMatrices','fromArray','toArray','getMatrixAt','setMatrixAt'];

export function createInstancedMatrixKernel(base64,orders,maxMemoryPages,layout){
  const token=freeze({}),capacity=maxMemoryPages*65536/(layout.stride*8);
  apply(set,records,[token,{base64,orders,layout,maxRows:capacity-capacity%1,maxSharedRows:maxMemoryPages*512-1,
    classes:create(null),attempted:false,kernel:null,workspace:null}]);
  return token;
}
export function registerInstancedMatrixClass(token,name,Class){
  const record=lookup(records,token),proto=data(Class,'prototype'),values=create(null);
  for(let i=0;i<methods.length;i++)values[methods[i]]=data(proto,methods[i]);
  const entry={name,proto,parent:prototype(proto),methods:values};
  if(record)record.classes[name]=entry;else apply(set,sourceClasses,[Class,entry]);
}
export function bindInstancedMatrixClass(token,name,Class){
  const record=lookup(records,token),entry=lookup(sourceClasses,Class);
  if(record&&entry?.name===name)record.classes[name]=entry;
}
export function registerInstancedMatrixOwner(object,token){
  // InstancedMesh is derived. A changed superclass can return a Proxy; only
  // the existing non-derived EventDispatcher allocation proves ordinary this.
  if(isNumericObject(object))apply(set,owners,[object,lookup(records,token)]);
}
export function registerInstancedMatrixArray(array){apply(add,arrays,[array]);return array;}
function method(object,key,cls){
  if(!cls||prototype(object)!==cls.proto||prototype(cls.proto)!==cls.parent)return false;
  const value=descriptor(object,key)??descriptor(cls.proto,key);
  return !!value&&hasOwn(value,'value')&&typeof value.value==='function'&&value.value===cls.methods[key];
}
function input(record,mesh,operand,rotation,scratch,reverse,mode){
  const shared=mode!=='euler',count=mode==='shared'?operand:data(mesh,'count');
  if(!integer(count)||count<0||count>(shared?record.maxSharedRows:record.maxRows))return null;
  if(count===0)return {count}; // The source does not observe any body operands.
  if(!method(mesh,'getMatrixAt',record.classes.InstancedMesh)||!method(mesh,'setMatrixAt',record.classes.InstancedMesh)||
    (!shared&&(!apply(has,arrays,[operand])||data(operand,'length')<count))||rotation===scratch)return null;
  const matrix=record.classes.Matrix4;
  const rotate=matrixNumericElements(rotation,!shared),result=matrixNumericElements(scratch,true);
  if(!rotate||!result||rotate===result||(!shared&&!method(rotation,'makeRotationFromEuler',matrix))||
    !method(scratch,reverse?'premultiply':'multiply',matrix)||!method(scratch,'multiplyMatrices',matrix)||
    !method(scratch,'fromArray',matrix)||!method(scratch,'toArray',matrix))return null;
  const attribute=data(mesh,'instanceMatrix');
  if(!isNumericObject(attribute))return null;
  const storage=data(attribute,'array');
  try {
    const kind=apply(tag,storage,[]),backing=apply(buffer,storage,[]);
    if(!['Float32Array','Float64Array'].includes(kind)||apply(length,storage,[])<count*16||
      !apply(byteLength,backing,[])||(resizable&&apply(resizable,backing,[]))||
      (immutable&&apply(immutable,backing,[])))return null;
  }catch{return null;}
  // One private workspace per compiled kernel. It holds only numeric values,
  // so it can be reused even across meshes, with no scene objects kept alive.
  // Take it out of circulation until the entire transaction succeeds. A late
  // refusal, failed Wasm call or reentrant initializer cannot reuse dirty keys.
  const previous=record.workspace;
  record.workspace=null;
  if(shared){
    // The shared matrix is read-only. Never reuse Euler keys after this
    // layout overwrites coefficient storage, even for equal workspace sizes.
    const resident=record.kernel?.reserveF64(16+count*16),state=resident?.views[0];
    if(state){
      for(let j=0;j<16;j++)state[j]=rotate[j];
      for(let j=0;j<count*16;j++)state[16+j]=storage[j];
    }
    return {count,state,storage,result,resident,reusedRotations:0};
  }
  const stride=record.layout.stride;
  const resident=record.kernel?.reserveF64(count*stride);
  const reuse=resident && previous?.resident===resident;
  const workspace=resident && (reuse?previous:{resident,angles:new F64(count*4)});
  const state=resident?.views[0];
  let reusedRotations=0;
  for(let i=0;i<count;i++){
    const speed=data(operand,i),angle=eulerUpdateNumericSnapshot(speed);
    if(!angle)return null;
    let order=-1;
    for(let j=0;j<record.orders.length;j++)if(angle.order===record.orders[j]){order=j;break;}
    if(order<0)return null;
    // Cold admission checks every speed before initializing Wasm. The caller
    // repeats admission after initialization, then packs into the private rows.
    if(!resident)continue;
    const angles=workspace.angles;
    const offset=i*stride;
    for(let j=0;j<16;j++)state[offset+j]=storage[i*16+j];
    const key=i*4,x=angle.values[0],y=angle.values[1],z=angle.values[2];
    // Keep signed zeros distinct and recompute NaNs, whose payload bits can
    // differ even when Object.is reports equality. Always reread live angles,
    // their getters' identities, source instance storage and the rotation order.
    if(reuse && angles[key+3]===order && x===x && y===y && z===z &&
        same(angles[key],x) && same(angles[key+1],y) && same(angles[key+2],z)){
      state[offset+stride-1]=-1;
      reusedRotations++;
    }else{
      // On a miss, stage the six source trig results in coefficient cells.
      // The kernel loads all six into locals before writing the new rotation.
      for(let j=0;j<3;j++){state[offset+16+j*2]=cos(angle.values[j]);state[offset+17+j*2]=sin(angle.values[j]);}
      state[offset+stride-1]=order;
      angles[key]=x;angles[key+1]=y;angles[key+2]=z;angles[key+3]=order;
    }
  }
  return {count,state,storage,rotate,result,resident,workspace,reusedRotations};
}
function kernel(record){
  if(!record.attempted){
    record.attempted=true;
    try{
      const binary=apply(decode,host,[record.base64]),bytes=new U8(binary.length);
      for(let i=0;i<binary.length;i++)bytes[i]=apply(charCode,binary,[i]);
      record.kernel=instantiateNumericKernel(bytes,{residentF64:true});
    }catch{record.failure='INSTANCE_MATRIX_INITIALIZATION';}
    record.base64=null;
  }
  return record.kernel;
}
export function tryInstancedMatrixLoop(mesh,operand,rotation,scratch,reverse=false,mode='euler'){
  const record=lookup(owners,mesh);if(!record)return false;
  let stats=lookup(statistics,mesh);
  if(!stats){stats={wasmCalls:0,instances:0,reusedRotations:0,fallbackCalls:0,lastFailure:null};apply(set,statistics,[mesh,stats]);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  if(!eulerUpdatePlatformIntact()||data(host,'Math')!==math||data(math,'cos')!==cos||data(math,'sin')!==sin)
    return fallback('INSTANCE_MATRIX_PLATFORM');
  let prepared,runtime;
  try{
    prepared=input(record,mesh,operand,rotation,scratch,reverse,mode);if(!prepared)return fallback('INSTANCE_MATRIX_GUARD');
    if(prepared.count===0)return true;
    const initialized=record.attempted;
    runtime=kernel(record);if(!runtime)return fallback(record.failure);
    if(!eulerUpdatePlatformIntact())return fallback('INSTANCE_MATRIX_PLATFORM');
    if(!initialized&&!(prepared=input(record,mesh,operand,rotation,scratch,reverse,mode)))return fallback('INSTANCE_MATRIX_GUARD');
    prepared.resident.run(prepared.count,reverse?1:0,mode==='euler'?0:1);
  }catch{return fallback(runtime?.diagnostics.lastGuardFailure??'INSTANCE_MATRIX_EXECUTION');}
  // Every write target is native unshared storage or writable witnessed cells.
  // No callback or source observation occurs between these original iterations.
  // Float32 assignment rounds only the instance stores; scratch matrices retain
  // the full Number result of the last iteration, including projective terms.
  const {coefficients,constants}=record.layout;
  const stride=prepared.rotate?record.layout.stride:16,base=prepared.rotate?0:16;
  for(let i=0;i<prepared.count;i++)for(let j=0;j<16;j++)prepared.storage[i*16+j]=prepared.state[base+i*stride+j];
  const last=base+(prepared.count-1)*stride;
  for(let j=0;j<16;j++)prepared.result[j]=prepared.state[last+j];
  if(prepared.rotate){
    for(let j=0;j<coefficients.length;j++)prepared.rotate[coefficients[j]]=prepared.state[last+16+j];
    for(let j=0;j<constants.length;j++)prepared.rotate[constants[j][0]]=constants[j][1];
    record.workspace=prepared.workspace;
  }
  stats.wasmCalls++;stats.instances+=prepared.count;stats.reusedRotations+=prepared.reusedRotations;stats.lastFailure=null;return true;
}
export function instancedMatrixUpdateDiagnostics(mesh){
  return freeze({...lookup(statistics,mesh)??{wasmCalls:0,instances:0,reusedRotations:0,fallbackCalls:0,lastFailure:null}});
}
