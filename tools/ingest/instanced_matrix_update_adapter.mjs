/** Guarded whole-loop instance-matrix updates. Public storage and both scratch
 * Matrix4 objects keep identity; upload requests remain in the source program. */
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {matrixNumericElements} from './matrix_multiply_adapter.mjs';
import {eulerUpdateNumericSnapshot,eulerUpdatePlatformIntact,isEulerUpdateData,registerEulerUpdateData} from './euler_update_adapter.mjs';
export {registerEulerUpdateData as registerInstancedMatrixData};
import {isNumericObject} from './numeric_objects.mjs';
const host=globalThis,apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf;
const hasOwn=Object.hasOwn,freeze=Object.freeze,create=Object.create,integer=Number.isSafeInteger,same=Object.is;
const get=WeakMap.prototype.get,set=WeakMap.prototype.set,has=WeakSet.prototype.has,add=WeakSet.prototype.add;
const F32=Float32Array,F64=Float64Array,U8=Uint8Array,WeakMapType=WeakMap,decode=host.atob,charCode=String.prototype.charCodeAt;
const typed=prototype(F64.prototype),tag=descriptor(typed,Symbol.toStringTag).get;
const length=descriptor(typed,'length').get,buffer=descriptor(typed,'buffer').get;
const byteLength=descriptor(ArrayBuffer.prototype,'byteLength').get,resizable=descriptor(ArrayBuffer.prototype,'resizable')?.get;
const immutable=descriptor(ArrayBuffer.prototype,'immutable')?.get;
const own=(object,key)=>{const d=descriptor(object,key);return d&&hasOwn(d,'value')?d:null;};
const data=(object,key)=>object&&own(object,key)?.value;
const math=data(host,'Math'),cos=data(math,'cos'),sin=data(math,'sin');
const records=new WeakMap(),owners=new WeakMap(),sourceClasses=new WeakMap(),arrays=new WeakSet(),statistics=new WeakMap();
const lookup=(map,key)=>apply(get,map,[key]);
const methods=['makeRotationFromEuler','multiply','premultiply','multiplyMatrices','fromArray','toArray','getMatrixAt','setMatrixAt','validateInstanceId'];

export function createInstancedMatrixKernel(base64,orders,maxMemoryPages,layout){
  const token=freeze({}),capacity=maxMemoryPages*65536/(layout.stride*8);
  apply(set,records,[token,{base64,orders,layout,maxRows:capacity-capacity%1,maxSharedRows:maxMemoryPages*512-1,
    maxIndexedRows:maxMemoryPages*256,classes:create(null),attempted:false,kernel:null,workspace:null,staging:null}]);
  return token;
}
export function registerInstancedMatrixClass(token,name,Class){
  const record=lookup(records,token),proto=data(Class,'prototype'),values=create(null);
  for(let i=0;i<methods.length;i++)values[methods[i]]=data(proto,methods[i]);
  const entry={name,proto,parent:prototype(proto),methods:values};
  if(name==='Texture'||name==='TextureSource')entry.update=descriptor(proto,'needsUpdate').set;
  if(name==='Texture')entry.image=descriptor(proto,'image').get;
  if(record)record.classes[name]=entry;else apply(set,sourceClasses,[Class,entry]);
}
export function bindInstancedMatrixClass(token,name,Class){
  const record=lookup(records,token),entry=lookup(sourceClasses,Class);
  if(record&&entry?.name===name)record.classes[name]=entry;
}
export function registerInstancedMatrixOwner(object,token){
  // Both mesh classes are derived. A changed superclass can return a Proxy; only
  // the existing non-derived EventDispatcher allocation proves ordinary this.
  if(isNumericObject(object))apply(set,owners,[object,lookup(records,token)]);
}
export function registerInstancedMatrixArray(array){apply(add,arrays,[array]);return array;}
function method(object,key,cls){
  if(!cls||prototype(object)!==cls.proto||prototype(cls.proto)!==cls.parent)return false;
  const value=descriptor(object,key)??descriptor(cls.proto,key);
  return !!value&&hasOwn(value,'value')&&typeof value.value==='function'&&value.value===cls.methods[key];
}
// BatchedMesh.setMatrixAt validates the slot and marks both texture versions.
// Check the entire accessor path before allowing any reordered matrix reads.
function indexedInput(record,mesh,ids,field,count,result){
  const {BatchedMesh,DataTexture,Texture,TextureSource}=record.classes;
  const info=data(mesh,'_instanceInfo'),user=data(mesh,'userData'),texture=data(mesh,'_matricesTexture');
  if(!method(mesh,'validateInstanceId',BatchedMesh)||!isEulerUpdateData(info)||!Array.isArray(info)||
    !isEulerUpdateData(user)||!isNumericObject(texture)||prototype(texture)!==DataTexture.proto||
    prototype(DataTexture.proto)!==Texture.proto||descriptor(texture,'image')||descriptor(DataTexture.proto,'image')||
    descriptor(Texture.proto,'image')?.get!==Texture.image||descriptor(DataTexture.proto,'needsUpdate'))return null;
  const source=data(texture,'source');
  if(!isEulerUpdateData(source)||prototype(source)!==TextureSource.proto)return null;
  const versioned=(target,cls)=>{
    const version=own(target,'version');
    return version?.writable&&typeof version.value==='number'&&!descriptor(target,'needsUpdate')&&
      descriptor(cls.proto,'needsUpdate')?.set===cls.update;
  };
  if(!versioned(texture,Texture)||!versioned(source,TextureSource))return null;
  const image=data(source,'data'),factors=data(user,field);
  if(!isEulerUpdateData(image)||!apply(has,arrays,[ids])||!apply(has,arrays,[factors])||
    data(ids,'length')<count||data(factors,'length')<count||ids===result||factors===result)return null;
  return {ids,factors,info,storage:data(image,'data'),seen:create(null)};
}
function input(record,mesh,operand,rotation,scratch,reverse,mode,field){
  const indexed=mode==='indexed',euler=mode==='euler';
  const count=indexed||mode==='shared'?operand:data(mesh,'count');
  if(!integer(count)||count<0)return null;
  if(count===0)return {count}; // The source does not observe any body operands.
  const cls=indexed?record.classes.BatchedMesh:record.classes.InstancedMesh;
  if(!method(mesh,'getMatrixAt',cls)||!method(mesh,'setMatrixAt',cls)||
    (euler&&(!apply(has,arrays,[operand])||data(operand,'length')<count))||rotation===scratch)return null;
  const matrix=record.classes.Matrix4;
  const rotate=indexed?null:matrixNumericElements(rotation,euler),result=matrixNumericElements(scratch,true);
  if((!indexed&&!rotate)||!result||rotate===result||(euler&&!method(rotation,'makeRotationFromEuler',matrix))||
    !method(scratch,reverse?'premultiply':'multiply',matrix)||!method(scratch,'multiplyMatrices',matrix)||
    !method(scratch,'fromArray',matrix)||!method(scratch,'toArray',matrix))return null;
  const batch=indexed?indexedInput(record,mesh,rotation,field,count,result):null;
  const attribute=indexed?null:data(mesh,'instanceMatrix');
  if(indexed?!batch:!isNumericObject(attribute))return null;
  const storage=indexed?batch.storage:data(attribute,'array');
  let kind;
  try {
    kind=apply(tag,storage,[]);
    const backing=apply(buffer,storage,[]);
    if((kind!=='Float32Array'&&kind!=='Float64Array')||apply(length,storage,[])<count*16||
      !apply(byteLength,backing,[])||(resizable&&apply(resizable,backing,[]))||
      (immutable&&apply(immutable,backing,[])))return null;
  }catch{return null;}
  const capacity=indexed?record.maxIndexedRows:euler?record.maxRows:record.maxSharedRows;
  const rows=count>capacity?capacity:count;
  // One private workspace per compiled kernel. It holds only numeric values,
  // so it can be reused even across meshes, with no scene objects kept alive.
  // Take it out of circulation until the entire transaction succeeds. A late
  // refusal, failed Wasm call or reentrant initializer cannot reuse dirty keys.
  const previous=record.workspace;
  record.workspace=null;
  if(indexed){
    const resident=record.kernel?.reserveF64(rows*32);
    return {__proto__:null,count,rows,kind,batch,storage,result,resident,state:resident?.views[0],reusedRotations:0};
  }
  if(!euler){
    // The shared matrix is read-only. Never reuse Euler keys after this
    // layout overwrites coefficient storage, even for equal workspace sizes.
    const resident=record.kernel?.reserveF64(16+rows*16),state=resident?.views[0];
    if(state)for(let j=0;j<16;j++)state[j]=rotate[j];
    return {__proto__:null,count,rows,kind,state,storage,result,resident,reusedRotations:0};
  }
  const stride=record.layout.stride;
  const resident=record.kernel?.reserveF64(rows*stride);
  // A split batch overwrites each coefficient slot several times. Only cache
  // angles when the whole loop has a stable one-to-one resident row mapping.
  const reuse=count===rows && resident && previous?.resident===resident;
  const workspace=count===rows && resident && (reuse?previous:{resident,angles:new F64(count*4)});
  const state=resident?.views[0];
  return {__proto__:null,count,rows,kind,state,storage,rotate,result,resident,workspace,reuse,reusedRotations:0,
    classes:new WeakMapType(),velocity:[0,0,0]};
}
function pack(record,prepared,operand,start,count){
  const {state,storage,rotate,resident,workspace,reuse}=prepared;
  if(prepared.batch){
    const {ids,factors,info,seen}=prepared.batch,extent=apply(length,storage,[]);
    for(let i=0;i<count;i++){
      const id=data(ids,start+i);
      if(!integer(id)||id<0||id>=info.length||id*16+16>extent||seen[id])return false;
      const slot=data(info,id),factor=matrixNumericElements(data(factors,start+i));
      if(!isEulerUpdateData(slot)||data(slot,'active')!==true||!factor||factor===prepared.result)return false;
      seen[id]=true;
      if(state)for(let j=0;j<16;j++){
        state[i*32+j]=storage[id*16+j];
        state[i*32+16+j]=factor[j];
      }
    }
    return true;
  }
  if(!rotate){
    if(state)for(let j=0;j<count*16;j++)state[16+j]=storage[start*16+j];
    return true;
  }
  const stride=record.layout.stride,angles=workspace?.angles,{classes,velocity}=prepared;
  for(let i=0;i<count;i++){
    const sourceOrder=eulerUpdateNumericSnapshot(data(operand,start+i),classes,velocity);
    let order=-1;
    for(let j=0;j<record.orders.length;j++)if(sourceOrder===record.orders[j]){order=j;break;}
    if(order<0)return null;
    // Cold admission checks every speed before initializing Wasm. The caller
    // repeats admission after initialization, then packs into the private rows.
    if(!resident)continue;
    const offset=i*stride;
    for(let j=0;j<16;j++)state[offset+j]=storage[(start+i)*16+j];
    const key=i*4,x=velocity[0],y=velocity[1],z=velocity[2];
    // Keep signed zeros distinct and recompute NaNs, whose payload bits can
    // differ even when Object.is reports equality. Always reread live angles,
    // their getters' identities, source instance storage and the rotation order.
    if(reuse && angles[key+3]===order && x===x && y===y && z===z &&
        same(angles[key],x) && same(angles[key+1],y) && same(angles[key+2],z)){
      state[offset+stride-1]=-1;
      prepared.reusedRotations++;
    }else{
      // On a miss, stage the six source trig results in coefficient cells.
      // The kernel loads all six into locals before writing the new rotation.
      for(let j=0;j<3;j++){state[offset+16+j*2]=cos(velocity[j]);state[offset+17+j*2]=sin(velocity[j]);}
      state[offset+stride-1]=order;
      if(angles){angles[key]=x;angles[key+1]=y;angles[key+2]=z;angles[key+3]=order;}
    }
  }
  return true;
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
export function tryInstancedMatrixLoop(mesh,operand,rotation,scratch,reverse=false,mode='euler',field=null){
  const record=lookup(owners,mesh);if(!record)return false;
  let stats=lookup(statistics,mesh);
  if(!stats){stats={wasmCalls:0,instances:0,reusedRotations:0,fallbackCalls:0,lastFailure:null};apply(set,statistics,[mesh,stats]);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  if(!eulerUpdatePlatformIntact()||data(host,'Math')!==math||data(math,'cos')!==cos||data(math,'sin')!==sin)
    return fallback('INSTANCE_MATRIX_PLATFORM');
  let prepared,runtime,staged,staging,last;
  const indexed=mode==='indexed',stride=indexed?32:mode==='euler'?record.layout.stride:16,base=stride===16?16:0;
  try{
    prepared=input(record,mesh,operand,rotation,scratch,reverse,mode,field);if(!prepared)return fallback('INSTANCE_MATRIX_GUARD');
    if(prepared.count===0)return true;
    const initialized=record.attempted;
    if(!initialized&&!pack(record,prepared,operand,0,prepared.count))return fallback('INSTANCE_MATRIX_GUARD');
    runtime=kernel(record);if(!runtime)return fallback(record.failure);
    if(!eulerUpdatePlatformIntact())return fallback('INSTANCE_MATRIX_PLATFORM');
    if(!initialized&&!(prepared=input(record,mesh,operand,rotation,scratch,reverse,mode,field)))return fallback('INSTANCE_MATRIX_GUARD');
    if(prepared.count===0)return true;
    const {count,rows,state,resident}=prepared;
    // Keep at most one split result, weakly keyed by its live destination.
    // Take it out of circulation until every row has been overwritten and
    // published. A late refusal drops the partial result before source reentry.
    staging=record.staging;
    record.staging=null;
    if(count>rows){
      // The generated loop spends one iteration per instance. Windowing must
      // not reset that budget or expose earlier writes on a late refusal.
      if(count>runtime.manifest.maxIterations)return fallback('INSTANCE_MATRIX_ITERATION_LIMIT');
      const kind=indexed?'Float64Array':prepared.kind;
      staged=staging&&lookup(staging,prepared.storage);
      if(!staged||apply(length,staged,[])!==count*16||apply(tag,staged,[])!==kind){
        staged=kind==='Float32Array'?new F32(count*16):new F64(count*16);
        staging=new WeakMapType();
        apply(set,staging,[prepared.storage,staged]);
      }
    }
    for(let start=0;start<count;start+=rows){
      const size=count-start<rows?count-start:rows;
      if(!pack(record,prepared,operand,start,size))return fallback('INSTANCE_MATRIX_GUARD');
      resident.run(size,reverse?1:0,indexed?2:mode==='euler'?0:1);
      stats.wasmCalls++;
      if(staged)for(let i=0;i<size;i++)for(let j=0;j<16;j++)staged[(start+i)*16+j]=state[base+i*stride+j];
      last=base+(size-1)*stride;
    }
  }catch{return fallback(runtime?.diagnostics.lastGuardFailure??'INSTANCE_MATRIX_EXECUTION');}
  // Every write target is native unshared storage or writable witnessed cells.
  // No callback or source observation occurs between these original iterations.
  // Float32 assignment rounds only the instance stores; scratch matrices retain
  // the full Number result of the last iteration, including projective terms.
  const {coefficients,constants}=record.layout;
  if(indexed){
    // Keep the pinned setter's validation, conversion and per-write upload
    // semantics. No fallback is possible after entering this loop.
    const output=staged??prepared.state,step=staged?16:stride;
    for(let i=0;i<prepared.count;i++){
      for(let j=0;j<16;j++)prepared.result[j]=output[i*step+j];
      mesh.setMatrixAt(prepared.batch.ids[i],scratch);
    }
  }else{
    if(staged)for(let j=0;j<prepared.count*16;j++)prepared.storage[j]=staged[j];
    else for(let i=0;i<prepared.count;i++)for(let j=0;j<16;j++)prepared.storage[i*16+j]=prepared.state[base+i*stride+j];
    for(let j=0;j<16;j++)prepared.result[j]=prepared.state[last+j];
  }
  if(prepared.rotate){
    for(let j=0;j<coefficients.length;j++)prepared.rotate[coefficients[j]]=prepared.state[last+16+j];
    for(let j=0;j<constants.length;j++)prepared.rotate[constants[j][0]]=constants[j][1];
    record.workspace=prepared.workspace;
  }
  if(staged)record.staging=staging;
  stats.instances+=prepared.count;stats.reusedRotations+=prepared.reusedRotations;stats.lastFailure=null;return true;
}
export function instancedMatrixUpdateDiagnostics(mesh){
  return freeze({...lookup(statistics,mesh)??{wasmCalls:0,instances:0,reusedRotations:0,fallbackCalls:0,lastFailure:null}});
}
