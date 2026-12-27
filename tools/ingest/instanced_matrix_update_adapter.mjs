/** Guarded instance-matrix updates. Public storage and scratch matrices
 * keep their identities. The source program issues the upload requests. */
import {instantiateNumericKernel,isNumericIntrinsic} from './numeric_kernel_runtime.mjs';
import {matrixNumericElements} from './matrix_multiply_adapter.mjs';
import {isTransformNumeric} from './transform_batch_adapter.mjs';
import {eulerUpdateNumericSnapshot,eulerUpdatePlatformIntact,hasSourceQuaternionChange,isEulerUpdateData,registerEulerUpdateData} from './euler_update_adapter.mjs';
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
const methods=['makeRotationFromEuler','multiply','premultiply','multiplyMatrices','fromArray','toArray','getMatrixAt','setMatrixAt','validateInstanceId',
  'decompose','determinantAffine','copy','compose','makeRotationFromQuaternion','updateMatrix','setFromRotationMatrix','setFromQuaternion','set','length',
  'setColorAt','setHex'];

export function createInstancedMatrixKernel(base64,orders,maxMemoryPages,layout){
  const token=freeze({});
  // A translation-only build owns the Wasm at the loop site.
  if(base64===undefined){apply(set,records,[token,{classes:create(null)}]);return token;}
  const capacity=maxMemoryPages*65536/(layout.stride*8);
  apply(set,records,[token,{base64,orders,layout,maxRows:capacity-capacity%1,maxSharedRows:maxMemoryPages*512-1,
    maxIndexedRows:maxMemoryPages*256,classes:create(null),attempted:false,kernel:null,workspace:null,staging:null}]);
  return token;
}
export function registerInstancedMatrixClass(token,name,Class,scratch){
  const record=lookup(records,token),proto=data(Class,'prototype'),values=create(null);
  for(let i=0;i<methods.length;i++)values[methods[i]]=data(proto,methods[i]);
  const entry={name,proto,parent:prototype(proto),methods:values,scratch};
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
function storageKind(storage,count,stride=16){
  try {
    const kind=apply(tag,storage,[]),backing=apply(buffer,storage,[]);
    if((kind!=='Float32Array'&&kind!=='Float64Array')||apply(length,storage,[])<count*stride||
      !apply(byteLength,backing,[])||(resizable&&apply(resizable,backing,[]))||
      (immutable&&apply(immutable,backing,[])))return null;
    return kind;
  }catch{return null;}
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
  const kind=storageKind(storage,count);
  if(!kind)return null;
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
      record.kernel=instantiateNumericKernel(bytes,{residentF64:true,resolveMath:record.resolveMath??null});
    }catch{record.failure='INSTANCE_MATRIX_INITIALIZATION';}
    record.base64=null;
  }
  return record.kernel;
}
function counters(mesh){
  let stats=lookup(statistics,mesh);
  if(!stats){stats={wasmCalls:0,instances:0,reusedRotations:0,fallbackCalls:0,lastFailure:null};apply(set,statistics,[mesh,stats]);}
  return stats;
}
export function tryInstancedMatrixLoop(mesh,operand,rotation,scratch,reverse=false,mode='euler',field=null){
  const record=lookup(owners,mesh);if(!record?.layout)return false;
  const stats=counters(mesh);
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
const finite=Number.isFinite;
const decompositionMath=['abs','asin','atan2','min','max','sqrt'].map(key=>[key,data(math,key)]);
function translationScratch({Object3D,Matrix4,Quaternion,Euler,Vector3},object,values){
  // The original onQuaternionChange closes over this exact Euler. A replaced
  // callback (including a wrapper around the original) must see every row.
  if(!Object3D||!hasSourceQuaternionChange(object)||!method(object,'updateMatrix',Object3D)||
    data(object,'pivot')!==null||!own(object,'matrixWorldNeedsUpdate')?.writable)return false;
  const [v,m,r,zero,one]=Object3D.scratch;
  const position=data(object,'position'),scale=data(object,'scale'),matrix=data(object,'matrix');
  const euler=data(object,'rotation'),q=data(object,'quaternion');
  const writable=(target,keys)=>keys.every(key=>own(target,key)?.writable);
  const vectors=[position,scale,v,zero,one];
  if(!vectors.every((vector,i)=>isTransformNumeric(vector)&&vectors.every((other,j)=>i===j||other!==vector)&&
    ['x','y','z'].every(key=>i<3?own(vector,key)?.writable:typeof data(vector,key)==='number'))||
    !method(v,'set',Vector3)||!method(v,'length',Vector3)||
    !writable(q,['_x','_y','_z','_w'])||!method(q,'setFromRotationMatrix',Quaternion)||
    !writable(euler,['_x','_y','_z','_order'])||!['XYZ','YXZ','ZXY','ZYX','YZX','XZY'].includes(data(euler,'_order'))||
    !method(euler,'setFromQuaternion',Euler)||!method(euler,'setFromRotationMatrix',Euler))return false;
  const a=matrixNumericElements(matrix,true),b=matrixNumericElements(m,true),c=matrixNumericElements(r,true);
  return a&&b&&c&&a!==b&&a!==c&&b!==c&&a!==values&&b!==values&&c!==values&&
    ['fromArray','toArray','decompose','determinantAffine','compose'].every(key=>method(matrix,key,Matrix4))&&
    method(m,'copy',Matrix4)&&method(r,'makeRotationFromQuaternion',Matrix4)&&method(r,'compose',Matrix4);
}

// Positive binary32 lengths square exactly in binary64. Even the smallest
// possible product of three such scales is positive in binary64. The three
// off-diagonal quaternion differences are +0, so compose restores the basis
// exactly. Require positive zero throughout, including the homogeneous row.
function diagonal(a,p){
  return a[p]>0&&finite(a[p])&&a[p+5]>0&&finite(a[p+5])&&a[p+10]>0&&finite(a[p+10])&&a[p+15]===1&&
    same(a[p+1],0)&&same(a[p+2],0)&&same(a[p+3],0)&&same(a[p+4],0)&&same(a[p+6],0)&&same(a[p+7],0)&&
    same(a[p+8],0)&&same(a[p+9],0)&&same(a[p+11],0)&&finite(a[p+12])&&finite(a[p+13])&&finite(a[p+14]);
}

export function registerInstanceTint(token,management,spaces){
  lookup(records,token).tint={management,spaces:management.spaces,srgb:spaces.srgb,linear:spaces['srgb-linear'],
    convert:management.convert,toWorking:management.colorSpaceToWorking};
  return spaces;
}
function tintInput(record,mesh,object,args,storage,count,t){
  const {InstancedMesh,Vector3,Color}=record.classes;
  const bases=args[5],palette=args[6],distance=args[9],color=args[10];
  if(!record.tint||!Color||color===args[4]||!apply(has,arrays,[bases])||!apply(has,arrays,[palette])||data(bases,'length')<count||
    !integer(args[7])||!integer(args[8])||typeof distance!=='number'||!isEulerUpdateData(color)||
    !method(mesh,'setColorAt',InstancedMesh)||!method(data(object,'position'),'length',Vector3)||
    !['set','setHex','multiply','toArray'].every(key=>method(color,key,Color)))return null;
  const current=data(palette,args[7]),next=data(palette,args[8]),attribute=data(mesh,'instanceColor');
  if(!isEulerUpdateData(current)||!isEulerUpdateData(next)||current===color||next===color||
    !['r','g','b'].every(k=>own(color,k)?.writable&&typeof data(current,k)==='number'&&typeof data(next,k)==='number')||
    !isNumericObject(attribute))return null;
  const output=data(attribute,'array');
  if(storageKind(output,count,3)!=='Float32Array'||apply(buffer,output,[])===apply(buffer,storage,[]))return null;
  // Color.set reads value.isColor even on a hex number. ColorManagement
  // can also be reconfigured at runtime, including after a successful frame.
  const numbers=prototype(0),{management,spaces,srgb,linear,convert,toWorking}=record.tint;
  if(prototype(numbers)!==Object.prototype||descriptor(numbers,'isColor')||descriptor(Object.prototype,'isColor')||
    !['floor','pow'].every(k=>isNumericIntrinsic(data(math,k),k))||
    data(management,'colorSpaceToWorking')!==toWorking||data(management,'convert')!==convert||
    !own(management,'enabled')||data(management,'workingColorSpace')!=='srgb-linear'||data(management,'spaces')!==spaces||
    data(spaces,'srgb')!==srgb||data(spaces,'srgb-linear')!==linear||!own(srgb,'transfer')||!own(linear,'transfer')||
    !own(srgb,'primaries')||!own(linear,'primaries')||srgb.primaries!==linear.primaries)return null;
  return {bases,current,next,distance,color,t,position:data(object,'position')};
}

export function tryInstancedTranslation(plan,args,start){
  const mesh=args[0],record=lookup(owners,mesh);
  if(!record||!plan)return 0;
  const stats=counters(mesh);
  const fallback=(reason='INSTANCE_TRANSLATION_GUARD')=>{stats.fallbackCalls++;stats.lastFailure=reason;return 0;};
  if(!eulerUpdatePlatformIntact()||!decompositionMath.every(([key,fn])=>data(math,key)===fn&&isNumericIntrinsic(fn,key)))
    return fallback('INSTANCE_TRANSLATION_PLATFORM');
  let storage,rows,n,tint;
  try{
    const [,object,values,factor,control]=args;
    const count=data(mesh,'count');
    if(!integer(count)||count-start<2||!apply(has,arrays,[values])||data(values,'length')<count||
      typeof factor!=='number')return fallback();
    const flag=plan.gate===null?0:isEulerUpdateData(control)&&data(control,plan.gate);
    if(typeof flag!=='number'||(flag>0&&args.length!==11))return fallback();
    const runtime=kernel(plan);
    if(!runtime||!eulerUpdatePlatformIntact())return fallback('INSTANCE_TRANSLATION_INITIALIZATION');
    if(count>runtime.manifest.maxIterations)return fallback('INSTANCE_MATRIX_ITERATION_LIMIT');
    const attribute=data(mesh,'instanceMatrix'),cls=record.classes.InstancedMesh;
    if(!isNumericObject(attribute)||!method(mesh,'getMatrixAt',cls)||!method(mesh,'setMatrixAt',cls)||
      !translationScratch(record.classes,object,values))return fallback();
    storage=data(attribute,'array');
    if(storageKind(storage,count)!=='Float32Array')return fallback();
    if(flag>0){
      tint=tintInput(record,mesh,object,args,storage,count,flag);
      if(!tint)return fallback('INSTANCE_TINT_GUARD');
    }
    // Reuse one workspace for every run of the same loop extent. The
    // kernel reads only the admitted prefix, packed from row zero.
    n=count-start-1;
    const resident=runtime.reserveF64(count-1);
    rows=resident.views[0];
    for(let i=start;i<count;i++){
      const value=data(values,i);
      if(typeof value!=='number'||!diagonal(storage,i*16)||(tint&&typeof data(tint.bases,i)!=='number')){
        // Materialize the last ordinary row before any getter, singular
        // matrix callback or throw can observe shared scratch. As in the
        // Euler loop, bound retries on densely irregular data.
        if(count-start<128)return fallback();
        fallback();
        if(i-start<=32)return {resume:start,next:start+32};
        n=i-start-1;
        break;
      }
      if(i-start<n)rows[i-start]=value;
    }
    resident.run(n,factor);
    for(let i=0;i<n;i++)if(!finite(rows[i]))return fallback();
  }catch{return fallback('INSTANCE_TRANSLATION_EXECUTION');}
  // No fallible operations or application calls after the first store.
  if(tint){
    // The distance sees the original Number, not the rounded Float32 store.
    // Retain r186's length, color conversion, multiplication and color write.
    const {bases,current,next,distance,color,t,position}=tint,axis=plan.axis;
    for(let j=0;j<n;j++){
      const i=start+j,p=i*16+12,value=rows[j];
      position.x=axis===0?value:storage[p];
      position.y=axis===1?value:storage[p+1];
      position.z=axis===2?value:storage[p+2];
      storage[p+axis]=value;
      const selected=position.length()/distance<=t?next:current;
      color.set(bases[i]).multiply(selected);
      mesh.setColorAt(i,color);
    }
  }else for(let i=0;i<n;i++)storage[(start+i)*16+12+plan.axis]=rows[i];
  stats.wasmCalls++;stats.instances+=n;stats.lastFailure=null;
  return {resume:start+n,next:start+n+2};
}
export function instancedMatrixUpdateDiagnostics(mesh){
  return freeze({...lookup(statistics,mesh)??{wasmCalls:0,instances:0,reusedRotations:0,fallbackCalls:0,lastFailure:null}});
}
