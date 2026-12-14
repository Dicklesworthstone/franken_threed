/** One synchronous CPU skinning/bounds transaction; source objects keep identity.
 * Allocation witnesses authorize descriptor inspection without proxy traps. */
import {instantiateNumericKernel,isNumericIntrinsic} from './numeric_kernel_runtime.mjs';
import {registerNumericObject,isNumericObject} from './numeric_objects.mjs';
import {matrixNumericElements,matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
import {isSkeletonNumericObject,isSkeletonNumericOwner,isSkeletonNumericArray,registerSkeletonArray,trySkeletonBoneSlice} from './skeleton_update_adapter.mjs';
const apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf,hasOwn=Object.hasOwn,ownKeys=Reflect.ownKeys;
const integer=Number.isSafeInteger,F64=Float64Array,U8=Uint8Array,objectPrototype=Object.prototype,arrayPrototype=Array.prototype;
const getMap=WeakMap.prototype.get,setMap=WeakMap.prototype.set,freeze=Object.freeze;
const get=(map,key)=>apply(getMap,map,[key]),set=(map,key,value)=>apply(setMap,map,[key,value]);
const own=(object,key)=>{const value=descriptor(object,key);return value&&hasOwn(value,'value')?value:null;};
const data=(object,key)=>object&&own(object,key)?.value;
const typed=prototype(F64.prototype),tag=descriptor(typed,Symbol.toStringTag).get,length=descriptor(typed,'length').get;
const buffer=descriptor(typed,'buffer').get,byteLength=descriptor(ArrayBuffer.prototype,'byteLength').get;
const resizable=descriptor(ArrayBuffer.prototype,'resizable')?.get;
const layouts=new Map([Float32Array,F64,Int8Array,U8,Uint8ClampedArray,Int16Array,Uint16Array,Int32Array,Uint32Array]
  .map(Type=>[Type.name,Type.prototype]));
const decode=globalThis.atob,charCode=String.prototype.charCodeAt,nativeMath=data(globalThis,'Math');
const promiseThen=data(Promise.prototype,'then');
const classes=new WeakMap(),dispatches=new WeakMap(),statistics=new WeakMap();
const names={vector:['set','copy','add','sub','fromBufferAttribute','applyMatrix4','addScaledVector','min','max','subVectors','lengthSq',Symbol.iterator],
  vector4:['set','copy','fromBufferAttribute','applyMatrix4','getComponent'],box:['expandByPoint'],
  sphere:['expandByPoint','isEmpty'],attribute:['getX','getY','getZ','getW'],geometry:['getAttribute'],mesh:['getVertexPosition']};
const emptyMorphs=new F64(0);
const emptyStats=()=>({wasmCalls:0,vertices:0,fallbackCalls:0,lastFailure:null});
function nativeGeneratorNext(next) {
  if(!isNumericIntrinsic(next,'next')||!isNumericIntrinsic(promiseThen,'then'))return false;
  try {
    // Iterator families share the spelling "next". Only advance an adapter-
    // owned generator with no application reads, after excluding user code.
    const result=apply(next,(function*(){yield 0;})(),[]);
    if(own(result,'value')?.value===0&&own(result,'done')?.value===false)return true;
    // An async-generator intrinsic can return a rejected Promise for this
    // receiver. Consume that rejection without consulting a public .then.
    try{apply(promiseThen,result,[undefined,()=>{}]);}catch{/* Not a Promise. */}
  }catch{/* Another iterator family's native next rejects this receiver. */}
  return false;
}
export function registerSkinnedBoundsAllocation(object){registerNumericObject(object);return object;}
export const registerSkinnedBoundsArray=registerSkeletonArray;
// The source receiver is evaluated once before this helper. A failed witness
// proof invokes its original slice once, with the original receiver and effects.
export function copySkinnedBoundsArray(array){return trySkeletonBoneSlice(array)??array.slice();}
export function registerSkinnedBoundsClass(kind,Class,scratch=null,children=[]) {
  const proto=data(Class,'prototype'),record={kind,proto,parent:prototype(proto),scratch,
    methods:names[kind].map(key=>[key,data(proto,key)])};
  if(kind==='vector') {
    const iterator=data(proto,Symbol.iterator);record.iterator=iterator;
    record.iteratorPrototype=descriptor(iterator,'prototype');record.protocol=[];
    // Creating the pinned generator does not run its body or read vector cells.
    for(let current=prototype(apply(iterator,null,[]));current&&current!==objectPrototype;current=prototype(current))
      record.protocol.push([current,prototype(current),ownKeys(current).map(key=>[key,descriptor(current,key)])]);
    const next=record.protocol.flatMap(([, ,properties])=>properties).find(([key])=>key==='next')?.[1];
    record.nativeNext=nativeGeneratorNext(next?.value);
  }
  set(classes,proto,record);
  for(const Child of children){const child=data(Child,'prototype');if(prototype(child)===proto)set(classes,child,{...record,proto:child,parent:proto});}
}
export function createSkinnedBoundsDispatch(Class,Mesh,Matrix,Vector,Vector4,Box,Sphere,variants,maxMemoryBytes,resolveMath) {
  const proto=data(Class,'prototype'),mesh=data(Mesh,'prototype'),matrix=data(Matrix,'prototype');
  const chain=[];for(let item=proto;item&&item!==objectPrototype;item=prototype(item))chain.push(item);
  const kernels={box:null,sphere:null};
  for(const variant of variants)kernels[variant.kind]=variant;
  const token=freeze({});set(dispatches,token,{proto,mesh,matrix,chain,maxMemoryBytes,resolveMath,kernels,
    methods:['getVertexPosition','applyBoneTransform'].map(key=>[key,data(proto,key)]),
    baseVertex:data(mesh,'getVertexPosition'),multiply:data(matrix,'multiplyMatrices'),
    vector:data(Vector,'prototype'),vector4:data(Vector4,'prototype'),box:data(Box,'prototype'),sphere:data(Sphere,'prototype')});
  return token;
}
function methods(object,record) {
  if(prototype(object)!==record.proto||prototype(record.proto)!==record.parent)return false;
  for(const [key,expected]of record.methods) {
    if(typeof expected!=='function')return false;
    let current=object;
    while(current) {
      const value=descriptor(current,key);
      if(value){if(!hasOwn(value,'value')||value.value!==expected)return false;break;}
      current=prototype(current);
      const known=get(classes,current);
      if(!known||known.kind!==record.kind||prototype(current)!==known.parent)return false;
    }
  }
  return true;
}
function sameDescriptor(left,right) {
  return !!left&&!!right&&['value','get','set','writable','enumerable','configurable'].every(key=>left[key]===right[key]);
}
function iteratorIntact(record) {
  if(!record.nativeNext||!sameDescriptor(descriptor(record.iterator,'prototype'),record.iteratorPrototype))return false;
  for(const [proto,parent,properties]of record.protocol) {
    if(prototype(proto)!==parent||ownKeys(proto).length!==properties.length)return false;
    for(const [key,value]of properties)if(!sameDescriptor(descriptor(proto,key),value))return false;
  }
  return true;
}
function shape(object,kind,expected=null) {
  if(!isNumericObject(object))return null;
  const proto=prototype(object),record=get(classes,proto);
  return record?.kind===kind&&(!expected||proto===expected)&&methods(object,record)?record:null;
}
function vector(object,expected,state,offset,width=3) {
  const record=shape(object,width===3?'vector':'vector4',expected);
  if(!record||width===3&&!iteratorIntact(record))return false;
  for(let i=0;i<width;i++) {
    const d=own(object,['x','y','z','w'][i]);
    if(!d||!d.writable||typeof d.value!=='number')return false;
    state[offset+i]=d.value;
  }
  if(width===3) {
    // applyBoneTransform's Vector3 branch spreads this exact source iterator.
    if(descriptor(object,'isVector4')||descriptor(expected,'isVector4')||descriptor(objectPrototype,'isVector4'))return false;
  }
  return true;
}
function attribute(object,width,count=null) {
  if(!shape(object,'attribute')||data(object,'normalized')!==false||data(object,'itemSize')!==width)return null;
  const size=data(object,'count'),array=data(object,'array');
  if(!integer(size)||size<0||count!==null&&size<count)return null;
  try {
    const kind=apply(tag,array,[]),backing=apply(buffer,array,[]);
    if(prototype(array)!==layouts.get(kind)||apply(length,array,[])!==size*width)return null;
    apply(byteLength,backing,[]);if(resizable&&apply(resizable,backing,[]))return null;
    new U8(backing,0,0);return {array,count:size};
  }catch{return null;}
}
function ownerIntact(owner,record) {
  if(!isSkeletonNumericObject(owner)||prototype(owner)!==record.proto)return false;
  for(let i=0;i<record.chain.length;i++)if(prototype(record.chain[i])!==(record.chain[i+1]??objectPrototype))return false;
  for(const [key,value]of record.methods){const d=descriptor(owner,key)??descriptor(record.proto,key);if(!d||!hasOwn(d,'value')||d.value!==value)return false;}
  if(data(record.mesh,'getVertexPosition')!==record.baseVertex)return false;
  // The base Mesh method reads this even when no morph position is present.
  const ownInfluences=descriptor(owner,'morphTargetInfluences');
  if(ownInfluences&&!hasOwn(ownInfluences,'value'))return false;
  if(!ownInfluences)for(const proto of record.chain)if(descriptor(proto,'morphTargetInfluences'))return false;
  if(!ownInfluences&&descriptor(objectPrototype,'morphTargetInfluences'))return false;
  return true;
}
function morphInputs(owner,record,geometry,targets,vertexCount,usedBytes) {
  const influences=data(owner,'morphTargetInfluences');
  if(!targets||!influences)return {enabled:0,count:0,relative:0,active:[],influences:emptyMorphs};
  if(!isSkeletonNumericArray(targets)||!isSkeletonNumericArray(influences)||
    prototype(targets)!==arrayPrototype||prototype(influences)!==arrayPrototype)return null;
  const count=data(targets,'length'),relative=data(geometry,'morphTargetsRelative');
  if(!integer(count)||count<0||data(influences,'length')<count||typeof relative!=='boolean'||
    usedBytes+count*(24+8)>record.maxMemoryBytes)return null;
  const definition=get(classes,record.mesh);
  if(definition?.kind!=='mesh'||definition.methods[0][1]!==record.baseVertex)return null;
  const active=[],packedInfluences=new F64(count);
  for(let i=0;i<count;i++) {
    const influence=own(influences,i),target=own(targets,i);
    if(!influence||typeof influence.value!=='number'||!target)return null;
    packedInfluences[i]=influence.value;
    // Source reads the array entry even when zero skips its attribute methods.
    // Keep _tempA unchanged for both +0 and -0, including invalid skipped data.
    if(influence.value===0)continue;
    const input=attribute(target.value,3,vertexCount);if(!input)return null;
    active.push({index:i,array:input.array});
  }
  return {enabled:1,count,relative:relative?1:0,active,influences:packedInfluences,scratch:definition.scratch};
}
function inputs(owner,record,kind,position,scratch) {
  if(!ownerIntact(owner,record))return null;
  const pos=attribute(position,3);if(!pos)return null;
  // A source zero-trip scan never touches skin attributes, bones or morphs.
  if(pos.count===0)return {count:0};
  const geometry=data(owner,'geometry');if(!shape(geometry,'geometry'))return null;
  const attributes=data(geometry,'attributes'),morph=data(geometry,'morphAttributes');
  if(!isNumericObject(attributes)||!isNumericObject(morph)||prototype(attributes)!==objectPrototype||prototype(morph)!==objectPrototype||
    data(attributes,'position')!==position||!own(geometry,'morphTargetsRelative'))return null;
  const morphPosition=descriptor(morph,'position');
  if(morphPosition?!hasOwn(morphPosition,'value'):descriptor(objectPrototype,'position'))return null;
  const indices=attribute(data(attributes,'skinIndex'),4,pos.count),weights=attribute(data(attributes,'skinWeight'),4,pos.count);
  const skeleton=data(owner,'skeleton');if(!indices||!weights||!isSkeletonNumericOwner(skeleton))return null;
  const bones=data(skeleton,'bones'),inverses=data(skeleton,'boneInverses');
  if(!isSkeletonNumericArray(bones)||!isSkeletonNumericArray(inverses)||prototype(bones)!==arrayPrototype||prototype(inverses)!==arrayPrototype)return null;
  const boneCount=data(bones,'length');
  if(!integer(boneCount)||boneCount<0||data(inverses,'length')<boneCount)return null;
  // All seven array parameters are f64. Reserve the 50 scratch cells, two
  // bind matrices, both matrices per joint and at least one complete vertex.
  const fixed=(50+32+boneCount*32)*8,vertexBytes=(3+4+4)*8;
  if(fixed+vertexBytes>record.maxMemoryBytes)return null;
  const morphInput=morphInputs(owner,record,geometry,morphPosition?.value,pos.count,fixed+vertexBytes);
  if(!morphInput)return null;
  const capacity=(record.maxMemoryBytes-fixed-morphInput.count*8)/(vertexBytes+morphInput.count*24);
  const target=data(owner,kind==='box'?'boundingBox':'boundingSphere');
  const targetClass=shape(target,kind,record[kind]);if(!targetClass)return null;
  const state=new F64(50),vectors=kind==='box'?[data(target,'min'),data(target,'max')]:[data(target,'center')];
  const entries=vectors.map((value,index)=>({value,offset:index*3,width:3}));
  entries.push({value:scratch[0],offset:6,width:3},...scratch.slice(1,5).map((value,index)=>({value,offset:9+index*4,width:4})));
  if(morphInput.enabled)entries.push(...morphInput.scratch.map((value,index)=>({value,offset:44+index*3,width:3})));
  const sphereClass=get(classes,record.sphere);
  if(kind==='sphere') {
    const radius=own(target,'radius');if(!radius?.writable||typeof radius.value!=='number'||!sphereClass)return null;
    state[3]=radius.value;entries.push({value:sphereClass.scratch,offset:41,width:3});
  }
  const identities=new Set();
  for(const entry of entries) {
    if(identities.has(entry.value)||!vector(entry.value,entry.width===3?record.vector:record.vector4,state,entry.offset,entry.width))return null;
    identities.add(entry.value);
  }
  const matrix=scratch[5],matrixElements=matrixNumericElements(matrix,true);
  if(!matrixElements||prototype(matrix)!==record.matrix||
    (descriptor(matrix,'multiplyMatrices')??descriptor(record.matrix,'multiplyMatrices'))?.value!==record.multiply)return null;
  for(let i=0;i<16;i++)state[25+i]=matrixElements[i];
  const matrices=new F64(32+boneCount*32);
  function capture(value,offset) {
    const elements=matrixNumericElements(value);if(!elements||elements===matrixElements)return false;
    for(let i=0;i<16;i++)matrices[offset+i]=elements[i];return true;
  }
  if(!capture(data(owner,'bindMatrix'),0)||!capture(data(owner,'bindMatrixInverse'),16))return null;
  for(let i=0;i<boneCount;i++) {
    const bone=data(bones,i),inverse=data(inverses,i);
    if(!isSkeletonNumericObject(bone)||!capture(data(bone,'matrixWorld'),32+i*32)||!capture(inverse,48+i*32))return null;
  }
  return {count:pos.count,state,entries,target,matrixElements,matrices,morph:morphInput,boneCount,
    positions:pos.array,indices:indices.array,weights:weights.array,capacity:capacity-capacity%1};
}
function scan(runtime,input,stats) {
  const {count,capacity,morph,boneCount}=input;
  // Charge one vertex, four joint iterations and every morph (even skipped
  // influences) across the entire source loop, never a new budget per window.
  if(count*(5+morph.count)>runtime.manifest.maxIterations)return false;
  const limit=count<capacity?count:capacity;
  const positions=new F64(limit*3),indices=new F64(limit*4),weights=new F64(limit*4);
  const targets=new F64(limit*3*morph.count);
  for(let start=0;start<count;start+=limit) {
    const size=count-start<limit?count-start:limit;
    for(let i=0;i<size*3;i++)positions[i]=input.positions[start*3+i];
    for(let i=0;i<size*4;i++) {
      const index=input.indices[start*4+i],weight=input.weights[start*4+i];
      if(weight!==0&&(!integer(index)||index<0||index>=boneCount))return false;
      indices[i]=index;weights[i]=weight;
    }
    // The kernel uses the current vertex count as the morph bank stride,
    // including the short final window. No padding is read.
    for(const {index,array}of morph.active) {
      for(let i=0;i<size*3;i++)targets[index*size*3+i]=array[start*3+i];
    }
    // Carry the private running sphere, box and all scratch values in source
    // order. A late refusal can still execute the untouched original loop.
    runtime.run(positions,indices,weights,input.matrices,input.state,targets,morph.influences,
      size,morph.count,morph.enabled,morph.relative);
    stats.wasmCalls++;
  }
  return true;
}
export function trySkinnedBounds(owner,token,kind,position,...scratch) {
  const record=get(dispatches,token);if(!record||!isSkeletonNumericObject(owner))return false;
  let stats=get(statistics,owner);if(!stats){stats=emptyStats();set(statistics,owner,stats);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  const platform=()=>matrixNumericPlatformIntact()&&data(globalThis,'Math')===nativeMath;
  if(!platform())return fallback('SKIN_BOUNDS_PLATFORM');
  let input,runtime;
  try {
    input=inputs(owner,record,kind,position,scratch);if(!input)return fallback('SKIN_BOUNDS_GUARD');
    if(input.count===0)return true;
    const variant=record.kernels[kind];
    if(!variant.attempted) {
      variant.attempted=true;const binary=apply(decode,globalThis,[variant.base64]),bytes=new U8(binary.length);
      for(let i=0;i<binary.length;i++)bytes[i]=apply(charCode,binary,[i]);
      variant.runtime=instantiateNumericKernel(bytes,{resolveMath:record.resolveMath});variant.base64=null;
      if(!platform()||!(input=inputs(owner,record,kind,position,scratch)))return fallback('SKIN_BOUNDS_GUARD');
    }
    runtime=variant.runtime;if(!runtime)return fallback('SKIN_BOUNDS_INITIALIZATION');
    if(!scan(runtime,input,stats))return fallback('SKIN_BOUNDS_GUARD');
  }catch{return fallback(runtime?.diagnostics.lastGuardFailure??'SKIN_BOUNDS_EXECUTION');}
  for(let i=0;i<input.state.length;i++)if(input.state[i]!==input.state[i])return fallback('SKIN_BOUNDS_NAN');
  // Only proved writable own data cells are published. No fallback follows.
  for(const {value,offset,width}of input.entries)for(let i=0;i<width;i++)value[['x','y','z','w'][i]]=input.state[offset+i];
  if(kind==='sphere')input.target.radius=input.state[3];
  for(let row=0;row<4;row++)for(let column=0;column<4;column++) {
    const i=row+column*4;input.matrixElements[i]=input.state[25+i];
  }
  stats.vertices+=input.count;stats.lastFailure=null;return true;
}
export function skinnedBoundsDiagnostics(owner){return freeze({...get(statistics,owner)??emptyStats()});}
