/** Closed bounds scans over source-owned buffers and Vector3 cells. The source
 * makeEmpty call has already executed. A miss resumes only its original scan;
 * a success materializes the same min/max and escaped private scratch objects.
 */
import {geometryKernelBytes,geometryKernelVariants,instantiateNumericKernel,isNumericIntrinsic,numericArrayWindow} from './numeric_kernel_runtime.mjs';
import {isNumericObject} from './numeric_objects.mjs';
import {matrixNumericElements,matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
const apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf;
const hasOwn=Object.hasOwn,integer=Number.isSafeInteger,freeze=Object.freeze,same=Object.is;
const own=(object,key)=>{const d=descriptor(object,key);return d && hasOwn(d,'value')?d:null;};
const data=(object,key)=>object && own(object,key)?.value;
const mapGet=WeakMap.prototype.get,mapSet=WeakMap.prototype.set;
const get=(map,key)=>apply(mapGet,map,[key]),set=(map,key,value)=>apply(mapSet,map,[key,value]);
const F64=Float64Array,U8=Uint8Array,decode=globalThis.atob;
const objectPrototype=Object.prototype,typed=prototype(F64.prototype);
const tag=descriptor(typed,Symbol.toStringTag).get,length=descriptor(typed,'length').get;
const layouts={Float32Array:{Type:Float32Array,type:'f32[]'},Float64Array:{Type:F64,type:'f64[]'},
  Uint32Array:{Type:Uint32Array,type:'u32[]'},Uint16Array:{Type:Uint16Array,type:'u16[]'},
  Uint8Array:{Type:U8,type:'u8[]'},Uint8ClampedArray:{Type:Uint8ClampedArray,type:'u8c[]'},
  Int32Array:{Type:Int32Array,type:'i32[]'},Int16Array:{Type:Int16Array,type:'i16[]'},Int8Array:{Type:Int8Array,type:'i8[]'}};
const normalizedTypes=['Float32Array','Uint32Array','Uint16Array','Uint8Array','Uint8ClampedArray','Int32Array','Int16Array','Int8Array'];
const classes=new WeakMap(),dispatches=new WeakMap(),statistics=new WeakMap();
const boxVectorMethods=['fromBufferAttribute','min','max'];
const methodNames={box:['expandByPoint'],vector:[...boxVectorMethods,'distanceToSquared','add'],attribute:['getX','getY','getZ']};
const emptyBase={values:new F64(0),stride:3,offset:0,type:'f64[]',normalized:false};

/** Compiler-emitted registrations refer only to exact source class definitions. */
export function registerGeometryBoundsClass(kind,Class,children=[],layout='contiguous',normalization=null) {
  const proto=data(Class,'prototype'),parent=prototype(proto);
  const methods=methodNames[kind].map(name=>[name,data(proto,name)]);
  const countGetter=layout==='interleaved'?descriptor(proto,'count')?.get:null;
  const arrayGetter=layout==='interleaved'?descriptor(proto,'array')?.get:null;
  set(classes,proto,{kind,parent,methods,layout,countGetter,arrayGetter,normalization});
  for(const Child of children) {
    const child=data(Child,'prototype');
    if(prototype(child)===proto)set(classes,child,{kind,parent:proto,methods,layout,countGetter,arrayGetter,normalization});
  }
}
export function createGeometryBoundsDispatch(variants,resolveMath) {
  const token=freeze({});set(dispatches,token,{resolveMath,variants:geometryKernelVariants(variants)});return token;
}
function shape(object,kind,required=methodNames[kind]) {
  if(!isNumericObject(object))return false;
  const proto=prototype(object),known=get(classes,proto);
  if(!known || known.kind!==kind || prototype(proto)!==known.parent)return false;
  for(let i=0;i<known.methods.length;i++) {
    const pair=known.methods[i],key=pair[0],method=pair[1];
    if(!required.includes(key))continue;
    if(!method)return false;
    let current=object;
    while(current) {
      const d=descriptor(current,key);
      if(d){if(!hasOwn(d,'value') || d.value!==method)return false;break;}
      current=prototype(current);
      const entry=get(classes,current);
      if(!entry || entry.kind!==kind || prototype(current)!==entry.parent)return false;
    }
  }
  return true;
}
function vector(object,state,offset,required=boxVectorMethods,writable=true) {
  if(!shape(object,'vector',required))return false;
  const proto=prototype(object);
  if(prototype(proto)!==objectPrototype)return false;
  for(let i=0;i<3;i++) {
    const key=['x','y','z'][i],d=own(object,key);
    if(!d || writable && !d.writable || typeof d.value!=='number' || descriptor(proto,key) || descriptor(objectPrototype,key))return false;
    state[offset+i]=d.value;
  }
  return true;
}
function attributeInput(attribute) {
  if(!shape(attribute,'attribute'))return null;
  const proto=prototype(attribute),record=get(classes,proto),itemSize=data(attribute,'itemSize');
  const normalized=data(attribute,'normalized');
  if(typeof normalized!=='boolean' || !integer(itemSize) || itemSize<3)return null;
  let values,count,stride=itemSize,offset=0;
  if(record.layout==='interleaved') {
    const countDescriptor=descriptor(proto,'count');
    if(descriptor(attribute,'count') || !record.countGetter || countDescriptor?.get!==record.countGetter || countDescriptor.set)return null;
    if(normalized) {
      // Only normalized source accessors consult this.array after the raw
      // load. An own/changed getter must retain its original calls and errors.
      const arrayDescriptor=descriptor(proto,'array');
      if(descriptor(attribute,'array') || !record.arrayGetter || arrayDescriptor?.get!==record.arrayGetter || arrayDescriptor.set)return null;
    }
    const buffer=data(attribute,'data');if(!isNumericObject(buffer))return null;
    values=data(buffer,'array');count=data(buffer,'count');stride=data(buffer,'stride');offset=data(attribute,'offset');
    if(!integer(stride) || stride<itemSize || !integer(offset) || offset<0 || offset>stride-itemSize)return null;
  }else {values=data(attribute,'array');count=data(attribute,'count');}
  if(!integer(count) || count<0 || !integer(count*stride))return null;
  try {
    const name=apply(tag,values,[]),layout=layouts[name];
    if(!layout || prototype(values)!==layout.Type.prototype || apply(length,values,[])!==count*stride)return null;
    if(normalized) {
      if(name==='Float64Array' || !record.normalization || typeof record.normalization.denormalize!=='function')return null;
      // MathUtils switches on array.constructor. Inspect descriptors without
      // invoking custom getters, then verify the source realm's constructors
      // before selecting its pinned conversion formula inside Wasm.
      const ctor=descriptor(values,'constructor');
      if(ctor ? !hasOwn(ctor,'value') || ctor.value!==layout.Type : data(layout.Type.prototype,'constructor')!==layout.Type)return null;
      for(let i=0;i<normalizedTypes.length;i++) {
        const key=normalizedTypes[i];if(data(globalThis,key)!==layouts[key].Type)return null;
      }
      const current=record.normalization.resolveTypes();
      for(let i=0;i<normalizedTypes.length;i++)if(current[i]!==layouts[normalizedTypes[i]].Type)return null;
    }
    return {values,count,stride,offset,type:layout.type,normalized,elementBytes:layout.Type.BYTES_PER_ELEMENT};
  }catch{return null;}
}
function inputs(owner,attribute,scratch) {
  if(!shape(owner,'box'))return null;
  const min=data(owner,'min'),max=data(owner,'max'),state=new F64(9),input=attributeInput(attribute);
  // Shared vector identities change the source's in-place recurrence. Keep
  // that uncommon shape on its exact original loop, without touching it here.
  if(!input || min===max || min===scratch || max===scratch || !vector(min,state,0) ||
      !vector(max,state,3) || !vector(scratch,state,6))return null;
  return {...input,min,max,scratch,state};
}
function kernel(record,variant) {
  if(!variant.attempted) {
    variant.attempted=true;
    try {
      const bytes=geometryKernelBytes(variant.base64,decode);
      variant.kernel=instantiateNumericKernel(bytes,{resolveMath:record.resolveMath});
    }catch{variant.failure='GEOMETRY_BOUNDS_INITIALIZATION';}
    variant.base64=null;
  }
  return variant.kernel;
}
function rows(input,start,count) {
  if(input===emptyBase || (start===0 && count===input.count))return input.values;
  return numericArrayWindow(input.values,input.type,start*input.stride,(start+count)*input.stride);
}
// Each derived scan has one iteration per vertex. Its only writes are the
// nine private f64 cells. Carry them and the ordered radius reduction through
// complete records, publishing nothing to source vectors between calls.
function scan(runtime,input,base,maximum) {
  const {count,state,stride,offset,normalized}=input;
  const relative=base!==null && base!==emptyBase;
  const {maxMemoryPages,maxIterations}=runtime.manifest;
  const rowBytes=stride*input.elementBytes+(relative?base.stride*base.elementBytes:0);
  // Align the second stream. The remaining end is already f64 aligned.
  const available=maxMemoryPages*65536-9*8-(relative?base.elementBytes-1:0);
  const capacity=available/rowBytes;
  // Retain the original guard if a row cannot fit or splitting would
  // replenish the iteration budget of an otherwise refused scan.
  const limit=count>maxIterations || capacity<1?count:capacity-capacity%1;
  let start=0,calls=0;
  do {
    const size=count-start>limit?limit:count-start;
    const values=rows(input,start,size);
    if(base)maximum=runtime.run(values,rows(base,start,size),state,size,stride,base.stride,
      offset,base.offset,maximum,relative?1:0,normalized?1:0,base.normalized?1:0);
    else runtime.run(values,state,size,stride,offset,normalized?1:0);
    calls++;
    start+=size;
  }while(start<count);
  return {maximum,calls};
}

export function tryGeometryBoxBounds(owner,token,attribute,scratch) {
  if(!isNumericObject(owner) || !matrixNumericPlatformIntact())return false;
  let stats=get(statistics,owner);if(!stats){stats={wasmCalls:0,fallbackCalls:0,lastFailure:null};set(statistics,owner,stats);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;},record=get(dispatches,token);
  if(!record)return fallback('GEOMETRY_BOUNDS_PLATFORM');
  let input=inputs(owner,attribute,scratch);if(!input)return fallback('GEOMETRY_BOUNDS_GUARD');
  const variant=record.variants.find(value=>value.type===input.type);
  if(!variant || input.normalized && !variant.normalization)return fallback('GEOMETRY_BOUNDS_STORAGE');
  const runtime=kernel(record,variant);
  if(!runtime)return fallback(variant.failure);
  // Host initialization can encounter a policy hook. Revalidate live objects
  // before borrowing data; the admitted scan and publication invoke no hooks.
  if(!matrixNumericPlatformIntact() || !(input=inputs(owner,attribute,scratch)) || input.normalized && !variant.normalization)
    return fallback('GEOMETRY_BOUNDS_GUARD');
  let result;
  try{result=scan(runtime,input,null);}
  catch{return fallback(runtime.diagnostics.lastGuardFailure??'GEOMETRY_BOUNDS_EXECUTION');}
  // Preserve source-produced NaN bits for later typed-buffer observations.
  for(let i=0;i<9;i++)if(input.state[i]!==input.state[i])return fallback('GEOMETRY_BOUNDS_NAN');
  for(let i=0;i<3;i++) {
    const target=[input.min,input.max,input.scratch][i];
    target.x=input.state[i*3];target.y=input.state[i*3+1];target.z=input.state[i*3+2];
  }
  stats.wasmCalls+=result.calls;stats.lastFailure=null;return true;
}
export function geometryBoundsDiagnostics(owner) {
  return freeze({...get(statistics,owner)??{wasmCalls:0,fallbackCalls:0,lastFailure:null}});
}

let instancePrefix=null,rayPrefix=null;
export function installRustInstanceBounds(wasm) {
  const entry=wasm?.f3d_instance_sphere_prefix;
  if(typeof entry!=='function')return false;
  if(instancePrefix && instancePrefix!==entry)throw new Error('INSTANCE_BOUNDS_RUNTIME: expected one application runtime');
  instancePrefix=entry;
  rayPrefix=typeof wasm.f3d_instance_ray_prefix==='function'?wasm.f3d_instance_ray_prefix:null;
  return true;
}

// Only called on objects with allocation witnesses. Keep the methods from
// this particular pinned module, including the nested Vector3 operations.
function instanceClass(Class,keys) {
  const proto=data(Class,'prototype'),methods=keys.map(key=>data(proto,key));
  return objects=>{
    for(const object of objects)if(prototype(object)!==proto)return false;
    for(let i=0;i<keys.length;i++){
      if(typeof methods[i]!=='function'||data(proto,keys[i])!==methods[i])return false;
      for(const object of objects)if(descriptor(object,keys[i]))return false;
    }
    return true;
  };
}

/** Reduce a prefix of the pinned loop only. Always let source materialize
 * the final matrix, sphere and any changed Sphere.union scratch vectors. */
export function createInstanceSphereScan(Mesh,Matrix,Sphere,Vector,matrix,temp,point,axis,limit) {
  const meshClass=instanceClass(Mesh,['getMatrixAt']);
  const matrixClass=instanceClass(Matrix,['fromArray','getMaxScaleOnAxis']);
  const sphereClass=instanceClass(Sphere,['copy','applyMatrix4','isEmpty','union','expandByPoint']);
  const vectorClass=instanceClass(Vector,['copy','applyMatrix4','equals','subVectors','setLength',
    'normalize','divideScalar','multiplyScalar','length','lengthSq','add','sub','addScaledVector']);
  const host=globalThis,math=data(host,'Math'),max=data(math,'max'),sqrt=data(math,'sqrt');
  const native=isNumericIntrinsic(max,'max') && isNumericIntrinsic(sqrt,'sqrt');
  const reply=new F64(4);
  return (mesh,geometry,count)=>{
    if(!instancePrefix || !integer(count) || count<2 || count>limit || !isNumericObject(mesh))return 0;
    let stats=get(statistics,mesh);
    if(!stats){stats={wasmCalls:0,rustInstances:0,fallbackCalls:0,lastFailure:null};set(statistics,mesh,stats);}
    const refuse=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return 0;};
    if(!native || !matrixNumericPlatformIntact() || data(host,'Math')!==math ||
      data(math,'max')!==max || data(math,'sqrt')!==sqrt)return refuse('INSTANCE_BOUNDS_PLATFORM');
    let center,target,resume;
    try{
      const attribute=data(mesh,'instanceMatrix');
      if(!isNumericObject(geometry) || !isNumericObject(attribute) || !meshClass([mesh]) ||
        !matrixNumericElements(matrix,true) || !matrixClass([matrix]))return refuse('INSTANCE_BOUNDS_MATRIX');
      const source=data(geometry,'boundingSphere');
      target=data(mesh,'boundingSphere');
      if(!isNumericObject(source) || !isNumericObject(target) || !isNumericObject(temp) ||
        !sphereClass([target,temp]) || !own(temp,'radius')?.writable ||
        !own(target,'radius')?.writable || data(target,'radius')!==-1)return refuse('INSTANCE_BOUNDS_SPHERE');
      const local=data(source,'center'),radius=data(source,'radius');
      center=data(target,'center');
      const vectors=[local,center,data(temp,'center'),point,axis];
      for(let i=0;i<vectors.length;i++){
        const v=vectors[i];
        if(!isNumericObject(v))return refuse('INSTANCE_BOUNDS_VECTOR');
        for(let j=0;j<i;j++)if(v===vectors[j])return refuse('INSTANCE_BOUNDS_ALIAS');
        for(const key of ['x','y','z']){
          const cell=own(v,key);
          if(typeof cell?.value!=='number' || i>0&&!cell.writable || i===1&&!same(cell.value,0))
            return refuse('INSTANCE_BOUNDS_VECTOR');
        }
      }
      if(typeof radius!=='number' || !vectorClass(vectors))return refuse('INSTANCE_BOUNDS_VECTOR');
      // Use native slots for the view and give the binding only the live rows.
      const rows=numericArrayWindow(data(attribute,'array'),'f32[]',0,count*16);
      resume=instancePrefix(rows,local.x,local.y,local.z,radius,reply);
      if(!integer(resume)||resume<1||resume>=count)return refuse('INSTANCE_BOUNDS_PREFIX');
    }catch{return refuse('INSTANCE_BOUNDS_EXECUTION');}
    center.x=reply[0];center.y=reply[1];center.z=reply[2];target.radius=reply[3];
    stats.wasmCalls++;stats.rustInstances+=resume;stats.lastFailure=null;
    return resume;
  };
}

/** Each scan retains the last definite miss for scratch materialization.
 * The source owns all possible hits, geometry access and intersection writes.
 * A later scan must recheck the live inputs after those effects. */
export function createInstanceRayScan(Instanced,Mesh,Matrix,Sphere,Vector,Ray,
  local,world,single,hits,tempRay,tempSphere,point,limit) {
  const instanced=instanceClass(Instanced,['getMatrixAt']),mesh=instanceClass(Mesh,['raycast']);
  const matrix=instanceClass(Matrix,['fromArray','multiplyMatrices','getMaxScaleOnAxis']);
  const sphere=instanceClass(Sphere,['copy','applyMatrix4','containsPoint']);
  const ray=instanceClass(Ray,['copy','recast','at','intersectSphere']);
  const vector=instanceClass(Vector,['copy','applyMatrix4','addScaledVector','distanceToSquared','subVectors','dot']);
  const host=globalThis,math=data(host,'Math'),max=data(math,'max'),sqrt=data(math,'sqrt');
  const native=isNumericIntrinsic(max,'max') && isNumericIntrinsic(sqrt,'sqrt');
  const query=new F64(27);
  return (owner,caster,parent,count,first)=>{
    if(!rayPrefix || !integer(count) || count<3 || count>limit || !native ||
      !isNumericObject(owner) || !isNumericObject(caster) || !matrixNumericPlatformIntact() ||
      data(host,'Math')!==math || data(math,'max')!==max || data(math,'sqrt')!==sqrt)return 0;
    try{
      // These private objects may have escaped during an earlier override.
      if(!instanced([owner]) || !mesh([single]) || !matrix([local,world]) ||
        !sphere([tempSphere]) || !ray([tempRay]) || hits.length!==0 || !own(hits,'length')?.writable ||
        !own(single,'matrixWorld')?.writable || data(single,'material')===undefined ||
        !own(tempSphere,'radius')?.writable)return 0;
      const base=matrixNumericElements(parent),a=matrixNumericElements(local,true),b=matrixNumericElements(world,true);
      if(!base || !a || !b || a===b || a===base || b===base)return 0;
      const attribute=data(owner,'instanceMatrix'),geometry=data(single,'geometry'),input=data(caster,'ray');
      if(!isNumericObject(attribute) || !isNumericObject(geometry) || !isNumericObject(input))return 0;
      const bounds=data(geometry,'boundingSphere'),near=data(caster,'near');
      if(!isNumericObject(bounds) || typeof near!=='number')return 0;
      const radius=data(bounds,'radius');
      if(typeof radius!=='number')return 0;
      const vectors=[data(bounds,'center'),data(input,'origin'),data(input,'direction'),
        data(tempSphere,'center'),data(tempRay,'origin'),data(tempRay,'direction'),point];
      for(let i=0;i<vectors.length;i++){
        const v=vectors[i];
        if(!isNumericObject(v))return 0;
        for(let j=0;j<i;j++)if(v===vectors[j])return 0;
        for(const key of ['x','y','z']){
          const cell=own(v,key);
          if(typeof cell?.value!=='number' || i>=3&&!cell.writable)return 0;
        }
      }
      if(!vector(vectors))return 0;
      // Preserve the single call for an all-miss query. After a possible
      // hit, visit disjoint windows starting at a block of 64 matrices
      // (4 KiB) or the progress so far. Doubling bounds the number of calls
      // even on dense hits. No row crosses into Wasm more than twice.
      const block=64,boundary=first+(first<block?block:first);
      const end=first===1||boundary>count?count:boundary;
      const rows=numericArrayWindow(data(attribute,'array'),'f32[]',first*16,end*16);
      for(let i=0;i<16;i++)query[i]=base[i];
      const [center,origin,direction]=vectors;
      query.set([center.x,center.y,center.z,radius,origin.x,origin.y,origin.z,
        direction.x,direction.y,direction.z,near],16);
      const skipped=rayPrefix(rows,query);
      if(!integer(skipped) || skipped<0 || skipped>=end-first)return 0;
      let stats=get(statistics,owner);
      if(!stats){stats={wasmCalls:0,rustInstances:0,fallbackCalls:0,lastFailure:null};set(statistics,owner,stats);}
      stats.rustRayMisses=(stats.rustRayMisses??0)+skipped;
      stats.wasmCalls++;
      // Leave both the materializing miss and the possible hit in JS.
      // A zero prefix can also mean the first tested row was a hit.
      const next=first===1?first+skipped+2:end;
      return {skipped,next:count-next>=block?next:count};
    }catch{return 0;}
  };
}

function radiusInputs(attribute,position,center,scratch,offset,maximum,relative) {
  if(typeof maximum!=='number' || typeof relative!=='boolean')return null;
  const state=new F64(9),input=attributeInput(attribute),base=relative?attributeInput(position):emptyBase;
  // The source can expose both private vectors via replaced methods, then use
  // one as the public sphere center. Such aliases retain their exact recurrence.
  if(!input || !base || center===scratch || relative && (center===offset || scratch===offset) ||
      !vector(center,state,3,['distanceToSquared'],false) ||
      !vector(scratch,state,0,relative?['fromBufferAttribute','add']:['fromBufferAttribute']) ||
      relative && !vector(offset,state,6,['fromBufferAttribute']))return null;
  return {...input,base,state};
}
/** The source has already selected its center and morph attribute. Only this
 * scan's scalar reduction and private vectors are published on success; sqrt,
 * subsequent morph iterations and public radius writes keep their positions.
 */
export function tryGeometryRadiusBounds(owner,token,method,attribute,position,center,scratch,offset,maximum,relative) {
  if(!isNumericObject(owner) || !matrixNumericPlatformIntact())return null;
  let stats=get(statistics,owner);if(!stats){stats={wasmCalls:0,fallbackCalls:0,lastFailure:null};set(statistics,owner,stats);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return null;},record=get(dispatches,token);
  if(!record)return fallback('GEOMETRY_BOUNDS_PLATFORM');
  let input=radiusInputs(attribute,position,center,scratch,offset,maximum,relative);
  if(!input)return fallback('GEOMETRY_BOUNDS_GUARD');
  const variant=record.variants.find(value=>value.method===method && value.type===input.type && value.baseType===input.base.type);
  if(!variant || input.normalized && !variant.normalization || input.base.normalized && !variant.baseNormalization)
    return fallback('GEOMETRY_BOUNDS_STORAGE');
  const runtime=kernel(record,variant);if(!runtime)return fallback(variant.failure);
  if(!matrixNumericPlatformIntact() || !(input=radiusInputs(attribute,position,center,scratch,offset,maximum,relative)) ||
      input.normalized && !variant.normalization || input.base.normalized && !variant.baseNormalization)
    return fallback('GEOMETRY_BOUNDS_GUARD');
  let result;
  try{result=scan(runtime,input,input.base,maximum);}
  catch{return fallback(runtime.diagnostics.lastGuardFailure??'GEOMETRY_BOUNDS_EXECUTION');}
  if(result.maximum!==result.maximum)return fallback('GEOMETRY_BOUNDS_NAN');
  for(let i=0;i<9;i++)if(input.state[i]!==input.state[i])return fallback('GEOMETRY_BOUNDS_NAN');
  scratch.x=input.state[0];scratch.y=input.state[1];scratch.z=input.state[2];
  if(relative){offset.x=input.state[6];offset.y=input.state[7];offset.z=input.state[8];}
  stats.wasmCalls+=result.calls;stats.lastFailure=null;return result.maximum;
}
