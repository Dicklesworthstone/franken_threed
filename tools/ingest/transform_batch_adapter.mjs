/** Guarded batches of source-pinned ordinary subtrees. Observable child updates
 * separate transactions: publish the preceding span, run its original source
 * operation, then guard the following span again. This is not a dirty plan. */
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {matrixNumericElements,matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
import {isNumericObject} from './numeric_objects.mjs';
const host=globalThis,apply=Reflect.apply,descriptor=Object.getOwnPropertyDescriptor,prototype=Object.getPrototypeOf;
const ownKey=Object.hasOwn,freeze=Object.freeze,create=Object.create,F64=Float64Array,U8=Uint8Array,WeakMapType=WeakMap;
const weakHas=WeakSet.prototype.has,weakAdd=WeakSet.prototype.add,mapGet=WeakMap.prototype.get,mapSet=WeakMap.prototype.set;
const decode=host.atob,charCode=String.prototype.charCodeAt,floor=Math.floor,same=Object.is;
const objects=new WeakMap(),numbers=new WeakSet(),arrays=new WeakSet(),dispatches=new WeakMap(),statistics=new WeakMap();
const registeredClasses=new WeakMap(),registeredConstructors=new WeakMap();
let rustTransformBatch=null,rustAutomaticTransforms=null,rustAutomaticInto=null,rustIdentityBases=null;
const finite=Number.isFinite;
const own=(object,key)=>{const d=descriptor(object,key);return d && ownKey(d,'value')?d:null;};
const data=(object,key)=>own(object,key)?.value;
const nodeKinds=['Object3D','Group','BundleGroup','Scene','Bone','Mesh','InstancedMesh',
  'Light','AmbientLight','DirectionalLight','HemisphereLight','LightProbe','PointLight','RectAreaLight','SpotLight',
  'Line','LineLoop','LineSegments','Points','Sprite','LOD'];
const matrixKinds=['Matrix4'];
const xyz=['x','y','z'],xyzw=['_x','_y','_z','_w'];
export function registerTransformObject(object){
  // The derived Object3D constructor can receive a foreign object from super().
  // A pinned non-derived allocation must establish ordinary identity first.
  if(isNumericObject(object))apply(mapSet,objects,[object,null]);
}
export function registerTransformNumeric(object){apply(weakAdd,numbers,[object]);}
export function registerTransformChildren(array){apply(weakAdd,arrays,[array]);return array;}
// Shared by source update islands; inspection never invokes a Proxy trap.
export function isTransformChildren(array){return apply(weakHas,arrays,[array]);}
export function isTransformNumeric(object){return apply(weakHas,numbers,[object]);}
export function createTransformBatchDispatch(base64,stride,maxMemoryPages,Matrix4,maxIterations=100000000){
  const token=freeze({});
  const classes=create(null);
  // A source Object3D module binds only its own imported, already registered
  // Matrix4. Separate source/core instances never merge their method identities.
  const matrix=Matrix4 && apply(mapGet,registeredConstructors,[Matrix4]);
  if(matrix?.name==='Matrix4')classes.Matrix4=matrix;
  apply(mapSet,dispatches,[token,{base64,stride,maxIterations,maxRows:floor((maxMemoryPages*65536-128)/(stride*8)),
    attempted:false,kernel:null,classes,cachedBatch:null,cacheOwner:null}]);
  return token;
}
/** Compiler-private registration after the application's shared runtime has
 * initialized. Cold CPU imports and exact renderers never initiate that load.
 * Older runtime packages keep the existing source-derived execution path. */
export function installRustTransformBatch(wasm){
  const entry=wasm?.f3d_update_transform_batch;
  if(typeof entry!=='function')return false;
  const automatic=wasm.f3d_update_automatic_transforms;
  const compact=typeof automatic==='function'?automatic:null;
  const write=wasm.f3d_update_automatic_transforms_into;
  const into=typeof write==='function'?write:null;
  const basis=wasm.f3d_automatic_identity_bases_into;
  const bases=into && typeof basis==='function'?basis:null;
  if(rustTransformBatch && (rustTransformBatch!==entry || rustAutomaticTransforms!==compact ||
      rustAutomaticInto!==into || rustIdentityBases!==bases))
    throw new Error('TRANSFORM_BATCH_RUNTIME: one application runtime must own transform execution');
  rustTransformBatch=entry;rustAutomaticTransforms=compact;rustAutomaticInto=into;rustIdentityBases=bases;
  return true;
}
function rustKernel(record){
  let workspace=null,inputs=null;
  const entry=rustTransformBatch,into=rustAutomaticInto,compact=into??rustAutomaticTransforms;
  function evaluate(state,parent,count,force){
    if(count>record.maxIterations)throw new Error('TRANSFORM_BATCH_BUDGET');
    // wasm-bindgen copies both inputs and returns an owned result. No public
    // object, host callback or borrowed Wasm view crosses this synchronous call.
    const result=apply(entry,undefined,[state,parent,force===1]);
    if(!(result instanceof F64) || result.length!==state.length)
      throw new Error('TRANSFORM_BATCH_WASM_OUTPUT');
    return result;
  }
  function run(state,parent,count,force){
    state.set(evaluate(state,parent,count,force));
  }
  // Both packet orders prove every parent precedes its children. Check
  // each referenced ancestor's TRS, including intermediate grouping nodes.
  // Rust checks the remaining nine cells before accepting the same proof.
  function identityPacket(state,parent,count,rows,parentIndex){
    for(let i=0;i<16;i++)if(parent[i]!==((i%5)===0?1:0))return;
    let verified=-1;
    for(let i=0;i<count;i++){
      const from=rows?rows[i].offset:i*record.stride;
      const p=rows?parentIndex(rows[i]):state[from+45];
      if(p>=0 && p!==verified){
        const base=(rows?rows[p].offset:p*record.stride)+3;
        // Position and quaternion XYZ are zero, quaternion W and scale are one.
        for(let j=0;j<10;j++)if(state[base+j]!==(j<6?0:1))return;
        verified=p;
      }
      for(let j=3;j<6;j++){
        const x=state[from+j];
        if(!finite(x) || same(x,-0))return;
      }
      for(let j=0;j<7;j++)inputs[7*i+j]=state[from+6+j];
    }
    return rustIdentityBases(inputs.subarray(0,count*7),inputs.buffer);
  }
  function runAutomatic({state,parent,count,entries},rows=null,parentIndex=null){
    if(count>record.maxIterations)throw new Error('TRANSFORM_BATCH_BUDGET');
    // Both matrices are overwritten. Send only TRS and the preorder parent,
    // then restore the same cache slots used for sparse updates and repair.
    // The new binding copies the packet to Wasm before writing the reply
    // into that same private JS storage. Only the input prefix crosses in.
    const capacity=count*(into?25:11);
    const minimum=rustIdentityBases?count*9:capacity;
    if(!inputs || inputs.length<minimum || (!rows && inputs.length>capacity))inputs=new F64(minimum);
    let result;
    if(rustIdentityBases)result=identityPacket(state,parent,count,rows,parentIndex);
    const basisOnly=result!==undefined;
    if(!basisOnly){
      // The general packet also handles a late signed-zero basis refusal.
      if(inputs.length<capacity)inputs=new F64(capacity);
      const packet=inputs.length===count*11?inputs:inputs.subarray(0,count*11);
      for(let i=0;i<count;i++){
        const from=rows?rows[i].offset:i*record.stride,to=i*11;
        for(let j=0;j<10;j++)packet[to+j]=state[from+3+j];
        packet[to+10]=rows?parentIndex(rows[i]):state[from+45];
      }
      result=apply(compact,undefined,into?[packet,parent,inputs.buffer,true]:[packet,parent]);
    }
    if(!(result instanceof F64) || (into && (result.buffer!==inputs.buffer || result.byteOffset!==0)))
      throw new Error('TRANSFORM_BATCH_WASM_OUTPUT');
    // Only a complete nine-value reply certifies identical matrices. Older
    // bindings ignore the opt-in and always include every world element.
    const stride=into?(basisOnly || result.length===count*9?9:25):32;
    if(result.length!==count*stride)
      throw new Error('TRANSFORM_BATCH_WASM_OUTPUT');
    for(let i=0;i<count;i++){
      const row=(rows??entries)[i],base=row.offset,to=base+13;
      // A nine-cell reply certifies bit-identical local and world matrices.
      // Share only the private cache. Sparse edits can mix both layouts.
      row.worldOffset=stride===9?to:to+16;
      if(!into){
        for(let j=0;j<32;j++)state[to+j]=result[i*32+j];
        continue;
      }
      // Pivot-free compose copies XYZ and sets the bottom row exactly.
      // A projective parent can change every cell of the world matrix.
      const from=i*stride;
      for(let c=0;c<3;c++){
        for(let j=0;j<3;j++)state[to+4*c+j]=result[from+3*c+j];
        state[to+4*c+3]=0;state[to+12+c]=state[base+3+c];
      }
      state[to+15]=1;
      if(stride!==9)for(let j=0;j<16;j++)state[to+16+j]=result[from+9+j];
    }
    return basisOnly;
  }
  function runSparse({entries,state,parent,force,count}){
    // All rows are automatic. The first changed branch can use the ABI's
    // external parent. Other unchanged parents supply one read-only world
    // matrix each, even if many changed children share that parent.
    const rows=[],indices=new WeakMapType(),owner={reuse:true};
    const add=node=>{apply(mapSet,indices,[node,rows.length]);rows[rows.length]=node;};
    const ancestor=node=>node.parent<0?owner:entries[node.parent];
    const world=node=>node===owner?parent:state.subarray(node.worldOffset,node.worldOffset+16);
    // Unchanged parents supply their cached world, even when a public edit
    // will need repair. Equal worlds can share the external argument without
    // merging source objects, dirty flags or their published matrices.
    let base,external,pivotFree=true;
    function matchesExternal(node){
      const source=node===owner?parent:state,offset=node===owner?0:node.worldOffset;
      for(let j=0;j<16;j++)if(!sameNumber(source[offset+j],external[j]))return false;
      return true;
    }
    for(let i=0;i<entries.length;i++){
      const node=entries[i];if(node.reuse)continue;
      // A reused parent's world already includes its pivot. Only rows
      // recomposed in this packet can need the full pivot arithmetic.
      if(state[node.offset+47])pivotFree=false;
      const p=ancestor(node);
      if(!base){base=p;external=world(p);}
      if(p!==base && p.reuse && apply(mapGet,indices,[p])===undefined){
        if(matchesExternal(p))apply(mapSet,indices,[p,-1]);
        else add(p);
      }
      add(node);
    }
    const parentIndex=node=>{
      const p=ancestor(node);
      return p===base?-1:apply(mapGet,indices,[p]);
    };
    // With no extra parent rows these subtrees share one external world.
    // Remap only the packet indices. The resident preorder stays intact.
    if(compact && pivotFree && rows.length===count){
      const basisOnly=runAutomatic({state,parent:external,count},rows,parentIndex);
      return {rustRows:count,compact:true,basisOnly};
    }
    const packed=new F64(rows.length*record.stride);
    for(let i=0;i<rows.length;i++){
      const node=rows[i],at=i*record.stride;
      if(node.reuse){
        // Both automatic flags stay zero, so Rust keeps this world intact.
        packed[at+45]=-1;packed.set(world(node),at+29);
      }else{
        const from=node.offset;
        for(let k=0;k<13;k++)packed[at+k]=state[from+k];
        packed[at+45]=parentIndex(node);
        for(let k=47;k<51;k++)packed[at+k]=state[from+k];
      }
    }
    const result=evaluate(packed,external,rows.length,force);
    // Keep the full preorder cache and its original parent indices. No public
    // writes occur until the entire compact transaction succeeds.
    for(let i=0;i<rows.length;i++)if(!rows[i].reuse){
      const at=i*record.stride,offset=rows[i].offset;
      for(let k=13;k<45;k++)state[offset+k]=result[at+k];
    }
    return {rustRows:rows.length,compact:false};
  }
  return {rust:true,run,runSparse,runAutomatic:compact&&runAutomatic,reserveF64(length,parentLength){
    if(length%record.stride || length/record.stride>record.maxRows || parentLength!==16)return null;
    if(!workspace || workspace.views[0].length!==length){
      const state=new F64(length),parent=new F64(16);
      workspace={views:[state,parent],run(count,force){run(state,parent,count,force);}};
    }
    return workspace;
  }};
}
/** Emitted immediately after each pinned class definition, before later source
 * initializers can expose its methods through ordinary application callbacks. */
export function registerTransformBatchClass(token,name,Class){
  const proto=data(Class,'prototype');
  const record={name,proto,parent:prototype(proto),updateMatrix:data(proto,'updateMatrix'),
    updateMatrixWorld:data(proto,'updateMatrixWorld'),updateWorldMatrix:data(proto,'updateWorldMatrix'),
    compose:data(proto,'compose'),multiplyMatrices:data(proto,'multiplyMatrices')};
  apply(mapSet,registeredClasses,[proto,record]);
  apply(mapSet,registeredConstructors,[Class,record]);
  if(token)apply(mapGet,dispatches,[token]).classes[name]=record;
}
// This cache lives for one callback-free admission pass. Own methods can
// differ on every object, so only their inherited lookup is shared.
function inheritedMethod(current,key,expected,kinds){
  for(let remaining=3;current && remaining--;current=prototype(current)){
    const known=apply(mapGet,registeredClasses,[current]);
    if(!known || prototype(current)!==known.parent)return false;
    let admitted=false;
    for(let i=0;i<kinds.length;i++)if(kinds[i]===known.name){admitted=true;break;}
    if(!admitted)return false;
    const d=descriptor(current,key);
    if(d)return ownKey(d,'value') && d.value===expected;
  }
  return false;
}
function method(object,key,expected,kinds,cache){
  if(typeof expected!=='function')return false;
  const ownMethod=descriptor(object,key);
  if(ownMethod)return ownKey(ownMethod,'value') && ownMethod.value===expected;
  const proto=prototype(object);
  if(!proto)return false;
  let checked=apply(mapGet,cache,[proto]);
  if(!checked){
    checked=create(null);apply(mapSet,cache,[proto,checked]);
  }
  if(!ownKey(checked,key))checked[key]=inheritedMethod(proto,key,expected,kinds);
  return checked[key];
}
// Cached Numbers must match even at signed zero. NaNs always take the
// arithmetic path or are republished, preserving source payloads.
const sameNumber=(a,b)=>a===b && (a!==0 || same(a,b));
// The pinned methods only read these own scalar cells. Vector3 and
// Quaternion allocations are distinct from the witnessed Matrix4 arrays.
// Snapshot every reader, including shared pivots, in its own row.
function vector(object,keys,state,offset,match){
  if(!apply(weakHas,numbers,[object]))return false;
  for(let i=0;i<keys.length;i++){
    const d=own(object,keys[i]);if(!d || typeof d.value!=='number')return false;
    if(match.unchanged){
      if(sameNumber(state[offset+i],d.value))continue;
      match.unchanged=false;
    }
    state[offset+i]=d.value;
  }
  return true;
}
function hierarchy(record,owner,children,methodName,start,end,partial,prepare,methods,admission,entries=[]){
  const objectClass=record.classes.Object3D;
  if(!objectClass || start>=end || (!partial && end-start>record.maxRows))return null;
  apply(mapSet,objects,[owner,admission]);
  const stack=[{owner,children,count:end,index:start,parent:-1}];
  let root=start,checkpoint=0,used=0;
  const stop=()=>{
    if(!partial)return null;
    // A subtree is indivisible here. Its owner must run before any descendant
    // callback, so none of a rejected root's rows may enter the preceding span.
    entries.length=checkpoint;
    return {entries,end:root};
  };
  while(stack.length){
    const frame=stack[stack.length-1];
    if(frame.index===frame.count){stack.length--;continue;}
    if(frame.parent<0){root=frame.index;checkpoint=used;}
    const child=own(frame.children,frame.index++)?.value,previous=apply(mapGet,objects,[child]);
    if(used>=record.maxRows || previous===undefined || previous===admission || data(child,'parent')!==frame.owner)return stop();
    apply(mapSet,objects,[child,admission]);
    if(!method(child,methodName,objectClass[methodName],nodeKinds,methods))return stop();
    const descendants=data(child,'children');
    if(!apply(weakHas,arrays,[descendants]))return stop();
    const row=used++,descendantCount=data(descendants,'length');
    if(row===entries.length)entries[row]={child,parent:frame.parent,reuse:false,localRepairs:0,worldRepairs:0,
      elements:null,worldElements:null,localWrite:false,worldWrite:false,dirtyWrite:false,offset:0,worldOffset:0};
    else{entries[row].child=child;entries[row].parent=frame.parent;}
    if(prepare && !prepare(entries[row],row,entries))return stop();
    // Source traversal is pre-order, with each child's local force inherited
    // from its own parent. A DFS stack bounds depth without native recursion.
    if(descendantCount)stack[stack.length]={owner:child,children:descendants,count:descendantCount,index:0,parent:row};
  }
  if(entries.length!==used)entries.length=used;
  return {entries,end};
}
function input(record,owner,children,force,methodName,start,end,partial,previous){
  if(!apply(weakHas,arrays,[children]) || (!partial && data(owner,'children')!==children) ||
    (force!==undefined && typeof force!=='boolean'))return null;
  // Segments use the source loop's captured array and length, even if a prior
  // callback replaced owner.children, appended children, or shortened the array.
  if(end===undefined)end=data(children,'length');
  const objectClass=record.classes.Object3D,matrixClass=record.classes.Matrix4;
  if(!matrixClass)return null;
  // Each attempt (including a partial retry or post-initialization recheck)
  // has its own identity. Witnesses retain no scene or workspace references.
  const admission={},methods=new WeakMapType();
  const parent=matrixNumericElements(data(owner,'matrixWorld'),false,null,0,admission);
  if(!parent || !matrixNumericElements(data(owner,'matrix'),false,null,0,admission))return null;
  // Partial traversal validates numeric state as it discovers each node. A
  // rejected first child must not rescan the entire suffix on every iteration.
  // Full transactions retain their single, exactly sized typed allocation.
  let state=partial?[]:null;
  let workspace,canReuse=false,changed=0;
  let allAutomatic=true,pivotFree=true;
  const match={unchanged:false,state:null,mask:0};
  function prepare(entry,i,entries){
    const child=entry.child;
    const automatic=data(child,'matrixAutoUpdate'),worldAutomatic=data(child,'matrixWorldAutoUpdate'),dirty=own(child,'matrixWorldNeedsUpdate');
    if(typeof automatic!=='boolean' || typeof worldAutomatic!=='boolean' || !dirty || typeof dirty.value!=='boolean')return null;
    if(!automatic || !worldAutomatic)allAutomatic=false;
    const inheritedForce=entry.parent<0?force===true:entries[entry.parent].dirtyWrite;
    const update=automatic || dirty.value || inheritedForce,worldWrite=update && worldAutomatic;
    if(update && !dirty.writable)return null;
    if(automatic && !method(child,'updateMatrix',objectClass.updateMatrix,nodeKinds,methods))return null;
    const offset=i*record.stride;
    if(partial)for(let j=0;j<record.stride;j++)state[offset+j]=0;
    state[offset]=automatic?1:0;state[offset+1]=worldAutomatic?1:0;state[offset+2]=dirty.value?1:0;
    // Preorder makes the parent's decision available before each child.
    // A change invalidates its descendants, never unrelated siblings.
    match.unchanged=canReuse && allAutomatic && state[offset+45]===entry.parent &&
      (entry.parent<0 || entries[entry.parent].reuse);
    state[offset+45]=entry.parent;
    if(automatic){
      if(!vector(data(child,'position'),xyz,state,offset+3,match) ||
        !vector(data(child,'quaternion'),xyzw,state,offset+6,match) ||
        !vector(data(child,'scale'),xyz,state,offset+10,match))return null;
      const pivot=own(child,'pivot');
      if(!pivot)return null;
      const hasPivot=pivot.value===null?0:1;
      if(match.unchanged && state[offset+47]!==hasPivot)match.unchanged=false;
      state[offset+47]=hasPivot;
      if(hasPivot){
        pivotFree=false;
        if(!vector(pivot.value,xyz,state,offset+48,match))return null;
      }
    }
    // Only unchanged rows can reuse the last private matrices. Detect edits
    // while checking writability, but publish nothing until the batch succeeds.
    const matrix=data(child,'matrix'),world=data(child,'matrixWorld');
    const check=match.unchanged?match:null;
    if(check)check.state=state;
    const elements=matrixNumericElements(matrix,automatic,check,offset+13,admission);
    if(check)entry.localRepairs=check.mask;
    const worldElements=matrixNumericElements(world,worldWrite,check,entry.worldOffset,admission);
    if(check)entry.worldRepairs=check.mask;
    if(!elements || !worldElements)return null;
    if(automatic && !method(matrix,'compose',matrixClass.compose,matrixKinds,methods))return null;
    if(worldWrite && !method(world,'multiplyMatrices',matrixClass.multiplyMatrices,matrixKinds,methods))return null;
    // compose and multiply each replace the entire destination before the
    // kernel reads it. Manual matrices alone can supply incoming values.
    if(!automatic && worldWrite)for(let j=0;j<16;j++)state[offset+13+j]=elements[j];
    if(!worldWrite)for(let j=0;j<16;j++)state[offset+29+j]=worldElements[j];
    entry.reuse=match.unchanged;
    // Only the generated kernel accepts a compact list in slot 46. Rust
    // validates every row's inherited-force flag before a dense transaction.
    if(canReuse && !entry.reuse){
      if(!record.kernel.rust)state[changed*record.stride+46]=i;
      changed++;
    }
    entry.elements=elements;entry.worldElements=worldElements;entry.localWrite=automatic;
    entry.worldWrite=worldWrite;entry.dirtyWrite=update;entry.offset=offset;
    return true;
  }
  // Only reuse record storage. Traversal and prepare refill every field from
  // the current tree, even when the numeric workspace still matches.
  const tree=hierarchy(record,owner,children,methodName,start,end,partial,partial?prepare:null,methods,admission,
    partial?undefined:previous?.entries);
  if(!tree || tree.entries.length<2)return null;
  // Another owner's traversal used private entries up to here. Reserving
  // shared rows can overwrite cached inputs even if a later guard refuses.
  record.cachedBatch=null;record.cacheOwner=null;
  const entries=tree.entries,count=entries.length;
  if(partial && allAutomatic && pivotFree && record.kernel?.runAutomatic){
    // A source callback bounds this span, but all its rows still overwrite
    // both matrices. Pack directly from the checked rows and discard them
    // after publication, without copying a full workspace across the boundary.
    state.length=count*record.stride;
  }else if(partial){
    const total=count*record.stride;
    workspace=record.kernel?.reserveF64(total,16);
    if(workspace){
      const dst=workspace.views[0];
      for(let i=0;i<total;i++)dst[i]=state[i];
      state=dst;
    }else{
      state.length=total;
      state=new F64(state);
    }
  }else{
    workspace=record.kernel?.reserveF64(count*record.stride,16);
    state=workspace?workspace.views[0]:new F64(count*record.stride);
    canReuse=!!workspace && workspace===previous?.workspace;
  }
  const parentState=workspace?workspace.views[1]:new F64(16);
  for(let i=0;i<16;i++){
    if(canReuse){
      if(sameNumber(parentState[i],parent[i]))continue;
      canReuse=false;
    }
    parentState[i]=parent[i];
  }
  if(!partial)for(let i=0;i<count;i++)if(!prepare(entries[i],i,entries))return null;
  // A manual flag anywhere selects the original dense force propagation.
  // Each changed Rust row needs at most one additional parent row, except
  // the first. Keep the original dense transaction for busy frames.
  const sparse=canReuse && allAutomatic && changed<count && (!record.kernel.rust || changed*2<=count);
  return {workspace,state,parent:parentState,entries,count:sparse?changed:count,end:tree.end,
    force:force===true?1:0,allAutomatic,pivotFree,sparse};
}
function kernel(record){
  if(!record.attempted){
    record.attempted=true;
    try{
      const binary=apply(decode,host,[record.base64]),bytes=new U8(binary.length);
      for(let i=0;i<binary.length;i++)bytes[i]=apply(charCode,binary,[i]);
      record.kernel=instantiateNumericKernel(bytes,{residentF64:true});
    }catch{record.failure='TRANSFORM_BATCH_INITIALIZATION';}
    record.base64=null;
  }
  return record.kernel;
}
function transaction(owner,children,force,token,methodName,start,end,partial){
  if(apply(mapGet,objects,[owner])===undefined || !apply(weakHas,arrays,[children]) || (!partial && data(children,'length')===0))return 0;
  let stats=apply(mapGet,statistics,[owner]);
  if(!stats){stats={__proto__:null,wasmCalls:0,objects:0,fallbackCalls:0,lastFailure:null};apply(mapSet,statistics,[owner,stats]);}
  const fallback=reason=>{
    // The whole-loop attempt already records selection of the retained loop.
    // A failed span neither replays earlier spans nor creates another call.
    if(!partial)stats.fallbackCalls++;
    stats.lastFailure=reason;
    return reason==='TRANSFORM_BATCH_GUARD'?0:-1;
  };
  const record=apply(mapGet,dispatches,[token]);
  if(!record || !matrixNumericPlatformIntact() ||
    (methodName!=='updateMatrixWorld' && methodName!=='updateWorldMatrix'))return fallback('TRANSFORM_BATCH_PLATFORM');
  // Adopt only the exact checked row contract. The existing source guards and
  // publication logic still own every observable property and callback boundary.
  if(rustTransformBatch && record.stride===51 && !record.kernel?.rust){
    record.kernel=rustKernel(record);record.attempted=true;
    record.cachedBatch=null;record.cacheOwner=null;
  }
  // Reusing the same owner's entries can put live objects back in them
  // before traversal finishes. Detach those immediately. An unrelated
  // one-child update (e.g. a camera light) touches neither entries nor rows.
  const cached=record.cacheOwner===stats?record.cachedBatch:null;
  // A whole-tree probe can still stop at the camera before reaching
  // prepare(). Keep the last span available for its own source index.
  const spanStart=partial?start:null;
  const previous=cached?.spanStart===spanStart && (!partial || cached.end<=end)?cached:null;
  if(previous){record.cachedBatch=null;record.cacheOwner=null;}
  let prepared,runtime,rustRows,compact=false,basisOnly=false;
  try{
    // If the prior prefix still ends at a source-only child, avoid building
    // and throwing away every preceding row in a whole-tree probe.
    if(!partial && cached?.spanStart===0 && cached.end<data(children,'length')){
      const next=data(children,cached.end);
      if(apply(mapGet,objects,[next])===undefined ||
        !method(next,methodName,record.classes.Object3D[methodName],nodeKinds,new WeakMapType()))
        return fallback('TRANSFORM_BATCH_GUARD');
    }
    // The old end is only a proposed batch boundary. Prove the entire
    // current interval, including the live parent, before doing any writes.
    // A new hook or alias retries normal prefix discovery from this index.
    if(partial && previous)
      prepared=input(record,owner,children,force,methodName,start,previous.end,false,previous);
    if(!prepared)prepared=input(record,owner,children,force,methodName,start,end,partial,partial?null:previous);
    if(!prepared)return fallback('TRANSFORM_BATCH_GUARD');
    const initialized=record.attempted;
    runtime=kernel(record);if(!runtime)return fallback(record.failure);
    // No source snapshots survive potentially reentrant native initialization.
    if(!initialized && !matrixNumericPlatformIntact())return fallback('TRANSFORM_BATCH_PLATFORM');
    if(!initialized && !(prepared=input(record,owner,children,force,methodName,start,end,partial,null)))return fallback('TRANSFORM_BATCH_GUARD');
    if(prepared.count){
      if(runtime.rust && prepared.sparse)({rustRows,compact,basisOnly}=runtime.runSparse(prepared));
      else if(runtime.rust && runtime.runAutomatic && prepared.allAutomatic && prepared.pivotFree){
        basisOnly=runtime.runAutomatic(prepared);compact=true;
      }
      else if(prepared.workspace)prepared.workspace.run(prepared.count,prepared.force,prepared.sparse?1:0);
      else runtime.run(prepared.state,prepared.parent,prepared.count,prepared.force,0);
    }
  }catch{return fallback(runtime?.diagnostics?.lastGuardFailure??'TRANSFORM_BATCH_EXECUTION');}
  // Matrix destinations are disjoint, and all writes target writable own
  // data properties. Publish only fields the source writes.
  let repaired=0;
  for(let i=0;i<prepared.entries.length;i++){
    const entry=prepared.entries[i],{child,elements,worldElements,offset}=entry;
    // Never keep the scene or its public arrays alive through the dispatch.
    entry.child=entry.elements=entry.worldElements=null;
    if(prepared.sparse && entry.reuse){
      if(entry.localRepairs || entry.worldRepairs)for(let j=0;j<16;j++){
        if(entry.localRepairs & (1<<j)){elements[j]=prepared.state[offset+13+j];repaired++;}
        if(entry.worldRepairs & (1<<j)){worldElements[j]=prepared.state[entry.worldOffset+j];repaired++;}
      }
      if(child.matrixWorldNeedsUpdate)child.matrixWorldNeedsUpdate=false;
      continue;
    }
    if(!compact)entry.worldOffset=offset+29;
    if(entry.localWrite)for(let j=0;j<16;j++)elements[j]=prepared.state[offset+13+j];
    if(entry.worldWrite)for(let row=0;row<4;row++)for(let column=0;column<4;column++){
      const j=row+column*4;worldElements[j]=prepared.state[entry.worldOffset+j];
    }
    if(entry.dirtyWrite)child.matrixWorldNeedsUpdate=false;
  }
  if(!prepared.count)stats.reusedCalls=(stats.reusedCalls??0)+1;
  else{stats.wasmCalls++;stats.objects+=prepared.count;}
  if(!prepared.count || repaired)stats.repairedMatrixCells=(stats.repairedMatrixCells??0)+repaired;
  if(prepared.count && runtime.rust){
      stats.rustWasmCalls=(stats.rustWasmCalls??0)+1;
      stats.rustObjects=(stats.rustObjects??0)+prepared.count;
      if(compact)stats.rustAutomaticObjects=(stats.rustAutomaticObjects??0)+prepared.count;
      if(basisOnly)stats.rustIdentityBasisObjects=(stats.rustIdentityBasisObjects??0)+prepared.count;
      if(rustRows>prepared.count)stats.rustParentRows=(stats.rustParentRows??0)+rustRows-prepared.count;
      stats.implementationOwner='rust-wasm-f3d-scene';
  }
  if(prepared.allAutomatic && (partial || prepared.workspace)){
    // Compact Rust spans can publish without a resident workspace. Keep
    // just their bounds, never the temporary array used around a callback.
    record.cachedBatch={spanStart,end:prepared.end,workspace:prepared.workspace,
      entries:prepared.workspace?prepared.entries:undefined};
    record.cacheOwner=stats;
  }
  stats.lastFailure=null;
  return partial?prepared.end-start:1;
}
/** 1 publishes the batch, 0 permits smaller spans, -1 keeps the source loop. */
export function tryTransformBatch(owner,children,force,token,methodName='updateMatrixWorld'){
  return transaction(owner,children,force,token,methodName,0,undefined,false);
}
/** Number of complete source siblings committed; zero retains this child, and
 * -1 keeps the remainder of this source loop after a runtime/platform failure. */
export function tryTransformBatchSpan(owner,children,force,token,methodName,start,end){
  return transaction(owner,children,force,token,methodName,start,end,true);
}
export function transformBatchDiagnostics(object){
  return freeze({...apply(mapGet,statistics,[object])??{wasmCalls:0,objects:0,fallbackCalls:0,lastFailure:null}});
}
