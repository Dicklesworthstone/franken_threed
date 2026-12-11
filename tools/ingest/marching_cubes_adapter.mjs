/**
 * Compiler-owned bridge for the source-verified MarchingCubes addon. Construct
 * genuine retained objects and keep every original export, prototype and field.
 * Instrument numeric loops; original method identities, field setup and update
 * publication stay in place. Other addon methods remain entirely retained.
 *
 * Registration is emitted INSIDE verified base EventDispatcher/Color constructors
 * where `this` is freshly allocated, never an arbitrary caller-owned object.
 * Unknown owners/materials, including proxies around known objects, take the
 * original path without property inspection. Bootstrap trusted platform APIs.
 */
import {instantiateNumericKernel,isolatedNumericF32View,numericF32Window,numericArrayIterationIntact,tryZeroNumericF32Ranges} from './numeric_kernel_runtime.mjs';
import {registerNumericObject,isNumericObject} from './numeric_objects.mjs';
import {matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
const apply=Reflect.apply, descriptor=Object.getOwnPropertyDescriptor, hasOwn=Object.hasOwn;
const prototype=Object.getPrototypeOf,setHas=WeakSet.prototype.has,setAdd=WeakSet.prototype.add;
const materialPrototypes=new WeakSet();
// The primordial object is an ordinary identity, not an application's chain.
// Inspect its live flatShading descriptor too; inherited getters must retain JS.
apply(setAdd,materialPrototypes,[Object.prototype]);
const isInteger=Number.isInteger, U8=Uint8Array, decode=globalThis.atob, charCodeAt=String.prototype.charCodeAt;
const F32=Float32Array,empty=new F32(0);
// The polygonizer never reads these attributes. It writes every component
// of each emitted vertex and returns the vertex count. Disabled attributes
// receive empty views; cache and edge lists keep their full input histories.
const vertexWidths=Object.freeze({position:3,normal:3,uv:2,color:3});
// Do not invoke replacement platform getters/constructors during admission.
const data=(object,key)=>object && descriptor(object,key)?.value;
const wasm=data(globalThis,'WebAssembly');
const moduleType=data(wasm,'Module'),instanceType=data(wasm,'Instance'),memoryType=data(wasm,'Memory');
const memoryPrototype=memoryType?.prototype;
const moduleMethods=['customSections','imports','exports'].map(key=>[key,data(moduleType,key)]);
const grow=data(memoryPrototype,'grow'),bufferGetter=memoryPrototype && descriptor(memoryPrototype,'buffer')?.get;
function platformIntact() {
  if (!wasm || data(globalThis,'WebAssembly')!==wasm || data(wasm,'Module')!==moduleType ||
      data(wasm,'Instance')!==instanceType || data(wasm,'Memory')!==memoryType ||
      data(memoryType,'prototype')!==memoryPrototype || data(memoryPrototype,'grow')!==grow ||
      descriptor(memoryPrototype,'buffer')?.get!==bufferGetter) return false;
  for (let i=0;i<moduleMethods.length;i++) {
    const [key,value]=moduleMethods[i];if (data(moduleType,key)!==value) return false;
  }
  return true;
}
const objects={has:isNumericObject},dispatches=new WeakMap(),updates=new WeakMap(),fieldUpdates=new WeakMap();
const ballOwners=new WeakMap(),ballColors=new WeakMap(),ballManagements=new WeakMap(),ballRecipes=new WeakMap(),ballArrays=new WeakSet(),ballUpdates=new WeakMap();
const F64=Float64Array,functionPrototype=Function.prototype,objectPrototype=Object.prototype;
const typedPrototype=prototype(F32.prototype),typedLength=descriptor(typedPrototype,'length').get;
const typedSet=typedPrototype.set;
let rustMarchingCubesField=null;
const functionSource=Function.prototype.toString,instanceCheck=data(functionPrototype,Symbol.hasInstance);
const mathObject=data(globalThis,'Math'),ballMath=new Map();
for(const name of ['abs','acos','asin','atan','atan2','ceil','cos','exp','floor','log','max','min','pow','round','sign','sin','sqrt','tan','trunc']) {
  const fn=data(mathObject,name);
  ballMath.set(name,typeof fn==='function'&&apply(functionSource,fn,[])===`function ${name}() { [native code] }`?fn:null);
}
const own=(object,key)=>{
  const d=descriptor(object,key);
  return d && hasOwn(d,'value') ? d : null;
};
const names=['size','size2','size3','halfsize','delta','yd','zd','isolation','field','normal_cache',
  'palette','positionArray','normalArray','material','geometry','enableUvs','enableColors','count'];

/** Called only by verified base constructors (EventDispatcher/Color) with fresh `this`. */
export function registerMarchingCubesObject(object) { registerNumericObject(object); }

/** Emitted in static blocks of exact source class definitions. Their freshly
 * created prototype is ordinary; callers never nominate a prototype by name. */
export function registerMarchingCubesMaterialPrototype(object) { apply(setAdd,materialPrototypes,[object]); }

/** Strict-true source semantics, including an absent inherited property.
 * The instance witness permits its own descriptor/prototype access. Every next
 * prototype must have its own compiler witness BEFORE it is inspected, so a
 * reparented unknown object or Proxy retains the source without extra traps. */
function flatShading(material) {
  if(!objects.has(material))return null;
  let current=material;
  while(current!==null) {
    const d=descriptor(current,'flatShading');
    if(d)return hasOwn(d,'value')?{flat:d.value===true?1:0}:null;
    current=prototype(current);
    if(current!==null && !apply(setHas,materialPrototypes,[current]))return null;
  }
  return {flat:0};
}

/** No binary decoding or Wasm allocation until the first admitted update. */
export function createMarchingCubesDispatch(base64,edgeTable,triTable,maxMemoryPages=0) {
  if (typeof base64!=='string' || base64.length>1024*1024) throw new TypeError('Expected bounded compiled Wasm');
  const token=Object.freeze({});
  dispatches.set(token,{base64,edgeTable,triTable,byteBudget:maxMemoryPages*65536,resultPrefixWidths:vertexWidths,attempted:false,kernel:null,initializationFailure:null});
  return token;
}
function kernelFor(record) {
  if (!record.attempted) {
    record.attempted=true;
    try {
      const binary=apply(decode,globalThis,[record.base64]),bytes=new U8(binary.length);
      for (let k=0;k<binary.length;k++) bytes[k]=apply(charCodeAt,binary,[k]);
      // Independent storage is essential: do NOT enable preserveAliasing.
      record.kernel=instantiateNumericKernel(bytes,{resolveMath:record.resolveMath??null,
        resultPrefixWidths:record.resultPrefixWidths??null,fitResultPrefixes:record.resultPrefixWidths===vertexWidths});
    } catch {
      // Host policy may throw arbitrary values with effectful accessors.
      record.initializationFailure='MARCHING_CUBES_INITIALIZATION';
    }
    record.base64=null;
  }
  return record.kernel;
}
function snapshot(object) {
  const values={};
  for (const key of names) {
    const d=own(object,key);
    if (!d || (key==='count' && !d.writable)) return null;
    values[key]=d.value;
  }
  const s=values.size;
  if (!isInteger(s) || s<1 || s>256 || values.size2!==s*s || values.size3!==s*s*s ||
      values.halfsize!==s/2 || values.delta!==2/s || values.yd!==s || values.zd!==s*s ||
      typeof values.isolation!=='number' || typeof values.enableUvs!=='boolean' || typeof values.enableColors!=='boolean') return null;
  // WeakSet.has never invokes a Proxy's traps. Only a compiler registration of
  // the real constructed identity authorizes own-descriptor inspection.
  const shading=flatShading(values.material);
  if (!shading) return null;
  let uvs=null,colors=null;
  if (values.enableUvs) {const d=own(object,'uvArray');if (!d) return null;uvs=d.value;}
  if (values.enableColors) {const d=own(object,'colorArray');if (!d) return null;colors=d.value;}
  return {values,uvs:uvs??empty,colors:colors??empty,flat:shading.flat};
}

// For the non-colored mesh, no triangle reads clist. Its twelve final RGB
// triples still matter if an application later edits the exported lookup
// tables or switches materials. Endpoints fit exactly in f32 for size <= 256.
function deferredColorEdges(record,input,edgePositions,edgeNormals,edgeColors) {
  const v=input.values;
  if(v.enableColors)return null;
  const others=[edgeColors,v.field,v.normal_cache,v.positionArray,v.normalArray,input.uvs,
    edgePositions,edgeNormals,record.edgeTable,record.triTable];
  if(!isolatedNumericF32View(v.palette,v.size3*3,others))return null;
  others[0]=v.palette;
  if(!isolatedNumericF32View(edgeColors,36,others))return null;
  const edges=record.colorEndpoints??=new F32(36);
  for(let i=0;i<36;i+=3)edges[i]=-1;
  return edges;
}

function publishEdgeColors(edges,field,palette,isolation,colors) {
  for(let at=0;at<36;at+=3) {
    const a=edges[at],b=edges[at+1];
    if(a<0)continue;
    const mu=(isolation-field[a])/(field[b]-field[a]);
    for(let i=0;i<3;i++) {
      const first=palette[a*3+i],second=palette[b*3+i];
      colors[at+i]=first+(second-first)*mu;
    }
  }
}

// If the mandatory dense inputs alone exceed the Wasm budget, try the
// reset-cache case. Any nonzero or NaN X sentinel retains the original cache
// path. Untouched Y/Z values and caller-owned tails must remain bit-identical.
function compactNormalCache(record,input,edges,edgePositions,edgeNormals,edgeColors) {
  const v=input.values,points=v.size3;
  const inputBytes=points*(edges?4:16);
  if(!record.byteBudget || inputBytes+points*12<=record.byteBudget || inputBytes>=record.byteBudget)return null;
  const others=[v.normal_cache,v.palette,v.positionArray,v.normalArray,input.uvs,input.colors,
    edgePositions,edgeNormals,edgeColors,record.edgeTable,record.triTable];
  if(!isolatedNumericF32View(v.field,points,others))return null;
  others[0]=v.field;
  if(!isolatedNumericF32View(v.normal_cache,points*3,others))return null;
  for(let i=0;i<points*3;i+=3)if(v.normal_cache[i]!==0)return null;
  // Each 16-bit integer is exactly representable in the existing Float32 ABI.
  // Fresh zero bits refer to this invocation only, including after a trap.
  return new F32(6+((points+15)>>>4));
}

function publishNormalCache(touches,v) {
  const {field,normal_cache,yd,zd}=v;
  const end=6+((v.size3+15)>>>4);
  for(let word=6;word<end;word++){
    let bits=touches[word],point=(word-6)*16;
    while(bits){
      if(bits&1){
        const at=point*3;
        normal_cache[at]=field[point-1]-field[point+1];
        normal_cache[at+1]=field[point-yd]-field[point+yd];
        normal_cache[at+2]=field[point-zd]-field[point+zd];
      }
      bits>>>=1;
      point++;
    }
  }
}

/**
 * Compiler-emitted branch at the start of the original update function. False
 * means execute its retained numeric body once; true skips only that body.
 * The original geometry/attribute/warning tail ALWAYS runs in the source method,
 * outside this helper's exception handling. Its identity/name/length are not
 * replaced, and it retains the construction geometry and maxPolyCount closure.
 */
export function tryMarchingCubesUpdate(receiver,object,token,edgePositions,edgeNormals,edgeColors) {
  let stats=updates.get(object);
  if (!stats) {stats={wasmCalls:0,fallbackCalls:0,lastFailure:null,token:null};updates.set(object,stats);}
  stats.token=token;
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  // No inspection of a borrowed/proxied receiver: preserve original this/scope.
  if (receiver!==object || !objects.has(object)) return fallback('MARCHING_CUBES_RECEIVER');
  const record=dispatches.get(token);
  if (!record) return fallback('MARCHING_CUBES_UNREGISTERED');
  if (!snapshot(object)) return fallback('MARCHING_CUBES_OBJECT_GUARD');
  if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
  const kernel=kernelFor(record);
  if (!kernel) return fallback(record.initializationFailure);
  // Initialization can encounter host policy hooks. Re-read admitted data.
  const input=snapshot(object);
  if (!input) return fallback('MARCHING_CUBES_OBJECT_GUARD');
  const v=input.values;
  let count,edges,compact;
  try {
    edges=deferredColorEdges(record,input,edgePositions,edgeNormals,edgeColors);
    compact=compactNormalCache(record,input,edges,edgePositions,edgeNormals,edgeColors);
    count=kernel.run(v.field,compact??v.normal_cache,edges?empty:v.palette,v.positionArray,v.normalArray,input.uvs,input.colors,
      edgePositions,edgeNormals,edges??edgeColors,record.edgeTable,record.triTable,
      v.size,v.size2,v.halfsize,v.delta,v.yd,v.zd,v.isolation,
      compact?input.flat+2:input.flat,v.enableUvs ? 1 : 0,edges ? -1 : v.enableColors ? 1 : 0);
  } catch {return fallback(kernel.diagnostics.lastGuardFailure ?? 'MARCHING_CUBES_EXECUTION');}
  // Own writable data count was guarded. No caller code has run since the last
  // snapshot. This is after native output publication: no fallback below here.
  if(compact)publishNormalCache(compact,v);
  if(edges)publishEdgeColors(edges,v.field,v.palette,v.isolation,edgeColors);
  object.count=count;
  stats.wasmCalls++;stats.lastFailure=null;
  return true;
}

/** Opt-in diagnostics; the generated Three module gains no new public exports. */
export function marchingCubesDiagnostics(object) {
  const stats=updates.get(object),fieldKernels=fieldDiagnostics(object),ballLoops=ballDiagnostics(object);
  if (!stats) return Object.freeze({wasmCalls:0,fallbackCalls:0,lastFailure:null,initialized:false,kernel:null,fieldKernels,ballLoops});
  const dispatch=dispatches.get(stats.token);
  return Object.freeze({wasmCalls:stats.wasmCalls,fallbackCalls:stats.fallbackCalls,lastFailure:stats.lastFailure,
    initialized:dispatch?.attempted??false,kernel:dispatch?.kernel?.diagnostics??null,fieldKernels,ballLoops});
}

/** Emitted around the pinned ColorManagement literal before its initialization
 * can invoke imported code. Only this freshly allocated identity authorizes
 * inspecting the resolved dependency, including through source re-exports. */
export function registerMarchingCubesBallManagement(management) {
  ballManagements.set(management,{convert:data(management,'convert'),toWorking:data(management,'colorSpaceToWorking')});
  return management;
}
/** Resolve the actual live import only when the application calls addBall.
 * Reading it at class evaluation would introduce a new TDZ failure in a cycle.
 * The emitted resolver contains only that lexical read, never an application call. */
export function registerMarchingCubesBallColorClass(Class,resolveManagement) {
  const proto=data(Class,'prototype');
  ballColors.set(Class,{Class,proto,resolveManagement,set:data(proto,'set'),setRGB:data(proto,'setRGB')});
}
export function attachMarchingCubesBallBatch(token,base64,resolveMath,maxMemoryPages=2048,maxIterations=100000000) {
  const record=dispatches.get(token);
  if(record)record.balls={base64,resolveMath,byteBudget:maxMemoryPages*65536,maxIterations,
    attempted:false,kernel:null,initializationFailure:null};
}
/** Compiler-private connection to the already initialized application runtime.
 * Importing CPU-only applications does not start or duplicate that runtime. */
export function installRustMarchingCubesField(wasm) {
  const entry=wasm?.f3d_marching_cubes_field;
  if(typeof entry!=='function')return false;
  if(rustMarchingCubesField && rustMarchingCubesField!==entry)
    throw new Error('MARCHING_CUBES_RUNTIME: one application runtime must own field execution');
  rustMarchingCubesField=entry;
  return true;
}
/** Invoked at allocation of the verified function, BEFORE assignment to the
 * public property. A prototype setter cannot nominate its own replacement. */
export function registerMarchingCubesBallOwner(object,token,Color,name,method) {
  if(objects.has(object)){
    if(name==='addBall')ballOwners.set(object,{record:dispatches.get(token),Color,method,planes:new Map()});
    else ballOwners.get(object)?.planes.set(name,method);
  }
  return method;
}
export function registerMarchingCubesBallArray(array) {apply(setAdd,ballArrays,[array]);return array;}
export function createMarchingCubesBallRecipe(prepare,scalarCount,countIndex,math,condition,planes=[]) {
  const token=Object.freeze({});ballRecipes.set(token,{prepare,scalarCount,countIndex,math,condition,planes});return token;
}
function ballPlatform(recipe) {
  if(!numericArrayIterationIntact()||!platformIntact()||data(globalThis,'Math')!==mathObject)return false;
  for(const name of ['sign','abs','sqrt','floor',...recipe.math])
    if(!ballMath.get(name)||data(mathObject,name)!==ballMath.get(name))return false;
  return true;
}
function ballColorIntact(record) {
  if(!record)return false;
  const {Class,proto}=record;
  let management;
  try{management=record.resolveManagement();}catch{return false;}
  const source=ballManagements.get(management);
  // No property/prototype inspection of a redirected object or Proxy, even
  // when its underlying source module was otherwise recognized.
  if(!source)return false;
  if(data(Class,'prototype')!==proto||prototype(Class)!==functionPrototype||prototype(proto)!==objectPrototype||
    descriptor(Class,Symbol.hasInstance)||data(functionPrototype,Symbol.hasInstance)!==instanceCheck||
    data(proto,'set')!==record.set||data(proto,'setRGB')!==record.setRGB||
    data(management,'convert')!==source.convert||data(management,'colorSpaceToWorking')!==source.toWorking||
    !own(management,'workingColorSpace')||!own(management,'enabled'))return false;
  // Fresh Color assignments must neither call inherited setters nor throw on
  // a nonwritable inherited slot. The two inspected prototypes are witnessed.
  for(const key of ['r','g','b','isColor'])for(const owner of [proto,objectPrototype]) {
    const d=descriptor(owner,key);if(d&&(!hasOwn(d,'value')||!d.writable))return false;
  }
  return true;
}
const planeMethods=['addPlaneX','addPlaneY','addPlaneZ'];
function ballInput(owner,object,palette,planes,planeCount) {
  if(data(object,'addBall')!==owner.method)return null;
  const color=ballColors.get(owner.Color);
  if(!ballColorIntact(color))return null;
  const size=data(object,'size'),size2=data(object,'size2');
  if(!isInteger(size)||size<1||size>256||size2!==size*size)return null;
  if(planeCount){
    if(data(object,'yd')!==size||data(object,'zd')!==size2)return null;
    for(let i=0;i<planeCount*3;i+=3){
      const name=planeMethods[planes[i]],method=owner.planes.get(name);
      if(!method||data(object,name)!==method)return null;
    }
  }
  const field=own(object,'field'),values=own(object,'palette');
  if(!field||!values)return null;
  let colors=empty,colorCount=0;
  if(palette!==null) {
    if(!apply(setHas,ballArrays,[palette]))return null;
    const length=data(palette,'length');if(!isInteger(length)||length<1||length>4096)return null;
    colorCount=length;
    colors=new F64(length*3);
    for(let i=0;i<length;i++) {
      const value=data(palette,i);
      if(!objects.has(value)||prototype(value)!==color.proto)return null;
      for(let k=0;k<3;k++) {
        const component=own(value,['r','g','b'][k]);
        if(!component||typeof component.value!=='number')return null;
        colors[i*3+k]=component.value;
      }
    }
  }
  return {field:field.value,palette:values.value,size,size2,colors,colorCount};
}
// Each addBall only visits slices in its source-clamped [min_z, max_z).
// Use the union of those slabs as the copy window. Planes never read colors.
// Any active plane keeps the field origin at zero for its source indices.
function ballWindows(input, balls, count, planes, planeCount) {
  const {size,size2}=input;
  const abs=ballMath.get('abs'),sqrt=ballMath.get('sqrt'),floor=ballMath.get('floor');
  let first=size,last=0;
  for(let i=0;i<count*8;i+=8){
    const radius=size*sqrt(abs(balls[i+3])/balls[i+4]),z=balls[i+2]*size;
    const lo=floor(z-radius),hi=floor(z+radius);
    const start=lo<1?1:lo,end=hi>size-1?size-1:hi;
    if(start<end){
      if(start<first)first=start;
      if(end>last)last=end;
    }
  }
  if(last===0)first=0;
  const paletteBase=3*first*size2,fieldBase=planeCount?0:first*size2;
  let fieldEnd=last;
  for(let i=0;i<planeCount*3;i+=3){
    if(planes[i]!==2){fieldEnd=size;break;}
    // The Z-plane visits every integer slice below dist, capped at size.
    const dist=size*sqrt(planes[i+1]/planes[i+2]);
    if(dist>fieldEnd)fieldEnd=dist>=size?size:-floor(-dist);
  }
  return {
    field:numericF32Window(input.field,fieldBase,fieldEnd*size2),
    palette:numericF32Window(input.palette,paletteBase,3*last*size2),
    fieldBase,paletteBase
  };
}
function runRustBallField(record,input,windows,balls,planes) {
  const {field,palette,fieldBase,paletteBase}=windows;
  // These private subviews have already passed native-slot checks for fixed,
  // unshared, non-subclass storage. Preserve the existing independent-window
  // contract, including disjoint windows in the same backing allocation.
  if(field.buffer===palette.buffer && field.byteOffset<palette.byteOffset+palette.byteLength &&
    palette.byteOffset<field.byteOffset+field.byteLength)throw new Error('MARCHING_CUBES_FIELD_ALIAS');
  const elements=field.length+palette.length;
  // Owned Vec inputs plus concatenated output can coexist during allocation.
  // Charge that transient transport, not just the final output byte length.
  const bytes=elements*8+balls.byteLength+planes.byteLength+256;
  if(!isInteger(record.byteBudget)||bytes>record.byteBudget ||
    !isInteger(record.maxIterations)||record.maxIterations<1||record.maxIterations>1000000000)
    throw new Error('MARCHING_CUBES_FIELD_BUDGET');
  const result=apply(rustMarchingCubesField,undefined,[field,palette,input.size,balls,planes,
    fieldBase,paletteBase,record.maxIterations]);
  // wasm-bindgen returns owned storage. Check both destinations before the
  // first public write; malformed output or a thrown Rust error replays source.
  if(apply(typedLength,result,[])!==elements ||
    !isolatedNumericF32View(result,elements,[input.field,input.palette,balls,planes]))
    throw new Error('MARCHING_CUBES_FIELD_OUTPUT');
  const output=numericF32Window(result,0,elements);
  const source=new U8(output.buffer,output.byteOffset,output.byteLength);
  const fieldBytes=new U8(field.buffer,field.byteOffset,field.byteLength);
  const paletteBytes=new U8(palette.buffer,palette.byteOffset,palette.byteLength);
  const fieldSource=new U8(source.buffer,source.byteOffset,fieldBytes.length);
  const paletteSource=new U8(source.buffer,source.byteOffset+fieldBytes.length,paletteBytes.length);
  // Byte copies preserve untouched NaN payloads and signed zero inside the
  // copied slabs. No setter, iterator, species or application callback runs.
  apply(typedSet,fieldBytes,[fieldSource]);
  apply(typedSet,paletteBytes,[paletteSource]);
}
/** Every preparation expression is compiler-checked scalar arithmetic over
 * numeric lexical captures and intact native Math. No field read, callback,
 * getter or application helper can observe the deferred per-ball writes. */
export function tryMarchingCubesBallLoop(token,object,values,palette) {
  const recipe=ballRecipes.get(token),owner=ballOwners.get(object);
  if(!recipe||!owner?.record?.balls)return false;
  let stats=ballUpdates.get(object);
  if(!stats){stats={wasmCalls:0,balls:0,planes:0,rustWasmCalls:0,rustBalls:0,rustPlanes:0,fallbackCalls:0,lastFailure:null};ballUpdates.set(object,stats);}
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  const flagStart=recipe.scalarCount+(recipe.condition?1:0);
  if(values.length!==flagStart+recipe.planes.length)return fallback('MARCHING_CUBES_BALL_CAPTURE');
  for(let i=0;i<recipe.scalarCount;i++)if(typeof values[i]!=='number')return fallback('MARCHING_CUBES_BALL_CAPTURE');
  if(recipe.condition&&typeof values[recipe.scalarCount]!=='boolean')return fallback('MARCHING_CUBES_BALL_CAPTURE');
  const count=values[recipe.countIndex];
  if(!isInteger(count)||count<0||count>4096)return fallback('MARCHING_CUBES_BALL_COUNT');
  let planeCount=0;
  for(let i=0;i<recipe.planes.length;i++){
    const flag=values[flagStart+i];
    if(typeof flag!=='boolean')return fallback('MARCHING_CUBES_PLANE_CAPTURE');
    if(flag)planeCount++;
  }
  if(count===0)return planeCount?fallback('MARCHING_CUBES_EMPTY_BALL_LOOP'):true;
  const record=owner.record.balls,rust=rustMarchingCubesField!==null;let kernel,input;
  try {
    if(!ballPlatform(recipe))return fallback('MARCHING_CUBES_BALL_PLATFORM');
    if(rust&&!matrixNumericPlatformIntact())return fallback('MARCHING_CUBES_BALL_PLATFORM');
    const planes=new F64(planeCount*3);
    let p=0;
    for(let i=0;i<recipe.planes.length;i++)if(values[flagStart+i]){
      const plane=recipe.planes[i];
      planes[p++]=plane[0];planes[p++]=plane[1];planes[p++]=plane[2];
    }
    input=ballInput(owner,object,palette,planes,planeCount);if(!input)return fallback('MARCHING_CUBES_BALL_GUARD');
    if(!rust) {
      const initialized=record.attempted;
      kernel=kernelFor(record);if(!kernel)return fallback(record.initializationFailure);
      if(!ballPlatform(recipe))return fallback('MARCHING_CUBES_BALL_PLATFORM');
      if(!initialized&&!(input=ballInput(owner,object,palette,planes,planeCount)))return fallback('MARCHING_CUBES_BALL_GUARD');
    }
    const balls=new F64(count*8);
    if(!recipe.prepare(balls,values,input.colors,input.colorCount))return fallback('MARCHING_CUBES_BALL_PREPARATION');
    const windows=ballWindows(input,balls,count,planes,planeCount);
    if(rust)runRustBallField(record,input,windows,balls,planes);
    else kernel.run(windows.field,windows.palette,input.size,input.size2,balls,count,planes,windows.fieldBase,windows.paletteBase);
  }catch{return fallback(kernel?.diagnostics.lastGuardFailure??'MARCHING_CUBES_BALL_EXECUTION');}
  // Publication is complete; no fallback or source callbacks occur below.
  stats.wasmCalls++;stats.balls+=count;stats.planes+=planeCount;stats.lastFailure=null;
  if(rust){stats.rustWasmCalls++;stats.rustBalls+=count;stats.rustPlanes+=planeCount;}
  stats.implementationOwner=rust?'rust-wasm-f3d-scene':'source-derived-wasm';return true;
}
function ballDiagnostics(object) {
  return Object.freeze({...ballUpdates.get(object)??{wasmCalls:0,balls:0,planes:0,rustWasmCalls:0,rustBalls:0,rustPlanes:0,fallbackCalls:0,lastFailure:null},
    kernel:ballOwners.get(object)?.record?.balls?.kernel?.diagnostics??null});
}


/** Attach compiler-owned ABI recipes, never descriptors supplied by the app. */
export function attachMarchingCubesFields(token,specifications,resolveMath) {
  const dispatch=dispatches.get(token);
  if (!dispatch || dispatch.fields || !Array.isArray(specifications) || specifications.length>6 ||
      typeof resolveMath!=='function') throw new TypeError('Invalid marching-cubes field dispatch');
  const fields=new Map();
  for (const specification of specifications) {
    const {name,base64,parameters,locals}=specification;
    if (!['addBall','addPlaneX','addPlaneY','addPlaneZ','blur','reset'].includes(name) || fields.has(name) ||
        typeof base64!=='string' || base64.length>1024*1024 || !Array.isArray(parameters) ||
        parameters.length>64 || !Array.isArray(locals)) throw new TypeError('Invalid field kernel recipe');
    const bindings=parameters.map(parameter=>{
      if (!parameter || !['local','owner','color'].includes(parameter.kind) ||
          typeof parameter.name!=='string' || typeof parameter.property!=='string' ||
          !['f32[]','f64'].includes(parameter.type)) throw new TypeError('Invalid field parameter binding');
      const index=parameter.kind==='local'?locals.indexOf(parameter.property):-1;
      if (parameter.kind==='local' && index<0) throw new TypeError('Missing field local binding');
      return Object.freeze({...parameter,index});
    });
    fields.set(name,{base64,parameters:Object.freeze(bindings),localCount:locals.length,resultPrefixWidths:specification.resultPrefixWidths,
      color:bindings.some(p=>p.kind==='color'),resolveMath,resetIterationLimit:specification.resetIterationLimit,
      attempted:false,kernel:null,initializationFailure:null});
  }
  dispatch.fields=fields;
}

// The independently pinned reset has exactly these zero stores. Each cache
// entry's Y/Z lanes survive, as do all three views' unused tails. Inspect only
// own descriptors on the witnessed object before admitting direct publication.
function tryResetInPlace(object,limit) {
  const count=own(object,'size3')?.value;
  if(!isInteger(count)||count<0||!isInteger(limit)||count>limit)return false;
  return tryZeroNumericF32Ranges([
    {view:own(object,'normal_cache')?.value,count,stride:3},
    {view:own(object,'field')?.value,count,stride:1},
    {view:own(object,'palette')?.value,count:count*3,stride:1},
  ]);
}

function fieldInput(record,object,locals,color) {
  if (locals.length!==record.localCount || (record.color && !objects.has(color))) return null;
  const values=[];
  for (const parameter of record.parameters) {
    if (parameter.kind==='local') values.push(locals[parameter.index]);
    else {
      // Only genuine registered identities are inspected. Proxy wrappers never
      // pass the WeakSet check, even when their underlying Color is registered.
      const d=own(parameter.kind==='owner'?object:color,parameter.property);
      if (!d) return null;
      values.push(d.value);
    }
  }
  return values;
}

/**
 * Runs just the original method's lifted loop. Its scalar/color/slice prefix has
 * ALREADY executed once in source; refusal resumes that same invocation at its
 * original loop, not at the method entry. No callback, count or geometry write
 * is performed here. The shared host publishes all numerical writes or none.
 */
export function tryMarchingCubesField(receiver,object,token,name,locals,color) {
  let methods=fieldUpdates.get(object);
  if (!methods) {methods=new Map();fieldUpdates.set(object,methods);}
  let stats=methods.get(name);
  if (!stats) {stats={wasmCalls:0,fallbackCalls:0,lastFailure:null,token};methods.set(name,stats);}
  stats.token=token;
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  if (receiver!==object || !objects.has(object)) return fallback('MARCHING_CUBES_RECEIVER');
  const record=dispatches.get(token)?.fields?.get(name);
  if (!record) return fallback('MARCHING_CUBES_UNREGISTERED');
  if(name==='reset'&&tryResetInPlace(object,record.resetIterationLimit)){
    stats.inPlaceCalls=(stats.inPlaceCalls??0)+1;stats.lastFailure=null;return true;
  }
  if (!fieldInput(record,object,locals,color)) return fallback('MARCHING_CUBES_FIELD_GUARD');
  if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
  const kernel=kernelFor(record);
  if (!kernel) return fallback(record.initializationFailure);
  if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
  const values=fieldInput(record,object,locals,color);
  if (!values) return fallback('MARCHING_CUBES_FIELD_GUARD');
  try {kernel.run(...values);}
  catch {return fallback(kernel.diagnostics.lastGuardFailure??'MARCHING_CUBES_EXECUTION');}
  // Native output publication has completed. There is no source replay below.
  stats.wasmCalls++;stats.lastFailure=null;
  return true;
}

function fieldDiagnostics(object) {
  const report={};
  for (const [name,stats] of fieldUpdates.get(object)??[]) {
    const record=dispatches.get(stats.token)?.fields?.get(name);
    report[name]=Object.freeze({wasmCalls:stats.wasmCalls,inPlaceCalls:stats.inPlaceCalls??0,fallbackCalls:stats.fallbackCalls,
      lastFailure:stats.lastFailure,initialized:record?.attempted??false,kernel:record?.kernel?.diagnostics??null});
  }
  return Object.freeze(report);
}
