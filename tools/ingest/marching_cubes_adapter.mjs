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
import {instantiateNumericKernel,isNumericIntrinsic,isolatedNumericF32View,numericArrayWindow,numericF32Window,numericArrayIterationIntact,tryZeroNumericF32Ranges} from './numeric_kernel_runtime.mjs';
import {registerNumericObject,isNumericObject} from './numeric_objects.mjs';
import {matrixNumericPlatformIntact} from './matrix_multiply_adapter.mjs';
const apply=Reflect.apply, descriptor=Object.getOwnPropertyDescriptor, hasOwn=Object.hasOwn, create=Object.create;
const prototype=Object.getPrototypeOf,setHas=WeakSet.prototype.has,setAdd=WeakSet.prototype.add;
const materialPrototypes=new WeakSet();
// The primordial object is an ordinary identity, not an application's chain.
// Inspect its live flatShading descriptor too; inherited getters must retain JS.
apply(setAdd,materialPrototypes,[Object.prototype]);
const isInteger=Number.isInteger, U8=Uint8Array, decode=globalThis.atob, charCodeAt=String.prototype.charCodeAt;
const sliceString=String.prototype.slice;
const F32=Float32Array,empty=new F32(0);
const viewBytes=descriptor(prototype(F32.prototype),'byteLength').get;
const copyFloats=descriptor(prototype(F32.prototype),'set').value;
const I32=Int32Array,BufferType=ArrayBuffer,isView=ArrayBuffer.isView,noCells=new I32(0);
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
const arrayType=Array,arrayPush=data(arrayType.prototype,'push');
function platformIntact() {
  // Check before destructuring method pairs, reading the snapshot or packing
  // field arguments. None of those private arrays should reach caller hooks.
  if(data(globalThis,'Array')!==arrayType || !numericArrayIterationIntact() ||
     data(arrayType.prototype,'push')!==arrayPush)return false;
  if (!wasm || data(globalThis,'WebAssembly')!==wasm || data(wasm,'Module')!==moduleType ||
      data(wasm,'Instance')!==instanceType || data(wasm,'Memory')!==memoryType ||
      data(memoryType,'prototype')!==memoryPrototype || data(memoryPrototype,'grow')!==grow ||
      descriptor(memoryPrototype,'buffer')?.get!==bufferGetter) return false;
  for (let i=0;i<moduleMethods.length;i++) {
    const [key,value]=moduleMethods[i];if (data(moduleType,key)!==value) return false;
  }
  return true;
}
// Bind once at bootstrap. A later prototype hook must not see private records
// or run application code before a guard can return to the source method.
function privateMap() {
  const map=new WeakMap();
  return {get:map.get.bind(map),set:map.set.bind(map)};
}
const objects={has:isNumericObject},dispatches=privateMap(),updates=privateMap(),fieldUpdates=privateMap();
const ballOwners=privateMap(),ballColors=privateMap(),ballManagements=privateMap(),ballRecipes=privateMap(),ballArrays=new WeakSet(),ballUpdates=privateMap();
const F64=Float64Array,functionPrototype=Function.prototype,objectPrototype=Object.prototype;
const typedPrototype=prototype(F32.prototype),typedLength=descriptor(typedPrototype,'length').get;
const typedSet=typedPrototype.set,typedFill=data(typedPrototype,'fill');
let rustMarchingCubesField=null,rustMarchingCubesUpdate=null,rustMarchingCubesUpdateReset=null;
let recycleFieldReply=false,rustClearedField=null,rustBeginStep=null,rustBeginInto=null;
const instanceCheck=data(functionPrototype,Symbol.hasInstance);
const mathObject=data(globalThis,'Math'),ballMath=new Map();
const leadingZeros=data(mathObject,'clz32');
const canIndex=isNumericIntrinsic(leadingZeros,'clz32');
for(const name of ['abs','acos','asin','atan','atan2','ceil','cos','exp','floor','log','max','min','pow','round','sign','sin','sqrt','tan','trunc']) {
  const fn=data(mathObject,name);
  ballMath.set(name,isNumericIntrinsic(fn,name)?fn:null);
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

// Lazy scratch buffers and optional kernels must never come from application prototypes.
const assign=Object.assign;
function kernelRecord(properties) {
  return assign(create(null),{attempted:false,kernel:null,initializationFailure:null},properties);
}

/** No binary decoding or Wasm allocation until the first admitted update. */
export function createMarchingCubesDispatch(base64,edgeTable,triTable,maxMemoryPages=0,maxIterations=0) {
  if (typeof base64!=='string' || base64.length>1024*1024) throw new TypeError('Expected bounded compiled Wasm');
  const token=Object.freeze({});
  dispatches.set(token,kernelRecord({base64,edgeTable,triTable,maxIterations,byteBudget:maxMemoryPages*65536,
    surface:null,touches:null,resultPrefixWidths:vertexWidths}));
  return token;
}
function kernelFor(record) {
  if (!record.attempted) {
    record.attempted=true;
    try {
      // Generated Wasm has canonical padded Base64. Keep the first admitted
      // update synchronous and cap each temporary binary string at 65,535 bytes.
      const encoded=record.base64, n=encoded.length, step=4*21845;
      const padding=encoded[n-2]==='='?2:encoded[n-1]==='='?1:0;
      const bytes=new U8((n*3>>>2)-padding);
      let offset=0;
      for (let start=0;start<n;start+=step) {
        const binary=apply(decode,globalThis,[apply(sliceString,encoded,[start,start+step])]);
        for (let k=0;k<binary.length;k++) bytes[offset++]=apply(charCodeAt,binary,[k]);
      }
      if (offset!==bytes.length) throw new TypeError('Incomplete MarchingCubes Wasm');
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
  // Public fields are already own data properties. Mirroring them must never
  // consult an application setter on Object.prototype.
  const values=create(null);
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

function publishEdgeColors(edges,field,palette,isolation,colors,origin) {
  for(let at=0;at<36;at+=3) {
    if(edges[at]<0)continue;
    const a=edges[at]+origin,b=edges[at+1]+origin;
    const mu=(isolation-field[a])/(field[b]-field[a]);
    for(let i=0;i<3;i++) {
      const first=palette[a*3+i],second=palette[b*3+i];
      colors[at+i]=first+(second-first)*mu;
    }
  }
}

const maskLength=points=>6+((points+15)>>>4);
const polygonCapacity=area=>area*12>100000?100000:area*12;

// reset() only clears X. Inspect the live, isolated view on every call:
// any nonzero or NaN X could supply a gradient edited by the application.
function resetNormals(cache,points) {
  for(let i=0;i<points*3;i+=3)if(cache[i]!==0)return false;
  return true;
}

// The dense field and cache can fit while leaving too little room for the
// generated vertices. Keep the ordinary cache when the full layout fits.
// Inspect native slots only: public views can shadow byteLength with getters.
function compactNormalCache(record,input,volume,edgePositions,edgeNormals,edgeColors,cells) {
  const v=input.values,{field,cache,palette,points}=volume;
  if(!points || points*(palette===empty?4:16)>=record.byteBudget || !isView(field))return null;
  const views=[cache,palette,v.positionArray,v.normalArray,input.uvs,input.colors,
    edgePositions,edgeNormals,edgeColors,record.edgeTable,record.triTable,cells];
  let bytes=apply(viewBytes,field,[]);
  if(bytes>=record.byteBudget)return null;
  for(let i=0;i<views.length;i++){
    if(!isView(views[i]))return null;
    bytes+=apply(viewBytes,views[i],[]);
  }
  if(bytes<=record.byteBudget)return null;
  // A cropped volume already passed the alias guards on its FULL views.
  // The compact cache is private, so perform those checks here otherwise.
  if(field===v.field){
    if(!isolatedNumericF32View(field,points,views))return null;
    views[0]=field;
    if(!isolatedNumericF32View(cache,points*3,views))return null;
  }
  if(!resetNormals(cache,points))return null;
  // Each 16-bit integer is exactly representable in the Float32 ABI. Clear
  // the private mask before reuse, including after a failed transaction.
  const length=maskLength(points);
  if(record.touches && apply(viewBytes,record.touches,[])===4*length &&
      tryZeroNumericF32Ranges([{view:record.touches,count:length,stride:1}]))return record.touches;
  record.touches=new F32(length);
  return record.touches;
}

function publishNormalCache(touches,{field,cache,points},{yd,zd}) {
  // The kernel records local indices. Both views have the same grid origin.
  const end=maskLength(points);
  for(let word=6;word<end;word++){
    let bits=touches[word],point=(word-6)*16;
    while(bits){
      if(bits&1){
        const at=point*3;
        cache[at]=field[point-1]-field[point+1];
        cache[at+1]=field[point-yd]-field[point+yd];
        cache[at+2]=field[point-zd]-field[point+zd];
      }
      bits>>>=1;
      point++;
    }
  }
}

// One word holds 32 adjacent field comparisons, hence 31 complete cubes.
// Four neighboring rows give all eight corners. A cube is uniform iff
// none or all of those corners are below isolation. Keep a rolling pair
// of planes and emit mixed cases in the source's z/y/x order.
function surfaceCells(record,v,edges,forceIndex=false) {
  const {size,size3,field,isolation}=v;
  if(!canIndex || size<16 || !record.byteBudget || record.kernel.manifest.maxIterations<size3)return noCells;
  if(!forceIndex && record.byteBudget<32*size3){
    // Skip the cell list on tight heaps only if a full-grid walk could
    // fit. Even the compact path needs a mask, tables and three edge lists.
    const minimum=size3*(edges?4:16)+4*(maskLength(size3)+3*36)+
      apply(viewBytes,record.edgeTable,[])+apply(viewBytes,record.triTable,[]);
    if(record.byteBudget>=minimum)return noCells;
  }
  const values=numericF32Window(field,0,size3);
  const width=size-3,blocks=((width+30)/31)|0,plane=blocks*(width+1);
  // Dense fields retain the scalar walk. Bound the list to one eighth
  // of the grid, plus one terminator. At size <= 256 q fits in 24 bits.
  const capacity=record.byteBudget<size3/2+4?(record.byteBudget>>>2)-1:size3>>>3;
  if(record.surface?.size!==size){
    const buffer=new BufferType((capacity+1)*4);
    record.surface={size,buffer,cells:new I32(buffer),rows:new I32(2*plane),start:0,end:0};
  }
  const {buffer,cells,rows}=record.surface;
  let count=0;
  for(let z=1;z<=width+1;z++){
    const base=(z&1)*plane,prior=plane-base;
    for(let y=1;y<=width+1;y++){
      const start=(z*size+y)*size+1;
      for(let block=0;block<blocks;block++){
        const first=block*31;
        const n=width-first<31?width-first:31;
        let bits=0;
        for(let i=0;i<=n;i++)bits|=(values[start+first+i]<isolation)<<i;
        const index=(y-1)*blocks+block;
        rows[base+index]=bits;
        if(z===1 || y===1)continue;
        const a=rows[prior+index-blocks],b=rows[prior+index],c=rows[base+index-blocks],d=bits;
        const any=a|b|c|d,all=a&b&c&d;
        let active=(any|(any>>>1)) & ~(all&(all>>>1)) & (0x7fffffff>>>(31-n));
        while(active){
          if(count===capacity)return noCells;
          const bit=31-leadingZeros(active & -active);
          active&=active-1;
          // r186 winds the far Y row in reverse (corners 3,2 and 7,6).
          const lo=b>>>bit,hi=d>>>bit;
          const cube=((a>>>bit)&3)|((lo&1)<<3)|((lo&2)<<1)|
            (((c>>>bit)&3)<<4)|((hi&1)<<7)|((hi&2)<<5);
          const q=start-size-size*size+first+bit;
          cells[count++]=(q<<8)|cube;
        }
      }
    }
  }
  cells[count]=-1;
  // Ordered indices bound every corner, even with edited mixed-case masks.
  // Include one Z stride on either side for centered gradient differences.
  record.surface.start=count?(cells[0]>>>8)-v.zd:0;
  record.surface.end=count?(cells[count-1]>>>8)+2*v.zd+v.yd+2:0;
  return new I32(buffer,0,count+1);
}

// Narrow only independent full-size views. Otherwise a write to a trimmed
// part of the field could change a later cube in the original traversal.
function surfaceWindow(record,input,edges,edgePositions,edgeNormals,edgeColors) {
  const v=input.values,{start,end}=record.surface;
  if(end-start>v.size3*0.875 || !isView(record.edgeTable) ||
      data(record.edgeTable,0)!==0 || data(record.edgeTable,255)!==0)return null;
  const others=[v.normal_cache,v.palette,v.positionArray,v.normalArray,input.uvs,input.colors,
    edgePositions,edgeNormals,edgeColors,record.edgeTable,record.triTable];
  if(!isolatedNumericF32View(v.field,v.size3,others))return null;
  others[0]=v.field;
  if(!isolatedNumericF32View(v.normal_cache,3*v.size3,others))return null;
  others[1]=v.normal_cache;
  if(!edges&&!isolatedNumericF32View(v.palette,3*v.size3,others))return null;
  return {origin:start,points:end-start,field:numericF32Window(v.field,start,end),
    cache:numericF32Window(v.normal_cache,3*start,3*end),
    palette:edges?empty:numericF32Window(v.palette,3*start,3*end)};
}

// A private whole-grid transaction ran out of space. Split only the ordered
// cell list, never a cube. Each band includes its own gradient halo and
// writes private vertex prefixes. Keep the three edge histories across bands.
function stageSurfaceBands(record,input,cells,positions,normals,colors,endpoints) {
  const v=input.values,{kernel,edgeTable,triTable,byteBudget}=record;
  if(!byteBudget || byteBudget>=32*v.size3 || !isNumericIntrinsic(copyFloats,'set') ||
      !numericArrayIterationIntact() || data(edgeTable,0)!==0 || data(edgeTable,255)!==0 ||
      apply(viewBytes,edgeTable,[])!==256*4 || apply(viewBytes,triTable,[])!==4096*4)return null;
  if(cells===noCells)cells=surfaceCells(record,v,null,true);
  const length=(apply(viewBytes,cells,[])>>>2)-1;
  if(length<2)return null;
  // Staging hides the original destinations from the kernel. Check their
  // full backing stores, including tails that will never cross the ABI.
  const views=[v.field,v.normal_cache,v.palette,positions,normals,colors,
    v.positionArray,v.normalArray,input.uvs,input.colors,edgeTable,triTable];
  const minimum=[v.size3,3*v.size3,3*v.size3,36,36,36,0,0,0,0];
  for(let i=0;i<minimum.length;i++){
    if((i===8&&!v.enableUvs)||(i===9&&!v.enableColors))continue;
    const view=views[i];views[i]=empty;
    if(!isolatedNumericF32View(view,minimum[i],views))return null;
    views[i]=view;
  }
  for(let i=3*record.surface.start;i<3*record.surface.end;i+=3)if(v.normal_cache[i]!==0)return null;
  // Count live table entries, including shortened rows. Never assume that
  // application edits still describe the canonical r186 triangulation.
  const widths=new I32(256);
  for(let i=1;i<255;i++){
    if(!edgeTable[i])continue;
    let n=0;
    while(n<=15 && triTable[16*i+n]!==-1)n+=3;
    if(n>15)return null;
    widths[i]=n;
  }
  const edge={p:new F32(numericF32Window(positions,0,36)),n:new F32(numericF32Window(normals,0,36)),
    c:new F32(numericF32Window(colors,0,36))};
  const fixed=256+4096+3*36+1; // tables, edge lists and list terminator in words
  const pointWidth=endpoints?1:4;
  const stride=6+(v.enableUvs?2:0)+(v.enableColors?3:0);
  // Bound the original attempt too. One traversal has z, y, x loops
  // and at most five triangle iterations per cell. Indexed bands revisit
  // at most one empty x iteration per row before reaching their first cell.
  let remaining=kernel.manifest.maxIterations-6*v.size3;
  let last=null,count=0,first=0;
  while(first<length){
    const origin=(cells[first]>>>8)-v.zd;
    let end=first,points=0,vertices=0;
    while(end<length){
      const extent=(cells[end]>>>8)+2*v.zd+v.yd+2-origin;
      const next=vertices+widths[cells[end]&255];
      if(fixed+end-first+1+pointWidth*extent+maskLength(extent)+stride*next>byteBudget/4)break;
      points=extent;vertices=next;end++;
    }
    remaining-=2*v.size2+v.size+6*(end-first);
    if(end===first || remaining<0)return null;
    const total=count+vertices;
    if(total*12>apply(viewBytes,v.positionArray,[]) || total*12>apply(viewBytes,v.normalArray,[]) ||
        (v.enableUvs && total*8>apply(viewBytes,input.uvs,[])) ||
        (v.enableColors && total*12>apply(viewBytes,input.colors,[])))return null;
    const field=numericF32Window(v.field,origin,origin+points);
    const cache=numericF32Window(v.normal_cache,3*origin,3*(origin+points));
    const palette=endpoints?empty:numericF32Window(v.palette,3*origin,3*(origin+points));
    const mask=new F32(maskLength(points)),p=new F32(3*vertices),n=new F32(3*vertices);
    const uv=v.enableUvs?new F32(2*vertices):empty,c=v.enableColors?new F32(3*vertices):empty;
    const part=new I32(end-first+1);
    for(let i=first;i<end;i++)part[i-first]=cells[i];
    part[end-first]=-1;
    // Local endpoint indices belong to this origin only. Resolve them into
    // the private color history before moving to the next band.
    if(endpoints)for(let i=0;i<36;i+=3)endpoints[i]=-1;
    const emitted=kernel.run(field,mask,palette,p,n,uv,c,edge.p,edge.n,endpoints??edge.c,edgeTable,triTable,
      v.size,v.size2,v.halfsize,v.delta,v.yd,v.zd,v.isolation,input.flat+2,
      v.enableUvs?1:0,endpoints?-1:v.enableColors?1:0,part,origin);
    if(emitted!==vertices)return null;
    if(endpoints)publishEdgeColors(endpoints,v.field,v.palette,v.isolation,edge.c,origin);
    last={field,cache,points,mask,p,n,uv,c,offset:count,previous:last};
    count=total;first=end;
  }
  return {edge,last,count};
}

function publishSurfaceBands({edge,last},input,positions,normals,colors){
  const v=input.values;
  // Prefixes are disjoint. Overlapping halos recompute identical gradients
  // from the same immutable field, so publication order is immaterial.
  for(let b=last;b;b=b.previous){
    publishNormalCache(b.mask,b,v);
    apply(copyFloats,v.positionArray,[b.p,b.offset*3]);
    apply(copyFloats,v.normalArray,[b.n,b.offset*3]);
    if(v.enableUvs)apply(copyFloats,input.uvs,[b.uv,b.offset*2]);
    if(v.enableColors)apply(copyFloats,input.colors,[b.c,b.offset*3]);
  }
  apply(copyFloats,positions,[edge.p]);
  apply(copyFloats,normals,[edge.n]);
  apply(copyFloats,colors,[edge.c]);
}

// Older packages expose only finish(). Inspect the binding itself, never
// optional properties an application added to Object.prototype.
function hasMeshStreams(step) {
  const proto=prototype(step),methods=proto && proto!==Object.prototype?proto:step;
  return typeof data(methods,'prepare_mesh')==='function' && typeof data(methods,'publish_mesh')==='function';
}

// One synchronous transaction in the already initialized application runtime.
// Never pass a caller's own typed array properties to the wasm-bindgen glue.
// Even an unchanged mesh may have a new palette, cache or lookup table.
function stageRustUpdate(record,input,positions,normals,colors,step) {
  const v=input.values,points=v.size3;
  // Three nested loops and at most five triangles per source cell. Bound
  // scratch output by surface area. Dense surfaces keep the existing path.
  const capacity=polygonCapacity(v.size2);
  const width=6+(v.enableUvs?2:0)+(v.enableColors?3:0);
  const fixed=(v.enableColors?16:4)*points+24*capacity*width+65536;
  if(v.size>128 || !(record.maxIterations>=8*points) || !(record.byteBudget>=fixed) ||
      !matrixNumericPlatformIntact())return null;
  const targets=[v.normal_cache,positions,normals,colors,v.positionArray,v.normalArray];
  const widths=[3*points,36,36,36,3,3];
  if(v.enableUvs){targets.push(input.uvs);widths.push(2);}
  if(v.enableColors){targets.push(input.colors);widths.push(3);}
  const views=[...targets,v.field,v.palette,record.edgeTable,record.triTable];
  for(let i=0;i<targets.length+2;i++){
    const view=views[i];views[i]=empty;
    if(!isolatedNumericF32View(view,0,views))return null;
    views[i]=view;
  }
  const cache=numericF32Window(v.normal_cache,0,3*points);
  const compact=rustMarchingCubesUpdateReset!==null && points>1 && (step!==null || resetNormals(cache,points));
  if(compact){
    // Rust retains two adjacent planes in a power-of-two ring. Its u16
    // touch words coexist with the Float32 reply until publication.
    let slots=1;
    while(slots<2*v.size2)slots*=2;
    widths[0]=maskLength(points);
    if(record.byteBudget<fixed+12*slots+2*(widths[0]-6)+4*widths[0])return null;
  }else if(record.byteBudget<fixed+8*widths[0])return null;
  // Canonical table values are small signed integers, exactly representable
  // in f32. Rust compares every entry before using its compiled tables.
  const scratch=new F32(108+256+4096);
  for(let i=0;i<3;i++)apply(typedSet,scratch,[numericF32Window(targets[i+1],0,36),36*i]);
  apply(typedSet,scratch,[numericArrayWindow(record.edgeTable,'i32[]',0,256),108]);
  apply(typedSet,scratch,[numericArrayWindow(record.triTable,'i32[]',0,4096),108+256]);
  const field=numericF32Window(v.field,0,points),palette=numericF32Window(v.palette,0,3*points);
  const streams=step && hasMeshStreams(step)?[empty,empty,empty,empty]:null;
  let result;
  if(step){
    const finish=streams?step.prepare_mesh:step.finish;
    result=apply(finish,step,[scratch,v.isolation,input.flat===1,v.enableUvs,capacity,record.balls.fieldReply]);
  }else{
    const args=compact?[field]:[field,cache];
    args.push(v.enableColors?palette:empty,scratch,v.size,v.isolation,input.flat===1,
      v.enableUvs,v.enableColors,capacity);
    // A separate update must always observe intervening public edits.
    if(compact && record.balls?.fieldReply)args.push(record.balls.fieldReply);
    result=apply(compact?rustMarchingCubesUpdateReset:rustMarchingCubesUpdate,undefined,args);
  }
  const payload=apply(typedLength,result,[])-widths[0]-108;
  if((streams && payload!==0) || !isolatedNumericF32View(result,0,views))return null;
  const count=streams?result[0]:payload/width;
  if(!isInteger(count)||count<0||count%3||count>capacity*3)return null;
  const slices=[];
  let offset=0;
  for(let i=0;i<targets.length;i++){
    const n=widths[i]*(i<4?1:count);
    if(apply(typedLength,targets[i],[])<n)return null;
    if(streams && i>=4){
      // Always pass position, normal, UV, color. Disabled streams stay empty.
      const slot=i===6 && !v.enableUvs?3:i-4;
      streams[slot]=numericF32Window(targets[i],0,n);
      continue;
    }
    slices.push(numericF32Window(result,offset,offset+n));
    offset+=n;
  }
  if(compact){
    // Validate before any public store, including the padding in the last word.
    for(let i=6;i<widths[0];i++){
      const bits=slices[0][i],remaining=points-16*(i-6);
      if(!isInteger(bits)||bits<0||bits>65535||(remaining<16 && bits>>>remaining))return null;
    }
  }
  if(!v.enableColors){
    // The source still updates its edge history, but no triangle reads it.
    // Interpolate the final twelve endpoint pairs against the live palette
    // in private storage, retaining any edges untouched by this update.
    const endpoints=slices[3];
    for(let i=0;i<36;i+=3){
      const a=endpoints[i],b=endpoints[i+1];
      if(a!==-1&&(!isInteger(a)||!isInteger(b)||a<0||b<=a||b>=points))return null;
    }
    slices[3]=numericF32Window(scratch,72,108);
    publishEdgeColors(endpoints,v.field,palette,v.isolation,slices[3],0);
  }
  // A small grid's triangles can outgrow both field windows. Remember only
  // the validated length, never a returned view or its backing allocation.
  const balls=record.balls;
  if(!streams && compact && balls?.replyGrid===v.size && !balls.separateMesh){
    // Older reset bindings ignore even a sufficiently large reply buffer.
    // Keep the original field-only allocation policy for those runtimes.
    const bytes=offset*4;
    if(bytes<=balls.fieldReply.byteLength && slices[0].buffer!==balls.fieldReply)balls.separateMesh=true;
    else balls.meshBytes=bytes;
  }
  return {count,targets,slices,streams,volume:compact?{field,cache,points}:null};
}

/**
 * Compiler-emitted branch at the start of the original update function. False
 * means execute its retained numeric body once; true skips only that body.
 * The original geometry/attribute/warning tail ALWAYS runs in the source method,
 * outside this helper's exception handling. Its identity/name/length are not
 * replaced, and it retains the construction geometry and maxPolyCount closure.
 */
export function tryMarchingCubesUpdate(receiver,object,token,edgePositions,edgeNormals,edgeColors) {
  // Take the loan on entry. Release it before the original publication tail,
  // which may throw, change platform methods or start a nested update.
  const owner=ballOwners.get(object),step=owner?.step??null;
  if(step)owner.step=null;
  try {return runUpdate(receiver,object,token,edgePositions,edgeNormals,edgeColors,step);}
  finally {if(step)step.free();}
}
function runUpdate(receiver,object,token,edgePositions,edgeNormals,edgeColors,step) {
  let stats=updates.get(object);
  if (!stats) {stats={wasmCalls:0,rustWasmCalls:0,rustGridReuses:0,rustDirectMeshes:0,fallbackCalls:0,lastFailure:null,token:null,implementationOwner:null};updates.set(object,stats);}
  stats.token=token;
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;stats.implementationOwner='retained-js';return false;};
  // No inspection of a borrowed/proxied receiver: preserve original this/scope.
  if (receiver!==object || !objects.has(object)) return fallback('MARCHING_CUBES_RECEIVER');
  const record=dispatches.get(token);
  if (!record) return fallback('MARCHING_CUBES_UNREGISTERED');
  if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
  let input=snapshot(object);
  if (!input) return fallback('MARCHING_CUBES_OBJECT_GUARD');
  if(rustMarchingCubesUpdate && record.maxIterations){
    let staged;
    try {staged=stageRustUpdate(record,input,edgePositions,edgeNormals,edgeColors,step);}
    catch { /* Nothing published. Continue through the source-derived kernel. */ }
    // Only a refusal before the first write can replay. Never catch a trap
    // during publication and run the source body again on a partial mesh.
    if(staged?.streams && !apply(step.publish_mesh,step,staged.streams))staged=null;
    if(staged){
      // All lengths, backings and sources are checked before the first store.
      if(staged.volume)publishNormalCache(staged.slices[0],staged.volume,input.values);
      for(let i=staged.volume?1:0;i<staged.slices.length;i++)apply(typedSet,staged.targets[i],[staged.slices[i]]);
      object.count=staged.count;
      stats.wasmCalls++;stats.rustWasmCalls++;stats.lastFailure=null;
      if(step)stats.rustGridReuses++;
      if(staged.streams)stats.rustDirectMeshes++;
      stats.implementationOwner='rust-wasm-f3d-scene';
      return true;
    }
  }
  const initialized=record.attempted;
  const kernel=kernelFor(record);
  if (!kernel) return fallback(record.initializationFailure);
  // Initialization can encounter host policy hooks. Re-read admitted data.
  if (!initialized) {
    if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
    input=snapshot(object);
    if (!input) return fallback('MARCHING_CUBES_OBJECT_GUARD');
  }
  const v=input.values;
  let count,edges,compact,volume,cells,bands;
  try {
    edges=deferredColorEdges(record,input,edgePositions,edgeNormals,edgeColors);
    cells=surfaceCells(record,v,edges);
    if(cells!==noCells)volume=surfaceWindow(record,input,edges,edgePositions,edgeNormals,edgeColors);
    volume??={origin:0,points:v.size3,field:v.field,cache:v.normal_cache,palette:edges?empty:v.palette};
    compact=compactNormalCache(record,input,volume,edgePositions,edgeNormals,edges??edgeColors,cells);
    count=kernel.run(volume.field,compact??volume.cache,volume.palette,
      v.positionArray,v.normalArray,input.uvs,input.colors,
      edgePositions,edgeNormals,edges??edgeColors,record.edgeTable,record.triTable,
      v.size,v.size2,v.halfsize,v.delta,v.yd,v.zd,v.isolation,
      compact?input.flat+2:input.flat,v.enableUvs ? 1 : 0,edges ? -1 : v.enableColors ? 1 : 0,cells,volume.origin);
  } catch {
    const failure=kernel.diagnostics.lastGuardFailure ?? 'MARCHING_CUBES_EXECUTION';
    if(!cells || (failure!=='KERNEL_MEMORY_LIMIT' && failure!=='KERNEL_EXECUTION_FAILED'))return fallback(failure);
    try {bands=stageSurfaceBands(record,input,cells,edgePositions,edgeNormals,edgeColors,edges);}
    catch {return fallback(failure);}
    if(!bands)return fallback(failure);
    count=bands.count;
  }
  // Own writable data count was guarded. No caller code has run since the last
  // snapshot. This is after native output publication: no fallback below here.
  if(bands)publishSurfaceBands(bands,input,edgePositions,edgeNormals,edgeColors);
  else {
    if(compact)publishNormalCache(compact,volume,v);
    if(edges)publishEdgeColors(edges,v.field,v.palette,v.isolation,edgeColors,volume.origin);
  }
  object.count=count;
  stats.wasmCalls++;stats.lastFailure=null;
  stats.implementationOwner='source-derived-wasm';
  return true;
}

/** Opt-in diagnostics; the generated Three module gains no new public exports. */
export function marchingCubesDiagnostics(object) {
  const stats=updates.get(object),fieldKernels=fieldDiagnostics(object),ballLoops=ballDiagnostics(object);
  if (!stats) return Object.freeze({wasmCalls:0,rustWasmCalls:0,rustGridReuses:0,rustDirectMeshes:0,implementationOwner:null,
    fallbackCalls:0,lastFailure:null,initialized:false,kernel:null,fieldKernels,ballLoops});
  const dispatch=dispatches.get(stats.token);
  return Object.freeze({wasmCalls:stats.wasmCalls,rustWasmCalls:stats.rustWasmCalls,rustGridReuses:stats.rustGridReuses,
    rustDirectMeshes:stats.rustDirectMeshes,
    implementationOwner:stats.implementationOwner,
    fallbackCalls:stats.fallbackCalls,lastFailure:stats.lastFailure,
    initialized:stats.rustWasmCalls>0||!!dispatch?.attempted,kernel:dispatch?.kernel?.diagnostics??null,fieldKernels,ballLoops});
}

/** Emitted around the pinned ColorManagement literal before its initialization
 * can invoke imported code. Only this freshly allocated identity authorizes
 * inspecting the resolved dependency, including through source re-exports. */
export function registerMarchingCubesBallManagement(management,definitions) {
  if(definitions){
    const source=ballManagements.get(management);
    source.srgb=definitions.srgb;source.linear=definitions['srgb-linear'];
    return definitions;
  }
  ballManagements.set(management,{spaces:management.spaces,srgb:null,linear:null,
    convert:data(management,'convert'),toWorking:data(management,'colorSpaceToWorking')});
  return management;
}
/** Resolve the actual live import only when the application calls addBall.
 * Reading it at class evaluation would introduce a new TDZ failure in a cycle.
 * The emitted resolver contains only that lexical read, never an application call. */
export function registerMarchingCubesBallColorClass(Class,resolveManagement,core=false) {
  const proto=data(Class,'prototype');
  ballColors.set(Class,{Class,proto,resolveManagement,core,set:data(proto,'set'),setRGB:data(proto,'setRGB'),setHex:data(proto,'setHex')});
}
export function attachMarchingCubesBallBatch(token,base64,resolveMath,maxMemoryPages=2048,maxIterations=100000000) {
  const record=dispatches.get(token);
  if(record)record.balls=kernelRecord({base64,resolveMath,byteBudget:maxMemoryPages*65536,maxIterations});
}
/** Compiler-private connection to the already initialized application runtime.
 * Importing CPU-only applications does not start or duplicate that runtime. */
export function installRustMarchingCubesField(wasm) {
  const into=wasm?.f3d_marching_cubes_field_into,windows=wasm?.f3d_marching_cubes_field_windows;
  const entry=typeof into==='function'?into:typeof windows==='function'?windows:wasm?.f3d_marching_cubes_field;
  if(typeof entry!=='function')return false;
  const update=wasm.f3d_marching_cubes_update;
  const reset=wasm.f3d_marching_cubes_update_reset;
  const cleared=wasm.f3d_marching_cubes_cleared_field_into;
  const begin=wasm.f3d_marching_cubes_begin_step;
  const direct=wasm.f3d_marching_cubes_begin_step_into;
  if(rustMarchingCubesField && rustMarchingCubesField!==entry ||
     rustBeginStep && rustBeginStep!==begin ||
     rustBeginInto && rustBeginInto!==direct ||
     rustClearedField && rustClearedField!==cleared ||
     rustMarchingCubesUpdate && rustMarchingCubesUpdate!==update ||
     rustMarchingCubesUpdateReset && rustMarchingCubesUpdateReset!==reset)
    throw new Error('MARCHING_CUBES_RUNTIME: one application runtime must own field execution');
  rustMarchingCubesField=entry;
  recycleFieldReply=entry===into;
  if(recycleFieldReply && typeof cleared==='function')rustClearedField=cleared;
  if(typeof update==='function')rustMarchingCubesUpdate=update;
  if(typeof reset==='function')rustMarchingCubesUpdateReset=reset;
  if(rustClearedField && rustMarchingCubesUpdate && rustMarchingCubesUpdateReset && typeof begin==='function')rustBeginStep=begin;
  if(rustBeginStep && typeof direct==='function' && isNumericIntrinsic(typedFill,'fill'))rustBeginInto=direct;
  return true;
}
/** Invoked at allocation of the verified function, BEFORE assignment to the
 * public property. A prototype setter cannot nominate its own replacement. */
export function registerMarchingCubesBallOwner(object,token,Color,name,method) {
  if(objects.has(object)){
    if(name==='addBall')ballOwners.set(object,{record:dispatches.get(token),token,Color,method,planes:new Map(),reset:null,update:null,step:null});
    else if(name==='reset')ballOwners.get(object).reset=method;
    else if(name==='update')ballOwners.get(object).update=method;
    else ballOwners.get(object)?.planes.set(name,method);
  }
  return method;
}
export function registerMarchingCubesBallArray(array) {apply(setAdd,ballArrays,[array]);return array;}
export function createMarchingCubesBallRecipe(prepare,scalarCount,countIndex,math,condition,planes=[]) {
  const token=Object.freeze({});ballRecipes.set(token,{prepare,scalarCount,countIndex,math,condition,planes});return token;
}
function ballPlatform(recipe) {
  if(!platformIntact()||data(globalThis,'Math')!==mathObject)return false;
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
// This proof lives only in the generated lexical span from reset to the
// adjacent loop. Never carry it on a public grid, across a call or to a retry.
export function tryMarchingCubesBallReset(object,resolve,fuse=false) {
  const owner=ballOwners.get(object);
  if(!rustBeginStep||!owner?.reset||data(object,'reset')!==owner.reset||!owner.update||
     !matrixNumericPlatformIntact()||!platformIntact()||data(globalThis,'Math')!==mathObject)return null;
  let args;
  try{args=resolve();}catch{return null;} // an uninitialized lexical binding
  if(args[0]!==owner.Color||typeof args[1]!=='number'||args[2]!==mathObject)return null;
  const color=ballColors.get(owner.Color),size=data(object,'size');
  if(!color?.core||!ballColorIntact(color)||data(color.proto,'setHex')!==color.setHex||
     !isInteger(size)||size<2||size>128||data(object,'size3')!==size*size*size)return null;
  // The pinned hex constructor reads value.isColor even for a number. Its
  // conversion is scalar-only while the original two spaces share primaries.
  const numbers=prototype(0),management=color.resolveManagement();
  const {spaces,srgb,linear}=ballManagements.get(management);
  if(prototype(numbers)!==objectPrototype||descriptor(numbers,'isColor')||descriptor(objectPrototype,'isColor')||
     data(management,'workingColorSpace')!=='srgb-linear'||data(management,'spaces')!==spaces||
     !srgb||!linear||data(spaces,'srgb')!==srgb||data(spaces,'srgb-linear')!==linear||
     !own(srgb,'transfer')||!own(linear,'transfer')||!own(srgb,'primaries')||!own(linear,'primaries')||
     srgb.primaries!==linear.primaries)return null;
  for(const name of ['floor','pow','sqrt'])if(!ballMath.get(name)||data(mathObject,name)!==ballMath.get(name))return null;
  const reset={object,fuse:fuse && !!rustBeginInto && data(object,'update')===owner.update,finish:null};
  return tryMarchingCubesField(object,object,owner.token,'reset',null,null,reset)?reset:null;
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
function ballWindows(input, balls, count, planes, planeCount, budget) {
  const {size,size2}=input;
  const abs=ballMath.get('abs'),sqrt=ballMath.get('sqrt'),floor=ballMath.get('floor');
  const points=size*size2,trim=points*16+count*64+planeCount*24>budget;
  let first=points,last=0;
  for(let i=0;i<count*8;i+=8){
    const radius=size*sqrt(abs(balls[i+3])/balls[i+4]),z=balls[i+2]*size;
    const lo=floor(z-radius),hi=floor(z+radius);
    let start=(lo<1?1:lo)*size2,end=(hi>size-1?size-1:hi)*size2;
    if(!(start<end)||(start>=first&&end<=last))continue;
    // Only resolve X/Y bounds when memory is tight and this ball could
    // extend the union. Intermediate slices stay contiguous in source order.
    if(trim){
      const x=balls[i]*size,y=balls[i+1]*size;
      const left=floor(x-radius),right=floor(x+radius),top=floor(y-radius),bottom=floor(y+radius);
      const x0=left<1?1:left,x1=right>size-1?size-1:right;
      const y0=top<1?1:top,y1=bottom>size-1?size-1:bottom;
      if(!(x0<x1&&y0<y1))continue;
      start+=y0*size+x0;
      end=end-size2+(y1-1)*size+x1;
    }
    if(start<first)first=start;
    if(end>last)last=end;
  }
  if(last===0)first=0;
  const paletteBase=3*first,fieldBase=planeCount?0:first;
  let fieldEnd=last;
  for(let i=0;i<planeCount*3;i+=3){
    if(planes[i]!==2){fieldEnd=points;break;}
    // The Z-plane visits every integer slice below dist, capped at size.
    const dist=size*sqrt(planes[i+1]/planes[i+2]);
    const end=dist>=size?points:-floor(-dist)*size2;
    if(end>fieldEnd)fieldEnd=end;
  }
  return {
    field:numericF32Window(input.field,fieldBase,fieldEnd),
    palette:numericF32Window(input.palette,paletteBase,3*last),
    fieldBase,paletteBase
  };
}

// A point depends only on earlier stores at that same point. Traverse disjoint
// Z intervals in private storage, preserving ball then plane order at each point.
function stageBallSlices(kernel,input,windows,balls,count,planes,planeCount,budget) {
  const {size,size2}=input,points=size*size2;
  const width=((budget-count*64-planeCount*24)/(16*size2))|0;
  if(width<1 || !isNumericIntrinsic(copyFloats,'set') ||
      !isolatedNumericF32View(input.field,points,[input.palette]) ||
      !isolatedNumericF32View(input.palette,3*points,[input.field]))return null;
  const first=windows.fieldBase,end=first+apply(viewBytes,windows.field,[])/4;
  const rgbFirst=windows.paletteBase/3,rgbEnd=rgbFirst+apply(viewBytes,windows.palette,[])/12;
  const startZ=(first/size2)|0,endZ=((end+size2-1)/size2)|0;
  // Bound total fuel across invocations, including the outer X/Y plane
  // loops repeated for each slice. Each innermost cell is still visited once.
  const passes=((endZ-startZ+width-1)/width)|0;
  const fuel=count*(points+size2+size+passes)+planeCount*(points+passes*(size2+size+1));
  if(!passes || fuel>kernel.manifest.maxIterations)return null;
  const field=new F32(windows.field),palette=new F32(windows.palette);
  for(let z=startZ;z<endZ;z+=width){
    const stop=z+width<endZ?z+width:endZ;
    const lo=z===startZ?first:z*size2,hi=stop===endZ?end:stop*size2;
    const values=numericF32Window(field,lo-first,hi-first);
    // A wall can extend past the balls. No palette bytes are needed there.
    const a=lo>rgbFirst?lo:rgbFirst,b=hi<rgbEnd?hi:rgbEnd;
    const rgb=a<b?numericF32Window(palette,3*(a-rgbFirst),3*(b-rgbFirst)):empty;
    kernel.run(values,rgb,size,size2,balls,count,planes,lo,3*a,z,stop);
  }
  return {field,palette};
}

// A public reset can be replaced, and even the pinned loop constructs
// colors between reset and addBall. Prove the exact live bytes here. A
// single negative zero, NaN payload or nonzero edit needs the ordinary ABI.
function clearedWindow(view) {
  const n=view.length,words=new I32(view.buffer,view.byteOffset,n);
  let i=0;
  for(;i+8<=n;i+=8)if(words[i]|words[i+1]|words[i+2]|words[i+3]|
    words[i+4]|words[i+5]|words[i+6]|words[i+7])return false;
  for(;i<n;i++)if(words[i]!==0)return false;
  return true;
}

const registry=data(globalThis,'FinalizationRegistry'),registryProto=data(registry,'prototype');
function stepReplyLimit(next,record,input,windows,recordBytes) {
  const {size,size2}=input,points=size*size2;
  const {field,palette,fieldBase,paletteBase}=windows;
  // The generated owner uses Object.create and the registry until free().
  // Never let application hooks see it, even if the grid itself is intact.
  if(size>128 || points<=1 || typeof next.colors!=='boolean' ||
     data(Object,'create')!==create || data(globalThis,'FinalizationRegistry')!==registry ||
     !isNumericIntrinsic(data(registryProto,'register'),'register') ||
     !isNumericIntrinsic(data(registryProto,'unregister'),'unregister'))return -1;
  const grid=points+(next.colors?points*3:palette.length);
  const limit=record.byteBudget-recordBytes-4*grid;
  if(limit<0 || field.buffer===palette.buffer || !isolatedNumericF32View(next.cache,points*3,[field,palette]))return -1;
  if(next.freshReset)return limit;
  // Both windows are already checked. A custom reset can leave live samples
  // elsewhere, including signed zero. Only colored meshes read the whole RGB grid.
  const outside=(view,base,n,end)=>apply(typedLength,view,[])>=end &&
    (!base || clearedWindow(numericF32Window(view,0,base))) &&
    (base+n===end || clearedWindow(numericF32Window(view,base+n,end)));
  return outside(input.field,fieldBase,field.length,points) &&
    (!next.colors || outside(input.palette,paletteBase,palette.length,3*points)) &&
    resetNormals(numericF32Window(next.cache,0,3*points),points)?limit:-1;
}

function reserveFieldReply(record,input,elements,limit,step) {
  const points=input.size*input.size2,capacity=record.fieldReply?.byteLength;
  const streams=step && hasMeshStreams(step);
  // With direct streams only the mask and the three edge lists return to
  // private JS storage. Older bindings can still reuse a full mesh reply.
  const vertices=step && !streams?18*polygonCapacity(input.size2):0;
  const base=step?4*(maskLength(points)+108+vertices):elements*4;
  const need=base>limit?limit:base;
  const sameGrid=record.replyGrid===input.size;
  const target=!streams && sameGrid && need>=record.windowBytes && record.meshBytes>need &&
    record.meshBytes<=limit?record.meshBytes:need;
  if(capacity===undefined || capacity<target || capacity>limit ||
      ((!sameGrid || streams) && capacity>(step?target:16*points)))record.fieldReply=new BufferType(target);
  record.replyGrid=input.size;record.windowBytes=need;record.meshBytes=0;
}

function runRustBallField(record,input,windows,balls,planes,next) {
  const {field,palette,fieldBase,paletteBase}=windows;
  // These private subviews have already passed native-slot checks for fixed,
  // unshared, non-subclass storage. Preserve the existing independent-window
  // contract, including disjoint windows in the same backing allocation.
  if(field.buffer===palette.buffer && field.byteOffset<palette.byteOffset+palette.byteLength &&
    palette.byteOffset<field.byteOffset+field.byteLength)throw new Error('MARCHING_CUBES_FIELD_ALIAS');
  const elements=field.length+palette.length;
  // The private JS reply coexists with the two owned Wasm inputs. Older
  // packages also need space to concatenate the inputs in linear memory.
  const recordBytes=balls.byteLength+planes.byteLength+256,bytes=elements*8+recordBytes;
  if(!isInteger(record.byteBudget)||bytes>record.byteBudget ||
    !isInteger(record.maxIterations)||record.maxIterations<1||record.maxIterations>1000000000)
    throw new Error('MARCHING_CUBES_FIELD_BUDGET');
  const args=[field,palette,input.size,balls,planes,fieldBase,paletteBase,record.maxIterations];
  const cleared=recycleFieldReply && rustClearedField && (next?.freshReset || clearedWindow(field) && clearedWindow(palette));
  const stepLimit=cleared && next?stepReplyLimit(next,record,input,windows,recordBytes):-1;
  const direct=stepLimit>=0 && rustBeginInto;
  if(direct){
    // These are fresh, fixed subviews, never the application's view objects.
    // Rust overwrites every element without loading the two destinations.
    // Publish the rest of the reset before the source can observe either grid.
    args[8]=next.colors;
    try{
      next.step=apply(rustBeginInto,undefined,args);
      if(typeof next.step?.finish!=='function' || typeof next.step?.free!=='function')
        throw new Error('MARCHING_CUBES_FIELD_OWNER');
      reserveFieldReply(record,input,elements,stepLimit,next.step);
      if(next.reset?.finish){
        next.reset.finish(windows);
        next.fusedResetBytes=4*elements;
      }
      return;
    }catch(error){
      if(next.reset?.finish)next.reset.finish();
      else {
        apply(typedFill,field,[0]);
        apply(typedFill,palette,[0]);
      }
      throw error;
    }
  }
  next?.reset?.finish?.();
  if(recycleFieldReply){
    reserveFieldReply(record,input,elements,record.byteBudget-bytes+elements*4,null);
    args.push(record.fieldReply);
  }
  if(cleared){args[0]=field.length;args[1]=palette.length;}
  let result;
  if(stepLimit>=0 && record.fieldReply.byteLength<=stepLimit){
    args.push(next.colors);
    next.step=apply(rustBeginStep,undefined,args);
    if(typeof next.step?.finish!=='function' || typeof next.step?.free!=='function')
      throw new Error('MARCHING_CUBES_FIELD_OWNER');
    result=new F32(record.fieldReply,0,elements);
  }else result=apply(cleared?rustClearedField:rustMarchingCubesField,undefined,args);
  // Both bindings return private storage. Check both destinations before the
  // first public write; malformed output or a thrown Rust error replays source.
  if(apply(typedLength,result,[])!==elements ||
    !isolatedNumericF32View(result,elements,[input.field,input.palette,balls,planes]))
    throw new Error('MARCHING_CUBES_FIELD_OUTPUT');
  const output=numericF32Window(result,0,elements);
  if(recycleFieldReply && (output.buffer!==record.fieldReply || output.byteOffset!==0))
    throw new Error('MARCHING_CUBES_FIELD_OUTPUT');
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
export function tryMarchingCubesBallLoop(token,object,values,palette,adjacent=false,reset=null) {
  const recipe=ballRecipes.get(token),owner=ballOwners.get(object);
  if(!recipe||!owner?.record?.balls)return false;
  let stats=ballUpdates.get(object);
  if(!stats){stats={wasmCalls:0,balls:0,planes:0,rustWasmCalls:0,rustBalls:0,rustPlanes:0,rustDirectPublications:0,rustFreshResets:0,fusedResetBytes:0,fallbackCalls:0,lastFailure:null};ballUpdates.set(object,stats);}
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
  const record=owner.record.balls,rust=rustMarchingCubesField!==null;let kernel,input,windows,staged,next;
  try {
    if(!ballPlatform(recipe))return fallback('MARCHING_CUBES_BALL_PLATFORM');
    if(rust&&reset?.object!==object&&!matrixNumericPlatformIntact())return fallback('MARCHING_CUBES_BALL_PLATFORM');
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
    const budget=owner.record.byteBudget;
    windows=ballWindows(input,balls,count,planes,planeCount,budget);
    const bytes=apply(viewBytes,windows.field,[])+apply(viewBytes,windows.palette,[]);
    if(rust){
      if(adjacent && rustBeginStep && owner.update && data(object,'update')===owner.update)
        next={colors:data(object,'enableColors'),cache:data(object,'normal_cache'),step:null,freshReset:reset?.object===object,reset,fusedResetBytes:0};
      else reset?.finish?.();
      runRustBallField(record,input,windows,balls,planes,next);
    }else if(budget && bytes+(bytes%8)+count*64+planeCount*24>budget){
      staged=stageBallSlices(kernel,input,windows,balls,count,planes,planeCount,budget);
      if(!staged)return fallback('KERNEL_MEMORY_LIMIT');
    }else{
      kernel.run(windows.field,windows.palette,input.size,input.size2,balls,count,planes,
        windows.fieldBase,windows.paletteBase,0,input.size);
    }
  }catch{
    if(typeof next?.step?.free==='function')next.step.free();
    return fallback(kernel?.diagnostics.lastGuardFailure??'MARCHING_CUBES_BALL_EXECUTION');
  }
  if(staged){
    apply(copyFloats,windows.field,[staged.field]);
    apply(copyFloats,windows.palette,[staged.palette]);
  }
  // The public stores are committed. Never replay the loop or catch a source
  // exception from update(). Return 2 only if both source operations ran.
  stats.wasmCalls++;stats.balls+=count;stats.planes+=planeCount;stats.lastFailure=null;
  if(rust){stats.rustWasmCalls++;stats.rustBalls+=count;stats.rustPlanes+=planeCount;}
  stats.implementationOwner=rust?'rust-wasm-f3d-scene':'source-derived-wasm';
  if(!next?.step)return true;
  if(next.freshReset)stats.rustFreshResets++;
  stats.fusedResetBytes+=next.fusedResetBytes;
  if(rustBeginInto)stats.rustDirectPublications++;
  owner.step=next.step;
  try {apply(owner.update,object,[]);}
  finally {if(owner.step){owner.step=null;next.step.free();}}
  return 2;
}
function ballDiagnostics(object) {
  return Object.freeze({...ballUpdates.get(object)??{wasmCalls:0,balls:0,planes:0,rustWasmCalls:0,rustBalls:0,rustPlanes:0,rustDirectPublications:0,rustFreshResets:0,fusedResetBytes:0,fallbackCalls:0,lastFailure:null},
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
      if (!parameter || !['local','owner','color','origin'].includes(parameter.kind) ||
          typeof parameter.name!=='string' || typeof parameter.property!=='string' ||
          !['f32[]','f64'].includes(parameter.type)) throw new TypeError('Invalid field parameter binding');
      const index=parameter.kind==='local'?locals.indexOf(parameter.property):-1;
      if (parameter.kind==='local' && index<0) throw new TypeError('Missing field local binding');
      return Object.freeze({...parameter,index});
    });
    const slots=Object.fromEntries(bindings.map((p,i)=>[p.property,i]));
    fields.set(name,kernelRecord({base64,parameters:Object.freeze(bindings),slots,localCount:locals.length,
      resultPrefixWidths:specification.resultPrefixWidths,color:bindings.some(p=>p.kind==='color'),
      resolveMath,resetIterationLimit:specification.resetIterationLimit}));
  }
  dispatch.fields=fields;
}

// The independently pinned reset has exactly these zero stores. Each cache
// entry's Y/Z lanes survive, as do all three views' unused tails. Inspect only
// own descriptors on the witnessed object before admitting direct publication.
function tryResetInPlace(object,limit,reset) {
  const count=own(object,'size3')?.value;
  if(!isInteger(count)||count<0||!isInteger(limit)||count>limit)return false;
  const normal={view:own(object,'normal_cache')?.value,count,stride:3};
  const field=own(object,'field')?.value,palette=own(object,'palette')?.value;
  // The verified prelude cannot observe the old cells. Keep the cache stores
  // at reset and defer only disjoint views on fixed, unshared buffers.
  // A rejected loop, empty batch or exception owes the entire reset.
  if(reset?.fuse && isolatedNumericF32View(field,count,[palette,normal.view]) &&
     isolatedNumericF32View(palette,3*count,[normal.view])){
    const clear=(view,end,base=0,length=0)=>{
      if(base)apply(typedFill,view,[0,0,base]);
      if(base+length<end)apply(typedFill,view,[0,base+length,end]);
    };
    reset.finish=windows=>{
      clear(field,count,windows?.fieldBase,windows?.field.length);
      clear(palette,3*count,windows?.paletteBase,windows?.palette.length);
      reset.finish=null;
    };
    return tryZeroNumericF32Ranges([normal]);
  }
  return tryZeroNumericF32Ranges([
    normal,{view:field,count,stride:1},{view:palette,count:count*3,stride:1},
  ]);
}

function fieldInput(record,object,locals,color) {
  if (locals.length!==record.localCount || (record.color && !objects.has(color))) return null;
  const values=[];
  for (const parameter of record.parameters) {
    if (parameter.kind==='local') values.push(locals[parameter.index]);
    else if (parameter.kind==='origin') values.push(0);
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

// Use the bounds already evaluated by the source prefix. Only address
// arithmetic changes. In particular, never call Math or read the owner again.
function windowBall(v,s) {
  const size=v[s.size],stride=v[s.size2];
  if(!isInteger(size)||size<1||size>256||stride!==size*size)return;
  const x=v[s.min_x],y=v[s.min_y],z=v[s.min_z],ex=v[s.max_x],ey=v[s.max_y],ez=v[s.max_z];
  if(!isInteger(x)||!isInteger(y)||!isInteger(z)||!isInteger(ex)||!isInteger(ey)||!isInteger(ez)||
      x<0||y<0||z<0||ex>size||ey>size||ez>size||x>=ex||y>=ey||z>=ez)return;
  const field=v[s.field],palette=v[s.palette],points=size*stride;
  // Check the complete views before trimming. A short or overlapping view
  // keeps the existing checked full-grid path and source fallback.
  if(!isolatedNumericF32View(field,points,[palette])||!isolatedNumericF32View(palette,3*points,[field]))return;
  const first=z*stride+y*size+x,end=(ez-1)*stride+(ey-1)*size+ex;
  v[s.field]=numericF32Window(field,first,end);
  v[s.palette]=numericF32Window(palette,3*first,3*end);
  v[s.origin]=first;
}

function windowPlaneZ(v,s) {
  const size=v[s.size],dist=v[s.dist];
  if(!isInteger(size)||size<1||size>256||v[s.yd]!==size||v[s.zd]!==size*size||
      typeof dist!=='number'||!(dist>=0&&dist<=size))return;
  const slices=(dist>>>0)+(isInteger(dist)?0:1);
  if(isolatedNumericF32View(v[s.field],size**3,[]))
    v[s.field]=numericF32Window(v[s.field],0,slices*size*size);
}

/**
 * Runs just the original method's lifted loop. Its scalar/color/slice prefix has
 * ALREADY executed once in source; refusal resumes that same invocation at its
 * original loop, not at the method entry. No callback, count or geometry write
 * is performed here. The shared host publishes all numerical writes or none.
 */
export function tryMarchingCubesField(receiver,object,token,name,locals,color,reset=null) {
  let methods=fieldUpdates.get(object);
  if (!methods) {methods=new Map();fieldUpdates.set(object,methods);}
  let stats=methods.get(name);
  if (!stats) {stats={wasmCalls:0,fallbackCalls:0,lastFailure:null,token};methods.set(name,stats);}
  stats.token=token;
  const fallback=reason=>{stats.fallbackCalls++;stats.lastFailure=reason;return false;};
  if (receiver!==object || !objects.has(object)) return fallback('MARCHING_CUBES_RECEIVER');
  const record=dispatches.get(token)?.fields?.get(name);
  if (!record) return fallback('MARCHING_CUBES_UNREGISTERED');
  if(name==='reset'&&data(globalThis,'Array')===arrayType&&tryResetInPlace(object,record.resetIterationLimit,reset)){
    stats.inPlaceCalls=(stats.inPlaceCalls??0)+1;stats.lastFailure=null;return true;
  }
  if(reset)return false;
  if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
  let values=fieldInput(record,object,locals,color);
  if (!values) return fallback('MARCHING_CUBES_FIELD_GUARD');
  const initialized=record.attempted;
  const kernel=kernelFor(record);
  if (!kernel) return fallback(record.initializationFailure);
  if (!initialized) {
    if (!platformIntact()) return fallback('MARCHING_CUBES_PLATFORM');
    values=fieldInput(record,object,locals,color);
    if (!values) return fallback('MARCHING_CUBES_FIELD_GUARD');
  }
  try {
    if(name==='addBall'&&hasOwn(record.slots,'origin'))windowBall(values,record.slots);
    if(name==='addPlaneZ')windowPlaneZ(values,record.slots);
    kernel.run(...values);
  }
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
