import assert from 'node:assert/strict';
import test from 'node:test';
import {compileMarchingCubesKernel, MARCHING_CUBES_PARAMETERS} from './marching_cubes_compile.mjs';
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {createMarchingCubesDispatch,registerMarchingCubesObject,tryMarchingCubesUpdate,marchingCubesDiagnostics} from './marching_cubes_adapter.mjs';
import {loadOracle, sameEffect, sameArrays, cubeField, outputNames} from './fixtures/marching_cubes_oracle.mjs';

const oracle = await loadOracle();
const artifact = compileMarchingCubesKernel();
const empty = new Float32Array(0);
const args = effect => [effect.field,effect.normal_cache,effect.palette,effect.positionArray,effect.normalArray,
  effect.enableUvs ? effect.uvArray : empty,effect.enableColors ? effect.colorArray : empty,
  ...effect.__f3dLists,oracle.edgeTable,oracle.triTable,
  effect.size,effect.size2,effect.halfsize,effect.delta,effect.yd,effect.zd,effect.isolation,
  Number(effect.material.flatShading===true),Number(effect.enableUvs),Number(effect.enableColors),new Int32Array(0),0];
const pair = (size=4,flags=7,capacity=100) => Array.from({length:2},()=>new oracle.MarchingCubes(
  size,{flatShading:!!(flags&1)},!!(flags&2),!!(flags&4),capacity));
const update = (kernel, actual, expected) => {
  expected.update();
  actual.count=kernel.run(...args(actual));
  sameEffect(actual,expected);
};
const arrays = effect => [...outputNames.flatMap(name=>effect[name]?[effect[name]]:[]),...effect.__f3dLists];
const snapshot = effect => arrays(effect).map(value=>value.slice());
const unchanged = (effect, before) => arrays(effect).forEach((value,index)=>sameArrays(value,before[index]));

for(let flags=0;flags<8;flags++)test(`all 256 cube cases: flat/UV/color flags ${flags}`,()=>{
  const [actual,expected]=pair(4,flags,7), kernel=instantiateNumericKernel(artifact.wasm);
  const identities=arrays(actual);
  for(let bits=0;bits<256;bits++) {
    for(const effect of [actual,expected]) {
      effect.reset();cubeField(effect,bits);
      // Dirty tails must not be cleared, even when a smaller case follows.
      effect.positionArray.fill(-0);effect.normalArray.fill(123.5);
    }
    update(kernel,actual,expected);
    assert.ok(actual.count<=15);
  }
  arrays(actual).forEach((array,i)=>assert.equal(array,identities[i]));
  assert.equal(kernel.diagnostics.wasmCalls,256);assert.equal(kernel.diagnostics.fallbackCalls,0);
});

for(const size of [4,9,18,32])test(`animated metaballs, all planes, blur, cache reuse and re-init: ${size}`,()=>{
  const [actual,expected]=pair(size,7,50000),kernel=instantiateNumericKernel(artifact.wasm);
  for(let frame=0;frame<5;frame++) {
    for(const effect of [actual,expected]) {
      if(frame!==2)effect.reset();
      effect.addBall(0.43+frame/47,0.51,0.47,0.8,12,[0.2,0.4,0.7]);
      effect.addBall(0.61,0.4,0.55,-0.17,8,[0.3,0.1,0.9]);
      effect.addPlaneX(0.12,5);effect.addPlaneY(0.17,7);effect.addPlaneZ(0.11,9);
      if(frame===3)effect.blur(0.375);
      effect.material.flatShading=frame%2===0;
      effect.enableUvs=frame!==1;effect.enableColors=frame!==2;
      if(frame===2)effect.setCell(2,2,2,91.25); // No cache reset: preserve upstream stale normals.
    }
    update(kernel,actual,expected);
  }
  for(const effect of [actual,expected]){effect.enableUvs=true;effect.enableColors=true;effect.init(6);cubeField(effect,69);}
  update(kernel,actual,expected);
  assert.equal(kernel.diagnostics.wasmCalls,6);
});

test('seeded fields retain triangle order, degeneracies and Float32 rounding across 80 updates',()=>{
  const kernel=instantiateNumericKernel(artifact.wasm),[actual,expected]=pair(7,7,2000);
  let seed=0x23bd719;
  for(let frame=0;frame<80;frame++) {
    if(frame%3===0){actual.reset();expected.reset();}
    for(let i=0;i<actual.field.length;i++) {
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      actual.field[i]=expected.field[i]=(seed%1024-512)/71;
    }
    for(let i=0;i<actual.palette.length;i++)actual.palette[i]=expected.palette[i]=(i%13-6)/17;
    actual.isolation=expected.isolation=(frame%7-3)/5;
    actual.material.flatShading=expected.material.flatShading=frame%2===0;
    update(kernel,actual,expected);
  }
  assert.equal(kernel.diagnostics.wasmCalls,80);
});

for(const size of [1,2,3,4])test(`empty/NaN-isolation field size ${size} leaves tails and edge caches untouched`,()=>{
  const [actual,expected]=pair(size,7,4),kernel=instantiateNumericKernel(artifact.wasm);
  for(const effect of [actual,expected]) {
    for(const a of arrays(effect))a.fill(-0);
    effect.isolation=NaN;
    effect.__f3dLists[0][0]=19;
  }
  update(kernel,actual,expected);
  assert.equal(actual.count,0);assert.equal(actual.__f3dLists[0][0],19);
  assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('NaN, infinities, tiny values, signed zeros and equal-to-isolation corners match upstream',()=>{
  const kernel=instantiateNumericKernel(artifact.wasm);
  for(const value of [NaN,Infinity,-Infinity,-0,0,1e-45,3.4028234663852886e38]) {
    const [actual,expected]=pair(4,7,7);
    for(const effect of [actual,expected]) {
      cubeField(effect,89);effect.field[21]=value;
      effect.palette[63]=value;effect.normal_cache[63]=value;
    }
    update(kernel,actual,expected);
  }
});

test('output exhaustion aborts ALL scratch writes; original overflow warning/count and later recovery survive',()=>{
  const kernel=instantiateNumericKernel(artifact.wasm),[actual,expected]=pair(4,7,1);
  for(const effect of [actual,expected])cubeField(effect,61);
  const before=snapshot(actual);
  assert.throws(()=>kernel.run(...args(actual)),{code:'KERNEL_EXECUTION_FAILED'});
  unchanged(actual,before);assert.equal(kernel.diagnostics.wasmCalls,0);
  const warn=console.warn,warnings=[];
  try{console.warn=message=>warnings.push(message);actual.update();expected.update();}
  finally{console.warn=warn;}
  sameEffect(actual,expected);assert.ok(actual.count>3);assert.equal(warnings.length,2);
  assert.equal(warnings[0],warnings[1]);
  for(const effect of [actual,expected]){effect.reset();cubeField(effect,1);}
  update(kernel,actual,expected);assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('fuel exhaustion and memory budgets fail before publication, not after partial geometry',()=>{
  const [effect]=pair(8,7,2000);cubeField(effect,69);
  for(const options of [{maxIterations:4},{maxMemoryPages:1}]) {
    const k=instantiateNumericKernel(compileMarchingCubesKernel(options).wasm),before=snapshot(effect);
    assert.throws(()=>k.run(...args(effect)));
    unchanged(effect,before);assert.equal(k.diagnostics.wasmCalls,0);
  }
});

test('a bounded Wasm heap polygonizes into the original H2 capacity without allocating its unused tail',()=>{
  const budget=16*65536;
  const kernel=instantiateNumericKernel(artifact.wasm,{maxMemoryBytes:budget,
    resultPrefixWidths:{position:3,normal:3,uv:2,color:3},fitResultPrefixes:true});
  const [actual,expected]=pair(28,7,100000);
  assert.ok(actual.positionArray.byteLength>budget);
  for(const effect of [actual,expected]) {
    effect.addBall(.5,.5,.5,1,12);
    effect.positionArray.fill(-0);
    effect.uvArray.fill(13);
  }
  update(kernel,actual,expected);
  assert.ok(actual.count>0);
  assert.ok(kernel.diagnostics.memoryBytes<=budget);

  // Two full source views overlap only far beyond either private window.
  const normal=actual.normalArray;
  const shared=new ArrayBuffer(actual.positionArray.byteLength*2-4);
  actual.positionArray=new Float32Array(shared,0,normal.length);
  actual.normalArray=new Float32Array(shared,actual.positionArray.byteLength-4,normal.length);
  assert.throws(()=>kernel.run(...args(actual)),{code:'KERNEL_ARRAY_ALIAS'});
});

test('a 16-page heap runs uncolored H2 geometry even when the RGB volume would exceed the budget',()=>{
  const {wasm}=compileMarchingCubesKernel({maxMemoryPages:16});
  const token=createMarchingCubesDispatch(Buffer.from(wasm).toString('base64'),oracle.edgeTable,oracle.triTable);
  for(const size of [28,34]) {
    const [actual,expected]=pair(size,0,100000);
    for(const effect of [actual,expected]) {
      effect.addBall(.46,.53,.48,.9,12);
      effect.addPlaneY(.2,9);
    }
    registerMarchingCubesObject(actual);
    registerMarchingCubesObject(actual.material);
    assert.equal(tryMarchingCubesUpdate(actual,actual,token,...actual.__f3dLists),true,marchingCubesDiagnostics(actual).lastFailure);
    assert.ok(actual.count>0);
    expected.update();sameEffect(actual,expected);
    assert.ok(marchingCubesDiagnostics(actual).kernel.memoryBytes<=16*65536);
    if(size===34)assert.ok(actual.field.byteLength+actual.normal_cache.byteLength+actual.palette.byteLength>16*65536);
  }
});

test('tight heaps polygonize reset caches and publish only the gradients actually computed',()=>{
  const pages=16,{wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
  for(const [size,flags] of [[46,0],[34,7]]){
    const token=createMarchingCubesDispatch(Buffer.from(wasm).toString('base64'),oracle.edgeTable,oracle.triTable,pages);
    const [actual,expected]=pair(size,flags,12000);
    registerMarchingCubesObject(actual);
    registerMarchingCubesObject(actual.material);
    const run=()=>tryMarchingCubesUpdate(actual,actual,token,...actual.__f3dLists);
    const cache=actual.normal_cache;
    for(const effect of [actual,expected]){
      effect.addBall(.5,.5,.5,.8,12);
      effect.addPlaneY(.2,9);
      for(let i=0;i<effect.size3;i++){
        effect.normal_cache[3*i]=-0;
        effect.normal_cache[3*i+1]=17;
        effect.normal_cache[3*i+2]=-23;
      }
    }
    assert.ok(actual.field.byteLength+cache.byteLength+(flags?actual.palette.byteLength:0)>pages*65536);
    assert.equal(run(),true,marchingCubesDiagnostics(actual).lastFailure);
    expected.update();sameEffect(actual,expected);
    assert.ok(actual.count>0);
    assert.equal(actual.normal_cache,cache);
    const maskBytes=(6+Math.ceil(actual.size3/16))*4;
    const outputBytes=actual.count*(flags?11:6)*4;
    const tableBytes=oracle.edgeTable.byteLength+oracle.triTable.byteLength+6*36*4;
    assert.equal(marchingCubesDiagnostics(actual).kernel.copiedBytes,
      actual.field.byteLength+(flags?actual.palette.byteLength:0)+2*maskBytes+tableBytes+outputBytes);
    assert.ok(Object.is(cache[0],-0));assert.equal(cache[1],17);assert.equal(cache[2],-23);
    // Preserve the addon's stale normal on an update without reset. The
    // dense geometry cannot fit, so a refused attempt must publish nothing.
    const before=snapshot(actual);
    assert.equal(run(),false);
    unchanged(actual,before);
    assert.equal(marchingCubesDiagnostics(actual).lastFailure,'KERNEL_MEMORY_LIMIT');
    actual.reset();expected.reset();
    assert.equal(run(),true);
    expected.update();sameEffect(actual,expected);
    assert.ok(marchingCubesDiagnostics(actual).kernel.memoryBytes<=pages*65536);
  }
});

test('a late compact-cache capacity failure leaves gradients, geometry and edge lists untouched',()=>{
  const pages=8,{wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
  const token=createMarchingCubesDispatch(Buffer.from(wasm).toString('base64'),oracle.edgeTable,oracle.triTable,pages);
  const [effect]=pair(34,0,1);
  registerMarchingCubesObject(effect);registerMarchingCubesObject(effect.material);
  effect.addBall(.5,.5,.5,1,12);effect.addPlaneY(.2,9);
  const before=snapshot(effect);
  assert.equal(tryMarchingCubesUpdate(effect,effect,token,...effect.__f3dLists),false);
  assert.equal(marchingCubesDiagnostics(effect).lastFailure,'KERNEL_EXECUTION_FAILED');
  unchanged(effect,before);assert.equal(effect.count,0);

  // Public aliasing changes source read-after-write behavior. Never replay
  // the deferred gradient stores onto another input, even with zero sentinels.
  effect.normal_cache=effect.palette;
  effect.normal_cache.fill(0);
  const aliased=snapshot(effect);
  assert.equal(tryMarchingCubesUpdate(effect,effect,token,...effect.__f3dLists),false);
  assert.equal(marchingCubesDiagnostics(effect).lastFailure,'KERNEL_ARRAY_ALIAS');
  unchanged(effect,aliased);
});

test('a dense surface over the private window publishes nothing and a later sparse surface recovers',()=>{
  const kernel=instantiateNumericKernel(artifact.wasm,{maxMemoryBytes:65536,
    resultPrefixWidths:{position:3,normal:3,uv:2,color:3},fitResultPrefixes:true});
  const [actual,expected]=pair(10,7,3000);
  for(const effect of [actual,expected]) {
    for(let z=0;z<10;z++)for(let y=0;y<10;y++)for(let x=0;x<10;x++)
      effect.field[z*100+y*10+x]=(x+y+z)%2;
    effect.isolation=.5;
  }
  const before=snapshot(actual);
  assert.throws(()=>kernel.run(...args(actual)),{code:'KERNEL_EXECUTION_FAILED'});
  unchanged(actual,before);
  for(const effect of [actual,expected])cubeField(effect,1);
  update(kernel,actual,expected);
  assert.equal(kernel.diagnostics.wasmCalls,1);
});

test('aliased output storage is refused because upstream cross-attribute store order is observable',()=>{
  const [effect]=pair();cubeField(effect,1);
  effect.normalArray=effect.positionArray;
  const k=instantiateNumericKernel(artifact.wasm),before=snapshot(effect);
  assert.throws(()=>k.run(...args(effect)),{code:'KERNEL_ARRAY_ALIAS'});unchanged(effect,before);
});

test('live table edits and original edge-list history are consumed, not baked into the module',()=>{
  const k=instantiateNumericKernel(artifact.wasm),[actual,expected]=pair();
  for(const effect of [actual,expected])cubeField(effect,1);
  update(k,actual,expected);
  const saved=oracle.edgeTable[1],savedEntry=oracle.triTable[16];
  try {
    oracle.edgeTable[1]=2;oracle.triTable[16]=0; // Edge zero is stale but still referenced.
    for(const effect of [actual,expected]){effect.field[21]=-13;effect.palette[63]=7;}
    update(k,actual,expected);
    oracle.triTable[16]=14; // JS reads undefined and stores NaN; Wasm must abort, not approximate.
    const before=snapshot(actual);
    assert.throws(()=>k.run(...args(actual)),{code:'KERNEL_EXECUTION_FAILED'});unchanged(actual,before);
    actual.update();expected.update();sameEffect(actual,expected);
  }finally{oracle.edgeTable[1]=saved;oracle.triTable[16]=savedEntry;}
});

function polygonize(effect,pages=2048,binary=artifact.wasm) {
  registerMarchingCubesObject(effect);
  registerMarchingCubesObject(effect.material);
  const token=createMarchingCubesDispatch(Buffer.from(binary).toString('base64'),oracle.edgeTable,oracle.triTable,pages);
  // Like the emitted addon, pass the three private lists without iterating at call time.
  const [positions,normals,colors]=effect.__f3dLists;
  return ()=>tryMarchingCubesUpdate(effect,effect,token,positions,normals,colors);
}

test('late array hooks retain the source update without observing private dispatch work',()=>{
  const [actual,expected]=pair(12,7,1000),run=polygonize(actual);
  for(const effect of [actual,expected])effect.addBall(.5,.5,.5,1,12);
  const hooks=[[Array.prototype,Symbol.iterator],[Array.prototype,'push'],[globalThis,'Array']];
  for(const [target,key] of hooks){
    const original=Object.getOwnPropertyDescriptor(target,key);
    let calls=0,accepted;
    try {
      Object.defineProperty(target,key,{configurable:true,get(){calls++;throw Error('array hook');}});
      accepted=run();
      if(!accepted)actual.update();
    } finally {Object.defineProperty(target,key,original);}
    assert.equal(calls,0);
    assert.equal(accepted,false);
    expected.update();sameEffect(actual,expected);
    assert.equal(run(),true);expected.update();sameEffect(actual,expected);
  }
  const stats=marchingCubesDiagnostics(actual);
  assert.equal(stats.fallbackCalls,hooks.length);assert.equal(stats.wasmCalls,hooks.length);
});

test('copying own field values into a private snapshot cannot invoke an inherited setter',()=>{
  const [actual,expected]=pair(12,7,1000),run=polygonize(actual);
  for(const effect of [actual,expected])effect.addBall(.5,.5,.5,1,12);
  assert.equal(Object.hasOwn(Object.prototype,'isolation'),false);
  let calls=0,accepted;
  try {
    Object.defineProperty(Object.prototype,'isolation',{configurable:true,set(){calls++;throw Error('setter');}});
    accepted=run();
  } finally {delete Object.prototype.isolation;}
  assert.equal(calls,0);assert.equal(accepted,true);
  expected.update();sameEffect(actual,expected);
});

test('late WeakMap hooks cannot observe or interrupt private update bookkeeping',()=>{
  for(const key of ['get','set']){
    const [actual,expected]=pair(12,0,1000),run=polygonize(actual);
    for(const effect of [actual,expected])effect.addBall(.5,.5,.5,1,12);
    const original=Object.getOwnPropertyDescriptor(WeakMap.prototype,key);
    let calls=0,accepted;
    try {
      Object.defineProperty(WeakMap.prototype,key,{configurable:true,get(){calls++;throw Error('private map');}});
      expected.update();
      accepted=run();
    } finally {Object.defineProperty(WeakMap.prototype,key,original);}
    assert.equal(calls,0);assert.equal(accepted,true);
    sameEffect(actual,expected);
  }
});

test('private color endpoints cannot reuse an inherited application buffer',()=>{
  const [actual,expected]=pair(12,0,1000),run=polygonize(actual);
  for(const effect of [actual,expected])effect.addBall(.5,.5,.5,1,12);
  assert.equal(Object.hasOwn(Object.prototype,'colorEndpoints'),false);
  let accepted;
  try {
    Object.defineProperty(Object.prototype,'colorEndpoints',{configurable:true,value:actual.field});
    accepted=run();
    if(!accepted)actual.update();
  } finally {delete Object.prototype.colorEndpoints;}
  expected.update();
  sameEffect(actual,expected);
  assert.equal(accepted,true);
});

test('bounded surface batches preserve triangle order, edge history and untouched tails',()=>{
  const pages=3,{wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
  for(const flags of [0,7]){
    const [actual,expected]=pair(40,flags,5000),run=polygonize(actual,pages,wasm);
    for(const o of [actual,expected]){
      o.positionArray.fill(-0);o.normalArray.fill(77);
      o.normal_cache.fill(-0);o.normal_cache[1]=19;
      for(let i=0;i<o.palette.length;i++)o.palette[i]=(i%37)/31;
      o.addPlaneX(.2,9);
    }
    // The X plane gives case 102. Read an edge the case never writes.
    const row=102*16,saved=oracle.triTable[row];
    try{
      oracle.triTable[row]=1;
      for(const o of [actual,expected])for(const list of o.__f3dLists)list.fill(13);
      assert.equal(run(),true,marchingCubesDiagnostics(actual).lastFailure);
      expected.update();sameEffect(actual,expected);
      assert.ok(actual.count>0);
      const stats=marchingCubesDiagnostics(actual);
      assert.equal(stats.wasmCalls,1);
      assert.ok(stats.kernel.wasmCalls>1 && stats.kernel.memoryBytes<=pages*65536);
      assert.equal(actual.positionArray[0],13);
    }finally{oracle.triTable[row]=saved;}
  }
});

test('failure after a private batch publishes no vertices, gradients or edge history and can recover',()=>{
  const pages=3,{wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
  const [actual,expected]=pair(40,7,5000),run=polygonize(actual,pages,wasm);
  for(const o of [actual,expected])o.addPlaneX(.2,9);
  expected.update();
  const colors=actual.colorArray;
  actual.colorArray=new Float32Array(expected.count*3-1);
  actual.count=27;
  const before=snapshot(actual);
  assert.equal(run(),false);unchanged(actual,before);assert.equal(actual.count,27);
  assert.ok(marchingCubesDiagnostics(actual).kernel.wasmCalls>0);
  actual.colorArray=colors;
  assert.equal(run(),true);sameEffect(actual,expected);
});

test('surface batches cannot bypass aliases, live normals, changed uniform cases or the total fuel budget',()=>{
  const pages=3,{wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
  const [o]=pair(40,7,5000),run=polygonize(o,pages,wasm);
  o.addPlaneX(.2,9);
  const refuse=attempt=>{
    const before=snapshot(o);
    assert.equal(attempt(),false);unchanged(o,before);
    assert.equal(marchingCubesDiagnostics(o).wasmCalls,0);
  };
  const positions=o.positionArray;
  o.positionArray=o.normalArray;refuse(run);o.positionArray=positions;
  o.normal_cache[3*(o.zd+o.yd+1)]=NaN;refuse(run);o.normal_cache.fill(0);
  const mask=oracle.edgeTable[0];
  try{oracle.edgeTable[0]=1;refuse(run);}finally{oracle.edgeTable[0]=mask;}
  const limited=compileMarchingCubesKernel({maxMemoryPages:pages,maxIterations:o.size3});
  refuse(polygonize(o,pages,limited.wasm));
  assert.equal(run(),true);
});

test('a moving surface fits a heap smaller than its field and keeps global cache and color history',()=>{
  const pages=6,{wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
  const [actual,expected]=pair(48,7,100),run=polygonize(actual,pages,wasm);
  const {yd,zd}=actual;
  assert.ok(actual.field.byteLength>pages*65536);
  for(const o of [actual,expected]){
    for(const name of ['field','normal_cache','palette']){
      const storage=new Float32Array(o[name].length+6).fill(-0);
      o[name]=new Float32Array(storage.buffer,8,o[name].length+2);
    }
    for(let i=0;i<o.palette.length;i++)o.palette[i]=i/91;
  }
  let previous=0;
  for(const [z,colors] of [[34,false],[4,true],[34,true]]){
    const q=z*zd+20*yd+21;
    for(const o of [actual,expected]){
      o.field.fill(-0);o.field[q]=91+z;
      o.field[q-2*zd]=2;o.field[q+2*zd]=3;
      o.enableColors=colors;
      o.normal_cache[3*q]=17;o.normal_cache[3*q+1]=NaN;
    }
    assert.equal(run(),true,marchingCubesDiagnostics(actual).lastFailure);
    expected.update();sameEffect(actual,expected);
    const stats=marchingCubesDiagnostics(actual).kernel;
    // Eight mixed cubes span three corner planes plus one halo on each side.
    const points=4*zd+2*yd+3;
    const fixed=oracle.edgeTable.byteLength+oracle.triTable.byteLength+6*36*4+9*4;
    assert.equal(stats.copiedBytes-previous,fixed+points*(colors?40:28)+actual.count*(colors?11:8)*4);
    assert.ok(stats.memoryBytes<=pages*65536);
    previous=stats.copiedBytes;
  }
});

test('raising the heap just past the field size still permits a sparse surface window',()=>{
  for(const [size,pages,colors] of [[48,7,false],[48,27,true],[64,17,false],[64,65,true]]){
    const {wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
    const [actual,expected]=pair(size,7,100),run=polygonize(actual,pages,wasm);
    const raw=actual.field.byteLength+(colors?actual.palette.byteLength:0);
    const fixed=oracle.edgeTable.byteLength+oracle.triTable.byteLength+4*(6+Math.ceil(size**3/16));
    assert.ok(raw<=pages*65536 && raw+fixed>pages*65536);
    for(const o of [actual,expected]){
      o.enableColors=colors;
      const q=(size/2)*(o.zd+o.yd+1);
      o.field[q]=100;
      o.normal_cache[3*q]=17;
      o.palette[q*3]=.75;
    }
    assert.equal(run(),true,`${pages} pages: ${marchingCubesDiagnostics(actual).lastFailure}`);
    expected.update();sameEffect(actual,expected);
    assert.ok(actual.count>0 && marchingCubesDiagnostics(actual).kernel.memoryBytes<=pages*65536);
  }
});

test('a compact normal cache follows a moving surface window without publishing stale gradients',()=>{
  for(const [pages,colors] of [[1,false],[3,true]]){
    const {wasm}=compileMarchingCubesKernel({maxMemoryPages:pages});
    const [actual,expected]=pair(48,7,100),run=polygonize(actual,pages,wasm);
    const {yd,zd}=actual,cache=actual.normal_cache;
    let previous=0,reads=0;
    Object.defineProperty(actual.positionArray,'byteLength',{get(){reads++;return 0;}});
    for(const z of [34,4,34]){
      // Shrink the surface without changing the mask allocation size.
      const q=z*zd+20*yd+21,wide=z===34,points=4*zd+2*yd+3+(wide?1:0);
      for(const o of [actual,expected]){
        o.enableColors=colors;
        o.field.fill(0);o.field[q]=100;o.field[q-2*zd]=3;o.field[q+2*zd]=7;
        if(wide)o.field[q+1]=110;
        o.palette[q*3]=.75;
        o.normal_cache.fill(-0);
        o.normal_cache[0]=42; // A live sentinel outside the window.
        o.normal_cache[3*(q+12)+1]=19; // Untouched inside the window.
      }
      assert.equal(run(),true,marchingCubesDiagnostics(actual).lastFailure);
      expected.update();sameEffect(actual,expected);
      assert.equal(actual.normal_cache,cache);
      const stats=marchingCubesDiagnostics(actual).kernel;
      const fixed=oracle.edgeTable.byteLength+oracle.triTable.byteLength+6*36*4+(wide?13:9)*4;
      const mask=4*(6+Math.ceil(points/16));
      assert.equal(stats.copiedBytes-previous,fixed+points*(colors?16:4)+2*mask+actual.count*(colors?11:8)*4);
      assert.ok(stats.memoryBytes<=pages*65536);
      previous=stats.copiedBytes;
      cache[3*q]=NaN; // The dense cache is now required but cannot fit.
      const before=snapshot(actual);
      assert.equal(run(),false);
      assert.equal(marchingCubesDiagnostics(actual).lastFailure,'KERNEL_MEMORY_LIMIT');
      unchanged(actual,before);
    }
    assert.equal(reads,0);
  }
});

test('cropping cannot hide aliases in a skipped part of the field or cache',()=>{
  const [effect]=pair(32,7,100),run=polygonize(effect);
  effect.field[16*effect.zd+16*effect.yd+16]=100;
  const positions=effect.positionArray;
  for(const owner of [effect.field,effect.normal_cache,effect.palette]){
    effect.positionArray=owner.subarray(0,positions.length);
    const before=snapshot(effect);
    assert.equal(run(),false);unchanged(effect,before);
    assert.equal(marchingCubesDiagnostics(effect).lastFailure,'KERNEL_ARRAY_ALIAS');
  }
  effect.positionArray=positions;
  assert.equal(run(),true);
});

test('sparse cases straddle word and row boundaries in source order and refresh after edits',()=>{
  const [actual,expected]=pair(67,7,500),run=polygonize(actual);
  const points=[[1,1,1],[32,2,2],[33,3,2],[63,64,63],[65,65,65]];
  for(const o of [actual,expected]){
    o.isolation=0;
    o.field=new Float32Array(new ArrayBuffer(o.size3*4+16),8,o.size3);
    o.field.fill(-1);
    for(const [x,y,z] of points)o.field[x+y*o.yd+z*o.zd]=x===33?NaN:-0;
    for(let i=0;i<o.palette.length;i++)o.palette[i]=(i%41)/47;
  }
  assert.equal(run(),true);expected.update();sameEffect(actual,expected);
  // Two extreme points each touch one cube. Three interior points each
  // touch eight, with two shared by the adjacent points at X=32 and 33.
  const cases=2+3*8-2;
  const fixed=actual.field.byteLength+2*actual.normal_cache.byteLength+actual.palette.byteLength+
    oracle.edgeTable.byteLength+oracle.triTable.byteLength+6*36*4;
  assert.equal(marchingCubesDiagnostics(actual).kernel.copiedBytes,fixed+actual.count*11*4+(cases+1)*4);
  for(const o of [actual,expected])o.field.fill(-1);
  const previous=marchingCubesDiagnostics(actual).kernel.copiedBytes;
  assert.equal(run(),true);expected.update();sameEffect(actual,expected);
  assert.equal(actual.count,0);
  assert.equal(marchingCubesDiagnostics(actual).kernel.copiedBytes-previous,
    oracle.edgeTable.byteLength+oracle.triTable.byteLength+6*36*4+4);
});

test('edited uniform cases still update private edge history on an otherwise empty volume',()=>{
  const [actual,expected]=pair(16,7,10),run=polygonize(actual);
  for(const mask of [0,255]){
    const saved=oracle.edgeTable[mask];
    try{
      oracle.edgeTable[mask]=1;
      for(const o of [actual,expected]){
        o.isolation=mask===0?-1:10000;
        for(let i=0;i<o.field.length;i++)o.field[i]=i;
      }
      assert.equal(run(),true);expected.update();sameEffect(actual,expected);
      assert.notEqual(actual.__f3dLists[0][0],0);
    }finally{oracle.edgeTable[mask]=saved;}
  }
});

test('a failed sparse update publishes nothing and a dense volume can return to sparse traversal',()=>{
  const [actual,expected]=pair(16,0,5000),run=polygonize(actual);
  const positions=actual.positionArray;
  actual.positionArray=new Float32Array(9);
  actual.field[8+8*actual.yd+8*actual.zd]=100;
  const before=snapshot(actual);
  assert.equal(run(),false);unchanged(actual,before);
  assert.equal(marchingCubesDiagnostics(actual).lastFailure,'KERNEL_EXECUTION_FAILED');
  actual.positionArray=positions;
  for(const o of [actual,expected]){
    for(let i=0;i<o.field.length;i++)o.field[i]=i%2?100:0;
  }
  assert.equal(run(),true);expected.update();sameEffect(actual,expected);
  for(const o of [actual,expected]){o.reset();o.field[1+o.yd+o.zd]=100;}
  assert.equal(run(),true);expected.update();sameEffect(actual,expected);
});

test('deterministic bounded artifact uses the existing host ABI and no host imports',()=>{
  assert.deepEqual(artifact.wasm,compileMarchingCubesKernel().wasm);
  assert.equal(WebAssembly.validate(artifact.wasm),true);
  assert.deepEqual(WebAssembly.Module.imports(new WebAssembly.Module(artifact.wasm)),[]);
  assert.deepEqual(artifact.manifest.parameters.map(p=>p.type),MARCHING_CUBES_PARAMETERS);
  assert.equal(artifact.manifest.version,9);assert.equal(artifact.manifest.resultType,'f64');
  assert.equal(artifact.manifest.automaticRouteAdmission,false);
  assert.equal(artifact.manifest.loopCount,4);assert.equal(artifact.manifest.maxLoopDepth,4);
  assert.equal(artifact.manifest.mathIntrinsics,undefined);
});
