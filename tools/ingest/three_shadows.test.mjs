/** Executes the real source shadow owner and receiver composition, with recorded
 * GPU allocation and small source fixtures. Not retained-Three/WGSL execution.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs/promises';
import {SHADOW_UNIFORM_BYTES, packProjectedShadow} from './animation_shadow_receiver.mjs';
const key = '__f3d_source_shadow_tests__';
const data = text => 'data:text/javascript,' + encodeURIComponent(text);
const stub = data(`export const createGpuAnimationShadowMap=(...a)=>globalThis.${key}(...a);`);
const source = (await fs.readFile(new URL('./three_shadows.mjs', import.meta.url), 'utf8'))
  .replace("'./animation_shadow.mjs'", JSON.stringify(stub))
  .replace("'./gpu_device_loss.mjs'", JSON.stringify(new URL('./gpu_device_loss.mjs', import.meta.url).href));
const {inspectThreeShadow, createGpuThreeShadow, withThreeShadowReceivers, buildStaticShadowSignature} = await import(data(source));
const code = name => ({code: 'THREE_SHADOW_' + name});
const identity = () => [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
class Matrix4 {
  elements = identity();
  multiplyMatrices(a,b) {
    const out=Array(16).fill(0);
    for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)out[c*4+r]+=a.elements[k*4+r]*b.elements[c*4+k];
    this.elements=out;return this;
  }
}
class Frustum {}
class Camera {constructor(){this.projectionMatrix=new Matrix4();this.matrixWorldInverse=new Matrix4();this.coordinateSystem=2000;}}
class DirectionalLightShadow {
  constructor(){Object.assign(this,{camera:new Camera(),bias:0,normalBias:0,intensity:1,radius:1,autoUpdate:true,needsUpdate:false,mapSize:{x:32,y:16},frustum:new Frustum(),updates:0});this.camera.isOrthographicCamera=true;}
  getViewportCount(){return 1;}getFrustum(){return this.frustum;}updateMatrices(){this.updates++;}
}
class SpotLightShadow extends DirectionalLightShadow {constructor(){super();Object.assign(this,{focus:1,aspect:1});this.camera.isOrthographicCamera=false;this.camera.isPerspectiveCamera=true;}}
class DirectionalLight {constructor(){this.isDirectionalLight=true;this.shadow=new DirectionalLightShadow();}}
class SpotLight {constructor(){this.isSpotLight=true;this.shadow=new SpotLightShadow();}}
const THREE={REVISION:'186',Matrix4,Frustum,Camera,DirectionalLight,DirectionalLightShadow,SpotLight,SpotLightShadow,WebGLCoordinateSystem:2000,WebGPUCoordinateSystem:2001};
function deferred(){let resolve;const promise=new Promise(r=>{resolve=r;});return {promise,resolve};}
const tick=()=>new Promise(r=>setImmediate(r));
function setup(light=new DirectionalLight()){
  const calls=[],controls={ready:null,idle:null,register:null,fail:null},device={limits:{maxTextureDimension2D:4096}};
  let snapshot=null;
  const map={disposed:false,failed:false,allocatedBytes:4096,version:0,
    async addMesh(gpu,material){calls.push(['register',gpu,material]);const mesh={disposed:false,dispose(){this.disposed=true;calls.push(['caster-dispose']);}};
      if(controls.register)await controls.register.promise;return mesh;},
    render(frame){calls.push(['render',frame]);if(controls.fail)throw controls.fail;this.version++;
      snapshot=Object.freeze({view:{},sampler:{},width:32,height:16,version:this.version,viewProjection:Object.freeze([...frame.viewProjection])});},
    sample(d){assert.equal(d,device);if(controls.stale)throw Error('core pose dependency became stale');return snapshot;},
    whenIdle(){return controls.idle?.promise??Promise.resolve();},
    dispose(){this.disposed=true;calls.push(['dispose']);},
  };
  globalThis[key]=async(d,options)=>{assert.equal(d,device);calls.push(['create',options]);if(controls.ready)await controls.ready.promise;return map;};
  return {calls,controls,device,map,light};
}
const create=(h,opts={})=>createGpuThreeShadow(h.device,h.light,{three:THREE,...opts});
const count=(h,name)=>h.calls.filter(c=>c[0]===name).length;

test('native projected source metadata and core allocation options are explicit',async()=>{
  const h=setup();assert.deepEqual(inspectThreeShadow(h.light,THREE).signature,[h.light,h.light.shadow,h.light.shadow.camera,32,16]);
  const o=await create(h,{maxBytes:8192,maxDraws:8,maxMeshes:4});
  assert.deepEqual(h.calls[0][1],{width:32,height:16,maxBytes:8192,maxDraws:8,maxMeshes:4,label:'f3d-three-shadow',filter:'linear',alphaTextureComponent:'g'});
  assert.equal(o.allocatedBytes,4096);o.dispose();assert.equal(o.allocatedBytes,0);
  const hRed=setup();const oRed=await create(hRed,{alphaTextureComponent:'r'});
  assert.equal(hRed.calls[0][1].alphaTextureComponent,'r');oRed.dispose();
});
test('WebGL light depth remaps to zero-to-one while existing WebGPU projections do not',async()=>{
  for(const coordinateSystem of [2000,2001]){
    const h=setup();h.light.shadow.camera.coordinateSystem=coordinateSystem;const o=await create(h),f=o.capture();
    assert.equal(f.viewProjection[10],coordinateSystem===2000?0.5:1);assert.equal(f.viewProjection[14],coordinateSystem===2000?0.5:0);
    assert.equal(h.light.shadow.updates,1);o.dispose();
  }
});
test('source bias sign, intensity and normal bias feed the selected receiver light',async()=>{
  const h=setup();Object.assign(h.light.shadow,{bias:-0.003,normalBias:0.02,intensity:0.4});const o=await create(h),f=o.capture();
  assert.throws(()=>o.descriptor(f,2),code('FRAME'));o.render(f,[]);
  assert.deepEqual(o.descriptor(f,2),{map:o,lightIndex:2,bias:0.003,normalBias:0.02,strength:0.4,filter:'vogel5',radius:1});
  assert.equal(o.sample(h.device).version,1);assert.equal(o.renderCount,1);o.dispose();
});
test('automatic directional PCSS uses a receiver plane and honors subsequent source bias edits',async()=>{
  const h=setup(),o=await create(h,{filter:'pcss',synthesized:true,overrideBias:-0.0004});
  const packed=new Float32Array(SHADOW_UNIFORM_BYTES/4), lights=new Float32Array(24);
  lights[4]=1;
  function capture(){
    const frame=o.capture();
    o.render(frame,[]);
    const desc=o.descriptor(frame,0);
    packProjectedShadow(h.device,desc,lights,packed,(_,msg)=>assert.fail(msg));
    return [desc.bias,desc.normalBias,packed[23]];
  }
  try {
    assert.deepEqual(capture(),[0,0,4]);
    h.light.shadow.bias=-0.001;
    assert.deepEqual(capture(),[0.001,0,3]);
    h.light.shadow.bias=0;
    h.light.shadow.normalBias=0.005;
    assert.deepEqual(capture(),[0,0.005,3]);
    h.light.shadow.normalBias=0;
    assert.deepEqual(capture(),[0,0,4]);
    lights[15]=2;
    assert.throws(capture,/orthographic directional PCSS/);
  } finally {o.dispose();}
});
test('spot source cameras use their actual native update hook',async()=>{
  const h=setup(new SpotLight()),o=await create(h),f=o.capture();o.render(f,[]);assert.equal(h.light.shadow.updates,1);o.dispose();
});
test('point lights, cascades, shader nodes and custom shadow hooks refuse before allocation',async()=>{
  const mutations=[h=>h.light={isPointLight:true},h=>h.light.shadow.radius=-1,h=>h.light.shadow.biasNode={},
    h=>h.light.shadow.getViewportCount=()=>6,h=>h.light.shadow.updateMatrices=()=>{}];
  for(const mutate of mutations){const h=setup();mutate(h);await assert.rejects(create(h),e=>e.code?.startsWith('THREE_SHADOW_'));assert.equal(count(h,'create'),0);}
});
test('camera clip convention, radiance factors and map dimensions are validated before allocation',async()=>{
  for(const mutate of [h=>h.light.shadow.camera.reversedDepth=true,h=>h.light.shadow.camera.coordinateSystem=7,
    h=>h.light.shadow.intensity=2,h=>h.light.shadow.bias=Infinity,h=>h.light.shadow.mapSize.x=0,
    h=>h.light.shadow.autoUpdate=1]){
    const h=setup();mutate(h);await assert.rejects(create(h),e=>e.code?.startsWith('THREE_SHADOW_'));assert.equal(count(h,'create'),0);
  }
});
test('manual first frame requires needsUpdate; publication acknowledges only successful submissions',async()=>{
  const h=setup();h.light.shadow.autoUpdate=false;const o=await create(h);
  assert.throws(()=>o.capture(),code('UNRENDERED'));h.light.shadow.needsUpdate=true;const f=o.capture();
  h.controls.fail=new Error('draw rejected');assert.throws(()=>o.render(f,[]),/draw rejected/);assert.equal(h.light.shadow.needsUpdate,true);
  h.controls.fail=null;o.render(f,[]);assert.equal(h.light.shadow.needsUpdate,false);assert.equal(o.version,1);o.dispose();
});
test('frozen maps retain their last real snapshot even after core pose dependencies change',async()=>{
  const h=setup(),o=await create(h);o.render(o.capture(),[]);const old=o.sample(h.device);
  h.light.shadow.autoUpdate=false;h.controls.stale=true;const f=o.capture();assert.equal(f.update,false);
  o.render(f,[]);assert.equal(o.sample(h.device),old);assert.equal(count(h,'render'),1);
  h.controls.stale=false;h.light.shadow.needsUpdate=true;o.render(o.capture(),[]);assert.notEqual(o.sample(h.device),old);o.dispose();
});
test('queued single-map refresh belongs to its captured frame and failed publication disarms hits', async () => {
  const h = setup(), owner = await create(h, {staticCache: true});
  const shadow = h.light.shadow;
  try {
    const initial = owner.capture();
    shadow.needsUpdate = true;
    owner.render(initial, []);
    assert.equal(shadow.needsUpdate, true, 'an older render cannot consume a later request');
    const refresh = owner.capture();
    shadow.needsUpdate = false;
    owner.render(refresh, []);
    assert.equal(owner.renderCount, 2);
    owner.render(owner.capture(), []);
    assert.equal(owner.cachedHitCount, 1);
    shadow.autoUpdate = false;
    owner.render(owner.capture(), []);
    assert.equal(owner.renderCount, 2);
    shadow.needsUpdate = true;
    h.controls.stale = true;
    assert.throws(() => owner.render(owner.capture(), []), /became stale/);
    assert.equal(shadow.needsUpdate, true);
    shadow.autoUpdate = true;
    shadow.needsUpdate = h.controls.stale = false;
    owner.render(owner.capture(), []);
    assert.equal(owner.renderCount, 3, 'write before sample failure invalidates the prior key');
    assert.equal(owner.cachedHitCount, 1);
  } finally { owner.dispose(); }
});
test('frozen frames reject submitted casters, and unknown or consumed frames reject',async()=>{
  const h=setup(),o=await create(h),f=o.capture();assert.throws(()=>o.render({},[]),code('FRAME'));o.render(f,[]);
  assert.throws(()=>o.render(f,[]),code('FRAME'));h.light.shadow.autoUpdate=false;
  assert.throws(()=>o.render(o.capture(),[{}]),code('FRAME'));o.dispose();
});
test('resizing or replacing the source camera requires preparation, scalar camera changes stay live',async()=>{
  const h=setup(),o=await create(h);h.light.shadow.camera.projectionMatrix.elements[0]=2;assert.equal(o.matches(),true);
  assert.equal(o.capture().viewProjection[0],2);h.light.shadow.mapSize.x=64;
  assert.equal(o.matches(),false);assert.throws(()=>o.capture(),code('PREPARE'));o.dispose();
});
test('map extent changes during allocation reject and retire the unpublished owner',async()=>{
  const h=setup();h.controls.ready=deferred();const pending=create(h);h.light.shadow.mapSize.x=64;h.controls.ready.resolve();
  await assert.rejects(pending,code('PREPARE'));assert.equal(count(h,'dispose'),1);
});
test('abort ends stalled allocation and disposes the late native map exactly once',async()=>{
  const h=setup(),abort=new AbortController();h.controls.ready=deferred();const pending=create(h,{signal:abort.signal});
  abort.abort();await assert.rejects(pending,code('ABORTED'));h.controls.ready.resolve();await tick();assert.equal(count(h,'dispose'),1);
});
test('pre-aborted construction never creates native resources',async()=>{
  const h=setup(),abort=new AbortController();abort.abort();await assert.rejects(create(h,{signal:abort.signal}),code('ABORTED'));assert.equal(h.calls.length,0);
});
test('disposal ends idle and registration waits; late caster ownership is released',async()=>{
  const h=setup(),o=await create(h);h.controls.idle=deferred();h.controls.register=deferred();
  const idle=o.whenIdle(),registration=o.addMesh({},{});o.dispose();
  await assert.rejects(idle,code('DISPOSED'));await assert.rejects(registration,code('DISPOSED'));
  h.controls.register.resolve();await tick();assert.equal(count(h,'caster-dispose'),1);assert.equal(count(h,'dispose'),1);
});
test('native terminal failures are observable and release resources',async()=>{
  const h=setup(),o=await create(h);h.map.failed=true;assert.throws(()=>o.capture(),code('DEVICE'));assert.equal(o.failed,true);assert.equal(count(h,'dispose'),1);o.dispose();
});
test('nonfinite camera output does not submit a shadow pass',async()=>{
  const h=setup(),o=await create(h);h.light.shadow.camera.projectionMatrix.elements[0]=NaN;
  assert.throws(()=>o.capture(),code('VALUE'));assert.equal(count(h,'render'),0);o.dispose();
});
function colorRecorder(){
  const frames=[];const renderer={disposed:false,failed:false,allocatedBytes:4096,drawCallCount:0,bundleDiagnostics:{reuses:0},
    addMesh(g,o){return Promise.resolve({g,o});},render(frame){frames.push(frame);this.drawCallCount=frame.draws.length;},
    whenIdle(){return Promise.resolve();},dispose(){this.disposed=true;}};
  return {frames,renderer,wrapped:withThreeShadowReceivers(renderer,8)};
}
const colorFrame=draws=>({draws,shadow:{map:{}},colorView:{},depthView:{},resolveTarget:{},loadOp:'clear',depthLoadOp:'clear',clearColor:[1,0,0,1]});
test('receiver spans preserve exact global draw order and load prior color/depth/MSAA storage',()=>{
  const {frames,wrapped}=colorRecorder(),flags=[false,true,true,false,true];const input=colorFrame(flags.map((v,i)=>({mesh:i,receiveShadow:v})));
  wrapped.render(input);assert.deepEqual(frames.map(f=>f.draws.map(d=>d.mesh)),[[0],[1,2],[3],[4]]);
  assert.deepEqual(frames.map(f=>f.shadow!==null),[false,true,false,true]);
  assert.equal(frames[0].loadOp,'clear');assert.ok(frames.slice(1).every(f=>f.loadOp==='load'&&f.depthLoadOp==='load'));
  assert.ok(frames.every(f=>f.resolveTarget===input.resolveTarget));assert.equal(wrapped.drawCount,5);assert.equal(wrapped.drawCallCount,5);assert.equal(wrapped.colorPassCount,4);
  assert.ok(input.draws.every(d=>Object.hasOwn(d,'receiveShadow')));assert.ok(frames.every(f=>f.draws.every(d=>!Object.hasOwn(d,'receiveShadow'))));
});
test('all receivers, absent shadow maps and empty frames each use a single core pass',()=>{
  for(const input of [colorFrame([{mesh:1,receiveShadow:true},{mesh:2,receiveShadow:true}]),
    {...colorFrame([{mesh:1,receiveShadow:true},{mesh:2,receiveShadow:false}]),shadow:null},colorFrame([])]){
    const {frames,wrapped}=colorRecorder();wrapped.render(input);assert.equal(frames.length,1);assert.equal(wrapped.colorPassCount,1);
  }
});
test('invalid later receiver flags and total draw capacity reject before any span submits',()=>{
  const {frames,wrapped}=colorRecorder();
  assert.throws(()=>wrapped.render(colorFrame([{mesh:1,receiveShadow:true},{mesh:2,receiveShadow:1}])),code('FRAME'));
  assert.throws(()=>wrapped.render(colorFrame(Array.from({length:9},()=>({mesh:1,receiveShadow:true})))),code('LIMIT'));assert.equal(frames.length,0);
});
test('a new logical frame starts with its own clear operations, not the previous last-span loads',()=>{
  const {frames,wrapped}=colorRecorder();const f=colorFrame([{mesh:1,receiveShadow:true},{mesh:2,receiveShadow:false}]);
  wrapped.render(f);wrapped.render(f);assert.deepEqual(frames.map(f=>f.loadOp),['clear','load','clear','load']);
});
test('partial color submission is terminal rather than pretending frame rollback',()=>{
  const {frames,renderer,wrapped}=colorRecorder();const render=renderer.render.bind(renderer);
  renderer.render=f=>{if(frames.length)throw Error('later draw rejected');render(f);};
  assert.throws(()=>wrapped.render(colorFrame([{mesh:1,receiveShadow:true},{mesh:2,receiveShadow:false}])),/later draw rejected/);
  assert.equal(wrapped.failed,true);assert.equal(renderer.disposed,true);assert.throws(()=>wrapped.render(colorFrame([])),/later draw rejected/);
});
test('first-span host rejection remains retryable and ownership methods delegate',async()=>{
  const {renderer,wrapped}=colorRecorder(),render=renderer.render;renderer.render=()=>{throw Error('host validation');};
  assert.throws(()=>wrapped.render(colorFrame([])),/host validation/);assert.equal(wrapped.failed,false);renderer.render=render;
  assert.deepEqual(await wrapped.addMesh(1,2),{g:1,o:2});await wrapped.whenIdle();wrapped.dispose();assert.equal(renderer.disposed,true);
});

test('opt-in PCSS filter and directional texel snapping keep parity default unchanged while snapping ortho shadow origin to integer texels',async()=>{
  const h=setup();
  h.light.shadow.camera.coordinateSystem=THREE.WebGPUCoordinateSystem;
  h.light.shadow.camera.matrixWorldInverse.elements=[1,0,0,0,0,1,0,0,0,0,1,0,0.1234,-0.2789,0,1];
  const pcss=await create(h,{filter:'pcss',texelSnap:true});
  const frame=pcss.capture();
  pcss.render(frame,[]);
  const desc=pcss.descriptor(frame,0);
  assert.equal(desc.filter,'pcss');
  // World origin projected into 32x16 shadow map texels MUST land on exact integer texels!
  const texelX=frame.viewProjection[12]*16;
  const texelY=frame.viewProjection[13]*8;
  assert.ok(Math.abs(texelX-Math.round(texelX))<1e-5,`expected snapped texelX, got ${texelX}`);
  assert.ok(Math.abs(texelY-Math.round(texelY))<1e-5,`expected snapped texelY, got ${texelY}`);
  pcss.dispose();

  // Default parity keeps filter='vogel5' and unsnapped matrix
  const hPar=setup();
  hPar.light.shadow.camera.coordinateSystem=THREE.WebGPUCoordinateSystem;
  hPar.light.shadow.camera.matrixWorldInverse.elements=[1,0,0,0,0,1,0,0,0,0,1,0,0.1234,-0.2789,0,1];
  const par=await create(hPar);
  const pf=par.capture();par.render(pf,[]);
  assert.equal(par.descriptor(pf,0).filter,'vogel5');
  assert.ok(Math.abs(pf.viewProjection[12]-0.1234)<1e-6);
  par.dispose();

  // Perspective SpotLight with texelSnap:true must NOT apply orthographic snap to clip.elements[12..13]
  const hSpot=setup(new SpotLight());
  hSpot.light.shadow.camera.coordinateSystem=THREE.WebGPUCoordinateSystem;
  hSpot.light.shadow.camera.projectionMatrix.elements=[1,0,0,0,0,1,0,0,0,0,-1,-1,0,0,-0.2,0];
  hSpot.light.shadow.camera.matrixWorldInverse.elements=[1,0,0,0,0,1,0,0,0,0,1,0,0.1234,-0.2789,0,1];
  const spotUn=await create(hSpot,{texelSnap:false});
  const spotSn=await create(hSpot,{filter:'pcss',texelSnap:true});
  assert.deepEqual(spotSn.capture().viewProjection,spotUn.capture().viewProjection);
  spotUn.dispose();spotSn.dispose();
});

test('layered spots preserve packet indices and reject stale maps and invalid light assignments', () => {
  let snapshot = Object.freeze({view: {}, sampler: {}, version: 1, width: 1024, height: 1024,
    viewDimension: '2d-array', arrayLayers: 3, viewProjection: identity()});
  const map = {sample: () => snapshot, whenIdle: async () => {}};
  const lighting = new Float32Array(8 + 64 * 16), out = new Float32Array(3 * SHADOW_UNIFORM_BYTES / 4);
  lighting[4] = 64;
  const spots = [63, 0, 9].map((lightIndex, i) => {
    lighting[8 + 16 * lightIndex + 7] = 2;
    const viewProjection = identity();
    viewProjection[12] = i + 1;
    return {lightIndex, viewProjection, filter: 'pcss', bias: i / 8};
  });
  const fail = (code, message) => { throw Object.assign(new Error(message), {code}); };
  const pack = layers => packProjectedShadow({limits: {maxTextureDimension2D: 4096}},
    {map, spots: layers}, lighting, out, fail, true);
  const invalid = {code: 'ANIMATION_RENDER_SHADOW'};
  const {check} = pack(spots);
  for (const [i, spot] of spots.entries()) {
    const base = 24 * i;
    assert.deepEqual([out[base + 12], out[base + 16], out[base + 17], out[base + 23]],
      [i + 1, spot.lightIndex, spot.bias, 3]);
  }
  check();
  pack(spots.slice(0, 1));
  assert.ok(out.subarray(24).every(word => word === 0));
  for (const layers of [[], [...spots, spots[0]], [spots[0], spots[0]], [{...spots[0], lightIndex: 1}],
    [{...spots[0], lightIndex: 64}], [{...spots[0], viewProjection: Array(16)}], [{...spots[0], map}]])
    assert.throws(() => pack(layers), invalid);
  snapshot = Object.freeze({...snapshot, version: 2, arrayLayers: 1});
  assert.throws(check, invalid);
  assert.throws(() => pack(spots), invalid);
});

test('packProjectedShadow encodes bottom-left glFragHeight for WebGL Vogel/IGN parity and rejects invalid heights', () => {
  const snap = Object.freeze({view: {}, sampler: {}, version: 1, width: 512, height: 512,
    viewProjection: Object.freeze([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1])});
  const map = {sample: () => snap, whenIdle: () => Promise.resolve()};
  const device = {limits: {maxTextureDimension2D: 8192}};
  const lighting = new Float32Array(64);
  lighting[4] = 1; lighting[8 + 7] = 0;
  const fail = (code, msg) => { throw Object.assign(new Error(msg), {code}); };
  assert.equal(SHADOW_UNIFORM_BYTES, 96);
  const outGpu = new Float32Array(SHADOW_UNIFORM_BYTES / 4);
  packProjectedShadow(device, {map, lightIndex: 0, filter: 'vogel5', radius: 4}, lighting, outGpu, fail);
  assert.equal(outGpu[21], 0);
  const outGl = new Float32Array(SHADOW_UNIFORM_BYTES / 4);
  packProjectedShadow(device, {map, lightIndex: 0, filter: 'vogel5', radius: 4, glFragHeight: 240}, lighting, outGl, fail);
  assert.equal(outGl[21], 240);
  const outPcf = new Float32Array(SHADOW_UNIFORM_BYTES / 4);
  packProjectedShadow(device, {map, lightIndex: 0, filter: 'pcf3x3', radius: 1, glFragHeight: 240}, lighting, outPcf, fail);
  assert.equal(outPcf[21], 1 / 512);
  assert.throws(() => packProjectedShadow(device, {map, lightIndex: 0, glFragHeight: -1}, lighting, outGl, fail), {code: 'ANIMATION_RENDER_SHADOW'});
  assert.throws(() => packProjectedShadow(device, {map, lightIndex: 0, glFragHeight: Number.NaN}, lighting, outGl, fail), {code: 'ANIMATION_RENDER_SHADOW'});
});

test('F3D-VQ2.1: buildStaticShadowSignature invalidates on geometry/pose/instance/texture versions, drawRange, baseColor, uvTransform, mapTransforms, clippingPlanes, and cascade viewports', () => {
  const frame = {viewProjection: identity()};
  const mesh = {id: 'caster-1'};
  const gpu = {version: 1, poseVersion: 1};
  const instances = {version: 1, activeCount: 8};
  const baseColorTexture = {version: 1};
  const alphaTexture = {version: 1};
  const resolveMeta = m => (m === mesh ? {gpu, instances, baseColorTexture, alphaTexture} : null);
  const baseDraw = () => ({
    mesh,
    worldMatrix: identity(),
    first: 0,
    count: 36,
    instanceCount: 1,
    alphaCutoff: 0.5,
    baseColor: [1, 1, 1, 0.9],
    uvTransform: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    mapTransforms: {alphaMap: [1, 0, 0, 0, 1, 0, 0, 0, 1]},
    clippingPlanes: [[0, 1, 0, -0.5]],
    clipIntersection: false,
  });

  const sigBase = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta);
  assert.deepEqual(sigBase, buildStaticShadowSignature(frame, [baseDraw()], resolveMeta), 'identical inputs must match');
  assert.equal(buildStaticShadowSignature(frame, [baseDraw()], resolveMeta, sigBase), sigBase);
  const solid = changes => buildStaticShadowSignature(frame, [{mesh, worldMatrix: identity(), first: 0, count: 36,
    baseColor: [1, 0, 0, 1], ...changes}], () => ({gpu, solidDepth: true}));
  assert.deepEqual(solid({}), solid({baseColor: [0, 1, 0, 1]}), 'opaque paint has no depth input');
  for (const change of [{first: 3}, {count: 6}, {flipShadowSide: true}, {hashedAlpha: true},
    {clippingPlanes: [[1, 0, 0, -1]]}]) assert.notDeepEqual(solid({}), solid(change));

  const mutations = [
    ['hashedAlpha', () => buildStaticShadowSignature(frame, [{...baseDraw(), hashedAlpha: true}], resolveMeta)],
    ['gpu.version', () => { gpu.version = 2; const s = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta); gpu.version = 1; return s; }],
    ['gpu.poseVersion', () => { gpu.poseVersion = 2; const s = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta); gpu.poseVersion = 1; return s; }],
    ['instances.version', () => { instances.version = 2; const s = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta); instances.version = 1; return s; }],
    ['instances.activeCount', () => { instances.activeCount = 4; const s = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta); instances.activeCount = 8; return s; }],
    ['baseColorTexture.version', () => { baseColorTexture.version = 2; const s = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta); baseColorTexture.version = 1; return s; }],
    ['alphaTexture.version', () => { alphaTexture.version = 2; const s = buildStaticShadowSignature(frame, [baseDraw()], resolveMeta); alphaTexture.version = 1; return s; }],
    ['first', () => buildStaticShadowSignature(frame, [{...baseDraw(), first: 3}], resolveMeta)],
    ['count', () => buildStaticShadowSignature(frame, [{...baseDraw(), count: 18}], resolveMeta)],
    ['baseColor alpha', () => buildStaticShadowSignature(frame, [{...baseDraw(), baseColor: [1, 1, 1, 0.4]}], resolveMeta)],
    ['uvTransform', () => buildStaticShadowSignature(frame, [{...baseDraw(), uvTransform: [2, 0, 0, 0, 1, 0, 0, 0, 1]}], resolveMeta)],
    ['mapTransforms', () => buildStaticShadowSignature(frame, [{...baseDraw(), mapTransforms: {alphaMap: [1, 0, 0.25, 0, 1, 0, 0, 0, 1]}}], resolveMeta)],
    ['clippingPlanes', () => buildStaticShadowSignature(frame, [{...baseDraw(), clippingPlanes: [[0, 1, 0, -1.25]]}], resolveMeta)],
    ['clipIntersection', () => buildStaticShadowSignature(frame, [{...baseDraw(), clipIntersection: true}], resolveMeta)],
    ['alphaCutoff', () => buildStaticShadowSignature(frame, [{...baseDraw(), alphaCutoff: 0.25}], resolveMeta)],
    ['worldMatrix', () => { const m = identity(); m[12] = 0.5; return buildStaticShadowSignature(frame, [{...baseDraw(), worldMatrix: m}], resolveMeta); }],
  ];
  for (const [label, makeSig] of mutations) {
    assert.notDeepEqual(makeSig(), sigBase, `static shadow signature MUST invalidate when ${label} changes`);
  }
  const cFrameA = {cascades: [{viewProjection: identity(), viewport: [0, 0, 256, 256]}]};
  const cFrameB = {cascades: [{viewProjection: identity(), viewport: [256, 0, 256, 256]}]};
  assert.notDeepEqual(
    buildStaticShadowSignature(cFrameA, [baseDraw()], resolveMeta),
    buildStaticShadowSignature(cFrameB, [baseDraw()], resolveMeta),
    'static shadow signature MUST invalidate when cascade viewport changes',
  );
});

test('tiled projections, implicit caster matrices and mobility keys retain sub-f32 edits', () => {
  const viewProjection = identity(), worldMatrix = identity();
  const frame = {cascades: [{viewProjection, viewport: [0,0,32,32]}]};
  const mesh = {}, gpu = {worldMatrix};
  const meta = key => key === mesh ? {gpu, solidDepth: true} : null;
  viewProjection[12] = -(2 ** 24);
  worldMatrix[12] = 2 ** 24;
  const read = old => buildStaticShadowSignature(frame, [mesh], meta, old);
  const original = Object.freeze(read());
  viewProjection[12] -= .5;
  assert.notEqual(read(original), original);
  viewProjection[12] += .5;
  assert.equal(read(original), original);
  const explicit = [{mesh, worldMatrix}];
  const mobility = buildStaticShadowSignature({}, explicit, meta);
  worldMatrix[12] += .5;
  assert.notEqual(read(original), original);
  assert.notDeepEqual(buildStaticShadowSignature({}, explicit, meta), mobility);
  assert.notDeepEqual(buildStaticShadowSignature(frame, [{mesh}], meta), original);
});

test('a held actor pose can reuse depth only while submitted vertices and world both match',()=>{
  const frame={viewProjection:identity()},mesh={};
  const gpu={version:0,poseVersion:1,vertexVersion:0,worldMatrix:identity()};
  const read=(prev,sceneDeformer=false)=>buildStaticShadowSignature(frame,[{mesh}],()=>({gpu,sceneDeformer}),prev);
  const standalone=read(null),held=read(null,true);
  gpu.version++;gpu.poseVersion++;
  assert.equal(read(held,true),held);
  assert.notEqual(read(standalone),standalone,'unowned outputs keep the conservative key');
  gpu.worldMatrix[12]=2;
  assert.notEqual(read(held,true),held,'world-only movement');
  gpu.worldMatrix[12]=0;
  gpu.vertexVersion++;
  assert.notEqual(read(held,true),held,'same matrix with a changed palette or morph');
});

test('Static shadow hits share only complete signatures and a failed replacement leaves the prior map valid', () => {
  const frame = {viewProjection: identity()};
  const gpu = {version: 1}, meta = {gpu, solidDepth: true};
  const draws = Array.from({length: 128}, () => ({mesh: {}, worldMatrix: identity(), first: 0, count: 36}));
  const read = previous => buildStaticShadowSignature(frame, draws, () => meta, previous);
  const original = Object.freeze(read());
  assert.equal(read(original), original);
  const last = draws.at(-1);
  last.worldMatrix[12] = .25;
  const moved = read(original);
  assert.notEqual(moved, original);
  assert.deepEqual(moved, read());
  assert.equal(read(moved), moved);
  last.worldMatrix[12] = 0;
  const shorter = Object.freeze(original.slice(0, -1));
  assert.deepEqual(read(shorter), original, 'a matching prefix alone is insufficient');
  assert.deepEqual(read([...original, 0]), original, 'a stale suffix cannot survive');
  gpu.version++;
  assert.throws(() => buildStaticShadowSignature(frame, draws, mesh => {
    if (mesh === last.mesh) throw new Error('retired caster');
    return meta;
  }, original), /retired caster/);
  assert.deepEqual(read(original), read());
  gpu.version--;
  assert.equal(read(original), original);
});
