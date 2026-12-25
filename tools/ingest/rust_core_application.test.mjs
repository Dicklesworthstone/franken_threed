import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {Worker} from 'node:worker_threads';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import {parse} from 'acorn';
import {buildApplication, resolveRustWasmPackage} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';
import {packedModules} from './fixtures/packed_modules.mjs';

const upstream = path.resolve(process.env.F3D_THREE_ROOT ?? 'upstream/three.js');
const deviceFixture = new URL('./fixtures/gpu_geometry_device.mjs', import.meta.url).href;
const referenceCore = pathToFileURL(path.join(upstream, 'build/three.core.js')).href;
const referenceMarchingCubes = pathToFileURL(path.join(upstream, 'examples/jsm/objects/MarchingCubes.js')).href;
const dataUrl = (code, mime = 'text/javascript') => `data:${mime};base64,${Buffer.from(code).toString('base64')}`;

test('default Rust package prefers a complete application pair and respects an explicit directory', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-rust-selection-'));
  const app = path.join(root, 'browser-application'), probe = path.join(root, 'browser-probe');
  fs.mkdirSync(app); fs.mkdirSync(probe);
  fs.writeFileSync(path.join(app, 'f3d_runtime.js'), 'app');
  fs.writeFileSync(path.join(probe, 'f3d_runtime_bg.wasm'), 'probe');
  assert.equal(resolveRustWasmPackage(undefined, root), null);
  fs.writeFileSync(path.join(probe, 'f3d_runtime.js'), 'probe');
  assert.equal(resolveRustWasmPackage(undefined, root).selection, 'browser-probe');
  assert.equal(resolveRustWasmPackage(app, root), null);
  fs.writeFileSync(path.join(app, 'f3d_runtime_bg.wasm'), 'app');
  const selected = resolveRustWasmPackage(undefined, root);
  assert.equal(selected.selection, 'browser-application');
  assert.equal(selected.js.toString(), 'app');
  assert.equal(selected.binary.toString(), 'app');
  assert.equal(resolveRustWasmPackage(probe, root).selection, 'explicit');
  assert.equal(resolveRustWasmPackage(probe, root).binary.toString(), 'probe');
});

const runner = new URL(dataUrl(`
import fs from 'node:fs';
import {parentPort,workerData} from 'node:worker_threads';
import {registerHooks} from 'node:module';
import {geometryDevice} from ${JSON.stringify(deviceFixture)};
import * as reference from ${JSON.stringify(referenceCore)};
import {MarchingCubes} from ${JSON.stringify(referenceMarchingCubes)};
registerHooks({resolve(specifier,context,next){return next(workerData.imports?.[specifier] ?? specifier,context);}});
const device=geometryDevice();device.features=new Set();device.limits.maxTextureDimension2D=8192;
device.createSampler=x=>x;
device.createTexture=descriptor=>({...descriptor,dimension:'2d',sampleCount:1,depthOrArrayLayers:1,
  width:descriptor.size.width??descriptor.size[0],height:descriptor.size.height??descriptor.size[1],
  createView(options={}){return {texture:this,...options};},destroy(){}});
function canvas(){let config;return {width:16,height:16,style:{},getContext:()=>({
  configure(value){config=value;},unconfigure(){},
  getCurrentTexture:()=>device.createTexture({size:[16,16],format:config.format,usage:16})})};}
globalThis.document={createElementNS:canvas};
Object.defineProperty(globalThis,'navigator',{configurable:true,value:{gpu:{requestAdapter:async()=>null}}});
let release,constructed;
const atConstructor=new Promise(resolve=>{constructed=resolve;});
const host=globalThis.__f3dRust={device,events:[],evaluations:0,initializations:0,fetches:[],
  gate:new Promise(resolve=>{release=resolve;}),constructed,
  reference,MarchingCubes,transformCalls:0,transformReturns:0,transformRows:[],fieldCalls:0,fieldReturns:0,
  paletteCalls:0,paletteReturns:0,runtimeReady:false,
  readAsset:url=>Uint8Array.from(fs.readFileSync(new URL(url))).buffer};
// Host ABI fixture only: the pinned multiply and Float32 narrowing, as Skeleton.update.
host.referencePalette=(worlds,inverses)=>{
  const output=new Float32Array(worlds.length),a=new reference.Matrix4(),b=new reference.Matrix4(),m=new reference.Matrix4();
  for(let i=0;i<worlds.length;i+=16){a.fromArray(worlds,i);b.fromArray(inverses,i);m.multiplyMatrices(a,b).toArray(output,i);}
  return output;
};
host.referenceField=(field,palette,size,balls,planes,fieldBase,paletteBase)=>{
  const effect=new MarchingCubes(size,new reference.MeshBasicMaterial(),false,false,1);
  effect.field.set(field,fieldBase);effect.palette.set(palette,paletteBase);
  for(let i=0;i<balls.length;i+=8)effect.addBall(balls[i],balls[i+1],balls[i+2],balls[i+3],balls[i+4],
    new reference.Color(balls[i+5],balls[i+6],balls[i+7]));
  for(let i=0;i<planes.length;i+=3)effect[['addPlaneX','addPlaneY','addPlaneZ'][planes[i]]](planes[i+1],planes[i+2]);
  const result=new Float32Array(field.length+palette.length);
  result.set(effect.field.subarray(fieldBase,fieldBase+field.length));
  result.set(effect.palette.subarray(paletteBase,paletteBase+palette.length),field.length);
  return result;
};
// Host ABI fixture only. Unmodified pinned source computes the reference rows;
// this hook is not evidence that the Rust implementation executed.
host.referenceTransform=(state,parent,force)=>{
  const output=new Float64Array(state),owner=new reference.Object3D(),nodes=[];
  owner.matrixAutoUpdate=false;owner.matrixWorldAutoUpdate=false;owner.matrixWorld.fromArray(parent);
  for(let offset=0;offset<state.length;offset+=51){
    const node=new reference.Object3D(),p=state[offset+45];
    node.matrixAutoUpdate=state[offset]===1;node.matrixWorldAutoUpdate=state[offset+1]===1;
    node.matrixWorldNeedsUpdate=state[offset+2]===1;
    node.position.fromArray(state,offset+3);node.quaternion.fromArray(state,offset+6);node.scale.fromArray(state,offset+10);
    node.matrix.fromArray(state,offset+13);node.matrixWorld.fromArray(state,offset+29);
    if(state[offset+47])node.pivot=new reference.Vector3().fromArray(state,offset+48);
    (p<0?owner:nodes[p]).add(node);nodes.push(node);
    output[offset+46]=node.matrixAutoUpdate||node.matrixWorldNeedsUpdate||(p<0?force:output[p*51+46])?1:0;
  }
  owner.updateMatrixWorld(force);
  for(const [i,node]of nodes.entries()){
    const offset=i*51;
    output[offset+2]=node.matrixWorldNeedsUpdate?1:0;
    output.set(node.matrix.elements,offset+13);output.set(node.matrixWorld.elements,offset+29);
  }
  return output;
};
const nativeFetch=globalThis.fetch;
globalThis.fetch=async input=>{
  const url=new URL(input);host.fetches.push(url.protocol);
  if(url.protocol==='file:')return new Response(fs.readFileSync(url),{headers:{'Content-Type':'application/wasm'}});
  if(url.protocol==='data:')return nativeFetch(input);
  throw new Error('Unexpected network request: '+url.protocol);
};
try {
  const pending=import(workerData.url);pending.catch(()=>{});
  let before;
  if(workerData.gated){await Promise.race([atConstructor,pending]);
    before={evaluations:host.evaluations,initializations:host.initializations,fetches:host.fetches.slice()};release();}
  const module=await pending;
  if(workerData.runtime)await import(workerData.runtime);
  parentPort.postMessage({ok:true,before,observed:module.observed,
    evaluations:host.evaluations,initializations:host.initializations,fetches:host.fetches});
} catch(error){parentPort.postMessage({ok:false,message:error.message,
  evaluations:host.evaluations,initializations:host.initializations,fetches:host.fetches});}
`));

async function execute(entry) {
  const thread = new Worker(runner, {workerData: entry});
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      let value;
      timer = setTimeout(() => reject(new Error('Built Rust application startup timed out')), 20000);
      thread.once('message', message => {value = message;});
      thread.once('error', reject);
      thread.once('exit', code => code === 0 && value ? resolve(value) : reject(new Error(`Worker exited ${code}`)));
    });
  } finally {clearTimeout(timer); await thread.terminate();}
}

function fixture(source, {allocator = true, runtimePackage = null, transformBatch = false, marchingCubesField = false,
  skeletonPalette = false} = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-rust-application-'));
  const sourceDir = path.join(root, 'source'), pkg = path.join(root, 'pkg'), out = path.join(root, 'out');
  fs.mkdirSync(sourceDir); fs.mkdirSync(pkg);
  fs.writeFileSync(path.join(root, 'package.json'), '{"type":"module"}');
  fs.writeFileSync(path.join(sourceDir, 'main.mjs'), source);
  const three = pathToFileURL(path.join(upstream, 'build/three.webgpu.js')).href;
  fs.writeFileSync(path.join(sourceDir, 'index.html'),
    `<script type="importmap">${JSON.stringify({imports: {'three':three,'three/webgpu': three,
      'three/addons/':pathToFileURL(path.join(upstream,'examples/jsm')+path.sep).href}})}</script><script type="module" src="./main.mjs"></script>`);
  if (runtimePackage) {
    fs.cpSync(path.resolve(runtimePackage), pkg, {recursive: true});
    if (transformBatch) {
      // Count calls around the real generated export without replacing its
      // implementation. Only the environment-gated test uses this package.
      const filename = path.join(pkg, 'f3d_runtime.js'), code = fs.readFileSync(filename, 'utf8');
      const exported = parse(code, {ecmaVersion: 'latest', sourceType: 'module'}).body.find(node =>
        node.type === 'ExportNamedDeclaration' && node.declaration?.type === 'FunctionDeclaration' &&
        node.declaration.id.name === 'f3d_update_transform_batch');
      assert.ok(exported, 'compiled runtime must export f3d_update_transform_batch');
      const name = exported.declaration.id;
      fs.writeFileSync(filename, code.slice(0, exported.start) + code.slice(exported.declaration.start, name.start) +
        'compiledTransformBatch' + code.slice(name.end) + `
export function f3d_update_transform_batch(state,parent,force){
  const host=globalThis.__f3dRust;host.transformCalls++;host.transformRows.push(state.length/51);
  const output=compiledTransformBatch(state,parent,force);
  if(!(output instanceof Float64Array)||output.length!==state.length)throw new Error('INVALID_COMPILED_TRANSFORM_RESULT');
  host.transformReturns++;return output;
}
`);
    }
  }
  else {
    fs.writeFileSync(path.join(pkg, 'f3d_runtime.js'), `
    globalThis.__f3dRust.evaluations++;
    ${allocator ? 'export class WasmUniformPageAllocator {}' : ''}
    ${transformBatch ? `export function f3d_update_transform_batch(state,parent,force){
      const host=globalThis.__f3dRust;
      if(!host.runtimeReady)throw new Error('TRANSFORM_BEFORE_RUNTIME_INIT');
      host.transformCalls++;host.transformRows.push(state.length/51);
      const output=host.referenceTransform(state,parent,force);
      host.transformReturns++;return output;
    }` : ''}
    ${marchingCubesField ? `export function f3d_marching_cubes_field(...args){
      const host=globalThis.__f3dRust;
      if(!host.runtimeReady)throw new Error('FIELD_BEFORE_RUNTIME_INIT');
      host.fieldCalls++;
      const output=host.referenceField(...args);host.fieldReturns++;return output;
    }` : ''}
    ${skeletonPalette ? `export function f3d_batch_skeleton_palette(worlds,inverses){
      const host=globalThis.__f3dRust;
      if(!host.runtimeReady)throw new Error('PALETTE_BEFORE_RUNTIME_INIT');
      host.paletteCalls++;
      const output=host.referencePalette(worlds,inverses);host.paletteReturns++;return output;
    }` : ''}
    export default async function init(){
      globalThis.__f3dRust.initializations++;
      const response=await fetch(new URL('./f3d_runtime_bg.wasm',import.meta.url));
      await WebAssembly.compile(await response.arrayBuffer());
      globalThis.__f3dRust.runtimeReady=true;
    }
  `);
    fs.writeFileSync(path.join(pkg, 'f3d_runtime_bg.wasm'), Buffer.from([0,97,115,109,1,0,0,0]));
  }
  return {root, sourceDir, pkg, out, entry: path.join(sourceDir, 'index.html')};
}
const build = (f, options = {}) => buildApplication(f.entry, f.out, {routeWebGPURenderer: true,
  specializeRustCore: true, rustWasmPkgDir: f.pkg, requireRustWasm: true,
  packageRootUrl: pathToFileURL(upstream + path.sep).href, ...options});

async function packedEntry(filename) {
  const entry = await packedModules(fs.readFileSync(filename, 'utf8'));
  return {...entry, gated: true};
}

const PROGRAM = `import * as THREE from 'three/webgpu';
const host=globalThis.__f3dRust;
const first=new THREE.WebGPURenderer({device:host.device});
const second=new THREE.WebGPURenderer({device:host.device});
host.constructed();
await host.gate;
await first.init();
await second.init();
export const observed={native:first.isF3DRenderer===true&&second.isF3DRenderer===true,
  first:first.info.f3d.rustCore.initialized,second:second.info.f3d.rustCore.initialized,
  component:first.info.f3d.rustCore.component};
first.dispose();second.dispose();
`;

test('routed Rust core initializes lazily once after relocation and standalone packing', async () => {
  const f = fixture(PROGRAM), result = await build(f);
  assert.equal(result.rendererRoute.routed, true, JSON.stringify(result.rendererRoute));
  assert.equal(result.rustCore.runtimeIntegrated, true);
  assert.equal(result.rustCore.initialization, 'renderer-init');
  assert.equal(result.rustCore.singleWasmInstance, true);
  assert.equal(result.rustCore.instanceScope, 'routed-renderers');
  assert.equal(result.rustCore.implementationOwner, 'rust-wasm-program-uniform-allocation');
  assert.equal(result.rustCore.component, 'program-uniform-allocation');
  assert.deepEqual(result.emittedFiles.filter(file => file.endsWith('.wasm')), [result.rustCore.wasmBinary]);
  assert.equal(result.chunks.find(chunk => chunk.facadeModuleId ===
    pathToFileURL(path.join(f.pkg, 'f3d_runtime.js')).href)?.fileName, result.rustCore.wasmEntry);
  const packed = path.join(f.root, 'standalone.html');
  const assets = [];
  packHtml(path.join(f.out, 'index.html'), packed, {onWasmAsset: (file, bytes) => assets.push([file, bytes])});
  assert.deepEqual(assets, [[path.join(f.out, result.rustCore.wasmBinary), result.rustCore.wasmBytes]]);
  const standalone = await packedEntry(packed);
  fs.renameSync(f.sourceDir, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.pkg, path.join(f.root, 'package-unavailable'));
  const relocated = path.join(f.root, 'relocated');fs.renameSync(f.out, relocated);
  const expected = {ok: true, before: {evaluations: 0, initializations: 0, fetches: []},
    observed: {native: true, first: true, second: true, component: 'program-uniform-allocation'},
    evaluations: 1, initializations: 1};
  assert.deepEqual(await execute({url: pathToFileURL(path.join(relocated, result.entryFiles[0])).href, gated: true,
    runtime: pathToFileURL(path.join(relocated, result.rustCore.wasmEntry)).href}),
    {...expected, fetches: ['file:']});
  fs.renameSync(relocated, path.join(f.root, 'output-unavailable'));
  assert.deepEqual(await execute(standalone), {...expected, fetches: ['data:']});
});

const TRANSFORM_PROGRAM = `import {Group,Object3D,Vector3,WebGPURenderer} from 'three/webgpu';
const host=globalThis.__f3dRust;
const classes={Group,Object3D,Vector3};
function tree(api){
  const root=new api.Group(),branch=new api.Group();root.position.set(2,-1,4);root.add(branch);
  branch.position.set(1,3,-2);branch.quaternion.set(.2,-.1,.3,.9);branch.scale.set(-2,.5,3);
  branch.pivot=new api.Vector3(.5,-.25,1);
  for(let i=0;i<4;i++){
    const child=new api.Object3D();child.position.set(i/3,2,-1);child.rotation.set(i/7,-.3,.2);
    child.scale.set(1+i/5,2,.5);branch.add(child);
  }
  const manual=branch.children[1];manual.matrixAutoUpdate=false;
  manual.matrix.makeTranslation(5,-4,3);manual.matrixWorldNeedsUpdate=true;
  return {root,branch};
}
function snapshot(root){const result=[];root.traverse(node=>result.push([
  node.matrix.elements.slice(),node.matrixWorld.elements.slice(),node.matrixWorldNeedsUpdate]));return result;}
const actual=tree(classes),reference=tree(host.reference),snapshots=[],calls=[];
const local=actual.branch.children[0].matrix.elements,world=actual.branch.children[0].matrixWorld.elements;
const capture=(a=actual,b=reference)=>snapshots.push({actual:snapshot(a.root),reference:snapshot(b.root)});
// Warm the generated source dispatch before the lazily loaded runtime exists.
actual.root.updateMatrixWorld();reference.root.updateMatrixWorld();capture();calls.push(host.transformCalls);
const first=new WebGPURenderer({device:host.device});
const second=new WebGPURenderer({device:host.device});
host.constructed();await host.gate;
const firstReady=first.init(),secondReady=second.init();
await firstReady;await secondReady;calls.push(host.transformCalls);
actual.branch.children[0].position.x+=3;reference.branch.children[0].position.x+=3;
actual.root.updateMatrixWorld();reference.root.updateMatrixWorld();capture();calls.push(host.transformCalls);
const fresh=tree(classes),freshReference=tree(host.reference);
fresh.root.updateWorldMatrix(false,true,true);freshReference.root.updateWorldMatrix(false,true,true);
capture(fresh,freshReference);calls.push(host.transformCalls);
first.dispose();
actual.branch.pivot.z+=2;reference.branch.pivot.z+=2;
actual.root.updateWorldMatrix(true,true);reference.root.updateWorldMatrix(true,true);capture();calls.push(host.transformCalls);
for(const tree of [actual,reference]){
  tree.branch.children[1].matrixAutoUpdate=true;
  tree.root.updateMatrixWorld();
  tree.branch.children[3].position.y-=4;
  tree.root.updateMatrixWorld();
}
capture();calls.push(host.transformCalls);
export const observed={calls,returns:host.transformReturns,rows:host.transformRows.slice(),snapshots,
  transforms:second.info.f3d.transformBatchDiagnostics?.(actual.root),
  fresh:second.info.f3d.transformBatchDiagnostics?.(fresh.root),
  identityPreserved:actual.branch.children[0].matrix.elements===local&&actual.branch.children[0].matrixWorld.elements===world,
  firstDisposed:first.info.f3d.rustCore.disposed,secondInitialized:second.info.f3d.rustCore.initialized};
for(const value of [actual,reference]){
  value.branch.pivot=null;
  value.root.updateMatrixWorld();
}
capture();
observed.automatic=second.info.f3d.transformBatchDiagnostics?.(actual.root).rustAutomaticObjects;
second.dispose();
`;

function assertTransforms(actual, {rust, compiled = false, numeric = true, protocol}) {
  assert.equal(actual.ok, true, actual.message);
  assert.deepEqual(actual.before.fetches, [], 'warming transforms and constructing renderers do not load the runtime');
  assert.deepEqual(actual.fetches, [protocol], 'concurrent renderer initialization loads one runtime asset');
  if (!compiled) {
    assert.deepEqual(actual.before, {evaluations: 0, initializations: 0, fetches: []});
    assert.equal(actual.evaluations, 1);
    assert.equal(actual.initializations, 1);
  }
  assert.deepEqual(actual.observed.calls, rust ? [0, 0, 1, 2, 3, 5] : [0, 0, 0, 0, 0, 0]);
  assert.equal(actual.observed.returns, rust ? 5 : 0, 'successful ABI returns cannot be replaced by trapped-call fallback');
  assert.deepEqual(actual.observed.rows, rust ? [5, 5, 5, 5, 1] : []);
  const {transforms, fresh} = actual.observed;
  assert.equal(!!transforms, numeric);
  assert.equal(!!fresh, numeric);
  if (numeric) {
    assert.ok(transforms.wasmCalls > 0 && fresh.wasmCalls > 0);
    assert.equal((transforms.rustWasmCalls ?? 0) + (fresh.rustWasmCalls ?? 0), rust ? 5 : 0);
    assert.equal((transforms.rustObjects ?? 0) + (fresh.rustObjects ?? 0), rust ? 21 : 0);
    assert.equal(transforms.implementationOwner, rust ? 'rust-wasm-f3d-scene' : undefined);
  }
  assert.equal(actual.observed.identityPreserved, true);
  assert.equal(actual.observed.firstDisposed, true);
  assert.equal(actual.observed.secondInitialized, true);
  for (const snapshot of actual.observed.snapshots) assert.deepEqual(snapshot.actual, snapshot.reference);
  assert.notDeepEqual(actual.observed.snapshots[0].actual, actual.observed.snapshots[1].actual,
    'the warm dispatch must publish changed matrix values after initialization');
  assert.notDeepEqual(actual.observed.snapshots[1].actual, actual.observed.snapshots[3].actual,
    'disposing one renderer must not disable the shared transform runtime');
}

for (const [name, transformBatch, specializeNumeric] of [
  ['optional transform export', true, true],
  ['older runtime without transform export', false, true],
  ['transform export with numeric specialization disabled', true, false],
]) test(`emitted applications preserve lazy shared transform ownership with ${name} after relocation and packing (host ABI fixture)`, async () => {
  const f = fixture(TRANSFORM_PROGRAM, {transformBatch}), result = await build(f, {specializeNumeric});
  assert.equal(result.rendererRoute.routed, true, JSON.stringify(result.rendererRoute));
  assert.equal(result.rustCore.runtimeIntegrated, true);
  if (specializeNumeric) assert.deepEqual(result.rustCore.transformBatches, {
    initialization: 'renderer-init', implementationOwner: 'rust-wasm-f3d-scene-when-export-present',
    fallback: 'source-derived-wasm-or-retained-js', accelerationClaim: false,
  });
  else assert.equal(result.rustCore.transformBatches, undefined);
  const packed = path.join(f.root, 'standalone.html');
  packHtml(path.join(f.out, 'index.html'), packed);
  const standalone = await packedEntry(packed);
  fs.renameSync(f.sourceDir, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.pkg, path.join(f.root, 'package-unavailable'));
  const relocated = path.join(f.root, 'relocated');fs.renameSync(f.out, relocated);
  const rust = transformBatch && specializeNumeric;
  assertTransforms(await execute({url: pathToFileURL(path.join(relocated, result.entryFiles[0])).href, gated: true}),
    {rust, numeric: specializeNumeric, protocol: 'file:'});
  fs.renameSync(relocated, path.join(f.root, 'output-unavailable'));
  assertTransforms(await execute(standalone), {rust, numeric: specializeNumeric, protocol: 'data:'});
});

test('generated Rust transform export executes warm and fresh scene batches in a relocated emitted application',
  {skip: !process.env.F3D_TEST_RUNTIME_PACKAGE && 'Set F3D_TEST_RUNTIME_PACKAGE to the generated runtime package'}, async () => {
  const f = fixture(TRANSFORM_PROGRAM, {runtimePackage: process.env.F3D_TEST_RUNTIME_PACKAGE, transformBatch: true});
  const compact = fs.readFileSync(path.join(f.pkg,'f3d_runtime.js'),'utf8').includes('export function f3d_update_automatic_transforms(');
  const result = await build(f, {specializeNumeric: true});
  assert.equal(result.rustCore.runtimeIntegrated, true);
  assert.ok(result.rustCore.wasmBytes > 10000, 'use the compiled runtime package');
  fs.renameSync(f.sourceDir, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.pkg, path.join(f.root, 'package-unavailable'));
  const relocated = path.join(f.root, 'relocated');fs.renameSync(f.out, relocated);
  const actual = await execute({url: pathToFileURL(path.join(relocated, result.entryFiles[0])).href, gated: true});
  assertTransforms(actual, {rust: true, compiled: true, protocol: 'file:'});
  assert.equal(actual.observed.automatic, compact ? 5 : undefined);
});

const FIELD_PROGRAM=`import {MeshBasicMaterial,WebGPURenderer} from 'three/webgpu';
import {MarchingCubes} from 'three/addons/objects/MarchingCubes.js';
const host=globalThis.__f3dRust,calls=[],matches=[];
const effect=new MarchingCubes(10,new MeshBasicMaterial(),true,true,4000);
const reference=new host.MarchingCubes(10,new host.reference.MeshBasicMaterial(),true,true,4000);
function update(owner,time,count,floor,wall){
  owner.reset();
  for(let i=0;i<count;i++){owner.addBall(.5+Math.sin(i+time)*.2,.5,.5,.8,12);}
  if(floor)owner.addPlaneY(2,12);
  if(wall)owner.addPlaneZ(1,8);
  owner.update();
}
function capture(time,count,floor,wall){
  update(effect,time,count,floor,wall);update(reference,time,count,floor,wall);
  let same=effect.count===reference.count;
  for(const name of ['field','palette','positionArray','normalArray','uvArray','colorArray']){
    const a=effect[name],b=reference[name];
    for(let i=0;i<a.length;i++)if(!Object.is(a[i],b[i]))same=false;
  }
  matches.push(same);calls.push(host.fieldCalls);
}
capture(.1,5,true,false);
const first=new WebGPURenderer({device:host.device}),second=new WebGPURenderer({device:host.device});
host.constructed();await host.gate;
const firstReady=first.init(),secondReady=second.init();
await firstReady;await secondReady;calls.push(host.fieldCalls);
const field=effect.field,palette=effect.palette;
capture(.3,7,false,true);
const identities=effect.field===field&&effect.palette===palette;
effect.init(12);reference.init(12);capture(.6,9,true,true);
first.dispose();capture(.9,11,false,false);
const counters=second.info.f3d.marchingCubesDiagnostics?.(effect);
export const observed={calls,matches,identities,returns:host.fieldReturns,publications:counters&&[
  counters.wasmCalls,counters.rustWasmCalls,counters.ballLoops.wasmCalls,counters.ballLoops.rustWasmCalls,
]};
second.dispose();
`;

test('generated Rust H2 publishes both field and grid updates after shared initialization',
  {skip: !process.env.F3D_TEST_RUNTIME_PACKAGE && 'Set F3D_TEST_RUNTIME_PACKAGE to the generated runtime package'}, async () => {
  const f = fixture(FIELD_PROGRAM, {runtimePackage: process.env.F3D_TEST_RUNTIME_PACKAGE});
  const result = await build(f, {specializeNumeric: true});
  assert.ok(result.rustCore.wasmBytes > 10000, 'use the compiled runtime package');
  const actual = await execute({url: pathToFileURL(path.join(f.out, result.entryFiles[0])).href, gated: true});
  assert.equal(actual.ok, true, actual.message);
  assert.deepEqual(actual.before.fetches, []);
  assert.deepEqual(actual.fetches, ['file:']);
  assert.deepEqual(actual.observed.publications, [4, 3, 4, 3]);
  assert.deepEqual(actual.observed.matches, [true, true, true, true]);
  assert.equal(actual.observed.identities, true);
});

for(const stage of ['none','fields','polygonize','batch'])
test(`routed H2 selects only the requested Rust stages for ${stage}`,async()=>{
  const f=fixture(FIELD_PROGRAM,{marchingCubesField:true});
  const result=await build(f,{specializeNumeric:true,marchingCubesKernels:stage,inMemory:true});
  assert.equal(result.rustCore.runtimeIntegrated,true);
  assert.equal(!!result.rustCore.marchingCubesFields,stage==='batch');
  assert.equal(!!result.rustCore.marchingCubesPolygonization,stage==='polygonize');
  const adapter=result.chunks.some(c=>c.modules.includes('\0f3d-marching-cubes-adapter'));
  assert.equal(adapter,stage!=='none');
  assert.equal(result.chunks.some(c=>c.code.includes('installRustMarchingCubesField(')),
    stage==='polygonize'||stage==='batch');
});

for(const [name,marchingCubesField,specializeNumeric]of[
  ['optional field export',true,true],['older runtime without field export',false,true],
  ['numeric specialization disabled',true,false],
])test(`emitted H2 field updates adopt one lazy runtime with ${name} after relocation and packing (host ABI fixture)`,async()=>{
  const f=fixture(FIELD_PROGRAM,{marchingCubesField}),result=await build(f,{specializeNumeric});
  assert.equal(result.rendererRoute.routed,true,JSON.stringify(result.rendererRoute));
  assert.equal(result.rustCore.runtimeIntegrated,true);
  if(specializeNumeric)assert.equal(result.numericSpecialization.libraryKernels.marchingCubes.compiledBallLoops,1);
  if(specializeNumeric)assert.deepEqual(result.rustCore.marchingCubesFields,{
    initialization:'renderer-init',implementationOwner:'rust-wasm-f3d-scene-when-export-present',
    operation:'ordered-ball-and-plane-field-transaction',fallback:'source-derived-wasm-or-retained-js',accelerationClaim:false,
  });
  else assert.equal(result.rustCore.marchingCubesFields,undefined);
  assert.deepEqual(result.rustCore.marchingCubesPolygonization,specializeNumeric?{
    initialization:'renderer-init',implementationOwner:'rust-wasm-f3d-scene-when-export-present',
    operation:'guarded-live-grid-update',fallback:'source-derived-wasm-or-retained-js',accelerationClaim:false,
  }:undefined);
  const packed=path.join(f.root,'standalone.html');packHtml(path.join(f.out,'index.html'),packed);
  const standalone=await packedEntry(packed);
  fs.renameSync(f.sourceDir,path.join(f.root,'source-unavailable'));
  fs.renameSync(f.pkg,path.join(f.root,'package-unavailable'));
  const relocated=path.join(f.root,'relocated');fs.renameSync(f.out,relocated);
  const rust=marchingCubesField&&specializeNumeric;
  for(const entry of [{url:pathToFileURL(path.join(relocated,result.entryFiles[0])).href,gated:true},standalone]){
    const result=await execute(entry);
    assert.equal(result.ok,true,result.message);
    assert.deepEqual(result.before,{evaluations:0,initializations:0,fetches:[]});
    assert.equal(result.evaluations,1);assert.equal(result.initializations,1);
    assert.equal(result.fetches.length,1);
    assert.deepEqual(result.observed.calls,rust?[0,0,1,2,3]:[0,0,0,0,0]);
    assert.deepEqual(result.observed.publications,specializeNumeric?[4,0,4,rust?3:0]:undefined);
    assert.equal(result.observed.returns,rust?3:0);
    assert.deepEqual(result.observed.matches,[true,true,true,true]);
    assert.equal(result.observed.identities,true);
  }
});

const XBOT=pathToFileURL(path.join(upstream,'examples/models/gltf/Xbot.glb')).href;
const SKELETON_PROGRAM=`import {AnimationMixer,Skeleton,WebGPURenderer} from 'three/webgpu';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const host=globalThis.__f3dRust,calls=[],matches=[];
const asset=host.readAsset(${JSON.stringify(XBOT)});
const {scene,animations}=await new GLTFLoader().parseAsync(asset,'');
let skeleton=null;scene.traverse(node=>{if(node.isSkinnedMesh)skeleton??=node.skeleton;});
const mixer=new AnimationMixer(scene);mixer.clipAction(animations.find(clip=>clip.name==='walk')).play();
function capture(time){
  mixer.update(time);scene.updateMatrixWorld(true);skeleton.update();
  const worlds=[],inverses=[];
  skeleton.bones.forEach((bone,i)=>{worlds.push(...bone.matrixWorld.elements);inverses.push(...skeleton.boneInverses[i].elements);});
  const expected=host.referencePalette(worlds,inverses);
  matches.push(expected.length===skeleton.bones.length*16&&expected.every((v,i)=>Object.is(v,skeleton.boneMatrices[i])));
  calls.push(host.paletteCalls);
}
capture(.1);
const renderer=new WebGPURenderer({device:host.device});
host.constructed();await host.gate;
await renderer.init();calls.push(host.paletteCalls);
capture(.2);capture(.3);
renderer.dispose();capture(.4);
export const observed={calls,matches,returns:host.paletteReturns,bones:skeleton.bones.length,
  stats:renderer.info.f3d.skeletonUpdateDiagnostics?.(Skeleton)};
`;

for(const [name,skeletonPalette,specializeNumeric]of[
  ['optional palette export',true,true],['older runtime without palette export',false,true],
  ['numeric specialization disabled',true,false],
])test(`emitted skinned applications adopt Rust palettes after renderer init with ${name} (host ABI fixture)`,async()=>{
  const f=fixture(SKELETON_PROGRAM,{skeletonPalette}),result=await build(f,{specializeNumeric});
  assert.equal(result.rendererRoute.routed,true,JSON.stringify(result.rendererRoute));
  assert.equal(result.rustCore.runtimeIntegrated,true);
  if(specializeNumeric)assert.deepEqual(result.rustCore.skeletonPalettes,{
    initialization:'renderer-init',implementationOwner:'rust-wasm-f3d-runtime-when-export-present',
    operation:'float32-bone-palette',fallback:'source-derived-wasm-or-retained-js',accelerationClaim:false,
  });
  else assert.equal(result.rustCore.skeletonPalettes,undefined);
  const packed=path.join(f.root,'standalone.html');packHtml(path.join(f.out,'index.html'),packed);
  const standalone=await packedEntry(packed);
  fs.renameSync(f.sourceDir,path.join(f.root,'source-unavailable'));
  fs.renameSync(f.pkg,path.join(f.root,'package-unavailable'));
  const relocated=path.join(f.root,'relocated');fs.renameSync(f.out,relocated);
  const rust=skeletonPalette&&specializeNumeric;
  for(const entry of [{url:pathToFileURL(path.join(relocated,result.entryFiles[0])).href,gated:true},standalone]){
    const result=await execute(entry);
    assert.equal(result.ok,true,result.message);
    assert.equal(result.initializations,1);
    assert.ok(result.observed.bones>40,`Xbot has ${result.observed.bones} bones`);
    const {stats}=result.observed;
    if(specializeNumeric){
      assert.equal(stats.wasmCalls,4);assert.equal(stats.rustCalls,rust?3:0);
      assert.equal(stats.rustBones,rust?3*result.observed.bones:0);
      assert.equal(stats.packedCalls,0);assert.equal(stats.fallbackCalls,0);
    }else assert.equal(stats,undefined);
    assert.deepEqual(result.observed.calls,rust?[0,0,1,2,3]:[0,0,0,0,0]);
    assert.equal(result.observed.returns,rust?3:0);
    assert.deepEqual(result.observed.matches,[true,true,true,true]);
  }
});

for (const authored of [true, false])
test(`generated Rust allocator executes ${authored ? 'authored' : 'fixed'} uniforms in a relocated emitted native application`,
  {skip: !process.env.F3D_TEST_RUNTIME_PACKAGE && 'Set F3D_TEST_RUNTIME_PACKAGE to the generated runtime package'}, async () => {
  const f = fixture(`import * as THREE from 'three/webgpu';
const host=globalThis.__f3dRust;
const renderer=new THREE.WebGPURenderer({device:host.device});
renderer.outputColorSpace=THREE.LinearSRGBColorSpace;
const scene=new THREE.Scene();
const material=new THREE.MeshBasicNodeMaterial();
${authored ? "material.fragmentNode=THREE.TSL.vec4(THREE.TSL.uniform(new THREE.Color(.2,.4,.6)).setName('rustTint'),1);" : ''}
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(),material));
const camera=new THREE.PerspectiveCamera(60,1,.1,10);camera.position.z=2;
host.constructed();
await host.gate;
await renderer.renderAsync(scene,camera);
export const observed={native:renderer.isF3DRenderer===true,draws:renderer.info.render.drawCalls,
  runtime:renderer.info.f3d.rustCore};
renderer.dispose();
observed.disposed=renderer.info.f3d.rustCore.disposed;
observed.remainingAllocators=renderer.info.f3d.rustCore.liveAllocators;
`, {runtimePackage: process.env.F3D_TEST_RUNTIME_PACKAGE});
  const result = await build(f);
  assert.equal(result.rendererRoute.routed, true, JSON.stringify(result.rendererRoute));
  assert.equal(result.rustCore.runtimeIntegrated, true);
  assert.ok(result.rustCore.wasmBytes > 10000, 'use the compiled runtime package');
  fs.renameSync(f.sourceDir, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.pkg, path.join(f.root, 'package-unavailable'));
  const relocated = path.join(f.root, 'relocated');fs.renameSync(f.out, relocated);
  const actual = await execute({url: pathToFileURL(path.join(relocated, result.entryFiles[0])).href, gated: true});
  assert.equal(actual.ok, true, actual.message);
  assert.deepEqual(actual.before.fetches, [], 'construction does not fetch or initialize Wasm');
  assert.deepEqual(actual.fetches, ['file:'], 'the real generated initializer loads the relocated Wasm asset once');
  assert.equal(actual.observed.native, true);
  assert.ok(actual.observed.draws > 0);
  assert.equal(actual.observed.runtime.initialized, true);
  assert.equal(actual.observed.runtime.implementationOwner, 'rust-wasm-f3d-runtime');
  assert.equal(actual.observed.runtime.component, 'program-uniform-allocation');
  assert.ok(actual.observed.runtime.wasmCalls > 0);
  assert.ok(actual.observed.runtime.allocations > 0);
  assert.ok(actual.observed.runtime.liveAllocators > 0);
  assert.equal(actual.observed.disposed, true);
  assert.equal(actual.observed.remainingAllocators, 0);
});

test('incompatible Rust package rejects at renderer.init without running its initializer', async () => {
  const f = fixture(PROGRAM, {allocator: false}), result = await build(f);
  assert.equal(result.rendererRoute.routed, true, JSON.stringify(result.rendererRoute));
  const observed = await execute({url: pathToFileURL(path.join(f.out, result.entryFiles[0])).href, gated: true});
  assert.equal(observed.ok, false);
  assert.match(observed.message, /RUST_CORE_ABI.*WasmUniformPageAllocator/);
  assert.equal(observed.evaluations, 1);
  assert.equal(observed.initializations, 0);
  assert.deepEqual(observed.fetches, []);
});

test('a paired numeric and Rust request routes verified Inspector bundles at parity without a backend flag', async () => {
  const f = fixture('', {transformBatch: true});
  f.entry = path.join(upstream, 'examples/webgpu_performance_renderbundle.html');
  const options = {routeWebGPURenderer: undefined, specializeNumeric: true, inMemory: true};
  const result = await build(f, options);
  const route = result.rendererRoute;
  assert.equal(route.routed, true);
  assert.equal(route.visualRequest, 'automatic');
  assert.equal(route.visualPipeline, 'parity');
  assert.equal(route.visualFallback, 'inspector-bundle-cost');
  assert.equal(route.decisions[0].route, 'general-webgpu');
  assert.ok(route.decisions[0].reasons.includes('inspector-backend-at-construction'));
  assert.ok(route.decisions[0].reasons.includes('requested-rust-numeric'));
  assert.equal(result.rustCore.runtimeIntegrated, true);
  assert.equal(result.rustCore.transformBatches.initialization, 'renderer-init');
  const missing = await build(f, {...options, requireRustWasm: false, rustWasmPkgDir: f.sourceDir});
  assert.equal(missing.rendererRoute.routed, false);
  assert.deepEqual(missing.rendererRoute.decisions[0].reasons, ['inspector-bundle-cost']);
  assert.equal(missing.rustCore.wasmBundled, false);
});

test('a packaged Rust runtime cannot overwrite a different application resource at the public URL', async () => {
  const f = fixture("export const load = () => fetch('./f3d_wasm/f3d_runtime_bg.wasm');");
  fs.mkdirSync(path.join(f.sourceDir, 'f3d_wasm'));
  fs.writeFileSync(path.join(f.sourceDir, 'f3d_wasm/f3d_runtime_bg.wasm'), 'application resource', {flag: 'wx'});
  await assert.rejects(build(f, {inMemory: true}), /Collision detected: Rust core package conflicts with "f3d_wasm\/f3d_runtime_bg\.wasm"/);
});

for (const [name, source, observed] of [
  ['CPU-only', 'export const observed=42;', 42],
  ['exact-backend', `import {WebGPURenderer} from 'three/webgpu';
    const renderer=new WebGPURenderer({forceWebGL:true});
    export const observed=renderer.isF3DRenderer===true;`, false],
]) test(`${name} application never imports or initializes its packaged Rust runtime`, async () => {
  const f = fixture(source), result = await build(f);
  assert.equal(result.rustCore.wasmBundled, true);
  assert.equal(result.rustCore.runtimeIntegrated, false);
  assert.equal(result.rustCore.initialization, 'not-injected');
  assert.equal(result.rustCore.singleWasmInstance, false);
  assert.equal(result.rustCore.implementationOwner, 'packaged-wasm-not-executed');
  assert.deepEqual(await execute({url: pathToFileURL(path.join(f.out, result.entryFiles[0])).href}),
    {ok: true, before: undefined, observed, evaluations: 0, initializations: 0, fetches: []});
});
