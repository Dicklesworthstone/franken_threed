import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {Worker} from 'node:worker_threads';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import {parse} from 'acorn';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

const upstream = path.resolve(process.env.F3D_THREE_ROOT ?? 'upstream/three.js');
const deviceFixture = new URL('./fixtures/gpu_geometry_device.mjs', import.meta.url).href;
const dataUrl = (code, mime = 'text/javascript') => `data:${mime};base64,${Buffer.from(code).toString('base64')}`;
const runner = new URL(dataUrl(`
import fs from 'node:fs';
import {parentPort,workerData} from 'node:worker_threads';
import {registerHooks} from 'node:module';
import {geometryDevice} from ${JSON.stringify(deviceFixture)};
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
  gate:new Promise(resolve=>{release=resolve;}),constructed};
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

function fixture(source, {allocator = true, runtimePackage = null} = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-rust-application-'));
  const sourceDir = path.join(root, 'source'), pkg = path.join(root, 'pkg'), out = path.join(root, 'out');
  fs.mkdirSync(sourceDir); fs.mkdirSync(pkg);
  fs.writeFileSync(path.join(root, 'package.json'), '{"type":"module"}');
  fs.writeFileSync(path.join(sourceDir, 'main.mjs'), source);
  const three = pathToFileURL(path.join(upstream, 'build/three.webgpu.js')).href;
  fs.writeFileSync(path.join(sourceDir, 'index.html'),
    `<script type="importmap">${JSON.stringify({imports: {'three/webgpu': three}})}</script><script type="module" src="./main.mjs"></script>`);
  if (runtimePackage) fs.cpSync(path.resolve(runtimePackage), pkg, {recursive: true});
  else {
    fs.writeFileSync(path.join(pkg, 'f3d_runtime.js'), `
    globalThis.__f3dRust.evaluations++;
    ${allocator ? 'export class WasmUniformPageAllocator {}' : ''}
    export default async function init(){
      globalThis.__f3dRust.initializations++;
      const response=await fetch(new URL('./f3d_runtime_bg.wasm',import.meta.url));
      await WebAssembly.compile(await response.arrayBuffer());
    }
  `);
    fs.writeFileSync(path.join(pkg, 'f3d_runtime_bg.wasm'), Buffer.from([0,97,115,109,1,0,0,0]));
  }
  return {root, sourceDir, pkg, out, entry: path.join(sourceDir, 'index.html')};
}
const build = f => buildApplication(f.entry, f.out, {routeWebGPURenderer: true,
  specializeRustCore: true, rustWasmPkgDir: f.pkg, requireRustWasm: true,
  packageRootUrl: pathToFileURL(upstream + path.sep).href});

function packedEntry(filename) {
  const html = fs.readFileSync(filename, 'utf8');
  const staticMap = /<script type="importmap">(.*?)<\/script>/s.exec(html);
  let imports;
  if (staticMap) imports = JSON.parse(staticMap[1]).imports;
  else {
    // Large renderer chunks use Blob URLs in the browser. Native Node ESM
    // accepts the same bytes as data URLs; only the document import map differs.
    const bootstrap = /<script>(.*?)<\/script>/s.exec(html)[1];
    const statement = parse(bootstrap, {ecmaVersion: 'latest'}).body[0];
    const call = statement.type === 'VariableDeclaration' ? statement.declarations[0].init : statement.expression;
    const [entries, blobs] = call.arguments.map(node => JSON.parse(bootstrap.slice(node.start, node.end)));
    imports = Object.fromEntries(entries);
    for (const [keys, mime, encoded] of blobs)
      for (const key of keys) imports[key] = `data:${mime};base64,${encoded}#${keys[0]}`;
  }
  return {url: /<script type="module" src="([^"]+)"/.exec(html)[1], imports, gated: true};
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
  const packed = path.join(f.root, 'standalone.html');
  packHtml(path.join(f.out, 'index.html'), packed);
  const standalone = packedEntry(packed);
  fs.renameSync(f.sourceDir, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.pkg, path.join(f.root, 'package-unavailable'));
  const relocated = path.join(f.root, 'relocated');fs.renameSync(f.out, relocated);
  const expected = {ok: true, before: {evaluations: 0, initializations: 0, fetches: []},
    observed: {native: true, first: true, second: true, component: 'program-uniform-allocation'},
    evaluations: 1, initializations: 1};
  assert.deepEqual(await execute({url: pathToFileURL(path.join(relocated, result.entryFiles[0])).href, gated: true}),
    {...expected, fetches: ['file:']});
  fs.renameSync(relocated, path.join(f.root, 'output-unavailable'));
  assert.deepEqual(await execute(standalone), {...expected, fetches: ['data:']});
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
