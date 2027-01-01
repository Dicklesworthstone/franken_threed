/** Build-time WebGPURenderer route substitution over the real module graph,
 * route decider and Rollup bundle. The emitted bundle is imported in Node to
 * prove which constructor the application actually receives. The optional
 * doorway test also runs the emitted application in Chrome on hardware.
 */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { tmpdir } from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildApplication as buildSourceApplication, readsGlContextState } from "./build_application.mjs";
import { decideRendererRoute } from "../compat/route_decider.mjs";
import { geometryDevice } from "./fixtures/gpu_geometry_device.mjs";
import { bundleWithRollup, rendererRoutePlugin } from "./bundler.mjs";
import { analyzeModuleAst } from "./ast_analyzer.mjs";
import { buildModuleGraph } from "./module_graph.mjs";
import { inspectorRendererContract } from "./renderer_consumer_contracts.mjs";

const upstreamBuild = path.resolve(process.env.F3D_THREE_ROOT ?? "upstream/three.js", "build");
const buildApplication = (entry, out, options = {}) => buildSourceApplication(entry, out, {
  packageRootUrl: pathToFileURL(path.resolve(upstreamBuild, '..') + path.sep).href, ...options,
});

test.beforeEach(t => {
  // Native-route tests supply a capable host; no GPU work occurs here.
  const navigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {configurable: true,
    value: {gpu: {requestAdapter: async () => null}}});
  t.after(() => {
    if (navigator) Object.defineProperty(globalThis, 'navigator', navigator);
    else delete globalThis.navigator;
  });
});

function app(body, { html = true } = {}) {
  const dir = fs.mkdtempSync(path.join(tmpdir(), "f3d_route_build_"));
  const rel = path.relative(dir, upstreamBuild);
  fs.writeFileSync(path.join(dir, "main.js"), body);
  if (html)
    fs.writeFileSync(
      path.join(dir, "index.html"),
      `<!DOCTYPE html><script type="importmap">{"imports":{"three":"${rel}/three.webgpu.js","three/webgpu":"${rel}/three.webgpu.js","three/legacy":"${rel}/three.module.js"}}</script>` +
        `<script type="module" src="./main.js"></script>`,
    );
  return { dir, entry: path.join(dir, "index.html"), out: path.join(dir, "out") };
}
const PROGRAM = `import * as THREE from 'three/webgpu';
const renderer = new THREE.WebGPURenderer({ antialias: true });
export const isF3DRenderer = renderer.isF3DRenderer;
export const isWebGPURenderer = renderer.isWebGPURenderer;
export const route = renderer.info.f3d?.route;
export const scene = new THREE.Scene();
export const Scene = THREE.Scene;
export const MeshStandardNodeMaterial = THREE.MeshStandardNodeMaterial;
export const REVISION = THREE.REVISION;
`;

function installThree(directory) {
  const root = path.join(directory, 'node_modules', 'three');
  fs.mkdirSync(path.join(root, 'build'), {recursive: true});
  for (const relative of ['package.json', 'build/three.core.js', 'build/three.webgpu.js', 'build/three.module.js'])
    fs.copyFileSync(path.join(upstreamBuild, '..', relative), path.join(root, relative));
  return root;
}

test('an installed r186 package routes bare browser imports and retains public class identities', async t => {
  const dir = fs.mkdtempSync(path.join(fs.realpathSync(tmpdir()), 'f3d-installed-route-'));
  const root = installThree(dir), entry = path.join(dir, 'app.mjs');
  fs.writeFileSync(entry, `import {Scene as CoreScene, Vector2} from 'three';
    import {WebGPURenderer, Scene} from 'three/webgpu';
    const renderer = new WebGPURenderer({antialias: false});
    renderer.setSize(36, 24, false);
    export const result = [renderer.isF3DRenderer, renderer instanceof WebGPURenderer,
      Scene === CoreScene, ...renderer.getSize(new Vector2()).toArray()];
  `);
  const out = path.join(dir, 'out');
  const result = await buildSourceApplication(entry, out, {routeWebGPURenderer: true});
  assert.deepEqual(result.rendererRoute.substitutedModules,
    [pathToFileURL(path.join(root, 'build/three.webgpu.js')).href]);
  const previous = globalThis.document;
  globalThis.document = {createElementNS: () => ({width: 0, height: 0, style: {}})};
  t.after(() => {globalThis.document = previous;});
  const built = await import(pathToFileURL(path.join(out, result.entryFiles[0])).href);
  assert.deepEqual(built.result, [true, true, true, 36, 24]);
});

test('an explicit package root with a patched core preserves its original renderer', async () => {
  const dir = fs.mkdtempSync(path.join(tmpdir(), 'f3d-patched-route-'));
  const root = installThree(dir), entry = path.join(dir, 'app.mjs'), out = path.join(dir, 'out');
  fs.appendFileSync(path.join(root, 'build/three.core.js'), '\nexport const applicationPatch = 123;');
  fs.writeFileSync(entry, `import {WebGPURenderer} from 'three/webgpu';
    import {applicationPatch} from './node_modules/three/build/three.core.js';
    if (false) new WebGPURenderer();
    export { applicationPatch };
  `);
  const result = await buildSourceApplication(entry, out, {routeWebGPURenderer: true, packageRootUrl: root});
  assert.equal(result.rendererRoute.routed, false);
  assert.equal(result.rendererRoute.reason, 'unpinned-three-webgpu-module');
  const built = await import(pathToFileURL(path.join(out, result.entryFiles[0])).href);
  assert.equal(built.applicationPatch, 123);
});

test("decider admits the general route only when the implementation is supplied", () => {
  const input = { constructorName: "WebGPURenderer", hostCapabilities: { hasWebGPU: true, hasWebGL: true } };
  assert.equal(decideRendererRoute(input).route, "retained-upstream");
  const general = decideRendererRoute({ ...input, generalWebGPUAvailable: true });
  assert.equal(general.route, "general-webgpu");
  assert.ok(general.reasons.includes("general-webgpu-admitted"));
  assert.equal(decideRendererRoute({ ...input, generalWebGPUAvailable: true, options: { forceWebGL: true } }).route, "exact-backend");
});

const shipsTexturePipeline = result => result.chunks.some(chunk =>
  chunk.modules.some(id => id.endsWith('/gpu_texture_visual_pipeline.mjs')));

test("an ordinary WebGPURenderer application is routed and keeps upstream class identity", async () => {
  const a = app(PROGRAM);
  const result = await buildApplication(a.entry, a.out, { routeWebGPURenderer: true });
  assert.equal(result.rendererRoute.routed, true);
  assert.equal(result.rendererRoute.reason, "routed");
  assert.equal(shipsTexturePipeline(result), false);
  assert.deepEqual(result.rendererRoute.substitutedModules, [pathToFileURL(path.join(upstreamBuild, "three.webgpu.js")).href]);
  assert.equal(result.rendererRoute.decisions[0].route, "general-webgpu");
  // Import the emitted bundle: the application receives the new-backend class
  // while every other export is the bundled upstream implementation.
  globalThis.document ??= { createElementNS: () => ({ width: 300, height: 150, style: {} }) };
  const emitted = await import(pathToFileURL(path.join(a.out, "main.js")).href);
  assert.equal(emitted.isF3DRenderer, true);
  assert.equal(emitted.isWebGPURenderer, true);
  assert.equal(emitted.route, "general-webgpu");
  assert.ok(emitted.scene instanceof emitted.Scene);
  assert.equal(typeof emitted.MeshStandardNodeMaterial, "function");
  assert.equal(emitted.REVISION, "186");
});

test('the parity bundler preserves a separately imported HDR canvas and its texture pipeline', async () => {
  const hdr = new URL('./gpu_hdr_canvas.mjs', import.meta.url).href;
  const a = app(PROGRAM + `export {createGpuHdrCanvasRenderer as customCanvas} from ${JSON.stringify(hdr)};`);
  // Test module retention at the bundler boundary. The route decider may
  // itself retain this graph before it reaches a generated renderer.
  const graph = await buildModuleGraph(a.entry);
  assert.ok(Object.hasOwn(graph.modules, hdr));
  const result = await bundleWithRollup(a.entry, {rendererRoute: {
    targets: [{url: pathToFileURL(path.join(upstreamBuild, 'three.webgpu.js')).href, exportName: 'WebGPURenderer'}],
    visualPreset: 'parity', applicationModules: graph.modules,
  }});
  assert.ok(result.chunks.some(chunk => chunk.fileName.startsWith('f3d-renderer-runtime-')));
  assert.equal(shipsTexturePipeline(result), true);
  assert.ok(result.chunks.some(chunk => chunk.code.includes('f3d-tv-hdr-mips')));
});

test('local renderer factories route through the production builder and preserve construction effects', async () => {
  const a = app(`import * as THREE from 'three/webgpu';
const events=[];
function create(canvas) {
  events.push('create');
  const renderer = new THREE.WebGPURenderer({canvas, get antialias(){events.push('antialias');return false;}});
  renderer.setSize(40,24,false); return renderer;
}
function outer(canvas) { events.push('outer'); return create(canvas); }
const canvas=document.createElement('canvas');
const renderer=outer(canvas);
export const observed=events;
export const flags=[renderer.isF3DRenderer,renderer.isWebGPURenderer,renderer instanceof THREE.WebGPURenderer,renderer.domElement===canvas];
export const size=renderer.getSize(new THREE.Vector2()).toArray();
export const dispose=()=>renderer.dispose();
`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer:true});
  const referenceOut = path.join(a.dir, 'reference');
  const reference = await buildApplication(a.entry, referenceOut, {visualPreset: "parity"});
  assert.equal(result.rendererRoute.routed, true);
  assert.equal(result.rendererRoute.decisions[0].route, 'general-webgpu');
  const previous = globalThis.document;
  globalThis.document = {createElement: () => ({width: 300, height: 150, style: {}})};
  let emitted, original;
  try {
    original = await import(pathToFileURL(path.join(referenceOut, reference.entryFiles[0])).href);
    emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.deepEqual(emitted.flags, [true,true,true,true]);
    assert.deepEqual(emitted.observed, original.observed);
    assert.deepEqual(emitted.observed.slice(0,2), ['outer','create']);
    assert.deepEqual(emitted.size, [40,24]);
  } finally { emitted?.dispose(); globalThis.document=previous; }
});

test('private renderer toolkit and state records route through an emitted application', async () => {
  const a=app(`import * as THREE from 'three/webgpu';
const toolkit={Renderer:THREE.WebGPURenderer};
const alias=toolkit;
const {Renderer}=alias;
const state={renderer:new Renderer({antialias:false})};
const view=state;
const events=[];
function width(){events.push('width');return 40;}
view.renderer.setSize(width(),24,false);
export const native=view.renderer.isF3DRenderer===true;
export const flags=[view.renderer instanceof Renderer,view.renderer.isWebGPURenderer];
export const size=view.renderer.getSize(new THREE.Vector2()).toArray();
export const observed=events;
export const dispose=()=>view.renderer.dispose();
`);
  const result=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true});
  const referenceOut=path.join(a.dir,'reference');
  const reference=await buildApplication(a.entry,referenceOut,{visualPreset: "parity"});
  assert.equal(result.rendererRoute.routed,true);
  assert.deepEqual(result.rendererRoute.decisions.map(site=>site.route),['general-webgpu']);
  assert.ok(result.chunks.some(chunk=>chunk.fileName.startsWith('f3d-renderer-runtime-')));
  const previous=globalThis.document;
  globalThis.document={createElementNS:()=>({width:300,height:150,style:{}})};
  let emitted;
  try {
    const original=await import(pathToFileURL(path.join(referenceOut,reference.entryFiles[0])).href);
    emitted=await import(pathToFileURL(path.join(a.out,result.entryFiles[0])).href);
    assert.equal(original.native,false); assert.equal(emitted.native,true);
    assert.deepEqual(emitted.flags,original.flags);
    assert.deepEqual(emitted.flags,[true,true]);
    assert.deepEqual(emitted.size,original.size); assert.deepEqual(emitted.size,[40,24]);
    assert.deepEqual(emitted.observed,original.observed); assert.deepEqual(emitted.observed,['width']);
  } finally { await emitted?.dispose(); globalThis.document=previous; }
});

test('imported renderer factory callbacks route emitted applications with source effects and canvas identity', async () => {
  const a = app(`import * as THREE from 'three/webgpu';
import {setup} from './setup.js';
const events=[];
const canvas=document.createElement('canvas');
function create(canvas) {
  events.push('factory');
  return new THREE.WebGPURenderer({canvas,get antialias(){events.push('antialias');return false;}});
}
const renderer=setup(create,canvas,events);
export const observed=events;
export const flags=[renderer.isF3DRenderer===true,renderer.isWebGPURenderer,renderer instanceof THREE.WebGPURenderer,renderer.domElement===canvas];
export const size=renderer.getSize(new THREE.Vector2()).toArray();
export const dispose=()=>renderer.dispose();
`);
  fs.writeFileSync(path.join(a.dir,'setup.js'), `export function setup(make,canvas,events){
    events.push('setup'); const renderer=make(canvas); events.push('configured');
    renderer.setSize(48,32,false); return renderer;
  }`);
  const result=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true});
  const referenceOut=path.join(a.dir,'reference'), reference=await buildApplication(a.entry,referenceOut,{visualPreset: "parity"});
  assert.equal(result.rendererRoute.routed,true);
  assert.deepEqual(result.rendererRoute.decisions.map(site=>site.route),['general-webgpu']);
  const previous=globalThis.document;
  globalThis.document={createElement:()=>({width:300,height:150,style:{}})};
  let emitted, original;
  try {
    original=await import(pathToFileURL(path.join(referenceOut,reference.entryFiles[0])).href);
    emitted=await import(pathToFileURL(path.join(a.out,result.entryFiles[0])).href);
    assert.deepEqual(emitted.flags,[true,true,true,true]);
    assert.deepEqual(original.flags,[false,true,true,true]);
    assert.deepEqual(emitted.observed,original.observed);
    assert.equal(emitted.observed[0],'setup'); assert.equal(emitted.observed[1],'factory');
    assert.equal(emitted.observed.at(-1),'configured');
    assert.deepEqual(emitted.size,original.size); assert.deepEqual(emitted.size,[48,32]);
  } finally { await emitted?.dispose(); globalThis.document=previous; }
});

test('publishing a renderer state record keeps its genuine source owner in the built application', async () => {
  const a=app(`import * as THREE from 'three/webgpu';
const state={renderer:new THREE.WebGPURenderer()};
const alias=state;
export const pluginState=alias;
`);
  const result=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true});
  assert.equal(result.rendererRoute.routed,false);
  assert.ok(result.rendererRoute.decisions.some(site=>site.route==='exact-backend'));
  assert.equal(result.chunks.some(chunk=>chunk.fileName.startsWith('f3d-renderer-runtime-')),false);
});

for (const inline of [false, true]) test(`unproved mixed constructor resources retain source option effects with inline=${inline}`, async () => {
  const body = `import * as THREE from 'three/webgpu';
import {WebGPURenderer as Renderer} from 'three/webgpu';
const events = globalThis.__f3d_mixed_options;
const native = new THREE.WebGPURenderer({antialias: false});
const exact = new Renderer({
  forceWebGL: true,
  get alpha() { events.push('alpha'); return true; },
  get antialias() { events.push('antialias'); return false; },
  get sourceOption() { events.push('sourceOption'); return 17; }
}, events.push('extra argument'));
export const nativeFlags = [native.isF3DRenderer === true, exact.isF3DRenderer === true];
export const instances = [native instanceof THREE.WebGPURenderer, exact instanceof Renderer];
export const sourceFlags = [native.isWebGPURenderer, exact.isWebGPURenderer];
export const dispose = () => native.dispose();
`;
  const a = app(body), reference = app(body);
  if (inline) fs.writeFileSync(a.entry, fs.readFileSync(a.entry, 'utf8').replace(
    '<script type="module" src="./main.js"></script>', '<script type="module">\n' + body + '</script>'));
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  const source = await buildApplication(reference.entry, reference.out, {visualPreset: "parity"});
  assert.equal(result.rendererRoute.routed, false);
  assert.equal(result.rendererRoute.reason, 'mixed-renderer-resource-ownership-unproved');
  assert.deepEqual(result.rendererRoute.decisions.map(value => value.route), ['general-webgpu', 'exact-backend']);
  assert.deepEqual(result.rendererRoute.decisions[1].reasons, ['explicit-source-selection']);
  assert.deepEqual(result.rendererRoute.exactConstructionSites, []);
  assert.ok(result.rendererRoute.decisions[1].sourceSpan.start.offset > 0);
  const document = globalThis.document, previousEvents = globalThis.__f3d_mixed_options;
  globalThis.document = {createElementNS: () => ({width: 32, height: 24, style: {}})};
  try {
    globalThis.__f3d_mixed_options = [];
    const expected = await import(pathToFileURL(path.join(reference.out, source.entryFiles[0])).href);
    const observed = globalThis.__f3d_mixed_options.slice();
    globalThis.__f3d_mixed_options = [];
    const emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.deepEqual(emitted.nativeFlags, [false, false]);
    assert.deepEqual(expected.nativeFlags, [false, false]);
    assert.deepEqual(emitted.instances, [true, true]);
    assert.deepEqual(emitted.sourceFlags, [true, true]);
    assert.deepEqual(globalThis.__f3d_mixed_options, observed,
      'source-selected option getters and extra arguments keep the exact source evaluation order');
    assert.equal(observed[0], 'extra argument');
    assert.ok(observed.includes('sourceOption'), 'source options are not rejected by native validation');
    // Both source constructors remain uninitialized; there are no GPU owners to
    // dispose, and pinned dispose() itself starts asynchronous initialization.
  } finally {
    globalThis.document = document; globalThis.__f3d_mixed_options = previousEvents;
  }
});

test('mixed constructions in lazy modules retain their source export identity without a resource proof', async () => {
  const a = app(`import * as THREE from 'three/webgpu';
const native = new THREE.WebGPURenderer();
export const nativeFlag = native.isF3DRenderer;
export const load = () => import('./exact.js');
export const dispose = () => native.dispose();`);
  fs.writeFileSync(path.join(a.dir, 'exact.js'), `import {WebGPURenderer as Renderer} from 'three/webgpu';
const exact = new Renderer({forceWebGL: true});
export const nativeFlag = exact.isF3DRenderer === true;
export const sameClass = exact instanceof Renderer;`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  assert.equal(result.rendererRoute.routed, false);
  assert.equal(result.rendererRoute.reason, 'mixed-renderer-resource-ownership-unproved');
  assert.deepEqual(result.rendererRoute.exactConstructionSites, []);
  assert.equal(result.rendererRoute.decisions.find(site => site.route === 'exact-backend').moduleId,
    pathToFileURL(path.join(a.dir, 'exact.js')).href);
  const previous = globalThis.document;
  globalThis.document = {createElementNS: () => ({width: 32, height: 24, style: {}})};
  try {
    const emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.equal(emitted.nativeFlag, undefined);
    const exact = await emitted.load();
    assert.equal(exact.nativeFlag, false); assert.equal(exact.sameClass, true);
  } finally { globalThis.document = previous; }
});

test('mixed source selection does not exempt opaque renderer state or unknown code', async () => {
  for (const extra of ['const backend = exact.backend;', "import 'https://example.invalid/renderer-plugin.js';"]) {
    const a = app(`import * as THREE from 'three/webgpu';
const native = new THREE.WebGPURenderer();
const exact = new THREE.WebGPURenderer({forceWebGL: true});\n` + extra);
    const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
    assert.equal(result.rendererRoute.routed, false);
    assert.deepEqual(result.rendererRoute.exactConstructionSites, []);
    assert.equal(result.chunks.some(chunk => chunk.fileName.startsWith('f3d-renderer-runtime-')), false);
  }
});

test("top-level native compilation and rendering complete across deferred runtime imports", async () => {
  const a = app(`import './before.js';
import * as THREE from 'three/webgpu';
const host = globalThis.__f3d_top_level_host;
const renderer = new THREE.WebGPURenderer({device: host.device});
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x112233, 1, 10);
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({map: new THREE.StorageTexture(2, 2)})));
const camera = new THREE.PerspectiveCamera(60, 1, 0.1, 10); camera.position.z = 2;
host.order.push('compile');
await renderer.compileAsync(scene, camera);
export const drawsAfterCompile = renderer.info.render.drawCalls;
await renderer.renderAsync(scene, camera);
host.order.push('rendered');
export const isF3DRenderer = renderer.isF3DRenderer;
export const drawCalls = renderer.info.render.drawCalls;
export const dispose = () => renderer.dispose();
export const load = () => import('./lazy.js');
`);
  fs.writeFileSync(path.join(a.dir, "before.js"), "globalThis.__f3d_top_level_host.order.push('before');\n");
  fs.writeFileSync(path.join(a.dir, "lazy.js"), "globalThis.__f3d_top_level_host.order.push('lazy'); export const value = 42;\n");
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  const runtime = result.chunks.find(chunk => chunk.fileName.startsWith("f3d-renderer-runtime-"));
  assert.ok(runtime, "renderer runtime is separate from the application entry");
  assert.ok(!runtime.modules.includes(pathToFileURL(path.join(a.dir, "main.js")).href));
  assert.ok(result.chunks.some(chunk => chunk.isDynamicEntry && chunk.modules.some(id => id.endsWith("/three_scene_uv.mjs"))));

  // Only the native GPU boundary is recorded. The emitted application's TLA,
  // route facade, scene preparation and deferred modules execute unchanged.
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.features = new Set();
  device.createSampler = descriptor => descriptor;
  device.createTexture = descriptor => {
    const size = descriptor.size;
    const texture = {...descriptor, dimension: "2d", depthOrArrayLayers: 1, sampleCount: 1,
      width: size.width ?? size[0], height: size.height ?? size[1], destroy() {},
      createView(options = {}) {return {texture, ...options};}};
    return texture;
  };
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({
    configure(value) {configuration = value;}, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [16, 16, 1], format: configuration.format, usage: 16}),
  })};
  const host = globalThis.__f3d_top_level_host = {device, order: []};
  const previousDocument = globalThis.document;
  globalThis.document = {createElementNS: () => canvas};
  let timer, emitted;
  try {
    emitted = await Promise.race([
      import(pathToFileURL(path.join(a.out, "main.js")).href),
      new Promise((_, reject) => {timer = setTimeout(() => reject(new Error("Top-level renderer preparation deadlocked")), 5000);}),
    ]);
    assert.equal(emitted.isF3DRenderer, true);
    assert.equal(emitted.drawsAfterCompile, 0, "compilation prepares pipelines without submitting draws");
    // Default sRGB output submits the scene draw and its color-transform quad.
    assert.equal(emitted.drawCalls, 2);
    assert.deepEqual(host.order, ["before", "compile", "rendered"], "application effects keep their evaluation order");
    assert.equal((await emitted.load()).value, 42);
    assert.deepEqual(host.order, ["before", "compile", "rendered", "lazy"], "application dynamic imports remain deferred");
  } finally {
    clearTimeout(timer);
    emitted?.dispose();
    globalThis.document = previousDocument;
    delete globalThis.__f3d_top_level_host;
  }
});

for (const [name, startup, order, direct = false] of [
  ['an immediately awaited async setup helper', 'const result=await initialize(renderer);',
    ['before','setup','ready','rendered','after']],
  ['a mesh rendered without a Scene', 'const result=await initialize(renderer);',
    ['before','setup','ready','rendered','after'], true],
  ['an observed startup Promise', `const pending=initialize(renderer);host.order.push('pending');
    const result=await pending.then(value=>value);`,
    ['before','setup','pending','ready','rendered','after']],
]) test(`${name} initializes and renders through the emitted native owner`, async () => {
  const a = app(`import * as THREE from 'three/webgpu';
const host=globalThis.__f3d_async_setup_host;
const renderer=new THREE.WebGPURenderer({device:host.device,antialias:false});
renderer.outputColorSpace=THREE.LinearSRGBColorSpace;
const scene=new THREE.Scene();
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(),new THREE.MeshBasicMaterial()));
const camera=new THREE.PerspectiveCamera(60,1,.1,10);camera.position.z=2;
const root=${direct ? 'scene.children[0]' : 'scene'};
${direct ? `root.onBeforeRender=(renderer,owner)=>{
  host.owners.push([owner instanceof THREE.Scene,owner.id,owner.id<scene.id,root.parent===scene]);
};` : ''}
async function initialize(r) {
  host.order.push('setup');
  await r.init();
  host.order.push('ready');
  r.setSize(32,24,false);
  await r.compileAsync(root,camera);
  r.render(root,camera);
  await r.renderAsync(root,camera);
  host.order.push('rendered');
}
host.order.push('before');
${startup}
host.order.push('after');
export const observed={native:renderer.isF3DRenderer===true,route:renderer.info.f3d?.route,
  drawCalls:renderer.info.render.drawCalls,size:renderer.getSize(new THREE.Vector2()).toArray(),voidResult:result===undefined};
export const dispose=()=>renderer.dispose();
`);
  const result=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true,specializeNumeric:direct});
  assert.equal(result.rendererRoute.routed,true);
  assert.deepEqual(result.rendererRoute.decisions.map(site=>site.route),['general-webgpu']);
  const device=geometryDevice();device.features=new Set();device.limits.maxTextureDimension2D=8192;
  device.createSampler=descriptor=>descriptor;
  device.createTexture=descriptor=>({...descriptor,dimension:'2d',sampleCount:1,depthOrArrayLayers:1,
    width:descriptor.size.width??descriptor.size[0],height:descriptor.size.height??descriptor.size[1],
    createView(options={}){return {texture:this,...options};},destroy(){}});
  let configuration;
  const canvas={width:16,height:16,style:{},getContext:()=>({
    configure(value){configuration=value;},unconfigure(){},
    getCurrentTexture:()=>device.createTexture({size:[canvas.width,canvas.height],format:configuration.format,usage:16}),
  })};
  const previous={document:globalThis.document,host:globalThis.__f3d_async_setup_host};
  const host=globalThis.__f3d_async_setup_host={device,order:[],owners:[]};
  globalThis.document={createElementNS:()=>canvas};
  let emitted;
  try {
    emitted=await import(pathToFileURL(path.join(a.out,result.entryFiles[0])).href);
    assert.deepEqual(emitted.observed,{native:true,route:'general-webgpu',drawCalls:2,size:[32,24],voidResult:true});
    assert.deepEqual(host.order,order);
    if (direct) {
      assert.equal(host.owners.length,3);
      const id=host.owners[0][1];
      assert.deepEqual(host.owners,Array(3).fill([true,id,true,true]),'callback Scene predates the application');
    }
    assert.equal(device.snapshots.flat().length,2,'Both renders submit a draw even when its bundle is encoded once');
    assert.ok(device.submissions.length>0);
  } finally {
    await emitted?.dispose();globalThis.document=previous.document;
    if(previous.host===undefined)delete globalThis.__f3d_async_setup_host;
    else globalThis.__f3d_async_setup_host=previous.host;
  }
});

test('exported startup Promises preserve source suspension, fulfillment and rejection observers', async () => {
  // A literal pinned import lets the authored source run directly as the
  // reference, without giving its initialization another bundling transform.
  const a=app(`import * as THREE from ${JSON.stringify(pathToFileURL(path.join(upstreamBuild,'three.webgpu.js')).href)};
const host=globalThis.__f3d_observed_setup_host;
const renderer=new THREE.WebGPURenderer({antialias:false});
async function initialize(r) {
  host.events.push('setup');
  await host.gate;
  r.setSize(32,24,false);
  host.events.push('sized');
  if(host.reject)throw 29;
  return 17;
}
host.events.push('before');
const started=initialize(renderer);
host.events.push('after');
export const native=renderer.isF3DRenderer===true;
export const completion=started.then(value=>{
  host.events.push('fulfilled');
  return {value,size:renderer.getSize(new THREE.Vector2()).toArray()};
}).catch(error=>{
  host.events.push('rejected');
  return {error,size:renderer.getSize(new THREE.Vector2()).toArray()};
}).finally(()=>host.events.push('finally'));
export const dispose=()=>renderer.dispose();
`);
  const candidate=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true});
  assert.equal(candidate.rendererRoute.routed,true);
  assert.deepEqual(candidate.rendererRoute.decisions.map(site=>site.route),['general-webgpu']);
  const previous={document:globalThis.document,host:globalThis.__f3d_observed_setup_host};
  globalThis.document={createElementNS:()=>({width:16,height:16,style:{}})};
  try {
    for(const reject of [false,true]) {
      const results=[];
      for(const [entry,native] of [[path.join(a.dir,'main.js'),false],[path.join(a.out,candidate.entryFiles[0]),true]]) {
        let release;
        const host=globalThis.__f3d_observed_setup_host={reject,events:[],gate:new Promise(resolve=>{release=resolve;})};
        const url=pathToFileURL(entry);url.searchParams.set('reject',String(reject));
        const emitted=await import(url.href);
        assert.equal(emitted.native,native);
        assert.deepEqual(host.events,['before','setup','after'],'module evaluation does not await the exported startup Promise');
        release();
        const value=await emitted.completion;
        results.push({value,events:host.events.slice()});
        if(native)await emitted.dispose(); // The source renderer never initialized any GPU residency.
      }
      assert.deepEqual(results[1],results[0]);
      assert.deepEqual(results[1],{
        value:reject?{error:29,size:[32,24]}:{value:17,size:[32,24]},
        events:['before','setup','after','sized',reject?'rejected':'fulfilled','finally'],
      });
    }
  } finally {
    globalThis.document=previous.document;
    if(previous.host===undefined)delete globalThis.__f3d_observed_setup_host;
    else globalThis.__f3d_observed_setup_host=previous.host;
  }
});

for(const returnsRenderer of [true,false]) {
  test(`${returnsRenderer?'async renderer return':'raw resource await'} preserves the emitted exact owner`, async () => {
    const a=app(`import * as THREE from 'three/webgpu';
const renderer=new THREE.WebGPURenderer();
const events=[];
async function initialize(r) {
  events.push('setup');r.setSize(20,30,false);
  ${returnsRenderer?"return r;":"await r;events.push('resumed');"}
}
const result=await initialize(renderer);events.push('complete');
export const observed={native:renderer.isF3DRenderer===true,events,
  identity:result===${returnsRenderer?'renderer':'undefined'},size:renderer.getSize(new THREE.Vector2()).toArray()};
`);
    const result=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true});
    assert.equal(result.rendererRoute.routed,false);
    assert.ok(result.rendererRoute.decisions.some(site=>site.route==='exact-backend'));
    assert.equal(result.chunks.some(chunk=>chunk.fileName.startsWith('f3d-renderer-runtime-')),false);
    const previousDocument=globalThis.document;
    globalThis.document={createElementNS:()=>({width:300,height:150,style:{}})};
    try {
      const emitted=await import(pathToFileURL(path.join(a.out,result.entryFiles[0])).href);
      assert.deepEqual(emitted.observed,{native:false,identity:true,size:[20,30],
        events:returnsRenderer?['setup','complete']:['setup','resumed','complete']});
    } finally {globalThis.document=previousDocument;}
  });
}

test('an emitted registered transparent material compiles and renders through the native owner', async () => {
  const a = app(`import * as THREE from 'three/webgpu';
const host = globalThis.__f3d_transparent_application;
const renderer = new THREE.WebGPURenderer({device: host.device});
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
const setupSides = [];
class ApplicationNodeMaterial extends THREE.MeshBasicNodeMaterial {
  setupOutput(builder, output) {
    setupSides.push(builder.material.side);
    return super.setupOutput(builder, output);
  }
}
class ApplicationMaterial extends THREE.MeshBasicMaterial {
  constructor() {
    super({color: 0xff0000, transparent: true, opacity: .25, side: THREE.DoubleSide});
    this.type = 'ApplicationMaterial';
  }
}
renderer.library.addMaterial(ApplicationNodeMaterial, 'ApplicationMaterial');
const material = new ApplicationMaterial(), scene = new THREE.Scene();
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(), material));
const companion = new THREE.Mesh(new THREE.PlaneGeometry(), new THREE.MeshBasicMaterial({color: 0x00ff00}));
companion.position.z = -.5; scene.add(companion);
const camera = new THREE.PerspectiveCamera(60, 1, .1, 10); camera.position.z = 2;
await renderer.compileAsync(scene, camera);
await renderer.renderAsync(scene, camera);
material.opacity = .75; material.color.set(0x0000ff);
await renderer.renderAsync(scene, camera);
export const observed = {native: renderer.isF3DRenderer === true, route: renderer.info.f3d?.route,
  drawCalls: renderer.info.render.drawCalls, setupSides, side: material.side};
export const dispose = () => renderer.dispose();
`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  assert.deepEqual(result.rendererRoute.decisions.map(site => site.route), ['general-webgpu']);
  const device = geometryDevice(); device.features = new Set(); device.limits.maxTextureDimension2D = 8192;
  device.createSampler = descriptor => descriptor;
  device.createTexture = descriptor => ({...descriptor, dimension: '2d', sampleCount: 1, depthOrArrayLayers: 1,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    createView(options = {}) {return {texture: this, ...options};}, destroy() {}});
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({
    configure(value) {configuration = value;}, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [16, 16], format: configuration.format, usage: 16}),
  })};
  const previousDocument = globalThis.document, previousHost = globalThis.__f3d_transparent_application;
  globalThis.document = {createElementNS: () => canvas}; globalThis.__f3d_transparent_application = {device};
  let emitted;
  try {
    emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.deepEqual(emitted.observed, {native: true, route: 'general-webgpu', drawCalls: 6, setupSides: [2], side: 2});
    assert.equal(device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main').length, 6);
    assert.ok(device.submissions.length >= 2);
  } finally {
    await emitted?.dispose(); globalThis.document = previousDocument;
    if (previousHost === undefined) delete globalThis.__f3d_transparent_application;
    else globalThis.__f3d_transparent_application = previousHost;
  }
});

test("explicit parity and exact-backend applications keep their source renderer", async () => {
  const plain = app(PROGRAM);
  const unrouted = await buildApplication(plain.entry, plain.out, {visualPreset: "parity"});
  assert.equal(unrouted.rendererRoute, undefined);
  assert.ok(!fs.readFileSync(path.join(plain.out, "main.js"), "utf8").includes("F3D_RENDERER_"));

  const forced = app(`import * as THREE from 'three/webgpu';
export const renderer = new THREE.WebGPURenderer({ forceWebGL: true });`);
  const f = await buildApplication(forced.entry, forced.out, { routeWebGPURenderer: true });
  assert.equal(f.rendererRoute.routed, false);
  assert.equal(f.rendererRoute.reason, "construction-site-not-general-webgpu");
  assert.ok(!fs.readFileSync(path.join(forced.out, "main.js"), "utf8").includes("F3D_RENDERER_"));

  const escaped = app(`import * as THREE from 'three/webgpu';
export const renderer = new THREE.WebGPURenderer();
export const gl = document.createElement('canvas').getContext('webgl2');`);
  const e = await buildApplication(escaped.entry, escaped.out, { routeWebGPURenderer: true });
  assert.equal(e.rendererRoute.routed, false);

  const none = app(`import * as THREE from 'three/webgpu'; export const s = new THREE.Scene();`);
  const n = await buildApplication(none.entry, none.out, { routeWebGPURenderer: true });
  assert.equal(n.rendererRoute.reason, "no-webgpu-renderer-construction");
});

test('Inspector resolves its pending frame on F3D disposal while other query failures still surface', async t => {
  const url = pathToFileURL(path.resolve(upstreamBuild, '../examples/jsm/inspector/RendererInspector.js'));
  const source = fs.readFileSync(url, 'utf8');
  const plugin = rendererRoutePlugin({targets: [{url: new URL('three.webgpu.js', pathToFileURL(upstreamBuild + '/')).href,
    exportName: 'WebGPURenderer'}]});
  assert.equal(plugin.transform(source + '\n// local change', url.href), null);
  const code = plugin.transform(source, url.href).code
    .replace("'three/webgpu'", JSON.stringify(pathToFileURL(path.join(upstreamBuild, 'three.webgpu.js')).href))
    .replace("'three/tsl'", JSON.stringify(pathToFileURL(path.join(upstreamBuild, 'three.tsl.js')).href));
  const {RendererInspector} = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
  const previous = globalThis.requestAnimationFrame;
  t.after(() => { globalThis.requestAnimationFrame = previous; });
  let tick;
  globalThis.requestAnimationFrame = callback => { tick = callback; return 1; };
  for (const [native, code, cancelled] of [[true, 'THREE_TIMESTAMP_DISPOSED', true],
    [true, 'F3D_RENDERER_DISPOSED', true], [false, 'THREE_TIMESTAMP_DISPOSED', false], [true, 'INVALID', false]]) {
    const inspector = new RendererInspector();
    let reject;
    const renderer = {isF3DRenderer: native, backend: {hasTimestamp: true},
      resolveTimestampsAsync: () => new Promise((_, fail) => { reject = fail; })};
    inspector.setRenderer(renderer);
    const pending = inspector.resolveTimestamp(), running = tick();
    renderer._disposed = true;
    inspector.dispose();
    reject(Object.assign(new Error(code), {code}));
    if (cancelled) { await running; await pending; }
    else await assert.rejects(running, {code});
  }
});

test('an emitted application attaches the actual retained RendererInspector and records native draws', async () => {
  const inspectorUrl = pathToFileURL(path.resolve(upstreamBuild, '../examples/jsm/inspector/RendererInspector.js')).href;
  const a = app(`import * as THREE from 'three/webgpu';
import {RendererInspector as Metrics} from ${JSON.stringify(inspectorUrl)};
const renderer=new THREE.WebGPURenderer({device:globalThis.__f3d_inspector_host.device});
globalThis.__f3d_inspector_host.dispose=()=>renderer.dispose();
const scene=new THREE.Scene();
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(),new THREE.MeshBasicNodeMaterial()));
const camera=new THREE.PerspectiveCamera(60,1,.1,10); camera.position.z=2;
await renderer.compileAsync(scene,camera);
const inspector=new Metrics(); renderer.inspector=inspector; inspector.maxFrames=2;
// compileAsync has initialized the renderer. r186 renderAsync would yield
// at init() and leave this synchronous Inspector frame empty.
inspector.begin(); renderer.render(scene,camera); inspector.finish();
// Observe this completed source frame before an asynchronous host tick starts
// the next frame. GPU submission and timestamp resolution still finish below.
const frame=inspector.getFrame();
export const observed={native:renderer.isF3DRenderer===true, route:renderer.info.f3d?.route,
  attached:renderer.inspector===inspector, owner:inspector.getRenderer()===renderer,
  type:inspector instanceof Metrics,
  renders:frame.renders.map(pass=>pass.scene===scene ? 'application' : pass.scene.name),
  camera:frame.renders[0]?.camera===camera,
  frames:inspector.frames.length, running:inspector.isRunning};
await renderer.waitForGPU(); await inspector.resolveTimestamp();
export const dispose=()=>renderer.dispose();
`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  assert.equal(result.rendererRoute.decisions[0].route, 'general-webgpu');
  const device = geometryDevice(); device.features = new Set(); device.limits.maxTextureDimension2D = 8192;
  device.createSampler = descriptor => descriptor;
  device.createTexture = descriptor => ({...descriptor, dimension: '2d', sampleCount: 1, depthOrArrayLayers: 1,
    width: descriptor.size.width ?? descriptor.size[0],
    height: descriptor.size.height ?? descriptor.size[1], createView(options = {}) {return {texture: this, ...options};}, destroy() {}});
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({configure(value) {configuration = value;},
    unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [16, 16], format: configuration.format, usage: 16})})};
  const previous = {document: globalThis.document, request: globalThis.requestAnimationFrame,
    cancel: globalThis.cancelAnimationFrame, host: globalThis.__f3d_inspector_host};
  globalThis.document = {createElementNS: () => canvas}; globalThis.__f3d_inspector_host = {device};
  globalThis.requestAnimationFrame = callback => setTimeout(() => callback(performance.now()), 0);
  globalThis.cancelAnimationFrame = clearTimeout;
  let emitted;
  try {
    emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.deepEqual(emitted.observed, {native: true, route: 'general-webgpu', attached: true, owner: true,
      type: true, renders: ['application', 'Output Color Transform'], camera: true, frames: 1, running: false});
    assert.ok(device.encodedDrawCalls > 0); assert.ok(device.submissions.length > 0);
  } finally {
    await globalThis.__f3d_inspector_host.dispose?.(); globalThis.document = previous.document;
    globalThis.requestAnimationFrame = previous.request; globalThis.cancelAnimationFrame = previous.cancel;
    if (previous.host === undefined) delete globalThis.__f3d_inspector_host; else globalThis.__f3d_inspector_host = previous.host;
  }
});

test("the pinned Inspector and its caller share the init-aware constructor in the emitted application", async () => {
  for (const name of ['performance_renderbundle', 'materials_lightmap', 'compute_particles_fluid', 'skinning_instancing_individual', 'instance_uniform']) {
    const out = fs.mkdtempSync(path.join(tmpdir(), 'f3d-inspector-route-'));
    const entry = path.resolve(upstreamBuild, '../examples/webgpu_' + name + '.html');
    const bundled = name === 'performance_renderbundle';
    if (bundled) {
      const automatic = await buildApplication(entry, path.join(out, 'automatic'));
      assert.equal(automatic.rendererRoute.routed, false);
      assert.ok(automatic.rendererRoute.reason.split(',').includes('inspector-bundle-cost'));
      assert.deepEqual(automatic.rendererRoute.decisions[0].reasons, ['inspector-bundle-cost']);
      assert.equal(automatic.rendererRoute.decisions[0].route, 'exact-backend');
      assert.deepEqual(automatic.rendererRoute.substitutedModules, []);
    }
    const result = await buildApplication(entry, path.join(out, 'out'), bundled ? {routeWebGPURenderer: true} : {});
    assert.deepEqual(result.rendererRoute.substitutedModules,
      [pathToFileURL(path.join(upstreamBuild, 'three.webgpu.js')).href]);
    const [decision] = result.rendererRoute.decisions;
    assert.equal(decision.route, 'general-webgpu');
    assert.ok(decision.reasons.includes('inspector-backend-at-construction'));
    assert.equal(decision.reasons.includes('unresolved-force-webgl'), bundled);
    assert.equal(result.chunks.filter(chunk => chunk.fileName.startsWith('f3d-renderer-runtime-')).length, 1);
    if (name === 'compute_particles_fluid') {
      assert.ok(result.emittedFiles.includes('textures/equirectangular/royal_esplanade_2k.hdr.jpg'));
    }
  }
});

for (const [example, ...addons] of [
  ['instance_uniform', 'TeapotGeometry'],
  ['lights_spotlight', 'PLYLoader'],
  ['lights_ies_spotlight', 'IESLoader'],
  ['materials_displacementmap', 'OBJLoader'],
  ['parallax_uv', 'HDRLoader'],
  ['cubemap_mix', 'HDRCubeTextureLoader', 'HDRLoader'],
  ['tonemapping', 'DRACOLoader'],
  ['materials_sss', 'FBXLoader', 'NURBSCurve', 'NURBSUtils', 'fflate.module'],
  ['materials_matcap', 'EXRLoader', 'fflate.module'],
  ['compute_water', 'SimplexNoise'],
  ['clearcoat', 'FlakesTexture'],
  ['postprocessing_bloom', 'BloomNode'],
  ['procedural_texture', 'GaussianBlurNode'],
  ['postprocessing_fxaa', 'FXAANode'],
  ['postprocessing_smaa', 'SMAANode'],
  ['postprocessing_traa', 'TRAANode', 'TAAUtils'],
  ['upscaling_taau', 'TAAUNode', 'TAAUtils', 'SharpenNode', 'GLTFLoader', 'DRACOLoader', 'RoomEnvironment', 'OrbitControls'],
  ['upscaling_fsr1', 'FSR1Node', 'GLTFLoader', 'DRACOLoader', 'RoomEnvironment', 'OrbitControls'],
  ['postprocessing_ssgi', 'SSGINode', 'TRAANode', 'TAAUtils'],
  ['vxgi_sponza', 'VXGINode', 'VXGIVolume', 'VXGIConeTracer', 'VXGISceneCollector', 'TRAANode', 'TAAUtils',
    'GLTFLoader', 'SkyMesh', 'FirstPersonControls', 'WebGPU'],
  ['postprocessing_sss', 'SSSNode', 'TRAANode', 'GLTFLoader', 'DRACOLoader'],
  ['postprocessing_godrays', 'GodraysNode', 'BilateralBlurNode', 'depthAwareBlend'],
  ['postprocessing_retro', 'RetroPassNode', 'Bayer', 'CRT', 'Shape', 'GLTFLoader', 'HDRLoader'],
  ['postprocessing_ssr', 'SSRNode', 'RNoise', 'SpecularHelpers', 'boxBlur', 'ImportanceSampledEnvironment', 'SMAANode'],
  ['postprocessing_ssr_denoise', 'TemporalReprojectNode', 'RecurrentDenoiseNode', 'SharpenNode', 'SSRNode', 'SunLightNode'],
  ['postprocessing_ao', 'GTAONode', 'SSAONode', 'depthAwareBlur', 'RoundedBoxGeometry', 'TRAANode'],
  ['postprocessing_lensflare', 'LensflareNode', 'BloomNode', 'GaussianBlurNode', 'UltraHDRLoader'],
  ['lensflares', 'LensflareMesh', 'FlyControls'],
  ['shadowmap_progressive', 'ProgressiveLightMapGPU', 'potpack.module', 'TransformControls', 'OrbitControls', 'GLTFLoader'],
  ['shadowmap_array', 'TileShadowNode', 'TileShadowNodeHelper', 'OrbitControls'],
  ['shadowmap_csm', 'CSMShadowNode', 'CSMHelper', 'CSMFrustum', 'OrbitControls'],
  ['gaussian_splat', 'GaussianSplat', 'CountingSort', 'GaussianSplatUtils', 'SPLATLoader', 'SPZLoader',
    'fflate.module', 'zstddec.module', 'OrbitControls'],
  ['lights_clustered', 'ClusteredLighting', 'ClusteredLightsNode', 'FXAANode', 'WebGPU', 'OrbitControls'],
  ['lights_dynamic', 'DynamicLighting', 'DynamicLightsNode', 'AmbientLightDataNode', 'DirectionalLightDataNode',
    'PointLightDataNode', 'SpotLightDataNode', 'HemisphereLightDataNode', 'stats.module', 'OrbitControls'],
  ['postprocessing_motion_blur', 'MotionBlur', 'GLTFLoader', 'OrbitControls', 'SunLight', 'SunLightNode'],
  ['postprocessing_3dlut', 'Lut3DNode', 'LUTCubeLoader', 'LUT3dlLoader', 'LUTImageLoader'],
  ['postprocessing_pixel', 'PixelationPassNode', 'SunLight', 'SunLightNode'],
  ['shadowmap_vsm', 'OrbitControls'],
  ['postprocessing_ca', 'ChromaticAberrationNode'],
  ['postprocessing_sobel', 'SobelOperatorNode'],
  ['postprocessing_radial_blur', 'radialBlur'],
  ['backdrop_area', 'hashBlur'],
  ['backdrop_water', 'voronoiNoise', 'GaussianBlurNode', 'GLTFLoader', 'OrbitControls'],
  ['sky', 'SkyMesh'],
  ['water', 'Water2Mesh', 'BloomNode', 'FXAANode', 'UltraHDRLoader', 'GLTFLoader', 'DRACOLoader'],
  ['ocean', 'WaterMesh', 'SkyMesh', 'BloomNode', 'OrbitControls'],
  ['custom_fog', 'TerrainGenerator', 'ForestGenerator', 'FirstPersonControls', 'ImprovedNoise', 'SkyMesh', 'BufferGeometryUtils'],
  ['custom_fog_scattering', 'TreeGenerator', 'FirstPersonControls', 'GaussianBlurNode'],
  ['lights_sunlight', 'SunLight', 'SunLightNode', 'SunShadowNode', 'SunLightShadow', 'SkyMesh', 'FirstPersonControls'],
  ['lights_physical', 'OrbitControls'],
  ['display_stereo', 'StereoPassNode', 'AnaglyphPassNode', 'ParallaxBarrierPassNode', 'StereoCompositePassNode', 'CameraUtils', 'OrbitControls'],
  ['lightprobe', 'LightProbeGenerator', 'LightProbeHelperGPU', 'OrbitControls'],
  ['lightprobe_cubecamera', 'LightProbeGenerator', 'LightProbeHelperGPU', 'OrbitControls'],
  ['generator_city', 'CityGenerator', 'SkyscraperGenerator', 'SidewalkGenerator', 'StreetlightGenerator',
    'TrafficlightGenerator', 'TrashcanGenerator', 'BenchGenerator', 'HydrantGenerator', 'StreetTreeGenerator',
    'CarGenerator', 'PersonGenerator', 'CityGeneratorUtils', 'InstancedMeshGenerator', 'LoftGeometry', 'BufferGeometryUtils'],
  ['lightprobes', 'LightProbeGrid', 'LightProbeGridHelper', 'LightProbeGridNode', 'LightProbeGridUtils', 'OrbitControls'],
  ['lightprobes_complex', 'LightProbeGrid', 'LightProbeGridHelper', 'LightProbeGridNode', 'LightProbeGridUtils', 'OrbitControls'],
  ['lightprobes_sponza', 'LightProbeGrid', 'LightProbeGridHelper', 'LightProbeGridNode', 'LightProbeGridUtils',
    'GLTFLoader', 'SkyMesh', 'FirstPersonControls', 'SunLight', 'SunLightNode'],
  ['lights_rectarealight', 'RectAreaLightHelper', 'RectAreaLightTexturesLib', 'OrbitControls'],
  ['materials_envmaps_bpcem', 'RectAreaLightHelper', 'RectAreaLightTexturesLib', 'OrbitControls'],
  ['materials_envmaps_groundprojected', 'GroundedSkybox', 'HDRLoader', 'DRACOLoader', 'GLTFLoader', 'OrbitControls'],
  ['volume_lighting_rectarea', 'RectAreaLightTexturesLib', 'ImprovedNoise', 'Bayer', 'GaussianBlurNode', 'OrbitControls'],
  ['deferred', 'UltraHDRLoader', 'TeapotGeometry', 'OrbitControls'],
  ['particles_soft', 'SoftParticles'],
  ['rtt', 'Inspector'],
  ['multisampled_renderbuffers', 'Inspector'],
  ['multiple_rendertargets_readback', 'OrbitControls'],
  ['instance_points', 'GeometryUtils', 'OrbitControls'],
  ['lines_fat_wireframe', 'Wireframe', 'LineSegmentsGeometry', 'WireframeGeometry2', 'OrbitControls'],
  ['lines_fat_raycasting', 'LineSegments2', 'LineSegmentsGeometry', 'Line2', 'LineGeometry', 'OrbitControls'],
  ['geometry_loft', 'LoftGeometry', 'RoomEnvironment', 'SunLight', 'SunLightNode', 'OrbitControls'],
  ['camera_logarithmicdepthbuffer', 'TextGeometry', 'FontLoader'],
  ['materials_toon', 'TextGeometry', 'FontLoader', 'OrbitControls'],
  ['morphtargets_face', 'KTX2Loader', 'WorkerPool', 'ktx-parse.module', 'zstddec.module', 'ColorSpaces',
    'meshopt_decoder.module', 'GLTFLoader', 'RoomEnvironment', 'OrbitControls'],
  ['loader_materialx', 'MaterialXLoader', 'MaterialXDocument', 'MaterialXArchive', 'MaterialXLog', 'MaterialXParser',
    'MaterialXInterfaceValidation', 'MaterialXNodeInterfaceRegistry', 'MaterialXNodeLibrary', 'MaterialXCompileRegistry',
    'MaterialXSurfaceMappings', 'MaterialXUtils', 'MaterialXHextile', 'mikktspace.module', 'fflate.module', 'BufferGeometryUtils'],
  ['mesh_batch', 'SortUtils', 'OrbitControls'],
  ['compute_particles_rain', 'OrbitControls', 'BufferGeometryUtils'],
  ['compute_particles_snow', 'TeapotGeometry', 'GaussianBlurNode'],
  ['shadow_contact', 'GaussianBlurNode', 'OrbitControls'],
  ['compute_rasterizer', 'TeapotGeometry', 'FirstPersonControls', 'WebGPU'],
  ['compute_texture_3d', 'Raymarching'],
  ['volume_cloud', 'ImprovedNoise', 'Raymarching'],
  ['volume_fire', 'curlNoise', 'ImprovedNoise', 'GaussianBlurNode', 'BloomNode', 'DragControls', 'TeapotGeometry', 'WebGPU'],
  ['volume_perlin', 'ImprovedNoise', 'Raymarching'],
  ['postprocessing_outline', 'OutlineNode'],
  ['postprocessing_afterimage', 'AfterImageNode'],
  ['postprocessing_ssaa', 'SSAAPassNode'],
  ['postprocessing', 'DotScreenNode', 'RGBShiftNode'],
  ['postprocessing_dof', 'DepthOfFieldNode', 'GaussianBlurNode'],
  ['postprocessing_dof_basic', 'boxBlur', 'FXAANode', 'tween.module', 'DRACOLoader', 'GLTFLoader', 'UltraHDRLoader'],
  ['postprocessing_transition', 'TransitionNode', 'tween.module'],
  ['oit', 'OITPassNode', 'OrbitControls'],
  ['materials_alphahash', 'SSAAPassNode', 'RoomEnvironment'],
]) test(`Inspector accepts pinned ${addons[0]} in ${example} only with its shared Three instance and a closed renderer`, async () => {
  const file = path.resolve(upstreamBuild, '../examples/webgpu_' + example + '.html');
  const graph = await buildModuleGraph(file);
  const {entry, contract} = inspectorRendererContract(graph);
  const html = await fs.promises.readFile(file, 'utf8');
  const source = /<script type="module">([\s\S]*?)<\/script>/.exec(html)[1];
  const opaque = tail => analyzeModuleAst(source + '\n' + tail, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
  assert.equal(opaque(''), false);
  if (example === 'gaussian_splat') {
    const sort = 'splats.updateSort( renderer, camera )';
    assert.ok(source.includes(sort));
    for (const replacement of ['other.updateSort( renderer, camera )', 'splats[key]( renderer, camera )',
      'splats.updateSort( renderer, foreign )',
      'splats.updateSort( renderer, camera, arg )', 'plugin(' + sort + ')', '{ const splats = foreign; ' + sort + ' }'])
      assert.equal(analyzeModuleAst(source.replace(sort, replacement), entry.id, {}, contract).routing_facts.has_opaque_gl_escapes, true, replacement);
    for (const use of ['plugin(GaussianSplat)', 'GaussianSplat.prototype.updateSort = plugin', 'splats = foreign',
      'plugin(splats)', 'plugin(splatRoot)', 'splatRoot[key] = plugin', 'plugin(scene)', 'plugin(renderer)',
      'plugin(raycaster.intersectObject(splats, true))', 'raycaster.intersectObject(splats, true, results)'])
      assert.equal(opaque(use), true, use);
    const analyze = text => analyzeModuleAst(text, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
    assert.equal(analyze(source.replace('if ( hit )', 'plugin(hit.object); if ( hit )')), true);
    assert.equal(analyze(source.replace('mesh.updateWorldMatrix', 'plugin(mesh); mesh.updateWorldMatrix')), true);
    assert.equal(analyze(source.replaceAll('splatRoot', 'root').replaceAll('splats', 'points')), false);
  }
  if (example === 'lights_clustered') {
    for (const [original, replacement] of [
      ['new ClusteredLighting()', 'new ClusteredLighting( foreign )'],
      ['new ClusteredLighting()', 'new OtherLighting()'],
      ['renderer.lighting = lighting;', 'plugin( renderer.lighting = lighting );'],
      ['renderer.lighting = lighting;', '{ const lighting = foreign; renderer.lighting = lighting; }'],
      ['lighting.getNode( scene )', 'lighting.getNode( foreign )'],
      ['lightingNode.getClusterLightCount( debugZSliceNode )', 'plugin( lightingNode )'],
      ['lightingNode.getClusterLightCount( debugZSliceNode )', 'lightingNode[ key ]( debugZSliceNode )'],
    ]) {
      assert.ok(source.includes(original));
      assert.equal(analyzeModuleAst(source.replace(original, replacement), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, replacement);
    }
    for (const use of ['plugin(lighting)', 'plugin(renderer.lighting)', 'const alias = ClusteredLighting',
      'ClusteredLighting.prototype.getNode = plugin', 'lighting.zSlices++', 'lighting.getNode(scene).updateBefore = plugin'])
      assert.equal(opaque(use), true, use);
  }
  if (example === 'lights_dynamic') {
    const assignment = 'renderer.lighting = new DynamicLighting();';
    assert.ok(source.includes(assignment));
    for (const use of [
      'renderer.lighting = foreign;', 'renderer.lighting = new Other();', 'renderer.lighting = new DynamicLighting(options);',
      'renderer[key] = new DynamicLighting();', 'renderer.lighting ||= new DynamicLighting();',
      'plugin(renderer.lighting = new DynamicLighting());',
      '{ const DynamicLighting = foreign; renderer.lighting = new DynamicLighting(); }',
    ]) assert.equal(analyzeModuleAst(source.replace(assignment, use), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, use);
    for (const use of ['plugin(renderer.lighting)', 'const manager = DynamicLighting', 'plugin(new DynamicLighting())',
      'DynamicLighting.prototype.getNode = plugin', 'plugin(renderer)', 'plugin(renderer.domElement)'])
      assert.equal(opaque(use), true, use);
  }
  if (example === 'shadowmap_progressive') {
    for (const use of [
      'plugin(progressiveSurfacemap)', 'plugin(progressiveSurfacemap.renderer)', 'export {progressiveSurfacemap}',
      'ProgressiveLightMap.prototype.update = plugin', 'const Factory = ProgressiveLightMap',
      'plugin(new ProgressiveLightMap(foreign, 32))', 'plugin(new TransformControls(camera, host))',
      'progressiveSurfacemap.update = plugin', 'progressiveSurfacemap = plugin', 'progressiveSurfacemap[key]()',
      'plugin(control.getHelper())', 'plugin(control2.attach(object))', 'control.attach = plugin',
      'control.addEventListener("dragging-changed", e => plugin(e.target))', 'plugin(scene)'
    ]) assert.equal(opaque(use), true, use);
  }
  if (example === 'camera_logarithmicdepthbuffer') {
    const renamed = source.replaceAll('initView', 'buildView').replaceAll('objects.', 'panes.').replace('const objects =', 'const panes =');
    assert.equal(analyzeModuleAst(renamed, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes, false);
    assert.equal(opaque('const left = objects.normal.renderer; left.setSize(32, 32)'), false);
    for (const use of [
      'plugin(objects.normal.renderer.domElement)', 'plugin(objects.logzbuf.renderer)',
      'const r = objects.normal.renderer; plugin(r)', 'objects.logzbuf.renderer.getContext()',
      'plugin(objects.normal)', 'const { normal } = objects; plugin(normal)', 'const alias = objects; plugin(alias.normal)',
      'objects[key].renderer.render(scene, camera)', 'objects.normal[key]', 'objects.normal.camera()',
      'objects.normal.renderer = other', 'delete objects.normal.scene', 'objects.logzbuf = other',
      'objects.normal.renderer.render = plugin', 'plugin(initView)', 'export { initView }',
      'initView(scene, "extra", true).then(plugin)', 'const view = await initView(scene, "extra", false)',
      'Object.prototype.then = plugin', 'initView = plugin', 'objects.extra = await initView?.(scene)',
      'if (ready) plugin(objects.normal)', 'for (const v of [objects.logzbuf]) plugin(v.renderer)',
      'const alias = objects; const {logzbuf: right} = alias; plugin(right)',
    ]) assert.equal(opaque(use), true, use);
    const field = 'renderer: renderer,';
    assert.ok(source.includes(field));
    for (const replacement of [
      'then: plugin, ' + field, '__proto__: foreign, ' + field, '[key]: renderer,',
      'get renderer() { return renderer; },', '...extra, ' + field, 'renderer: other, ' + field,
    ]) assert.equal(analyzeModuleAst(source.replace(field, replacement), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, replacement);
  } else if (example === 'morphtargets_face') {
    // This renderer is local to init(). Exercise the escape in its own scope.
    assert.equal(analyzeModuleAst(source.replace('await renderer.init();', 'plugin(renderer.domElement);'),
      entry.id, {}, contract).routing_facts.has_opaque_gl_escapes, true);
    const detect = '.detectSupport( renderer )';
    assert.ok(source.includes(detect));
    for (const use of ['.inspect( renderer )', '.detectSupport( renderer, plugin )', '.detectSupport( renderer.domElement )'])
      assert.equal(analyzeModuleAst(source.replace(detect, use), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, use);
    assert.equal(opaque('KTX2Loader.prototype.detectSupport = plugin'), true);
  } else assert.equal(opaque('plugin(renderer.domElement)'), true);
  if (example === 'materials_envmaps_groundprojected') {
    const convert = 'cubeRenderTarget.fromEquirectangularTexture( renderer, envMap );';
    assert.ok(source.includes(convert));
    for (const use of [
      'plugin(cubeRenderTarget); ' + convert, 'cubeRenderTarget[key] = plugin; ' + convert,
      'THREE.CubeRenderTarget.prototype.fromEquirectangularTexture = plugin; ' + convert,
      convert.replace('cubeRenderTarget.', 'other.'), convert.replace('Target.', 'Target?.'),
      convert.replace('.fromEquirectangularTexture', '["fromEquirectangularTexture"]'),
      convert.replace('renderer, envMap', 'envMap, renderer'), convert.replace('envMap', 'envMap, plugin'),
      convert.replace('envMap', 'plugin()'), 'const alias = ' + convert, convert + ' plugin(cubeRenderTarget);',
    ]) assert.equal(analyzeModuleAst(source.replace(convert, use), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, use);
    for (const ctor of ['other.CubeRenderTarget', 'THREE.WebGLCubeRenderTarget', 'THREE[key]'])
      assert.equal(analyzeModuleAst(source.replace('THREE.CubeRenderTarget', ctor), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, ctor);
  }
  if (example === 'lensflares') {
    const handoff = 'controls.domElement = container;';
    const attach = 'container.appendChild( renderer.domElement );';
    const escapes = text => analyzeModuleAst(text, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
    assert.ok(source.includes(handoff) && source.includes(attach));
    assert.equal(escapes(source.replaceAll('container', 'stage')), false);
    for (const tail of ['plugin(container)', 'container = foreign', 'controls = other', 'plugin(controls.domElement)',
      'container.appendChild = plugin', 'Object.defineProperty(controls, "domElement", descriptor)',
      'plugin(renderer.domElement)', 'export {container}']) assert.equal(opaque(tail), true, tail);
    for (const [before, after] of [
      [handoff, 'controls.domElement = host.canvas;'], [handoff, 'controls.domElement = document.body;'],
      [handoff, 'controls[key] = container;'], [handoff, 'controls.domElement ||= container;'],
      [handoff, 'const el = ' + handoff], [handoff, '{ const controls = plugin; ' + handoff + ' }'],
      [attach, ''], [attach, 'container.appendChild( other );'], [attach, 'if (ready) ' + attach],
      [attach, 'container.appendChild( renderer.domElement, extra );'],
      ["document.createElement( 'div' )", "document.createElement( tag )"],
      ['new FlyControls(', 'new Plugin('],
    ]) assert.equal(escapes(source.replace(before, after)), true, after);
  }
  if (example === 'generator_city') {
    const escapes = code => analyzeModuleAst(code, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
    assert.equal(escapes(source.replaceAll('GRID_PROBES', 'dimensions')), false);
    for (const [before, after] of [
      ['count: GRID_PROBES.x', 'count: other.x'],
      ['count: GRID_PROBES.x', 'count: GRID_PROBES[key]'],
      ['new THREE.Vector3( 10, 7, 8 )', 'new Foreign.Vector3( 10, 7, 8 )'],
      ['pass( scene, camera )', 'plugin( scene, camera )'],
      ['pass( scene, camera )', 'pass( scene, camera, foreign )'],
      ['scenePass.getTextureNode()', 'plugin( scenePass )'],
      ['new THREE.Matrix4().lookAt', 'plugin.lookAt'],
      ['probesHelper === undefined', 'probesHelper === foreign'],
      ['scene.environment =', 'scene[key] ='],
    ]) {
      assert.ok(source.includes(before));
      assert.equal(escapes(source.replace(before, after)), true, after);
    }
  }
  if (example === 'lightprobes_sponza') {
    const escapes = text => analyzeModuleAst(text, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
    assert.equal(escapes(source.replaceAll(/\bsetShadowsEnabled\b/g, 'toggle').replaceAll(/\bprobes\b/g, 'volume')), false);
    for (const tail of ['plugin(probes)', 'probesHelper = other', 'probes = other', 'plugin(setShadowsEnabled)',
      'setShadowsEnabled(unknown)', 'params.shadows = foreign', 'plugin(scene)', 'probes.bake = other'])
      assert.equal(opaque(tail), true, tail);
    for (const [before, after] of [
      ['start: bakeIndex', '...options'], ['pass: bakePass', 'pass: getPass()'],
      ['probes.bake( renderer', 'const result = probes.bake( renderer'],
      ['new LightProbeGridHelper( probes, value )', 'new LightProbeGridHelper( other, value )'],
      ['new LightProbeGridHelper( probes, value )', 'new LightProbeGridHelper( probes, LightProbeGrid )'],
      [".name( 'Shadows' )", ".setValue( plugin )"],
      ['setShadowsEnabled( value )', 'setShadowsEnabled( other )'],
      ['renderer.shadowMap.enabled = enabled', 'enabled = unknown; renderer.shadowMap.enabled = enabled'],
    ]) {
      assert.ok(source.includes(before));
      assert.equal(escapes(source.replace(before, after)), true, after);
    }
  }
  if (example === 'lightprobes_complex') {
    for (const use of ['plugin(probesRight)', 'plugin(probesHelperLeft)', 'probesLeft = other',
      'probesHelperRight.probes = probesLeft', 'probesRight.falloff = plugin()', 'scene.add = plugin'])
      assert.equal(opaque(use), true, use);
    for (const [before, after] of [
      ['await probesRight.bake', 'probesRight.bake'],
      ['probesRight.bake( renderer, scene,', 'probesRight.bake( renderer, other,'],
      ['probesLeft.bake( renderer, scene,', 'probesLeft.bake( other, scene,'],
      ['new LightProbeGrid( 7.8,', 'new LightProbeGrid( probesRight,'],
      ['new LightProbeGridHelper( probesRight )', 'new LightProbeGridHelper( probesLeft )'],
    ]) {
      assert.ok(source.includes(before));
      assert.equal(analyzeModuleAst(source.replace(before, after), entry.id, {}, contract).routing_facts.has_opaque_gl_escapes, true, after);
    }
  }
  if (example === 'lightprobes') {
    const bake = 'await probes.bake( renderer, scene, { cubemapSize: 32, near: 0.05, far: 20 } )';
    const escapes = text => analyzeModuleAst(text, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
    assert.ok(source.includes(bake));
    assert.equal(escapes(source.replaceAll(/(?<!\.)\bprobes\b/g, 'volume')), false);
    assert.equal(escapes(source.replace('probesHelper.probes', 'probesHelper.volume')), true);
    for (const tail of [
      'probes.bake = plugin', 'probes[key] = plugin', 'plugin(probes)', 'const alias = probes',
      'const ctor = LightProbeGrid', 'LightProbeGrid.prototype.bake = plugin', 'export {probes}',
      'probes = new OtherGrid()', 'plugin(probesHelper)', 'plugin(scene)', 'scene.add = plugin',
      'const h = LightProbeGridHelper', 'probesHelper = foreign', 'plugin(probesHelper.probes)',
      'plugin(renderer)', 'renderer.getContext()'
    ]) assert.equal(opaque(tail), true, tail);
    for (const use of [
      bake.slice(6), 'const result = ' + bake, bake.replace('probes.bake', 'probes[key]'),
      bake.replace('probes.bake', 'probes?.bake'), bake.replace('scene,', 'other,'),
      bake.replace('32', 'plugin()'), bake.replace('32', '32, ...rest'), bake.replace('renderer,', 'renderer.domElement,'),
      '{ const probes = foreign; ' + bake + ' }', 'await (async probes => ' + bake + ')(foreign)',
    ]) assert.equal(escapes(source.replace(bake, use)), true, use);
    for (const name of ['LightProbeGrid', 'LightProbeGridHelper']) {
      const edge = entry.static_imports.find(e => e.specifier.endsWith('/' + name + '.js'));
      const alias = {...edge, imported_bindings: [{type: 'namespace', local: 'other'}]};
      const duplicate = {...entry, static_imports: [...entry.static_imports, alias]};
      const verified = inspectorRendererContract({...graph, modules: {...graph.modules, [entry.id]: duplicate}});
      assert.equal(verified?.contract.bindings.has(name) ?? false, false);
    }
  }
  if (example === 'lightprobe_cubecamera') {
    const read = 'await LightProbeGenerator.fromCubeRenderTarget( renderer, cubeRenderTarget )';
    assert.ok(source.includes(read));
    for (const use of [
      read.slice(6), read.replace('Generator.', 'Generator?.'), read.replace('.fromCubeRenderTarget', '["fromCubeRenderTarget"]'),
      read.replace('Generator.', 'GeneratorAlias.'), read.replace('cubeRenderTarget', 'foreign'),
      read.replace('cubeRenderTarget', 'cubeRenderTarget, plugin'), read.replace('renderer,', 'renderer.domElement,'),
      '(plugin(LightProbeGenerator), ' + read + ')', '(plugin(cubeRenderTarget), ' + read + ')',
      '(LightProbeGenerator.fromCubeRenderTarget = plugin, ' + read + ')',
      '(LightProbeGenerator[key] = plugin, ' + read + ')', '(cubeRenderTarget.texture = foreign, ' + read + ')',
      'await (async LightProbeGenerator => ' + read + ')(plugin)',
    ]) assert.equal(analyzeModuleAst(source.replace(read, use), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, use);
    const edge = entry.static_imports.find(e => e.specifier.endsWith('/LightProbeGenerator.js'));
    const alias = {...edge, imported_bindings: [{type: 'namespace', local: 'other'}]};
    const duplicate = {...entry, static_imports: [...entry.static_imports, alias]};
    const verified = inspectorRendererContract({...graph, modules: {...graph.modules, [entry.id]: duplicate}});
    assert.equal(verified?.contract.bindings.has('LightProbeGenerator') ?? false, false);
  }
  if (example === 'deferred') {
    const add = 'scene.add( resolveMesh );';
    assert.ok(source.includes(add));
    const refused = replacement => analyzeModuleAst(source.replace(add, replacement), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes;
    for (const use of [
      'other.add(resolveMesh);', 'scene[key](resolveMesh);', 'scene.add?.(resolveMesh);',
      'const result = scene.add(resolveMesh);', 'scene.add(resolveMesh, other);',
      'scene.add = plugin; ' + add, 'THREE.Scene.prototype.add = plugin; ' + add,
      'plugin(scene); ' + add, 'const alias = scene; ' + add, 'scene = other; ' + add,
      'const mesh = resolveMesh; ' + add, 'resolveMesh.render(renderer); ' + add,
      'plugin(resolveMesh); ' + add, 'resolveMesh.layers.set = plugin; ' + add,
      'function capture(pass) { pass(scene, camera); } ' + add,
    ]) assert.equal(refused(use), true, use);
    for (const ctor of ['other.Scene', 'THREE.Group', 'THREE[ctor]'])
      assert.equal(analyzeModuleAst(source.replace('new THREE.Scene()', 'new ' + ctor + '()'), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, ctor);
  }
  if (example === 'lights_physical') {
    const toggle = "gui.add( params, 'shadows' );";
    const listener = "gui.add(params, 'shadows').onChange(value => { bulbLight.castShadow = value; })";
    assert.ok(source.includes(toggle));
    assert.equal(analyzeModuleAst(source.replace(toggle, listener + ';'), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, false);
    for (const use of [
      '', "gui.add(params, 'shadows', [true, false]);", "gui.addColor(params, 'shadows');",
      'const editor = ' + listener + ';', listener + '.setValue(plugin);', listener + ';' + toggle,
      "gui.add(params, 'shadows').onChange(plugin);", "gui.add(params, 'shadows').setValue(plugin);",
      "gui.add(params, 'shadows').onChange(function() { plugin(this) });",
      "gui.add(params, 'shadows').onChange(() => { params.shadows = plugin; });",
      'const editor = ' + toggle, toggle + toggle, 'plugin(params); ' + toggle,
      'params.shadows = false; ' + toggle, 'params[key] = plugin; ' + toggle,
      '({enabled: params.shadows} = other); ' + toggle, 'const alias = params; ' + toggle,
      'params.update(); ' + toggle, "plugin.add(params, 'shadows');",
    ]) assert.equal(analyzeModuleAst(source.replace(toggle, use), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, use);
    for (const init of ['shadows: 1', 'get shadows() { return true; }', 'shadows: true, ...other'])
      assert.equal(analyzeModuleAst(source.replace('shadows: true', init), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, init);
  }
  if (example === 'mesh_batch') {
    const remove = 'document.body.removeChild( renderer.domElement );';
    assert.ok(source.includes(remove));
    for (const use of [
      'plugin.removeChild(renderer.domElement);', 'document.body.removeChild(renderer);',
      'const canvas = ' + remove, 'plugin(document.body.removeChild(renderer.domElement));',
      'document.body.removeChild = plugin; ' + remove, '({f: document.body.removeChild} = hooks); ' + remove,
      'document.body[key] = plugin; ' + remove, 'document.body.removeChild(renderer.domElement, plugin);',
      'document.body["removeChild"](renderer.domElement);', 'document.body.removeChild?.(renderer.domElement);',
    ]) assert.equal(analyzeModuleAst(source.replace(remove, use), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, use);
  }
  if (example === 'lights_sunlight') {
    const init = 'renderer.init().then( updateSun );';
    assert.ok(source.includes(init));
    for (const use of [
      'renderer.init().then(plugin);', 'renderer.init().then(r => plugin(r));',
      'renderer.init().then(function () { plugin(arguments[0]); });',
      'renderer.init().then(() => renderer);', 'renderer.init().then(() => plugin(renderer));',
      'renderer.init().then(updateSun, plugin);', 'renderer.init().then(updateSun).then(plugin);',
      'updateSun = plugin; ' + init, 'renderer.init = plugin; ' + init,
      '({init: renderer.init} = plugin); ' + init,
      'Promise.prototype.then = plugin; ' + init, 'const result = ' + init,
      'renderer.then(updateSun);', 'const promise = renderer.init(); promise.then(updateSun);',
    ]) assert.equal(analyzeModuleAst(source.replace(init, use), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, use);
  }
  if (addons.includes('tween.module')) {
    assert.equal(opaque('new TWEEN.Tween(renderer)'), true);
    assert.equal(opaque('new TWEEN.Tween(renderer.domElement)'), true);
  }
  if (example === 'rtt') {
    for (const tail of [
      'renderer.setRenderTarget = plugin', 'plugin(renderer.setRenderTarget)',
      'renderer.setRenderTarget(target)', 'renderer.setRenderTarget(renderTarget, 1)',
      'renderer.setRenderTarget(...args)', 'renderer["setRenderTarget"](renderTarget)',
      'plugin(renderer.setRenderTarget(null))', 'renderer.setRenderTarget(unknown ? renderTarget : null)',
      'renderTarget = plugin()', '({renderTarget} = plugin)', 'for (renderTarget of foreign) {}',
      'plugin(renderTarget)', 'const escape = renderTarget', 'renderTarget.setSize = plugin',
      'plugin(renderTarget.texture)', 'function set(texture) { texture(renderTarget.texture); }',
      'renderTarget.texture.type = plugin.HalfFloatType', 'renderTarget.texture.minFilter = THREE.HalfFloatType',
      'renderTarget.texture.generateMipmaps = true', 'renderTarget.samples = flag ? 4 : 8',
      '{ const t = new THREE.RenderTarget(1,1,options); renderer.setRenderTarget(t); }',
      '{ const t = new THREE.RenderTarget(1,1,{ ...options }); renderer.setRenderTarget(t); }',
      'function set(THREE) { const t = new THREE.RenderTarget(1,1); renderer.setRenderTarget(t); }',
      '{ const t = new THREE.WebGLRenderTarget(1,1); renderer.setRenderTarget(t); }',
    ]) assert.equal(opaque(tail), true, tail);
  }
  if (example === 'instance_points') {
    for (const tail of [
      'renderer.clearDepth = plugin', 'renderer.clearDepth(true)', 'renderer.clearDepth?.()',
      'const depth = renderer.clearDepth()', 'plugin(renderer.setScissor)', 'renderer.setScissorTest(flag)',
      'renderer.setScissorTest(1)', 'renderer.setScissor(...rect)', 'renderer["setViewport"](0,0,1,1)',
      'renderer.setViewport(view)', 'renderer.setViewport(0, 0, 1, 1, 0, 1)',
      'renderer.setViewport(0, 0, plugin(), 1)', 'renderer.setViewport(0, 0, window[name], 1)',
      'function view(window) { renderer.setScissor(0, 0, window.innerWidth, 1); }',
      'plugin(renderer.setViewport(0, 0, 10, 10))', 'insetWidth = plugin()',
      'for (insetWidth of foreign) {}', '({insetHeight} = foreign)', 'insetHeight++',
    ]) assert.equal(opaque(tail), true, tail);
  }
  if (example === 'multiple_rendertargets_readback') {
    for (const tail of [
      'renderer.getPixelRatio = plugin', 'plugin(renderer.getPixelRatio)', 'renderer.getPixelRatio(other)',
      'renderer.setMRT = plugin', 'const expose = renderer.setMRT(null)', 'renderer.setMRT(graph)',
      'plugin(sceneMRT)', 'sceneMRT.outputNodes.output = plugin', 'sceneMRT = mrt({output})',
      'plugin(readbackTarget)', 'const leak = readbackTarget.textures', 'plugin(renderTarget.textures[1])',
      'renderTarget.textures[2].name = "third"', 'renderTarget.textures[1].name = plugin()',
      'renderer.setRenderTarget(cond ? readbackTarget : other)', 'other.setRenderTarget(readbackTarget)',
      'renderer.readRenderTargetPixelsAsync = plugin', 'plugin(renderer.readRenderTargetPixelsAsync)',
      'renderer.readRenderTargetPixelsAsync(readbackTarget, 0, 0, 512, 512, 0)',
    ]) assert.equal(opaque(tail), true, tail);
    for (const [before, after] of [
      ['{ count: 2 }', '{ count: 1 }'], ['{ count: 2 }', '{ count: 2, ...opts }'],
      ['minFilter: THREE.NearestFilter', 'minFilter: foreign.NearestFilter'],
      ["'normal': normalWorld", "'normal': plugin()"], ['sceneMRT = mrt(', 'sceneMRT = plugin('],
      ['const width = readbackTarget.width', 'const width = renderTarget.width'],
      ['width, height, 1 );', 'width, height, 2 );'], ['width, height, 1 );', 'width, height, n );'],
      ['width, height, 1 );', 'width, height, 1, 0 );'],
    ]) {
      assert.ok(source.includes(before), before);
      assert.equal(analyzeModuleAst(source.replace(before, after), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, after);
    }
  }
  if (example === 'shadow_contact') {
    for (const tail of [
      'renderer.clear = plugin', 'plugin(renderer.clear)', 'renderer.clear(...args)', 'plugin(renderer.clear())',
      'renderer.getClearAlpha = plugin', 'plugin(renderer.getClearAlpha)', 'renderer.getClearAlpha(0)',
      'renderer.getClearAlpha ? plugin() : undefined', 'renderer["getClearAlpha"]()',
      'const save = renderer.autoClear; renderer.autoClear = plugin(save)',
      'let save = renderer.autoClear; renderer.autoClear = save', 'renderer.autoClear = other.autoClear',
      'renderer.setClearAlpha = plugin', 'plugin(renderer.setClearAlpha)', 'renderer.setClearAlpha(0, plugin)',
      'const alpha = other.getClearAlpha(); renderer.setClearAlpha(alpha)',
      'const a = renderer.getClearAlpha ? plugin() : undefined; renderer.setClearAlpha(a)',
      'plugin(renderTarget.texture.image)', 'renderTarget.texture.image = {width: 512, height: 512}',
      'if (!renderTarget.texture.image) renderTarget.texture.image = plugin()',
      'if (!other.texture.image) renderTarget.texture.image = {width: 512, height: 512}',
    ]) assert.equal(opaque(tail), true, tail);
  }
  if (example === 'compute_rasterizer') {
    const mixed = code => !!analyzeModuleAst(code, entry.id, {}, contract).routing_facts.mixedPipelineOutput;
    assert.equal(mixed(source), true);
    assert.equal(mixed(source.replace('quadMesh.render( renderer );', '')), false);
    assert.equal(mixed(source.replace('renderer.render( hwScene, camera );', '')), false);
    assert.equal(opaque('renderer.getDrawingBufferSize(new THREE.Vector2());'), false);
    for (const tail of [
      'renderer.autoClear = plugin()', 'plugin(renderer.autoClear)', 'renderer.autoClear ||= true',
      'const v = renderer.autoClear = true', 'renderer.getDrawingBufferSize(target)',
      'renderer.getDrawingBufferSize = plugin', 'plugin(renderer.getDrawingBufferSize)',
      'renderer.getDrawingBufferSize(new plugin.Vector2())', 'renderer.getDrawingBufferSize(new THREE.Vector2(), plugin)',
      '{ const n = new THREE.Vector2(); n.set = plugin; renderer.getDrawingBufferSize(n); }',
      '{ const n = new THREE.Vector2(), e = plugin(n); renderer.getDrawingBufferSize(n); }',
      '{ const n = new THREE.Vector2(); (plugin(n), renderer).getDrawingBufferSize(n); }',
      '{ const n = new THREE.Vector2(); renderer.getDrawingBufferSize(other); }',
      'function read(THREE) { const n = new THREE.Vector2(); renderer.getDrawingBufferSize(n); }',
    ]) assert.equal(opaque(tail), true, tail);
  }
  if (example === 'postprocessing_transition') {
    const mixed = code => !!analyzeModuleAst(PROGRAM + code, entry.id, {}, contract).routing_facts.mixedPipelineOutput;
    const direct = 'renderer.render(scene, camera);';
    const pipeline = 'const fx = new THREE.RenderPipeline(renderer); fx.render();';
    assert.equal(mixed(direct + pipeline), true);
    assert.equal(mixed(direct + 'new THREE.DirectRenderPipeline(renderer).render(scene, camera);'), false);
    assert.equal(mixed(pipeline + 'preview.render(scene, camera);'), false);
    assert.equal(mixed(direct + 'preview.render();'), false);
  }
  if (example === 'postprocessing_pixel') {
    assert.equal(opaque('renderer.shadowMap.type = THREE.PCFShadowMap;'), false);
    for (const tail of [
      'renderer.shadowMap.type = plugin.BasicShadowMap', 'renderer.shadowMap.type = THREE.CustomShadowMap',
      'function set(THREE) { renderer.shadowMap.type = THREE.BasicShadowMap; }',
      'renderer.shadowMap.type ||= THREE.BasicShadowMap', 'plugin(renderer.shadowMap.type)',
      'renderer.getSize = plugin', 'plugin(renderer.getSize)', 'renderer.getSize(target)',
      'renderer.getSize(new THREE.Vector2(), plugin)', 'renderer.getSize(new plugin.Vector2())',
      'function read(THREE) { return renderer.getSize(new THREE.Vector2()); }',
    ]) assert.equal(opaque(tail), true, tail);
  }
  if (example === 'postprocessing_motion_blur') {
    const checkbox = "gui.add( controls, 'autoRotate' )";
    assert.ok(source.includes(checkbox));
    for (const replacement of [
      "plugin.add(controls, 'autoRotate')", "gui['add'](controls, 'autoRotate')",
      "gui.add(controls, 'domElement')", "gui.add(controls, name)",
      "gui.add(controls, 'autoRotate', options)", "gui.add(flag ? controls : plugin, 'autoRotate')",
      "gui.add = plugin; " + checkbox, "const controller = " + checkbox, checkbox + ".onChange(plugin)",
    ]) assert.equal(analyzeModuleAst(source.replace(checkbox, replacement), entry.id, {}, contract)
      .routing_facts.has_opaque_gl_escapes, true, replacement);
  }
  if (example === 'postprocessing_ssr_denoise') {
    for (const [before, after] of [
      ['THREE.PhysicalLightingModel', 'plugin.PhysicalLightingModel'],
      ['function ( builder )', 'function ( builder, extra )'],
      ['builder.context.radiance', 'builder.renderer.radiance'],
      ['vec3( 0 )', 'plugin( builder )'],
      ['vec3( 0 )', 'otherVec3( 0 )'],
      ['this.clearcoatRadiance.assign', 'plugin.assign'],
      ['_indirectSpecular.call', 'plugin(builder.renderer); _indirectSpecular.call'],
      ['this, builder', 'this, builder.renderer'],
      ['temporalReprojectGui.close();', 'plugin(temporalReprojectGui.close());'],
      ['temporalReprojectGui.close();', 'temporalReprojectGui.close(renderer);'],
      ['temporalReprojectGui.close();', 'temporalReprojectGui.close?.();'],
      ['temporalReprojectGui.close();', "temporalReprojectGui['close']();"],
      ['temporalReprojectGui.close();', 'temporalReprojectGui.close = plugin;'],
      ['temporalReprojectGui.close();', 'const close = temporalReprojectGui.close;'],
      ['lightGui.add(', 'plugin(lightGui); lightGui.add('],
    ]) {
      assert.ok(source.includes(before));
      assert.equal(analyzeModuleAst(source.replace(before, after), entry.id, {}, contract)
        .routing_facts.has_opaque_gl_escapes, true, after);
    }
    assert.equal(opaque('plugin(_indirectSpecular)'), true);
    assert.equal(opaque('plugin(THREE.PhysicalLightingModel.prototype.indirectSpecular)'), true);
    const rename = name => analyzeModuleAst(source.replaceAll(/\bbuilder\b/g, name), entry.id, {}, contract).routing_facts;
    assert.equal(rename('nodeBuilder').has_opaque_gl_escapes, false);
    assert.equal(rename('vec3').has_opaque_gl_escapes, true);
    assert.equal(rename('_indirectSpecular').has_opaque_gl_escapes, true);
  }
  if (example === 'loader_materialx') {
    const tangents = 'computeMikkTSpaceTangents( geometry, MikkTSpace )';
    assert.ok(source.includes(tangents));
    for (const value of ['THREE', 'renderer', 'renderer.domElement', 'flag ? MikkTSpace : THREE'])
      assert.equal(analyzeModuleAst(source.replace(tangents, tangents.replace(', MikkTSpace', ', ' + value)),
        entry.id, {}, contract).routing_facts.has_opaque_gl_escapes, true, value);
  }
  if (example === 'postprocessing_ssaa') {
    assert.equal(opaque('const clear = renderer.setClearColor'), true);
    assert.equal(opaque('renderer.setClearColor = plugin'), true);
    assert.equal(opaque('renderer.setClearColor(renderer.domElement)'), true);
    assert.equal(opaque('renderer.getContext()'), true);
  }
  for (const addon of addons) {
    const mod = Object.values(graph.modules).find(m => m.id.endsWith('/' + addon + '.js'));
    const changed = patch => inspectorRendererContract({...graph, modules: {...graph.modules, [mod.id]: {...mod, ...patch}}});
    assert.equal(changed({content_hash: 'modified'}), null);
    for (const edge of mod.static_imports)
      assert.equal(changed({static_imports: mod.static_imports.map(e => e === edge ? {...e, resolved_id: entry.id} : e)}), null);
  }
});

test('Inspector binds a closed numeric exposure slider without handing the renderer to arbitrary controls', async () => {
  const file = path.resolve(upstreamBuild, '../examples/webgpu_cubemap_dynamic.html');
  const {entry, contract} = inspectorRendererContract(await buildModuleGraph(file));
  const html = await fs.promises.readFile(file, 'utf8');
  const source = /<script type="module">([\s\S]*?)<\/script>/.exec(html)[1];
  const slider = "gui.add( renderer, 'toneMappingExposure', 0, 2 )";
  const opaque = code => analyzeModuleAst(code, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
  assert.equal(opaque(source), false);
  assert.equal(opaque(source.replace(slider, "gui.addFolder('Tone')." + slider.slice(4))), false);
  for (const replacement of [
    "plugin." + slider.slice(4), "(flag ? gui : plugin)." + slider.slice(4),
    slider.replace("'toneMappingExposure'", "'backend'"), slider.replace('0, 2', 'range, 2'),
    slider.replace('0, 2', '0, 2, plugin'), "plugin(" + slider + ")", "const editor = " + slider,
    "gui.add = plugin; " + slider, slider + ".onChange(plugin)",
  ]) assert.equal(opaque(source.replace(slider, replacement)), true, replacement);
});

test('Inspector permits a direct panel attachment to an unchanged DOM host without exposing the element', async () => {
  const file = path.resolve(upstreamBuild, '../examples/webgpu_tsl_procedural_terrain.html');
  const {entry, contract} = inspectorRendererContract(await buildModuleGraph(file));
  const html = await fs.promises.readFile(file, 'utf8');
  const source = /<script type="module">([\s\S]*?)<\/script>/.exec(html)[1];
  const opaque = tail => analyzeModuleAst(source + '\n' + tail, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
  assert.equal(opaque(''), false);
  for (const tail of [
    'plugin(renderer.inspector.domElement)', 'renderer.inspector.domElement = plugin()',
    'const panel = renderer.inspector.domElement; document.body.appendChild(panel)',
    'const panel = document.body.appendChild(renderer.inspector.domElement)',
    'plugin.appendChild(renderer.inspector.domElement)', 'document.body.appendChild = plugin',
    'document.body.appendChild(renderer.inspector.renderer)',
  ]) assert.equal(opaque(tail), true, tail);
});

test("Inspector SunLight registration requires the original imports, shadow helpers and closed receivers", async () => {
  const file = path.resolve(upstreamBuild, '../examples/webgpu_skinning_instancing_individual.html');
  const graph = await buildModuleGraph(file);
  const {entry, contract} = inspectorRendererContract(graph);
  const html = await fs.promises.readFile(file, 'utf8');
  const source = /<script type="module">([\s\S]*?)<\/script>/.exec(html)[1];
  const opaque = tail => analyzeModuleAst(source + '\n' + tail, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
  assert.equal(opaque('renderer.shadowMap.enabled = false;'), false);
  assert.equal(opaque('renderer.shadowMap.transmitted = true;'), false);
  assert.equal(opaque('renderer.shadowMap.transmitted = false;'), false);
  const toggle = `const settings = {shadows: true};
    renderer.inspector.createParameters('Light').add(settings, 'shadows').onChange(function (val) {
      renderer.shadowMap.enabled = val;
    });`;
  assert.equal(opaque(toggle), false);
  for (const tail of [
    toggle.replace("renderer.inspector.createParameters('Light')", 'plugin'),
    toggle.replace('shadows: true', 'shadows: plugin()'),
    toggle.replace('renderer.inspector', 'settings.shadows = 2; renderer.inspector'),
    toggle.replace('renderer.inspector', 'const other = settings; other.shadows = 2; renderer.inspector'),
    toggle.replace('renderer.inspector', 'plugin(settings); renderer.inspector'),
    toggle.replace('renderer.inspector', "renderer.inspector.createParameters('Other').add(settings, 'shadows', [1, 2]); renderer.inspector"),
    toggle.replace('renderer.inspector', 'const editor = renderer.inspector'),
    toggle.replace('enabled = val', 'enabled = plugin(val)'),
    toggle.replace('enabled = val', 'transmitted = val'),
    toggle.replace('enabled = val', 'enabled = previous'),
    toggle.replace('renderer.shadowMap', 'val = plugin(); renderer.shadowMap'),
  ]) assert.equal(opaque(tail), true, tail);
  for (const tail of [
    'plugin(renderer.library)', 'renderer.library.addLight = plugin', 'plugin(renderer.library.addLight)',
    'renderer.library.addLight(Other, SunLight)', 'renderer.library.addLight(SunLight, SunLightNode)',
    'function trap(SunLightNode) { renderer.library.addLight(SunLightNode, SunLight); }',
    'plugin(SunLightNode)', 'renderer.shadowMap.enabled = plugin()', 'plugin(renderer.shadowMap)',
    'renderer.shadowMap.transmitted = plugin()', 'renderer.shadowMap.transmitted ||= true',
    'renderer.shadowMap["transmitted"] = true', 'plugin(renderer.shadowMap.transmitted)',
    'renderer.shadowMap.render = plugin', 'renderer.backend.device', 'plugin(renderer)',
  ]) assert.equal(opaque(tail), true, tail);
  for (const filename of ['SunLight.js', 'SunLightNode.js', 'SunShadowNode.js', 'SunLightShadow.js',
    'GLTFLoader.js', 'SkeletonUtils.js', 'BufferGeometryUtils.js', 'RoomEnvironment.js']) {
    const mod = Object.values(graph.modules).find(m => m.id.endsWith('/' + filename));
    const changed = patch => inspectorRendererContract({...graph, modules: {
      ...graph.modules, [mod.id]: {...mod, ...patch},
    }});
    assert.equal(changed({content_hash: 'modified'}), null, filename);
    assert.equal(changed({static_imports: mod.static_imports.map(edge => ({...edge, resolved_id: entry.id}))}), null, filename);
  }
});

test("Inspector compute admission requires pinned addons, the shared renderer and direct calls", async () => {
  const file = path.resolve(upstreamBuild, '../examples/webgpu_compute_particles_fluid.html');
  const graph = await buildModuleGraph(file);
  const {entry, contract} = inspectorRendererContract(graph);
  const html = await fs.promises.readFile(file, 'utf8');
  const source = /<script type="module">([\s\S]*?)<\/script>/.exec(html)[1];
  const opaque = tail => analyzeModuleAst(source + '\n' + tail, entry.id, {}, contract).routing_facts.has_opaque_gl_escapes;
  assert.equal(opaque(''), false);
  const folder = "const group = renderer.inspector.createParameters('A').addFolder('B'); const nested = group.addFolder('C');";
  assert.equal(opaque('renderer.computeAsync(startup);'), false);
  for (const use of ['renderer.computeAsync = plugin', 'plugin(renderer.computeAsync)', 'await renderer.computeAsync(startup)',
    'renderer.computeAsync(startup).then(plugin)', 'renderer.computeAsync?.(startup)', 'renderer.computeAsync(...args)',
    'renderer["computeAsync"](startup)', 'renderer.computeAsync(startup, dispatchSize)'])
    assert.equal(opaque(use), true, use);
  assert.equal(opaque(folder + "nested.addColor(params, 'color').onChange(update);"), false);
  const display = 'nested.paramList.domElement.style.display';
  assert.equal(opaque(folder + display + " = 'none'; " + display + " = '';"), false);
  for (const use of [
    'plugin(nested.paramList.domElement)', 'const style = nested.paramList.domElement.style',
    'nested.paramList.domElement.style.color = "red"', 'nested.paramList.domElement.style = plugin',
    'nested["paramList"].domElement.style.display = "none"', 'nested.paramList.domElement.style[key] = "none"',
    display + ' = plugin()', display + ' = "block"', display + ' += "none"', 'plugin(' + display + ' = "none")',
    'let g = nested; g = plugin; g.paramList.domElement.style.display = "none"',
  ]) assert.equal(opaque(folder + use), true, use);
  for (const tail of ['plugin(nested)', 'nested.parameters.inspector.settings.extensions = {}', 'plugin(group.addFolder)'])
    assert.equal(opaque(folder + tail), true, tail);
  for (const tail of ['plugin(renderer)', 'renderer.backend.device', 'renderer.getContext()',
    'renderer.compute = plugin', 'plugin(renderer.compute)', 'plugin(renderer.compileAsync)', 'plugin(renderer.compileComputeAsync)'])
    assert.equal(opaque(tail), true, tail);
  for (const filename of ['WebGPU.js', 'BufferGeometryUtils.js', 'UltraHDRLoader.js']) {
    const mod = Object.values(graph.modules).find(m => m.id.endsWith('/' + filename));
    const changed = changes => inspectorRendererContract({...graph, modules: {
      ...graph.modules, [mod.id]: {...mod, ...changes},
    }});
    assert.equal(changed({content_hash: 'modified'}), null, filename);
    assert.equal(changed({static_imports: [{specifier: 'three', resolved_id: entry.id}]}), null, filename);
    assert.equal(changed({dynamic_imports: [{}]}), null, filename);
  }
});

test("H1 retains its upstream owner for an unverified Inspector backend prototype mutation", async () => {
  const out = fs.mkdtempSync(path.join(tmpdir(), "f3d_route_h1_"));
  const entry = path.resolve(upstreamBuild, "../examples/webgpu_performance_renderbundle.html");
  const result = await buildApplication(entry, path.join(out, "out"), { routeWebGPURenderer: true,
    documentRoot: path.resolve(upstreamBuild, '..'),
    transformModule: (code, {url}) => url.endsWith('/inspector/tabs/Settings.js') ? code + '\n// local Settings edit' : code });
  assert.equal(result.rendererRoute.routed, false);
  assert.ok(result.rendererRoute.decisions[0].reasons.includes("unresolved-force-webgl"));
  assert.ok(result.rendererRoute.decisions[0].reasons.includes("opaque-gl-escape"));
  assert.ok(!result.chunks.some(chunk => chunk.fileName.startsWith("f3d-renderer-runtime-")));
});

const GL_PROGRAM = `import * as THREE from 'three/legacy';
const renderer = new THREE.WebGLRenderer({ antialias: false });
export const isF3DRenderer = renderer.isF3DRenderer;
export const isWebGLRenderer = renderer.isWebGLRenderer;
export const anisotropy = renderer.capabilities.getMaxAnisotropy();
`;

function readsSourceGlState(source, usage) {
  const id = 'file:///application/main.mjs';
  return readsGlContextState({modules: {[id]: {}}}, '/application/main.mjs', undefined,
    {read(url) { assert.equal(url, id); return {code: source}; }}, undefined, usage);
}

test("canvas capture recognizes extracted methods without evaluating the source", () => {
  for (const source of [
    "const name = 'to' + 'Blob'; canvas[name]?.(done);",
    "const {['to' + 'DataURL']: encode} = canvas;",
    "const {transferToImageBitmap, convertToBlob} = canvas;",
    "canvas.captureStream(30);",
  ]) {
    const usage = {};
    assert.equal(readsSourceGlState(source, usage), false);
    assert.equal(usage.canvasCapture, true, source);
  }
  const usage = {};
  readsSourceGlState("const name = 'toDataURL'; function read(name) { return target[name](); }", usage);
  assert.equal(usage.canvasCapture, undefined, "a shadowed spelling is not a known canvas observation");
});

test('computed GL-context properties retain source ownership before renderer construction', () => {
  for (const expression of [
    "renderer.capabilities.maxTextures",
    "renderer['capabilities'].maxTextures",
    'renderer[`capabilities`].maxTextures',
    "renderer['cap' + 'abilities'].maxTextures",
    "renderer[flag ? 'capabilities' : 'extensions'].maxTextures",
    "renderer[(effect(), 'capabilities')].maxTextures",
    "renderer?.['capabilities']?.['maxTextures']",
    "renderer['capabilities'][capability]",
    "renderer['capabilities'][flag ? 'precision' : 'maxTextures']",
    "renderer['extensions']",
    "renderer['getContextAttributes']()",
    "renderer[`forceContextLoss`]()",
    "renderer['forceContextRestore']()",
  ]) assert.equal(readsSourceGlState(`const value = ${expression};`), true, expression);
  assert.equal(readsSourceGlState("const capabilities = renderer['capabilities']; capabilities.maxTextures;"), true);
});

test('computed served capabilities stay on the new renderer route', () => {
  for (const expression of [
    "renderer.capabilities.precision",
    "renderer['capabilities']['getMaxAnisotropy']()",
    'renderer[`capabilities`][`isWebGL2`]',
    "renderer['cap' + 'abilities']['getMax' + 'Precision']('highp')",
    "renderer?.['capabilities']?.['logarithmicDepthBuffer']",
    "renderer['capabilities'][flag ? 'precision' : 'reversedDepthBuffer']",
    "renderer[(effect(), 'capabilities')][(effect(), 'precision')]",
    "objects[index].visible",
  ]) assert.equal(readsSourceGlState(`const value = ${expression};`), false, expression);
});

test('computed capability analysis never evaluates source key expressions', () => {
  const key = '__f3d_capability_key_evaluated';
  const previous = Object.getOwnPropertyDescriptor(globalThis, key);
  Object.defineProperty(globalThis, key, {configurable: true, get() { assert.fail('source key evaluated during routing'); }});
  try {
    assert.equal(readsSourceGlState(`renderer[(globalThis.${key}, 'capabilities')].maxTextures;`), true);
    assert.equal(readsSourceGlState(`renderer['capabilities'][(globalThis.${key}, 'precision')];`), false);
  } finally {
    if (previous) Object.defineProperty(globalThis, key, previous);
    else delete globalThis[key];
  }
});

test('computed GL capability application emits the genuine synchronous source constructor', async t => {
  const a = app(GL_PROGRAM + "export const units = renderer['capabilities'].maxTextures;");
  const result = await buildApplication(a.entry, a.out, {routeWebGLRenderer: true});
  assert.equal(result.rendererRoute.routed, false);
  assert.equal(result.rendererRoute.reason, 'gl-context-state-read');
  assert.deepEqual(result.rendererRoute.substitutedModules, []);
  assert.ok(!result.chunks.some(chunk => chunk.fileName.startsWith('f3d-renderer-runtime-')));
  const marker = new Error('genuine source WebGL context request'), contexts = [];
  const canvas = {width: 32, height: 32, style: {}, addEventListener() {}, removeEventListener() {},
    setAttribute() {}, getContext(type) { contexts.push(type); throw marker; }};
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'document');
  Object.defineProperty(globalThis, 'document', {configurable: true, value: {createElementNS: () => canvas}});
  t.mock.method(console, 'error', () => {});
  try {
    await assert.rejects(import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href), error => error === marker);
    assert.deepEqual(contexts, ['webgl2']);
  } finally {
    if (previous) Object.defineProperty(globalThis, 'document', previous);
    else delete globalThis.document;
  }
});

test("WebGLRenderer prepares only requested shader exports from the pinned library", async () => {
  const library = JSON.stringify(pathToFileURL(path.join(upstreamBuild, "../examples/jsm/shaders/ToonShader.js")).href);
  for (const [request, expected] of [
    [`import {ToonShaderDotted as ink} from ${library}; export {ink};`, ["ToonShaderDotted"]],
    [`export {ToonShader2 as ink} from ${library};`, ["ToonShader2"]],
    [`import * as ink from ${library}; export {ink};`, ["ToonShader1", "ToonShader2", "ToonShaderHatching", "ToonShaderDotted"]],
    [`import ${library};`, []],
  ]) {
    const a = app(GL_PROGRAM + request);
    const result = await buildApplication(a.entry, a.out, { routeWebGLRenderer: true });
    assert.equal(result.rendererRoute.routed, true);
    assert.deepEqual((result.rendererRoute.pretranslatedShaders ?? []).map(s => s.name), expected, request);
    const includesFirst = result.emittedFiles.some(file =>
      file.endsWith(".js") && fs.readFileSync(path.join(a.out, file), "utf8").includes("ToonShader1"));
    assert.equal(includesFirst, expected.includes("ToonShader1"), request);
  }
});

test("an aliased material table shares prepared sources without evaluating application options", async () => {
  const a = app(GL_PROGRAM + `
    import {MeshPhongMaterial as Paint, MeshLambertMaterial as Matte} from 'three/legacy';
    export const surfaces = {
      first: new Paint({shininess: 1}), second: new Paint({shininess: 200}),
      lit: new Matte({vertexColors: true}), dynamic: new Paint(getUserOptions())
    };`);
  const r = await buildApplication(a.entry, a.out, {routeWebGLRenderer: true});
  assert.equal(r.rendererRoute.pretranslatedShaders, undefined);
  assert.deepEqual(r.rendererRoute.fixedMaterials.map(s => [s.name, s.materialSites]), [
    ['MeshPhongMaterial', 2], ['MeshLambertMaterial.vertexColors', 1],
  ]);
});

test("WebGLRenderer apps route only when opted in and free of GL escapes or GL-state reads", async () => {
  const plain = app(GL_PROGRAM);
  const off = await buildApplication(plain.entry, plain.out, { routeWebGPURenderer: true });
  assert.equal(off.rendererRoute.routed, false);
  const on = app(GL_PROGRAM);
  const r = await buildApplication(on.entry, on.out, { routeWebGLRenderer: true });
  assert.equal(r.rendererRoute.routed, true);
  assert.deepEqual(r.rendererRoute.substitutedModules, [pathToFileURL(path.join(upstreamBuild, "three.module.js")).href]);
  assert.ok(r.rendererRoute.decisions[0].reasons.includes("general-webgl-surface-admitted"));
  globalThis.document ??= { createElementNS: () => ({ width: 300, height: 150, style: {} }) };
  const emitted = await import(pathToFileURL(path.join(on.out, "main.js")).href);
  assert.equal(emitted.isWebGLRenderer, true);
  assert.equal(emitted.isF3DRenderer, true);
  assert.equal(emitted.anisotropy, 16, "served: this route's sampler ceiling");

  for (const [body, reason] of [
    [GL_PROGRAM + "export const units = renderer.capabilities.maxTextures;", "gl-context-state-read"],
    [GL_PROGRAM + "export const gl = renderer.getContext();", "construction-site-not-general-webgpu"],
    [GL_PROGRAM + "export const ext = document.createElement('canvas').getContext('webgl2').getExtension('x');", "construction-site-not-general-webgpu"],
  ]) {
    const a = app(body);
    const result = await buildApplication(a.entry, a.out, { routeWebGLRenderer: true });
    assert.equal(result.rendererRoute.routed, false, body);
    assert.equal(result.rendererRoute.reason, reason);
  }
});

test("VideoFrameTexture selects source WebGL and keeps native WebGPU with an imported media helper", async () => {
  for (const [program, specifier, options, native] of [
    [GL_PROGRAM, "three/legacy", {routeWebGLRenderer: true, visualPreset: "parity"}, false],
    [GL_PROGRAM, "three/legacy", {}, false],
    [PROGRAM, "three/webgpu", {routeWebGPURenderer: true}, true],
  ]) {
    const a = app(program + `import {map} from './video.js'; export const material = new THREE.MeshBasicMaterial({map});`);
    fs.writeFileSync(path.join(a.dir, "video.js"),
      `import {VideoFrameTexture as FrameMap} from '${specifier}'; const Make = FrameMap; export const map = new Make();`);
    const {rendererRoute} = await buildApplication(a.entry, a.out, options);
    assert.equal(rendererRoute.routed, native);
    assert.equal(rendererRoute.decisions[0].route, native ? "general-webgpu" : "exact-backend");
    if (!native) {
      assert.deepEqual(rendererRoute.decisions[0].reasons, ["webgl-video-frame-texture"]);
      assert.equal(rendererRoute.visualPipeline, "source");
      assert.deepEqual(rendererRoute.substitutedModules, []);
    }
  }
});

test("WebGL canvas snapshots retain the source renderer before canvas acquisition", async () => {
  for (const [body, options] of [
    ["export const snapshot = () => renderer.domElement.toDataURL();", {}],
    ["export const save = fn => renderer.domElement['to' + 'Blob'](fn);",
      {routeWebGLRenderer: true, visualPreset: "parity"}],
  ]) {
    const a = app(GL_PROGRAM + body);
    const {rendererRoute} = await buildApplication(a.entry, a.out, options);
    assert.equal(rendererRoute.routed, false, body);
    assert.match(rendererRoute.reason, /webgl-canvas-capture/);
    assert.equal(rendererRoute.visualPipeline, "source");
    assert.deepEqual(rendererRoute.substitutedModules, []);
    assert.equal(rendererRoute.decisions[0].route, "exact-backend");
    assert.deepEqual(rendererRoute.decisions[0].reasons, ["webgl-canvas-capture"]);
  }
});

test("native WebGPU canvas exports retain source submission even after asynchronous init", async () => {
  for (const [body, options] of [
    ["await renderer.init(); export const png = renderer.domElement.toDataURL();",
      {routeWebGPURenderer: true}],
    ["import {snapshot} from './snapshot.js'; export const canRestore = typeof renderer.forceContextRestore === 'function'; export {snapshot};", {}],
  ]) {
    const a = app(PROGRAM + body);
    fs.writeFileSync(path.join(a.dir, "snapshot.js"),
      "export const snapshot = save => document.querySelector('canvas').toBlob(save);");
    const {rendererRoute} = await buildApplication(a.entry, a.out, options);
    assert.equal(rendererRoute.routed, false, body);
    assert.equal(rendererRoute.visualPipeline, "source");
    assert.equal(rendererRoute.decisions[0].route, "exact-backend");
    assert.deepEqual(rendererRoute.decisions[0].reasons, ["webgpu-canvas-capture"]);
    assert.deepEqual(rendererRoute.substitutedModules, []);
  }
});

test("canvas image consumers distinguish a possible renderer source from a fresh texture", () => {
  const reads = source => analyzeModuleAst(source, "file:///main.js").routingFacts.readsCanvasImage === true;
  for (const source of [
    "const c = document.getElementById('c'); const alias = c; ctx.drawImage(alias, 0, 0);",
    "const key = 'draw' + 'Image'; ctx[key](document.querySelector('canvas'), 0, 0);",
    "const get = 'getElementById'; createImageBitmap(document[get]('screen'));",
    "const page = window.document; ctx.drawImage(page.querySelector('canvas'), 0, 0);",
    "window.createImageBitmap(document.body.querySelector('canvas'));",
    "ctx.createPattern(document.querySelector('#scene'), 'repeat');",
    "new VideoFrame(document.getElementById('scene'), {timestamp: 0});",
    GL_PROGRAM + "ctx.drawImage(renderer.domElement, 0, 0);",
  ]) assert.equal(reads(source), true, source);
  for (const source of [
    "ctx.drawImage(document.createElement('canvas'), 0, 0);",
    "const image = new Image(); createImageBitmap(image);",
    "function draw(document) { ctx.drawImage(document.getElementById('tile'), 0, 0); }",
    "function draw(window) { ctx.drawImage(window.document.querySelector('canvas'), 0, 0); }",
    "document.querySelector('canvas').getContext('2d').drawImage(sprite, 0, 0);",
  ]) assert.equal(reads(source), false, source);
});

test("reading a canvas by DOM lookup retains source pixels on both renderer families", async () => {
  for (const [program, copy, options] of [
    [GL_PROGRAM, "ctx.drawImage(document.getElementById('c'), 0, 0);", {}],
    [PROGRAM, "await renderer.init(); const c = document.querySelector('canvas'); await createImageBitmap(c);",
      {routeWebGPURenderer: true}],
    [GL_PROGRAM, "ctx.drawImage(renderer.domElement, 0, 0);", {}],
  ]) {
    const a = app(program + copy);
    const {rendererRoute} = await buildApplication(a.entry, a.out, options);
    assert.equal(rendererRoute.routed, false, copy);
    assert.equal(rendererRoute.decisions[0].route, "exact-backend", copy);
    assert.equal(rendererRoute.visualPipeline, "source", copy);
    assert.equal(rendererRoute.surfaceEnhancement, undefined, copy);
    assert.deepEqual(rendererRoute.substitutedModules, [], copy);
  }
});

test("drawing a fresh texture leaves a page-supplied renderer canvas eligible", async () => {
  const a = app(GL_PROGRAM.replace("antialias: false", "canvas: document.getElementById('screen')") + `
    const tile = document.createElement('canvas');
    export function stamp(ctx) { ctx.drawImage(tile, 0, 0); }`);
  const {rendererRoute} = await buildApplication(a.entry, a.out, {routeWebGLRenderer: true, visualPreset: "parity"});
  assert.equal(rendererRoute.routed, true, rendererRoute.reason);
  assert.equal(rendererRoute.decisions[0].route, "general-webgpu");
});

test("an imported canvas encoder keeps an already retained renderer's original pixels", async () => {
  const a = app(GL_PROGRAM + `import {save} from './save.js';
    export const snapshot = () => save(renderer.domElement);`);
  fs.writeFileSync(path.join(a.dir, "save.js"), `
    export function save(canvas) {
      const {toDataURL: encode} = canvas;
      return encode.call(canvas);
    }`);
  const {rendererRoute} = await buildApplication(a.entry, a.out);
  assert.equal(rendererRoute.routed, false);
  assert.equal(rendererRoute.decisions[0].route, "exact-backend");
  assert.equal(rendererRoute.visualPipeline, "source");
  assert.equal(rendererRoute.surfaceEnhancement, undefined);
  assert.deepEqual(rendererRoute.substitutedModules, []);
});

test("served capability reads (getMaxAnisotropy) do not veto the WebGL route", async () => {
  const a = app(GL_PROGRAM + "export const aniso = renderer.capabilities.getMaxAnisotropy();");
  const r = await buildApplication(a.entry, a.out, { routeWebGLRenderer: true });
  assert.equal(r.rendererRoute.routed, true);
});

test('automatic WebGPU uses the authored grade at both ends of a scene transition', async () => {
  const entry = path.resolve(upstreamBuild, '../examples/webgpu_postprocessing_transition.html');
  const {rendererRoute} = await buildApplication(entry, tmpdir(), {inMemory: true});
  assert.equal(rendererRoute.routed, true);
  assert.deepEqual(rendererRoute.targets.map(t => t.exportName), ['WebGPURenderer']);
  assert.equal(rendererRoute.visualFallback, 'authored-postprocessing');
  assert.equal(rendererRoute.visualPipeline, 'parity');
  assert.equal(rendererRoute.surfaceEnhancement, undefined);
});

test("automatic forward lighting and explicit presets reach eligible browser constructors", async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "document");
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "document", previous);
    else delete globalThis.document;
  });
  globalThis.document ??= { createElementNS: () => ({ width: 300, height: 150, style: {} }) };
  for (const [source, name, visualPreset] of [
    [GL_PROGRAM, "WebGLRenderer", undefined],
    [PROGRAM, "WebGPURenderer", undefined],
    [GL_PROGRAM, "WebGLRenderer", "studio"],
    [PROGRAM, "WebGPURenderer", "cinematic"],
  ]) {
    const a = app(source + "export const preset = renderer.info.f3d?.visualPreset;");
    const result = await buildApplication(a.entry, a.out, {visualPreset});
    assert.deepEqual(result.rendererRoute.targets.map(t => t.exportName), [name]);
    assert.equal(shipsTexturePipeline(result), visualPreset !== undefined);
    const emitted = await import(pathToFileURL(path.join(a.out, "main.js")).href);
    assert.equal(emitted.isF3DRenderer, true);
    assert.equal(emitted.preset.name, visualPreset ?? "studio");
    assert.equal(emitted.preset.allowParityBenchmarkClaim, false);
    if (!visualPreset) {
      assert.equal(result.visualPreset.pipeline, "forward-studio");
      assert.equal(emitted.preset.pipeline, "forward-studio");
      assert.equal(emitted.preset.idleRefine, false);
      assert.equal(emitted.preset.autoExposure, true);
      assert.equal(emitted.preset.centerWeightedExposure, true);
      assert.equal(emitted.preset.localExposure, false);
      assert.equal(emitted.preset.bloomMode, "none");
      assert.equal(fs.existsSync(path.join(a.out, "f3d_visual")), false);
    } else assert.equal(emitted.preset.pipeline, undefined);
  }
});

test("the ingestion CLI accepts an inline visual preset without consuming the next flag", () => {
  const a = app(GL_PROGRAM);
  const cli = fileURLToPath(new URL("./cli.mjs", import.meta.url));
  const report = path.join(a.dir, "report.json");
  const run = preset => spawnSync(process.execPath, [cli, "--entry", a.entry,
    "--package-root", path.dirname(upstreamBuild), "--visual-preset=" + preset,
    "--build-app", a.out, "--output", report], {encoding: "utf8"});
  for (const invalid of ["", "studio2"]) {
    const result = run(invalid);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /Unknown --visual-preset/);
  }
  const result = run("studio");
  assert.equal(result.status, 0, result.stderr);
  assert.equal(JSON.parse(fs.readFileSync(report, "utf8")).rendererRoute.routed, true);
});

test("preset routing respects explicit selection, native access and parity", async () => {
  for (const options of [{routeWebGLRenderer: false}, {visualPreset: "parity"}, {visualPreset: "studio", routeWebGLRenderer: false}]) {
    const a = app(GL_PROGRAM);
    const result = await buildApplication(a.entry, a.out, options);
    assert.equal(result.rendererRoute, undefined);
  }
  for (const [source, options, refusal] of [
    [GL_PROGRAM, {routeWebGPURenderer: true}, "no-webgpu-renderer-construction"],
    [GL_PROGRAM + "export const gl = renderer.getContext();", {}, "construction-site-not-general-webgpu"],
    [GL_PROGRAM + "export const max = renderer.capabilities.maxTextures;", {}, "gl-context-state-read"],
    ["export { WebGLRenderer } from 'three/legacy';", {}, "no-webgl-renderer-construction"],
  ]) {
    const a = app(source);
    const {rendererRoute} = await buildApplication(a.entry, a.out, {visualPreset: "studio", ...options});
    assert.equal(rendererRoute.routed, false);
    assert.ok(rendererRoute.reason.split(",").includes(refusal), rendererRoute.reason);
    assert.deepEqual(rendererRoute.substitutedModules, []);
    if (refusal === "no-webgl-renderer-construction") assert.deepEqual(rendererRoute.decisions, []);
  }
});

test("integer target detection handles independent storage clues and leaves ordinary targets alone", () => {
  const id = 'file:///application/main.mjs';
  for (const [options, expected] of [
    ["internalFormat:'RGBA32I'", true], ["internalFormat:'R16UI'", true], ["format:T.RGIntegerFormat", true],
    ["type:Int", true], ["type:T.HalfFloatType,format:T.RGBAFormat", false], ["internalFormat:'RGBA16F'", false],
  ]) {
    const usage = {};
    const code = `import {WebGLRenderTarget as Target, IntType as Int} from 'three';
      new Target(1,1,{${options}});`;
    readsGlContextState({modules:{[id]:{}}}, '/application/main.mjs', undefined, {read:()=>({code})}, undefined, usage);
    assert.equal(Boolean(usage.integerTarget), expected, options);
  }
});

test("a WebGL integer picking target retains the source renderer before canvas acquisition", async () => {
  const a = app(GL_PROGRAM + `
    const ids = new THREE.WebGLRenderTarget(1, 1, {
      type: THREE.IntType, format: THREE.RGBAIntegerFormat, internalFormat: 'RGBA32I'
    });
    export function pick() { renderer.setRenderTarget(ids); }
  `);
  const result = await buildApplication(a.entry, a.out);
  assert.equal(result.rendererRoute.routed, false);
  assert.match(result.rendererRoute.reason, /webgl-integer-render-target/);
  assert.equal(result.rendererRoute.visualFallback, "source-renderer");
  assert.equal(result.visualPreset, undefined);
});

test("automatic WebGL builds keep a shared environment capture on one renderer", async () => {
  const a = app(GL_PROGRAM + `
    const scene = new THREE.Scene();
    const sky = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial());
    scene.add(sky);
    const generator = new THREE.PMREMGenerator(renderer);
    scene.environment = generator.fromScene(sky).texture;
    renderer.render(scene, new THREE.PerspectiveCamera());
  `);
  const result = await buildApplication(a.entry, a.out);
  assert.equal(result.rendererRoute.routed, false);
  assert.match(result.rendererRoute.reason, /webgl-pmrem-shared-geometry/);
  assert.equal(result.rendererRoute.decisions[0].route, "exact-backend");
  assert.equal(result.rendererRoute.visualFallback, "source-renderer");
  assert.deepEqual(result.rendererRoute.substitutedModules, []);
  const direct = await buildApplication(a.entry, path.join(a.dir, "forced"), {routeWebGLRenderer: true});
  assert.equal(direct.rendererRoute.routed, true);
});

test("capture ownership accounts for computed access and fresh environments", () => {
  const id = 'file:///application/main.mjs';
  for (const [code, shared] of [
    ['gen["from" + "Scene"](sky)', true],
    ['gen?.fromSceneAsync(scene)', true],
    ['const sky = new Sky(); gen.fromScene(sky)', true],
    ['class RoomEnvironment { constructor() { return shared; } } gen.fromScene(new RoomEnvironment())', true],
    ['const room = new RoomEnvironment(); gen.fromScene(room)', true],
    ['const room = new RoomEnvironment(); scene.add(room); gen.fromScene(room)', true],
    ['const room = new RoomEnvironment(); gen.fromScene(room); draw(room)', true],
    ['gen.fromEquirectangular(map)', false],
  ]) {
    const usage = {};
    readsGlContextState({modules:{[id]:{}}}, '/application/main.mjs', undefined, {read:()=>({code})}, undefined, usage);
    assert.equal(Boolean(usage.sharedCapture), shared, code);
  }
});

test('capture ownership requires the imported r186 room constructor at the use site', async () => {
  const entry = path.resolve(upstreamBuild, '../examples/webgl_loader_gltf_sheen.html');
  const graph = await buildModuleGraph(entry);
  const id = Object.keys(graph.modules).find(key => key.includes('#inline-module-'));
  const room = graph.modules[id].static_imports.find(edge => edge.specifier.endsWith('/RoomEnvironment.js'));
  const modules = {[id]: graph.modules[id], [room.resolved_id]: graph.modules[room.resolved_id]};
  for (const [code, shared] of [
    ['gen.fromScene(new RoomEnvironment())', false],
    ['function main(){ const room = new RoomEnvironment(); gen.fromScene(room); }', false],
    ['function main(RoomEnvironment){ gen.fromScene(new RoomEnvironment()); }', true],
    ['function main(){ const room = new RoomEnvironment(); scene.add(room); gen.fromScene(room); }', true],
  ]) {
    const usage = {};
    readsGlContextState({modules}, entry, undefined, {read:()=>({code})}, undefined, usage);
    assert.equal(Boolean(usage.sharedCapture), shared, code);
  }
});

async function openStudioApp(t, out, page) {
  const {startApplicationServer} = await import('./serve_application.mjs');
  const {launchChromeWebGpuSession} = await import('../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs');
  const server = await startApplicationServer(out, {port:0});
  t.after(() => server.close());
  const browser = await launchChromeWebGpuSession({requireHardware:true});
  t.after(() => browser.close());
  const url=page?new URL(page,server.url).href:server.url;
  await browser.navigate(url);
  // Navigation can return while the previous execution context is retiring.
  for (let i=0; i<100; ++i) {
    if (await browser.evaluate('location.href').catch(() => '') === url) break;
    await new Promise(resolve => setTimeout(resolve, 25));
  }
  assert.equal(await browser.evaluate('location.href'), url);
  return browser;
}

for(const webgl of [true,false])
test(`automatic Studio filters loaded cutouts and paired material images in a packaged ${webgl?'WebGL':'WebGPU'} application`, {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a = app(`
    import * as T from '${webgl?'three/legacy':'three/webgpu'}';
    export async function draw(maskUrl,mixed=false) {
      const renderer=new T.${webgl?'WebGLRenderer':'WebGPURenderer'}();
      ${webgl?'':'await renderer.init();'}
      renderer.setSize(128,128);
      const scene=new T.Scene(),camera=new T.PerspectiveCamera(55,1,.1,20);
      camera.position.z=3;
      const map=await new T.TextureLoader().loadAsync(maskUrl);
      map.colorSpace=T.SRGBColorSpace;
      const make=values=>{
        const tex=new T.Texture(new ImageData(Uint8ClampedArray.from(values),2,2));
        tex.needsUpdate=true;
        return tex;
      };
      const normalMap=make([160,128,250,255,95,127,250,255,160,128,250,255,95,127,250,255]);
      const roughnessMap=make([12,40,0,255,12,40,0,255,12,40,0,255,12,40,0,255]);
      const material=new T.MeshStandardMaterial({map,alphaTest:.5,normalMap,roughnessMap,metalnessMap:roughnessMap});
      const mesh=new T.Mesh(new T.PlaneGeometry(2,2),material);
      scene.add(mesh,new T.DirectionalLight(0xffffff,2));
      const maps=[map,normalMap,roughnessMap];
      if(mixed){
        const dataOf=(src,rg=false)=>{
          const data=new Uint8Array(src.image.data);
          const t=rg?new T.DataTexture(data.filter((_,i)=>i%4<2),2,2,T.RGFormat):new T.DataTexture(data,2,2);
          t.flipY=src.flipY;t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
          t.needsUpdate=true;
          return t;
        };
        for(const typedNormal of [true,false]){
          const n=typedNormal?dataOf(normalMap,mixed==='rg'):make(normalMap.image.data);
          const r=typedNormal?make(roughnessMap.image.data):dataOf(roughnessMap);
          const m=new T.MeshStandardMaterial({normalMap:n,roughnessMap:r,metalnessMap:r});
          scene.add(new T.Mesh(mesh.geometry,m));
          maps.push(n,r);
        }
      }
      const versions=maps.map(t=>t.version);
      const frames=[];
      try{
        for(const strength of [1,1,0,1]){
          material.normalScale.set(strength,1);
          renderer.render(scene,camera);
          await renderer.waitForGPU();
          const info=renderer.info.f3d;
          const textures=info.sessionDiagnostics.renderer.scene.bridges[0].textures;
          frames.push([textures.externalCopies,textures.conditionedUploads,info.presentedRenders]);
        }
        return {frames,versions,after:maps.map(t=>t.version)};
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const browser=await openStudioApp(t,a.out);
  const png=fs.readFileSync(path.resolve(upstreamBuild,'../examples/textures/sprites/disc.png'),'base64');
  const {frames,versions,after}=await browser.evaluate(`import('./main.js').then(m=>m.draw('data:image/png;base64,${png}'))`);
  assert.deepEqual(frames,[[3,2,1],[3,2,2],[3,2,3],[3,3,4]]);
  assert.deepEqual(after,versions);
  const mixed=await browser.evaluate(`import('./main.js').then(m=>m.draw('data:image/png;base64,${png}',true))`);
  assert.deepEqual(mixed.frames,[[5,4,1],[5,4,2],[5,4,3],[5,5,4]]);
  assert.deepEqual(mixed.after,mixed.versions);
  const rg=await browser.evaluate(`import('./main.js').then(m=>m.draw('data:image/png;base64,${png}','rg'))`);
  assert.deepEqual(rg.frames,mixed.frames);
  assert.deepEqual(rg.after,rg.versions);
});

// Observe the presented image without requiring GL access in the application.
async function studioCenterPixels(browser,...inputs) {
  return browser.evaluate(`(async()=>{
    const {draw}=await import('./main.js');
    const ctx=new OffscreenCanvas(64,64).getContext('2d'),frames=[];
    // Transparent pixels must replace the previous frame and renderer.
    ctx.globalCompositeOperation='copy';
    const acquire=GPUCanvasContext.prototype.getCurrentTexture,submit=GPUQueue.prototype.submit;
    let canvas;
    try{
      GPUCanvasContext.prototype.getCurrentTexture=function(){canvas=this.canvas;return acquire.call(this);};
      GPUQueue.prototype.submit=function(commands){
        submit.call(this,commands);
        if(!canvas)return;
        ctx.drawImage(canvas,0,0);canvas=null;
        frames.push(Array.from(ctx.getImageData(32,32,1,1).data));
      };
      const presented=[];
      for(const input of ${JSON.stringify(inputs)})presented.push(await draw(input));
      return {frames,presented};
    }finally{GPUCanvasContext.prototype.getCurrentTexture=acquire;GPUQueue.prototype.submit=submit;}
  })()`);
}

test('routed Physical map split and merge match r186 across submitted frames', {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from 'three/webgpu';
    export async function draw([shared,warm]){
      const renderer=new T.WebGPURenderer();
      await renderer.init();renderer.setSize(64,64);
      const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.1,10);
      camera.position.z=2;
      const color=(r,b)=>{
        const map=new T.DataTexture(Uint8Array.of(r,25,b,255),1,1);
        map.colorSpace=T.SRGBColorSpace;map.needsUpdate=true;return map;
      };
      const a=color(240,10),b=color(20,230);
      const m=new T.MeshPhysicalMaterial({map:a,specularColorMap:shared?a:b,roughness:.4});
      m.positionNode=T.TSL.positionLocal;
      const mesh=new T.Mesh(new T.PlaneGeometry(2,2),m);
      const sun=new T.DirectionalLight(0xffffff,2);sun.position.z=3;
      scene.add(mesh,sun);
      let calls=0;mesh.onBeforeRender=()=>{calls++};
      const render=()=>renderer.render(scene,camera);
      try {
        if(warm)await renderer.compileAsync(scene,camera);
        calls=0;
        render();
        m.specularColorMap=shared?b:a;render();
        m.needsUpdate=true;render();
        m.map=b;m.specularColorMap=a;render();
        m.map=a;m.specularColorMap=shared?a:b;render();
        const f=renderer.info.f3d;
        if(f)await renderer.waitForGPU();
        return [calls,a.version,b.version,f?.route??null,f?.presentedRenders??0,f?.nativeDrawCalls??0];
      } finally {m.dispose();a.dispose();b.dispose();mesh.geometry.dispose();renderer.dispose();}
    }
  `);
  const reference=path.join(a.dir,'reference');
  await buildApplication(a.entry,reference,{visualPreset:'parity'});
  const routed=await buildApplication(a.entry,a.out,{routeWebGPURenderer:true});
  assert.equal(routed.rendererRoute.routed,true,routed.rendererRoute.reason);
  const inputs=[[true,false],[false,false],[true,true],[false,true]];
  const expected=await studioCenterPixels(await openStudioApp(t,reference),...inputs);
  const actual=await studioCenterPixels(await openStudioApp(t,a.out),...inputs);
  for(const info of expected.presented)assert.deepEqual(info,[5,1,1,null,0,0]);
  // presentedRenders is cumulative. nativeDrawCalls describes the last render.
  for(const info of actual.presented)assert.deepEqual(info,[5,1,1,'general-webgpu',5,1]);
  assert.equal(expected.frames.length,20);
  assert.equal(actual.frames.length,20);
  for(let i=0;i<20;i++){
    const pixel=expected.frames[i];
    assert.ok(i%5===3?pixel[2]>pixel[0]:pixel[0]>pixel[2],`reference frame ${i}: ${pixel}`);
    assert.ok(pixel.every((v,c)=>Math.abs(actual.frames[i][c]-v)<=4),
      `frame ${i}: ${actual.frames[i]} vs ${pixel}`);
  }
});

test('automatic Studio keeps queued water and off-camera emitter colors in a packaged WebGL application', {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from 'three/legacy';
    export async function draw(water) {
      const renderer=new T.WebGLRenderer({antialias:true});
      renderer.setSize(64,64);renderer.toneMappingExposure=1.01;
      const scene=new T.Scene(),camera=new T.PerspectiveCamera(45,1,.1,20);
      camera.position.set(0,water?2.9:1.5,.15);camera.lookAt(0,0,0);
      const floor=new T.Mesh(new T.PlaneGeometry(6,6),new T.MeshStandardMaterial({
        color:water?0x101010:0xffffff,emissive:water?0xffffff:0,roughness:1}));
      const mask=new T.DataTexture(Uint8Array.of(255,0,0,255),1,1);mask.needsUpdate=true;
      const m=water?new T.MeshPhysicalMaterial({transmission:1,ior:1.333,thickness:1,roughness:.02,attenuationDistance:1}):
        new T.MeshStandardMaterial({color:0,emissiveMap:mask,emissiveIntensity:16});
      const panel=new T.Mesh(new T.PlaneGeometry(water?5:2,water?5:2),m);
      floor.rotation.x=-Math.PI/2;panel.rotation.x=water?-Math.PI/2:Math.PI/2;panel.position.y=water?1:3;
      scene.add(floor,panel,new T.AmbientLight(0xffffff,.02));
      const tint=water?m.attenuationColor:m.emissive;
      const samples=[];
      try{
        for(const color of [0xffffff,0xffffff,0x00ff00]){
          tint.setHex(color);
          renderer.render(scene,camera);
          tint.setHex(0x0000ff);
          await renderer.waitForGPU();
          samples.push(renderer.info.f3d.visualPreset.surfaceLight.samples);
        }
        return [renderer.info.f3d.route,renderer.info.f3d.presentedRenders,...samples];
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const browser=await openStudioApp(t,a.out);
  const {frames,presented}=await studioCenterPixels(browser,true,false);
  for(const p of presented)assert.deepEqual(p,['general-webgpu',3,8,16,8]);
  assert.equal(frames.length,6);
  for(const [r,g,b] of frames.slice(0,2))assert.ok(r>120 && Math.max(r,g,b)-Math.min(r,g,b)<10,JSON.stringify(frames));
  const [r,g,b]=frames[2];
  assert.ok(g>r+40 && g>b+40,JSON.stringify(frames));
  for(const [r,g,b] of frames.slice(3,5))assert.ok(r>g+60 && r>b+60,JSON.stringify(frames));
  assert.ok(Math.max(...frames[5].slice(0,3))<50,JSON.stringify(frames));
});

for(const webgl of [true,false])
test(`automatic Studio freezes queued light pixels and UVs in packaged ${webgl?'WebGL':'WebGPU'} frames`, {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from '${webgl?'three/legacy':'three/webgpu'}';
    export async function draw(basic) {
      const renderer=new T.${webgl?'WebGLRenderer':'WebGPURenderer'}({antialias:true});
      ${webgl?'':'await renderer.init();'}
      renderer.setSize(64,64);renderer.toneMappingExposure=1.01;
      const scene=new T.Scene(),camera=new T.PerspectiveCamera(50,1,.1,20);
      camera.position.set(0,1.5,.1);camera.lookAt(0,0,0);
      const mask=new T.DataTexture(new Uint8Array(8),2,1);
      mask.needsUpdate=true;mask.repeat.x=0;
      let uploads=0;
      ${webgl?'mask.onUpdate=()=>uploads++;':''}
      const floor=new T.Mesh(new T.PlaneGeometry(6,6),new T.MeshStandardMaterial({roughness:1}));
      const material=basic?new T.MeshBasicMaterial({color:new T.Color(12,12,12),map:mask}):
        new T.MeshStandardMaterial({color:0,emissive:0xffffff,emissiveIntensity:16,emissiveMap:mask});
      const panel=new T.Mesh(new T.PlaneGeometry(2,2),material);
      const slot=basic?'map':'emissiveMap';
      floor.rotation.x=-Math.PI/2;panel.rotation.x=Math.PI/2;panel.position.y=3;
      scene.add(floor,new T.AmbientLight(0xffffff,.02));
      const render=x=>{mask.offset.x=x;renderer.render(scene,camera);};
      try{
        if(basic){renderer.render(scene,camera);await renderer.waitForGPU();}
        scene.add(panel);
        if(basic){
          // A placeholder can finish loading without changing the mesh count.
          const plane=panel.geometry;
          panel.geometry=new T.SphereGeometry(.35,10,6);
          for(let i=0;i<2;i++){renderer.render(scene,camera);await renderer.waitForGPU();}
          panel.geometry=plane;
        }
        render(.25);
        mask.image.data.set([255,0,0,255,0,255,0,255]);render(.25);
        mask.needsUpdate=true;render(.25);render(.75);
        mask.image.data.set([0,0,255,255,255,255,255,255]);
        mask.addUpdateRange(0,4);
        mask.needsUpdate=true;render(.75);render(.25);mask.offset.x=.75;
        const ctx=new OffscreenCanvas(8,8).getContext('2d');
        ctx.fillRect(0,0,8,8);
        const image=material[slot]=new T.CanvasTexture(ctx.canvas);
        renderer.render(scene,camera);
        ctx.fillStyle='white';ctx.fillRect(0,0,8,8);renderer.render(scene,camera);
        image.needsUpdate=true;renderer.render(scene,camera);
        material[slot]=mask;
        // The device may still be initializing. Hiding the light now must
        // leave the layout and pixels of every earlier frame intact.
        if(!basic){material.visible=false;renderer.render(scene,camera);}
        await renderer.waitForGPU();
        material.visible=true;
        const ranges=mask.updateRanges.length;
        render(.75);await renderer.waitForGPU();
        mask.clearUpdateRanges();mask.needsUpdate=true;render(.75);await renderer.waitForGPU();
        mask.image.data.set([0,255,0,255],4);
        mask.dispose();render(.75);await renderer.waitForGPU();
        const hdr=material[slot]=new T.DataTexture(Uint16Array.of(0,0,0x3c00,0x3c00),1,1,T.RGBAFormat,T.HalfFloatType);
        renderer.render(scene,camera);
        hdr.needsUpdate=true;renderer.render(scene,camera);await renderer.waitForGPU();
        const f=renderer.info.f3d,charts=f.visualPreset.surfaceLight.charts;
        let growth=0;
        if(!basic){
          // Fill all four default slots, then add and remove a fifth mask
          // off camera. Keep the larger allocation when the mask goes away.
          material.emissiveMap=null;
          for(let i=0;i<4;i++){
            const map=new T.DataTexture(Uint8Array.of(255,255,255,255),1,1);
            map.needsUpdate=true;
            const p=new T.Mesh(new T.PlaneGeometry(.8,.8),new T.MeshStandardMaterial({map}));
            p.position.set(-2.7+1.55*i,1.25,-2.95);scene.add(p);
          }
          render(.25);await renderer.waitForGPU();
          const base=f.visualPreset.surfaceLight.bytes;
          material.emissiveMap=mask;render(.25);render(.75);
          material.emissiveMap=null;render(.75);
          await renderer.waitForGPU();
          growth=f.visualPreset.surfaceLight.bytes-base;
          material.emissiveMap=mask;render(.75);await renderer.waitForGPU();
        }
        const after=f.visualPreset.surfaceLight.charts;
        if(!basic){
          // The lamp loads first. Adding a receiver cannot publish an
          // unrequested blue edit to either the light or its camera image.
          const studio=new T.Scene();
          studio.add(panel);
          const lamp=material.emissiveMap=new T.DataTexture(Uint8Array.of(255,0,0,255),1,1);
          lamp.needsUpdate=true;
          camera.lookAt(0,panel.position.y,0);renderer.render(studio,camera);
          lamp.image.data.set([0,0,255,255]);
          studio.add(floor,new T.AmbientLight(0xffffff,.02));
          camera.lookAt(0,0,0);renderer.render(studio,camera);await renderer.waitForGPU();
          floor.visible=false;camera.lookAt(0,panel.position.y,0);renderer.render(studio,camera);await renderer.waitForGPU();
          floor.visible=true;camera.lookAt(0,0,0);lamp.needsUpdate=true;renderer.render(studio,camera);await renderer.waitForGPU();
          // The second, dim lamp can change the first lamp's WebGL storage
          // in this very frame. A WebGPU clone has its own upload history.
          const twin=panel.clone();
          twin.material=material.clone();twin.position.x=2.1;twin.material.emissiveIntensity=.1;
          const copy=twin.material.emissiveMap=lamp.clone();
          studio.add(twin);renderer.render(studio,camera);await renderer.waitForGPU();
          copy.image.data.set([255,0,0,255]);copy.needsUpdate=true;
          renderer.render(studio,camera);await renderer.waitForGPU();
          twin.visible=false;renderer.render(studio,camera);await renderer.waitForGPU();
        }else{
          // Observe the lamp from the floor before turning to face it.
          // A future disposal must not change either of the queued views.
          const tex=material.map=new T.DataTexture(Uint8Array.of(255,0,0,255,0,255,0,255),2,1);
          tex.repeat.set(0,0);tex.offset.set(1.25,.5);tex.needsUpdate=true;
          const pair=()=>{
            camera.lookAt(0,0,0);renderer.render(scene,camera);
            camera.lookAt(0,3,0);renderer.render(scene,camera);
          };
          pair();
          tex.wrapS=T.RepeatWrapping;tex.needsUpdate=true;pair();
          material.needsUpdate=true;pair();
          tex.wrapS=T.ClampToEdgeWrapping;tex.needsUpdate=true;pair();
          material.dispose();pair();
          await renderer.waitForGPU();
        }
        return [f.route,f.presentedRenders,charts,uploads,ranges,growth,after];
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const {frames,presented}=await studioCenterPixels(await openStudioApp(t,a.out),false,true);
  // An off-camera panel cannot acknowledge a WebGL upload. WebGPU
  // ignores pixel rows entirely and publishes both texels.
  assert.deepEqual(presented,[['general-webgpu',27,2,0,1,4*(128**2+16**2),6],
    ['general-webgpu',27,2,0,1,0,2]]);
  const colors=frames.map(([r,g,b])=>{
    if(Math.max(r,g,b)<50)return 'dark';
    if(Math.min(r,g,b)>180 && Math.max(r,g,b)-Math.min(r,g,b)<10)return 'white';
    return r>Math.max(g,b)+40?'red':g>Math.max(r,b)+40?'green':b>Math.max(r,g)+40?'blue':'other';
  });
  const right=webgl?'green':'white';
  const queued=['dark','dark','red','green',right,'blue','dark','dark','white'];
  const reused=[right,'white','green','dark','blue'];
  const original=webgl?'red':'blue';
  const change=webgl?'red':'green',restore=webgl?'green':'red';
  assert.deepEqual(colors,[...queued,'dark',...reused,'white','blue','green','white','green','red','red','red','blue',
    'blue',original,original,'dark','dark','dark',...queued,...reused,
    'green','green',change,change,'red','red',restore,restore,'green','green'],JSON.stringify(frames));
});

for(const webgl of [true,false])
test(`automatic Studio preserves queued camera maps in packaged ${webgl?'WebGL':'WebGPU'} frames`, {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from '${webgl?'three/legacy':'three/webgpu'}';
    export async function draw(basic){
      const renderer=new T.${webgl?'WebGLRenderer':'WebGPURenderer'}({antialias:true});
      ${webgl?'':'await renderer.init();'}
      renderer.setSize(64,64);renderer.toneMappingExposure=1.01;
      const scene=new T.Scene(),camera=new T.PerspectiveCamera(50,1,.1,20);
      camera.position.z=2;
      const other=camera.clone(),pixels=new Uint8Array(16).subarray(4,12);
      const tex=new T.DataTexture(pixels,2,1);
      tex.repeat.x=0;
      const material=basic?new T.MeshBasicMaterial({map:tex}):
        new T.MeshStandardMaterial({color:0,emissive:0xffffff,emissiveMap:tex});
      const mesh=new T.Mesh(new T.PlaneGeometry(6,6),material);scene.add(mesh);
      const pair=()=>{
        tex.needsUpdate=true;
        tex.offset.x=.25;renderer.render(scene,camera);
        pixels.fill(0);
        tex.offset.x=.75;renderer.render(scene,other);
      };
      try{
        pixels.set([255,0,0,255,0,255,0,255]);pair();
        pixels.set([0,0,255,255,255,255,255,255]);
        tex.addUpdateRange(0,4);
        pair();
        pixels.set([255,0,0,255,255,0,255,255]);
        ${webgl?'tex.addUpdateRange(4,4);':''}
        pair();
        ${webgl?'tex.addUpdateRange(4,4);':''}
        tex.offset.x=.25;
        await renderer.waitForGPU();
        const offset=tex.matrix.elements[6];
        renderer.render(scene,camera);await renderer.waitForGPU();
        const slot=basic?'map':'emissiveMap';
        const ctx=new OffscreenCanvas(8,8).getContext('2d');
        const fill=(color,y=0,h=8)=>{ctx.fillStyle=color;ctx.fillRect(0,y,8,h);};
        const render=()=>renderer.render(scene,camera);
        const data=new Uint8Array(16).subarray(2,14);
        data.set([255,0,0,255,0,255,0,255,0,0,255,0]);
        const padded=material[slot]=new T.DataTexture(data,1,2);
        padded.repeat.set(0,0);padded.offset.set(.25,.75);padded.unpackAlignment=8;
        padded.needsUpdate=true;render();
        padded.premultiplyAlpha=true;padded.needsUpdate=true;render();
        data.fill(0);
        const paint=material[slot]=new T.CanvasTexture(ctx.canvas);
        paint.repeat.set(0,0);paint.offset.set(.125,.125);
        paint.magFilter=T.NearestFilter;
        fill('red');fill('lime',4,4);render();
        fill('blue');render();
        paint.flipY=false;paint.needsUpdate=true;render();
        fill('red');fill('lime',4,4);
        const image=ctx.getImageData(0,0,8,8);
        const external=material[slot]=new T.Texture(image);
        external.repeat.set(0,0);external.offset.set(.125,.125);
        external.needsUpdate=true;render();
        image.data.fill(255);render();
        external.needsUpdate=true;render();
        const bitmap=external.image=ctx.canvas.transferToImageBitmap();
        external.needsUpdate=true;render();
        bitmap.close();render();
        await renderer.waitForGPU();
        render();await renderer.waitForGPU();
        const bytes=Uint8Array.of(255,0,0,255,0,255,0,255);
        const current=material[slot]=new T.DataTexture(bytes,2,1);
        current.repeat.x=0;current.offset.x=1.25;current.needsUpdate=true;
        render();await renderer.waitForGPU();
        bytes.fill(255);current.wrapS=T.RepeatWrapping;
        render();await renderer.waitForGPU();
        mesh.material=material.clone();
        render();await renderer.waitForGPU();
        current.offset.x=.25;bytes.set([255,0,0,255]);current.needsUpdate=true;
        const copy=current.clone(),second=mesh.clone();
        second.material=material.clone();second.material[slot]=copy;scene.add(second);
        for(let n=0;n<7;n++){
          mesh.position.x=n%2?10:0;second.position.x=n%2?0:10;
          if(n===3){bytes.set([0,0,255,255]);copy.needsUpdate=true;}
          if(n===6)current.needsUpdate=true;
          render();await renderer.waitForGPU();
        }
        mesh.material=material;
        const loading=material[slot]=new T.Texture();render();
        fill('lime');loading.image=ctx.canvas;loading.needsUpdate=true;render();
        await renderer.waitForGPU();
        const f=renderer.info.f3d;
        return [f.route,f.presentedRenders,tex.version,tex.updateRanges.length,offset,tex.matrix.elements[6]];
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const {frames,presented}=await studioCenterPixels(await openStudioApp(t,a.out),false,true);
  for(const state of presented)assert.deepEqual(state,['general-webgpu',30,3,1,.75,.25]);
  // Each bit is one bright channel. Each GL edit only publishes one pixel.
  const names=['dark','blue','green','cyan','red','magenta','yellow','white'];
  const colors=frames.map(([r,g,b])=>names[(r>160?4:0)+(g>160?2:0)+(b>160?1:0)]);
  // WebGL uses the decoded top row and shared Source storage. WebGPU
  // applies flipY and publishes each clone independently.
  const left=webgl?'blue':'red',bitmap=webgl?'red':'green';
  const expected=['red','green','blue',webgl?'green':'white',left,'magenta',left,
    webgl?'blue':'green',webgl?'dark':'green','green','green','blue','green','green','white',bitmap,bitmap,bitmap,
    'green','green',webgl?'green':'red','red','red','red','blue',webgl?'blue':'red','blue','blue','dark','green'];
  assert.deepEqual(colors,[...expected,...expected],JSON.stringify(frames));
});

for(const webgl of [true,false])
test(`automatic Studio preserves queued cutouts and surface maps in packaged ${webgl?'WebGL':'WebGPU'} frames`, {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from '${webgl?'three/legacy':'three/webgpu'}';
    export async function draw(queued){
      const renderer=new T.${webgl?'WebGLRenderer':'WebGPURenderer'}({antialias:true});
      ${webgl?'':'await renderer.init();'}
      renderer.setSize(64,64);renderer.toneMappingExposure=1.01;
      const scene=new T.Scene(),cam=new T.PerspectiveCamera(45,1,.1,10);cam.position.z=2;
      scene.background=new T.Color(0);
      const mesh=new T.Mesh(new T.PlaneGeometry(5,5)),uv=mesh.geometry.attributes.uv.clone();
      for(let i=0;i<uv.count;i++)uv.setX(i,uv.getX(i)+1);
      mesh.geometry.setAttribute('uv1',uv);
      const light=new T.DirectionalLight(0xffffff,2.5);light.position.set(0,0,3);
      scene.add(mesh,light,light.target);
      const state=[];
      try{
        for(const slot of ['alphaMap','normalMap','metalnessMap','roughnessMap']){
          const pixels=new Uint8Array(8),map=new T.DataTexture(pixels,2,1);
          const m=mesh.material=new T.MeshStandardMaterial({[slot]:map,color:0xcc4821,metalness:slot==='metalnessMap'?1:0});
          if(slot==='alphaMap')m.alphaTest=.5;
          map.repeat.set(.5,.5);map.offset.y=.25;
          const a=slot==='normalMap'?[128,128,255,255]:[255,255,255,255];
          const b=slot==='normalMap'?[255,128,128,255]:[0,0,0,255];
          for(let i=0;i<8;i++){
            if(i%4===0){
              pixels.set(i?b:a);pixels.set(i?a:b,4);
              if(i)map.addUpdateRange(0,4);
              map.needsUpdate=true;
            }
            map.channel=i%2;m.needsUpdate=true;
            map.offset.x=[0,0,.5,-.5][i%4];
            renderer.render(scene,cam);
            if(!queued)await renderer.waitForGPU();
            pixels.fill(0);
          }
          map.dispose();pixels.set(a);pixels.set(a,4);
          renderer.render(scene,cam);await renderer.waitForGPU();
          state.push([map.matrix.elements[6],map.updateRanges.length]);
        }
        return [renderer.info.f3d.route,renderer.info.f3d.presentedRenders,state];
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const {frames,presented}=await studioCenterPixels(await openStudioApp(t,a.out),false,true);
  for(const state of presented)assert.deepEqual(state,['general-webgpu',36,Array(4).fill([-.5,webgl?0:1])]);
  assert.equal(frames.length,72);
  assert.deepEqual(frames.slice(36),frames.slice(0,36));
  for(let i=0;i<36;i+=9){
    const [a,b]=frames.slice(i,i+2);
    assert.notDeepEqual(a,b);
    // WebGL edits only the first texel. WebGPU uploads both. Disposal
    // starts a fresh residency with the same public texture identity.
    assert.deepEqual(frames.slice(i,i+9),[a,b,b,a,b,webgl?b:a,webgl?b:a,b,a]);
  }
  assert.ok(frames[0][0]>120 && frames[1][0]===0);
});

for(const webgl of [true,false])
test(`automatic Studio preserves queued daylight in packaged ${webgl?'WebGL':'WebGPU'} frames`, {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from '${webgl?'three/legacy':'three/webgpu'}';
    export async function draw(queued){
      const renderer=new T.${webgl?'WebGLRenderer':'WebGPURenderer'}({antialias:true});
      ${webgl?'':'await renderer.init();'}
      renderer.setSize(64,64);renderer.toneMappingExposure=1.01;
      const scene=new T.Scene(),camera=new T.PerspectiveCamera(50,1,.1,20);
      camera.position.set(0,1.5,.1);camera.lookAt(0,0,0);
      const floor=new T.Mesh(new T.PlaneGeometry(6,6),new T.MeshStandardMaterial({roughness:1}));
      const wall=new T.Mesh(new T.PlaneGeometry(6,3),new T.MeshStandardMaterial({color:0}));
      floor.rotation.x=-Math.PI/2;wall.position.set(0,1.5,-3);
      scene.add(floor,wall,new T.AmbientLight(0xffffff,.02));
      const src=new Uint16Array(64*32*4);
      const sky=scene.background=new T.DataTexture(src,64,32,T.RGBAFormat,T.HalfFloatType);
      sky.mapping=T.EquirectangularReflectionMapping;
      try{
        for(const [channel,publish] of [[0,true],[1,false],[1,true],[2,true],[0,false],[0,true]]){
          src.fill(0);
          for(let i=0;i<src.length;i+=4){
            src[i+channel]=0x3c00;
            if(${webgl}||channel!==2)src[i+3]=0x3c00;
          }
          if(${!webgl}&&publish){
            if(channel===1)sky.addUpdateRange(0,4);
            else sky.clearUpdateRanges();
            sky.premultiplyAlpha=channel===2;
          }
          if(publish)sky.needsUpdate=true;
          if(!queued&&channel===0&&sky.version===1)await renderer.compileAsync(scene,camera);
          renderer.render(scene,camera);
          if(!queued)await renderer.waitForGPU();
        }
        await renderer.waitForGPU();
        const f=renderer.info.f3d;
        return [f.route,f.presentedRenders,f.visualPreset.surfaceLight.charts,sky.version,scene.background===sky];
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  const {frames,presented}=await studioCenterPixels(await openStudioApp(t,a.out),false,true);
  t.diagnostic(JSON.stringify({frames,presented}));
  for(const state of presented)assert.deepEqual(state,['general-webgpu',6,2,4,true]);
  const expected=[0,0,1,2,2,0];
  assert.equal(frames.length,12);
  for(const [i,pixel] of frames.entries()){
    const c=expected[i%6];
    assert.ok(pixel[c]>Math.max(pixel[(c+1)%3],pixel[(c+2)%3])+40,JSON.stringify(frames));
  }
});

for(const webgl of [true,false])
test(`automatic Studio lights RG and RGB Phong normals alike in packaged ${webgl?'WebGL':'WebGPU'}`, {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a=app(`
    import * as T from '${webgl?'three/legacy':'three/webgpu'}';
    export async function draw(rg) {
      const renderer=new T.${webgl?'WebGLRenderer':'WebGPURenderer'}();
      ${webgl?'':'await renderer.init();'}
      renderer.setSize(64,64);
      const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.1,10);
      camera.position.z=3;
      // 216 encodes the nearest UNORM8 blue for the reconstructed Z.
      const map=new T.DataTexture(rg?Uint8Array.of(179,204):Uint8Array.of(179,204,216,255),
        1,1,rg?T.RGFormat:T.RGBAFormat);
      map.needsUpdate=true;
      const m=new T.MeshPhongMaterial({normalMap:map,specular:0});
      scene.add(new T.Mesh(new T.PlaneGeometry(1.8,1.8),m));
      const green=new T.DirectionalLight(0x00ff00,Math.PI),blue=new T.DirectionalLight(0x0000ff,Math.PI);
      green.position.set(0,1,0);blue.position.set(0,0,1);scene.add(green,blue);
      try{
        for(const y of [-1,1]){
          m.normalScale.set(.5,y);
          renderer.render(scene,camera);
          await renderer.waitForGPU();
        }
        return renderer.info.f3d.presentedRenders;
      }finally{renderer.dispose();}
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.rendererRoute.routed,true,result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const browser=await openStudioApp(t,a.out);
  // Hold world position, exposure and temporal history fixed.
  const {frames,presented}=await studioCenterPixels(browser,true,false);
  assert.deepEqual(presented,[2,2]);
  assert.equal(frames.length,4);
  for(let i=0;i<2;i++){
    const rg=frames[i],rgb=frames[i+2];
    assert.ok(rg[2]>60 && rg.every((c,i)=>Math.abs(c-rgb[i])<=3),JSON.stringify(frames));
  }
  assert.ok(frames[1][1]>frames[0][1]+40,JSON.stringify(frames));
});

test('automatic Studio keeps projected shadow depth and PCSS current across large translations', {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a = app(`
    import * as T from 'three/legacy';
    const renderer = new T.WebGLRenderer(), scene = new T.Scene();
    renderer.setSize(192,144);
    document.body.appendChild(renderer.domElement);
    renderer.toneMappingExposure = 1.1;
    const eye = new T.PerspectiveCamera(45,4/3,.1,30), other = eye.clone();
    // A subdivided box is a prop. Two architectural panels would also
    // accumulate progressive room light between the otherwise equal frames.
    const box = new T.Mesh(new T.BoxGeometry(1,1,1,2),new T.MeshStandardMaterial({color:0x374263}));
    const wall = new T.Mesh(new T.PlaneGeometry(10,8),new T.MeshStandardMaterial());
    const sun = new T.DirectionalLight(0xffffff,2);
    scene.add(box,wall,sun,sun.target,new T.AmbientLight(0xffffff,.2));
    export function draw(x,dx,light,force=false,second=false) {
      const camera=second?other:eye, p=light?x+dx:x;
      wall.position.x=x; box.position.set(light?x:x+dx,0,1.5);
      sun.position.set(p,0,5); sun.target.position.x=p;
      camera.position.set(x+(second?-3:3),1,6); camera.lookAt(x,0,0);
      sun.shadow.needsUpdate=force;
      renderer.render(scene,camera);
      return renderer.waitForGPU?.();
    }
    export {sun,eye,other};
    export const stats=()=>renderer.info.f3d;
  `);
  const result = await buildApplication(a.entry, a.out);
  assert.equal(result.rendererRoute.routed, true, result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline, 'forward-studio');
  const browser = await openStudioApp(t,a.out);
  const shot = await browser.evaluate(`(async()=>{
    const {draw,stats,sun,eye,other}=await import('./main.js');
    const ctx=new OffscreenCanvas(192,144).getContext('2d');
    const create=GPUDevice.prototype.createTexture, submit=GPUQueue.prototype.submit;
    const acquire=GPUCanvasContext.prototype.getCurrentTexture, compute=GPUCommandEncoder.prototype.beginComputePass;
    const errors=[],views=new WeakSet(),render=GPUCommandEncoder.prototype.beginRenderPass;
    let device,map,canvas,depths=0,tiles=0,presented=0,queued;
    const pixels=()=>ctx.getImageData(0,0,192,144).data;
    GPUCanvasContext.prototype.getCurrentTexture=function(){canvas=this.canvas;return acquire.call(this)};
    GPUQueue.prototype.submit=function(commands){
      submit.call(this,commands);
      if(canvas){ctx.drawImage(canvas,0,0);canvas=null;presented++;queued?.push(pixels());}
    };
    GPUDevice.prototype.createTexture=function(d){
      const tex=create.call(this,d);
      if(d.label==='f3d-three-shadow'){
        device=this;map=tex;
        device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
        tex.createView=(...args)=>{const v=GPUTexture.prototype.createView.apply(tex,args);views.add(v);return v;};
      }
      return tex;
    };
    GPUCommandEncoder.prototype.beginRenderPass=function(d){
      if(views.has(d.depthStencilAttachment?.view))depths++;
      return render.call(this,d);
    };
    GPUCommandEncoder.prototype.beginComputePass=function(d){
      if(d?.label==='F3D shadow depth bounds')tiles++;
      return compute.call(this,d);
    };
    await draw(0,0,false);
    if(!map)throw Error('Missing single shadow map '+JSON.stringify(stats().visualPreset));
    // Single-map depth has TEXTURE_BINDING usage only for reads.
    const size=map.width*map.height*4;
    const data=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const read=device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    const code='@group(0) @binding(0) var z:texture_depth_2d; @group(0) @binding(1) var<storage,read_write> a:array<f32>; '+
      '@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) p:vec3u){let n=textureDimensions(z);'+
      'if(all(p.xy<n)){a[p.y*n.x+p.x]=textureLoad(z,vec2i(p.xy),0);}}';
    const pipe=device.createComputePipeline({layout:'auto',compute:{module:device.createShaderModule({code}),entryPoint:'main'}});
    async function frame(...args){
      const before=depths, count=presented, reductions=tiles;
      await draw(...args);
      if(presented!==count+1)throw Error('expected one display per frame');
      const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
      pass.setPipeline(pipe);pass.setBindGroup(0,device.createBindGroup({layout:pipe.getBindGroupLayout(0),
        entries:[{binding:0,resource:map.createView()},{binding:1,resource:{buffer:data}}]}));
      pass.dispatchWorkgroups(Math.ceil(map.width/8),Math.ceil(map.height/8));pass.end();
      enc.copyBufferToBuffer(data,0,read,0,size);device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const z=new Float32Array(read.getMappedRange()).slice();read.unmap();
      return {passes:depths-before,tiles:tiles-reductions,z,rgb:pixels()};
    }
    const diff=(a,b)=>{let n=0;for(let i=0;i<a.length;i++)if(a[i]!==b[i])n++;return n};
    const rows=[],controls=[];
    const crop=(a,b)=>{
      let x0=192,x1=-1,y0=144,y1=-1,max=0;
      for(let i=0;i<a.length;i++)if(a[i]!==b[i]){
        const x=(i>>2)%192,y=Math.floor(i/768);
        x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
        max=Math.max(max,Math.abs(a[i]-b[i]));
      }
      return {rect:[x0,y0,x1,y1],max};
    };
    for(const x of [0,2**24])for(const light of [false,true]){
      const base=await frame(x,0,light,true);
      for(const dx of [.5,-.5,2]){
        const a=await frame(x,dx,light), b=await frame(x,dx,light,true), c=await frame(x,dx,light);
        rows.push({x,dx,light,passes:[a.passes,b.passes,c.passes],tiles:[a.tiles,b.tiles,c.tiles],
          motion:diff(base.z,a.z),image:diff(base.rgb,a.rgb),
          errors:[diff(a.z,b.z),diff(a.z,c.z),diff(a.rgb,b.rgb),diff(a.rgb,c.rgb)]});
      }
      if(light)continue;
      // Same geometry on screen, only the old vs new depth can change
      // the pixels. The second camera must see its own pose in queue order.
      sun.shadow.autoUpdate=false;
      const old=await frame(x,0,false,true), frozen=await frame(x,.5,false);
      sun.shadow.autoUpdate=true;
      const fresh=await frame(x,.5,false), forced=await frame(x,.5,false,true);
      const otherView=await frame(x,-.5,false,true,true);
      queued=[];
      const start=depths;
      await Promise.all([draw(x,.5,false),draw(x,-.5,false,false,true)]);
      const images=queued,passes=depths-start;
      queued=null;
      const matrices=[eye,other,sun.shadow.camera].map(c=>c.matrixWorldInverse.elements.slice());
      const empty=await frame(x,20,true);
      controls.push({x,receiver:crop(frozen.rgb,fresh.rgb),hold:[old.passes,frozen.passes,fresh.passes],
        queue:[passes,images.length],matrices,
        errors:[diff(old.z,frozen.z),diff(fresh.z,forced.z),diff(fresh.rgb,forced.rgb),
          diff(images[0],forced.rgb),diff(images[1],otherView.rgb)],clear:empty.z.every(z=>z===1)});
    }
    data.destroy();read.destroy();
    const {pipeline,shadowFilter,staging,exposureLocked}=stats().visualPreset;
    return {rows,controls,errors,route:stats().route,pipeline,width:map.width,shadowFilter,exposureLocked,staging};
  })()`);
  t.diagnostic(JSON.stringify(shot));
  assert.equal(shot.route,'general-webgpu');
  assert.equal(shot.pipeline,'forward-studio');
  assert.equal(shot.shadowFilter,'pcss');
  assert.equal(shot.staging.shadows.synthesized,true);
  assert.equal(shot.staging.shadows.cascades,1);
  assert.equal(shot.exposureLocked,true);
  assert.equal(shot.width,1024);
  assert.deepEqual(shot.errors,[]);
  assert.equal(shot.rows.length,12);
  for(const row of shot.rows){
    assert.deepEqual(row.passes,[1,1,0]);
    assert.deepEqual(row.tiles,[0,0,1]);
    assert.ok(row.motion>0);
    if(!row.light)assert.ok(row.image>0);
    assert.deepEqual(row.errors,[0,0,0,0]);
  }
  assert.equal(shot.controls.length,2);
  for(const row of shot.controls){
    assert.deepEqual(row.hold,[1,0,1]);
    assert.deepEqual(row.queue,[2,2]);
    assert.ok(row.receiver.max>10);
    assert.equal(row.clear,true);
    assert.deepEqual(row.errors,[0,0,0,0,0]);
  }
  // Pinned WebGL, with no synthetic shadow. Check the public scene really
  // resolves these translations, independently of our depth and output.
  const out=path.join(a.dir,'parity');
  const parity=await buildApplication(a.entry,out,{visualPreset:'parity'});
  assert.equal(parity.rendererRoute,undefined);
  const native=await openStudioApp(t,out);
  const control=await native.evaluate(`(async()=>{
    const {draw,stats}=await import('./main.js');
    const gl=document.querySelector('canvas').getContext('webgl2');
    const read=(x,dx)=>{
      draw(x,dx,false);
      const pixels=new Uint8Array(192*144*4);
      gl.readPixels(0,0,192,144,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
      return pixels;
    };
    const changes=[0,2**24].map(x=>{
      const base=read(x,0);
      return [.5,-.5,2].map(dx=>read(x,dx).some((v,i)=>v!==base[i]));
    });
    return {native:gl instanceof WebGL2RenderingContext && !stats(),changes,error:gl.getError()};
  })()`);
  assert.deepEqual(control,{native:true,changes:[[true,true,true],[true,true,true]],error:0});
});

test('automatic Studio doorway keeps the forward path through moving light and camera changes', {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  const a = app(`
    import * as T from 'three/legacy';
    const renderer=new T.WebGLRenderer({antialias:true});
    renderer.setSize(320,192);document.body.appendChild(renderer.domElement);
    const camera=new T.PerspectiveCamera(58,320/192,.1,40),scene=new T.Scene();
    scene.background=new T.Color(0x9bc7ff);
    const add=(geometry,x,y,z,params={})=>{
      const material=new T.MeshStandardMaterial({color:0x998574,roughness:.8,...params});
      const o=new T.Mesh(geometry,material);
      o.position.set(x,y,z);scene.add(o);return o;
    };
    const plane=(w,h,x,y,z,p)=>add(new T.PlaneGeometry(w,h),x,y,z,p);
    const normalMap=new T.DataTexture(new Uint8Array([75,128,245,255,178,128,245,255,178,138,245,255,75,118,245,255]),2,2);
    normalMap.wrapS=normalMap.wrapT=T.RepeatWrapping;normalMap.repeat.set(10,8);normalMap.needsUpdate=true;
    plane(8,8,0,0,0).rotation.x=-Math.PI/2;
    plane(8,8,0,4,0).rotation.x=Math.PI/2;
    plane(4.5,4,-1.75,2,-4,{normalMap}).rotation.y=.08;
    plane(1,4,3.5,2,-4);
    plane(8,4,-4,2,0).rotation.y=Math.PI/2;
    plane(8,4,4,2,0).rotation.y=-Math.PI/2;
    const framing=add(new T.BoxGeometry(.12,4,.18),.55,2,-3.85,{color:0x462514});
    plane(3.5,4,1.75,2,-5,{color:0xffffff,emissive:0xffecd7,emissiveIntensity:9});
    const panel=plane(1.6,.8,-1.1,3.95,0,{color:0x112233,emissive:0x365fff,emissiveIntensity:2});
    panel.rotation.x=Math.PI/2;
    add(new T.SphereGeometry(.53),-.4,.53,-1.3,{color:0xd4bb93});
    const lamp=new T.SpotLight(0xff5c22,40,12,.44,.18,2);
    lamp.position.set(-1.65,1.8,-1.8);lamp.target.position.set(-1.6,1.5,-4);
    scene.add(lamp,lamp.target);
    function draw(pos=0,exposure=1){
      renderer.toneMappingExposure=exposure;
      camera.position.set(pos*.45,1.55,2.9);camera.lookAt(-1.7+pos*5,1.6,-4);
      renderer.render(scene,camera);
    }
    draw();
    export {draw, lamp, framing};
    export const stats = () => renderer.info.f3d;
    export const ready = () => renderer.waitForGPU?.();
  `);
  const result = await buildApplication(a.entry, a.out);
  assert.equal(result.rendererRoute.routed, true, result.rendererRoute.reason);
  assert.equal(result.visualPreset.pipeline, 'forward-studio');
  const parity = await buildApplication(a.entry, path.join(a.dir,'parity'), {visualPreset:'parity'});
  assert.equal(parity.rendererRoute, undefined);
  assert.equal(parity.visualPreset?.pipeline, undefined);
  const browser = await openStudioApp(t,a.out);
  const shot = await browser.evaluate(`(async () => {
    const {draw, stats, ready, lamp, framing} = await import('./main.js');
    await ready();
    const info = stats();
    const lighting = () => {
      const {samples, budget, beamUpdates} = info.visualPreset.surfaceLight;
      return {samples, budget, beamUpdates};
    };
    const frame = async (x=0, gain=1) => { draw(x, gain); await ready(); };
    for (let i=0; i<96 && lighting().samples<lighting().budget; ++i) await frame();
    const before = info.presentedRenders;
    const start = lighting();
    for (let i=1; i<=60; ++i) { lamp.intensity=40-i/2; await frame(); }
    const ramp = lighting();
    lamp.position.x += 0.6;
    await frame();
    const moved = lighting();
    framing.position.x += 0.12;
    await frame();
    const blocked = lighting();
    const locks = [];
    for (const gain of [1, 1.01]) {
      for (let i=0; i<=48; ++i) await frame(1-Math.abs(i/12-2), gain);
      locks.push(info.visualPreset.exposureLocked);
    }
    await frame(-1);
    locks.push(info.visualPreset.exposureLocked);
    await frame(1.7);
    await frame(1.7);
    const {pipeline, autoExposure, aoMode, renderScale} = info.visualPreset;
    return {pipeline, autoExposure, aoMode, renderScale, route:info.route,
      presented:info.presentedRenders-before, locks, start, ramp, moved, blocked};
  })()`);
  t.diagnostic(JSON.stringify(shot));
  assert.equal(shot.pipeline, 'forward-studio');
  assert.equal(shot.route, 'general-webgpu');
  assert.equal(shot.presented, 60+2+2*49+3);
  assert.equal(shot.renderScale, 1);
  assert.equal(shot.autoExposure, true);
  assert.deepEqual(shot.locks, [false,true,false]);
  assert.equal(shot.aoMode, 'surface-contact');
  assert.ok(shot.start.beamUpdates > 0);
  assert.equal(shot.start.samples, shot.start.budget);
  assert.equal(shot.ramp.samples, shot.start.samples);
  assert.equal(shot.ramp.beamUpdates, shot.start.beamUpdates);
  assert.ok(shot.moved.beamUpdates > shot.ramp.beamUpdates);
  assert.ok(shot.blocked.beamUpdates > shot.moved.beamUpdates);
});

test('automatic lighting admits the pinned Sky with a shared box and rejects raw context consumers', async () => {
  const out = fs.mkdtempSync(path.join(tmpdir(), 'f3d_route_sky_'));
  const city = await buildApplication(path.resolve(upstreamBuild, '../examples/webgl_animation_keyframes.html'), out);
  assert.equal(city.rendererRoute.routed, true);
  assert.equal(city.visualPreset.pipeline, 'forward-studio');
  const a = app(GL_PROGRAM + 'export const context = renderer.getContext();');
  const raw = await buildApplication(a.entry, a.out);
  assert.equal(raw.rendererRoute.routed, false);
  assert.equal(raw.rendererRoute.surfaceEnhancement, undefined);
  assert.ok(!raw.chunks.some(c=>fs.readFileSync(path.join(a.out,c.fileName),'utf8').includes('f3dSurfaceBend')));
});

test('automatic Studio replays partial instance publication from the original buffer', {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  t.diagnostic("F3D_SURFACE_GPU=1 node --test --test-name-pattern='automatic Studio replays partial' tools/ingest/renderer_route_build.test.mjs");
  const a=app(`
    import * as T from 'three/legacy';
    const renderer=new T.WebGLRenderer(),scene=new T.Scene(),eye=new T.PerspectiveCamera(42,4/3,.1,40);
    renderer.setSize(192,144);renderer.toneMappingExposure=1.1;
    eye.position.z=6;
    const boxes=new T.InstancedMesh(new T.BoxGeometry(.2,.2,.2,2,2,2),new T.MeshStandardMaterial(),3072);
    const m=boxes.instanceMatrix,sun=new T.DirectionalLight(0xffffff,2);
    for(let i=0;i<boxes.count;i++){
      const x=[0,9,23].includes(i>>7)?0:8;
      boxes.setMatrixAt(i,new T.Matrix4().makeTranslation(x,i===512?1:i===0?-1:0,1));
    }
    boxes.setColorAt(0,new T.Color(0xff0000));
    sun.position.set(6,0,4);
    scene.add(boxes,sun,sun.target,new T.AmbientLight(0xffffff,.25));
    export async function step(i){
      if(i===1){
        m.array[512*16+12]=0;
        boxes.setColorAt(0,new T.Color(0x00ff00));
        boxes.instanceColor.addUpdateRange(0,3);boxes.instanceColor.needsUpdate=true;
      }
      if(i>=2){m.addUpdateRange((i===2?513:512)*16+12,1);m.needsUpdate=true;}
      renderer.render(scene,eye);await renderer.waitForGPU();
      const {route,visualPreset}=renderer.info.f3d;
      return {route,pipeline:visualPreset.pipeline,cpu:m.array[512*16+12],version:m.version};
    }
  `);
  const result=await buildApplication(a.entry,a.out);
  assert.equal(result.visualPreset.pipeline,'forward-studio');
  const browser=await openStudioApp(t,a.out);
  async function replay(){
    const {step}=await import('./main.js');
    let device,matrix,canvas,frames=0;
    const create=GPUDevice.prototype.createBuffer,acquire=GPUCanvasContext.prototype.getCurrentTexture;
    const submit=GPUQueue.prototype.submit,ctx=new OffscreenCanvas(192,144).getContext('2d');
    GPUDevice.prototype.createBuffer=function(d){
      const b=create.call(this,d);
      if(d.label==='f3d-source-instances' && b.size===3072*64){device=this;matrix=b;}
      return b;
    };
    GPUCanvasContext.prototype.getCurrentTexture=function(){canvas=this.canvas;return acquire.call(this);};
    GPUQueue.prototype.submit=function(commands){
      submit.call(this,commands);
      if(canvas){ctx.drawImage(canvas,0,0);canvas=null;frames++;}
    };
    const rows=[];
    for(let i=0;i<4;i++){
      const observed=await step(i);
      if(!matrix || frames!==i+1)throw Error('Missing resident matrix or presentation at step '+i);
      const read=device.createBuffer({size:4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const enc=device.createCommandEncoder();
      enc.copyBufferToBuffer(matrix,512*64+48,read,0,4);
      submit.call(device.queue,[enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const resident=new Float32Array(read.getMappedRange())[0];
      read.unmap();read.destroy();
      const image=await crypto.subtle.digest('SHA-256',ctx.getImageData(0,0,192,144).data);
      rows.push({...observed,resident,image:new Uint8Array(image).toHex()});
    }
    return rows;
  }
  const rows=await browser.evaluate('('+replay.toString()+')()');
  // Reconstructing from the final CPU array would lose the transient mismatch.
  const first=rows.findIndex(r=>r.cpu!==r.resident);
  t.diagnostic(JSON.stringify({firstCpuDivergence:first,rows}));
  assert.equal(first,1);
  assert.ok(rows.every(r=>r.route==='general-webgpu' && r.pipeline==='forward-studio'));
  assert.deepEqual(rows.map(r=>r.version),[0,0,1,2]);
  assert.deepEqual(rows.map(r=>r.cpu),[8,0,0,0]);
  assert.deepEqual(rows.map(r=>r.resident),[8,8,8,0]);
  assert.notEqual(rows[0].image,rows[1].image,'published RGB');
  assert.equal(rows[1].image,rows[2].image,'unrelated range');
  assert.notEqual(rows[2].image,rows[3].image,'published translation');
});

test('automatic Sky keeps the packaged keyframes ground and horizon continuous in both directions', {
  skip: process.env.F3D_SURFACE_GPU !== '1' && 'set F3D_SURFACE_GPU=1 for Chrome WebGPU',
}, async t => {
  t.diagnostic("F3D_SURFACE_GPU=1 node --test --test-name-pattern='automatic Sky keeps the packaged' tools/ingest/renderer_route_build.test.mjs");
  const out=fs.mkdtempSync(path.join(tmpdir(),'f3d_sunset_'));
  const city=await buildApplication(path.resolve(upstreamBuild,'../examples/webgl_animation_keyframes.html'),out);
  assert.equal(city.visualPreset.pipeline,'forward-studio');
  // Use a document in the original asset directory. Install the clock and
  // presentation observer before loading the unmodified application module.
  const browser=await openStudioApp(t,out,'main.css');
  const sweeps=[
    [.12005,.12003,.12001,.11999,.11997,.11995],
    [.03005,.03003,.03001,.02999,.02997,.02995],
    [.0003,.0002,.0001,0,-.0001,-.0002,-.0003],
  ].flatMap(ys=>[ys,ys.toReversed()]);
  async function replay(entry,sweeps){
    let now=1000,renderer,scene,camera,canvas,frames=0,samples;
    performance.now=()=>now;
    const container=document.createElement('div');container.id='container';document.body.replaceChildren(container);
    const ctx=new OffscreenCanvas(800,450).getContext('2d',{willReadFrequently:true});
    const acquire=GPUCanvasContext.prototype.getCurrentTexture,submit=GPUQueue.prototype.submit;
    GPUCanvasContext.prototype.getCurrentTexture=function(){
      if(this.canvas===renderer?.domElement)canvas=this.canvas;
      return acquire.call(this);
    };
    GPUQueue.prototype.submit=function(commands){
      submit.call(this,commands);
      if(canvas){ctx.drawImage(canvas,0,0);canvas=null;frames++;}
    };
    const create=GPUDevice.prototype.createTexture;
    GPUDevice.prototype.createTexture=function(d){
      const tex=create.call(this,d);
      if(tex.width===800 && tex.height===450 && tex.format.startsWith('depth'))samples=tex.sampleCount;
      return tex;
    };
    window.__THREE_DEVTOOLS__=new EventTarget();
    const loaded=new Promise((resolve,reject)=>{
      window.addEventListener('error',e=>reject(e.error??Error(e.message)));
      window.addEventListener('unhandledrejection',e=>reject(e.reason));
      setTimeout(()=>reject(Error('Littlest Tokyo did not start')),30000);
      window.__THREE_DEVTOOLS__.addEventListener('observe',({detail:r})=>{
        if(!r?.isF3DRenderer)return;
        renderer=r;
        const draw=r.render;
        r.render=function(s,c,...args){scene=s;camera=c;return draw.call(this,s,c,...args);};
        r.setAnimationLoop=step=>{if(step)resolve(step);};
      });
    });
    await import(entry);
    const step=await loaded;
    renderer.setPixelRatio(1);renderer.setSize(800,450);
    step();await renderer.waitForGPU();
    const environment=scene.environment,sky=scene.children.find(o=>o.isSky);
    const pose=()=>{const m=[];scene.traverse(o=>{if(o.isMesh && o!==sky)m.push(...o.matrixWorld.elements);});return m;};
    const first=pose();
    camera.aspect=800/450;camera.updateProjectionMatrix();
    now+=420;step();await renderer.waitForGPU();
    const poseAfter=pose();
    if(!environment || !first.some((v,i)=>v!==poseAfter[i]))throw Error('Missing animated pose');
    const sun=sky.material.uniforms.sunPosition.value,azimuth=Math.atan2(sun.z,sun.x);
    const rows=[];
    for(const ys of sweeps){
      const sweep=[];let previous;
      for(const y of ys){
        const h=Math.sqrt(1-y*y),before=frames;
        sun.set(Math.cos(azimuth)*h,y,Math.sin(azimuth)*h);
        renderer.render(scene,camera);await renderer.waitForGPU();
        const info=renderer.info.f3d;
        if(frames!==before+1 || info.visualPreset.pipeline!=='forward-studio' || info.route!=='general-webgpu' ||
           scene.environment!==environment || samples!==4 || info.visualPreset.studioSweep!==(y>.03))
          throw Error('Unexpected sunset route, fit or attachment at '+y);
        const data=ctx.getImageData(0,0,800,450).data;
        let peak=0,changed=0,alpha=0;
        if(previous)for(let i=0;i<data.length;i+=4){
          const d=Math.max(Math.abs(data[i]-previous[i]),Math.abs(data[i+1]-previous[i+1]),Math.abs(data[i+2]-previous[i+2]));
          peak=Math.max(peak,d);changed+=d>=10;alpha+=previous[i+3]!==data[i+3];
        }
        sweep.push({y,frames,peak,changed,alpha,ground:info.visualPreset.studioSweep});previous=data;
      }
      rows.push(sweep);
    }
    return rows;
  }
  const rows=await browser.evaluate('('+replay.toString()+')("/'+city.entryFiles[0]+'",'+JSON.stringify(sweeps)+')');
  assert.deepEqual(rows.map(s=>s.map(v=>v.y)),sweeps);
  const first=rows[0].findIndex(r=>r.ground!==(r.y>.12));
  t.diagnostic(JSON.stringify({poseMs:420,firstOldCutoffDivergence:first,pair:rows[0].slice(first-1,first+1)}));
  assert.equal(first,3);
  for(const sweep of rows){
    const outer=[...sweep.slice(1,3),...sweep.slice(-2)];
    const middle=sweep.slice(3,-2);
    assert.ok(sweep.every(v=>v.alpha===0),JSON.stringify(sweep));
    for(const key of ['peak','changed']){
      assert.ok(Math.max(...middle.map(v=>v[key]))<=Math.max(...outer.map(v=>v[key])),JSON.stringify(sweep));
    }
  }
});

test('automatic split composer viewports use one renderer frame and keep authored postprocessing', async () => {
  const out = fs.mkdtempSync(path.join(tmpdir(), 'f3d_route_composers_'));
  const result = await buildApplication(path.resolve(upstreamBuild, '../examples/webgl_postprocessing_advanced.html'), out);
  assert.equal(result.rendererRoute.routed, true, result.rendererRoute.reason);
  assert.equal(result.rendererRoute.decisions[0].route, 'general-webgpu');
  assert.equal(result.rendererRoute.visualFallback, 'authored-postprocessing');
  assert.equal(result.rendererRoute.surfaceEnhancement, 'webgpu-materials');
  assert.ok(result.chunks.some(c => /webglComposer:\s*true/.test(fs.readFileSync(path.join(out, c.fileName), 'utf8'))));
});

test('split composer viewports require one synchronous renderer-owned callback', () => {
  const id = 'file:///app.mjs';
  for (const [registration, owned] of [
    ['r.setAnimationLoop(draw)', true],
    ['function animate(){draw()} r.setAnimationLoop(animate)', true],
    ['requestAnimationFrame(draw)', false],
    ['other.setAnimationLoop(draw)', false],
    ['r = other; r.setAnimationLoop(draw)', false],
    ['const retained = draw; r.setAnimationLoop(draw)', false],
    ['function tick(draw){r.setAnimationLoop(draw)} tick(other)', false],
    ['r.setAnimationLoop(draw); addEventListener("resize", draw)', false],
    ['function tick(){draw()} r.setAnimationLoop(tick); draw()', false],
    ['async function tick(){await delay(); draw()} r.setAnimationLoop(tick)', false],
    ['function tick(r){ r.setAnimationLoop(draw) } tick(other)', false],
  ]) {
    const code = `let r = new WebGLRenderer(), a = new EffectComposer(r), b = new EffectComposer(r);
      function draw(){r.setViewport(0,0,8,8);a.render();r.setViewport(8,0,8,8);b.render()}
      ${registration}`;
    const usage = {};
    readsGlContextState({modules:{[id]:{}}}, '/app.mjs', undefined, {read:()=>({code})}, undefined, usage);
    assert.equal(usage.composerLoop === id, owned, registration);
    if (owned) {
      const other = 'file:///other.mjs';
      readsGlContextState({modules:{[other]:{}}}, '/other.mjs', undefined,
        {read:()=>({code:'renderer.setViewport(0,0,8,8)'})}, undefined, usage);
      assert.equal(usage.composerLoop, null, 'a second module can set its own frame boundary');
    }
  }
});

test('automatic material lighting reaches pinned retained builds while explicit parity keeps the original shaders', async () => {
  for (const [name, marker] of [['webgl_morphtargets_face','f3dSurfaceBend'], ['webgpu_postprocessing_lensflare','0.2877934']]) {
    const dir = fs.mkdtempSync(path.join(tmpdir(), 'f3d_route_surface_'));
    const entry = path.resolve(upstreamBuild, '../examples', name+'.html');
    for (const parity of [false,true]) {
      const out = path.join(dir,parity?'parity':'auto');
      const r = await buildApplication(entry, out, parity ? {visualPreset:'parity'} : {});
      if (!parity) {
        assert.equal(r.rendererRoute.routed, false);
        assert.equal(r.rendererRoute.surfaceEnhancement,'retained-materials');
        assert.deepEqual(r.rendererRoute.substitutedModules,[]);
      } else assert.equal(r.rendererRoute, undefined);
      assert.equal(r.chunks.some(c=>fs.readFileSync(path.join(out,c.fileName),'utf8').includes(marker)), !parity);
      if (name.startsWith('webgl_'))
        assert.equal(r.chunks.some(c=>fs.readFileSync(path.join(out,c.fileName),'utf8').includes('StudioBackdrop')), !parity);
      if (!parity && name.startsWith('webgl_')) {
        const source = r.chunks.map(c=>fs.readFileSync(path.join(out,c.fileName),'utf8')).join('\n');
        for (const stage of ['vertexShader', 'fragmentShader'])
          assert.ok(source.includes(`parameters.${stage} === ShaderLib[parameters.shaderID].${stage}`));
      }
      if (name.startsWith('webgpu_')) {
        const source = r.chunks.map(c=>fs.readFileSync(path.join(out,c.fileName),'utf8')).join('\n');
        assert.equal(source.includes('surfaceAnisotropy'), !parity);
        assert.equal(source.includes('f3dSunAir'), !parity);
        assert.equal(source.includes('f3dSpotBeam'), !parity);
        assert.equal(source.includes('f3dPointReturn'), !parity);
        assert.equal(source.includes('f3dPassLight'), !parity);
        if (!parity) {
          assert.match(source, /pass\.renderTarget\.samples <= 1/);
          assert.match(source, /pass\._textureNodes\.output === this/);
          assert.match(source, /surfaceAnisotropy \+ '-' \+ \( texture.isDepthTexture/);
          assert.match(source, /maxAnisotropy = surfaceAnisotropy/);
        }
      }
    }
  }
});

test('automatic retained renderers preserve source pixels for readback and integer targets', async () => {
  for (const [base, body] of [
    [GL_PROGRAM, 'export function read(t,b) { renderer.readRenderTargetPixels(t,0,0,1,1,b); }'],
    [PROGRAM, 'plugin(renderer); export function read(t) { return renderer["readRenderTargetPixels" + "Async"](t,0,0,1,1); }'],
    [GL_PROGRAM, 'plugin(renderer); export const ids = new THREE.WebGLRenderTarget(1,1,{format:THREE.RGBAIntegerFormat});'],
  ]) {
    const a = app(base + body);
    const r = await buildApplication(a.entry, a.out);
    assert.equal(r.rendererRoute.routed, false);
    assert.equal(r.rendererRoute.surfaceEnhancement, undefined, body);
    assert.ok(!r.chunks.some(c => /f3dSurfaceBend|surfaceAnisotropy/.test(fs.readFileSync(path.join(a.out,c.fileName),'utf8'))));
  }
});

test('automatic WebGL startup probes only before a lone, lifecycle-independent module', async () => {
  for (const [suffix, expected] of [
    ['', true],
    ['window.addEventListener("load", () => renderer.render(scene, camera));', false],
  ]) {
    const a = app(GL_PROGRAM + suffix);
    const result = await buildApplication(a.entry, a.out);
    assert.equal(result.rendererRoute.routed, true);
    const chunks = fs.readdirSync(a.out).filter(file => file.endsWith('.js'));
    const probes = chunks.filter(file =>
      fs.readFileSync(path.join(a.out, file), 'utf8').includes('await probeWebGLHost('));
    assert.equal(probes.length, Number(expected));
    assert.ok(!chunks.some(file => file.startsWith('f3d-async-')));
  }
});

test("only an ungraded display blend needs the original composition", () => {
  const id = 'file:///application/main.mjs';
  for (const [options, expected] of [
    ['blending: THREE.MultiplyBlending, toneMapped: false', true],
    ['blending: multiply, "toneMapped": false', true],
    ['blending: THREE.NormalBlending, toneMapped: false', false],
    ['blending: THREE.MultiplyBlending, toneMapped: true', false],
    ['transparent: true, toneMapped: false', false],
  ]) {
    const usage = {};
    const code = `import {MultiplyBlending as multiply} from 'three';
      new THREE.MeshBasicMaterial({${options}})`;
    readsGlContextState({modules:{[id]:{}}}, '/application/main.mjs', undefined, {read:()=>({code})}, undefined, usage);
    assert.equal(Boolean(usage.manualComposition), expected, options);
  }
});

test("automatic lighting preserves manually composed scenes and HUDs on the routed backend", async () => {
  const a = app(GL_PROGRAM + `
    renderer["auto" + "Clear"] = false;
    export function draw(scene, camera, hud, ortho) {
      renderer.clear();
      renderer.render(scene, camera);
      renderer.clearDepth();
      renderer.render(hud, ortho);
    }`);
  const result = await buildApplication(a.entry, a.out);
  assert.equal(result.rendererRoute.routed, true);
  assert.equal(result.rendererRoute.visualFallback, "manual-composition");
  assert.equal(result.rendererRoute.surfaceEnhancement, "webgpu-materials");
  assert.equal(result.visualPreset, undefined);
});

test('Studio preserves the encoded WebGL framebuffer when the application can copy it', async () => {
  const a = app(GL_PROGRAM + "export function copy(texture) { renderer['copyFramebufferToTexture'](texture); }");
  const r = await buildApplication(a.entry, a.out, {routeWebGLRenderer: true, visualPreset: 'studio'});
  assert.equal(r.rendererRoute.routed, true);
  assert.ok(r.chunks.some(chunk => fs.readFileSync(path.join(a.out, chunk.fileName), 'utf8').includes('webglFramebufferCopy: true')));
});

test("H2 routes through the new backend with a relative Three.js package root", async () => {
  const out = fs.mkdtempSync(path.join(tmpdir(), "f3d_route_h2_"));
  const entry = path.resolve(upstreamBuild, "../examples/webgl_marchingcubes.html");
  const packageRootUrl = path.relative(process.cwd(), path.dirname(upstreamBuild));
  const result = await buildApplication(entry, path.join(out, "out"), { routeWebGLRenderer: true, packageRootUrl });
  assert.equal(result.rendererRoute.routed, true);
  assert.equal(result.rendererRoute.decisions[0].route, "general-webgpu");
  assert.deepEqual(result.rendererRoute.substitutedModules, [pathToFileURL(path.join(upstreamBuild, "three.module.js")).href]);
  assert.ok(result.chunks.some(chunk => chunk.fileName.startsWith("f3d-renderer-runtime-")));
});

test('a bundled standard-pass composer retains class identities and target sizing with the new renderer', async () => {
  const addon = name => pathToFileURL(path.resolve(upstreamBuild, '../examples/jsm/postprocessing/', name + '.js')).href;
  const a = app(`import * as THREE from 'three/legacy';
import {EffectComposer} from ${JSON.stringify(addon('EffectComposer'))};
import {MaskPass, ClearMaskPass} from ${JSON.stringify(addon('MaskPass'))};
import {RenderPass} from ${JSON.stringify(addon('RenderPass'))};
const renderer = new THREE.WebGLRenderer();
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera();
const composer = new EffectComposer(renderer);
const mask = new MaskPass(scene, camera), unmask = new ClearMaskPass();
composer.addPass(new RenderPass(scene, camera)); composer.addPass(mask); composer.addPass(unmask);
composer.renderToScreen = false; composer.setSize(32, 24);
export const isF3DRenderer = renderer.isF3DRenderer;
export const sourceClasses = [composer instanceof EffectComposer, mask instanceof MaskPass, unmask instanceof ClearMaskPass];
export const sizes = [composer.readBuffer.width, composer.readBuffer.height, composer.writeBuffer.width, composer.writeBuffer.height];
export const dispose = () => { composer.dispose(); renderer.dispose(); };
`);
  // Legacy passes import UniformsUtils from the same WebGL build as H6.
  fs.writeFileSync(a.entry, fs.readFileSync(a.entry, 'utf8').replace('/three.webgpu.js"', '/three.module.js"'));
  const result = await buildApplication(a.entry, a.out, {routeWebGLRenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  assert.equal(result.rendererRoute.decisions[0].route, 'general-webgpu');
  assert.ok(result.chunks.some(chunk => chunk.modules.some(id => id.endsWith('/three_pass_state.mjs'))),
    'the source-verified stencil helpers are actually included in the emitted bundle');
  const previous = globalThis.document;
  globalThis.document = {createElementNS: () => ({width: 32, height: 24, style: {}})};
  let emitted;
  try {
    emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.equal(emitted.isF3DRenderer, true);
    assert.deepEqual(emitted.sourceClasses, [true, true, true]);
    assert.deepEqual(emitted.sizes, [32, 24, 32, 24]);
  } finally { emitted?.dispose(); globalThis.document = previous; }
});

test('the original H4 application routes with its unchanged FirstPersonControls', async () => {
  const entry = path.resolve(upstreamBuild, '../examples/webgl_shadowmap_performance.html');
  const out = fs.mkdtempSync(path.join(tmpdir(), 'f3d-h4-first-person-'));
  const result = await buildApplication(entry, out, {routeWebGLRenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  assert.deepEqual(result.rendererRoute.decisions.map(value => value.route), ['general-webgpu']);
  const control = pathToFileURL(path.resolve(upstreamBuild, '../examples/jsm/controls/FirstPersonControls.js')).href;
  assert.ok(result.chunks.some(chunk => chunk.modules.includes(control)), 'the actual pinned controls remain in the application');
  assert.ok(result.entryFiles.every(file => fs.existsSync(path.join(out, file))));
});

test("a bundled closed-controls application executes retained camera controls with the new renderer", async () => {
  const controlsUrl = pathToFileURL(path.resolve(upstreamBuild, "../examples/jsm/controls/OrbitControls.js")).href;
  const a = app(`import * as THREE from 'three/webgpu';
import {OrbitControls as Navigation} from ${JSON.stringify(controlsUrl)};
const renderer = new THREE.WebGPURenderer();
const camera = new THREE.PerspectiveCamera(); camera.position.z = 5;
const controls = new Navigation(camera, renderer.domElement);
controls.rotateLeft(.25);
export const isF3DRenderer = renderer.isF3DRenderer;
export const sourceControls = controls instanceof Navigation;
export const sameCamera = controls.object === camera;
export const cameraX = camera.position.x;
export const dispose = () => { controls.dispose(); renderer.dispose(); };
`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  const listeners = new Map();
  const document = {addEventListener() {}, removeEventListener() {}};
  const canvas = {width: 320, height: 160, clientWidth: 320, clientHeight: 160, style: {}, ownerDocument: document,
    getRootNode: () => document,
    addEventListener(name, callback) { listeners.set(name, callback); },
    removeEventListener(name, callback) { if (listeners.get(name) === callback) listeners.delete(name); },
  };
  document.createElementNS = () => canvas;
  const previous = globalThis.document; globalThis.document = document;
  let emitted;
  try {
    emitted = await import(pathToFileURL(path.join(a.out, "main.js")).href);
    assert.equal(emitted.isF3DRenderer, true);
    assert.equal(emitted.sourceControls, true);
    assert.equal(emitted.sameCamera, true);
    assert.ok(Math.abs(emitted.cameraX) > .5, "the actual retained controls changed the source camera");
    assert.ok(listeners.has("pointerdown"));
  } finally {
    emitted?.dispose(); globalThis.document = previous;
  }
  assert.equal(listeners.size, 0, "the retained controls disconnect their native listeners");
});

test("opaque renderer consumers receive the actual retained upstream object", async () => {
  const a = app(`import * as THREE from 'three/webgpu';
const renderer = new THREE.WebGPURenderer();
const alias = renderer;
globalThis.__f3d_consume_renderer(alias);
export const native = renderer instanceof THREE.WebGPURenderer;
`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  assert.equal(result.rendererRoute.routed, false);
  assert.equal(result.rendererRoute.decisions[0].route, "exact-backend");
  assert.ok(result.rendererRoute.decisions[0].reasons.includes("opaque-gl-escape"));
  let received;
  const previousDocument = globalThis.document;
  globalThis.document ??= {createElementNS: () => ({width: 300, height: 150, style: {}})};
  globalThis.__f3d_consume_renderer = value => { received = value; };
  try {
    const emitted = await import(pathToFileURL(path.join(a.out, "main.js")).href);
    assert.equal(emitted.native, true);
    assert.equal(received.isWebGPURenderer, true);
    assert.equal(received.isF3DRenderer, undefined);
    assert.ok(received.backend, "the opaque consumer keeps the actual upstream backend");
  } finally {
    delete globalThis.__f3d_consume_renderer;
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
  }
});

test('an emitted native application preserves the source constructor and synchronous APIs on a WebGL-only host', async () => {
  const a = app(`import * as THREE from 'three/webgpu';
const renderer = new THREE.WebGPURenderer({alpha: false});
renderer.setSize(40, 24);
renderer.setClearColor(0x336699, .5);
export const flags = [renderer.isF3DRenderer === true, renderer.isWebGPURenderer, renderer instanceof THREE.WebGPURenderer];
export const size = renderer.getSize(new THREE.Vector2()).toArray();
export const clearAlpha = renderer.getClearAlpha();
export const clearColor = renderer.getClearColor(new THREE.Color()).getHex();
`);
  const result = await buildApplication(a.entry, a.out, {routeWebGPURenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  delete globalThis.navigator.gpu;
  let acquired = 0;
  const previous = globalThis.document;
  globalThis.document = {createElementNS: () => ({width: 16, height: 16, style: {},
    getContext() { acquired++; assert.fail('Construction must preserve deferred source initialization'); }})};
  try {
    const emitted = await import(pathToFileURL(path.join(a.out, result.entryFiles[0])).href);
    assert.deepEqual(emitted.flags, [false, true, true]);
    assert.deepEqual(emitted.size, [40, 24]);
    assert.equal(emitted.clearAlpha, .5);
    assert.equal(emitted.clearColor, 0x336699);
    assert.equal(acquired, 0);
  } finally { globalThis.document = previous; }
});

test('an emitted WebGL application reaches the unchanged synchronous source context boundary without WebGPU', async t => {
  t.mock.method(console, 'error', () => {});
  const body = `import * as THREE from 'three/legacy';
const renderer = new THREE.WebGLRenderer({antialias: false, alpha: true});
export const isF3DRenderer = renderer.isF3DRenderer;
`;
  const original = app(body), candidate = app(body);
  const source = await buildApplication(original.entry, original.out, {visualPreset: "parity"});
  const result = await buildApplication(candidate.entry, candidate.out, {routeWebGLRenderer: true});
  assert.equal(result.rendererRoute.routed, true);
  delete globalThis.navigator.gpu;
  const calls = [], marker = new Error('actual source WebGL context boundary');
  const previous = globalThis.document;
  globalThis.document = {createElementNS: () => ({width: 16, height: 16, style: {},
    addEventListener(name) { calls.push(['add', name]); },
    removeEventListener(name) { calls.push(['remove', name]); },
    setAttribute(...args) { calls.push(['attribute', ...args]); },
    getContext(...args) { calls.push(['context', ...args]); throw marker; }})};
  try {
    await assert.rejects(import(pathToFileURL(path.join(original.out, source.entryFiles[0])).href), error => error === marker);
    const expected = calls.splice(0);
    await assert.rejects(import(pathToFileURL(path.join(candidate.out, result.entryFiles[0])).href), error => error === marker);
    assert.deepEqual(calls, expected);
    assert.ok(calls.some(call => call[0] === 'context' && call[1] === 'webgl2'));
  } finally { globalThis.document = previous; }
});
