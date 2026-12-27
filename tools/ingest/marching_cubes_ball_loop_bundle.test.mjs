/** The original H2 update loop passes through the production Rollup plugin, with real
 * Three objects and executable Wasm. Texture loaders stop at their resource
 * boundary; this suite checks public numeric state, not rendered pixels. */
import assert from 'node:assert/strict';
import {before, after, test} from 'node:test';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import * as acorn from 'acorn';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {buildApplication} from './build_application.mjs';
import {compileMarchingCubesBallBatch} from './marching_cubes_fields.mjs';
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {OBJExporter} from '../../upstream/three.js/examples/jsm/exporters/OBJExporter.js';

const upstream = fileURLToPath(new URL('../../upstream/three.js/', import.meta.url));
let root, built, actual, expected;

async function applicationSource(diagnostics) {
  const html = await fs.readFile(path.join(upstream, 'examples/webgl_marchingcubes.html'), 'utf8');
  const source = html.match(/<script type="module">([\s\S]*?)<\/script>/)[1];
  const ast = acorn.parse(source, {ecmaVersion: 'latest', sourceType: 'module'});
  const functions = ast.body.filter(node => node.type === 'FunctionDeclaration' &&
    ['generateMaterials', 'createShaderMaterial', 'updateCubes'].includes(node.id.name));
  assert.equal(functions.length, 3);
  return `import * as THREE from 'three';
const Library = THREE;
import {MarchingCubes} from 'three/addons/objects/MarchingCubes.js';
export {edgeTable,triTable} from 'three/addons/objects/MarchingCubes.js';
export {Color, ColorManagement} from 'three';
import {ToonShader1,ToonShader2,ToonShaderHatching,ToonShaderDotted} from 'three/addons/shaders/ToonShader.js';
${diagnostics ? `export {marchingCubesDiagnostics as diagnostics,installRustMarchingCubesField as installRustField} from ${JSON.stringify('\0f3d-marching-cubes-adapter')};` : ''}
// Only asset loading is replaced. The functions below are copied verbatim
// from the pinned application, including all ball formulas and color branches.
const assetLibrary = {
  Color: Library.Color, UniformsUtils: Library.UniformsUtils,
  DirectionalLight: Library.DirectionalLight, AmbientLight: Library.AmbientLight,
  MeshStandardMaterial: Library.MeshStandardMaterial, MeshLambertMaterial: Library.MeshLambertMaterial,
  MeshPhongMaterial: Library.MeshPhongMaterial, ShaderMaterial: Library.ShaderMaterial,
  CubeRefractionMapping: Library.CubeRefractionMapping, RepeatWrapping: Library.RepeatWrapping,
  SRGBColorSpace: Library.SRGBColorSpace,
  CubeTextureLoader: class { load() { return new Library.CubeTexture(); } },
  TextureLoader: class { load() { return new Library.Texture(); } }
};
const light = new THREE.DirectionalLight(0xffffff, 3);
light.position.set(.5, .5, 1);
const ambientLight = new THREE.AmbientLight(0x323232, 3);
let current_material = 'shiny';
function loadMaterials(THREE) {
  ${functions.filter(node => node.id.name !== 'updateCubes').map(node => source.slice(node.start, node.end)).join('\n')}
  return generateMaterials();
}
${functions.filter(node => node.id.name === 'updateCubes').map(node => source.slice(node.start, node.end)).join('\n')}
export function create(resolution = 14) {
  const materials = loadMaterials(assetLibrary);
  const effect = new MarchingCubes(resolution, materials.shiny, true, true, 20000);
  effect.name = 'h2-ball-loop';
  return {effect, materials};
}
export function select(application, name) {
  current_material = name;
  application.effect.material = application.materials[name];
  application.effect.enableUvs = name === 'textured';
  application.effect.enableColors = name === 'colors' || name === 'multiColors';
}
export function update(application, time, count, floor = false, wallx = false, wallz = false) {
  return updateCubes(application.effect, time, count, floor, wallx, wallz);
}
`;
}

async function execute(directory, entry) {
  return import(pathToFileURL(path.join(directory, entry)).href);
}
before(async () => {
  root = await fs.mkdtemp(path.join(os.tmpdir(), 'f3d-ball-loop-build-'));
  for (const [name, specializeNumeric] of [['actual', true], ['expected', false]]) {
    const entry = path.join(root, `${name}.mjs`);
    await fs.writeFile(entry, await applicationSource(specializeNumeric), {flag: 'wx'});
    const plugin = specializeNumeric ? marchingCubesRollupPlugin() : null;
    const bundle = await rollup({input: entry, plugins: [{name: 'pinned-h2-resource-boundary',
      resolveId(id) {
        if (id === 'three') return path.join(upstream, 'build/three.core.js');
        if (id.startsWith('three/addons/')) return path.join(upstream, 'examples/jsm', id.slice('three/addons/'.length));
        return null;
      },
    }, ...(plugin ? [plugin] : [])]});
    const outDir = path.join(root, name);
    let output;
    try { output = await bundle.write({dir: outDir, format: 'es', entryFileNames: 'index.mjs'}); }
    finally { await bundle.close(); }
    const build = {outDir, entryFiles: output.output.filter(file => file.type === 'chunk' && file.isEntry).map(file => file.fileName),
      report: plugin?.api.getReport()};
    await fs.writeFile(path.join(build.outDir, 'package.json'), '{"type":"module"}', {flag: 'wx'});
    if (specializeNumeric) {
      built = build;
      // Execute a moved copy of the whole product output, never a test-only
      // invocation of the recognizer or adapter.
      const relocated = path.join(root, 'relocated');
      await fs.cp(build.outDir, relocated, {recursive: true, errorOnExist: true});
      actual = await execute(relocated, build.entryFiles[0]);
    } else expected = await execute(build.outDir, build.entryFiles[0]);
  }
});
after(async () => { if (root) await fs.rm(root, {recursive: true, force: true}); });

function equal(a, b) {
  assert.equal(a.count, b.count, 'public vertex count');
  assert.deepEqual(a.geometry.drawRange, b.geometry.drawRange);
  for (const key of ['field', 'normal_cache', 'palette', 'positionArray', 'normalArray', 'uvArray', 'colorArray'])
    assert.deepEqual(a[key], b[key], key);
  for (const [name, key] of [['position', 'positionArray'], ['normal', 'normalArray'], ['uv', 'uvArray'], ['color', 'colorArray']]) {
    const attribute = a.geometry.getAttribute(name), reference = b.geometry.getAttribute(name);
    assert.equal(attribute.array, a[key], `${name} keeps the public array identity`);
    assert.equal(attribute.version, reference.version, `${name} upload version`);
  }
}
function pair(resolution = 14) { return [actual, expected].map(module => module.create(resolution)); }
function update(a, b, ...args) {
  assert.equal(actual.update(a, ...args), undefined);
  assert.equal(expected.update(b, ...args), undefined);
  equal(a.effect, b.effect);
}

test('production Rollup builds automatically batch the original loop and relocate executable output', () => {
  const report = built.report;
  assert.equal(report.compiledBallLoops, 1);
  assert.ok(report.modules.some(module => module.compiledBallBatch === true));
  assert.equal(report.accelerationClaim, false);
  const [a, b] = pair();
  update(a, b, .125, 50);
  const diagnostics = actual.diagnostics(a.effect);
  assert.equal(diagnostics.ballLoops.wasmCalls, 1);
  assert.equal(diagnostics.ballLoops.balls, 50);
  assert.equal(diagnostics.ballLoops.fallbackCalls, 0);
  assert.equal(diagnostics.fieldKernels.addBall?.wasmCalls ?? 0, 0,
    'one batch replaces fifty independent field transfers');
  assert.equal(diagnostics.wasmCalls, 1, 'polygonization still publishes synchronously');
  assert.ok(diagnostics.ballLoops.kernel.copiedBytes > 0);
});

test('each pinned stage can run alone without changing the H2 controls, public state or export', async t => {
  const entry=path.join(root,'stages.mjs');
  // A user kernel shares the addon chunk. Retaining source-only fields
  // must not suppress this loop, or lift any of the addon's fallback loops.
  await fs.writeFile(entry,await applicationSource(true)+
    'export function offsetSamples(out,dx){for(let i=0;i<out.length;i++)out[i]+=dx;}\n',{flag:'wx'});
  const exporter=new OBJExporter();
  for(const choice of ['none','polygonize','fields','batch','polygonize,batch','polygonize,fields',
    'fields,batch','polygonize,fields,batch']) {
    const build=await buildApplication(entry,path.join(root,'stage-'+choice),{
      packageRootUrl:pathToFileURL(upstream).href,specializeNumeric:true,marchingCubesKernels:choice,
    });
    const report=build.numericSpecialization.libraryKernels.marchingCubes;
    const unit=build.numericSpecialization.units.find(u=>u.moduleIds.some(id=>id.endsWith('/MarchingCubes.js')));
    assert.ok(unit.candidates.some(c=>c.functionName==='offsetSamples'&&c.route==='guarded-numeric-wasm'),
      JSON.stringify(unit.candidates.map(c=>[c.functionName,c.reason])));
    assert.equal(unit.loopIslands.compiledKernels,0,'retained addon field loops must stay in JS');
    const polygonize=choice.includes('polygonize'),fields=choice.includes('fields'),batch=choice.includes('batch');
    assert.deepEqual(report.requestedStages,choice==='none'?[]:choice.split(','));
    assert.equal(report.compiledPolygonizers,Number(polygonize));
    assert.equal(report.compiledFieldKernels,fields?6:0);
    assert.equal(report.registeredColorModules,Number(fields||batch));
    assert.equal(report.compiledBallLoops,Number(batch));
    const addon=report.modules.find(m=>m.route!=='retained-js');
    assert.equal(!!addon?.wasmBytes,polygonize);
    assert.equal(!!addon?.fieldWasmBytes,fields);
    assert.equal(!!addon?.ballBatchWasmBytes,batch);
    const candidate=await execute(build.outDir,build.entryFiles[0]);
    const a=candidate.create(28),b=expected.create(28);
    for(const [size,count,material,time] of [[28,10,'shiny',.17],[40,16,'multiColors',.625],[23,7,'textured',-.25]]) {
      for(const app of [a,b]) if(app.effect.size!==size) app.effect.init(size);
      candidate.select(a,material);expected.select(b,material);
      candidate.update(a,time,count,true,size===23,false);
      expected.update(b,time,count,true,size===23,false);
      equal(a.effect,b.effect);
      assert.ok(a.effect.count>0);
    }
    const stats=candidate.diagnostics(a.effect);
    assert.equal(stats.wasmCalls,polygonize?3:0);
    assert.equal(stats.ballLoops.wasmCalls,batch?3:0);
    assert.equal(stats.fieldKernels.reset?.inPlaceCalls??0,fields?3:0);
    assert.equal(stats.fieldKernels.addBall?.wasmCalls??0,fields&&!batch?33:0);
    const bytes=s=>s?.kernel?.copiedBytes??0;
    const copied=bytes(stats)+bytes(stats.ballLoops)+Object.values(stats.fieldKernels).reduce((sum,s)=>sum+bytes(s),0);
    assert.equal(copied>0,choice!=='none');
    t.diagnostic(`${choice}: ${copied} bytes copied in three updates`);
    assert.equal(exporter.parse(a.effect),exporter.parse(b.effect));

    // Lose admission after a successful frame. The third public call throws
    // after two mutations. Neither the completed prefix nor the throw may replay.
    const calls=[0,0];
    for(const [i,app] of [a,b].entries()) {
      const add=app.effect.addBall;
      app.effect.addBall=function(...args) {
        if(++calls[i]===3) throw new Error('third ball');
        return add.apply(this,args);
      };
      assert.throws(()=>(i?expected:candidate).update(app,-0,7),/third ball/);
      app.effect.addBall=add;
    }
    assert.deepEqual(calls,[3,3]);
    equal(a.effect,b.effect);
    assert.equal(candidate.diagnostics(a.effect).ballLoops.fallbackCalls,Number(batch));
  }
});

test('all thirteen original H2 material choices retain exact public geometry and one ball transaction', () => {
  const [a, b] = pair(), methods = [a.effect.addBall, a.effect.update];
  const arrays = [a.effect.field, a.effect.palette, a.effect.positionArray, a.effect.normalArray];
  const names = Object.keys(a.materials);
  assert.equal(names.length, 13);
  for (const [index, name] of names.entries()) {
    actual.select(a, name); expected.select(b, name);
    update(a, b, index / 13, [1, 4, 17, 50][index % 4], index % 2 === 0, index % 3 === 0, index % 4 === 0);
    assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls, index + 1, name);
  }
  assert.equal(actual.diagnostics(a.effect).ballLoops.fallbackCalls, 0);
  assert.equal(a.effect.addBall, methods[0]); assert.equal(a.effect.update, methods[1]);
  for (const [index, key] of ['field', 'palette', 'positionArray', 'normalArray'].entries())
    assert.equal(a.effect[key], arrays[index]);
});

test('the original floor and walls share the ball transaction in all eight configurations',()=>{
  const [a,b]=pair(12);
  let total=0;
  for(let mask=0;mask<8;mask++){
    const flags=[1,2,4].map(bit=>Boolean(mask&bit)),active=flags.filter(Boolean).length;
    const before=actual.diagnostics(a.effect).ballLoops.kernel?.copiedBytes??0;
    update(a,b,.375,7,...flags);
    const {ballLoops,fieldKernels}=actual.diagnostics(a.effect);
    total+=active;
    assert.equal(ballLoops.planes,total);
    assert.equal(ballLoops.wasmCalls,mask+1);
    const fullTransfer=2*(a.effect.field.byteLength+a.effect.palette.byteLength)+7*8*8+active*3*8;
    // At least the first and last palette slices are unreachable, even with every wall.
    assert.ok(ballLoops.kernel.copiedBytes-before<=fullTransfer-2*2*a.effect.size2*3*4);
    for(const name of ['addPlaneX','addPlaneY','addPlaneZ'])assert.equal(fieldKernels[name]?.wasmCalls??0,0);
  }
});

test('one localized blob transfers only the occupied z slabs, including offset views with public tails',()=>{
  const [a,b]=pair(40);
  for(const {effect} of [a,b]){
    effect.reset=()=>{};
    for(const name of ['field','palette']){
      const storage=new Float32Array(effect[name].length+19);
      storage.fill(.125);
      effect[name]=new Float32Array(storage.buffer,16,effect[name].length+10);
    }
  }
  const before=actual.diagnostics(a.effect).ballLoops.kernel?.copiedBytes??0;
  update(a,b,0,1);
  const {ballLoops}=actual.diagnostics(a.effect);
  assert.equal(ballLoops.wasmCalls,1);
  // At t=0, the source's single ball has z=.77 and radius=40*sqrt(1.2/12).
  // The pinned integer bounds cover slices 18 through 38 inclusive.
  assert.equal(ballLoops.kernel.copiedBytes-before,21*40*40*(4+12)*2+8*8);
});

test('mutated grid strides and overlapping writable windows preserve source execution',()=>{
  for(const mode of ['stride','overlap']){
    const [a,b]=pair(10);
    for(const {effect} of [a,b]){
      if(mode==='stride')effect.size2+=1;
      else effect.field=new Float32Array(effect.palette.buffer,4,effect.field.length);
    }
    update(a,b,.25,7,true,true,true);
    const stats=actual.diagnostics(a.effect).ballLoops;
    assert.equal(stats.wasmCalls,0,mode);
    assert.equal(stats.fallbackCalls,1,mode);
  }
});

test('an active plane getter observes preceding field writes exactly once, while a disabled getter stays untouched',()=>{
  const [a,b]=pair(10),trace=[[],[]];
  for(const [index,application] of [a,b].entries()){
    const object=application.effect,method=object.addPlaneZ;
    Object.defineProperty(object,'addPlaneZ',{configurable:true,get(){
      trace[index].push(object.field.slice());
      return method;
    }});
  }
  update(a,b,.375,8,true,true,false);
  assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls,1);
  assert.equal(trace[0].length,0);
  update(a,b,.375,8,true,true,true);
  assert.equal(actual.diagnostics(a.effect).ballLoops.fallbackCalls,1);
  assert.equal(trace[0].length,1);assert.deepEqual(trace[0],trace[1]);
});

test('resolution, isolation, color and wall changes remain synchronously visible to exporters', () => {
  const [a, b] = pair(), exporter = new OBJExporter();
  for (const [index, resolution] of [8, 18, 14].entries()) {
    for (const application of [a, b]) {
      application.effect.init(resolution);
      application.effect.isolation = 60 + 15 * index;
      application.effect.position.set(2, -3, 4);
      application.effect.scale.set(3, 2, -1);
    }
    const name = index === 1 ? 'multiColors' : 'textured';
    actual.select(a, name); expected.select(b, name);
    update(a, b, .375 * index, 12 + index, true, index === 1, index === 2);
    a.effect.updateMatrixWorld(true); b.effect.updateMatrixWorld(true);
    assert.equal(exporter.parse(a.effect), exporter.parse(b.effect));
  }
  assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls, 3);
});

test('an observed public addBall override runs once per ball and can return to the batch', () => {
  const [a, b] = pair(8), trace = [[], []], methods = [a.effect.addBall, b.effect.addBall];
  for (const [index, application] of [a, b].entries()) application.effect.addBall = function (...args) {
    trace[index].push(args.slice(0, 5));
    return methods[index].apply(this, args);
  };
  update(a, b, .25, 7, true);
  assert.deepEqual(trace[0], trace[1]); assert.equal(trace[0].length, 7);
  assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls, 0);
  for (const [index, application] of [a, b].entries()) application.effect.addBall = methods[index];
  update(a, b, .5, 7, true);
  assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls, 1);
});

test('Color, color management, Math and field observers keep the original source effect counts', () => {
  for (const mode of ['set', 'setRGB', 'colorSpaceToWorking', 'sin', 'abs', 'field']) {
    const [a, b] = pair(8), counts = [0, 0], restores = [];
    let side = 0;
    const replace = (object, key, index) => {
      const original = Object.getOwnPropertyDescriptor(object, key);
      const replacement = key === 'field'
        ? {get() { counts[index]++; return original.value; }}
        : {value: function (...args) { counts[index ?? side]++; return original.value.apply(this, args); }, writable: true};
      Object.defineProperty(object, key, {configurable: true, enumerable: original.enumerable, ...replacement});
      restores.push(() => Object.defineProperty(object, key, original));
    };
    if (mode === 'sin' || mode === 'abs') replace(Math, mode, null);
    else for (const [index, module] of [actual, expected].entries()) {
      const object = mode === 'field' ? [a, b][index].effect :
        mode === 'colorSpaceToWorking' ? module.ColorManagement : module.Color.prototype;
      replace(object, mode, index);
    }
    try {
      actual.update(a, .25, 5, true); side = 1;
      expected.update(b, .25, 5, true);
    } finally { for (const restore of restores.reverse()) restore(); }
    assert.ok(counts[0] > 0, `${mode} observer actually runs`);
    assert.equal(counts[0], counts[1], `${mode} effects execute exactly as often as the original`);
    equal(a.effect, b.effect);
    assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls, 0, mode);
    assert.equal(actual.diagnostics(a.effect).ballLoops.fallbackCalls, 1, mode);
    update(a, b, .5, 5, true);
    assert.equal(actual.diagnostics(a.effect).ballLoops.wasmCalls, 1, `${mode} can recover`);
  }
});

test('relocated builds preserve the complete original update when WebAssembly is unavailable', async () => {
  const directory = path.join(root, 'no-wasm');
  await fs.cp(built.outDir, directory, {recursive: true, errorOnExist: true});
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'WebAssembly');
  let unavailable, a;
  const b = expected.create(8); expected.select(b, 'multiColors');
  try {
    Object.defineProperty(globalThis, 'WebAssembly', {...descriptor, value: undefined});
    unavailable = await execute(directory, built.entryFiles[0]);
    a = unavailable.create(8); unavailable.select(a, 'multiColors');
    assert.equal(unavailable.update(a, .625, 9, true, false, true), undefined);
  } finally { Object.defineProperty(globalThis, 'WebAssembly', descriptor); }
  expected.update(b, .625, 9, true, false, true); equal(a.effect, b.effect);
  assert.equal(unavailable.diagnostics(a.effect).ballLoops.wasmCalls, 0);
  assert.equal(unavailable.diagnostics(a.effect).ballLoops.fallbackCalls, 1);
});

test('the complete application build wires the ball batch through generic numeric specialization', async () => {
  const entry = path.join(root, 'application.mjs');
  await fs.writeFile(entry, await applicationSource(true), {flag: 'wx'});
  const build = await buildApplication(entry, path.join(root, 'application-output'), {
    // The fixture deliberately exports a compiler-private virtual diagnostic
    // module, which is not an ordinary application import for graph discovery.
    packageRootUrl: pathToFileURL(upstream).href, specializeNumeric: {maxMemoryPages:9,includeLibraryChunks:true},
  });
  const metadata = path.join(build.outDir, 'package.json');
  try { await fs.writeFile(metadata, '{"type":"module"}', {flag: 'wx'}); }
  catch (error) {
    if (error.code !== 'EEXIST') throw error;
    assert.equal(JSON.parse(await fs.readFile(metadata, 'utf8')).type, 'module');
  }
  const relocated = path.join(root, 'application-relocated');
  await fs.cp(build.outDir, relocated, {recursive: true, errorOnExist: true});
  const module = await execute(relocated, build.entryFiles[0]);
  const a = module.create(), b = expected.create();
  module.select(a, 'multiColors'); expected.select(b, 'multiColors');
  module.update(a, .375, 50, true, true, false);
  expected.update(b, .375, 50, true, true, false);
  equal(a.effect, b.effect);
  assert.equal(build.numericSpecialization.libraryKernels.marchingCubes.compiledBallLoops, 1);
  assert.equal(module.diagnostics(a.effect).ballLoops.wasmCalls, 1);
  assert.equal(module.diagnostics(a.effect).ballLoops.balls, 50);
  assert.equal(module.diagnostics(a.effect).ballLoops.fallbackCalls, 0);
  // One 40^3 field plus its RGB palette needs 1,024,000 bytes before records.
  // This source update touches 21 slabs. The batch fits nine 64 KiB pages.
  const local=module.create(40),reference=expected.create(40);
  module.select(local,'shiny');expected.select(reference,'shiny');
  module.update(local,0,1);expected.update(reference,0,1);
  equal(local.effect,reference.effect);
  assert.equal(module.diagnostics(local.effect).ballLoops.wasmCalls,1);
  assert.equal(module.diagnostics(local.effect).ballLoops.fallbackCalls,0);
  assert.equal(module.diagnostics(local.effect).wasmCalls,1,'polygonization also fits the nine-page heap');

  // An application observer prevents batching. Each public method must
  // publish before returning to the observer, even on a constrained heap.
  const observed=[[],[]];
  for(const [i,app] of [local,reference].entries()){
    const original=app.effect.addBall;
    app.effect.addBall=function(...args){
      original.apply(this,args);
      observed[i].push([this.field.slice(),this.palette.slice()]);
    };
  }
  module.select(local,'multiColors');expected.select(reference,'multiColors');
  module.update(local,.25,10,false,false,true);expected.update(reference,.25,10,false,false,true);
  equal(local.effect,reference.effect);
  assert.equal(observed[0].length,10);assert.deepEqual(...observed);
  const observedStats=module.diagnostics(local.effect);
  assert.equal(observedStats.ballLoops.fallbackCalls,1);
  assert.equal(observedStats.fieldKernels.addBall.wasmCalls,10);
  assert.equal(observedStats.fieldKernels.addBall.fallbackCalls,0);
  assert.equal(observedStats.fieldKernels.addPlaneZ.wasmCalls,1);

  // The occupied Z slabs alone require 592512 bytes including ten
  // argument tuples. The first and last partial rows bring this below 9 pages.
  const edge=module.create(34),control=expected.create(34);
  module.select(edge,'multiColors');expected.select(control,'multiColors');
  for(const time of [0,.25,.375,.5]){
    module.update(edge,time,10);expected.update(control,time,10);
    equal(edge.effect,control.effect);
  }
  const bounded=module.diagnostics(edge.effect);
  assert.equal(bounded.ballLoops.wasmCalls,4,bounded.ballLoops.lastFailure);
  assert.equal(bounded.ballLoops.fallbackCalls,0);
  assert.equal(bounded.fieldKernels.addBall?.wasmCalls??0,0);
  assert.ok(bounded.ballLoops.kernel.memoryBytes<=9*65536);
  assert.equal(bounded.wasmCalls,4,bounded.lastFailure);
  assert.equal(bounded.fallbackCalls,0);
  assert.ok(bounded.kernel.memoryBytes<=9*65536);
  // Restoring the wall forces a larger field starting at zero. The wall
  // must follow the ball contributions in every slice.
  module.update(edge,.5,10,false,true);expected.update(control,.5,10,false,true);
  equal(edge.effect,control.effect);
  const fused=module.diagnostics(edge.effect);
  assert.equal(fused.ballLoops.wasmCalls,5,fused.ballLoops.lastFailure);
  assert.equal(fused.ballLoops.fallbackCalls,0);
  assert.equal(fused.ballLoops.planes,1);
  assert.ok(fused.ballLoops.kernel.wasmCalls>bounded.ballLoops.kernel.wasmCalls+1);

  // A getter must observe all ten individual contributions at the original
  // wall boundary, even though unobserved work now fits in slices.
  const traces=[[],[]];
  for(const [i,{effect}] of [edge,control].entries()){
    const method=effect.addPlaneX;
    Object.defineProperty(effect,'addPlaneX',{get(){
      traces[i].push(effect.field.slice());return method;
    }});
  }
  module.update(edge,.5,10,false,true);expected.update(control,.5,10,false,true);
  equal(edge.effect,control.effect);
  assert.equal(traces[0].length,1);assert.deepEqual(...traces);
  const wall=module.diagnostics(edge.effect);
  assert.equal(wall.ballLoops.fallbackCalls,1);
  assert.equal(wall.fieldKernels.addBall.wasmCalls,10);
  assert.equal(wall.fieldKernels.addPlaneX.wasmCalls,1);

  // At 52 cubed even one RGB slice plus the whole wall field exceeds
  // the nine-page heap. Disjoint views of one backing store cannot use
  // private staging. The balls need source execution, the plane still fits.
  const wide=module.create(52),wideControl=expected.create(52);
  module.select(wide,'multiColors');expected.select(wideControl,'multiColors');
  assert.ok(wide.effect.field.byteLength+12*wide.effect.size2>9*65536);
  for(const {effect} of [wide,wideControl]){
    const storage=new ArrayBuffer(effect.field.byteLength+effect.palette.byteLength);
    effect.field=new Float32Array(storage,0,effect.size3);
    effect.palette=new Float32Array(storage,effect.field.byteLength);
  }
  module.update(wide,.5,10,false,true);expected.update(wideControl,.5,10,false,true);
  equal(wide.effect,wideControl.effect);
  const overflow=module.diagnostics(wide.effect);
  assert.equal(overflow.ballLoops.fallbackCalls,1);
  assert.equal(overflow.ballLoops.lastFailure,'KERNEL_MEMORY_LIMIT');
  assert.equal(overflow.fieldKernels.addBall.fallbackCalls,10);
  assert.equal(overflow.fieldKernels.addPlaneX.wasmCalls,1);
  for(const {effect} of [wide,wideControl])effect.palette=effect.palette.slice();
  for(const flags of [[false,true,false],[true,false,false],[false,false,true],[true,true,true]]){
    module.update(wide,.5,10,...flags);expected.update(wideControl,.5,10,...flags);
    equal(wide.effect,wideControl.effect);
  }
  const recovered=module.diagnostics(wide.effect).ballLoops;
  assert.equal(recovered.wasmCalls,4,recovered.lastFailure);
  assert.equal(recovered.fallbackCalls,1);
  assert.equal(recovered.planes,6);
  assert.ok(recovered.kernel.memoryBytes<=9*65536);

  // The emitted positions and normals alone can exhaust the heap even
  // with vertex colors disabled. Exercise all four H2 attribute layouts.
  const large=module.create(41),original=expected.create(41);
  for(const name of ['shiny','textured','multiColors','colors']){
    module.select(large,name);expected.select(original,name);
    module.update(large,.375,10);expected.update(original,.375,10);
    equal(large.effect,original.effect);
  }
  const surface=module.diagnostics(large.effect);
  assert.equal(surface.wasmCalls,4,surface.lastFailure);
  assert.equal(surface.fallbackCalls,0);
  assert.ok(surface.kernel.memoryBytes<=9*65536);
  assert.equal(surface.ballLoops.wasmCalls,4,surface.ballLoops.lastFailure);
  assert.equal(surface.ballLoops.fallbackCalls,0);
  assert.equal(surface.fieldKernels.addBall?.wasmCalls??0,0);
  assert.ok(surface.ballLoops.kernel.memoryBytes<=9*65536);
  // Offset views, nonempty inputs and untouched tails must survive every
  // private band, including when several plane methods consume its result.
  for(const {effect} of [large,original]){
    effect.reset=()=>{};
    for(const name of ['field','palette']){
      const data=new Float32Array(effect[name].length+11);
      data.fill(-.125);
      effect[name]=new Float32Array(data.buffer,16,data.length-4);
    }
  }
  module.update(large,.25,10,true,true,true);expected.update(original,.25,10,true,true,true);
  equal(large.effect,original.effect);
  const combined=module.diagnostics(large.effect).ballLoops;
  assert.equal(combined.wasmCalls,5,combined.lastFailure);
  assert.equal(combined.planes,3);
  assert.ok(combined.kernel.wasmCalls-surface.ballLoops.kernel.wasmCalls<10);

  // The actual H2 capacity and both GUI maxima. This crosses many slice
  // boundaries, including slices touched only by the floor and walls.
  const high=module.create(),highRef=expected.create();
  for(const app of [high,highRef])
    app.effect=new app.effect.constructor(100,app.materials.shiny,true,true,100000);
  module.select(high,'multiColors');expected.select(highRef,'multiColors');
  module.update(high,.5,50,true,true,true);expected.update(highRef,.5,50,true,true,true);
  equal(high.effect,highRef.effect);
  const peak=module.diagnostics(high.effect);
  assert.equal(peak.ballLoops.wasmCalls,1,peak.ballLoops.lastFailure);
  assert.equal(peak.wasmCalls,1,peak.lastFailure);
  assert.ok(peak.ballLoops.kernel.memoryBytes<=9*65536 && peak.kernel.memoryBytes<=9*65536);

  // H2's initial resolution and floor. The dense inputs fit nine pages
  // by themselves, but leave too little space for the emitted vertices.
  const scene=module.create(28),source=expected.create(28);
  module.select(scene,'shiny');expected.select(source,'shiny');
  for(const time of [.5,.75]){
    module.update(scene,time,10,true);expected.update(source,time,10,true);
    equal(scene.effect,source.effect);
    const {field,normal_cache,count}=scene.effect;
    assert.ok(field.byteLength+normal_cache.byteLength<9*65536);
    assert.ok(field.byteLength+normal_cache.byteLength+count*6*4>9*65536);
  }
  const stats=module.diagnostics(scene.effect);
  assert.equal(stats.wasmCalls,2,stats.lastFailure);
  assert.equal(stats.fallbackCalls,0);
  assert.equal(stats.ballLoops.wasmCalls,2);
  assert.ok(stats.kernel.memoryBytes<=9*65536)

  const small=module.create(40),expectedSmall=expected.create(40);
  module.select(small,'shiny');expected.select(expectedSmall,'shiny');
  let entries=0;
  module.installRustField({f3d_marching_cubes_field(){entries++;throw new Error('transport should have been refused');}});
  module.update(small,0,1);expected.update(expectedSmall,0,1);equal(small.effect,expectedSmall.effect);
  assert.equal(entries,0,'owned Rust input and output transport both count against the nine-page budget');
  assert.equal(module.diagnostics(small.effect).ballLoops.rustWasmCalls,0);
  assert.equal(module.diagnostics(small.effect).ballLoops.fallbackCalls,1);;
});


test('shared Rust field dispatch preserves the original H2 controls and synchronous state',async t=>{
  // This fixture exercises the generated binding contract. The opt-in package
  // runs the actual Rust export; the default uses the existing source-derived
  // executable and does not claim Rust or browser rendering evidence.
  let executeField,executeInto,executeCleared,executeUpdate,executeReset,executeStep,executeDirect;
  let directMeshes=false,wrapStep;
  if(process.env.F3D_TEST_RUNTIME_PACKAGE){
    const pkg=path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
    const wasm=await import(pathToFileURL(path.join(pkg,'f3d_runtime.js')));
    await wasm.default({module_or_path:await fs.readFile(path.join(pkg,'f3d_runtime_bg.wasm'))});
    assert.equal(typeof wasm.f3d_marching_cubes_field,'function');
    executeField=wasm.f3d_marching_cubes_field_windows??wasm.f3d_marching_cubes_field;
    executeInto=wasm.f3d_marching_cubes_field_into;
    executeCleared=wasm.f3d_marching_cubes_cleared_field_into;
    executeStep=wasm.f3d_marching_cubes_begin_step;
    executeDirect=wasm.f3d_marching_cubes_begin_step_into;
    directMeshes=typeof wasm.MarchingCubesStep?.prototype.publish_mesh==='function';
    executeUpdate=wasm.f3d_marching_cubes_update;
    executeReset=wasm.f3d_marching_cubes_update_reset;
    assert.equal(typeof executeUpdate,'function');
  }else{
    const source=await fs.readFile(path.join(upstream,'examples/jsm/objects/MarchingCubes.js'),'utf8');
    const runtimes=new Map();
    executeField=(field,palette,size,balls,planes,fieldBase,paletteBase,maxIterations)=>{
      let runtime=runtimes.get(maxIterations);
      if(!runtime){runtime=instantiateNumericKernel(compileMarchingCubesBallBatch(source,{windowed:true,maxIterations}).wasm,
        {resolveMath:()=>Math});runtimes.set(maxIterations,runtime);}
      const f=new Float32Array(field),p=new Float32Array(palette);
      runtime.run(f,p,size,size*size,balls,balls.length/8,planes,fieldBase,paletteBase,0,size);
      const result=new Float32Array(f.length+p.length);result.set(f);result.set(p,f.length);return result;
    };
  }
  let calls=0,mode='normal',last;
  const entry=(...args)=>{
    calls++;last=args;
    let result=args[8] && executeInto?executeInto(...args):executeField(...args);
    if(args[8] && !executeInto){
      const reply=new Float32Array(args[8],0,result.length);
      reply.set(result);result=reply;
    }
    if(args[8])assert.equal(result.buffer,args[8]);
    if(mode==='throw')throw new Error('failed after private field computation');
    if(mode==='short')return result.subarray(1);
    if(mode==='shared')return new Float32Array(new SharedArrayBuffer(result.byteLength));
    return result;
  };
  const [warm,warmReference]=pair(12);
  actual.select(warm,'shiny');expected.select(warmReference,'shiny');
  update(warm,warmReference,.1,5,true);
  assert.equal(actual.installRustField({}),false);
  assert.equal(actual.installRustField({f3d_marching_cubes_field:entry}),true);
  assert.equal(actual.installRustField({f3d_marching_cubes_field:entry}),true);
  assert.throws(()=>actual.installRustField({f3d_marching_cubes_field(){}}),/one application runtime/);
  update(warm,warmReference,.2,7,true,false,true);
  assert.equal(last[7],100000000,'source loop limit crosses the Rust ABI explicitly');
  assert.equal(actual.diagnostics(warm.effect).ballLoops.rustWasmCalls,1,'warm generated dispatch adopts the shared runtime');

  let polygonCalls=0,resetCalls=0,paletteFloats,refuse=false,badMask=false,lastReset;
  const runtime={
    f3d_marching_cubes_field_into:entry,
    f3d_marching_cubes_field_windows:entry,
    f3d_marching_cubes_field(){throw new Error('expected separate window binding');},
    f3d_marching_cubes_update(...args){
      polygonCalls++;paletteFloats=args[2].length;
      if(refuse || !executeUpdate)return new Float32Array(1);
      return executeUpdate(...args);
    }
  };
  if(executeReset)runtime.f3d_marching_cubes_update_reset=(...args)=>{
    resetCalls++;paletteFloats=args[1].length;
    if(refuse)return new Float32Array(1);
    const result=executeReset(...args);
    lastReset={args,result};
    if(badMask){
      result[6]=1;
      result[5+Math.ceil(args[0].length/16)]=65535;
    }
    return result;
  };
  actual.installRustField(runtime);
  await t.test('only private field replies recycle storage across narrower windows and resolution changes',()=>{
    const [a,b]=pair(40);
    update(a,b,0,12,true,true,true);
    const reply=last[8];
    assert.ok(reply instanceof ArrayBuffer);
    assert.notEqual(reply,a.effect.field.buffer);
    assert.notEqual(reply,a.effect.palette.buffer);
    new Float32Array(reply).fill(NaN);
    update(a,b,0,1);
    assert.equal(last[8],reply);
    assert.ok(4*(last[0].length+last[1].length)<reply.byteLength);
    assert.equal(actual.diagnostics(a.effect).ballLoops.rustWasmCalls,2);
    if(executeReset){
      const {args,result}=lastReset;
      assert.equal(args[9],reply,'polygonizer receives completed private field storage');
      const own=executeReset(...args.slice(0,9));
      assert.ok(own.length>0 && own.byteLength<reply.byteLength);
      assert.notEqual(own.buffer,reply);
      assert.deepEqual(result,own,'only the filled mesh prefix is published');
      if(executeReset.length>=10)assert.equal(result.buffer,reply);
      const short=new ArrayBuffer(own.byteLength-4);
      new Uint8Array(short).fill(17);
      const large=executeReset(...args.slice(0,9),short);
      assert.deepEqual(large,own);
      assert.notEqual(large.buffer,short);
      assert.ok(new Uint8Array(short).every(byte=>byte===17));
    }
    const [small,reference]=pair(12);
    update(small,reference,0,5,true);
    assert.notEqual(last[8],reply,'a smaller grid releases the large workspace');
    const first=executeField(...last.slice(0,8)),second=executeField(...last.slice(0,8));
    assert.notEqual(first.buffer,second.buffer,'ordinary binding results stay independently owned');
    assert.deepEqual(first,second);
    if(executeInto){
      const short=new ArrayBuffer(first.byteLength-4);
      new Uint8Array(short).fill(17);
      assert.throws(()=>executeInto(...last.slice(0,8),short),/field reply too small/);
      assert.ok(new Uint8Array(short).every(byte=>byte===17));
    }
  });
  if(executeReset?.length>=10)await t.test('a larger mesh sizes the next private reply without borrowing its storage',()=>{
    const [a,b]=pair(14);
    actual.select(a,'multiColors');expected.select(b,'multiColors');
    update(a,b,.1375,8,true);
    const first=lastReset.result,field=last[8];
    assert.ok(first.byteLength>field.byteLength);
    const snapshot=first.slice();
    update(a,b,.1375,8,true);
    const grown=last[8];
    assert.notEqual(grown,first.buffer);
    assert.equal(grown.byteLength,first.byteLength);
    assert.equal(lastReset.result.buffer,grown);
    update(a,b,.1375,8,true);
    assert.equal(last[8],grown);
    assert.equal(lastReset.result.buffer,grown);
    assert.deepEqual(first,snapshot);
    const [small,reference]=pair(12);
    update(small,reference,0,2);
    assert.ok(last[8].byteLength<=16*12**3);
    assert.notEqual(last[8],grown);
  });
  await t.test('field dispatch includes edits made by a custom reset in both live windows',()=>{
    const [a,b]=pair(40);
    update(a,b,0,1);
    const resetA=a.effect.reset,resetB=b.effect.reset;
    for(const [i,key,value] of [[0,'field',-0],[1,'palette',.25]]){
      const end=last[5+i]+last[i].length-1;
      for(const {effect} of [a,b]){
        const reset=effect.reset;
        effect.reset=function(){reset.call(this);this[key][end]=value;};
      }
      const before=calls;update(a,b,0,1);
      assert.equal(calls,before+1);
      assert.equal(last[i].at(-1),value);
      assert.equal(a.effect[key][end],value);
      a.effect.reset=resetA;b.effect.reset=resetB;
    }
  });
  await t.test('polygonization preserves live caches, material edits and tails across runtime adoption',()=>{
    const a=warm.effect,b=warmReference.effect,before=polygonCalls;
    for(const effect of [a,b]){
      effect.material.flatShading=true;
      effect.enableColors=false;effect.enableUvs=true;
      effect.field[313]=125;
      effect.palette[939]=.75;
      effect.normal_cache.set([.25,-.5,.75],939);
      effect.positionArray[effect.positionArray.length-1]=17;
    }
    a.update();b.update();equal(a,b);
    assert.equal(polygonCalls,before+1);
    assert.equal(paletteFloats,0);
    assert.equal(actual.diagnostics(a).rustWasmCalls,executeUpdate?1:0);
    // Only edge zero is recomputed in this single cell. The edited triangle
    // reads three other edges left by the preceding update, even across init.
    const old=actual.edgeTable[255],row=actual.triTable.slice(4080,4084);
    try{
      for(const module of [actual,expected]){
        module.edgeTable[255]=1;
        module.triTable.set([1,2,3,-1],4080);
      }
      for(const effect of [a,b]){effect.enableColors=true;effect.init(4);effect.field[22]=1;effect.update();}
      equal(a,b);
      assert.equal(a.count,3);
      assert.equal(actual.diagnostics(a).implementationOwner,'source-derived-wasm');
    }finally{
      for(const module of [actual,expected]){
        module.edgeTable[255]=old;module.triTable.set(row,4080);
      }
    }
    refuse=true;
    try {update(warm,warmReference,.3,4,true);} finally {refuse=false;}
    assert.equal(actual.diagnostics(a).implementationOwner,'source-derived-wasm');
  });

  await t.test('reset gradients preserve offset views, untouched bits and later public edits',()=>{
    const [a,b]=pair(17).map(app=>app.effect);
    const center=8*(17*17+17+1),before=resetCalls;
    for(const effect of [a,b]){
      const data=new Float32Array(effect.size3*3+11).fill(-0);
      effect.normal_cache=new Float32Array(data.buffer,12,data.length-6);
      new Uint32Array(data.buffer)[4]=0x7fc01234; // untouched Y payload
      effect.normal_cache.set([-0,30,-40],3*center);
      effect.field[center]=120;
      effect.update();
    }
    const bits=effect=>new Uint32Array(effect.normal_cache.buffer);
    equal(a,b);assert.deepEqual(bits(a),bits(b));
    assert.equal(resetCalls-before,executeReset?1:0);
    if(executeReset)assert.equal(actual.diagnostics(a).rustWasmCalls,1);
    assert.deepEqual([...a.normal_cache.slice(3*center,3*center+3)],[0,0,0]);
    const dense=polygonCalls;
    for(const effect of [a,b]){
      effect.normal_cache[1]=12;
      effect.normal_cache.set([.25,-.5,.75],3*center);
      effect.update();
    }
    equal(a,b);assert.deepEqual(bits(a),bits(b));
    assert.equal(polygonCalls,dense+1);
    if(executeReset){
      badMask=true;
      try{for(const effect of [a,b]){effect.reset();effect.update();}}finally{badMask=false;}
      assert.equal(resetCalls,before+2);
      assert.equal(actual.diagnostics(a).implementationOwner,'source-derived-wasm');
      equal(a,b);assert.deepEqual(bits(a),bits(b));
    }
  });
  await t.test('overflow keeps the full source count, truncated attributes and one publication',()=>{
    const [a,b]=pair(26).map(app=>app.effect);
    for(const effect of [a,b]){
      for(let i=1;i<effect.field.length;i+=2)effect.field[i]=100;
      let calls=0;
      const publish=effect.geometry.setDrawRange;
      effect.geometry.setDrawRange=function(...args){calls++;return publish.apply(this,args);};
      effect.update();
      assert.equal(calls,1);
    }
    equal(a,b);
    assert.equal(a.count,23**3*6);
    assert.ok(a.count>a.positionArray.length/3);
    assert.equal(actual.diagnostics(a).rustWasmCalls,0);
  });

  await t.test('all material selectors, all wall masks and current OBJ export',()=>{
    const [a,b]=pair(12),field=a.effect.field,palette=a.effect.palette;
    const before=resetCalls;
    let expectedCalls=0,expectedPlanes=0;
    for(const material of Object.keys(a.materials)){
      actual.select(a,material);expected.select(b,material);
      update(a,b,.375,50,true,true,true);expectedCalls++;expectedPlanes+=3;
      assert.equal(paletteFloats,a.effect.enableColors?a.effect.palette.length:0);
    }
    for(let mask=0;mask<8;mask++){
      const flags=[1,2,4].map(bit=>Boolean(mask&bit));
      update(a,b,.625,7,...flags);expectedCalls++;expectedPlanes+=flags.filter(Boolean).length;
    }
    const stats=actual.diagnostics(a.effect).ballLoops;
    assert.equal(actual.diagnostics(a.effect).rustWasmCalls,executeUpdate?expectedCalls:0);
    assert.equal(resetCalls-before,executeReset?expectedCalls:0);
    assert.equal(stats.rustWasmCalls,expectedCalls);assert.equal(stats.rustPlanes,expectedPlanes);
    assert.equal(stats.fallbackCalls,0);assert.equal(stats.implementationOwner,'rust-wasm-f3d-scene');
    assert.equal(a.effect.field,field);assert.equal(a.effect.palette,palette);
    assert.equal(new OBJExporter().parse(a.effect),new OBJExporter().parse(b.effect));
  });
  await t.test('windowed transport preserves public offsets, tails and untouched NaN payloads',()=>{
    const [a,b]=pair(40);
    for(const {effect}of[a,b]){
      effect.reset=()=>{};
      for(const name of ['field','palette']){
        const storage=new Float32Array(effect[name].length+19);storage.fill(.125);
        effect[name]=new Float32Array(storage.buffer,16,effect[name].length+10);
        const bits=new Uint32Array(effect[name].buffer,effect[name].byteOffset,effect[name].length);
        bits[(name==='palette'?3:1)*18*40*40]=0x7fc01234;
        bits[bits.length-1]=0x80000000;
      }
    }
    update(a,b,0,1);
    assert.equal(last[5],18*40*40);assert.equal(last[6],3*18*40*40);
    for(const name of ['field','palette'])assert.deepEqual(new Uint32Array(a.effect[name].buffer),new Uint32Array(b.effect[name].buffer));
    assert.equal(actual.diagnostics(a.effect).ballLoops.rustWasmCalls,1);
  });
  await t.test('failed and malformed owned returns publish nothing before complete source replay',()=>{
    for(const failure of ['throw','short','shared']){
      const [a,b]=pair(12);mode=failure;
      try{update(a,b,.25,11,true,true,true);}finally{mode='normal';}
      const stats=actual.diagnostics(a.effect).ballLoops;
      assert.equal(stats.rustWasmCalls,0,failure);assert.equal(stats.fallbackCalls,1,failure);
      update(a,b,.5,11,true);assert.equal(actual.diagnostics(a.effect).ballLoops.rustWasmCalls,1);
    }
  });
  await t.test('overlapping windows and late typed-array hooks refuse before the Rust boundary',()=>{
    const [a,b]=pair(12);
    for(const {effect}of[a,b])effect.field=new Float32Array(effect.palette.buffer,4,effect.field.length);
    let before=calls;update(a,b,.375,7,true,true,true);assert.equal(calls,before);
    for(const [object,key]of [[Float32Array.prototype,'set'],[Float32Array.prototype,'subarray'],[Float32Array,Symbol.species],
      [Object.getPrototypeOf(Float32Array.prototype),'buffer'],[globalThis,'Float32Array'],[WebAssembly.Table.prototype,'get']]){
      const [a,b]=pair(8),original=Object.getOwnPropertyDescriptor(object,key);let hooks=0;
      before=calls;
      try{
        Object.defineProperty(object,key,{configurable:true,get(){hooks++;return original?.value;}});
        actual.update(a,.25,5,true);expected.update(b,.25,5,true);
      }finally{if(original)Object.defineProperty(object,key,original);else delete object[key];}
      assert.equal(calls,before,String(key));assert.equal(hooks,0,String(key));equal(a.effect,b.effect);
    }
  });
  if(executeCleared)await t.test('only positive-zero windows cross as lengths, including after a custom reset',()=>{
    let cleared=0,packet;
    const clear=(...args)=>{
      cleared++;packet=args;
      return executeCleared(...args);
    };
    actual.installRustField({...runtime,f3d_marching_cubes_cleared_field_into:clear});
    assert.throws(()=>actual.installRustField(runtime),/one application runtime/);
    runtime.f3d_marching_cubes_cleared_field_into=clear;
    const [a,b]=pair(17);
    for(const {effect} of [a,b])for(const key of ['field','palette']){
      const storage=new Float32Array(effect[key].length+5).fill(-0);
      effect[key]=storage.subarray(1);
    }
    const before=calls;
    update(a,b,0,1);
    assert.equal(cleared,1);assert.equal(calls,before);
    assert.ok(packet[0]>0 && packet[1]===3*packet[0] && packet[5]>0);
    assert.ok(Number.isInteger(packet[0]) && packet[8] instanceof ArrayBuffer);
    for(const [i,key,word] of [[0,'field',0x80000000],[1,'palette',0x7fc01234],[1,'palette',1]]){
      const end=packet[5+i]+packet[i]-1;
      const resets=[a.effect.reset,b.effect.reset];
      for(const [j,{effect}] of [a,b].entries())effect.reset=function(){
        resets[j].call(this);
        new Uint32Array(this[key].buffer,this[key].byteOffset)[end]=word;
      };
      update(a,b,0,1);
      assert.equal(cleared,1);
      assert.equal(new Uint32Array(a.effect[key].buffer,a.effect[key].byteOffset)[end],word);
      [a.effect.reset,b.effect.reset]=resets;
    }
    assert.equal(calls,before+3);
    update(a,b,.25,11,true,true,true);
    assert.equal(cleared,2);assert.equal(actual.diagnostics(a.effect).ballLoops.fallbackCalls,0);
    const short=new ArrayBuffer(4);new Uint8Array(short).fill(7);
    assert.throws(()=>executeCleared(...packet.slice(0,8),short),/invalid cleared windows/);
    assert.throws(()=>executeCleared(0xffffffff,...packet.slice(1)),/invalid cleared windows/);
    assert.throws(()=>executeCleared(packet[0],packet[1],0,...packet.slice(3)),/invalid field size/);
    assert.ok(new Uint8Array(short).every(byte=>byte===7));
  });
  if(executeStep)await t.test('a single Rust grid can reach only the immediate verified update',()=>{
    const [a,b]=pair(18),initial=resetCalls;
    let begins=0,finishes=0,frees=0,fail,packet;
    runtime.f3d_marching_cubes_begin_step=(...args)=>{
      if(fail==='begin')throw Error('begin');
      const step=executeStep(...args);packet=args;begins++;
      return {
        finish(...inputs){
          finishes++;
          const result=step.finish(...inputs);
          return fail==='short'?result.subarray(1):result;
        },
        free(){frees++;step.free();},
      };
    };
    actual.installRustField(runtime);
    for(const material of ['shiny','textured','multiColors']){
      actual.select(a,material);expected.select(b,material);
      update(a,b,.4,9,true,false,true);
      update(a,b,0,1);
    }
    assert.deepEqual([begins,finishes,frees,resetCalls-initial],[6,6,6,0]);
    assert.equal(actual.diagnostics(a.effect).rustWasmCalls,6);
    assert.equal(actual.diagnostics(a.effect).rustGridReuses,6);
    assert.equal(actual.diagnostics(a.effect).ballLoops.rustFreshResets,6);
    assert.throws(()=>executeStep(...packet.slice(0,8),new ArrayBuffer(0),true),/reply too small/);
    assert.throws(()=>executeStep(...packet.slice(0,5),0xffffffff,...packet.slice(6)),/window/);
    const resets=[a.effect.reset,b.effect.reset];
    for(const key of ['field','palette','normal_cache']){
      for(const [i,{effect}] of [a,b].entries())effect.reset=function(){
        resets[i].call(this);this[key][0]=key==='normal_cache'?23:-0;
      };
      update(a,b,0,1);
      assert.equal(begins,6,key+' edit outside the active windows');
    }
    [a.effect.reset,b.effect.reset]=resets;
    const methods=[a.effect.update,b.effect.update];
    let reads=0;
    for(const [i,{effect}] of [a,b].entries())Object.defineProperty(effect,'update',{
      configurable:true,get(){reads++;this.field[3400]=201;return methods[i];}
    });
    update(a,b,.3,3);
    assert.equal(reads,2);assert.equal(begins,6);
    for(const [i,{effect}] of [a,b].entries())Object.defineProperty(effect,'update',{value:methods[i],writable:true});
    for(fail of ['begin','short',null])update(a,b,.5,8,true);
    assert.deepEqual([begins,finishes,frees],[8,8,8]);
    const error=Error('publication');
    let publications=0;
    for(const [app,api] of [[a,actual],[b,expected]]){
      const geometry=app.effect.geometry,draw=geometry.setDrawRange;
      geometry.setDrawRange=function(){
        publications++;
        assert.equal(frees,9);
        this.setDrawRange=draw;
        app.effect.field[3400]=431;
        app.effect.update();
        throw error;
      };
      assert.throws(()=>api.update(app,.8,4,true),e=>e===error);
    }
    equal(a.effect,b.effect);
    assert.equal(publications,2);
    update(a,b,.4,8,true,true,true);
    assert.deepEqual([begins,finishes,frees],[10,10,10]);
    assert.equal(actual.diagnostics(a.effect).rustGridReuses,9,'a refused mesh never counts');
  });
  if(executeStep)await t.test('self-restoring palette and arithmetic hooks can edit the live grid after reset',()=>{
    const [a,b]=pair(16);
    for(const mode of ['setHex','transfer','isColor','sqrt','count']){
      for(const [api,app] of [[actual,a],[expected,b]]){
        api.select(app,'multiColors');
        const target=mode==='transfer'?api.ColorManagement.spaces.srgb:mode==='isColor'?Number.prototype:
          mode==='sqrt'?Math:api.Color.prototype;
        const original=Object.getOwnPropertyDescriptor(target,mode);
        const restore=()=>original?Object.defineProperty(target,mode,original):Reflect.deleteProperty(target,mode);
        let observed=0;
        const edit=()=>{
          observed++;restore();
          assert.equal(app.effect.field[0],0,'reset precedes the first observation');
          app.effect.field[0]=37;app.effect.palette[2]=-0;app.effect.normal_cache[0]=29;
        };
        const count=mode==='count'?{valueOf(){if(!observed)edit();return 3;}}:3;
        if(mode!=='count')Object.defineProperty(target,mode,{configurable:true,get(){edit();return original?.value;}});
        try{api.update(app,.25,count);}finally{if(mode!=='count')restore();}
        assert.equal(observed,1,mode);
      }
      equal(a.effect,b.effect);
      assert.equal(actual.diagnostics(a.effect).rustGridReuses,0,mode);
    }
    update(a,b,.25,3);
    assert.equal(actual.diagnostics(a.effect).ballLoops.rustFreshResets,1,'the next clean call recovers');
  });
  if(executeDirect)await t.test('direct Rust publication restores both cleared windows before a source retry',()=>{
    const [a,b]=pair(18);
    for(const {effect} of [a,b])for(const key of ['field','palette']){
      const buffer=new Float32Array(effect[key].length+9).fill(-17);
      effect[key]=buffer.subarray(3,buffer.length-3);
    }
    let fail,packet,storage,mesh,calls=0;
    const before=[];
    const direct=(...args)=>{
      packet=args;calls++;
      before.push([args[0][0],args[1][0]]);
      if(fail==='field'){args[0].fill(31);throw Error('interrupted');}
      const step=executeDirect(...args);
      if(fail==='both'){step.free();return null;}
      if(wrapStep)return wrapStep(step);
      return {
        finish(...args){storage=args[5];mesh=step.finish(...args);return mesh;},
        free(){step.free();},
      };
    };
    actual.installRustField({...runtime,f3d_marching_cubes_begin_step_into:direct});
    assert.throws(()=>actual.installRustField(runtime),/one application runtime/);
    for(const material of ['shiny','multiColors']){
      actual.select(a,material);expected.select(b,material);
      for(fail of [null,'field','both',null]){
        update(a,b,.23,9,true,false,true);
        for(const [i,key] of ['field','palette'].entries()){
          assert.notEqual(packet[i],a.effect[key]);
          assert.equal(packet[i].buffer,a.effect[key].buffer);
          assert.equal(packet[i].byteOffset,12+4*packet[5+i]);
          assert.deepEqual(new Uint32Array(a.effect[key].buffer),new Uint32Array(b.effect[key].buffer));
        }
      }
    }
    const stats=actual.diagnostics(a.effect);
    assert.deepEqual([calls,stats.rustGridReuses,stats.ballLoops.fallbackCalls],[8,4,4]);
    assert.deepEqual(before[0],[-17,-17],'the two output windows need no preliminary zero stores');
    assert.equal(stats.ballLoops.fusedResetBytes,4*(packet[0].byteLength+packet[1].byteLength),
      'only the four completed steps can replace the original clears');
    assert.equal(stats.ballLoops.rustDirectPublications,4);
    assert.equal(stats.ballLoops.rustFreshResets,4);
    const untouched=packet[0].slice();
    assert.throws(()=>executeDirect(packet[0],packet[0],...packet.slice(2)),/overlapping/);
    assert.throws(()=>executeDirect(...packet.slice(0,6),0xffffffff,...packet.slice(7)),/window/);
    assert.deepEqual(packet[0],untouched,'invalid palette bounds must precede any field store');
    for(const {effect} of [a,b]){
      const reset=effect.reset;
      effect.reset=function(){reset.call(this);this.field[0]=-0;};
    }
    update(a,b,.23,9,true,false,true);
    assert.equal(calls,8,'even negative zero requires the ordinary input path');
    assert.equal(actual.diagnostics(a.effect).ballLoops.rustFreshResets,4);
    const [guarded,oracle]=pair(12);
    for(const {effect} of [guarded,oracle]){
      const original=effect.addBall;
      effect.addBall=function(...args){
        assert.equal(this.field[0],0);
        assert.equal(this.palette[0],0);
        this.addBall=original;
        return original.apply(this,args);
      };
    }
    for(const count of [2,0,1]){
      for(const {effect} of [guarded,oracle]){
        effect.field.fill(-7);effect.palette.fill(-3);effect.normal_cache.fill(-19);
      }
      update(guarded,oracle,.1,count);
    }
    assert.equal(actual.diagnostics(guarded.effect).ballLoops.rustDirectPublications,1);
    const [large,ref]=pair(80);
    actual.select(large,'shiny');expected.select(ref,'shiny');
    update(large,ref,0,1);
    assert.equal(mesh.buffer,storage);
    assert.equal(storage.byteLength,4*(108+6+80**3/16+12*80**2*18),'mask, edges, positions and normals');
    const [dense,reference]=pair(18);
    actual.select(dense,'multiColors');expected.select(reference,'multiColors');
    update(dense,reference,2.226,50,true,true,true);
    const first=mesh,saved=first.slice();
    assert.ok(first.byteLength>storage.byteLength,'extra vertex colors can exceed the base reservation');
    update(dense,reference,2.226,50,true,true,true);
    assert.equal(storage.byteLength,first.byteLength);
    assert.equal(mesh.buffer,storage);
    assert.notEqual(first.buffer,storage);
    assert.deepEqual(first,saved);
  });
  if(directMeshes)await t.test('direct mesh checks every output before any stream is committed',()=>{
    const [a,b]=pair(17);
    const keys=['positionArray','normalArray','uvArray','colorArray'];
    for(const {effect} of [a,b])for(const [i,key] of keys.entries()){
      const buf=new Float32Array(effect[key].length+9).fill(-13);
      effect[key]=effect.geometry.attributes[['position','normal','uv','color'][i]].array=buf.subarray(3,buf.length-6);
    }
    let fail,header,prepared=0,attempts=0,commits=0,releases=0;
    wrapStep=step=>({
      finish(){throw Error('unexpected full reply');},
      prepare_mesh(...args){
        prepared++;
        header=step.prepare_mesh(...args);
        if(fail==='short')return header.subarray(1);
        if(fail==='count')header[0]+=3;
        if(fail==='capacity')header[0]=3*args[4]+3;
        if(fail==='mask')header[header.length-109]=65535;
        if(fail==='endpoint')header[header.length-36]=-5;
        return header;
      },
      publish_mesh(...views){
        attempts++;
        const saved=views.map(v=>v.slice());
        for(let i=0;i<views.length;i++)if(views[i].length){
          assert.notEqual(views[i],a.effect[keys[i]]);
          assert.equal(views[i].buffer,a.effect[keys[i]].buffer);
          assert.equal(views[i].byteOffset,12);
        }
        const outputs=views.slice();
        if(fail==='alias')outputs[1]=views[0];
        if(fail==='last')outputs[3]=views[3].subarray(1);
        if(fail==='detached'){
          outputs[3]=views[3].slice();
          structuredClone(outputs[3].buffer,{transfer:[outputs[3].buffer]});
        }
        const ok=step.publish_mesh(...outputs);
        assert.equal(step.publish_mesh(...views),false,'a refused or accepted result is consumed');
        if(!ok)assert.deepEqual(views,saved,'all public streams are still pristine');
        else commits++;
        return ok;
      },
      free(){step.free();releases++;},
    });
    for(const material of ['shiny','textured','colors','multiColors']){
      actual.select(a,material);expected.select(b,material);
      update(a,b,.6,6,true,true);
      assert.equal(header.buffer.byteLength,4*(6+Math.ceil(17**3/16)+108));
      assert.equal(header[0],a.effect.count);
    }
    for(fail of ['short','capacity','mask','count','alias','last','detached','endpoint',null]){
      if(fail==='endpoint'){actual.select(a,'shiny');expected.select(b,'shiny');}
      update(a,b,.02*prepared,7,true,false,true);
    }
    assert.deepEqual([prepared,attempts,commits,releases],[13,9,5,13]);
    assert.equal(actual.diagnostics(a.effect).rustDirectMeshes,5);
    for(const key of keys)assert.deepEqual(new Float32Array(a.effect[key].buffer),new Float32Array(b.effect[key].buffer));
    for(const [app,api] of [[a,actual],[b,expected]]){
      const geometry=app.effect.geometry,original=geometry.setDrawRange;
      geometry.setDrawRange=function(){
        assert.equal(releases,14);
        this.setDrawRange=original;
        app.effect.field[92]=119;
        app.effect.update();
      };
      api.update(app,.33,8,true);
    }
    equal(a.effect,b.effect);
    assert.equal(actual.diagnostics(a.effect).rustDirectMeshes,6,'the nested update reads the public grid');
  });
});
