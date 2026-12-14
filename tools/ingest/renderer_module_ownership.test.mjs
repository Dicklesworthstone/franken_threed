/** Actual ESM linking must preserve renderer ownership across module boundaries. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import test from 'node:test';
import {parse} from 'acorn';
import {analyzeModuleAst} from './ast_analyzer.mjs';
import {closeRendererModuleOwnership} from './renderer_module_ownership.mjs';
import {verifiedRendererConsumerContracts} from './renderer_consumer_contracts.mjs';
import {evaluateGraphRoutes, extractGraphRoutingFacts} from './route_bridge.mjs';
import {decideRendererRoute} from '../compat/route_decider.mjs';

const upstream = new URL('../../upstream/three.js/', import.meta.url);
const webgpu = new URL('build/three.webgpu.js', upstream).href;
const tsl = new URL('build/three.tsl.js', upstream).href;
const addon = name => new URL(`examples/jsm/controls/${name}.js`, upstream).href;
const inspector = new URL('examples/jsm/inspector/RendererInspector.js', upstream).href;
const appRoot = new URL('file:///f3d-module-ownership/');
const entry = new URL('entry.mjs', appRoot).href;
const hash = code => 'sha256:' + createHash('sha256').update(code).digest('hex');
const resolve = (specifier, id) => specifier === 'three/webgpu' || specifier === 'three'
  ? webgpu : specifier === 'three/tsl' ? tsl : new URL(specifier, id).href;
const environment = {generalWebGPUAvailable: true, generalWebGLAvailable: true,
  hostCapabilities: {hasWebGPU: true, hasWebGL: true}};

// Hash the real pinned bytes and collect their actual static dependency edges.
// Library internals stay external to the ownership proof and need no analysis.
const pinned = new Map();
function loadPinned(id) {
  if (pinned.has(id)) return;
  const code = fs.readFileSync(new URL(id), 'utf8');
  const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
  const requests = ast.body.filter(node => node.source).map(node => ({
    specifier: node.source.value, resolved_id: resolve(node.source.value, id),
    module_type: 'javascript',
  }));
  pinned.set(id, {id, content_hash: hash(code), static_imports: requests, static_exports: [], dynamic_imports: []});
  for (const request of requests) loadPinned(request.resolved_id);
}
loadPinned(webgpu);
loadPinned(tsl);

function fixture(sources, options = {}) {
  const modules = new Map(structuredClone([...pinned]));
  const sourceInputs = new Map();
  for (const [filename, code] of Object.entries(sources)) {
    const id = new URL(filename, appRoot).href;
    const analysis = analyzeModuleAst(code, id);
    const requests = [...analysis.staticImports,
      ...analysis.staticExports.filter(value => value.specifier).map(value => ({specifier: value.specifier}))]
      .map(request => ({...request, resolved_id: resolve(request.specifier, id), module_type: 'javascript'}));
    const node = {id, module_type: 'javascript', content_hash: hash(code),
      static_imports: requests, static_exports: analysis.staticExports, dynamic_imports: analysis.dynamicImports,
      renderer_construction_sites: analysis.renderer_construction_sites,
      routing_facts: analysis.routing_facts, routingFacts: analysis.routing_facts};
    modules.set(id, node);
    sourceInputs.set(id, {code, sourceUrl: id, offsets: {}});
  }
  const roots = [entry];
  const configuration = {packageRootUrl: upstream.href, ...options};
  const graph = () => ({modules: Object.fromEntries(modules), root_entries: roots,
    package_root_url: upstream.href, external_modules: configuration.externalModules ?? []});
  return {modules, sourceInputs, roots, configuration, graph,
    close: () => closeRendererModuleOwnership(modules, sourceInputs, roots, configuration)};
}

const create = `import {WebGPURenderer} from 'three/webgpu';
  export function create() { return new WebGPURenderer({antialias: true}); }`;
const consume = `export function draw(renderer, scene, camera) {
  renderer.setSize(200, 100); renderer.render(scene, camera);
}`;

async function closes(sources) {
  const f = fixture(sources);
  const original = extractGraphRoutingFacts(f.graph());
  assert.ok(original.escapes.length, 'the fixture must exercise an original module ownership boundary');
  const sites = structuredClone(original.constructionSites);
  const inputs = structuredClone([...f.sourceInputs]);
  assert.equal(await f.close(), true, JSON.stringify(original.escapes));
  assert.deepEqual(extractGraphRoutingFacts(f.graph()).constructionSites.map(site => ({...site, analysis: null})),
    sites.map(site => ({...site, analysis: null})), 'emission keeps every original construction location and option');
  assert.deepEqual([...f.sourceInputs], inputs, 'the analysis copy never rewrites application input');
  assert.deepEqual(extractGraphRoutingFacts(f.graph()).escapes, []);
  const routes = evaluateGraphRoutes(f.graph(), decideRendererRoute, environment);
  assert.ok(routes.length > 0);
  assert.ok(routes.every(value => value.decision.route === 'general-webgpu'));
  return f;
}

async function remainsExact(sources, mutate = null) {
  const f = fixture(sources);
  mutate?.(f);
  const facts = [...f.modules.values()].map(mod => mod.routing_facts);
  const before = structuredClone(facts);
  assert.equal(await f.close(), false, JSON.stringify(sources));
  assert.deepEqual([...f.modules.values()].map(mod => mod.routing_facts), before,
    'a refused proof preserves original diagnostics');
  assert.ok(facts.every((value, index) => value === [...f.modules.values()][index].routing_facts),
    'a refused proof does not replace original facts');
  const routes = evaluateGraphRoutes(f.graph(), decideRendererRoute, environment);
  assert.ok(routes.length > 0);
  assert.ok(routes.every(value => value.decision.route === 'exact-backend'));
}

function consumerCase(body, extra = '') {
  return {'entry.mjs': `import {WebGPURenderer} from 'three/webgpu'; import {draw} from './draw.mjs';
    const renderer = new WebGPURenderer(); draw(renderer, scene, camera); ${extra}`,
  'draw.mjs': `export function draw(r, scene, camera) { ${body} }`};
}

test('imported factories and consumers retain one owned renderer and original source sites', async () => {
  await closes({'entry.mjs': `import {create} from './create.mjs'; import {draw} from './draw.mjs';
    const renderer = create(); draw(renderer, scene, camera);`, 'create.mjs': create, 'draw.mjs': consume});
});

test('native renderer state methods close across imported helpers without admitting GL state', async () => {
  const sources = consumerCase('r.resetState(); const type=r.getColorBufferType(); r.render(scene,camera);');
  await closes(sources);
  // WebGL.resetState() requires the actual GL renderer, including through the
  // same local helper and the same statically named call.
  await remainsExact({...sources, 'entry.mjs': sources['entry.mjs'].replaceAll('WebGPURenderer', 'WebGLRenderer')});
  await remainsExact({...sources, 'entry.mjs': sources['entry.mjs'].replace('const renderer = new WebGPURenderer();',
    'const renderer = chooseNative ? new WebGPURenderer() : new WebGLRenderer();')
    .replace('{WebGPURenderer}', '{WebGPURenderer,WebGLRenderer}')});
  for (const name of ['resetState', 'getColorBufferType']) {
    await remainsExact(consumerCase(`r.${name}=plugin; r.${name}();`));
    await remainsExact(consumerCase(`plugin(r); r.${name}();`));
  }
  await remainsExact(consumerCase('r[operation]();'));
});

test('imported setup helpers close immutable renderer factory callbacks without rewriting source', async () => {
  const sources = {
    'entry.mjs': `import {create} from './create.mjs'; import {setup} from './setup.mjs';
      const canvas=document.createElement('canvas'); const renderer=setup(create,canvas); renderer.render(scene,camera);`,
    'create.mjs': `import {WebGPURenderer} from 'three/webgpu';
      export function create(canvas){return new WebGPURenderer({canvas});}`,
    'setup.mjs': `export function setup(make,canvas){function invoke(canvas){return make(canvas);}return invoke(canvas);}`,
  };
  await closes(sources);
  for (const extra of ['export {setup};', 'export {create};', 'setup(plugin,canvas);', 'plugin(canvas);'])
    await remainsExact({...sources, 'entry.mjs': sources['entry.mjs'] + extra});
  await remainsExact({...sources, 'setup.mjs': `export function setup(make,canvas){plugin(make);return make(canvas);}`});
});

test('aliases, static namespace selection, default exports and reexport chains stay closed', async () => {
  for (const [main, barrel, factory] of [
    [`import {make as construct} from './barrel.mjs'; const renderer=construct(); renderer.render(scene,camera);`,
      `export {create as make} from './create.mjs';`, create],
    [`import * as helpers from './barrel.mjs'; const renderer=helpers.create(); renderer.render(scene,camera);`,
      `export * from './create.mjs';`, create],
    [`import construct from './barrel.mjs'; const renderer=construct(); renderer.render(scene,camera);`,
      `export {default} from './create.mjs';`, create.replace('export function create', 'export default function create')],
  ]) await closes({'entry.mjs': main, 'barrel.mjs': barrel, 'create.mjs': factory});
});

test('local nested helpers, immutable aliases and callbacks keep their source resource ownership', async () => {
  await closes(consumerCase(`function resize(owner) { owner.setSize(200,100); }
    const local=r; resize(local); window.addEventListener('resize', () => resize(local));
    r.render(scene,camera);`));
  await closes({'entry.mjs': `import {identity} from './identity.mjs'; import {WebGPURenderer} from 'three/webgpu';
    const renderer=identity(new WebGPURenderer()); renderer.render(scene,camera);`,
  'identity.mjs': `export const identity = r => r;`});
  const shared = consumerCase('r.render(scene,camera);');
  shared['draw.mjs'] += '\nglobalThis.draw=draw;';
  await closes(shared); // Publishing an unbound consumer does not publish its caller's renderer.
});

test('the proof never evaluates application statements', async () => {
  const marker = '__f3dOwnershipProofExecuted';
  assert.equal(Object.hasOwn(globalThis, marker), false);
  await closes(consumerCase(`r.render(scene,camera);`, `globalThis.${marker}=true;`));
  assert.equal(Object.hasOwn(globalThis, marker), false);
});

test('mixed factories preserve each original explicit source backend decision', async () => {
  const f = fixture({'entry.mjs': `import {createNative, createExact} from './create.mjs';
    const native=createNative(), exact=createExact(); native.render(scene,camera); exact.render(scene,camera);`,
  'create.mjs': `import {WebGPURenderer} from 'three/webgpu';
    export function createNative(){return new WebGPURenderer();}
    export function createExact(){return new WebGPURenderer({forceWebGL:true});}`});
  const before = structuredClone(f.modules.get(new URL('create.mjs', appRoot).href).renderer_construction_sites);
  assert.equal(await f.close(), true);
  assert.deepEqual(f.modules.get(new URL('create.mjs', appRoot).href).renderer_construction_sites, before);
  assert.deepEqual(evaluateGraphRoutes(f.graph(), decideRendererRoute, environment).map(value => value.decision.route),
    ['general-webgpu', 'exact-backend']);
});

test('root exports and opaque consumers of a factory result preserve exact ownership', async () => {
  for (const main of [
    `import {create} from './create.mjs'; export {create}; const renderer=create(); renderer.render(scene,camera);`,
    `export {create} from './create.mjs';`,
    `import {create} from './create.mjs'; export const renderer=create();`,
    `import {create} from './create.mjs'; plugin(create());`,
    `import {create} from './create.mjs'; const renderer=create(); globalThis.renderer=renderer;`,
    `import {create} from './create.mjs'; const renderer=create(); plugin(renderer.domElement);`,
    `import * as factory from './create.mjs'; plugin(factory);`,
  ]) await remainsExact({'entry.mjs': main, 'create.mjs': create});
});

test('live binding reassignment and indirect function use cannot inherit a helper proof', async () => {
  for (const replacement of [
    'draw = plugin;',
    'function replace() { draw = plugin; } replace();',
    'export function replace() { draw = plugin; }',
  ]) {
    const source = consumerCase('r.render(scene,camera);');
    source['draw.mjs'] += '\n' + replacement;
    await remainsExact(source);
  }
  const source = consumerCase('r.render(scene,camera);');
  source['entry.mjs'] = source['entry.mjs'].replace('draw(renderer, scene, camera)', 'draw.call(null, renderer, scene, camera)');
  await remainsExact(source);
});

test('native state, reflected aliases and callback canvas exposure remain exact after linking', async () => {
  for (const body of [
    'plugin(r);', 'const alias=r; plugin(alias);', 'globalThis.owner=r;',
    'r.getContext();', 'plugin(r.backend);', 'r[name]();',
    'Object.getPrototypeOf(r);', 'Reflect.get(r,"backend");',
    'Object.defineProperty(r,"render",{value:plugin});', 'r.render=plugin;',
    'r.domElement.addEventListener("click", event => plugin(event.target));',
    'r.domElement.getContext("webgl2");', 'throw r;', 'return {renderer:r};',
    'plugin(arguments[0]);',
  ]) await remainsExact(consumerCase(body));
});

test('resource returns retain aliases through imported identity functions and nested callbacks', async () => {
  for (const main of [
    'const alias=identity(renderer); plugin(alias);',
    'plugin(identity(renderer).domElement);',
    'window.addEventListener("resize", () => plugin(identity(renderer)));',
  ]) await remainsExact({'entry.mjs': `import {identity} from './identity.mjs';
    import {WebGPURenderer} from 'three/webgpu'; const renderer=new WebGPURenderer(); ${main}`,
  'identity.mjs': 'export function identity(r) { return r; }'});
});

test('canvas targets and initialization promises cannot publish an owned renderer indirectly', async () => {
  for (const body of [
    'plugin(r.getCanvasTarget());',
    'plugin(r.getCanvasTarget().domElement);',
    'const target=r.getCanvasTarget(); const {domElement}=target; plugin(domElement);',
    'r.getCanvasTarget().domElement.addEventListener("click", event=>plugin(event.target));',
    'r.getCanvasTarget().addEventListener("resize", event=>plugin(event.target.domElement));',
    'plugin(r.inspector);',
    'plugin(r.inspector.getRenderer());',
    'plugin(r._canvasTarget);',
    'plugin(r._inspector);',
    'plugin(r._textures);',
    'plugin(r.init());',
    'const initialized=r.init(); plugin(initialized);',
    'globalThis.initialized=r.init();',
    'r.init().then(plugin);',
    'r.init().then(value=>plugin(value));',
  ]) await remainsExact(consumerCase(body));
  await remainsExact(consumerCase('r.render(scene,camera);',
    'const initialized=await renderer.init(); plugin(initialized);'));
});

test('initialization promises may remain local and be awaited without publishing their renderer', async () => {
  await closes(consumerCase('r.init(); r.render(scene,camera);'));
  await closes(consumerCase('r.render(scene,camera);',
    'function initialize(r){return r.init();} const initialized=initialize(renderer); await initialized;'));
});

test('renderer base classes and resource carrier constructors cannot escape the verified import boundary', async () => {
  for (const name of ['Renderer', 'CanvasTarget', 'InspectorBase']) {
    const named = consumerCase('r.render(scene,camera);');
    named['draw.mjs'] = `import {${name} as Base} from 'three/webgpu';\n` + named['draw.mjs'] + '\nplugin(Base);';
    await remainsExact(named);
    const namespace = consumerCase('r.render(scene,camera);');
    namespace['draw.mjs'] = `import * as THREE from 'three/webgpu';\n` + namespace['draw.mjs'] + `\nplugin(THREE.${name});`;
    await remainsExact(namespace);
    const exported = consumerCase('r.render(scene,camera);', `export {${name}} from 'three/webgpu';`);
    await remainsExact(exported);
  }
});

test('verified retained controls contracts protect named renderer base and carrier exports too', () => {
  const orbit = new URL('examples/jsm/controls/OrbitControls.js', upstream).href;
  const orbitCode = fs.readFileSync(new URL(orbit), 'utf8');
  const orbitAnalysis = analyzeModuleAst(orbitCode, orbit);
  const orbitModule = {id: orbit, content_hash: hash(orbitCode),
    static_imports: orbitAnalysis.staticImports.map(request => ({...request,
      resolved_id: resolve(request.specifier, orbit), module_type: 'javascript'})),
    static_exports: orbitAnalysis.staticExports, dynamic_imports: orbitAnalysis.dynamicImports};
  for (const name of ['Renderer', 'CanvasTarget', 'InspectorBase']) {
    const code = `import {WebGPURenderer, ${name} as Base} from 'three/webgpu';
      import {OrbitControls} from '${orbit}';
      const renderer=new WebGPURenderer();
      const controls=new OrbitControls(camera,renderer.domElement); controls.update(); plugin(Base);`;
    const f = fixture({'entry.mjs': code});
    f.modules.set(orbit, orbitModule);
    const contract = verifiedRendererConsumerContracts(f.modules).get(entry);
    assert.ok(contract, 'actual pinned controls and their resolved base activate the retained contract');
    assert.equal(contract.bindings.get('OrbitControls'), 'orbit');
    assert.equal(contract.bindings.get('Base'), 'base');
    const facts = analyzeModuleAst(code, entry, {}, contract).routing_facts;
    assert.ok(facts.escapes.some(escape => escape.reason === 'opaque-call-argument' &&
      code.slice(escape.source_span.start.offset, escape.source_span.end.offset) === 'plugin(Base)'), name);
    assert.deepEqual(analyzeModuleAst(code.replace('plugin(Base);', ''), entry, {}, contract).routing_facts.escapes, [],
      'the verified controls usage itself stays within owned renderer resources');
  }
});

test('unknown code, dynamic modules and alternate roots preserve original exact routing', async () => {
  for (const mutate of [
    f => { f.configuration.externalModules = ['https://host.invalid/plugin.mjs']; },
    f => { f.modules.get(entry).dynamic_imports.push({unresolved:true}); },
    f => { f.modules.get(entry).analysis_complete = false; },
    f => { f.modules.get(entry).module_type = 'unknown'; },
    f => { f.roots.push(new URL('draw.mjs', appRoot).href); },
  ]) await remainsExact(consumerCase('r.render(scene,camera);'), mutate);
  await remainsExact(consumerCase('r.render(scene,camera);', 'eval("renderer");'));
  const cycle = consumerCase('void token; r.render(scene,camera);', 'export const token=1;');
  cycle['draw.mjs'] = `import {token} from './entry.mjs';\n` + cycle['draw.mjs'];
  await remainsExact(cycle);
});

test('a source snapshot changed after graph analysis cannot discharge its original escape', async () => {
  await remainsExact(consumerCase('plugin(r);'), f => {
    f.sourceInputs.get(new URL('draw.mjs', appRoot).href).code = consume;
  });
});

test('externalized builds require their real pinned bytes and resolved dependency identities', async () => {
  for (const mutate of [
    f => { f.modules.get(webgpu).content_hash = hash(fs.readFileSync(new URL(webgpu), 'utf8') + '\n// changed'); },
    f => { f.modules.get(webgpu).static_imports[0].resolved_id = entry; },
    f => { f.modules.get(webgpu).static_imports[0].resolved_id = webgpu; },
    f => { f.modules.get(webgpu).dynamic_imports.push({unresolved:true}); },
    f => { f.modules.get(tsl).static_imports[0].resolved_id = new URL('build/three.core.js', upstream).href; },
  ]) await remainsExact(consumerCase('r.render(scene,camera);'), mutate);
});

test('construction option profiles cannot be replaced by a same-count linked proof', async () => {
  for (const alter of [
    site => { site.force_webgl = true; },
    site => { site.force_webgl_unresolved = true; },
    site => { site.canvas_option = 'host.canvas'; },
    site => { site.constructor_name = 'WebGLRenderer'; },
  ]) await remainsExact(consumerCase('r.render(scene,camera);'), f => {
    const site = f.modules.get(entry).renderer_construction_sites[0];
    alter(site);
  });
});

test('new generic constructor discovery does not invent a source construction site', async () => {
  await remainsExact({'entry.mjs': `import {make} from './create.mjs'; import {WebGPURenderer} from 'three/webgpu';
    const renderer=make(WebGPURenderer); renderer.render(scene,camera);`,
  'create.mjs': 'export function make(Renderer) { return new Renderer(); }'});
});

function navigationCase(name = 'OrbitControls', {namespace = false, extra = '', step = 'controls.update(.1);'} = {}) {
  const sources = {
    'entry.mjs': `import {create} from './create.mjs'; import {connect,step} from './navigation.mjs';
      const renderer=create(); const controls=connect(camera,renderer.domElement);
      step(controls,renderer,scene,camera); ${extra}`,
    'create.mjs': create,
    'navigation.mjs': `import ${namespace ? '* as Navigation' : `{${name} as Navigation}`} from '${addon(name)}';
      export function connect(camera,canvas) { return new Navigation${namespace ? '.' + name : ''}(camera,canvas); }
      export function step(controls,renderer,scene,camera) { ${step} renderer.render(scene,camera); }`,
    [addon(name)]: fs.readFileSync(new URL(addon(name)), 'utf8'),
  };
  if (name === 'MapControls') sources[addon('OrbitControls')] = fs.readFileSync(new URL(addon('OrbitControls')), 'utf8');
  return sources;
}

test('verified retained controls compose with imported renderer and navigation helpers', async () => {
  for (const name of ['OrbitControls', 'FirstPersonControls', 'MapControls', 'TrackballControls', 'FlyControls']) {
    const sources = navigationCase(name, {namespace: name === 'MapControls'});
    const f = await closes(sources);
    assert.equal(f.sourceInputs.get(addon(name)).code, sources[addon(name)],
      'the source consumer remains unchanged in the application');
  }
  const sources = navigationCase();
  sources['navigation.mjs'] = sources['navigation.mjs'].replace(
    `import {OrbitControls as Navigation} from '${addon('OrbitControls')}'`,
    "import {OrbitControls as Navigation} from './barrel.mjs'");
  sources['barrel.mjs'] = `export {OrbitControls} from '${addon('OrbitControls')}';`;
  await closes(sources);
});

test('linked retained controls preserve canvas escapes, callbacks, constructor mutations and exports', async () => {
  for (const step of ['plugin(controls.domElement);', 'plugin(controls);',
    'controls.connect(host.canvas);', "controls.addEventListener('change',plugin);",
    'Navigation.prototype.update=plugin;', 'controls.update=plugin;'])
    await remainsExact(navigationCase('OrbitControls', {step}));
  for (const extra of ['export {controls};', 'plugin(controls.domElement);',
    `export {OrbitControls} from '${addon('OrbitControls')}';`,
    "import {Controls} from 'three'; Controls.prototype.connect=plugin;"])
    await remainsExact(navigationCase('OrbitControls', {extra}));
});

test('linked consumer boundaries require unchanged bytes and every verified resolved dependency', async () => {
  const orbit = addon('OrbitControls'), map = addon('MapControls');
  const changed = navigationCase();
  changed[orbit] += '\n// changed source is not the audited consumer\n';
  await remainsExact(changed);
  for (const mutate of [
    f => { f.modules.get(orbit).static_imports[0].resolved_id = entry; },
    f => { f.modules.get(orbit).analysis_complete = false; },
    f => { f.modules.get(orbit).dynamic_imports.push({unresolved: true}); },
    f => { f.sourceInputs.get(orbit).code += '\n// changed after analysis'; },
  ]) await remainsExact(navigationCase(), mutate);
  await remainsExact(navigationCase('MapControls'), f => {
    f.modules.get(map).static_imports.find(request => request.specifier === './OrbitControls.js').resolved_id = entry;
  });
});

test('verified pure r186 addons (SortUtils, OBJLoader) compose with retained controls while rejecting tampering or resource passing', async () => {
  const sortUtils = new URL('../../upstream/three.js/examples/jsm/utils/SortUtils.js', import.meta.url).href;
  const objLoader = new URL('../../upstream/three.js/examples/jsm/loaders/OBJLoader.js', import.meta.url).href;
  const sortCase = (extra = '') => ({
    ...navigationCase('OrbitControls', {extra: `radixSort(items); ${extra}`}),
    'entry.mjs': `import {radixSort} from '${sortUtils}'; import {create} from './create.mjs'; import {connect,step} from './navigation.mjs';
      const renderer=create(); const controls=connect(camera,renderer.domElement);
      radixSort(items); step(controls,renderer,scene,camera); ${extra}`,
    [sortUtils]: fs.readFileSync(new URL(sortUtils), 'utf8'),
  });
  await closes(sortCase());
  await remainsExact(sortCase('radixSort(renderer);'));
  const tamperedSort = sortCase();
  tamperedSort[sortUtils] += '\n// tampered\n';
  await remainsExact(tamperedSort);

  const objCase = (extra = '') => ({
    ...navigationCase('OrbitControls'),
    'entry.mjs': `import {OBJLoader} from '${objLoader}'; import {create} from './create.mjs'; import {connect,step} from './navigation.mjs';
      const renderer=create(); const controls=connect(camera,renderer.domElement);
      new OBJLoader().load('a.obj', () => {}); step(controls,renderer,scene,camera); ${extra}`,
    [objLoader]: fs.readFileSync(new URL(objLoader), 'utf8'),
  });
  await closes(objCase());
  await remainsExact(objCase('new OBJLoader(renderer);'));
  await remainsExact(objCase(), f => {
    f.modules.get(objLoader).static_imports[0].resolved_id = entry;
  });
});

function inspectorCase(extra = '') {
  return {
    'entry.mjs': `import {create} from './create.mjs'; import {attach} from './inspector.mjs';
      const renderer=create(); const inspector=attach(renderer);
      inspector.getRenderer().render(scene,camera); ${extra}`,
    'create.mjs': create,
    'inspector.mjs': `import * as Inspection from '${inspector}';
      export function attach(renderer) { const inspector=new Inspection.RendererInspector();
        renderer.inspector=inspector; return inspector; }`,
    [inspector]: fs.readFileSync(new URL(inspector), 'utf8'),
  };
}

test('verified RendererInspector keeps renderer ownership across imported attachment helpers', async () => {
  await closes(inspectorCase());
  for (const extra of ['plugin(inspector.getRenderer());', 'export {inspector};',
    'inspector.setRenderer(host.renderer);', 'inspector.getRenderer().getContext();'])
    await remainsExact(inspectorCase(extra));
  await remainsExact(inspectorCase(), f => {
    f.modules.get(inspector).static_imports.find(request => request.specifier === 'three/tsl').resolved_id = webgpu;
  });
});

test('verified pinned KTX2Loader supports WebGPURenderer detectSupport while rejecting WebGL, mutation, escape, or tampering', async () => {
  const ktx2Url = new URL('../../upstream/three.js/examples/jsm/loaders/KTX2Loader.js', import.meta.url).href;
  const workerPoolUrl = new URL('../../upstream/three.js/examples/jsm/utils/WorkerPool.js', import.meta.url).href;
  const ktxParseUrl = new URL('../../upstream/three.js/examples/jsm/libs/ktx-parse.module.js', import.meta.url).href;
  const zstdUrl = new URL('../../upstream/three.js/examples/jsm/libs/zstddec.module.js', import.meta.url).href;
  const colorSpacesUrl = new URL('../../upstream/three.js/examples/jsm/math/ColorSpaces.js', import.meta.url).href;
  const ktx2Files = {
    [ktx2Url]: fs.readFileSync(new URL(ktx2Url), 'utf8'),
    [workerPoolUrl]: fs.readFileSync(new URL(workerPoolUrl), 'utf8'),
    [ktxParseUrl]: fs.readFileSync(new URL(ktxParseUrl), 'utf8'),
    [zstdUrl]: fs.readFileSync(new URL(zstdUrl), 'utf8'),
    [colorSpacesUrl]: fs.readFileSync(new URL(colorSpacesUrl), 'utf8'),
  };
  const ktx2Case = (body, createCode = create) => ({
    'entry.mjs': `import {KTX2Loader} from '${ktx2Url}'; import {create} from './create.mjs';
      async function run() { const renderer = create(); ${body} renderer.render(scene, camera); } run();`,
    'create.mjs': createCode,
    ...ktx2Files,
  });

  await closes(ktx2Case('const ktx2 = await new KTX2Loader().detectSupport(renderer); loader.setKTX2Loader(ktx2);'));
  await closes(ktx2Case('const ktx2 = new KTX2Loader().setPath("textures/").detectSupport(renderer); loader.setKTX2Loader(ktx2);'));
  await closes(ktx2Case('const ktx2 = new KTX2Loader(); ktx2.setTranscoderPath("basis/"); ktx2.detectSupport(renderer); ktx2.load("a.ktx2");'));
  await closes(ktx2Case('const ktx2 = await new KTX2Loader().detectSupportAsync(renderer); loader.setKTX2Loader(ktx2);'));

  // Reject WebGLRenderer receiver, mutation, premature escape, extra/spread args, and prototype tampering.
  const createWebGL = `import {WebGLRenderer} from 'three'; export function create() { return new WebGLRenderer(); }`;
  await remainsExact(ktx2Case('new KTX2Loader().detectSupport(renderer);', createWebGL));
  for (const unsafe of [
    'const ktx2 = new KTX2Loader(); ktx2.detectSupport = leak; ktx2.detectSupport(renderer);',
    'const ktx2 = new KTX2Loader(); plugin(ktx2); ktx2.detectSupport(renderer);',
    'const ktx2 = new KTX2Loader(); const leaked = ktx2.setPath("a/"); leaked.detectSupport = leak; ktx2.detectSupport(renderer);',
    'const ktx2 = new KTX2Loader(); plugin(ktx2.setTranscoderPath("a/")); ktx2.detectSupport(renderer);',
    'let ktx2; const leaked = (ktx2 = new KTX2Loader()); leaked.detectSupport = leak; ktx2.detectSupport(renderer);',
    'KTX2Loader.prototype.detectSupport = leak; new KTX2Loader().detectSupport(renderer);',
    'new KTX2Loader().detectSupport(renderer, extra);',
    'new KTX2Loader().detectSupport(...[renderer]);',
  ]) await remainsExact(ktx2Case(unsafe));

  // Reject tampered KTX2Loader or tampered pure dependency (ktx-parse.module.js) or redirected import.
  const tamperedKtx2 = ktx2Case('new KTX2Loader().detectSupport(renderer);');
  tamperedKtx2[ktx2Url] += '\n// tampered\n';
  await remainsExact(tamperedKtx2);

  const tamperedParse = ktx2Case('new KTX2Loader().detectSupport(renderer);');
  tamperedParse[ktxParseUrl] += '\n// tampered\n';
  await remainsExact(tamperedParse);

  await remainsExact(ktx2Case('new KTX2Loader().detectSupport(renderer);'), f => {
    f.modules.get(ktx2Url).static_imports.find(r => r.specifier === '../libs/ktx-parse.module.js').resolved_id = entry;
  });
});

test('verified transitive pure addons (fflate, DecalGeometry, FBXLoader, EXRLoader), controls.target, and confined LoadingManager listeners close ownership', async () => {
  const fflateUrl = new URL('../../upstream/three.js/examples/jsm/libs/fflate.module.js', import.meta.url).href;
  const decalUrl = new URL('../../upstream/three.js/examples/jsm/geometries/DecalGeometry.js', import.meta.url).href;
  const nurbsUtilsUrl = new URL('../../upstream/three.js/examples/jsm/curves/NURBSUtils.js', import.meta.url).href;
  const nurbsCurveUrl = new URL('../../upstream/three.js/examples/jsm/curves/NURBSCurve.js', import.meta.url).href;
  const fbxUrl = new URL('../../upstream/three.js/examples/jsm/loaders/FBXLoader.js', import.meta.url).href;
  const exrUrl = new URL('../../upstream/three.js/examples/jsm/loaders/EXRLoader.js', import.meta.url).href;
  const pureFiles = {
    [fflateUrl]: fs.readFileSync(new URL(fflateUrl), 'utf8'),
    [decalUrl]: fs.readFileSync(new URL(decalUrl), 'utf8'),
    [nurbsUtilsUrl]: fs.readFileSync(new URL(nurbsUtilsUrl), 'utf8'),
    [nurbsCurveUrl]: fs.readFileSync(new URL(nurbsCurveUrl), 'utf8'),
    [fbxUrl]: fs.readFileSync(new URL(fbxUrl), 'utf8'),
    [exrUrl]: fs.readFileSync(new URL(exrUrl), 'utf8'),
  };
  const baseCase = body => ({
    ...navigationCase('OrbitControls'),
    'entry.mjs': `import * as THREE from 'three'; import {DecalGeometry} from '${decalUrl}';
      import {FBXLoader} from '${fbxUrl}'; import {EXRLoader} from '${exrUrl}';
      import {create} from './create.mjs'; import {connect,step} from './navigation.mjs';
      const renderer = create(); const controls = connect(camera, renderer.domElement);
      ${body} step(controls, renderer, scene, camera);`,
    ...pureFiles,
  });

  await closes(baseCase(`
    function render() { renderer.render(scene, camera); }
    controls.target = new THREE.Vector3(1, 2, 3);
    controls.addEventListener('change', render);
    const manager = new THREE.LoadingManager(render);
    new EXRLoader(manager).load('a.exr');
    new FBXLoader().load('a.fbx');
    new DecalGeometry(mesh, pos, ori, size);
  `));

  // Reject leaking or exporting the LoadingManager (which exposes manager.onLoad), or tampering/redirecting transitive fflate/NURBS deps.
  await remainsExact(baseCase(`
    function render() { renderer.render(scene, camera); }
    controls.addEventListener('change', render);
    const manager = new THREE.LoadingManager(render);
    globalThis.leaked = manager.onLoad;
  `));
  await remainsExact(baseCase(`
    function render() { renderer.render(scene, camera); }
    controls.addEventListener('change', render);
    export const manager = new THREE.LoadingManager(render);
  `));
  await remainsExact(baseCase(`
    function render() { renderer.render(scene, camera); }
    controls.addEventListener('change', render);
    const manager = new THREE.LoadingManager(render);
    new EvilPlugin(manager);
  `));
  // Namespace import of a pure addon must never inherit BASE_NAMESPACE (THREE) privileges.
  await remainsExact({
    ...navigationCase('OrbitControls'),
    ...pureFiles,
    'entry.mjs': `import * as THREE from 'three'; import * as EXR from '${exrUrl}';
      import {create} from './create.mjs'; import {connect,step} from './navigation.mjs';
      const renderer = create(); const controls = connect(camera, renderer.domElement);
      function render() { renderer.render(scene, camera); }
      controls.addEventListener('change', render);
      const manager = new EXR.LoadingManager(render);
      new EXR.EXRLoader(manager);
      step(controls, renderer, scene, camera);`,
  });
  const tamperedFflate = baseCase('new FBXLoader().load("a.fbx");');
  tamperedFflate[fflateUrl] += '\n// tampered\n';
  await remainsExact(tamperedFflate);
  await remainsExact(baseCase('new FBXLoader().load("a.fbx");'), f => {
    f.modules.get(fbxUrl).static_imports.find(r => r.specifier === '../libs/fflate.module.js').resolved_id = entry;
  });
});

test('closed canvas input listeners, lil-gui controls bindings, and private const records close across modules while rejecting leaks', async () => {
  const guiUrl = new URL('../../upstream/three.js/examples/jsm/libs/lil-gui.module.min.js', import.meta.url).href;
  const guiSource = fs.readFileSync(new URL(guiUrl), 'utf8');
  const makeCase = body => ({
    ...navigationCase('OrbitControls'),
    [guiUrl]: guiSource,
    'entry.mjs': `import * as THREE from 'three';
      import {GUI} from '${guiUrl}';
      import {create} from './create.mjs'; import {connect,step} from './navigation.mjs';
      const renderer = create(); const controls = connect(camera, renderer.domElement);
      ${body}
      step(controls, renderer, scene, camera);`,
  });

  await closes(makeCase(`
    const state = {};
    state.controls = controls;
    let mx = 0, my = 0;
    function onPointerMove(event) {
      if (event.isPrimary === false) return;
      event.preventDefault();
      mx = event.clientX; my = event.clientY;
    }
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.removeEventListener('pointermove', onPointerMove);
    const gui = new GUI();
    gui.add(state.controls, 'enableDamping').onChange(function (value) { state.controls.enableDamping = value; });
    gui.add(state.controls, 'dampingFactor').min(0).max(1).step(0.01);
    gui.add(renderer, 'toneMappingExposure', 0, 2).name('exposure');
    const folder = gui.addFolder('Camera');
    folder.add(state.controls, 'autoRotate');
    function renderNow() { renderer.render(scene, camera); }
    controls.addEventListener('change', renderNow);
    async function initLater() { await Promise.resolve(); }
    initLater().then(renderNow);
  `));

  for (const unsafe of [
    `renderer.domElement.addEventListener('pointermove', e => leak(e.target));`,
    `renderer.domElement.addEventListener('pointermove', e => leak(e.currentTarget));`,
    `renderer.domElement.addEventListener('pointermove', e => leak(e.composedPath()));`,
    `renderer.domElement.addEventListener('touchstart', e => leak(e.touches));`,
    `renderer.domElement.addEventListener('pointermove', function () { leak(this); });`,
    `renderer.domElement.addEventListener('pointermove', function () { leak(arguments); });`,
    `renderer.domElement.addEventListener('webglcontextlost', e => e.preventDefault());`,
    `function onMove(e) { const x = e.clientX; } renderer.domElement.addEventListener('pointermove', onMove); leak(onMove);`,
    `renderer.domElement.addEventListener = customAdd; renderer.domElement.addEventListener('pointermove', e => e.clientX);`,
    `const gui = new GUI(); const c = gui.add(controls, 'enableDamping'); leak(c.object);`,
    `const gui = new GUI(); gui.add(controls, 'enableDamping').onChange(function () { leak(this.object); });`,
    `const gui = new GUI(); gui.add(controls, 'enableDamping'); leak(gui.controllers[0].object);`,
    `const gui = new GUI(); gui.add(controls, 'enableDamping'); gui.onChange(e => leak(e.object));`,
    `const gui = new GUI(); gui.add(controls, 'update');`,
    `const gui = new GUI(); gui.add(renderer, 'domElement');`,
    `const gui = new GUI(); gui.add(renderer, 'render');`,
    `const gui = new GUI(); gui.add(renderer, 'getContext');`,
    `const gui = new GUI(); const p = { r: 1 }; const c = gui.add(p, 'r'); gui.add(controls, 'enableDamping'); leak(c.parent);`,
    `const gui = new GUI(); const f = gui.addFolder('x'); f.add(controls, 'enableDamping'); leak(f);`,
    `const gui = new GUI(); gui.add = evil; gui.add(controls, 'enableDamping');`,
    `const state = {}; state.controls = controls; state.controls = null;`,
    `const state = {}; state.controls = controls; leak(state);`,
    `function renderNow() { renderer.render(scene, camera); } controls.addEventListener('change', renderNow); unknownPromise().then(renderNow);`,
    `function renderNow() { renderer.render(scene, camera); } controls.addEventListener('change', renderNow); async function initLater() {} const p = initLater().then(renderNow); leak(p);`,
  ]) {
    await remainsExact(makeCase(unsafe));
  }

  const tamperedGui = makeCase(`const gui = new GUI(); gui.add(controls, 'enableDamping');`);
  tamperedGui[guiUrl] += '\n// tampered\n';
  await remainsExact(tamperedGui);
});

test('verified lil-gui pass scalar bindings, FXAAPass, and private const records close postprocessing contracts while rejecting leaks', () => {
  const threeModule = new URL('build/three.module.js', upstream).href;
  const loadMod = id => {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const analysis = analyzeModuleAst(code, id);
    const res = spec => spec === 'three' ? threeModule : new URL(spec, id).href;
    const requests = analysis.staticImports.map(r => ({...r, resolved_id: res(r.specifier), module_type: 'javascript'}));
    return {id, code, node: {id, module_type: 'javascript', content_hash: hash(code),
      static_imports: requests, static_exports: analysis.staticExports, dynamic_imports: analysis.dynamicImports,
      renderer_construction_sites: analysis.renderer_construction_sites,
      routing_facts: analysis.routing_facts, routingFacts: analysis.routing_facts}};
  };
  const urls = [
    new URL('examples/jsm/libs/lil-gui.module.min.js', upstream).href,
    new URL('examples/jsm/postprocessing/Pass.js', upstream).href,
    new URL('examples/jsm/postprocessing/MaskPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/EffectComposer.js', upstream).href,
    new URL('examples/jsm/postprocessing/ShaderPass.js', upstream).href,
    new URL('examples/jsm/shaders/CopyShader.js', upstream).href,
    new URL('examples/jsm/postprocessing/FXAAPass.js', upstream).href,
    new URL('examples/jsm/shaders/FXAAShader.js', upstream).href,
    new URL('examples/jsm/postprocessing/SSAOPass.js', upstream).href,
    new URL('examples/jsm/shaders/SSAOShader.js', upstream).href,
    new URL('examples/jsm/math/SimplexNoise.js', upstream).href,
  ];
  const [guiUrl, , , composerUrl, , , fxaaPassUrl, , ssaoPassUrl] = urls;
  const baseModules = new Map();
  const coreUrl = new URL('build/three.core.js', upstream).href;
  for (const id of [coreUrl, threeModule]) {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
    const reqs = ast.body.filter(n => n.source).map(n => ({
      specifier: n.source.value, resolved_id: new URL(n.source.value, id).href, module_type: 'javascript',
    }));
    baseModules.set(id, {id, content_hash: hash(code), static_imports: reqs, static_exports: [], dynamic_imports: []});
  }
  const loaded = urls.map(loadMod);
  const runApp = (body, tamperUrl = null) => {
    const modules = new Map(structuredClone([...baseModules]));
    for (const item of loaded) {
      if (item.id === tamperUrl) {
        const tampered = item.code + '\n// tampered\n';
        modules.set(item.id, {...structuredClone(item.node), content_hash: hash(tampered)});
      } else {
        modules.set(item.id, structuredClone(item.node));
      }
    }
    const code = `import * as THREE from 'three';
      import {GUI} from '${guiUrl}';
      import {EffectComposer} from '${composerUrl}';
      import {FXAAPass} from '${fxaaPassUrl}';
      import {SSAOPass} from '${ssaoPassUrl}';
      const renderer = new THREE.WebGLRenderer();
      const composer = new EffectComposer(renderer);
      const ssaoPass = new SSAOPass(scene, camera, 800, 600);
      const fxaaPass = new FXAAPass();
      composer.addPass(ssaoPass); composer.addPass(fxaaPass);
      ${body}
      composer.render();`;
    const first = analyzeModuleAst(code, entry);
    const reqs = first.staticImports.map(r => ({...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, entry).href, module_type: 'javascript'}));
    modules.set(entry, {id: entry, module_type: 'javascript', content_hash: hash(code),
      static_imports: reqs, static_exports: first.staticExports, dynamic_imports: first.dynamicImports,
      renderer_construction_sites: first.renderer_construction_sites,
      routing_facts: first.routing_facts, routingFacts: first.routing_facts});
    const contracts = verifiedRendererConsumerContracts(modules);
    const second = analyzeModuleAst(code, entry, {}, contracts.get(entry));
    return {contracts, escapes: second.routing_facts.escapes};
  };

  const ok = runApp(`
    const pp = {};
    pp.composer = composer;
    pp.ssao = ssaoPass;
    const gui = new GUI();
    gui.add(pp.ssao, 'output', { Default: 0, SSAO: 1 }).onChange(function (value) { pp.ssao.output = value; });
    gui.add(pp.ssao, 'kernelRadius').min(0).max(32);
    gui.add(pp.ssao, 'enabled');
    const folder = gui.addFolder('AO');
    folder.add(pp.ssao, 'minDistance').min(0.001).max(0.02);
    pp.composer.setSize(800, 600);
  `);
  assert.deepEqual(ok.escapes, []);
  assert.ok(ok.contracts.postprocessingSources.has(fxaaPassUrl));

  for (const unsafe of [
    `const gui = new GUI(); const c = gui.add(ssaoPass, 'enabled'); leak(c.object);`,
    `const gui = new GUI(); gui.add(ssaoPass, 'enabled').onChange(function () { leak(this.object); });`,
    `const gui = new GUI(); gui.add(ssaoPass, 'enabled'); leak(gui.controllers[0].object);`,
    `const gui = new GUI(); gui.add(ssaoPass, 'enabled'); gui.onChange(e => leak(e.object));`,
    `const gui = new GUI(); gui.add(ssaoPass, 'render');`,
    `const gui = new GUI(); gui.add(renderer, 'domElement');`,
    `const gui = new GUI(); gui.add(renderer, 'render');`,
    `const gui = new GUI(); const p = { r: 1 }; const c = gui.add(p, 'r'); gui.add(ssaoPass, 'enabled'); leak(c.parent);`,
    `const gui = new GUI(); const f = gui.addFolder('x'); f.add(ssaoPass, 'enabled'); leak(f);`,
    `const gui = new GUI(); const f = gui.addFolder('x'); f.add(ssaoPass, 'enabled'); leak(gui);`,
    `export const gui = new GUI(); gui.add(ssaoPass, 'enabled');`,
    `const gui = new GUI(); gui.add(ssaoPass, 'enabled'); export { gui };`,
    `const gui = new GUI(); gui.add(ssaoPass, 'enabled'); export default gui;`,
    `const parentGui = new GUI(); leak(parentGui); const child = new GUI({ parent: parentGui }); child.add(ssaoPass, 'enabled');`,
    `const child = new GUI(opaqueOpts); child.add(ssaoPass, 'enabled');`,
    `const gui = new GUI(); gui.add = evil; gui.add(ssaoPass, 'enabled');`,
    `const pp = {}; pp.composer = composer; pp.composer = null;`,
    `const pp = {}; pp.composer = composer; leak(pp);`,
  ]) {
    assert.ok(runApp(unsafe).escapes.length > 0, unsafe);
  }

  assert.ok(runApp(`const gui = new GUI(); gui.add(ssaoPass, 'enabled');`, guiUrl).escapes.length > 0);
  assert.ok(runApp('', fxaaPassUrl).escapes.length > 0);
});

test('verified Wave-9 postprocessing passes, lil-gui renderer scalar bindings, and closed init().then(render) close ownership while rejecting leaks', () => {
  const upstream = new URL('../../upstream/three.js/', import.meta.url);
  const threeModule = new URL('build/three.module.js', upstream).href;
  const entry = new URL('examples/wave9_contract_check.js', upstream).href;
  const loadMod = url => {
    const code = fs.readFileSync(new URL(url), 'utf8');
    const a = analyzeModuleAst(code, url);
    const reqs = a.staticImports.map(r => ({
      ...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, url).href, module_type: 'javascript',
    }));
    return {
      id: url, code,
      node: {
        id: url, module_type: 'javascript', content_hash: hash(code),
        static_imports: reqs, static_exports: a.staticExports, dynamic_imports: a.dynamicImports,
        renderer_construction_sites: a.renderer_construction_sites,
        routing_facts: a.routing_facts, routingFacts: a.routing_facts,
      },
    };
  };
  const urls = [
    new URL('examples/jsm/libs/lil-gui.module.min.js', upstream).href,
    new URL('examples/jsm/controls/OrbitControls.js', upstream).href,
    new URL('examples/jsm/postprocessing/Pass.js', upstream).href,
    new URL('examples/jsm/postprocessing/MaskPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/EffectComposer.js', upstream).href,
    new URL('examples/jsm/postprocessing/ShaderPass.js', upstream).href,
    new URL('examples/jsm/shaders/CopyShader.js', upstream).href,
    new URL('examples/jsm/postprocessing/LUTPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/GlitchPass.js', upstream).href,
    new URL('examples/jsm/shaders/DigitalGlitch.js', upstream).href,
    new URL('examples/jsm/postprocessing/HalftonePass.js', upstream).href,
    new URL('examples/jsm/shaders/HalftoneShader.js', upstream).href,
    new URL('examples/jsm/postprocessing/RenderPixelatedPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/RenderTransitionPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/CubeTexturePass.js', upstream).href,
  ];
  const [guiUrl, orbitUrl, , , composerUrl, , , lutUrl, glitchUrl, , halftoneUrl, , pixelUrl, transitionUrl, cubeUrl] = urls;
  const baseModules = new Map();
  const coreUrl = new URL('build/three.core.js', upstream).href;
  for (const id of [coreUrl, threeModule]) {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
    const reqs = ast.body.filter(n => n.source).map(n => ({
      specifier: n.source.value, resolved_id: new URL(n.source.value, id).href, module_type: 'javascript',
    }));
    baseModules.set(id, {id, content_hash: hash(code), static_imports: reqs, static_exports: [], dynamic_imports: []});
  }
  const loaded = urls.map(loadMod);
  const runApp = (body, tamperUrl = null) => {
    const modules = new Map(structuredClone([...baseModules]));
    for (const item of loaded) {
      if (item.id === tamperUrl) {
        const tampered = item.code + '\n// tampered\n';
        modules.set(item.id, {...structuredClone(item.node), content_hash: hash(tampered)});
      } else {
        modules.set(item.id, structuredClone(item.node));
      }
    }
    const code = `import * as THREE from 'three';
      import {GUI} from '${guiUrl}';
      import {OrbitControls} from '${orbitUrl}';
      import {EffectComposer} from '${composerUrl}';
      import {LUTPass} from '${lutUrl}';
      import {GlitchPass} from '${glitchUrl}';
      import {HalftonePass} from '${halftoneUrl}';
      import {RenderPixelatedPass} from '${pixelUrl}';
      import {RenderTransitionPass} from '${transitionUrl}';
      import {CubeTexturePass} from '${cubeUrl}';
      let renderer, controls;
      ${body}`;
    const first = analyzeModuleAst(code, entry);
    const reqs = first.staticImports.map(r => ({...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, entry).href, module_type: 'javascript'}));
    modules.set(entry, {id: entry, module_type: 'javascript', content_hash: hash(code),
      static_imports: reqs, static_exports: first.staticExports, dynamic_imports: first.dynamicImports,
      renderer_construction_sites: first.renderer_construction_sites,
      routing_facts: first.routing_facts, routingFacts: first.routing_facts});
    const contracts = verifiedRendererConsumerContracts(modules);
    const second = analyzeModuleAst(code, entry, {}, contracts.get(entry));
    return {contracts, escapes: second.routing_facts.escapes};
  };

  const okPasses = runApp(`
    renderer = new THREE.WebGLRenderer();
    const composer = new EffectComposer(renderer);
    const lut = new LUTPass(); lut.lut = null; lut.intensity = 0.5;
    const glitch = new GlitchPass(); glitch.goWild = true;
    const halftone = new HalftonePass(800, 600, {});
    const pixel = new RenderPixelatedPass(6, scene, camera); pixel.setPixelSize(4);
    const transition = new RenderTransitionPass(sceneA, camera, sceneB, camera); transition.setTransition(0.5); transition.useTexture(true);
    const cube = new CubeTexturePass(camera, null);
    composer.addPass(lut); composer.addPass(glitch); composer.addPass(halftone);
    composer.addPass(pixel); composer.addPass(transition); composer.addPass(cube);
    const gui = new GUI();
    gui.add(renderer, 'toneMappingExposure', 0.1, 2, 0.01);
    gui.add(renderer, 'localClippingEnabled');
    composer.render();
  `);
  assert.deepEqual(okPasses.escapes, []);
  for (const u of [lutUrl, glitchUrl, halftoneUrl, pixelUrl, transitionUrl, cubeUrl]) {
    assert.ok(okPasses.contracts.postprocessingSources.has(u), u);
  }

  const okAsyncThen = runApp(`
    async function init() {
      renderer = new THREE.WebGLRenderer();
      controls = new OrbitControls(camera, renderer.domElement);
      controls.addEventListener('change', render);
    }
    function render() { renderer.render(scene, camera); }
    init().then(render);
  `);
  assert.deepEqual(okAsyncThen.escapes, []);

  for (const unsafe of [
    `renderer = new THREE.WebGLRenderer(); const gui = new GUI(); gui.add(renderer, 'domElement');`,
    `renderer = new THREE.WebGLRenderer(); const gui = new GUI(); gui.add(renderer, 'getContext');`,
    `renderer = new THREE.WebGLRenderer(); const gui = new GUI(); gui.add(renderer, 'toneMappingExposure'); leak(gui);`,
    `async function init() { renderer = new THREE.WebGLRenderer(); controls = new OrbitControls(camera, renderer.domElement); controls.addEventListener('change', render); }
     function render() { renderer.render(scene, camera); }
     const p = init().then(render);`,
    `async function init() { renderer = new THREE.WebGLRenderer(); controls = new OrbitControls(camera, renderer.domElement); controls.addEventListener('change', render); }
     function render() { renderer.render(scene, camera); }
     init().then(render, onReject);`,
    `async function init() { renderer = new THREE.WebGLRenderer(); controls = new OrbitControls(camera, renderer.domElement); controls.addEventListener('change', render); }
     function render() { renderer.render(scene, camera); }
     Promise.prototype.then = evil; init().then(render);`,
    `async function init() { renderer = new THREE.WebGLRenderer(); controls = new OrbitControls(camera, renderer.domElement); controls.addEventListener('change', render); }
     function render() { renderer.render(scene, camera); }
     externalAsync().then(render);`,
  ]) {
    assert.ok(runApp(unsafe).escapes.length > 0, unsafe);
  }
  assert.ok(runApp(`renderer = new THREE.WebGLRenderer(); const composer = new EffectComposer(renderer); composer.addPass(new LUTPass()); composer.render();`, lutUrl).escapes.length > 0);
});

test('verified r186 Effects (Anaglyph, ParallaxBarrier, Stereo) and EdgeSplitModifier close ownership while OutlineEffect, leaks, and tampering stay conservative', () => {
  const upstream = new URL('../../upstream/three.js/', import.meta.url);
  const threeModule = new URL('build/three.module.js', upstream).href;
  const entry = new URL('examples/wave10_effects_check.js', upstream).href;
  const loadMod = url => {
    const code = fs.readFileSync(new URL(url), 'utf8');
    const a = analyzeModuleAst(code, url);
    const reqs = a.staticImports.map(r => ({
      ...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, url).href, module_type: 'javascript',
    }));
    return {
      id: url, code,
      node: {
        id: url, module_type: 'javascript', content_hash: hash(code),
        static_imports: reqs, static_exports: a.staticExports, dynamic_imports: a.dynamicImports,
        renderer_construction_sites: a.renderer_construction_sites,
        routing_facts: a.routing_facts, routingFacts: a.routing_facts,
      },
    };
  };
  const urls = [
    new URL('examples/jsm/postprocessing/Pass.js', upstream).href,
    new URL('examples/jsm/postprocessing/RenderPass.js', upstream).href,
    new URL('examples/jsm/utils/CameraUtils.js', upstream).href,
    new URL('examples/jsm/utils/BufferGeometryUtils.js', upstream).href,
    new URL('examples/jsm/modifiers/EdgeSplitModifier.js', upstream).href,
    new URL('examples/jsm/effects/AnaglyphEffect.js', upstream).href,
    new URL('examples/jsm/effects/ParallaxBarrierEffect.js', upstream).href,
    new URL('examples/jsm/effects/StereoEffect.js', upstream).href,
    new URL('examples/jsm/effects/OutlineEffect.js', upstream).href,
  ];
  const [, renderPassUrl, camUtilsUrl, , edgeSplitUrl, anaglyphUrl, parallaxUrl, stereoUrl, outlineUrl] = urls;
  const baseModules = new Map();
  const coreUrl = new URL('build/three.core.js', upstream).href;
  for (const id of [coreUrl, threeModule]) {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
    const reqs = ast.body.filter(n => n.source).map(n => ({
      specifier: n.source.value, resolved_id: new URL(n.source.value, id).href, module_type: 'javascript',
    }));
    baseModules.set(id, {id, content_hash: hash(code), static_imports: reqs, static_exports: [], dynamic_imports: []});
  }
  const loaded = urls.map(loadMod);
  const runApp = (body, tamperUrl = null) => {
    const modules = new Map(structuredClone([...baseModules]));
    for (const item of loaded) {
      if (item.id === tamperUrl) {
        modules.set(item.id, {...structuredClone(item.node), content_hash: hash(item.code + '\n// tampered\n')});
      } else {
        modules.set(item.id, structuredClone(item.node));
      }
    }
    const code = `import * as THREE from 'three';
      import {RenderPass} from '${renderPassUrl}';
      import {EdgeSplitModifier} from '${edgeSplitUrl}';
      import {AnaglyphEffect} from '${anaglyphUrl}';
      import {ParallaxBarrierEffect} from '${parallaxUrl}';
      import {StereoEffect} from '${stereoUrl}';
      import {OutlineEffect} from '${outlineUrl}';
      const renderer = new THREE.WebGLRenderer();
      const modifier = new EdgeSplitModifier();
      ${body}`;
    const first = analyzeModuleAst(code, entry);
    const reqs = first.staticImports.map(r => ({...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, entry).href, module_type: 'javascript'}));
    modules.set(entry, {id: entry, module_type: 'javascript', content_hash: hash(code),
      static_imports: reqs, static_exports: first.staticExports, dynamic_imports: first.dynamicImports,
      renderer_construction_sites: first.renderer_construction_sites,
      routing_facts: first.routing_facts, routingFacts: first.routing_facts});
    const contracts = verifiedRendererConsumerContracts(modules);
    const second = analyzeModuleAst(code, entry, {}, contracts.get(entry));
    return {contracts, escapes: second.routing_facts.escapes};
  };

  const ok = runApp(`
    const a = new AnaglyphEffect(renderer); a.setSize(800, 600); a.eyeSep = 0.064; a.planeDistance = 3; a.render(scene, camera); a.dispose();
    const p = new ParallaxBarrierEffect(renderer); p.setSize(800, 600); p.render(scene, camera); p.dispose();
    const s = new StereoEffect(renderer); s.setEyeSeparation(0.064); s.setSize(800, 600); s.render(scene, camera);
    modifier.modify(geom, 0.5);
  `);
  assert.deepEqual(ok.escapes, []);
  for (const u of [anaglyphUrl, parallaxUrl, stereoUrl]) {
    assert.ok(ok.contracts.postprocessingSources.has(u), u);
  }
  assert.equal(ok.contracts.postprocessingSources.has(outlineUrl), false);
  assert.equal(ok.contracts.has(edgeSplitUrl), false);

  for (const unsafe of [
    `const a = new AnaglyphEffect(renderer); leak(a);`,
    `const a = new AnaglyphEffect(renderer); a.unknownProp = 1;`,
    `const a = new AnaglyphEffect(renderer); a.unknownMethod();`,
    `const a = new AnaglyphEffect(renderer); a.render = evil;`,
    `const x = flag ? new AnaglyphEffect(renderer) : new RenderPass(scene, camera); x.eyeSep = 0.05;`,
    `const x = flag ? new StereoEffect(renderer) : new RenderPass(scene, camera); x.setEyeSeparation(0.05);`,
    `const o = new OutlineEffect(renderer); o.render(scene, camera);`,
    `modifier.modify(renderer);`,
  ]) {
    assert.ok(runApp(unsafe).escapes.length > 0, unsafe);
  }
  assert.ok(runApp(`const a = new AnaglyphEffect(renderer); a.render(scene, camera);`, anaglyphUrl).escapes.length > 0);
  assert.ok(runApp(`const a = new AnaglyphEffect(renderer); a.render(scene, camera);`, camUtilsUrl).escapes.length > 0);
  const tamperedEdge = runApp(`const a = new AnaglyphEffect(renderer); a.render(scene, camera); modifier.modify(geom, 0.5);`, edgeSplitUrl);
  assert.ok(tamperedEdge.contracts.has(edgeSplitUrl));
  const edgeCode = fs.readFileSync(new URL(edgeSplitUrl), 'utf8') + '\n// tampered\n';
  assert.ok(analyzeModuleAst(edgeCode, edgeSplitUrl, {}, tamperedEdge.contracts.get(edgeSplitUrl)).routing_facts.escapes.length > 0);
});

test('Wave-11 SAOPass, pure loader/geometry addons, nullable PASS locals, and 0-arg GUI/Promise/TextureLoader listeners close ownership while SMAAPass and escapes stay conservative', () => {
  const upstream = new URL('../../upstream/three.js/', import.meta.url);
  const threeModule = new URL('build/three.module.js', upstream).href;
  const entry = new URL('examples/wave11_app.js', upstream).href;
  const loadMod = url => {
    const code = fs.readFileSync(new URL(url), 'utf8');
    const a = analyzeModuleAst(code, url);
    const reqs = a.staticImports.map(r => ({
      ...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, url).href, module_type: 'javascript',
    }));
    return {
      id: url, code,
      node: {
        id: url, module_type: 'javascript', content_hash: hash(code),
        static_imports: reqs, static_exports: a.staticExports, dynamic_imports: a.dynamicImports,
        renderer_construction_sites: a.renderer_construction_sites,
        routing_facts: a.routing_facts, routingFacts: a.routing_facts,
      },
    };
  };
  const urls = [
    new URL('examples/jsm/controls/OrbitControls.js', upstream).href,
    new URL('examples/jsm/libs/lil-gui.module.min.js', upstream).href,
    new URL('examples/jsm/postprocessing/Pass.js', upstream).href,
    new URL('examples/jsm/postprocessing/MaskPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/ShaderPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/EffectComposer.js', upstream).href,
    new URL('examples/jsm/postprocessing/CubeTexturePass.js', upstream).href,
    new URL('examples/jsm/postprocessing/SAOPass.js', upstream).href,
    new URL('examples/jsm/postprocessing/SMAAPass.js', upstream).href,
    new URL('examples/jsm/shaders/SAOShader.js', upstream).href,
    new URL('examples/jsm/shaders/DepthLimitedBlurShader.js', upstream).href,
    new URL('examples/jsm/shaders/CopyShader.js', upstream).href,
    new URL('examples/jsm/shaders/SMAAShader.js', upstream).href,
    new URL('examples/jsm/geometries/TeapotGeometry.js', upstream).href,
    new URL('examples/jsm/loaders/SVGLoader.js', upstream).href,
  ];
  const [orbitUrl, guiUrl, , , , composerUrl, cubePassUrl, saoUrl, smaaUrl, , , , , teapotUrl, svgUrl] = urls;
  const baseModules = new Map();
  const coreUrl = new URL('build/three.core.js', upstream).href;
  for (const id of [coreUrl, threeModule]) {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
    const reqs = ast.body.filter(n => n.source).map(n => ({
      specifier: n.source.value, resolved_id: new URL(n.source.value, id).href, module_type: 'javascript',
    }));
    baseModules.set(id, {id, content_hash: hash(code), static_imports: reqs, static_exports: [], dynamic_imports: []});
  }
  const loaded = urls.map(loadMod);
  const runApp = (body, includeSmaa = false) => {
    const modules = new Map(structuredClone([...baseModules]));
    for (const item of loaded) {
      if (!includeSmaa && (item.id === smaaUrl || item.id.endsWith('SMAAShader.js'))) continue;
      modules.set(item.id, structuredClone(item.node));
    }
    const code = `import * as THREE from 'three';
      import {OrbitControls} from '${orbitUrl}';
      import {GUI} from '${guiUrl}';
      import {EffectComposer} from '${composerUrl}';
      import {CubeTexturePass} from '${cubePassUrl}';
      import {SAOPass} from '${saoUrl}';
      ${includeSmaa ? `import {SMAAPass} from '${smaaUrl}';` : ''}
      import {TeapotGeometry} from '${teapotUrl}';
      import {SVGLoader} from '${svgUrl}';
      const renderer = new THREE.WebGLRenderer();
      ${body}`;
    const first = analyzeModuleAst(code, entry);
    const reqs = first.staticImports.map(r => ({...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, entry).href, module_type: 'javascript'}));
    modules.set(entry, {id: entry, module_type: 'javascript', content_hash: hash(code),
      static_imports: reqs, static_exports: first.staticExports, dynamic_imports: first.dynamicImports,
      renderer_construction_sites: first.renderer_construction_sites,
      routing_facts: first.routing_facts, routingFacts: first.routing_facts});
    const contracts = verifiedRendererConsumerContracts(modules);
    const second = analyzeModuleAst(code, entry, {}, contracts.get(entry));
    return {contracts, escapes: second.routing_facts.escapes};
  };

  const ok = runApp(`
    const controls = new OrbitControls(camera, renderer.domElement);
    const gui = new GUI();
    const composer = new EffectComposer(renderer);
    const sao = new SAOPass(scene, camera);
    composer.addPass(sao);
    gui.add(sao, 'enabled');
    gui.add(sao.params, 'saoBias', -1, 1);
    let cubePass = null;
    cubePass = new CubeTexturePass(camera, env);
    composer.insertPass(cubePass, 1);
    const texLoader = new THREE.TextureLoader();
    texLoader.load('a.jpg', render);
    controls.addEventListener('change', render);
    gui.onChange(render);
    gui.add(params, 'x').name('X').onChange(render);
    function init() {}
    function render() { renderer.render(scene, camera); }
    Promise.resolve().then(init).then(render);
    new TeapotGeometry(1); new SVGLoader();
  `);
  assert.deepEqual(ok.escapes, []);
  assert.ok(ok.contracts.postprocessingSources.has(saoUrl));
  assert.equal(ok.contracts.has(teapotUrl), false);
  assert.equal(ok.contracts.has(svgUrl), false);

  for (const unsafe of [
    `const c = new EffectComposer(renderer); const s = new SMAAPass(); c.addPass(s);`,
    `const c = new EffectComposer(renderer); let p = null; c.insertPass(p, 0);`,
    `const c = new EffectComposer(renderer); let p = null; p = fakePass(); c.insertPass(p, 0);`,
    `const controls = new OrbitControls(camera, renderer.domElement); const g = new GUI(); controls.addEventListener('change', render); leak(g); g.onChange(render); function render() { renderer.render(scene, camera); }`,
    `const controls = new OrbitControls(camera, renderer.domElement); const l = new THREE.TextureLoader(); leak(l); l.load('a.jpg', render); controls.addEventListener('change', render); function render() { renderer.render(scene, camera); }`,
    `const controls = new OrbitControls(camera, renderer.domElement); const l = new THREE.TextureLoader(); leak(l.setPath('x/')); l.load('a.jpg', render); controls.addEventListener('change', render); function render() { renderer.render(scene, camera); }`,
    `const controls = new OrbitControls(camera, renderer.domElement); Promise.resolve = evil; controls.addEventListener('change', render); Promise.resolve().then(render); function render() { renderer.render(scene, camera); }`,
  ]) {
    assert.ok(runApp(unsafe, unsafe.includes('SMAAPass')).escapes.length > 0, unsafe);
  }
});

test('Wave-13/14 pure addons (OBB, USDLoader, SimplifyModifier, Capsule, PLY/STLExporter) admit verified hashes and reject tampering', () => {
  const upstream = new URL('../../upstream/three.js/', import.meta.url);
  const threeModule = new URL('build/three.module.js', upstream).href;
  const coreUrl = new URL('build/three.core.js', upstream).href;
  const entry = new URL('examples/wave13_pure_addons.js', upstream).href;
  const urls = [
    new URL('examples/jsm/controls/OrbitControls.js', upstream).href,
    new URL('examples/jsm/libs/fflate.module.js', upstream).href,
    new URL('examples/jsm/utils/BufferGeometryUtils.js', upstream).href,
    new URL('examples/jsm/math/OBB.js', upstream).href,
    new URL('examples/jsm/loaders/usd/USDAParser.js', upstream).href,
    new URL('examples/jsm/loaders/usd/USDCParser.js', upstream).href,
    new URL('examples/jsm/loaders/usd/USDComposer.js', upstream).href,
    new URL('examples/jsm/loaders/USDLoader.js', upstream).href,
    new URL('examples/jsm/libs/meshopt_simplifier.module.js', upstream).href,
    new URL('examples/jsm/modifiers/SimplifyModifier.js', upstream).href,
    new URL('examples/jsm/math/Capsule.js', upstream).href,
    new URL('examples/jsm/exporters/PLYExporter.js', upstream).href,
    new URL('examples/jsm/exporters/STLExporter.js', upstream).href,
  ];
  const [orbitUrl, , , obbUrl, usdaUrl, , , usdLoaderUrl, meshoptUrl, simplifyUrl, capsuleUrl, plyUrl, stlUrl] = urls;
  const baseModules = new Map();
  for (const id of [coreUrl, threeModule]) {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
    const reqs = ast.body.filter(n => n.source).map(n => ({
      specifier: n.source.value, resolved_id: new URL(n.source.value, id).href, module_type: 'javascript',
    }));
    baseModules.set(id, {id, content_hash: hash(code), static_imports: reqs, static_exports: [], dynamic_imports: []});
  }
  const loaded = urls.map(url => {
    const code = fs.readFileSync(new URL(url), 'utf8');
    const a = analyzeModuleAst(code, url);
    const reqs = a.staticImports.map(r => ({
      ...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, url).href, module_type: 'javascript',
    }));
    return {
      id: url, code,
      node: {
        id: url, module_type: 'javascript', content_hash: hash(code),
        static_imports: reqs, static_exports: a.staticExports, dynamic_imports: a.dynamicImports,
        renderer_construction_sites: a.renderer_construction_sites,
        routing_facts: a.routing_facts, routingFacts: a.routing_facts,
      },
    };
  });
  const buildContracts = (tamperUrl = null) => {
    const modules = new Map(structuredClone([...baseModules]));
    for (const item of loaded) {
      modules.set(item.id, item.id === tamperUrl
        ? {...structuredClone(item.node), content_hash: hash(item.code + '\n// tampered\n')}
        : structuredClone(item.node));
    }
    const code = `import * as THREE from 'three';
      import {OrbitControls} from '${orbitUrl}';
      import {OBB} from '${obbUrl}';
      import {USDLoader} from '${usdLoaderUrl}';
      import {SimplifyModifier} from '${simplifyUrl}';
      import {Capsule} from '${capsuleUrl}';
      import {PLYExporter} from '${plyUrl}';
      import {STLExporter} from '${stlUrl}';
      const renderer = new THREE.WebGLRenderer();
      const controls = new OrbitControls(camera, renderer.domElement);
      new OBB(); new USDLoader(); new SimplifyModifier(); new Capsule(); new PLYExporter(); new STLExporter();`;
    const first = analyzeModuleAst(code, entry);
    const reqs = first.staticImports.map(r => ({...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, entry).href, module_type: 'javascript'}));
    modules.set(entry, {id: entry, module_type: 'javascript', content_hash: hash(code),
      static_imports: reqs, static_exports: first.staticExports, dynamic_imports: first.dynamicImports,
      renderer_construction_sites: first.renderer_construction_sites,
      routing_facts: first.routing_facts, routingFacts: first.routing_facts});
    return verifiedRendererConsumerContracts(modules);
  };

  const clean = buildContracts();
  for (const u of [obbUrl, usdaUrl, usdLoaderUrl, meshoptUrl, simplifyUrl, capsuleUrl, plyUrl, stlUrl]) {
    assert.ok(clean.pureAddonSources.has(u), `expected pure addon ${u}`);
    assert.equal(clean.has(u), false, `pure addon ${u} must not receive caller reflection contract`);
  }
  const tamperUsda = buildContracts(usdaUrl);
  assert.equal(tamperUsda.pureAddonSources.has(usdaUrl), false);
  assert.equal(tamperUsda.pureAddonSources.has(usdLoaderUrl), false, 'tampered USDAParser must invalidate USDLoader');
  const tamperMeshopt = buildContracts(meshoptUrl);
  assert.equal(tamperMeshopt.pureAddonSources.has(meshoptUrl), false);
  assert.equal(tamperMeshopt.pureAddonSources.has(simplifyUrl), false, 'tampered meshopt_simplifier must invalidate SimplifyModifier');
  for (const u of [obbUrl, capsuleUrl, plyUrl, stlUrl]) {
    const tampered = buildContracts(u);
    assert.equal(tampered.pureAddonSources.has(u), false, `tampered ${u} must be rejected`);
  }
});

test('Wave-16 contracts: GLTFExporter, CSS2D/CSS3DRenderer DOM input, OrbitControls key events/cursorStyle, plain lil-gui controllers, and renderer.info.programs guard', () => {
  const upstream = new URL('../../upstream/three.js/', import.meta.url);
  const threeModule = new URL('build/three.module.js', upstream).href;
  const coreUrl = new URL('build/three.core.js', upstream).href;
  const orbitUrl = new URL('examples/jsm/controls/OrbitControls.js', upstream).href;
  const guiUrl = new URL('examples/jsm/libs/lil-gui.module.min.js', upstream).href;
  const composerUrl = new URL('examples/jsm/postprocessing/EffectComposer.js', upstream).href;
  const passUrl = new URL('examples/jsm/postprocessing/Pass.js', upstream).href;
  const shaderPassUrl = new URL('examples/jsm/postprocessing/ShaderPass.js', upstream).href;
  const copyShaderUrl = new URL('examples/jsm/shaders/CopyShader.js', upstream).href;
  const maskPassUrl = new URL('examples/jsm/postprocessing/MaskPass.js', upstream).href;
  const pixelPassUrl = new URL('examples/jsm/postprocessing/RenderPixelatedPass.js', upstream).href;
  const gltfExpUrl = new URL('examples/jsm/exporters/GLTFExporter.js', upstream).href;
  const css2dUrl = new URL('examples/jsm/renderers/CSS2DRenderer.js', upstream).href;
  const css3dUrl = new URL('examples/jsm/renderers/CSS3DRenderer.js', upstream).href;
  const entry = new URL('examples/wave16_contracts.js', upstream).href;
  const addonUrls = [orbitUrl, guiUrl, composerUrl, passUrl, shaderPassUrl, copyShaderUrl, maskPassUrl, pixelPassUrl, gltfExpUrl, css2dUrl, css3dUrl];
  const baseModules = new Map();
  for (const id of [coreUrl, threeModule]) {
    const code = fs.readFileSync(new URL(id), 'utf8');
    const ast = parse(code, {sourceType: 'module', ecmaVersion: 'latest'});
    const reqs = ast.body.filter(n => n.source).map(n => ({
      specifier: n.source.value, resolved_id: new URL(n.source.value, id).href, module_type: 'javascript',
    }));
    baseModules.set(id, {id, content_hash: hash(code), static_imports: reqs, static_exports: [], dynamic_imports: []});
  }
  const loaded = addonUrls.map(url => {
    const code = fs.readFileSync(new URL(url), 'utf8');
    const a = analyzeModuleAst(code, url);
    const reqs = a.staticImports.map(r => ({
      ...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, url).href, module_type: 'javascript',
    }));
    return {
      id: url, code,
      node: {
        id: url, module_type: 'javascript', content_hash: hash(code),
        static_imports: reqs, static_exports: a.staticExports, dynamic_imports: a.dynamicImports,
        renderer_construction_sites: a.renderer_construction_sites,
        routing_facts: a.routing_facts, routingFacts: a.routing_facts,
      },
    };
  });
  const runApp = (body, tamperUrl = null) => {
    const modules = new Map(structuredClone([...baseModules]));
    for (const item of loaded) {
      modules.set(item.id, item.id === tamperUrl
        ? {...structuredClone(item.node), content_hash: hash(item.code + '\n// tampered\n')}
        : structuredClone(item.node));
    }
    const code = `import * as THREE from 'three';
      import {OrbitControls} from '${orbitUrl}';
      import {GUI} from '${guiUrl}';
      import {EffectComposer} from '${composerUrl}';
      import {RenderPixelatedPass} from '${pixelPassUrl}';
      import {GLTFExporter} from '${gltfExpUrl}';
      import {CSS2DRenderer} from '${css2dUrl}';
      import {CSS3DRenderer} from '${css3dUrl}';
      const renderer = new THREE.WebGLRenderer();
      ${body}`;
    const first = analyzeModuleAst(code, entry);
    const reqs = first.staticImports.map(r => ({...r, resolved_id: r.specifier === 'three' ? threeModule : new URL(r.specifier, entry).href, module_type: 'javascript'}));
    modules.set(entry, {id: entry, module_type: 'javascript', content_hash: hash(code),
      static_imports: reqs, static_exports: first.staticExports, dynamic_imports: first.dynamicImports,
      renderer_construction_sites: first.renderer_construction_sites,
      routing_facts: first.routing_facts, routingFacts: first.routing_facts});
    const contracts = verifiedRendererConsumerContracts(modules);
    const second = analyzeModuleAst(code, entry, {}, contracts.get(entry));
    return {contracts, escapes: second.routing_facts.escapes};
  };

  const ok = runApp(`
    const labelRenderer = new CSS2DRenderer();
    labelRenderer.setSize(100, 100);
    document.body.appendChild(labelRenderer.domElement);
    const css3d = new CSS3DRenderer({ element: document.createElement('div') });
    const controls = new OrbitControls(camera, labelRenderer.domElement);
    const controls3 = new OrbitControls(camera, css3d.domElement);
    controls.listenToKeyEvents(window);
    controls.cursorStyle = 'grab';
    controls.stopListenToKeyEvents();
    const composer = new EffectComposer(renderer);
    const pixelPass = new RenderPixelatedPass(6, scene, camera);
    composer.addPass(pixelPass);
    const gui = new GUI();
    const params = { snapping: true, a: 1 };
    gui.add(pixelPass, 'normalEdgeStrength');
    gui.add(pixelPass, 'depthEdgeStrength');
    const snappingControl = gui.add(params, 'snapping').name('Snap');
    const snappingFolder = gui.addFolder('Snapping').close();
    snappingControl.onChange(enabled => snappingFolder.controllers.forEach(c => c.enable(enabled)));
    snappingFolder.add(params, 'a');
    new GLTFExporter();
    const info = renderer.info;
    void info.render.calls;
    void renderer.info.memory.geometries;
  `);
  assert.deepEqual(ok.escapes, []);
  for (const u of [gltfExpUrl, css2dUrl, css3dUrl]) {
    assert.ok(ok.contracts.pureAddonSources.has(u));
    assert.equal(ok.contracts.has(u), false);
    assert.equal(runApp(`new CSS2DRenderer();`, u).contracts.pureAddonSources.has(u), false, `tampered ${u} must be rejected`);
  }

  // Tampered CSS2DRenderer must reject CSS2DRenderer.domElement as controls input.
  assert.ok(runApp(`const lr = new CSS2DRenderer(); new OrbitControls(camera, lr.domElement);`, css2dUrl).escapes.length > 0);

  for (const unsafe of [
    // CSS2D/CSS3D escapes
    `const lr = new CSS2DRenderer(); leak(lr); new OrbitControls(camera, lr.domElement);`,
    `const lr = new CSS2DRenderer(); lr.domElement = evil; new OrbitControls(camera, lr.domElement);`,
    `export const lr = new CSS2DRenderer(); new OrbitControls(camera, lr.domElement);`,
    `const lr = new CSS2DRenderer({ element: evil }); new OrbitControls(camera, lr.domElement);`,
    `const lr = new CSS2DRenderer({ __proto__: { element: evil } }); new OrbitControls(camera, lr.domElement);`,
    `document.createElement = evil; const lr = new CSS2DRenderer(); new OrbitControls(camera, lr.domElement);`,
    // OrbitControls listenToKeyEvents escapes
    `const c = new OrbitControls(camera, renderer.domElement); c.listenToKeyEvents(evil);`,
    `const c = new OrbitControls(camera, renderer.domElement); window.addEventListener = evil; c.listenToKeyEvents(window);`,
    `const c = new OrbitControls(camera, renderer.domElement); c.listenToKeyEvents(...args);`,
    // Plain lil-gui controller & .controllers.forEach escapes
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); gui.add(p, 'normalEdgeStrength'); const ctrl = gui.add({x:1}, 'x'); leak(ctrl.parent);`,
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); gui.add(p, 'normalEdgeStrength'); const ctrl = gui.add({x:1}, 'x'); leak(ctrl);`,
    `const controls = new OrbitControls(camera, renderer.domElement); const gui = new GUI(); const ctrl = gui.add({x:1}, 'x'); leak(gui); controls.addEventListener('change', render); ctrl.onChange(render); function render() { renderer.render(scene, camera); }`,
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); const ctrl = gui.add(p, 'normalEdgeStrength'); ctrl.name('x');`,
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); gui.add(p, 'normalEdgeStrength'); const f = gui.addFolder('F'); f.controllers.forEach(c => leak(c.object));`,
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); gui.add(p, 'normalEdgeStrength'); const f = gui.addFolder('F'); f.controllers.forEach(c => leak(c.parent));`,
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); gui.add(p, 'normalEdgeStrength'); const f = gui.addFolder('F'); f.controllers.forEach(c => c.enable(c));`,
    `const composer = new EffectComposer(renderer); const p = new RenderPixelatedPass(6, scene, camera); composer.addPass(p); const gui = new GUI(); gui.add(p, 'normalEdgeStrength'); const f = gui.addFolder('F'); f.controllers.forEach(c => c.onChange(() => {}));`,
    // renderer.info.programs soundness guard (must route to exact WebGL backend)
    `void renderer.info.programs.length;`,
    `void renderer.info?.programs;`,
    `void renderer.info[dynamicKey];`,
    `const { programs } = renderer.info; void programs;`,
    `let p; ({ programs: p } = renderer.info); void p;`,
    `const info = renderer.info; void info.programs;`,
  ]) {
    assert.ok(runApp(unsafe).escapes.length > 0, unsafe);
  }
});
