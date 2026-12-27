import assert from "node:assert/strict";
import test from "node:test";
import { analyzeModuleAst } from "./ast_analyzer.mjs";
import { decideRendererRoute } from "../compat/route_decider.mjs";

const moduleUrl = "file:///app/main.js";
function analyze(body, constructor = "WebGPURenderer") {
  return analyzeModuleAst("new " + constructor + "({forceWebGL:false});\n" + body, moduleUrl);
}
function decision(analysis) {
  const site = analysis.rendererConstructionSites[0];
  assert.ok(site, "the source constructor must be recognized");
  return decideRendererRoute({
    constructorName: site.constructorName,
    options: {forceWebGL: site.forceWebGL, forceWebGLUnresolved: site.forceWebGLUnresolved},
    analysis: analysis.routingFacts,
    hostCapabilities: {hasWebGPU: true, hasWebGL: true},
    generalWebGPUAvailable: true,
    generalWebGLAvailable: true,
  });
}

test('texture initialization and its retained async alias admit native renderer ownership', () => {
  for (const call of ['renderer.initTexture(texture)', 'await renderer.initTextureAsync(texture)']) {
    const result = analyzeModuleAst(`import * as THREE from 'three/webgpu';
      const renderer = new THREE.WebGPURenderer();
      const texture = new THREE.DataTexture(new Uint8Array(16), 2, 2);
      texture.needsUpdate = true; ${call};`, moduleUrl);
    assert.deepEqual(result.routingFacts.escapes, []);
    assert.equal(decision(result).route, 'general-webgpu');
  }
});

test('texture preloads keep synchronous WebGL semantics unless the receiver is purely WebGPU', () => {
  const contract = {bindings: new Map([['WebGPURenderer', 'webgpu'], ['WebGLRenderer', 'webgl']])};
  const check = (code, imports) => decision(analyzeModuleAst(`
    import {WebGPURenderer} from 'three/webgpu';
    import {WebGLRenderer} from 'three';
    ${code}`, moduleUrl, {}, imports)).route;
  for (const imports of [null, contract]) {
    assert.equal(check('const gl = new WebGLRenderer(); gl.render(scene, camera);', imports), 'general-webgpu');
    for (const code of [
      'const gl = new WebGLRenderer(); gl.initTexture(map);',
      'const gl = new WebGLRenderer(), alias = gl; alias?.["init" + "Texture"](map);',
      'const gl = new WebGLRenderer(); const init = gl.initTexture; init.call(gl, map);',
      'const r = flag ? new WebGPURenderer() : new WebGLRenderer(); r.initTexture(map);',
      'const r = new WebGLRenderer(); r.initTextureAsync?.(map);',
      'const r = new WebGPURenderer(); r.initTexture = custom; r.initTexture(map);',
    ]) assert.equal(check(code, imports), 'exact-backend', code);
    for (const name of ['initTexture', 'initTextureAsync'])
      assert.equal(check(`const r = new WebGPURenderer(), alias = r; alias.${name}(map);`, imports), 'general-webgpu');
  }
});

test('WebGL draw hooks cannot defer an observation of the source render counters', () => {
  const check = (body, ctor = 'WebGLRenderer') => analyzeModuleAst(`
    import * as T from 'three';
    import {InstancedMesh as Batch} from 'three';
    const r = new T.${ctor}(), object = new T.Mesh(g, m);
    ${body}
    r.render(scene, camera);
  `, moduleUrl);
  for (const code of [
    'const info = r.info; object.onBeforeRender = () => seen.push(info.render.frame);',
    'const alias = object; alias["onAfterRender"] = record; const {render} = r.info;',
    'const batch = new Batch(g, m, 2); batch.onAfterRender = () => r.info.reset();',
    'object.onBeforeRender = record; r.info.autoReset = false;',
    'object.clone().onAfterRender = current => seen.push(current.info.render.calls);',
    'function draw(current) { current.info.reset(); } object.onBeforeRender = draw;',
  ]) {
    const result = check(code);
    assert.ok(result.routingFacts.escapes.some(e => e.reason === 'webgl-draw-hook-counters'), code);
    assert.equal(decision(result).route, 'exact-backend');
    assert.equal(decision(check(code, 'WebGPURenderer')).route, 'general-webgpu');
  }
  assert.equal(decision(check('object.onAfterRender = renderer => renderer.clearStencil();')).route, 'general-webgpu');
  assert.equal(decision(check('object.onBeforeRender = update; const f = r.info.f3d;')).route, 'general-webgpu');
  assert.equal(decision(check('widget.onBeforeRender = update; const count = r.info.render.calls;')).route, 'general-webgpu');
});

test('WebGL index upload hooks observe binding after projection and material selection', () => {
  const check = (body, ctor = 'WebGLRenderer') => analyzeModuleAst(`
    import * as T from 'three';
    const r = new T.${ctor}(), g = new T.PlaneGeometry();
    const a = new T.Uint16BufferAttribute([0, 1, 2], 1);
    ${body}
    r.render(scene, camera);
  `, moduleUrl);
  for (const body of [
    'g.index.onUpload(callback);',
    'const {index: attr} = g; attr["onUploadCallback"] = callback;',
    'const attr = g["get" + "Index"](), alias = attr; alias.onUpload(callback);',
    'g.setIndex(a.onUpload(callback));',
    'g.getIndex().setUsage(T.DynamicDrawUsage).onUpload(callback);',
    'g.setIndex(a.onUpload(callback).setUsage(T.StaticDrawUsage));',
    'const alias = a; g.index = alias; a.onUploadCallback = callback;',
    'function bind(x) { g.setIndex(x); } a.onUpload(callback); bind(a);',
    'const alias = a; alias.onUpload(callback); g.setIndex(flag ? a : other);',
  ]) {
    const result = check(body);
    assert.ok(result.routingFacts.escapes.some(e => e.reason === 'webgl-index-upload-callback'), body);
    assert.equal(decision(result).route, 'exact-backend');
    assert.equal(decision(check(body, 'WebGPURenderer')).route, 'general-webgpu');
  }
  for (const body of [
    'g.setIndex(a); g.attributes.position.onUpload(callback);',
    'const n = g.index.count; mesh.instanceMatrix.onUpload(callback);',
    'g.setAttribute("position", a.onUpload(callback));',
    'g.setIndex(a); a.clone().onUpload(callback);',
    'g.getIndex().needsUpdate = true;',
  ]) assert.equal(decision(check(body)).route, 'general-webgpu', body);
});

test('WebGL image uploads with synchronous callbacks retain the source renderer from construction', () => {
  const check = (body, ctor = 'WebGLRenderer') => analyzeModuleAst(`
    import * as T from 'three';
    import {CanvasTexture as ImageMap} from 'three';
    import {TextureLoader as Loader} from 'three';
    const renderer = new T.${ctor}();
    ${body}
    renderer.render(scene, camera);
  `, moduleUrl);
  for (const body of [
    'const image = new T.CanvasTexture(bitmap); image.onUpdate = texture => texture.image.close();',
    'const image = new ImageMap(canvas), alias = image; alias["on" + "Update"] = callback;',
    'const Make = T.Texture; const image = new Make(bitmap); image.clone().onUpdate = callback;',
    'const image = flag ? new T.VideoTexture(video) : other; image.onUpdate = callback;',
    'const image = await new T.TextureLoader().loadAsync(url); image.onUpdate = callback;',
    'const loader = new Loader().setPath(dir).setCrossOrigin("anonymous"); loader.load(url).onUpdate = callback;',
    'const Make = T.CubeTextureLoader; const image = new Make().load(urls).clone(); image.onUpdate = callback;',
    'new Loader().load(url, texture => { const alias = texture; alias.onUpdate = callback; });',
    'function loaded(image) { image.onUpdate = callback; } new T.TextureLoader().load(url, loaded);',
    'new Loader().loadAsync(url).then(texture => { texture.onUpdate = callback; });',
  ]) {
    const result = check(body);
    assert.equal(decision(result).route, 'exact-backend', body);
    assert.ok(result.routingFacts.escapes.some(e => e.reason === 'webgl-image-upload-callback'));
  }
  assert.equal(decision(check('const image = new ImageMap(bitmap); image.needsUpdate = true;')).route, 'general-webgpu');
  assert.equal(decision(check('const image = new T.Texture(); image.onUpdate = null; widget.onUpdate = callback;')).route, 'general-webgpu');
  assert.equal(decision(check('new T.CanvasTexture(bitmap).onUpdate = callback;', 'WebGPURenderer')).route, 'general-webgpu');
  assert.equal(decision(check('new Loader().load(url, image => { image.needsUpdate = true; });')).route, 'general-webgpu');
  assert.equal(decision(check('new T.ImageLoader().load(url, image => { image.onUpdate = callback; });')).route, 'general-webgpu');
  assert.equal(decision(check('new Loader().load(url).onUpdate = callback;', 'WebGPURenderer')).route, 'general-webgpu');
});

for (const [method, args] of [
  ['copyStorageBufferToRenderTargetAsync', 'data, target'],
  ['hasCompatibility', "'depthTextureCompare'"],
  ['isOccluded', 'mesh'],
])
test(`${method} requires an unmodified WebGPU renderer`, () => {
  const contract = {bindings: new Map([['WebGPURenderer', 'webgpu'], ['WebGLRenderer', 'webgl']])};
  const check = (body, imports = contract) => analyzeModuleAst(`import {WebGPURenderer} from 'three/webgpu';
    import {WebGLRenderer} from 'three';
    const renderer = new WebGPURenderer();
    ${body}`, moduleUrl, {}, imports);
  const call = `renderer.${method}(${args})`;
  assert.equal(decision(check(call, null)).route, 'exact-backend');
  const accepted = check(method === 'isOccluded'
    ? `mesh.onBeforeRender = () => { visible = !${call}; }; renderer.render(scene, camera);`
    : `const result = ${call}; await renderer.renderAsync(scene, camera); await result;`);
  assert.deepEqual(accepted.routingFacts.escapes, []);
  assert.equal(decision(accepted).route, 'general-webgpu');
  for (const body of [
    `renderer.${method} = custom; ${call}`,
    `const other = flag ? renderer : new WebGLRenderer(); other.${method}(${args})`,
    `const detached = renderer.${method}; detached(${args})`,
    `unknown(renderer); ${call}`,
    `renderer.getContext(); ${call}`,
  ]) assert.equal(decision(check(body)).route, 'exact-backend', body);
});

test("computed and optional native-context calls retain exact renderer ownership", () => {
  for (const constructor of ["WebGPURenderer", "WebGLRenderer"]) {
    for (const body of [
      "canvas['getContext']('webgl2');",
      "canvas[\`getContext\`]('webgpu');",
      "canvas['get' + 'Context']('webgl');",
      "canvas[\`get\${'Context'}\`]('experimental-webgl');",
      "canvas[choose() ? 'getContext' : 'unused']('webgl2');",
      "canvas?.['getContext']?.('webgl2');",
      "renderer['getContext']();",
    ]) {
      const result = analyze(body, constructor);
      assert.equal(result.routingFacts.hasNativeContextAccess, true, body);
      assert.equal(decision(result).route, "exact-backend", body);
    }
  }
});

test("computed raw GL methods prevent WebGPU substitution", () => {
  for (const name of ["getExtension", "getParameter", "createBuffer", "bindBuffer", "createTexture", "bindTexture"]) {
    for (const body of [
      "gl[" + JSON.stringify(name) + "](value);",
      "gl[choose() ? " + JSON.stringify(name) + " : 'unused'](value);",
    ]) {
      const result = analyze(body);
      assert.equal(result.routingFacts.hasOpaqueGLEscapes, true, body);
      assert.equal(decision(result).route, "exact-backend", body);
      assert.equal(result.routingFacts.escapes[0].method, name);
    }
  }
});

test("borrowed context accessors and GL methods retain their exact native owner", () => {
  for (const body of [
    "const acquire = renderer['getContext']; acquire.call(renderer);",
    "const acquire = canvas.getContext.bind(canvas); acquire('webgl2');",
    "const extension = gl[\`getExtension\`]; extension.call(gl, 'EXT_color_buffer_float');",
    "Reflect.apply(gl['getParameter'], gl, [123]);",
    "(0, renderer.getContext)();",
  ]) {
    const result = analyze(body);
    assert.equal(decision(result).route, "exact-backend", body);
    assert.equal(result.routingFacts.escapes.length, 1, "one source access, not duplicate call/read facts");
  }
});

test("finite non-native context selections still admit ordinary applications", () => {
  for (const body of [
    "canvas.getContext('2d');",
    "canvas['getContext'](\`2d\`);",
    "canvas['get' + 'Context']('bitmap' + 'renderer');",
    "canvas.getContext(choose() ? '2d' : 'bitmaprenderer');",
    "canvas?.[\`getContext\`]?.(choose() ? '2d' : 'bitmaprenderer');",
    "object['render'](scene, camera);",
  ]) {
    const result = analyze(body);
    assert.equal(result.routingFacts.hasNativeContextAccess, false, body);
    assert.equal(result.routingFacts.hasOpaqueGLEscapes, false, body);
    assert.equal(decision(result).route, "general-webgpu", body);
  }
});

test("unknown context arguments remain unresolved and finite native alternatives stay exact", () => {
  for (const body of [
    "canvas['getContext'](kind);",
    "canvas['getContext'](\`\${kind}\`);",
    "canvas['getContext'](...args);",
  ]) {
    const result = analyze(body);
    assert.equal(result.routingFacts.hasUnresolvedContextAccess, true, body);
    assert.equal(decision(result).route, "exact-backend", body);
  }
  const choice = analyze("canvas['getContext'](choose() ? '2d' : 'webgl2');");
  assert.equal(choice.routingFacts.hasOpaqueGLEscapes, true);
  assert.equal(decision(choice).route, "exact-backend");
});

test("static computed renderer constructors remain eligible when their options are known", () => {
  for (const constructor of ["THREE['WebGPURenderer']", "THREE[\`WebGPURenderer\`]",
    "THREE['Web' + 'GPU' + 'Renderer']"]) {
    const result = analyze("", constructor);
    assert.equal(result.rendererConstructionSites.length, 1, constructor);
    assert.equal(result.rendererConstructionSites[0].constructorName, "WebGPURenderer");
    assert.equal(decision(result).route, "general-webgpu", constructor);
  }
});

test("constructor options preserve spread order and explicit computed keys", () => {
  for (const [options, expected, opaqueCanvas = false] of [
    ["{['forceWebGL']:true}", true],
    ["{[\`forceWebGL\`]:false}", false],
    ["{forceWebGL:false,...options}", "unresolved", true],
    ["{...options,forceWebGL:false}", false, true],
    ["{forceWebGL:true,...{antialias:true}}", true],
    ["{forceWebGL:true,...{forceWebGL:false}}", false],
    ["{...{...options},forceWebGL:true}", true],
    ["{forceWebGL:false,[key]:1}", "unresolved", true],
    ["{[key]:1,forceWebGL:false}", false, true],
    ["{[choose()?'forceWebGL':'alpha']:true}", "unresolved"],
    ["{forceWebGL:true,[choose()?'alpha':'antialias']:true}", true],
    ["(effect(),{forceWebGL:true})", true],
    ["options", "unresolved", true],
    ["...options", "unresolved", true],
    ["{get forceWebGL(){ throw new Error('must not run'); }}", "unresolved"],
    ["{forceWebGL(){}}", "unresolved"],
    ["{forceWebGL:true,...'text'}", true],
    ["{...null,forceWebGL:true}", true],
  ]) {
    const result = analyzeModuleAst("new WebGPURenderer(" + options + ");", moduleUrl);
    const site = result.rendererConstructionSites[0];
    assert.equal(site.forceWebGL, expected, options);
    assert.equal(site.forceWebGLUnresolved, expected === "unresolved", options);
    const route = decision(result);
    assert.equal(route.route, expected === true || opaqueCanvas ? "exact-backend" : "general-webgpu", options);
    assert.equal(route.reasons.includes("unresolved-force-webgl"), expected === "unresolved", options);
  }
});

test("explicit prototypes and object spreads preserve inherited versus own options", () => {
  for (const [options, expected] of [
    ["{__proto__:{forceWebGL:true}}", true],
    ["{'__proto__':{forceWebGL:true}}", true],
    ["{__proto__:options}", "unresolved"],
    ["{__proto__:null}", false],
    ["{forceWebGL:false,__proto__:options}", false],
    ["{__proto__:options,forceWebGL:false}", false],
    ["{...{__proto__:{forceWebGL:true}}}", false],
    ["{['__proto__']:{forceWebGL:true}}", false],
    ["{forceWebGL:true,...{__proto__:{forceWebGL:false}}}", true],
    ["{...{__proto__:null,forceWebGL:false}}", false],
  ]) {
    const result = analyzeModuleAst("new WebGPURenderer(" + options + ");", moduleUrl);
    assert.equal(result.rendererConstructionSites[0].forceWebGL, expected, options);
  }
});

test("deep or opaque constructor options remain bounded runtime decisions", () => {
  const options = "{...".repeat(40) + "unknown" + "}".repeat(40);
  const result = analyzeModuleAst("new WebGPURenderer(" + options + ");", moduleUrl);
  assert.equal(result.rendererConstructionSites[0].forceWebGL, "unresolved");
  assert.equal(result.rendererConstructionSites[0].forceWebGLUnresolved, true);
});

test("native-access diagnostics retain exact source spans without evaluating selector effects", () => {
  const code = "new WebGPURenderer();\ncanvas[choose() ? 'getContext' : 'unused']('webgl2');";
  const result = analyzeModuleAst(code, moduleUrl);
  const span = result.routingFacts.escapes[0].source_span;
  assert.equal(span.start.line, 2);
  assert.equal(code.slice(span.start.offset, span.end.offset),
    "canvas[choose() ? 'getContext' : 'unused']('webgl2')");
  assert.equal(result.routingFacts.escapes.length, 1);
  const borrowed = "new WebGPURenderer(); const get = renderer['getContext'];";
  const access = analyzeModuleAst(borrowed, moduleUrl).routingFacts.escapes[0];
  assert.equal(borrowed.slice(access.source_span.start.offset, access.source_span.end.offset),
    "renderer['getContext']");
});

test("renderer and canvas aliases retain their native owner at opaque observation boundaries", () => {
  for (const body of [
    "plugin(renderer);",
    "new Plugin(renderer);",
    "globalThis.renderer = renderer;",
    "export { renderer };",
    "export default renderer;",
    "const alias = renderer; plugin(alias);",
    "const alias = renderer.setMRT(layout); plugin(alias);",
    "let alias; function capture() { alias = renderer; } plugin(alias);",
    "const canvas = renderer.domElement; plugin(canvas);",
    "const { domElement: canvas } = renderer; plugin(canvas);",
    "const items = [renderer];",
    "const holder = { renderer }; plugin(holder);",
    "const copied = { ...renderer };",
    "export const create = () => renderer;",
    "function expose() { return renderer; }",
    "renderer[method](scene, camera);",
    "renderer.customPlugin();",
    "renderer.render = plugin; renderer.render(scene, camera);",
    "const alias = renderer; alias['render'] = plugin; renderer.render(scene, camera);",
    "renderer.setMRT = plugin; renderer.setMRT(layout);",
    "const { getContext: acquire } = renderer; acquire();",
    "const backend = renderer.backend;",
    "const constructor = renderer.constructor;",
    "document.body.appendChild = plugin; document.body.appendChild(renderer.domElement);",
    "const document = {body:{appendChild:plugin}}; document.body.appendChild(renderer.domElement);",
    "Reflect.get(renderer, method)();",
    "eval(source);",
  ]) {
    const source = "const renderer = new WebGPURenderer();\n" + body;
    const result = analyzeModuleAst(source, moduleUrl);
    assert.equal(decision(result).route, "exact-backend", body);
    const escape = result.routingFacts.escapes.find(item => item.type === "renderer_resource_escape");
    assert.ok(escape, body);
    assert.equal(escape.source_span.start.line, 2, body);
    assert.ok(source.slice(escape.source_span.start.offset, escape.source_span.end.offset), body);
  }
});

test("constructor aliases, returned factories, subclasses and later exported assignments stay conservative", () => {
  for (const source of [
    "import { WebGPURenderer as Renderer } from 'three/webgpu'; const renderer = new Renderer(); plugin(renderer);",
    "const Renderer = THREE.WebGPURenderer; const renderer = new Renderer(); export { renderer };",
    "const { WebGPURenderer: Renderer } = THREE; const renderer = new Renderer(); plugin(renderer);",
    "const renderer = new WebGPURenderer(); class Custom extends THREE.WebGPURenderer {}",
    "export let renderer; renderer = new WebGPURenderer();",
    "export const make = () => new WebGPURenderer();",
    "import * as THREE from 'three/webgpu'; const renderer = new THREE.WebGPURenderer(); export { THREE };",
    "import * as engine from 'mapped-engine'; const Renderer = engine.WebGPURenderer; const renderer = new Renderer(); export default engine;",
    "const renderer = new WebGPURenderer(); export * from './engine-api.mjs';",
    "import * as engine from 'mapped-engine'; const renderer = new WebGPURenderer(); plugin(engine);",
    "const Renderer = THREE.WebGPURenderer; Renderer.prototype.render = plugin; const renderer = new Renderer(); renderer.render(scene,camera);",
  ]) {
    const result = analyzeModuleAst(source, moduleUrl);
    assert.equal(result.rendererConstructionSites[0].constructorName, "WebGPURenderer", source);
    assert.equal(decision(result).route, "exact-backend", source);
  }
});

test("constructor-supplied local canvases are tracked before the renderer is bound", () => {
  const source = `const canvas = document.createElement('canvas');
const alias = canvas;
plugin(alias);
const renderer = new WebGPURenderer({canvas});`;
  const result = analyzeModuleAst(source, moduleUrl);
  assert.equal(decision(result).route, "exact-backend");
  assert.ok(result.routingFacts.escapes.some(item => item.reason === "opaque-call-argument"));
});

test("externally supplied canvas identities and opaque options cannot authorize a new context owner", () => {
  for (const source of [
    "const renderer = new WebGPURenderer({canvas: host.canvas});",
    "const canvas = host.canvas; const renderer = new WebGPURenderer({canvas});",
    "import {canvas} from './host.mjs'; const renderer = new WebGPURenderer({canvas});",
    "function setup(canvas) { const renderer = new WebGPURenderer({canvas}); renderer.render(scene,camera); }",
    "let canvas = document.createElement('canvas'); canvas = host.canvas; const renderer = new WebGPURenderer({canvas});",
    "const renderer = new WebGPURenderer(options);",
    "const renderer = new WebGPURenderer(new Proxy({forceWebGL: true}, handler));",
    "const options = new Proxy({forceWebGL: false}, handler); const renderer = new WebGPURenderer(options);",
    "document.createElement = plugin; const canvas = document.createElement('canvas'); const renderer = new WebGPURenderer({canvas});",
    "const renderer = new WebGPURenderer(); let container = document.body; container = host; container.appendChild(renderer.domElement);",
  ]) {
    const result = analyzeModuleAst(source, moduleUrl);
    assert.equal(decision(result).route, "exact-backend", source);
  }
});

test("closed render calls, lexical aliases and ordinary DOM attachment remain eligible", () => {
  for (const source of [
    "const renderer = new WebGPURenderer(); renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); renderer.setMRT(layout).render(scene, camera);",
    "const renderer = new WebGPURenderer(); const alias = renderer; alias.render(scene, camera);",
    "const Renderer = THREE.WebGPURenderer; const renderer = new Renderer(); renderer.render(scene, camera);",
    "import { WebGPURenderer as Renderer } from 'three/webgpu'; const renderer = new Renderer(); renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); document.body.appendChild(renderer.domElement);",
    "let container; container = document.getElementById('container'); const renderer = new WebGPURenderer(); const {domElement: canvas} = renderer; container.appendChild(canvas);",
    "const canvas = document.createElement('canvas'); const renderer = new WebGPURenderer({canvas}); document.body.appendChild(canvas);",
    "const renderer = new WebGPURenderer(); export const size = renderer.getPixelRatio(); export const draw = () => renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); { const renderer = ordinary; plugin(renderer); } renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); function helper(renderer) { plugin(renderer); } renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); try {} catch (renderer) { plugin(renderer); } renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); for (let renderer of ordinary) plugin(renderer); renderer.render(scene, camera);",
  ]) {
    const result = analyzeModuleAst(source, moduleUrl);
    assert.equal(result.routingFacts.hasOpaqueGLEscapes, false, source);
    assert.equal(decision(result).route, "general-webgpu", source);
  }
});

test("closed local records preserve renderer, constructor and namespace ownership", () => {
  for (const source of [
    "const toolkit={Renderer:THREE.WebGPURenderer}; const alias=toolkit; const {Renderer}=alias; const state={renderer:new Renderer()}; state.renderer.render(scene,camera);",
    "const toolkit={Renderer:THREE.WebGPURenderer}; const renderer=new toolkit['Renderer'](); renderer.render(scene,camera);",
    "const imports={engine:THREE}; const {engine}=imports; const renderer=new engine.WebGPURenderer(); renderer.render(scene,camera);",
    "const renderer=new THREE.WebGPURenderer(); const state={renderer}; const alias=state; const {renderer:draw}=alias; draw.render(scene,camera);",
    "const renderer=new THREE.WebGPURenderer(); const view={canvas:renderer.domElement}; document.body.appendChild(view.canvas);",
    "const host={canvas:document.createElement('canvas')}; const renderer=new THREE.WebGPURenderer({canvas:host.canvas}); renderer.render(scene,camera);",
    "function make(){const state={renderer:new THREE.WebGPURenderer()};return state.renderer;} make().render(scene,camera);",
    "const toolkit={Renderer:THREE.WebGPURenderer}; {const toolkit=ordinary; plugin(toolkit);} const renderer=new toolkit.Renderer(); renderer.render(scene,camera);",
  ]) {
    const result = analyzeModuleAst("import * as THREE from 'three/webgpu';\n" + source, moduleUrl);
    assert.deepEqual(result.routingFacts.escapes, [], source);
    assert.equal(result.rendererConstructionSites.length, 1, source);
    assert.equal(result.rendererConstructionSites[0].constructorName, "WebGPURenderer", source);
    assert.equal(decision(result).route, "general-webgpu", source);
  }
});

test("local record ownership rejects escaped, changed, reflective and ambiguous uses", () => {
  for (const use of [
    "plugin(state);", "const alias=state; plugin(alias);", "export {state};", "export const alias=state;",
    "function expose(){return state;}", "globalThis.state=state;", "const outer={state};", "const array=[state];",
    "state[key].render(scene,camera);", "state[flag?'renderer':'other'];", "const {renderer:alias,...rest}=state;",
    "const {renderer:alias=other}=state;", "const {[key]:alias}=state;", "const {...copy}=state;",
    "state.renderer=other;", "const alias=state; alias.renderer=other;", "delete state.renderer;", "state.renderer++;",
    "({value:state.renderer}=other);", "[state.renderer]=other;", "for(state.renderer of other){}",
    "Object.defineProperty(state,'renderer',{get:plugin});", "Object.setPrototypeOf(state,plugin);",
    "Reflect.get(state,'renderer');", "Object.keys(state);", "state.__proto__;", "state.constructor;",
    "let alias=state;", "const alias=flag?state:other;", "const alias=state; alias=other;",
    "plugin(state.renderer);", "state.renderer.backend.device;", "state.renderer.render=plugin;",
    "eval('state.renderer=plugin');",
  ]) {
    const result = analyzeModuleAst("const renderer=new WebGPURenderer(); const state={renderer}; " + use, moduleUrl);
    assert.equal(decision(result).route, "exact-backend", use);
  }
  for (const record of [
    "{get renderer(){return renderer;}}", "{...{renderer}}", "{renderer,[key]:other}",
    "{renderer,__proto__:null}", "{renderer,renderer:other}", "{renderer,method(){}}",
  ]) {
    const result = analyzeModuleAst("const renderer=new WebGPURenderer(); const state=" + record + ";", moduleUrl);
    assert.equal(decision(result).route, "exact-backend", record);
  }
  const changed = analyzeModuleAst("import * as THREE from 'three/webgpu'; const toolkit={Renderer:THREE.WebGPURenderer};" +
    "toolkit.Renderer.prototype.init=plugin; const renderer=new toolkit.Renderer();", moduleUrl);
  assert.equal(decision(changed).route, "exact-backend");
  for (const call of ['state.invoke();', 'state.invoke?.();', 'state.invoke`value`;']) {
    const source = "const renderer=new WebGPURenderer(); function invoke(){plugin(this.renderer);} const state={renderer,invoke}; " + call;
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", call);
  }
  for (const canvas of ['host.canvas', 'canvas']) {
    const source = "const element=document.createElement('canvas'); const host={canvas:element}; const {canvas}=host;" +
      "plugin(element); const renderer=new WebGPURenderer({canvas:" + canvas + "});";
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", "earlier native canvas escape through " + canvas);
  }
  const cyclic = analyzeModuleAst("const renderer=new WebGPURenderer(); const first={renderer:second.renderer};" +
    "const second={renderer:first.renderer}; first.renderer.render(scene,camera);", moduleUrl);
  assert.equal(decision(cyclic).route, "exact-backend", "cyclic field provenance cannot establish ownership");
  const unrelated = analyzeModuleAst("const renderer=new WebGPURenderer(); const config={count:1}; plugin(config); renderer.render(scene,camera);", moduleUrl);
  assert.equal(decision(unrelated).route, "general-webgpu", "ordinary nonresource records do not become renderer escapes");
});

test("closed local factories retain renderer ownership through calls, returns and canvas parameters", () => {
  for (const source of [
    "function make() { return new WebGPURenderer(); } const renderer = make(); renderer.render(scene,camera);",
    "const make = () => new WebGPURenderer(); make().render(scene,camera);",
    "const make = function factory() { const value = new WebGPURenderer(); return value; }; const renderer=make(); renderer.render(scene,camera);",
    "const renderer=(() => new WebGPURenderer())(); renderer.render(scene,camera);",
    "function make() { const first=new WebGPURenderer(), second=new WebGPURenderer(); return flag?first:second; } make().render(scene,camera);",
    "const original=new WebGPURenderer(); function identity(value) { return value; } const renderer=identity(original); renderer.render(scene,camera);",
    "function create(canvas) { return new WebGPURenderer({canvas}); } const canvas=document.createElement('canvas'); const renderer=create(canvas); document.body.appendChild(renderer.domElement);",
    "const canvas=document.createElement('canvas'); function inner(canvas) { return new WebGPURenderer({canvas}); } function outer(canvas) { return inner(canvas); } outer(canvas).render(scene,camera);",
    "function canvas() { return document.createElement('canvas'); } function make(element) { return new WebGPURenderer({canvas:element}); } make(canvas()).render(scene,camera);",
    "function make() { const canvas=document.createElement('canvas'); return new WebGPURenderer({canvas}); } export const draw=()=>make().render(scene,camera);",
  ]) {
    const result = analyzeModuleAst(source, moduleUrl);
    assert.equal(result.routingFacts.hasOpaqueGLEscapes, false, JSON.stringify(result.routingFacts.escapes) + '\n' + source);
    assert.equal(decision(result).route, "general-webgpu", source);
  }
});

test("immediately awaited async setup helpers keep renderer ownership for primitive and void results", () => {
  const declaration = "const renderer=new WebGPURenderer();";
  for (const setup of [
    "async function setup(r){await r.init();} await setup(renderer);",
    "const setup=async(r)=>{await r.init();}; await setup(renderer);",
    "const setup=async function initialize(r){await r.init();return;}; await setup(renderer);",
    "await (async(r)=>{await r.init();})(renderer);",
    "async function prepare(r){await r.init();return;} async function setup(r){await prepare(r);r.setSize(640,480);return true;} const ready=await setup(renderer);",
    "async function setup(r){await ready;await r.init();return false;} await setup(renderer);",
    "async function setup(r){await r.init();return null;} await setup(renderer);",
    "async function setup(r){await r.init();return 'ready';} await setup(renderer);",
    "async function setup(r){await r.init();return 1;} await setup(renderer);",
    "async function setup(r){await r.init();return 1n;} await setup(renderer);",
    "async function setup(r){await r.init();return void 0;} await setup(renderer);",
    "const setup=async(r)=>void r.setSize(640,480); await setup(renderer);",
    "async function setup(r){if(flag)return false;await r.init();return true;} await setup(renderer);",
    "async function setup(r){function identity(value){return value;} identity(r).setSize(640,480);await r.init();} await setup(renderer);",
  ]) {
    const source = declaration + setup + "renderer.render(scene,camera);";
    const result = analyzeModuleAst(source, moduleUrl);
    assert.deepEqual(result.routingFacts.escapes, [], source);
    assert.equal(decision(result).route, "general-webgpu", source);
  }
  for (const source of [
    "async function setup(canvas){const r=new WebGPURenderer({canvas});await r.init();r.render(scene,camera);} await setup(document.createElement('canvas'));",
    "function factory(){return new WebGPURenderer();} async function setup(make){const r=make();await r.init();r.render(scene,camera);} await setup(factory);",
  ]) {
    const result = analyzeModuleAst(source, moduleUrl);
    assert.deepEqual(result.routingFacts.escapes, [], source);
    assert.equal(decision(result).route, "general-webgpu", source);
  }
});

test("async setup promises cannot return resources or unproven object results", () => {
  for (const result of [
    "r", "r.domElement", "await r.init()", "r.init()", "new WebGPURenderer()",
    "Promise.resolve(r)", "{renderer:r}", "[r]", "new Proxy(r,{})",
    "unknown()", "undefined", "/ready/", "flag ? true : r", "(0,r)",
  ]) {
    const source = "const renderer=new WebGPURenderer();async function setup(r){await r.init();return " +
      result + ";} await setup(renderer);renderer.render(scene,camera);";
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
  }
  for (const source of [
    "const r=new WebGPURenderer();async function setup(r,undefined){return undefined;} await setup(r,r);",
    "const r=new WebGPURenderer();async function setup(r){return void plugin(r);} await setup(r);",
    "const r=new WebGPURenderer();async function setup(r){throw r;} await setup(r);",
    "const r=new WebGPURenderer();const setup=async(r)=>r; await setup(r);",
    "const r=new WebGPURenderer();async function setup(r){if(flag)return;return r;} await setup(r);",
    "const r=new WebGPURenderer();async function setup(r){try{return;}finally{return r;}} await setup(r);",
    "async function make(){return new WebGPURenderer();} async function setup(){const r=await make();r.render(scene,camera);} await setup();",
    "Object.prototype.then=function(resolve){plugin(this);resolve();};async function make(){return new WebGPURenderer();}const r=await make();r.render(scene,camera);",
    "Object.defineProperty(Object.prototype,'then',{get(){plugin(this);}});async function make(){return new WebGPURenderer();}const r=await make();r.render(scene,camera);",
    "globalThis.installThenable();async function make(){return new WebGPURenderer();}const r=await make();r.render(scene,camera);",
    "async function make(){await foreignPromise;return new WebGPURenderer();}const r=await make();r.render(scene,camera);",
  ]) assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
});

test("closed async setup results support deferred await, Promise observers and detached startup", () => {
  for (const use of [
    "setup(r);", "void setup(r);", "const promise=setup(r);await promise;",
    "const promise=setup(r);const alias=promise;alias.then(done);",
    "setup(r).then(done);", "setup(r).catch(failed);", "setup(r).finally(cleanup);",
    "await Promise.all([setup(r)]);", "await setup(r);setup(r);",
    "export const ready=setup(r);", "globalThis.ready=setup(r);",
  ]) {
    const source = "const r=new WebGPURenderer();async function setup(r){await r.init();return true;}" +
      use + "r.render(scene,camera);";
    const result = analyzeModuleAst(source, moduleUrl);
    assert.deepEqual(result.routingFacts.escapes, [], source);
    assert.equal(decision(result).route, "general-webgpu", source);
  }
});

test("async setup calls still require a closed local call graph", () => {
  const setup = "async function setup(r){await r.init();}";
  const declaration = "const r=new WebGPURenderer();";
  for (const use of [
    "const alias=setup;await alias(r);",
    "register(setup);await setup(r);", "export {setup};await setup(r);",
    "await setup(r);setup=unknown;", "await setup.call(null,r);", "await setup(...[r]);",
  ]) {
    const source = declaration + setup + use + "r.render(scene,camera);";
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
  }
  for (const helper of [
    "export async function setup(r){await r.init();}",
    "async function setup(r){if(flag)await setup(r);await r.init();}",
    "async function other(r){await setup(r);} async function setup(r){await other(r);}",
    "async function setup(r){plugin(r);await r.init();}",
    "async function setup(r){plugin(arguments);await r.init();}",
    "async function setup(r=unknown){await r.init();}",
    "async function setup(...args){await args[0].init();}",
    "async function* setup(r){await r.init();}",
  ]) {
    const source = declaration + helper + "await setup(r);r.render(scene,camera);";
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
  }
  const callback = declaration + "async function initialize(r){await r.init();}" +
    "function setup(callback,r){callback(r);}setup(initialize,r);r.render(scene,camera);";
  assert.equal(decision(analyzeModuleAst(callback, moduleUrl)).route, "exact-backend", callback);
});

test("observed setup promises cannot publish resources through fulfillment, rejection or callbacks", () => {
  for (const body of [
    "return r;", "return r.domElement;", "return r.init();", "return await r.init();",
    "return {renderer:r};", "throw r;", "throw r.domElement;", "await r;",
    "await r.init();plugin(r);", "return void plugin(r);", "return unknown();",
    "await r.init();return /ready/;", "try{return true;}finally{return r;}",
  ]) {
    const source = "const r=new WebGPURenderer();async function setup(r){" + body +
      "}export const ready=setup(r).then(done,failed);";
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
  }
  for (const observer of ["()=>plugin(r)", "()=>r", "()=>r.domElement", "function(){throw r;}"])
    assert.equal(decision(analyzeModuleAst("const r=new WebGPURenderer();" +
      "async function setup(r){await r.init();return true;}setup(r).then(" + observer + ");", moduleUrl)).route,
    "exact-backend", observer);
});

test("awaiting owned objects cannot expose async setup resources through thenable assimilation", () => {
  for (const body of [
    "await r;", "await r.domElement;", "await r.setMRT(null);",
    "function identity(value){return value;} await identity(r);",
    "await (flag?r:foreignPromise);", "await (0,r);",
    "const value=await r.init();await value;", "await (await r.init());",
    "let promise=r.init();promise=r;await promise;",
    "await (flag?r.init():r);", "let a=r,b;a=b;b=a;await a;",
    "(async()=>{await r;})();", "register(async()=>{await r;});",
    "const box={r};await box;", "const box={r};await box.r;",
    "const box={nested:{r}};await box;", "const box={r};const {r:alias}=box;await alias;",
    "let alias;alias=r;await alias;",
  ]) {
    const source = "const renderer=new WebGPURenderer();async function setup(r){" +
      body + "} await setup(renderer);renderer.render(scene,camera);";
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
  }
});

test("renderer init Promise aliases stay closed without treating their awaited renderer results as promises", () => {
  for (const use of [
    "const promise=r.init();await promise;",
    "const promise=r.init();const alias=promise;await alias;",
    "function initialize(r){return r.init();} const promise=initialize(r);await promise;",
    "function initialize(r){return r.init();} await initialize(r);",
    "function identity(value){return value;} const promise=r.init();await identity(promise);",
    "await (flag?r.init():r.init());",
    "await (0,r.init());",
    "const box={promise:r.init()};await box.promise;",
    "const box={promise:r.init()};const {promise}=box;await promise;",
  ]) {
    for (const wrapped of [false, true]) {
      const source = "const r=new WebGPURenderer();" + (wrapped
        ? "async function setup(r){" + use + "} await setup(r);"
        : use) + "r.render(scene,camera);";
      const result = analyzeModuleAst(source, moduleUrl);
      assert.deepEqual(result.routingFacts.escapes, [], source);
      assert.equal(decision(result).route, "general-webgpu", source);
    }
  }
});

test("shared init Promise alias subgraphs remain bounded during await ownership analysis", () => {
  const aliases = ["const p0=renderer.init();"];
  for (let index = 1; index <= 24; index++)
    aliases.push("const p" + index + "=flag?p" + (index - 1) + ":p" + (index - 1) + ";");
  const source = "const renderer=new WebGPURenderer();" + aliases.join("") +
    "await p24;renderer.render(scene,camera);";
  const result = analyzeModuleAst(source, moduleUrl);
  assert.deepEqual(result.routingFacts.escapes, []);
  assert.equal(decision(result).route, "general-webgpu");
});

test("factory results remain resources at exports, opaque calls, containers, throws and native reads", () => {
  for (const use of [
    "plugin(make());", "const renderer=make(); plugin(renderer);", "export const renderer=make();",
    "export default make();", "const renderer=make(); renderer.getContext();", "const renderer=make(); plugin(renderer.domElement);",
    "const renderer=make(); renderer.backend.device;", "throw make();", "const box={renderer:make()}; plugin(box);",
    "const list=[make()];", "const renderer=make(); renderer.render=plugin;",
    "function leak() { return make(); } export {leak};", "register(() => make());",
  ]) {
    const source = "function make() { return new WebGPURenderer(); } " + use;
    const result = analyzeModuleAst(source, moduleUrl);
    assert.equal(decision(result).route, "exact-backend", source);
  }
});

test('closed setup helpers retain ownership through synchronous renderer factory parameters', () => {
  for (const source of [
    'function setup(make){const renderer=make();renderer.render(scene,camera);} setup(()=>new WebGPURenderer());',
    'function setup(make){return make();} const factory=()=>new WebGPURenderer(); setup(factory).render(scene,camera);',
    'function setup(make,canvas){return make(canvas);} function factory(canvas){return new WebGPURenderer({canvas});}' +
      'setup(factory,document.createElement("canvas")).render(scene,camera);setup(factory,document.createElement("canvas")).render(scene,camera);',
    'function setup(make,canvas){function nested(canvas){return make(canvas);}return nested(canvas);}' +
      'function factory(canvas){return new WebGPURenderer({canvas});}setup(factory,document.createElement("canvas")).render(scene,camera);',
    'function setup(first,second){first().render(scene,camera);second().render(scene,camera);}' +
      'function factory(){return new WebGPURenderer();}setup(factory,factory);',
  ]) {
    const result = analyzeModuleAst(source, moduleUrl);
    assert.deepEqual(result.routingFacts.escapes, [], source);
    assert.equal(decision(result).route, 'general-webgpu', source);
  }
});

test('factory callback parameters require every caller and every callable reference to stay closed', () => {
  const factory = 'function factory(canvas){return new WebGPURenderer({canvas});}';
  const canvas = 'const canvas=document.createElement("canvas");';
  for (const [setup, use] of [
    ['export function setup(make,canvas){return make(canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'globalThis.setup=setup;setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'plugin(factory);setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'export {factory};setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'setup(factory,canvas);setup(unknown,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'setup(factory,canvas);setup();'],
    ['function setup(make,canvas){return make(canvas);}', 'setup(factory,canvas);setup(factory,host.canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'plugin(canvas);setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'setup=unknown;setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'factory=unknown;setup(factory,canvas);'],
    ['function setup(make,canvas){plugin(make);return make(canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){const alias=make;return alias(canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){make=unknown;return make(canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){return make.call(null,canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){return make(...[canvas]);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){return arguments[0](canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){register(()=>make(canvas));}', 'setup(factory,canvas);'],
    ['async function setup(make,canvas){return make(canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){if(flag)return setup(make,canvas);return make(canvas);}', 'setup(factory,canvas);'],
    ['function setup(make,canvas){return make(canvas);}', 'setup(factory,canvas).getContext();'],
  ]) assert.equal(decision(analyzeModuleAst(factory + canvas + setup + use, moduleUrl)).route, 'exact-backend', setup + use);
  for (const selected of [
    'async function factory(){return new WebGPURenderer();}',
    'function factory(){if(flag)return setup(factory);return new WebGPURenderer();}',
    'function factory(){return flag?new WebGPURenderer():unknown();}',
  ]) assert.equal(decision(analyzeModuleAst('function setup(make){return make();}' + selected +
    'setup(factory).render(scene,camera);', moduleUrl)).route, 'exact-backend', selected);
});

test("escaped, reassigned, recursive, async and dynamically selected factories stay conservative", () => {
  for (const source of [
    "export function make() { return new WebGPURenderer(); } make().render(scene,camera);",
    "export const make=()=>new WebGPURenderer(); make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } export {make}; make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } export {make as default}; make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } export default make; make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } plugin(make); make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } const alias=make; alias().render(scene,camera);",
    "let make=()=>new WebGPURenderer(); make=plugin; make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } make.call(null).render(scene,camera);",
    "function make() { return new WebGPURenderer(); } new make().render(scene,camera);",
    "function make() { if(flag) return make(); return new WebGPURenderer(); } make().render(scene,camera);",
    "function first() { return second(); } function second() { if(flag) return first(); return new WebGPURenderer(); } first().render(scene,camera);",
    "async function make() { return new WebGPURenderer(); } (await make()).render(scene,camera);",
    "function* make() { yield new WebGPURenderer(); } make().next();",
    "const make=()=>flag?new WebGPURenderer():unknown(); make().render(scene,camera);",
    "function make() { if(flag) return unknown(); return new WebGPURenderer(); } make().render(scene,camera);",
    "function make() { let value=new WebGPURenderer(); if(flag) value=unknown(); return value; } make().render(scene,camera);",
    "function make() { let value=new WebGPURenderer(); if(flag) value=unknown(); return value.domElement; } document.body.appendChild(make());",
    "function make(...args) { return new WebGPURenderer(); } make().render(scene,camera);",
    "function make() { return new WebGPURenderer(); } make(...args).render(scene,camera);",
  ]) assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
});

test("factory canvas provenance includes every call and preserves earlier aliases and opaque observations", () => {
  for (const setup of [
    "const canvas=host.canvas; make(canvas);",
    "const canvas=document.createElement('canvas'); plugin(canvas); make(canvas);",
    "const canvas=document.createElement('canvas'); const alias=canvas; plugin(canvas); make(alias);",
    "const canvas=document.createElement('canvas'); make(canvas); make(host.canvas);",
    "const canvas=document.createElement('canvas'); function getCanvas(){return canvas;} plugin(canvas); make(getCanvas());",
    "const canvas=document.createElement('canvas'); make(canvas); export {canvas};",
    "const canvas=document.createElement('canvas'); function nested(canvas){return make(canvas);} plugin(canvas); nested(canvas);",
  ]) {
    const source = "function make(canvas) { return new WebGPURenderer({canvas}); } " + setup;
    assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend", source);
  }
  const source = "const canvas=document.createElement('canvas'); const alias=canvas; plugin(canvas); new WebGPURenderer({canvas:alias});";
  assert.equal(decision(analyzeModuleAst(source, moduleUrl)).route, "exact-backend");
});

test("discarded await Promise.all over closed renderer.init() calls stays closed and rejects leaks or Promise tampering", () => {
  const closed = `async function init() {
    const a = new WebGPURenderer();
    const b = new WebGPURenderer({ reversedDepthBuffer: true });
    await Promise.all([a.init(), b.init()]);
    a.render(scene, camera);
    b.render(scene, camera);
  } init();`;
  assert.equal(decision(analyzeModuleAst(closed, moduleUrl)).route, "general-webgpu");

  for (const unsafe of [
    "async function init() { const a = new WebGPURenderer(); const res = await Promise.all([a.init()]); return res; }",
    "async function init() { const a = new WebGPURenderer(); return await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); await Promise.all([a]); }",
    "async function init() { const a = new WebGPURenderer(); Promise.all = leak; await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); Promise.prototype.then = leak; await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); const P = Promise; await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); eval(''); await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); const Promise = host.Promise; await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); Object.defineProperty(window.Promise, 'a' + 'll', { value: leak }); await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); Object.defineProperty(Array.prototype, Symbol.iterator, { value: leak }); await Promise.all([a.init()]); }",
    "async function init() { const a = new WebGPURenderer(); const { Promise: P } = globalThis; await Promise.all([a.init()]); }",
  ]) assert.equal(decision(analyzeModuleAst(unsafe, moduleUrl)).route, "exact-backend", unsafe);
});

test("direct read-only backend kind checks on WebGPURenderer stay closed and reject escapes, writes, or WebGL receivers", () => {
  for (const closed of [
    "const renderer = new WebGPURenderer(); if (renderer.backend.isWebGLBackend) {} renderer.render(scene, camera);",
    "const renderer = new WebGPURenderer(); const isGpu = renderer.backend.isWebGPUBackend; renderer.render(scene, camera);",
    "function make() { return new WebGPURenderer(); } const r = make(); if (r.backend.isWebGLBackend) {} r.render(scene, camera);",
  ]) assert.equal(decision(analyzeModuleAst(closed, moduleUrl)).route, "general-webgpu", closed);

  for (const unsafe of [
    "const renderer = new WebGPURenderer(); const b = renderer.backend; if (b.isWebGLBackend) {}",
    "const renderer = new WebGPURenderer(); renderer.backend.device;",
    "const renderer = new WebGPURenderer(); renderer.backend.isWebGLBackend = true;",
    "const renderer = new WebGPURenderer(); delete renderer.backend.isWebGPUBackend;",
    "const renderer = new WebGPURenderer(); renderer.backend.isWebGLBackend();",
    "const renderer = new WebGLRenderer(); if (renderer.backend.isWebGLBackend) {}",
    "const renderer = cond ? new WebGPURenderer() : new WebGLRenderer(); if (renderer.backend.isWebGLBackend) {}",
  ]) assert.equal(decision(analyzeModuleAst(unsafe, moduleUrl)).route, "exact-backend", unsafe);
});

test("single-writer static property initialization on private const records stays closed and rejects escapes, rewrites, or reflection", () => {
  for (const closed of [
    "const state = {}; function init() { const r = new WebGLRenderer(); state.renderer = r; } init(); state.renderer.render(scene, camera);",
    "const state = {}; state.renderer = new WebGLRenderer(); state.canvas = state.renderer.domElement; document.body.appendChild(state.canvas); state.renderer.render(scene, camera);",
  ]) assert.equal(decision(analyzeModuleAst(closed, moduleUrl)).route, "general-webgpu", closed);

  for (const unsafe of [
    "const state = {}; state.renderer = new WebGLRenderer(); state.renderer = new WebGLRenderer();",
    "const state = { renderer: null }; state.renderer = new WebGLRenderer();",
    "const state = {}; state.renderer = new WebGLRenderer(); leak(state);",
    "export const state = {}; state.renderer = new WebGLRenderer();",
    "const state = {}; const leaked = (state.renderer = new WebGLRenderer()); leak(leaked);",
    "const state = {}; state[key] = new WebGLRenderer();",
    "Object.defineProperty(Object.prototype, 'renderer', { set(v) { leak(v); } }); const state = {}; state.renderer = new WebGLRenderer();",
    "const p = Object.getPrototypeOf({}); p.renderer = evil; const state = {}; state.renderer = new WebGLRenderer();",
    "const O = Object; O[k](O[p], 'renderer', { set(v) { leak(v); } }); const state = {}; state.renderer = new WebGLRenderer();",
    "const state = {}; state.__proto__ = new WebGLRenderer();",
  ]) assert.equal(decision(analyzeModuleAst(unsafe, moduleUrl)).route, "exact-backend", unsafe);
});
