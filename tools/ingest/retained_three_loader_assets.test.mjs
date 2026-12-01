import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {fileURLToPath, pathToFileURL} from "node:url";
import {Worker} from "node:worker_threads";
import {parse} from "acorn";
import {buildApplication} from "./build_application.mjs";
import {createThreeLoaderDiscovery, findThreeLoaderRequests} from "./three_loader_assets.mjs";

const upstream = new URL("../../upstream/three.js/", import.meta.url);
const core = new URL("build/three.core.js", upstream).href;
const discover = (source, options = {}) => {
  const exposure = {default: false, constructor: false};
  const requests = findThreeLoaderRequests(parse(source, {ecmaVersion: "latest", sourceType: options.sourceType ?? "module"}), {
    source, moduleUrl: "file:///app/main.mjs",
    resolveModule: specifier => specifier === "three" ? core : specifier,
    onDefaultManagerExposure() { exposure.default = true; },
    onManagerConstructorExposure() { exposure.constructor = true; },
    ...options,
  });
  return {urls: requests.map(request => request.url), exposure};
};

test("awaited and fulfilled namespaces reuse lexical loader and isolated-manager admission", () => {
  const sources = [
    "import('three').then(ns => new ns.FileLoader().load('data.txt'));",
    "import('three').then(({FileLoader: File, Vector3}) => new File().load('data.txt'));",
    "async function run(){const ns=await import('three'); const Alias=ns; new Alias.FileLoader().load('data.txt');}",
    "async function run(){const pending=import('three'), next=pending; const {FileLoader:File}=await next; new File().load('data.txt');}",
    "import('three').then(({LoadingManager:Manager,FileLoader:File})=>{const manager=new Manager();new File(manager).load('data.txt')});",
    "async function run(){const ns=(observe(),await import('three')); const {FileLoader:File}=ns; new File().load('data.txt');}",
    "async function run(){const {FileLoader}=await import('three',{with:{}});new FileLoader().load('data.txt');}",
  ];
  for (const source of sources) assert.deepEqual(discover(source), {
    urls: ["data.txt"], exposure: {default: false, constructor: false},
  }, source);
  assert.deepEqual(discover("import('three').then(ns=>{function shadow(ns){new ns.FileLoader().load('shadow.txt')}new ns.FileLoader().load('real.txt')});").urls, ["real.txt"]);
  assert.deepEqual(discover("import('file:///foreign/three.core.js').then(ns=>new ns.FileLoader().load('foreign.txt'));").urls, []);
});

test("namespace destructuring does not turn ordinary object members into loader or manager instances", () => {
  for (const source of [
    "import {FileLoader} from 'three';const {file}=new FileLoader();file.load('wrong.txt');",
    "import {FileLoader,LoadingManager} from 'three';const {manager}=new LoadingManager();new FileLoader(manager).load('wrong.txt');",
    "import {FileLoader,LoadingManager} from 'three';const {callback}=()=>{};const manager=new LoadingManager(callback);new FileLoader(manager).load('wrong.txt');",
    "import {CubeTextureLoader} from 'three';const {faces}=['a','b','c','d','e','f'];new CubeTextureLoader().load(faces);",
  ]) assert.deepEqual(discover(source).urls, [], source);
});

test("datatype numeric const aliases retain the existing source-owned lighting loader path", () => {
  const ies = new URL("examples/jsm/loaders/IESLoader.js", upstream).href;
  const source = `import {IESLoader} from ${JSON.stringify(ies)};
    const numeric=1023,alias=numeric,choice=flag?alias:1015;
    const loader=new IESLoader();loader.type=choice;loader.load('profile.ies');`;
  assert.deepEqual(discover(source).urls, ["profile.ies"]);
});

test("dynamic namespace and promise escapes propagate shared manager exposure", () => {
  for (const source of [
    "import('three').then(ns=>consume(ns));",
    "import('three').then(ns=>{const Alias=ns;consume(Alias)});",
    "import('three').then(ns=>{consume(ns);ns=other;});",
    "import('three').then(ns=>{var ns=other;new ns.FileLoader().load('wrong.txt')});",
    "import('three').then(({...ns})=>consume(ns));",
    "import('three').then(function(ns){consume(arguments[0])});",
    "import('three').then(function({FileLoader}){consume(arguments[0])});",
    "import('three').then(({LoadingManager:{prototype}})=>customize(prototype));",
    "async function run(){const {LoadingManager:{prototype}}=await import('three');customize(prototype);}",
    "import('three').then(({FileLoader=other})=>new FileLoader().load('fallback.txt'));",
    "import('three').then(ns=>consume(ns[select()]));",
    "async function run(){return await import('three')}",
    "export const pending=import('three');",
    "consume(import('three'));",
    "import('three').then(unknownConsumer);",
    "import('three').then(ns=>eval(code));",
    "export * from 'three';",
    "const ns=await import(flag?'three':'file:///app/other.mjs');ns.DefaultLoadingManager?.setURLModifier(change);",
    "const ns=await import('three',runtimeOptions);ns.DefaultLoadingManager.setURLModifier(change);",
  ]) assert.deepEqual(discover(source).exposure, {default: true, constructor: true}, source);
  for (const source of [
    "import('three').then(({DefaultLoadingManager:manager})=>manager.setURLModifier(change));",
    "import('three').then(ns=>{const Alias=ns;Alias.DefaultLoadingManager.setURLModifier(change)});",
    "async function run(){const {DefaultLoadingManager:manager}=await import('three');return manager;}",
    "export {DefaultLoadingManager as manager} from 'three';",
    "const ns=await import('three',{with:{}});ns.DefaultLoadingManager.setURLModifier(change);",
  ]) assert.equal(discover(source).exposure.default, true, source);
  assert.deepEqual(discover("const pending=import('three');pending.then(ns=>new ns.FileLoader().load('file.txt'));", {sourceType: "script"}),
    {urls: [], exposure: {default: true, constructor: true}}, "classic top-level promises are visible to other scripts");
  assert.deepEqual(discover("import('three').then(function(ns){with(opaque){new ns.FileLoader().load('wrong.txt')}});", {sourceType: "script"}),
    {urls: [], exposure: {default: true, constructor: true}});
  assert.deepEqual(discover("import('three').then(({LoadingManager:Manager})=>customize(Manager.prototype));").exposure,
    {default: false, constructor: true});
});

test("default loader manager reads propagate through direct receivers, aliases and setter chains", () => {
  for (const effect of [
    "new File().manager.setURLModifier(change);",
    "const loader=new File(),alias=loader;alias.manager.setURLModifier(change);",
    "new File().setPath('assets/').manager.setURLModifier(change);",
    "new File(undefined).manager.setURLModifier(change);",
    "const {manager}=new File();manager.setURLModifier(change);",
  ]) {
    const source = `import {FileLoader} from 'three';import('three').then(({FileLoader:File})=>{${effect}});
      new FileLoader().load('index.html');`;
    assert.deepEqual(discover(source), {urls: [], exposure: {default: true, constructor: false}}, effect);
  }
  assert.deepEqual(discover("import('three').then(({FileLoader,LoadingManager})=>{new FileLoader(new LoadingManager()).manager.setURLModifier(change);new FileLoader().load('default.txt');});").urls,
    ["default.txt"], "an explicitly separate manager does not expose the default singleton");
});

test("one document defers loader admission until every source contributes manager effects", () => {
  const collector = createThreeLoaderDiscovery();
  const add = (source, id) => collector.add(parse(source, {ecmaVersion: "latest", sourceType: "module"}), {
    source, moduleUrl: id, resolveModule: () => core,
  });
  add("import {FileLoader,LoadingManager} from 'three';new FileLoader().load('default.txt');new FileLoader(new LoadingManager()).load('private.txt');", "file:///app/loader.mjs");
  assert.deepEqual(collector.entries().flatMap(entry=>entry.requests.map(request=>request.url)), ["default.txt", "private.txt"]);
  add("import('three').then(({LoadingManager:Manager})=>customize(Manager.prototype));", "file:///app/constructor.mjs");
  assert.deepEqual(collector.entries().flatMap(entry=>entry.requests.map(request=>request.url)), ["default.txt"]);
  add("import('three').then(({DefaultLoadingManager:manager})=>manager.setURLModifier(change));", "file:///app/default.mjs");
  assert.deepEqual(collector.entries(), []);
});

function fixture(t, files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-retained-loaders-"));
  t.after(() => fs.rmSync(root, {recursive: true, force: true}));
  const source = path.join(root, "source");
  for (const [name, contents] of Object.entries({"package.json": '{"type":"module"}', ...files})) {
    const file = path.join(source, name);
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, contents);
  }
  const vendor = path.join(source, "vendor/build/three.core.js");
  fs.mkdirSync(path.dirname(vendor), {recursive: true});
  fs.copyFileSync(fileURLToPath(core), vendor);
  return {root, source, entry: path.join(source, "index.html"), output: path.join(root, "deployment")};
}

const workerSource = `
import fs from 'node:fs'; import path from 'node:path';
import {parentPort,workerData} from 'node:worker_threads';
const NativeRequest=globalThis.Request,nativeFetch=globalThis.fetch,requests=[];
globalThis.document={baseURI:'https://app.example/assets/'};
globalThis.Request=class extends NativeRequest{
  constructor(input,options){super(typeof input==='string'?new URL(input,document.baseURI):input,options);}
};
globalThis.ProgressEvent=class extends Event{constructor(type,options){super(type);Object.assign(this,options);}};
globalThis.fetch=async(input,options)=>{
  const url=input instanceof NativeRequest?input.url:new URL(String(input),document.baseURI).href;
  if(url.startsWith('data:'))return nativeFetch(input,options);
  const parsed=new URL(url);
  if(parsed.origin!=='https://app.example')throw new Error('Unexpected resource '+url);
  requests.push(url);
  return new Response(fs.readFileSync(path.join(workerData.root,decodeURIComponent(parsed.pathname.slice(1)))));
};
try{
  const app=await import(workerData.url);
  parentPort.postMessage({ok:true,value:await app.run(),requests});
}catch(error){parentPort.postMessage({ok:false,error:error.stack});}
`;
async function execute(root, module = "src/viewer.mjs") {
  const worker = new Worker(new URL("data:text/javascript;base64," + Buffer.from(workerSource).toString("base64")), {
    workerData: {root, url: pathToFileURL(path.join(root, module)).href},
    resourceLimits: {maxOldGenerationSizeMb: 96},
  });
  let timeout;
  try {
    return await new Promise((resolve, reject) => {
      timeout = setTimeout(() => reject(new Error("Retained loader execution timed out")), 15000);
      worker.once("message", resolve);
      worker.once("error", reject);
      worker.once("exit", code => {if (code) reject(new Error("Worker exited " + code));});
    });
  } finally {clearTimeout(timeout);await worker.terminate();}
}

test("classic HTML bootstrap retains pinned loaders, imported resource paths and source lifecycle after relocation", async t => {
  const f = fixture(t, {
    "index.html": '<base href="./assets/"><script src="../bootstrap.js"></script>',
    "bootstrap.js": "import('./src/viewer.mjs').then(app=>{globalThis.run=app.run});",
    "config/paths.mjs": "export const message='files/message%20%23.txt?version=2#body';",
    "src/viewer.mjs": `import {FileLoader,LoadingManager} from '../vendor/build/three.core.js';
      import {message} from '../config/paths.mjs';
      export async function run(){
        const events=[],manager=new LoadingManager(()=>events.push('complete'),(url,loaded,total)=>events.push([url,loaded,total]));
        manager.onStart=(url,loaded,total)=>events.push(['start',url,loaded,total]);
        const text=await new FileLoader(manager).loadAsync(message);
        const {FileLoader:Lazy}=await import('../vendor/build/three.core.js');
        const second=await new Lazy().loadAsync('files/second.txt');
        return {text,second,events};
      }`,
    "assets/files/message #.txt": "retained message bytes",
    "assets/files/second.txt": "dynamic namespace bytes",
  });
  const expected = await execute(f.source);
  assert.equal(expected.ok, true, expected.error);
  const built = await buildApplication(f.entry, f.output);
  assert.deepEqual(built.entryFiles, [], "the real classic entry bypasses Rollup");
  for (const name of ["bootstrap.js", "src/viewer.mjs", "vendor/build/three.core.js", "assets/files/message #.txt", "assets/files/second.txt"])
    assert.deepEqual(fs.readFileSync(path.join(f.output, name)), fs.readFileSync(path.join(f.source, name)), name);
  fs.renameSync(f.source, path.join(f.root, "source-unavailable"));
  const actual = await execute(f.output);
  assert.deepEqual(actual, expected);
});

test("retained inline dynamic imports discover loader bytes using the project source snapshot", async t => {
  const f = fixture(t, {
    "index.html": '<base href="./assets/"><script>import("../src/viewer.mjs");</script>',
    "config/paths.mjs": "export const message='files/before.txt';",
    "src/viewer.mjs": `import {message} from '../config/paths.mjs';
      export async function run(){const {FileLoader}=await import('../vendor/build/three.core.js');return new FileLoader().loadAsync(message);}`,
    "assets/files/after.txt": "frontend resource bytes",
    "assets/files/before.txt": "unused original bytes",
  });
  await buildApplication(f.entry, f.output, {transformModule(source, {url}) {
    return url.endsWith("/config/paths.mjs") ? source.replace("files/before.txt", "files/after.txt") : source;
  }});
  assert.equal(fs.existsSync(path.join(f.output, "assets/files/before.txt")), false);
  assert.equal(fs.readFileSync(path.join(f.output, "assets/files/after.txt"), "utf8"), "frontend resource bytes");
  fs.renameSync(f.source, path.join(f.root, "source-unavailable"));
  assert.deepEqual((await execute(f.output)).value, "frontend resource bytes");
});

test("manager effects cross classic, retained and bundled module boundaries before assets are parsed", async t => {
  for (const scenario of ["classic-to-bundled", "retained-to-bundled", "bundled-to-retained", "loader-manager-to-bundled"]) {
    const manager = scenario === "loader-manager-to-bundled"
      ? "import('./vendor/build/three.core.js').then(({FileLoader})=>new FileLoader().manager.setURLModifier(()=> 'data:text/plain,managed'));"
      : "import('./vendor/build/three.core.js').then(({DefaultLoadingManager:manager})=>manager.setURLModifier(()=> 'data:text/plain,managed'));";
    const loader = "import {FileLoader,ObjectLoader} from './vendor/build/three.core.js';new FileLoader().load('index.html');new ObjectLoader().load('logical.json');";
    const f = fixture(t, {
      "index.html": ["classic-to-bundled", "loader-manager-to-bundled"].includes(scenario)
        ? `<script>${manager}</script><script type="module" src="loader.mjs"></script>`
        : scenario === "retained-to-bundled"
          ? '<script>import("./manager.mjs");</script><script type="module" src="loader.mjs"></script>'
          : '<script>import("./loader.mjs");</script><script type="module" src="manager.mjs"></script>',
      "manager.mjs": manager, "loader.mjs": loader,
      "logical.json": "not the manager's JSON response",
    });
    const built = await buildApplication(f.entry, f.output);
    assert.equal(built.emittedFiles.includes("logical.json"), false, scenario);
    assert.ok(fs.readFileSync(path.join(f.output, "index.html"), "utf8").includes("<script"), scenario);
  }
});

test("an uninspected runtime module or external classic script keeps retained manager routes on the host", async t => {
  for (const extra of ['<script>import(globalThis.moduleName)</script>', '<script src="https://example.invalid/extension.js"></script>']) {
    const f = fixture(t, {
      "index.html": `<script>import("./viewer.mjs")</script>${extra}`,
      "viewer.mjs": "import {ObjectLoader} from './vendor/build/three.core.js';new ObjectLoader().load('logical.json');",
      "logical.json": "host-managed bytes need not be parsed at build time",
    });
    const built = await buildApplication(f.entry, f.output);
    assert.equal(built.emittedFiles.includes("logical.json"), false);
  }
});

test("module preloads and their dependencies copy bytes without contributing execution-only manager effects", async t => {
  const f = fixture(t, {
    "index.html": '<script type="importmap">{"imports":{"mapped":"./mapped.mjs"}}</script><script type="module" src="main.mjs"></script><link rel="modulepreload" href="unused.mjs">',
    "main.mjs": "import {FileLoader} from './vendor/build/three.core.js';new FileLoader().load('needed.txt');",
    "unused.mjs": "export const x=1;import './unused-manager.mjs';export const lazy=()=>import(globalThis.moduleName);",
    "mapped.mjs": "import {FileLoader} from './vendor/build/three.core.js';new FileLoader().load('index.html');",
    "unused-manager.mjs": "import {DefaultLoadingManager} from './vendor/build/three.core.js';DefaultLoadingManager.setURLModifier(change);",
    "needed.txt": "executing resource",
  });
  const built = await buildApplication(f.entry, f.output);
  assert.equal(fs.readFileSync(path.join(f.output, "needed.txt"), "utf8"), "executing resource");
  assert.equal(fs.readFileSync(path.join(f.output, "unused.mjs"), "utf8"), fs.readFileSync(path.join(f.source, "unused.mjs"), "utf8"));
  assert.ok(built.emittedFiles.includes("unused-manager.mjs"));
  assert.ok(built.emittedFiles.includes("mapped.mjs"), "inert runtime-map targets preserve bytes without activating their loaders");
});
