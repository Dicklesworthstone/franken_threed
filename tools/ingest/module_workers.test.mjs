import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { createHash } from "node:crypto";
import { pathToFileURL } from "node:url";
import { Worker as Thread } from "node:worker_threads";
import { buildApplication } from "./build_application.mjs";
import { parseTagAttributes } from "./html_parser.mjs";
import { packHtml } from "./pack_html.mjs";
import { buildModuleWorkerGraph, buildWorkerGraph, findWorkerSites, findWorkerUrlOperands, moduleWorkerRollupPlugin } from "./module_workers.mjs";

// Test host only: real native worker threads, ESM, classic script evaluation,
// Wasm compilation and filesystem-backed Response bodies. Production worker
// files execute unchanged. Browser verification additionally exercises native
// Worker/SharedWorker URL resolution and HTTP fetching without this adapter.
const bootstrap = new URL("data:text/javascript;base64," + Buffer.from(`
  import fs from 'node:fs'; import vm from 'node:vm';
  import {parentPort,workerData} from 'node:worker_threads';
  const NativeURL=URL,nativeFetch=fetch;
  const bytes=url=>String(url).startsWith('data:')
    ?Buffer.from(String(url).slice(String(url).indexOf(',')+1).split('#')[0],'base64'):fs.readFileSync(url);
  globalThis.self=globalThis; globalThis.location=new NativeURL(workerData.url);
  globalThis.postMessage=(value,transfer=[])=>parentPort.postMessage(value,transfer);
  globalThis.fetch=(input,options)=>{
    const url=new NativeURL(String(input),workerData.url);
    return url.protocol==='file:'?Promise.resolve(new Response(fs.readFileSync(url),{headers:{
      'content-type':url.pathname.endsWith('.wasm')?'application/wasm':'application/octet-stream'
    }})):nativeFetch(url,options);
  };
  globalThis.importScripts=(...urls)=>{
    if(workerData.kind!=='classic')throw new TypeError('Module workers cannot importScripts');
    for(const input of urls){const url=new NativeURL(input,workerData.url);
      vm.runInThisContext(bytes(url).toString(),{filename:url.href});}
  };
  if(workerData.kind==='classic')vm.runInThisContext(bytes(new NativeURL(workerData.url)).toString(),{filename:workerData.url});
  else await import(workerData.url);
`).toString("base64"));

function fixture(files) {
  // The document base and Node's import.meta.url must share one origin path
  // even when the system temp directory is a symlink (macOS /var).
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "f3d-built-workers-")));
  for (const [name, bytes] of Object.entries({
    "package.json": '{"type":"module"}',
    "index.html": '<base href="site/base.html"><script type="module" src="../modules/app.mjs"></script>',
    ...files,
  })) {
    fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
    fs.writeFileSync(path.join(root, name), bytes);
  }
  return root;
}

async function build(root) {
  const result = await buildApplication(path.join(root, "index.html"), path.join(root, "dist"));
  return { ...result, application: await import(pathToFileURL(path.join(result.outDir, result.entryFiles[0])).href) };
}

function workerHost(t, documentBase) {
  const original = globalThis.Worker, workers = [];
  globalThis.Worker = class {
    constructor(input, options = {}) {
      this.url = new URL(String(input), documentBase);
      this.options = options;
      workers.push(this);
      this.ready = (async () => {
        const url = this.url.protocol === "blob:" ? "data:text/javascript;base64," +
          Buffer.from(await (await fetch(this.url)).text()).toString("base64") : this.url.href;
        return this.thread = new Thread(bootstrap, {workerData: {url,kind:options?.type ?? "classic"}});
      })();
      this.result = this.ready.then(() => new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("Worker did not return a result")), 10000);
        this.thread.once("message", (value) => { clearTimeout(timer); resolve(value); });
        this.thread.once("error", (error) => { clearTimeout(timer); reject(error); });
        this.thread.once("exit", (code) => { clearTimeout(timer); if (code !== 0) reject(new Error(`Worker exit ${code}`)); });
      }));
    }
  };
  t.after(async () => {
    if (original === undefined) delete globalThis.Worker;
    else globalThis.Worker = original;
    await Promise.all(workers.map(async worker => (await worker.ready).terminate()));
  });
}

function classicDocument(html, documentBase) {
  const context = vm.createContext({Worker:globalThis.Worker,URL,Blob});
  for (const tag of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    const attrs = parseTagAttributes(tag[1]);
    const source = attrs.src?.startsWith("data:")
      ? Buffer.from(attrs.src.slice(attrs.src.indexOf(",")+1).split("#")[0],"base64").toString()
      : attrs.src ? fs.readFileSync(new URL(attrs.src,documentBase),"utf8") : tag[2];
    vm.runInContext(source,context);
  }
  return context;
}

test("classic document worker builds execute complete graphs from the document base with native script globals", async (t) => {
  const source = `"use strict";{function Worker(){throw new Error('block-local');}}var runs=(globalThis.runs||0)+1;
    var start=flag=>new Worker((log.push('url'),flag?'./selected.js':'./other.js'),
      {name:(log.push('options'),'decoder')});
    var task=()=>new Worker('./task.mjs',{type:'module'});`;
  const sri = "sha384-" + createHash("sha384").update(source).digest("base64");
  const root = fixture({
    "index.html": `<base href="site/base.html"><script>const seed=21;var log=[];
      function localShadow(Worker){return Worker;}</script>
      <script src="../scripts/app.js" integrity="${sri}" defer data-original="yes"></script>
      <script src="../scripts/app.js" async></script>
      <script>globalThis.run=async()=>[await start(true).result,await task().result,log,runs,seed,this===globalThis];</script>`,
    "scripts/app.js": source,
    "site/selected.js": `importScripts('./lib/value.js');fetch('./settings.json').then(r=>r.json()).then(v=>postMessage([value,v.answer]));`,
    "site/lib/value.js": "self.value=42;",
    "site/settings.json": '{"answer":7}',
    "site/other.js": "postMessage(0);",
    "site/task.mjs": "import data from './settings.json' with {type:'json'};postMessage(data.answer);",
  });
  const built = await buildApplication(path.join(root,"index.html"),path.join(root,"dist"));
  assert.deepEqual(built.entryFiles, []);
  assert.ok(built.emittedFiles.some(name => name.startsWith("f3d-workers/")));
  const html = fs.readFileSync(path.join(built.outDir,"index.html"),"utf8");
  const output = fs.readFileSync(path.join(built.outDir,"scripts/app.js"),"utf8");
  assert.match(html, /defer data-original="yes"/);
  assert.match(html, /src="\.\.\/scripts\/app.js" async/);
  const updated = "sha384-" + createHash("sha384").update(output).digest("base64");
  assert.notEqual(updated,sri);
  assert.ok(html.includes(`integrity="${updated}"`));
  const documentBase = pathToFileURL(path.join(built.outDir,"site/base.html"));
  workerHost(t,documentBase);
  fs.renameSync(path.join(root,"site"),path.join(root,"source-site-unavailable"));
  fs.renameSync(path.join(root,"scripts"),path.join(root,"source-scripts-unavailable"));
  const context = classicDocument(html,documentBase);
  assert.deepEqual(JSON.parse(JSON.stringify(await context.run())),[[42,7],7,["url","options"],2,21,true]);
});

test("inline classic document workers build and pack into executable independent classic and module realms", async (t) => {
  const root = fixture({
    "index.html": `<script>"use strict";{function Worker(){throw new Error('block-local');}}const answer=42;var log=[];globalThis.run=async()=>{
      var a=new Worker((log.push('classic'),'./classic.js'));
      var b=new Worker('./module.mjs',{type:'module',name:(log.push('module'),'json')});
      return [await a.result,await b.result,log,answer,this===globalThis];};</script>`,
    "classic.js": "importScripts('./lib.js','./lib.js');postMessage([count,typeof document]);",
    "lib.js": "self.count=(self.count||0)+1;",
    "module.mjs": "import config from './config.json' with {type:'json'};postMessage([config.answer,typeof document]);",
    "config.json": '{"answer":42}',
  });
  const built = await buildApplication(path.join(root,"index.html"),path.join(root,"dist"));
  const packed = path.join(root,"packed.html"), entry = path.join(built.outDir,"index.html");
  assert.equal(packHtml(entry,packed).workerCount,2);
  const base = pathToFileURL(entry);
  workerHost(t,base);
  for (const file of ["classic.js","lib.js","module.mjs","config.json"])
    fs.renameSync(path.join(root,file),path.join(root,"source-unavailable-"+file));
  const expected = [[2,"undefined"],[42,"undefined"],["classic","module"],42,true];
  const ordinary = classicDocument(fs.readFileSync(entry,"utf8"),base);
  assert.deepEqual(JSON.parse(JSON.stringify(await ordinary.run())),expected);
  fs.renameSync(built.outDir,path.join(root,"build-unavailable"));
  const standalone = classicDocument(fs.readFileSync(packed,"utf8"),pathToFileURL(packed));
  assert.deepEqual(JSON.parse(JSON.stringify(await standalone.run())),expected);
});

test("classic document worker builds retain failed integrity and unclosed host routes", async () => {
  for (const [attributes, setup, worker, source = "globalThis.start=()=>new Worker('./worker.js');"] of [
    ['integrity="sha384-not-the-source"', "", "postMessage(42);"],
    ["", "const Worker=CustomWorker;", "postMessage(42);"],
    ["", "", "onmessage=e=>fetch(e.data).then(r=>postMessage(r.status));"],
    ["", "", "postMessage(42);", "with({Worker:class{constructor(url){this.url=url;}}}){new Worker('./worker.js');}"],
    ["", "", "postMessage(42);", "{function Worker(url){this.url=url;}}new Worker('./worker.js');"],
  ]) {
    const html = `<script>${setup}</script><script src="app.js" ${attributes}></script>`;
    const root = fixture({"index.html":html,"app.js":source,"worker.js":worker});
    const built = await buildApplication(path.join(root,"index.html"),path.join(root,"dist"));
    assert.equal(fs.readFileSync(path.join(built.outDir,"app.js"),"utf8"),source,attributes || setup || worker);
    assert.equal(fs.readFileSync(path.join(built.outDir,"index.html"),"utf8"),html);
    assert.ok(!built.emittedFiles.some(name => name.startsWith("f3d-workers/")));
  }
});

test("classic document host bindings also protect worker calls in bundled module scripts", async () => {
  const root = fixture({"index.html": `<script>{function Worker(url){this.url=url;}}</script>
    <script type="module" src="app.mjs"></script>`,
    "app.mjs": "export const start=()=>new Worker('./worker.js');",
    "worker.js": "postMessage(42);"});
  const built = await buildApplication(path.join(root,"index.html"),path.join(root,"dist"));
  assert.ok(!built.emittedFiles.some(name => name.startsWith("f3d-workers/")));
  assert.match(fs.readFileSync(path.join(built.outDir,built.entryFiles[0]),"utf8"),/new Worker\('\.\/worker\.js'\)/);
});

test("document worker strings preserve base, finite branch effects, options and real classic/Wasm dependencies", async (t) => {
  const root = fixture({
    "modules/app.mjs": `export function start(flag,log){
      const URL=null;
      return new Worker((log.push('url'),flag?'./selected.js?choice=1#worker':'./other.js'),
        {name:(log.push('options'),'decoder')});
    }`,
    "site/selected.js": `importScripts('./helper.js');
      WebAssembly.instantiateStreaming(fetch('./decoder%20%23.wasm?codec=1')).then(({instance})=>
        postMessage({value:instance.exports.run()+self.factor,search:location.search,hash:location.hash}));`,
    "site/helper.js": "globalThis.factor=8;",
    "site/decoder #.wasm": Buffer.from("0061736d010000000105016000017f030201000707010372756e00000a06010400412a0b", "hex"),
    "site/other.js": "postMessage({value:17});",
    "modules/selected.js": "postMessage({value:'wrong module base'});",
  });
  const built = await build(root);
  workerHost(t, pathToFileURL(path.join(built.outDir, "site/base.html")));
  const log = [], selected = built.application.start(true, log), other = built.application.start(false, log);
  assert.deepEqual(log, ["url", "options", "url", "options"]);
  assert.equal(selected.options.name, "decoder");
  assert.ok(selected.url.pathname.startsWith(path.join(built.outDir, "f3d-workers")));
  assert.deepEqual(await selected.result, { value: 50, search: "?choice=1", hash: "#worker" });
  assert.deepEqual(await other.result, { value: 17 });
});

test("document and import.meta worker forms keep distinct bases and execute native module dependencies", async (t) => {
  const root = fixture({
    "index.html": '<base href="site/"><script type="importmap">{"imports":{"./dependency.mjs":"./poison.mjs"}}</script><script type="module" src="../modules/app.mjs"></script>',
    "modules/app.mjs": `export const documentWorker=()=>new Worker('./worker.mjs?kind=document#entry',{type:'module'});
      export const moduleWorker=()=>new Worker(new URL('./worker.mjs?kind=module#entry',import.meta.url),{type:'module'});`,
    "site/worker.mjs": "import {value} from './dependency.mjs'; await Promise.resolve(); postMessage({value,search:location.search,hash:location.hash});",
    "site/dependency.mjs": "export const value='document dependency';",
    "site/poison.mjs": "export const value='document import map must not apply to workers';",
    "modules/worker.mjs": "import {value} from './dependency.mjs'; await Promise.resolve(); postMessage({value,search:location.search,hash:location.hash});",
    "modules/dependency.mjs": "export const value='module dependency';",
  });
  const built = await build(root);
  workerHost(t, pathToFileURL(path.join(built.outDir, "site/base.html")));
  const documentWorker = built.application.documentWorker(), moduleWorker = built.application.moduleWorker();
  assert.deepEqual(await documentWorker.result, { value: "document dependency", search: "?kind=document", hash: "#entry" });
  assert.deepEqual(await moduleWorker.result, { value: "module dependency", search: "?kind=module", hash: "#entry" });
  assert.notEqual(documentWorker.url.href, moduleWorker.url.href);
});

test("equivalent SharedWorker URL forms retain one output identity and their native name overloads", async (t) => {
  const root = fixture({
    "modules/app.mjs": `export function localURL(){const URL=null;return URL;}
      export const first=()=>new SharedWorker('./shared.js?realm=one#entry','decoder');
      export const second=()=>new SharedWorker('./shared.js?realm=one#entry',{name:'decoder'});
      export const moduleForm=()=>new SharedWorker(new URL('../site/shared.js?realm=one#entry',import.meta.url),'decoder');
      export const distinct=()=>new SharedWorker('./shared.js?realm=two#entry','decoder');`,
    "site/shared.js": "let count=0; onconnect=e=>e.ports[0].postMessage(++count);",
  });
  const built = await build(root), original = globalThis.SharedWorker;
  const documentBase = pathToFileURL(path.join(built.outDir, "site/base.html"));
  globalThis.SharedWorker = class {
    constructor(input, options) { this.url = new URL(String(input), documentBase); this.options = options; }
  };
  t.after(() => { if (original === undefined) delete globalThis.SharedWorker; else globalThis.SharedWorker = original; });
  const first = built.application.first(), second = built.application.second(), moduleForm = built.application.moduleForm();
  assert.equal(first.url.href, second.url.href);
  assert.equal(first.url.href, moduleForm.url.href);
  assert.equal(first.options, "decoder");
  assert.deepEqual(second.options, { name: "decoder" });
  assert.notEqual(first.url.href, built.application.distinct().url.href);
  assert.match(fs.readFileSync(first.url, "utf8"), /onconnect/);
});

test("open worker graphs and host-provided URLs retain original document routes without partial relocation", async () => {
  const root = fixture({
    "modules/app.mjs": `export const dynamic=()=>new Worker('./dynamic.js');
      export const missing=()=>new Worker('./server-generated.js');
      export const external=()=>new Worker('https://example.invalid/worker.js');
      export const originRoot=()=>new Worker('/host/worker.js');
      export const nested=()=>new Worker('./nested.js');
      export const xhr=()=>new Worker('./xhr.js');
      export const aliased=()=>new Worker('./aliased.js');
      export const escaped=()=>new Worker('./escaped.js');
      export const remote=()=>new Worker('./remote.mjs',{type:'module'});`,
    "site/dynamic.js": "const name='./runtime.json'; fetch(name).then(response=>response.json()).then(postMessage);",
    "site/nested.js": "onmessage=e=>new Worker(e.data);",
    "site/xhr.js": "const xhr=new XMLHttpRequest();xhr.open('GET','./data.bin');xhr.onload=()=>postMessage(xhr.responseText);xhr.send();",
    "site/aliased.js": "const get=fetch;get('./data.bin').then(response=>response.text()).then(postMessage);",
    "site/escaped.js": "const host=self;host.fetch('./data.bin').then(response=>response.text()).then(postMessage);",
    "site/remote.mjs": "import 'https://example.invalid/runtime.mjs';",
    "site/data.bin": "runtime server response",
  });
  const built = await build(root), code = fs.readFileSync(path.join(built.outDir, built.entryFiles[0]), "utf8");
  for (const url of ["./dynamic.js", "./server-generated.js", "https://example.invalid/worker.js", "/host/worker.js", "./nested.js", "./xhr.js", "./aliased.js", "./escaped.js", "./remote.mjs"]) assert.ok(code.includes(url));
  assert.equal(built.emittedFiles.some((file) => file.startsWith("f3d-workers/")), false);
});

test("a previously emitted open module worker does not admit the equivalent document-string route", async () => {
  const root = fixture({
    "modules/app.mjs": `export const moduleForm=()=>new Worker(new URL('../site/open.js',import.meta.url));
      export const documentForm=()=>new Worker('./open.js');`,
    "site/open.js": "const resource='./runtime.json'; fetch(resource).then(postMessage);",
  });
  const built = await build(root), code = fs.readFileSync(path.join(built.outDir, built.entryFiles[0]), "utf8");
  assert.ok(code.includes("'./open.js'") || code.includes('"./open.js"'));
  assert.ok(built.emittedFiles.some((file) => file.startsWith("f3d-workers/")));
});

test("library hosts and user-defined Worker constructors keep source string semantics", async () => {
  const root = fixture({
    "modules/app.mjs": "export class Worker {constructor(url){this.url=url;}} export const create=()=>new Worker('./custom-resource');",
    "library.mjs": "export const start=()=>new Worker('./host-worker.js');",
    "host-worker.js": "postMessage('one possible host');",
  });
  const built = await build(root);
  assert.equal(built.application.create().url, "./custom-resource");
  assert.equal(built.emittedFiles.some((file) => file.startsWith("f3d-workers/")), false);
  const library = await buildApplication(path.join(root, "library.mjs"), path.join(root, "library-dist"));
  assert.equal(library.emittedFiles.some((file) => file.startsWith("f3d-workers/")), false);
});

test("rooted workers execute module, classic, lazy, JSON and fetch dependencies after a nested app relocates", async (t) => {
  const root = fixture({
    "pages/demo.html": '<script type="module" src="/modules/app.mjs"></script>',
    "modules/app.mjs": `export const moduleTask=()=>new Worker('/workers/main.mjs?entry=1#worker',{type:'module'});
      export const classicTask=()=>new Worker(new URL('/workers/classic.js',import.meta.url));`,
    "workers/main.mjs": `import first from '/data/value.json?copy=1' with {type:'json'};
      import same from '/data/value.json?copy=1' with {type:'json'};
      const lazy=await import('/workers/lazy.mjs');
      const bytes=await (await fetch('/data/body.txt')).text();
      postMessage({value:first.value,lazy:lazy.value,same:first===same,bytes,search:location.search,hash:location.hash});`,
    "workers/lazy.mjs": 'export const value=17;',
    "workers/classic.js": `importScripts('/workers/globals.js');
      fetch('/data/body.txt').then(r=>r.text()).then(bytes=>postMessage({value:globalValue,bytes}));`,
    "workers/globals.js": 'var globalValue=21;',
    "data/value.json": '{"value":42}',
    "data/body.txt": 'rooted worker bytes',
  });
  const output = path.join(path.dirname(root), path.basename(root) + '-output');
  const built = await buildApplication(path.join(root, 'pages/demo.html'), output, {documentRoot: root});
  const relocated = output + '-relocated';
  fs.renameSync(output, relocated);
  fs.renameSync(root, root + '-source-unavailable');
  workerHost(t, pathToFileURL(path.join(relocated, built.htmlFile)));
  const application = await import(pathToFileURL(path.join(relocated, built.entryFiles[0])).href);
  const moduleTask = application.moduleTask(), classicTask = application.classicTask();
  assert.ok(moduleTask.url.pathname.startsWith(path.join(relocated, 'f3d-workers')));
  assert.deepEqual(await moduleTask.result, {value: 42, lazy: 17, same: true, bytes: 'rooted worker bytes',
    search: '?entry=1', hash: '#worker'});
  assert.deepEqual(await classicTask.result, {value: 21, bytes: 'rooted worker bytes'});
});

test("documentRoot preserves server-owned worker endpoints through both worker and ordinary asset transforms", async t => {
  const root = fixture({
    "pages/demo.html": '<script type="module" src="/modules/app.mjs"></script>',
    "modules/app.mjs": `export const effects=[];
      export const direct=()=>new Worker('/api/string.js?job=1',{type:'module'});
      export const missing=()=>new Worker(new URL('/api/generated.js?job=1#entry',import.meta.url),
        {type:'module',name:(effects.push('options'),'generated')});
      export const open=()=>new Worker(new URL('/workers/open.mjs',import.meta.url),{type:'module'});
      export const shared=()=>new SharedWorker(new URL('/api/shared.js',import.meta.url),'shared');
      export const mixed=flag=>new Worker(flag?new URL('/workers/closed.mjs',import.meta.url):
        new URL('/api/conditional.js',import.meta.url),{type:'module'});`,
    "workers/open.mjs": "const request='./server.json';fetch(request);",
    "workers/closed.mjs": "postMessage('closed');",
  });
  const built = await buildApplication(path.join(root, "pages/demo.html"), root + "-output", {documentRoot: root});
  const originalWorker = globalThis.Worker, originalShared = globalThis.SharedWorker;
  const documentBase = pathToFileURL(path.join(built.outDir, built.htmlFile));
  globalThis.Worker = globalThis.SharedWorker = class {
    constructor(input, options) { this.url = new URL(String(input), documentBase); this.options = options; }
  };
  t.after(() => {
    if (originalWorker === undefined) delete globalThis.Worker; else globalThis.Worker = originalWorker;
    if (originalShared === undefined) delete globalThis.SharedWorker; else globalThis.SharedWorker = originalShared;
  });
  const application = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])).href);
  assert.equal(application.direct().url.pathname, "/api/string.js");
  const missing = application.missing();
  assert.equal(missing.url.pathname, "/api/generated.js");
  assert.equal(missing.url.search, "?job=1");
  assert.equal(missing.url.hash, "#entry");
  assert.deepEqual(missing.options, {type: "module", name: "generated"});
  assert.deepEqual(application.effects, ["options"]);
  assert.equal(application.open().url.pathname, "/workers/open.mjs");
  assert.equal(application.shared().url.pathname, "/api/shared.js");
  assert.equal(application.mixed(false).url.pathname, "/api/conditional.js");
  assert.ok(application.mixed(true).url.pathname.startsWith(path.join(built.outDir, "f3d-workers")));
  assert.equal(built.emittedFiles.filter(name => name.startsWith("f3d-workers/")).length, 1);
});

test("documentRoot worker fetches retain live requests while relocating proved static GET resources", async t => {
  const root = fixture({
    "workers/main.mjs": `export async function run(){
      const effects=[];
      await fetch('/api',{method:'POST',body:(effects.push('body'),'payload')});
      await fetch('/missing.json?job=1#response');
      await fetch(new URL('/api',import.meta.url),{method:'POST'});
      await fetch(new URL('/missing-url.json',import.meta.url));
      const bytes=await (await fetch('/data/body.txt')).text();
      const nested=new Worker('/api/worker.js',{type:'module',name:(effects.push('worker'),'nested')});
      return {effects,bytes,nested};
    }`,
    "api": "A static file does not authorize changing a POST request",
    "data/body.txt": "packaged GET bytes",
  });
  const graph = buildModuleWorkerGraph(pathToFileURL(path.join(root, "workers/main.mjs")).href,
    {documentRoot: root, requireClosedRuntimeUrls: true});
  assert.equal(graph.assetCount, 1);
  const output = root + "-output";
  for (const file of graph.files) {
    fs.mkdirSync(path.dirname(path.join(output, file.fileName)), {recursive: true});
    fs.writeFileSync(path.join(output, file.fileName), file.source);
  }
  fs.renameSync(root, root + "-source-unavailable");
  const entry = pathToFileURL(path.join(output, graph.entryFile));
  const originalFetch = globalThis.fetch, originalWorker = globalThis.Worker, calls = [];
  globalThis.fetch = async (input, options) => {
    calls.push({input, options});
    return {text: async () => fs.readFileSync(new URL(input, entry), "utf8")};
  };
  globalThis.Worker = class { constructor(url, options) { this.url = url; this.options = options; } };
  t.after(() => {
    globalThis.fetch = originalFetch;
    if (originalWorker === undefined) delete globalThis.Worker; else globalThis.Worker = originalWorker;
  });
  const result = await (await import(entry.href)).run();
  assert.equal(calls[0].input, "/api");
  assert.deepEqual(calls[0].options, {method: "POST", body: "payload"});
  assert.equal(calls[1].input, "/missing.json?job=1#response");
  assert.equal(calls[2].input.pathname, "/api");
  assert.equal(calls[2].options.method, "POST");
  assert.equal(calls[3].input.pathname, "/missing-url.json");
  assert.ok(new URL(calls[4].input, entry).pathname.startsWith(path.join(output, "f3d-workers/assets")));
  assert.equal(result.bytes, "packaged GET bytes");
  assert.equal(result.nested.url, "/api/worker.js");
  assert.deepEqual(result.effects, ["body", "worker"]);
});

test("documentRoot worker host fallback cannot swallow inspected symlink escapes", () => {
  const root = fixture({"worker.mjs": "", "outside.mjs": "export const value=1;"});
  const outside = root + "-outside.mjs";
  fs.writeFileSync(outside, "export const value=1;");
  fs.symlinkSync(outside, path.join(root, "escape.mjs"));
  for (const source of ["import '/escape.mjs';", "fetch('/escape.mjs');", "new Worker('/escape.mjs',{type:'module'});"]) {
    fs.writeFileSync(path.join(root, "worker.mjs"), source);
    const plugin = moduleWorkerRollupPlugin({documentRoot: root}), emitted = [];
    assert.throws(() => plugin.transform.call({emitFile(file) {emitted.push(file); return 'asset';}},
      "new Worker(new URL('/worker.mjs',import.meta.url),{type:'module'});",
      pathToFileURL(path.join(root, "main.mjs")).href), {code: "F3D_DOCUMENT_ROOT_ESCAPE"});
    assert.equal(emitted.length, 0);
  }
});

test("worker selectors follow immutable module strings without moving their bindings", () => {
  const source = `
    const directory = './workers/', name = choose() ? 'one' : 'two', alias = name;
    function start() {
      const entry = directory + alias + '.mjs';
      new Worker(entry, {type:'module'});
      new SharedWorker(new URL(\`\${directory}\${name}.mjs\`, import.meta.url), {type:'module'});
    }`;
  const sites = findWorkerSites(source, {relative:true});
  assert.deepEqual(sites.map(site => [site.kind,site.specifier,site.base]), [
    ['Worker','./workers/one.mjs','realm'], ['Worker','./workers/two.mjs','realm'],
    ['SharedWorker','./workers/one.mjs','module'], ['SharedWorker','./workers/two.mjs','module'],
  ]);
  assert.equal(source.slice(sites[0].argument.start,sites[0].argument.end),'entry');
  assert.equal(sites[0].argument,sites[1].argument);
  assert.equal(findWorkerUrlOperands(source).length,1);
  for (const source of [
    "let entry='./one.mjs';new Worker(entry,{type:'module'});",
    "const entry='./one.mjs';function start(entry){new Worker(entry,{type:'module'});}",
    "const entry='./one.mjs';function start(){let entry='./two.mjs';new Worker(entry,{type:'module'});}",
    "const entry=new URL('./one.mjs',import.meta.url);entry.pathname='/two.mjs';new Worker(entry,{type:'module'});",
    "import entry from './choice.mjs';new Worker(entry,{type:'module'});",
  ]) assert.deepEqual(findWorkerSites(source,{relative:true}),[]);
  assert.deepEqual(findWorkerSites("const entry='./one.js';new Worker(entry);",
    {sourceType:'script',relative:true}),[],'classic aliases retain their existing conservative scope policy');
});

test("relocated const worker choices keep selectors, observations and TDZ failures", async (t) => {
  const root = fixture({
    "modules/app.mjs": `
      export function start(flag, log) {
        const name = (log.push('select'), flag ? 'selected' : 'other');
        const entry = './' + name + '.mjs', alias = entry;
        log.push(entry);
        const worker = new Worker((log.push('argument'), alias),
          {type:'module',name:(log.push('options'),name)});
        log.push(entry); return worker;
      }
      export function early(log) {
        new Worker(entry,{type:'module',name:(log.push('options'),'early')});
        const entry = './selected.mjs';
      }`,
    "site/selected.mjs": "import {value} from './lib/value.mjs';postMessage(value);",
    "site/lib/value.mjs": "export const value=42;",
    "site/other.mjs": "postMessage(7);",
  });
  const built = await build(root), log = [];
  workerHost(t,pathToFileURL(path.join(built.outDir,'site/base.html')));
  fs.renameSync(path.join(root,'site'),path.join(root,'source-site-unavailable'));
  fs.renameSync(path.join(root,'modules'),path.join(root,'source-modules-unavailable'));
  assert.equal(await built.application.start(true,log).result,42);
  assert.equal(await built.application.start(false,log).result,7);
  assert.deepEqual(log,[
    'select','./selected.mjs','argument','options','./selected.mjs',
    'select','./other.mjs','argument','options','./other.mjs',
  ]);
  const before = log.slice();
  assert.throws(()=>built.application.early(log),ReferenceError);
  assert.deepEqual(log,before,'TDZ failure precedes options and worker construction');
});

test("module-relative URL operands can select immutable worker strings", async (t) => {
  const root = fixture({
    "modules/app.mjs": `
      const directory='./tasks/';
      export const start=flag=>{
        const file=flag?'selected':'other',entry=\`\${directory}\${file}.mjs\`;
        return new Worker(new URL(entry,import.meta.url),{type:'module'});
      };`,
    "modules/tasks/selected.mjs": "import {value} from './value.mjs';postMessage(value);",
    "modules/tasks/value.mjs": "export const value=42;",
    "modules/tasks/other.mjs": "postMessage(7);",
  });
  const built = await build(root);
  workerHost(t,pathToFileURL(path.join(built.outDir,'site/base.html')));
  fs.renameSync(path.join(root,'modules'),path.join(root,'source-modules-unavailable'));
  assert.equal(await built.application.start(true).result,42);
  assert.equal(await built.application.start(false).result,7);
});

test("nested worker graphs relocate const selectors in the originating realm", async (t) => {
  const root = fixture({
    "entry.mjs": "export const start=flag=>{const entry=flag?'./one.mjs?job=1#one':'./two.mjs';return new Worker(entry,{type:'module'});};",
    "one.mjs": "postMessage(1);",
    "two.mjs": "postMessage(2);",
  });
  const graph = buildModuleWorkerGraph(pathToFileURL(path.join(root,'entry.mjs')).href,
    {requireClosedRuntimeUrls:true});
  assert.equal(graph.entries.length,3);
  for (const file of graph.files) {
    const filename=path.join(root,'relocated',file.fileName);
    fs.mkdirSync(path.dirname(filename),{recursive:true});fs.writeFileSync(filename,file.source);
  }
  const original=globalThis.Worker, calls=[];
  globalThis.Worker=class {constructor(url,options){calls.push({url,options});}};
  t.after(()=>{if(original===undefined)delete globalThis.Worker;else globalThis.Worker=original;});
  const filename=pathToFileURL(path.join(root,'relocated',graph.entryFile));
  const application=await import(filename.href);
  fs.renameSync(path.join(root,'one.mjs'),path.join(root,'source-one-unavailable'));
  fs.renameSync(path.join(root,'two.mjs'),path.join(root,'source-two-unavailable'));
  application.start(true);application.start(false);
  for (const [index,name] of ['one.mjs?job=1#one','two.mjs'].entries()) {
    const entry=graph.entries.find(entry=>entry.url===pathToFileURL(path.join(root,name.split('?')[0])).href+(index===0?'?job=1#one':''));
    const expected=pathToFileURL(path.join(root,'relocated',entry.fileName)).href+(index===0?'?job=1#one':'');
    assert.equal(new URL(calls[index].url,filename).href,expected);
    assert.equal(calls[index].options.type,'module');
  }
});

test("worker selector dispatch preserves nested constructor edits and effect order", () => {
  const root=fixture({
    "index.html":'<script type="module" src="./entry.mjs"></script>',
    "side.mjs":"postMessage('side');", "one.mjs":"postMessage(1);", "two.mjs":"postMessage(2);",
  });
  const source=`
    const name=(log.push('initialize'),flag?'one':'two');
    const worker=new Worker(\`\${(new Worker('./side.mjs',{type:'module'}),'./')}\${name}.mjs\`,
      {type:'module',name:(log.push('options'),'outer')});
    log.push(name);`;
  const plugin=moduleWorkerRollupPlugin({documentUrl:pathToFileURL(path.join(root,'index.html')).href});
  const files=[];
  const output=plugin.transform.call({emitFile(file){files.push(file);return String(files.length);}},
    source,pathToFileURL(path.join(root,'entry.mjs')).href);
  assert.ok(output);
  for (const flag of [true,false]) {
    const log=[],calls=[];
    vm.runInNewContext(output.code,{flag,log,Worker:class {constructor(url,options){calls.push(url);log.push(options.name??'side');}}});
    assert.equal(calls.length,2);
    assert.deepEqual(log,['initialize','side','options','outer',flag?'one':'two']);
    for (const url of calls) assert.ok(files.some(file=>file.fileName===url.replace(/^\.\//,'')));
  }
});

test("one worker alias keeps source-type separation and shared-worker identity at each use", () => {
  const root=fixture({
    "index.html":'<script type="module" src="./entry.mjs"></script>',
    "worker.js":"postMessage(42);",
  });
  const plugin=moduleWorkerRollupPlugin({documentUrl:pathToFileURL(path.join(root,'index.html')).href});
  const files=[],host={emitFile(file){files.push(file);return String(files.length);}};
  const source=`const entry='./worker.js';
    new Worker(entry,{type:'module'});new Worker(entry);
    new SharedWorker(entry,{type:'module',name:'same'});log.push(entry);`;
  const first=plugin.transform.call(host,source,pathToFileURL(path.join(root,'modules/first.mjs')).href);
  const second=plugin.transform.call(host,`const entry='./worker.js';
    new SharedWorker(entry,{type:'module',name:'same'});log.push(entry);`,
    pathToFileURL(path.join(root,'other/second.mjs')).href);
  const calls=[],log=[];
  const context=()=>({log,Worker:class {constructor(url,options){calls.push({url,options});}},
    SharedWorker:class {constructor(url,options){calls.push({url,options});}}});
  vm.runInNewContext(first.code,context());vm.runInNewContext(second.code,context());
  assert.equal(calls.length,4);
  assert.notEqual(calls[0].url,calls[1].url,'classic and module script goals keep separate emitted files');
  assert.equal(calls[0].url,calls[2].url,'the same module graph does not acquire a different URL by consumer kind');
  assert.equal(calls[2].url,calls[3].url,'SharedWorker identity does not depend on the discovering parent module');
  assert.deepEqual(log,['./worker.js','./worker.js']);
  assert.equal(files.length,2);
});

test("relocated worker dependencies close finite imports and data without changing native evaluation", async (t) => {
  const root = fixture({
    "modules/app.mjs": `export const start=()=>new Worker('./tasks/main.mjs',{type:'module'});`,
    "site/tasks/main.mjs": `import '../../shared/helper.mjs';`,
    "shared/helper.mjs": `import {value,bump} from './state.mjs';
      const events=[], paths={chosen:'./lazy.mjs?mode=one#view',other:'./never.mjs',
        second:'./lazy.mjs?mode=two#view',json:'./settings.json?kind=json',body:'./body.txt?copy=1#bytes',wasm:'./empty.wasm'};
      const alias=paths, {body,wasm}=alias;
      const lazy=await import(alias[(events.push('select'),true?'chosen':'other')]);
      const again=await import(alias.chosen), distinct=await import(alias.second);
      const settings=await import(alias.json,{with:{type:(events.push('type'),'json')}});
      const sameSettings=await import(alias.json,{with:{type:'json'}});
      const entry=await (await fetch(alias[(events.push((await import(alias.chosen))===lazy?'nested':'wrong'),'body')],
        {method:'GET',headers:(events.push('headers'),{})})).text();
      const module=await (await fetch(new URL((events.push('asset'),body),import.meta.url))).text();
      const compiled=await WebAssembly.compileStreaming(fetch(new URL(wasm,import.meta.url)));
      const failures=[];
      try{await import(earlyImport,{with:(events.push('late-import-options'),{})});}catch(e){failures.push(e.name);}
      const earlyImport='./lazy.mjs?mode=one#view';
      try{fetch(earlyBody,{headers:(events.push('late-fetch-options'),{})});}catch(e){failures.push(e.name);}
      try{new URL(earlyBody,import.meta.url);}catch(e){failures.push(e.name);}
      const earlyBody='./body.txt';
      bump();postMessage({same:lazy===again,distinct:lazy!==distinct,values:[value,lazy.read(),distinct.read()],
        runs:globalThis.runs,settings:settings.default.value,sameSettings:settings.default===sameSettings.default,
        entry,module,wasm:WebAssembly.Module.exports(compiled),body,events,failures});`,
    "shared/state.mjs": `export let value=0;export const bump=()=>value++;`,
    "shared/lazy.mjs": `import {value} from './state.mjs';globalThis.runs=(globalThis.runs||0)+1;export const read=()=>value;`,
    "shared/never.mjs": `throw new Error('unselected module must not execute');`,
    "shared/settings.json": '{"value":42}',
    "site/tasks/body.txt": 'entry-relative bytes',
    "shared/body.txt": 'module-relative bytes',
    "shared/empty.wasm": Buffer.from([0,97,115,109,1,0,0,0]),
  });
  const output = root + '-output';
  const built = await buildApplication(path.join(root,'index.html'),output);
  assert.ok(built.emittedFiles.some(name=>name.startsWith('f3d-workers/')),'the complete worker graph is relocated');
  const relocated = output + '-relocated';
  fs.renameSync(output,relocated);
  fs.renameSync(root,root+'-source-unavailable');
  workerHost(t,pathToFileURL(path.join(relocated,'site/base.html')));
  const application = await import(pathToFileURL(path.join(relocated,built.entryFiles[0])).href);
  assert.deepEqual(await application.start().result,{
    same:true,distinct:true,values:[1,1,1],runs:2,settings:42,sameSettings:true,
    entry:'entry-relative bytes',module:'module-relative bytes',wasm:[],body:'./body.txt?copy=1#bytes',
    events:['select','type','nested','headers','asset'],failures:['ReferenceError','ReferenceError','ReferenceError'],
  });
});

test("imported worker selectors execute relocated and build-then-pack graphs without inheriting document maps", async (t) => {
  const root = fixture({
    "index.html": `<base href="site/base.html"><script type="importmap">{
      "imports":{"worker-routes":"../page-config.mjs"}}</script>
      <script type="module" src="../modules/app.mjs"></script>`,
    "page-config.mjs": `throw new Error('a page import map must not redirect worker configuration');`,
    "modules/app.mjs": `export const start=()=>new Worker('./tasks/main.mjs',{type:'module'});`,
    "site/tasks/main.mjs": `import '../../shared/runner.mjs';`,
    "shared/runner.mjs": `import {first,second,never,json,log,entry} from 'worker-routes';
      const initial=log.slice(), load=flag=>import((log.push('select:'+flag),flag?first:second));
      const a=await load(true), b=await load(false), again=await load(true);
      const unopened=()=>import(never);
      const config=await import(json,(log.push('options'),{with:{type:'json'}}));
      const sameConfig=await import(json,{with:{type:'json'}});
      a.bump();postMessage({initial,first,second,same:a===again,distinct:a!==b,
        sameConfig:config===sameConfig,values:[a.value,b.value,config.default.value,(await import(entry)).value],log});`,
    "node_modules/worker-routes/package.json": '{"name":"worker-routes","type":"module","exports":"./index.mjs"}',
    "node_modules/worker-routes/index.mjs": `export {default as first,second,never,json,log} from './values.mjs';
      export * from './actual.mjs';`,
    "node_modules/worker-routes/actual.mjs": `export const entry='./lazy.mjs';`,
    "node_modules/worker-routes/values.mjs": `export const log=[];await Promise.resolve(log.push('ready'));
      export default (log.push('first'),'./lazy.mjs?one#view');
      export const second='./lazy.mjs?two#view',never='./never.mjs',json='./settings.json';`,
    "shared/lazy.mjs": `export let value=7;export const bump=()=>++value;`,
    "shared/never.mjs": `throw new Error('unselected imports must stay lazy');`,
    "shared/settings.json": '{"value":42}',
  });
  const output=root+'-output', relocated=output+'-relocated', packed=root+'-packed.html';
  workerHost(t,pathToFileURL(path.join(relocated,'site/base.html')));
  const reference=await new Worker(pathToFileURL(path.join(root,'site/tasks/main.mjs')),{type:'module'}).result;
  assert.deepEqual(reference,{initial:['ready','first'],first:'./lazy.mjs?one#view',second:'./lazy.mjs?two#view',
    same:true,distinct:true,sameConfig:true,values:[8,7,42,7],
    log:['ready','first','select:true','select:false','select:true','options']});
  const built=await buildApplication(path.join(root,'index.html'),output);
  assert.ok(built.emittedFiles.some(file=>file.startsWith('f3d-workers/')),'imported selectors close the ordinary worker graph');
  packHtml(path.join(output,'index.html'),packed);
  fs.renameSync(root,root+'-source-unavailable');fs.renameSync(output,relocated);
  const application=await import(pathToFileURL(path.join(relocated,built.entryFiles[0])).href);
  assert.deepEqual(await application.start().result,reference);
  const html=fs.readFileSync(packed,'utf8'), standaloneUrl=/<script type="module" src="([^"]+)"/.exec(html)[1];
  fs.renameSync(relocated,relocated+'-unavailable');
  const standalone=await import(standaloneUrl);
  assert.deepEqual(await standalone.start().result,reference);
});

test("imported worker selectors use one frontend snapshot and remain part of worker budgets and watch inputs", () => {
  const root=fixture({
    'worker.mjs':`import {entry} from './config.ts'; export const load=()=>import(entry);`,
    'config.ts':`export const entry: string='./lazy.mjs';`,
    'lazy.mjs':`export const result=42;`,
  });
  const entry=pathToFileURL(path.join(root,'worker.mjs')).href, visits=new Map();
  const transformModule=(source,{url})=>{
    visits.set(url,(visits.get(url)??0)+1);return source.replace(': string','');
  };
  const graph=buildModuleWorkerGraph(entry,{transformModule});
  assert.equal(graph.moduleCount,3);
  for(const filename of ['worker.mjs','config.ts','lazy.mjs']) {
    assert.ok(graph.watchFiles.includes(path.join(root,filename)));
    assert.equal(visits.get(pathToFileURL(path.join(root,filename)).href),1);
  }
  const size=fs.statSync(path.join(root,'worker.mjs')).size+fs.statSync(path.join(root,'config.ts')).size;
  assert.throws(()=>buildModuleWorkerGraph(entry,{transformModule,maxBytes:size-1}),{code:'F3D_WORKER_BUDGET'});
  assert.throws(()=>buildModuleWorkerGraph(entry,{transformModule(source,{url}){
    if(url.endsWith('/config.ts'))throw new Error('frontend failed');return source;
  }}),{code:'F3D_SOURCE_TRANSFORM'});
});

test("imported worker resource selectors preserve document, realm and module bases through deployment and packing", async (t) => {
  const root=fixture({
    'index.html':`<base href="site/base.html"><script type="importmap">{"imports":{
      "page-routes":"../config/page.mjs","worker-routes":"../page-only.mjs"}}</script>
      <script type="module" src="../modules/app.mjs"></script>`,
    'page-only.mjs':`throw new Error('worker imports must not use the document map');`,
    'config/page.mjs':`export const log=[];
      export const documentEntry=(log.push('configuration'),'./tasks/main.mjs');
      export const moduleEntry='../site/tasks/main.mjs';`,
    'modules/app.mjs':`import {documentEntry,moduleEntry,log} from 'page-routes';
      export const start=module=>new Worker(module
        ?new URL((log.push('module'),moduleEntry),import.meta.url)
        :(log.push('document'),documentEntry),{type:'module',name:(log.push('options'),'resources')});
      export const observations=()=>({documentEntry,moduleEntry,log:log.slice()});`,
    'site/tasks/main.mjs':`import '../../shared/resources.mjs';`,
    'shared/resources.mjs':`import {body,other,asset,wasm,nested,log} from 'worker-routes';
      const initial=log.slice(), load=flag=>fetch((log.push('select:'+flag),flag?body:other),
        {headers:(log.push('headers'),{})});
      const first=await(await load(true)).text(),second=await(await load(false)).text();
      const bytes=await(await fetch(new URL((log.push('asset'),asset),import.meta.url))).text();
      const compiled=await WebAssembly.instantiateStreaming(fetch((log.push('wasm'),wasm)));
      const spawn=()=>new Worker(nested,{type:'module'});
      const failures=[];
      for(const operation of [()=>{fetch(selected);const selected=body;},
        ()=>{new URL(selected,import.meta.url);const selected=asset;},
        ()=>{new Worker(selected,{type:'module'});const selected=nested;}])
        try{operation()}catch(error){failures.push(error.name)}
      postMessage({initial,first,second,bytes,wasm:Object.keys(compiled.instance.exports),
        paths:[body,asset,wasm,nested],log,failures});`,
    'node_modules/worker-routes/package.json':'{"name":"worker-routes","type":"module","exports":"./index.mjs"}',
    'node_modules/worker-routes/index.mjs':`export {body,other,asset,wasm,nested,log} from './values.mjs';`,
    'node_modules/worker-routes/values.mjs':`export const log=[];
      export const body=(log.push('worker-configuration'),'./body.txt?copy=1#bytes');
      export const other='./other.txt',asset='./payload.txt',wasm='./solver.wasm',nested='./nested.mjs';`,
    'site/tasks/body.txt':'realm-relative first','site/tasks/other.txt':'realm-relative second',
    'site/tasks/solver.wasm':Buffer.from([0,97,115,109,1,0,0,0]),
    'site/tasks/nested.mjs':`postMessage('nested');`,
    'shared/payload.txt':'module-relative asset',
  });
  const output=root+'-output',relocated=output+'-relocated',packed=root+'-packed.html';
  workerHost(t,pathToFileURL(path.join(relocated,'site/base.html')));
  const expected=await new Worker(pathToFileURL(path.join(root,'site/tasks/main.mjs')),{type:'module'}).result;
  assert.deepEqual(expected,{initial:['worker-configuration'],first:'realm-relative first',second:'realm-relative second',
    bytes:'module-relative asset',wasm:[],paths:['./body.txt?copy=1#bytes','./payload.txt','./solver.wasm','./nested.mjs'],
    log:['worker-configuration','select:true','headers','select:false','headers','asset','wasm'],
    failures:['ReferenceError','ReferenceError','ReferenceError']});
  const built=await buildApplication(path.join(root,'index.html'),output);
  assert.ok(built.emittedFiles.some(file=>file.startsWith('f3d-workers/')));
  packHtml(path.join(output,'index.html'),packed);
  fs.renameSync(root,root+'-source-unavailable');fs.renameSync(output,relocated);
  const application=await import(pathToFileURL(path.join(relocated,built.entryFiles[0])).href);
  const first=application.start(false),second=application.start(true);
  assert.equal(first.url.href,second.url.href,'equivalent imported document/module selectors share one native entry');
  assert.deepEqual(await first.result,expected);assert.deepEqual(await second.result,expected);
  assert.deepEqual(application.observations(),{documentEntry:'./tasks/main.mjs',moduleEntry:'../site/tasks/main.mjs',
    log:['configuration','document','options','module','options']});
  const html=fs.readFileSync(packed,'utf8'),standaloneUrl=/<script type="module" src="([^"]+)"/.exec(html)[1];
  fs.renameSync(relocated,relocated+'-unavailable');
  const standalone=await import(standaloneUrl);
  assert.deepEqual(await standalone.start(false).result,expected);
  assert.deepEqual(await standalone.start(true).result,expected);
});

test("imported worker resource selectors reject mutable paths and retain frontend errors and budgets", () => {
  for(const use of ['fetch(entry);','new URL(entry,import.meta.url);','new Worker(entry,{type:"module"});']) {
    const root=fixture({'worker.mjs':`import {entry} from './config.mjs';${use}`,
      'config.mjs':`export let entry='./resource.mjs';`,'resource.mjs':'export const value=42;'});
    assert.throws(()=>buildModuleWorkerGraph(pathToFileURL(path.join(root,'worker.mjs')).href,
      {requireClosedRuntimeUrls:true}),{code:'F3D_WORKER_DYNAMIC_RESOURCE'});
  }
  const root=fixture({'worker.mjs':`import {entry} from './config.ts';fetch(entry);`,
    'config.ts':`export const entry: string='./body.txt';`,'body.txt':'bytes'});
  const entry=pathToFileURL(path.join(root,'worker.mjs')).href,visits=new Map();
  const transformModule=(source,{url})=>{visits.set(url,(visits.get(url)??0)+1);return source.replace(': string','');};
  const graph=buildModuleWorkerGraph(entry,{transformModule,requireClosedRuntimeUrls:true});
  assert.equal(graph.assetCount,1);assert.ok(graph.watchFiles.includes(path.join(root,'config.ts')));
  assert.equal(visits.get(pathToFileURL(path.join(root,'config.ts')).href),1);
  assert.throws(()=>buildModuleWorkerGraph(entry,{transformModule,maxBytes:32}),{code:'F3D_WORKER_BUDGET'});
  assert.throws(()=>buildModuleWorkerGraph(entry,{transformModule(source,{url}){
    if(url.endsWith('/config.ts'))throw new Error('frontend failed');return source;
  }}),{code:'F3D_SOURCE_TRANSFORM'});
});

test("imported worker selectors keep mutable and open exports outside relocation", () => {
  for(const [imported, config, selected] of [
    ["{entry}","export let entry='./lazy.mjs';",'entry'],
    ["{entry}","export const entry=readFromNetwork();",'entry'],
    ["{entry}","export * from './mutable.mjs';",'entry'],
    // Identical strings in distinct bindings still make the export ambiguous.
    ["{entry}","export * from './actual.mjs';export * from './other.mjs';",'entry'],
    ["{entry}","export const table={path:'./lazy.mjs'};export const entry=table.path;",'entry'],
  ]) {
    const root=fixture({'worker.mjs':`import ${imported} from './config.mjs';import(${selected});`,
      'config.mjs':config,'actual.mjs':"export const entry='./lazy.mjs';",'other.mjs':"export const entry='./lazy.mjs';",
      'mutable.mjs':"export let entry='./lazy.mjs';",'lazy.mjs':'export const value=42;'});
    assert.throws(()=>buildModuleWorkerGraph(pathToFileURL(path.join(root,'worker.mjs')).href),{code:'F3D_WORKER_DYNAMIC_IMPORT'});
  }
  const root=fixture({'worker.mjs':`import {entry} from './config.mjs';import(entry);`,
    'config.mjs':'export const entry = ;'});
  assert.throws(()=>buildModuleWorkerGraph(pathToFileURL(path.join(root,'worker.mjs')).href),error=>
    error.code==='F3D_WORKER_PARSE'&&error.url.endsWith('/config.mjs'));
});

test("worker dependency closure refuses mutable, escaped and shadowed selectors before publication", () => {
  const sources = [
    use=>`let target='./resource.mjs';${use('target')}`,
    use=>`const paths={file:'./resource.mjs'};paths.file='./other.mjs';${use('paths.file')}`,
    use=>`export const paths={file:'./resource.mjs'};${use('paths.file')}`,
    use=>`const paths={file:'./resource.mjs'};consume(paths);${use('paths.file')}`,
    use=>`const paths={file:'./resource.mjs'};${use('paths[unknown]')}`,
    use=>`const target='./resource.mjs';function start(target){${use('target')}}`,
  ];
  for (const [use,graphCode,packCode] of [
    [value=>`import(${value});`,'DYNAMIC_IMPORT','DYNAMIC_IMPORT_OPEN'],
    [value=>`fetch(${value});`,'DYNAMIC_RESOURCE','WORKER_FETCH'],
    [value=>`new URL(${value},import.meta.url);`,'DYNAMIC_RESOURCE','DYNAMIC_ASSET'],
  ]) for (const source of sources) {
    const root=fixture({
      'index.html':'<script type="module">new Worker("./worker.mjs",{type:"module"});</script>',
      'worker.mjs':source(use),'resource.mjs':'export const value=42;','other.mjs':'export const value=7;',
    });
    assert.throws(()=>buildModuleWorkerGraph(pathToFileURL(path.join(root,'worker.mjs')).href,
      {requireClosedRuntimeUrls:true}),{code:'F3D_WORKER_'+graphCode});
    const output=path.join(root,'packed.html');
    assert.throws(()=>packHtml(path.join(root,'index.html'),output),{code:packCode});
    assert.equal(fs.existsSync(output),false);
  }
  const classic=fixture({
    'index.html':'<script type="module">new Worker("./worker.js");</script>',
    'worker.js':`"use strict";const target='./resource.txt';fetch(target);`,'resource.txt':'bytes',
  });
  assert.throws(()=>buildWorkerGraph(pathToFileURL(path.join(classic,'worker.js')).href,
    {workerType:'classic',requireClosedRuntimeUrls:true}),{code:'F3D_WORKER_DYNAMIC_RESOURCE'});
  assert.throws(()=>packHtml(path.join(classic,'index.html'),path.join(classic,'packed.html')),{code:'WORKER_FETCH'});
});
