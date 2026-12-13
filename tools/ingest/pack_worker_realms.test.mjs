import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { spawnSync } from "node:child_process";
import { registerHooks } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker as Thread, isMainThread, parentPort, workerData } from "node:worker_threads";
import { packHtml } from "./pack_html.mjs";
import { buildApplication } from "./build_application.mjs";
import { buildWorkerGraph } from "./module_workers.mjs";

const dataURL = (source) => "data:text/javascript;base64," + Buffer.from(source).toString("base64");
const decode = (url) => Buffer.from(url.slice(url.indexOf(",") + 1).split("#")[0], "base64").toString();
const digest = (value) => createHash("sha256").update(value).digest("hex");

// TEST HOST ONLY: real Node threads, native ESM/JSON/Wasm and transfer lists.
// The adapter supplies browser-shaped events and synchronous file/data scripts.
// Blob URLs are read in their actual creating realm before sending source to a
// child thread, since Node's Blob registry is thread-local. Production output
// is executed verbatim; no Worker or loader shim is added to the packed HTML.
if (!isMainThread) {
  const nativeFetch = globalThis.fetch, children = new Set(), listeners = new Set(), inbox = [];
  const NativeRequest = globalThis.Request, requestIds = new WeakMap();
  const requestAudit = globalThis.__f3dRequestAudit = { constructed: 0, inputs: [] };
  // Native Request owns validation/options. The test host only supplies the
  // browser's worker-entry base, which Node's constructor does not have.
  globalThis.Request = class extends NativeRequest {
    constructor(input, options) {
      super(input instanceof NativeRequest ? input : new URL(String(input), workerData.entryUrl), options);
      requestIds.set(this, ++requestAudit.constructed);
    }
  };
  let ready = false, start;
  const started = new Promise((resolve) => { start = resolve; });
  function dispatch(value) {
    const event = { data: value };
    globalThis.onmessage?.(event);
    for (const listener of listeners) listener(event);
  }
  globalThis.self = globalThis;
  globalThis.onmessage = null;
  globalThis.addEventListener = (name, listener) => { if (name === "message") listeners.add(listener); };
  globalThis.removeEventListener = (name, listener) => { if (name === "message") listeners.delete(listener); };
  globalThis.postMessage = (value, transfer = []) => parentPort.postMessage({ event: "message", value }, transfer);
  globalThis.fetch = async (input, options) => {
    const request = input instanceof NativeRequest ? input : null;
    if (request) requestAudit.inputs.push(requestIds.get(request) ?? null);
    const url = new URL(request ? request.url : String(input), workerData.entryUrl);
    if (url.protocol !== "file:") return nativeFetch(request ?? url, options);
    const mime = url.pathname.endsWith(".wasm") ? "application/wasm" :
      url.pathname.endsWith(".json") ? "application/json" : "application/octet-stream";
    if (request) {
      // Node cannot fetch file URLs. Native data fetch still owns RequestInit
      // overrides, aborts, integrity, cloning and body consumption. Packed
      // requests reach nativeFetch above without this test-host conversion.
      const body = `data:${mime};base64,${fs.readFileSync(url).toString("base64")}`;
      return nativeFetch(new NativeRequest(body, request), options);
    }
    return new Response(fs.readFileSync(url), { headers: { "content-type": mime } });
  };
  function script(source, url) {
    vm.runInThisContext(source, { filename: url,
      importModuleDynamically: vm.constants.USE_MAIN_CONTEXT_DEFAULT_LOADER });
  }
  globalThis.importScripts = (...inputs) => {
    const urls = inputs.map(String);
    if (workerData.kind !== "classic") throw new TypeError("Module workers cannot importScripts");
    for (const value of urls) {
      const url = new URL(value, workerData.entryUrl);
      script(url.protocol === "data:" ? decode(url.href) : fs.readFileSync(url, "utf8"), url.href);
    }
  };
  class WorkerHost {
    constructor(input, options = {}) {
      this.url = new URL(String(input), workerData.entryUrl);
      this.options = options;
      this.listeners = new Set();
      let settled;
      this.ready = new Promise((resolve) => { settled = resolve; });
      this.thread = new Thread(new URL(import.meta.url), { workerData: {
        entryUrl: this.url.href, kind: options?.type ?? "classic",
      } });
      children.add(this);
      this.thread.on("message", ({ event, value }) => {
        if (event === "message") {
          const message = { data: value };
          this.onmessage?.(message);
          for (const listener of this.listeners) listener(message);
        } else if (event === "ready") settled();
        else if (event === "failure") { settled(); this.onerror?.(new Error(value)); }
      });
      this.thread.on("error", (error) => { settled(); this.onerror?.(error); });
      this.thread.on("exit", settled);
      const load = async () => {
        if (this.url.protocol === "blob:")
          return { source: await (await nativeFetch(this.url)).text() };
        return { url: this.url.href };
      };
      load().then((entry) => this.thread.postMessage({ event: "start", ...entry }),
        (error) => this.onerror?.(error));
    }
    addEventListener(name, listener) { if (name === "message") this.listeners.add(listener); }
    postMessage(value, transfer = []) { this.thread.postMessage({ event: "message", value }, transfer); }
    terminate() {
      // Avoid a Node/V8 isolate-disposal race with native module fulfillment.
      // Tests still transfer/post synchronously; only host teardown waits for
      // the child harness to finish its initial module evaluation.
      return this.ready.then(() => this.thread.terminate()).finally(() => children.delete(this));
    }
  }
  globalThis.Worker = WorkerHost;
  parentPort.on("message", (message) => {
    if (message.event === "start") start(message);
    else if (message.event === "message") {
      if (ready) dispatch(message.value); else inbox.push(message.value);
    }
  });
  try {
    const entry = workerData.driver ? workerData : await started;
    if (workerData.driver) {
      registerHooks({ resolve(specifier, context, next) {
        return next(workerData.imports?.[specifier] ?? specifier, context);
      } });
      const main = await import(entry.url);
      parentPort.postMessage({ event: "result", value: await main.run() });
      await Promise.all([...children].map((child) => child.terminate()));
      parentPort.close();
    } else {
      if (workerData.kind === "classic") {
        const source = entry.source ?? (entry.url.startsWith("data:") ? decode(entry.url) : fs.readFileSync(new URL(entry.url), "utf8"));
        script(source, entry.url ?? workerData.entryUrl);
      } else await import(entry.url ?? dataURL(entry.source));
      ready = true;
      for (const value of inbox) dispatch(value);
      setImmediate(() => parentPort.postMessage({ event: "ready" }));
    }
  } catch (error) {
    parentPort.postMessage({ event: "failure", value: error.stack });
    await Promise.all([...children].map((child) => child.terminate()));
    parentPort.close();
  }
} else {
  function fixture(t, files, options = {}) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-pack-realms-"));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const source = path.join(root, "source"), output = path.join(root, "packed.html");
    const inputs = { "index.html": '<script type="module" src="app.mjs"></script>', ...files };
    for (const [name, value] of Object.entries(inputs)) {
      const file = path.join(source, name);
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, value);
    }
    return { root, source, output, inputs,
      pack() { return packHtml(path.join(source, "index.html"), output, options); },
      original: { driver: true, kind: "document", entryUrl: pathToFileURL(path.join(source, "index.html")).href,
        url: pathToFileURL(path.join(source, "app.mjs")).href },
      emitted(file = output) {
        const html = fs.readFileSync(file, "utf8");
        return { driver: true, kind: "document", entryUrl: pathToFileURL(file).href,
          url: /<script type="module" src="([^"]+)"/.exec(html)[1],
          imports: JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)[1]).imports };
      },
    };
  }
  async function execute(entry) {
    const thread = new Thread(new URL(import.meta.url), { workerData: entry });
    let timer, result, received = false;
    try {
      return await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error("Worker graph execution timed out")), 10000);
        thread.on("message", ({ event, value }) => {
          if (event === "result") { result = value; received = true; }
          else if (event === "failure") reject(new Error(value));
        });
        thread.once("error", reject);
        thread.once("exit", (code) => code === 0 && received ? resolve(result) :
          reject(new Error(`Driver exited without result: ${code}`)));
      });
    } finally { clearTimeout(timer); await thread.terminate(); }
  }
  async function equivalent(t, files, expected) {
    const f = fixture(t, files);
    assert.deepEqual(await execute(f.original), expected, "original application result");
    const report = f.pack(), emitted = f.emitted();
    for (const [name, bytes] of Object.entries(f.inputs))
      assert.deepEqual(fs.readFileSync(path.join(f.source, name)), Buffer.from(bytes));
    fs.renameSync(f.source, path.join(f.root, "source-unavailable"));
    assert.deepEqual(await execute(emitted), expected, "packed result with source directory unavailable");
    return { f, report, emitted };
  }
  const driver = (body) => `export async function run(){${body}}`;
  const receive = `const receive=w=>new Promise((resolve,reject)=>{w.onmessage=e=>{w.terminate();resolve(e.data)};w.onerror=reject;});`;

  for (const outer of ["classic", "module"]) for (const inner of ["classic", "module"]) {
    test(`native threads: ${outer} parent constructs a ${inner} child and transfers buffers`, async (t) => {
      await equivalent(t, {
        "app.mjs": driver(`${receive}const w=new Worker(new URL('./parent.mjs',import.meta.url),{type:'${outer}'});
          const done=receive(w);const a=new Uint8Array([20,22]);w.postMessage(a.buffer,[a.buffer]);return [a.byteLength,await done];`),
        "parent.mjs": `onmessage=e=>{const a=new Uint8Array(e.data);const w=new Worker('./child.mjs',{type:'${inner}'});
          w.onmessage=e=>{w.terminate();postMessage([a.byteLength,e.data])};w.onerror=e=>{throw e};w.postMessage(a.buffer,[a.buffer]);};`,
        "child.mjs": `onmessage=e=>{const a=new Uint8Array(e.data);postMessage(a[0]+a[1]);};`,
      }, [0, [0, 42]]);
    });
  }

  test("native threads: three mixed levels retain independent worker globals", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./top.mjs',{type:'module'}));`),
      "top.mjs": `const results=[];for(let i=0;i<2;i++){const w=new Worker('./middle.js');w.onmessage=e=>{
        results.push(e.data);w.terminate();if(results.length===2)postMessage(results.sort());};}`,
      "middle.js": `self.count=(self.count||0)+1;const w=new Worker('./bottom.mjs',{type:'module'});
        w.onmessage=e=>{w.terminate();postMessage(count+e.data);};`,
      "bottom.mjs": `self.count=(self.count||0)+1;postMessage(count);`,
    }, [2, 2]);
  });

  test("shared ESM helper resolves fetch and nested worker strings from each worker entry", async (t) => {
    const { report } = await equivalent(t, {
      "app.mjs": driver(`${receive}return Promise.all([receive(new Worker('./a/main.mjs',{type:'module'})),receive(new Worker('./b/main.mjs',{type:'module'}))]);`),
      "a/main.mjs": `import '../shared/helper.mjs';`, "b/main.mjs": `import '../shared/helper.mjs';`,
      "shared/helper.mjs": `import config from './module.json' with {type:'json'};
        const value=await (await fetch('./config.json')).json();const w=new Worker('./child.mjs',{type:'module'});
        w.onmessage=e=>{w.terminate();postMessage([config.tag,value.tag,e.data])};`,
      "shared/module.json": '{"tag":"module"}',
      "a/config.json": '{"tag":"a"}', "b/config.json": '{"tag":"b"}',
      "a/child.mjs": `postMessage('a-child');`, "b/child.mjs": `postMessage('b-child');`,
    }, [["module", "a", "a-child"], ["module", "b", "b-child"]]);
    assert.equal(report.workerCount, 4);
  });

  test("finite worker dependencies and data execute offline before and after a normal build", async (t) => {
    const f = fixture(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./tasks/main.mjs',{type:'module'}));`),
      "tasks/main.mjs": `import '../shared/helper.mjs';`,
      "shared/helper.mjs": `const events=[],paths={module:'./lazy.mjs?identity=one',other:'./never.mjs',
          second:'./lazy.mjs?identity=two',body:'./body.txt?kind=text#body',wasm:'./empty.wasm',json:'./config.json'};
        const alias=paths,{body,wasm}=alias;
        const lazy=await import(alias[(events.push('select'),true?'module':'other')]);
        const same=await import(alias.module),other=await import(alias.second);
        const config=await import(alias.json,{with:{type:(events.push('type'),'json')}});
        const entry=await (await fetch(alias[(events.push((await import(alias.module))===lazy?'nested':'wrong'),'body')],
          {method:'GET',headers:(events.push('headers'),{})})).text();
        const module=await (await fetch(new URL((events.push('asset'),body),import.meta.url))).text();
        const compiled=await WebAssembly.compileStreaming(fetch(new URL(wasm,import.meta.url)));
        const failures=[];
        try{await import(early,{with:(events.push('late-options'),{})});}catch(e){failures.push(e.name);}
        const early='./lazy.mjs?identity=one';
        try{fetch(earlyBody);}catch(e){failures.push(e.name);}
        try{new URL(earlyBody,import.meta.url);}catch(e){failures.push(e.name);}
        const earlyBody='./body.txt';
        postMessage({same:lazy===same,distinct:lazy!==other,runs:globalThis.runs,config:config.default.value,
          entry,module,wasm:WebAssembly.Module.exports(compiled),body,events,failures});`,
      "shared/lazy.mjs": `globalThis.runs=(globalThis.runs||0)+1;export const value=42;`,
      "shared/never.mjs": `throw new Error('unselected module');`,
      "shared/config.json": '{"value":42}',
      "tasks/body.txt": 'entry bytes', "shared/body.txt": 'module bytes',
      "shared/empty.wasm": Buffer.from([0,97,115,109,1,0,0,0]),
    });
    const expected={same:true,distinct:true,runs:2,config:42,entry:'entry bytes',module:'module bytes',
      wasm:[],body:'./body.txt?kind=text#body',events:['select','type','nested','headers','asset'],
      failures:['ReferenceError','ReferenceError','ReferenceError']};
    assert.deepEqual(await execute(f.original),expected,'native source execution');
    f.pack();
    const packed=f.emitted();
    fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
    assert.deepEqual(await execute(packed),expected,'standalone execution with source unavailable');
    fs.renameSync(path.join(f.root,'source-unavailable'),f.source);
    const built=await buildApplication(path.join(f.source,'index.html'),path.join(f.root,'build'));
    const builtPacked=path.join(f.root,'built-packed.html');
    packHtml(path.join(built.outDir,built.htmlFile),builtPacked);
    const packedBuild=f.emitted(builtPacked);
    fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
    fs.renameSync(built.outDir,path.join(f.root,'build-unavailable'));
    assert.deepEqual(await execute(packedBuild),expected,'packed normal build with both source and build unavailable');
  });

  test("worker glTF fetches retain JSON bytes and resolve buffer and image URIs from the worker entry", async t => {
    const json = '{"asset":{"version":"2.0"}, "buffers":[{"uri":"mesh.bin?part=1"}],"images":[{"uri":"map.png"}]}\n';
    const f = fixture(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./jobs/main.js'));`),
      "jobs/main.js": "importScripts('./lib/decode.js');",
      "jobs/lib/decode.js": `(async()=>{
        const model=await (await fetch('./models/a.gltf')).json();
        const events=[];
        const mesh=await (await fetch(model.buffers[0].uri,{headers:(events.push('mesh'),{})})).arrayBuffer();
        const image=await (await fetch(model.images[0].uri)).arrayBuffer();
        const raw=await (await fetch('./models/a.gltf')).text();
        postMessage([[...new Uint8Array(mesh)],[...new Uint8Array(image)],raw,events]);
      })();`,
      "jobs/models/a.gltf": json, "jobs/mesh.bin": Buffer.from([1,0,255]), "jobs/map.png": Buffer.from([137,80]),
      "jobs/models/mesh.bin": "wrong base", "jobs/lib/map.png": "wrong base",
    });
    const expected = [[1,0,255],[137,80],json,["mesh"]];
    assert.deepEqual(await execute(f.original), expected);
    f.pack();
    const direct = f.emitted();
    const built = await buildApplication(path.join(f.source,"index.html"),path.join(f.root,"build"));
    const htmlFile = path.join(built.outDir,built.htmlFile), entryUrl = pathToFileURL(htmlFile).href;
    const modulePath = /<script type="module" src="([^"]+)"/.exec(fs.readFileSync(htmlFile,"utf8"))[1];
    fs.renameSync(f.source,path.join(f.root,"source-unavailable"));
    assert.deepEqual(await execute({driver:true,kind:"document",entryUrl,url:new URL(modulePath,entryUrl).href}),expected);
    const output = path.join(f.root,"built-packed.html");
    packHtml(htmlFile,output);
    fs.renameSync(built.outDir,path.join(f.root,"build-unavailable"));
    assert.deepEqual(await execute(direct),expected);
    assert.deepEqual(await execute(f.emitted(output)),expected);
  });

  test("open and mutable worker model URI reads stay on the original host route", t => {
    for (const use of ["observe(model);fetch(model.buffers[0].uri)", "fetch(model.buffers[i].uri)",
      "model.buffers[0].uri='./other';fetch(model.buffers[0].uri)", "fetch(model.images[0].uri)",
      "fetch(model.buffers[0].uri,{method:'POST'})"]) {
      const f = fixture(t, {"app.mjs":"new Worker('./job.mjs',{type:'module'});",
        "job.mjs":`const model=await (await fetch('./a.gltf')).json();${use};`,
        "a.gltf":'{"buffers":[{"uri":"mesh.bin"}]}', "mesh.bin":"bytes"});
      assert.throws(()=>buildWorkerGraph(pathToFileURL(path.join(f.source,"job.mjs")).href,
        {workerType:"module",requireClosedRuntimeUrls:true}),e=>/^F3D_WORKER_(DYNAMIC_RESOURCE|FETCH)$/.test(e.code),use);
      assert.throws(()=>f.pack(),{code:"WORKER_FETCH"},use);
      assert.equal(fs.existsSync(f.output),false);
    }
    const f = fixture(t, {"app.mjs":"new Worker('./job.mjs',{type:'module'});",
      "job.mjs":"import './change.mjs';const model=await (await fetch('./a.gltf')).json();fetch(model.buffers[0].uri);",
      "change.mjs":"const proto=Response.prototype;proto.json=async()=>({buffers:[{uri:'other.bin'}]});",
      "a.gltf":'{"buffers":[{"uri":"mesh.bin"}]}', "mesh.bin":"bytes"});
    assert.throws(()=>buildWorkerGraph(pathToFileURL(path.join(f.source,"job.mjs")).href,
      {workerType:"module",requireClosedRuntimeUrls:true}),{code:"F3D_WORKER_BINDING"});
    assert.throws(()=>f.pack(),{code:"WORKER_BINDING"});
  });

  test("worker Request resources preserve native identity, effects and realm/module bases through all builds", async (t) => {
    const moduleBytes = [0, 1, 0, 0, 255, 254, 128];
    const f = fixture(t, {
      "app.mjs": driver(`${receive}return Promise.all([
        receive(new Worker('./a/main.mjs',{type:'module'})),receive(new Worker('./b/main.mjs',{type:'module'}))]);`),
      "a/main.mjs": "import '../shared/helper.mjs';", "b/main.mjs": "import '../shared/helper.mjs';",
      "shared/paths.mjs": `export const left='./payload.css?entry=left#bytes',right='./alternate.css?entry=right#bytes';`,
      "shared/helper.mjs": `import {left,right} from './paths.mjs';
        const events=[],rows=[];
        for(const flag of [true,false]){
          const request=new Request((events.push('url:'+flag),flag?left:right),
            (events.push('init:'+flag),{method:(events.push('method:'+flag),'get'),headers:(events.push('headers:'+flag),{})}));
          const alias=(events.push('alias:'+flag),request);
          const first=await fetch(alias,(events.push('fetch-a:'+flag),{}));
          const second=await self.fetch(request,(events.push('fetch-b:'+flag),{}));
          rows.push([Array.from(new Uint8Array(await first.arrayBuffer())),
            Array.from(new Uint8Array(await second.clone().arrayBuffer()))]);
        }
        const module=Array.from(new Uint8Array(await (await fetch(new globalThis.Request(
          new URL((events.push('module-url'),'./payload.css?module=1#bytes'),import.meta.url),
          (events.push('module-init'),{headers:(events.push('module-headers'),{})})),
          (events.push('module-fetch'),{}))).arrayBuffer()));
        const wasm=await WebAssembly.compileStreaming(fetch(new Request(new URL('./empty.wasm',import.meta.url))));
        const controller=new AbortController(),reason=new Error('stopped'),failures=[];
        const aborted=new Request(left,{signal:controller.signal});controller.abort(reason);
        try{await fetch(aborted);}catch(error){failures.push(error===reason);}
        const recovered=Array.from(new Uint8Array(await (await fetch(aborted,{signal:new AbortController().signal})).arrayBuffer()));
        try{await fetch(new Request(left,{integrity:'sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA='}));}
        catch(error){failures.push(error.name);}
        try{await fetch(new Request(left,{body:(events.push('invalid-body'),'invalid GET body')}));}
        catch(error){failures.push(error.name);}
        try{fetch(new Request(early,{headers:(events.push('late-options'),{})}));}
        catch(error){failures.push(error.name);}
        const early='./payload.css';
        postMessage({rows,module,recovered,wasm:WebAssembly.Module.exports(wasm),events,failures,audit:globalThis.__f3dRequestAudit});`,
      "shared/payload.css": Buffer.from(moduleBytes),
      "shared/empty.wasm": Buffer.from([0,97,115,109,1,0,0,0]),
      "a/payload.css": Buffer.from([1,255,2]), "a/alternate.css": Buffer.from([3,254,4]),
      "b/payload.css": Buffer.from([5,253,6]), "b/alternate.css": Buffer.from([7,252,8]),
    });
    const result = (left, right) => ({rows:[[left,left],[right,right]],module:moduleBytes,recovered:left,wasm:[],
      events:[...['true','false'].flatMap(flag=>['url','init','method','headers','alias','fetch-a','fetch-b'].map(name=>`${name}:${flag}`)),
        'module-url','module-init','module-headers','module-fetch','invalid-body'],
      failures:[true,'TypeError','TypeError','ReferenceError'],audit:{constructed:6,inputs:[1,1,2,2,3,4,5,5,6]}});
    const expected = [result([1,255,2],[3,254,4]),result([5,253,6],[7,252,8])];
    assert.deepEqual(await execute(f.original),expected,'source native Request behavior');
    f.pack();const direct=f.emitted();
    const built=await buildApplication(path.join(f.source,'index.html'),path.join(f.root,'build'));
    const htmlFile=path.join(built.outDir,built.htmlFile),entryUrl=pathToFileURL(htmlFile).href;
    const modulePath=/<script type="module" src="([^"]+)"/.exec(fs.readFileSync(htmlFile,'utf8'))[1];
    fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
    assert.deepEqual(await execute({driver:true,kind:'document',entryUrl,url:new URL(modulePath,entryUrl).href}),expected,
      'relocated Requests with original source unavailable');
    const output=path.join(f.root,'built-packed.html');packHtml(htmlFile,output);const packedBuild=f.emitted(output);
    fs.renameSync(built.outDir,path.join(f.root,'build-unavailable'));
    assert.deepEqual(await execute(direct),expected,'direct-packed Request bytes and native errors');
    assert.deepEqual(await execute(packedBuild),expected,'build-packed Requests with both trees unavailable');
  });

  test("classic direct Request construction retains finite selectors and native option ordering", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./tasks/main.js'));`),
      "tasks/main.js": `(async()=>{const events=[],flag=false;
        const body=await(await self.fetch(new self.Request((events.push('url'),flag?'./left.txt':'./right.txt'),
          (events.push('init'),{method:(events.push('method'),'GET'),headers:(events.push('headers'),{})})),
          (events.push('fetch'),{}))).text();postMessage({body,events,audit:globalThis.__f3dRequestAudit});})();`,
      "tasks/left.txt": "left", "tasks/right.txt": "right",
    },{body:'right',events:['url','init','method','headers','fetch'],audit:{constructed:1,inputs:[1]}});
  });

  test("unclosed worker Requests and cross-module host mutations refuse before publication", t => {
    const cases = [
      ['POST Request',`fetch(new Request('./body.css',{method:'POST'}));`],
      ['POST override',`fetch(new Request('./body.css'),{method:'POST'});`],
      ['escaped Request',`const request=new Request('./body.css');observe(request);fetch(request);`],
      ['observed Request URL',`const request=new Request('./body.css');observe(request.url);fetch(request);`],
      ['runtime URL',`fetch(new Request(runtimeUrl));`],
      ['classic const alias',`const request=new Request('./body.css');const alias=request;fetch(alias);`,'classic'],
    ];
    for(const [name,body,kind='module'] of cases){
      const f=fixture(t,{'app.mjs':`new Worker('./root.js',{type:'${kind}'});`,'root.js':body,'body.css':'bytes'});
      assert.throws(()=>buildWorkerGraph(pathToFileURL(path.join(f.source,'root.js')).href,
        {workerType:kind,requireClosedRuntimeUrls:true}),error=>/^F3D_WORKER_(?:DYNAMIC_RESOURCE|FETCH|BINDING)$/.test(error.code),name);
      assert.throws(()=>f.pack(),error=>/^(?:WORKER_FETCH|WORKER_BINDING|FETCH_URL)$/.test(error.code),name);
      assert.equal(fs.existsSync(f.output),false,name);
    }
    for(const mutation of [
      `self.Request=class {};`,
      `globalThis.fetch=()=>{};`,
      `Object.prototype.method='POST';`,
      `const define=Object.defineProperty;define(self,'Request',{value:class {}});`,
      `const set=Reflect.set;set(globalThis,'fetch',()=>{});`,
      `const prototype=Object.prototype,define=Object.defineProperty;define(prototype,'method',{value:'POST'});`,
    ]){
      const f=fixture(t,{'app.mjs':`new Worker('./root.mjs',{type:'module'});`,
        'root.mjs':`import './mutation.mjs';const request=new Request('./body.css');fetch(request);`,
        'mutation.mjs':mutation,'body.css':'bytes'});
      assert.throws(()=>buildWorkerGraph(pathToFileURL(path.join(f.source,'root.mjs')).href,
        {requireClosedRuntimeUrls:true}),error=>/^F3D_WORKER_(?:DYNAMIC_RESOURCE|FETCH|BINDING)$/.test(error.code),mutation);
      assert.throws(()=>f.pack(),error=>/^(?:WORKER_FETCH|WORKER_BINDING|FETCH_URL)$/.test(error.code),mutation);
      assert.equal(fs.existsSync(f.output),false,mutation);
    }
  });

  test("uninspected worker modules cannot authorize native Request relocation", async t => {
    const patch = dataURL(`globalThis.Request=class {constructor(url){globalThis.observed=url;}};
      globalThis.fetch=async()=>new Response('custom host');`);
    const f=fixture(t,{
      'app.mjs':driver(`${receive}return receive(new Worker('./root.mjs',{type:'module'}));`),
      'root.mjs':`import ${JSON.stringify(patch)};await fetch(new Request('./body.css'));postMessage(globalThis.observed);`,
      'body.css':'opaque response',
    });
    assert.equal(await execute(f.original),'./body.css','uninspected code receives the authored constructor value');
    assert.throws(()=>buildWorkerGraph(pathToFileURL(path.join(f.source,'root.mjs')).href),
      {code:'F3D_WORKER_DYNAMIC_RESOURCE'},'the open module-URL profile cannot prove its Request host');
    const built=await buildApplication(path.join(f.source,'index.html'),path.join(f.root,'build'));
    const code=fs.readFileSync(path.join(built.outDir,built.entryFiles[0]),'utf8');
    assert.ok(code.includes('./root.mjs'),'normal document strings retain their original networked route');
    assert.equal(built.emittedFiles.some(name=>name.startsWith('f3d-workers/')),false,'no partially transformed worker emitted');
  });

  test("prepared worker cycles retain TDZ, live bindings, lazy execution and per-realm resource bases", async t => {
    const moduleBytes=[0,255,128,1];
    const f=fixture(t,{
      'app.mjs':driver(`${receive}return Promise.all([
        receive(new Worker('./a/main.mjs',{type:'module'})),receive(new Worker('./b/main.mjs',{type:'module'}))]);`),
      'a/main.mjs':`import {run} from '../shared/run.mjs';run();`,
      'b/main.mjs':`import {run} from '../shared/run.mjs';run();`,
      'shared/state.mjs':`export const events=['state'],singleton={};
        globalThis.__cycleStateRuns=(globalThis.__cycleStateRuns||0)+1;export const stateRuns=globalThis.__cycleStateRuns;`,
      'shared/a.mjs':`import {read} from './b.mjs';import {events,singleton} from './state.mjs';
        events.push('a');export let value=1;export const tokenA=singleton;
        export function bump(){value++;}export function hoisted(){return 'hoisted';}
        export function roundTrip(){return read();}`,
      'shared/b.mjs':`import {value,hoisted} from './a.mjs';import {events,singleton} from './state.mjs';
        events.push('b');let tdz;try{tdz=value;}catch(error){tdz=error.name;}
        events.push(hoisted());export {tdz};export const tokenB=singleton;export function read(){return value;}`,
      'shared/lazy.mjs':`import {value,bump} from './a.mjs';import {events} from './state.mjs';
        events.push('lazy');bump();export const observed=value;export function lazyBump(){bump();}
        export {singleton as token} from './state.mjs';`,
      'shared/run.mjs':`import {value,bump,tokenA,roundTrip} from './a.mjs';
        import {read,tdz,tokenB} from './b.mjs';import {events,singleton,stateRuns} from './state.mjs';
        export async function run(){
          events.push('run');const initial={value:read(),events:events.slice(),tdz};
          const lazy=await import('./lazy.mjs'),again=await import('./lazy.mjs');
          lazy.lazyBump();bump();
          const entry=Array.from(new Uint8Array(await(await fetch(new Request('./entry.bin'))).arrayBuffer()));
          const module=Array.from(new Uint8Array(await(await fetch(new Request(
            new URL((events.push('asset'),'./asset.css'),import.meta.url)))).arrayBuffer()));
          const nested=await new Promise((resolve,reject)=>{const worker=new Worker('./child.mjs',{type:'module'});
            worker.onmessage=event=>{worker.terminate();resolve(event.data);};worker.onerror=reject;});
          postMessage({initial,events,value,read:read(),roundTrip:roundTrip(),entry,module,nested,stateRuns,
            singleton:tokenA===tokenB&&tokenA===singleton&&lazy.token===singleton,
            lazy:{same:lazy===again,observed:lazy.observed,native:Object.getPrototypeOf(lazy)===null&&
              Object.getOwnPropertyDescriptor(lazy,'observed').writable===true}});
        }`,
      'a/child.mjs':`import {bump,tokenA} from '../shared/a.mjs';import {read,tdz,tokenB} from '../shared/b.mjs';
        import {events,stateRuns} from '../shared/state.mjs';const initial=read();bump();
        postMessage({initial,value:read(),tdz,singleton:tokenA===tokenB,stateRuns,events});`,
      'b/child.mjs':`import {bump,tokenA} from '../shared/a.mjs';import {read,tdz,tokenB} from '../shared/b.mjs';
        import {events,stateRuns} from '../shared/state.mjs';const initial=read();bump();
        postMessage({initial,value:read(),tdz,singleton:tokenA===tokenB,stateRuns,events});`,
      'a/entry.bin':Buffer.from([10,11]),'b/entry.bin':Buffer.from([20,21]),
      'shared/asset.css':Buffer.from(moduleBytes),
    });
    const events=['state','b','hoisted','a'];
    const result=entry=>({initial:{value:1,events:[...events,'run'],tdz:'ReferenceError'},
      events:[...events,'run','lazy','asset'],value:4,read:4,roundTrip:4,entry,module:moduleBytes,
      nested:{initial:1,value:2,tdz:'ReferenceError',singleton:true,stateRuns:1,events},stateRuns:1,
      singleton:true,lazy:{same:true,observed:2,native:true}});
    const expected=[result([10,11]),result([20,21])];
    assert.deepEqual(await execute(f.original),expected,'native cyclic source behavior');
    assert.throws(()=>f.pack(),{code:'WORKER_MODULE_CYCLE'},'direct synchronous packing retains its cycle boundary');
    const normal=await buildApplication(path.join(f.source,'index.html'),path.join(f.root,'normal'));
    const prepared=await buildApplication(path.join(f.source,'index.html'),path.join(f.root,'prepared'),
      {prepareStandaloneWorkers:true});
    fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
    for(const built of [normal,prepared]){
      const htmlFile=path.join(built.outDir,built.htmlFile),entryUrl=pathToFileURL(htmlFile).href;
      const modulePath=/<script type="module" src="([^"]+)"/.exec(fs.readFileSync(htmlFile,'utf8'))[1];
      assert.deepEqual(await execute({driver:true,kind:'document',entryUrl,url:new URL(modulePath,entryUrl).href}),expected,
        built===normal?'ordinary build retains native cycles':'prepared cycle chunks preserve source behavior');
    }
    assert.throws(()=>packHtml(path.join(normal.outDir,normal.htmlFile),path.join(f.root,'normal-packed.html')),
      {code:'WORKER_MODULE_CYCLE'});
    packHtml(path.join(prepared.outDir,prepared.htmlFile),f.output);const packed=f.emitted();
    fs.renameSync(normal.outDir,path.join(f.root,'normal-unavailable'));
    fs.renameSync(prepared.outDir,path.join(f.root,'prepared-unavailable'));
    assert.deepEqual(await execute(packed),expected,'standalone worker cycles execute without source or build files');
  });

  test("worker cycle preparation rejects namespace, async, lazy-only and interleaved evaluation boundaries", async t => {
    const base={
      'root.mjs':`import {value} from './a.mjs';postMessage(value);`,
      'a.mjs':`import {read} from './b.mjs';export let value=1;export function probe(){return read();}`,
      'b.mjs':`import {value} from './a.mjs';export function read(){return value;}`,
    };
    const cases=[
      ['namespace reflection',{'root.mjs':`import * as a from './a.mjs';postMessage(Object.getOwnPropertyDescriptor(a,'value').writable);`},true],
      ['callable name reflection',{
        'root.mjs':`import {f as a} from './a.mjs';import {f as b} from './b.mjs';postMessage([a.name,b.name]);`,
        'a.mjs':`import {f as other} from './b.mjs';export function f(){return other;}`,
        'b.mjs':`import {f as other} from './a.mjs';export function f(){return other;}`,
      },['f','f']],
      ['callable collision with a free global',{
        'root.mjs':`import {f} from './a.mjs';import {read} from './b.mjs';globalThis.f='global';postMessage([f.name,read()]);`,
        'a.mjs':`import {read} from './b.mjs';export function f(){return read();}`,
        'b.mjs':`import {f as fromA} from './a.mjs';export function read(){return f;}`,
      },['f','global']],
      ['dynamic import into a cycle',{'root.mjs':`import {value} from './a.mjs';
        async function run(){const other=await import('./a.mjs');postMessage(other.value===value);}run();`},true],
      ['transitive await',{'a.mjs':`import './support.mjs';import {read} from './b.mjs';export let value=1;`,
        'support.mjs':`import './async.mjs';`,'async.mjs':`await Promise.resolve();`},1],
      ['transitive for-await',{'a.mjs':`import './support.mjs';import {read} from './b.mjs';export let value=1;`,
        'support.mjs':`import './async.mjs';`,'async.mjs':`for await(const value of [1]){void value;}`},1],
      ['lazy-only cycle',{'root.mjs':`async function run(){const module=await import('./a.mjs');postMessage(module.value);}run();`},1],
      ['observable import.meta',{'a.mjs':`import {read} from './b.mjs';export let value=import.meta.url.startsWith('file:');`},true],
      ['interleaved external dependency',{
        'root.mjs':`import './a.mjs';postMessage(globalThis.__cycleEvents);`,
        'a.mjs':`import './trace.mjs';import './b.mjs';import './outside.mjs';globalThis.__cycleEvents.push('a');`,
        'b.mjs':`import './a.mjs';globalThis.__cycleEvents.push('b');`,
        'outside.mjs':`globalThis.__cycleEvents.push('outside');`,'trace.mjs':`globalThis.__cycleEvents=[];`,
      },['b','outside','a']],
    ];
    for(const [name,extra,expected] of cases){
      const f=fixture(t,{'app.mjs':driver(`${receive}return receive(new Worker('./root.mjs',{type:'module'}));`),...base,...extra});
      assert.deepEqual(await execute(f.original),expected,name+' is valid native worker behavior');
      const out=path.join(f.root,'prepared');
      await assert.rejects(buildApplication(path.join(f.source,'index.html'),out,{prepareStandaloneWorkers:true}),
        /F3D_WORKER_STANDALONE_CYCLE/,name);
      assert.equal(fs.existsSync(path.join(out,'index.html')),false,name+' refuses before HTML publication');
    }
  });

  test("CLI build plus pack closes a synchronous module-worker cycle", async t => {
    for(const kind of ['module','classic']){
      const f=fixture(t,{
        ...(kind==='classic'?{'index.html':`<script>"use strict";const worker=new Worker('./root.mjs',{type:'module'});
          worker.onmessage=event=>{worker.terminate();globalThis.__classicCycleDone(event.data);};
          worker.onerror=globalThis.__classicCycleError;</script>`}:{}),
        'app.mjs':driver(`${receive}return receive(new Worker('./root.mjs',{type:'module'}));`),
        'root.mjs':`import {read} from './a.mjs';postMessage(read());`,
        'a.mjs':`import {value} from './b.mjs';export function read(){return value;}`,
        'b.mjs':`import {read} from './a.mjs';export const value=42;export function again(){return read();}`,
      });
      const out=path.join(f.root,'build');
      const result=spawnSync(process.execPath,[fileURLToPath(new URL('./cli.mjs',import.meta.url)),
        path.join(f.source,'index.html'),'--build-app',out,'--pack-html',f.output],
      {encoding:'utf8',timeout:30000});
      assert.equal(result.error,undefined,result.error?.message);
      assert.equal(result.status,0,kind+': '+result.stderr+'\n'+result.stdout);
      let packed;
      if(kind==='module')packed=f.emitted();
      else{
        const html=fs.readFileSync(f.output,'utf8');
        const scripts=[...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
          .filter(([,attributes])=>!/type="(?:module|importmap)"/.test(attributes))
          .map(([,attributes,body])=>{const src=/src="([^"]+)"/.exec(attributes);return src?decode(src[1]):body;});
        packed={driver:true,kind:'document',entryUrl:pathToFileURL(f.output).href,
          url:dataURL(`import vm from 'node:vm';export function run(){return new Promise((resolve,reject)=>{
            globalThis.__classicCycleDone=resolve;globalThis.__classicCycleError=reject;
            for(const source of ${JSON.stringify(scripts)})vm.runInThisContext(source);});}`)};
      }
      fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
      fs.renameSync(out,path.join(f.root,'build-unavailable'));
      assert.equal(await execute(packed),42,kind+' HTML reaches the CLI standalone cycle preparation path');
    }
  });

  test("conditional Worker URLs preserve selector, URL construction and option ordering", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}const log=[];const flag=false;
        const w=new Worker(new URL((log.push('url'),flag?'./never.mjs':'./worker.mjs'),import.meta.url),
          (log.push('options'),{type:(log.push('type'),'module'),name:(log.push('name'),'decoder')}));
        return [log,await receive(w)];`),
      "never.mjs": `throw new Error('unselected worker must not run');`,
      "worker.mjs": `postMessage(42);`,
    }, [["url", "options", "type", "name"], 42]);
  });

  test("classic root prelude preserves directives and repeated imported scripts", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./root.js'));`),
      "root.js": `"use strict";self.events=[];try{accidentalGlobal=1;}catch(e){events.push(e.name);}
        importScripts('./helpers/spawn.js');importScripts('./helpers/spawn.js');`,
      "helpers/spawn.js": `var n=(self.n||0)+1;var w=new Worker('./leaf.js');w.onmessage=function(e){
        events.push(e.data);if(events.length===3)postMessage([n,events,Object.keys(self).some(k=>k.startsWith('__f3d_worker_'))]);};`,
      "leaf.js": `postMessage(7);`,
    }, [2, ["ReferenceError", 7, 7], false]);
  });

  test("classic ESM helper keeps native importScripts in the shared script environment", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./worker.js'));`),
      "worker.js": `self.events=[];importScripts('./lib/start.js');`,
      "lib/start.js": `import('./helper.mjs');`,
      "lib/helper.mjs": `self.importScripts(new URL('../values.js',import.meta.url));
        const w=new Worker(new URL('./leaf.mjs',import.meta.url),{type:'module'});
        w.onmessage=e=>{w.terminate();postMessage([events,e.data])};`,
      "values.js": `var answer=42;events.push(answer);`, "lib/leaf.mjs": `postMessage('leaf');`,
    }, [[42], "leaf"]);
  });

  test("classic ESM helpers retain finite importScripts bases, argument order and repeated execution", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./main.js'));`),
      "main.js": `self.events=[];import('./nested/helper.mjs');`,
      "nested/helper.mjs": `const paths={entry:'./shared.js',module:'./shared.js',other:'./never.js'};
        const alias=paths;
        self.importScripts(alias[(events.push('entry-url'),true?'entry':'other')],
          new URL((events.push('module-url'),alias.module),import.meta.url));
        importScripts(alias.entry);postMessage(events);`,
      "shared.js": `events.push('entry');`,"nested/shared.js":`events.push('module');`,
      "never.js": `throw new Error('unselected classic script');`,
    }, ['entry-url','module-url','entry','module','entry']);
  });

  test("classic finite importScripts arguments keep selected execution and all argument effects", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./worker.js'));`),
      "worker.js": `self.events=[];const flag=false;importScripts((events.push('first'),flag?'./never.js':'./a.js'),
        (events.push('second'),'./b.js'));postMessage(events);`,
      "a.js": `events.push('a');`, "b.js": `events.push('b');`,
      "never.js": `throw new Error('unselected script');`,
    }, ["first", "second", "a", "b"]);
  });

  test("classic helper factories remain available when the original lexical scope is strict", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./root.js'));`),
      "root.js": `"use strict";importScripts('./helper.js');launch();`,
      "helper.js": `"use strict";function launch(){const w=new Worker('./leaf.js');
        w.onmessage=e=>{w.terminate();postMessage(e.data)};}`,
      "leaf.js": `postMessage(42);`,
    }, 42);
  });

  test("classic helper module URL fetch stays module-relative while string fetch stays entry-relative", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./root.js'));`),
      "root.js": `import('./nested/helper.mjs');`,
      "nested/helper.mjs": `const a=await (await fetch('./config.json')).json();
        const b=await (await globalThis.fetch(new URL('./config.json',import.meta.url))).json();
        postMessage([a.tag,b.tag]);`,
      "config.json": '{"tag":"entry"}', "nested/config.json": '{"tag":"module"}',
    }, ["entry", "module"]);
  });

  test("raw-copy negative control cannot run nested workers after source removal", async (t) => {
    const f = fixture(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./root.js'));`),
      "root.js": `new Worker('./leaf.js');`, "leaf.js": "postMessage(1);",
    });
    const copy = path.join(f.root, "raw-copy.mjs");
    fs.copyFileSync(path.join(f.source,"app.mjs"),copy);
    fs.renameSync(f.source,path.join(f.root,"source-unavailable"));
    await assert.rejects(execute({...f.original,url:pathToFileURL(copy).href,
      entryUrl:pathToFileURL(path.join(f.root,"index.html")).href}), /ENOENT/);
  });

  test("module worker importScripts retains TypeError and never reads missing string targets", async (t) => {
    await equivalent(t, {
      "app.mjs": driver(`${receive}return receive(new Worker('./worker.mjs',{type:'module'}));`),
      "worker.mjs": `const events=[];try{importScripts();}catch(e){events.push(e.name);}
        try{self.importScripts((events.push('a'),'./missing.js'),(events.push('b'),'./also-missing.js'));}
        catch(e){events.push(e.name);}postMessage(events);`,
    }, ["TypeError", "a", "b", "TypeError"]);
  });

  for (const kind of ["classic", "module"]) {
    test(`${kind}: conditional entry-relative GET and native streaming Wasm`, async (t) => {
      await equivalent(t, {
        "app.mjs": driver(`${receive}return receive(new Worker('./worker.mjs',{type:'${kind}'}));`),
        "worker.mjs": `(async()=>{const log=[];const flag=false;const r=await self.fetch(
          (log.push('url'),flag?'./other.wasm':'./empty.wasm'),
          (log.push('options'),{method:(log.push('method'),'get')}));
          const m=await WebAssembly.compileStreaming(r);postMessage([log,WebAssembly.Module.exports(m)]);})();`,
        "empty.wasm": Buffer.from([0,97,115,109,1,0,0,0]), "other.wasm": Buffer.from([0,97,115,109,1,0,0,0]),
      }, [["url", "options", "method"], []]);
    });
  }

  for (const options of ["", ",null", ",{}", ",{name:'decoder'}"]) {
    test(`classic Worker defaults remain native with options ${options || '(absent)'}`, async (t) => {
      await equivalent(t, {
        "app.mjs": driver(`${receive}return receive(new Worker('./worker.js'${options}));`),
        "worker.js": `postMessage(42);`,
      }, 42);
    });
  }

  for (const name of ["Worker", "URL", "Blob", "fetch", "importScripts"]) {
    test(`cross-script host rebinding is rejected before publication: ${name}`, (t) => {
      const f = fixture(t, {
        "app.mjs": `new Worker('./root.js');`,
        "root.js": `importScripts('./rebind.js');new Worker('./child.js');fetch('./config.json');`,
        "rebind.js": `self.${name}=function(){};`, "child.js": "postMessage(1)", "config.json": "{}",
      });
      assert.throws(() => f.pack(), { code: "WORKER_BINDING" });
      assert.equal(fs.existsSync(f.output), false);
    });
  }

  test("ESM helper writes cannot replace a classic realm's host constructors", (t) => {
    const f = fixture(t, {
      "app.mjs": `new Worker('./root.js');`, "root.js": `import('./helper.mjs');new Worker('./child.js');`,
      "helper.mjs": `self.Worker=class {};`, "child.js": "postMessage(1)",
    });
    assert.throws(() => f.pack(), {code:"WORKER_BINDING"});
    assert.equal(fs.existsSync(f.output),false);
  });

  test("classic generated lexical names never capture source bindings", (t) => {
    const key = "f3d-packed/" + digest("child.js"), name = "__f3d_worker_" + digest("classic:" + key);
    const f = fixture(t, {
      "app.mjs": `new Worker('./root.js');`,
      "root.js": `importScripts('./helper.js');new Worker('./child.js');`,
      "helper.js": `const ${name}=42;`, "child.js": "postMessage(1)",
    });
    assert.throws(() => f.pack(), { code: "WORKER_BINDING" });
    assert.equal(fs.existsSync(f.output), false);
  });

  for (const [label, files, code] of [
    ["recursive construction", {"root.js": `new Worker('./child.mjs',{type:'module'});`, "child.mjs": `new Worker('./root.js');`}, "WORKER_NESTING_CYCLE"],
    ["missing nested dependency", {"root.js": `new Worker('./missing.js');`}, "ENOENT"],
    ["open child URL", {"root.js": `new Worker(name);`}, "WORKER_URL"],
    ["open option type", {"root.js": `new Worker('./child.js',{type:name});`}, "WORKER_OPTIONS"],
    ["prototype options", {"root.js": `new Worker('./child.js',{__proto__:options});`}, "WORKER_OPTIONS"],
    ["mutable fetch method", {"root.js": `fetch('./config.json',{method:name});`}, "WORKER_FETCH"],
    ["POST fetch", {"root.js": `fetch('./config.json',{method:'POST'});`}, "WORKER_FETCH"],
    ["open importScripts branch", {"root.js": `importScripts(flag?'./child.js':name);`}, "WORKER_SCRIPT_URL"],
    ["SharedWorker", {"root.js": `new SharedWorker('./child.js');`}, "HOST_RESOURCE"],
  ]) test(`bounded standalone worker graph refusal: ${label}`, (t) => {
    const f = fixture(t, { "app.mjs": `new Worker('./root.js');`, "child.js": "postMessage(1)", "config.json": "{}", ...files });
    assert.throws(() => f.pack(), { code });
    assert.equal(fs.existsSync(f.output), false);
  });

  test("nested graph byte, file, depth and choice budgets refuse without partial output", (t) => {
    const files = { "app.mjs": `new Worker('./root.js');`, "root.js": `new Worker('./child.js');`, "child.js": "postMessage(42);" };
    for (const options of [{maxBytes:1000},{maxFiles:3}]) {
      const f = fixture(t, files, options);
      assert.throws(() => f.pack(), { code: "PACK_LIMIT" });
      assert.equal(fs.existsSync(f.output), false);
    }
    const chain = { "app.mjs": `new Worker('./c0.js');` };
    for (let i=0;i<70;i++) chain[`c${i}.js`]=i<69?`new Worker('./c${i+1}.js');`:"postMessage(1);";
    const f = fixture(t, chain);
    assert.throws(() => f.pack(), { code: "PACK_LIMIT" });
    assert.equal(fs.existsSync(f.output), false);
    let choice="'./child.js'";
    for(let i=0;i<66;i++) choice=`flag?'./child.js':(${choice})`;
    const g = fixture(t, {...files,"root.js":`new Worker(${choice});`});
    assert.throws(() => g.pack(), { code: "WORKER_URL" });
    assert.equal(fs.existsSync(g.output), false);
  });

  test("nested workers retain root containment, symlink and fresh-output protections", (t) => {
    const f = fixture(t, { "app.mjs": `new Worker('./root.js');`, "root.js": `new Worker('./link.js');` });
    const outside = path.join(f.root,"outside.js");fs.writeFileSync(outside,"postMessage(1)");
    fs.symlinkSync(outside,path.join(f.source,"link.js"));
    assert.throws(() => f.pack(), {code:"ROOT_ESCAPE"});assert.equal(fs.existsSync(f.output),false);
    const g = fixture(t, {"app.mjs":`new Worker('./root.js');`,"root.js":`new Worker('./leaf.js');`,"leaf.js":"postMessage(1)"});
    g.pack();const before=fs.readFileSync(g.output);
    assert.throws(()=>g.pack(),{code:"OUTPUT_EXISTS"});assert.deepEqual(fs.readFileSync(g.output),before);
  });

  test("the same mixed graph in different directories emits identical standalone bytes", (t) => {
    const files={"app.mjs":`new Worker('./root.js');`,
      "root.js":`importScripts('./helper.js');`,
      "helper.js":`new Worker('./leaf.mjs',{type:'module'});`,
      "leaf.mjs":`import config from './config.json' with {type:'json'};postMessage(config.value);`,
      "config.json":'{"value":42}'};
    const a=fixture(t,files),b=fixture(t,files);a.pack();b.pack();
    assert.deepEqual(fs.readFileSync(a.output),fs.readFileSync(b.output));
  });
}
