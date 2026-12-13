import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {Worker} from 'node:worker_threads';
import {analyzeDocumentFetch, collectDocumentFetchAssets} from './document_fetch_assets.mjs';
import {createImportedStringResolver} from './module_string_constants.mjs';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

const data = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
const decode = url => Buffer.from(url.slice(url.indexOf(',') + 1).split('#')[0], 'base64').toString();
function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-document-fetch-'));
  const source = path.join(root, 'source'), out = path.join(root, 'out');
  for (const [name, bytes] of Object.entries({'package.json': '{"type":"module"}', ...files})) {
    const filename = path.join(source, name);
    fs.mkdirSync(path.dirname(filename), {recursive: true});
    fs.writeFileSync(filename, bytes, {flag: 'wx'});
  }
  return {root, source, out, entry: path.join(source, 'index.html'), packed: path.join(root, 'packed.html')};
}
function application(html, directory) {
  const imports = JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)?.[1] ?? '{}').imports;
  const entries = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
  const module = entries.find(([, attrs]) => /type="module"/.test(attrs));
  const url = /src="([^"]+)"/.exec(module[1])[1];
  const scripts = entries.filter(([, attrs]) => !/type="(?:module|importmap)"/.test(attrs)).map(([, attrs, body]) => {
    const src = /src="([^"]+)"/.exec(attrs)?.[1];
    return !src ? body : src.startsWith('data:') ? decode(src) : fs.readFileSync(path.join(directory, src), 'utf8');
  });
  return {imports, scripts, url: url.startsWith('data:') ? url : pathToFileURL(path.join(directory, url)).href};
}
const runner = new URL(data(`
  import vm from 'node:vm';
  import {registerHooks} from 'node:module';
  import {parentPort,workerData} from 'node:worker_threads';
  registerHooks({resolve(specifier,context,next){return next(workerData.imports?.[specifier]??specifier,context);}});
  // Only the networked reference needs Node's missing document URL base.
  // Packed execution uses the actual native fetch with no wrapper or replies.
  if(workerData.base){const nativeFetch=fetch,NativeRequest=Request;
    globalThis.Request=class extends NativeRequest{constructor(input,...options){
      super(typeof input==='string'?new URL(input,workerData.base):input,...options);}};
    globalThis.fetch=(input,options)=>nativeFetch(
      typeof input==='string'?new URL(input,workerData.base):input,options);}
  for(const source of workerData.scripts)vm.runInThisContext(source);
  const app=await import(workerData.url);
  parentPort.postMessage(await app.run());
`));
async function execute(input) {
  const thread = new Worker(runner, {workerData: input});
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      let result, received = false;
      timer = setTimeout(() => reject(new Error('Document fetch execution timed out')), 15000);
      thread.once('message', value => { result = value; received = true; });
      thread.once('error', reject);
      thread.once('exit', code => code === 0 && received ? resolve(result) : reject(new Error('Worker exit: ' + code)));
    });
  } finally { clearTimeout(timer); await thread.terminate(); }
}
async function host(directory) {
  const types = {'.json': 'application/json', '.wasm': 'application/wasm', '.wav': 'audio/wav', '.css': 'text/css'};
  const server = http.createServer((req, res) => {
    const name = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
    try {
      const bytes = fs.readFileSync(path.join(directory, name));
      res.writeHead(200, {'Content-Type': types[path.extname(name)] ?? 'text/javascript'}); res.end(bytes);
    } catch { res.writeHead(404); res.end('missing'); }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return {base: `http://127.0.0.1:${server.address().port}/`, close: () => new Promise(resolve => server.close(resolve))};
}

test('finite GET discovery respects lexical fetch bindings, host writes and opaque Request options', () => {
  const found = source => analyzeDocumentFetch(source).sites.map(({candidates, admitted}) => ({candidates, admitted}));
  assert.deepEqual(found(`const name=choice?'left':'right';const uri='data/'+name+'.json';
    fetch((effect(),uri),(effect(),{method:(effect(),'get'),signal:controller.signal,credentials:'include',integrity:'hash'}));`),
  [{candidates: ['data/left.json', 'data/right.json'], admitted: true}]);
  assert.deepEqual(found(`function local(fetch){fetch('missing.json')}
    function defaults(value=fetch('default.json')){var fetch;}
    fetch('real.json');`), [
    {candidates: ['default.json'], admitted: true}, {candidates: ['real.json'], admitted: true},
  ]);
  for (const source of [
    `import {fetch} from './shim.mjs'; fetch('missing.json');`,
    `import {fetch as request} from './shim.mjs'; request('missing.json');`,
    `const request=fetch;request('missing.json');`,
    `fetch(existingRequest);`, `fetch(runtimeURL);`,
  ]) assert.deepEqual(found(source), []);
  for (const source of [
    `globalThis.fetch=shim;fetch('config.json');`,
    `Object.defineProperty(globalThis,'fetch',{value:shim});fetch('config.json');`,
    `Object.prototype.method='POST';fetch('config.json',{});`,
    `fetch('config.json',{method:'POST'});`, `fetch('config.json',options);`,
    `fetch('config.json',{get method(){return 'GET'}});`, `fetch('config.json',{...options});`,
  ]) assert.equal(found(source)[0].admitted, false, source);
  const {sites} = analyzeDocumentFetch(`fetch('remote.json')`);
  assert.equal(collectDocumentFetchAssets(sites, {
    documentUrl: import.meta.url, documentBaseUrl: 'https://example.invalid/app/',
  }).size, 0, 'a relative fetch against a remote document base stays network-owned');
});

test('direct native Request discovery preserves URL leaves and rejects unproved constructors or options', () => {
  const inspect = source => analyzeDocumentFetch(source).sites;
  const source = `const uri=choice?'left.json':'right.json';
    fetch((effect(),new globalThis.Request((effect(),uri),{method:'get',signal:controller.signal})),
      {method:'GET',credentials:'omit'});`;
  const [site] = inspect(source);
  assert.deepEqual(site.candidates, ['left.json', 'right.json']); assert.equal(site.admitted, true);
  assert.equal(source.slice(site.argument.start, site.argument.end), 'effect(),uri');
  assert.equal(site.request.type, 'NewExpression');
  for (const source of [
    `function f(Request){return fetch(new Request('missing.json'))}`,
    `import {Request} from './shim.mjs';fetch(new Request('missing.json'));`,
    `const Constructor=Request;fetch(new Constructor('missing.json'));`,
    `function f(globalThis){return fetch(new globalThis.Request('missing.json'))}`,
    `fetch(new Request(runtimeURL));`, `fetch(new Request(existingRequest));`,
  ]) assert.deepEqual(inspect(source), [], source);
  for (const source of [
    `Request=Custom;fetch(new Request('data.json'));`,
    `globalThis.Request=Custom;fetch(new Request('data.json'));`,
    `Object.defineProperty(globalThis,'Request',{value:Custom});fetch(new Request('data.json'));`,
    `Object.prototype.method='POST';fetch(new Request('data.json',{}));`,
    `fetch(new Request('data.json',{method:'POST'}));`,
    `fetch(new Request('data.json'),{method:'POST'});`,
    `fetch(new Request('data.json',options));`,
    `fetch(new Request('data.json'),options);`,
    `fetch(new Request('data.json',{get method(){return 'GET'}}));`,
  ]) assert.equal(inspect(source)[0].admitted, false, source);
  assert.equal(inspect(`globalThis.Request=Custom;fetch('data.json');`)[0].admitted, true,
    'a Request replacement does not change plain-string fetch semantics');
  for (const source of [
    `function local(){var Request=Custom;}`, `{let Request=Custom;}`,
    `class Local{static{var Request=Custom;}}`, `'use strict';{function Request(){}}`,
  ]) assert.equal(analyzeDocumentFetch(source, {sourceType:'script'}).requestMutated, false, source);
});

test('private const Request discovery follows lexical aliases and retains construction boundaries', () => {
  const source = `const uri=choice?'left.json':'right.json';
    const request=(effect(),new Request((effect(),uri),{method:'GET'}));
    const alias=(effect(),request);fetch((effect(),alias));fetch(request);
    function nested(value=fetch(request)){var request;fetch(request);}
    function shadow(request){fetch(request);}
    {let request;fetch(request);}
    try{throw 0}catch(request){fetch(request);}
    for(const request of requests){fetch(request);}`;
  const sites = analyzeDocumentFetch(source).sites;
  assert.equal(sites.length, 3);
  assert.ok(sites.every(site => site.admitted));
  assert.ok(sites.every(site => site.argument === sites[0].argument && site.request === sites[0].request));
  assert.equal(source.slice(sites[0].argument.start, sites[0].argument.end), 'effect(),uri');
  assert.deepEqual(sites[0].candidates, ['left.json', 'right.json']);
  const tdz = analyzeDocumentFetch(`fetch(request);const request=new Request('data.json');`).sites;
  assert.equal(tdz[0].admitted, true, 'discovery leaves the earlier TDZ read and later construction in place');
  for (const suffix of [
    `request.url;fetch(request);`, `request.headers.set('x','changed');fetch(request);`,
    `consume(request);fetch(request);`, `const alias=request;globalThis.exposed=alias;fetch(request);`,
    `export {request};fetch(request);`, `export default request;fetch(request);`,
    `fetch(request,{method:'POST'});fetch(request);`, `fetch(request,options);fetch(request);`,
    `fetch?.(request);fetch(request);`, `request=other;fetch(request);`,
    `await request;fetch(request);`, `eval('request.url');fetch(request);`,
  ]) {
    const found = analyzeDocumentFetch(`const request=new Request('data.json');${suffix}`).sites;
    assert.ok(found.length > 0 && found.every(site => !site.admitted && site.reason === 'request-escape'), suffix);
  }
  assert.equal(analyzeDocumentFetch(`export const request=new Request('data.json');fetch(request);`).sites[0].admitted, false);
  assert.equal(analyzeDocumentFetch(`const request=new Request('data.json');fetch(request);`, {sourceType:'script'}).sites[0].admitted,
    false, 'classic lexical bindings remain observable to other document scripts');
  assert.deepEqual(analyzeDocumentFetch(`let request=new Request('data.json');fetch(request);`).sites, []);
});

test('Request ownership sites expose URL operands without claiming primitive resource closure', () => {
  const source = `const request=new Request((effect(),new URL('./payload.bin',import.meta.url)),{method:'GET'});
    const alias=(effect(),request);fetch((effect(),alias));fetch(request);fetch('document.json');`;
  const result = analyzeDocumentFetch(source);
  assert.deepEqual(result.sites.map(site => site.candidates), [['document.json']],
    'document discovery remains limited to existing finite string resources');
  assert.equal(result.requestSites.length, 2);
  assert.ok(result.requestSites.every(site => site.admitted && site.candidates.length === 0));
  assert.equal(result.requestSites[0].argument, result.requestSites[1].argument);
  assert.equal(result.requestSites[0].request, result.requestSites[1].request);
  assert.equal(source.slice(result.requestSites[0].argument.start, result.requestSites[0].argument.end),
    "effect(),new URL('./payload.bin',import.meta.url)");
  const finite = analyzeDocumentFetch(`fetch(new Request('finite.json'));`);
  assert.equal(finite.requestSites[0], finite.sites[0], 'both views retain the same construction boundary');
  const open = analyzeDocumentFetch(`fetch(new Request(runtimeURL));`);
  assert.deepEqual(open.sites, []);
  assert.equal(open.requestSites[0].argument.type, 'Identifier');
  assert.equal(open.requestSites[0].admitted, true, 'ownership proof is deliberately separate from URL closure');
  for (const source of [
    `function f(Request){fetch(new Request(new URL('a',import.meta.url)))}`,
    `const Constructor=Request;fetch(new Constructor(new URL('a',import.meta.url)));`,
    `let request=new Request(new URL('a',import.meta.url));fetch(request);`,
    `fetch(existingRequest);`,
  ]) assert.deepEqual(analyzeDocumentFetch(source).requestSites, [], source);
});

test('URL Request ownership sites preserve native options, escape and classic-script boundaries', () => {
  const url = `new URL('./payload.bin',import.meta.url)`;
  for (const suffix of [
    `request.url;fetch(request);`, `export {request};fetch(request);`,
    `consume(request);fetch(request);`, `fetch(request,{method:'POST'});fetch(request);`,
    `fetch?.(request);fetch(request);`, `eval('request.url');fetch(request);`,
  ]) {
    const {sites, requestSites} = analyzeDocumentFetch(`const request=new Request(${url});${suffix}`);
    assert.deepEqual(sites, []);
    assert.ok(requestSites.length > 0 && requestSites.every(site => !site.admitted && site.reason === 'request-escape'), suffix);
  }
  for (const source of [
    `fetch(new Request(${url},{method:'POST'}));`, `fetch(new Request(${url}),options);`,
    `fetch(new Request(${url},{get method(){return 'GET'}}));`, `fetch?.(new Request(${url}));`,
  ]) assert.equal(analyzeDocumentFetch(source).requestSites[0].admitted, false, source);
  assert.equal(analyzeDocumentFetch(`fetch(new Request(runtimeURL));`, {sourceType:'script'}).requestSites[0].admitted, true);
  assert.equal(analyzeDocumentFetch(`const request=new Request(runtimeURL);fetch(request);`,
    {sourceType:'script'}).requestSites[0].admitted, false);
});

test('native fetch and Request mutation guards follow bounded helper, global and prototype aliases', () => {
  for (const mutation of [
    `const define=Object.defineProperty;define(globalThis,'Request',{value:Custom});`,
    `const set=Reflect.set;set(self,'Request',Custom);`,
    `globalThis.Object.defineProperty(globalThis,'fetch',{value:Custom});`,
    `const owner=globalThis;owner.Request=Custom;`,
    `const Native=Request;const prototype=Native.prototype;const define=Object.defineProperty;
      define(prototype,'url',{get(){return 'changed'}});`,
    `const assign=globalThis.Object.assign;const dictionary=Object.prototype;assign(dictionary,{method:'POST'});`,
    `const NativeObject=globalThis.Object;const dictionary=NativeObject.prototype;dictionary.method='POST';`,
    `const change=Reflect.setPrototypeOf;change(Object.prototype,other);`,
    `let define=Object.defineProperty;define(globalThis,'Request',{value:Custom});`,
    `const remove=globalThis.Reflect.deleteProperty;remove(globalThis,'Request');`,
  ]) {
    const {sites, requestSites, requestMutated} = analyzeDocumentFetch(`${mutation}
      fetch(new Request(new URL('./payload.bin',import.meta.url)));fetch(new Request('data.json'));`);
    assert.equal(requestMutated, true, mutation);
    assert.equal(sites.length, 1);
    assert.equal(requestSites.length, 2);
    assert.ok(requestSites.every(site => !site.admitted && site.reason === 'host-mutation'), mutation);
  }
  for (const mutation of [
    `const dictionary=Object.prototype;const set=Reflect.set;set(dictionary,'method','POST');`,
    `const owner=window;const define=Object.defineProperty;define(owner,'fetch',{value:Custom});`,
  ]) assert.equal(analyzeDocumentFetch(`${mutation}fetch('data.json',{});`).sites[0].admitted, false, mutation);
  for (const unrelated of [
    `function local(Object){const define=Object.defineProperty;define(globalThis,'Request',{value:Custom});}`,
    `function local(Reflect){const set=Reflect.set;set(globalThis,'Request',Custom);}`,
    `function local(globalThis){const define=Object.defineProperty;define(globalThis,'Request',{value:Custom});}`,
    `const local={prototype:{}};const set=Reflect.set;set(local.prototype,'method','POST');`,
  ]) assert.equal(analyzeDocumentFetch(`${unrelated}fetch(new Request('data.json'));`).sites[0].admitted, true, unrelated);
});

test('private Request aliases execute unchanged in source, relocated and offline packed applications', async () => {
  const json = '{"answer":42}', integrity = 'sha256-' + createHash('sha256').update(json).digest('base64');
  const f = fixture({
    'index.html': '<script type="module" src="src/main.mjs"></script>',
    'src/main.mjs': `export async function run(){const log=[];
      async function load(left){const uri=left?'data/left.json?v=1#chosen':'data/right.json';
        const request=(log.push('construct'),new Request((log.push('url'),uri),
          (log.push('options'),{method:(log.push('method'),'get'),headers:{'x-source':'request'},
          integrity:${JSON.stringify(integrity)}})));
        const alias=(log.push('alias'),request);
        const first=await fetch((log.push('first'),alias),(log.push('first-options'),{headers:{'x-source':'override'}}));
        const second=await globalThis.fetch(request,(log.push('second-options'),{credentials:'omit'}));
        const clone=first.clone();
        return [uri,await first.json(),await clone.text(),await second.json(),first.bodyUsed];}
      const left=await load(true),right=await load(false),controller=new AbortController();
      const abortedRequest=new Request('data/left.json',{signal:controller.signal});
      controller.abort('source-abort');let aborted=false,invalidBody=false,tdz=false;
      try{await fetch(abortedRequest)}catch(error){aborted=error==='source-abort'}
      try{const invalid=new Request('data/left.json',{method:'GET',body:'invalid'});await fetch(invalid)}
      catch(error){invalidBody=error instanceof TypeError}
      try{await fetch(early);const early=new Request('data/left.json')}catch(error){tdz=error instanceof ReferenceError}
      const overriddenRequest=new Request('data/left.json',{signal:controller.signal,
        integrity:'sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA='});
      const overridden=await fetch(overriddenRequest,{signal:new AbortController().signal,integrity:${JSON.stringify(integrity)}});
      return {left,right,log,aborted,invalidBody,tdz,overridden:await overridden.json()};}`,
    'data/left.json': json, 'data/right.json': json,
  });
  const directFile = path.join(f.root, 'direct.html');
  packHtml(f.entry, directFile);
  const direct = application(fs.readFileSync(directFile, 'utf8'), f.source);
  const built = await buildApplication(f.entry, f.out);
  for (const name of ['data/left.json', 'data/right.json'])
    assert.deepEqual(fs.readFileSync(path.join(f.out, name)), fs.readFileSync(path.join(f.source, name)));
  const sourceHost = await host(f.source);
  let expected;
  try { expected = await execute({...application(fs.readFileSync(f.entry, 'utf8'), f.source), base:sourceHost.base}); }
  finally { await sourceHost.close(); }
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  const relocated = path.join(f.root, 'relocated'); fs.renameSync(f.out, relocated);
  const builtEntry = path.join(relocated, built.htmlFile), builtHost = await host(relocated);
  try {
    assert.deepEqual(await execute({...application(fs.readFileSync(builtEntry, 'utf8'), relocated), base:builtHost.base}), expected);
  } finally { await builtHost.close(); }
  packHtml(builtEntry, f.packed);
  const packed = application(fs.readFileSync(f.packed, 'utf8'), relocated);
  fs.renameSync(relocated, path.join(f.root, 'build-unavailable'));
  assert.deepEqual(await execute(direct), expected);
  assert.deepEqual(await execute(packed), expected);
  const order = ['construct','url','options','method','alias','first','first-options','second-options'];
  assert.deepEqual(expected.log, [...order, ...order]);
  assert.ok(expected.aborted && expected.invalidBody && expected.tdz);
  assert.deepEqual(expected.overridden, {answer:42});
});

test('observed and escaped Request aliases retain the host route and block standalone publication', async () => {
  for (const extra of ['request.url;', 'globalThis.saved=request;', "fetch(request,{method:'POST'});"]) {
    const f = fixture({'index.html':'<script type="module" src="main.mjs"></script>',
      'main.mjs':`const request=new Request('data.json');${extra}fetch(request);`, 'data.json':'{}'});
    const built = await buildApplication(f.entry, f.out);
    assert.equal(fs.existsSync(path.join(f.out, 'data.json')), false);
    assert.ok(fs.existsSync(path.join(f.out, built.htmlFile)), 'ordinary networked output remains available');
    assert.throws(() => packHtml(f.entry, f.packed), {code:'FETCH_URL'});
    assert.equal(fs.existsSync(f.packed), false);
  }
});

test('native Request resources execute in source, emitted and offline packed applications', async () => {
  const json = '{"answer":42}', integrity = 'sha256-' + createHash('sha256').update(json).digest('base64');
  const f = fixture({
    'index.html': `<script src="classic.js"></script><script type="module" src="src/main.mjs"></script>`,
    'classic.js': `globalThis.classicRequest=()=>fetch(new globalThis.Request('raw/body.txt')).then(r=>r.text());`,
    'src/main.mjs': `export async function run(){const log=[];
      async function load(left){const uri=left?'data/left.json?v=1#selected':'data/right.json';
        const response=await globalThis.fetch((log.push('input'),new Request((log.push('url'),uri),
          (log.push('request-options'),{method:(log.push('method'),'get'),headers:{'x-source':'request'},
          credentials:'include',integrity:${JSON.stringify(integrity)}}))),
          (log.push('fetch-options'),{headers:{'x-source':'override'},credentials:'omit'}));
        const copy=response.clone();return [uri,(await response.json()).answer,await copy.text(),response.bodyUsed];}
      const first=await load(true),second=await load(false),controller=new AbortController();
      controller.abort('request-abort');let aborted=false,badBody=false,badIntegrity=false;
      try{await fetch(new Request('data/left.json',{signal:controller.signal}))}catch(e){aborted=e==='request-abort'}
      try{await fetch(new Request('data/left.json',{method:'GET',body:'invalid'}))}catch(e){badBody=e instanceof TypeError}
      try{await fetch(new Request('data/left.json',{integrity:'sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA='}))}catch(e){badIntegrity=e instanceof TypeError}
      const overridden=await fetch(new Request('data/left.json',{signal:controller.signal,
        integrity:'sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA='}),
        {signal:new AbortController().signal,integrity:${JSON.stringify(integrity)}});
      return {first,second,log,aborted,badBody,badIntegrity,overridden:(await overridden.json()).answer,
        classic:await globalThis.classicRequest()};}`,
    'data/left.json': json, 'data/right.json': json, 'raw/body.txt': 'native Request bytes',
  });
  const built = await buildApplication(f.entry, f.out);
  for (const name of ['data/left.json', 'data/right.json', 'raw/body.txt'])
    assert.deepEqual(fs.readFileSync(path.join(f.out, name)), fs.readFileSync(path.join(f.source, name)));
  const referenceHost = await host(f.source), builtHost = await host(f.out);
  let expected;
  try {
    expected = await execute({...application(fs.readFileSync(f.entry, 'utf8'), f.source), base: referenceHost.base});
    assert.deepEqual(await execute({...application(fs.readFileSync(path.join(f.out, built.htmlFile), 'utf8'), f.out),
      base: builtHost.base}), expected);
  } finally { await Promise.all([referenceHost.close(), builtHost.close()]); }
  packHtml(path.join(f.out, built.htmlFile), f.packed);
  const emitted = application(fs.readFileSync(f.packed, 'utf8'), f.out);
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.out, path.join(f.root, 'build-unavailable'));
  const actual = await execute(emitted);
  assert.deepEqual(actual, expected);
  assert.deepEqual(actual.log, ['input','url','request-options','method','fetch-options',
    'input','url','request-options','method','fetch-options']);
  assert.ok(actual.aborted && actual.badBody && actual.badIntegrity);
  assert.equal(actual.overridden, 42); assert.equal(actual.classic, 'native Request bytes');
});

test('document glTF fetches keep signed JSON and resolve selected URIs at the page base through both builds', async () => {
  const model = '{"asset":{"version":"2.0"}, "buffers":[{"uri":"mesh.bin?v=2#bytes"}],"images":[{"uri":"tex.bin"},{"uri":"unused.png"}]}\n';
  const hash = 'sha256-' + createHash('sha256').update(model).digest('base64');
  const f = fixture({
    'index.html': '<base href="assets/"><script type="module" src="../src/app.mjs"></script>',
    'src/app.mjs': `export async function run(){
      const events=[];
      const model=await (await fetch('models/scene.gltf',{integrity:${JSON.stringify(hash)}})).json();
      const response=await fetch(model.buffers[0].uri,{headers:(events.push('mesh'),{})});
      const texture=new Request(model.images[0].uri,{method:'GET'});
      const original=await (await fetch('models/scene.gltf')).text();
      return [[...new Uint8Array(await response.arrayBuffer())],await (await fetch(texture)).text(),original,events];
    }`,
    'assets/models/scene.gltf': model, 'assets/mesh.bin': Buffer.from([0,127,255]), 'assets/tex.bin': 'texture',
    'src/mesh.bin':'module base', 'assets/models/tex.bin':'model base',
  });
  const expected = [[0,127,255],'texture',model,['mesh']];
  const built = await buildApplication(f.entry, f.out);
  for (const [dir, html] of [[f.source,f.entry],[f.out,path.join(f.out,built.htmlFile)]]) {
    const server = await host(dir);
    try {
      const page = application(fs.readFileSync(html,'utf8'),path.join(dir,'assets'));
      assert.deepEqual(await execute({...page,base:server.base+'assets/'}),expected);
    } finally { await server.close(); }
  }
  const direct = path.join(f.root,'direct.html');
  for (const [entry, output] of [[f.entry,direct],[path.join(f.out,built.htmlFile),f.packed]])
    assert.equal(packHtml(entry,output).assetCount,3);
  fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
  fs.renameSync(f.out,path.join(f.root,'build-unavailable'));
  for (const output of [direct,f.packed])
    assert.deepEqual(await execute(application(fs.readFileSync(output,'utf8'),f.root)),expected);
});

test('document glTF fetches refuse unproved response data before standalone publication', () => {
  for (const [hook, change, uri, index = '0'] of [
    ['Response.prototype.json=async()=>other;', '', 'mesh.bin'],
    ['', '', 'mesh.bin', 'runtimeIndex'],
    ['', 'model.buffers[0].uri="other.bin";', 'mesh.bin'],
    ['', 'observe(model);', 'mesh.bin'],
    ['', '', 'missing.bin'],
    ['', '', 'https://example.invalid/mesh.bin'],
  ]) {
    const f = fixture({
      'index.html': `<script>${hook}</script><script type="module" src="app.mjs"></script>`,
      'app.mjs': `const model=await (await fetch('./scene.gltf')).json();${change}await fetch(model.buffers[${index}].uri);`,
      'scene.gltf': JSON.stringify({asset:{version:'2.0'},buffers:[{uri}]}), 'mesh.bin':'bytes',
    });
    assert.throws(()=>packHtml(f.entry,f.packed), e=>['FETCH_URL','ENOENT'].includes(e.code));
    assert.equal(fs.existsSync(f.packed),false);
  }
});

test('declared document roots preserve native rooted fetches in relocated and offline applications', async () => {
  const f = fixture({
    'pages/demo.html': '<script type="module" src="/modules/app.mjs"></script>',
    'modules/app.mjs': `export async function run(){const log=[];
      const response=await fetch(new Request((log.push('request'),'/data/value.json?copy=1#value')));
      const raw=await fetch((log.push('fetch'),'/raw/source.js'));
      return {value:await response.json(),raw:await raw.text(),log};}`,
    'data/value.json': '{"answer":42}',
    'raw/source.js': 'this is a raw response, not an executable dependency',
  });
  const entry = path.join(f.source, 'pages/demo.html');
  const documentUrl = pathToFileURL(entry).href;
  const sites = analyzeDocumentFetch(fs.readFileSync(path.join(f.source, 'modules/app.mjs'), 'utf8')).sites;
  assert.equal(collectDocumentFetchAssets(sites, {documentUrl}).size, 0);
  assert.deepEqual([...collectDocumentFetchAssets(sites, {documentUrl, documentRoot: f.source}).keys()],
    ['data/value.json', 'raw/source.js']);
  const built = await buildApplication(entry, f.out, {documentRoot: f.source});
  assert.equal(built.htmlFile, 'pages/demo.html');
  for (const name of ['data/value.json', 'raw/source.js'])
    assert.deepEqual(fs.readFileSync(path.join(f.out, name)), fs.readFileSync(path.join(f.source, name)));
  const sourceHost = await host(f.source);
  let expected;
  try {
    expected = await execute({scripts: [], url: pathToFileURL(path.join(f.source, 'modules/app.mjs')).href,
      base: sourceHost.base + 'pages/demo.html'});
  } finally { await sourceHost.close(); }
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  const relocated = path.join(f.root, 'relocated');
  fs.renameSync(f.out, relocated);
  const builtHost = await host(relocated), builtEntry = path.join(relocated, built.htmlFile);
  try {
    assert.deepEqual(await execute({...application(fs.readFileSync(builtEntry, 'utf8'), path.dirname(builtEntry)),
      base: builtHost.base + built.htmlFile}), expected);
  } finally { await builtHost.close(); }
  packHtml(builtEntry, f.packed, {documentRoot: relocated, rootDir: relocated});
  const packed = application(fs.readFileSync(f.packed, 'utf8'), f.root);
  fs.renameSync(relocated, path.join(f.root, 'build-unavailable'));
  assert.deepEqual(await execute(packed), expected);
  assert.deepEqual(expected, {value: {answer: 42}, raw: 'this is a raw response, not an executable dependency',
    log: ['request', 'fetch']});
});

test('rooted document fetch discovery rejects symlink escapes and leaves remote requests host-owned', () => {
  const f = fixture({'data.txt': 'inside'}), documentUrl = pathToFileURL(f.entry).href;
  const outside = path.join(f.root, 'outside.txt');
  fs.writeFileSync(outside, 'outside');
  fs.symlinkSync(outside, path.join(f.source, 'escape.txt'));
  const options = {documentUrl, documentRoot: f.source};
  const remote = analyzeDocumentFetch(`fetch('//example.invalid/data');fetch('https://example.invalid/data');`).sites;
  assert.equal(collectDocumentFetchAssets(remote, options).size, 0);
  const escaping = analyzeDocumentFetch(`fetch('/escape.txt')`).sites;
  assert.throws(() => collectDocumentFetchAssets(escaping, options), {code: 'F3D_DOCUMENT_ROOT_ESCAPE'});
});

test('native packed fetch preserves bodies, raw resources, selectors, aborts, integrity and streaming Wasm offline', async () => {
  const json = '{"value":1,"value":42,"zero":-0}';
  const integrity = 'sha256-' + createHash('sha256').update(json).digest('base64');
  const wav = Buffer.alloc(52);
  wav.write('RIFF'); wav.writeUInt32LE(44, 4); wav.write('WAVEfmt ', 8); wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(8000, 24);
  wav.writeUInt32LE(16000, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
  wav.write('data', 36); wav.writeUInt32LE(8, 40); wav.writeInt16LE(8192, 44); wav.writeInt16LE(-8192, 46);
  const f = fixture({
    'index.html': '<script src="./classic.js"></script><script>globalThis.inlineLoad=()=>fetch("raw/body.css").then(r=>r.text());</script><script type="module" src="./src/main.mjs"></script>',
    'src/main.mjs': `import {load} from './nested/load.mjs'; import {fetch as projectFetch} from './shim.mjs';
      export async function run(){const log=[];
        const left=await load(true,log),right=await load(false,log);
        const wasm=await WebAssembly.instantiateStreaming(fetch('kernel.wasm'));
        const audio=await fetch('sounds/tone.wav');const audioType=audio.headers.get('content-type');
        const audioBytes=[...new Uint8Array(await audio.arrayBuffer())];
        const reason='source-abort',controller=new AbortController();controller.abort(reason);
        let aborted=false,badBody=false,badIntegrity=false;
        try{await fetch('data/left.json',{signal:controller.signal})}catch(e){aborted=e===reason}
        try{await fetch('data/left.json',{method:'GET',body:'invalid'})}catch(e){badBody=e instanceof TypeError}
        try{await fetch('data/left.json',{integrity:'sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA='})}catch(e){badIntegrity=e instanceof TypeError}
        return {left,right,log,wasm:wasm.instance.exports.run(),audioType,audioBytes,aborted,badBody,badIntegrity,
          raw:[await globalThis.classicLoad(),await globalThis.inlineLoad(),await(await fetch('raw/model.gltf')).text()],
          custom:projectFetch('not-an-asset')};}
      globalThis.__f3dFetchRun=run;`,
    'src/nested/load.mjs': `export async function load(left,log){
      const name=left?'left':'right',uri=\`data/\${name}.json?version=1#selected\`;
      const controller=new AbortController();const r=await globalThis.fetch((log.push('url'),uri),
        (log.push('options'),{method:(log.push('method'),'get'),signal:(log.push('signal'),controller.signal),credentials:'omit',integrity:${JSON.stringify(integrity)}}));
      const copy=r.clone(),before=r.bodyUsed,reader=r.body.getReader(),parts=[];
      for(;;){const {done,value}=await reader.read();if(done)break;parts.push(...value)}
      const parsed=await copy.json();return {uri,before,after:r.bodyUsed,value:parsed.value,zero:Object.is(parsed.zero,-0),text:new TextDecoder().decode(new Uint8Array(parts))};}`,
    'src/shim.mjs': `export const fetch=value=>'custom:'+value;`,
    'classic.js': `globalThis.classicLoad=()=>fetch('raw/body.js').then(r=>r.text());`,
    'data/left.json': json, 'data/right.json': json,
    'kernel.wasm': Buffer.from('0061736d010000000105016000017f030201000707010372756e00000a06010400412a0b', 'hex'),
    'sounds/tone.wav': wav,
    'raw/body.js': 'this is raw response data, not JavaScript;',
    'raw/body.css': '@import "not-a-dependency.css"; body{background:url(missing.png)}',
    'raw/model.gltf': '{"asset":{"version":"2.0"},"buffers":[{"uri":"not-a-dependency.bin"}]}',
  });
  const build = await buildApplication(f.entry, f.out);
  for (const name of ['data/left.json', 'data/right.json', 'kernel.wasm', 'sounds/tone.wav', 'raw/body.js', 'raw/body.css', 'raw/model.gltf'])
    assert.deepEqual(fs.readFileSync(path.join(f.out, name)), fs.readFileSync(path.join(f.source, name)));
  const referenceHost = await host(f.source), builtHost = await host(f.out);
  let expected;
  try {
    expected = await execute({...application(fs.readFileSync(f.entry, 'utf8'), f.source), base: referenceHost.base});
    assert.deepEqual(await execute({...application(fs.readFileSync(path.join(f.out, build.htmlFile), 'utf8'), f.out), base: builtHost.base}), expected);
  } finally { await Promise.all([referenceHost.close(), builtHost.close()]); }
  const packed = packHtml(path.join(f.out, build.htmlFile), f.packed);
  const emitted = application(fs.readFileSync(f.packed, 'utf8'), f.out);
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  fs.renameSync(f.out, path.join(f.root, 'build-unavailable'));
  const actual = await execute(emitted);
  assert.deepEqual(actual, expected);
  assert.equal(actual.wasm, 42); assert.equal(actual.audioType, 'audio/wav');
  assert.ok(actual.aborted && actual.badBody && actual.badIntegrity);
  assert.deepEqual(actual.log, ['url', 'options', 'method', 'signal', 'url', 'options', 'method', 'signal']);
  assert.equal(actual.left.value, 42); assert.equal(actual.right.value, 42);
  assert.equal(actual.left.uri, 'data/left.json?version=1#selected');
  assert.ok(packed.outputBytes < 100000);
});

test('document fetch bases survive project transforms and retained scripts; response data stays raw', async () => {
  const f = fixture({
    'index.html': '<base href="./assets/"><script src="../classic.js"></script><script type="module" src="../src/main.mjs"></script>',
    'src/main.mjs': `export const load=()=>fetch('__FRONTEND_RESOURCE__');`,
    'classic.js': `globalThis.loadRaw=()=>fetch('body.js');`,
    'assets/settings.json': '{"base":"document"}',
    'assets/body.js': 'fetched source bytes must not run through the frontend',
  });
  const seen = [];
  await buildApplication(f.entry, f.out, {transformModule(source, {url}) {
    seen.push(url);return source.includes('__FRONTEND_RESOURCE__') ? source.replace('__FRONTEND_RESOURCE__', 'settings.json?mode=1#v') : null;
  }});
  for (const name of ['assets/settings.json', 'assets/body.js'])
    assert.deepEqual(fs.readFileSync(path.join(f.out, name)), fs.readFileSync(path.join(f.source, name)));
  assert.ok(!seen.some(url => url.endsWith('/assets/body.js')));
});

test('packing refuses opaque finite requests and cross-module fetch replacement before publishing', () => {
  for (const source of [
    `fetch('config.json',{get method(){return 'GET'}});`,
    `fetch('config.json',{method:'POST'});`, `fetch('https://example.invalid/config.json');`,
    `import './shim.mjs';fetch('config.json');`,
  ]) {
    const f = fixture({'index.html': '<script type="module" src="main.mjs"></script>',
      'main.mjs': source, 'shim.mjs': 'globalThis.fetch=()=>Promise.resolve();', 'config.json': '{}'});
    assert.throws(() => packHtml(f.entry, f.packed), {code: 'FETCH_URL'});
    assert.equal(fs.existsSync(f.packed), false);
  }
});

test('packing refuses Request replacement in other document modules or classic scripts', () => {
  for (const [script, shim] of [
    ['', 'globalThis.Request=class {};'],
    ['<script>var Request=class {};</script>', ''],
    ['<script>const Request=class {};</script>', ''],
    ['<script>if(true){var Request=class extends Request {};}</script>', ''],
    ['<script>for(var {Request} of [{Request:class {}}]){}</script>', ''],
    ['<script>{function Request(){}}</script>', ''],
  ]) {
    const f = fixture({'index.html': script + '<script type="module" src="main.mjs"></script>',
      'main.mjs': `import './shim.mjs';fetch(new Request('data.json'));`,
      'shim.mjs': shim, 'data.json': '{}'});
    assert.throws(() => packHtml(f.entry, f.packed), {code: 'FETCH_URL'});
    assert.equal(fs.existsSync(f.packed), false);
  }
});

test('imported document resources and default exports retain responses, effects and bases after relocation and packing', async () => {
  const f = fixture({
    'index.html': '<script type="module" src="src/main.mjs"></script>',
    'src/main.mjs': `import {selected, log} from '../config/relay.mjs';
      import * as paths from '../config/paths.mjs';
      export async function run(){const initial=log.slice();
        async function load(flag){const uri=flag?selected:paths.default;
          const response=await fetch(new Request((log.push('url'),uri),
            (log.push('options'),{method:'GET'})));
          const copy=response.clone();return {uri,value:await response.json(),raw:await copy.text()};}
        const left=await load(true),right=await load(false);
        const raw=await(await fetch(paths.raw)).text();
        const wasm=await WebAssembly.instantiateStreaming(fetch(paths.wasm));
        return {initial,left,right,raw,wasm:wasm.instance.exports.run(),log:log.slice()};}`,
    'config/relay.mjs': `export {first as selected, log} from './paths.mjs';`,
    'config/paths.mjs': `export const log=[];export const first=(log.push('configuration'),'data/left.json?v=1#selected');
      export default (log.push('default'),'data/right.json');export const raw='raw/body.txt';export const wasm='kernel.wasm';`,
    'data/left.json': '{"value":42}', 'data/right.json': '{"value":7}',
    'raw/body.txt': 'document-relative imported bytes',
    'kernel.wasm': Buffer.from('0061736d010000000105016000017f030201000707010372756e00000a06010400412a0b', 'hex'),
  });
  const directFile=path.join(f.root,'direct.html');
  packHtml(f.entry,directFile);
  const direct=application(fs.readFileSync(directFile,'utf8'),f.source);
  const built=await buildApplication(f.entry,f.out);
  for(const name of ['data/left.json','data/right.json','raw/body.txt','kernel.wasm'])
    assert.deepEqual(fs.readFileSync(path.join(f.out,name)),fs.readFileSync(path.join(f.source,name)));
  const referenceHost=await host(f.source);
  let expected;
  try { expected=await execute({...application(fs.readFileSync(f.entry,'utf8'),f.source),base:referenceHost.base}); }
  finally { await referenceHost.close(); }
  fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
  const relocated=path.join(f.root,'relocated');fs.renameSync(f.out,relocated);
  const builtEntry=path.join(relocated,built.htmlFile),builtHost=await host(relocated);
  try {
    assert.deepEqual(await execute({...application(fs.readFileSync(builtEntry,'utf8'),relocated),base:builtHost.base}),expected);
  } finally { await builtHost.close(); }
  packHtml(builtEntry,f.packed);
  const packed=application(fs.readFileSync(f.packed,'utf8'),relocated);
  fs.renameSync(relocated,path.join(f.root,'build-unavailable'));
  assert.deepEqual(await execute(direct),expected);
  assert.deepEqual(await execute(packed),expected);
  assert.deepEqual(expected.initial,['configuration','default']);
  assert.deepEqual(expected.log,['configuration','default','url','options','url','options']);
  assert.equal(expected.left.uri,'data/left.json?v=1#selected');
  assert.equal(expected.left.value.value,42);assert.equal(expected.right.value.value,7);
  assert.equal(expected.raw,'document-relative imported bytes');assert.equal(expected.wasm,42);
});

test('namespace barrels preserve fetch and lazy-module closure through relocation and both packing paths', async () => {
  const f=fixture({
    'index.html':'<script type="module" src="src/main.mjs"></script>',
    'src/main.mjs':`import files from '../config/relay.mjs';
      import {config} from '../config/outer.mjs'; import {log} from '../config/files.mjs';
      const alias=config.resources; const {first}=alias;
      export async function run(){const initial=log.slice(),responses=[];
        for(const flag of [true,false]){
          const uri=alias[(log.push('key:'+flag),flag?'first':'second')];
          const response=await fetch(new Request((log.push('url'),uri),(log.push('options'),{method:'GET'})));
          const clone=response.clone();responses.push([uri,await response.json(),await clone.text()]);}
        const raw=await(await fetch(files.raw)).text();
        const a=await import(config.modules.entry),again=await import(config.modules.entry);
        const other=await import(config.modules.variant);a.bump();
        function mutate(target){target.first='missing.json';}
        let mutation,tdz;try{mutate(files);}catch(error){mutation=error.name;}
        function before(){return fetch(early.first);const early=files;}
        try{before();}catch(error){tdz=error.name;}
        return {initial,responses,raw,first,same:a===again,different:a!==other,
          values:[a.value,other.value],mutation,tdz,log:log.slice()};}`,
    'config/files.mjs':`export const log=[];export const first=(log.push('files'),'data/first.json?v=1#selected');
      export const second='data/second.json';export const raw='raw/body.txt';`,
    'config/modules.mjs':`export const entry='../lazy/value.mjs',variant='../lazy/value.mjs?variant#view';`,
    'config/barrel.mjs':`export * as resources from './files.mjs';export * as modules from './modules.mjs';`,
    'config/relay.mjs':`export {resources as default} from './barrel.mjs';`,
    'config/outer.mjs':`import * as config from './barrel.mjs';export {config};`,
    'lazy/value.mjs':`export let value=7;export const bump=()=>++value;`,
    'data/first.json':'{"value":42}','data/second.json':'{"value":17}','raw/body.txt':'namespace resource bytes',
  });
  const directFile=path.join(f.root,'direct.html');packHtml(f.entry,directFile);
  const direct=application(fs.readFileSync(directFile,'utf8'),f.source);
  const built=await buildApplication(f.entry,f.out);
  for(const name of ['data/first.json','data/second.json','raw/body.txt'])
    assert.deepEqual(fs.readFileSync(path.join(f.out,name)),fs.readFileSync(path.join(f.source,name)));
  const referenceHost=await host(f.source);let expected;
  try{expected=await execute({...application(fs.readFileSync(f.entry,'utf8'),f.source),base:referenceHost.base});}
  finally{await referenceHost.close();}
  fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
  const relocated=path.join(f.root,'relocated');fs.renameSync(f.out,relocated);
  const builtEntry=path.join(relocated,built.htmlFile),builtHost=await host(relocated);
  try{assert.deepEqual(await execute({...application(fs.readFileSync(builtEntry,'utf8'),relocated),base:builtHost.base}),expected);}
  finally{await builtHost.close();}
  packHtml(builtEntry,f.packed);const packed=application(fs.readFileSync(f.packed,'utf8'),relocated);
  fs.renameSync(relocated,path.join(f.root,'build-unavailable'));
  assert.deepEqual(await execute(direct),expected);assert.deepEqual(await execute(packed),expected);
  assert.deepEqual(expected.initial,['files']);assert.equal(expected.same,true);assert.equal(expected.different,true);
  assert.deepEqual(expected.values,[8,7]);assert.equal(expected.mutation,'TypeError');assert.equal(expected.tdz,'ReferenceError');
  assert.equal(expected.raw,'namespace resource bytes');assert.equal(expected.first,'data/first.json?v=1#selected');
  assert.deepEqual(expected.log,['files','key:true','url','options','key:false','url','options']);
});

test('retained inline and scoped modules copy imported fetch resources from the same frontend snapshot', async () => {
  const f=fixture({
    'index.html': `<script type="importmap">{"imports":{"settings":"./config/default.mjs"},
      "scopes":{"./src/":{"settings":"./config/scoped.mjs"}}}</script>
      <script type="module">import {resource} from 'settings';
        export const open=name=>import(name);globalThis.loadInline=()=>fetch(resource);</script>
      <script type="module" src="src/main.mjs"></script>`,
    'src/main.mjs': `import {resource} from 'settings';
      export const open=name=>import(name);export const load=()=>fetch(resource);`,
    'config/default.mjs': `export const resource: string='data/default.json';`,
    'config/scoped.mjs': `export const resource: string='data/scoped.json';`,
    'data/default.json': '{"scope":"document"}','data/scoped.json': '{"scope":"module"}',
  });
  const seen=[];
  await buildApplication(f.entry,f.out,{transformModule(source,{url}){
    seen.push(url);return source.includes('resource: string')?source.replace('resource: string','resource'):null;
  }});
  for(const name of ['data/default.json','data/scoped.json'])
    assert.deepEqual(fs.readFileSync(path.join(f.out,name)),fs.readFileSync(path.join(f.source,name)));
  assert.match(fs.readFileSync(path.join(f.out,'src/main.mjs'),'utf8'),/import\(name\)/);
  assert.match(fs.readFileSync(path.join(f.out,'config/scoped.mjs'),'utf8'),/const resource=/);
  assert.equal(seen.filter(url=>url.endsWith('/config/scoped.mjs')).length,1);
});

test('imported fetch discovery admits only proved primitive strings and preserves request guards', () => {
  const files={
    'file:///app/config.mjs': `export const first=(observe(),'data/first.json');export default 'data/second.json';
      export let changing='mutable.json';export const object={entry:'object.json'};`,
    'file:///app/relay.mjs': `export {first as selected} from './config.mjs';`,
  };
  const imported=createImportedStringResolver({readModule:url=>files[url],
    resolveModule:(specifier,from)=>new URL(specifier,from).href});
  const options={resolveImportedString:imported('file:///app/main.mjs')};
  const source=`import {selected} from './relay.mjs';import * as paths from './config.mjs';
    function load(flag){const uri=flag?selected:paths.default;return fetch(new Request(uri));}
    fetch(paths.changing);fetch(paths.object.entry);fetch(paths[unknown]);
    function shadow(selected){return fetch(selected)}`;
  assert.deepEqual(analyzeDocumentFetch(source,options).sites.map(site=>site.candidates),
    [['data/first.json','data/second.json']]);
  assert.deepEqual(analyzeDocumentFetch(source).sites,[]);
  for(const suffix of ["fetch(selected,{method:'POST'})","fetch(new Request(selected,{method:'POST'}))",
    "globalThis.fetch=other;fetch(selected)","globalThis.Request=Other;fetch(new Request(selected))"]) {
    const sites=analyzeDocumentFetch(`import {selected} from './relay.mjs';${suffix}`,options).sites;
    assert.equal(sites.length,1);assert.equal(sites[0].admitted,false,suffix);
  }
});
