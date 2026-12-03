import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {Worker} from 'node:worker_threads';
import {parse} from 'acorn';
import {buildModuleWorkerGraph} from './module_workers.mjs';
import {packHtml} from './pack_html.mjs';
import {createThreeWorkerLoaderResourceModule, isThreeWorkerLoaderResourceModule} from './three_loader_resources.mjs';

const upstream = new URL('../../upstream/three.js/', import.meta.url);
const fileLoader = new URL('src/loaders/FileLoader.js', upstream).href;
const manager = new URL('src/loaders/LoadingManager.js', upstream).href;
const data = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-worker-loaders-'));
  const source = path.join(root, 'source');
  for (const [name, bytes] of Object.entries(files)) {
    const file = path.join(source, name); fs.mkdirSync(path.dirname(file), {recursive: true}); fs.writeFileSync(file, bytes);
  }
  return {root, source, entry: pathToFileURL(path.join(source, 'worker.mjs')).href};
}
function emit(graph, directory) {
  for (const file of graph.files) {
    const name = path.join(directory, file.fileName); fs.mkdirSync(path.dirname(name), {recursive: true}); fs.writeFileSync(name, file.source);
  }
}

// Native threads, modules, Request/Response, promises and data fetches execute
// the unchanged source/emitted workers. This host supplies browser-relative
// Request resolution and local HTTP response bytes, not image/GPU simulation.
const host = new URL(data(`
import fs from 'node:fs'; import {parentPort,workerData} from 'node:worker_threads';
const NativeRequest=Request,nativeFetch=fetch;
globalThis.self=globalThis;globalThis.location=new URL(workerData.url);
globalThis.Request=class extends NativeRequest {
  constructor(input,options){super(typeof input==='string'?new URL(input,workerData.url):input,options);}
};
globalThis.ProgressEvent=class extends Event {constructor(type,details){super(type);Object.assign(this,details);}};
globalThis.fetch=async(input,options)=>{
  const url=new URL(input instanceof NativeRequest?input.url:String(input),workerData.url);
  if(url.protocol==='file:'&&workerData.files)return new Response(fs.readFileSync(url));
  if(url.protocol!=='data:')throw new Error('Undeclared worker fetch: '+url);
  return nativeFetch(input,options);
};
globalThis.postMessage=value=>parentPort.postMessage(value);
await import(workerData.url);
`));
async function execute(url, files = true) {
  const worker = new Worker(host, {workerData: {url, files}}); let timer;
  try { return await new Promise((resolve, reject) => {
    timer = setTimeout(() => reject(new Error('Worker loader did not finish')), 10000);
    worker.once('message', resolve); worker.once('error', reject);
    worker.once('exit', code => { if (code) reject(new Error(`Worker exited ${code}`)); });
  }); } finally { clearTimeout(timer); await worker.terminate(); }
}
async function packedWorker(directory, entryFile, output) {
  fs.writeFileSync(path.join(directory, 'index.html'), '<script type="module" src="app.mjs"></script>');
  fs.writeFileSync(path.join(directory, 'app.mjs'), `export const start=()=>new Worker(${JSON.stringify('./' + entryFile)},{type:'module'});`);
  packHtml(path.join(directory, 'index.html'), output);
  const html = fs.readFileSync(output, 'utf8');
  const imports = Object.values(JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)[1]).imports);
  for (const url of imports) {
    const source = Buffer.from(url.split(',')[1].split('#')[0], 'base64').toString();
    for (const node of parse(source, {ecmaVersion: 'latest', sourceType: 'module'}).body) {
      if (node.type !== 'ImportDeclaration' || !node.source.value.startsWith('data:')) continue;
      const factory = await import(node.source.value);
      if (typeof factory.default !== 'function') continue;
      const blob = factory.default(); return data(await (await fetch(blob)).text());
    }
  }
  throw new Error('Packed worker factory was not emitted');
}

test('worker FileLoader preserves raw assets, parser settings, callbacks and its entry base after relocation and packing', async () => {
  const raw = '{"asset":{"version":"2.0"},"buffers":[{"uri":"not-a-loader-dependency.bin"}]}';
  const f = fixture({
    'worker.mjs': "import {run} from './helpers/read.mjs';postMessage(await run());",
    'helpers/read.mjs': `import {FileLoader} from ${JSON.stringify(fileLoader)};
      import {LoadingManager} from ${JSON.stringify(manager)};
      export async function run(){const events=[],order=[];
        const manager=new LoadingManager(undefined,url=>events.push(url));
        const files=new FileLoader(manager).setPath('data/').setMimeType('text/plain');
        const raw=await new Promise((resolve,reject)=>{files.load('model%20%23.gltf?choice=2#bytes',x=>{order.push('loaded');resolve(x);},undefined,reject);order.push('returned');});
        const bytes=await new FileLoader().setResponseType('arraybuffer').loadAsync('data/raw.bin');
        const json=await new FileLoader().setResponseType('json').loadAsync('data/value.json');
        let error;try{await new FileLoader().setResponseType('json').loadAsync('data/bad.json');}catch(e){error=e.name;}
        return {raw,bytes:[...new Uint8Array(bytes)],json,events,order,error};}`,
    'data/model #.gltf': raw, 'data/raw.bin': Buffer.from([0, 127, 255]),
    'data/value.json': '{"answer":42}', 'data/bad.json': '{broken',
  });
  const original = await execute(f.entry);
  const graph = buildModuleWorkerGraph(f.entry, {requireClosedRuntimeUrls: true});
  assert.equal(graph.assetCount, 4); assert.ok(graph.watchFiles.includes(path.join(f.source, 'data/raw.bin')));
  const output = path.join(f.root, 'output'); emit(graph, output);
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  assert.deepEqual(await execute(pathToFileURL(path.join(output, graph.entryFile)).href), original);
  const packed = await packedWorker(output, graph.entryFile, path.join(f.root, 'packed.html'));
  fs.renameSync(output, path.join(f.root, 'output-unavailable'));
  assert.deepEqual(await execute(packed, false), original);
  assert.equal(original.raw, raw); assert.deepEqual(original.bytes, [0, 127, 255]);
  assert.deepEqual(original.json, {answer: 42}); assert.equal(original.error, 'SyntaxError');
  assert.deepEqual(original.order, ['returned', 'loaded']);
  assert.deepEqual(original.events, ['data/model%20%23.gltf?choice=2#bytes']);
});

test('worker loader closure rejects dynamic paths, escapes, missing files and arbitrary host consumers', () => {
  for (const code of [
    "new FileLoader().loadAsync(runtimeURL);",
    "const loader=new FileLoader();expose(loader);loader.load('data.txt');",
    "export {FileLoader};new FileLoader().load('data.txt');",
    "const Alias=FileLoader;expose(Alias);new Alias().load('data.txt');",
    "new FileLoader(manager).load('data.txt');",
    "new FileLoader().load('missing.txt');",
    "new FileLoader().load('https://example.invalid/data.txt');",
    "new FileLoader().manager.setURLModifier(resolve);",
    "globalThis.fetch=customFetch;new FileLoader().load('data.txt');",
    "new Request(runtimeURL);new FileLoader().load('data.txt');",
  ]) {
    const f = fixture({'worker.mjs': `import {FileLoader} from ${JSON.stringify(fileLoader)};${code}`, 'data.txt': 'source'});
    assert.throws(() => buildModuleWorkerGraph(f.entry, {requireClosedRuntimeUrls: true}), {code: 'F3D_WORKER_DYNAMIC_RESOURCE'}, code);
    const open = buildModuleWorkerGraph(f.entry);
    assert.ok(!open.files.some(file => file.fileName.endsWith('/f3d-loader-resources.mjs')), code);
  }
  const f = fixture({'worker.mjs': `import * as files from ${JSON.stringify(fileLoader)};use(files);`, 'data.txt': 'source'});
  assert.throws(() => buildModuleWorkerGraph(f.entry, {requireClosedRuntimeUrls: true}), {code: 'F3D_WORKER_DYNAMIC_RESOURCE'});
  const changed = fixture({'worker.mjs': `import {FileLoader} from ${JSON.stringify(fileLoader)};new FileLoader().load('data.txt');`, 'data.txt': 'source'});
  assert.throws(() => buildModuleWorkerGraph(changed.entry, {requireClosedRuntimeUrls: true,
    transformModule: (source, {url}) => url === fileLoader ? source + '\n// changed loader' : source}), {code: 'F3D_WORKER_DYNAMIC_RESOURCE'});
});

test('worker loader helper fingerprint preserves raw byte routing and rejects modified code', () => {
  const source = createThreeWorkerLoaderResourceModule([['https://f3d-worker.invalid/a.gltf', './data.gltf']], 'https://f3d-worker.invalid/worker.mjs');
  const ast = parse(source, {ecmaVersion: 'latest', sourceType: 'module'});
  assert.equal(isThreeWorkerLoaderResourceModule(source, ast), true);
  assert.equal(isThreeWorkerLoaderResourceModule(source + '\n// changed', ast), false);
});

test('nested worker realms keep one shared loader module relative to each worker entry', async () => {
  const f = fixture({
    'worker.mjs': "new Worker('./first/child.mjs',{type:'module'});new Worker('./second/child.mjs',{type:'module'});",
    'first/child.mjs': "import {read} from '../common.mjs';postMessage(await read());",
    'second/child.mjs': "import {read} from '../common.mjs';postMessage(await read());",
    'common.mjs': `import {FileLoader} from ${JSON.stringify(fileLoader)};export const read=()=>new FileLoader().loadAsync('value.txt');`,
    'first/value.txt': 'first realm', 'second/value.txt': 'second realm',
  });
  const graph = buildModuleWorkerGraph(f.entry, {requireClosedRuntimeUrls: true, documentRoot: f.source});
  assert.equal(graph.assetCount, 2);
  assert.equal(graph.files.filter(file => file.fileName.endsWith('/f3d-loader-resources.mjs')).length, 2);
  assert.throws(() => buildModuleWorkerGraph(f.entry, {requireClosedRuntimeUrls: true,
    documentRoot: f.source, maxBytes: graph.outputBytes - 1}), {code: 'F3D_WORKER_BUDGET'});
  const output = path.join(f.root, 'output'); emit(graph, output);
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  for (const [directory, expected] of [['first', 'first realm'], ['second', 'second realm']]) {
    const entry = graph.entries.find(entry => entry.url.endsWith(`/${directory}/child.mjs`));
    assert.deepEqual(await execute(pathToFileURL(path.join(output, entry.fileName)).href), expected);
    const packed = await packedWorker(output, entry.fileName, path.join(f.root, `${directory}.html`));
    assert.deepEqual(await execute(packed, false), expected);
  }
});

test('worker relative paths share the declared application root without inventing a base for outside entries', async () => {
  const f = fixture({
    'worker.mjs': "new Worker('./jobs/child.mjs',{type:'module'});",
    'jobs/child.mjs': `import {FileLoader} from ${JSON.stringify(fileLoader)};postMessage(await new FileLoader().loadAsync('../shared/value.txt'));`,
    'shared/value.txt': 'application root',
  });
  const options = {requireClosedRuntimeUrls: true, documentUrl: new URL('./index.html', f.entry).href};
  const graph = buildModuleWorkerGraph(f.entry, options);
  const output = path.join(f.root, 'output'); emit(graph, output);
  const child = graph.entries.find(entry => entry.url.endsWith('/jobs/child.mjs'));
  assert.equal(await execute(pathToFileURL(path.join(output, child.fileName)).href), 'application root');
  assert.throws(() => buildModuleWorkerGraph(new URL('./jobs/child.mjs', f.entry).href,
    {...options, documentRoot: path.join(f.source, 'shared')}), {code: 'F3D_WORKER_DYNAMIC_RESOURCE'});
});
