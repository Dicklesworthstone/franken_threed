// Native worker loader execution: source, relocated files, and offline HTML.
// Real ImageBitmap decoding/OffscreenCanvas pixels; no GPU or speed claim.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {buildModuleWorkerGraph} from './module_workers.mjs';
import {packHtml} from './pack_html.mjs';

const upstream = fileURLToPath(new URL('../../upstream/three.js/', import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-worker-loader-browser-'));
const source = path.join(root, 'source'), output = path.join(root, 'output'), packed = path.join(root, 'packed.html');
const raw = '{"asset":{"version":"2.0"},"buffers":[{"uri":"unrequested.bin"}]}';
const pixel = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==', 'base64');
function workerCode(base) {
  return `import {FileLoader} from ${JSON.stringify(base + 'src/loaders/FileLoader.js')};
import {ImageBitmapLoader} from ${JSON.stringify(base + 'src/loaders/ImageBitmapLoader.js')};
import {LoadingManager} from ${JSON.stringify(base + 'src/loaders/LoadingManager.js')};
try {
const events=[],order=[],manager=new LoadingManager(undefined,url=>events.push(url));
const files=new FileLoader(manager).setPath('assets/').setMimeType('text/plain');
const raw=await new Promise((resolve,reject)=>{files.load('model.gltf?version=2#raw',value=>{
  order.push('loaded');resolve(value);},undefined,reject);order.push('returned');});
const images=new ImageBitmapLoader(manager).setPath('assets/').setOptions({imageOrientation:'none',premultiplyAlpha:'none'});
const image=await images.loadAsync('pixel%20%23.png?version=3#image');
const canvas=new OffscreenCanvas(image.width,image.height),context=canvas.getContext('2d');context.drawImage(image,0,0);
const pixels=[...context.getImageData(0,0,image.width,image.height).data],size=[image.width,image.height];image.close();
postMessage({raw,pixels,size,closed:[image.width,image.height],order,events,worker:typeof document==='undefined'});
} catch(error) {postMessage({error:{name:error.name,message:error.message,stack:error.stack}});}`;
}
const document = '<!doctype html><script type="module" src="app.mjs"></script>';
const application = worker => `globalThis.run=()=>new Promise((resolve,reject)=>{
  const worker=new Worker(${JSON.stringify(worker)},{type:'module'});
  worker.onmessage=event=>{worker.terminate();resolve(event.data);};
  worker.onerror=event=>{worker.terminate();reject(new Error(event.message));};});`;
for (const [name, bytes] of Object.entries({
  'index.html': document, 'app.mjs': application('./worker.mjs'),
  'worker.mjs': workerCode(pathToFileURL(upstream + path.sep).href),
  'assets/model.gltf': raw, 'assets/pixel #.png': pixel,
})) {
  const file = path.join(source, name); fs.mkdirSync(path.dirname(file), {recursive: true}); fs.writeFileSync(file, bytes, {flag: 'wx'});
}
const graph = buildModuleWorkerGraph(pathToFileURL(path.join(source, 'worker.mjs')).href, {requireClosedRuntimeUrls: true});
assert.equal(graph.assetCount, 2);
for (const file of graph.files) {
  const name = path.join(output, file.fileName); fs.mkdirSync(path.dirname(name), {recursive: true}); fs.writeFileSync(name, file.source, {flag: 'wx'});
}
fs.writeFileSync(path.join(output, 'index.html'), document, {flag: 'wx'});
fs.writeFileSync(path.join(output, 'app.mjs'), application('./' + graph.entryFile), {flag: 'wx'});
packHtml(path.join(output, 'index.html'), packed);
let relocated = output;
const types = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.gltf': 'model/gltf+json', '.png': 'image/png'};
const server = http.createServer((request, response) => {
  try {
    const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    if (pathname === '/source/worker.mjs') { response.writeHead(200, {'content-type': 'text/javascript'}).end(workerCode('/upstream/')); return; }
    const prefix = ['/source/', '/upstream/', '/output/'].find(prefix => pathname.startsWith(prefix));
    if (!prefix) { response.writeHead(404).end(); return; }
    const base = prefix === '/source/' ? source : prefix === '/upstream/' ? upstream : relocated;
    const file = path.resolve(base, pathname.slice(prefix.length));
    if (!file.startsWith(path.resolve(base) + path.sep)) { response.writeHead(403).end(); return; }
    response.writeHead(200, {'content-type': types[path.extname(file)] ?? 'application/octet-stream'}).end(fs.readFileSync(file));
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const base = `http://127.0.0.1:${server.address().port}`;
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
const chromePackage = process.env.F3D_CHROMIUM_PACKAGE
  ? (await import(pathToFileURL(process.env.F3D_CHROMIUM_PACKAGE).href)).default : null;
let browser;
try {
  browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH ?? '/opt/pw-browsers/chromium',
    args: [...(chromePackage?.args ?? []), '--no-sandbox', '--disable-dev-shm-usage']});
  async function capture(url, offline = false) {
    const context = await browser.newContext({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'});
    const page = await context.newPage(), errors = [], denied = [], requests = [];
    page.on('pageerror', error => errors.push(error.message));
    context.on('request', request => requests.push(request.url()));
    if (offline) await context.route('**/*', route => {
      if (route.request().isNavigationRequest() && route.request().url() === url)
        return route.fulfill({contentType: 'text/html', body: fs.readFileSync(packed)});
      if (/^(blob|data):/.test(route.request().url())) return route.continue();
      denied.push(route.request().url()); return route.abort();
    });
    try {
      await page.goto(url); await page.waitForFunction(() => typeof globalThis.run === 'function');
      const result = await page.evaluate(() => globalThis.run());
      assert.ok(!result.error, JSON.stringify(result.error));
      assert.deepEqual(errors, []); assert.deepEqual(denied, []);
      if (offline) assert.ok(requests.every(request => request === url || /^(blob|data):/.test(request)), requests.join('\n'));
      return result;
    } finally { await context.close(); }
  }
  const original = await capture(base + '/source/index.html');
  fs.renameSync(source, path.join(root, 'source-unavailable'));
  relocated = path.join(root, 'relocated'); fs.renameSync(output, relocated);
  assert.deepEqual(await capture(base + '/output/index.html'), original);
  fs.renameSync(relocated, path.join(root, 'output-unavailable'));
  const offline = await capture(base + '/standalone.html', true);
  assert.deepEqual(offline, original); assert.equal(offline.raw, raw);
  assert.deepEqual(offline.pixels, [255, 0, 0, 255]); assert.deepEqual(offline.size, [1, 1]);
  assert.deepEqual(offline.closed, [0, 0]); assert.equal(offline.worker, true);
  assert.deepEqual(offline.order, ['returned', 'loaded']);
  console.log(JSON.stringify({ok: true, browser: browser.version(), modes: ['source', 'relocated', 'offline'],
    workerLoaders: ['FileLoader', 'ImageBitmapLoader'], pixels: offline.pixels, artifacts: root}));
} finally { await browser?.close(); await new Promise(resolve => server.close(resolve)); }
