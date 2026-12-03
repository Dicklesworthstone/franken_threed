// Native inline glTF parsing: original source, relocated files, and offline HTML.
// Real geometry/image decoding and parser contracts; no renderer or speed claim.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {Worker} from 'node:worker_threads';
import {packHtml} from './pack_html.mjs';

const upstream = fileURLToPath(new URL('../../upstream/three.js/', import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-gltf-parse-browser-'));
const source = path.join(root, 'source'), ordinary = path.join(root, 'ordinary');
const prepared = path.join(root, 'prepared'), packed = path.join(root, 'packed.html');
const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
const pixel = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==', 'base64');
const model = {
  asset: {version: '2.0'}, extensionsUsed: ['KHR_materials_unlit'],
  buffers: [{uri: 'mesh%20%23.bin?version=2#vertices', byteLength: 60}],
  bufferViews: [{buffer: 0, byteOffset: 0, byteLength: 36}, {buffer: 0, byteOffset: 36, byteLength: 24}],
  accessors: [{bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0]},
    {bufferView: 1, componentType: 5126, count: 3, type: 'VEC2'}],
  images: [{uri: 'pixel%20%23.png?version=3#albedo'}], textures: [{source: 0}],
  materials: [{pbrMetallicRoughness: {baseColorTexture: {index: 0}}, extensions: {KHR_materials_unlit: {}}}],
  meshes: [{primitives: [{attributes: {POSITION: 0, TEXCOORD_0: 1}, material: 0}]}],
  nodes: [{mesh: 0, name: 'inline triangle'}], scenes: [{nodes: [0]}], scene: 0,
  extras: {uri: 'metadata-is-not-a-resource.bin'},
};
const raw = JSON.stringify(model), leading = JSON.stringify({...model,
  buffers: [{...model.buffers[0], uri: '/' + model.buffers[0].uri}],
  images: [{uri: '/' + model.images[0].uri}],
});

// A source-only application import map keeps this fixture small. Every export
// is the original pinned class, including the loaders and their host calls.
const sourceModules = [
  'animation/AnimationClip.js', 'animation/AnimationMixer.js', 'animation/PropertyBinding.js',
  'animation/tracks/NumberKeyframeTrack.js', 'animation/tracks/QuaternionKeyframeTrack.js',
  'animation/tracks/VectorKeyframeTrack.js', 'cameras/OrthographicCamera.js', 'cameras/PerspectiveCamera.js',
  'constants.js', 'core/BufferAttribute.js', 'core/BufferGeometry.js', 'core/InstancedBufferAttribute.js',
  'core/InterleavedBuffer.js', 'core/InterleavedBufferAttribute.js', 'core/Object3D.js', 'helpers/SkeletonHelper.js',
  'lights/DirectionalLight.js', 'lights/PointLight.js', 'lights/SpotLight.js',
  'loaders/FileLoader.js', 'loaders/ImageBitmapLoader.js', 'loaders/Loader.js', 'loaders/LoaderUtils.js',
  'loaders/TextureLoader.js', 'materials/Materials.js', 'math/Box3.js', 'math/Color.js', 'math/ColorManagement.js',
  'math/Interpolant.js', 'math/MathUtils.js', 'math/Matrix4.js', 'math/Quaternion.js', 'math/Sphere.js',
  'math/Vector2.js', 'math/Vector3.js', 'objects/Bone.js', 'objects/Group.js', 'objects/InstancedMesh.js',
  'objects/Line.js', 'objects/LineLoop.js', 'objects/LineSegments.js', 'objects/Mesh.js', 'objects/Points.js',
  'objects/Skeleton.js', 'objects/SkinnedMesh.js', 'textures/Texture.js',
];
const facade = base => sourceModules.map(file => `export * from ${JSON.stringify(base + 'src/' + file)};`).join('\n');
const html = '<!doctype html><link rel="icon" href="data:,"><script type="importmap">' +
  JSON.stringify({imports: {three: './three.mjs'}}) + '</script><script type="module" src="app.mjs"></script>';
function application(base) {
  return `import {GLTFLoader} from ${JSON.stringify(base + 'examples/jsm/loaders/GLTFLoader.js')};
const raw=${JSON.stringify(raw)},leading=${JSON.stringify(leading)};
async function describe(result){
  const mesh=result.scene.children[0],image=mesh.material.map.image;
  if(image instanceof HTMLImageElement)await image.decode();
  const canvas=new OffscreenCanvas(image.width,image.height),context=canvas.getContext('2d');context.drawImage(image,0,0);
  return {positions:[...mesh.geometry.attributes.position.array],uv:[...mesh.geometry.attributes.uv.array],
    pixels:[...context.getImageData(0,0,image.width,image.height).data],size:[image.width,image.height],
    path:result.parser.options.path,bufferURI:result.parser.json.buffers[0].uri,imageURI:result.parser.json.images[0].uri,
    metadata:result.parser.json.extras,material:mesh.material.type,name:mesh.name};
}
globalThis.run=async()=>{
  const loader=new GLTFLoader().setPath('ignored/').setResourcePath('first/');
  const pending=loader.parseAsync(raw,'');loader.setResourcePath('later/');
  const later=await loader.parseAsync(raw,undefined),first=await pending;
  const sequence=[];let immediate;
  const explicit=await new Promise((resolve,reject)=>{
    immediate=new GLTFLoader().setPath('ignored/').setResourcePath('unused/')
      .parse(raw,'explicit/',value=>{sequence.push('loaded');resolve(value);},reject);
    sequence.push('returned');
  });
  const joined=await new GLTFLoader().parseAsync(leading,'joined');
  const doubled=await new GLTFLoader().parseAsync(leading,'joined/');
  let syncError,callback=false,rejected;
  try{new GLTFLoader().parse('{','',()=>{callback=true;},()=>{callback=true;});}catch(error){syncError=error.name;}
  try{await new GLTFLoader().parseAsync('\uFEFF'+raw,'');}catch(error){rejected=error.name;}
  const summary={first:await describe(first),later:await describe(later),explicit:await describe(explicit),
    joined:await describe(joined),doubled:await describe(doubled),sequence,immediate:immediate===undefined,
    independent:first.scene!==later.scene&&first.scene.children[0].geometry!==later.scene.children[0].geometry,
    errors:{syncError,callback,rejected},raw};
  for(const result of [first,later,explicit,joined,doubled]){
    const mesh=result.scene.children[0];mesh.material.map.image.close?.();mesh.material.map.dispose();mesh.material.dispose();mesh.geometry.dispose();
  }
  return summary;
};`;
}
function write(directory, name, bytes) {
  const file = path.join(directory, name); fs.mkdirSync(path.dirname(file), {recursive: true}); fs.writeFileSync(file, bytes, {flag: 'wx'});
}
const assets = new Map();
for (const [directory, scale] of [['first', 1], ['later', 2], ['explicit', 3], ['joined', 4]]) {
  assets.set(directory + '/mesh #.bin', Buffer.from(new Float32Array([...positions, 0, 0, scale, 0, 0, scale]).buffer));
  assets.set(directory + '/pixel #.png', pixel);
}
for (const [name, bytes] of assets) write(source, name, bytes);
write(source, 'index.html', html);
write(source, 'app.mjs', application(pathToFileURL(upstream + path.sep).href));
write(source, 'three.mjs', facade(pathToFileURL(upstream + path.sep).href));

// Each ordinary build has its own isolate; release parser/linker heaps before
// the next build and the browser comparison, rather than retaining two graphs.
const builder = new URL('data:text/javascript;base64,' + Buffer.from(`
import {parentPort,workerData} from 'node:worker_threads';
import {buildApplication} from ${JSON.stringify(new URL('./build_application.mjs', import.meta.url).href)};
try{const result=await buildApplication(workerData.entry,workerData.output,{prepareStandaloneLoaders:workerData.standalone});
parentPort.postMessage({entries:result.entryFiles});}catch(error){parentPort.postMessage({error:error.stack});process.exitCode=1;}
`).toString('base64'));
async function build(output, standalone) {
  const worker = new Worker(builder, {workerData: {entry: path.join(source, 'index.html'), output, standalone}});
  await new Promise((resolve, reject) => {
    let result;
    worker.once('message', value => { result = value; }); worker.once('error', reject);
    worker.once('exit', code => code || result?.error ? reject(new Error(result?.error ?? `Build exited ${code}`)) : resolve(result));
  });
  for (const [name, bytes] of assets) assert.deepEqual(fs.readFileSync(path.join(output, name)), bytes, name);
}
await build(ordinary, false);
await build(prepared, true);
packHtml(path.join(prepared, 'index.html'), packed);

let referenceAvailable = true, relocated = ordinary;
const types = {'.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.png': 'image/png'};
const server = http.createServer((request, response) => {
  try {
    const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    if (referenceAvailable && ['/source/app.mjs', '/source/three.mjs'].includes(pathname)) {
      response.writeHead(200, {'content-type': 'text/javascript'}).end(pathname.endsWith('/app.mjs') ? application('/upstream/') : facade('/upstream/')); return;
    }
    const prefix = ['/source/', '/upstream/', '/relocated/'].find(value => pathname.startsWith(value));
    if (!prefix || prefix !== '/relocated/' && !referenceAvailable) { response.writeHead(404).end(); return; }
    const directory = prefix === '/source/' ? source : prefix === '/upstream/' ? upstream : relocated;
    const file = path.resolve(directory, pathname.slice(prefix.length));
    if (!file.startsWith(path.resolve(directory) + path.sep)) { response.writeHead(403).end(); return; }
    response.writeHead(200, {'content-type': types[path.extname(file)] ?? 'application/octet-stream'}).end(fs.readFileSync(file));
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
const chromePackage = process.env.F3D_CHROMIUM_PACKAGE
  ? (await import(pathToFileURL(process.env.F3D_CHROMIUM_PACKAGE).href)).default : null;
let browser;
try {
  browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH,
    args: [...(chromePackage?.args ?? []), '--no-sandbox', '--disable-dev-shm-usage']});
  async function capture(url, offline = false) {
    const context = await browser.newContext({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'});
    const page = await context.newPage(), errors = [], requests = [], blocked = [];
    page.on('pageerror', error => errors.push(error.message));
    context.on('request', request => requests.push(request.url()));
    if (offline) await context.route('**/*', route => {
      if (route.request().isNavigationRequest() && route.request().url() === url)
        return route.fulfill({contentType: 'text/html', body: fs.readFileSync(packed)});
      if (/^(blob|data):/.test(route.request().url())) return route.continue();
      blocked.push(route.request().url()); return route.abort();
    });
    try {
      await page.goto(url); await page.waitForFunction(() => typeof globalThis.run === 'function');
      const value = await page.evaluate(() => globalThis.run());
      assert.deepEqual(errors, []); assert.deepEqual(blocked, []);
      if (offline) assert.ok(requests.every(request => request === url || /^(blob|data):/.test(request)), requests.join('\n'));
      return value;
    } finally { await context.close(); }
  }
  const original = await capture(origin + '/source/index.html');
  referenceAvailable = false; fs.renameSync(source, path.join(root, 'source-unavailable'));
  relocated = path.join(root, 'relocated'); fs.renameSync(ordinary, relocated);
  assert.deepEqual(await capture(origin + '/relocated/index.html'), original);
  fs.renameSync(relocated, path.join(root, 'ordinary-unavailable')); fs.renameSync(prepared, path.join(root, 'prepared-unavailable'));
  const offline = await capture(origin + '/standalone.html', true);
  assert.deepEqual(offline, original);
  for (const [name, scale] of [['first', 1], ['later', 2], ['explicit', 3], ['joined', 4], ['doubled', 4]]) {
    assert.deepEqual(offline[name].positions, positions); assert.deepEqual(offline[name].uv, [0, 0, scale, 0, 0, scale]);
    assert.deepEqual(offline[name].pixels, [255, 0, 0, 255]); assert.deepEqual(offline[name].size, [1, 1]);
  }
  assert.deepEqual(offline.sequence, ['returned', 'loaded']); assert.equal(offline.immediate, true); assert.equal(offline.independent, true);
  assert.deepEqual(offline.errors, {syncError: 'SyntaxError', callback: false, rejected: 'SyntaxError'});
  assert.equal(offline.raw, raw);
  console.log(JSON.stringify({ok: true, browser: browser.version(), modes: ['source', 'relocated', 'offline'],
    parsers: ['parse', 'parseAsync'], pixels: offline.first.pixels, paths: ['first', 'later', 'explicit', 'joined', 'doubled'].map(name => offline[name].path), artifacts: root}));
} finally { await browser?.close(); await new Promise(resolve => server.close(resolve)); }
