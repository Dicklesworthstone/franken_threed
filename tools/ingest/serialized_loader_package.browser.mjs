// Pinned serialized loaders in original, relocated and offline browser builds.
// Real image decoding and animation are compared; no GPU/performance claim.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

const upstream = fileURLToPath(new URL('../../upstream/three.js/', import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-serialized-loaders-'));
const source = path.join(root, 'source'), output = path.join(root, 'build'), packed = path.join(root, 'packed.html');
const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
const scene = {
  metadata: {version: 4.7, type: 'Object'},
  geometries: [{uuid: 'triangle', type: 'BufferGeometry', data: {attributes: {
    position: {itemSize: 3, type: 'Float32Array', array: positions, normalized: false},
  }}}],
  images: [{uuid: 'image', url: 'pixel.png?version=1#image'}],
  textures: [{uuid: 'texture', image: 'image', wrap: [1001, 1001], flipY: true}],
  materials: [{uuid: 'surface', type: 'MeshBasicNodeMaterial', color: 0xffffff, map: 'texture', inputNodes: {}}],
  object: {uuid: 'scene', type: 'Scene', children: [
    {uuid: 'mesh', type: 'Mesh', name: 'saved triangle', geometry: 'triangle', material: 'surface'},
  ]},
};
const assets = {
  'saved/clips.json': JSON.stringify([{name: 'move', duration: 2, tracks: [
    {name: '.position[x]', type: 'number', times: [0, 2], values: [0, 4]},
  ]}]),
  'saved/material.json': JSON.stringify({type: 'MeshBasicMaterial', color: 0x336699, opacity: .75, transparent: true}),
  'saved/node-material.json': JSON.stringify({type: 'MeshBasicNodeMaterial', inputNodes: {colorNode: 'tint'}}),
  'saved/node.json': JSON.stringify({type: 'SavedNode', uuid: 'saved-node', nodes: [], value: .375}),
  'saved/scene.json': JSON.stringify(scene),
  'textures/pixel.png': Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==', 'base64'),
};
for (const [name, bytes] of Object.entries(assets)) {
  const file = path.join(source, name); fs.mkdirSync(path.dirname(file), {recursive: true});
  fs.writeFileSync(file, bytes, {flag: 'wx'});
}
function application(rootUrl) {
  const at = file => JSON.stringify(rootUrl + file);
  return `import {AnimationLoader} from ${at('src/loaders/AnimationLoader.js')};
import {MaterialLoader} from ${at('src/loaders/MaterialLoader.js')};
import {AnimationMixer} from ${at('src/animation/AnimationMixer.js')};
import {Vector3} from ${at('src/math/Vector3.js')};
import NodeLoader from ${at('src/loaders/nodes/NodeLoader.js')};
import NodeMaterialLoader from ${at('src/loaders/nodes/NodeMaterialLoader.js')};
import NodeObjectLoader from ${at('src/loaders/nodes/NodeObjectLoader.js')};
import MeshBasicNodeMaterial from ${at('src/materials/nodes/MeshBasicNodeMaterial.js')};
import Node from ${at('src/nodes/core/Node.js')};
import ConstNode from ${at('src/nodes/core/ConstNode.js')};
// r186 NodeLoader writes uuid; use a registered source-valid writable UUID.
class SavedNode extends Node {
  get uuid(){ return this.savedUuid ?? super.uuid; }
  set uuid(value){ this.savedUuid=value; }
  deserialize(json){ super.deserialize(json); this.savedValue=json.value; }
}
globalThis.run=async()=>{
  const sequence=[];
  let resolveMaterial,rejectMaterial;
  const pending=new Promise((resolve,reject)=>{resolveMaterial=resolve;rejectMaterial=reject;});
  const loader=new MaterialLoader().setPath('saved/');
  loader.load('material.json',value=>{sequence.push('loaded');resolveMaterial(value);},undefined,rejectMaterial);
  sequence.push('returned');const material=await pending;
  const clips=await new AnimationLoader().setPath('saved/').loadAsync('clips.json');
  const tint=new ConstNode(new Vector3(.25,.5,.75),'vec3');
  const nodeMaterial=await new NodeMaterialLoader().setPath('saved/')
    .setNodeMaterials({MeshBasicNodeMaterial}).setNodes({tint}).loadAsync('node-material.json');
  const node=await new NodeLoader().setNodes({SavedNode}).setPath('saved/').loadAsync('node.json');
  const objects=new NodeObjectLoader().setPath('saved/').setResourcePath('textures/')
    .setNodeMaterials({MeshBasicNodeMaterial});
  const first=await objects.loadAsync('scene.json'),second=await objects.loadAsync('scene.json');
  const mesh=first.children[0],other=second.children[0],image=mesh.material.map.image;
  await image.decode();
  const canvas=document.createElement('canvas');canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
  const context=canvas.getContext('2d');context.drawImage(image,0,0);
  const pixels=[...context.getImageData(0,0,canvas.width,canvas.height).data];
  const mixer=new AnimationMixer(mesh);mixer.clipAction(clips[0]).play();mixer.update(.5);
  const result={sequence,material:{type:material.type,color:material.color.toArray(),opacity:material.opacity,transparent:material.transparent},
    clips:clips.map(clip=>({name:clip.name,duration:clip.duration,tracks:clip.tracks.map(track=>({name:track.name,times:[...track.times],values:[...track.values]}))})),
    nodeMaterial:{type:nodeMaterial.type,sameNode:nodeMaterial.colorNode===tint},node:{uuid:node.uuid,value:node.savedValue},
    scene:{type:first.type,name:mesh.name,material:mesh.material.type,positions:[...mesh.geometry.attributes.position.array],
      x:mesh.position.x,otherX:other.position.x,independent:first!==second&&mesh.geometry!==other.geometry&&mesh.material!==other.material&&mesh.material.map!==other.material.map,
      image:[image.naturalWidth,image.naturalHeight],pixels}};
  mixer.stopAllAction();mixer.uncacheRoot(mesh);return result;
};`;
}
const html = '<!doctype html><script type="module" src="app.mjs"></script>';
fs.writeFileSync(path.join(source, 'index.html'), html, {flag: 'wx'});
fs.writeFileSync(path.join(source, 'app.mjs'), application(pathToFileURL(upstream + path.sep).href), {flag: 'wx'});
await buildApplication(path.join(source, 'index.html'), output, {prepareStandaloneLoaders: true});
for (const [name, bytes] of Object.entries(assets)) assert.deepEqual(fs.readFileSync(path.join(output, name)), Buffer.from(bytes), name);
packHtml(path.join(output, 'index.html'), packed);

let relocated = output;
const types = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.png': 'image/png'};
const server = http.createServer((request, response) => {
  try {
    const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    if (pathname === '/source/app.mjs') {
      response.writeHead(200, {'content-type': 'text/javascript'}).end(application('/upstream/')); return;
    }
    const prefix = ['/upstream/', '/built/', '/source/'].find(prefix => pathname.startsWith(prefix));
    if (!prefix) { response.writeHead(404).end(); return; }
    const base = prefix === '/upstream/' ? upstream : prefix === '/built/' ? relocated : source;
    const file = path.resolve(base, pathname.slice(prefix.length));
    if (!file.startsWith(path.resolve(base) + path.sep)) { response.writeHead(403).end(); return; }
    response.writeHead(200, {'content-type': types[path.extname(file)] ?? 'application/octet-stream'}).end(fs.readFileSync(file));
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const base = `http://127.0.0.1:${server.address().port}`;
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
let browser;
try {
  browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH ?? '/opt/pw-browsers/chromium',
    args: ['--no-sandbox', '--disable-dev-shm-usage']});
  async function capture(url, offline = false) {
    const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'});
    const errors = [], blocked = [], requests = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => requests.push(request.url()));
    if (offline) await page.route('**/*', route => {
      if (route.request().isNavigationRequest() && route.request().url() === url)
        return route.fulfill({contentType: 'text/html', body: fs.readFileSync(packed)});
      if (/^(blob|data):/.test(route.request().url())) return route.continue();
      blocked.push(route.request().url()); return route.abort();
    });
    try {
      await page.goto(url); await page.waitForFunction(() => typeof globalThis.run === 'function');
      const result = await page.evaluate(() => globalThis.run());
      assert.deepEqual(errors, []); assert.deepEqual(blocked, []);
      if (offline) assert.ok(requests.every(request => request === url || /^(blob|data):/.test(request)), requests.join('\n'));
      return result;
    } finally { await page.close(); }
  }
  const reference = await capture(base + '/source/index.html');
  fs.renameSync(source, path.join(root, 'source-unavailable'));
  relocated = path.join(root, 'relocated'); fs.renameSync(output, relocated);
  const built = await capture(base + '/built/index.html');
  assert.deepEqual(built, reference);
  fs.renameSync(relocated, path.join(root, 'build-unavailable'));
  const offline = await capture(base + '/standalone.html', true);
  assert.deepEqual(offline, reference);
  assert.deepEqual(offline.sequence, ['returned', 'loaded']);
  assert.deepEqual(offline.scene.positions, positions);
  assert.deepEqual(offline.scene.image, [1, 1]);
  assert.deepEqual(offline.scene.pixels, [255, 0, 0, 255]);
  assert.equal(offline.scene.x, 1); assert.equal(offline.scene.otherX, 0);
  assert.equal(offline.scene.independent, true); assert.equal(offline.nodeMaterial.sameNode, true);
  assert.deepEqual(offline.node, {uuid: 'saved-node', value: .375});
  console.log(JSON.stringify({ok: true, browser: browser.version(), loaders: 5,
    modes: ['source', 'relocated', 'offline'], imagePixels: offline.scene.pixels, artifacts: root}));
} finally {
  await browser?.close(); await new Promise(resolve => server.close(resolve));
}
