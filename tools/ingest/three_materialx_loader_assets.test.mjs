import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {parse} from 'acorn';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';
import {materialxAssetUris} from './pack_materialx.mjs';
import {collectThreeLoaderAssets, findThreeLoaderRequests} from './three_loader_assets.mjs';

const upstream = new URL('../../upstream/three.js/', import.meta.url).href;
const loader = upstream + 'examples/jsm/loaders/MaterialXLoader.js';
const discover = source => findThreeLoaderRequests(parse(source, {ecmaVersion: 'latest', sourceType: 'module'}),
  {resolveModule: specifier => specifier === 'three/webgpu' ? upstream + 'build/three.webgpu.js' : specifier});
const declaration = `import {MaterialXLoader} from ${JSON.stringify(loader)};`;
function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-materialx-assets-'));
  for (const [name, bytes] of Object.entries(files)) {
    const file = path.join(root, name); fs.mkdirSync(path.dirname(file), {recursive: true}); fs.writeFileSync(file, bytes);
  }
  return root;
}

test('MaterialX imports and aliases discover documents and live async loader paths', () => {
  const requests = discover(`${declaration}
    const Source=MaterialXLoader, loader=new Source().setPath('models/');
    loader.loadAsync('nested/first.mtlx');loader.setPath('later/');loader.setResourcePath('ignored/');
    loader.load('second.mtlx',onLoad);loader.setPath('');
    loader.parse(runtimeText);loader.parseBuffer(runtimeBytes);
    new MaterialXLoader().loadAsync('root.mtlx');`);
  assert.deepEqual(requests.map(({url, texturePaths}) => [url, texturePaths]), [
    ['models/nested/first.mtlx', ['models/', 'later/', 'nested/']],
    ['later/second.mtlx', ['models/', 'later/', '']],
    ['root.mtlx', ['']],
  ]);
});

test('MaterialX inline parse options preserve both loadAsync signatures and load path overrides', () => {
  const requests = discover(`${declaration}
    const a = 'textures/', b = 'alternate/';
    new MaterialXLoader().loadAsync('first.mtlx', {path: choose ? a : b, uvSpace:'top-left'});
    new MaterialXLoader().loadAsync('second.mtlx', event=>observe(event), {path:'second/', materialName:'surface'});
    new MaterialXLoader().setPath('models/').load('third.mtlx', receive, undefined, rejected, {path:'third/'});
    new MaterialXLoader().setPath('models/').loadAsync('fourth.mtlx', null, {path:'', throwOnErrors:false});`);
  assert.deepEqual(requests.map(({url, texturePaths}) => [url, texturePaths]), [
    ['first.mtlx', ['textures/', 'alternate/']], ['second.mtlx', ['second/']],
    ['models/third.mtlx', ['third/']], ['models/fourth.mtlx', ['models/']],
  ]);
});

test('MaterialX unknown options and pending paths keep sidecars on their original host route', () => {
  const requests = discover(`${declaration}
    new MaterialXLoader().loadAsync('mutable.mtlx', options);
    new MaterialXLoader().loadAsync('spread.mtlx', {...options});
    new MaterialXLoader().loadAsync('getter.mtlx', {get path(){return 'images/'}});
    new MaterialXLoader().loadAsync('validation.mtlx', {interfaceValidator:validate});
    const late=new MaterialXLoader();late.load('pending.mtlx',receive);late.setPath(runtimePath);
    const escaped=new MaterialXLoader();mutate(escaped);escaped.loadAsync('escaped.mtlx');
    new MaterialXLoader(manager).loadAsync('managed.mtlx');
    function local(MaterialXLoader){new MaterialXLoader().loadAsync('shadowed.mtlx')}`);
  assert.deepEqual(requests.map(({url, texturePaths}) => [url, texturePaths]),
    ['mutable.mtlx','spread.mtlx','getter.mtlx','validation.mtlx','pending.mtlx'].map(url => [url,null]));
});

test('MaterialX mutable named progress functions cannot masquerade as fixed callback options', () => {
  const requests = discover(`${declaration}
    function progress(){} progress={path:'images/'};
    new MaterialXLoader().loadAsync('models/progress.mtlx',progress);
    new MaterialXLoader().loadAsync('models/overridden.mtlx',progress,{path:'ignored/'});`);
  assert.deepEqual(requests.map(({url,texturePaths})=>[url,texturePaths]),
    [['models/progress.mtlx',null],['models/overridden.mtlx',null]]);
});

test('MaterialX consumed loader returns keep pending paths unknown while unused returns stay admitted', () => {
  const requests = discover(`${declaration}
    new MaterialXLoader().load('models/chained.mtlx',receive).setPath('images/');
    const loader=new MaterialXLoader();const returned=loader.load('models/aliased.mtlx',receive);returned.setPath('images/');
    const disposed=new MaterialXLoader();disposed.load('models/disposed.mtlx',receive);
    const reused=disposed.dispose();reused.setPath('images/');
    const escaped=new MaterialXLoader();escaped.load('models/escaped.mtlx',receive);customize(escaped.dispose());
    const ordinary=new MaterialXLoader();ordinary.load('models/ordinary.mtlx',receive);ordinary.dispose();
    const asynchronous=new MaterialXLoader();const promise=asynchronous.loadAsync('models/async.mtlx');observe(promise);`);
  assert.deepEqual(requests.map(({url,texturePaths})=>[url,texturePaths]), [
    ['models/chained.mtlx',null],['models/aliased.mtlx',null],['models/disposed.mtlx',null],
    ['models/escaped.mtlx',null],['models/ordinary.mtlx',['models/']],['models/async.mtlx',['models/']],
  ]);
});

test('MaterialX XML preserves nearest prefixes, empty overrides, entities and literal URL characters', () => {
  const text = `<?xml version="1.0"?><materialx fileprefix="root/">
    <!-- <input name="file" value="comment.png"/> -->
    <nodegraph fileprefix="nested/">
      <image><input name="file" type="filename" value="paint%20%23.png?x=1&amp;y=2#color"/></image>
      <image fileprefix=""><input name="file" value="./reset.png"/></image>
      <input name="file" fileprefix="local/" value="caf&#233;.png"/>
      <input name="file" value="one&#x9;two.png"/>
      <input name="file" value="line\r\nbreak.png"/>
      <input name="unrelated" type="filename" value="unused.png"/>
      <![CDATA[<input name="file" value="cdata.png"/>]]>
    </nodegraph><image><input name="file" value="parent.png"/></image>
    <input name="file" value="parent.png"/>
  </materialx>`;
  const bytes = Buffer.from(text), before = Buffer.from(bytes);
  assert.deepEqual(materialxAssetUris(bytes), ['nested/paint%20%23.png?x=1&y=2#color', './reset.png',
    'local/café.png', 'nested/one\ttwo.png', 'nested/line break.png', 'root/parent.png']);
  assert.deepEqual(bytes, before);
  const real = fs.readFileSync(new URL('examples/materialx/standard_surface_image_transform.mtlx', upstream));
  assert.deepEqual(materialxAssetUris(real), ['resources/Images/grid.png']);
});

test('MaterialX discovery bounds XML work and preserves malformed runtime inputs', () => {
  assert.throws(() => materialxAssetUris(Buffer.from('<materialx><input></materialx>')), {code:'MATERIALX_XML'});
  assert.throws(() => materialxAssetUris(Buffer.from('<materialx><input name="file" value="a&unknown;.png"/></materialx>')), {code:'MATERIALX_XML'});
  assert.throws(() => materialxAssetUris(Buffer.from('<!DOCTYPE materialx [<!ENTITY image "paint.png">]><materialx/>')),
    {code:'MATERIALX_XML_UNSUPPORTED'});
  assert.throws(() => materialxAssetUris(Buffer.from('<a>'.repeat(129) + '</a>'.repeat(129))), {code:'MATERIALX_BUDGET'});
  const root = fixture({'index.html':'', 'malformed.mtlx':'<materialx><input></materialx>'});
  const assets = collectThreeLoaderAssets(discover(`${declaration}new MaterialXLoader().loadAsync('malformed.mtlx');`),
    {documentUrl:pathToFileURL(path.join(root,'index.html')).href});
  assert.equal(assets.get('malformed.mtlx').source.toString(), '<materialx><input></materialx>');
});

test('retained MaterialX compilation requests the discovered nearest-prefix ImageBitmap URL', async () => {
  const {MaterialXLoader} = await import(loader);
  // The browser owns XML and image decoding. Supply their narrow host
  // interfaces while executing the original MaterialX parser/compiler.
  const element = (nodeName, attrs = {}, children = []) => ({nodeName, children,
    getAttribute:name=>Object.hasOwn(attrs,name)?attrs[name]:null});
  const input = (name, type, attrs) => element('input', {name,type,...attrs});
  const rootNode = element('materialx', {version:'1.39',fileprefix:'root/'}, [
    element('surfacematerial', {name:'paint',type:'material'}, [input('surfaceshader','surfaceshader',{nodename:'shader'})]),
    element('standard_surface', {name:'shader',type:'surfaceshader'}, [input('base_color','color3',{nodegraph:'images',output:'out'})]),
    element('nodegraph', {name:'images',fileprefix:'nested/'}, [
      element('image', {name:'image',type:'color3'}, [input('file','filename',{value:'paint%20%23.png?revision=2#color'}),
        input('default','color3',{value:'1.0,0.0,0.0'})]),
      element('output', {name:'out',type:'color3',nodename:'image'}),
    ]),
  ]);
  const text = '<materialx fileprefix="root/"><nodegraph fileprefix="nested/"><image><input name="file" type="filename" value="paint%20%23.png?revision=2#color"/></image></nodegraph></materialx>';
  const saved = new Map(['DOMParser','fetch','createImageBitmap'].map(key=>[key,Object.getOwnPropertyDescriptor(globalThis,key)]));
  const requests=[];
  globalThis.DOMParser=class {parseFromString(_text,type){assert.equal(type,'application/xml');return {documentElement:rootNode};}};
  globalThis.fetch=async(url)=>{requests.push(url);return new Response(new Uint8Array([1,2,3]));};
  globalThis.createImageBitmap=async()=>({width:1,height:1});
  try {
    const native = new MaterialXLoader().setPath('materials/').parse(text);
    assert.equal(native.materials.paint.isMeshPhysicalNodeMaterial,true);
    assert.deepEqual(native.errors,[]);
    assert.deepEqual(requests,materialxAssetUris(Buffer.from(text)).map(uri=>'materials/'+uri));
    await new Promise(resolve=>setImmediate(resolve));
    const textures=[];native.materials.paint.colorNode.traverse(node=>{if(node.isTextureNode)textures.push(node.value)});
    assert.equal(textures.length,1);assert.deepEqual(textures[0].image,{width:1,height:1});
  }finally{for(const [key,descriptor]of saved){if(descriptor)Object.defineProperty(globalThis,key,descriptor);else delete globalThis[key];}}
});

test('MaterialX collection copies encoded image paths with the source concatenation rule', () => {
  const xml = `<materialx fileprefix="images/"><image><input name="file" value="paint%20%23.png?revision=2#color"/></image>
    <image fileprefix=""><input name="file" value="/absolute.png"/></image></materialx>`;
  const root = fixture({'index.html':'', 'models/mat.mtlx':xml, 'live/images/paint #.png':'image-bytes',
    'live/absolute.png':'prefixed-bytes'});
  const requests = discover(`${declaration}new MaterialXLoader().setPath('models/').loadAsync('mat.mtlx',{path:'live/'});`);
  const aliases = [], assets = collectThreeLoaderAssets(requests, {documentUrl:pathToFileURL(path.join(root,'index.html')).href,
    onResource:(name,url)=>aliases.push([name,url])});
  assert.deepEqual([...assets.keys()], ['models/mat.mtlx','live/images/paint #.png','live/absolute.png']);
  assert.ok(aliases.some(([name,url])=>name==='live/images/paint #.png'&&url.endsWith('/live/images/paint%20%23.png?revision=2#color')));
});

test('MaterialX application builds and packs original documents and their images', async () => {
  const xml = fs.readFileSync(new URL('examples/materialx/standard_surface_image_transform.mtlx', upstream));
  const image = fs.readFileSync(new URL('examples/materialx/resources/Images/grid.png', upstream));
  const root = fixture({'index.html':'<script type="module" src="app.mjs"></script>',
    'app.mjs':`${declaration}globalThis.result=new MaterialXLoader().loadAsync('materials/surface.mtlx');`,
    'materials/surface.mtlx':xml, 'materials/resources/Images/grid.png':image});
  const output = path.join(root, 'build'), packed = path.join(root, 'portable.html');
  await buildApplication(path.join(root, 'index.html'), output, {prepareStandaloneLoaders:true});
  assert.deepEqual(fs.readFileSync(path.join(output,'materials/surface.mtlx')), xml);
  assert.deepEqual(fs.readFileSync(path.join(output,'materials/resources/Images/grid.png')), image);
  packHtml(path.join(output,'index.html'), packed);
  assert.ok(fs.statSync(packed).size > image.length);
});
