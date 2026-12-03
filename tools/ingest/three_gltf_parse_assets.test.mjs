import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {parse} from 'acorn';
import {collectThreeLoaderAssets, createThreeLoaderDiscovery, findThreeLoaderRequests} from './three_loader_assets.mjs';
import {gltfAssetUris} from './pack_gltf.mjs';

const upstream = new URL('../../upstream/three.js/', import.meta.url).href;
const model = uris => JSON.stringify({asset:{version:'2.0'}, buffers:uris.map(uri => ({uri}))});
const raw = model(['triangle.bin']);
const declaration = "import {GLTFLoader} from 'loader'; const raw=" + JSON.stringify(raw) + ';';
const options = source => ({
  resolveModule: specifier => specifier === 'three' ? upstream + 'build/three.core.js' :
    specifier === 'loader' ? upstream + 'examples/jsm/loaders/GLTFLoader.js' :
    specifier === 'draco' ? upstream + 'examples/jsm/loaders/DRACOLoader.js' : specifier,
  packageRootUrl: upstream, moduleUrl: new URL('./parse-fixture.mjs', import.meta.url).href, source,
});
const ast = source => parse(source, {ecmaVersion:'latest', sourceType:'module'});
const discover = source => findThreeLoaderRequests(ast(source), options(source));
const fail = (code, message) => { throw Object.assign(new Error(message), {code}); };

test('inline glTF parsing closes only finite text and its captured source path', () => {
  const cases = [
    ['explicit overrides resourcePath; setPath is ignored',
      "new GLTFLoader().setPath('ignored/').setResourcePath('resource/').parseAsync(raw,'assets/');", ['assets/']],
    ['later setters do not change a pending parse',
      "const loader=new GLTFLoader().setResourcePath('old/');loader.parseAsync(raw,'');loader.setResourcePath('later/');loader.parse(raw,undefined,receive);", ['old/','later/']],
    ['omitted, null, undefined and empty paths use resourcePath',
      "const loader=new GLTFLoader().setResourcePath('fallback/');loader.parseAsync(raw);loader.parse(raw,null,receive);loader.parseAsync(raw,undefined);loader.parseAsync(raw,'');", Array(4).fill('fallback/')],
    ['prefix without separator', "new GLTFLoader().parseAsync(raw,'assets');", ['assets']],
    ['finite private choices', "const paths={a:'first/',b:''};new GLTFLoader().setResourcePath('fallback/').parseAsync(raw,paths[which?'a':'b']);", ['first/','fallback/']],
    ['dynamic text', "new GLTFLoader().parseAsync(runtimeText,'assets/');", []],
    ['dynamic path', "new GLTFLoader().parseAsync(raw,runtimePath);", []],
    ['shadowed undefined', "function run(undefined){new GLTFLoader().setResourcePath('fallback/').parseAsync(raw,undefined);}", []],
    ['escaped loader', "const loader=new GLTFLoader();expose(loader);loader.parseAsync(raw,'assets/');", []],
    ['registered plugin', "new GLTFLoader().register(plugin).parseAsync(raw,'assets/');", []],
    ['unknown manager', "new GLTFLoader(manager).parseAsync(raw,'assets/');", []],
    ['exposed default manager', "import {DefaultLoadingManager} from 'three';DefaultLoadingManager.setURLModifier(remap);new GLTFLoader().parseAsync(raw,'assets/');", []],
    ['JSON.stringify is not evaluated', "new GLTFLoader().parseAsync(JSON.stringify(runtimeModel),'assets/');", []],
    ['objects are not evaluated', "new GLTFLoader().parseAsync({asset:{version:'2.0'}},'assets/');", []],
    ['mutable text binding', "let selected=raw;selected=runtimeText;new GLTFLoader().parseAsync(selected,'assets/');", []],
  ];
  for (const [name, code, expected] of cases) {
    const requests = discover(declaration + code).filter(request => request.parseText !== undefined);
    assert.deepEqual(requests.map(request => request.parsePath), expected, name);
    assert.ok(requests.every(request => request.parseText === raw), name);
  }
  assert.deepEqual(discover("import {GLTFLoader} from 'file:///application/custom.mjs';new GLTFLoader().parseAsync(" +
    JSON.stringify(raw) + ",'assets/');"), []);
});

test('dynamic parsing retains codec discovery and document-wide manager guards', () => {
  const requests = discover(declaration + "import {DRACOLoader} from 'draco';new GLTFLoader().setDRACOLoader(" +
    "new DRACOLoader().setDecoderPath('draco/')).parseAsync(runtimeData,runtimePath);");
  assert.deepEqual(requests.map(request => request.url),
    ['draco/draco_wasm_wrapper.js','draco/draco_decoder.wasm','draco/draco_decoder.js']);
  assert.ok(requests.every(request => request.loader === 'DRACOLoader'));
  const discovery = createThreeLoaderDiscovery();
  const source = declaration + "new GLTFLoader().parseAsync(raw,'assets/');";
  discovery.add(ast(source), options(source));
  assert.equal(discovery.entries().length, 1);
  const exposed = "import {DefaultLoadingManager} from 'three';DefaultLoadingManager.setURLModifier(remap);";
  discovery.add(ast(exposed), {...options(exposed), moduleUrl:new URL('./manager-fixture.mjs', import.meta.url).href});
  assert.deepEqual(discovery.entries(), []);
});

function fixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-gltf-parse-'));
  for (const [name, bytes] of Object.entries({
    'assets/triangle.bin':[0,1,2], 'assets/root.bin':[3,4,5], 'assets/paint #.png':[6,7,8],
    'plaintriangle.bin':[9], 'pages/assets/triangle.bin':[10], 'outside.bin':[11],
  })) {
    const file = path.join(root, name);
    fs.mkdirSync(path.dirname(file), {recursive:true}); fs.writeFileSync(file, new Uint8Array(bytes));
  }
  const collect = (parseText, parsePath, extra = {}) => {
    const urls = [];
    const assets = collectThreeLoaderAssets([{loader:'GLTFLoader',parseText,parsePath}], {
      documentUrl:pathToFileURL(path.join(root,'index.html')).href, fail,
      onResource:(_name,url)=>urls.push(url), ...extra,
    });
    return {assets, urls, keys:[...assets.keys()]};
  };
  return {root, collect};
}

test('inline parse sidecars retain raw bytes, URI suffixes and literal prefix semantics', () => {
  const {root, collect} = fixture();
  const text = JSON.stringify({asset:{version:'2.0'}, buffers:[
    {uri:'triangle.bin'}, {uri:'/root.bin'}, {uri:'data:application/octet-stream;base64,AA=='},
    {uri:'https://example.invalid/file.bin'}, {uri:'//cdn.invalid/file.bin'}, {uri:'blob:opaque'},
  ], images:[{uri:'paint%20%23.png?v=2#albedo'},{bufferView:0}]});
  const result = collect(text, 'assets/');
  assert.deepEqual(result.keys, ['assets/triangle.bin','assets/root.bin','assets/paint #.png']);
  const base = pathToFileURL(root + path.sep).href;
  assert.deepEqual(result.urls, [base+'assets/triangle.bin',base+'assets//root.bin',base+'assets/paint%20%23.png?v=2#albedo']);
  assert.deepEqual([...result.assets.get('assets/triangle.bin').source], [0,1,2]);
  assert.deepEqual(collect(raw, 'plain').keys, ['plaintriangle.bin']);
  assert.deepEqual(collect(raw, 'assets/', {documentBaseUrl:base+'pages/'}).keys, ['pages/assets/triangle.bin']);
  assert.deepEqual(collect(raw, '/assets/', {documentUrl:base+'pages/index.html',documentRoot:root}).keys, ['assets/triangle.bin']);
});

test('missing, remote and escaping sidecars keep their original host route', () => {
  const {root, collect} = fixture();
  assert.deepEqual(collect(raw, '/assets/').keys, []);
  assert.deepEqual(collect(model(['missing.bin']), 'assets/').keys, []);
  assert.deepEqual(collect(model(['../outside.bin']), '', {
    documentUrl:pathToFileURL(path.join(root,'pages/index.html')).href,
  }).keys, []);
  assert.deepEqual(collect(raw, 'https://example.invalid/assets/').keys, []);
});

test('malformed inline JSON preserves runtime failures and exact JavaScript string semantics', () => {
  const {collect} = fixture();
  for (const text of [
    '{', '\ufeff' + raw, '{}',
    '{"asset":{"version":"1.0"},"buffers":[{"uri":"triangle.bin"}]}',
    '{"asset":{"version":"2.0"},"buffers":{}}',
    '{"asset":{"version":"2.0"},"buffers":[null]}',
    '{"asset":{"version":"2.0"},"buffers":[{"uri":1}]}',
    '{"asset":{"version":"2.0"},"buffers":[{"uri":""}]}',
  ]) assert.deepEqual(collect(text, 'assets/', {fail(){assert.fail('Inline parse error became a build error');}}).keys, []);
  const loneSurrogate = 'image\uD800.png';
  const text = JSON.stringify({asset:{version:'2.0'}, images:[{uri:loneSurrogate}], extras:{uri:'ignored.bin'}});
  assert.deepEqual(gltfAssetUris(text, false, fail), [loneSurrogate]);
  assert.throws(() => gltfAssetUris('\ufeff'+raw, false, fail), {code:'GLTF_JSON'});
});
