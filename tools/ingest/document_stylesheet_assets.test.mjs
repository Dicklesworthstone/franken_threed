import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {Worker} from 'node:worker_threads';
import {analyzeDocumentStylesheets, rewriteStylesheetSource} from './document_stylesheet_assets.mjs';
import {collectDocumentFetchAssets} from './document_fetch_assets.mjs';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

const data = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
const decode = url => Buffer.from(url.slice(url.indexOf(',') + 1), 'base64').toString();
function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-document-sheet-'));
  const source = path.join(root, 'source'), out = path.join(root, 'out');
  for (const [name, bytes] of Object.entries({'package.json': '{"type":"module"}', ...files})) {
    const filename = path.join(source, name);
    fs.mkdirSync(path.dirname(filename), {recursive: true});
    fs.writeFileSync(filename, bytes, {flag: 'wx'});
  }
  return {root, source, out, entry: path.join(source, 'index.html')};
}
function application(html, directory) {
  const imports = JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)?.[1] ?? '{}').imports;
  const base = /<base\b[^>]*href="([^"]*)"/i.exec(html)?.[1] ?? './';
  const entries = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
  const module = entries.find(([, attrs]) => /type="module"/.test(attrs));
  const url = /src="([^"]+)"/.exec(module[1])[1];
  const scripts = entries.filter(([, attrs]) => !/type="(?:module|importmap)"/.test(attrs)).map(([, attrs, body]) => {
    const src = /src="([^"]+)"/.exec(attrs)?.[1];
    return !src ? body : src.startsWith('data:') ? decode(src) : fs.readFileSync(path.resolve(directory, base, src), 'utf8');
  });
  return {imports, scripts, url: url.startsWith('data:') ? url : pathToFileURL(path.resolve(directory, base, url)).href};
}

// A recording CSSOM host checks the rewrite's method/argument order and return
// identity. Real native HTTP/data fetch verifies bytes independently of CSS
// parsing, rendering and browser adoption, covered by pack_html.browser.mjs.
const runner = new URL(data(`
  import vm from 'node:vm';
  import {registerHooks} from 'node:module';
  import {parentPort,workerData} from 'node:worker_threads';
  import {cssResources} from ${JSON.stringify(new URL('./css_resources.mjs', import.meta.url).href)};
  registerHooks({resolve(specifier,context,next){return next(workerData.imports?.[specifier]??specifier,context);}});
  const events=[],pending=[],promises=new WeakMap();let serial=0;
  globalThis.mark=value=>{events.push(value);return value;};
  globalThis.observe=()=>{};
  globalThis.promiseOf=sheet=>promises.get(sheet);
  globalThis.document={adoptedStyleSheets:[],makeRoot(){return {adoptedStyleSheets:[]};}};
  const install=(sheet,source)=>{
    events.push(['parse',sheet.id]);
    for(const {url} of cssResources(String(source),{ignoreImports:true})){
      if(!url||url.startsWith('#'))continue;
      pending.push((async()=>{
        const response=await fetch(url.startsWith('data:')?url:new URL(url,sheet.base));
        if(!response.ok)throw new Error('CSS HTTP '+response.status);
        return [sheet.id,Buffer.from(await response.arrayBuffer()).toString('base64')];
      })());
    }
  };
  globalThis.CSSStyleSheet=class {
    constructor(options={}){this.id=serial++;this.base=options?.baseURL==null?workerData.base:new URL(options.baseURL,workerData.base).href;
      events.push(['construct',this.id,options?.media??'',options?.disabled??false]);}
    get replace(){events.push(['get-replace',this.id]);return function(source){
      events.push(['replace',this.id]);const promise=Promise.resolve().then(()=>{install(this,source);return this;});
      promises.set(this,promise);return promise;};}
    get replaceSync(){events.push(['get-replaceSync',this.id]);return function(source){events.push(['replaceSync',this.id]);install(this,source);};}
  };
  for(const source of workerData.scripts)vm.runInThisContext(source);
  const app=await import(workerData.url),result=await app.run();
  parentPort.postMessage({events,result,resources:await Promise.all(pending)});
`));
async function execute(input) {
  const thread = new Worker(runner, {workerData: input});
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      let result, received = false;
      timer = setTimeout(() => reject(new Error('Stylesheet execution timed out')), 15000);
      thread.once('message', value => { result = value; received = true; });
      thread.once('error', reject);
      thread.once('exit', code => code === 0 && received ? resolve(result) : reject(new Error('Worker exit: ' + code)));
    });
  } finally { clearTimeout(timer); await thread.terminate(); }
}
async function host(directory) {
  const server = http.createServer((req, res) => {
    try { res.writeHead(200); res.end(fs.readFileSync(path.join(directory, decodeURIComponent(new URL(req.url, 'http://localhost').pathname)))); }
    catch { res.writeHead(404); res.end('missing'); }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return {origin: `http://127.0.0.1:${server.address().port}/`, close: () => new Promise(resolve => server.close(resolve))};
}

test('fresh native sheets admit initial sync/async replacements and const aliases before native adoption', () => {
  for (const sourceType of ['module', 'script']) for (const source of [
    `const sheet=new CSSStyleSheet();sheet.replaceSync('.a{background:url(a.png)}');document.adoptedStyleSheets=[sheet];`,
    `const Native=globalThis.CSSStyleSheet;const sheet=new Native({media:'screen',disabled:false,baseURL:null});const alias=sheet;alias.replace('.a{background:url(a.png)}');publish(sheet);`,
    `async function make(){const sheet=new window.CSSStyleSheet();const promise=sheet.replace('.a{background:url(a.png)}');return await promise;}`,
    `const sheet=new CSSStyleSheet(),promise=sheet.replace('.a{background:url(a.png)}');`,
    `new self.CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
  ]) {
    const [site] = analyzeDocumentStylesheets(source, {sourceType}).sites;
    assert.equal(site.admitted, true, source);assert.deepEqual(site.resources, ['a.png']);
  }
  assert.equal(analyzeDocumentStylesheets(`function app(CSSStyleSheet){new CSSStyleSheet().replaceSync(dynamic);}`).sites.length, 0);
});

test('CSSOM-ignored imports, including malformed import preludes, remain unchanged and do not become files', () => {
  const css = String.raw`@import/* comment */url(absent.css) supports(background:url(phantom.png));
    @\69mport url(other-missing.css); @import nonsense url(also-missing.css);
    @import broken { .ignored { background:url(block-phantom.png); content:"}"; } }
    .a{background:image-set("images/my\20 picture.png" 1x,url(other.png) 2x);filter:url(#local);content:"url(decoy.png)"}
    @import url(unclosed.css`;
  const [site] = analyzeDocumentStylesheets(`new CSSStyleSheet().replaceSync(${JSON.stringify(css)})`).sites;
  assert.deepEqual(site.resources, ['images/my picture.png', 'other.png']);
  const mapped = rewriteStylesheetSource(css, url => 'data:image/png;base64,' + Buffer.from(url).toString('base64'));
  assert.equal(mapped.slice(0, mapped.indexOf('.a')), css.slice(0, css.indexOf('.a')));
  assert.ok(mapped.endsWith('@import url(unclosed.css'));
  assert.match(mapped, /filter:url\(#local\)/);assert.match(mapped, /content:"url\(decoy.png\)"/);
  assert.match(mapped, /image-set\("data:image\/png;base64,[^"]+" 1x,url\("data:image\/png;base64,[^"]+"\) 2x\)/);
});

test('open, escaped, mutated and control-dependent initialization stays on the original host route', () => {
  for (const source of [
    `const sheet=new CSSStyleSheet();sheet.replaceSync(runtimeCSS);`,
    `let sheet=new CSSStyleSheet();sheet.replaceSync('.a{background:url(a.png)}');`,
    `export const sheet=new CSSStyleSheet();sheet.replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();expose(sheet);sheet.replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();if(mutate())sheet.replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();while(mutate())sheet.replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();const effect=mutate();sheet.replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();sheet.replaceSync=custom;sheet.replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();(sheet.replaceSync=custom,sheet).replaceSync('.a{background:url(a.png)}');`,
    `const sheet=new CSSStyleSheet();(change(sheet),sheet).replaceSync('.a{background:url(a.png)}');`,
    `CSSStyleSheet.prototype.replaceSync=custom;new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `const p=CSSStyleSheet.prototype;Reflect.defineProperty(p,'replace',{value:custom});new CSSStyleSheet().replace('.a{background:url(a.png)}');`,
    `const {prototype:p}=CSSStyleSheet;p.replaceSync=custom;new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `const {CSSStyleSheet:C}=globalThis;C.prototype.replaceSync=custom;new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `CSSStyleSheet['proto'+'type'].replaceSync=custom;new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `const base=document.querySelector('base');base.href='other/';new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `document.getElementsByTagName('base')[0].href='other/';new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `document.querySelector('head > base').href='other/';new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `document.head.insertAdjacentHTML('beforeend','<base href="other/">');new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `document.createElement('base');new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
    `document.head.innerHTML='<base href="other/">';new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,
  ]) assert.ok(analyzeDocumentStylesheets(source).sites.every(site => !site.admitted), source);
  const repeated = analyzeDocumentStylesheets(`const sheet=new CSSStyleSheet();sheet.replaceSync('');sheet.replaceSync('.a{background:url(a.png)}');`).sites;
  assert.deepEqual(repeated.map(site => site.admitted), [true, false]);
});

test('base options must preserve the known document base without guessing a containing module base', () => {
  const documentBaseUrl = 'file:///app/assets/';
  for (const options of ['', 'null', '{}', '{baseURL:null}', '{baseURL:"./"}', '{baseURL:""}'])
    assert.equal(analyzeDocumentStylesheets(`new CSSStyleSheet(${options}).replaceSync('.a{background:url(a.png)}');`,
      {documentBaseUrl}).sites[0].admitted, true, options);
  for (const options of ['{baseURL:"other/"}', '{baseURL:runtimeBase}', '{get baseURL(){return "./";}}',
    '{baseURL:{toString(){return "./";}}}', '{...options}', 'options'])
    assert.equal(analyzeDocumentStylesheets(`new CSSStyleSheet(${options}).replaceSync('.a{background:url(a.png)}');`,
      {documentBaseUrl}).sites[0].reason, 'stylesheet-base', options);
});

test('source, relocated build and direct/build-packed CSS keep bytes, selector effects and original sheet/promise returns', async () => {
  const left = '@import url(absent.css) supports(background:url(ignored.png));:host{background:image-set("left%20picture.png?v=1#pixel" 1x,url(right.png) 2x);filter:url(#local)}';
  const right = '@import nonsense url(malformed-missing.css);@font-face{font-family:Component;src:url(font.css)}:host{background:url(right.png)}';
  const f = fixture({
    'index.html': '<!doctype html><base href="./assets/"><script src="../classic.js"></script><script type="module" src="../app/main.mjs"></script>',
    'classic.js': `const classic=new CSSStyleSheet();classic.replaceSync('.classic{background:url(classic.png)}');globalThis.classicSheet=classic;`,
    'app/styles.mjs': `export const LEFT=${JSON.stringify(left)},RIGHT=${JSON.stringify(right)};`,
    'app/main.mjs': `import * as styles from './styles.mjs';observe(styles);
      export async function run(){
        const result=[];
        for(const flag of [true,false]){
          const sheet=new CSSStyleSheet({media:'screen',disabled:false,baseURL:null});
          const promise=sheet.replace((mark('argument'),flag?styles.LEFT:styles.RIGHT));
          mark('returned');const root=document.makeRoot();root.adoptedStyleSheets=[sheet,classicSheet];
          result.push(promise===promiseOf(sheet),promise.constructor===Promise,await promise===sheet,root.adoptedStyleSheets[0]===sheet);
        }
        const sync=new CSSStyleSheet({baseURL:'./'});
        const value=sync.replaceSync((mark('sync'),'.sync{background:url(classic.png)}'));
        document.adoptedStyleSheets=[sync];result.push(value===undefined,document.adoptedStyleSheets[0]===sync,styles.LEFT,styles.RIGHT);
        return result;
      }`,
    'assets/left picture.png': 'left-image-bytes', 'assets/right.png': 'right-image-bytes',
    'assets/classic.png': 'classic-image-bytes', 'assets/font.css': Buffer.from([0,1,0,0,0xff,0xfe,0x80]),
    'app/right.png': 'wrong-module-base',
  });
  const original = await host(f.source);
  let reference;
  try { reference = await execute({...application(fs.readFileSync(f.entry, 'utf8'), f.source),
    base: new URL('assets/', original.origin).href}); }
  finally { await original.close(); }
  assert.deepEqual(reference.result, [...Array(10).fill(true), left, right]);
  assert.deepEqual(reference.events.slice(5,10), [['get-replace',1],'argument',['replace',1],'returned',['parse',1]]);
  const direct = path.join(f.root, 'direct.html');packHtml(f.entry, direct);
  const build = await buildApplication(f.entry, f.out);
  for (const filename of ['assets/left picture.png','assets/right.png','assets/classic.png','assets/font.css'])
    assert.ok(build.emittedFiles.includes(filename), filename);
  assert.ok(!build.emittedFiles.includes('app/right.png'), 'CSS base belongs to the document');
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  const relocated = await host(f.out);
  try { assert.deepEqual(await execute({...application(fs.readFileSync(path.join(f.out,'index.html'), 'utf8'), f.out),
    base:new URL('assets/',relocated.origin).href}), reference); }
  finally { await relocated.close(); }
  const built = path.join(f.root, 'built.html');packHtml(path.join(f.out,'index.html'), built);
  fs.renameSync(f.out, path.join(f.root, 'build-unavailable'));
  for (const filename of [direct, built]) assert.deepEqual(await execute({
    ...application(fs.readFileSync(filename, 'utf8'), f.root), base:'https://offline.invalid/assets/',
  }), reference);
});

test('origin-root resources use the declared root and unclosed standalone exports publish nothing', async () => {
  const f = fixture({'index.html':'<script type="module" src="app.mjs"></script>',
    'app.mjs':`export async function run(){const sheet=new CSSStyleSheet();await sheet.replace('.a{background:url(/images/a.png)}');return true;}`,
    'images/a.png':'root-image'});
  const documentUrl = pathToFileURL(f.entry).href;
  const {sites} = analyzeDocumentStylesheets(`new CSSStyleSheet().replaceSync('.a{background:url(/images/a.png)}');`);
  assert.equal(collectDocumentFetchAssets(sites,{documentUrl}).size,0);
  assert.deepEqual([...collectDocumentFetchAssets(sites,{documentUrl,documentRoot:f.source}).keys()],['images/a.png']);
  const output = path.join(f.root,'rooted.html');packHtml(f.entry,output,{documentRoot:f.source});
  assert.equal((await execute(application(fs.readFileSync(output,'utf8'),f.root))).result,true);
  for (const [name, body, classic] of [
    ['open',`new CSSStyleSheet().replaceSync(dynamic);`,''],
    ['base',`new CSSStyleSheet({baseURL:'different/'}).replaceSync('.a{background:url(a.png)}');`,''],
    ['missing',`new CSSStyleSheet().replaceSync('.a{background:url(missing.png)}');`,''],
    ['remote',`new CSSStyleSheet().replaceSync('.a{background:url(https://example.invalid/a.png)}');`,''],
    ['escaping',`new CSSStyleSheet().replaceSync('.a{background:url(../outside.png)}');`,''],
    ['prototype',`new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,'CSSStyleSheet.prototype.replaceSync=custom;'],
    ['base-mutation',`new CSSStyleSheet().replaceSync('.a{background:url(a.png)}');`,`document.querySelector('base').href='different/';`],
  ]) {
    const rejected = fixture({'index.html':`<script>${classic}</script><script type="module" src="app.mjs"></script>`,
      'app.mjs':body,'a.png':'image'});
    const destination=path.join(rejected.root,name+'.html');
    assert.throws(()=>packHtml(rejected.entry,destination),/STYLESHEET_URL|ROOT_ESCAPE|ENOENT/,name);
    assert.equal(fs.existsSync(destination),false,'no partial standalone output');
    const normal=await buildApplication(rejected.entry,rejected.out);
    assert.ok(normal.emittedFiles.includes('index.html'),'ordinary host deployment stays available');
  }
});
