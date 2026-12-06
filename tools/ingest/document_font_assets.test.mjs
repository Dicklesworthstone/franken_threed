import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {Worker} from 'node:worker_threads';
import {analyzeDocumentFonts, fontSourceResources, rewriteFontSource} from './document_font_assets.mjs';
import {collectDocumentFetchAssets} from './document_fetch_assets.mjs';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

const data = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
const decode = url => Buffer.from(url.slice(url.indexOf(',') + 1), 'base64').toString();
function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-document-font-'));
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

// Record original constructor, descriptor, promise and FontFaceSet effects.
// Real bytes travel through native HTTP/data fetch. Browser font decoding and
// canvas use are checked separately by pack_html.browser.mjs.
const runner = new URL(data(`
  import vm from 'node:vm';
  import path from 'node:path';
  import {fileURLToPath} from 'node:url';
  import {registerHooks} from 'node:module';
  import {parentPort,workerData} from 'node:worker_threads';
  import {fontSourceResources} from ${JSON.stringify(new URL('./document_font_assets.mjs', import.meta.url).href)};
  registerHooks({resolve(specifier,context,next){return next(workerData.imports?.[specifier]??specifier,context);}});
  const events=[],resources=[],fonts=new Set(),pending=[];
  globalThis.mark=value=>{events.push(value);return value;};
  globalThis.observeConfig=()=>{};
  globalThis.document={fonts:{add(face){events.push(['add',face.family]);fonts.add(face);return this;},
    has(face){return fonts.has(face);},delete(face){return fonts.delete(face);}}};
  globalThis.FontFace=class {
    #source;#resolve;#reject;
    constructor(family,source,descriptors={}){
      this.family=String(family);this.#source=source;this.weight=String(descriptors.weight??'normal');
      this.status='unloaded';events.push(['FontFace',this.family,this.weight]);
      this.loaded=new Promise((resolve,reject)=>{this.#resolve=resolve;this.#reject=reject;});
    }
    load(){
      events.push(['load',this.family]);
      if(this.status!=='unloaded')return this.loaded;
      this.status='loading';
      pending.push((async()=>{
        if(typeof this.#source==='string'){
          for(const {url} of fontSourceResources(this.#source)){
            const resolved=url.startsWith('file:')?new URL(path.relative(workerData.directory,fileURLToPath(url)),workerData.origin):
              url.startsWith('data:')?url:new URL(url,workerData.base);
            const response=await fetch(resolved);
            if(!response.ok)throw new Error('Font HTTP '+response.status);
            resources.push([this.family,Buffer.from(await response.arrayBuffer()).toString('base64')]);
          }
        }else resources.push([this.family,Buffer.from(this.#source).toString('base64')]);
        this.status='loaded';events.push(['loaded',this.family]);this.#resolve(this);
      })().catch(error=>{this.status='error';this.#reject(error);}));
      return this.loaded;
    }
  };
  for(const source of workerData.scripts)vm.runInThisContext(source);
  const app=await import(workerData.url);
  const result=await app.run();await Promise.all(pending);
  parentPort.postMessage({events,result,resources});
`));
async function execute(input) {
  const thread = new Worker(runner, {workerData: input});
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      let result, received = false;
      timer = setTimeout(() => reject(new Error('Font execution timed out')), 15000);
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

test('font src lists retain fallback grammar and decode CSS URL escapes at exact token spans', () => {
  const source = String.raw`/* url(fake.woff) */ local('Not a real url(decoy.woff)'), URL("fonts/my\20 font.woff2?x=1#face") format("woff2") tech(color-COLRv1), url(fonts/fallback.ttf) format(truetype)`;
  const resources = fontSourceResources(source);
  assert.deepEqual(resources.map(resource => resource.url), ['fonts/my font.woff2?x=1#face', 'fonts/fallback.ttf']);
  assert.equal(source.slice(resources[0].start, resources[0].end), String.raw`URL("fonts/my\20 font.woff2?x=1#face")`);
  const rewritten = rewriteFontSource(source, value => 'data:font/woff2;base64,' + Buffer.from(value).toString('base64'));
  assert.match(rewritten, /^\/\* url\(fake.woff\) \*\/ local\('Not a real url\(decoy.woff\)'\), url\("data:font\/woff2;base64,/);
  assert.match(rewritten, /format\("woff2"\) tech\(color-COLRv1\)/);
  assert.match(rewritten, /format\(truetype\)$/);
  assert.equal(rewriteFontSource(source, value => value), source);
  assert.deepEqual(fontSourceResources(`local('A, B'), local(Other Font)`), []);
  assert.deepEqual(fontSourceResources(''), []);
  for (const invalid of [`url('x') trailing`, `image-set('x' 1x)`, String.raw`u\72l(x)`, `url('x') format(url('hidden'))`,
    `url('x'),`, `local('unclosed)`, `/* unclosed`, `url('x') tech(unclosed`])
    assert.equal(fontSourceResources(invalid), null, invalid);
});

test('native FontFace discovery keeps finite source selectors and object escapes source-owned', () => {
  const source = `const folder='fonts/';const left='url('+folder+'left.woff2) format("woff2")';
    const right='local(Absent), url('+folder+'right.ttf)';
    export const face=new FontFace(family(),(effect(),flag?left:right),descriptors());
    document.fonts.add(face);observe(face);const other=new globalThis['FontFace']('Other','url(other.ttf)');`;
  const sites = analyzeDocumentFonts(source).sites;
  assert.ok(sites.every(site => site.admitted));
  assert.deepEqual(sites.map(site => site.resources), [['fonts/left.woff2','fonts/right.ttf'],['other.ttf']]);
  assert.equal(source.slice(sites[0].argument.start,sites[0].argument.end), 'effect(),flag?left:right');
  for (const source of [
    `function f(FontFace){return new FontFace('F','url(missing.woff)')}`,
    `import {FontFace} from './custom.mjs';new FontFace('F','url(missing.woff)')`,
    `function f(window){return new window.FontFace('F','url(missing.woff)')}`,
    `FontFace('F','url(missing.woff)');new FontFace('missing source');`,
  ]) assert.deepEqual(analyzeDocumentFonts(source).sites, [], source);
  assert.equal(analyzeDocumentFonts(`function f(value=new FontFace('F','url(font.ttf)')){var FontFace;}`).sites[0].admitted,true);
  assert.equal(analyzeDocumentFonts(`const bytes=new Uint8Array([1,2]);new FontFace('F',bytes);`).sites[0].binary,true);
  assert.equal(analyzeDocumentFonts(`new FontFace('F',new SharedArrayBuffer(8))`).sites[0].admitted,false);
});

test('open sources, constructor mutation and aliased prototype changes retain an explicit host boundary', () => {
  for (const source of [
    `new FontFace('F',source)`, `new FontFace(...args,'url(font.ttf)')`,
    `FontFace=Custom;new FontFace('F','url(font.ttf)')`,
    `const host=globalThis;host.FontFace=Custom;new FontFace('F','url(font.ttf)')`,
    `Object.defineProperty(window,'FontFace',{value:Custom});new FontFace('F','url(font.ttf)')`,
    `const define=Object.defineProperty;define(globalThis,'FontFace',{value:Custom});new FontFace('F','url(font.ttf)')`,
    `const set=Reflect.set;set(window,'FontFace',Custom);new FontFace('F','url(font.ttf)')`,
    `globalThis.Object.defineProperty(window,'FontFace',{value:Custom});new FontFace('F','url(font.ttf)')`,
    `const prototype=FontFace.prototype;Object.defineProperty(prototype,'load',{value:custom});new FontFace('F','url(font.ttf)')`,
    `const define=Object.defineProperty,prototype=FontFace.prototype;define(prototype,'load',{value:custom});new FontFace('F','url(font.ttf)')`,
    `eval(code);new FontFace('F','url(font.ttf)')`,
    `Uint8Array=Custom;new FontFace('F',new Uint8Array())`,
  ]) assert.equal(analyzeDocumentFonts(source).sites.at(-1).admitted,false,source);
  assert.equal(analyzeDocumentFonts(`var FontFace=Custom;`,{sourceType:'script'}).hostMutated,true);
  assert.equal(analyzeDocumentFonts(`function f(FontFace){FontFace=custom;}new FontFace('F','url(font.ttf)')`).sites[0].admitted,true);
});

test('module-relative font source strings stay with the existing module-URL asset closure', () => {
  for (const source of [
    `new FontFace('F','url("'+new URL('./font.ttf',import.meta.url).href+'") format(truetype)')`,
    'const source=`url(${new URL("./font.ttf",import.meta.url)})`;new FontFace("F",source)',
    `const source='url('+new URL(flag?'./left.ttf':'./right.ttf',import.meta.url).toString()+')';new FontFace('F',source)`,
    `new FontFace('F',flag?'local(Installed)':'url('+new URL('./font.ttf',import.meta.url).href+')')`,
  ]) {
    const [site] = analyzeDocumentFonts(source).sites;
    assert.equal(site.admitted,true,source);assert.equal(site.moduleRelative,true,source);
    assert.deepEqual(site.resources,[],'generic module URLs already own these bytes');
  }
  for (const source of [
    `new FontFace('F','url('+new URL('./font.ttf',import.meta.url).href+'),url(other.ttf)')`,
    `new FontFace('F','url('+new URL('./font.ttf',import.meta.url).href+'),url(f3d-font-module:0)')`,
    `new FontFace('F','local('+new URL('./font.ttf',import.meta.url).href+')')`,
    `const url=new URL('./font.ttf',import.meta.url);url.href=dynamic;new FontFace('F','url('+url.href+')')`,
    `URL.prototype.toString=custom;new FontFace('F','url('+new URL('./font.ttf',import.meta.url)+')')`,
    `function make(URL){return new FontFace('F','url('+new URL('./font.ttf',import.meta.url).href+')')}`,
  ]) assert.equal(analyzeDocumentFonts(source).sites[0].admitted,false,source);
});

test('source, relocated build and direct/build-packed fonts preserve bytes, promises and descriptor effects', async () => {
  const f = fixture({
    'index.html': '<!doctype html><base href="./assets/"><script src="../classic.js"></script><script type="module" src="../app/main.mjs"></script>',
    'classic.js': `globalThis.classicFont=new FontFace('Classic','url(classic.woff) format("woff")');`,
    'app/fonts.mjs': `export const LEFT='local(NotInstalled), url("left%20face.woff2?variant=1#face") format("woff2")',RIGHT='url(right.ttf) format(truetype)';`,
    'app/main.mjs': `import * as sources from './fonts.mjs';observeConfig(sources);
      export async function run(){
        const values=[];for(const flag of [true,false]){
          const face=new FontFace((mark('family'),flag?'Left':'Right'),(mark('source'),flag?sources.LEFT:sources.RIGHT),
            (mark('descriptors'),{get weight(){mark('weight');return '500';}}));
          const loaded=face.loaded;mark('constructed');document.fonts.add(face);
          const promise=face.load();values.push(promise===loaded,await promise===face,document.fonts.has(face),face.status,face.weight);
        }
        const bytes=new Uint8Array([1,2,3]);const binary=new FontFace('Binary',bytes);await binary.load();
        const opaque=new FontFace('Opaque','url(opaque.css)');await opaque.load();
        const moduleFont=new FontFace('Module','url("'+new URL((mark('module-url'),'./own.ttf?version=1#face'),import.meta.url).href+'") format(truetype)');
        await moduleFont.load();
        await classicFont.load();return values;
      }`,
    'assets/left face.woff2': 'wOF2-left-face', 'assets/right.ttf': 'sfnt-right-face', 'assets/classic.woff': 'wOFF-classic-face',
    'assets/opaque.css': Buffer.from([0,1,0,0,0xff,0xfe,0x80]),
    'app/own.ttf': 'sfnt-module-face',
  });
  const original = await host(f.source);
  let reference;
  try { reference = await execute({...application(fs.readFileSync(f.entry,'utf8'),f.source),directory:f.source,
    origin:original.origin,base:new URL('assets/',original.origin).href}); }
  finally { await original.close(); }
  assert.deepEqual(reference.result,[true,true,true,'loaded','500',true,true,true,'loaded','500']);
  assert.deepEqual(reference.events.slice(1,8),['family','source','descriptors','weight',['FontFace','Left','500'],'constructed',['add','Left']]);
  const direct = path.join(f.root,'direct.html');packHtml(f.entry,direct);
  const build = await buildApplication(f.entry,f.out);
  for (const file of ['assets/left face.woff2','assets/right.ttf','assets/classic.woff','assets/opaque.css'])
    assert.ok(build.emittedFiles.includes(file),file);
  fs.renameSync(f.source,path.join(f.root,'source-unavailable'));
  const emittedHtml = fs.readFileSync(path.join(f.out,'index.html'),'utf8'), relocated = await host(f.out);
  try { assert.deepEqual(await execute({...application(emittedHtml,f.out),directory:f.out,
    origin:relocated.origin,base:new URL('assets/',relocated.origin).href}),reference); }
  finally { await relocated.close(); }
  const packedBuild = path.join(f.root,'built.html');packHtml(path.join(f.out,'index.html'),packedBuild);
  fs.renameSync(f.out,path.join(f.root,'build-unavailable'));
  for (const filename of [direct,packedBuild]) assert.deepEqual(await execute(application(fs.readFileSync(filename,'utf8'),f.root)),reference);
});

test('font resource discovery honors document roots and publication rejects unclosed or mutated source routes', async () => {
  const f = fixture({'index.html':'<script type="module" src="app.mjs"></script>',
    'app.mjs':`export async function run(){const face=new FontFace('Root','url(/fonts/root.woff2)');await face.load();return face.status;}`,
    'fonts/root.woff2':'wOF2-root'});
  const sites = analyzeDocumentFonts(`new FontFace('Root','url(/fonts/root.woff2)')`).sites;
  const documentUrl = pathToFileURL(f.entry).href;
  assert.equal(collectDocumentFetchAssets(sites,{documentUrl}).size,0);
  assert.deepEqual([...collectDocumentFetchAssets(sites,{documentUrl,documentRoot:f.source}).keys()],['fonts/root.woff2']);
  assert.throws(()=>packHtml(f.entry,path.join(f.root,'unmapped.html')),/FONT_URL/);
  const rooted = path.join(f.root,'rooted.html');packHtml(f.entry,rooted,{documentRoot:f.source});
  assert.equal((await execute(application(fs.readFileSync(rooted,'utf8'),f.root))).result,'loaded');
  for (const [name,script,classic] of [
    ['open',`new FontFace('F',runtimeSource)`,''],
    ['remote',`new FontFace('F','url(https://example.invalid/font.woff2)')`,''],
    ['missing',`new FontFace('F','url(missing.woff2)')`,''],
    ['escaping',`new FontFace('F','url(../outside.woff2)')`,''],
    ['replaced',`new FontFace('F','url(font.woff2)')`,'<script>globalThis.FontFace=custom;</script>'],
  ]) {
    const rejected = fixture({'index.html':`${classic}<script type="module" src="app.mjs"></script>`,
      'app.mjs':script,'font.woff2':'wOF2'});
    const output = path.join(rejected.root,name+'.html');
    assert.throws(()=>packHtml(rejected.entry,output),/FONT_URL|ROOT_ESCAPE|ENOENT/,name);
    assert.equal(fs.existsSync(output),false,'reject before output');
  }
});
