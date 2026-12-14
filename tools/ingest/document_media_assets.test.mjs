import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {Worker} from 'node:worker_threads';
import {analyzeDocumentMedia} from './document_media_assets.mjs';
import {collectDocumentFetchAssets} from './document_fetch_assets.mjs';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';
import {parseSrcsetCandidates, parseSrcsetUrls} from './html_parser.mjs';

const data = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64');
const decode = url => Buffer.from(url.slice(url.indexOf(',') + 1).split('#')[0], 'base64').toString();
function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-document-media-'));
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

// A recording DOM host checks that packaging calls the original constructors,
// setters, methods and callbacks. Actual resource bytes use native Node fetch
// over HTTP/data URLs; this fixture does not claim browser decoding coverage.
const runner = new URL(data(`
  import vm from 'node:vm';
  import {fileURLToPath} from 'node:url';
  import path from 'node:path';
  import {registerHooks} from 'node:module';
  import {parentPort,workerData} from 'node:worker_threads';
  const {parseSrcsetCandidates}=await import(workerData.srcsetParser);
  registerHooks({resolve(specifier,context,next){return next(workerData.imports?.[specifier]??specifier,context);}});
  const events=[], resources=[], pending=[];
  globalThis.mark=value=>events.push(value);
  globalThis.observeConfig=()=>{};
  function resource(element,field,value){
    const url=String(value);events.push(['set',element.tagName,field]);
    let resolved=url;
    if(url.startsWith('file:')) resolved=new URL(path.relative(workerData.directory,fileURLToPath(url)),workerData.origin).href;
    else if(!url.startsWith('data:')) resolved=new URL(url,workerData.base).href;
    const request=fetch(resolved).then(async response=>{
      if(!response.ok)throw new Error('Media HTTP '+response.status);
      const bytes=Buffer.from(await response.arrayBuffer()).toString('base64');
      resources.push([element.tagName,field,bytes]);
      if(field==='src'){element.complete=true;element.onload?.();}
    });
    pending.push(request);return request;
  }
  class Media {
    constructor(kind){this.tagName=kind;this.complete=false;this.width=0;this.height=0;}
    set src(value){this.source=String(value);this.loaded=resource(this,'src',value);}
    get src(){return this.source;}
    set poster(value){this.posterSource=String(value);resource(this,'poster',value);}
    get poster(){return this.posterSource;}
    set srcset(value){
      this.sourceSet=String(value);const candidates=parseSrcsetCandidates(this.sourceSet);
      let shape=this.sourceSet;
      for(const {start,end} of [...candidates].reverse())shape=shape.slice(0,start)+'<url>'+shape.slice(end);
      events.push(['srcset',this.tagName,shape]);
      this.loaded=Promise.all(candidates.map(({url})=>resource(this,'srcset',url))).then(()=>{this.complete=true;this.onload?.();});
    }
    get srcset(){return this.sourceSet;}
    decode(){events.push(['decode',this.tagName]);return this.loaded;}
    play(){events.push(['play',this.tagName]);return Promise.resolve();}
    pause(){events.push(['pause',this.tagName]);}
    load(){events.push(['load',this.tagName]);}
  }
  globalThis.Image=function(width,height){events.push(['Image',width??null,height??null]);
    const element=new Media('IMG');element.width=width??0;element.height=height??0;return element;};
  globalThis.Audio=function(src){events.push(['Audio',new.target?'new':'call',arguments.length]);
    const element=new Media('AUDIO');if(arguments.length)element.src=src;return element;};
  globalThis.document={createElement(kind){events.push(['createElement',kind]);return new Media(kind.toUpperCase());}};
  for(const source of workerData.scripts)vm.runInThisContext(source);
  const app=await import(workerData.url);
  const result=await app.run();await Promise.all(pending);
  parentPort.postMessage({events,result,resources:resources.sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)))});
`));
async function execute(input) {
  const thread = new Worker(runner, {workerData: {...input, srcsetParser: new URL('./html_parser.mjs', import.meta.url).href}});
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      let result, received = false;
      timer = setTimeout(() => reject(new Error('Media execution timed out')), 15000);
      thread.once('message', value => { result = value; received = true; });
      thread.once('error', reject);
      thread.once('exit', code => code === 0 && received ? resolve(result) : reject(new Error('Worker exit: ' + code)));
    });
  } finally { clearTimeout(timer); await thread.terminate(); }
}
async function host(directory) {
  const server = http.createServer((req, res) => {
    try { res.writeHead(200); res.end(fs.readFileSync(path.join(directory, new URL(req.url, 'http://localhost').pathname))); }
    catch { res.writeHead(404); res.end('missing'); }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}/`;
  return {origin, close: () => new Promise(resolve => server.close(resolve))};
}

test('native media discovery follows finite const aliases, lexical ownership and document constructors', () => {
  const inspect = source => analyzeDocumentMedia(source).sites;
  const source = `const image=new Image(12,24);const alias=image;const folder='images/';
    alias.onload=()=>{};alias.src=(effect(),folder+(choice?'left':'right')+'.png');
    const video=document.createElement('VIDEO');video.poster='poster.jpg';video.src='movie.webm';
    const source=document.createElement('source');source.src='sound.ogg';
    const audio=Audio('sound.wav');audio.play();new globalThis.Audio('other.wav');`;
  const sites = inspect(source);
  assert.deepEqual(sites.map(site => site.candidates), [
    ['images/left.png', 'images/right.png'], ['poster.jpg'], ['movie.webm'], ['sound.ogg'], ['sound.wav'], ['other.wav'],
  ]);
  assert.ok(sites.every(site => site.admitted));
  assert.equal(source.slice(sites[0].argument.start, sites[0].argument.end), "effect(),folder+(choice?'left':'right')+'.png'");
  for (const source of [
    `function local(Image){const image=new Image();image.src='missing.png'}`,
    `import {Image} from './shim.mjs';const image=new Image();image.src='missing.png'`,
    `function local(document){const image=document.createElement('img');image.src='missing.png'}`,
    `function local(globalThis){new globalThis.Audio('missing.wav')}`,
    `const image=document.createElement('img',{is:'custom-image'});image.src='missing.png'`,
  ]) assert.deepEqual(inspect(source), [], source);
  assert.equal(inspect(`function f(){const image=new Image();image.src='real.png';}
    function g(){const image=custom;image.src='missing.png';}`)[0].admitted, true);
  assert.equal(inspect(`function f(value=new Audio('default.wav').play()){var Audio;}`)[0].admitted, true);
});

test('mutable, escaped, redefined and open media remain outside native packaging ownership', () => {
  for (const source of [
    `let image=new Image();image.src='a.png'`,
    `export const image=new Image();image.src='a.png'`,
    `const image=new Image();send(image);image.src='a.png'`,
    `const image=new Image();const alias=image;Object.defineProperty(alias,'src',{set:custom});image.src='a.png'`,
    `const image=new Image();image.decode=custom;image.src='a.png'`,
    `const image=new Image();image.onload=custom;image.src='a.png'`,
    `const image=new Image();image.onload=function(){custom(this)};image.src='a.png'`,
    `const image=new Image();image.addEventListener('load',event=>custom(event.target));image.src='a.png'`,
    `const image=new Image();image.src='a.png';observe(image.src)`,
    `const image=new Image();image.src='a.png';observe(image.getAttribute('SRC'))`,
    `const image=new Image();image.src='a.png';observe(image.getAttribute(attribute))`,
    `const audio=new Audio('a.wav');observe(audio.currentSrc)`,
    `new Audio('a.wav').src`,
    `custom(new Audio('a.wav'))`,
    `Image=Custom;const image=new Image();image.src='a.png'`,
    `Object.defineProperty(globalThis,'Image',{value:Custom});const image=new Image();image.src='a.png'`,
    `HTMLImageElement.prototype.src=custom;const image=new Image();image.src='a.png'`,
    `Object.defineProperty(Image.prototype,'src',{set:custom});const image=new Image();image.src='a.png'`,
    `const host=globalThis;host.Image=Custom;new Image().src='a.png'`,
    `const prototype=HTMLImageElement.prototype;Object.defineProperty(prototype,'src',{set:custom});new Image().src='a.png'`,
    `const host=window;const factory=host.document;factory.createElement=custom;const image=document.createElement('img');image.src='a.png'`,
    `document.createElement=custom;const image=document.createElement('img');image.src='a.png'`,
    `const image=new Image();image.src=runtimeURL`,
    `const image=new Image();image.srcset=runtimeURL`,
    `const image=new Image();image.srcset='a.png 1x, b.png 2x';observe(image.srcset)`,
  ]) assert.equal(analyzeDocumentMedia(source).sites.at(-1).admitted, false, source);
  assert.equal(analyzeDocumentMedia(`const image=new Image();image.src='a.png'`, {sourceType: 'script'}).sites[0].admitted, false);
  assert.deepEqual(analyzeDocumentMedia(`const image=new Image();const url=new URL('./own.png',import.meta.url);
    image.src=url.href;`).sites, [], 'module-relative URL operands stay with the existing module asset pass');
  assert.deepEqual(analyzeDocumentMedia(`const image=new Image();image.src=new URL('./own.png',import.meta.url).toString();`).sites, [],
    'native URL.toString keeps the existing module asset pass');
});

test('source, relocated build, direct packed and build-packed media retain bytes, host calls and callback order', async () => {
  const svg = color => `<svg xmlns="http://www.w3.org/2000/svg"><rect width="2" height="2" fill="${color}"/></svg>`;
  const f = fixture({
    'index.html': '<!doctype html><base href="./media/"><script type="module" src="../app/main.mjs"></script>',
    'app/urls.mjs': `export const LEFT='images/left.svg',RIGHT='images/right.svg',SOUND='audio/sound.wav';`,
    'app/main.mjs': `import * as urls from './urls.mjs';globalThis.observeConfig(urls);
      export async function run(){
        mark('start');const image=new Image((mark('width'),7),(mark('height'),11));const alias=image;
        alias.crossOrigin='anonymous';alias.onload=()=>mark('loaded');
        await Promise.resolve();mark('after-await');
        const assigned=((mark('receiver'),alias).src=(mark('selector'),true?urls.LEFT:urls.RIGHT));mark(assigned);
        await alias.decode();mark('decoded');
        const video=document.createElement('video');video.preload='metadata';
        video.poster='images/poster.svg';video.src='video/movie.webm';video.load();
        const audio=new Audio((mark('audio-selector'),urls.SOUND));await audio.play();audio.pause();
        Audio('audio/sound.wav');const source=document.createElement('source');source.type='audio/ogg';source.src='audio/track.ogg';
        const moduleImage=new Image();moduleImage.src=new URL('./own.svg',import.meta.url).href;await moduleImage.decode();
        return [image.width,image.height,image.crossOrigin,image.complete,video.preload,source.type];
      }`,
    'app/own.svg': svg('orange'), 'media/images/left.svg': svg('red'), 'media/images/right.svg': svg('blue'),
    'media/images/poster.svg': svg('green'), 'media/video/movie.webm': Buffer.from([0x1a,0x45,0xdf,0xa3,1,2,3]),
    'media/audio/sound.wav': Buffer.from('RIFF\x10\0\0\0WAVEfmt native-audio'), 'media/audio/track.ogg': Buffer.from('OggS-native-source'),
  });
  const sourceHost = await host(f.source);
  let reference;
  try {
    reference = await execute({...application(fs.readFileSync(f.entry, 'utf8'), f.source), directory: f.source,
      origin: sourceHost.origin, base: new URL('media/', sourceHost.origin).href});
  } finally { await sourceHost.close(); }
  assert.deepEqual(reference.result, [7,11,'anonymous',true,'metadata','audio/ogg']);
  assert.equal(reference.resources.length, 7);
  assert.deepEqual(reference.events.slice(0, 12), ['start','width','height',['Image',7,11],'after-await','receiver','selector',
    ['set','IMG','src'],'images/left.svg',['decode','IMG'],'loaded','decoded']);
  const direct = path.join(f.root, 'direct.html');
  packHtml(f.entry, direct);
  const result = await buildApplication(f.entry, f.out);
  for (const resource of ['media/images/left.svg','media/images/right.svg','media/images/poster.svg',
    'media/video/movie.webm','media/audio/sound.wav','media/audio/track.ogg'])
    assert.ok(result.emittedFiles.includes(resource), `copied ${resource}`);
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  const emittedHtml = fs.readFileSync(path.join(f.out, 'index.html'), 'utf8');
  const builtHost = await host(f.out);
  try {
    const relocated = await execute({...application(emittedHtml, f.out), directory: f.out,
      origin: builtHost.origin, base: new URL('media/', builtHost.origin).href});
    assert.deepEqual(relocated, reference);
  } finally { await builtHost.close(); }
  const built = path.join(f.root, 'built.html');
  packHtml(path.join(f.out, 'index.html'), built);
  fs.renameSync(f.out, path.join(f.root, 'build-unavailable'));
  for (const packed of [direct, built]) {
    const actual = await execute(application(fs.readFileSync(packed, 'utf8'), f.root));
    assert.deepEqual(actual, reference, `offline execution of ${path.basename(packed)}`);
  }
});

test('a private image passed to a consumer keeps its literal file on relocation without admitting a rewrite', async () => {
  const script = `const sprite=document.createElement('img');
    sprite.onload=()=>paint(sprite); sprite.src='textures/ball.png?scheme=dark';`;
  const f = fixture({'index.html':'<script type="module" src="app.mjs"></script>', 'app.mjs':script,
    'textures/ball.png':'sprite'});
  const [site] = analyzeDocumentMedia(script).sites;
  assert.equal(site.admitted, false);
  assert.equal(site.reason, 'media-escape');
  await buildApplication(f.entry, f.out);
  assert.equal(await fs.promises.readFile(path.join(f.out, 'textures/ball.png'), 'utf8'), 'sprite');
  assert.throws(() => packHtml(f.entry, path.join(f.root,'packed.html')), /MEDIA_URL/);
  for (const code of [script.replace('const ', 'let '), 'export '+script, 'document.createElement=custom;'+script,
    script.replace("'textures/ball.png?scheme=dark'", 'dynamicURL')]) {
    const sites = analyzeDocumentMedia(code).sites;
    assert.equal(collectDocumentFetchAssets(sites, {documentUrl:pathToFileURL(f.entry).href}).size, 0, code);
  }
});

test('document-root media closes locally while remote, missing and mutated hosts keep explicit boundaries', async () => {
  const f = fixture({
    'index.html': '<script type="module" src="app.mjs"></script>',
    'app.mjs': `export function run(){new Audio('/assets/sound.wav');return 'rooted';}`,
    'assets/sound.wav': 'RIFF-rooted',
  });
  const documentUrl = pathToFileURL(f.entry).href;
  const sites = analyzeDocumentMedia(`new Audio('/assets/sound.wav');new Audio('https://example.invalid/live.wav');`).sites;
  assert.equal(collectDocumentFetchAssets(sites, {documentUrl}).size, 0);
  assert.deepEqual([...collectDocumentFetchAssets(sites, {documentUrl, documentRoot: f.source}).keys()], ['assets/sound.wav']);
  assert.equal(collectDocumentFetchAssets(analyzeDocumentMedia(`new Audio('track.wav')`).sites,
    {documentUrl, documentBaseUrl: 'https://example.invalid/media/'}).size, 0);
  assert.throws(() => packHtml(f.entry, path.join(f.root, 'unmapped.html')), /MEDIA_URL/);
  const rooted = path.join(f.root, 'rooted.html');
  packHtml(f.entry, rooted, {documentRoot: f.source});
  const output = await execute(application(fs.readFileSync(rooted, 'utf8'), f.root));
  assert.equal(output.resources[0][2], Buffer.from('RIFF-rooted').toString('base64'));
  for (const [name, script, classic] of [
    ['remote', `new Audio('https://example.invalid/live.wav')`, ''],
    ['open', `const image=new Image();image.src=runtimeURL`, ''],
    ['escaped', `const image=new Image();custom(image);image.src='asset.png'`, ''],
    ['srcset', `const image=new Image();image.srcset=runtimeURL`, ''],
    ['replaced', `new Audio('sound.wav')`, '<script>globalThis.Audio=custom;</script>'],
  ]) {
    const rejected = fixture({'index.html': `${classic}<script type="module" src="app.mjs"></script>`,
      'app.mjs': script, 'sound.wav': 'sound', 'asset.png': 'image'});
    const destination = path.join(rejected.root, `${name}.html`);
    assert.throws(() => packHtml(rejected.entry, destination), /MEDIA_URL/, name);
    assert.equal(fs.existsSync(destination), false, 'reject before writing output');
  }
});

test('finite responsive media discovers only valid browser candidates and retains URL spans', () => {
  const value = '\n small.png\t1x , large.png 2x, missing.png 0w, also-missing.png 1x 2x, ' +
    'data:image/png;base64,YWJj 3x, a,b.png 4x, width.png 800w 600h, trailing.png,, ';
  const expected = ['small.png', 'large.png', 'data:image/png;base64,YWJj', 'a,b.png', 'width.png', 'trailing.png'];
  assert.deepEqual(parseSrcsetUrls(value), expected);
  assert.deepEqual(parseSrcsetCandidates(value).map(({start, end}) => value.slice(start, end)), expected);
  const source = `const narrow=${JSON.stringify(value)};const wide='other.png 1x, large.png 2x';
    const image=new Image();const alias=image;alias.sizes='(max-width: 600px) 100vw, 600px';
    alias.srcset=(effect(),choice?narrow:wide);const source=document.createElement('source');source.srcset=wide;`;
  const [image, element] = analyzeDocumentMedia(source).sites;
  assert.ok(image.admitted && element.admitted);
  assert.deepEqual(image.candidates, [value, 'other.png 1x, large.png 2x']);
  assert.deepEqual(image.resources, [...expected, 'other.png']);
  assert.deepEqual(element.resources, ['other.png', 'large.png']);
  for (const input of ['', ', ,', 'missing.png 0w, bad.png 1x 2x']) {
    const [site] = analyzeDocumentMedia(`new Image().srcset=${JSON.stringify(input)}`).sites;
    assert.ok(site.admitted);
    assert.deepEqual(site.resources, []);
  }
  for (const source of [
    `const image=new Image();image.srcset='small.png 1x';observe(image.currentSrc)`,
    `const image=new Image();image.srcset='small.png 1x';observe(image.getAttribute('srcset'))`,
    `const image=new Image();external(image);image.srcset='small.png 1x'`,
    `HTMLImageElement.prototype.srcset=custom;new Image().srcset='small.png 1x'`,
    `Object.defineProperty(HTMLSourceElement.prototype,'srcset',{set:custom});document.createElement('source').srcset='small.png 1x'`,
    `const define=Object.defineProperty;define(globalThis,'Image',{value:Custom});new Image().srcset='small.png 1x'`,
    `const set=Reflect.set;set(globalThis,'Image',Custom);new Image().srcset='small.png 1x'`,
    `const define=globalThis.Object.defineProperty;define(HTMLImageElement.prototype,'srcset',{set:custom});new Image().srcset='small.png 1x'`,
  ]) assert.equal(analyzeDocumentMedia(source).sites[0].admitted, false, source);
});

test('responsive images survive relocation and both packing paths with source selectors and descriptors intact', async () => {
  const narrow = 'images/small.svg?size=small 1x, images/large.svg?size=large#view 2x, absent.png 0w';
  const wide = 'images/same.svg 1x, images/large.svg?size=large#view 2x';
  const inline = 'data:image/svg+xml;base64,' + Buffer.from('<svg xmlns="http://www.w3.org/2000/svg"/>').toString('base64');
  const f = fixture({
    'index.html': '<!doctype html><base href="./media/"><script type="module" src="../app/main.mjs"></script>',
    'app/choices.mjs': `export const NARROW=${JSON.stringify(narrow)}, WIDE=${JSON.stringify(wide)};`,
    'app/main.mjs': `import * as choices from './choices.mjs';observeConfig(choices);
      export async function run(){
        const image=new Image();image.onload=()=>mark('loaded');image.sizes='100vw';
        const assigned=[];
        for(const mode of [true,false]){
          assigned.push(((mark('receiver'),image).srcset=(mark('selector'),mode?choices.NARROW:choices.WIDE)));
          await image.decode();
        }
        const source=document.createElement('source');source.type='image/svg+xml';source.media='(min-width: 600px)';
        source.srcset='images/small.svg 400w, images/large.svg 800w';
        const mixed=new Image();mixed.srcset=${JSON.stringify(inline + ' 1x, images/small.svg 2x')};await mixed.decode();
        new Image().srcset='never.png 0w, invalid.png 1x 2x';
        return [assigned,image.complete,image.sizes,source.type,source.media];
      }`,
    'media/images/small.svg': '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
    'media/images/same.svg': '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
    'media/images/large.svg': '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"/>',
  });
  const sourceHost = await host(f.source);
  let reference;
  try {
    reference = await execute({...application(fs.readFileSync(f.entry, 'utf8'), f.source), directory: f.source,
      origin: sourceHost.origin, base: new URL('media/', sourceHost.origin).href});
  } finally { await sourceHost.close(); }
  assert.deepEqual(reference.result, [[narrow, wide], true, '100vw', 'image/svg+xml', '(min-width: 600px)']);
  assert.equal(reference.resources.length, 8, 'every reachable responsive candidate is retained');
  const direct = path.join(f.root, 'direct.html');
  packHtml(f.entry, direct);
  const result = await buildApplication(f.entry, f.out);
  for (const resource of ['small.svg', 'same.svg', 'large.svg'])
    assert.ok(result.emittedFiles.includes(`media/images/${resource}`));
  assert.ok(!result.emittedFiles.some(name => /absent|never|invalid/.test(name)));
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  const html = fs.readFileSync(path.join(f.out, 'index.html'), 'utf8');
  const builtHost = await host(f.out);
  try {
    assert.deepEqual(await execute({...application(html, f.out), directory: f.out,
      origin: builtHost.origin, base: new URL('media/', builtHost.origin).href}), reference);
  } finally { await builtHost.close(); }
  const built = path.join(f.root, 'built.html');
  packHtml(path.join(f.out, 'index.html'), built);
  fs.renameSync(f.out, path.join(f.root, 'build-unavailable'));
  for (const packed of [direct, built])
    assert.deepEqual(await execute(application(fs.readFileSync(packed, 'utf8'), f.root)), reference);
});

test('responsive root URLs, empty sets and missing resources preserve closure boundaries', async () => {
  const f = fixture({
    'index.html': '<script type="module" src="main.mjs"></script>',
    'main.mjs': `export async function run(){const image=new Image();image.srcset='/images/hero.svg 1x';await image.decode();
      image.srcset='';image.srcset='missing.png 0w';return 'rooted';}`,
    'images/hero.svg': '<svg xmlns="http://www.w3.org/2000/svg"/>',
  });
  assert.throws(() => packHtml(f.entry, path.join(f.root, 'unmapped.html')), /MEDIA_URL/);
  const packed = path.join(f.root, 'rooted.html');
  packHtml(f.entry, packed, {documentRoot: f.source});
  const actual = await execute(application(fs.readFileSync(packed, 'utf8'), f.root));
  assert.equal(actual.resources.length, 1);
  assert.equal(actual.result, 'rooted');
  for (const [name, source, pattern] of [
    ['remote', `new Image().srcset='https://example.invalid/a.svg 1x'`, /MEDIA_URL/],
    ['missing', `new Image().srcset='missing.svg 1x'`, /ENOENT/],
    ['opaque', `new Image().srcset=runtimeURLs`, /MEDIA_URL/],
    ['observed', `const image=new Image();image.srcset='a.svg 1x';observe(image.srcset)`, /MEDIA_URL/],
  ]) {
    const rejected = fixture({'index.html': '<script type="module" src="main.mjs"></script>', 'main.mjs': source});
    const output = path.join(rejected.root, `${name}.html`);
    assert.throws(() => packHtml(rejected.entry, output), pattern);
    assert.equal(fs.existsSync(output), false);
  }
});

test('constructor this-field img.src emits copyOnly without standalone admission and rejects mutated or reassigned fields', () => {
  const {sites} = analyzeDocumentMedia(`function Helper() {
    this._bg = document.createElement('img');
    this._bg.src = 'textures/uv_grid.jpg';
  }`);
  assert.equal(sites.length, 1);
  assert.equal(sites[0].admitted, false);
  assert.equal(sites[0].copyOnly, true);
  assert.deepEqual(sites[0].resources, ['textures/uv_grid.jpg']);

  for (const unsafe of [
    `function H() { this._bg = document.createElement('img'); this._bg = other; this._bg.src = 'a.jpg'; }`,
    `function H() { this._bg = document.createElement('img'); delete this._bg; this._bg.src = 'a.jpg'; }`,
    `function H() { this._bg.src = 'a.jpg'; this._bg = document.createElement('img'); }`,
    `function H() { this._bg = document.createElement('img'); this._bg.src = dyn; }`,
    `document.createElement = fake; function H() { this._bg = document.createElement('img'); this._bg.src = 'a.jpg'; }`,
    `function H() { this._bg = document.createElement('img'); this._bg.src = 'a.jpg'; }`,
  ]) {
    const res = analyzeDocumentMedia(unsafe, {sourceType: unsafe.includes('createElement =') || unsafe.includes('other') || unsafe.includes('delete') || unsafe.includes('dyn') || unsafe.startsWith(`function H() { this._bg.src`) ? 'module' : 'script'});
    assert.ok(res.sites.every(s => !s.admitted && !s.copyOnly), unsafe);
  }
});
