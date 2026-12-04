import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {spawn, spawnSync} from 'node:child_process';
import {once} from 'node:events';
import test from 'node:test';
import {pathToFileURL} from 'node:url';
import {buildApplication} from './build_application.mjs';
import {buildWorkerGraph, findWorkerSites} from './module_workers.mjs';
import {packHtml} from './pack_html.mjs';

function fixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-audio-worklet-'));
  const source = path.join(root, 'source'), built = path.join(root, 'built'), packed = path.join(root, 'app.html');
  fs.mkdirSync(path.join(source, 'dsp'), {recursive:true});
  fs.writeFileSync(path.join(source, 'index.html'), '<script type="module" src="./app.mjs"></script>');
  fs.writeFileSync(path.join(source, 'app.mjs'), `
    const context = new OfflineAudioContext(1, 256, 48000);
    document.addEventListener('start-audio', async () => { try {
      let calls = 0;
      await context.audioWorklet.addModule(new URL('./dsp/first.js', import.meta.url), {credentials:(calls++, 'same-origin')});
      await context.audioWorklet.addModule('./dsp/second.js');
      const source = new AudioWorkletNode(context, 'first');
      const effect = new AudioWorkletNode(context, 'second');
      source.connect(effect).connect(context.destination);
      const audio = (await context.startRendering()).getChannelData(0);
      globalThis.workletResult = {calls, samples:audio.length, correct:audio.every(v => v === .375)};
    } catch (error) {globalThis.workletResult = {error:String(error.stack || error)};} });
    document.dispatchEvent(new Event('start-audio'));
  `);
  fs.writeFileSync(path.join(source, 'dsp/shared.js'), `
    globalThis.libraryLoads = (globalThis.libraryLoads ?? 0) + 1;
    export const gain = .75;
  `);
  fs.writeFileSync(path.join(source, 'dsp/reexport.js'), "export {gain} from './shared.js'");
  fs.writeFileSync(path.join(source, 'dsp/first.js'), `
    import './shared.js';
    registerProcessor('first', class extends AudioWorkletProcessor {
      process(inputs, outputs) { outputs[0][0].fill(.5); return true; }
    });
  `);
  fs.writeFileSync(path.join(source, 'dsp/second.js'), `
    import {gain} from './reexport.js';
    registerProcessor('second', class extends AudioWorkletProcessor {
      process(inputs, outputs) {
        for (let i=0; i<outputs[0][0].length; i++) outputs[0][0][i] = inputs[0][0][i] * gain * globalThis.libraryLoads;
        return true;
      }
    });
  `);
  return {root, source, built, packed};
}

test('only native contexts and original worklet methods receive processor closures', () => {
  const sites = code => findWorkerSites(code, {relative:true}).filter(site => site.kind === 'AudioWorklet');
  assert.equal(sites("const c=new AudioContext(); c.audioWorklet.addModule('p.js')").length, 1);
  for (const code of [
    "function f(AudioContext){const c=new AudioContext(); c.audioWorklet.addModule('p.js')}",
    "const c=new AudioContext(); function f(c){c.audioWorklet.addModule('p.js')}",
    "const c={audioWorklet:loader}; c.audioWorklet.addModule('p.js')",
    "const c=new AudioContext(); c.audioWorklet.addModule=observe; c.audioWorklet.addModule('p.js')",
    "const c=new AudioContext(); const w=c.audioWorklet; Object.defineProperty(w,'addModule',options); c.audioWorklet.addModule('p.js')",
    "let c=new OfflineAudioContext(); c.audioWorklet.addModule('p.js')",
  ]) assert.equal(sites(code).length, 0, code);
});

test('module callbacks retain their lexical AudioContext across setup and interaction scopes', () => {
  const sites = code => findWorkerSites(code, {relative:true}).filter(site => site.kind === 'AudioWorklet');
  const call = "context.audioWorklet.addModule('./processor.js')";
  for (const callback of [
    `button.addEventListener('click', async () => { await ${call}; });`,
    `export async function start() { await ${call}; }`,
    `const callbacks = { async start() { await ${call}; } };`,
    `class Controls { async start() { { await ${call}; } } }`,
    `function start(done = ${call}) { var context; }`,
    `{ if (ready) { ${call}; } }`,
  ]) assert.equal(sites(`const context = new AudioContext(); ${callback}`).length, 1, callback);
  // A nearer known context is selected independently of the outer binding.
  assert.equal(sites(`const context = other; function setup() {
    const context = new OfflineAudioContext(); return async () => ${call};
  }`).length, 1);
  for (const callback of [
    `function start(context) { ${call}; }`,
    `function start({context}) { ${call}; }`,
    `function start(...context) { ${call}; }`,
    `function start() { ${call}; if (ready) { var context; } }`,
    `{ let context = other; () => ${call}; }`,
    `try { act(); } catch (context) { () => ${call}; }`,
    `for (let context of contexts) { () => ${call}; }`,
    `for (const context = other; ready;) { () => ${call}; }`,
    `switch (mode) { case 1: let context; case 2: () => ${call}; }`,
    `const start = function context() { ${call}; };`,
    `const Controls = class context { start() { ${call}; } };`,
    `async function start() { context.audioWorklet.addModule = observe; await ${call}; }`,
  ]) assert.equal(sites(`const context = new AudioContext(); ${callback}`).length, 0, callback);
  assert.equal(sites(`let context = new AudioContext(); async function start() { await ${call}; }`).length, 0);
  assert.equal(findWorkerSites(`const context = new AudioContext(); function start() {
    eval('var context = other'); ${call};
  }`, {relative:true, sourceType:'script'}).length, 0);
});

// Native ESM linking/evaluation executes the original processor modules. This
// recording boundary verifies closure and call behavior, not browser audio I/O.
const callbackRunner = `
  import {registerHooks} from 'node:module';
  const {entry, imports, base} = JSON.parse(process.argv[1]);
  if (imports) registerHooks({resolve(specifier, context, next) {
    return next(imports[specifier] ?? specifier, context);
  }});
  const calls = [], processors = new Map(), contexts = [];
  globalThis.AudioWorkletProcessor = class {};
  globalThis.registerProcessor = (name, processor) => processors.set(name, processor);
  globalThis.OfflineAudioContext = class {
    constructor() {
      contexts.push(this);
      this.audioWorklet = {addModule: async (value, options) => {
        calls.push({urlObject:value instanceof URL, credentials:options?.credentials ?? null});
        await import(new URL(value, base).href);
      }};
    }
  };
  await import(entry);
  const before = {calls:calls.length, processors:processors.size, libraryLoads:globalThis.libraryLoads ?? 0};
  const pending = globalThis.startAudio();
  const context = await pending;
  const signal = new Float32Array(256), output = new Float32Array(256);
  new (processors.get('first'))().process([], [[signal]]);
  new (processors.get('second'))().process([[signal]], [[output]]);
  console.log(JSON.stringify({before, events:globalThis.audioEvents, calls, promise:pending instanceof Promise,
    identity:context===contexts[0], contexts:contexts.length, libraryLoads:globalThis.libraryLoads,
    processorNames:[...processors.keys()], samples:output.length, correct:output.every(v=>v===.375)}));
`;
function runCallback(entry, base, imports) {
  const result = spawnSync(process.execPath, ['--max-old-space-size=192', '--input-type=module', '--eval',
    callbackRunner, JSON.stringify({entry, base, imports})], {encoding:'utf8', timeout:30000});
  assert.equal(result.error, undefined, result.error?.message);
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout);
}

test('deferred setup closes worklet processors in relocated and standalone applications', async () => {
  const {root, source, built, packed} = fixture();
  fs.writeFileSync(path.join(root, 'package.json'), '{"type":"module"}');
  fs.writeFileSync(path.join(source, 'dsp/failure.js'), "throw new TypeError('processor failed');");
  fs.writeFileSync(path.join(source, 'app.mjs'), `
    const context = new OfflineAudioContext(1, 256, 48000);
    globalThis.audioEvents = ['ready'];
    globalThis.startAudio = async function startAudio() {
      audioEvents.push('start');
      await context.audioWorklet.addModule(new URL('./dsp/first.js', import.meta.url),
        {credentials:(audioEvents.push('options'), 'same-origin')});
      audioEvents.push('first');
      { await context.audioWorklet.addModule('./dsp/second.js'); }
      try { await context.audioWorklet.addModule('./dsp/failure.js'); }
      catch (error) { audioEvents.push(error.name + ': ' + error.message); }
      audioEvents.push('complete');
      return context;
    };
  `);
  const base = directory => pathToFileURL(path.join(directory, 'index.html')).href;
  const reference = runCallback(pathToFileURL(path.join(source, 'app.mjs')).href, base(source));
  assert.deepEqual(reference, {before:{calls:0,processors:0,libraryLoads:0},
    events:['ready','start','options','first','TypeError: processor failed','complete'],
    calls:[{urlObject:true,credentials:'same-origin'},{urlObject:false,credentials:null},{urlObject:false,credentials:null}],
    promise:true, identity:true, contexts:1, libraryLoads:1, processorNames:['first','second'], samples:256, correct:true});
  const result = await buildApplication(path.join(source, 'index.html'), built);
  assert.equal(fs.readdirSync(path.join(built, 'f3d-audio-worklets')).length, 5);
  packHtml(path.join(built, 'index.html'), packed);
  const direct = path.join(root, 'direct.html');
  packHtml(path.join(source, 'index.html'), direct);
  fs.renameSync(source, path.join(root, 'source-unavailable'));
  const relocated = path.join(root, 'relocated'); fs.renameSync(built, relocated);
  assert.deepEqual(runCallback(pathToFileURL(path.join(relocated, result.entryFiles[0])).href, base(relocated)), reference);
  fs.renameSync(relocated, path.join(root, 'output-unavailable'));
  for (const file of [packed, direct]) {
    const html = fs.readFileSync(file, 'utf8');
    const imports = JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)[1]).imports;
    const entry = /<script type="module" src="([^"]+)"/.exec(html)[1];
    assert.deepEqual(runCallback(entry, pathToFileURL(file).href, imports), reference);
  }
});

test('networked worklets share native modules across roots and support cycles', async () => {
  const {source, built, packed} = fixture();
  fs.appendFileSync(path.join(source, 'dsp/shared.js'), "\nimport './reexport.js';");
  await buildApplication(path.join(source, 'index.html'), built);
  assert.equal(fs.readdirSync(path.join(built,'f3d-audio-worklets')).length, 4);
  assert.throws(() => packHtml(path.join(built,'index.html'),packed), {code:'WORKER_MODULE_CYCLE'});
  assert.equal(fs.existsSync(packed), false);
  fs.writeFileSync(path.join(source, 'dsp/shared.js'), 'console.log(import.meta.url)');
  const entry = pathToFileURL(path.join(source,'dsp/shared.js')).href;
  assert.throws(() => buildWorkerGraph(entry,{workerType:'audio-worklet'}),{code:'F3D_WORKER_WORKLET_URL'});
});

test('standalone entries share one embedded DSP module, and customized receivers fail before publication', async () => {
  const {source, built, packed} = fixture();
  await buildApplication(path.join(source, 'index.html'), built);
  packHtml(path.join(built, 'index.html'), packed);
  const html = fs.readFileSync(packed, 'utf8');
  const urls = Object.values(JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)[1]).imports);
  const decode = url => Buffer.from(url.split(',')[1].split('#')[0], 'base64').toString();
  const page = urls.map(decode).find(source => source.includes('new OfflineAudioContext'));
  const dependencies = source => [...source.matchAll(/data:text\/javascript;base64,[A-Za-z0-9+/=]+#[a-f0-9]+/g)].map(m => m[0]);
  const [first, second] = dependencies(page).map(decode);
  assert.equal(dependencies(first)[0], dependencies(decode(dependencies(second)[0]))[0]);
  assert.match(decode(dependencies(first)[0]), /libraryLoads/);
  fs.writeFileSync(path.join(source, 'app.mjs'), "const c=new AudioContext(); c.audioWorklet.addModule=observe; c.audioWorklet.addModule('./dsp/first.js')");
  assert.throws(() => packHtml(path.join(source,'index.html'),packed+'.other'),{code:'WORKLET_BINDING'});
  assert.equal(fs.existsSync(packed+'.other'),false);
});

test('Chromium renders all 256 expected PCM samples from each deployment', {
  skip: !process.env.F3D_CHROMIUM, timeout: 90000,
}, async () => {
  const {root, source, built, packed} = fixture();
  await buildApplication(path.join(source, 'index.html'), built);
  packHtml(path.join(built, 'index.html'), packed);
  for (const single of [false, true]) {
    const requests = [];
    let publish;
    const done = new Promise(resolve => {publish = resolve;});
    const server = http.createServer((req, res) => {
      if (req.url === '/result' && req.method === 'POST') {
        let body = '';
        req.on('data', bytes => {body += bytes;});
        req.on('end', () => {res.end(); publish(JSON.parse(body));}); return;
      }
      requests.push(req.url);
      if (req.url === '/') {
        const html = fs.readFileSync(single ? packed : path.join(built,'index.html'),'utf8');
        res.setHeader('Content-Type','text/html');
        res.end(html + `<script>const resultTimer=setInterval(()=>{if(globalThis.workletResult){clearInterval(resultTimer);
          fetch('/result',{method:'POST',body:JSON.stringify(workletResult)});}},20);</script>`);
      } else {
        const file = path.join(built,new URL(req.url,'http://localhost').pathname);
        if (single || !fs.existsSync(file)) {res.writeHead(404).end(); return;}
        res.setHeader('Content-Type','text/javascript'); res.end(fs.readFileSync(file));
      }
    });
    server.listen(0, '127.0.0.1'); await once(server,'listening');
    const browser = spawn(process.env.F3D_CHROMIUM, ['--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage',
      '--disable-background-networking','--no-first-run','--user-data-dir='+path.join(root,'profile-'+single),
      'http://127.0.0.1:'+server.address().port],{stdio:'ignore'});
    let timer;
    try {
      const actual = await Promise.race([done,new Promise((_,reject) => {
        timer = setTimeout(() => reject(new Error('Audio page timed out: '+JSON.stringify(requests))),30000);
      }),once(browser,'exit').then(([code]) => {throw new Error('Chromium exited: '+code);})]);
      assert.deepEqual(actual,{calls:1,samples:256,correct:true});
      if (single) assert.deepEqual(requests.filter(url => url !== '/favicon.ico'),['/']);
    } finally {
      clearTimeout(timer); browser.kill(); server.closeAllConnections(); server.close();
    }
  }
});
