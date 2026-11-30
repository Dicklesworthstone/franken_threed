import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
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
    try {
      const context = new OfflineAudioContext(1, 256, 48000);
      let calls = 0;
      await context.audioWorklet.addModule(new URL('./dsp/first.js', import.meta.url), {credentials:(calls++, 'same-origin')});
      await context.audioWorklet.addModule('./dsp/second.js');
      const source = new AudioWorkletNode(context, 'first');
      const effect = new AudioWorkletNode(context, 'second');
      source.connect(effect).connect(context.destination);
      const audio = (await context.startRendering()).getChannelData(0);
      globalThis.workletResult = {calls, samples:audio.length, correct:audio.every(v => v === .375)};
    } catch (error) {globalThis.workletResult = {error:String(error.stack || error)};}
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
