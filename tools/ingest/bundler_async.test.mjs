import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

// Native Node ESM owns evaluation, live bindings and TLA. The hook supplies only
// the standalone document's emitted import map, as in pack_module_graph tests.
const runner = `import {registerHooks} from 'node:module';
  const {url,imports}=JSON.parse(process.argv[1]);
  if(imports) registerHooks({resolve(specifier,context,next){
    return next(imports[specifier] ?? specifier,context);
  }});
  try { const m=await import(url); console.log(JSON.stringify({ok:true,value:await m.run()})); }
  catch(error) { console.log(JSON.stringify({ok:false,name:error.name,message:error.message,
    events:globalThis.__asyncEvents})); }`;
function execute(entry) {
  const result = spawnSync(process.execPath, ['--input-type=module', '--eval', runner,
    JSON.stringify(entry)], {encoding: 'utf8', timeout: 30000});
  assert.equal(result.error, undefined, result.error?.message);
  return result;
}
function successful(entry) {
  const result = execute(entry);
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout);
}
function fixture(extra = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-async-bundle-'));
  const source = path.join(root, 'source'), out = path.join(root, 'out');
  fs.mkdirSync(source);
  fs.writeFileSync(path.join(root, 'package.json'), '{"type":"module"}');
  const files = {
    'index.html': '<script type="module" src="./main.mjs"></script>',
    'shared.mjs': `export const log=globalThis.__asyncEvents=['shared'];
      export const singleton={}; export let value=1; export function bump(){value++;}`,
    'library.mjs': `import {log} from './shared.mjs';
      export {log,value,singleton} from './shared.mjs';
      export async function load(){log.push('load');return import('./lazy.mjs');}`,
    'lazy.mjs': `import {log,bump} from './shared.mjs'; log.push('lazy'); bump();
      export {singleton,bump} from './shared.mjs';`,
    ...extra,
  };
  for (const [name, code] of Object.entries(files)) fs.writeFileSync(path.join(source, name), code);
  return {root, source, out, entry: path.join(source, 'index.html'),
    original: {url: pathToFileURL(path.join(source, 'main.mjs')).href}};
}
async function outputs(f) {
  const built = await buildApplication(f.entry, f.out);
  const packed = path.join(f.root, 'packed.html');
  packHtml(path.join(f.out, 'index.html'), packed);
  const html = fs.readFileSync(packed, 'utf8');
  const imports = JSON.parse(/<script type="importmap">(.*?)<\/script>/s.exec(html)[1]).imports;
  const url = /<script type="module" src="([^"]+)"/.exec(html)[1];
  fs.renameSync(f.source, path.join(f.root, 'source-unavailable'));
  const relocated = path.join(f.root, 'relocated');
  fs.renameSync(f.out, relocated);
  return {relocated, built: {url: pathToFileURL(path.join(relocated, built.entryFiles[0])).href},
    packed: {url, imports}};
}

const imports = `import {load,log,value,singleton} from './library.mjs';`;
const result = `export async function run(){const second=await load();first.bump();
  return {initial,events:log,stable:first===second,singleton:first.singleton===singleton,value};}`;
for (const [name, main, extra] of [
  ['entry await', `${imports} const first=await load();const initial=log.slice();${result}`, {}],
  ['dependency await', `${imports} import {first,initial} from './prepare.mjs';${result}`,
    {'prepare.mjs': `import {load,log} from './library.mjs';
      export const first=await load();export const initial=log.slice();`}],
  ['top-level for-await', `${imports} let first;
    for await (const item of [load()]) first=item;const initial=log.slice();${result}`, {}],
]) test(`${name}: async library startup completes after relocation and standalone packing`, async () => {
  const f = fixture({'main.mjs': main, ...extra});
  const reference = successful(f.original);
  assert.deepEqual(reference, {ok: true, value: {initial: ['shared', 'load', 'lazy'],
    events: ['shared', 'load', 'lazy', 'load'], stable: true, singleton: true, value: 3}});
  const emitted = await outputs(f);
  assert.deepEqual(successful(emitted.built), reference);
  fs.renameSync(emitted.relocated, path.join(f.root, 'output-unavailable'));
  assert.deepEqual(successful(emitted.packed), reference);
});

test('async startup retains lazy initialization rejection and source effects', async () => {
  const f = fixture({
    'main.mjs': `${imports} await load();export function run(){return 'unreachable';}`,
    'lazy.mjs': `import {log} from './shared.mjs';log.push('lazy-failure');throw new TypeError('plugin failed');`,
  });
  const reference = successful(f.original);
  assert.deepEqual(reference, {ok: false, name: 'TypeError', message: 'plugin failed',
    events: ['shared', 'load', 'lazy-failure']});
  const emitted = await outputs(f);
  assert.deepEqual(successful(emitted.built), reference);
  fs.renameSync(emitted.relocated, path.join(f.root, 'output-unavailable'));
  assert.deepEqual(successful(emitted.packed), reference);
});

for (const [name, wait, resume] of [
  ['microtask', 'Promise.resolve()', ''],
  ['sibling resolution', 'new Promise(resolve=>globalThis.__resumeStartup=resolve)', 'globalThis.__resumeStartup();'],
]) test(`synchronous siblings run during ${name} suspension`, async () => {
  const f = fixture({
    'main.mjs': `import './prepare.mjs';import './sibling.mjs';import {log} from './shared.mjs';
      log.push('main');export function run(){return log;}`,
    'prepare.mjs': `import {log} from './shared.mjs';log.push('prepare:start');
      await ${wait};log.push('prepare:end');`,
    'sibling.mjs': `import {log} from './shared.mjs';log.push('sibling');${resume}`,
  });
  const reference = successful(f.original);
  assert.deepEqual(reference, {ok: true,
    value: ['shared', 'prepare:start', 'sibling', 'prepare:end', 'main']});
  const emitted = await outputs(f);
  assert.deepEqual(successful(emitted.built), reference);
  fs.renameSync(emitted.relocated, path.join(f.root, 'output-unavailable'));
  assert.deepEqual(successful(emitted.packed), reference);
});

test('genuine source dynamic evaluation cycles remain unsettled', async () => {
  const f = fixture({
    'main.mjs': `${imports} await load();export const ready=true;export function run(){return ready;}`,
    'lazy.mjs': `import {ready} from './main.mjs';export {ready};`,
  });
  const reference = execute(f.original);
  assert.equal(reference.status, 13);
  assert.match(reference.stderr, /unsettled top-level await/);
  const emitted = await outputs(f);
  for (const entry of [emitted.built, emitted.packed]) {
    const actual = execute(entry);
    assert.equal(actual.status, reference.status);
    assert.equal(actual.stdout, reference.stdout);
    assert.match(actual.stderr, /unsettled top-level await/);
  }
});
