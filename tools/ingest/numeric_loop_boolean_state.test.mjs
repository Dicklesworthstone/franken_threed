/** Boolean flags and Number reductions share the existing atomic loop boundary. */
import assert from 'node:assert/strict';
import {test} from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {compileNumericCandidate} from './numeric_candidate.mjs';
import {buildApplication} from './build_application.mjs';
import {createNumericLoopDispatch, dispatchNumericStateLoop, numericLoopDispatchDiagnostics} from './numeric_dispatch.mjs';

const runtimeModule = new URL('./numeric_dispatch.mjs', import.meta.url).href;
let nonce = 0;
const load = source => import('data:text/javascript;base64,' + Buffer.from(source + `\n// Boolean state ${nonce++}`).toString('base64'));
const compile = (source, options = {}) => specializeNumericModule(source, {loopIslands:true, runtimeModule, ...options});
const regions = result => result.report.loopIslands.candidates.filter(item => item.route === 'guarded-loop-wasm');
function observe(t) {
  const Native = WebAssembly.Instance, counts = {calls:0};
  t.after(() => { WebAssembly.Instance = Native; });
  WebAssembly.Instance = function (...args) {
    const instance = Reflect.construct(Native, args);
    return {exports:{memory:instance.exports.memory, run(...values) { counts.calls++; return instance.exports.run(...values); }}};
  };
  return counts;
}

const CONVERGE = `export function create(a, trace) {
  let active = true, passes = 0;
  return {
    tick(limit) {
      trace.push('before');
      while (active && passes < limit) {
        active = false;
        for (let i = 1; i < a.length; i++) {
          const next = (a[i - 1] + a[i]) / 2;
          if (next - a[i] > 0.25 || a[i] - next > 0.25) { a[i] = next; active = true; }
        }
        passes++;
      }
      trace.push([active, passes]);
      return [active, passes];
    },
    read() { return [active, passes]; },
    enable(value) { active = value; }
  };
}`;

test('convergence closures publish live Boolean flags and Number counters for both float layouts', async t => {
  const counts = observe(t), result = compile(CONVERGE), candidate = await load(result.code), reference = await load(CONVERGE);
  assert.equal(regions(result).length, 1);
  const region = regions(result)[0];
  assert.deepEqual(Object.fromEntries(region.scalarOutputs.map((name, i) => [name, region.scalarOutputKinds[i]])),
    {active:'boolean', passes:'number'});
  assert.equal(region.scalarOutputSemantics, 'mutable-lexical-boolean-and-number-publication');
  for (const Type of [Float32Array, Float64Array]) {
    const a = new Type([0, 8, 16]), b = a.slice(), trace = [], expected = [];
    const actual = candidate.create(a, trace), original = reference.create(b, expected);
    for (const limit of [0, 1, 3, 50, 100]) {
      assert.deepEqual(actual.tick(limit), original.tick(limit));
      assert.deepEqual(actual.read(), original.read());
      assert.deepEqual(a, b);
    }
    actual.enable(false); original.enable(false);
    assert.deepEqual(actual.tick(200), original.tick(200));
    assert.deepEqual(trace, expected);
  }
  assert.equal(counts.calls, 12);
});

test('output-only Boolean initialization ignores old values while preserving var hoisting and zero trips', async t => {
  const counts = observe(t), source = `export function tick(a, active) {
    for (var active = true, i = 0; active; active = i < a.length) {
      if (i >= a.length) break;
      a[i] += 1; i++;
    }
    return [active, i, arguments[1]];
  }`;
  const result = compile(source), candidate = await load(result.code), reference = await load(source);
  assert.equal(regions(result).length, 1);
  assert.deepEqual(regions(result)[0].outputOnlyScalars, ['active', 'i']);
  let conversions = 0;
  const old = {valueOf() { conversions++; return 1; }};
  for (const values of [[], [2], [1, 2, 3]]) {
    const a = new Float64Array(values), b = a.slice();
    assert.deepEqual(candidate.tick(a, old), reference.tick(b, old));
    assert.deepEqual(a, b);
  }
  assert.equal(counts.calls, 3);
  assert.equal(conversions, 0);
});

test('strict incoming type guards preserve zero-trip values and never coerce Boolean-like objects', async t => {
  const counts = observe(t), source = `export const tick = (a, flag, trace) => {
    trace.push('before');
    for (let i = 0; i < a.length; i++) { flag = a[i] > 0; if (flag) a[i] += 1; }
    trace.push('after'); return flag;
  };`;
  const result = compile(source), candidate = await load(result.code), reference = await load(source);
  assert.equal(regions(result).length, 1);
  let conversions = 0;
  const boxed = {valueOf() { conversions++; return true; }};
  for (const flag of [true, false, 0, 1, undefined, boxed]) for (const values of [[], [1, -2]]) {
    const a = new Float32Array(values), b = a.slice(), trace = [], expected = [];
    assert.equal(candidate.tick(a, flag, trace), reference.tick(b, flag, expected));
    assert.deepEqual(a, b); assert.deepEqual(trace, expected);
  }
  assert.equal(counts.calls, 4);
  assert.equal(conversions, 0);
});

test('state and array writes roll back together before one source loop after fuel exhaustion', async t => {
  const counts = observe(t), result = compile(CONVERGE, {maxIterations:2});
  const candidate = await load(result.code), reference = await load(CONVERGE);
  const a = new Float64Array([0, 8, 16]), b = a.slice(), trace = [], expected = [];
  const actual = candidate.create(a, trace), original = reference.create(b, expected);
  assert.deepEqual(actual.tick(30), original.tick(30));
  assert.deepEqual(actual.read(), original.read());
  assert.deepEqual(a, b); assert.deepEqual(trace, expected);
  assert.equal(counts.calls, 1);
});

test('type changes, constant writes and inner shadows retain their original lexical behavior', async t => {
  const counts = observe(t);
  for (const source of [
    `export const tick = (a, trace) => { let flag = true; trace.push('before');
      for (let i = 0; i < a.length; i++) { flag = false; flag = 1; a[i] += flag; }
      return flag; };`,
    `export const tick = (a, trace) => { let flag = 7; trace.push('before');
      for (let i = 0; i < a.length; i++) { flag++; { let flag = false; flag = true; } a[i] += flag; }
      return flag; };`,
    `export const tick = (a, trace) => { const flag = true; trace.push('before');
      for (let i = 0; i < a.length; i++) flag = false;
      return flag; };`,
  ]) {
    const result = compile(source), candidate = await load(result.code), reference = await load(source);
    assert.equal(regions(result).length, 0);
    for (const values of [[], [1, 2]]) {
      const a = new Float64Array(values), b = a.slice(), trace = [], expected = [];
      let actual, original, failure, expectedFailure;
      try { actual = candidate.tick(a, trace); } catch (error) { failure = error.name; }
      try { original = reference.tick(b, expected); } catch (error) { expectedFailure = error.name; }
      assert.equal(actual, original); assert.equal(failure, expectedFailure);
      assert.deepEqual(a, b); assert.deepEqual(trace, expected);
    }
  }
  assert.equal(counts.calls, 0);
});

test('Boolean output-only TDZ probes preserve prefix effects before the failing source assignment', async t => {
  const counts = observe(t), source = `export function tick(a, trace) {
    trace.push('before');
    for (a[0] = 5, active = true; active; active = false) a[0]++;
    let active; return active;
  }`;
  const result = compile(source), candidate = await load(result.code), reference = await load(source);
  assert.equal(regions(result).length, 1);
  const a = new Float64Array([0]), b = a.slice(), trace = [], expected = [];
  assert.throws(() => candidate.tick(a, trace), ReferenceError);
  assert.throws(() => reference.tick(b, expected), ReferenceError);
  assert.deepEqual(a, b); assert.deepEqual(trace, expected);
  assert.equal(a[0], 5); assert.equal(counts.calls, 0);
});

test('state kind contracts reject mismatched primitives before any native write', () => {
  const artifact = compileNumericCandidate(`function tick(a,state) {
    let active = state[0] !== 0;
    for (let i=0;i<a.length;i++) { if(active)a[i]++; active=!active; }
    state[0] = active ? 1 : 0;
  }`, {parameterTypes:['f64[]','f64[]'], generalControl:true});
  const token = createNumericLoopDispatch(artifact.wasm), a = new Float64Array([1]);
  let conversions = 0;
  for (const value of [1, 0, undefined, {valueOf() { conversions++; return true; }}])
    assert.equal(dispatchNumericStateLoop(token, () => [a, value], 1, null, ['boolean']), null);
  for (const kinds of [[], ['unknown'], ['boolean', 'number'], 'boolean'])
    assert.equal(dispatchNumericStateLoop(token, () => [a, true], 1, null, kinds), null);
  assert.deepEqual([...a], [1]); assert.equal(conversions, 0);
  assert.equal(dispatchNumericStateLoop(token, () => [a, true], 1), null);
  const state = dispatchNumericStateLoop(token, () => [a, true], 1, null, ['boolean']);
  assert.deepEqual([...state], [0]); assert.deepEqual([...a], [2]);
  assert.equal(numericLoopDispatchDiagnostics(token).kernel.wasmCalls, 1);
});

test('relocated application emission preserves Boolean closure state with native and no-Wasm execution', async t => {
  const counts = observe(t), root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-boolean-state-'));
  const entry = path.join(root, 'entry.mjs');
  fs.writeFileSync(entry, CONVERGE);
  fs.writeFileSync(path.join(root, 'package.json'), '{"type":"module"}');
  const build = await buildApplication(entry, path.join(root, 'dist'), {specializeNumeric:true});
  assert.equal(build.numericSpecialization.compiledLoopIslands, 1);
  const relocated = path.join(root, 'relocated');
  fs.cpSync(build.outDir, relocated, {recursive:true});
  const url = pathToFileURL(path.join(relocated, build.entryFiles[0])).href;
  const module = await import(url), a = new Float32Array([0, 8, 16]), trace = [];
  const actual = module.create(a, trace).tick(30);
  assert.equal(typeof actual[0], 'boolean'); assert.equal(counts.calls, 1);
  const script = `globalThis.WebAssembly=undefined;const {create}=await import(${JSON.stringify(url)});
    const a=new Float32Array([0,8,16]),trace=[];
    console.log(JSON.stringify({state:create(a,trace).tick(30),array:[...a],trace}));`;
  const retained = spawnSync(process.execPath, ['--input-type=module', '--eval', script], {encoding:'utf8'});
  assert.equal(retained.status, 0, retained.stderr);
  assert.deepEqual(JSON.parse(retained.stdout), {state:actual, array:[...a], trace});
});
