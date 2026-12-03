/** Native flag-driven algorithms, lexical types and transactional fallback. */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {compileNumericCandidate} from './numeric_candidate.mjs';
import {NumericKernelCompileError} from './numeric_kernel.mjs';
import {instantiateNumericKernel} from './numeric_kernel_runtime.mjs';
import {specializeNumericModule} from './numeric_specialization.mjs';
import {buildApplication} from './build_application.mjs';

const arrayType = Type => Type === Float32Array ? 'f32[]' : 'f64[]';
const sourceOf = fn => typeof fn === 'string' ? fn : fn.toString();
function compile(fn, parameterTypes, options = {}) {
  const artifact = compileNumericCandidate(sourceOf(fn), {parameterTypes, ...options});
  assert.equal(WebAssembly.validate(artifact.wasm), true);
  return artifact;
}
function original(fn, helpers = new Map()) {
  return Function([...helpers.values()].join('\n') + `\nreturn (${sourceOf(fn)});`)();
}
function compare(kernel, reference, args) {
  const expected = args.map(value => ArrayBuffer.isView(value) ? value.slice() : value);
  assert.equal(kernel.run(...args), reference(...expected));
  assert.deepEqual(args, expected);
}

function relax(a, epsilon, limit) {
  let changed = true, pass = 0;
  while (changed && pass < limit) {
    changed = false;
    for (let i = 1; i < a.length; i++) {
      const next = (a[i - 1] + a[i]) / 2;
      const differs = next - a[i] > epsilon || a[i] - next > epsilon;
      if (differs) { a[i] = next; changed = true; }
    }
    pass++;
  }
  return pass;
}

for (const Type of [Float32Array, Float64Array]) {
  test(`${Type.name}: convergence flags keep nested updates, live storage and termination in native Wasm`, () => {
    const artifact = compile(relax, [arrayType(Type), 'f64', 'f64']);
    const kernel = instantiateNumericKernel(artifact.wasm);
    assert.equal(artifact.manifest.kind, 'closed-numeric-control');
    assert.equal(artifact.manifest.resultType, 'f64');
    for (const values of [[], [0], [0, 8, 16], [-0, 0, -0], [1, -1, 1 / 3], [NaN, Infinity]])
      for (const limit of [0, 1, 20]) compare(kernel, relax, [new Type(values), 1e-6, limit]);
    assert.equal(kernel.diagnostics.wasmCalls, 18);
    assert.equal(kernel.diagnostics.fallbackCalls, 0);
    assert.deepEqual(compile(relax, [arrayType(Type), 'f64', 'f64']).wasm, artifact.wasm);
  });
}

test('helper-local flags and Boolean returns use real typed-array signatures, including borrowed views', () => {
  const helpers = new Map([
    ['positive', `function positive(a) {
      let found = false;
      for (const value of a) { const valid = value > 0; if (valid) { found = true; break; } }
      return found;
    }`],
    ['adjust', `function adjust(a) {
      const present = positive(a); let changed = false;
      if (present) for (let i=0; i<a.length; i++) { a[i] += 1 / 3; changed = true; }
      return changed;
    }`],
  ]);
  const source = `function run(a, b, select) {
    const changed = adjust((select ? a : b).subarray(1));
    let result = !changed;
    if (changed === true) result = positive(a) || positive(b);
    return result;
  }`;
  for (const Type of [Float32Array, Float64Array]) {
    const artifact = compile(source, [arrayType(Type), arrayType(Type), 'f64'], {helperSources:helpers});
    assert.equal(artifact.manifest.resultType, 'boolean');
    assert.ok(artifact.helpers.every(helper => helper.resultType === 'boolean'));
    const kernel = instantiateNumericKernel(artifact.wasm, {preserveAliasing:true});
    for (const select of [0, 1]) for (const values of [[0, 1, -1], [0, 0, 0], [0, NaN, -1]])
      compare(kernel, original(source, helpers), [new Type(values), new Type([0, 2, 3]), select]);
    const actual = new Type([0, 1, 2]), expected = actual.slice();
    assert.equal(kernel.run(actual, actual, 1), original(source, helpers)(expected, expected, 1));
    assert.deepEqual(actual, expected);
    assert.equal(kernel.diagnostics.wasmCalls, 7);
    assert.equal(kernel.diagnostics.fallbackCalls, 0);
  }
});

test('inline callback flags retain their own scopes and can update an enclosing local Boolean', () => {
  function update(a) {
    let touched = false;
    a.forEach((value, index, view) => {
      const valid = value > 0; let skip = !valid;
      if (skip) return;
      view[index] += 1 / 3; touched = true;
    });
    const sum = a.reduce((sum, value) => { const positive = value > 0; return positive ? sum + value : sum; }, 0);
    const some = a.some(value => { let valid = value > 0; if (valid) valid = value < 100; return valid; });
    const all = a.every(value => { const bounded = value < 1e100; return bounded; });
    return touched && (sum > 0) && some && all;
  }
  for (const Type of [Float32Array, Float64Array]) for (const owner of ['root', 'helper']) {
    const artifact = owner === 'root' ? compile(update, [arrayType(Type)])
      : compile('function run(a){return update(a);}', [arrayType(Type)], {
        helperSources:new Map([['update', update.toString()]]),
      });
    const kernel = instantiateNumericKernel(artifact.wasm);
    for (const values of [[], [0, -0], [1, -2, 3], [NaN, 1], [Infinity, 2]])
      compare(kernel, update, [new Type(values)]);
    assert.equal(kernel.diagnostics.wasmCalls, 5);
    assert.equal(kernel.diagnostics.fallbackCalls, 0);
  }
});

test('strict Boolean/Number comparisons still evaluate both operands in order and short-circuit flags', () => {
  const helpers = new Map([
    ['numberValue', 'function numberValue(state,x){state[0]=state[0]*10+2;return x;}'],
    ['flagValue', 'function flagValue(state,x){state[0]=state[0]*10+1;const positive=x>0;return positive;}'],
  ]);
  const source = `function run(state,x) {
    let active = x > 0;
    const a = active === numberValue(state,x);
    const b = numberValue(state,x) !== active;
    const c = flagValue(state,x) === active;
    const d = active && flagValue(state,x);
    const e = !active || flagValue(state,x);
    return (a ? 1 : 0) + (b ? 2 : 0) + (c ? 4 : 0) + (d ? 8 : 0) + (e ? 16 : 0);
  }`;
  for (const owner of ['root', 'helper']) {
    const artifact = owner === 'root' ? compile(source, ['f64[]','f64'], {helperSources:helpers})
      : compile('function entry(state,x){return run(state,x);}', ['f64[]','f64'], {
        helperSources:new Map([...helpers, ['run', source]]),
      });
    const kernel = instantiateNumericKernel(artifact.wasm);
    for (const x of [0, -0, 1, -1, Infinity, NaN])
      compare(kernel, original(source, helpers), [new Float64Array([0]), x]);
    assert.equal(kernel.diagnostics.wasmCalls, 6);
  }
});

test('block and callback shadowing never converts a Number binding into a Boolean binding', () => {
  function run(a) {
    let active = false;
    for (let i=0; i<a.length; i++) {
      const active = a[i];
      if (!active) a[i] = 2;
      else { const active = a[i] > 1; a[i] += active ? 3 : 4; }
    }
    a.forEach(active => { if (active > 5) return; });
    active = a.some(active => { const present = active > 0; return present; });
    return active;
  }
  const kernel = instantiateNumericKernel(compile(run, ['f64[]']).wasm);
  for (const values of [[], [0, -0, NaN, 1, 2]]) compare(kernel, run, [new Float64Array(values)]);
  assert.equal(kernel.diagnostics.wasmCalls, 2);
});

test('all loop forms initialize flags at their original boundaries, including zero trips and early exits', () => {
  function run(a, limit) {
    let count = 0;
    for (let active = limit > 0; active; active = count < limit) {
      count++; if (count === 2) continue;
      if (count > a.length) break;
      a[count - 1] += 1;
    }
    let again = false;
    do { count++; again = count < limit; } while (again);
    const finished = count >= limit;
    if (finished) return finished;
    return again;
  }
  const kernel = instantiateNumericKernel(compile(run, ['f64[]','f64']).wasm);
  for (const limit of [0, 1, 2, 8]) compare(kernel, run, [new Float64Array([0, 1, 2]), limit]);
  assert.equal(kernel.diagnostics.wasmCalls, 4);
});

test('Boolean-to-Number coercion, type changes, TDZ, constants and inconsistent returns retain JS', () => {
  const bodies = [
    'let flag=true;flag++;return flag;',
    'let flag=true;flag+=1;return flag;',
    'let flag=true;flag=1;return flag;',
    'let value=1;value=false;return value;',
    'let flag=true;return flag+1;',
    'let flag=true;a[0]=flag;return 0;',
    'const flag=true;flag=false;return flag;',
    'let flag=true;{const flag=flag;}return flag;',
    'let flag=true;const result=flag&&1;return result;',
    'let flag=true;if(a.length)return flag;return 0;',
    'let flag=true;return a.length ? flag : 0;',
  ];
  for (const body of bodies) {
    assert.throws(() => compile(`function run(a){${body}}`, ['f64[]']), NumericKernelCompileError, body);
    assert.throws(() => compile('function run(a){return helper(a);}', ['f64[]'], {
      helperSources:new Map([['helper', `function helper(a){${body}}`]]),
    }), NumericKernelCompileError, 'helper: ' + body);
  }
});

test('a fuel failure discards every speculative flag and array write before one original execution', () => {
  function run(a, limit) {
    a[0] += 1; let active = true, count = 0;
    while (active) { a[0] += 1; count++; active = count < limit; }
    return active;
  }
  let fallbacks = 0;
  const artifact = compile(run, ['f64[]','f64'], {maxIterations:2});
  const kernel = instantiateNumericKernel(artifact.wasm, {fallback(...args){fallbacks++;return run(...args);}});
  compare(kernel, run, [new Float64Array([1]), 5]);
  compare(kernel, run, [new Float64Array([1]), 1]);
  assert.equal(fallbacks, 1);
  assert.equal(kernel.diagnostics.fallbackCalls, 1);
  assert.equal(kernel.diagnostics.wasmCalls, 1);
});

test('Boolean public arguments retain exact source values without entering the Number ABI', async () => {
  const source = `function update(a,enabled){let flag=enabled;for(let i=0;i<a.length;i++){if(flag)a[i]+=1;flag=0;}return flag;}
    export const run=(a,enabled)=>update(a,enabled);`;
  const result = specializeNumericModule(source, {runtimeModule:new URL('./numeric_dispatch.mjs',import.meta.url).href});
  assert.equal(result.report.compiledKernels, 1);
  const module = await import('data:text/javascript;base64,' + Buffer.from(result.code).toString('base64'));
  for (const enabled of [true, false]) {
    const data = new Float64Array([2,3]);
    assert.equal(module.run(data, enabled), 0);
    assert.deepEqual([...data], enabled ? [3,3] : [2,3]);
  }
});

test('relocated lazy application executes flag-driven updates natively and retains the same no-Wasm path', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-boolean-locals-'));
  const source = path.join(root, 'source'), output = path.join(root, 'built'), moved = path.join(root, 'relocated');
  fs.mkdirSync(source); fs.writeFileSync(path.join(root,'package.json'), '{"type":"module"}');
  fs.writeFileSync(path.join(source,'entry.mjs'), `export const load=()=>import('./update.mjs');`);
  fs.writeFileSync(path.join(source,'update.mjs'), `${relax.toString()}
    export function make(a,events){return limit=>{events.push('before');const passes=relax(a,1e-6,limit);
      events.push(['after',passes,...a]);return passes;};}`);
  const built = await buildApplication(path.join(source,'entry.mjs'), output, {specializeNumeric:true});
  assert.ok(built.numericSpecialization.compiledKernels > 0);
  assert.equal(built.numericSpecialization.accelerated, false);
  fs.cpSync(output, moved, {recursive:true});
  const entry = pathToFileURL(path.join(moved,built.entryFiles[0])).href;
  const reference = pathToFileURL(path.join(source,'update.mjs')).href;
  const script = `
    import assert from 'node:assert/strict';
    const disabled=process.argv[1]==='disabled';let calls=0;
    if(disabled)globalThis.WebAssembly=undefined;
    else {const Native=WebAssembly.Instance;WebAssembly.Instance=function(...args){
      const instance=Reflect.construct(Native,args);return {exports:{memory:instance.exports.memory,
        run(...values){calls++;return instance.exports.run(...values);}}};};}
    const candidate=await (await import(${JSON.stringify(entry)})).load();
    const reference=await import(${JSON.stringify(reference)});
    for(const Type of [Float32Array,Float64Array]){
      const a=new Type([0,8,16]),b=a.slice(),events=[],expected=[];
      const run=candidate.make(a,events),original=reference.make(b,expected);
      for(const limit of [1,3,20]){assert.equal(run(limit),original(limit));assert.deepEqual(a,b);}
      assert.deepEqual(events,expected);
    }
    assert.equal(calls,disabled?0:6);console.log(JSON.stringify({calls,disabled}));
  `;
  for (const mode of ['native','disabled']) {
    const child = spawnSync(process.execPath, ['--max-old-space-size=384','--input-type=module','-e',script,mode], {encoding:'utf8',timeout:30000});
    assert.equal(child.status, 0, child.stderr + child.stdout);
    assert.deepEqual(JSON.parse(child.stdout), {calls:mode === 'native' ? 6 : 0, disabled:mode === 'disabled'});
  }
});
