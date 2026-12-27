/**
 * 12a.4 / 12a.8. Execute H1's actual rotation loop in the reference and
 * production bundles. Set F3D_TEST_SYNC_BROWSER to chrome or safari for a
 * browser run, and F3D_TEST_RUNTIME_PACKAGE to also exercise Rust packets.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {marchingCubesRollupPlugin} from '../../../tools/ingest/marching_cubes_rollup.mjs';

const {rollup} = createRequire(new URL('../../../tools/package.json', import.meta.url))('rollup');
const root = new URL('../../../upstream/three.js/', import.meta.url);
const core = fileURLToPath(new URL('build/three.core.js', root));
const page = fs.readFileSync(new URL('examples/webgpu_performance_renderbundle.html', root), 'utf8');
const loop = page.match(/function animateMeshes\(\)[^{]*\{[^{}]*?(for \([^{}]+\{[^{}]+\})/)[1];

async function compile(specialize) {
  const entry = '\0h1-rotations';
  const plugin = marchingCubesRollupPlugin({maxMemoryPages: 1, maxIterations: 5000,
    enabledKernels: new Set(['transformBatches', 'eulerUpdates'])});
  const source = 'export {Group,Object3D,Euler} from ' + JSON.stringify(core) + ';\n' +
    (specialize ? 'export {eulerUpdateDiagnostics as stats,installRustEulerUpdate} from ' +
      JSON.stringify('\0f3d-euler-update-adapter') + ';\n' : '') +
    'let group; const api={count:0}; export function update(root,before){' +
    'before(); group=root; api.count=root.children.length;\n' + loop + '\n}' +
    `export function axes(root,before,dt){
      before(); group=root; api.count=root.children.length;
      for(let i=0;i<api.count;i++){
        const item=group.children[i];
        const speed=item.userData.rotationSpeed;
        item.rotation.x+=speed.x;
        item.rotation.z-=dt*speed.y;
        item.rotation.y+=speed.z/dt;
      }
    }`;
  const input = {name: 'h1', resolveId: id => id === entry ? id : null, load: id => id === entry ? source : null};
  const bundle = await rollup({input: entry, plugins: specialize ? [input, plugin] : [input]});
  try {
    const {output} = await bundle.generate({format: 'es'});
    if (specialize) {
      const report = plugin.api.getEulerUpdatesReport();
      assert.equal(report.compiledLoops, 2);
      const kernel = report.modules.find(m => m.kind === 'pinned-euler-kernel');
      assert.equal(kernel.maxIterations, 5000);
      const [region] = report.modules.flatMap(m => m.loops ?? []);
      assert.equal(region.cancellationBoundary, 'after-source-operation-returns-or-throws');
    }
    return output[0].code;
  } finally {
    await bundle.close();
  }
}

// The same probe runs in Node and in each real browser. One page holds nine
// operation words and 1,169 rows of seven doubles. An effect on the second
// row of packet two keeps the next 32 rows in source, including any throw.
async function exercise(reference, candidate) {
  const rows = Math.floor((65536 - 9 * 8) / (7 * 8)), n = rows * 2 + 4;
  async function run(api, mode) {
    const group = new api.Group(), trace = [];
    const children = Array.from({length: n}, () => {
      const child = new api.Object3D();
      child.userData.rotationSpeed = new api.Euler(1, -0.02, 0.03);
      group.add(child);
      return child;
    });
    const observed = label => trace.push(label + '=' + children.reduce((s, c) => s + c.rotation.x, 0));
    function before() {
      observed('before');
      queueMicrotask(() => observed('pending'));
    }
    const altered = children[rows + 1];
    if (['callback', 'split', 'throw'].includes(mode)) {
      const original = altered.rotation._onChangeCallback;
      altered.rotation._onChange(() => {
        original();
        observed('callback');
        queueMicrotask(() => observed('queued'));
      });
    }
    if (mode === 'throw') Object.defineProperty(children[rows + 3].userData, 'rotationSpeed', {
      get() { observed('getter'); throw new RangeError('source getter'); },
    });
    if (mode === 'proxy') group.children[rows + 1] = new Proxy(altered, {
      get(target, key) { trace.push('get ' + String(key)); return Reflect.get(target, key); },
      getPrototypeOf() { throw new Error('guard probed a proxy prototype'); },
      getOwnPropertyDescriptor() { throw new Error('guard probed a proxy descriptor'); },
    });
    const originalSet = api.Euler.prototype.set;
    let calls = 0;
    if (mode === 'axisThrow') {
      const original = altered.rotation._onChangeCallback;
      altered.rotation._onChange(() => {
        original();
        observed('axis ' + ++calls);
        if (calls === 2) throw new RangeError('source axis');
        queueMicrotask(() => observed('queued'));
      });
    }
    if (mode === 'method') api.Euler.prototype.set = function (...args) {
      calls++;
      return originalSet.apply(this, args);
    };
    try {
      if (mode === 'split') {
        // Deliberately wrong control. Both halves execute the pinned statements.
        api.update({children: children.slice(0, rows + 2)}, before);
        await Promise.resolve();
        api.update({children: children.slice(rows + 2)}, () => {});
      } else if (mode === 'axes' || mode === 'axisThrow') {
        api.axes(group, before, 0.125);
      } else {
        api.update(group, before);
      }
      observed('returned');
    } catch (error) {
      if (!(error instanceof RangeError) || error.message !== (mode === 'axisThrow' ? 'source axis' : 'source getter')) throw error;
      observed('caught');
    } finally {
      if (mode === 'method') api.Euler.prototype.set = originalSet;
    }
    await Promise.resolve();
    const values = children.flatMap(c => [...c.rotation.toArray(), ...c.quaternion.toArray()]);
    return {trace, calls, values, stats: api.stats?.(group)};
  }
  const results = {};
  for (const mode of ['clean', 'method', 'proxy', 'callback', 'throw', 'axes', 'axisThrow']) {
    const ref = await run(reference, mode), actual = await run(candidate, mode);
    if (actual.values.length !== ref.values.length || !ref.values.every((x, i) => Object.is(x, actual.values[i])))
      throw new Error(mode + ' changed the Euler or quaternion output');
    results[mode] = {expected: ref.trace, trace: actual.trace, calls: actual.calls, stats: actual.stats};
  }
  return {rows, n, results, split: (await run(reference, 'split')).trace};
}

async function runBoth(ref, app, runtime) {
  const results = {generated: await exercise(ref, app)};
  if (runtime) {
    if (!app.installRustEulerUpdate(runtime)) throw new Error('missing Rust Euler export');
    results.rust = await exercise(ref, app);
  }
  return results;
}

async function inBrowser(browser, reference, candidate, pkg) {
  assert.ok(['chrome', 'safari'].includes(browser));
  const {runBrowser} = await import('../webgpu_renderer/offscreen_lane_validate.mjs');
  const files = new Map([['/reference.js', reference], ['/candidate.js', candidate]]);
  if (pkg) for (const name of ['f3d_runtime.js', 'f3d_runtime_bg.wasm'])
    files.set('/' + name, fs.readFileSync(path.join(pkg, name)));
  files.set('/', '<!doctype html><script type="module">\n' + exercise + '\n' + runBoth +
    '\nasync function run(){const ref=await import("/reference.js"),app=await import("/candidate.js");' +
    (pkg ? 'const wasm=await import("/f3d_runtime.js"); await wasm.default();' : 'const wasm=null;') +
    'return runBoth(ref,app,wasm)}\nrun().catch(e=>({error:String(e)})).then(value=>' +
    'fetch("/result",{method:"POST",body:JSON.stringify(value)}));</script>');
  const done = Promise.withResolvers();
  const server = http.createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/result') {
      let body = '';
      req.on('data', chunk => { body += chunk; });
      req.on('end', () => { res.end(); done.resolve(body); });
    } else if (files.has(req.url)) {
      res.setHeader('Content-Type', req.url === '/' ? 'text/html' :
        req.url.endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
      res.end(files.get(req.url));
    } else res.writeHead(404).end();
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const url = 'http://127.0.0.1:' + server.address().port + '/';
    return JSON.parse(await runBrowser(browser, url, done.promise));
  } finally {
    server.close();
    server.closeAllConnections();
  }
}

test('12a.4 / 12a.8 guarded H1 packets preserve source effects, throws and microtask order', async t => {
  const browser = process.env.F3D_TEST_SYNC_BROWSER, pkg = process.env.F3D_TEST_RUNTIME_PACKAGE;
  const ref = await compile(false), app = await compile(true);
  const load = code => import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
  let reports;
  if (browser) reports = await inBrowser(browser, ref, app, pkg);
  else {
    const runtime = pkg && await import(pathToFileURL(path.resolve(pkg, 'f3d_runtime.js')));
    if (pkg) await runtime.default({module_or_path: fs.readFileSync(path.join(pkg, 'f3d_runtime_bg.wasm'))});
    reports = await runBoth(await load(ref), await load(app), runtime);
  }
  assert.ifError(reports.error);
  assert.deepEqual(Object.keys(reports), pkg ? ['generated', 'rust'] : ['generated']);
  for (const [owner, {results, split, rows, n}] of Object.entries(reports)) {
    for (const [name, {trace, expected, stats}] of Object.entries(results)) {
      assert.deepEqual(trace, expected, owner + ' ' + name);
      const resumed = name === 'callback' || name === 'proxy';
      const packets = name === 'clean' || name === 'axes' ? 3 : name === 'method' ? 0 : resumed ? 2 : 1;
      assert.equal(stats.wasmCalls, packets, JSON.stringify({owner, name, stats}));
      assert.equal(stats.objects, packets === 3 ? n : resumed ? n - 32 : packets * rows);
      assert.equal(stats.fallbackCalls, Number(packets !== 3));
      assert.equal(stats.rustWasmCalls ?? 0, owner === 'rust' ? packets : 0);
    }
    assert.equal(results.method.calls, n);
    assert.equal(results.axisThrow.calls, 2);
    assert.deepEqual(results.axisThrow.trace, ['before=0', ...['axis 1','axis 2','caught','pending','queued']
      .map(label => label + '=' + (rows + 2))]);
    assert.deepEqual(results.callback.trace, ['before=0', 'callback=' + (rows + 2),
      'returned=' + n, 'pending=' + n, 'queued=' + n]);
    assert.deepEqual(split, ['before=0', 'callback=' + (rows + 2), 'pending=' + (rows + 2),
      'queued=' + (rows + 2), 'returned=' + n]);
    const partial = rows + 3;
    assert.deepEqual(results.throw.trace, ['before=0', 'callback=' + (rows + 2), 'getter=' + partial,
      'caught=' + partial, 'pending=' + partial, 'queued=' + partial]);
    t.diagnostic(JSON.stringify({host: browser || 'node', owner, rows, n, split,
      complete: results.callback.trace, partial: results.throw.trace, axes: results.axisThrow.trace, proxy: results.proxy.trace}));
  }
});
