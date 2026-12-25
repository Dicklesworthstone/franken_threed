// Exercise the CLI's actual output. Serve only the new directory, never the source tree.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test, {after} from 'node:test';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {startApplicationServer} from '../../../tools/ingest/serve_application.mjs';
import {captureCanvasPixels, findInspectorControl} from '../h1/h1_interaction_helper.mjs';
import {launchChromeWebGpuSession} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const root = fileURLToPath(new URL('../../../upstream/three.js/', import.meta.url));
const cli = fileURLToPath(new URL('../../../tools/ingest/cli.mjs', import.meta.url));
const room = 'webgpu_materials_lightmap', bundles = 'webgpu_performance_renderbundle';
const rustPackage = process.env.F3D_TEST_RUNTIME_PACKAGE;
const rustExports = rustPackage && new Set(WebAssembly.Module.exports(
  new WebAssembly.Module(fs.readFileSync(path.join(rustPackage, 'f3d_runtime_bg.wasm')))
).map(entry => entry.name));
const packedH1 = process.env.F3D_TEST_H1_HTML;
const artifacts = new Map();
function build(name) {
  if (artifacts.has(name)) return artifacts.get(name);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-browser-'));
  const out = path.join(dir, 'app'), report = path.join(dir, 'report.json'), single = path.join(dir, 'offline.html');
  const args = [cli, '--entry', path.join(root, 'examples', name + '.html'), '--build-app', out,
    '--package-root', root, '--document-root', root, '--output', report];
  if (name === bundles) {
    args.push('--route-webgpu-renderer');
    if (rustPackage) args.push('--specialize-numeric', '--specialize-rust-core', '--rust-wasm-pkg', rustPackage);
  }
  if (name === 'webgl_geometry_cube') args.push('--pack-html', single);
  const result = spawnSync(process.execPath, args, {encoding: 'utf8', timeout: 90_000});
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
  const manifest = JSON.parse(fs.readFileSync(report, 'utf8'));
  assert.equal(manifest.rendererRoute?.routed, true, `${name} failed to route: ${JSON.stringify(manifest.rendererRoute)}`);
  if (name === bundles) {
    const route = manifest.rustCore?.eulerQuaternions;
    assert.equal(!!route, !!rustExports?.has('f3d_euler_quaternions_into'));
    if (route) {
      assert.deepEqual(route.retainedMath, ['cos', 'sin']);
      assert.equal(route.accelerationClaim, false);
    }
  }
  const moved = path.join(dir, 'deployed');
  fs.renameSync(out, moved);
  const artifact = {manifest, moved, single};
  artifacts.set(name, artifact);
  return artifact;
}

async function serve(t, name) {
  let entry, root;
  if (packedH1 && name === bundles) {
    // Exercise the CLI document in isolation. An adjacent toolkit or build
    // directory must never supply a missing module, Inspector extension or Wasm.
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-packed-h1-'));
    entry = path.join(root, 'index.html');
    fs.copyFileSync(packedH1, entry, fs.constants.COPYFILE_EXCL | fs.constants.COPYFILE_FICLONE);
  } else {
    const {manifest, moved} = build(name);
    root = moved;
    entry = path.join(moved, manifest.htmlFile);
  }
  const host = await startApplicationServer(entry, {documentRoot: root, port: 0});
  t.after(() => host.close());
  return host.url;
}

let chrome;
after(async () => { await chrome?.close(); });
async function waitFor(step, expression, matches = Boolean) {
  const end = Date.now() + 30_000;
  let last;
  while (Date.now() < end) {
    try {
      last = await chrome.evaluate(expression);
      if (matches(last)) return last;
    } catch (error) {
      if (!/context was destroyed|Cannot find context|Inspected target navigated/i.test(error.message)) throw error;
    }
    await delay(80);
  }
  assert.fail(`${step} did not complete, last observation ${JSON.stringify(last, (k, v) => k === 'samples' ? undefined : v)}`);
}
function observeH1() {
  window.observedScenes = [];
  // Embedded bytes have no external Wasm request. Count completed application
  // instances by the allocator export, excluding source-derived numeric kernels.
  window.observedCores = new Set();
  for (const name of ['instantiate', 'instantiateStreaming']) {
    const native = WebAssembly[name];
    if (!native) continue;
    WebAssembly[name] = function (...args) {
      const pending = Reflect.apply(native, this, args);
      pending.then(value => {
        const instance = value.instance ?? value;
        if (typeof instance.exports.wasmuniformpageallocator_new === 'function') window.observedCores.add(instance);
      }, () => {});
      return pending;
    };
  }
  window.__THREE_DEVTOOLS__ = new EventTarget();
  window.__THREE_DEVTOOLS__.addEventListener('observe', ({detail}) => {
    if (detail?.isWebGPURenderer) window.observedRenderer = detail;
    if (detail?.isScene) window.observedScenes.push(detail);
  });
}
async function open(url, offline = false, onNewDocument) {
  chrome ??= await launchChromeWebGpuSession({requireHardware: true});
  await chrome.navigate(url, {offline, onNewDocument});
  await waitFor(url, `location.href === ${JSON.stringify(url)} && document.readyState === 'complete'`);
}

function readH1Updates() {
  for (const scene of window.observedScenes) {
    const group = scene.children.find(o => o.children.length === 4001);
    if (!group) continue;
    const info = window.observedRenderer.info.f3d, instances = group.children[4000];
    const roots = [info.transformBatchDiagnostics(scene), info.transformBatchDiagnostics(group)];
    return {
      angle: group.children[0].rotation.x, version: instances.instanceMatrix.version,
      rotations: info.eulerUpdateDiagnostics(group), matrices: info.instancedMatrixUpdateDiagnostics(instances),
      rustObjects: roots.reduce((n, r) => n + (r.rustObjects ?? 0), 0), roots,
    };
  }
}

function readH1Runtime() {
  const renderer = window.observedRenderer;
  const loads = performance.getEntriesByType('resource').filter(e =>
    new URL(e.name).pathname.endsWith('/f3d_runtime_bg.wasm')).length;
  const runtime = [...window.observedCores][0]?.exports;
  return {routed: !!renderer.isF3DRenderer, core: renderer.info.f3d?.rustCore, loads, instances: window.observedCores.size,
    hasDeviceTask: typeof runtime?.f3d_request_device === 'function',
    preparation: renderer.info.f3d?.devicePreparation, turns: runtime?.pump_turns?.()};
}

async function checkRuntime(webgpu, sample) {
  const expectsCore = webgpu && !!rustPackage;
  const observed = sample ?? await chrome.evaluate(`(${readH1Runtime})()`);
  assert.equal(observed.routed, webgpu);
  assert.equal(observed.loads, expectsCore && !packedH1 ? 1 : 0);
  assert.equal(observed.instances, expectsCore ? 1 : 0);
  if (!expectsCore) return assert.equal(observed.core, undefined);
  assert.equal(observed.hasDeviceTask, rustExports.has('f3d_request_device'), 'H1 must load the selected runtime variant');
  if (observed.hasDeviceTask) {
    assert.equal(observed.preparation, 'rust-wasm-asupersync');
    assert.ok(observed.turns > 0, 'the same application instance must have polled device preparation');
  } else assert.equal(observed.preparation, undefined, 'the lean runtime leaves device acquisition to the host');
  assert.equal(observed.core.implementationOwner, 'rust-wasm-f3d-runtime');
  assert.ok(observed.core.initialized && observed.core.liveAllocators > 0);
  assert.ok(observed.core.wasmCalls > 0 && observed.core.allocations > 0);
}

function frameStats(data) {
  let sum = 0, square = 0, warm = 0;
  const samples = [];
  for (let i = 0; i < data.length; i += 4) {
    const value = (data[i] + data[i + 1] + data[i + 2]) / 3;
    sum += value; square += value * value;
    if ((i / 4) % 4001 === 0) samples.push(value);
    if (data[i] > data[i + 2] + 15) warm++;
  }
  const n = data.length / 4, mean = sum / n;
  return {mean, deviation: Math.sqrt(square / n - mean * mean), warm: warm / n, samples};
}

function moved(first, next) {
  return next.samples.filter((x, i) => Math.abs(x - first.samples[i]) > 10).length > first.samples.length * 0.05;
}

// Read the native canvas after the application's own animation callback.
async function frame(step, backend = 'webgpu', ready = () => true) {
  const image = await waitFor(step, `new Promise(resolve => requestAnimationFrame(resolve)).then(() => {
    const canvas = document.querySelector('canvas');
    if (!canvas) return null;
    return (${frameStats})((${captureCanvasPixels})(canvas).data);
  })`, value => value?.deviation > 5 && ready(value));
  assert.ok(await chrome.evaluate(`!!document.querySelector('canvas').getContext('${backend}')`), step + ' backend');
  return image;
}

test('relocated lightmap package serves its authored model and textures', async t => {
  const url = await serve(t, room);
  for (const file of ['lightmap.json', 'rocks.jpg', 'stone.jpg', 'lightmap-ao-shadow.png']) {
    const resource = 'models/json/lightmap/' + file;
    const response = await fetch(new URL(resource, url), {signal: AbortSignal.timeout(15_000)});
    assert.equal(response.status, 200, resource);
    const bytes = Buffer.from(await response.arrayBuffer());
    assert.ok(bytes.equals(fs.readFileSync(path.join(root, 'examples', resource))), resource + ' changed');
  }
  const missing = await fetch(new URL('models/json/lightmap/absent.png', url), {signal: AbortSignal.timeout(15_000)});
  assert.equal(missing.status, 404);
  await missing.body.cancel();
  await open(url);
  assert.ok((await frame('textured interior')).warm > 0.05);
});

test('offline export refuses an unbounded Inspector import without publishing a partial file', () => {
  const {moved, manifest, single} = build(room);
  const result = spawnSync(process.execPath, [cli, '--entry', path.join(moved, manifest.htmlFile),
    '--document-root', moved, '--pack-html', single], {encoding: 'utf8', timeout: 30_000});
  assert.ifError(result.error);
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /DYNAMIC_ASSET: .*Inspector-.*\.js/);
  assert.equal(fs.existsSync(single), false);
});

test('offline HTML displays the authored crate texture without a server', async () => {
  const {manifest, single} = build('webgl_geometry_cube');
  assert.equal(manifest.singleHtml.assetCount, 1);
  const isolated = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-offline-'));
  const file = path.join(isolated, 'scene.html');
  fs.copyFileSync(single, file, fs.constants.COPYFILE_EXCL);
  await open(pathToFileURL(file).href, true);
  assert.equal(await chrome.evaluate('navigator.onLine'), false);
  assert.ok((await frame('offline textured cube')).warm > 0.01);
});

test('automatic Studio lighting follows reversible changes to the real lightmap slider', async t => {
  const url = await serve(t, room);
  assert.equal(build(room).manifest.visualPreset?.name, 'studio');
  await open(url);
  const initial = await frame('default interior');
  const intensity = async (value, previous) => {
    await chrome.evaluate(`(() => {
      const slider = document.querySelector('input[type=range]');
      if (!slider) throw new Error('Light Map Intensity control is missing');
      slider.value = ${value};
      for (const type of ['input','change']) slider.dispatchEvent(new Event(type, {bubbles:true}));
    })()`);
    // Adaptation continues after a change. Check both directions against
    // the preceding frame, without requiring identical exposure histories.
    return frame('lightmap ' + value + ' from ' + previous.mean, 'webgpu',
      next => (value ? next.mean - previous.mean : previous.mean - next.mean) > 12);
  };
  const low = await intensity(0, initial);
  const high = await intensity(1, low);
  await intensity(0, high);
});

async function toggle(name, reload = true) {
  const origin = await chrome.evaluate('performance.timeOrigin');
  const selected = await chrome.evaluate(`(() => {
    const {checkbox} = (${findInspectorControl.toString()})(document, ${JSON.stringify(name)});
    if (!checkbox) return false;
    checkbox.click();
    return true;
  })()`);
  assert.ok(selected, name);
  if (reload) await waitFor(name, `performance.timeOrigin !== ${origin} && document.readyState === 'complete'`);
}

function checkH1Motion(before, moving) {
  assert.ok(moving.version > before.version && moving.angle !== before.angle);
  assert.ok(moving.rustObjects >= before.rustObjects + 4000);
  if (rustExports.has('f3d_update_automatic_transforms')) {
    const automatic = frame => frame.roots.reduce((n, r) => n + (r.rustAutomaticObjects ?? 0), 0);
    assert.ok(automatic(moving) - automatic(before) >= 4000, 'dynamic H1 must publish the compact Rust subtree');
  }
  if (rustExports.has('f3d_automatic_identity_bases_into')) {
    const bases = frame => frame.roots.reduce((n, r) => n + (r.rustIdentityBasisObjects ?? 0), 0);
    assert.ok(bases(moving) - bases(before) >= 4000, 'dynamic H1 must consume quaternion and scale packets');
  }
  assert.ok(moving.roots.some(r => r.implementationOwner === 'rust-wasm-f3d-scene'));
  // Each source update requests exactly one upload after both generated
  // loops. Neither a rendered frame nor a Rust allocation proves they ran.
  const updatesRun = moving.version - before.version;
  assert.equal(moving.rotations.objects - before.rotations.objects, 4000 * updatesRun);
  if (rustExports.has('f3d_euler_quaternions_into')) {
    assert.equal(moving.rotations.implementationOwner, 'rust-wasm-f3d-math');
    assert.equal(moving.rotations.rustWasmCalls - (before.rotations.rustWasmCalls ?? 0), updatesRun);
    assert.equal(moving.rotations.rustObjects - (before.rotations.rustObjects ?? 0), 4000 * updatesRun);
  }
  assert.equal(moving.matrices.instances - before.matrices.instances, 10 * updatesRun);
  for (const loop of ['rotations', 'matrices']) {
    assert.ok(moving[loop].wasmCalls > before[loop].wasmCalls);
    assert.equal(moving[loop].fallbackCalls, before[loop].fallbackCalls);
  }
}

test('Inspector switches real WebGPU bundle replay to direct drawing', async t => {
  await open(await serve(t, bundles), false, observeH1);
  const first = await frame('bundle scene');
  const updates = `(${readH1Updates})()`;
  const before = rustPackage && await waitFor('static group', updates);
  // Count successful browser calls without substituting GPU results or handles.
  const observe = async method => {
    await chrome.evaluate(`(() => {
      const proto = GPURenderPassEncoder.prototype, draw = proto.${method};
      window.calls = 0;
      proto.${method} = function(...args) {
        const result = Reflect.apply(draw, this, args);
        if ('${method}' !== 'executeBundles' || args[0].length) window.calls++;
        return result;
      };
    })()`);
    await waitFor(method, 'window.calls', n => n >= (method === 'executeBundles' ? 2 : 100));
  };
  await toggle('dynamic', false);
  await observe('executeBundles');
  await checkRuntime(true);
  if (rustPackage) {
    const moving = await waitFor('Rust transform publications after dynamic toggle', updates, value =>
      value?.version > before.version && value.angle !== before.angle && value.rustObjects >= before.rustObjects + 4000);
    checkH1Motion(before, moving);
  }
  await frame('moving bundle scene', 'webgpu', next => moved(first, next));
  await toggle('render bundle');
  await frame('unbundled scene');
  assert.match(await chrome.evaluate('location.search'), /renderBundle=false/);
  assert.match(await chrome.evaluate('location.search'), /count=4000(?:&|$)/);
  await observe('drawIndexed');
  await checkRuntime(true);
});

test('saved Inspector choice forces native WebGL across reload then returns to WebGPU', async t => {
  const url = (await serve(t, bundles)) + '?backend=webgpu&count=128';
  await open(url, false, observeH1);
  await frame('explicit WebGPU');
  await checkRuntime(true);
  await toggle('force webgl');
  await frame('forced WebGL', 'webgl2');
  await checkRuntime(false);
  const origin = await chrome.evaluate('performance.timeOrigin');
  await chrome.evaluate('location.reload()');
  await waitFor('native reload', `performance.timeOrigin !== ${origin} && document.readyState === 'complete'`);
  assert.equal(await chrome.evaluate('location.href'), url, 'saved Inspector setting must override an explicit WebGPU URL');
  await frame('persisted WebGL', 'webgl2');
  await checkRuntime(false);
  await toggle('force webgl');
  await frame('restored WebGPU');
  await checkRuntime(true);
});

// Same-origin frame keeps the test alive across real Inspector navigations in
// Safari. The CLI document gets the same startup observer as the Chrome lane.
async function safariInspector(frame, control, pixels, stats, moved) {
  const win = frame.contentWindow, samples = [], errors = [];
  window.addEventListener('message', e => { if (e.source === win && e.origin === location.origin) errors.push(e.data); });
  const wait = async (label, ready, target = window) => {
    const limit = Date.now() + 30000;
    do {
      if (errors.length) throw Error(String(errors[0]));
      await new Promise(resolve => target.requestAnimationFrame(resolve));
      if (await ready()) return;
    } while (Date.now() < limit);
    throw Error(label + ' timed out at ' + win.location.href);
  };
  const click = name => control(win.document, name).checkbox.click();
  async function readGPU(texture) {
    // Safari drawImage can return an empty copy of a live WebGPU canvas.
    // The production canvas already permits COPY_SRC. Do not reconfigure it.
    const {width, height, format} = texture;
    if (!['rgba8unorm', 'bgra8unorm'].includes(format)) throw Error('Unexpected canvas format ' + format);
    const device = win.observedRenderer._device, bytesPerRow = Math.ceil(width / 64) * 256;
    const buffer = device.createBuffer({usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, size: bytesPerRow * height});
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer({texture}, {buffer, bytesPerRow}, [width, height]);
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const raw = new Uint8Array(buffer.getMappedRange()), data = new Uint8Array(width * height * 4);
      for (let y = 0; y < height; y++) data.set(raw.subarray(y*bytesPerRow, y*bytesPerRow + 4*width), y*4*width);
      return data;
    } finally { buffer.destroy(); }
  }
  function capture(gpu) {
    // Borrow the exact texture acquired by the application. Asking for a
    // texture in a later callback can create a fresh, empty drawable.
    return new Promise(resolve => {
      const acquire = gpu.getCurrentTexture;
      gpu.getCurrentTexture = function() {
        const texture = acquire.call(this);
        gpu.getCurrentTexture = acquire;
        queueMicrotask(() => resolve(readGPU(texture).then(stats)));
        return texture;
      };
    });
  }
  async function visit(action, method) {
    const prior = win.document;
    action();
    await wait('navigation', () => win.document !== prior && win.document.readyState === 'complete' && win.observedRenderer);
    const proto = method ? win.GPURenderPassEncoder.prototype : win.WebGL2RenderingContext.prototype;
    const key = method || 'drawElements', native = proto[key];
    let calls = 0;
    proto[key] = function(...args) {
      const result = Reflect.apply(native, this, args);
      if (key !== 'executeBundles' || args[0].length) calls++;
      return result;
    };
    // Parent rAF can run before the child's first draw of a new frame.
    // Read before presentation discards the child's drawing buffer.
    await wait(key, () => calls >= (key === 'executeBundles' ? 2 : 100), win);
    const canvas = win.observedRenderer.domElement;
    const gpu = method && canvas.getContext('webgpu');
    const context = method ? !!gpu : canvas.getContext('webgl2') instanceof win.WebGL2RenderingContext;
    const image = method ? await capture(gpu) : stats(pixels(canvas).data);
    samples.push({key, calls, context, deviation: image.deviation,
      search: win.location.search, runtime: win.readH1Runtime()});
    return {image, gpu};
  }
  const {image, gpu} = await visit(() => frame.src = '/app', 'executeBundles');
  const before = win.readH1Updates();
  click('dynamic');
  await wait('dynamic', async () => {
    if (win.readH1Updates().version <= before.version) return false;
    const next = await capture(gpu);
    return next.deviation > 5 && moved(image, next);
  });
  const moving = win.readH1Updates();
  await visit(() => click('render bundle'), 'drawIndexed');
  await visit(() => frame.src = '/app?backend=webgpu&count=128', 'executeBundles');
  await visit(() => click('force webgl'));
  await visit(() => win.location.reload());
  await visit(() => click('force webgl'), 'executeBundles');
  return {samples, before, moving, errors};
}

if (process.env.F3D_TEST_H1_SAFARI === '1') test('Safari packed H1 Inspector and native reload', async t => {
  assert.ok(packedH1 && rustPackage, 'set F3D_TEST_H1_HTML and F3D_TEST_RUNTIME_PACKAGE');
  const {runBrowser} = await import('../webgpu_renderer/offscreen_lane_validate.mjs');
  const {createServer} = await import('node:http');
  const result = Promise.withResolvers();
  const app = fs.readFileSync(packedH1, 'utf8').replace('<head>', () => `<head><script>
    (${observeH1})(); ${readH1Updates} ${readH1Runtime}
    addEventListener('error', e => parent.postMessage(e.message, location.origin));
    addEventListener('unhandledrejection', e => parent.postMessage(String(e.reason), location.origin));
    </script>`);
  const server = createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/result') {
      let body = '';
      req.setEncoding('utf8').on('data', c => body += c).on('end', () => { res.end(); result.resolve(body); });
    } else if (req.url === '/') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.end(`<!doctype html><iframe width="800" height="480"></iframe><script>
        (${safariInspector})(document.querySelector('iframe'), ${findInspectorControl}, ${captureCanvasPixels}, ${frameStats}, ${moved})
          .catch(e => ({error:String(e), stack:e.stack})).then(x => fetch('/result',{method:'POST',body:JSON.stringify(x)}));
        </script>`);
    } else if (req.url.split('?')[0] === '/app') res.writeHead(200, {'Content-Type':'text/html; charset=utf-8'}).end(app);
    else { res.statusCode = 404; res.end(); }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const url = 'http://127.0.0.1:' + server.address().port + '/';
  t.after(() => {
    server.close(); server.closeAllConnections();
    spawnSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL is "${url}")`]);
  });
  const report = JSON.parse(await runBrowser('safari', url, result.promise));
  t.diagnostic(JSON.stringify(report));
  assert.ifError(report.error);
  assert.deepEqual(report.errors, []);
  checkH1Motion(report.before, report.moving);
  assert.match(report.samples[1].search, /renderBundle=false&count=4000/);
  for (const [i, sample] of report.samples.entries()) {
    assert.ok(sample.context && sample.deviation > 5, sample.key);
    if (i >= 2) assert.equal(sample.search, '?backend=webgpu&count=128');
    await checkRuntime(i !== 3 && i !== 4, sample.runtime);
  }
});
