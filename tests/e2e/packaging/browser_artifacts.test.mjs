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

async function checkRuntime(webgpu) {
  const expectsCore = webgpu && !!rustPackage;
  const observed = await chrome.evaluate(`(() => {
    const renderer = window.observedRenderer;
    const loads = performance.getEntriesByType('resource').filter(e =>
      new URL(e.name).pathname.endsWith('/f3d_runtime_bg.wasm')).length;
    const runtime = [...window.observedCores][0]?.exports;
    return {routed: !!renderer.isF3DRenderer, core: renderer.info.f3d?.rustCore, loads, instances: window.observedCores.size,
      hasDeviceTask: typeof runtime?.f3d_request_device === 'function',
      preparation: renderer.info.f3d?.devicePreparation, turns: runtime?.pump_turns?.()};
  })()`);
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

// Read the native canvas after the application's own animation callback.
async function frame(step, backend = 'webgpu', ready = () => true) {
  const image = await waitFor(step, `new Promise(resolve => requestAnimationFrame(resolve)).then(() => {
    const canvas = document.querySelector('canvas');
    if (!canvas) return null;
    const {data} = (${captureCanvasPixels.toString()})(canvas);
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
    if (rustExports.has('f3d_update_automatic_transforms')) {
      const automatic = frame => frame.roots.reduce((n, r) => n + (r.rustAutomaticObjects ?? 0), 0);
      assert.ok(automatic(moving) - automatic(before) >= 4000, 'dynamic H1 must publish the compact Rust subtree');
    }
    assert.ok(moving.roots.some(r => r.implementationOwner === 'rust-wasm-f3d-scene'));
    // Each source update requests exactly one upload after both generated
    // loops. Neither a rendered frame nor a Rust allocation proves they ran.
    const updatesRun = moving.version - before.version;
    assert.equal(moving.rotations.objects - before.rotations.objects, 4000 * updatesRun);
    assert.equal(moving.matrices.instances - before.matrices.instances, 10 * updatesRun);
    for (const loop of ['rotations', 'matrices']) {
      assert.ok(moving[loop].wasmCalls > before[loop].wasmCalls);
      assert.equal(moving[loop].fallbackCalls, before[loop].fallbackCalls);
    }
  }
  await frame('moving bundle scene', 'webgpu', next =>
    next.samples.filter((x, i) => Math.abs(x - first.samples[i]) > 10).length > first.samples.length * 0.05);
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
