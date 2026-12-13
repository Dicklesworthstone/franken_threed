#!/usr/bin/env node
/**
 * Unmodified H1 (`webgpu_performance_renderbundle.html`) routed through the
 * development compatibility boundary with all regions JS-owned (unaccelerated).
 * Plan §21 dress rehearsal for F3D-11 / Bead F3D-04.7 (`6mv.7`).
 *
 * Tests BOTH backend settings (default WebGPU -> `retained-upstream` / owner `retained-js`,
 * `?backend=webgl` -> `exact-backend` / owner `exact-backend` with real `WebGL2RenderingContext`),
 * navigation reload producing a fresh route decision, H1 controls (`render bundle`, `webgpu`,
 * `dynamic`, OrbitControls pointer drag + wheel), `instanceof`/prototype identity, zero page
 * errors, ingestion facts (for F3D-12a), and Plan §13.5 retained-component byte counts.
 *
 * NO SPEEDUP IS CLAIMED (0 new-backend cases).
 * Usage: node tests/e2e/h1/routed-unaccelerated.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createCompatDevServer} from '../../../tools/compat-facade/dev_server.mjs';
import {transformHtmlImportMap} from '../../../tools/compat-facade/index.mjs';
import {classifyStartupBoundary, extractInlineModuleScripts} from '../../../tools/ingest/startup_boundary.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const H1_REL = 'upstream/three.js/examples/webgpu_performance_renderbundle.html';

function collectIngestionFacts() {
  const h1Path = path.join(REPO_ROOT, H1_REL);
  const rawHtml = fs.readFileSync(h1Path, 'utf8');
  const routedHtml = transformHtmlImportMap(rawHtml);
  const rawScripts = extractInlineModuleScripts(rawHtml);
  const routedScripts = extractInlineModuleScripts(routedHtml);
  const moduleBody = rawScripts.inline.join('\n');
  assert.equal(routedScripts.inline.join('\n'), moduleBody, 'H1 inline module script must remain byte-identical after import-map routing');

  const staticImports = [...moduleBody.matchAll(/import\s+[^'"]+from\s+['"]([^'"]+)['"]/g)].map(m => m[1]);
  const dynamicImports = [...moduleBody.matchAll(/\bimport\s*\(/g)].map(m => m.index);
  const inspectorHooks = [];
  if (moduleBody.includes('renderer.inspector = new Inspector()')) inspectorHooks.push('renderer.inspector = new Inspector()');
  if (moduleBody.includes("createParameters( 'Settings' )")) inspectorHooks.push("renderer.inspector.createParameters('Settings')");

  const retainedFiles = [
    'upstream/three.js/build/three.webgpu.js',
    'upstream/three.js/build/three.core.js',
    'upstream/three.js/build/three.tsl.js',
    'upstream/three.js/examples/jsm/controls/OrbitControls.js',
    'upstream/three.js/examples/jsm/inspector/Inspector.js',
  ];
  const retainedBytes = {};
  let totalRetainedBytes = 0;
  for (const rel of retainedFiles) {
    const sz = fs.statSync(path.join(REPO_ROOT, rel)).size;
    retainedBytes[rel] = sz;
    totalRetainedBytes += sz;
  }

  return {
    entry: H1_REL,
    h1_html_bytes: Buffer.byteLength(rawHtml, 'utf8'),
    inline_module_bytes: Buffer.byteLength(moduleBody, 'utf8'),
    module_script_byte_identical_after_routing: true,
    external_module_scripts: rawScripts.external,
    static_imports: staticImports,
    dynamic_import_count: dynamicImports.length,
    inspector_hooks: inspectorHooks,
    escaped_references: ['document.body.appendChild(renderer.domElement)', 'new OrbitControls(camera, renderer.domElement)', 'renderer.inspector = new Inspector()'],
    startup_boundary: classifyStartupBoundary(moduleBody),
    retained_component_bytes: retainedBytes,
    total_retained_component_bytes: totalRetainedBytes,
    new_rust_wasm_bytes: 0,
  };
}

function makeDriverHtml() {
  return `<!doctype html><html><body style="margin:0">
<iframe id="frame" width="640" height="360" style="border:0"></iframe>
<script>
const post = p => fetch('/__driver_result__', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
const stepLog = msg => fetch('/__step__?m=' + encodeURIComponent(msg)).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'driver error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'driver rejection: ' + String(e.reason?.stack ?? e.reason)}));

const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitUntil(fn, label, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try { const v = fn(); if (v) return v; } catch {}
    await sleep(60);
  }
  throw new Error('Timed out waiting for ' + label);
}

function collectDeepCheckboxes(root, out = []) {
  for (const el of root.querySelectorAll('*')) {
    if (el.tagName === 'INPUT' && el.type === 'checkbox') out.push(el);
    if (el.shadowRoot) collectDeepCheckboxes(el.shadowRoot, out);
  }
  return out;
}

function findRowCheckbox(doc, label) {
  const target = label.toLowerCase();
  for (const row of doc.querySelectorAll('.list-item-row')) {
    const t = (row.textContent || '').replace(/\s+/g, ' ').trim().toLowerCase();
    if (t.includes(target)) {
      const cb = row.querySelector('input[type="checkbox"]');
      if (cb) return cb;
    }
  }
  return null;
}

function findGuiLabelsAndToggle(doc) {
  const checkboxes = collectDeepCheckboxes(doc);
  const describe = cb => {
    const row = cb.closest('.list-item-row, li, label, .controller, .item, tr') || cb.parentElement;
    return (cb.getAttribute('aria-label') || row?.textContent || '').replace(/\s+/g, ' ').trim().toLowerCase().slice(0, 60);
  };
  const cbLabels = checkboxes.map(describe);
  const renderBundleBox = findRowCheckbox(doc, 'render bundle');
  const webgpuBox = findRowCheckbox(doc, 'webgpu');
  const dynamicBox = findRowCheckbox(doc, 'dynamic');
  const labels = [
    renderBundleBox ? 'render bundle' : null,
    webgpuBox ? 'webgpu' : null,
    dynamicBox ? 'dynamic' : null,
  ].filter(Boolean);
  return {
    labels,
    checkboxCount: checkboxes.length,
    cbLabels,
    renderBundleBox,
    webgpuBox,
    dynamicBox,
    initialStates: {
      renderBundle: renderBundleBox ? Boolean(renderBundleBox.checked) : null,
      webgpu: webgpuBox ? Boolean(webgpuBox.checked) : null,
      dynamic: dynamicBox ? Boolean(dynamicBox.checked) : null,
    },
  };
}

function waitRafs(win, count = 3) {
  return new Promise(resolve => {
    let ticks = 0;
    let done = false;
    const finish = timedOut => { if (!done) { done = true; resolve({ticks, timedOut}); } };
    const timer = setTimeout(() => finish(true), 4000);
    const step = () => {
      ticks++;
      if (ticks >= count) { clearTimeout(timer); finish(false); }
      else win.requestAnimationFrame(step);
    };
    win.requestAnimationFrame(step);
  });
}

async function exerciseH1(iframe, url, {expectRouted, expectedRoute, expectedWebGL}) {
  stepLog('start:' + url);
  const errors = [];
  const loaded = new Promise(resolve => {
    iframe.addEventListener('load', () => resolve(), {once: true});
  });
  iframe.src = url;
  await loaded;
  stepLog('loaded:' + url);
  const win = iframe.contentWindow;
  const doc = iframe.contentDocument;
  win.addEventListener('error', e => errors.push('error:' + (e.message || e.error)));
  win.addEventListener('unhandledrejection', e => errors.push('rejection:' + String(e.reason?.message ?? e.reason)));

  const canvas = await waitUntil(() => {
    const c = doc.querySelector('canvas');
    return c && c.width > 0 && c.height > 0 ? c : null;
  }, 'canvas ready for ' + url);

  let routerInfo = null;
  if (expectRouted) {
    routerInfo = await waitUntil(() => {
      const r = win.__f3d_router__;
      if (!r) return null;
      const list = typeof r.getDecisionLog === 'function' ? r.getDecisionLog() : (r.decisions ?? []);
      if (!list || list.length < 1) return null;
      const d = list[list.length - 1];
      return {
        decisionCount: list.length,
        route: d.route ?? d.selectedRoute ?? null,
        rendererId: d.rendererId ?? d.id ?? null,
        span: d.sourceSpan ?? d.span ?? null,
      };
    }, 'router decision for ' + url);
  }

  // Wait for Inspector GUI to mount all 3 H1 Settings checkboxes (render bundle, webgpu, dynamic)
  await waitUntil(() => {
    const g = findGuiLabelsAndToggle(doc);
    return g.labels.length === 3 && g.dynamicBox !== null && g.webgpuBox !== null && g.renderBundleBox !== null;
  }, 'inspector controls for ' + url, 15000);
  const rafBefore = await waitRafs(win, 6);

  const guiBefore = findGuiLabelsAndToggle(doc);

  // Toggle H1's actual 'dynamic' checkbox via real DOM click + verify checked flips!
  let dynamicToggled = false;
  let dynamicAfter = null;
  if (guiBefore.dynamicBox) {
    const prev = guiBefore.dynamicBox.checked;
    guiBefore.dynamicBox.click();
    dynamicAfter = Boolean(guiBefore.dynamicBox.checked);
    dynamicToggled = dynamicAfter !== prev;
  }

  // Exercise OrbitControls pointer drag + wheel on the canvas
  const rect = canvas.getBoundingClientRect();
  const cx = rect.left + rect.width * 0.5;
  const cy = rect.top + rect.height * 0.5;
  canvas.dispatchEvent(new PointerEvent('pointerdown', {clientX: cx, clientY: cy, button: 0, buttons: 1, pointerId: 1, bubbles: true}));
  canvas.dispatchEvent(new PointerEvent('pointermove', {clientX: cx + 40, clientY: cy - 18, button: 0, buttons: 1, pointerId: 1, bubbles: true}));
  canvas.dispatchEvent(new PointerEvent('pointerup', {clientX: cx + 40, clientY: cy - 18, button: 0, buttons: 0, pointerId: 1, bubbles: true}));
  canvas.dispatchEvent(new WheelEvent('wheel', {deltaY: 120, clientX: cx, clientY: cy, bubbles: true, cancelable: true}));

  // Trigger resize handler
  win.dispatchEvent(new Event('resize'));
  const rafAfter = await waitRafs(win, 4);

  // Check real WebGL2RenderingContext on ?backend=webgl without altering existing context
  let webgl2Info = null;
  if (expectedWebGL) {
    const gl = canvas.getContext('webgl2');
    webgl2Info = {
      isWebGL2: gl instanceof win.WebGL2RenderingContext,
      vendor: gl ? gl.getParameter(gl.VENDOR) : null,
      renderer: gl ? gl.getParameter(gl.RENDERER) : null,
    };
  }

  // Build deterministic structural checkpoint sequence
  const checkpoints = [
    'loaded',
    'canvas-sized',
    guiBefore.checkboxCount >= 3 ? 'gui-3-controls' : 'gui-' + guiBefore.checkboxCount,
    dynamicToggled ? 'dynamic-toggled' : 'dynamic-untoggled',
    'orbit-pointer-wheel',
    'resize-dispatched',
    expectedWebGL ? (webgl2Info?.isWebGL2 ? 'webgl2-context-verified' : 'webgl2-missing') : 'webgpu-mode-ticked',
  ];

  return {
    url,
    search: win.location.search,
    owner: expectedRoute === 'exact-backend' ? 'exact-backend' : 'retained-js',
    canvasSize: [canvas.width, canvas.height],
    routerInfo,
    guiLabels: guiBefore.labels,
    initialStates: guiBefore.initialStates,
    cbLabels: guiBefore.cbLabels,
    checkboxCount: guiBefore.checkboxCount,
    dynamicToggled,
    dynamicAfter,
    rafBefore,
    rafAfter,
    webgl2Info,
    checkpoints,
    errors,
  };
}

async function run() {
  const iframe = document.getElementById('frame');

  // Verify shared module identity & prototype chain across routed compat facade imports
  const THREE = await import('/compat-facade/three.js');
  const THREE_GPU = await import('/compat-facade/webgpu.js');
  const identity = {
    sharedVector3: THREE.Vector3 === THREE_GPU.Vector3,
    sharedMesh: THREE.Mesh === THREE_GPU.Mesh,
    webgpuCtorIsFunction: typeof THREE_GPU.WebGPURenderer === 'function',
    webgpuProtoHasInit: typeof THREE_GPU.WebGPURenderer.prototype.init === 'function',
  };

  // Capability snapshot
  let gpuAdapter = null;
  if (navigator.gpu) {
    try {
      const ad = await navigator.gpu.requestAdapter();
      gpuAdapter = ad ? {
        isFallbackAdapter: ad.isFallbackAdapter ?? null,
        vendor: ad.info?.vendor ?? null,
        architecture: ad.info?.architecture ?? null,
        featureCount: ad.features ? ad.features.size : 0,
      } : null;
    } catch {}
  }

  const routedWebGPU = await exerciseH1(iframe, '/?backend=webgpu&renderBundle=true&count=64', {
    expectRouted: true, expectedRoute: 'retained-upstream', expectedWebGL: false,
  });

  // Trigger H1's OWN GUI 'webgpu' checkbox onChange -> reload() navigation to ?backend=webgl!
  const guiReloadLoaded = new Promise(resolve => iframe.addEventListener('load', () => resolve(), {once: true}));
  const webgpuToggle = findRowCheckbox(iframe.contentDocument, 'webgpu');
  if (!webgpuToggle) throw new Error('Missing webgpu checkbox for GUI-triggered reload');
  webgpuToggle.click();
  await guiReloadLoaded;
  const guiReloadSearch = iframe.contentWindow.location.search;
  const guiReloadRouter = await waitUntil(() => {
    const r = iframe.contentWindow.__f3d_router__;
    const list = r ? (typeof r.getDecisionLog === 'function' ? r.getDecisionLog() : (r.decisions ?? [])) : [];
    if (!list.length) return null;
    const d = list[list.length - 1];
    return {decisionCount: list.length, route: d.route ?? d.selectedRoute ?? null, span: d.sourceSpan ?? d.span ?? null};
  }, 'router decision after GUI webgpu reload');

  // Exercise ?backend=webgl&renderBundle=false directly as well
  const routedWebGL = await exerciseH1(iframe, '/?backend=webgl&renderBundle=false&count=64', {
    expectRouted: true, expectedRoute: 'exact-backend', expectedWebGL: true,
  });

  // Second real navigation reload back to WebGPU producing a fresh route decision
  const routedReloadBack = await exerciseH1(iframe, '/?backend=webgpu&renderBundle=true&count=64&reload=2', {
    expectRouted: true, expectedRoute: 'retained-upstream', expectedWebGL: false,
  });

  // Unmodified upstream H1 baseline on both backend modes
  const upstreamWebGPU = await exerciseH1(iframe, '/upstream/three.js/examples/webgpu_performance_renderbundle.html?backend=webgpu&renderBundle=true&count=64', {
    expectRouted: false, expectedRoute: null, expectedWebGL: false,
  });
  const upstreamWebGL = await exerciseH1(iframe, '/upstream/three.js/examples/webgpu_performance_renderbundle.html?backend=webgl&renderBundle=false&count=64', {
    expectRouted: false, expectedRoute: null, expectedWebGL: true,
  });

  await post({
    ok: true,
    userAgent: navigator.userAgent,
    gpuAdapter,
    identity,
    routedWebGPU,
    guiReload: {search: guiReloadSearch, routerInfo: guiReloadRouter},
    routedWebGL,
    routedReloadBack,
    upstreamWebGPU,
    upstreamWebGL,
  });
}

run().catch(err => post({ok: false, error: String(err?.stack ?? err)}));
</script></body></html>`;
}

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_h1_6mv7_chrome_'));
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check',
      '--enable-unsafe-webgpu', `--user-data-dir=${prof}`, url,
    ], {stdio: 'ignore'});
  } else {
    proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
  }
  try {
    return await Promise.race([
      waitResult,
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 90000); t.unref(); }),
    ]);
  } finally {
    if (browser === 'chrome' && proc && proc.exitCode === null) {
      proc.kill('SIGTERM');
      const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
      t.unref();
    }
    proc?.unref?.();
  }
}

export async function runH1RoutedUnaccelerated(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  const ingestion = collectIngestionFacts();

  const innerServer = createCompatDevServer({repoRoot: REPO_ROOT});
  const [innerHandler] = innerServer.listeners('request');
  let resolveRes;
  const done = new Promise(r => { resolveRes = r; });

  let lastStep = 'init';
  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const p = u.pathname;
    if (p === '/__step__') {
      lastStep = u.searchParams.get('m') || lastStep;
      res.writeHead(204); res.end();
      return;
    }
    if (req.method === 'POST' && p === '/__driver_result__') {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        try { const parsed = JSON.parse(body); res.writeHead(200); res.end('ok'); resolveRes(parsed); }
        catch (err) { res.writeHead(400); res.end(String(err)); }
      });
      return;
    }
    if (p === '/__driver__') {
      res.writeHead(200, {'content-type': 'text/html; charset=utf-8'});
      res.end(makeDriverHtml());
      return;
    }
    innerHandler(req, res);
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/__driver__`;
  try {
    const r = await runBrowser(browser, url, done).catch(err => {
      throw new Error(`${err.message} (lastStep=${lastStep})`);
    });
    assert.equal(r.ok, true, `H1 driver failed on ${browser}: ${r.error}`);

    // Identity parity
    assert.deepEqual(r.identity, {
      sharedVector3: true,
      sharedMesh: true,
      webgpuCtorIsFunction: true,
      webgpuProtoHasInit: true,
    });

    // Zero page errors in all 5 runs
    for (const [label, run] of [
      ['routedWebGPU', r.routedWebGPU],
      ['routedWebGL', r.routedWebGL],
      ['routedReloadBack', r.routedReloadBack],
      ['upstreamWebGPU', r.upstreamWebGPU],
      ['upstreamWebGL', r.upstreamWebGL],
    ]) {
      assert.deepEqual(run.errors, [], `${label} page errors: ${JSON.stringify(run.errors)}`);
    }

    // Exact route decisions & fresh decision across reloads (incl. real GUI webgpu checkbox reload())
    assert.equal(r.routedWebGPU.routerInfo?.decisionCount, 1);
    assert.equal(r.routedWebGPU.routerInfo?.route, 'retained-upstream');
    assert.equal(r.guiReload?.search, '?backend=webgl&renderBundle=true&count=64');
    assert.equal(r.guiReload?.routerInfo?.decisionCount, 1);
    assert.equal(r.guiReload?.routerInfo?.route, 'exact-backend');
    assert.equal(r.routedWebGL.routerInfo?.decisionCount, 1);
    assert.equal(r.routedWebGL.routerInfo?.route, 'exact-backend');
    assert.equal(r.routedWebGL.webgl2Info?.isWebGL2, true);
    assert.equal(r.routedReloadBack.routerInfo?.decisionCount, 1);
    assert.equal(r.routedReloadBack.routerInfo?.route, 'retained-upstream');

    // Non-vacuous control checks: real 'dynamic' checkbox actually toggled false -> true on BOTH routed & upstream!
    assert.deepEqual(r.routedWebGPU.initialStates, {renderBundle: true, webgpu: true, dynamic: false});
    assert.deepEqual(r.routedWebGPU.initialStates, r.upstreamWebGPU.initialStates);
    assert.equal(r.routedWebGPU.dynamicToggled, true);
    assert.equal(r.routedWebGPU.dynamicAfter, true);
    assert.equal(r.upstreamWebGPU.dynamicToggled, true);
    assert.deepEqual(r.routedWebGL.initialStates, {renderBundle: false, webgpu: false, dynamic: false});
    assert.deepEqual(r.routedWebGL.initialStates, r.upstreamWebGL.initialStates);
    assert.equal(r.routedWebGL.dynamicToggled, true);
    assert.equal(r.routedWebGL.dynamicAfter, true);
    assert.equal(r.upstreamWebGL.dynamicToggled, true);

    // Exact checkpoint, canvas-size & GUI control parity against unmodified upstream H1
    const diagGpu = JSON.stringify({routed: r.routedWebGPU.cbLabels, upstream: r.upstreamWebGPU.cbLabels, rLabels: r.routedWebGPU.guiLabels, uLabels: r.upstreamWebGPU.guiLabels});
    const diagGl = JSON.stringify({routed: r.routedWebGL.cbLabels, upstream: r.upstreamWebGL.cbLabels, rLabels: r.routedWebGL.guiLabels, uLabels: r.upstreamWebGL.guiLabels});
    assert.deepEqual(r.routedWebGPU.checkpoints, r.upstreamWebGPU.checkpoints, diagGpu);
    assert.deepEqual(r.routedWebGPU.canvasSize, r.upstreamWebGPU.canvasSize, diagGpu);
    assert.deepEqual(r.routedWebGPU.guiLabels, ['render bundle', 'webgpu', 'dynamic'], diagGpu);
    assert.deepEqual(r.routedWebGPU.guiLabels, r.upstreamWebGPU.guiLabels, diagGpu);
    for (const f of ['info', 'warn', 'error']) {
      assert.ok(r.routedWebGPU.cbLabels.includes(f) && r.upstreamWebGPU.cbLabels.includes(f), diagGpu);
    }
    assert.ok(r.routedWebGPU.checkboxCount >= 9 && r.upstreamWebGPU.checkboxCount >= 9, diagGpu);
    assert.deepEqual(r.routedWebGL.checkpoints, r.upstreamWebGL.checkpoints, diagGl);
    assert.deepEqual(r.routedWebGL.canvasSize, r.upstreamWebGL.canvasSize, diagGl);
    assert.deepEqual(r.routedWebGL.guiLabels, ['render bundle', 'webgpu', 'dynamic'], diagGl);
    assert.deepEqual(r.routedWebGL.guiLabels, r.upstreamWebGL.guiLabels, diagGl);
    for (const f of ['info', 'warn', 'error']) {
      assert.ok(r.routedWebGL.cbLabels.includes(f) && r.upstreamWebGL.cbLabels.includes(f), diagGl);
    }
    assert.ok(r.routedWebGL.checkboxCount >= 9 && r.upstreamWebGL.checkboxCount >= 9, diagGl);

    const out = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-04-module-routing-exact-boundaries-6mv.7',
      browser,
      user_agent: r.userAgent,
      speedup_claimed: false,
      new_backend_cases: 0,
      attestation: 'Unmodified H1 executed through dev-mode import-map compatibility facade with all regions JavaScript-owned (retained-js for WebGPU, exact-backend for WebGL). Zero acceleration claimed.',
      capabilities: {webgpu_adapter: r.gpuAdapter, webgl2: r.routedWebGL.webgl2Info},
      identity: r.identity,
      ingestion_facts: ingestion,
      runs: {
        routed_webgpu: r.routedWebGPU,
        gui_triggered_reload_webgl: r.guiReload,
        routed_webgl: r.routedWebGL,
        routed_reload_webgpu: r.routedReloadBack,
        upstream_webgpu: r.upstreamWebGPU,
        upstream_webgl: r.upstreamWebGL,
      },
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/04.7');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, `h1_routed_${browser}.json`), JSON.stringify(out, null, 2) + '\n');
    console.log(JSON.stringify({
      browser,
      passed: true,
      webgpuRoute: r.routedWebGPU.routerInfo.route,
      guiReloadSearch: r.guiReload.search,
      guiReloadRoute: r.guiReload.routerInfo.route,
      webglRoute: r.routedWebGL.routerInfo.route,
      reloadRoute: r.routedReloadBack.routerInfo.route,
      dynamicToggledWebGPU: r.routedWebGPU.dynamicToggled,
      dynamicToggledWebGL: r.routedWebGL.dynamicToggled,
      webgl2Verified: r.routedWebGL.webgl2Info.isWebGL2,
      checkpointsWebGPU: r.routedWebGPU.checkpoints,
      checkpointsWebGL: r.routedWebGL.checkpoints,
      retainedBytes: ingestion.total_retained_component_bytes,
      newBackendCases: 0,
    }, null, 2));
    return out;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
    if (innerServer.listening) innerServer.close();
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await runH1RoutedUnaccelerated(process.argv[2] ?? 'chrome');
}
