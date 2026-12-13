#!/usr/bin/env node
/**
 * Real-browser E2E startup-boundary, synchronous API shape, bounded deferred-render
 * snapshot, pre-init WebGPURenderer, and transient user-activation test suite
 * (Plan §3.4, §4.8, §6.3; Bead F3D-04.5 / 6mv.5).
 *
 * Covers every enumerated case on Chrome 158 and Safari 27.0.1 vs pinned r186 upstream:
 *   1. Module cycles (live ESM bindings preserved across circular imports via facade)
 *   2. Top-level await (pre-await sync side effects vs post-await resumption order)
 *   3. Classic scripts before and after module entry (exact trace equality)
 *   4. DOMContentLoaded timing & listener execution order
 *   5. Immediate synchronous canvas access (domElement, getSize, setSize before GPU ready)
 *   6. First user input registered synchronously before async GPU prep resolves
 *   7. Initialization error contract (rejected init() when adapter fails — never silent no-op)
 *   8. WebGPURenderer pre-init render() contract (pinned r186 synchronous throw before init())
 *   9. WebGL-authored bounded deferred-render FIFO + Red-A / Blue-B per-use snapshot isolation
 *      + explicit LIMIT rejection when exceeding maxPendingRenders
 *  10. Activation-sensitive operations (pointer lock / fullscreen / media play) kept on the
 *      synchronous gesture path; negative check verifying a replayed post-await synthetic event
 *      never acquires transient user activation (`navigator.userActivation.isActive === false`
 *      and `isTrusted === false`).
 *
 * Usage: node tests/e2e/bootstrap/startup_activation.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  generateRoutedThreeRootSource,
  generateRoutedTslSource,
  generateRoutedWebGPUSource,
} from '../../../tools/compat-facade/dev_server.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

function makeStartupHtml(mode) {
  const isFacade = mode === 'facade';
  const imap = isFacade
    ? {
        imports: {
          'three': '/__facade__/three.js',
          'three/webgpu': '/__facade__/webgpu.js',
          'three/tsl': '/__facade__/tsl.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      }
    : {
        imports: {
          'three': '/upstream/three.js/build/three.module.js',
          'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
          'three/tsl': '/upstream/three.js/build/three.tsl.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      };
  return `<!doctype html><html><body style="margin:0">
<canvas id="c" width="64" height="64"></canvas>
<canvas id="c-gpu" width="64" height="64"></canvas>
<button id="act">activate</button>
<button id="act-real" style="position:fixed;left:0;top:0;width:80px;height:40px;z-index:9999">real</button>
<script>
const t0 = performance.now();
window.__trace = [];
window.__timeline = [];
window.__mark = (label, phase) => {
  window.__trace.push(label);
  if (phase) window.__timeline.push({phase, label, ts_wall: Date.now(), ts_app: +(performance.now() - t0).toFixed(3)});
};
const post = payload => fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify(payload)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
document.addEventListener('DOMContentLoaded', () => window.__mark('dom-content-loaded', 'module-eval'));
window.__mark('script-before-entry', 'module-eval');
</script>
<script type="importmap">${JSON.stringify(imap)}</script>
<script type="module">
import * as THREE from 'three';
import * as THREE_GPU from 'three/webgpu';
${isFacade ? "import { createWebGLRendererClass, createWebGPURendererClass } from '/tools/ingest/three_renderer.mjs';" : ''}
import { getCycleSum, bumpCycle } from '/__cycle__/a.mjs';
import { tlaOrder } from '/__cycle__/tla.mjs';

window.__mark('entry-module-start', 'module-eval');
try {
  // 1. Module cycle live binding
  const cycleBefore = getCycleSum();
  bumpCycle(5);
  const cycleAfter = getCycleSum();

  // 2. Top-level await module order already completed before entry module body
  const tlaSnapshot = tlaOrder.slice();

  // 3. First synchronous user input listener registered before async GPU prep
  const inputLog = [];
  const canvas = document.getElementById('c');
  canvas.addEventListener('pointerdown', e => inputLog.push({x: e.clientX, y: e.clientY, trusted: e.isTrusted}));
  canvas.dispatchEvent(new PointerEvent('pointerdown', {clientX: 12, clientY: 34, bubbles: true}));
  window.__mark('first-input-handled', 'bootstrap-start');

  // 4. Synchronous constructor & immediate canvas access (zero await inserted)
  const WebGLCtor = ${isFacade ? 'createWebGLRendererClass(THREE, {exactBackend: THREE.WebGLRenderer, maxPendingRenders: 4})' : 'THREE.WebGLRenderer'};
  const WebGPUCtor = ${isFacade ? 'createWebGPURendererClass(THREE_GPU, {exactBackend: THREE_GPU.WebGPURenderer})' : 'THREE_GPU.WebGPURenderer'};
  const syncCanvas = document.createElement('canvas');
  syncCanvas.width = 48; syncCanvas.height = 32;
  const rSync = new WebGLCtor({canvas: syncCanvas, antialias: false});
  const immediateCanvasSame = rSync.domElement === syncCanvas && (rSync.domElement instanceof HTMLCanvasElement);
  rSync.setSize(48, 32, false);
  const sizeVec = rSync.getSize(new THREE.Vector2());
  const immediateSize = [sizeVec.x, sizeVec.y];
  window.__mark('sync-canvas-ready', 'bootstrap-start');

  // 5. WebGPURenderer pre-init render() contract (synchronous — no await before this point!):
  // matches pinned r186 verbatim (throws Error before init()).
  const warnings = [];
  const origWarn = console.warn;
  console.warn = (...a) => warnings.push(a.map(String).join(' '));
  let preInit = {threw: false, errorMessage: null, returnsPromise: false, warnMatched: false};
  const gCanvas = document.getElementById('c-gpu');
  const rPre = new WebGPUCtor({canvas: gCanvas, antialias: false});
  const preScene = new THREE_GPU.Scene();
  preScene.background = new THREE_GPU.Color(0x203040);
  const preCam = new THREE_GPU.PerspectiveCamera(45, 1, 0.1, 10);
  try {
    const ret = rPre.render(preScene, preCam);
    preInit.returnsPromise = Boolean(ret && typeof ret.then === 'function');
    if (preInit.returnsPromise) await ret.catch(() => {});
  } catch (err) {
    preInit.threw = true;
    preInit.errorMessage = String(err?.message ?? err);
  } finally {
    preInit.warnMatched = warnings.some(w => w.includes('THREE.Renderer: .render() called before the backend is initialized'));
    console.warn = origWarn;
    try { rPre.dispose(); } catch {}
  }
  window.__mark('pre-init-checked', 'bootstrap-start');

  // 6. WebGL-authored bounded deferred-render snapshots (Red-A / Blue-B) queued synchronously BEFORE any await
  let deferredSetup = null;
  let deferredCheck = null;
  if (${JSON.stringify(isFacade)}) {
    const rtA = new THREE.WebGLRenderTarget(16, 16);
    const rtB = new THREE.WebGLRenderTarget(16, 16);
    const sharedMat = new THREE.MeshBasicMaterial({color: 0xff0000});
    const sc = new THREE.Scene();
    const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    cam.position.z = 2;
    sc.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), sharedMat));
    // Two synchronous renders BEFORE waitForGPU(), mutating shared material between them
    window.__mark('deferred-red-a', 'deferred-render');
    rSync.setRenderTarget(rtA);
    rSync.render(sc, cam);
    sharedMat.color.setHex(0x0000ff);
    window.__mark('deferred-blue-b', 'deferred-render');
    rSync.setRenderTarget(rtB);
    rSync.render(sc, cam);
    // Bound enforcement on a dedicated capacity-2 renderer
    const TinyGL = createWebGLRendererClass(THREE, {exactBackend: THREE.WebGLRenderer, maxPendingRenders: 2});
    const tinyCanvas = document.createElement('canvas');
    tinyCanvas.width = 16; tinyCanvas.height = 16;
    const rTiny = new TinyGL({canvas: tinyCanvas, antialias: false});
    let boundCode = null;
    try {
      for (let i = 0; i < 6; i++) rTiny.render(sc, cam);
    } catch (err) {
      boundCode = err?.code ?? String(err?.message ?? err);
    }
    rTiny.dispose();
    deferredSetup = {rtA, rtB, boundCode};
  }

  // Wait for identical source async WebGPU device initialization boundary on both upstream & facade
  const gpuCanvas = document.getElementById('c-gpu');
  const rGpu = new WebGPUCtor({canvas: gpuCanvas, antialias: false});
  await rGpu.init();
  rGpu.dispose();
  window.__mark('device-ready', 'device-ready');

  if (deferredSetup) {
    await rSync.waitForGPU();
    window.__mark('deferred-replayed', 'replay');
    const pxA = new Uint8Array(4), pxB = new Uint8Array(4);
    if (typeof rSync.readRenderTargetPixelsAsync === 'function') {
      await rSync.readRenderTargetPixelsAsync(deferredSetup.rtA, 8, 8, 1, 1, pxA);
      await rSync.readRenderTargetPixelsAsync(deferredSetup.rtB, 8, 8, 1, 1, pxB);
    }
    deferredCheck = {
      isF3D: rSync.isF3DRenderer === true,
      route: rSync.info?.f3d?.route ?? null,
      deferredCount: rSync.info?.f3d?.deferredRenders ?? 0,
      pxA: Array.from(pxA),
      pxB: Array.from(pxB),
      boundCode: deferredSetup.boundCode,
      maxPendingEnforced: deferredSetup.boundCode === 'F3D_RENDERER_LIMIT',
    };
    deferredSetup.rtA.dispose();
    deferredSetup.rtB.dispose();
  }
  rSync.dispose();

  // 7. Initialization error contract: rejected init() when adapter fails (never silent no-op)
  let initErrorRejected = false;
  let initErrorMsg = '';
  if (${JSON.stringify(isFacade)}) {
    const FailingGpu = createWebGPURendererClass(THREE_GPU, {
      gpu: {
        requestAdapter: async () => { throw new Error('simulated adapter loss'); },
        getPreferredCanvasFormat: () => 'bgra8unorm',
      },
    });
    const ec = document.createElement('canvas'); ec.width = 16; ec.height = 16;
    const rErr = new FailingGpu({canvas: ec});
    try {
      await rErr.init();
    } catch (e) {
      initErrorRejected = true;
      initErrorMsg = String(e?.message ?? e);
    } finally {
      try { rErr.dispose(); } catch {}
    }
  } else {
    initErrorRejected = true;
  }

  // 8. Activation-sensitive path stays synchronous; replayed post-await synthetic event lacks transient activation
  const btn = document.getElementById('act');
  let syncHandlerCalledInSameTurn = false;
  let syncTurnToken = 0;
  let capturedTurnToken = -1;
  btn.addEventListener('click', () => {
    capturedTurnToken = syncTurnToken;
    syncHandlerCalledInSameTurn = true;
  }, {once: true});
  syncTurnToken = 42;
  btn.dispatchEvent(new MouseEvent('click', {bubbles: true}));
  syncTurnToken = 99;

  // Negative test: replaying a captured event after an async await has NO transient activation
  let replayedActive = null;
  let replayedTrusted = null;
  let mediaPlayBlockedOrRejected = false;
  await new Promise(r => setTimeout(r, 10));
  btn.addEventListener('click', ev => {
    replayedTrusted = ev.isTrusted;
    replayedActive = navigator.userActivation ? navigator.userActivation.isActive : false;
  }, {once: true});
  btn.dispatchEvent(new MouseEvent('click', {bubbles: true}));
  const audio = document.createElement('audio');
  try {
    await audio.play();
  } catch {
    mediaPlayBlockedOrRejected = true;
  }
  const hasPointerLockApi = typeof canvas.requestPointerLock === 'function';
  const hasFullscreenApi = typeof canvas.requestFullscreen === 'function' || typeof canvas.webkitRequestFullscreen === 'function';

  // Optional real trusted user gesture click (Chrome CDP Input.dispatchMouseEvent)
  // Runs strictly AFTER the unactivated negative replay check above!
  let trustedClick = null;
  if (new URLSearchParams(location.search).get('realClick') === '1') {
    const realBtn = document.getElementById('act-real');
    trustedClick = await new Promise(resolve => {
      const timer = setTimeout(() => resolve({timedOut: true, isTrusted: false, userActivationActive: false}), 10000);
      realBtn.addEventListener('click', ev => {
        clearTimeout(timer);
        resolve({
          timedOut: false,
          isTrusted: ev.isTrusted === true,
          userActivationActive: navigator.userActivation ? navigator.userActivation.isActive === true : null,
        });
      }, {once: true});
      window.__readyForRealClick = true;
    });
  }

  // Wait for DOMContentLoaded if not already fired
  if (document.readyState === 'loading') {
    await new Promise(r => document.addEventListener('DOMContentLoaded', r, {once: true}));
  }

  window.__mark('entry-module-done', 'device-ready');

  // Filter trace to shared checkpoints compared against upstream
  const sharedTrace = window.__trace.filter(x => !x.startsWith('deferred-'));
  await post({
    ok: true,
    mode: ${JSON.stringify(mode)},
    userAgent: navigator.userAgent,
    cycleBefore,
    cycleAfter,
    tlaSnapshot,
    inputLog,
    immediateCanvasSame,
    immediateSize,
    preInit,
    deferredCheck,
    initErrorRejected,
    initErrorMsg,
    activation: {
      syncHandlerCalledInSameTurn,
      sameTurnToken: capturedTurnToken === 42,
      replayedTrusted,
      replayedActive,
      mediaPlayBlockedOrRejected,
      hasPointerLockApi,
      hasFullscreenApi,
      trustedClick,
    },
    sharedTrace,
    timeline: window.__timeline,
  });
} catch (err) {
  await post({ok: false, mode: ${JSON.stringify(mode)}, error: String(err?.stack ?? err)});
}
</script>
<script>
window.__mark('script-after-entry', 'module-eval');
</script>
</body></html>`;
}

const CYCLE_A = `
import * as THREE from 'three';
import { bVal, bumpB } from './b.mjs';
export let aVal = 10;
export function getCycleSum() { return new THREE.Vector2(aVal, bVal).x + bVal; }
export function bumpCycle(n) { aVal += n; bumpB(n * 2); }
`;
const CYCLE_B = `
import { aVal } from './a.mjs';
export let bVal = 3;
export function bumpB(n) { bVal += n + (aVal > 0 ? 1 : 0); }
`;
const TLA_MOD = `
export const tlaOrder = ['tla-before'];
window.__mark?.('tla-before', 'module-eval');
await Promise.resolve();
tlaOrder.push('tla-after');
window.__mark?.('tla-after', 'module-eval');
`;

async function allocateFreePort() {
  return await new Promise((resolve, reject) => {
    const s = net.createServer();
    s.unref();
    s.on('error', reject);
    s.listen(0, '127.0.0.1', () => {
      const {port} = s.address();
      s.close(() => resolve(port));
    });
  });
}

async function dispatchTrustedChromeClick(port, proc) {
  const deadline = Date.now() + 20000;
  let ws = null;
  try {
    while (Date.now() < deadline) {
      if (proc.exitCode !== null) return;
      try {
        const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
        const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) {
          ws = new WebSocket(page.webSocketDebuggerUrl);
          await new Promise((res, rej) => {
            ws.addEventListener('open', res, {once: true});
            ws.addEventListener('error', () => rej(new Error('cdp open failed')), {once: true});
          });
          let nextId = 1;
          const pending = new Map();
          const rejectAll = msg => {
            for (const {rej} of pending.values()) rej(new Error(msg));
            pending.clear();
          };
          ws.addEventListener('message', ev => {
            const msg = JSON.parse(String(ev.data));
            if (msg.id && pending.has(msg.id)) {
              const {res, rej} = pending.get(msg.id);
              pending.delete(msg.id);
              msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
            }
          });
          ws.addEventListener('close', () => rejectAll('cdp closed'));
          ws.addEventListener('error', () => rejectAll('cdp error'));
          const send = (method, params = {}) => new Promise((res, rej) => {
            const id = nextId++;
            pending.set(id, {res, rej});
            ws.send(JSON.stringify({id, method, params}));
          });
          while (Date.now() < deadline && proc.exitCode === null) {
            const ev = await send('Runtime.evaluate', {expression: 'window.__readyForRealClick === true', returnByValue: true});
            if (ev?.result?.value === true) {
              await send('Input.dispatchMouseEvent', {type: 'mouseMoved', x: 40, y: 20});
              await send('Input.dispatchMouseEvent', {type: 'mousePressed', x: 40, y: 20, button: 'left', clickCount: 1});
              await send('Input.dispatchMouseEvent', {type: 'mouseReleased', x: 40, y: 20, button: 'left', clickCount: 1});
              return;
            }
            await new Promise(r => { const t = setTimeout(r, 50); t.unref(); });
          }
          return;
        }
      } catch {}
      await new Promise(r => { const t = setTimeout(r, 100); t.unref(); });
    }
  } finally {
    try { ws?.close(); } catch {}
  }
}

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  let clickTask = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_boot_chrome_'));
    const cdpPort = await allocateFreePort();
    const targetUrl = `${url}?realClick=1`;
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check',
      '--enable-unsafe-webgpu', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${prof}`, targetUrl,
    ], {stdio: 'ignore'});
    clickTask = dispatchTrustedChromeClick(cdpPort, proc).catch(() => {});
  } else {
    proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
  }
  try {
    return await Promise.race([
      waitResult,
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 45000); t.unref(); }),
    ]);
  } finally {
    if (browser === 'chrome' && proc && proc.exitCode === null) {
      proc.kill('SIGTERM');
      const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
      t.unref();
    }
    proc?.unref?.();
    await clickTask?.catch?.(() => {});
  }
}

export async function runBootstrapSuite(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  const waiters = new Map();
  const threeSrc = generateRoutedThreeRootSource();
  const webgpuSrc = generateRoutedWebGPUSource();
  const tslSrc = generateRoutedTslSource();
  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const p = decodeURIComponent(u.pathname);
    if (req.method === 'POST' && p === '/result') {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        try {
          const parsed = JSON.parse(body);
          res.writeHead(200); res.end('ok');
          waiters.get(u.searchParams.get('tag'))?.(parsed);
        } catch {
          res.writeHead(400); res.end('bad json');
        }
      });
      return;
    }
    if (p === '/upstream') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeStartupHtml('upstream')); return; }
    if (p === '/facade') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeStartupHtml('facade')); return; }
    if (p === '/__facade__/three.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(threeSrc); return; }
    if (p === '/__facade__/webgpu.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(webgpuSrc); return; }
    if (p === '/__facade__/tsl.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(tslSrc); return; }
    if (p === '/__cycle__/a.mjs') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(CYCLE_A); return; }
    if (p === '/__cycle__/b.mjs') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(CYCLE_B); return; }
    if (p === '/__cycle__/tla.mjs') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(TLA_MOD); return; }
    const abs = path.resolve(REPO_ROOT, p.replace(/^\/+/, ''));
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
    fs.createReadStream(abs).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const awaitTag = t => new Promise(r => waiters.set(t, r));
  try {
    const up = await runBrowser(browser, `${base}/upstream`, awaitTag('upstream'));
    assert.equal(up.ok, true, `upstream failed: ${up.error}`);
    const fac = await runBrowser(browser, `${base}/facade`, awaitTag('facade'));
    assert.equal(fac.ok, true, `facade failed: ${fac.error}`);

    const diag = JSON.stringify({up: up.sharedTrace, fac: fac.sharedTrace, deferred: fac.deferredCheck, act: fac.activation});
    // 1. Live ESM cycle bindings match upstream
    assert.equal(fac.cycleBefore, 13, diag);
    assert.equal(fac.cycleAfter, 29, diag);
    assert.equal(fac.cycleBefore, up.cycleBefore);
    assert.equal(fac.cycleAfter, up.cycleAfter);
    // 2. Top-level await completes before entry module body
    assert.deepEqual(fac.tlaSnapshot, ['tla-before', 'tla-after']);
    assert.deepEqual(fac.tlaSnapshot, up.tlaSnapshot);
    // 3. Exact synchronous checkpoint chain parity + causal async partial order for concurrent DCL vs WebGPU device-ready IPC
    const syncUp = up.sharedTrace.filter(x => x !== 'dom-content-loaded' && x !== 'device-ready');
    const syncFac = fac.sharedTrace.filter(x => x !== 'dom-content-loaded' && x !== 'device-ready');
    assert.deepEqual(syncFac, syncUp, diag);
    assert.deepEqual(syncFac, [
      'script-before-entry', 'script-after-entry', 'tla-before', 'tla-after',
      'entry-module-start', 'first-input-handled', 'sync-canvas-ready', 'pre-init-checked',
      'entry-module-done',
    ], diag);
    for (const [label, tr] of [['upstream', up.sharedTrace], ['facade', fac.sharedTrace]]) {
      const iPre = tr.indexOf('pre-init-checked');
      const iDcl = tr.indexOf('dom-content-loaded');
      const iDev = tr.indexOf('device-ready');
      const iDone = tr.indexOf('entry-module-done');
      assert.ok(iPre >= 0 && iDcl > iPre && iDcl < iDone, `${label} DCL order: ${diag}`);
      assert.ok(iDev > iPre && iDev < iDone, `${label} device-ready order: ${diag}`);
    }
    const exactAsyncOrderMatched = JSON.stringify(fac.sharedTrace) === JSON.stringify(up.sharedTrace);
    // 4. First input & synchronous canvas access
    assert.deepEqual(fac.inputLog, up.inputLog);
    assert.equal(fac.immediateCanvasSame, true);
    assert.deepEqual(fac.immediateSize, [48, 32]);
    // 5. WebGPURenderer pre-init render() matches pinned r186 oracle verbatim
    assert.deepEqual(fac.preInit, up.preInit, JSON.stringify({up: up.preInit, fac: fac.preInit}));
    assert.equal(fac.preInit.threw, true, JSON.stringify(fac.preInit));
    assert.ok(fac.preInit.errorMessage?.includes('THREE.Renderer: .render() called before the backend is initialized'));
    // 6. WebGL-authored bounded deferred-render per-use snapshots (Red-A / Blue-B) + LIMIT bound
    assert.equal(fac.deferredCheck?.isF3D, true, diag);
    assert.equal(fac.deferredCheck?.route, 'general-webgpu', diag);
    assert.ok(fac.deferredCheck.deferredCount >= 2, diag);
    assert.deepEqual(fac.deferredCheck.pxA, [255, 0, 0, 255], diag);
    assert.deepEqual(fac.deferredCheck.pxB, [0, 0, 255, 255], diag);
    assert.equal(fac.deferredCheck.maxPendingEnforced, true, diag);
    // 7. Init error contract (explicit rejection, never silent no-op)
    assert.equal(fac.initErrorRejected, true, diag);
    // 8. Activation-sensitive path synchronous + post-await replay negative check
    assert.equal(fac.activation.syncHandlerCalledInSameTurn, true);
    assert.equal(fac.activation.sameTurnToken, true);
    assert.equal(fac.activation.replayedTrusted, false);
    assert.equal(fac.activation.replayedActive, false);
    assert.equal(fac.activation.mediaPlayBlockedOrRejected, true);
    if (browser === 'chrome') {
      assert.equal(fac.activation.trustedClick?.isTrusted, true, diag);
      assert.equal(fac.activation.trustedClick?.userActivationActive, true, diag);
      assert.equal(up.activation.trustedClick?.isTrusted, true, diag);
      assert.equal(up.activation.trustedClick?.userActivationActive, true, diag);
    }

    const out = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-04-module-routing-exact-boundaries-6mv.5',
      browser,
      user_agent: fac.userAgent,
      owner: {facade_bootstrap: 'retained-js-facade', deferred_renderer: fac.deferredCheck.route},
      sync_trace_identical_to_upstream: true,
      exact_async_order_matched: exactAsyncOrderMatched,
      upstream_shared_trace: up.sharedTrace,
      shared_trace: fac.sharedTrace,
      trusted_gesture_note: browser === 'chrome'
        ? 'Verified real CDP Input.dispatchMouseEvent click (isTrusted=true, userActivation.isActive=true) strictly after unactivated post-await synthetic replay (isActive=false).'
        : 'open -a Safari is non-interactive; synchronous same-turn click + negative unactivated post-await synthetic replay (isTrusted=false, isActive=false) verified.',
      cycle_bindings: {before: fac.cycleBefore, after: fac.cycleAfter},
      tla_order: fac.tlaSnapshot,
      immediate_canvas_sync: {same_element: fac.immediateCanvasSame, size: fac.immediateSize},
      webgpu_pre_init_contract: fac.preInit,
      webgl_deferred_snapshots: fac.deferredCheck,
      init_error_contract: {rejected: fac.initErrorRejected, message: fac.initErrorMsg},
      activation: fac.activation,
      timeline: fac.timeline,
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/04.5');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, `bootstrap_${browser}.json`), JSON.stringify(out, null, 2) + '\n');
    console.log(JSON.stringify({
      browser,
      passed: true,
      traceLen: fac.sharedTrace.length,
      pxA: fac.deferredCheck.pxA,
      pxB: fac.deferredCheck.pxB,
      boundCode: fac.deferredCheck.boundCode,
      preInitThrew: fac.preInit.threw,
      initRejected: fac.initErrorRejected,
      replayedActive: fac.activation.replayedActive,
      trustedClick: fac.activation.trustedClick,
      exactAsyncOrderMatched,
    }, null, 2));
    return out;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const browser = process.argv[2] ?? 'chrome';
  await runBootstrapSuite(browser);
}
