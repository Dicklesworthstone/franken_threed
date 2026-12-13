#!/usr/bin/env node
/**
 * Real-browser E2E smoke & trace-equivalence test for H1–H8 controls through
 * the FrankenThreeD compatibility facade (Plan §4.6, §5.12; Bead F3D-21a.2 / ff1.2).
 *
 * Covers the exact control addons declared in benchmarks/headline.toml:
 *   - OrbitControls (H1, H2, H7, H8): pointer drag + capture, wheel zoom, key pan, start/change/end order
 *   - FirstPersonControls (H4): mousemove/keydown/keyup camera orientation & motion
 *   - GUI (lil-gui.module.min.js; H2, H3, H5): real DOM controller input/change events
 *   - Boundary check: new-backend WebGPURenderer (`general-webgpu`) observes OrbitControls camera writes
 *
 * Usage: node tests/e2e/controls/corpus.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildFacadeModuleMap, generateFacadeModule} from '../../../tools/compat-facade/index.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
};

const FACADE_KEYS = [
  '.',
  './webgpu',
  './tsl',
  './addons/controls/OrbitControls.js',
  './addons/controls/FirstPersonControls.js',
  './addons/libs/lil-gui.module.min.js',
];

function buildInMemoryFacade() {
  const {map} = buildFacadeModuleMap({
    reconcileJsonPath: path.join(REPO_ROOT, 'evidence/01.1/reconcile.json'),
    packageDir: path.join(REPO_ROOT, 'upstream/three.js'),
  });
  const routes = new Map();
  for (const item of map.values()) {
    if (item.moduleType !== 'esm' || !FACADE_KEYS.includes(item.exportKey)) continue;
    const sub = item.exportKey === '.' ? 'index.js'
      : path.extname(item.exportKey) ? item.exportKey.replace(/^\.\//, '')
      : item.exportKey.replace(/^\.\//, '') + '.js';
    const retainedUrl = '/' + path.relative(REPO_ROOT, item.retainedAbsolutePath).split(path.sep).join('/');
    routes.set('/__facade__/' + sub, generateFacadeModule(item, item.exportSurface, {retainedSpecifier: retainedUrl}));
  }
  return routes;
}

function makeHtml(mode) {
  const isFacade = mode === 'facade';
  const imap = isFacade
    ? {imports: {'three': '/__facade__/index.js', 'three/webgpu': '/__facade__/webgpu.js', 'three/tsl': '/__facade__/tsl.js', 'three/addons/': '/__facade__/addons/'}}
    : {imports: {'three': '/upstream/three.js/build/three.module.js', 'three/webgpu': '/upstream/three.js/build/three.webgpu.js', 'three/tsl': '/upstream/three.js/build/three.tsl.js', 'three/addons/': '/upstream/three.js/examples/jsm/'}};
  return `<!doctype html><html><body style="margin:0">
<canvas id="c" width="320" height="240" tabindex="0" style="width:320px;height:240px;display:block"></canvas>
<script>
window.addEventListener('error', e => fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify({ok: false, error: 'window.error: ' + (e.message || e.error)})}).catch(() => {}));
window.addEventListener('unhandledrejection', e => fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)})}).catch(() => {}));
</script>
<script type="importmap">${JSON.stringify(imap)}</script>
<script type="module">
try {
  const THREE = await import('three');
  const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
  const { FirstPersonControls } = await import('three/addons/controls/FirstPersonControls.js');
  const { GUI } = await import('three/addons/libs/lil-gui.module.min.js');

  const q = n => Math.round(n * 1e6) / 1e6;
  const vec = v => [q(v.x), q(v.y), q(v.z)];
  const canvas = document.getElementById('c');
  const captureLog = [];
  const origSet = canvas.setPointerCapture?.bind(canvas);
  const origRel = canvas.releasePointerCapture?.bind(canvas);
  canvas.setPointerCapture = (id) => { captureLog.push(['set', id]); try { origSet?.(id); } catch {} };
  canvas.releasePointerCapture = (id) => { captureLog.push(['release', id]); try { origRel?.(id); } catch {} };

  // 1. OrbitControls: real pointer drag + wheel zoom + keyboard pan + focus
  const cam1 = new THREE.PerspectiveCamera(45, 320 / 240, 0.1, 100);
  cam1.position.set(0, 2, 5);
  const orbit = new OrbitControls(cam1, canvas);
  orbit.listenToKeyEvents(canvas);
  orbit.enableDamping = false;
  const orbitEvents = [];
  const orbitTrace = [];
  for (const name of ['start', 'change', 'end']) orbit.addEventListener(name, () => orbitEvents.push(name));

  canvas.focus();
  const snapOrbit = frame => orbitTrace.push({ frame, pos: vec(cam1.position), target: vec(orbit.target), events: orbitEvents.length });
  snapOrbit(0);
  canvas.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 160, clientY: 120, bubbles: true }));
  canvas.dispatchEvent(new PointerEvent('pointermove', { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 210, clientY: 95, bubbles: true }));
  orbit.update(); snapOrbit(1);
  canvas.dispatchEvent(new PointerEvent('pointerup', { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 210, clientY: 95, bubbles: true }));
  canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: -120, deltaMode: 0, bubbles: true, cancelable: true }));
  orbit.update(); snapOrbit(2);
  canvas.dispatchEvent(new KeyboardEvent('keydown', { code: 'ArrowRight', key: 'ArrowRight', bubbles: true, cancelable: true }));
  orbit.update(); snapOrbit(3);
  orbit.dispose();

  // 2. FirstPersonControls (H4): pointer + keyboard step
  const cam2 = new THREE.PerspectiveCamera(50, 320 / 240, 0.1, 100);
  cam2.position.set(0, 1, 10);
  const fp = new FirstPersonControls(cam2, canvas);
  fp.movementSpeed = 10; fp.lookSpeed = 0.2; fp.handleResize();
  canvas.dispatchEvent(new PointerEvent('pointermove', { clientX: 220, clientY: 110, bubbles: true }));
  window.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyW', key: 'w', bubbles: true }));
  fp.update(0.1);
  const fpStep1 = { pos: vec(cam2.position), quat: [q(cam2.quaternion.x), q(cam2.quaternion.y), q(cam2.quaternion.z), q(cam2.quaternion.w)] };
  window.dispatchEvent(new KeyboardEvent('keyup', { code: 'KeyW', key: 'w', bubbles: true }));
  fp.update(0.1);
  const fpStep2 = { pos: vec(cam2.position), quat: [q(cam2.quaternion.x), q(cam2.quaternion.y), q(cam2.quaternion.z), q(cam2.quaternion.w)] };
  fp.dispose();

  // 3. lil-gui real DOM control surface (H2/H3)
  const params = { isolation: 80, speed: 1.0 };
  const guiLog = [];
  const gui = new GUI({ autoPlace: true });
  const ctrl = gui.add(params, 'isolation', 10, 300, 1).onChange(v => guiLog.push(v));
  const numInput = ctrl.$input;
  numInput.value = '140';
  numInput.dispatchEvent(new Event('input', { bubbles: true }));
  numInput.dispatchEvent(new Event('change', { bubbles: true }));
  const guiState = { isolation: params.isolation, guiLog, isDomElement: gui.domElement instanceof HTMLElement };
  gui.destroy();

  // 4. Optional live WebGPU renderer camera-boundary observation on facade page
  let gpuBoundary = null;
  if (${JSON.stringify(isFacade)} && navigator.gpu) {
    const adapter = await navigator.gpu.requestAdapter();
    if (adapter) {
      const THREE_GPU = await import('three/webgpu');
      const { createWebGPURendererClass } = await import('/tools/ingest/three_renderer.mjs');
      const F3DWebGPURenderer = createWebGPURendererClass(THREE_GPU, { exactBackend: THREE_GPU.WebGPURenderer });
      const rCanvas = document.createElement('canvas'); rCanvas.width = 160; rCanvas.height = 120; document.body.appendChild(rCanvas);
      const r = new F3DWebGPURenderer({ canvas: rCanvas, antialias: false });
      r.setSize(160, 120, false); await r.init();
      const sc = new THREE_GPU.Scene(); sc.background = new THREE_GPU.Color(0x111820);
      sc.add(new THREE_GPU.Mesh(new THREE_GPU.BoxGeometry(1, 1, 1), new THREE_GPU.MeshBasicMaterial({ color: 0x33cc99 })));
      const gCam = new THREE_GPU.PerspectiveCamera(45, 160 / 120, 0.1, 50); gCam.position.set(0, 0, 5);
      const gOrbit = new OrbitControls(gCam, rCanvas);
      const before = vec(gCam.position);
      r.render(sc, gCam); await r.waitForGPU();
      rCanvas.dispatchEvent(new WheelEvent('wheel', { deltaY: -240, deltaMode: 0, bubbles: true, cancelable: true }));
      gOrbit.update();
      const after = vec(gCam.position);
      r.render(sc, gCam); await r.waitForGPU();
      gpuBoundary = { isF3D: r.isF3DRenderer === true, route: r.info?.f3d?.route ?? null, presentedRenders: r.info?.f3d?.presentedRenders ?? 0, moved: before[2] !== after[2], before, after };
      gOrbit.dispose(); r.dispose();
    }
  }

  const identity = {
    orbitExtendsControls: Object.getPrototypeOf(OrbitControls.prototype) === THREE.Controls.prototype,
    fpExtendsControls: Object.getPrototypeOf(FirstPersonControls.prototype) === THREE.Controls.prototype,
  };
  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ ok: true, mode: ${JSON.stringify(mode)}, userAgent: navigator.userAgent, identity, captureLog, orbitEvents, orbitTrace, fpStep1, fpStep2, guiState, gpuBoundary }),
  });
} catch (err) {
  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ ok: false, mode: ${JSON.stringify(mode)}, error: String(err?.stack ?? err) }),
  });
}
</script></body></html>`;
}

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_ctrl_chrome_'));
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
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 45000); t.unref(); }),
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

export async function runControlsCorpus(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  const facadeRoutes = buildInMemoryFacade();
  const waiters = new Map();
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
    if (p === '/upstream') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeHtml('upstream')); return; }
    if (p === '/facade') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeHtml('facade')); return; }
    if (facadeRoutes.has(p)) { res.writeHead(200, {'content-type': MIME['.js']}); res.end(facadeRoutes.get(p)); return; }
    const abs = path.resolve(REPO_ROOT, p.replace(/^\/+/, ''));
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) { res.writeHead(404); res.end('not found'); return; }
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

    assert.deepEqual(fac.identity, {orbitExtendsControls: true, fpExtendsControls: true});
    assert.deepEqual(fac.captureLog, up.captureLog);
    assert.ok(fac.captureLog.length >= 2, 'OrbitControls should invoke pointer capture set/release');
    assert.deepEqual(fac.orbitEvents, up.orbitEvents);
    assert.deepEqual(fac.orbitTrace, up.orbitTrace);
    assert.notDeepEqual(fac.orbitTrace[0].pos, fac.orbitTrace[3].pos, 'OrbitControls must move camera');
    assert.deepEqual(fac.fpStep1, up.fpStep1);
    assert.deepEqual(fac.fpStep2, up.fpStep2);
    assert.notDeepEqual(fac.fpStep1.pos, [0, 1, 10], 'FirstPersonControls must advance on KeyW');
    assert.deepEqual(fac.guiState, up.guiState);
    assert.equal(fac.guiState.isolation, 140);
    assert.equal(fac.gpuBoundary?.isF3D, true);
    assert.equal(fac.gpuBoundary?.route, 'general-webgpu');
    assert.equal(fac.gpuBoundary?.moved, true);
    assert.ok(fac.gpuBoundary.presentedRenders >= 2);

    const summary = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      browser,
      user_agent: fac.userAgent,
      owner_route: {controls_and_gui: 'retained-js-facade', canvas_renderer: fac.gpuBoundary.route},
      controls_tested: ['OrbitControls', 'FirstPersonControls', 'lil-gui'],
      identity_checks: fac.identity,
      pointer_capture_log: fac.captureLog,
      orbit_events_identical: true,
      orbit_trace_identical: true,
      orbit_frames: fac.orbitTrace.length,
      first_person_trace_identical: true,
      gui_dom_events_identical: true,
      gpu_boundary: fac.gpuBoundary,
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/21a.2');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, `controls_${browser}.json`), JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify(summary, null, 2));
    return summary;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await runControlsCorpus(process.argv[2] ?? 'chrome');
}
