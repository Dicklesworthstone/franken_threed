#!/usr/bin/env node
/**
 * Real-browser E2E smoke test for alternate DOM/CSS/SVG renderers through the
 * FrankenThreeD compatibility facade (Plan §5.12, §5.14; Bead F3D-21a.1 / ff1.1).
 *
 * Verifies:
 * 1. CSS2DRenderer/CSS2DObject, CSS3DRenderer/CSS3DObject/CSS3DSprite, and
 *    SVGRenderer/SVGObject/Projector emit byte-identical DOM/SVG markup,
 *    transform styles, and DOM click events vs raw pinned Three.js r186.
 * 2. Pure CSS/SVG page with `navigator.gpu` removed executes with ZERO Wasm
 *    instantiations, ZERO `.wasm` network fetches, and ZERO GPU requests.
 * 3. Mixed CSS2DRenderer + new-backend WebGPURenderer (`general-webgpu`) keeps
 *    projected label coordinates synchronized with camera updates every frame.
 *
 * Usage: node tests/e2e/alt-renderers/smoke.mjs [chrome|safari]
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
  './addons/renderers/CSS2DRenderer.js',
  './addons/renderers/CSS3DRenderer.js',
  './addons/renderers/SVGRenderer.js',
  './addons/renderers/Projector.js',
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
    const src = generateFacadeModule(item, item.exportSurface, {retainedSpecifier: retainedUrl});
    routes.set('/__facade__/' + sub, src);
  }
  return routes;
}

const IMPORT_MAP_FACADE = {
  imports: {
    'three': '/__facade__/index.js',
    'three/webgpu': '/__facade__/webgpu.js',
    'three/tsl': '/__facade__/tsl.js',
    'three/addons/': '/__facade__/addons/',
  },
};
const IMPORT_MAP_UPSTREAM = {
  imports: {
    'three': '/upstream/three.js/build/three.module.js',
    'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
    'three/tsl': '/upstream/three.js/build/three.tsl.js',
    'three/addons/': '/upstream/three.js/examples/jsm/',
  },
};

function makeAltHtml(mode) {
  const imap = mode === 'facade' ? IMPORT_MAP_FACADE : IMPORT_MAP_UPSTREAM;
  return `<!doctype html><html><body style="margin:0">
<div id="host"></div>
<script>
window.__f3dGuard = { wasmCalls: 0, gpuReads: 0 };
window.addEventListener('error', e => { fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify({ok: false, error: 'window.error: ' + (e.message || e.error)})}).catch(() => {}); });
window.addEventListener('unhandledrejection', e => { fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)})}).catch(() => {}); });
try {
  Object.defineProperty(navigator, 'gpu', { configurable: true, get() { window.__f3dGuard.gpuReads++; return undefined; } });
} catch {
  try { Object.defineProperty(Navigator.prototype, 'gpu', { configurable: true, get() { window.__f3dGuard.gpuReads++; return undefined; } }); } catch {}
}
for (const k of ['instantiate', 'instantiateStreaming', 'compile', 'compileStreaming']) {
  const orig = WebAssembly[k];
  WebAssembly[k] = (...a) => { window.__f3dGuard.wasmCalls++; return orig.apply(WebAssembly, a); };
}
const OrigModule = WebAssembly.Module;
WebAssembly.Module = new Proxy(OrigModule, { construct(t, a) { window.__f3dGuard.wasmCalls++; return new t(...a); } });
</script>
<script type="importmap">${JSON.stringify(imap)}</script>
<script type="module">
try {
  const THREE = await import('three');
  const { CSS2DRenderer, CSS2DObject } = await import('three/addons/renderers/CSS2DRenderer.js');
  const { CSS3DRenderer, CSS3DObject, CSS3DSprite } = await import('three/addons/renderers/CSS3DRenderer.js');
  const { SVGRenderer, SVGObject } = await import('three/addons/renderers/SVGRenderer.js');
  const { Projector } = await import('three/addons/renderers/Projector.js');

  const host = document.getElementById('host');
  const frames = [];
  let clicks = 0;

  // CSS2D
  const r2 = new CSS2DRenderer(); r2.setSize(320, 240); host.appendChild(r2.domElement);
  const s2 = new THREE.Scene();
  const c2 = new THREE.PerspectiveCamera(50, 320 / 240, 0.1, 100);
  const lbl = document.createElement('button'); lbl.textContent = 'pin'; lbl.addEventListener('click', () => clicks++);
  const obj2 = new CSS2DObject(lbl); obj2.position.set(1.2, 0.5, -0.4); s2.add(obj2);

  // CSS3D (object + sprite)
  const r3 = new CSS3DRenderer(); r3.setSize(320, 240); host.appendChild(r3.domElement);
  const s3 = new THREE.Scene();
  const card = document.createElement('div'); card.className = 'card'; card.textContent = '3d';
  const obj3 = new CSS3DObject(card); obj3.position.set(-0.8, 0.3, 0.2); obj3.rotation.set(0.2, 0.4, 0);
  const sprEl = document.createElement('span'); sprEl.textContent = 'spr';
  const spr3 = new CSS3DSprite(sprEl); spr3.position.set(0.6, -0.4, 0.1);
  s3.add(obj3, spr3);

  // SVG (mesh + SVGObject + Projector)
  const rSvg = new SVGRenderer(); rSvg.setSize(320, 240); rSvg.setQuality('low'); host.appendChild(rSvg.domElement);
  const sSvg = new THREE.Scene();
  const triGeo = new THREE.BufferGeometry();
  triGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-0.6, -0.4, 0, 0.6, -0.4, 0, 0, 0.7, 0]), 3));
  sSvg.add(new THREE.Mesh(triGeo, new THREE.MeshBasicMaterial({ color: 0xff6633, side: THREE.DoubleSide })));
  const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
  circle.setAttribute('r', '5'); circle.setAttribute('fill', '#22aaee');
  const svgObj = new SVGObject(circle); svgObj.position.set(0.2, 0.1, 0.2); sSvg.add(svgObj);

  const projector = new Projector();
  const poses = [[0, 0, 5], [1.5, 0.8, 4.5], [-1.2, -0.5, 6.0]];
  for (const [x, y, z] of poses) {
    c2.position.set(x, y, z); c2.lookAt(0, 0, 0); c2.updateMatrixWorld();
    r2.render(s2, c2);
    r3.render(s3, c2);
    rSvg.render(sSvg, c2);
    const projected = projector.projectScene(sSvg, c2, false, false);
    frames.push({
      css2dHtml: r2.domElement.innerHTML,
      css2dTransform: lbl.style.transform,
      css3dHtml: r3.domElement.innerHTML,
      svgHtml: rSvg.domElement.innerHTML,
      projectorElements: projected.elements.length,
    });
  }
  lbl.dispatchEvent(new MouseEvent('click', { bubbles: true }));

  const identity = {
    css2dIsObject3D: obj2 instanceof THREE.Object3D,
    css3dIsObject3D: obj3 instanceof THREE.Object3D,
    css3dSpriteIsObject3D: spr3 instanceof THREE.Object3D,
    svgObjIsObject3D: svgObj instanceof THREE.Object3D,
  };
  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ ok: true, mode: ${JSON.stringify(mode)}, userAgent: navigator.userAgent, clicks, identity, guard: window.__f3dGuard, frames }),
  });
} catch (err) {
  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ ok: false, mode: ${JSON.stringify(mode)}, error: String(err?.stack ?? err) }),
  });
}
</script></body></html>`;
}

function makeMixedHtml() {
  return `<!doctype html><html><body style="margin:0">
<canvas id="c" width="320" height="240"></canvas>
<script>
window.addEventListener('error', e => { fetch('/result?tag=mixed', {method: 'POST', body: JSON.stringify({ok: false, error: 'window.error: ' + (e.message || e.error)})}).catch(() => {}); });
window.addEventListener('unhandledrejection', e => { fetch('/result?tag=mixed', {method: 'POST', body: JSON.stringify({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)})}).catch(() => {}); });
</script>
<script type="importmap">${JSON.stringify({
    imports: {
      'three': '/__facade__/webgpu.js',
      'three/webgpu': '/__facade__/webgpu.js',
      'three/tsl': '/__facade__/tsl.js',
      'three/addons/': '/__facade__/addons/',
    },
  })}</script>
<script type="module">
try {
  const THREE = await import('three/webgpu');
  const { CSS2DRenderer, CSS2DObject } = await import('three/addons/renderers/CSS2DRenderer.js');
  const { createWebGPURendererClass } = await import('/tools/ingest/three_renderer.mjs');
  const hasGpu = Boolean(navigator.gpu && await navigator.gpu.requestAdapter());
  const F3DWebGPURenderer = createWebGPURendererClass(THREE, { exactBackend: THREE.WebGPURenderer });
  const canvas = document.getElementById('c');
  const gpuRenderer = hasGpu ? new F3DWebGPURenderer({ canvas, antialias: false }) : null;
  if (gpuRenderer) {
    gpuRenderer.setSize(320, 240, false);
    await gpuRenderer.init();
  }
  const css2d = new CSS2DRenderer(); css2d.setSize(320, 240); document.body.appendChild(css2d.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x102030);
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), new THREE.MeshBasicMaterial({ color: 0xffaa00 }));
  mesh.position.set(0.75, -0.25, 0.2);
  const labelEl = document.createElement('div'); labelEl.textContent = 'box-label';
  const label = new CSS2DObject(labelEl); label.position.set(0, 0.5, 0);
  mesh.add(label); scene.add(mesh);
  const camera = new THREE.PerspectiveCamera(45, 320 / 240, 0.1, 50);
  const checks = [];
  const poses = [[0, 0, 4], [1.2, 0.6, 3.8], [-0.9, 0.4, 5.0]];
  for (let i = 0; i < poses.length; i++) {
    mesh.rotation.y = i * 0.4;
    camera.position.set(...poses[i]); camera.lookAt(0, 0, 0);
    if (gpuRenderer) {
      gpuRenderer.render(scene, camera);
      await gpuRenderer.waitForGPU();
    } else {
      scene.updateMatrixWorld(); camera.updateMatrixWorld();
    }
    css2d.render(scene, camera);
    const m = labelEl.style.transform.match(/translate\\(([-0-9.eE+]+)px,\\s*([-0-9.eE+]+)px\\)/);
    const wp = new THREE.Vector3().setFromMatrixPosition(label.matrixWorld).project(camera);
    const expX = wp.x * 160 + 160, expY = -wp.y * 120 + 120;
    const actX = m ? Number(m[1]) : NaN, actY = m ? Number(m[2]) : NaN;
    checks.push({ frame: i, expX: +expX.toFixed(3), expY: +expY.toFixed(3), actX, actY, errPx: +Math.hypot(actX - expX, actY - expY).toFixed(4) });
  }
  const route = gpuRenderer ? (gpuRenderer.info?.f3d?.route ?? 'exact-backend') : 'no-webgpu-adapter';
  const isF3D = Boolean(gpuRenderer?.isF3DRenderer);
  gpuRenderer?.dispose?.();
  await fetch('/result?tag=mixed', {
    method: 'POST',
    body: JSON.stringify({ ok: true, hasGpu, isF3D, route, userAgent: navigator.userAgent, checks }),
  });
} catch (err) {
  await fetch('/result?tag=mixed', {
    method: 'POST',
    body: JSON.stringify({ ok: false, error: String(err?.stack ?? err) }),
  });
}
</script></body></html>`;
}

async function runBrowserPage(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_alt_chrome_'));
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
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser} on ${url}`)), 45000); t.unref(); }),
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

export async function runAltRenderersSmoke(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser), 'Expected chrome or safari');
  const facadeRoutes = buildInMemoryFacade();
  const waiters = new Map();
  let wasmRequests = [];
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
          const tag = u.searchParams.get('tag');
          waiters.get(tag)?.(parsed);
        } catch {
          res.writeHead(400); res.end('bad json');
        }
      });
      return;
    }
    if (p === '/alt-upstream') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeAltHtml('upstream')); return; }
    if (p === '/alt-facade') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeAltHtml('facade')); return; }
    if (p === '/mixed') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeMixedHtml()); return; }
    if (p.endsWith('.wasm')) wasmRequests.push(p);
    if (facadeRoutes.has(p)) {
      res.writeHead(200, {'content-type': MIME['.js']}); res.end(facadeRoutes.get(p)); return;
    }
    const abs = path.resolve(REPO_ROOT, p.replace(/^\/+/, ''));
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
    fs.createReadStream(abs).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const awaitTag = tag => new Promise(r => waiters.set(tag, r));
  try {
    const up = await runBrowserPage(browser, `${base}/alt-upstream`, awaitTag('upstream'));
    assert.equal(up.ok, true, `upstream failed: ${up.error}`);
    wasmRequests = [];
    const fac = await runBrowserPage(browser, `${base}/alt-facade`, awaitTag('facade'));
    assert.equal(fac.ok, true, `facade failed: ${fac.error}`);
    assert.deepEqual(fac.frames, up.frames, 'Facade CSS2D/CSS3D/SVG DOM/transform/projector output must match upstream verbatim');
    assert.equal(fac.clicks, 1);
    assert.equal(up.clicks, 1);
    assert.deepEqual(fac.identity, {css2dIsObject3D: true, css3dIsObject3D: true, css3dSpriteIsObject3D: true, svgObjIsObject3D: true});
    assert.equal(fac.guard.wasmCalls, 0, 'Non-GPU CSS/SVG page must not instantiate Wasm');
    assert.equal(fac.guard.gpuReads, 0, 'Non-GPU CSS/SVG page must not query navigator.gpu');
    assert.equal(wasmRequests.length, 0, 'Non-GPU CSS/SVG page must not fetch any .wasm file');

    const mixed = await runBrowserPage(browser, `${base}/mixed`, awaitTag('mixed'));
    assert.equal(mixed.ok, true, `mixed failed: ${mixed.error}`);
    assert.ok(mixed.checks.every(c => Number.isFinite(c.errPx) && c.errPx < 0.5), `Label drift: ${JSON.stringify(mixed.checks)}`);

    const summary = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      browser,
      user_agent: fac.userAgent,
      owner_route: {
        css2d_css3d_svg_projector: 'retained-js-facade',
        mixed_canvas_renderer: mixed.route,
      },
      dom_svg_frames_compared: fac.frames.length,
      dom_svg_byte_identical: true,
      click_event_parity: true,
      identity_checks: fac.identity,
      non_gpu_guard: {wasm_calls: fac.guard.wasmCalls, gpu_reads: fac.guard.gpuReads, wasm_http_requests: wasmRequests.length},
      mixed_overlay: {has_gpu: mixed.hasGpu, is_f3d_renderer: mixed.isF3D, route: mixed.route, max_label_error_px: Math.max(...mixed.checks.map(c => c.errPx)), checks: mixed.checks},
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/21a.1');
    fs.mkdirSync(outDir, {recursive: true});
    const outPath = path.join(outDir, `alt_renderers_${browser}.json`);
    fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify(summary, null, 2));
    return summary;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const browser = process.argv[2] ?? 'chrome';
  await runAltRenderersSmoke(browser);
}
