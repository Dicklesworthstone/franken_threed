#!/usr/bin/env node
/**
 * Real-browser genuine WebGL2 contract E2E test for the isolated exact-backend
 * component (`tools/compat/exact_backend.mjs`; Plan §3.3, §5.6, §6.9; Bead F3D-04.3 / 6mv.3).
 *
 * Verifies real native WebGL2 objects (never fabricated handles or proxies):
 * caller-supplied context identity, instanceof WebGL2RenderingContext, real
 * WebGLProgram diagnostic handle, synchronous readRenderTargetPixels, resetState()
 * after raw GL interleaving, GLBufferAttribute with gl.createBuffer(),
 * WEBGL_lose_context loss + restore, preserveDrawingBuffer pixel parity vs raw
 * upstream WebGLRenderer, and createExactBackendForRenderer() shared core identity.
 *
 * Usage: node tests/e2e/exact-gl/contract.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

const PAGE_HTML = `<!doctype html><html><body style="margin:0">
<canvas id="c1" width="64" height="64"></canvas>
<canvas id="c2" width="64" height="64"></canvas>
<canvas id="c3" width="64" height="64"></canvas>
<script>
window.addEventListener('error', e => fetch('/result', {method: 'POST', body: JSON.stringify({ok: false, error: 'window.error: ' + (e.message || e.error)})}).catch(() => {}));
window.addEventListener('unhandledrejection', e => fetch('/result', {method: 'POST', body: JSON.stringify({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)})}).catch(() => {}));
</script>
<script type="module">
try {
  const THREE = await import('/upstream/three.js/build/three.module.js');
  const THREE_GPU = await import('/upstream/three.js/build/three.webgpu.js');
  const { createExactWebGLRenderer, createExactBackendForRenderer, PinnedWebGLRenderer } = await import('/tools/compat/exact_backend.mjs');

  // 1. Caller-supplied WebGL2 context identity (verbatim, no proxy wrapper)
  const c1 = document.getElementById('c1');
  const suppliedGl = c1.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true });
  const r = createExactWebGLRenderer({ canvas: c1, context: suppliedGl, antialias: false, preserveDrawingBuffer: true });
  const isPinnedInstance = r instanceof PinnedWebGLRenderer && r instanceof THREE.WebGLRenderer;
  const ctxSame = r.getContext() === suppliedGl && (r.getContext() instanceof WebGL2RenderingContext);
  const ctxAttrs = r.getContextAttributes();
  const hasFloatLinear = Boolean(r.extensions.has('OES_texture_float_linear'));

  // 2. Synchronous readRenderTargetPixels (no Promise, immediately visible)
  const rt = new THREE.WebGLRenderTarget(16, 16);
  const redScene = new THREE.Scene();
  redScene.background = new THREE.Color(1, 0, 0);
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  cam.position.z = 2;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), new THREE.MeshBasicMaterial({ color: 0x00ff00 }));
  redScene.add(mesh);
  r.setRenderTarget(rt);
  r.render(redScene, cam);
  const rtBuf = new Uint8Array(16 * 16 * 4);
  const syncRet = r.readRenderTargetPixels(rt, 8, 8, 1, 1, rtBuf);
  const readIsSync = syncRet === undefined && !(syncRet && typeof syncRet.then === 'function');
  const centerGreen = [rtBuf[0], rtBuf[1], rtBuf[2], rtBuf[3]];
  const cornerBuf = new Uint8Array(4);
  r.readRenderTargetPixels(rt, 0, 0, 1, 1, cornerBuf);
  const cornerRed = [cornerBuf[0], cornerBuf[1], cornerBuf[2], cornerBuf[3]];

  // 2b. Negative check: a Promise-returning readRenderTargetPixels fails the sync contract
  function isSynchronousReadback(fn) {
    const ret = fn();
    return ret === undefined && !(ret && typeof ret.then === 'function');
  }
  const fakeAsyncReadRejected = !isSynchronousReadback(() => Promise.resolve(new Uint8Array(4)));

  // 3. Genuine WebGLProgram diagnostic handle
  const realProgramHandle = Array.isArray(r.info.programs) && r.info.programs.length > 0 &&
    (r.info.programs[0].program instanceof WebGLProgram);

  // 4. Raw GL interleaving + resetState()
  suppliedGl.disable(suppliedGl.DEPTH_TEST);
  suppliedGl.useProgram(null);
  suppliedGl.colorMask(false, false, false, false);
  r.resetState();
  r.setRenderTarget(null);
  const blueScene = new THREE.Scene(); blueScene.background = new THREE.Color(0x1122aa);
  r.render(blueScene, cam);
  const afterReset = new Uint8Array(4);
  suppliedGl.readPixels(32, 32, 1, 1, suppliedGl.RGBA, suppliedGl.UNSIGNED_BYTE, afterReset);

  // 5. GLBufferAttribute backed by real user gl.createBuffer()
  const vbo = suppliedGl.createBuffer();
  suppliedGl.bindBuffer(suppliedGl.ARRAY_BUFFER, vbo);
  suppliedGl.bufferData(suppliedGl.ARRAY_BUFFER, new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]), suppliedGl.STATIC_DRAW);
  r.resetState();
  const glAttr = new THREE.GLBufferAttribute(vbo, suppliedGl.FLOAT, 3, 4, 3);
  const glGeo = new THREE.BufferGeometry();
  glGeo.setAttribute('position', glAttr);
  const glScene = new THREE.Scene(); glScene.background = new THREE.Color(0x000000);
  glScene.add(new THREE.Mesh(glGeo, new THREE.MeshBasicMaterial({ color: 0xffff00, side: THREE.DoubleSide })));
  r.render(glScene, cam);
  const glAttrPx = new Uint8Array(4);
  suppliedGl.readPixels(32, 20, 1, 1, suppliedGl.RGBA, suppliedGl.UNSIGNED_BYTE, glAttrPx);

  // 6. preserveDrawingBuffer pixel parity vs raw upstream WebGLRenderer
  const c2 = document.getElementById('c2');
  const raw = new THREE.WebGLRenderer({ canvas: c2, antialias: false, preserveDrawingBuffer: true });
  const cmpScene = new THREE.Scene(); cmpScene.background = new THREE.Color(0x203040);
  const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({ color: 0xff6622 }));
  box.rotation.set(0.4, 0.7, 0.1); cmpScene.add(box);
  const pCam = new THREE.PerspectiveCamera(45, 1, 0.1, 20); pCam.position.z = 3;
  r.render(cmpScene, pCam);
  raw.render(cmpScene, pCam);
  const p1 = new Uint8Array(64 * 64 * 4), p2 = new Uint8Array(64 * 64 * 4);
  r.getContext().readPixels(0, 0, 64, 64, suppliedGl.RGBA, suppliedGl.UNSIGNED_BYTE, p1);
  raw.getContext().readPixels(0, 0, 64, 64, suppliedGl.RGBA, suppliedGl.UNSIGNED_BYTE, p2);
  let maxDiff = 0;
  for (let i = 0; i < p1.length; i++) maxDiff = Math.max(maxDiff, Math.abs(p1[i] - p2[i]));
  raw.dispose();

  // 7. WEBGL_lose_context loss + restore lifecycle
  const c3 = document.getElementById('c3');
  const rLoss = createExactWebGLRenderer({ canvas: c3, antialias: false });
  const gl3 = rLoss.getContext();
  const loseExt = gl3.getExtension('WEBGL_lose_context');
  let lostFired = false, restoredFired = false, lostDuringEvent = false, aliveAfterRestore = false;
  let postRestoreError = -1, restoredPixel = null;
  if (loseExt) {
    const lostP = new Promise(resolve => c3.addEventListener('webglcontextlost', e => {
      e.preventDefault(); lostFired = true; lostDuringEvent = gl3.isContextLost(); resolve();
    }, { once: true }));
    const restoredP = new Promise(resolve => c3.addEventListener('webglcontextrestored', () => {
      restoredFired = true; aliveAfterRestore = !gl3.isContextLost(); resolve();
    }, { once: true }));
    loseExt.loseContext();
    await Promise.race([lostP, new Promise(res => setTimeout(res, 5000))]);
    // Yield a macrotask so dispatchEvent(webglcontextlost) finishes reading defaultPrevented()
    // before WEBGL_lose_context.restoreContext() checks restore_allowed (WebGL spec §5.15.2).
    await new Promise(res => setTimeout(res, 50));
    loseExt.restoreContext();
    await Promise.race([restoredP, new Promise(res => setTimeout(res, 5000))]);
    if (restoredFired && aliveAfterRestore) {
      const postScene = new THREE.Scene();
      postScene.background = new THREE.Color(0x00cc44);
      rLoss.render(postScene, cam);
      const px = new Uint8Array(4);
      gl3.readPixels(32, 32, 1, 1, gl3.RGBA, gl3.UNSIGNED_BYTE, px);
      restoredPixel = Array.from(px);
      postRestoreError = gl3.getError();
    }
  }
  rLoss.dispose();

  // 8. createExactBackendForRenderer() returns pinned WebGLBackend + shared core
  const backend = await createExactBackendForRenderer({ antialias: false });
  const backendIsWebGL = backend instanceof THREE_GPU.WebGLBackend && backend.constructor === THREE_GPU.WebGLBackend;
  const sharedCoreIdentity = THREE.Vector3 === THREE_GPU.Vector3 && THREE.Mesh === THREE_GPU.Mesh;

  suppliedGl.deleteBuffer(vbo);
  rt.dispose();
  r.dispose();

  await fetch('/result', {
    method: 'POST',
    body: JSON.stringify({
      ok: true,
      userAgent: navigator.userAgent,
      isPinnedInstance,
      ctxSame,
      preserveDrawingBuffer: ctxAttrs?.preserveDrawingBuffer === true,
      hasFloatLinear,
      readIsSync,
      fakeAsyncReadRejected,
      centerGreen,
      cornerRed,
      realProgramHandle,
      afterReset: Array.from(afterReset),
      glBufferAttributePixel: Array.from(glAttrPx),
      maxPixelDiffVsUpstream: maxDiff,
      loseExtAvailable: Boolean(loseExt),
      lostFired,
      lostDuringEvent,
      restoredFired,
      aliveAfterRestore,
      postRestoreError,
      restoredPixel,
      backendIsWebGL,
      sharedCoreIdentity,
    }),
  });
} catch (err) {
  await fetch('/result', { method: 'POST', body: JSON.stringify({ ok: false, error: String(err?.stack ?? err) }) });
}
</script></body></html>`;

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_xgl_chrome_'));
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check', `--user-data-dir=${prof}`, url,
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

export async function runExactGlContract(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  let resolveRes;
  const done = new Promise(r => { resolveRes = r; });
  const server = http.createServer((req, res) => {
    const p = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
    if (req.method === 'POST' && p === '/result') {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        try {
          const parsed = JSON.parse(body);
          res.writeHead(200); res.end('ok');
          resolveRes(parsed);
        } catch (err) {
          res.writeHead(400); res.end('bad json');
        }
      });
      return;
    }
    if (p === '/') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(PAGE_HTML); return; }
    const abs = path.resolve(REPO_ROOT, p.replace(/^\/+/, ''));
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) { res.writeHead(404); res.end('not found'); return; }
    res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
    fs.createReadStream(abs).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  try {
    const res = await runBrowser(browser, `http://127.0.0.1:${server.address().port}/`, done);
    const diag = JSON.stringify(res);
    assert.equal(res.ok, true, `exact-gl failed: ${res.error}`);
    assert.equal(res.isPinnedInstance, true, diag);
    assert.equal(res.ctxSame, true, diag);
    assert.equal(res.preserveDrawingBuffer, true, diag);
    assert.equal(res.readIsSync, true, diag);
    assert.equal(res.fakeAsyncReadRejected, true, diag);
    assert.deepEqual(res.centerGreen, [0, 255, 0, 255], diag);
    assert.deepEqual(res.cornerRed, [255, 0, 0, 255], diag);
    assert.equal(res.realProgramHandle, true, diag);
    assert.deepEqual(res.afterReset, [0x11, 0x22, 0xaa, 255], diag);
    assert.deepEqual(res.glBufferAttributePixel, [255, 255, 0, 255], diag);
    assert.equal(res.maxPixelDiffVsUpstream, 0, diag);
    assert.equal(res.loseExtAvailable, true, `WEBGL_lose_context missing: ${diag}`);
    assert.equal(res.lostFired, true, diag);
    assert.equal(res.lostDuringEvent, true, diag);
    assert.equal(res.restoredFired, true, diag);
    assert.equal(res.aliveAfterRestore, true, diag);
    assert.equal(res.postRestoreError, 0, diag);
    assert.deepEqual(res.restoredPixel, [0x00, 0xcc, 0x44, 255], diag);
    assert.equal(res.backendIsWebGL, true, diag);
    assert.equal(res.sharedCoreIdentity, true, diag);

    const provenanceFiles = [
      'tools/compat/exact_backend.mjs',
      'tools/compat/construction_adapter.mjs',
      'tools/compat/connected_groups.mjs',
      'tools/compat/route_decider.mjs',
      'tools/compat/route_types.mjs',
      'upstream/three.js/build/three.module.js',
      'upstream/three.js/build/three.core.js',
      'upstream/three.js/build/three.webgpu.js',
    ].map(rel => ({path: rel, bytes: fs.statSync(path.join(REPO_ROOT, rel)).size}));

    const out = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      browser,
      owner: 'exact-backend',
      route: 'exact-backend',
      attestation: 'Exact pinned upstream WebGLRenderer/WebGLBackend compatibility component; never counted as new-renderer acceleration or Rust implementation.',
      upstream_release: 'r186',
      upstream_commit: '148ef33ecb6d2502ff796d4554abd1549c95d519',
      license_path: 'upstream/three.js/LICENSE',
      provenance_modules: provenanceFiles,
      checks: res,
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/04.3');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, `exact_gl_${browser}.json`), JSON.stringify(out, null, 2) + '\n');
    console.log(JSON.stringify({browser, passed: true, maxPixelDiffVsUpstream: res.maxPixelDiffVsUpstream, realProgramHandle: res.realProgramHandle, readIsSync: res.readIsSync, lostAndRestored: res.lostFired && res.restoredFired, backendIsWebGL: res.backendIsWebGL, sharedCoreIdentity: res.sharedCoreIdentity}, null, 2));
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await runExactGlContract(process.argv[2] ?? 'chrome');
}
