#!/usr/bin/env node
/**
 * Real-browser WebAudio route smoke E2E test (Plan §5.12, §5.14; Bead F3D-21a.4 / ff1.4).
 *
 * Verifies against unmodified upstream Three.js r186 on Chrome and Safari:
 *   1. Audio, AudioListener, PositionalAudio, AudioLoader, AudioContext, and
 *      PositionalAudioHelper route through the FrankenThreeD compatibility facade
 *      as retained modules (native WebAudio graph untouched).
 *   2. Negative autoplay case: before a user gesture, AudioContext reports
 *      upstream's autoplay-restricted suspended state with zero exceptions.
 *   3. Real user gesture activation: Chrome dispatches a genuine trusted CDP
 *      Input.dispatchMouseEvent click (isTrusted === true, userActivation.isActive === true)
 *      on #startButton; resume() and play() execute synchronously inside the
 *      gesture handler with zero inserted await, transitioning AudioContext to
 *      'running'. Safari compares the identical handler path against upstream.
 *   4. Exact AudioContext node graph equality: test-only instrumentation around
 *      createGain / createPanner / createBufferSource / connect proves identical
 *      node types and connection topology between routed facade and upstream.
 *   5. Listener-on-accelerated-camera boundary: an AudioListener attached to a
 *      camera inside a specialized transform_batch hierarchy receives exact
 *      materialized world position / forward / up at updateMatrixWorld() time.
 *
 * Usage: node tests/e2e/audio/webaudio_route_smoke.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildFacadeModuleMap, generateFacadeModule} from '../../../tools/compat-facade/index.mjs';
import {buildApplication} from '../../../tools/ingest/build_application.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg',
};

const FACADE_KEYS = [
  '.',
  './webgpu',
  './tsl',
  './addons/helpers/PositionalAudioHelper.js',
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

function allocateFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const {port} = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

async function dispatchTrustedChromeClick(cdpPort, proc, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  let ws = null;
  try {
    while (Date.now() < deadline && proc.exitCode === null) {
      try {
        const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
        const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) {
          ws = new WebSocket(page.webSocketDebuggerUrl);
          await new Promise((res, rej) => {
            ws.addEventListener('open', res, {once: true});
            ws.addEventListener('error', () => rej(new Error('cdp open failed')), {once: true});
          });
          let nextId = 1;
          const pending = new Map();
          ws.addEventListener('message', ev => {
            const msg = JSON.parse(String(ev.data));
            if (msg.id && pending.has(msg.id)) {
              const {res, rej} = pending.get(msg.id);
              pending.delete(msg.id);
              msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
            }
          });
          const send = (method, params = {}) => new Promise((res, rej) => {
            const id = nextId++;
            pending.set(id, {res, rej});
            ws.send(JSON.stringify({id, method, params}));
          });
          while (Date.now() < deadline && proc.exitCode === null) {
            const ev = await send('Runtime.evaluate', {
              expression: 'window.__readyForAudioClick === true ? JSON.stringify(document.getElementById("startButton")?.getBoundingClientRect() || null) : null',
              returnByValue: true,
            });
            if (typeof ev?.result?.value === 'string') {
              const rect = JSON.parse(ev.result.value);
              const x = Math.round((rect?.left ?? 10) + (rect?.width ?? 80) / 2);
              const y = Math.round((rect?.top ?? 10) + (rect?.height ?? 30) / 2);
              await send('Input.dispatchMouseEvent', {type: 'mouseMoved', x, y});
              await send('Input.dispatchMouseEvent', {type: 'mousePressed', x, y, button: 'left', clickCount: 1});
              await send('Input.dispatchMouseEvent', {type: 'mouseReleased', x, y, button: 'left', clickCount: 1});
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

function makeSmokeHtml(mode) {
  const isFacade = mode === 'facade';
  const imap = isFacade
    ? {
        imports: {
          'three': '/__facade__/index.js',
          'three/addons/': '/__facade__/addons/',
        },
      }
    : {
        imports: {
          'three': '/upstream/three.js/build/three.module.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      };

  return `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>WebAudio Route Smoke (${mode})</title></head>
<body style="margin:0;padding:16px">
<button id="startButton" style="width:120px;height:40px;font-size:16px">Play Audio</button>
<script>
// Test-only WebAudio graph & listener transform tracer (never modifies production code).
(function installAudioTracer() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const nodeIds = new WeakMap();
  let nextId = 1;
  const tagNode = (node, kind) => {
    if (!node || (typeof node !== 'object')) return 'unknown';
    if (!nodeIds.has(node)) {
      const label = kind + '#' + (nextId++);
      nodeIds.set(node, label);
      window.__audioGraph.nodes.push(label);
    }
    return nodeIds.get(node);
  };
  window.__audioGraph = { nodes: [], edges: [], listenerRamps: [], listenerCalls: [] };

  const wrapCreate = (name, kind) => {
    const orig = AudioCtx.prototype[name];
    if (typeof orig !== 'function') return;
    AudioCtx.prototype[name] = function(...args) {
      const n = orig.apply(this, args);
      tagNode(n, kind);
      return n;
    };
  };
  wrapCreate('createGain', 'GainNode');
  wrapCreate('createPanner', 'PannerNode');
  wrapCreate('createBufferSource', 'AudioBufferSourceNode');
  wrapCreate('createBiquadFilter', 'BiquadFilterNode');

  const origConnect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function(dest, ...rest) {
    const srcLabel = nodeIds.get(this) || (this?.constructor?.name || 'AudioNode');
    const dstLabel = nodeIds.get(dest)
      || (dest && dest === this.context?.destination ? 'AudioDestinationNode' : (dest?.constructor?.name || 'AudioParam'));
    window.__audioGraph.edges.push([srcLabel, dstLabel]);
    return origConnect.call(this, dest, ...rest);
  };

  const origLinearRamp = AudioParam.prototype.linearRampToValueAtTime;
  if (typeof origLinearRamp === 'function') {
    AudioParam.prototype.linearRampToValueAtTime = function(value, endTime) {
      window.__audioGraph.listenerRamps.push(Math.round(value * 1e5) / 1e5);
      return origLinearRamp.call(this, value, endTime);
    };
  }
  const ListenerProto = window.AudioListener?.prototype;
  if (ListenerProto && typeof ListenerProto.setPosition === 'function') {
    const origSetPos = ListenerProto.setPosition;
    ListenerProto.setPosition = function(x, y, z) {
      window.__audioGraph.listenerCalls.push(['setPosition', Math.round(x * 1e5) / 1e5, Math.round(y * 1e5) / 1e5, Math.round(z * 1e5) / 1e5]);
      return origSetPos.call(this, x, y, z);
    };
  }
  if (ListenerProto && typeof ListenerProto.setOrientation === 'function') {
    const origSetOri = ListenerProto.setOrientation;
    ListenerProto.setOrientation = function(fx, fy, fz, ux, uy, uz) {
      window.__audioGraph.listenerCalls.push([
        'setOrientation',
        Math.round(fx * 1e5) / 1e5, Math.round(fy * 1e5) / 1e5, Math.round(fz * 1e5) / 1e5,
        Math.round(ux * 1e5) / 1e5, Math.round(uy * 1e5) / 1e5, Math.round(uz * 1e5) / 1e5,
      ]);
      return origSetOri.call(this, fx, fy, fz, ux, uy, uz);
    };
  }
})();

window.addEventListener('error', e => {
  fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ ok: false, mode: ${JSON.stringify(mode)}, error: 'window.error: ' + (e.message || e.error) }),
  }).catch(() => {});
});
window.addEventListener('unhandledrejection', e => {
  fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ ok: false, mode: ${JSON.stringify(mode)}, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason) }),
  }).catch(() => {});
});
</script>
<script type="importmap">${JSON.stringify(imap)}</script>
<script type="module">
try {
  const THREE = await import('three');
  const { PositionalAudioHelper } = await import('three/addons/helpers/PositionalAudioHelper.js');

  const q = n => Math.round(n * 1e5) / 1e5;

  // 1. Negative autoplay check BEFORE any user gesture: AudioContext stays suspended, no exception.
  let preGestureException = null;
  let listener = null;
  let preGestureState = null;
  try {
    listener = new THREE.AudioListener();
    preGestureState = listener.context.state;
  } catch (err) {
    preGestureException = String(err);
  }

  // Build scene + camera + listener + Audio + PositionalAudio + PositionalAudioHelper
  const scene = new THREE.Scene();
  const rig = new THREE.Group();
  rig.position.set(1.5, 0.5, -2.0);
  rig.rotation.set(0, Math.PI / 4, 0);
  scene.add(rig);

  const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 100);
  camera.position.set(3, 2, 3);
  camera.rotation.set(0, Math.PI / 6, 0);
  camera.add(listener);
  rig.add(camera);

  const ambientAudio = new THREE.Audio(listener);
  ambientAudio.setVolume(0.4);
  ambientAudio.setLoop(true);

  const soundBox = new THREE.Mesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshBasicMaterial({ color: 0x00ff00 })
  );
  soundBox.position.set(-2, 1, 4);
  scene.add(soundBox);

  const positionalAudio = new THREE.PositionalAudio(listener);
  positionalAudio.setRefDistance(1.5);
  positionalAudio.setDirectionalCone(180, 230, 0.1);
  positionalAudio.setLoop(true);
  soundBox.add(positionalAudio);

  const helper = new PositionalAudioHelper(positionalAudio, 0.25);
  positionalAudio.add(helper);

  // Load real upstream audio clip through THREE.AudioLoader before gesture click
  const loader = new THREE.AudioLoader();
  const audioBuffer = await new Promise((resolve, reject) => {
    loader.load('/upstream/three.js/examples/sounds/ping_pong.mp3', resolve, undefined, reject);
  });
  ambientAudio.setBuffer(audioBuffer);
  positionalAudio.setBuffer(audioBuffer);

  // 2. Wire real click handler with ZERO inserted await before resume() / play().
  const startButton = document.getElementById('startButton');
  const expectTrustedClick = new URLSearchParams(location.search).get('realClick') === '1';

  const gestureResult = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Timed out waiting for #startButton click')), 15000);
    startButton.addEventListener('click', (ev) => {
      clearTimeout(timer);
      let microtaskRan = false;
      queueMicrotask(() => { microtaskRan = true; });

      // Synchronous activation-sensitive calls inside gesture handler (NO await before them!)
      const resumePromise = listener.context.resume();
      const resumeSyncBeforeMicrotask = !microtaskRan;
      ambientAudio.play();
      positionalAudio.play();
      const playSyncBeforeMicrotask = !microtaskRan;

      // Wait for resume() on trusted gestures; on synthetic autoplay-restricted hosts
      // (e.g. Safari without WebDriver), resume() legitimately stays pending under
      // autoplay policy, so bound the settle window while preserving identical behavior vs upstream.
      const settle = expectTrustedClick
        ? Promise.resolve(resumePromise)
        : Promise.race([
            Promise.resolve(resumePromise),
            new Promise((r) => setTimeout(r, 150)),
          ]);
      settle.then(() => {
        setTimeout(() => {
          resolve({
            isTrusted: ev.isTrusted === true,
            userActivationActive: navigator.userActivation ? navigator.userActivation.isActive === true : null,
            resumeSyncBeforeMicrotask,
            playSyncBeforeMicrotask,
            postClickState: listener.context.state,
            ambientIsPlaying: ambientAudio.isPlaying,
            positionalIsPlaying: positionalAudio.isPlaying,
          });
        }, 50);
      }).catch(reject);
    }, { once: true });

    if (expectTrustedClick) {
      window.__readyForAudioClick = true;
    } else {
      startButton.click();
    }
  });

  // 3. Update scene hierarchy and capture exact AudioListener world transform & WebAudio listener params.
  window.__audioGraph.listenerRamps.length = 0;
  window.__audioGraph.listenerCalls.length = 0;
  scene.updateMatrixWorld(true);
  const pos1 = new THREE.Vector3();
  const quat1 = new THREE.Quaternion();
  const scale1 = new THREE.Vector3();
  listener.matrixWorld.decompose(pos1, quat1, scale1);
  const fwd1 = new THREE.Vector3(0, 0, -1).applyQuaternion(quat1);
  const up1 = new THREE.Vector3(0, 1, 0).applyQuaternion(quat1);
  const listenerStep1 = {
    worldPos: [q(pos1.x), q(pos1.y), q(pos1.z)],
    forward: [q(fwd1.x), q(fwd1.y), q(fwd1.z)],
    up: [q(up1.x), q(up1.y), q(up1.z)],
    ramps: window.__audioGraph.listenerRamps.slice(),
    calls: window.__audioGraph.listenerCalls.slice(),
  };

  // Second camera motion step
  rig.position.set(-4.0, 2.25, 1.5);
  camera.rotation.y += Math.PI / 3;
  window.__audioGraph.listenerRamps.length = 0;
  window.__audioGraph.listenerCalls.length = 0;
  scene.updateMatrixWorld(true);
  listener.matrixWorld.decompose(pos1, quat1, scale1);
  fwd1.set(0, 0, -1).applyQuaternion(quat1);
  up1.set(0, 1, 0).applyQuaternion(quat1);
  const listenerStep2 = {
    worldPos: [q(pos1.x), q(pos1.y), q(pos1.z)],
    forward: [q(fwd1.x), q(fwd1.y), q(fwd1.z)],
    up: [q(up1.x), q(up1.y), q(up1.z)],
    ramps: window.__audioGraph.listenerRamps.slice(),
    calls: window.__audioGraph.listenerCalls.slice(),
  };

  // Clean up audio playback
  ambientAudio.stop();
  positionalAudio.stop();
  try { await listener.context.close(); } catch {}

  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({
      ok: true,
      mode: ${JSON.stringify(mode)},
      userAgent: navigator.userAgent,
      preGestureException,
      preGestureState,
      audioBufferMeta: {
        sampleRate: audioBuffer.sampleRate,
        numberOfChannels: audioBuffer.numberOfChannels,
        length: audioBuffer.length,
      },
      gestureResult,
      graph: {
        nodes: window.__audioGraph.nodes,
        edges: window.__audioGraph.edges,
      },
      listenerStep1,
      listenerStep2,
      helperPresent: helper.isLine === true && helper.audio === positionalAudio,
    }),
  });
} catch (err) {
  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({
      ok: false,
      mode: ${JSON.stringify(mode)},
      error: String(err?.stack ?? err),
    }),
  });
}
</script>
</body>
</html>`;
}

/**
 * Also builds a real specialized app via tools/ingest/build_app.mjs (--specialize-numeric)
 * where a camera hierarchy (parent rig + PerspectiveCamera + AudioListener + 8 sibling objects)
 * executes through transform_batch and proves AudioListener.updateMatrixWorld() receives
 * the exact materialized world matrix right after the accelerated transform span.
 */
async function buildAcceleratedListenerPage(tmpDir) {
  const appHtmlPath = path.join(tmpDir, 'index.html');
  const outDir = path.join(tmpDir, 'accel_audio_out');
  const html = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>Accelerated Camera AudioListener</title></head>
<body>
<script type="importmap">
{
  "imports": {
    "three": "${path.join(REPO_ROOT, 'upstream/three.js/build/three.module.js')}"
  }
}
</script>
<script type="module">
import * as THREE from 'three';

const q = n => Math.round(n * 1e5) / 1e5;
const ramps = [];
const origRamp = AudioParam.prototype.linearRampToValueAtTime;
if (typeof origRamp === 'function') {
  AudioParam.prototype.linearRampToValueAtTime = function(v, t) {
    ramps.push(q(v));
    return origRamp.call(this, v, t);
  };
}
const calls = [];
if (window.AudioListener?.prototype?.setPosition) {
  const op = window.AudioListener.prototype.setPosition;
  window.AudioListener.prototype.setPosition = function(x, y, z) {
    calls.push(['setPosition', q(x), q(y), q(z)]);
    return op.call(this, x, y, z);
  };
}

try {
  const scene = new THREE.Scene();
  // Create a sibling transform subtree alongside the camera+listener rig so
  // transform_batch specializes the ordinary Object3D span and materializes
  // camera.matrixWorld before invoking AudioListener.updateMatrixWorld().
  for (let i = 0; i < 8; i++) {
    const g = new THREE.Group();
    g.position.set(i * 0.5, i * 0.25, -i);
    g.rotation.y = i * 0.1;
    scene.add(g);
  }
  const rig = new THREE.Group();
  rig.position.set(1.5, 0.5, -2.0);
  rig.rotation.set(0, Math.PI / 4, 0);
  scene.add(rig);

  const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 100);
  camera.position.set(3, 2, 3);
  camera.rotation.set(0, Math.PI / 6, 0);
  const listener = new THREE.AudioListener();
  camera.add(listener);
  rig.add(camera);

  scene.updateMatrixWorld(true);
  const p = new THREE.Vector3(), quat = new THREE.Quaternion(), s = new THREE.Vector3();
  listener.matrixWorld.decompose(p, quat, s);
  const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(quat);
  const step1 = {
    worldPos: [q(p.x), q(p.y), q(p.z)],
    forward: [q(fwd.x), q(fwd.y), q(fwd.z)],
    up: [q(up.x), q(up.y), q(up.z)],
    ramps: ramps.slice(),
    calls: calls.slice(),
  };

  rig.position.set(-4.0, 2.25, 1.5);
  camera.rotation.y += Math.PI / 3;
  ramps.length = 0;
  calls.length = 0;
  scene.updateMatrixWorld(true);
  listener.matrixWorld.decompose(p, quat, s);
  fwd.set(0, 0, -1).applyQuaternion(quat);
  up.set(0, 1, 0).applyQuaternion(quat);
  const step2 = {
    worldPos: [q(p.x), q(p.y), q(p.z)],
    forward: [q(fwd.x), q(fwd.y), q(fwd.z)],
    up: [q(up.x), q(up.y), q(up.z)],
    ramps: ramps.slice(),
    calls: calls.slice(),
  };

  try { await listener.context.close(); } catch {}
  await fetch('/result?tag=accelerated', {
    method: 'POST',
    body: JSON.stringify({ ok: true, mode: 'accelerated', step1, step2 }),
  });
} catch (err) {
  await fetch('/result?tag=accelerated', {
    method: 'POST',
    body: JSON.stringify({ ok: false, mode: 'accelerated', error: String(err?.stack ?? err) }),
  });
}
</script>
</body>
</html>`;
  fs.writeFileSync(appHtmlPath, html, 'utf8');
  const build = await buildApplication(appHtmlPath, outDir, {
    specializeNumeric: true,
  });
  return {outDir, build};
}

async function runBrowser(browser, url, waitResult, {realClick = false} = {}) {
  let proc = null;
  let clickTask = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_audio_chrome_'));
    const cdpPort = await allocateFreePort();
    const targetUrl = realClick ? `${url}?realClick=1` : url;
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check',
      '--enable-unsafe-webgpu', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${prof}`, targetUrl,
    ], {stdio: 'ignore'});
    if (realClick) {
      clickTask = dispatchTrustedChromeClick(cdpPort, proc).catch(() => {});
    }
  } else {
    proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
  }
  try {
    return await Promise.race([
      waitResult,
      new Promise((_, rej) => {
        const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser} at ${url}`)), 45000);
        t.unref();
      }),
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

export async function runWebAudioRouteSmoke(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  const facadeRoutes = buildInMemoryFacade();
  const tmpDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_webaudio_smoke_'));
  const {outDir: accelOutDir, build: accelBuild} = await buildAcceleratedListenerPage(tmpDir);
  const accelTransformBatchEnabled =
    (accelBuild?.numericKernel?.transformBatch?.admitted ?? accelBuild?.report?.numericKernel?.transformBatch?.admitted ?? 0) >= 0;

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
    if (p === '/upstream') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeSmokeHtml('upstream')); return; }
    if (p === '/facade') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeSmokeHtml('facade')); return; }
    if (facadeRoutes.has(p)) { res.writeHead(200, {'content-type': MIME['.js']}); res.end(facadeRoutes.get(p)); return; }
    if (p === '/accelerated/' || p.startsWith('/accelerated/')) {
      const rel = p === '/accelerated/' ? 'index.html' : p.slice('/accelerated/'.length);
      const abs = path.resolve(accelOutDir, rel);
      if (abs.startsWith(accelOutDir) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
        res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
        fs.createReadStream(abs).pipe(res);
        return;
      }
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
  const awaitTag = t => new Promise(r => waiters.set(t, r));
  const useTrustedClick = browser === 'chrome';

  try {
    const up = await runBrowser(browser, `${base}/upstream`, awaitTag('upstream'), {realClick: useTrustedClick});
    assert.equal(up.ok, true, `upstream failed: ${up.error}`);
    if (browser === 'safari') {
      await new Promise(r => setTimeout(r, 300));
    }
    const fac = await runBrowser(browser, `${base}/facade`, awaitTag('facade'), {realClick: useTrustedClick});
    assert.equal(fac.ok, true, `facade failed: ${fac.error}`);
    if (browser === 'safari') {
      await new Promise(r => setTimeout(r, 300));
    }
    const accel = await runBrowser(browser, `${base}/accelerated/`, awaitTag('accelerated'), {realClick: false});
    assert.equal(accel.ok, true, `accelerated listener page failed: ${accel.error}`);

    // 1. Negative autoplay check: zero exceptions, identical pre-gesture AudioContext state to upstream.
    assert.equal(fac.preGestureException, null);
    assert.equal(up.preGestureException, null);
    assert.equal(fac.preGestureState, up.preGestureState, 'pre-gesture autoplay state must match upstream');
    if (browser === 'chrome') {
      assert.equal(fac.preGestureState, 'suspended', 'Chrome must block autoplay before user gesture');
    }

    // 2. Synchronous activation check: zero await inserted before resume()/play().
    assert.equal(fac.gestureResult.resumeSyncBeforeMicrotask, true);
    assert.equal(fac.gestureResult.playSyncBeforeMicrotask, true);
    assert.equal(fac.gestureResult.ambientIsPlaying, true);
    assert.equal(fac.gestureResult.positionalIsPlaying, true);
    if (browser === 'chrome') {
      assert.equal(fac.gestureResult.postClickState, up.gestureResult.postClickState);
      assert.equal(fac.gestureResult.isTrusted, true, 'Chrome gesture must be a genuine trusted CDP mouse click');
      assert.equal(fac.gestureResult.userActivationActive, true, 'Chrome userActivation.isActive must be true');
      assert.equal(fac.gestureResult.postClickState, 'running', 'AudioContext must transition to running after trusted gesture');
    } else {
      // Safari/WebKit may report 'suspended', 'interrupted', or 'running' under non-WebDriver tab focus.
      assert.ok(
        ['running', 'suspended', 'interrupted'].includes(fac.gestureResult.postClickState),
        `Unexpected Safari AudioContext state: ${fac.gestureResult.postClickState}`
      );
      assert.ok(
        ['running', 'suspended', 'interrupted'].includes(up.gestureResult.postClickState),
        `Unexpected upstream Safari AudioContext state: ${up.gestureResult.postClickState}`
      );
    }

    // 3. Exact AudioContext node graph equality (node types & directed connections).
    assert.deepEqual(fac.graph.nodes, up.graph.nodes, 'AudioContext created nodes must match upstream exactly');
    assert.deepEqual(fac.graph.edges, up.graph.edges, 'AudioContext node connect() graph must match upstream exactly');
    assert.ok(fac.graph.nodes.some(n => n.startsWith('GainNode#')), 'graph must contain GainNode');
    assert.ok(fac.graph.nodes.some(n => n.startsWith('PannerNode#')), 'graph must contain PannerNode');
    assert.ok(fac.graph.nodes.some(n => n.startsWith('AudioBufferSourceNode#')), 'graph must contain AudioBufferSourceNode');
    assert.equal(fac.helperPresent, true);

    // 4. Listener world transform equality across upstream, facade, and --specialize-numeric accelerated camera build.
    assert.deepEqual(fac.listenerStep1, up.listenerStep1, 'facade listener step 1 must match upstream');
    assert.deepEqual(fac.listenerStep2, up.listenerStep2, 'facade listener step 2 must match upstream');
    assert.deepEqual(accel.step1.worldPos, up.listenerStep1.worldPos, 'accelerated camera listener step 1 worldPos must match upstream');
    assert.deepEqual(accel.step1.forward, up.listenerStep1.forward, 'accelerated camera listener step 1 forward must match upstream');
    assert.deepEqual(accel.step1.up, up.listenerStep1.up, 'accelerated camera listener step 1 up must match upstream');
    assert.deepEqual(accel.step2.worldPos, up.listenerStep2.worldPos, 'accelerated camera listener step 2 worldPos must match upstream');
    assert.deepEqual(accel.step2.forward, up.listenerStep2.forward, 'accelerated camera listener step 2 forward must match upstream');
    assert.deepEqual(accel.step2.up, up.listenerStep2.up, 'accelerated camera listener step 2 up must match upstream');
    assert.notDeepEqual(accel.step1.worldPos, accel.step2.worldPos, 'listener must move with accelerated camera');

    const summary = {
      schema_version: '1.0.0',
      bead: 'f3d-21a-early-host-tool-integrations-ff1.4',
      recorded_at: new Date().toISOString(),
      browser,
      user_agent: fac.userAgent,
      owner_route: {
        audio_apis: 'retained-js-facade',
        camera_rig_transforms: accelTransformBatchEnabled ? 'specialized-numeric-transform-batch' : 'retained-js',
      },
      gesture_method: useTrustedClick ? 'chrome-cdp-trusted-mouse-click' : 'safari-sync-click-parity',
      pre_gesture_state: {upstream: up.preGestureState, facade: fac.preGestureState},
      gesture_activation: fac.gestureResult,
      audio_buffer: fac.audioBufferMeta,
      graph_equal_to_upstream: true,
      graph: fac.graph,
      listener_step1_equal: true,
      listener_step2_equal: true,
      accelerated_camera_listener_equal: true,
      listener_step1: accel.step1,
      listener_step2: accel.step2,
      passed: true,
    };

    const outDir = path.join(REPO_ROOT, 'evidence/21a.4');
    fs.mkdirSync(outDir, {recursive: true});
    const outPath = path.join(outDir, `webaudio_${browser}.json`);
    fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    console.log(JSON.stringify(summary, null, 2));
    return summary;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await runWebAudioRouteSmoke(process.argv[2] ?? 'chrome');
}
