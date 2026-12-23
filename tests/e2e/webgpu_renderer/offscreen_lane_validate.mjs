#!/usr/bin/env node
/**
 * Real-browser E2E validation of the fair uncapped 2-credit offscreen lane
 * (`completion_lane.mjs`) on pinned Three.js r186 references H1, H2, H7, H8
 * (Plan §16.2, §16.3; Bead F3D-03.2 / tmt.2).
 *
 * Verifies on Chrome and Safari:
 *   1. Live artificial ack-delay credit-window blocking at 2 frames in flight
 *      on BOTH WebGPU (`queue.onSubmittedWorkDone`) and WebGL2 (`fenceSync`/`clientWaitSync`).
 *   2. Offscreen-vs-onscreen color-space-aware pixel parity at checkpoints [1, 2, 4]
 *      for H1 (WebGPU BundleGroup), H2 (WebGL2 MarchingCubes), H7 (WebGPU compute skinning),
 *      and H8 (WebGPU MLS-MPM fluid particles), rejecting blank frames.
 *   3. Per-frame `{frame, submit_ts, ack_ts, credits, api}` timeline logging,
 *      empty-update ack overhead calibration, throughput (FPS), and on-screen
 *      pacing companion metrics (median/p95 frame time, missed 16.67ms deadlines, >50ms long tasks).
 *
 * Note: Diagnostic lane-validation proof on reference builds; zero candidate speedup claimed.
 * Usage: node tests/e2e/webgpu_renderer/offscreen_lane_validate.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from './chrome_gpu_verify.mjs';
import {instrumentH2} from './h2_reference_probe.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const UPSTREAM_EX = path.join(REPO_ROOT, 'upstream/three.js/examples');
const WIDTH = 192;
const HEIGHT = 144;
const SCORED_FRAMES = 16;
const CAL_FRAMES = 64;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
};

const DETERMINISTIC_PRELUDE = `<script>
(() => {
  const realPerfNow = performance.now.bind(performance);
  const realDateNow = Date.now.bind(Date);
  let simMs = 1000.0;
  let state = 0x12345678 >>> 0;
  Math.random = () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  Object.defineProperty(window, 'devicePixelRatio', {value: 1, configurable: true});
  try { Object.defineProperty(performance, 'now', {value: () => simMs, configurable: true}); } catch {}
  Date.now = () => Math.floor(simMs);
  window.__f3dClock = {
    realNow: realPerfNow,
    realDateNow,
    now: () => simMs,
    advance: (dt = 1000 / 60) => { simMs += dt; return simMs; },
  };
})();
</script>`;

function injectBeforeModule(html, prelude) {
  const idx = html.indexOf('<script type="importmap">');
  if (idx < 0) throw new Error('Missing importmap in example HTML');
  return html.slice(0, idx) + prelude + '\n' + html.slice(idx);
}

function replaceOnce(src, needle, rep, label) {
  if (src.split(needle).length !== 2) throw new Error(`Missing or duplicate anchor for ${label}: ${needle}`);
  return src.replace(needle, () => rep);
}

// Calibration drives the same steps on both the pinned and recipe sources.
export function buildInstrumentedExample(id, source) {
  if (id === 'H1') {
    let html = source ?? fs.readFileSync(path.join(UPSTREAM_EX, 'webgpu_performance_renderbundle.html'), 'utf8');
    html = injectBeforeModule(html, DETERMINISTIC_PRELUDE);
    html = replaceOnce(html, 'renderer.setAnimationLoop( animate );',
      `window.__laneApp = { id: 'H1', api: 'webgpu', THREE, renderer, ready: Promise.resolve(),
        step() { animate(); },
        state() {
          return { ...api, groupStatic: group.static, children: group.children.length,
            rotations: group.children.slice(0, api.count).map(m => m.rotation.toArray()),
            instances: Array.from(instancedMesh.instanceMatrix.array), instanceVersion: instancedMesh.instanceMatrix.version,
            camera: camera.matrixWorld.toArray() };
        }
      };`, 'H1');
    return html;
  }
  if (id === 'H2') {
    let html = source ?? fs.readFileSync(path.join(UPSTREAM_EX, 'webgl_marchingcubes.html'), 'utf8');
    html = injectBeforeModule(html, DETERMINISTIC_PRELUDE);
    html = instrumentH2(html);
    return html;
  }
  if (id === 'H7') {
    let html = source ?? fs.readFileSync(path.join(UPSTREAM_EX, 'webgpu_skinning_instancing_individual.html'), 'utf8');
    html = injectBeforeModule(html, DETERMINISTIC_PRELUDE);
    html = replaceOnce(html, "new GLTFLoader().load( 'models/gltf/Michelle.glb', function ( gltf ) {",
      `let __resolveH7Mesh; const __h7MeshReady = new Promise(r => { __resolveH7Mesh = r; });
       new GLTFLoader().load( 'models/gltf/Michelle.glb', function ( gltf ) {`, 'H7-load');
    html = replaceOnce(html, 'scene.add( object );', 'scene.add( object ); __resolveH7Mesh();', 'H7-add');
    html = replaceOnce(html, 'renderer.setAnimationLoop( animate );', '/* driven by lane */', 'H7-loop');
    html = replaceOnce(html, 'controls.maxPolarAngle = Math.PI / 2;',
      `controls.maxPolarAngle = Math.PI / 2;
       window.__laneApp = { id: 'H7', api: 'webgpu', THREE, renderer, ready: __h7MeshReady, step() { animate(); },
         state() { return [timeOffsets.length, skeletonStates.size, timer.getElapsed(), camera.matrixWorld.toArray()]; }
       };`, 'H7-export');
    return html;
  }
  if (id === 'H8') {
    let html = source ?? fs.readFileSync(path.join(UPSTREAM_EX, 'webgpu_compute_particles_fluid.html'), 'utf8');
    html = injectBeforeModule(html, DETERMINISTIC_PRELUDE);
    html = replaceOnce(html, 'renderer.setAnimationLoop( render );',
      `window.__laneApp = { id: 'H8', api: 'webgpu', THREE, renderer, ready: Promise.resolve(), step() { render(); },
        state() { return [params.particleCount, dtUniform.value, camera.matrixWorld.toArray()]; }
      };`, 'H8');
    return html;
  }
  throw new Error(`Unknown case ${id}`);
}

function makeDriverHtml() {
  return `<!doctype html><html><body style="margin:0;background:#000">
<iframe id="frame" width="${WIDTH}" height="${HEIGHT}" style="border:0;display:block"></iframe>
<canvas id="tmp2d" width="${WIDTH}" height="${HEIGHT}" style="display:none"></canvas>
<script type="module">
import {measureCompletedFrames, completeWebGL2, completeWebGPU} from '/__lane__/completion_lane.mjs';

const post = p => fetch('/__result__', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
const stepBeacon = m => fetch('/__step__?m=' + encodeURIComponent(m)).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'driver error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'driver rejection: ' + String(e.reason?.stack ?? e.reason)}));

const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitUntil(fn, label, timeoutMs = 45000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try { const v = fn(); if (v) return v; } catch (e) { lastErr = e; }
    await sleep(40);
  }
  throw new Error('Timed out waiting for ' + label + (lastErr ? ' (' + String(lastErr) + ')' : ''));
}

function compareRgba(ref, cand, flipCandY = false) {
  const n = ${WIDTH} * ${HEIGHT};
  if (ref.length !== n * 4 || cand.length !== n * 4) {
    throw new Error('Bad pixel buffer length: ' + ref.length + ' vs ' + cand.length);
  }
  const refColors = new Set();
  const candColors = new Set();
  let above12 = 0, above4 = 0, sumMax = 0, worst = 0;
  for (let y = 0; y < ${HEIGHT}; y++) {
    const cy = flipCandY ? (${HEIGHT} - 1 - y) : y;
    for (let x = 0; x < ${WIDTH}; x++) {
      const ri = (y * ${WIDTH} + x) * 4;
      const ci = (cy * ${WIDTH} + x) * 4;
      refColors.add((ref[ri] << 16) | (ref[ri + 1] << 8) | ref[ri + 2]);
      candColors.add((cand[ci] << 16) | (cand[ci + 1] << 8) | cand[ci + 2]);
      const d = Math.max(
        Math.abs(ref[ri] - cand[ci]),
        Math.abs(ref[ri + 1] - cand[ci + 1]),
        Math.abs(ref[ri + 2] - cand[ci + 2]),
      );
      if (d > 4) above4++;
      if (d > 12) above12++;
      if (d > worst) worst = d;
      sumMax += d;
    }
  }
  return {
    uniqueRefColors: refColors.size,
    uniqueCandColors: candColors.size,
    fractionAbove4: +(above4 / n).toFixed(6),
    fractionAbove12: +(above12 / n).toFixed(6),
    meanMaxError: +(sumMax / n).toFixed(4),
    maxChannelDiff: worst,
  };
}

function readCanvas2D(canvas) {
  const tmp = document.getElementById('tmp2d');
  const ctx = tmp.getContext('2d', {willReadFrequently: true});
  ctx.clearRect(0, 0, ${WIDTH}, ${HEIGHT});
  ctx.drawImage(canvas, 0, 0, ${WIDTH}, ${HEIGHT});
  return new Uint8Array(ctx.getImageData(0, 0, ${WIDTH}, ${HEIGHT}).data);
}

function measureOnscreenCompanion(win, stepFn, count = 6) {
  return new Promise(resolve => {
    const realNow = win.__f3dClock.realNow;
    const deltas = [];
    let last = realNow();
    let ticks = 0;
    let done = false;
    const finish = timedOut => {
      if (done) return;
      done = true;
      const sorted = deltas.slice().sort((a, b) => a - b);
      const med = sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
      const p95 = sorted.length ? sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1)] : null;
      resolve({
        ticks,
        timedOut,
        medianFrameMs: med !== null ? +med.toFixed(3) : null,
        p95FrameMs: p95 !== null ? +p95.toFixed(3) : null,
        missedDeadlines16ms: deltas.filter(d => d > 16.67).length,
        longTasks50ms: deltas.filter(d => d > 50).length,
      });
    };
    const timer = setTimeout(() => finish(true), 2500);
    const loop = () => {
      const t = realNow();
      win.__f3dClock.advance();
      stepFn();
      const dt = realNow() - last;
      last = t;
      if (ticks > 0) deltas.push(dt);
      ticks++;
      if (ticks >= count) { clearTimeout(timer); finish(false); }
      else win.requestAnimationFrame(loop);
    };
    win.requestAnimationFrame(loop);
  });
}

async function testArtificialAckDelayWebGPU(device) {
  let submitted = 0, released = false, submittedWhileBlocked = null;
  let callIndex = 0;
  const run = measureCompletedFrames({
    frames: 5,
    trace: true,
    api: 'webgpu',
    update: () => {
      submitted++;
      const enc = device.createCommandEncoder();
      device.queue.submit([enc.finish()]);
    },
    complete: async () => {
      const idx = callIndex++;
      await completeWebGPU(device);
      if (idx === 1 || idx === 2) {
        // Hold first two scored frame acks for 60ms -> frame #2 MUST stay blocked!
        await sleep(60);
      }
    },
  });
  await sleep(25);
  submittedWhileBlocked = submitted;
  released = true;
  const res = await run;
  return {
    api: 'webgpu',
    submittedWhileBlocked,
    blockedAtTwo: submittedWhileBlocked === 2,
    maxObservedInFlight: res.maxObservedInFlight,
    completedFrames: res.completedFrames,
    elapsedMs: +res.elapsedMs.toFixed(2),
    eventCount: res.events.length,
    released,
  };
}

async function testArtificialAckDelayWebGL2() {
  const c = document.createElement('canvas');
  c.width = 16; c.height = 16;
  const gl = c.getContext('webgl2');
  if (!gl) throw new Error('WebGL2 unavailable for delay test');
  let submitted = 0, callIndex = 0;
  const run = measureCompletedFrames({
    frames: 5,
    trace: true,
    api: 'webgl2',
    update: () => {
      submitted++;
      gl.clearColor(0.2, 0.4, 0.6, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    },
    complete: async () => {
      const idx = callIndex++;
      await completeWebGL2(gl);
      if (idx === 1 || idx === 2) {
        await sleep(60);
      }
    },
  });
  await sleep(25);
  const submittedWhileBlocked = submitted;
  const res = await run;
  return {
    api: 'webgl2',
    submittedWhileBlocked,
    blockedAtTwo: submittedWhileBlocked === 2,
    maxObservedInFlight: res.maxObservedInFlight,
    completedFrames: res.completedFrames,
    elapsedMs: +res.elapsedMs.toFixed(2),
    eventCount: res.events.length,
  };
}

async function loadIframe(iframe, url) {
  const errors = [];
  const p = new Promise(resolve => iframe.addEventListener('load', () => resolve(), {once: true}));
  iframe.src = url;
  await p;
  const win = iframe.contentWindow;
  win.addEventListener('error', e => errors.push('error:' + (e.message || e.error)));
  win.addEventListener('unhandledrejection', e => errors.push('rejection:' + String(e.reason?.message ?? e.reason)));
  return {win, errors};
}

async function runWebGPUCase(iframe, id, query = '') {
  const url = '/examples/' + id + query;
  const checkpointFrames = [1, 2, 4];

  // 1. On-screen reference checkpoints + companion pacing
  stepBeacon(id + ':onscreen');
  const on = await loadIframe(iframe, url);
  const onApp = await waitUntil(() => {
    if (on.errors.length) throw new Error(on.errors.join('; '));
    return on.win.__laneApp;
  }, id + ' onscreen app', 30000);
  await onApp.ready;
  await onApp.renderer.init();
  onApp.renderer.setSize(${WIDTH}, ${HEIGHT}, false);
  const onDev = onApp.renderer.backend.device;
  let onGpuErr = null;
  onDev.addEventListener('uncapturederror', e => { onGpuErr = String(e.error?.message ?? e.error); });
  const onPixels = [];
  for (let f = 1; f <= 4; f++) {
    on.win.__f3dClock.advance();
    onApp.step();
    if (checkpointFrames.includes(f)) {
      // Must sample WebGPU swapchain synchronously in the same task before compositor swap!
      onPixels.push(readCanvas2D(onApp.renderer.domElement));
    }
    await completeWebGPU(onDev);
  }
  const companion = await measureOnscreenCompanion(on.win, () => onApp.step(), 5);
  try { onApp.renderer.dispose(); } catch {}

  // 2. Off-screen reference checkpoints + 2-credit completed-frame throughput
  stepBeacon(id + ':offscreen');
  const off = await loadIframe(iframe, url);
  const offApp = await waitUntil(() => off.win.__laneApp, id + ' offscreen app');
  await offApp.ready;
  await offApp.renderer.init();
  offApp.renderer.setSize(${WIDTH}, ${HEIGHT}, false);
  const offDev = offApp.renderer.backend.device;
  let offGpuErr = null;
  offDev.addEventListener('uncapturederror', e => { offGpuErr = String(e.error?.message ?? e.error); });
  const samples = offApp.renderer.samples || 0;
  // Swapchain canvas is unorm (bgra8unorm), so WebGPURenderer output target
  // applies toneMapping + linearToSRGB once in-shader. Using NoColorSpace avoids
  // double-encoding via rgba8unorm-srgb.
  const rt = new offApp.THREE.RenderTarget(${WIDTH}, ${HEIGHT}, {
    colorSpace: offApp.THREE.NoColorSpace,
    samples,
    depthBuffer: true,
    stencilBuffer: false,
  });
  offApp.renderer.setOutputRenderTarget(rt);

  const checkpoints = [];
  for (let f = 1; f <= 4; f++) {
    off.win.__f3dClock.advance();
    offApp.step();
    await completeWebGPU(offDev);
    const idx = checkpointFrames.indexOf(f);
    if (idx >= 0) {
      const buf = new Uint8Array(await offApp.renderer.readRenderTargetPixelsAsync(rt, 0, 0, ${WIDTH}, ${HEIGHT}));
      const raw = compareRgba(onPixels[idx], buf, false);
      const flipped = compareRgba(onPixels[idx], buf, true);
      checkpoints.push({frame: f, orientation: 'top-down', ...raw, flippedMeanMaxError: flipped.meanMaxError});
    }
  }

  const realNow = off.win.__f3dClock.realNow;
  const calibration = await measureCompletedFrames({
    frames: ${CAL_FRAMES},
    api: 'webgpu',
    now: realNow,
    update: () => {},
    complete: () => completeWebGPU(offDev),
  });
  const measured = await measureCompletedFrames({
    frames: ${SCORED_FRAMES},
    trace: true,
    api: 'webgpu',
    now: realNow,
    update: () => { off.win.__f3dClock.advance(); offApp.step(); },
    complete: () => completeWebGPU(offDev),
  });

  const result = {
    id,
    api: 'webgpu',
    samples,
    outputColorSpace: offApp.renderer.outputColorSpace,
    toneMapping: offApp.renderer.toneMapping,
    checkpoints,
    calibration: {
      frames: calibration.completedFrames,
      elapsedMs: +calibration.elapsedMs.toFixed(3),
      ackOverheadPerFrameMs: +(calibration.elapsedMs / calibration.completedFrames).toFixed(3),
    },
    measured: {
      completedFrames: measured.completedFrames,
      elapsedMs: +measured.elapsedMs.toFixed(3),
      fps: +measured.completedFramesPerSecond.toFixed(2),
      maxObservedInFlight: measured.maxObservedInFlight,
      events: measured.events.map(e => ({...e, submit_ts: +e.submit_ts.toFixed(3), ack_ts: +e.ack_ts.toFixed(3)})),
    },
    onscreenCompanion: companion,
    errors: [...on.errors, ...off.errors, ...(onGpuErr ? ['onGpu:' + onGpuErr] : []), ...(offGpuErr ? ['offGpu:' + offGpuErr] : [])],
  };
  try { rt.dispose(); offApp.renderer.dispose(); } catch {}
  return result;
}

async function runH2WebGL2Case(iframe) {
  const url = '/examples/H2';
  const checkpointFrames = [1, 2, 4];

  stepBeacon('H2:onscreen');
  const on = await loadIframe(iframe, url);
  const onApp = await waitUntil(() => on.win.h2Reference, 'H2 onscreen');
  await onApp.assets;
  onApp.renderer.setSize(${WIDTH}, ${HEIGHT}, false);
  const onGl = onApp.renderer.getContext();
  const onPixels = [];
  for (let f = 1; f <= 4; f++) {
    onApp.step();
    if (checkpointFrames.includes(f)) {
      const px = new Uint8Array(${WIDTH} * ${HEIGHT} * 4);
      onGl.readPixels(0, 0, ${WIDTH}, ${HEIGHT}, onGl.RGBA, onGl.UNSIGNED_BYTE, px);
      onPixels.push(px);
    }
    await completeWebGL2(onGl);
  }
  const companion = await measureOnscreenCompanion(on.win, () => onApp.step(), 5);
  try { onApp.renderer.dispose(); } catch {}

  stepBeacon('H2:offscreen');
  const off = await loadIframe(iframe, url);
  const offApp = await waitUntil(() => off.win.h2Reference, 'H2 offscreen');
  await offApp.assets;
  offApp.renderer.setSize(${WIDTH}, ${HEIGHT}, false);
  const offGl = offApp.renderer.getContext();
  const rt = offApp.offscreen();
  const checkpoints = [];
  for (let f = 1; f <= 4; f++) {
    offApp.step();
    await completeWebGL2(offGl);
    const idx = checkpointFrames.indexOf(f);
    if (idx >= 0) {
      const px = new Uint8Array(${WIDTH} * ${HEIGHT} * 4);
      offApp.renderer.readRenderTargetPixels(rt, 0, 0, ${WIDTH}, ${HEIGHT}, px);
      checkpoints.push({frame: f, orientation: 'gl-bottom-up', ...compareRgba(onPixels[idx], px, false)});
    }
  }
  const realNow = off.win.__f3dClock.realNow;
  const calibration = await measureCompletedFrames({
    frames: ${SCORED_FRAMES},
    api: 'webgl2',
    now: realNow,
    update: () => {},
    complete: () => completeWebGL2(offGl),
  });
  const measured = await measureCompletedFrames({
    frames: ${SCORED_FRAMES},
    trace: true,
    api: 'webgl2',
    now: realNow,
    update: () => offApp.step(),
    complete: () => completeWebGL2(offGl),
  });
  const glErr = offGl.getError();
  const result = {
    id: 'H2',
    api: 'webgl2',
    samples: 0,
    outputColorSpace: offApp.renderer.outputColorSpace,
    toneMapping: offApp.renderer.toneMapping,
    checkpoints,
    calibration: {
      frames: calibration.completedFrames,
      elapsedMs: +calibration.elapsedMs.toFixed(3),
      ackOverheadPerFrameMs: +(calibration.elapsedMs / calibration.completedFrames).toFixed(3),
    },
    measured: {
      completedFrames: measured.completedFrames,
      elapsedMs: +measured.elapsedMs.toFixed(3),
      fps: +measured.completedFramesPerSecond.toFixed(2),
      maxObservedInFlight: measured.maxObservedInFlight,
      events: measured.events.map(e => ({...e, submit_ts: +e.submit_ts.toFixed(3), ack_ts: +e.ack_ts.toFixed(3)})),
    },
    onscreenCompanion: companion,
    errors: [...on.errors, ...off.errors, ...(glErr !== offGl.NO_ERROR ? ['glError:' + glErr] : [])],
  };
  try { rt.dispose(); offApp.renderer.dispose(); } catch {}
  return result;
}

async function runAll() {
  const iframe = document.getElementById('frame');

  stepBeacon('delay:webgpu');
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const delayDevice = await adapter.requestDevice();
  const delayWebGPU = await testArtificialAckDelayWebGPU(delayDevice);
  try { delayDevice.destroy(); } catch {}

  stepBeacon('delay:webgl2');
  const delayWebGL2 = await testArtificialAckDelayWebGL2();

  const cases = {};
  for (const [id, fn] of [
    ['H1', () => runWebGPUCase(iframe, 'H1', '?count=64')],
    ['H2', () => runH2WebGL2Case(iframe)],
    ['H7', () => runWebGPUCase(iframe, 'H7')],
    ['H8', () => runWebGPUCase(iframe, 'H8')],
  ]) {
    try {
      cases[id] = await fn();
    } catch (err) {
      cases[id] = {id, error: String(err) + ' | ' + String(err?.stack ?? '')};
    }
  }

  await post({
    ok: true,
    userAgent: navigator.userAgent,
    delayChecks: {webgpu: delayWebGPU, webgl2: delayWebGL2},
    cases,
  });
}

runAll().catch(err => post({ok: false, error: String(err?.stack ?? err)}));
</script></body></html>`;
}

export async function runBrowser(browser, url, waitResult, timeoutMs = 120000) {
  if (browser !== 'chrome' && browser !== 'safari') throw new Error('Expected chrome or safari');
  let proc = null, readProduct;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_lane_chrome_'));
    // A custom User-Agent can suppress the version hints seen inside the
    // reference page. Identify this launch independently, before measuring it.
    if (typeof waitResult === 'function') readProduct = async () => {
      const [port, endpoint] = fs.readFileSync(path.join(prof, 'DevToolsActivePort'), 'utf8').trim().split(/\r?\n/);
      if (!/^\d+$/.test(port) || !endpoint?.startsWith('/devtools/browser/')) throw Error('Invalid Chrome launch endpoint');
      const response = await fetch(`http://127.0.0.1:${port}/json/version`, {redirect: 'error', signal: AbortSignal.timeout(5000)});
      if (!response.ok) throw Error('Could not identify launched Chrome');
      const version = await response.json();
      if (new URL(version.webSocketDebuggerUrl).pathname !== endpoint || !version.Browser)
        throw Error('Chrome version endpoint does not match the launched profile');
      return version.Browser;
    };
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check',
      ...(readProduct ? ['--remote-debugging-port=0'] : []),
      `--user-data-dir=${prof}`, url,
    ], {stdio: 'ignore'});
  } else {
    proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
  }
  try {
    return await Promise.race([
      typeof waitResult === 'function' ? waitResult(readProduct) : waitResult,
      new Promise((_, rej) => {
        proc.once('error', rej);
        proc.once('exit', code => {
          if (browser === 'chrome' || code !== 0) rej(new Error(`${browser} exited with code ${code}`));
        });
        const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), timeoutMs);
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
  }
}

if (process.argv[1] && fs.existsSync(process.argv[1]) && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser));

const laneSrc = fs.readFileSync(path.join(REPO_ROOT, 'tests/e2e/webgpu_renderer/completion_lane.mjs'), 'utf8');
const htmlCache = new Map(['H1', 'H2', 'H7', 'H8'].map(id => [id, buildInstrumentedExample(id)]));
let lastStep = 'init';
let resolveRes;
const done = new Promise(r => { resolveRes = r; });

const server = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://127.0.0.1');
  const p = decodeURIComponent(u.pathname);
  if (p === '/__step__') { lastStep = u.searchParams.get('m') || lastStep; res.writeHead(204); res.end(); return; }
  if (req.method === 'POST' && p === '/__result__') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      try { const parsed = JSON.parse(body); res.writeHead(200); res.end('ok'); resolveRes(parsed); }
      catch (err) { res.writeHead(400); res.end(String(err)); }
    });
    return;
  }
  if (p === '/__driver__') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeDriverHtml()); return; }
  if (p === '/__lane__/completion_lane.mjs') { res.writeHead(200, {'content-type': MIME['.mjs']}); res.end(laneSrc); return; }
  if (p.startsWith('/examples/') && htmlCache.has(p.slice(10))) {
    res.writeHead(200, {'content-type': MIME['.html']});
    res.end(htmlCache.get(p.slice(10)));
    return;
  }
  const abs = path.resolve(REPO_ROOT, 'upstream/three.js', p.replace(/^\/+/, ''));
  const root = path.resolve(REPO_ROOT, 'upstream/three.js');
  if (!abs.startsWith(root + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
    res.writeHead(404); res.end('not found: ' + p); return;
  }
  res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
  fs.createReadStream(abs).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
try {
  const r = await runBrowser(browser, `http://127.0.0.1:${server.address().port}/__driver__`, done).catch(err => {
    throw new Error(`${err.message} (lastStep=${lastStep})`);
  });
  assert.equal(r.ok, true, r.error);

  // Save full report before asserting so failures leave artifacts (never discard!)
  const outDir = path.join(REPO_ROOT, 'evidence/03.2');
  fs.mkdirSync(outDir, {recursive: true});
  const outPath = path.join(outDir, `offscreen_lane_${browser}.json`);
  const summary = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-03-reference-profiles-and-bridge-tmt.2',
    diagnostic: true,
    speedup_claimed: false,
    browser,
    user_agent: r.userAgent,
    viewport: [WIDTH, HEIGHT],
    scored_frames: SCORED_FRAMES,
    max_in_flight: 2,
    delay_checks: r.delayChecks,
    cases: r.cases,
  };
  fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + '\n');

  const compact = {browser, delayWebGPU: r.delayChecks.webgpu.blockedAtTwo, delayWebGL2: r.delayChecks.webgl2.blockedAtTwo, cases: {}};
  for (const id of ['H1', 'H2', 'H7', 'H8']) {
    const c = r.cases[id];
    if (c.error) { compact.cases[id] = {error: c.error.split('\n')[0]}; continue; }
    compact.cases[id] = {
      api: c.api,
      fps: c.measured.fps,
      maxInFlight: c.measured.maxObservedInFlight,
      ackMs: c.calibration.ackOverheadPerFrameMs,
      maxFrac12: Math.max(...c.checkpoints.map(x => x.fractionAbove12)),
      maxMeanErr: Math.max(...c.checkpoints.map(x => x.meanMaxError)),
      minRefColors: Math.min(...c.checkpoints.map(x => x.uniqueRefColors)),
      errors: c.errors,
      orientations: [...new Set(c.checkpoints.map(x => x.orientation))],
    };
  }
  console.log(JSON.stringify(compact, null, 2));

  assert.equal(r.delayChecks.webgpu.blockedAtTwo, true, 'WebGPU did not block at 2 credits');
  assert.equal(r.delayChecks.webgpu.maxObservedInFlight, 2);
  assert.equal(r.delayChecks.webgl2.blockedAtTwo, true, 'WebGL2 did not block at 2 credits');
  assert.equal(r.delayChecks.webgl2.maxObservedInFlight, 2);
  for (const id of ['H1', 'H2', 'H7', 'H8']) {
    const c = r.cases[id];
    assert.ok(!c.error, `${id} errored: ${c.error}`);
    assert.deepEqual(c.errors, [], `${id} runtime errors: ${JSON.stringify(c.errors)}`);
    assert.equal(c.measured.completedFrames, SCORED_FRAMES, `${id} completedFrames`);
    assert.equal(c.measured.maxObservedInFlight, 2, `${id} maxObservedInFlight`);
    for (const cp of c.checkpoints) {
      assert.ok(cp.uniqueRefColors >= 8, `${id} frame ${cp.frame} blank reference (${cp.uniqueRefColors} colors)`);
      assert.ok(cp.uniqueCandColors >= 8, `${id} frame ${cp.frame} blank offscreen (${cp.uniqueCandColors} colors)`);
      assert.ok(cp.fractionAbove12 <= 0.02, `${id} frame ${cp.frame} offscreen mismatch fractionAbove12=${cp.fractionAbove12} mean=${cp.meanMaxError}`);
    }
  }
} finally {
  server.closeAllConnections?.();
  await new Promise(r => server.close(r));
}
}
