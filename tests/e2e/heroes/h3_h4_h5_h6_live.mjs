#!/usr/bin/env node
/**
 * Live Chrome WebGPU E2E Proof & Reference WebGL2 Visual Equivalence for Hero Workloads
 * H3 (`webgl_animation_multiple`), H4 (`webgl_shadowmap_performance`),
 * H5 (`webgl_instancing_dynamic`), and H6 (`webgl_postprocessing_advanced`).
 *
 * For each unmodified upstream Three.js r186 hero application:
 *  1. Compiles unmodified source via `buildApplication(..., { routeWebGLRenderer: true, specializeNumeric: true })`
 *     and asserts `rendererRoute.routed === true` (`exactSites === 0`).
 *  2. Boots the emitted candidate artifact in headless Chrome WebGPU (leaving emitted JS/Wasm
 *     chunks untouched), asserting `webgpuContextCalls >= 1`, `webglContextCalls === 0`,
 *     `gpuSubmits >= 3`, `gpuErrors === []`, `scopedGpuErrors === []`, `pageErrors === []`,
 *     and `consoleErrors === []`.
 *  3. Runs unmodified upstream Three.js r186 on Chrome WebGL2 (`webglContextCalls >= 1`,
 *     `webgpuContextCalls === 0`, `gpuSubmits === 0`) with separate seeded scene and UUID streams
 *     and synchronized logical clock, comparing Candidate WebGPU vs Reference WebGL2 frames
 *     via 48x32 RGB grid MAE, RMSE, and mean RGB delta.
 *
 * Usage: node tests/e2e/heroes/h3_h4_h5_h6_live.mjs [H3|H4|H5|H6|all]
 */

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildApplication } from '../../../tools/ingest/build_application.mjs';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '../../..');
const UPSTREAM_DIR = path.join(REPO_ROOT, 'upstream/three.js');
const EVIDENCE_DIR = path.resolve(process.env.F3D_EVIDENCE_DIR || path.join(REPO_ROOT, 'evidence'), 'heroes');
fs.mkdirSync(EVIDENCE_DIR, { recursive: true });

const HEROES = {
  H3: {
    tag: 'H3',
    entryRel: 'examples/webgl_animation_multiple.html',
    bead: 'f3d-13-animation-math-geometry-closure-3cr.8',
    settleMs: 1200,
    interactiveCheck: 'h3_shared_skeleton',
  },
  H4: {
    tag: 'H4',
    entryRel: 'examples/webgl_shadowmap_performance.html',
    bead: 'f3d-17-passes-effects-histories-readbacks-0gf.6',
    settleMs: 1800,
    interactiveCheck: null,
    randomizedScene: true,
  },
  H5: {
    tag: 'H5',
    entryRel: 'examples/webgl_instancing_dynamic.html',
    bead: 'f3d-13-animation-math-geometry-closure-3cr.8',
    settleMs: 1000,
    interactiveCheck: null,
    randomizedScene: true,
  },
  H6: {
    tag: 'H6',
    entryRel: 'examples/webgl_postprocessing_advanced.html',
    bead: 'f3d-17-passes-effects-histories-readbacks-0gf.6',
    settleMs: 1400,
    interactiveCheck: null,
  },
};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.bin': 'application/octet-stream',
  '.ico': 'image/x-icon',
};

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Could not locate Chrome binary (set CHROME_BIN)');
}

function buildHarnessScript(mode, settleMs, interactiveCheck) {
  return `<script>
(() => {
  const MODE = ${JSON.stringify(mode)};
  const SETTLE_MS = ${Number(settleMs)};
  const INTERACTIVE_CHECK = ${JSON.stringify(interactiveCheck)};
  const GRID_W = 48;
  const GRID_H = 32;

  // Match the flagship runner. Different helper allocations consume UUIDs
  // before the application chooses the first instance color or motion seed.
  const random = {scene: 0, uuid: 0};
  const stream = seed => () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const sceneRandom = stream(0x12345678), uuidRandom = stream(0x9e3779b9);
  Math.random = () => {
    if (new Error().stack?.includes('generateUUID')) { random.uuid++; return uuidRandom(); }
    random.scene++; return sceneRandom();
  };

  const obs = {
    mode: MODE,
    webgpuContextCalls: 0,
    webglContextCalls: 0,
    gpuSubmits: 0,
    gpuRenderPasses: 0,
    curTexCalls: 0,
    framesRendered: 0,
    gpuErrors: [],
    scopedGpuErrors: [],
    pageErrors: [],
    consoleErrors: [],
    device: null,
    gl: null,
    curTex: null,
    lastFormat: null,
    captureBuf: null,
    captureW: 0,
    captureH: 0,
    captureBpr: 0,
    captureMapped: false,
    wantCapture: false,
    captureFrameNum: null,
    captureSubmits: 0,
    origCreateEnc: null,
    origSub: null,
    origPushScope: null,
    origPopScope: null,
  };
  window.__F3D_HERO_OBS__ = obs;

  window.addEventListener('error', (ev) => {
    obs.pageErrors.push(String(ev.error?.stack ?? ev.message ?? ev));
  });
  window.addEventListener('unhandledrejection', (ev) => {
    obs.pageErrors.push('unhandledrejection: ' + String(ev.reason?.stack ?? ev.reason));
  });
  const origConsoleErr = console.error.bind(console);
  console.error = (...args) => {
    obs.consoleErrors.push(args.map((a) => String(a)).join(' '));
    origConsoleErr(...args);
  };

  // Track in-flight fetch/XHR asset loads (GLB models, JSON fonts, textures) so both
  // Reference WebGL2 and Candidate WebGPU wait until all scene assets finish loading!
  let pendingNetwork = 0;
  let totalNetworkCompleted = 0;
  const origFetch = window.fetch.bind(window);
  window.fetch = (...args) => {
    const url = typeof args[0] === 'string' ? args[0] : (args[0]?.url ?? '');
    if (url.includes('__f3d_hero_report')) return origFetch(...args);
    pendingNetwork++;
    return origFetch(...args).finally(() => {
      pendingNetwork = Math.max(0, pendingNetwork - 1);
      totalNetworkCompleted++;
    });
  };
  const origXhrSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (...args) {
    pendingNetwork++;
    this.addEventListener('loadend', () => {
      pendingNetwork = Math.max(0, pendingNetwork - 1);
      totalNetworkCompleted++;
    }, { once: true });
    return origXhrSend.apply(this, args);
  };

  // Synchronized logical clock: frozen during async asset/GPU boot, stepped once to t = 0.5s
  // Override both performance.now() and Date.now() (used by H6 LeePerrySmith head rotation).
  let virtualTimeMs = 1000;
  const origPerfNow = performance.now.bind(performance);
  performance.now = () => virtualTimeMs;
  Date.now = () => 1700000000000 + Math.floor(virtualTimeMs);
  const origRaf = window.requestAnimationFrame.bind(window);
  function beginFrame() {
    obs.framesRendered += 1;
    if (MODE === 'candidate' && obs.wantCapture && !obs.captureMapped) {
      if (obs.captureFrameNum === null) {
        obs.captureFrameNum = obs.framesRendered;
      } else {
        obs.wantCapture = false;
        obs.captureFrameNum = null;
      }
    }
  }
  if (MODE === 'candidate') {
    // A browser tick can arrive while the previous application callback is
    // still draining. End the capture at the next actual animation callback,
    // after all four H6 composers have submitted their quadrants.
    const events = window.__THREE_DEVTOOLS__ = new EventTarget();
    events.addEventListener('observe', function observe({detail: renderer}) {
      if (!renderer?.isF3DRenderer) return;
      events.removeEventListener('observe', observe);
      const setLoop = renderer.setAnimationLoop;
      renderer.setAnimationLoop = function (cb) {
        return setLoop.call(this, cb && function (...args) {
          beginFrame();
          return cb.apply(this, args);
        });
      };
    });
  }
  window.requestAnimationFrame = (cb) => origRaf(() => {
    if (MODE === 'reference') beginFrame();
    cb(virtualTimeMs);
  });

  if (navigator.gpu && GPUAdapter?.prototype?.requestDevice) {
    const origReq = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const dev = await origReq.apply(this, args);
      obs.device = dev;
      dev.addEventListener('uncapturederror', (e) => {
        obs.gpuErrors.push(String(e.error?.message ?? e.error));
      });
      const origPushScope = dev.pushErrorScope.bind(dev);
      const origPopScope = dev.popErrorScope.bind(dev);
      obs.origPushScope = origPushScope;
      obs.origPopScope = origPopScope;
      dev.popErrorScope = () => origPopScope().then((err) => {
        if (err) obs.scopedGpuErrors.push(String(err.message ?? err));
        return err;
      });
      const origCreateEnc = dev.createCommandEncoder.bind(dev);
      obs.origCreateEnc = origCreateEnc;
      dev.createCommandEncoder = (...eArgs) => {
        const enc = origCreateEnc(...eArgs);
        const origBeginRp = enc.beginRenderPass.bind(enc);
        enc.beginRenderPass = (desc) => {
          obs.gpuRenderPasses += 1;
          return origBeginRp(desc);
        };
        return enc;
      };
      const origSub = dev.queue.submit.bind(dev.queue);
      obs.origSub = origSub;
      dev.queue.submit = (cmds) => {
        obs.gpuSubmits += 1;
        origSub(cmds);
        // Copy every swapchain submit belonging to the latched application frame
        // (covers sync + microtask multi-pass frames like H4 clear+render and H6 4-quadrant EffectComposers).
        if (MODE === 'candidate' && obs.wantCapture && obs.captureFrameNum === obs.framesRendered && obs.curTex && obs.device && !obs.captureMapped) {
          const w = obs.curTex.width;
          const h = obs.curTex.height;
          if (w > 0 && h > 0) {
            const bpr = Math.ceil((w * 4) / 256) * 256;
            if (!obs.captureBuf || obs.captureW !== w || obs.captureH !== h) {
              obs.captureBuf?.destroy?.();
              obs.captureBuf = obs.device.createBuffer({
                size: bpr * h,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              obs.captureW = w;
              obs.captureH = h;
              obs.captureBpr = bpr;
            }
            origPushScope('validation');
            const enc = origCreateEnc();
            enc.copyTextureToBuffer(
              { texture: obs.curTex },
              { buffer: obs.captureBuf, bytesPerRow: bpr, rowsPerImage: h },
              [w, h, 1],
            );
            origSub([enc.finish()]);
            origPopScope().then((err) => {
              if (err) obs.gpuErrors.push('[capture] ' + String(err.message ?? err));
            });
            obs.captureSubmits++;
          }
        }
      };
      return dev;
    };
  }

  const origGetCtx = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
    if (type === 'webgpu') {
      obs.webgpuContextCalls += 1;
      const ctx = origGetCtx.call(this, type, ...rest);
      if (ctx && !ctx.__f3dHooked) {
        ctx.__f3dHooked = true;
        const origConfig = ctx.configure.bind(ctx);
        ctx.configure = (cfg) => origConfig({
          ...cfg,
          usage: (cfg.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC,
        });
        const origCur = ctx.getCurrentTexture.bind(ctx);
        ctx.getCurrentTexture = () => {
          obs.curTexCalls += 1;
          const tex = origCur();
          obs.curTex = tex;
          obs.lastFormat = tex?.format ?? obs.lastFormat;
          queueMicrotask(() => { if (obs.curTex === tex) obs.curTex = null; });
          return tex;
        };
      }
      return ctx;
    }
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      obs.webglContextCalls += 1;
      if (MODE === 'reference') {
        const opts = { ...(rest[0] && typeof rest[0] === 'object' ? rest[0] : {}), preserveDrawingBuffer: true };
        const gl = origGetCtx.call(this, type, opts);
        obs.gl = gl;
        return gl;
      }
    }
    return origGetCtx.call(this, type, ...rest);
  };

  async function waitFrames(n) {
    const start = obs.framesRendered;
    const deadline = origPerfNow() + 15000;
    while (obs.framesRendered - start < n && origPerfNow() < deadline) {
      await new Promise((r) => setTimeout(r, 20));
    }
    if (obs.framesRendered - start < n) throw new Error('Timed out waiting for animation callbacks');
  }

  function summarizePixels(raw, w, h, bpr, isBgra, flipY) {
    let sumR = 0, sumG = 0, sumB = 0;
    let nonZeroPixels = 0;
    let varianceSum = 0;
    const sampleY0 = Math.min(64, Math.floor(h * 0.12));
    const sampleX0 = Math.min(96, Math.floor(w * 0.12));
    const sampleX1 = Math.max(sampleX0 + 16, w - Math.min(260, Math.floor(w * 0.30)));
    const samples = [];
    for (let y = sampleY0; y < h; y += 2) {
      const sy = flipY ? (h - 1 - y) : y;
      const row = sy * bpr;
      for (let x = sampleX0; x < sampleX1; x += 2) {
        const o = row + x * 4;
        const r = isBgra ? raw[o + 2] : raw[o + 0];
        const g = raw[o + 1];
        const b = isBgra ? raw[o + 0] : raw[o + 2];
        sumR += r; sumG += g; sumB += b;
        if (r > 2 || g > 2 || b > 2) nonZeroPixels += 1;
        samples.push((r + g + b) / 3);
      }
    }
    const n = Math.max(1, samples.length);
    const meanLuma = samples.reduce((a, b) => a + b, 0) / n;
    for (let i = 0; i < samples.length; i++) {
      const d = samples[i] - meanLuma;
      varianceSum += d * d;
    }
    const lumaStdDev = +Math.sqrt(varianceSum / n).toFixed(2);

    const grid = new Array(GRID_W * GRID_H * 3);
    const ySpan = Math.max(1, h - sampleY0);
    const xSpan = Math.max(1, sampleX1 - sampleX0);
    for (let gy = 0; gy < GRID_H; gy++) {
      const y0 = sampleY0 + Math.floor((gy * ySpan) / GRID_H);
      const y1 = sampleY0 + Math.max(y0 - sampleY0 + 1, Math.floor(((gy + 1) * ySpan) / GRID_H));
      for (let gx = 0; gx < GRID_W; gx++) {
        const x0 = sampleX0 + Math.floor((gx * xSpan) / GRID_W);
        const x1 = sampleX0 + Math.max(x0 - sampleX0 + 1, Math.floor(((gx + 1) * xSpan) / GRID_W));
        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (let y = y0; y < y1; y += 2) {
          const sy = flipY ? (h - 1 - y) : y;
          const row = sy * bpr;
          for (let x = x0; x < x1; x += 2) {
            const o = row + x * 4;
            sr += isBgra ? raw[o + 2] : raw[o + 0];
            sg += raw[o + 1];
            sb += isBgra ? raw[o + 0] : raw[o + 2];
            cnt++;
          }
        }
        const gi = (gy * GRID_W + gx) * 3;
        grid[gi] = Math.round(sr / Math.max(1, cnt));
        grid[gi + 1] = Math.round(sg / Math.max(1, cnt));
        grid[gi + 2] = Math.round(sb / Math.max(1, cnt));
      }
    }
    return {
      width: w,
      height: h,
      nonZeroPixels,
      lumaStdDev,
      meanRgb: [+(sumR / n).toFixed(2), +(sumG / n).toFixed(2), +(sumB / n).toFixed(2)],
      grid,
    };
  }

  async function captureFrame() {
    if (MODE === 'reference') {
      await waitFrames(2);
      const gl = obs.gl;
      if (!gl || !gl.drawingBufferWidth || !gl.drawingBufferHeight) {
        return { width: 0, height: 0, nonZeroPixels: 0, lumaStdDev: 0, meanRgb: [0, 0, 0], grid: [] };
      }
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      const raw = new Uint8Array(w * h * 4);
      gl.finish();
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
      return summarizePixels(raw, w, h, w * 4, false, true);
    }
    obs.captureSubmits = 0;
    obs.captureFrameNum = null;
    obs.wantCapture = true;
    const capDeadline = origPerfNow() + 15000;
    while (obs.wantCapture && origPerfNow() < capDeadline) {
      await waitFrames(1);
    }
    if (obs.wantCapture) throw new Error('Timed out waiting for a complete animation frame');
    if (!obs.captureSubmits || !obs.device || !obs.captureBuf || obs.captureW === 0 || obs.captureH === 0) {
      return { width: 0, height: 0, nonZeroPixels: 0, lumaStdDev: 0, meanRgb: [0, 0, 0], grid: [] };
    }
    await obs.device.queue.onSubmittedWorkDone();
    obs.captureMapped = true;
    await obs.captureBuf.mapAsync(GPUMapMode.READ);
    try {
      const raw = new Uint8Array(obs.captureBuf.getMappedRange());
      const isBgra = obs.lastFormat === 'bgra8unorm' || obs.lastFormat === 'bgra8unorm-srgb';
      return { ...summarizePixels(raw, obs.captureW, obs.captureH, obs.captureBpr, isBgra, false),
        submits: obs.captureSubmits };
    } finally {
      obs.captureBuf.unmap();
      obs.captureMapped = false;
    }
  }

  window.addEventListener('load', async () => {
    try {
      const loadStart = origPerfNow();
      const deadline = loadStart + 25000;
      const ready = () => pendingNetwork === 0 &&
        (MODE === 'reference' ? (obs.webglContextCalls >= 1 && obs.framesRendered >= 3) : obs.curTexCalls >= 2);
      while ((!ready() || (origPerfNow() - loadStart) < SETTLE_MS) && origPerfNow() < deadline) {
        await new Promise((r) => setTimeout(r, 50));
      }
      if (!ready()) throw new Error('Timed out waiting for scene readiness');
      await waitFrames(3);
      // Advance logical time by +500ms once so animated models/instances settle at identical pose
      virtualTimeMs = 1500;
      await waitFrames(4);
      const frame1 = await captureFrame();

      // Advance logical time again (+500ms) to confirm live animation progresses cleanly
      virtualTimeMs = 2000;
      await waitFrames(3);
      const frame2 = await captureFrame();

      let interactive = null;
      if (MODE === 'candidate' && INTERACTIVE_CHECK === 'h3_shared_skeleton') {
        const cb = document.querySelector('.lil-gui input[type="checkbox"]');
        if (cb) {
          const errBefore = obs.gpuErrors.length + obs.scopedGpuErrors.length + obs.pageErrors.length;
          cb.click();
          await waitFrames(3);
          const fToggle = await captureFrame();
          interactive = {
            control: 'sharedSkeleton',
            checked: cb.checked,
            newErrors: (obs.gpuErrors.length + obs.scopedGpuErrors.length + obs.pageErrors.length) - errBefore,
            lumaStdDev: fToggle.lumaStdDev,
            meanRgb: fToggle.meanRgb,
          };
        } else {
          interactive = { control: 'sharedSkeleton', found: false };
        }
      }

      await fetch('/__f3d_hero_report', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          ok: true,
          mode: MODE,
          random,
          userAgent: navigator.userAgent,
          webgpuContextCalls: obs.webgpuContextCalls,
          webglContextCalls: obs.webglContextCalls,
          gpuSubmits: obs.gpuSubmits,
          gpuRenderPasses: obs.gpuRenderPasses,
          curTexCalls: obs.curTexCalls,
          framesRendered: obs.framesRendered,
          totalNetworkCompleted,
          gpuErrors: obs.gpuErrors,
          scopedGpuErrors: obs.scopedGpuErrors,
          pageErrors: obs.pageErrors,
          consoleErrors: obs.consoleErrors,
          frame1,
          frame2,
          interactive,
        }),
      });
    } catch (err) {
      await fetch('/__f3d_hero_report', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          ok: false,
          mode: MODE,
          error: String(err?.stack ?? err),
          gpuErrors: obs.gpuErrors,
          scopedGpuErrors: obs.scopedGpuErrors,
          pageErrors: obs.pageErrors,
        }),
      });
    }
  });
})();
</script>`;
}

function diffGrids(refFrame, candFrame) {
  if (!refFrame?.grid?.length || !candFrame?.grid?.length || refFrame.grid.length !== candFrame.grid.length) {
    return { comparable: false };
  }
  const nCells = refFrame.grid.length / 3;
  let absSum = 0, sqSum = 0, maxChannelDiff = 0;
  for (let i = 0; i < nCells; i++) {
    const o = i * 3;
    const dr = Math.abs(refFrame.grid[o] - candFrame.grid[o]);
    const dg = Math.abs(refFrame.grid[o + 1] - candFrame.grid[o + 1]);
    const db = Math.abs(refFrame.grid[o + 2] - candFrame.grid[o + 2]);
    const m = Math.max(dr, dg, db);
    if (m > maxChannelDiff) maxChannelDiff = m;
    absSum += dr + dg + db;
    sqSum += dr * dr + dg * dg + db * db;
  }
  return {
    comparable: true,
    mae: +(absSum / (nCells * 3)).toFixed(2),
    rmse: +(Math.sqrt(sqSum / (nCells * 3))).toFixed(2),
    maxChannelDiff,
    refMeanRgb: refFrame.meanRgb,
    candMeanRgb: candFrame.meanRgb,
    refLumaStdDev: refFrame.lumaStdDev,
    candLumaStdDev: candFrame.lumaStdDev,
  };
}

async function runBrowser(rootDir, htmlRel, mode, settleMs, interactiveCheck) {
  let resolveReport;
  const reportPromise = new Promise((r) => { resolveReport = r; });
  const harness = buildHarnessScript(mode, settleMs, interactiveCheck);
  const targetRel = path.posix.normalize(htmlRel);

  const server = http.createServer((req, res) => {
    let urlPath;
    try {
      urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
    } catch {
      res.writeHead(400);
      res.end('Bad Request');
      return;
    }
    if (req.method === 'POST' && urlPath === '/__f3d_hero_report') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        try { resolveReport(JSON.parse(body)); } catch (e) { resolveReport({ ok: false, error: String(e) }); }
      });
      return;
    }
    const cleanRel = path.posix.normalize(urlPath === '/' ? targetRel : urlPath.replace(/^\/+/, ''));
    const full = path.resolve(rootDir, cleanRel);
    if (!(full === rootDir || full.startsWith(rootDir + path.sep)) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end(`Not found: ${cleanRel}`);
      return;
    }
    if (cleanRel === targetRel) {
      const html = fs.readFileSync(full, 'utf8');
      const injected = html.replace('<head>', `<head>\n${harness}`);
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(injected);
      return;
    }
    res.writeHead(200, { 'content-type': MIME[path.extname(full)] ?? 'application/octet-stream' });
    fs.createReadStream(full).pipe(res);
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/${targetRel}`;
  let proc = null, userDataDir = null, timer = null;
  try {
    userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), `f3d-hero-${mode}-`));
    proc = spawn(findChromeBinary(), [
      '--headless=new',
      '--no-sandbox',
      '--disable-gpu-sandbox',
      '--enable-unsafe-webgpu',
      '--use-gl=angle',
      '--use-angle=metal',
      '--enable-features=Vulkan,WebGPU',
      '--ignore-gpu-blocklist',
      '--window-size=800,600',
      `--user-data-dir=${userDataDir}`,
      url,
    ], { stdio: 'ignore' });
    return await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error(`Hero ${mode} sweep timed out (90s)`)), 90000);
        timer.unref?.();
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
    if (proc) proc.kill('SIGKILL');
    if (userDataDir) { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {} }
    server.closeAllConnections?.();
    server.close();
  }
}

async function runHero(hero) {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), `f3d-${hero.tag.toLowerCase()}-out-`));
  try {
    const entry = path.join(UPSTREAM_DIR, hero.entryRel);
    const buildRes = await buildApplication(entry, outDir, {
      documentRoot: UPSTREAM_DIR,
      packageRootUrl: UPSTREAM_DIR,
      routeWebGLRenderer: true,
      specializeNumeric: true,
    });
    const buildSummary = {
      routed: Boolean(buildRes.rendererRoute?.routed),
      routeReason: buildRes.rendererRoute?.reason ?? null,
      targets: (buildRes.rendererRoute?.targets ?? []).map((t) => t.exportName),
      exactSites: buildRes.rendererRoute?.exactConstructionSites?.length ?? 0,
      postprocessingTransforms: buildRes.rendererRoute?.postprocessingTransforms?.length ?? 0,
      emittedCount: buildRes.emittedFiles?.length ?? 0,
    };
    assert.equal(buildSummary.routed, true, `${hero.tag} must route WebGLRenderer to new WebGPU backend (got ${buildSummary.routeReason})`);
    assert.equal(buildSummary.exactSites, 0, `${hero.tag} must have 0 exact-backend construction sites`);

    const cand = await runBrowser(outDir, buildRes.htmlFile, 'candidate', hero.settleMs, hero.interactiveCheck);
    const ref = await runBrowser(UPSTREAM_DIR, hero.entryRel, 'reference', hero.settleMs, null);
    const frame1Diff = diffGrids(ref.frame1, cand.frame1);
    const frame2Diff = diffGrids(ref.frame2, cand.frame2);

    const strip = (s) => ({
      ...s,
      frame1: s.frame1 ? (({ grid, ...r }) => r)(s.frame1) : null,
      frame2: s.frame2 ? (({ grid, ...r }) => r)(s.frame2) : null,
    });

    const summary = {
      tag: hero.tag,
      entry: hero.entryRel,
      bead: hero.bead,
      build: buildSummary,
      candidate: strip(cand),
      reference: strip(ref),
      frame1Diff,
      frame2Diff,
    };
    const outPath = path.join(EVIDENCE_DIR, `${hero.tag.toLowerCase()}_live_chrome.json`);
    fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    console.log(`[hero:${hero.tag}]`, JSON.stringify({
      build: buildSummary,
      candGpu: {
        webgpu: cand.webgpuContextCalls,
        webgl: cand.webglContextCalls,
        submits: cand.gpuSubmits,
        passes: cand.gpuRenderPasses,
        gpuErrors: cand.gpuErrors,
        scopedGpuErrors: cand.scopedGpuErrors,
        pageErrors: cand.pageErrors,
        consoleErrors: cand.consoleErrors,
        interactive: cand.interactive,
      },
      refGl: {
        webgpu: ref.webgpuContextCalls,
        webgl: ref.webglContextCalls,
        pageErrors: ref.pageErrors,
      },
      frame1Diff,
      frame2Diff,
      evidence: outPath,
    }, null, 2));

    assert.equal(cand.ok, true, cand.error ?? `${hero.tag} candidate failed`);
    assert.ok(cand.webgpuContextCalls >= 1, `${hero.tag} must run through WebGPU`);
    assert.equal(cand.webglContextCalls, 0, `${hero.tag} must not fall back to WebGL`);
    assert.ok(cand.gpuSubmits >= 3, `${hero.tag} must submit GPU frames`);
    assert.deepEqual(cand.gpuErrors, [], `${hero.tag} WebGPU uncaptured errors: ${JSON.stringify(cand.gpuErrors)}`);
    assert.deepEqual(cand.scopedGpuErrors, [], `${hero.tag} WebGPU scoped errors: ${JSON.stringify(cand.scopedGpuErrors)}`);
    assert.deepEqual(cand.pageErrors, [], `${hero.tag} page errors: ${JSON.stringify(cand.pageErrors)}`);
    assert.deepEqual(cand.consoleErrors, [], `${hero.tag} console errors: ${JSON.stringify(cand.consoleErrors)}`);
    assert.ok(cand.frame1?.lumaStdDev > 1.0, `${hero.tag} candidate rendered flat/blank image (stdDev=${cand.frame1?.lumaStdDev})`);

    assert.equal(ref.ok, true, ref.error ?? `${hero.tag} reference WebGL2 failed`);
    assert.equal(ref.webgpuContextCalls, 0);
    assert.ok(ref.webglContextCalls >= 1);
    if (hero.randomizedScene) {
      assert.ok(cand.random.uuid > 0 && ref.random.uuid > 0, `${hero.tag} UUID stream was not isolated`);
      assert.ok(ref.random.scene > 0, `${hero.tag} reference scene did not consume randomness`);
      assert.equal(cand.random.scene, ref.random.scene, `${hero.tag} scene random streams diverged`);
    }
    for (const [label, diff] of [['frame1', frame1Diff], ['frame2', frame2Diff]]) {
      assert.equal(diff.comparable, true, `${hero.tag} ${label} missing comparable grid`);
      assert.ok(diff.mae <= 8.0, `${hero.tag} ${label} MAE too high vs upstream WebGL2: ${diff.mae}/255`);
      assert.ok(diff.rmse <= 16.0, `${hero.tag} ${label} RMSE too high vs upstream WebGL2: ${diff.rmse}/255`);
      if (hero.randomizedScene) {
        const maxMeanDelta = Math.max(
          Math.abs(diff.refMeanRgb[0] - diff.candMeanRgb[0]),
          Math.abs(diff.refMeanRgb[1] - diff.candMeanRgb[1]),
          Math.abs(diff.refMeanRgb[2] - diff.candMeanRgb[2]),
        );
        const stdDelta = Math.abs(diff.refLumaStdDev - diff.candLumaStdDev);
        assert.ok(maxMeanDelta <= 8.0, `${hero.tag} ${label} mean RGB delta too high vs upstream WebGL2: ${maxMeanDelta.toFixed(2)}`);
        assert.ok(stdDelta <= 6.0, `${hero.tag} ${label} lumaStdDev delta too high vs upstream WebGL2: ${stdDelta.toFixed(2)}`);
      }
    }
    if (hero.interactiveCheck === 'h3_shared_skeleton') {
      assert.equal(cand.interactive?.newErrors, 0, 'H3 sharedSkeleton toggle triggered errors');
      assert.ok(cand.interactive?.lumaStdDev > 1.0, 'H3 sharedSkeleton toggle rendered blank');
    }
    return summary;
  } finally {
    try { fs.rmSync(outDir, { recursive: true, force: true }); } catch {}
  }
}

const arg = (process.argv[2] || 'all').toUpperCase();
const selected = arg === 'ALL' ? ['H3', 'H4', 'H5', 'H6'] : [arg];
for (const key of selected) {
  if (!HEROES[key]) throw new Error(`Unknown hero "${key}" (expected H3, H4, H5, H6, or all)`);
  await runHero(HEROES[key]);
}
console.log(`[heroes:${selected.join(',')}] PASS`);
