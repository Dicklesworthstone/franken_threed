#!/usr/bin/env node
/**
 * Live Chrome/Safari WebGPU E2E Proof for H2 (`webgl_marchingcubes.html`) Full Artifact
 * (F3D-11.2 + F3D-09.3 — First Product Gate & Complete Material/Control/Export Closure).
 *
 * 1. Builds the UNMODIFIED upstream `upstream/three.js/examples/webgl_marchingcubes.html`
 *    via `buildApplication(..., { routeWebGLRenderer: true, specializeNumeric: true })`.
 * 2. Anti-cheat renamed/reordered copy test: builds a copy with a different filename and
 *    renamed identifiers/declarations, asserting identical routing & MarchingCubes Wasm
 *    specialization reports (zero example-name or identifier cheating).
 * 3. Boots the emitted candidate H2 artifact in real headless Chrome WebGPU (with ZERO
 *    modifications to the emitted JS/Wasm chunks), proving at the hardware API boundary:
 *      - `webgl`/`webgl2` context requests === 0, `webgpu` context requests >= 1
 *      - Sweeps ALL 13 lil-GUI materials (`shiny`, `chrome`, `liquid`, `matte`, `flat`,
 *        `textured`, `colors`, `multiColors`, `plastic`, `toon1`, `toon2`, `hatching`, `dotted`)
 *        including all 4 legacy `ShaderMaterial` variants, reading back live GPU pixels and
 *        asserting 0 WebGPU validation errors, 0 JS errors, and non-empty distinct renders.
 *      - Compares the active mesh and pixels at all seven simulation controls against r186.
 * 4. Post-update CPU observation & semantic exporter parity (`GLTFExporter` & `OBJExporter`):
 *    verifies `geometry.attributes.position.array`, `normal.array`, `color.array`, `drawRange`,
 *    `matrixWorld`, and exported glTF/OBJ outputs from the specialized MarchingCubes module match
 *    unmodified upstream r186 MarchingCubes at the same logical frame.
 *
 * Archives structured evidence under `evidence/11.2/`.
 *
 * Usage: node tests/e2e/h2/full-artifact.mjs [chrome|safari] [--full-pixels]
 * --full-pixels also checks every RGB pixel using the H2 and strict renderer tolerances.
 * Set F3D_TEST_RUNTIME_PACKAGE to exercise the real routed Rust package.
 * Set F3D_TEST_H2_HTML to run the browser sweep on a standalone CLI build
 * made with the same options. The two source builds still check routing.
 */

import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { compareH2Pixels } from '../webgpu_renderer/h2_reference_probe.mjs';
import { buildApplication } from '../../../tools/ingest/build_application.mjs';
import { specializeMarchingCubesBase, specializeMarchingCubesModule } from '../../../tools/ingest/marching_cubes_specialization.mjs';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '../../..');
const UPSTREAM_DIR = path.join(REPO_ROOT, 'upstream/three.js');
const H2_ENTRY = path.join(UPSTREAM_DIR, 'examples/webgl_marchingcubes.html');
const BROWSER = process.argv.includes('safari') ? 'safari' : 'chrome';
const fullPixels = process.argv.includes('--full-pixels');
const rustPackage = process.env.F3D_TEST_RUNTIME_PACKAGE;
const runtimeOptions = rustPackage ? { specializeRustCore: true, rustWasmPkgDir: rustPackage } : {};
const EVIDENCE_DIR = path.resolve(process.env.F3D_EVIDENCE_DIR || path.join(REPO_ROOT, 'evidence'), '11.2');
fs.mkdirSync(EVIDENCE_DIR, { recursive: true });

const ALL_H2_MATERIALS = [
  'shiny', 'chrome', 'liquid', 'matte', 'flat', 'textured',
  'colors', 'multiColors', 'plastic', 'toon1', 'toon2', 'hatching', 'dotted',
];

// Include the prior intermediate probes, both bounds, the nearest legal
// midpoint and a return to the default before changing the next control.
const H2_CONTROLS = Object.entries({
  speed: [0.1, 4.05, 8, 1],
  numBlobs: [1, 16, 26, 50, 10],
  // A short slider drag replaces enough position and normal attributes to
  // exhaust the geometry budget if the renderer retains earlier buffers.
  resolution: [14, 36, 57, 100, ...Array.from({length: 14}, (_, i) => 14 + i), 28],
  isolation: [10, 110, 155, 300, 80],
  floor: [false, true], wallx: [true, false], wallz: [true, false],
}).flatMap(([name, values]) => values.map(value => [name, value]));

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

function launchChrome(args) {
  const proc = spawn(findChromeBinary(), args, {stdio: ['ignore', 'pipe', 'pipe']});
  // Drain diagnostics, but don't keep Node alive for crash reporters that
  // inherit the descriptors and outlive the browser.
  for (const name of ['stdout', 'stderr']) {
    proc[name].pipe(process[name], {end: false});
    proc[name].unref();
  }
  return proc;
}

function summarizeBuildReport(res) {
  const mc = res.numericSpecialization?.libraryKernels?.marchingCubes ?? null;
  return {
    routed: Boolean(res.rendererRoute?.routed),
    newDevicePreparation: res.rustCore?.newDevicePreparation,
    routeReason: res.rendererRoute?.reason ?? null,
    targets: (res.rendererRoute?.targets ?? []).map((t) => t.exportName),
    exactSites: res.rendererRoute?.exactConstructionSites?.length ?? 0,
    pretranslatedShaders: res.rendererRoute?.pretranslatedShaders ?? [],
    fixedMaterials: res.rendererRoute?.fixedMaterials ?? [],
    emittedCount: res.emittedFiles?.length ?? 0,
    marchingCubes: mc ? {
      compiledAddons: mc.compiledAddons,
      compiledFieldKernels: mc.compiledFieldKernels,
      compiledBallLoops: mc.compiledBallLoops,
      compiledBallBatch: Boolean(mc.modules?.[0]?.compiledBallBatch),
      wasmBytes: mc.modules?.[0]?.wasmBytes ?? 0,
    } : null,
  };
}

/**
 * Creates a renamed/reordered copy of H2 inside a temp directory under `examples/`
 * (never touching `upstream/three.js/`) to prove the compiler uses source semantics
 * rather than example filenames or identifier names.
 */
function buildRenamedH2Source(originalHtml) {
  let renamed = originalHtml
    .replace(/<title>[^<]*<\/title>/, '<title>Renamed Metaball IsoSurface App</title>')
    .replace(/\beffectController\b/g, 'simControlBag')
    .replace(/\bupdateCubes\b/g, 'rebuildIsoField')
    .replace(/\bgenerateMaterials\b/g, 'createSurfaceTable')
    .replace(/\bcreateShaderMaterial\b/g, 'buildCustomToonMat')
    .replace(/\bcurrent_material\b/g, 'activeSurfaceKey')
    .replace(/\bnumblobs\b/g, 'metaballCount')
    .replace(/\beffect\b/g, 'isoMesh')
    .replace(/\bsetupGui\b/g, 'initControlPanel');
  return renamed;
}

/**
 * Read-only instrumentation script injected into `<head>` ONLY by the test HTTP server
 * when loading the emitted H2 HTML in Chrome. Leaves emitted JS/Wasm chunks byte-for-byte
 * intact, observes hardware WebGPU vs WebGL context calls, captures rendered frames via
 * `getCurrentTexture` + `queue.submit`, drives the real lil-GUI buttons/inputs, and posts
 * a structured JSON report back to Node.
 */
function buildHarnessScript(mode) {
  return `<script>
(() => {
  const MODE = ${JSON.stringify(mode)};
  const GRID_W = 48;
  const GRID_H = 32;
  const obs = {
    mode: MODE,
    webgpuContextCalls: 0,
    webglContextCalls: 0,
    gpuSubmits: 0,
    shaderModules: 0,
    fixedPipelines: 0,
    programPipelines: 0,
    gpuRenderPasses: 0,
    gpuErrors: [],
    pageErrors: [],
    consoleErrors: [],
    scopedGpuErrors: [],
    device: null,
    gl: null,
    canvas: null,
    curTex: null,
    curTexCaptured: false,
    lastFormat: null,
    captureBuf: null,
    captureW: 0,
    captureH: 0,
    captureBpr: 0,
    captureMapped: false,
    wantCapture: false,
    origCreateEnc: null,
    origSub: null,
    origPushScope: null,
    origPopScope: null,
    framesRendered: 0,
  };
  window.__F3D_H2_OBS__ = obs;
  const glBuffers = new WeakMap();
  let meshDraw;
  // The H2 surface is the only non-indexed draw with these position/normal
  // streams. A cached bundle can execute many frames after it was recorded.
  if (MODE === 'candidate') {
    const pass = GPURenderPassEncoder.prototype, bundle = GPURenderBundleEncoder.prototype;
    const streams = new WeakMap(), recorded = new WeakMap();
    for (const proto of [pass, bundle]) {
      const { setVertexBuffer, draw } = proto;
      proto.setVertexBuffer = function (slot, buffer, ...args) {
        if (!streams.has(this)) streams.set(this, []);
        streams.get(this)[slot] = buffer;
        return setVertexBuffer.call(this, slot, buffer, ...args);
      };
      proto.draw = function (count, instances, start = 0) {
        const buffers = streams.get(this);
        if (buffers?.[0]?.size === 300000 * 12 && buffers[1]?.size === buffers[0].size) {
          const command = { start, count, buffers: buffers.slice() };
          if (proto === pass) meshDraw = command;
          else recorded.set(this, command);
        }
        return draw.apply(this, arguments);
      };
    }
    const { finish } = bundle, { executeBundles } = pass;
    bundle.finish = function (...args) {
      const result = finish.apply(this, args);
      if (recorded.has(this)) recorded.set(result, recorded.get(this));
      return result;
    };
    pass.executeBundles = function (bundles) {
      const list = Array.from(bundles);
      for (const item of list) if (recorded.has(item)) meshDraw = recorded.get(item);
      streams.delete(this);
      return executeBundles.call(this, list);
    };
  }
  // Observe the mesh the application actually renders, including in a packed
  // build where the module's private bindings cannot be imported by the test.
  const scenes = [];
  let observedRenderer;
  // Count the application runtime separately from generated numeric kernels.
  const cores = new Set();
  for (const name of ['instantiate', 'instantiateStreaming']) {
    const original = WebAssembly[name];
    if (!original) continue;
    WebAssembly[name] = function (...args) {
      const pending = Reflect.apply(original, this, args);
      pending.then(value => {
        const instance = value.instance ?? value;
        if (typeof instance.exports.wasmuniformpageallocator_new === 'function') cores.add(instance);
      }, () => {});
      return pending;
    };
  }
  window.__THREE_DEVTOOLS__ = new EventTarget();
  const observeScene = ({ detail }) => {
    if (detail.isScene) scenes.push(detail);
    if (detail.isWebGLRenderer) observedRenderer = detail;
  };
  window.__THREE_DEVTOOLS__.addEventListener('observe', observeScene);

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

  // Deterministic clock: stay frozen at 1000ms during boot so async WebGPU init and
  // sync WebGL2 init start from the EXACT same logical time (t = 0.0 -> step once to t = 0.5).
  let virtualTimeMs = 1000;
  const origPerfNow = performance.now.bind(performance);
  performance.now = () => virtualTimeMs;
  const origRaf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (cb) => origRaf(() => {
    obs.framesRendered += 1;
    obs.curTex = null;
    try {
      cb(virtualTimeMs);
    } finally {
      if (MODE === 'candidate' && obs.wantCapture && obs.curTex && obs.device && !obs.captureMapped && obs.origCreateEnc && obs.origSub) {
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
          obs.origPushScope('validation');
          const enc = obs.origCreateEnc();
          enc.copyTextureToBuffer(
            { texture: obs.curTex },
            { buffer: obs.captureBuf, bytesPerRow: bpr, rowsPerImage: h },
            [w, h, 1],
          );
          obs.origSub([enc.finish()]);
          obs.origPopScope().then((err) => {
            if (err) obs.gpuErrors.push('[capture] ' + String(err.message ?? err));
          });
          obs.curTexCaptured = true;
          obs.wantCapture = false;
        }
      }
      obs.curTex = null;
    }
  });

  // Intercept GPUAdapter.requestDevice to attach uncapturederror + render-pass/submit counters
  if (navigator.gpu && GPUAdapter?.prototype?.requestDevice) {
    const origReq = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const dev = await origReq.apply(this, args);
      obs.device = dev;
      const createShaderModule = dev.createShaderModule.bind(dev);
      dev.createShaderModule = desc => { obs.shaderModules++; return createShaderModule(desc); };
      for (const method of ['createRenderPipeline', 'createRenderPipelineAsync']) {
        const createPipeline = dev[method].bind(dev);
        dev[method] = desc => {
          if (desc.label?.includes('/lit-')) obs.fixedPipelines++;
          if (desc.vertex.entryPoint === 'f3d_vertex' && desc.depthStencil) obs.programPipelines++;
          return createPipeline(desc);
        };
      }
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
      };
      return dev;
    };
  }

  // Intercept canvas.getContext to prove WebGPU vs WebGL route and hook readback
  const origGetCtx = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
    if (type === 'webgpu') {
      obs.webgpuContextCalls += 1;
      obs.canvas = this;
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
          const tex = origCur();
          obs.curTex = tex;
          obs.lastFormat = tex?.format ?? obs.lastFormat;
          return tex;
        };
      }
      return ctx;
    }
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      obs.webglContextCalls += 1;
      obs.canvas = this;
      if (MODE === 'reference') {
        const opts = { ...(rest[0] && typeof rest[0] === 'object' ? rest[0] : {}), preserveDrawingBuffer: true };
        const gl = origGetCtx.call(this, type, opts);
        if (gl && gl !== obs.gl) {
          const allocate = gl.bufferData.bind(gl);
          gl.bufferData = (target, data, ...args) => {
            allocate(target, data, ...args);
            if (target === gl.ARRAY_BUFFER && ArrayBuffer.isView(data))
              glBuffers.set(data, gl.getParameter(gl.ARRAY_BUFFER_BINDING));
          };
        }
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
  }

  async function summarizePixels(raw, w, h, bpr, isBgra, flipY) {
    let litPixels = 0;
    let sumR = 0, sumG = 0, sumB = 0;
    let colorfulPixels = 0;
    let hash = 2166136261 >>> 0;
    const xEnd = Math.max(Math.floor(w * 0.65), 120);
    for (let y = 64; y < h; y += 2) {
      const sy = flipY ? (h - 1 - y) : y;
      const row = sy * bpr;
      for (let x = 0; x < xEnd; x += 2) {
        const o = row + x * 4;
        const r = isBgra ? raw[o + 2] : raw[o + 0];
        const g = raw[o + 1];
        const b = isBgra ? raw[o + 0] : raw[o + 2];
        sumR += r; sumG += g; sumB += b;
        if (r > 18 || g > 18 || b > 18) litPixels += 1;
        if (Math.max(r, g, b) - Math.min(r, g, b) > 20) colorfulPixels += 1;
        hash = Math.imul(hash ^ ((r & 0xf0) | ((g & 0xf0) << 4) | ((b & 0xf0) << 8)), 16777619) >>> 0;
      }
    }
    // Downsample region [0..xEnd) x [64..h) into a GRID_W x GRID_H RGB thumbnail for ref-vs-cand diffing
    const grid = new Array(GRID_W * GRID_H * 3);
    const ySpan = Math.max(1, h - 64);
    for (let gy = 0; gy < GRID_H; gy++) {
      const y0 = 64 + Math.floor((gy * ySpan) / GRID_H);
      const y1 = 64 + Math.max(y0 - 64 + 1, Math.floor(((gy + 1) * ySpan) / GRID_H));
      for (let gx = 0; gx < GRID_W; gx++) {
        const x0 = Math.floor((gx * xEnd) / GRID_W);
        const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * xEnd) / GRID_W));
        let sr = 0, sg = 0, sb = 0, n = 0;
        for (let y = y0; y < y1; y += 2) {
          const sy = flipY ? (h - 1 - y) : y;
          const row = sy * bpr;
          for (let x = x0; x < x1; x += 2) {
            const o = row + x * 4;
            sr += isBgra ? raw[o + 2] : raw[o + 0];
            sg += raw[o + 1];
            sb += isBgra ? raw[o + 0] : raw[o + 2];
            n++;
          }
        }
        const gi = (gy * GRID_W + gx) * 3;
        grid[gi] = Math.round(sr / Math.max(1, n));
        grid[gi + 1] = Math.round(sg / Math.max(1, n));
        grid[gi + 2] = Math.round(sb / Math.max(1, n));
      }
    }
    const sampleCount = Math.max(1, Math.ceil((h - 64) / 2) * Math.ceil(xEnd / 2));
    let rgbaGzip;
    if (${fullPixels}) {
      // Snapshot the mapped rows before unmap. GL starts at the bottom
      // and WebGPU can have both BGRA channels and row padding.
      const rgba = new Uint8Array(w * h * 4);
      for (let y = 0; y < h; y++) {
        const offset = (flipY ? h - 1 - y : y) * bpr;
        rgba.set(raw.subarray(offset, offset + w * 4), y * w * 4);
      }
      if (isBgra) for (let i = 0; i < rgba.length; i += 4) {
        const b = rgba[i]; rgba[i] = rgba[i + 2]; rgba[i + 2] = b;
      }
      const stream = new Blob([rgba]).stream().pipeThrough(new CompressionStream('gzip'));
      rgbaGzip = new Uint8Array(await new Response(stream).arrayBuffer()).toBase64();
    }
    return {
      rgbaGzip,
      width: w,
      height: h,
      litPixels,
      colorfulPixels,
      meanRgb: [+(sumR / sampleCount).toFixed(2), +(sumG / sampleCount).toFixed(2), +(sumB / sampleCount).toFixed(2)],
      signature: hash.toString(16).padStart(8, '0'),
      grid,
    };
  }

  async function captureFrameStats() {
    if (MODE === 'reference') {
      await waitFrames(1);
      const gl = obs.gl;
      if (!gl || !gl.drawingBufferWidth || !gl.drawingBufferHeight) {
        return { width: 0, height: 0, litPixels: 0, colorfulPixels: 0, meanRgb: [0, 0, 0], signature: 'empty', grid: [] };
      }
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      const raw = new Uint8Array(w * h * 4);
      gl.finish();
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
      return summarizePixels(raw, w, h, w * 4, false, true);
    }
    obs.curTexCaptured = false;
    obs.wantCapture = true;
    await waitFrames(1);
    obs.wantCapture = false;
    if (!obs.curTexCaptured || !obs.device || !obs.captureBuf || obs.captureW === 0 || obs.captureH === 0) {
      return { width: 0, height: 0, litPixels: 0, colorfulPixels: 0, meanRgb: [0, 0, 0], signature: 'empty', grid: [] };
    }
    await obs.device.queue.onSubmittedWorkDone();
    obs.captureMapped = true;
    await obs.captureBuf.mapAsync(GPUMapMode.READ);
    try {
      const raw = new Uint8Array(obs.captureBuf.getMappedRange());
      const isBgra = obs.lastFormat === 'bgra8unorm' || obs.lastFormat === 'bgra8unorm-srgb';
      return summarizePixels(raw, obs.captureW, obs.captureH, obs.captureBpr, isBgra, false);
    } finally {
      obs.captureBuf.unmap();
      obs.captureMapped = false;
    }
  }

  window.addEventListener('load', async () => {
    try {
      const loadStart = origPerfNow();
      // Wait for renderer init + GUI buttons + cube map / texture fetches
      const bootDeadline = loadStart + 20000;
      const ready = () => document.querySelector('.lil-gui button') &&
        (MODE === 'reference' ? (obs.webglContextCalls >= 1 && obs.framesRendered >= 3) : obs.gpuSubmits >= 3);
      while ((!ready() || (origPerfNow() - loadStart) < 500) && origPerfNow() < bootDeadline) {
        await new Promise((r) => setTimeout(r, 50));
      }
      await waitFrames(3);
      // Advance logical clock by exactly +1000ms ONCE (time = 0.5) so BOTH Reference WebGL2
      // and Candidate WebGPU render the EXACT same metaball configuration across all 13 materials!
      virtualTimeMs = 2000;
      await waitFrames(3);

      const materialsTarget = ${JSON.stringify(ALL_H2_MATERIALS)};
      const buttons = [...document.querySelectorAll('.lil-gui button')];
      const byLabel = new Map(buttons.map((btn) => [btn.textContent.trim(), btn]));

      const materialResults = [];
      const initialProgramPipelines = obs.programPipelines;
      const initialFixedPipelines = obs.fixedPipelines;
      for (const matName of materialsTarget) {
        const btn = byLabel.get(matName);
        if (!btn) {
          materialResults.push({ material: matName, foundButton: false, litPixels: 0, grid: [] });
          continue;
        }
        const errBefore = obs.gpuErrors.length + obs.scopedGpuErrors.length + obs.pageErrors.length;
        const submitsBefore = obs.gpuSubmits;
        const modulesBefore = obs.shaderModules;
        const fixedBefore = obs.fixedPipelines;
        const programsBefore = obs.programPipelines;
        btn.click();
        await waitFrames(2);
        const stats = await captureFrameStats();
        materialResults.push({
          material: matName,
          foundButton: true,
          submitsDelta: obs.gpuSubmits - submitsBefore,
          modulesCreated: obs.shaderModules - modulesBefore,
          fixedPipelinesCreated: obs.fixedPipelines - fixedBefore,
          programPipelinesCreated: obs.programPipelines - programsBefore,
          newErrors: (obs.gpuErrors.length + obs.scopedGpuErrors.length + obs.pageErrors.length) - errBefore,
          ...stats,
        });
      }

      // Use the same pinned writers on both sides. Keep animation time fixed
      // across their asynchronous work and hash the bytes before advancing.
      window.__THREE_DEVTOOLS__.removeEventListener('observe', observeScene);
      const { GLTFExporter } = await import('/__h2/GLTFExporter.js');
      const { OBJExporter } = await import('/__h2/OBJExporter.js');
      const hash = async value => {
        const bytes = typeof value === 'string' ? new TextEncoder().encode(value) : value;
        return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
          byte => byte.toString(16).padStart(2, '0')).join('');
      };
      const liveExports = [];
      const mesh = scenes.flatMap(s => s.children).find(o => typeof o.addBall === 'function');
      if (!mesh) throw new Error('H2 live MarchingCubes mesh missing from observed scenes');
      const publications = () => {
        const stats = observedRenderer?.info.f3d?.marchingCubesDiagnostics?.(mesh);
        if (!stats) return;
        const read = ({wasmCalls, rustWasmCalls, fallbackCalls}) => ({wasmCalls, rustWasmCalls, fallbackCalls});
        return {grid: read(stats), batch: read(stats.ballLoops),
          reused: stats.rustGridReuses, freshResets: stats.ballLoops.rustFreshResets,
          fusedResetBytes: stats.ballLoops.fusedResetBytes,
          direct: stats.ballLoops.rustDirectPublications,
          directMeshes: stats.rustDirectMeshes};
      };
      const beforeExports = publications();
      // Hash entire allocations, including the GPU-visible tail beyond drawRange.
      // Keep readback submissions out of the candidate work counters.
      async function residentStreams(names) {
        const { attributes, drawRange } = mesh.geometry;
        const hashes = {};
        if (MODE === 'reference') {
          const gl = obs.gl;
          for (const name of names) {
            const array = attributes[name].array, buffer = glBuffers.get(array);
            if (!buffer) throw Error('Missing WebGL buffer for ' + name);
            const bytes = new Uint8Array(array.byteLength);
            const previous = gl.getParameter(gl.COPY_READ_BUFFER_BINDING);
            try {
              gl.bindBuffer(gl.COPY_READ_BUFFER, buffer);
              gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, bytes);
            } finally { gl.bindBuffer(gl.COPY_READ_BUFFER, previous); }
            hashes[name] = await hash(bytes);
          }
          return hashes;
        }
        if (meshDraw?.count !== drawRange.count || meshDraw.start !== drawRange.start)
          throw Error('GPU draw ' + meshDraw?.start + '/' + meshDraw?.count + ' differs from ' + drawRange.start + '/' + drawRange.count);
        const sizes = names.map(name => attributes[name].array.byteLength);
        const staging = obs.device.createBuffer({ size: sizes.reduce((a,b) => a+b), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
          const enc = obs.origCreateEnc();
          let offset = 0;
          for (const [slot, size] of sizes.entries()) {
            const buffer = meshDraw.buffers[slot];
            if (buffer?.size !== size) throw Error('Unexpected vertex buffer size for ' + names[slot] + ': ' + meshDraw.buffers.map(b => b?.size));
            enc.copyBufferToBuffer(buffer, 0, staging, offset, size);
            offset += size;
          }
          obs.origSub([enc.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const bytes = staging.getMappedRange();
          offset = 0;
          for (const [slot, size] of sizes.entries()) {
            hashes[names[slot]] = await hash(new Uint8Array(bytes, offset, size));
            offset += size;
          }
          return hashes;
        } finally { staging.destroy(); }
      }
      byLabel.get('multiColors').click();
      for (const ms of [2000, 2500]) {
        meshDraw = undefined;
        virtualTimeMs = ms;
        await waitFrames(3);
        const { attributes, drawRange: { start, count } } = mesh.geometry;
        const active = {};
        for (const name of ['position', 'normal', 'color', 'uv']) {
          const { array, itemSize } = attributes[name];
          active[name] = await hash(array.subarray(start * itemSize, (start + count) * itemSize));
        }
        const obj = new OBJExporter().parse(mesh);
        const gltf = await new GLTFExporter().parseAsync(mesh, { binary: false });
        liveExports.push({ ms, start, count, active, resident: await residentStreams(['position', 'normal', 'uv', 'color']), world: mesh.matrixWorld.elements.slice(),
          obj: await hash(obj), gltf: await hash(gltf.buffers[0].uri) });
      }
      byLabel.get('dotted').click();
      await waitFrames(2);

      // Advance time only to exercise speed. Other inputs must change the
      // current mesh even when the simulation clock stays frozen.
      const controlResults = [];
      const controllers = [...document.querySelectorAll('.lil-gui .controller')];
      for (const [control, value] of ${JSON.stringify(H2_CONTROLS)}) {
        meshDraw = undefined;
        const el = controllers.find(el => el.querySelector('.name')?.textContent.trim() === control);
        const input = el?.querySelector('input');
        if (!input) throw new Error('Missing GUI control ' + control);
        const errBefore = obs.gpuErrors.length + obs.scopedGpuErrors.length + obs.pageErrors.length;
        const before = obs.gpuSubmits;
        if (typeof value === 'boolean') {
          if (input.checked !== value) input.click();
        } else {
          input.focus();
          input.value = String(value);
          input.dispatchEvent(new Event('input', { bubbles: true }));
          input.blur(); // lil-gui refreshes from the actual model on blur.
        }
        if (control === 'speed') virtualTimeMs += 200;
        await waitFrames(3);
        const stats = await captureFrameStats();
        const { attributes, drawRange: { start, count } } = mesh.geometry;
        const positions = await hash(attributes.position.array.subarray(start * 3, (start + count) * 3));
        controlResults.push({
          publications: publications(),
          control, found: true, value: input.type === 'checkbox' ? input.checked : Number(input.value),
          count, positions, resident: await residentStreams(['position', 'normal', 'uv']), resolution: mesh.resolution, isolation: mesh.isolation,
          submitsDelta: obs.gpuSubmits - before,
          newErrors: obs.gpuErrors.length + obs.scopedGpuErrors.length + obs.pageErrors.length - errBefore,
          ...stats,
        });
      }

      await fetch('/__f3d_h2_report', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          ok: true,
          mode: MODE,
          userAgent: navigator.userAgent,
          viewport: { width: innerWidth, height: innerHeight, pixelRatio: devicePixelRatio },
          webgpuContextCalls: obs.webgpuContextCalls,
          webglContextCalls: obs.webglContextCalls,
          gpuSubmits: obs.gpuSubmits,
          gpuRenderPasses: obs.gpuRenderPasses,
          framesRendered: obs.framesRendered,
          gpuErrors: obs.gpuErrors,
          scopedGpuErrors: obs.scopedGpuErrors,
          pageErrors: obs.pageErrors,
          consoleErrors: obs.consoleErrors,
          materialResults,
          initialProgramPipelines,
          initialFixedPipelines,
          runtimeInstances: cores.size,
          devicePreparation: observedRenderer?.info.f3d?.devicePreparation,
          pumpTurns: [...cores][0]?.exports.pump_turns?.(),
          pretranslatedShaders: observedRenderer?.info.f3d?.pretranslatedShaders ?? [],
          beforeExports,
          liveExports,
          controlResults,
        }),
      });
    } catch (err) {
      await fetch('/__f3d_h2_report', {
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

function compareFullFrame(reference, candidate) {
  const {width, height} = reference;
  const unpack = row => gunzipSync(Buffer.from(row.rgbaGzip, 'base64'), {maxOutputLength: width * height * 4});
  const a = unpack(reference), b = unpack(candidate);
  const metrics = compareH2Pixels(a, b, width, height);
  let changed = 0, above4 = 0, maxDelta = 0;
  for (let p = 0; p < a.length; p += 4) {
    const d = Math.max(Math.abs(a[p] - b[p]), Math.abs(a[p + 1] - b[p + 1]), Math.abs(a[p + 2] - b[p + 2]));
    if (d) changed++;
    if (d > 4) above4++;
    maxDelta = Math.max(maxDelta, d);
  }
  return {pixels: width * height, changed, above4, maxDelta, ...metrics};
}

function compareVisualGrids(refRows = [], candRows = []) {
  const name = row => row.material ?? row.control + '=' + row.value;
  const rows = [];
  for (const [index, cm] of candRows.entries()) {
    const rm = refRows[index];
    const label = cm.material ? { material: cm.material } : { control: name(cm) };
    if (!rm || name(cm) !== name(rm) || !rm.grid?.length || !cm.grid?.length || rm.grid.length !== cm.grid.length) {
      rows.push({ ...label, comparable: false });
      continue;
    }
    if (cm.width !== rm.width || cm.height !== rm.height) {
      rows.push({ ...label, comparable: false,
        reason: `canvas sizes differ (candidate ${cm.width}x${cm.height}, reference ${rm.width}x${rm.height})` });
      continue;
    }
    const nCells = rm.grid.length / 3;
    let absSum = 0, sqSum = 0, maxChannelDiff = 0;
    let inter = 0, union = 0;
    for (let i = 0; i < nCells; i++) {
      const o = i * 3;
      const rr = rm.grid[o], rg = rm.grid[o + 1], rb = rm.grid[o + 2];
      const cr = cm.grid[o], cg = cm.grid[o + 1], cb = cm.grid[o + 2];
      const dr = rr - cr, dg = rg - cg, db = rb - cb;
      const ad = Math.max(Math.abs(dr), Math.abs(dg), Math.abs(db));
      if (ad > maxChannelDiff) maxChannelDiff = ad;
      absSum += Math.abs(dr) + Math.abs(dg) + Math.abs(db);
      sqSum += dr * dr + dg * dg + db * db;
      const rLit = rr > 18 || rg > 18 || rb > 18;
      const cLit = cr > 18 || cg > 18 || cb > 18;
      if (rLit && cLit) inter++;
      if (rLit || cLit) union++;
    }
    const mae = +(absSum / (nCells * 3)).toFixed(2);
    const rmse = +(Math.sqrt(sqSum / (nCells * 3))).toFixed(2);
    const silhouetteIoU = +(union > 0 ? inter / union : 1).toFixed(4);
    rows.push({
      ...label,
      comparable: true,
      fullFrame: fullPixels ? compareFullFrame(rm, cm) : undefined,
      mae,
      rmse,
      maxChannelDiff,
      silhouetteIoU,
      refSignature: rm.signature,
      candSignature: cm.signature,
      refMeanRgb: rm.meanRgb,
      candMeanRgb: cm.meanRgb,
      refLitPixels: rm.litPixels,
      candLitPixels: cm.litPixels,
    });
  }
  return rows;
}

/**
 * Runs post-update CPU observation & semantic GLTFExporter / OBJExporter comparison
 * between the specialized MarchingCubes candidate module and unmodified upstream r186
 * MarchingCubes in Chrome at the exact same logical H2 animation frame (`t = 0.75`).
 */
async function runPostUpdateExportComparison(browser) {
  const rawMcSrc = fs.readFileSync(path.join(UPSTREAM_DIR, 'examples/jsm/objects/MarchingCubes.js'), 'utf8');
  const specializedMc = specializeMarchingCubesModule(rawMcSrc, {
    runtimeModule: '/tools/ingest/marching_cubes_adapter.mjs',
  });
  assert.equal(specializedMc.changed, true, 'specializeMarchingCubesModule must specialize pinned MarchingCubes.js');
  // The ordinary bundler registers real allocations in the pinned base module.
  // An isolated addon with an unregistered Mesh or material always falls back.
  const base = specializeMarchingCubesBase(fs.readFileSync(path.join(UPSTREAM_DIR, 'build/three.core.js'), 'utf8'), {
    runtimeModule: '/tools/ingest/marching_cubes_adapter.mjs',
  });
  assert.ok(base.changed && base.registeredClasses.includes('EventDispatcher'));

  const pageHtml = `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>H2 Post-Update Export & CPU Observation Parity</title>
<script type="importmap">
{
  "imports": {
    "three": "/upstream/three.js/build/three.module.js",
    "three/addons/": "/upstream/three.js/examples/jsm/"
  },
  "scopes": { "/__candidate/": { "three": "/__candidate/core.mjs" } }
}
</script>
</head>
<body>
<script type="module">
import * as THREE from 'three';
import { MarchingCubes as UpstreamMC } from 'three/addons/objects/MarchingCubes.js';
import * as Candidate from '/__candidate/core.mjs';
import { MarchingCubes as CandidateMC } from '/__candidate/mc.mjs';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';
import { installRustMarchingCubesField, marchingCubesDiagnostics } from '/tools/ingest/marching_cubes_adapter.mjs';

function stepH2(mc, time, numblobs, multiColors, Color) {
  mc.reset();
  const rainbow = [
    new Color(0xff0000), new Color(0xffbb00), new Color(0xffff00),
    new Color(0x00ff00), new Color(0x0000ff), new Color(0x9400bd), new Color(0xc800eb),
  ];
  const subtract = 12;
  const strength = 1.2 / ((Math.sqrt(numblobs) - 1) / 4 + 1);
  for (let i = 0; i < numblobs; i++) {
    const bx = Math.sin(i + 1.26 * time * (1.03 + 0.5 * Math.cos(0.21 * i))) * 0.27 + 0.5;
    const by = Math.abs(Math.cos(i + 1.12 * time * Math.cos(1.22 + 0.1424 * i))) * 0.77;
    const bz = Math.cos(i + 1.32 * time * 0.1 * Math.sin(0.92 + 0.53 * i)) * 0.27 + 0.5;
    if (multiColors) mc.addBall(bx, by, bz, strength, subtract, rainbow[i % 7]);
    else mc.addBall(bx, by, bz, strength, subtract);
  }
  mc.addPlaneY(2, 12);
  mc.addPlaneZ(2, 12);
  mc.update();
}

async function exportGltfJson(obj) {
  const exporter = new GLTFExporter();
  return new Promise((resolve, reject) => {
    exporter.parse(obj, resolve, reject, { binary: false });
  });
}

async function run() {
  const mat = new THREE.MeshPhongMaterial({ vertexColors: true });
  const refMc = new UpstreamMC(28, mat, true, true, 100000);
  const candMc = new CandidateMC(28, new Candidate.MeshPhongMaterial({ vertexColors: true }), true, true, 100000);
  for (const mc of [refMc, candMc]) {
    mc.isolation = 80;
    mc.position.set(12, -5, 7);
    mc.rotation.set(0.2, 0.4, 0.1);
    mc.scale.set(700, 700, 700);
    mc.enableUvs = true;
    mc.enableColors = true;
    mc.updateMatrixWorld(true);
  }

  // Adopt the same binary as the emitted application after one warm frame.
  for (const t of [0.1, 0.3, 0.5, 0.75]) {
    if (${Boolean(rustPackage)} && t === 0.3) {
      const runtime = await import('/__runtime/f3d_runtime.js');
      await runtime.default();
      if (!installRustMarchingCubesField(runtime)) throw new Error('Rust field ABI unavailable');
    }
    stepH2(refMc, t, 10, true, THREE.Color);
    stepH2(candMc, t, 10, true, Candidate.Color);
  }
  const { wasmCalls, rustWasmCalls, fallbackCalls, implementationOwner } = marchingCubesDiagnostics(candMc);

  const refCount = refMc.geometry.drawRange.count;
  const candCount = candMc.geometry.drawRange.count;
  const refPos = refMc.geometry.attributes.position.array;
  const candPos = candMc.geometry.attributes.position.array;
  const refNorm = refMc.geometry.attributes.normal.array;
  const candNorm = candMc.geometry.attributes.normal.array;
  const refCol = refMc.geometry.attributes.color.array;
  const candCol = candMc.geometry.attributes.color.array;
  const refUv = refMc.geometry.attributes.uv.array;
  const candUv = candMc.geometry.attributes.uv.array;

  let maxPosDelta = 0, maxNormDelta = 0, maxColDelta = 0, maxUvDelta = 0, maxMatDelta = 0;
  const floats = Math.min(refCount, candCount) * 3;
  for (let i = 0; i < floats; i++) {
    const dp = Math.abs(refPos[i] - candPos[i]); if (dp > maxPosDelta) maxPosDelta = dp;
    const dn = Math.abs(refNorm[i] - candNorm[i]); if (dn > maxNormDelta) maxNormDelta = dn;
    const dc = Math.abs(refCol[i] - candCol[i]); if (dc > maxColDelta) maxColDelta = dc;
  }
  const uvFloats = Math.min(refCount, candCount) * 2;
  for (let i = 0; i < uvFloats; i++) {
    const du = Math.abs(refUv[i] - candUv[i]); if (du > maxUvDelta) maxUvDelta = du;
  }
  for (let i = 0; i < 16; i++) {
    const dm = Math.abs(refMc.matrixWorld.elements[i] - candMc.matrixWorld.elements[i]);
    if (dm > maxMatDelta) maxMatDelta = dm;
  }

  // Export active MarchingCubes mesh via BOTH GLTFExporter and OBJExporter after accelerated updates!
  const refScene = new THREE.Scene(); refScene.add(refMc);
  const candScene = new THREE.Scene(); candScene.add(candMc);

  const [refGltf, candGltf] = await Promise.all([exportGltfJson(refScene), exportGltfJson(candScene)]);
  const objExp = new OBJExporter();
  const refObj = objExp.parse(refScene);
  const candObj = objExp.parse(candScene);

  const countObjLines = (txt, prefix) => txt.split('\\n').filter((l) => l.startsWith(prefix)).length;
  const gltfPosMaxDelta = (() => {
    const ra = refGltf.accessors?.find((a) => a.type === 'VEC3' && a.min && a.max);
    const ca = candGltf.accessors?.find((a) => a.type === 'VEC3' && a.min && a.max);
    if (!ra || !ca) return -1;
    let d = 0;
    for (let i = 0; i < 3; i++) {
      d = Math.max(d, Math.abs(ra.min[i] - ca.min[i]), Math.abs(ra.max[i] - ca.max[i]));
    }
    return d;
  })();

  return {
    ok: true,
    polygonizer: { wasmCalls, rustWasmCalls, fallbackCalls, implementationOwner },
    drawRange: { refCount, candCount, match: refCount === candCount && refCount > 0 },
    cpuObservations: {
      maxPosDelta,
      maxNormDelta,
      maxColDelta,
      maxUvDelta,
      maxMatDelta,
    },
    gltf: {
      format: 'gltf',
      refNodes: refGltf.nodes?.length ?? 0,
      candNodes: candGltf.nodes?.length ?? 0,
      refAccessors: refGltf.accessors?.length ?? 0,
      candAccessors: candGltf.accessors?.length ?? 0,
      refPrimVerts: refGltf.accessors?.[0]?.count ?? 0,
      candPrimVerts: candGltf.accessors?.[0]?.count ?? 0,
      boundsMaxDelta: gltfPosMaxDelta,
      buffersMatch: Boolean(refGltf.buffers?.[0]?.uri) && refGltf.buffers?.[0]?.uri === candGltf.buffers?.[0]?.uri,
    },
    obj: {
      format: 'obj',
      refVerts: countObjLines(refObj, 'v '),
      candVerts: countObjLines(candObj, 'v '),
      refNormals: countObjLines(refObj, 'vn '),
      candNormals: countObjLines(candObj, 'vn '),
      refFaces: countObjLines(refObj, 'f '),
      candFaces: countObjLines(candObj, 'f '),
      exactMatch: refObj === candObj,
    },
  };
}

run().then((res) => {
  fetch('/__export_report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(res) });
}).catch((err) => {
  fetch('/__export_report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ ok: false, error: String(err?.stack ?? err) }) });
});
</script>
</body>
</html>`;

  let resolveReport;
  const reportPromise = new Promise((r) => { resolveReport = r; });
  const server = http.createServer((req, res) => {
    let urlPath;
    try {
      urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
    } catch {
      res.writeHead(400);
      res.end('Bad Request');
      return;
    }
    if (req.method === 'POST' && urlPath === '/__export_report') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        try { resolveReport(JSON.parse(body)); } catch (e) { resolveReport({ ok: false, error: String(e) }); }
      });
      return;
    }
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(pageHtml);
      return;
    }
    if (urlPath === '/__candidate/mc.mjs' || urlPath === '/__candidate/core.mjs') {
      res.writeHead(200, { 'content-type': 'text/javascript; charset=utf-8' });
      res.end(urlPath === '/__candidate/mc.mjs' ? specializedMc.code : base.code);
      return;
    }
    if (rustPackage && ['/__runtime/f3d_runtime.js', '/__runtime/f3d_runtime_bg.wasm'].includes(urlPath)) {
      const file = path.join(rustPackage, path.basename(urlPath));
      res.writeHead(200, { 'content-type': MIME[path.extname(file)] });
      fs.createReadStream(file).pipe(res);
      return;
    }
    const rel = path.posix.normalize(urlPath.replace(/^\/+/, ''));
    const full = path.resolve(REPO_ROOT, rel);
    if ((full === REPO_ROOT || full.startsWith(REPO_ROOT + path.sep)) && fs.existsSync(full) && fs.statSync(full).isFile()) {
      res.writeHead(200, { 'content-type': MIME[path.extname(full)] ?? 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
      return;
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/`;
  let proc = null, userDataDir = null, timer = null;
  try {
    if (browser === 'safari') {
      execFileSync('open', ['-a', 'Safari', url]);
    } else {
      userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-h2-exp-'));
      proc = launchChrome([
        '--headless=new', '--no-sandbox', '--disable-gpu-sandbox',
        `--user-data-dir=${userDataDir}`, url,
      ]);
    }
    return await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error('H2 export parity timed out (45s)')), 45000);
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

async function runLiveSweep(rootDir, htmlRel, mode, browser, viewport) {
  let resolveReport;
  const reportPromise = new Promise((r) => { resolveReport = r; });
  const harnessScript = buildHarnessScript(mode);
  const targetRel = path.posix.normalize(htmlRel);
  // Safari's tab bar can change the height between launches. Follow the full
  // viewport as page zoom settles, then replay its CSS size for the reference.
  const framed = browser === 'safari';
  if (framed && viewport) {
    for (const n of [viewport.width, viewport.height]) assert.ok(Number.isSafeInteger(n) && n > 0);
  }
  // Resolve the writers' bare import independently of the application's import map.
  const writers = new Map();
  for (const file of ['GLTFExporter.js', 'OBJExporter.js', 'three.module.js', 'three.core.js']) {
    const writer = file.endsWith('Exporter.js');
    const source = await fs.promises.readFile(path.join(UPSTREAM_DIR, writer ? 'examples/jsm/exporters' : 'build', file), 'utf8');
    writers.set('/__h2/' + file, writer ? source.replace("from 'three';", "from './three.module.js';") : source);
  }

  const server = http.createServer((req, res) => {
    let urlPath;
    try {
      urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
    } catch {
      res.writeHead(400);
      res.end('Bad Request');
      return;
    }
    if (req.method === 'POST' && urlPath === '/__f3d_h2_report') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        try { resolveReport(JSON.parse(body)); } catch (e) { resolveReport({ ok: false, error: String(e) }); }
      });
      return;
    }
    if (framed && urlPath === '/__h2_viewport') {
      const size = viewport ? `width:${viewport.width}px;height:${viewport.height}px` : 'width:100vw;height:100vh';
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(`<!doctype html><style>body{margin:0;overflow:hidden}iframe{display:block;border:0;${size}}</style>
        <iframe src="/${targetRel.split('/').map(encodeURIComponent).join('/')}"></iframe>`);
      return;
    }
    if (writers.has(urlPath)) {
      res.writeHead(200, { 'content-type': MIME['.js'] });
      res.end(writers.get(urlPath));
      return;
    }
    const cleanRel = path.posix.normalize((urlPath === '/' ? targetRel : urlPath.replace(/^\/+/, '')));
    const full = path.resolve(rootDir, cleanRel);
    if (!(full === rootDir || full.startsWith(rootDir + path.sep)) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end(`Not found: ${cleanRel}`);
      return;
    }
    if (cleanRel === targetRel) {
      const html = fs.readFileSync(full, 'utf8');
      const injected = html.replace('<head>', `<head>\n${harnessScript}`);
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(injected);
      return;
    }
    res.writeHead(200, { 'content-type': MIME[path.extname(full)] ?? 'application/octet-stream' });
    fs.createReadStream(full).pipe(res);
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/${framed ? '__h2_viewport' : targetRel}`;

  let proc = null, userDataDir = null, timer = null;
  try {
    if (browser === 'safari') {
      execFileSync('open', ['-a', 'Safari', url]);
    } else {
      userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-h2-art-'));
      proc = launchChrome([
        '--headless=new',
        '--no-sandbox',
        '--disable-gpu-sandbox',
        '--enable-unsafe-webgpu',
        '--use-gl=angle',
        '--use-angle=metal',
        '--enable-features=Vulkan,WebGPU',
        '--ignore-gpu-blocklist',
        '--window-size=960,640',
        `--user-data-dir=${userDataDir}`,
        url,
      ]);
    }
    return await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error('H2 full-artifact browser sweep timed out (90s)')), 90000);
        timer.unref?.();
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
    if (proc) proc.kill('SIGKILL');
    if (browser === 'safari') {
      try {
        execFileSync('osascript', [
          '-e', `tell application "Safari" to close (every tab of every window whose URL starts with "http://127.0.0.1:${port}/")`,
        ], { stdio: 'ignore' });
      } catch {}
    }
    if (userDataDir) { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {} }
    server.closeAllConnections?.();
    server.close();
  }
}

// =========================================================================
// MAIN EXECUTION
// =========================================================================
const buildOutDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-h2-build-'));
const renamedDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-h2-renamed-src-'));
const renamedOutDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-h2-renamed-out-'));

try {
  // 1. Build unmodified upstream H2
  const buildRes = await buildApplication(H2_ENTRY, buildOutDir, {
    ...runtimeOptions,
    documentRoot: UPSTREAM_DIR,
    packageRootUrl: UPSTREAM_DIR,
    routeWebGLRenderer: true,
    specializeNumeric: true,
  });
  const origSummary = summarizeBuildReport(buildRes);

  // 2. Anti-cheat renamed copy build (never touches upstream/three.js/)
  // Stage document assets (CSS + textures) inside renamedDir so documentRoot containment
  // holds cleanly without symlinks, while importmap resolves pinned upstream Three.js via file:// URLs.
  fs.copyFileSync(path.join(UPSTREAM_DIR, 'examples/main.css'), path.join(renamedDir, 'main.css'));
  fs.mkdirSync(path.join(renamedDir, 'textures/cube/SwedishRoyalCastle'), { recursive: true });
  for (const fname of ['px.jpg', 'nx.jpg', 'py.jpg', 'ny.jpg', 'pz.jpg', 'nz.jpg']) {
    fs.copyFileSync(
      path.join(UPSTREAM_DIR, 'examples/textures/cube/SwedishRoyalCastle', fname),
      path.join(renamedDir, 'textures/cube/SwedishRoyalCastle', fname),
    );
  }
  fs.copyFileSync(
    path.join(UPSTREAM_DIR, 'examples/textures/uv_grid_opengl.jpg'),
    path.join(renamedDir, 'textures/uv_grid_opengl.jpg'),
  );
  const origHtml = fs.readFileSync(H2_ENTRY, 'utf8');
  const renamedSrc = buildRenamedH2Source(origHtml)
    .replace('"../build/three.module.js"', JSON.stringify(pathToFileURL(path.join(UPSTREAM_DIR, 'build/three.module.js')).href))
    .replace('"./jsm/"', JSON.stringify(pathToFileURL(path.join(UPSTREAM_DIR, 'examples/jsm')).href + '/'));
  const renamedEntry = path.join(renamedDir, 'totally_unrelated_metaballs.html');
  fs.writeFileSync(renamedEntry, renamedSrc, 'utf8');

  const renamedBuildRes = await buildApplication(renamedEntry, renamedOutDir, {
    ...runtimeOptions,
    documentRoot: renamedDir,
    packageRootUrl: UPSTREAM_DIR,
    routeWebGLRenderer: true,
    specializeNumeric: true,
  });
  const renamedSummary = summarizeBuildReport(renamedBuildRes);

  // 3. Live WebGPU execution of emitted H2 artifact sweeping 13 materials and seven controls
  const packed = process.env.F3D_TEST_H2_HTML;
  const liveRoot = packed ? path.join(buildOutDir, 'standalone') : buildOutDir;
  const liveEntry = packed ? 'index.html' : buildRes.htmlFile;
  if (packed) {
    // A missing module or texture must not resolve against either build tree.
    fs.mkdirSync(liveRoot);
    fs.copyFileSync(packed, path.join(liveRoot, liveEntry), fs.constants.COPYFILE_EXCL);
  }
  const liveSweep = await runLiveSweep(liveRoot, liveEntry, 'candidate', BROWSER);

  // 3b. Unmodified upstream r186 WebGL2 reference sweep at the EXACT same logical time (t = 0.5)
  const refSweep = await runLiveSweep(UPSTREAM_DIR, 'examples/webgl_marchingcubes.html', 'reference', BROWSER, liveSweep.viewport);
  const visualComparison = compareVisualGrids(refSweep.materialResults, liveSweep.materialResults);
  const controlComparison = compareVisualGrids(refSweep.controlResults, liveSweep.controlResults);

  // 4. Post-update CPU observation + GLTFExporter / OBJExporter semantic equivalence
  const exportParity = await runPostUpdateExportComparison(BROWSER);

  // Retain the comparisons, never the transported frames.
  const stripGrids = (sweep) => ({
    ...sweep,
    materialResults: (sweep.materialResults ?? []).map(({ grid, rgbaGzip, ...rest }) => rest),
    controlResults: (sweep.controlResults ?? []).map(({ grid, rgbaGzip, ...rest }) => rest),
  });

  const report = {
    suite: 'f3d-11.2-h2-full-artifact',
    browser: BROWSER,
    liveArtifact: packed ? 'standalone-html' : 'module-build',
    origBuild: origSummary,
    renamedCopyAntiCheat: {
      renamedBuild: renamedSummary,
      equivalentRoute: origSummary.routed === renamedSummary.routed && JSON.stringify(origSummary.targets) === JSON.stringify(renamedSummary.targets),
      equivalentMarchingCubes: JSON.stringify(origSummary.marchingCubes) === JSON.stringify(renamedSummary.marchingCubes),
    },
    liveSweep: stripGrids(liveSweep),
    refSweepSummary: {
      ok: refSweep.ok,
      viewport: refSweep.viewport,
      webgpuContextCalls: refSweep.webgpuContextCalls,
      webglContextCalls: refSweep.webglContextCalls,
      gpuSubmits: refSweep.gpuSubmits,
      pageErrors: refSweep.pageErrors,
      consoleErrors: refSweep.consoleErrors,
      liveExports: refSweep.liveExports,
      controlResults: stripGrids(refSweep).controlResults,
    },
    visualComparison,
    controlComparison,
    exportParity,
  };

  const outPath = path.join(EVIDENCE_DIR, `h2_full_artifact_${BROWSER}.json`);
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log(`[h2-full-artifact:${BROWSER}]`, JSON.stringify({
    origBuild: origSummary,
    renamedCopyAntiCheat: report.renamedCopyAntiCheat,
    webgpuContextCalls: liveSweep.webgpuContextCalls,
    webglContextCalls: liveSweep.webglContextCalls,
    gpuSubmits: liveSweep.gpuSubmits,
    gpuRenderPasses: liveSweep.gpuRenderPasses,
    gpuErrors: liveSweep.gpuErrors,
    scopedGpuErrors: liveSweep.scopedGpuErrors,
    pageErrors: liveSweep.pageErrors,
    consoleErrors: liveSweep.consoleErrors,
    visualComparison: visualComparison.map((v) => `${v.material}: IoU=${v.silhouetteIoU} MAE=${v.mae} RMSE=${v.rmse} ref=${JSON.stringify(v.refMeanRgb)} cand=${JSON.stringify(v.candMeanRgb)}`),
    controlsSummary: (liveSweep.controlResults ?? []).map((c) => `${c.control}:${c.found ? c.litPixels + 'px' : 'MISSING'}`),
    exportParity,
    evidence: outPath,
  }, null, 2));

  // Assertions
  assert.equal(origSummary.routed, true, 'H2 must route WebGLRenderer to new WebGPU backend');
  assert.equal(refSweep.runtimeInstances, 0);
  assert.equal(liveSweep.runtimeInstances, rustPackage ? 1 : 0);
  const exports = rustPackage ? WebAssembly.Module.exports(new WebAssembly.Module(
    fs.readFileSync(path.join(rustPackage, 'f3d_runtime_bg.wasm'))
  )) : [];
  const exported = name => exports.some(entry => entry.kind === 'function' && entry.name === name);
  const deviceTask = exported('f3d_request_device');
  if (deviceTask) {
    assert.equal(liveSweep.devicePreparation, 'rust-wasm-asupersync');
    assert.equal(origSummary.newDevicePreparation, liveSweep.devicePreparation);
    assert.ok(liveSweep.pumpTurns > 0, 'H2 device preparation must run on the application runtime');
  } else {
    assert.equal(origSummary.newDevicePreparation, rustPackage ? 'javascript-host' : undefined);
    assert.equal(liveSweep.devicePreparation, undefined);
  }
  assert.equal(origSummary.marchingCubes?.compiledAddons, 1, 'H2 must specialize MarchingCubes Wasm polygonizer');
  assert.equal(origSummary.marchingCubes?.compiledFieldKernels, 6, 'H2 must specialize all 6 field kernels');
  assert.equal(origSummary.marchingCubes?.compiledBallLoops, 1, 'H2 must specialize the updateCubes ball loop');
  assert.equal(report.renamedCopyAntiCheat.equivalentRoute, true, 'Renamed copy must get identical renderer route');
  assert.equal(report.renamedCopyAntiCheat.equivalentMarchingCubes, true, 'Renamed copy must get identical MarchingCubes specialization');

  assert.equal(liveSweep.ok, true, liveSweep.error ?? 'Live H2 artifact sweep failed');
  // Read the application's own mesh across controls. The separate export
  // comparison below constructs its own polygonizer and cannot prove this.
  let previousCalls = liveSweep.beforeExports;
  assert.ok(previousCalls, 'missing live numeric adapter');
  for (const {control, publications} of liveSweep.controlResults) {
    for (const stage of ['grid', 'batch']) {
      const now = publications[stage], prior = previousCalls[stage];
      const calls = now.wasmCalls - prior.wasmCalls;
      assert.ok(calls > 0, control + ' did not publish ' + stage);
      assert.equal(now.rustWasmCalls - prior.rustWasmCalls, rustPackage ? calls : 0, control + ' ' + stage);
      assert.equal(now.fallbackCalls, prior.fallbackCalls, control + ' ' + stage);
    }
    const batches = publications.batch.wasmCalls - previousCalls.batch.wasmCalls;
    if (exported('f3d_marching_cubes_begin_step')) {
      assert.equal(publications.reused - previousCalls.reused, batches, control + ' grid reuse');
      assert.equal(publications.freshResets - previousCalls.freshResets, batches, control + ' in-place reset reuse');
    }
    if (exported('f3d_marching_cubes_begin_step_into')) {
      assert.equal(publications.direct - previousCalls.direct, batches, control + ' direct publication');
      assert.ok(publications.fusedResetBytes > previousCalls.fusedResetBytes, control + ' field reset fusion');
    }
    if (exported('marchingcubesstep_publish_mesh'))
      assert.equal(publications.directMeshes - previousCalls.directMeshes, batches, control + ' direct mesh');
    previousCalls = publications;
  }
  const legacy = ['ToonShader1', 'ToonShader2', 'ToonShaderDotted', 'ToonShaderHatching'];
  const environment = ['MeshStandardMaterial.cubeUV', 'MeshLambertMaterial.CubeReflectionMapping',
    'MeshLambertMaterial.CubeRefractionMapping'];
  assert.deepEqual(origSummary.pretranslatedShaders.map(p => p.name).sort(), [...legacy, ...environment, 'MeshStandardMaterial'].sort());
  assert.deepEqual(renamedSummary.pretranslatedShaders, origSummary.pretranslatedShaders);
  assert.deepEqual(renamedSummary.fixedMaterials, origSummary.fixedMaterials);
  assert.deepEqual(origSummary.fixedMaterials.map(m => [m.name, m.materialSites]), [
    ['MeshPhongMaterial', 2], ['MeshLambertMaterial', 1], ['MeshPhongMaterial.map', 1], ['MeshPhongMaterial.vertexColors', 2],
  ]);
  for (const name of [...legacy, ...environment])
    assert.ok(liveSweep.pretranslatedShaders.includes(name), name + ' must consume its build-time WGSL');
  assert.ok(liveSweep.initialProgramPipelines >= 14, 'expect both windings for all seven prepared programs before selection');
  assert.equal(liveSweep.initialFixedPipelines, 8, 'expect both windings for all four fixed variants before selection');
  for (const m of liveSweep.materialResults) {
    assert.equal(m.programPipelinesCreated, 0, m.material + ' must reuse validated source pipelines');
    if (m.material !== 'shiny')
      assert.equal(m.modulesCreated, 0, m.material + ' must reuse the warmed device modules');
    assert.equal(m.fixedPipelinesCreated, 0, m.material + ' fixed pipeline requests');
  }
  assert.ok(liveSweep.webgpuContextCalls >= 1, 'Compiled H2 must run through WebGPU context');
  assert.equal(liveSweep.webglContextCalls, 0, 'Compiled H2 must NOT fall back to WebGL context');
  assert.deepEqual(liveSweep.gpuErrors, [], `WebGPU validation errors: ${JSON.stringify(liveSweep.gpuErrors)}`);
  assert.deepEqual(liveSweep.scopedGpuErrors, [], `Scoped WebGPU validation errors: ${JSON.stringify(liveSweep.scopedGpuErrors)}`);
  assert.deepEqual(liveSweep.pageErrors, [], `Page JS errors: ${JSON.stringify(liveSweep.pageErrors)}`);
  assert.deepEqual(liveSweep.consoleErrors, [], `Console errors: ${JSON.stringify(liveSweep.consoleErrors)}`);
  assert.equal(liveSweep.materialResults.length, ALL_H2_MATERIALS.length);
  for (const mr of liveSweep.materialResults) {
    assert.equal(mr.foundButton, true, `Material button "${mr.material}" missing from GUI`);
    assert.ok(mr.submitsDelta >= 1, `Material "${mr.material}" produced 0 GPU submits (stalled render loop)`);
    assert.equal(mr.newErrors, 0, `Material "${mr.material}" triggered errors`);
    assert.ok(mr.litPixels >= 200, `Material "${mr.material}" rendered too few lit pixels (${mr.litPixels})`);
  }
  const uniqueSignatures = new Set(liveSweep.materialResults.map((m) => m.signature));
  assert.ok(uniqueSignatures.size >= 8, `Expected distinct renders across material variants (got ${uniqueSignatures.size} unique signatures)`);

  // Reference WebGL2 vs Candidate WebGPU 13-material visual equivalence gate
  assert.equal(refSweep.ok, true, refSweep.error ?? 'Reference upstream H2 WebGL2 sweep failed');
  assert.deepEqual(liveSweep.viewport, refSweep.viewport, 'H2 requires matching CSS viewports and pixel ratios');
  assert.equal(refSweep.webgpuContextCalls, 0, 'Reference upstream H2 must run on WebGL, not WebGPU');
  assert.ok(refSweep.webglContextCalls >= 1, 'Reference upstream H2 must acquire a WebGL context');
  assert.equal(refSweep.gpuSubmits, 0, 'Reference upstream H2 must not submit WebGPU work');
  assert.deepEqual(refSweep.pageErrors, [], `Reference H2 page errors: ${JSON.stringify(refSweep.pageErrors)}`);
  assert.equal(refSweep.liveExports.length, 2);
  for (const frame of refSweep.liveExports) assert.ok(frame.count >= 1000);
  const [first, second] = refSweep.liveExports;
  assert.notEqual(first.active.position, second.active.position);
  assert.notEqual(first.obj, second.obj);
  assert.notEqual(first.gltf, second.gltf);
  assert.deepEqual(liveSweep.liveExports, refSweep.liveExports, 'Current mesh data and exports must match WebGL2 at both animation times');
  for (const sweep of [refSweep, liveSweep]) {
    assert.deepEqual(sweep.controlResults.map(c => [c.control, c.value]), H2_CONTROLS);
  }
  let previous = second.active.position;
  for (const [i, c] of liveSweep.controlResults.entries()) {
    const ref = refSweep.controlResults[i], label = c.control + '=' + c.value;
    assert.equal(c.newErrors, 0, label);
    assert.ok(c.submitsDelta > 0, label + ' did not submit');
    assert.equal(c.count, ref.count, label);
    assert.equal(c.positions, ref.positions, label + ' active positions differ');
    assert.deepEqual(c.resident, ref.resident, label + ' GPU-visible attribute bytes differ');
    assert.notEqual(c.positions, previous, label + ' left the mesh unchanged');
    if (c.control === 'resolution' || c.control === 'isolation') assert.equal(c[c.control], c.value, label);
    previous = c.positions;
  }
  assert.equal(visualComparison.length, ALL_H2_MATERIALS.length);
  assert.equal(controlComparison.length, H2_CONTROLS.length);
  for (const v of [...visualComparison, ...controlComparison]) {
    const label = v.material ?? v.control;
    assert.equal(v.comparable, true, `${label} ${v.reason ?? 'missing reference/candidate comparison grid'}`);
    if (fullPixels) assert.ok(v.fullFrame.above4 / v.fullFrame.pixels <= 0.001,
      `${label} exceeds strict RGB tolerance: ${JSON.stringify(v.fullFrame)}`);
    assert.ok(v.silhouetteIoU >= 0.95, `${label} silhouette IoU too low: ${v.silhouetteIoU}`);
    assert.ok(v.mae <= 4.0, `${label} MAE too high vs upstream WebGL2: ${v.mae}/255`);
    assert.ok(v.rmse <= 8.0, `${label} RMSE too high vs upstream WebGL2: ${v.rmse}/255`);
  }

  assert.equal(exportParity.ok, true, exportParity.error ?? 'Export parity failed');
  if (rustPackage) assert.equal(buildRes.rustCore.wasmBundled, true);
  assert.deepEqual(exportParity.polygonizer, {
    wasmCalls: 4, rustWasmCalls: rustPackage ? 3 : 0, fallbackCalls: 0,
    implementationOwner: rustPackage ? 'rust-wasm-f3d-scene' : 'source-derived-wasm',
  });
  assert.equal(exportParity.drawRange.match, true, `drawRange mismatch: ${JSON.stringify(exportParity.drawRange)}`);
  assert.ok(exportParity.drawRange.refCount >= 1000, `Expected non-trivial MarchingCubes vertex count (got ${exportParity.drawRange.refCount})`);
  assert.ok(exportParity.cpuObservations.maxPosDelta <= 1e-4, `position delta too large: ${exportParity.cpuObservations.maxPosDelta}`);
  assert.ok(exportParity.cpuObservations.maxNormDelta <= 1e-3, `normal delta too large: ${exportParity.cpuObservations.maxNormDelta}`);
  assert.ok(exportParity.cpuObservations.maxColDelta <= 1e-4, `color delta too large: ${exportParity.cpuObservations.maxColDelta}`);
  assert.ok(exportParity.cpuObservations.maxUvDelta <= 1e-4, `uv delta too large: ${exportParity.cpuObservations.maxUvDelta}`);
  assert.equal(exportParity.cpuObservations.maxMatDelta, 0, 'matrixWorld must match exactly');
  assert.ok(exportParity.gltf.refPrimVerts > 0, 'Expected non-empty glTF vertices');
  assert.equal(exportParity.gltf.refNodes, exportParity.gltf.candNodes);
  assert.equal(exportParity.gltf.refPrimVerts, exportParity.gltf.candPrimVerts);
  assert.ok(exportParity.gltf.boundsMaxDelta >= 0 && exportParity.gltf.boundsMaxDelta <= 1e-3, `glTF bounds delta: ${exportParity.gltf.boundsMaxDelta}`);
  assert.equal(exportParity.gltf.buffersMatch, true, 'glTF exported geometry buffers must match upstream');
  assert.ok(exportParity.obj.refFaces > 0, 'Expected non-empty OBJ faces');
  assert.equal(exportParity.obj.refVerts, exportParity.obj.candVerts);
  assert.equal(exportParity.obj.refNormals, exportParity.obj.candNormals);
  assert.equal(exportParity.obj.refFaces, exportParity.obj.candFaces);
  assert.equal(exportParity.obj.exactMatch, true, 'OBJ exported output must match upstream');

  console.log(`[h2-full-artifact:${BROWSER}] PASS`);
} finally {
  for (const d of [buildOutDir, renamedDir, renamedOutDir]) {
    try { fs.rmSync(d, { recursive: true, force: true }); } catch {}
  }
}
