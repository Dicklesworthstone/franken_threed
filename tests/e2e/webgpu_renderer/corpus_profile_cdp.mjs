#!/usr/bin/env node
/**
 * Zero-dependency Chrome CDP closure verifier & reference frame-time profiler
 * for pinned Three.js r186 headline corpus (H1–H8) and controls (C1, C2).
 *
 * - Serves `/dp/franken_threed` read-only over 127.0.0.1.
 * - Logs EVERY observed HTTP request, status code, bytes, and console/page error.
 * - Records machine + WebGPU adapter fingerprint (`isFallbackAdapter`).
 * - Samples real rAF inter-frame wall times and JS rAF callback CPU duration
 *   on unmodified upstream reference pages (explicitly NOT an uncapped paired
 *   candidate speedup claim — this is Phase 0 closure + initial reference profiling).
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from './chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.cjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.hdr': 'application/octet-stream',
  '.exr': 'application/octet-stream',
  '.ktx2': 'application/octet-stream',
  '.bin': 'application/octet-stream',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.ogg': 'audio/ogg',
  '.mp3': 'audio/mpeg',
  '.ttf': 'font/ttf',
  '.woff2': 'font/woff2',
};

const DEFAULT_CASES = [
  { id: 'H1-static', path: '/upstream/three.js/examples/webgpu_performance_renderbundle.html' },
  { id: 'H1-webgl', path: '/upstream/three.js/examples/webgpu_performance_renderbundle.html?backend=webgl' },
  { id: 'H2', path: '/upstream/three.js/examples/webgl_marchingcubes.html' },
  { id: 'H3', path: '/upstream/three.js/examples/webgl_animation_multiple.html' },
  { id: 'H4', path: '/upstream/three.js/examples/webgl_shadowmap_performance.html' },
  { id: 'H5', path: '/upstream/three.js/examples/webgl_instancing_dynamic.html' },
  { id: 'H6', path: '/upstream/three.js/examples/webgl_postprocessing_advanced.html' },
  { id: 'H7', path: '/upstream/three.js/examples/webgpu_skinning_instancing_individual.html' },
  { id: 'H8', path: '/upstream/three.js/examples/webgpu_compute_particles_fluid.html' },
  { id: 'C1', path: '/benchmarks/controls/negative_fullscreen_shader.html' },
  { id: 'C2', path: '/benchmarks/controls/startup_small_scene.html' },
];

const pct = (sorted, p) => {
  if (!sorted.length) return null;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return +(lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo)).toFixed(3);
};

let activeRequests = [];
const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  const rel = decodeURIComponent(url.pathname).replace(/^\/+/, '');
  const abs = path.resolve(REPO_ROOT, rel);
  if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
    activeRequests.push({ path: url.pathname, status: 404, bytes: 0 });
    res.writeHead(404);
    res.end('not found');
    return;
  }
  const data = fs.readFileSync(abs);
  activeRequests.push({ path: url.pathname, status: 200, bytes: data.length });
  res.writeHead(200, { 'Content-Type': MIME[path.extname(abs).toLowerCase()] ?? 'application/octet-stream' });
  res.end(data);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const chromeBin = findChromeBinary();
const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_corpus_cdp_'));
const proc = spawn(chromeBin, [
  '--headless=new',
  '--remote-debugging-port=0',
  `--user-data-dir=${profileDir}`,
  '--no-first-run',
  '--no-default-browser-check',
  '--enable-unsafe-webgpu',
  '--disable-background-timer-throttling',
  '--window-size=640,480',
  'about:blank',
], { stdio: ['ignore', 'pipe', 'pipe'] });

const wsUrl = await new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error('Chrome startup timeout')), 15000);
  timer.unref();
  let buf = '';
  proc.stderr.on('data', (c) => {
    buf += c.toString();
    const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
    if (m) { clearTimeout(timer); resolve(m[1]); }
  });
  proc.on('exit', (code) => { clearTimeout(timer); reject(new Error(`Chrome exited ${code}`)); });
});
const cdpPort = new URL(wsUrl).port;
const browserWs = new WebSocket(wsUrl);
await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
let bid = 1;
const bpend = new Map();
browserWs.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && bpend.has(msg.id)) {
    const { res, rej } = bpend.get(msg.id); bpend.delete(msg.id);
    if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
  }
};
const bsend = (method, params = {}) => new Promise((res, rej) => {
  const id = bid++; bpend.set(id, { res, rej }); browserWs.send(JSON.stringify({ id, method, params }));
});

const RAF_INSTRUMENT = `(() => {
  const origRaf = window.requestAnimationFrame.bind(window);
  const frameDeltas = [];
  const cbCpuMs = [];
  let lastT = null;
  window.__f3dProf = { frameDeltas, cbCpuMs, frames: 0, adapterInfo: null };
  if (navigator.gpu && navigator.gpu.requestAdapter) {
    const origReq = navigator.gpu.requestAdapter.bind(navigator.gpu);
    navigator.gpu.requestAdapter = async (...args) => {
      const a = await origReq(...args);
      if (a && !window.__f3dProf.adapterInfo) {
        const info = a.info || {};
        window.__f3dProf.adapterInfo = {
          vendor: info.vendor || '',
          architecture: info.architecture || '',
          device: info.device || '',
          isFallbackAdapter: Boolean(a.isFallbackAdapter ?? info.isFallbackAdapter ?? false),
        };
      }
      return a;
    };
  }
  window.requestAnimationFrame = (cb) => origRaf((ts) => {
    const t0 = performance.now();
    if (lastT !== null) frameDeltas.push(t0 - lastT);
    lastT = t0;
    try { cb(ts); } finally {
      cbCpuMs.push(performance.now() - t0);
      window.__f3dProf.frames++;
    }
  });
})();`;

const args = process.argv.slice(2);
const filterIds = new Set();
let outFile = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out') { outFile = args[++i]; continue; }
  if (!args[i].startsWith('-')) filterIds.add(args[i]);
}
const selected = filterIds.size ? DEFAULT_CASES.filter((c) => filterIds.has(c.id)) : DEFAULT_CASES;

const results = [];
try {
for (const c of selected) {
  activeRequests = [];
  const { targetId } = await bsend('Target.createTarget', { url: 'about:blank' });
  const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
  const pageInfo = targets.find((t) => t.id === targetId);
  const ws = new WebSocket(pageInfo.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let seq = 1;
  const pend = new Map();
  const errors = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pend.has(msg.id)) {
      const { res, rej } = pend.get(msg.id); pend.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      const d = msg.params.exceptionDetails;
      errors.push((d?.exception?.description ?? d?.text ?? 'exception').split('\n')[0]);
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      errors.push((msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 200));
    }
  };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const id = seq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params }));
  });

  const tNav = Date.now();
  try {
    await send('Page.enable');
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 640, height: 480, deviceScaleFactor: 1, mobile: false });
    await send('Page.addScriptToEvaluateOnNewDocument', { source: RAF_INSTRUMENT });
    await send('Page.navigate', { url: `http://127.0.0.1:${port}${c.path}` });
    // Wait up to 8s to collect warmup + 20 frames (or 3.5s min after load).
    const deadline = Date.now() + 9000;
    while (Date.now() < deadline) {
      const r = await send('Runtime.evaluate', { expression: 'window.__f3dProf?.frames ?? 0', returnByValue: true });
      if ((r.result?.value ?? 0) >= 35) break;
      await new Promise((res) => setTimeout(res, 150));
    }
    const snap = await send('Runtime.evaluate', {
      expression: `(() => {
        const p = window.__f3dProf || { frameDeltas: [], cbCpuMs: [], frames: 0 };
        const canvas = document.querySelector('canvas');
        const guiNames = Array.from(document.querySelectorAll('.lil-gui .controller .name')).map(el => el.textContent?.trim()).filter(Boolean);
        return {
          frames: p.frames,
          frameDeltas: p.frameDeltas.slice(5),
          cbCpuMs: p.cbCpuMs.slice(5),
          adapterInfo: p.adapterInfo,
          hasCanvas: Boolean(canvas),
          canvasSize: canvas ? [canvas.width, canvas.height] : null,
          guiNames,
        };
      })()`,
      returnByValue: true,
    });
    const v = snap.result?.value ?? {};
    const dtSorted = (v.frameDeltas ?? []).slice().sort((a, b) => a - b);
    const cpuSorted = (v.cbCpuMs ?? []).slice().sort((a, b) => a - b);
    const missing404 = activeRequests.filter((r) => r.status === 404 && r.path !== '/favicon.ico').map((r) => r.path);
    const totalBytes = activeRequests.reduce((a, b) => a + b.bytes, 0);
    const row = {
      id: c.id,
      entry: c.path,
      elapsedMs: Date.now() - tNav,
      status: errors.length === 0 && missing404.length === 0 && v.hasCanvas && (v.frames ?? 0) > 0 ? 'ok' : 'issue',
      framesObserved: v.frames ?? 0,
      samplesAfterWarmup: dtSorted.length,
      rafDeltaMs: { median: pct(dtSorted, 0.5), p95: pct(dtSorted, 0.95) },
      rafCpuCallbackMs: { median: pct(cpuSorted, 0.5), p95: pct(cpuSorted, 0.95) },
      cpuShareOfRafPct: dtSorted.length && pct(dtSorted, 0.5) > 0
        ? +((pct(cpuSorted, 0.5) / pct(dtSorted, 0.5)) * 100).toFixed(1)
        : null,
      adapterInfo: v.adapterInfo ?? null,
      canvasSize: v.canvasSize,
      guiControllersObserved: v.guiNames ?? [],
      httpRequestCount: activeRequests.length,
      httpTotalBytes: totalBytes,
      missing404,
      errors: errors.slice(0, 5),
      observedPaths: [...new Set(activeRequests.filter((r) => r.path !== '/favicon.ico').map((r) => r.path))].sort(),
    };
    results.push(row);
    console.log(JSON.stringify({
      id: row.id,
      status: row.status,
      frames: row.framesObserved,
      rafMedMs: row.rafDeltaMs.median,
      cpuCbMedMs: row.rafCpuCallbackMs.median,
      cpuSharePct: row.cpuShareOfRafPct,
      reqs: row.httpRequestCount,
      bytesKiB: +(row.httpTotalBytes / 1024).toFixed(1),
      missing404: row.missing404.length,
      errors: row.errors.length,
    }));
  } finally {
    ws.close();
    await bsend('Target.closeTarget', { targetId }).catch(() => {});
  }
}
} finally {
  try { await Promise.race([bsend('Browser.close'), new Promise((r) => { const t = setTimeout(r, 1000); t.unref(); })]); } catch {}
  try { browserWs.close(); } catch {}
  try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
  if (proc.exitCode === null) proc.kill('SIGTERM');
  proc.unref();
  server.closeAllConnections?.();
  server.close();
}

const payload = {
  schema: 'f3d-phase0-reference-closure-and-raf-profile-v1',
  note: 'Phase 0 closure & rAF-paced reference diagnostic profile (NOT an uncapped paired speedup benchmark; host may also run background sessions).',
  timestampIso: new Date().toISOString(),
  platform: process.platform,
  arch: process.arch,
  nodeVersion: process.version,
  cpuModel: os.cpus()[0]?.model ?? 'unknown',
  upstreamCommit: '148ef33ecb6d2502ff796d4554abd1549c95d519',
  viewport: '640x480@1x',
  results,
};
if (outFile) {
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  fs.writeFileSync(outFile, JSON.stringify(payload, null, 2) + '\n', 'utf8');
  console.log(`Saved full profile to ${outFile}`);
}
