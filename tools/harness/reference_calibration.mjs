#!/usr/bin/env node
/**
 * Reference recipe validator and R0/R1/R2 equivalence + calibration runner
 * (Plan §15.3–§15.6, §16.6; Bead F3D-03.3).
 */
import { createHash } from 'node:crypto';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

export const ALLOWED_R1_TRANSFORMS = Object.freeze([
  'compile-warmup',
  'bundle-group',
  'instanced-or-batched-mesh',
  'static-geometry-merge',
  'resource-sharing',
  'frustum-culled-tuning',
  'hoist-frame-allocations',
]);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.hdr': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.svg': 'image/svg+xml',
};

export function gitBlobSha1(bytes) {
  const header = Buffer.from(`blob ${bytes.length}\0`, 'utf8');
  return createHash('sha1').update(header).update(bytes).digest('hex');
}

export function validateManifestObject(manifest, { repoRoot = REPO_ROOT } = {}) {
  const errors = [];
  if (!manifest || typeof manifest !== 'object') return ['manifest must be an object'];
  if (!['H1', 'H2', 'H7', 'H8'].includes(manifest.case_id)) {
    errors.push(`unexpected case_id: ${manifest.case_id}`);
  }
  const r0Abs = manifest.r0_entry ? path.resolve(repoRoot, manifest.r0_entry) : null;
  if (!r0Abs || !fs.existsSync(r0Abs)) {
    errors.push(`missing r0_entry on disk: ${manifest.r0_entry}`);
  } else {
    const actualSha1 = gitBlobSha1(fs.readFileSync(r0Abs));
    if (manifest.r0_blob_sha1 && actualSha1 !== manifest.r0_blob_sha1) {
      errors.push(`r0_blob_sha1 mismatch for ${manifest.case_id}: expected ${manifest.r0_blob_sha1}, got ${actualSha1}`);
    }
  }
  if (!Array.isArray(manifest.applied_transforms)) {
    errors.push(`applied_transforms must be an array on ${manifest.case_id}`);
  } else {
    for (const t of manifest.applied_transforms) {
      if (!ALLOWED_R1_TRANSFORMS.includes(t.id)) {
        errors.push(`disallowed R1 transform "${t.id}" on ${manifest.case_id}`);
      }
      if (manifest.case_id === 'H1' && t.id === 'bundle-group') {
        errors.push('H1 must not double-apply bundle-group (already a source control)');
      }
      if (!t.rationale || typeof t.rationale !== 'string') {
        errors.push(`missing rationale for transform "${t.id}" on ${manifest.case_id}`);
      }
    }
  }
  if (manifest.r1_status === 'authored') {
    const r1Abs = manifest.r1_entry ? path.resolve(repoRoot, manifest.r1_entry) : null;
    if (!r1Abs || !fs.existsSync(r1Abs)) {
      errors.push(`missing authored r1_entry: ${manifest.r1_entry}`);
    } else if (r0Abs && fs.existsSync(r0Abs)) {
      const r0Text = fs.readFileSync(r0Abs, 'utf8');
      const r1Text = fs.readFileSync(r1Abs, 'utf8');
      if (r0Text === r1Text) errors.push(`authored r1_entry for ${manifest.case_id} is byte-identical to R0`);
    }
  } else if (manifest.r1_status !== 'identical-to-r0-already-optimized') {
    errors.push(`invalid r1_status: ${manifest.r1_status}`);
  }
  if (!['same-as-r0-already-webgpu', 'missing-reference', 'authored'].includes(manifest.r2_status)) {
    errors.push(`invalid r2_status: ${manifest.r2_status}`);
  }
  if (!manifest.r2_reason || typeof manifest.r2_reason !== 'string') {
    errors.push(`missing r2_reason on ${manifest.case_id}`);
  }
  if (!manifest.observation_contract_checklist || manifest.observation_contract_checklist.preserves_pixels !== true) {
    errors.push(`observation_contract_checklist must assert preserves_pixels=true on ${manifest.case_id}`);
  }
  return errors;
}

export function validateReferenceManifests({ repoRoot = REPO_ROOT } = {}) {
  const cases = ['H1', 'H2', 'H7', 'H8'];
  const results = [];
  const allErrors = [];
  for (const id of cases) {
    const manifestPath = path.join(repoRoot, 'benchmarks/references', id, 'r1.manifest.json');
    if (!fs.existsSync(manifestPath)) {
      allErrors.push(`missing manifest: ${manifestPath}`);
      continue;
    }
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    const errors = validateManifestObject(manifest, { repoRoot });
    const r0Abs = path.resolve(repoRoot, manifest.r0_entry);
    const r1Abs = manifest.r1_entry ? path.resolve(repoRoot, manifest.r1_entry) : null;
    results.push({
      case_id: id,
      manifest_path: path.relative(repoRoot, manifestPath),
      r0_sha1: fs.existsSync(r0Abs) ? gitBlobSha1(fs.readFileSync(r0Abs)) : null,
      r1_sha1: r1Abs && fs.existsSync(r1Abs) ? gitBlobSha1(fs.readFileSync(r1Abs)) : null,
      manifest,
      errors,
    });
    allErrors.push(...errors);
  }
  return { valid: allErrors.length === 0, errors: allErrors, cases: results };
}

/**
 * Frozen selection rule from benchmarks/calibration-v1.md:
 * Select the eligible variant with highest median throughput whose 95% CI does
 * not overlap the runner-up's 95% CI; otherwise tie-break to the simpler tier
 * (R0 < R1 < R2).
 */
export function selectReferenceConfiguration(candidates) {
  const tierRank = { R0: 0, R1: 1, R2: 2 };
  const eligible = candidates.filter(c => c.eligible === true && Number.isFinite(c.median_fps) && Number.isFinite(c.ci_low) && Number.isFinite(c.ci_high));
  if (eligible.length === 0) {
    return { selected: null, reason: 'No eligible configuration passed equivalence & timing.' };
  }
  const byMedianDesc = [...eligible].sort((a, b) => b.median_fps - a.median_fps || (tierRank[a.tier] ?? 9) - (tierRank[b.tier] ?? 9));
  const best = byMedianDesc[0];
  if (byMedianDesc.length === 1) {
    return { selected: best.tier, reason: `Sole eligible configuration (${best.tier}, median ${best.median_fps} fps).` };
  }
  const runnerUp = byMedianDesc[1];
  const nonOverlapping = best.ci_low > runnerUp.ci_high;
  if (nonOverlapping) {
    return {
      selected: best.tier,
      reason: `${best.tier} (${best.median_fps} fps, 95% CI [${best.ci_low}, ${best.ci_high}]) strictly exceeds runner-up ${runnerUp.tier} (${runnerUp.median_fps} fps, 95% CI [${runnerUp.ci_low}, ${runnerUp.ci_high}]) with non-overlapping 95% CIs.`,
    };
  }
  const simplest = [...eligible].sort((a, b) => (tierRank[a.tier] ?? 9) - (tierRank[b.tier] ?? 9))[0];
  return {
    selected: simplest.tier,
    reason: `95% CIs overlap (${best.tier} [${best.ci_low}, ${best.ci_high}] vs ${runnerUp.tier} [${runnerUp.ci_low}, ${runnerUp.ci_high}]); tie-breaking to simpler configuration ${simplest.tier} per calibration-v1.md.`,
  };
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function bootstrapMedianCI(values, resamples = 1000) {
  if (values.length === 0) return { median: null, ci_low: null, ci_high: null };
  let seed = 0x1337c0de;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 0x100000000; };
  const meds = [];
  for (let r = 0; r < resamples; r++) {
    const sample = [];
    for (let i = 0; i < values.length; i++) sample.push(values[Math.floor(rand() * values.length)]);
    meds.push(median(sample));
  }
  meds.sort((a, b) => a - b);
  return {
    median: +median(values).toFixed(2),
    ci_low: +meds[Math.floor(0.025 * resamples)].toFixed(2),
    ci_high: +meds[Math.floor(0.975 * resamples)].toFixed(2),
  };
}

const DETERMINISTIC_PRELOAD = `(() => {
  let state = 0x51a7f3d >>> 0;
  Math.random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const realNow = performance.now.bind(performance);
  const startRealNow = realNow();
  window.__f3dRealNow = realNow;
  let pendingFetches = 0;
  let lastFetchDoneAt = 0;
  const origFetch = window.fetch.bind(window);
  window.fetch = (...args) => {
    pendingFetches++;
    return origFetch(...args).finally(() => {
      pendingFetches = Math.max(0, pendingFetches - 1);
      if (pendingFetches === 0) lastFetchDoneAt = realNow();
    });
  };
  let appMs = 0;
  let frameCount = 0;
  window.__f3dFrameCount = () => frameCount;
  window.__f3dFreezeAtFrame = 0;
  const origRaf = window.requestAnimationFrame.bind(window);
  Object.defineProperty(performance, 'now', { configurable: true, writable: true, value: () => appMs });
  Date.now = () => Math.floor(1700000000000 + appMs);
  window.requestAnimationFrame = (cb) => {
    const tick = () => {
      if (window.__f3dFreezeAtFrame > 0 && frameCount >= window.__f3dFreezeAtFrame) return;
      const now = realNow();
      const settled = (now - startRealNow) >= 3500
        && pendingFetches === 0
        && (lastFetchDoneAt === 0 || (now - lastFetchDoneAt) >= 1200)
        && Boolean(document.querySelector('canvas'));
      if (!settled) {
        origRaf(tick);
        return;
      }
      frameCount++;
      appMs = frameCount * (1000 / 60);
      cb(appMs);
    };
    return origRaf(tick);
  };
})();`;

async function comparePngBase64InChrome(send, pngA, pngB, channelTol = 4) {
  const ev = await send('Runtime.evaluate', {
    expression: `(async () => {
      const load = b64 => new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => res(img);
        img.onerror = rej;
        img.src = 'data:image/png;base64,' + b64;
      });
      const [a, b] = await Promise.all([load(${JSON.stringify(pngA)}), load(${JSON.stringify(pngB)})]);
      if (a.width !== b.width || a.height !== b.height) return { ok: false, reason: 'size mismatch', a: [a.width, a.height], b: [b.width, b.height] };
      const c = document.createElement('canvas'); c.width = a.width; c.height = a.height;
      const ctx = c.getContext('2d');
      ctx.drawImage(a, 0, 0); const da = ctx.getImageData(0, 0, a.width, a.height).data;
      ctx.clearRect(0, 0, a.width, a.height);
      ctx.drawImage(b, 0, 0); const db = ctx.getImageData(0, 0, a.width, a.height).data;
      let maxDiff = 0, overTol = 0, sumDiff = 0, nonZero = 0;
      const pixels = a.width * a.height;
      for (let i = 0; i < da.length; i += 4) {
        if (da[i] || da[i+1] || da[i+2]) nonZero++;
        const d = Math.max(Math.abs(da[i]-db[i]), Math.abs(da[i+1]-db[i+1]), Math.abs(da[i+2]-db[i+2]));
        if (d > maxDiff) maxDiff = d;
        if (d > ${channelTol}) overTol++;
        sumDiff += d;
      }
      return {
        ok: nonZero > 0 && (overTol / pixels) <= 0.001,
        width: a.width, height: a.height, pixels, nonZero,
        maxChannelDiff: maxDiff,
        pixelsOverTol: overTol,
        fractionOverTol: +(overTol / pixels).toFixed(6),
        meanChannelDiff: +(sumDiff / pixels).toFixed(4),
      };
    })()`,
    awaitPromise: true,
    returnByValue: true,
  });
  return ev.result?.value;
}

async function runExampleInChrome({ baseUrl, urlPath, query = '', blocks = 3, framesPerBlock = 20, deterministicEquivFrame = 0 }) {
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_refcal_'));
  const targetUrl = `${baseUrl}${urlPath}${query}`;
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu',
    '--window-size=320,240', 'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'] });
  let browserWs;
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('Chrome CDP startup timeout')), 15000);
      t.unref();
      let buf = '';
      proc.stderr.on('data', c => {
        buf += c.toString();
        const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) { clearTimeout(t); resolve(m[1]); }
      });
      proc.on('exit', code => { clearTimeout(t); reject(new Error(`Chrome exited ${code}`)); });
    });
    const port = new URL(wsUrl).port;
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = targets.find(t => t.type === 'page');
    browserWs = new WebSocket(wsUrl);
    await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let seq = 1;
    const pend = new Map();
    const errors = [];
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.method === 'Runtime.exceptionThrown') {
        const d = m.params?.exceptionDetails;
        errors.push(d?.exception?.description ?? d?.text ?? 'exception');
      }
      if (m.id && pend.has(m.id)) {
        const { res, rej } = pend.get(m.id); pend.delete(m.id);
        if (m.error) rej(new Error(m.error.message)); else res(m.result);
      }
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
      const id = seq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params }));
    });
    await send('Page.enable');
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 640, height: 480, deviceScaleFactor: 1, mobile: false });
    if (deterministicEquivFrame > 0) {
      await send('Page.addScriptToEvaluateOnNewDocument', {
        source: `${DETERMINISTIC_PRELOAD}\nwindow.__f3dFreezeAtFrame = ${deterministicEquivFrame};`,
      });
    }
    await send('Page.navigate', { url: targetUrl });
    if (deterministicEquivFrame > 0) {
      await send('Runtime.evaluate', {
        expression: `new Promise((resolve, reject) => {
          const deadline = window.__f3dRealNow() + 20000;
          const poll = () => {
            if (window.__f3dFrameCount() >= ${deterministicEquivFrame}) return setTimeout(() => resolve(true), 120);
            if (window.__f3dRealNow() > deadline) return reject(new Error('deterministic checkpoint timeout'));
            setTimeout(poll, 30);
          };
          poll();
        })`,
        awaitPromise: true,
        returnByValue: true,
      });
      const shot = await send('Page.captureScreenshot', { format: 'png' });
      ws.close();
      return { ok: errors.length === 0 && Boolean(shot?.data), errors, pngBase64: shot?.data ?? null };
    }
    // Wait for canvas mount & warmup
    await new Promise(r => setTimeout(r, 1400));
    const blockFps = [];
    for (let b = 0; b < blocks; b++) {
      const ev = await send('Runtime.evaluate', {
        expression: `new Promise(resolve => {
          const t0 = performance.now();
          let n = 0;
          function tick(now) {
            n++;
            if (n >= ${framesPerBlock}) {
              const ms = Math.max(now - t0, 0.1);
              resolve({ frames: n, elapsedMs: ms, fps: +(n * 1000 / ms).toFixed(2), canvasCount: document.querySelectorAll('canvas').length });
            } else {
              requestAnimationFrame(tick);
            }
          }
          requestAnimationFrame(tick);
        })`,
        awaitPromise: true,
        returnByValue: true,
      });
      const v = ev.result?.value;
      if (v && Number.isFinite(v.fps)) blockFps.push(v.fps);
    }
    const metaEv = await send('Runtime.evaluate', {
      expression: `(() => {
        const c = document.querySelector('canvas');
        return { hasCanvas: Boolean(c), width: c?.width ?? 0, height: c?.height ?? 0 };
      })()`,
      returnByValue: true,
    });
    ws.close();
    const stats = bootstrapMedianCI(blockFps);
    return {
      ok: errors.length === 0 && Boolean(metaEv.result?.value?.hasCanvas) && blockFps.length === blocks,
      errors,
      canvas: metaEv.result?.value ?? null,
      block_fps: blockFps,
      ...stats,
    };
  } finally {
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    try { browserWs?.close(); } catch {}
    try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
    if (proc.exitCode === null) proc.kill('SIGTERM');
    proc.unref();
  }
}

async function diffPngPair(pngA, pngB) {
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_refdiff_'));
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', 'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'] });
  let browserWs;
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('Chrome diff timeout')), 15000); t.unref();
      let buf = '';
      proc.stderr.on('data', c => { buf += c.toString(); const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/); if (m) { clearTimeout(t); resolve(m[1]); } });
    });
    const port = new URL(wsUrl).port;
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = targets.find(t => t.type === 'page');
    browserWs = new WebSocket(wsUrl);
    await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let seq = 1; const pend = new Map();
    ws.onmessage = ev => { const m = JSON.parse(ev.data); if (m.id && pend.has(m.id)) { const { res, rej } = pend.get(m.id); pend.delete(m.id); if (m.error) rej(new Error(m.error.message)); else res(m.result); } };
    const send = (method, params = {}) => new Promise((res, rej) => { const id = seq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
    await send('Runtime.enable');
    const diff = await comparePngBase64InChrome(send, pngA, pngB, 4);
    ws.close();
    return diff;
  } finally {
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    try { browserWs?.close(); } catch {}
    if (proc.exitCode === null) proc.kill('SIGTERM');
    proc.unref();
  }
}

export async function runCalibrationChrome({ blocks = 3, framesPerBlock = 20 } = {}) {
  const validation = validateReferenceManifests();
  if (!validation.valid) {
    throw new Error(`Reference manifest validation failed:\n${validation.errors.join('\n')}`);
  }
  const serveRoot = path.resolve(REPO_ROOT, 'upstream/three.js');
  const r1Map = new Map();
  for (const c of validation.cases) {
    if (c.manifest.r1_entry) {
      r1Map.set(`/examples/__f3d_r1_${c.case_id}.html`, path.resolve(REPO_ROOT, c.manifest.r1_entry));
    }
  }
  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
    const file = r1Map.get(clean) ?? path.resolve(serveRoot, '.' + clean);
    const allowed = r1Map.has(clean) || file.startsWith(serveRoot);
    if (!allowed || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404); res.end('Not found'); return;
    }
    const ext = path.extname(file).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  try {
    const load1m = +os.loadavg()[0].toFixed(2);
    const contended = load1m > Math.max(4, os.cpus().length * 0.25);
    const perCase = {};
    for (const c of validation.cases) {
      const r0Url = '/' + path.relative(serveRoot, path.resolve(REPO_ROOT, c.manifest.r0_entry)).split(path.sep).join('/');
      const r0Run = await runExampleInChrome({ baseUrl, urlPath: r0Url, blocks, framesPerBlock });
      const candidates = [{
        tier: 'R0',
        entry: c.manifest.r0_entry,
        sha1: c.r0_sha1,
        eligible: r0Run.ok,
        median_fps: r0Run.median,
        ci_low: r0Run.ci_low,
        ci_high: r0Run.ci_high,
        block_fps: r0Run.block_fps,
        errors: r0Run.errors,
      }];
      if (c.manifest.r1_status === 'authored') {
        const r1Url = `/examples/__f3d_r1_${c.case_id}.html`;
        const r1Run = await runExampleInChrome({ baseUrl, urlPath: r1Url, blocks, framesPerBlock });
        const eq0 = await runExampleInChrome({ baseUrl, urlPath: r0Url, deterministicEquivFrame: 8 });
        const eq1 = await runExampleInChrome({ baseUrl, urlPath: r1Url, deterministicEquivFrame: 8 });
        const equiv = eq0.ok && eq1.ok
          ? await diffPngPair(eq0.pngBase64, eq1.pngBase64)
          : { ok: false, reason: 'deterministic capture failed', r0Errors: eq0.errors, r1Errors: eq1.errors };
        candidates.push({
          tier: 'R1',
          entry: c.manifest.r1_entry,
          sha1: c.r1_sha1,
          applied_transforms: c.manifest.applied_transforms.map(t => t.id),
          equivalence_vs_r0: equiv,
          eligible: r1Run.ok && equiv.ok === true,
          median_fps: r1Run.median,
          ci_low: r1Run.ci_low,
          ci_high: r1Run.ci_high,
          block_fps: r1Run.block_fps,
          errors: r1Run.errors,
        });
      }
      const selection = selectReferenceConfiguration(candidates);
      perCase[c.case_id] = {
        name: c.manifest.name,
        r1_status: c.manifest.r1_status,
        r2_status: c.manifest.r2_status,
        r2_reason: c.manifest.r2_reason,
        selected_reference: selection.selected,
        selection_reason: selection.reason,
        published_configurations: candidates,
      };
    }
    const variantEvents = [];
    for (const [caseId, entry] of Object.entries(perCase)) {
      for (const cfg of entry.published_configurations) {
        variantEvents.push({
          case: caseId,
          variant: cfg.tier,
          stratum: 'macos-apple-m5-ultra-chrome',
          throughput: cfg.median_fps,
          ci_low: cfg.ci_low,
          ci_high: cfg.ci_high,
          equivalence: cfg.tier === 'R0' ? 'pass' : (cfg.equivalence_vs_r0?.ok ? 'pass' : 'fail'),
        });
      }
    }
    return {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-03-reference-profiles-and-bridge-tmt.3',
      stratum: 'macos-apple-m5-ultra-chrome',
      provisional_contended: contended,
      scored_eligible: !contended,
      host_load_avg_1m: load1m,
      protocol: 'benchmarks/calibration-v1.md',
      recipe: 'benchmarks/r1-recipe-v1.md',
      note: contended
        ? 'Executed on contended multi-agent host (provisional selection); re-run under uncontended reserved-device lock on each physical stratum before Kill Gate 3.'
        : 'Executed on uncontended reserved device.',
      cases: perCase,
      variant_events: variantEvents,
    };
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args.includes('--calibrate')) {
    const report = await runCalibrationChrome();
    const outEvidence = path.join(REPO_ROOT, 'evidence/03.3/reference_calibration_chrome.json');
    const outSelection = path.join(REPO_ROOT, 'benchmarks/references/selection-v1.json');
    fs.mkdirSync(path.dirname(outEvidence), { recursive: true });
    fs.mkdirSync(path.dirname(outSelection), { recursive: true });
    const text = JSON.stringify(report, null, 2) + '\n';
    fs.writeFileSync(outEvidence, text);
    fs.writeFileSync(outSelection, text);
    console.log(JSON.stringify({
      provisional_contended: report.provisional_contended,
      host_load_avg_1m: report.host_load_avg_1m,
      selections: Object.fromEntries(Object.entries(report.cases).map(([k, v]) => [k, {
        selected: v.selected_reference,
        r2: v.r2_status,
        configs: v.published_configurations.map(c => ({ tier: c.tier, ok: c.eligible, med: c.median_fps, ci: [c.ci_low, c.ci_high] })),
      }])),
    }, null, 2));
  } else {
    const res = validateReferenceManifests();
    console.log(JSON.stringify({ valid: res.valid, errors: res.errors, count: res.cases.length }, null, 2));
    if (!res.valid) process.exit(1);
  }
}
