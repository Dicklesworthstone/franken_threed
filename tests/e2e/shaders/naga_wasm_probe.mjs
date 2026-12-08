#!/usr/bin/env node
/**
 * Real-browser instantiation & GLSL->WGSL translation probe for the optional
 * `f3d-runtime` `runtime-shader-naga` wasm32 artifact (Plan §9.5, §13.3; Bead 7k8.5).
 *
 * Usage: node tests/e2e/shaders/naga_wasm_probe.mjs <pkg-dir> [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import zlib from 'node:zlib';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
};

const PAGE_HTML = `<!doctype html><html><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
try {
  const { default: init, f3d_translate_glsl_to_wgsl } = await import('/pkg/f3d_runtime.js');
  const fetchStart = performance.now();
  const resp = await fetch('/pkg/f3d_runtime_bg.wasm');
  const bytes = await resp.arrayBuffer();
  const initStart = performance.now();
  await init({ module_or_path: bytes });
  const initMs = +(performance.now() - initStart).toFixed(3);
  const fetchMs = +(initStart - fetchStart).toFixed(3);

  const vert = '#version 450\\nlayout(location=0) in vec3 pos;\\nlayout(set=0,binding=0) uniform Cam{mat4 mvp;} cam;\\nvoid main(){gl_Position=cam.mvp*vec4(pos,1.0);}';
  const frag = '#version 450\\nlayout(set=0,binding=1) uniform Toon{vec4 c;} t;\\nlayout(location=0) out vec4 outColor;\\nvoid main(){outColor=t.c;}';
  const trStart = performance.now();
  const vWgsl = f3d_translate_glsl_to_wgsl(vert, 'vertex');
  const fWgsl = f3d_translate_glsl_to_wgsl(frag, 'fragment');
  const translateMs = +(performance.now() - trStart).toFixed(3);

  let invalidRejected = false;
  try {
    f3d_translate_glsl_to_wgsl('#version 450\\nvoid main(){gl_Position=vec3(1.0);}', 'vertex');
  } catch {
    invalidRejected = true;
  }

  let heapBytes = null;
  try { heapBytes = performance.memory?.usedJSHeapSize ?? null; } catch {}

  await post({
    ok: true,
    userAgent: navigator.userAgent,
    wasmBytes: bytes.byteLength,
    fetchMs,
    initMs,
    translateMs,
    hasVertex: vWgsl.includes('@vertex'),
    hasFragment: fWgsl.includes('@fragment'),
    vWgslBytes: vWgsl.length,
    fWgslBytes: fWgsl.length,
    invalidRejected,
    heapBytes,
  });
} catch (err) {
  await post({ok: false, error: String(err?.stack ?? err)});
}
</script></body></html>`;

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_naga_chrome_'));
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

const pkgDir = path.resolve(process.argv[2] ?? '');
const browser = process.argv[3] ?? 'chrome';
assert.ok(fs.existsSync(path.join(pkgDir, 'f3d_runtime_bg.wasm')), `Missing f3d_runtime_bg.wasm in ${pkgDir}`);
assert.ok(['chrome', 'safari'].includes(browser));

const baseBuf = fs.readFileSync(path.join(REPO_ROOT, 'out/browser-probe/f3d_runtime_bg.wasm'));
const nagaBuf = fs.readFileSync(path.join(pkgDir, 'f3d_runtime_bg.wasm'));
const baseGzip = zlib.gzipSync(baseBuf, {level: 9}).length;
const nagaGzip = zlib.gzipSync(nagaBuf, {level: 9}).length;

let resolveRes;
const done = new Promise(r => { resolveRes = r; });
const server = http.createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
  if (req.method === 'POST' && p === '/result') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      try { const parsed = JSON.parse(body); res.writeHead(200); res.end('ok'); resolveRes(parsed); }
      catch { res.writeHead(400); res.end('bad json'); }
    });
    return;
  }
  if (p === '/') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(PAGE_HTML); return; }
  if (p.startsWith('/pkg/')) {
    const abs = path.resolve(pkgDir, p.slice(5));
    if (!abs.startsWith(pkgDir + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
    fs.createReadStream(abs).pipe(res);
    return;
  }
  res.writeHead(404); res.end('not found');
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
try {
  const r = await runBrowser(browser, `http://127.0.0.1:${server.address().port}/`, done);
  assert.equal(r.ok, true, `naga probe failed: ${r.error}`);
  assert.equal(r.hasVertex, true);
  assert.equal(r.hasFragment, true);
  assert.equal(r.invalidRejected, true);
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-15a-early-shader-spike-7k8.5',
    naga_version: '31.0.1',
    features: ['glsl-in', 'wgsl-out'],
    browser,
    user_agent: r.userAgent,
    artifact_bytes: nagaBuf.length,
    gzip_level9_bytes: nagaGzip,
    baseline_artifact_bytes: baseBuf.length,
    baseline_gzip_level9_bytes: baseGzip,
    incremental_raw_bytes: nagaBuf.length - baseBuf.length,
    incremental_gzip_level9_bytes: nagaGzip - baseGzip,
    sha256: crypto.createHash('sha256').update(nagaBuf).digest('hex'),
    init_ms: r.initMs,
    fetch_ms: r.fetchMs,
    translate_vert_plus_frag_ms: r.translateMs,
    vertex_wgsl_bytes: r.vWgslBytes,
    fragment_wgsl_bytes: r.fWgslBytes,
    invalid_glsl_rejected: r.invalidRejected,
    used_js_heap_bytes: r.heapBytes,
    metric_event: {artifact_bytes: nagaBuf.length, init_ms: r.initMs, browser},
    passed: true,
  };
  const outDir = path.join(REPO_ROOT, 'evidence/15a.5');
  fs.mkdirSync(outDir, {recursive: true});
  fs.writeFileSync(path.join(outDir, `naga_wasm_${browser}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify(record.metric_event));
  console.log(JSON.stringify({
    browser,
    delta_raw_kib: +(record.incremental_raw_bytes / 1024).toFixed(1),
    delta_gzip_kib: +(record.incremental_gzip_level9_bytes / 1024).toFixed(1),
    init_ms: record.init_ms,
    translate_ms: record.translate_vert_plus_frag_ms,
    invalid_rejected: record.invalid_glsl_rejected,
  }));
} finally {
  server.closeAllConnections?.();
  await new Promise(r => server.close(r));
}
