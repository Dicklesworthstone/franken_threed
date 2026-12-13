#!/usr/bin/env node
/**
 * Consolidated Phase 0 compatibility-route smoke suite (Plan §3.3, §5.14, §18 Phase 0; Bead 6mv.6).
 *
 * Proves the five end-to-end production routing paths with explicit owner tags
 * (`retained-js` / `exact-backend`) and reports "0 new-backend cases":
 *   1. Entry points (browser ESM identities + WebGPU-absent/zero-Wasm check + Node CJS/ESM surface)
 *   2. Exact GL render + synchronous readRenderTargetPixels + getContext() identity
 *   3. CSS2D / CSS3D / SVG alternate renderers with navigator.gpu removed & 0 Wasm
 *   4. Runtime GLTFLoader -> mutate -> GLTFExporter -> re-import round-trip (Flamingo.glb)
 *   5. Upstream Editor (add/edit/undo/redo/export) + Inspector / __THREE_DEVTOOLS__
 *
 * Usage: node tests/e2e/smoke/run_phase0_smoke.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn, spawnSync} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  generateRoutedThreeRootSource,
  generateRoutedWebGPUSource,
  generateRoutedTslSource,
} from '../../../tools/compat-facade/dev_server.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

async function runBrowserEntryPointsSmoke(browser) {
  const imap = {
    imports: {
      'three': '/__facade__/three.js',
      'three/webgpu': '/__facade__/webgpu.js',
      'three/tsl': '/__facade__/tsl.js',
      'three/addons/': '/upstream/three.js/examples/jsm/',
    },
  };
  const html = `<!doctype html><html><body><script>
try { Object.defineProperty(navigator, 'gpu', {value: undefined, configurable: true}); } catch {}
window.__wasmCalls = 0;
const origI = WebAssembly.instantiate;
const origS = WebAssembly.instantiateStreaming;
WebAssembly.instantiate = function(...a) { window.__wasmCalls++; return origI.apply(this, a); };
if (origS) WebAssembly.instantiateStreaming = function(...a) { window.__wasmCalls++; return origS.apply(this, a); };
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="importmap">${JSON.stringify(imap)}</script><script type="module">
try {
  const THREE = await import('three');
  const THREE_GPU = await import('three/webgpu');
  const TSL = await import('three/tsl');
  const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
  const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
  const { CSS2DRenderer } = await import('three/addons/renderers/CSS2DRenderer.js');
  const { CSS3DRenderer } = await import('three/addons/renderers/CSS3DRenderer.js');
  const { SVGRenderer } = await import('three/addons/renderers/SVGRenderer.js');
  const { Inspector } = await import('three/addons/inspector/Inspector.js');
  await post({
    ok: true,
    userAgent: navigator.userAgent,
    webgpuAbsent: navigator.gpu === undefined,
    wasmCalls: window.__wasmCalls,
    threeExportCount: Object.keys(THREE).length,
    webgpuExportCount: Object.keys(THREE_GPU).length,
    tslExportCount: Object.keys(TSL).length,
    sharedVector3: THREE.Vector3 === THREE_GPU.Vector3,
    sharedMesh: THREE.Mesh === THREE_GPU.Mesh,
    addonsLoaded: [OrbitControls, GLTFLoader, GLTFExporter, CSS2DRenderer, CSS3DRenderer, SVGRenderer, Inspector].every(x => typeof x === 'function'),
    tslHasFn: typeof TSL.Fn === 'function',
  });
} catch (err) {
  await post({ok: false, error: String(err?.stack ?? err)});
}
</script></body></html>`;

  const threeSrc = generateRoutedThreeRootSource();
  const webgpuSrc = generateRoutedWebGPUSource();
  const tslSrc = generateRoutedTslSource();
  let resolveRes;
  const done = new Promise(r => { resolveRes = r; });
  const server = http.createServer((req, res) => {
    const p = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
    if (req.method === 'POST' && p === '/result') {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        try { const parsed = JSON.parse(body); res.writeHead(200); res.end('ok'); resolveRes(parsed); }
        catch (err) { res.writeHead(400); res.end(String(err)); }
      });
      return;
    }
    if (p === '/') { res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}); res.end(html); return; }
    if (p === '/__facade__/three.js') { res.writeHead(200, {'content-type': 'text/javascript; charset=utf-8'}); res.end(threeSrc); return; }
    if (p === '/__facade__/webgpu.js') { res.writeHead(200, {'content-type': 'text/javascript; charset=utf-8'}); res.end(webgpuSrc); return; }
    if (p === '/__facade__/tsl.js') { res.writeHead(200, {'content-type': 'text/javascript; charset=utf-8'}); res.end(tslSrc); return; }
    const abs = path.resolve(REPO_ROOT, p.replace(/^\/+/, ''));
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, {'content-type': 'text/javascript; charset=utf-8'});
    fs.createReadStream(abs).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/`;
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_entry_chrome_'));
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check', `--user-data-dir=${prof}`, url,
    ], {stdio: 'ignore'});
  } else {
    proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
  }
  try {
    const r = await Promise.race([
      done,
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 45000); t.unref(); }),
    ]);
    assert.equal(r.ok, true, r.error);
    assert.equal(r.webgpuAbsent, true);
    assert.equal(r.wasmCalls, 0);
    assert.equal(r.sharedVector3, true);
    assert.equal(r.sharedMesh, true);
    assert.equal(r.addonsLoaded, true);
    assert.equal(r.tslHasFn, true);
    return r;
  } finally {
    if (browser === 'chrome' && proc && proc.exitCode === null) {
      proc.kill('SIGTERM');
      const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
      t.unref();
    }
    proc?.unref?.();
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

function runSubScript(relScript, args = []) {
  const t0 = Date.now();
  const res = spawnSync(process.execPath, [path.join(REPO_ROOT, relScript), ...args], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    timeout: 120000,
  });
  return {
    script: relScript,
    args,
    exit_code: res.status,
    duration_ms: Date.now() - t0,
    stdout_tail: (res.stdout || '').trim().split('\n').slice(-6).join('\n'),
    stderr_tail: (res.stderr || '').trim().split('\n').slice(-6).join('\n'),
    passed: res.status === 0,
  };
}

const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser));

const tStart = Date.now();
const entryBrowser = await runBrowserEntryPointsSmoke(browser);
const nodeCjsCheck = spawnSync(process.execPath, [
  '-e',
  'const THREE = require("./upstream/three.js/build/three.cjs"); if (typeof THREE.Vector3 !== "function") process.exit(1); console.log(Object.keys(THREE).length);',
], {cwd: REPO_ROOT, encoding: 'utf8', timeout: 15000});
assert.equal(nodeCjsCheck.status, 0, nodeCjsCheck.stderr);

const exportSurfaceUnit = spawnSync(process.execPath, ['--test', 'tools/compat-facade/export-surface.test.mjs'], {
  cwd: REPO_ROOT,
  encoding: 'utf8',
  timeout: 30000,
});
assert.equal(exportSurfaceUnit.status, 0, exportSurfaceUnit.stderr);

const fullCensusArtifact = path.join(REPO_ROOT, 'evidence/04.2/browser_import_verification.json');
const fullCensus = fs.existsSync(fullCensusArtifact) ? JSON.parse(fs.readFileSync(fullCensusArtifact, 'utf8')) : null;

const checks = [
  {
    name: 'entry_points',
    owner: 'retained-js',
    passed: true,
    details: {
      browser_webgpu_absent: entryBrowser.webgpuAbsent,
      browser_wasm_instantiations: entryBrowser.wasmCalls,
      three_exports: entryBrowser.threeExportCount,
      webgpu_exports: entryBrowser.webgpuExportCount,
      tsl_exports: entryBrowser.tslExportCount,
      shared_vector3: entryBrowser.sharedVector3,
      shared_mesh: entryBrowser.sharedMesh,
      node_cjs_exports: Number(nodeCjsCheck.stdout.trim()),
      export_surface_unit_passed: true,
      full_chrome_esm_census_ref: fullCensus ? `${fullCensus.esm_specifiers_imported_ok}/${fullCensus.esm_specifiers_tested}` : null,
    },
  },
  {name: 'exact_gl_sync_read', owner: 'exact-backend', ...runSubScript('tests/e2e/exact-gl/contract.mjs', [browser])},
  {name: 'css_svg_no_webgpu', owner: 'retained-js', ...runSubScript('tests/e2e/alt-renderers/smoke.mjs', [browser])},
  {name: 'gltf_loader_exporter_roundtrip', owner: 'retained-js', ...runSubScript('tests/e2e/smoke/gltf_roundtrip.mjs', [browser])},
  {name: 'editor_inspector', owner: 'retained-js', ...runSubScript('tests/e2e/inspector-editor/smoke.mjs', [browser])},
];

for (const c of checks) {
  assert.equal(c.passed, true, `Smoke check ${c.name} failed on ${browser}: ${c.stderr_tail || c.stdout_tail}`);
}

const summary = {
  schema_version: '1.0.0',
  recorded_at: new Date().toISOString(),
  bead: 'f3d-04-module-routing-exact-boundaries-6mv.6',
  browser,
  user_agent: entryBrowser.userAgent,
  total_cases: checks.length,
  passed_cases: checks.filter(c => c.passed).length,
  new_backend_cases: 0,
  summary_line: `${checks.length}/${checks.length} compatibility-route smoke checks passed on ${browser} (0 new-backend cases; 4 retained-js, 1 exact-backend)`,
  duration_ms: Date.now() - tStart,
  checks,
  passed: true,
};
const outDir = path.join(REPO_ROOT, 'evidence/04.6');
fs.mkdirSync(outDir, {recursive: true});
fs.writeFileSync(path.join(outDir, `smoke_${browser}.json`), JSON.stringify(summary, null, 2) + '\n');
console.log(summary.summary_line);
for (const c of checks) console.log(`  [${c.owner}] ${c.name}: PASS`);
