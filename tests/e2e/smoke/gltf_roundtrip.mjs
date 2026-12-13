#!/usr/bin/env node
/**
 * Real-browser runtime GLTFLoader -> transform mutate -> GLTFExporter -> re-import
 * round-trip smoke test through the compatibility facade (Plan §3.3, §5.14; Bead 6mv.6).
 *
 * Also verifies WebGPU-absent (`navigator.gpu` deleted) & zero Wasm instantiation.
 * Usage: node tests/e2e/smoke/gltf_roundtrip.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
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
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.json': 'application/json; charset=utf-8',
};

function makeHtml(mode) {
  const isFacade = mode === 'facade';
  const imap = isFacade
    ? {
        imports: {
          'three': '/__facade__/three.js',
          'three/webgpu': '/__facade__/webgpu.js',
          'three/tsl': '/__facade__/tsl.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      }
    : {
        imports: {
          'three': '/upstream/three.js/build/three.module.js',
          'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
          'three/tsl': '/upstream/three.js/build/three.tsl.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      };
  return `<!doctype html><html><body><script>
// Remove WebGPU & instrument WebAssembly to prove CPU/loader path needs neither.
try { Object.defineProperty(navigator, 'gpu', {value: undefined, configurable: true}); } catch {}
window.__wasmCalls = 0;
const origInst = WebAssembly.instantiate;
const origStream = WebAssembly.instantiateStreaming;
WebAssembly.instantiate = function(...args) { window.__wasmCalls++; return origInst.apply(this, args); };
if (origStream) {
  WebAssembly.instantiateStreaming = function(...args) { window.__wasmCalls++; return origStream.apply(this, args); };
}
const post = p => fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script>
<script type="importmap">${JSON.stringify(imap)}</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';

try {
  const loader = new GLTFLoader();
  // Runtime asset URL with query nonce (not statically baked into the build).
  const gltf = await loader.loadAsync('/upstream/three.js/examples/models/gltf/Flamingo.glb?runtime=1');
  const summarize = root => {
    let nodes = 0, meshes = 0, vertices = 0;
    let firstMeshName = null;
    root.traverse(obj => {
      nodes++;
      if (obj.isMesh) {
        meshes++;
        if (firstMeshName === null) firstMeshName = obj.name || 'unnamed';
        vertices += obj.geometry?.attributes?.position?.count ?? 0;
      }
    });
    return {nodes, meshes, vertices, firstMeshName};
  };
  const before = summarize(gltf.scene);
  const instanceChecks = {
    sceneIsObject3D: gltf.scene instanceof THREE.Object3D,
    hasMeshInstance: false,
  };
  let target = null;
  gltf.scene.traverse(obj => {
    if (obj.isMesh && !target) {
      target = obj;
      instanceChecks.hasMeshInstance = obj instanceof THREE.Mesh;
    }
  });
  if (!target) throw new Error('No mesh found in duck.glb');
  target.name = 'f3d_mutated_duck_mesh';
  target.position.set(1.25, -2.5, 3.75);
  target.scale.set(1.5, 0.75, 2.0);
  target.updateMatrixWorld(true);

  const exporter = new GLTFExporter();
  const glbBuffer = await exporter.parseAsync(gltf.scene, {binary: true});
  const gltfJson = await exporter.parseAsync(gltf.scene, {binary: false});

  const reimported = await new Promise((resolve, reject) => {
    loader.parse(glbBuffer, '', resolve, reject);
  });
  const after = summarize(reimported.scene);
  const mutatedNode = reimported.scene.getObjectByName('f3d_mutated_duck_mesh');
  if (!mutatedNode) throw new Error('Mutated mesh node missing after GLB round-trip');

  await post({
    ok: true,
    mode: ${JSON.stringify(mode)},
    userAgent: navigator.userAgent,
    webgpuAbsent: navigator.gpu === undefined,
    wasmCalls: window.__wasmCalls,
    before,
    after,
    instanceChecks,
    glbByteLength: glbBuffer.byteLength,
    jsonNodeCount: gltfJson.nodes?.length ?? 0,
    jsonMeshCount: gltfJson.meshes?.length ?? 0,
    mutatedPos: mutatedNode.position.toArray().map(n => +n.toFixed(5)),
    mutatedScale: mutatedNode.scale.toArray().map(n => +n.toFixed(5)),
  });
} catch (err) {
  await post({ok: false, mode: ${JSON.stringify(mode)}, error: String(err?.stack ?? err)});
}
</script></body></html>`;
}

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_gltf_chrome_'));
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

export async function runGltfRoundtrip(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  const waiters = new Map();
  const threeSrc = generateRoutedThreeRootSource();
  const webgpuSrc = generateRoutedWebGPUSource();
  const tslSrc = generateRoutedTslSource();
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
          const fn = waiters.get(tag);
          if (fn) { waiters.delete(tag); fn(parsed); }
        } catch (err) {
          res.writeHead(400); res.end(String(err));
        }
      });
      return;
    }
    if (p === '/upstream') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeHtml('upstream')); return; }
    if (p === '/facade') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeHtml('facade')); return; }
    if (p === '/__facade__/three.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(threeSrc); return; }
    if (p === '/__facade__/webgpu.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(webgpuSrc); return; }
    if (p === '/__facade__/tsl.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(tslSrc); return; }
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
  try {
    const up = await runBrowser(browser, `${base}/upstream`, awaitTag('upstream'));
    assert.equal(up.ok, true, `upstream failed: ${up.error}`);
    const fac = await runBrowser(browser, `${base}/facade`, awaitTag('facade'));
    assert.equal(fac.ok, true, `facade failed: ${fac.error}`);

    assert.equal(fac.webgpuAbsent, true);
    assert.equal(fac.wasmCalls, 0);
    assert.deepEqual(fac.instanceChecks, {sceneIsObject3D: true, hasMeshInstance: true});
    assert.deepEqual(fac.before, up.before);
    assert.equal(fac.after.meshes, fac.before.meshes);
    assert.equal(fac.after.vertices, fac.before.vertices);
    assert.deepEqual(fac.after, up.after);
    assert.equal(fac.glbByteLength, up.glbByteLength);
    assert.equal(fac.jsonNodeCount, up.jsonNodeCount);
    assert.equal(fac.jsonMeshCount, up.jsonMeshCount);
    assert.deepEqual(fac.mutatedPos, [1.25, -2.5, 3.75]);
    assert.deepEqual(fac.mutatedScale, [1.5, 0.75, 2.0]);

    const out = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-04-module-routing-exact-boundaries-6mv.6',
      owner: 'retained-js',
      browser,
      user_agent: fac.userAgent,
      asset: 'upstream/three.js/examples/models/gltf/Flamingo.glb',
      webgpu_absent: fac.webgpuAbsent,
      wasm_instantiations: fac.wasmCalls,
      before: fac.before,
      after: fac.after,
      glb_byte_length: fac.glbByteLength,
      mutated_pos: fac.mutatedPos,
      mutated_scale: fac.mutatedScale,
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/04.6');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, `gltf_roundtrip_${browser}.json`), JSON.stringify(out, null, 2) + '\n');
    console.log(JSON.stringify({
      browser, owner: 'retained-js', passed: true,
      wasmCalls: fac.wasmCalls, meshes: fac.after.meshes, vertices: fac.after.vertices, glbBytes: fac.glbByteLength,
    }));
    return out;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await runGltfRoundtrip(process.argv[2] ?? 'chrome');
}
