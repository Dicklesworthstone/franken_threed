import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { classifyStartupBoundary, extractInlineModuleScripts } from './startup_boundary.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

test('classifyStartupBoundary detects no-gpu-startup for CPU-only modules', () => {
  const r = classifyStartupBoundary(`
    import { Vector3, Matrix4 } from 'three';
    export const v = new Vector3(1, 2, 3).applyMatrix4(new Matrix4());
  `);
  assert.equal(r.mode, 'no-gpu-startup');
  assert.equal(r.admitsPreEntryBootstrap, false);
  assert.deepEqual(r.blockers, []);
});

test('classifyStartupBoundary detects source async boundaries on WebGPURenderer and async loaders', () => {
  const webgpu = classifyStartupBoundary(`
    import * as THREE from 'three/webgpu';
    const renderer = new THREE.WebGPURenderer({ antialias: true });
    await renderer.init();
    renderer.render(scene, camera);
  `);
  assert.equal(webgpu.mode, 'source-async-boundary');
  assert.equal(webgpu.hasTopLevelAwait, true);
  assert.ok(webgpu.sourceAsyncBoundaries.includes('await:init'));
  assert.equal(webgpu.admitsPreEntryBootstrap, false);

  const webglAsyncLoader = classifyStartupBoundary(`
    import * as THREE from 'three';
    async function init() {
      const gltf = await loader.loadAsync('model.glb');
      const r = new THREE.WebGLRenderer();
      r.render(gltf.scene, camera);
    }
    init();
  `);
  assert.equal(webglAsyncLoader.mode, 'source-async-boundary');
  assert.ok(webglAsyncLoader.sourceAsyncBoundaries.includes('await:loadAsync'));
});

test('classifyStartupBoundary admits pre-entry bootstrap for observation-free sync WebGL startup', () => {
  const r = classifyStartupBoundary(`
    import * as THREE from 'three';
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(640, 480);
    document.body.appendChild(renderer.domElement);
    button.addEventListener('click', () => {
      renderer.domElement.requestPointerLock();
      renderer.domElement.requestFullscreen();
    });
    renderer.render(scene, camera);
  `);
  assert.equal(r.mode, 'pre-entry-bootstrap');
  assert.equal(r.admitsPreEntryBootstrap, true);
  assert.equal(r.admitsDeferredWebglSnapshots, true);
  assert.deepEqual(r.eventActivationHandlers.sort(), ['requestFullscreen', 'requestPointerLock']);
});

test('classifyStartupBoundary fails closed to exact-route-required on sync canvas/GL, activation, dynamic code, or parse error', () => {
  const cases = [
    ['getContext', `const r = new THREE.WebGLRenderer(); const gl = r.getContext();`],
    ['toDataURL', `const r = new THREE.WebGLRenderer(); r.render(s, c); const url = r.domElement.toDataURL();`],
    ['readRenderTargetPixels', `const r = new THREE.WebGLRenderer(); r.readRenderTargetPixels(rt, 0, 0, 1, 1, buf);`],
    ['sync-activation', `const r = new THREE.WebGLRenderer(); canvas.requestPointerLock();`],
    ['sync-media-play', `const r = new THREE.WebGLRenderer(); video.play();`],
    ['eval', `const r = new THREE.WebGLRenderer(); eval('1+1');`],
    ['indirect-eval', `const r = new THREE.WebGLRenderer(); (0, eval)('1+1');`],
    ['new Function', `const r = new THREE.WebGLRenderer(); new Function('return 1')();`],
    ['parse-error', `const r = new THREE.WebGLRenderer(;;;`],
  ];
  for (const [label, src] of cases) {
    const r = classifyStartupBoundary(src);
    assert.equal(r.mode, 'exact-route-required', `expected exact-route-required for ${label}, got ${JSON.stringify(r)}`);
    assert.equal(r.admitsPreEntryBootstrap, false, label);
    assert.ok(r.blockers.length > 0, label);
  }
  // Aliased constructor imports are detected cleanly.
  const aliased = classifyStartupBoundary(`import { WebGLRenderer as GL } from 'three'; new GL();`);
  assert.equal(aliased.renderers.webgl, true);
  assert.equal(aliased.mode, 'pre-entry-bootstrap');
  const aliasedGpu = classifyStartupBoundary(`import { WebGPURenderer as GPU } from 'three/webgpu'; const r = new GPU(); await r.init();`);
  assert.equal(aliasedGpu.renderers.webgpu, true);
  assert.equal(aliasedGpu.mode, 'source-async-boundary');
  // Async readback does NOT falsely trigger sync blocker.
  const asyncRead = classifyStartupBoundary(`
    const r = new THREE.WebGPURenderer();
    await r.init();
    await r.readRenderTargetPixelsAsync(rt, 0, 0, 1, 1, buf);
  `);
  assert.equal(asyncRead.mode, 'source-async-boundary');
});

test('classifyStartupBoundary classifies real unmodified r186 H1 and H2 entry scripts', () => {
  const h1Html = fs.readFileSync(path.join(REPO_ROOT, 'upstream/three.js/examples/webgpu_performance_renderbundle.html'), 'utf8');
  const h1Scripts = extractInlineModuleScripts(h1Html);
  assert.ok(h1Scripts.inline.length >= 1);
  const h1 = classifyStartupBoundary(h1Scripts.inline.join('\n'));
  assert.equal(h1.renderers.webgpu, true);
  assert.equal(h1.mode, 'source-async-boundary', JSON.stringify(h1));

  const h2Html = fs.readFileSync(path.join(REPO_ROOT, 'upstream/three.js/examples/webgl_marchingcubes.html'), 'utf8');
  const h2Scripts = extractInlineModuleScripts(h2Html);
  assert.ok(h2Scripts.inline.length >= 1);
  const h2 = classifyStartupBoundary(h2Scripts.inline.join('\n'));
  assert.equal(h2.renderers.webgl, true);
  assert.equal(h2.mode, 'pre-entry-bootstrap', JSON.stringify(h2));
  assert.equal(h2.admitsDeferredWebglSnapshots, true);
});
