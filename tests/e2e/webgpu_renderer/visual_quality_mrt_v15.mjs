#!/usr/bin/env node
/**
 * Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) End-to-End Verification
 * for `F3D-VQ2.3`: Core-Legal 30 B / Extended 40 B Thin-MRT v1.5, Deferred-Indirect
 * Composite, Bitmask Bent-Normal GTSO, r186 Fog + `material.fog = false`, `alpha: true`
 * Canvas Preservation, Post-Composite Transparency, and Mixed Non-Deferred Materials.
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_mrt_v15.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn, execFileSync} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from './chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser), `Expected chrome or safari, got ${browser}`);

const W = 240;
const H = 160;

const pageHtml = `<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,">
<script type="importmap">${JSON.stringify({
  imports: {
    three: '/upstream/three.js/build/three.module.js',
    'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
    'three/tsl': '/upstream/three.js/build/three.tsl.js',
  },
})}</script></head><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
try {
  const T = await import('three/webgpu');
  if (T.REVISION !== '186') throw new Error('Expected pinned Three.js r186, got r' + T.REVISION);
  const { createWebGPURendererClass } = await import('/tools/ingest/three_renderer.mjs');

  function f16ToF32(hVal) {
    const s = (hVal & 0x8000) ? -1 : 1;
    const e = (hVal >> 10) & 0x1f;
    const m = hVal & 0x03ff;
    if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  }
  const linToU8 = v => {
    const c = Math.max(0, Math.min(1, v));
    const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.round(s * 255);
  };

  async function renderScene({ preset = 'studio', alpha = false, shadows = false, build, frames = 3 }) {
    const Renderer = createWebGPURendererClass(T, { visualPreset: preset });
    const canvas = document.createElement('canvas');
    canvas.width = ${W};
    canvas.height = ${H};
    document.body.appendChild(canvas);
    const renderer = new Renderer({ canvas, antialias: false, alpha });
    const errors = [];
    let device = null, originalSubmit = null, scopePushed = false;
    try {
      await renderer.init();
      if (shadows) renderer.shadowMap.enabled = true;
      renderer.setSize(${W}, ${H}, false);
      if (alpha) renderer.setClearColor(0x000000, 0);
      device = renderer._device;
      device.addEventListener('uncapturederror', ev => errors.push(String(ev.error?.message ?? ev.error)));
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      scopePushed = true;

      let currentTex = null, wantCapture = false, activeReadBuf = null, activeBpr = 0, capturedFmt = null;
      const ctx = canvas.getContext('webgpu');
      const acquire = ctx.getCurrentTexture.bind(ctx);
      ctx.getCurrentTexture = () => (currentTex = acquire());
      originalSubmit = device.queue.submit.bind(device.queue);
      device.queue.submit = cmds => {
        originalSubmit(cmds);
        if (!currentTex || !wantCapture) return;
        const fmt = currentTex.format;
        const bpp = fmt === 'rgba16float' ? 8 : 4;
        const bpr = Math.ceil((${W} * bpp) / 256) * 256;
        if (!activeReadBuf || activeBpr !== bpr) {
          activeReadBuf?.destroy();
          activeBpr = bpr;
          activeReadBuf = device.createBuffer({ size: bpr * ${H}, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        }
        capturedFmt = fmt;
        const enc = device.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: currentTex }, { buffer: activeReadBuf, bytesPerRow: activeBpr }, [${W}, ${H}, 1]);
        originalSubmit([enc.finish()]);
      };

      const { scene, camera } = build();
      await renderer.compileAsync(scene, camera);
      for (let f = 0; f < frames; f++) {
        currentTex = null;
        wantCapture = f === frames - 1;
        await renderer.renderAsync(scene, camera);
        await renderer.waitForGPU();
        wantCapture = false;
      }
      if (originalSubmit) device.queue.submit = originalSubmit;
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      scopePushed = false;
      if (valErr) errors.push('validation: ' + valErr.message);
      if (oomErr) errors.push('oom: ' + oomErr.message);

      if (!activeReadBuf) throw new Error('Swapchain texture was never captured');
      await activeReadBuf.mapAsync(GPUMapMode.READ);
      const rgba = new Uint8Array(${W} * ${H} * 4);
      if (capturedFmt === 'rgba16float') {
        const raw16 = new Uint16Array(activeReadBuf.getMappedRange());
        const stride = activeBpr / 2;
        for (let y = 0; y < ${H}; y++) {
          for (let x = 0; x < ${W}; x++) {
            const s = y * stride + x * 4, d = (y * ${W} + x) * 4;
            rgba[d] = linToU8(f16ToF32(raw16[s]));
            rgba[d + 1] = linToU8(f16ToF32(raw16[s + 1]));
            rgba[d + 2] = linToU8(f16ToF32(raw16[s + 2]));
            rgba[d + 3] = Math.round(Math.max(0, Math.min(1, f16ToF32(raw16[s + 3]))) * 255);
          }
        }
      } else {
        const raw8 = new Uint8Array(activeReadBuf.getMappedRange());
        const isBgra = (capturedFmt || '').startsWith('bgra');
        for (let y = 0; y < ${H}; y++) {
          for (let x = 0; x < ${W}; x++) {
            const s = y * activeBpr + x * 4, d = (y * ${W} + x) * 4;
            rgba[d] = isBgra ? raw8[s + 2] : raw8[s];
            rgba[d + 1] = raw8[s + 1];
            rgba[d + 2] = isBgra ? raw8[s] : raw8[s + 2];
            rgba[d + 3] = raw8[s + 3];
          }
        }
      }
      activeReadBuf.unmap();
      activeReadBuf.destroy();

      const diag = renderer.info?.f3d?.sessionDiagnostics?.renderer ?? null;
      return {
        errors,
        mrtMode: diag?.mrtMode ?? null,
        mrtAttachmentCount: diag?.mrtAttachmentCount ?? 1,
        mrtRenderBytesPerSample: diag?.mrtRenderBytesPerSample ?? null,
        mrtStorageBytesPerSample: diag?.mrtStorageBytesPerSample ?? null,
        deferredIndirectActive: diag?.deferredIndirectActive === true,
        depthNormalsSkipped: diag?.depthNormalsSkipped === true,
        bentNormalActive: diag?.bentNormalActive === true,
        transparentPostPassDispatched: diag?.transparentPostPassDispatched === true,
        visualPasses: diag?.visualPasses ?? 0,
        rgba: Array.from(rgba),
      };
    } finally {
      if (originalSubmit && device) device.queue.submit = originalSubmit;
      if (scopePushed && device) {
        await device.popErrorScope().catch(() => {});
        await device.popErrorScope().catch(() => {});
      }
      renderer.dispose();
      canvas.remove();
    }
  }

  // 1. Fog fidelity (linear Fog + material.fog=false)
  const fogLinear = await renderScene({
    preset: 'studio',
    build() {
      const scene = new T.Scene();
      scene.background = new T.Color(0x0a1c44);
      scene.fog = new T.Fog(0x1040ee, 2.0, 10.0);
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 50);
      camera.position.set(0, 0, 5);
      const dir = new T.DirectionalLight(0xffffff, 2.5); dir.position.set(0, 1, 5); scene.add(dir);
      // Left distant red box WITH fog=true (at z=-5 -> distance 10 >= fogFar -> fully fogged blue!)
      const fogged = new T.Mesh(new T.BoxGeometry(2.5, 2.5, 1), new T.MeshStandardMaterial({ color: 0xee1818, roughness: 0.7, fog: true }));
      fogged.position.set(-2.0, 0, -5.0);
      scene.add(fogged);
      // Right distant red box WITH fog=false (at z=-5 -> MUST remain vivid red!)
      const unfogged = new T.Mesh(new T.BoxGeometry(2.5, 2.5, 1), new T.MeshStandardMaterial({ color: 0xee1818, roughness: 0.7, fog: false }));
      unfogged.position.set(2.0, 0, -5.0);
      scene.add(unfogged);
      return { scene, camera };
    },
  });

  // 2. FogExp2 fidelity + material.fog=false
  const fogExp2 = await renderScene({
    preset: 'studio',
    build() {
      const scene = new T.Scene();
      scene.background = new T.Color(0x0a3820);
      scene.fog = new T.FogExp2(0x14cc44, 0.28);
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 50);
      camera.position.set(0, 0, 5);
      const dir = new T.DirectionalLight(0xffffff, 2.5); dir.position.set(0, 1, 5); scene.add(dir);
      const fogged = new T.Mesh(new T.BoxGeometry(2.5, 2.5, 1), new T.MeshStandardMaterial({ color: 0xee1818, roughness: 0.7, fog: true }));
      fogged.position.set(-2.0, 0, -5.0);
      scene.add(fogged);
      const unfogged = new T.Mesh(new T.BoxGeometry(2.5, 2.5, 1), new T.MeshStandardMaterial({ color: 0xee1818, roughness: 0.7, fog: false }));
      unfogged.position.set(2.0, 0, -5.0);
      scene.add(unfogged);
      return { scene, camera };
    },
  });

  // 3. alpha: true canvas preservation (empty sky a===0, opaque center cube a===255)
  const alphaCanvas = await renderScene({
    preset: 'studio',
    alpha: true,
    build() {
      const scene = new T.Scene();
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 40);
      camera.position.set(0, 0, 5);
      scene.add(new T.DirectionalLight(0xffffff, 2.5));
      const cube = new T.Mesh(new T.BoxGeometry(1.6, 1.6, 1.6), new T.MeshStandardMaterial({ color: 0xd85530, roughness: 0.4 }));
      scene.add(cube);
      return { scene, camera };
    },
  });

  // 4. Post-composite transparency WITH live projected shadows (verifies opaque->transparent shadowFrame reuse!)
  const transparentScene = await renderScene({
    preset: 'studio',
    shadows: true,
    build() {
      const scene = new T.Scene();
      scene.background = new T.Color(0x101018);
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 40);
      camera.position.set(0, 0, 5);
      const dir = new T.DirectionalLight(0xffffff, 2.5);
      dir.position.set(0.5, 2, 5);
      dir.castShadow = true;
      dir.shadow.mapSize.set(256, 256);
      scene.add(dir);
      const wall = new T.Mesh(new T.PlaneGeometry(8, 6), new T.MeshStandardMaterial({ color: 0xd02020, roughness: 0.75 }));
      wall.position.set(0, 0, -1.5);
      wall.receiveShadow = true;
      scene.add(wall);
      const caster = new T.Mesh(new T.BoxGeometry(0.5, 0.5, 0.5), new T.MeshStandardMaterial({ color: 0xdddddd, roughness: 0.5 }));
      caster.position.set(2.2, 1.4, 0.2);
      caster.castShadow = true;
      scene.add(caster);
      const glass = new T.Mesh(
        new T.PlaneGeometry(2.4, 2.4),
        new T.MeshStandardMaterial({ color: 0x20ee40, roughness: 0.15, transparent: true, opacity: 0.55 }),
      );
      glass.position.set(0, 0, 1.2);
      glass.receiveShadow = true;
      scene.add(glass);
      return { scene, camera };
    },
  });

  // 5. Mixed non-deferred + deferred opaque materials (Standard + Clearcoat + Phong + Lambert + Basic + Emissive)
  const mixedMaterials = await renderScene({
    preset: 'studio',
    build() {
      const scene = new T.Scene();
      scene.background = new T.Color(0x0c1018);
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 40);
      camera.position.set(0, 0.4, 6.2);
      const dir = new T.DirectionalLight(0xfff4e0, 2.2); dir.position.set(2, 4, 4); scene.add(dir);
      scene.add(new T.AmbientLight(0xffffff, 0.25));
      const geo = new T.SphereGeometry(0.55, 20, 16);
      const mats = [
        new T.MeshStandardMaterial({ color: 0xd0a040, metalness: 0.9, roughness: 0.12 }),
        new T.MeshPhysicalMaterial({ color: 0x3055cc, metalness: 0.1, roughness: 0.35, clearcoat: 1.0, clearcoatRoughness: 0.08 }),
        new T.MeshPhongMaterial({ color: 0x44aa55, specular: 0x888888, shininess: 60 }),
        new T.MeshLambertMaterial({ color: 0xcc6644 }),
        new T.MeshBasicMaterial({ color: 0x30e8ff }),
        new T.MeshNormalMaterial(),
      ];
      mats.forEach((m, i) => {
        const mesh = new T.Mesh(geo, m);
        mesh.position.set((i - 2.5) * 1.15, 0, 0);
        scene.add(mesh);
      });
      return { scene, camera };
    },
  });

  // 6. Parity non-interference check
  const parityA = await renderScene({
    preset: 'parity',
    frames: 2,
    build() {
      const scene = new T.Scene();
      scene.background = new T.Color(0x141820);
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 40);
      camera.position.set(0, 0, 5);
      scene.add(new T.DirectionalLight(0xffffff, 2));
      scene.add(new T.Mesh(new T.BoxGeometry(1.5, 1.5, 1.5), new T.MeshStandardMaterial({ color: 0xaa3344 })));
      return { scene, camera };
    },
  });
  const parityB = await renderScene({
    preset: 'parity',
    frames: 2,
    build() {
      const scene = new T.Scene();
      scene.background = new T.Color(0x141820);
      const camera = new T.PerspectiveCamera(45, ${W}/${H}, 0.1, 40);
      camera.position.set(0, 0, 5);
      scene.add(new T.DirectionalLight(0xffffff, 2));
      scene.add(new T.Mesh(new T.BoxGeometry(1.5, 1.5, 1.5), new T.MeshStandardMaterial({ color: 0xaa3344 })));
      return { scene, camera };
    },
  });

  post({ ok: true, results: { fogLinear, fogExp2, alphaCanvas, transparentScene, mixedMaterials, parityA, parityB } });
} catch (err) {
  post({ ok: false, error: String(err?.stack ?? err) });
}
</script></body></html>`;

const MIME = {'.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.mjs': 'application/javascript; charset=utf-8'};
let resolveDone;
const done = new Promise(r => { resolveDone = r; });

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (urlPath === '/' || urlPath === '/index.html') {
    res.writeHead(200, {'content-type': MIME['.html'], 'cache-control': 'no-store'});
    res.end(pageHtml);
    return;
  }
  if (urlPath === '/result' && req.method === 'POST') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      res.writeHead(204); res.end();
      try { resolveDone(JSON.parse(body)); } catch (e) { resolveDone({ok: false, error: 'Bad JSON: ' + e.message}); }
    });
    return;
  }
  const full = path.resolve(REPO_ROOT, decodeURIComponent(urlPath).replace(/^\/+/, ''));
  if (!full.startsWith(REPO_ROOT) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
    res.writeHead(404); res.end('not found'); return;
  }
  res.writeHead(200, {'content-type': MIME[path.extname(full)] ?? 'application/octet-stream', 'cache-control': 'no-store'});
  fs.createReadStream(full).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-mrt15-chrome-'));
  proc = spawn(findChromeBinary(), [
    '--headless=new', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
    '--no-first-run', '--no-default-browser-check', `--user-data-dir=${userDataDir}`, url,
  ], {stdio: 'ignore'});
} else {
  proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
}

function sampleRegion(rgba, x0, y0, x1, y1) {
  let r = 0, g = 0, b = 0, a = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const o = (y * W + x) * 4;
      r += rgba[o]; g += rgba[o + 1]; b += rgba[o + 2]; a += rgba[o + 3]; n++;
    }
  }
  return [+(r / n).toFixed(1), +(g / n).toFixed(1), +(b / n).toFixed(1), +(a / n).toFixed(1)];
}

try {
  const r = await Promise.race([
    done,
    new Promise((_, rej) => {
      const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser} Thin-MRT v1.5 harness`)), browser === 'safari' ? 120000 : 60000);
      t.unref();
    }),
  ]);
  assert.equal(r.ok, true, r.error);
  const {fogLinear, fogExp2, alphaCanvas, transparentScene, mixedMaterials, parityA, parityB} = r.results;

  // 1. Zero GPU errors across all runs + Thin-MRT v1.5 active on all 5 enhanced scenes
  for (const [name, run] of Object.entries({fogLinear, fogExp2, alphaCanvas, transparentScene, mixedMaterials})) {
    assert.deepEqual(run.errors, [], `${name} GPU errors on ${browser}: ${run.errors.join('; ')}`);
    assert.ok(['mrt-v15-core', 'mrt-v15-extended'].includes(run.mrtMode), `${name} must use Thin-MRT v1.5, got ${run.mrtMode}`);
    assert.equal(run.deferredIndirectActive, true, `${name} must run Deferred-Indirect composite`);
    assert.equal(run.depthNormalsSkipped, true, `${name} must skip depth-normals pass`);
    assert.equal(run.bentNormalActive, true, `${name} must activate bent-normal GTSO`);
  }

  // 2. Linear Fog: left box (fog=true) turns strongly blue; right box (fog=false) stays vividly red!
  const linLeft = sampleRegion(fogLinear.rgba, 55, 65, 90, 95);
  const linRight = sampleRegion(fogLinear.rgba, 150, 65, 185, 95);
  assert.ok(linLeft[2] > linLeft[0] + 40, `Linear fogged box must be blue-dominant on ${browser}: left=${linLeft}`);
  assert.ok(linRight[0] > linRight[2] + 50, `Linear fog=false box must stay red-dominant on ${browser}: right=${linRight}`);

  // 3. FogExp2: left box (fog=true) turns strongly green; right box (fog=false) stays vividly red!
  const expLeft = sampleRegion(fogExp2.rgba, 55, 65, 90, 95);
  const expRight = sampleRegion(fogExp2.rgba, 150, 65, 185, 95);
  assert.ok(expLeft[1] > expLeft[0] + 30, `Exp2 fogged box must be green-dominant on ${browser}: left=${expLeft}`);
  assert.ok(expRight[0] > expRight[1] + 50, `Exp2 fog=false box must stay red-dominant on ${browser}: right=${expRight}`);

  // 4. alpha: true canvas: corner sky pixel has alpha === 0, center cube pixel has alpha === 255!
  const skyCorner = sampleRegion(alphaCanvas.rgba, 4, 4, 16, 16);
  const cubeCenter = sampleRegion(alphaCanvas.rgba, 110, 70, 130, 90);
  assert.equal(skyCorner[3], 0, `alpha:true empty sky must preserve alpha=0 on ${browser}, got ${skyCorner}`);
  assert.equal(cubeCenter[3], 255, `alpha:true opaque cube must preserve alpha=255 on ${browser}, got ${cubeCenter}`);

  // 5. Post-composite transparency: dispatched on transparentScene, skipped on opaque fogLinear!
  assert.equal(transparentScene.transparentPostPassDispatched, true, 'Transparent scene must dispatch post-composite transparent pass');
  assert.equal(fogLinear.transparentPostPassDispatched, false, 'Opaque-only scene must skip transparent pass');
  const wallEdge = sampleRegion(transparentScene.rgba, 20, 70, 40, 90);
  const glassCenter = sampleRegion(transparentScene.rgba, 105, 65, 135, 95);
  assert.ok(wallEdge[0] > wallEdge[1] + 40, `Exposed red wall must be red-dominant on ${browser}: ${wallEdge}`);
  assert.ok(glassCenter[1] > wallEdge[1] + 40 && glassCenter[0] > 40,
    `Transparent green glass over red wall must blend green+red cleanly on ${browser}: glass=${glassCenter} wall=${wallEdge}`);

  // 6. Mixed non-deferred + deferred opaque materials render with non-zero bright content across all 5 spheres
  const mixedCenter = sampleRegion(mixedMaterials.rgba, 30, 65, 210, 95);
  assert.ok(mixedCenter[0] > 40 && mixedCenter[1] > 40 && mixedCenter[2] > 40,
    `Mixed Standard/Clearcoat/Phong/Lambert/Basic spheres must all render brightly: ${mixedCenter}`);

  // 7. Parity non-interference: mrtMode===null, visualPasses===0, maxPixelDiff===0
  assert.deepEqual(parityA.errors, [], `parityA errors: ${parityA.errors}`);
  assert.equal(parityA.mrtMode, null, 'Parity must not activate Thin-MRT');
  assert.equal(parityA.visualPasses, 0, 'Parity must not run visual passes');
  let maxDiff = 0;
  for (let i = 0; i < parityA.rgba.length; i++) maxDiff = Math.max(maxDiff, Math.abs(parityA.rgba[i] - parityB.rgba[i]));
  assert.equal(maxDiff, 0, `Parity repeatability drifted: maxDiff=${maxDiff}`);

  console.log(JSON.stringify({
    browser,
    passed: true,
    mrtMode: fogLinear.mrtMode,
    mrtAttachmentCount: fogLinear.mrtAttachmentCount,
    mrtRenderBytesPerSample: fogLinear.mrtRenderBytesPerSample,
    mrtStorageBytesPerSample: fogLinear.mrtStorageBytesPerSample,
    fogLinear: {foggedLeft: linLeft, unfoggedRight: linRight},
    fogExp2: {foggedLeft: expLeft, unfoggedRight: expRight},
    alphaCanvas: {skyCorner, cubeCenter},
    transparentScene: {
      transparentPostPassDispatched: transparentScene.transparentPostPassDispatched,
      opaqueScenePostPassDispatched: fogLinear.transparentPostPassDispatched,
      wallEdge,
      glassCenter,
    },
    mixedMaterialsMeanRgb: mixedCenter,
    parityMaxPixelDiff: maxDiff,
  }, null, 2));
} finally {
  if (browser === 'chrome' && proc && proc.exitCode === null) {
    proc.kill('SIGTERM');
    const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
    t.unref();
  } else if (browser === 'safari') {
    try {
      execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${url}")`], { stdio: 'ignore', timeout: 3000 });
    } catch {}
  }
  proc?.unref?.();
  server.closeAllConnections?.();
  await new Promise(r => server.close(r));
}
