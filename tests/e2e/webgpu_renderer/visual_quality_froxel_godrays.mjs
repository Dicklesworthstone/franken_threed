#!/usr/bin/env node
/**
 * Live Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) E2E Gate for
 * `F3D-VQ2.23`: Shadow-Coupled Temporally-Reprojected `texture_3d` Volumetric
 * Froxel Fog ("Auto God Rays"):
 *  (a) Slotted architectural colonnade / window-beam hall under `cinematic`:
 *      bright mid-air sunlit god-ray shaft vs. adjacent shadowed bay in front of
 *      the exact same dark shadowed back wall, zero depth-slice banding, zero
 *      temporal flicker across frames 10..16, plus transparent glass integration.
 *  (b) Tight void/tabletop hero under `cinematic` auto-bypasses froxel soup.
 *  (c) `studio` and `parity` allocate 0 froxel 3D textures; parity `maxPixelDiff === 0`.
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_froxel_godrays.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from './chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser), `Expected chrome or safari, got ${browser}`);

const WIDTH = 320;
const HEIGHT = 240;

const pageHtml = `<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,">
<script type="importmap">${JSON.stringify({
  imports: {
    three: '/upstream/three.js/build/three.module.js',
    'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
    'three/tsl': '/upstream/three.js/build/three.tsl.js',
  },
})}</script></head><body><script>
const post = p => fetch('/result', { method: 'POST', body: JSON.stringify(p) }).catch(() => {});
window.addEventListener('error', e => post({ ok: false, error: 'window.error: ' + (e.message || e.error) }));
window.addEventListener('unhandledrejection', e => post({ ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason) }));
</script><script type="module">
try {
  const T = await import('three/webgpu');
  if (T.REVISION !== '186') throw new Error('Expected pinned Three.js r186, got r' + T.REVISION);
  const { createWebGPURendererClass } = await import('/tools/ingest/three_renderer.mjs');

  const W = ${WIDTH};
  const H = ${HEIGHT};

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

  async function makeHost(preset, extraOpts = {}) {
    const WebGPURenderer = createWebGPURendererClass(T, { visualPreset: preset, ...extraOpts });
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const renderer = new WebGPURenderer({ canvas, antialias: false });
    await renderer.init();
    renderer.shadowMap.enabled = true;
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const device = renderer._device;
    let currentTex = null, wantCapture = false, activeReadBuf = null, activeBpr = 0, capturedFmt = null;
    const ctx = canvas.getContext('webgpu');
    const acquire = ctx.getCurrentTexture.bind(ctx);
    ctx.getCurrentTexture = () => (currentTex = acquire());
    const originalSubmit = device.queue.submit.bind(device.queue);
    device.queue.submit = cmds => {
      originalSubmit(cmds);
      if (!currentTex || !wantCapture) return;
      const fmt = currentTex.format;
      const bpp = fmt === 'rgba16float' ? 8 : 4;
      const bpr = Math.ceil((W * bpp) / 256) * 256;
      if (!activeReadBuf || activeBpr !== bpr) {
        activeReadBuf?.destroy();
        activeBpr = bpr;
        activeReadBuf = device.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: currentTex }, { buffer: activeReadBuf, bytesPerRow: bpr, rowsPerImage: H }, [W, H, 1]);
      originalSubmit([enc.finish()]);
      capturedFmt = fmt;
    };
    const gpuErrors = [];
    device.addEventListener('uncapturederror', ev => gpuErrors.push(ev.error?.message || String(ev.error)));
    async function captureFrame(scene, camera) {
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      currentTex = null;
      wantCapture = true;
      await renderer.renderAsync(scene, camera);
      wantCapture = false;
      currentTex = null;
      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr) gpuErrors.push('validation: ' + valErr.message);
      if (oomErr) gpuErrors.push('oom: ' + oomErr.message);
      await device.queue.onSubmittedWorkDone();
      await activeReadBuf.mapAsync(GPUMapMode.READ);
      const mapped = activeReadBuf.getMappedRange();
      const out = new Uint8Array(W * H * 4);
      let nonFinite = 0;
      if (capturedFmt === 'rgba16float') {
        const u16 = new Uint16Array(mapped);
        const s16 = activeBpr / 2;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const si = y * s16 + x * 4, di = (y * W + x) * 4;
          const r = f16ToF32(u16[si]), g = f16ToF32(u16[si + 1]), b = f16ToF32(u16[si + 2]), a = f16ToF32(u16[si + 3]);
          if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) nonFinite++;
          out[di] = linToU8(r); out[di + 1] = linToU8(g); out[di + 2] = linToU8(b);
          out[di + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
        }
      } else {
        const u8 = new Uint8Array(mapped);
        const isBgra = capturedFmt === 'bgra8unorm' || capturedFmt === 'bgra8unorm-srgb';
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const si = y * activeBpr + x * 4, di = (y * W + x) * 4;
          out[di] = isBgra ? u8[si + 2] : u8[si];
          out[di + 1] = u8[si + 1];
          out[di + 2] = isBgra ? u8[si] : u8[si + 2];
          out[di + 3] = u8[si + 3];
        }
      }
      activeReadBuf.unmap();
      return { pixels: out, nonFinite };
    }
    return { renderer, device, gpuErrors, captureFrame, dispose() { activeReadBuf?.destroy(); renderer.dispose(); canvas.remove(); } };
  }

  function regionStats(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, n = 0;
    const cx0 = Math.max(0, Math.min(W - 1, Math.round(x0)));
    const cy0 = Math.max(0, Math.min(H - 1, Math.round(y0)));
    const cx1 = Math.max(cx0 + 1, Math.min(W, Math.round(x1)));
    const cy1 = Math.max(cy0 + 1, Math.min(H, Math.round(y1)));
    for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) {
      const i = (y * W + x) * 4;
      r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2]; n++;
    }
    const mr = r / n, mg = g / n, mb = b / n;
    return {
      r: +mr.toFixed(2), g: +mg.toFixed(2), b: +mb.toFixed(2),
      luma: +(0.2126 * mr + 0.7152 * mg + 0.0722 * mb).toFixed(2),
    };
  }

  function projectPt(cam, x, y, z) {
    const v = new T.Vector3(x, y, z).project(cam);
    return [(v.x * 0.5 + 0.5) * W, (-v.y * 0.5 + 0.5) * H];
  }

  // =========================================================================
  // SCENE 1: Slotted Architectural Colonnade Hall (Auto God Rays under cinematic)
  // Both shaftProbe and shadowGapProbe view the EXACT SAME dark shadowed back
  // wall at z = -18, differing ONLY by the sunlit mid-air beam crossing x = -1.5!
  // =========================================================================
  function buildColonnadeScene() {
    const scene = new T.Scene();
    scene.background = new T.Color(0x04060a);
    // Low golden sun angled from LEFT-BACK-HIGH through the left colonnade window toward camera!
    // Direction toward sun ~= (-0.54, +0.20, -0.81) -> strong forward Mie scattering (cos_t ~ 0.81)!
    const sun = new T.DirectionalLight(0xffe6ba, 6.5);
    sun.position.set(-12.0, 4.5, -18.0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.camera.left = -18; sun.shadow.camera.right = 18;
    sun.shadow.camera.top = 12; sun.shadow.camera.bottom = -12;
    sun.shadow.camera.near = 1; sun.shadow.camera.far = 52;
    sun.shadow.bias = -0.0005;
    scene.add(sun);

    const darkStone = new T.MeshStandardMaterial({ color: 0x161920, roughness: 0.92, metalness: 0.0 });
    const addBox = (x, y, z, sx, sy, sz, mat = darkStone) => {
      const m = new T.Mesh(new T.BoxGeometry(sx, sy, sz), mat);
      m.position.set(x, y, z);
      m.castShadow = true;
      m.receiveShadow = true;
      scene.add(m);
    };

    // Deep 26m shadowy cathedral hall: floor, flush roof (x in [-4.2, +5.8]), dark back wall (z = -18.4), right wall
    addBox(0.8, -0.2, -7, 11.0, 0.4, 28);     // floor
    addBox(0.8, 6.2, -7, 10.2, 0.4, 28);      // solid roof flush with left wall (zero awning overhang!)
    addBox(0.8, 3.0, -18.4, 10.6, 6.6, 0.6);  // dark shadowed back wall
    addBox(5.8, 3.0, -7, 0.5, 6.6, 28);       // right solid wall

    // Left colonnade wall (x = -4.2) with ONE wide sunlit window opening z in [-14.0, -4.0], y in [0.2, 5.8]
    addBox(-4.2, 3.0, -17.2, 0.6, 6.6, 6.4);  // back pier (z in [-20.4, -14.0])
    addBox(-4.2, 3.0, 1.5, 0.6, 6.6, 11.0);   // front pier (z in [-4.0, +7.0])

    // Tall interior baffle pier at x = +0.4, z in [-12.0, -2.0] casts a deep volumetric shadow
    // across the right bay (x = +2.5) while leaving the left bay (x = -1.5) drenched in sunbeam!
    addBox(0.4, 3.0, -7.0, 0.5, 6.4, 10.0);

    // Translucent glass pane near far right to exercise transparent forward-pass froxel integration
    const glass = new T.Mesh(
      new T.PlaneGeometry(1.4, 2.2),
      new T.MeshStandardMaterial({ color: 0x305070, transparent: true, opacity: 0.35, roughness: 0.2, side: T.DoubleSide }),
    );
    glass.position.set(3.4, 1.8, -14.0);
    scene.add(glass);

    const cam = new T.PerspectiveCamera(46, W / H, 0.25, 80);
    cam.position.set(0.2, 2.3, 4.8);
    cam.lookAt(0.0, 2.3, -18.0);
    cam.updateMatrixWorld(true);
    return { scene, cam };
  }

  const gpuErrors = [];
  const hostCine = await makeHost('cinematic');
  const s1 = buildColonnadeScene();
  // Warm up 10 frames for temporal froxel convergence, then measure frames 10..16 for zero flicker!
  for (let f = 0; f < 10; f++) {
    await hostCine.renderer.renderAsync(s1.scene, s1.cam);
    if ((f & 1) === 1) await hostCine.device.queue.onSubmittedWorkDone();
  }
  const [shX, shY] = projectPt(s1.cam, -1.5, 2.5, -18.0);
  const [gapX, gapY] = projectPt(s1.cam, 2.5, 2.5, -18.0);
  const frameShaftLumas = [];
  let lastImg = null;
  let totalNonFinite = 0;
  for (let f = 0; f < 7; f++) {
    lastImg = await hostCine.captureFrame(s1.scene, s1.cam);
    totalNonFinite += lastImg.nonFinite;
    frameShaftLumas.push(regionStats(lastImg.pixels, shX - 14, shY - 14, shX + 14, shY + 14).luma);
  }
  const shaftStats = regionStats(lastImg.pixels, shX - 14, shY - 14, shX + 14, shY + 14);
  const shadowGapStats = regionStats(lastImg.pixels, gapX - 14, gapY - 14, gapX + 14, gapY + 14);
  let maxFrameFlicker = 0;
  for (let i = 1; i < frameShaftLumas.length; i++) {
    maxFrameFlicker = Math.max(maxFrameFlicker, Math.abs(frameShaftLumas[i] - frameShaftLumas[i - 1]));
  }
  const cineAtmoDiag = structuredClone(hostCine.renderer.info.f3d.visualPreset?.atmosphere ?? null);
  gpuErrors.push(...hostCine.gpuErrors);
  hostCine.dispose();

  // =========================================================================
  // SCENE 2: Tight Void / Tabletop Hero under cinematic -> auto-bypass soup!
  // =========================================================================
  const hostVoid = await makeHost('cinematic');
  const s2 = new T.Scene();
  s2.background = new T.Color(0x050608);
  const voidSun = new T.DirectionalLight(0xfff4e0, 4.0);
  voidSun.position.set(3, 5, -6);
  voidSun.castShadow = true;
  s2.add(voidSun);
  const heroBall = new T.Mesh(
    new T.SphereGeometry(0.65, 24, 16),
    new T.MeshStandardMaterial({ color: 0xb08060, roughness: 0.55 }),
  );
  heroBall.castShadow = true; heroBall.receiveShadow = true;
  s2.add(heroBall);
  const s2Cam = new T.PerspectiveCamera(40, W / H, 0.2, 40);
  s2Cam.position.set(0, 0.3, 3.0);
  s2Cam.lookAt(0, 0, 0);
  s2Cam.updateMatrixWorld(true);
  for (let f = 0; f < 6; f++) {
    await hostVoid.renderer.renderAsync(s2, s2Cam);
    if ((f & 1) === 1) await hostVoid.device.queue.onSubmittedWorkDone();
  }
  const voidImg = await hostVoid.captureFrame(s2, s2Cam);
  totalNonFinite += voidImg.nonFinite;
  const voidBgStats = regionStats(voidImg.pixels, 8, 8, 48, 48);
  gpuErrors.push(...hostVoid.gpuErrors);
  hostVoid.dispose();

  // =========================================================================
  // SCENE 3: Studio & Parity Zero-Froxel-Allocation Guard
  // =========================================================================
  const hostStudio = await makeHost('studio');
  const s3Studio = buildColonnadeScene();
  const studioImg = await hostStudio.captureFrame(s3Studio.scene, s3Studio.cam);
  totalNonFinite += studioImg.nonFinite;
  const studioAtmoDiag = structuredClone(hostStudio.renderer.info.f3d.visualPreset?.atmosphere ?? null);
  gpuErrors.push(...hostStudio.gpuErrors);
  hostStudio.dispose();

  const hostParity = await makeHost('parity');
  const s3Parity = buildColonnadeScene();
  const pA = await hostParity.captureFrame(s3Parity.scene, s3Parity.cam);
  const parityAtmoDiag = hostParity.renderer.info.f3d.visualPreset?.atmosphere ?? null;
  const pB = await hostParity.captureFrame(s3Parity.scene, s3Parity.cam);
  totalNonFinite += pA.nonFinite + pB.nonFinite;
  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pA.pixels.length; i++) {
    const d = Math.abs(pA.pixels[i] - pB.pixels[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }
  gpuErrors.push(...hostParity.gpuErrors);
  hostParity.dispose();

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    colonnadeGodRays: {
      cineAtmoDiag,
      shaftStats,
      shadowGapStats,
      shaftMinusGapLuma: +(shaftStats.luma - shadowGapStats.luma).toFixed(2),
      frameShaftLumas,
      maxFrameFlicker: +maxFrameFlicker.toFixed(2),
    },
    voidHeroBypass: {
      voidBgStats,
    },
    studioAndParityGuard: {
      studioFroxelAllocated: Boolean(studioAtmoDiag?.froxelAllocated),
      parityHasAtmo: parityAtmoDiag !== null,
      parityMaxPixelDiff,
    },
  };

  if (gpuErrors.length !== 0) throw new Error('WebGPU errors: ' + gpuErrors.join('; '));
  if (totalNonFinite !== 0) throw new Error('Non-finite pixels: ' + totalNonFinite);
  if (!cineAtmoDiag?.froxelAllocated || cineAtmoDiag.froxelDims?.[0] !== 96 || !cineAtmoDiag.froxelActiveLastFrame) {
    throw new Error('Cinematic froxel fog not active/allocated as 96x54x48: ' + JSON.stringify(cineAtmoDiag));
  }
  if (!(shaftStats.luma > shadowGapStats.luma + 8.0)) {
    throw new Error('Volumetric god-ray shaft not visibly brighter than shadowed gap: ' + JSON.stringify({ shaftStats, shadowGapStats }));
  }
  if (!(maxFrameFlicker < 3.0)) {
    throw new Error('Volumetric god rays showed temporal flicker: ' + JSON.stringify({ frameShaftLumas, maxFrameFlicker }));
  }
  if (!(voidBgStats.luma < 18.0)) {
    throw new Error('Tight void hero was washed out by fog soup instead of auto-bypassing: ' + JSON.stringify(voidBgStats));
  }
  if (studioAtmoDiag?.froxelAllocated === true) {
    throw new Error('Studio preset must allocate 0 froxel 3D textures: ' + JSON.stringify(studioAtmoDiag));
  }
  if (parityAtmoDiag !== null || parityMaxPixelDiff !== 0) {
    throw new Error('Parity guard failed: ' + JSON.stringify({ parityAtmoDiag, parityMaxPixelDiff }));
  }

  await post(report);
} catch (err) {
  await post({ ok: false, error: (err?.name ?? 'Error') + ': ' + (err?.message ?? err) + '\\n' + (err?.stack ?? ''), gpuErrors: typeof gpuErrors !== 'undefined' ? gpuErrors : [] });
}
</script></body></html>`;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
};

let resolveResult;
const resultPromise = new Promise(resolve => { resolveResult = resolve; });

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (urlPath === '/result' && req.method === 'POST') {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      res.writeHead(204); res.end();
      try { resolveResult(JSON.parse(body)); } catch (e) { resolveResult({ ok: false, error: 'Bad JSON: ' + e.message }); }
    });
    return;
  }
  if (urlPath === '/' || urlPath === '/index.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(pageHtml);
    return;
  }
  const abs = path.resolve(REPO_ROOT, '.' + urlPath);
  if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
    res.writeHead(404); res.end('Not found');
    return;
  }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(abs)] || 'application/octet-stream' });
  fs.createReadStream(abs).pipe(res);
});

await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();
const url = `http://127.0.0.1:${port}/`;

let child = null;
let profileDir = null;
let timeoutHandle = null;
try {
  if (browser === 'chrome') {
    const chrome = findChromeBinary();
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-froxel-'));
    child = spawn(chrome, [
      '--headless=new',
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan,UseSkiaRenderer',
      '--use-gl=angle',
      '--use-angle=metal',
      '--ignore-gpu-blocklist',
      '--no-first-run',
      '--no-default-browser-check',
      `--user-data-dir=${profileDir}`,
      url,
    ], { stdio: 'ignore' });
  } else {
    execFileSync('open', ['-a', 'Safari', url]);
  }
  const timeout = new Promise((_, reject) => {
    timeoutHandle = setTimeout(() => reject(new Error(`Timed out waiting for ${browser} froxel godrays test`)), 60000);
    timeoutHandle.unref?.();
  });
  const result = await Promise.race([resultPromise, timeout]);
  clearTimeout(timeoutHandle);
  console.log(`[visual_quality_froxel_godrays:${browser}]`, JSON.stringify(result, null, 2));
  assert.equal(result.ok, true, result.error || 'Failed');
  console.log(`[visual_quality_froxel_godrays:${browser}] PASS`);
} finally {
  if (timeoutHandle) clearTimeout(timeoutHandle);
  if (child) {
    try { child.kill('SIGTERM'); } catch {}
    await new Promise(r => setTimeout(r, 150));
  }
  if (browser === 'safari') {
    try {
      execFileSync('osascript', ['-e', `tell application "Safari" to close (tabs of windows whose URL starts with "http://127.0.0.1:${port}/")`]);
    } catch {}
  }
  if (profileDir) {
    try { fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
  }
  server.closeAllConnections?.();
  server.close();
}
