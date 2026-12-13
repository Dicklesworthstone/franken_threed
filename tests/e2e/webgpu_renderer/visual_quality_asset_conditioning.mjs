/**
 * Live Dual-Browser WebGPU E2E Gate for F3D-VQ2.19:
 * Build-Time Texture & Geometry Conditioning:
 *  1. Toksvig / vMF normal-map variance folded into roughness mips `1..N`
 *     (distant grazing normal-mapped wall retains matte breadth vs unconditioned wet-plastic sheen)
 *  2. Coverage-preserving alpha-test (`MASK`) mipmaps + sRGB-correct Kaiser RGB filtering
 *     (receding alpha-cutout foliage tree line retains silhouette coverage across distance)
 *  3. Untouched `parity` digests & `parityMaxPixelDiff === 0`
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_asset_conditioning.mjs chrome
 *   node tests/e2e/webgpu_renderer/visual_quality_asset_conditioning.mjs safari
 */

import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../../..');
const BROWSER = (process.argv[2] ?? 'chrome').toLowerCase();

function findChromeBinary() {
  for (const candidate of [
    process.env.CHROME_PATH,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ].filter(Boolean)) {
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new Error('Could not locate Chrome/Chromium binary');
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
};

const PAGE_HTML = /* html */ `<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>F3D-VQ2.19 Asset Conditioning E2E</title></head>
<body style="margin:0;background:#000;">
<script type="module">
import * as THREE from '/upstream/three.js/build/three.webgpu.js';
import { createWebGPURendererClass } from '/tools/ingest/three_renderer.mjs';
import {
  generateKaiserMipChain,
  foldToksvigNormalVarianceMips,
  generateCoveragePreservingAlphaMips,
  measureAlphaCoverage,
  hashConditioningBytesHex128,
} from '/tools/ingest/asset_conditioning.mjs';

const W = 320, H = 180;

async function run() {
  const gpuErrors = [];
  let totalNonFinite = 0;

  function f16ToF32(h) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  }
  const linToU8 = v => {
    const c = Math.max(0, Math.min(1, v));
    const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.round(s * 255);
  };

  async function makeHost(presetName) {
    const RendererClass = createWebGPURendererClass(THREE, { visualPreset: presetName });
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    document.body.appendChild(canvas);
    const renderer = new RendererClass({ canvas, antialias: false });
    await renderer.init();
    renderer.shadowMap.enabled = true;
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    const device = renderer._device;
    let currentTex = null, wantCapture = false, activeReadBuf = null, activeBpr = 0, capturedFmt = null;
    const ctx = canvas.getContext('webgpu');
    const acquire = ctx.getCurrentTexture.bind(ctx);
    ctx.getCurrentTexture = () => (currentTex = acquire());
    const origSubmit = device.queue.submit.bind(device.queue);
    device.queue.submit = (cmds) => {
      origSubmit(cmds);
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
      origSubmit([enc.finish()]);
      capturedFmt = fmt;
    };
    device.addEventListener('uncapturederror', (e) => {
      gpuErrors.push(e.error?.message ?? String(e.error));
    });

    async function captureFrame(scene, camera, warmupFrames = 6) {
      for (let i = 0; i < warmupFrames; i++) {
        wantCapture = false;
        await renderer.renderAsync(scene, camera);
        if ((i & 3) === 3) await device.queue.onSubmittedWorkDone();
      }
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
      if (capturedFmt === 'rgba16float') {
        const u16 = new Uint16Array(mapped);
        const s16 = activeBpr / 2;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const si = y * s16 + x * 4, di = (y * W + x) * 4;
          const r = f16ToF32(u16[si]), g = f16ToF32(u16[si + 1]), b = f16ToF32(u16[si + 2]), a = f16ToF32(u16[si + 3]);
          if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) totalNonFinite++;
          out[di] = linToU8(r); out[di + 1] = linToU8(g); out[di + 2] = linToU8(b); out[di + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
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
      return out;
    }

    return {
      renderer, device, captureFrame,
      dispose() { activeReadBuf?.destroy(); renderer.dispose(); canvas.remove(); },
    };
  }

  function makeDataTextureFromMipChain(levels, { colorSpace = THREE.NoColorSpace } = {}) {
    const base = levels[0];
    const tex = new THREE.DataTexture(new Uint8Array(base.data), base.width, base.height, THREE.RGBAFormat);
    tex.colorSpace = colorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.generateMipmaps = false;
    tex.mipmaps = levels.map((lvl) => ({ data: new Uint8Array(lvl.data), width: lvl.width, height: lvl.height }));
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    return tex;
  }

  function regionStats(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, n = 0;
    const lumas = [];
    for (let y = Math.max(0, y0); y < Math.min(H, y1); y++) {
      for (let x = Math.max(0, x0); x < Math.min(W, x1); x++) {
        const i = (y * W + x) * 4;
        const pr = pixels[i], pg = pixels[i + 1], pb = pixels[i + 2];
        r += pr; g += pg; b += pb; n++;
        lumas.push(0.2126 * pr + 0.7152 * pg + 0.0722 * pb);
      }
    }
    lumas.sort((a, c) => a - c);
    const mr = r / n, mg = g / n, mb = b / n;
    const p95 = lumas[Math.min(lumas.length - 1, Math.floor(lumas.length * 0.95))] ?? 0;
    const maxL = lumas[lumas.length - 1] ?? 0;
    return {
      r: +mr.toFixed(2),
      g: +mg.toFixed(2),
      b: +mb.toFixed(2),
      luma: +(0.2126 * mr + 0.7152 * mg + 0.0722 * mb).toFixed(2),
      p95Luma: +p95.toFixed(2),
      maxLuma: +maxL.toFixed(2),
    };
  }

  // Build synthetic high-frequency brick normal map + low base roughness (0.14) + organic cutout foliage canopy
  const N = 128;
  const normalData = new Uint8Array(N * N * 4);
  const roughData = new Uint8Array(N * N * 4);
  const foliageData = new Uint8Array(N * N * 4);
  // Deterministic PRNG for organic multi-scale leaf clusters (continuous alpha transition at mips >= 1!)
  let seed = 0x13579bdf;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const leaves = Array.from({ length: 44 }, () => ({
    x: rand() * N,
    y: rand() * N,
    rx: 5 + rand() * 11,
    ry: 4 + rand() * 9,
  }));
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = (y * N + x) * 4;
      // High-frequency opposing brick facets (strong normal variance at mips >= 1!)
      normalData[i] = (x & 1) === 0 ? 248 : 8;
      normalData[i + 1] = (y & 1) === 0 ? 235 : 20;
      normalData[i + 2] = 160;
      normalData[i + 3] = 255;

      roughData[i] = 255;
      roughData[i + 1] = 36; // base roughness ~0.14 -> shiny wet-plastic when normal averages flat!
      roughData[i + 2] = 0;
      roughData[i + 3] = 255;

      let leaf = false;
      for (let k = 0; k < leaves.length; k++) {
        const lf = leaves[k];
        let dx = Math.abs(x - lf.x); if (dx > N * 0.5) dx = N - dx;
        let dy = Math.abs(y - lf.y); if (dy > N * 0.5) dy = N - dy;
        if ((dx * dx) / (lf.rx * lf.rx) + (dy * dy) / (lf.ry * lf.ry) <= 1.0) { leaf = true; break; }
      }
      foliageData[i] = leaf ? 62 : 0;
      foliageData[i + 1] = leaf ? 175 : 0;
      foliageData[i + 2] = leaf ? 46 : 0;
      foliageData[i + 3] = leaf ? 255 : 0;
    }
  }

  const normalBase = { width: N, height: N, data: normalData };
  const roughBase = { width: N, height: N, data: roughData };
  const foliageBase = { width: N, height: N, data: foliageData };

  const parityRoughDigestBefore = hashConditioningBytesHex128(roughBase.data);
  const parityFoliageDigestBefore = hashConditioningBytesHex128(foliageBase.data);

  const rawRoughMips = generateKaiserMipChain(roughBase, { isSrgb: false, wrapX: true, wrapY: true });
  const toksvigRoughMips = foldToksvigNormalVarianceMips(normalBase, roughBase, { wrapX: true, wrapY: true });
  const rawNormalMips = generateKaiserMipChain(normalBase, { isSrgb: false, wrapX: true, wrapY: true });
  const conditionedFoliageMips = generateCoveragePreservingAlphaMips(foliageBase, { alphaTest: 0.5, isSrgb: true, wrapX: true, wrapY: true });
  const naiveFoliageMips = generateKaiserMipChain(foliageBase, { isSrgb: true, wrapX: true, wrapY: true });

  // Verify parity source bytes remained completely untouched by conditioning!
  const parityRoughDigestAfter = hashConditioningBytesHex128(roughBase.data);
  const parityFoliageDigestAfter = hashConditioningBytesHex128(foliageBase.data);
  const foliageCovBase = +measureAlphaCoverage(foliageBase, 0.5).toFixed(4);
  const foliageCovCondMip2 = +measureAlphaCoverage(conditionedFoliageMips[2], 0.5).toFixed(4);
  const foliageCovNaiveMip2 = +measureAlphaCoverage(naiveFoliageMips[2], 0.5).toFixed(4);
  const toksvigMip2G = toksvigRoughMips[2].data[1];
  const rawRoughMip2G = rawRoughMips[2].data[1];

  function buildConditioningScene(useConditioned) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b1018);

    // Exact grazing specular alignment: at wall point (-2.2, 0, -14.0), view V = normalize(2.2, 2.2, 18.5),
    // so sun at (-2.2, 2.2, -18.5) places H = normalize(L + V) == (0, 1, 0) dead-center on the brick strip!
    const sun = new THREE.DirectionalLight(0xfff4e0, 12.0);
    sun.position.set(-2.2, 2.2, -18.5);
    sun.castShadow = false;
    scene.add(sun);
    const fill = new THREE.DirectionalLight(0xd8e8ff, 1.5);
    fill.position.set(6.0, 5.0, 8.0);
    scene.add(fill);

    const normTex = makeDataTextureFromMipChain(rawNormalMips, { colorSpace: THREE.NoColorSpace });
    normTex.repeat.set(36, 36);
    const roughTex = makeDataTextureFromMipChain(useConditioned ? toksvigRoughMips : rawRoughMips, { colorSpace: THREE.NoColorSpace });
    roughTex.repeat.set(36, 36);

    // Left/center: long grazing normal-mapped brick strip (normal = +Y, sampling mips >= 2 at distance)
    const wall = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 28),
      new THREE.MeshStandardMaterial({
        color: 0x3a261e,
        roughness: 1.0,
        metalness: 0.0,
        normalMap: normTex,
        roughnessMap: roughTex,
      }),
    );
    wall.position.set(-2.2, 0.0, -14.0);
    wall.rotation.x = -Math.PI * 0.5;
    scene.add(wall);

    // Right: receding line of alpha-cutout foliage cards facing the camera
    const leafTex = makeDataTextureFromMipChain(
      useConditioned ? conditionedFoliageMips : naiveFoliageMips,
      { colorSpace: THREE.SRGBColorSpace },
    );
    leafTex.repeat.set(6, 6);
    const leafMat = new THREE.MeshStandardMaterial({
      map: leafTex,
      alphaTest: 0.5,
      roughness: 0.85,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });
    for (const [x, z] of [[2.8, -6.5], [4.2, -12.0], [5.4, -18.0]]) {
      const card = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 3.6), leafMat);
      card.position.set(x, 1.8, z);
      scene.add(card);
    }

    const camera = new THREE.PerspectiveCamera(45, W / H, 0.25, 100);
    camera.position.set(0.0, 2.2, 4.5);
    camera.lookAt(0.0, 0.7, -14.0);
    return { scene, camera };
  }

  // 1. Studio with conditioned Toksvig + coverage-preserving mips
  const studioHost = await makeHost('studio');
  const sCond = buildConditioningScene(true);
  const pxStudioCond = await studioHost.captureFrame(sCond.scene, sCond.camera, 8);
  const sUncond = buildConditioningScene(false);
  const pxStudioUncond = await studioHost.captureFrame(sUncond.scene, sUncond.camera, 8);
  studioHost.dispose();

  // 2. Parity regression check (two independent parity runs on untouched source textures -> exact 0 diff)
  const parityA = await makeHost('parity');
  const pSceneA = buildConditioningScene(false);
  const pxParityA = await parityA.captureFrame(pSceneA.scene, pSceneA.camera, 4);
  parityA.dispose();

  const parityB = await makeHost('parity');
  const pSceneB = buildConditioningScene(false);
  const pxParityB = await parityB.captureFrame(pSceneB.scene, pSceneB.camera, 4);
  parityB.dispose();

  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pxParityA.length; i++) {
    const d = Math.abs(pxParityA[i] - pxParityB[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  const wallCond = regionStats(pxStudioCond, 85, 86, 175, 136);
  const wallUncond = regionStats(pxStudioUncond, 85, 86, 175, 136);
  const foliageCond = regionStats(pxStudioCond, 195, 45, 295, 130);
  const foliageUncond = regionStats(pxStudioUncond, 195, 45, 295, 130);

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    digests: {
      parityRoughUntouched: parityRoughDigestBefore === parityRoughDigestAfter,
      parityFoliageUntouched: parityFoliageDigestBefore === parityFoliageDigestAfter,
      toksvigMip2G,
      rawRoughMip2G,
      foliageCovBase,
      foliageCovCondMip2,
      foliageCovNaiveMip2,
    },
    grazingWall: { wallCond, wallUncond },
    recedingFoliage: { foliageCond, foliageUncond },
    parityMaxPixelDiff,
  };

  await fetch('/__report', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(report),
  });
}

run().catch(async (err) => {
  await fetch('/__report', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ ok: false, error: err?.stack ?? String(err) }),
  });
});
</script>
</body>
</html>`;

async function main() {
  let resolveReport;
  const reportPromise = new Promise((r) => { resolveReport = r; });

  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url ?? '/').split('?')[0];
    if (urlPath === '/__report' && req.method === 'POST') {
      let body = '';
      for await (const chunk of req) body += chunk;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"received":true}');
      resolveReport(JSON.parse(body));
      return;
    }
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(PAGE_HTML);
      return;
    }
    const filePath = path.resolve(REPO_ROOT, '.' + urlPath);
    if (!filePath.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const ext = path.extname(filePath);
    res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/`;

  let child = null;
  let profileDir = null;
  let timeoutHandle = null;
  let report;
  try {
    if (BROWSER === 'chrome') {
      const chrome = findChromeBinary();
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-cond-'));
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
    } else if (BROWSER === 'safari') {
      execFileSync('open', ['-a', 'Safari', url]);
    } else {
      throw new Error(`Unsupported browser "${BROWSER}". Use chrome or safari.`);
    }

    report = await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timeoutHandle = setTimeout(() => rej(new Error(`Timeout waiting for ${BROWSER} report`)), 75_000);
        timeoutHandle.unref?.();
      }),
    ]);
    clearTimeout(timeoutHandle);
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    if (child) {
      try { child.kill('SIGTERM'); } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    if (BROWSER === 'safari') {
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

  console.log(`[visual_quality_asset_conditioning:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);
  assert.equal(report.totalNonFinite, 0, 'Non-finite pixels detected');
  assert.equal(report.digests.parityRoughUntouched, true, 'Parity roughness source bytes must stay untouched');
  assert.equal(report.digests.parityFoliageUntouched, true, 'Parity foliage source bytes must stay untouched');
  assert.ok(
    report.digests.toksvigMip2G > report.digests.rawRoughMip2G + 80,
    `Toksvig mip2 roughness must rise significantly on bumpy brick (${report.digests.toksvigMip2G} vs ${report.digests.rawRoughMip2G})`,
  );
  assert.ok(
    Math.abs(report.digests.foliageCovCondMip2 - report.digests.foliageCovBase) <= 0.03,
    `Conditioned foliage mip2 coverage drifted (${report.digests.foliageCovCondMip2} vs ${report.digests.foliageCovBase})`,
  );
  assert.ok(
    report.grazingWall.wallCond.luma < report.grazingWall.wallUncond.luma - 15.0 &&
    report.grazingWall.wallCond.p95Luma < report.grazingWall.wallUncond.p95Luma - 20.0,
    `Toksvig-conditioned distant grazing wall must suppress wet-plastic specular glare (cond=${report.grazingWall.wallCond.luma}/${report.grazingWall.wallCond.p95Luma} vs uncond=${report.grazingWall.wallUncond.luma}/${report.grazingWall.wallUncond.p95Luma})`,
  );
  assert.ok(
    report.recedingFoliage.foliageCond.g > 50 &&
    report.recedingFoliage.foliageCond.g > report.recedingFoliage.foliageUncond.g + 15,
    `Receding foliage canopy must preserve lush silhouette better than naive mips (condG=${report.recedingFoliage.foliageCond.g} vs uncondG=${report.recedingFoliage.foliageUncond.g})`,
  );
  assert.equal(report.parityMaxPixelDiff, 0, `Parity diff must be 0, got ${report.parityMaxPixelDiff}`);
  console.log(`[visual_quality_asset_conditioning:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
