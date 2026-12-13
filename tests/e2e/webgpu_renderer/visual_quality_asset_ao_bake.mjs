#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.18:
 * Build-Time Safe-Rust Asset-Local Channel A Baking (AO, Sky Exposure & Bent Normals) + Checked F3GI v1 Codec.
 *
 * Verifies on live WebGPU (Chrome + Safari):
 *   1. Checked `F3GI` v1 round-trip + corruption rejection + strictly `null` (0 bytes) under `parity`.
 *   2. Deep interior alcove vertices bake low `multi_bounce_ao` and near-zero `sky_exposure`
 *      while open exterior top vertices bake `ao > 0.90` and `sky_exposure > 0.95`.
 *   3. `min(baked_ao, ssgi_ao)` composition never double-darkens, and Channel A kills
 *      outdoor sky/IBL leaks inside a recessed alcove even from grazing angles where
 *      screen-space SSGI is blind (including after dynamic runtime mesh rotation!).
 *   4. Untouched original CPU geometry buffers & parity `maxPixelDiff === 0`.
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_asset_ao_bake.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../../..');
const BROWSER = (process.argv[2] ?? 'chrome').toLowerCase();

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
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

const PAGE_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>F3D-VQ2.18 Asset-Local Channel A Bake E2E</title></head>
<body style="margin:0;background:#000;">
<script type="importmap">
{
  "imports": {
    "three": "/upstream/three.js/build/three.webgpu.js"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { createWebGPURendererClass } from '/tools/ingest/three_renderer.mjs';
import {
  bakeMeshChannelAVertices,
  decodeF3giV1,
  composeBakedAndScreenSpaceGi,
  decodeOctNormalU8,
} from '/tools/ingest/asset_gi_bake.mjs';
import { hashConditioningBytesHex128 } from '/tools/ingest/asset_conditioning.mjs';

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
        const stride = activeBpr / 2;
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const si = y * stride + x * 4, di = (y * W + x) * 4;
            const r = f16ToF32(u16[si]), g = f16ToF32(u16[si + 1]), b = f16ToF32(u16[si + 2]);
            if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) totalNonFinite++;
            out[di] = linToU8(r); out[di + 1] = linToU8(g); out[di + 2] = linToU8(b); out[di + 3] = 255;
          }
        }
      } else {
        const u8 = new Uint8Array(mapped);
        const isBgra = capturedFmt?.startsWith('bgra');
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const si = y * activeBpr + x * 4, di = (y * W + x) * 4;
            out[di] = isBgra ? u8[si + 2] : u8[si];
            out[di + 1] = u8[si + 1];
            out[di + 2] = isBgra ? u8[si] : u8[si + 2];
            out[di + 3] = u8[si + 3];
          }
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

  function regionStats(pixels, x0, y0, x1, y1) {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = Math.max(0, y0); y < Math.min(H, y1); y++) {
      for (let x = Math.max(0, x0); x < Math.min(W, x1); x++) {
        const i = (y * W + x) * 4;
        r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2]; n++;
      }
    }
    const mr = r / n, mg = g / n, mb = b / n;
    return { r: +mr.toFixed(2), g: +mg.toFixed(2), b: +mb.toFixed(2), luma: +(0.2126 * mr + 0.7152 * mg + 0.0722 * mb).toFixed(2) };
  }

  // Build an architectural deep open-front alcove + exterior roof cap as a single packed mesh:
  // - Interior back wall (z = -2.0, normal +Z), ceiling (y = 2.0, normal -Y), floor (y = 0, normal +Y),
  //   left wall (x = -1.5, normal +X), right wall (x = 1.5, normal -X)
  // - Exterior top roof slab (y = 2.08, normal +Y, fully open to sky!)
  function buildAlcoveGeometry() {
    const pos = [], norm = [], uv = [], idx = [], tags = [];
    function pushGridQuad(p0, uAxis, vAxis, nVec, segsU, segsV, tag) {
      const base = pos.length / 3;
      for (let j = 0; j <= segsV; j++) {
        const tv = j / segsV;
        for (let i = 0; i <= segsU; i++) {
          const tu = i / segsU;
          pos.push(
            p0[0] + uAxis[0] * tu + vAxis[0] * tv,
            p0[1] + uAxis[1] * tu + vAxis[1] * tv,
            p0[2] + uAxis[2] * tu + vAxis[2] * tv,
          );
          norm.push(nVec[0], nVec[1], nVec[2]);
          uv.push(tu, tv);
          tags.push(tag);
        }
      }
      const stride = segsU + 1;
      for (let j = 0; j < segsV; j++) {
        for (let i = 0; i < segsU; i++) {
          const a = base + j * stride + i;
          const b = a + 1;
          const c = a + stride;
          const d = c + 1;
          idx.push(a, b, d, a, d, c);
        }
      }
    }
    // Deep interior alcove (width 3.0, height 2.0, depth 3.2: z in [-2.6, +0.6])
    pushGridQuad([-1.5, 0.0, -2.6], [3.0, 0, 0], [0, 2.0, 0], [0, 0, 1], 4, 4, 'back_cavity');
    pushGridQuad([-1.5, 0.0, 0.6], [3.0, 0, 0], [0, 0, -3.2], [0, 1, 0], 4, 4, 'floor');
    pushGridQuad([-1.5, 2.0, -2.6], [3.0, 0, 0], [0, 0, 3.2], [0, -1, 0], 4, 4, 'ceiling');
    pushGridQuad([-1.5, 0.0, 0.6], [0, 0, -3.2], [0, 2.0, 0], [1, 0, 0], 4, 4, 'left_wall');
    pushGridQuad([1.5, 0.0, -2.6], [0, 0, 3.2], [0, 2.0, 0], [-1, 0, 0], 4, 4, 'right_wall');
    // Exterior open-sky roof terrace on top (y = 2.08, normal +Y)
    pushGridQuad([-1.6, 2.08, 0.7], [3.2, 0, 0], [0, 0, -3.4], [0, 1, 0], 4, 4, 'exterior_roof');

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    return { geo, tags };
  }

  const { geo: sourceGeo, tags } = buildAlcoveGeometry();
  const srcPosBytes = new Uint8Array(sourceGeo.attributes.position.array.buffer.slice(0));
  const srcPosDigestBefore = hashConditioningBytesHex128(srcPosBytes);

  // 1. Parity MUST return null (0 F3GI bytes emitted!)
  const parityBake = bakeMeshChannelAVertices({
    positions: sourceGeo.attributes.position.array,
    normals: sourceGeo.attributes.normal.array,
    indices: sourceGeo.index.array,
    preset: 'parity',
  });

  // 2. Studio bake -> checked F3GI v1 binary container
  const f3giBytes = bakeMeshChannelAVertices({
    positions: sourceGeo.attributes.position.array,
    normals: sourceGeo.attributes.normal.array,
    indices: sourceGeo.index.array,
    preset: 'studio',
    sampleCount: 64,
    maxDistance: 2.8,
  });
  const decoded = decodeF3giV1(f3giBytes);

  // Verify corrupt checksum rejection
  let rejectedCorrupt = false;
  const tampered = new Uint8Array(f3giBytes);
  tampered[tampered.length - 1] ^= 0xff;
  try { decodeF3giV1(tampered); } catch { rejectedCorrupt = true; }

  // Verify untouched source CPU buffer
  const srcPosDigestAfter = hashConditioningBytesHex128(new Uint8Array(sourceGeo.attributes.position.array.buffer));

  // Measure analytical cavity, ceiling, and exterior roof stats from decoded F3GI payload
  let cavityAoSum = 0, cavitySkySum = 0, cavityN = 0;
  let ceilingSkySum = 0, ceilingN = 0;
  let roofAoSum = 0, roofSkySum = 0, roofN = 0;
  let validBentNormals = true;
  for (let i = 0; i < tags.length; i++) {
    const ao = decoded.rgba8Payload[i * 4] / 255;
    const sky = decoded.rgba8Payload[i * 4 + 1] / 255;
    const bn = decodeOctNormalU8(decoded.rgba8Payload[i * 4 + 2], decoded.rgba8Payload[i * 4 + 3]);
    const bnLen = Math.hypot(bn[0], bn[1], bn[2]);
    if (!Number.isFinite(bnLen) || Math.abs(bnLen - 1.0) > 0.03) validBentNormals = false;
    if (tags[i] === 'back_cavity') {
      cavityAoSum += ao; cavitySkySum += sky; cavityN++;
    } else if (tags[i] === 'ceiling') {
      ceilingSkySum += sky; ceilingN++;
    } else if (tags[i] === 'exterior_roof') {
      roofAoSum += ao; roofSkySum += sky; roofN++;
    }
  }
  const cavityMeanAo = +(cavityAoSum / cavityN).toFixed(4);
  const cavityMeanSky = +(cavitySkySum / cavityN).toFixed(4);
  const ceilingMeanSky = +(ceilingSkySum / ceilingN).toFixed(4);
  const roofMeanAo = +(roofAoSum / roofN).toFixed(4);
  const roofMeanSky = +(roofSkySum / roofN).toFixed(4);

  // Verify min(bakedAo, ssgiAo) never double-darkens
  const compTest = composeBakedAndScreenSpaceGi({
    bakedAo: 0.4,
    ssgiAo: 0.6,
    bakedSkyExposure: 0.1,
    bakedBentNormal: [0, 0, 1],
    ssgiBentNormal: [0, 0.2, 0.98],
    ssgiConfidence: 0.5,
  });

  function buildRenderScene({ applyChannelA, yawRadians = 0 }) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x182230);

    // Bright ambient/sky illumination so an unbaked deep alcove suffers classic IBL/ambient ceiling leak
    // from grazing camera angles where screen-space SSGI is blind, while Channel A grounds the interior!
    const amb = new THREE.AmbientLight(0xd8e6ff, 1.35);
    scene.add(amb);
    const sun = new THREE.DirectionalLight(0xfff5e6, 2.4);
    sun.position.set(2.5, 5.0, 2.0);
    sun.castShadow = false;
    scene.add(sun);

    const g = sourceGeo.clone();
    if (applyChannelA) {
      // Hidden GPU-only vertex color stream carrying Channel A indirect transfer
      // (effective_ao * (0.25 + 0.75 * sky_exposure)) without mutating sourceGeo!
      const vc = new Float32Array(tags.length * 3);
      for (let i = 0; i < tags.length; i++) {
        const bakedAo = decoded.rgba8Payload[i * 4] / 255;
        const skyExp = decoded.rgba8Payload[i * 4 + 1] / 255;
        const composed = composeBakedAndScreenSpaceGi({
          bakedAo,
          ssgiAo: 1.0,
          bakedSkyExposure: skyExp,
        });
        const mod = composed.effectiveAo * (0.30 + 0.70 * composed.skyScale);
        vc[i * 3] = mod;
        vc[i * 3 + 1] = mod;
        vc[i * 3 + 2] = mod;
      }
      g.setAttribute('color', new THREE.BufferAttribute(vc, 3));
    }

    const mat = new THREE.MeshStandardMaterial({
      color: 0xd8cfc4,
      roughness: 0.88,
      metalness: 0.0,
      vertexColors: applyChannelA,
    });
    const mesh = new THREE.Mesh(g, mat);
    mesh.rotation.y = yawRadians;
    scene.add(mesh);

    const camera = new THREE.PerspectiveCamera(48, W / H, 0.1, 80);
    // Grazing view peeking into the open-front alcove AND seeing the open exterior roof slab above
    camera.position.set(0.35, 1.45, 3.6);
    camera.lookAt(0.0, 1.15, -1.2);
    return { scene, camera };
  }

  const studioHost = await makeHost('studio');
  const sUnbaked = buildRenderScene({ applyChannelA: false, yawRadians: 0 });
  const pxUnbaked = await studioHost.captureFrame(sUnbaked.scene, sUnbaked.camera, 8);
  const sBaked = buildRenderScene({ applyChannelA: true, yawRadians: 0 });
  const pxBaked = await studioHost.captureFrame(sBaked.scene, sBaked.camera, 8);
  const sBakedRotated = buildRenderScene({ applyChannelA: true, yawRadians: 0.32 });
  const pxBakedRotated = await studioHost.captureFrame(sBakedRotated.scene, sBakedRotated.camera, 6);
  studioHost.dispose();

  // Parity isolation regression: two independent parity runs on untouched sourceGeo -> exact 0 diff
  const parityA = await makeHost('parity');
  const pA = buildRenderScene({ applyChannelA: false });
  const pxParityA = await parityA.captureFrame(pA.scene, pA.camera, 4);
  parityA.dispose();

  const parityB = await makeHost('parity');
  const pB = buildRenderScene({ applyChannelA: false });
  const pxParityB = await parityB.captureFrame(pB.scene, pB.camera, 4);
  parityB.dispose();

  let parityMaxPixelDiff = 0;
  for (let i = 0; i < pxParityA.length; i++) {
    const d = Math.abs(pxParityA[i] - pxParityB[i]);
    if (d > parityMaxPixelDiff) parityMaxPixelDiff = d;
  }

  // Deep interior back cavity sits near image center (x: 115..205, y: 78..135)
  const cavityUnbaked = regionStats(pxUnbaked, 115, 78, 205, 135);
  const cavityBaked = regionStats(pxBaked, 115, 78, 205, 135);
  const cavityBakedRotated = regionStats(pxBakedRotated, 115, 78, 205, 135);

  const report = {
    ok: true,
    gpuErrors,
    totalNonFinite,
    f3gi: {
      parityReturnedNull: parityBake === null,
      byteLength: f3giBytes.byteLength,
      storageMode: decoded.storageMode,
      elementCount: decoded.elementCount,
      rejectedCorrupt,
      sourceUntouched: srcPosDigestBefore === srcPosDigestAfter,
      validBentNormals,
      effectiveAoNoDoubleDarken: compTest.effectiveAo,
    },
    analyticalBake: {
      cavityMeanAo,
      cavityMeanSky,
      ceilingMeanSky,
      roofMeanAo,
      roofMeanSky,
    },
    render: {
      cavityUnbaked,
      cavityBaked,
      cavityBakedRotated,
    },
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
      profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq2-ao-bake-'));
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

  console.log(`[visual_quality_asset_ao_bake:${BROWSER}]`, JSON.stringify(report, null, 2));
  assert.equal(report.ok, true, report.error ?? 'E2E failed');
  assert.deepEqual(report.gpuErrors, [], `GPU errors: ${report.gpuErrors.join('; ')}`);
  assert.equal(report.totalNonFinite, 0, 'Non-finite pixels detected');
  assert.equal(report.f3gi.parityReturnedNull, true, 'Parity bake must emit 0 F3GI bytes');
  assert.equal(report.f3gi.storageMode, 0, 'Expected VertexStream storage mode');
  assert.equal(report.f3gi.rejectedCorrupt, true, 'Corrupt F3GI checksum must be rejected');
  assert.equal(report.f3gi.sourceUntouched, true, 'Source CPU vertex buffer must stay untouched');
  assert.equal(report.f3gi.validBentNormals, true, 'All decoded octahedral bent normals must be unit length');
  assert.equal(report.f3gi.effectiveAoNoDoubleDarken, 0.4, 'min(0.4, 0.6) must equal 0.4 without double-darkening');
  assert.ok(
    report.analyticalBake.cavityMeanAo < 0.70 &&
    report.analyticalBake.cavityMeanSky < 0.35 &&
    report.analyticalBake.ceilingMeanSky === 0,
    `Deep alcove must bake occluded cavity AO & blocked interior sky exposure (${JSON.stringify(report.analyticalBake)})`,
  );
  assert.ok(
    report.analyticalBake.roofMeanAo > 0.90 && report.analyticalBake.roofMeanSky > 0.95,
    `Open exterior roof must bake unoccluded AO & full sky exposure (${JSON.stringify(report.analyticalBake)})`,
  );
  assert.ok(
    report.render.cavityBaked.luma < report.render.cavityUnbaked.luma - 15.0,
    `Baked Channel A alcove must suppress interior sky/IBL leak (baked=${report.render.cavityBaked.luma} vs unbaked=${report.render.cavityUnbaked.luma})`,
  );
  assert.ok(
    report.render.cavityBakedRotated.luma < report.render.cavityUnbaked.luma - 10.0,
    `Dynamically rotated baked alcove must retain cavity occlusion (rotated=${report.render.cavityBakedRotated.luma})`,
  );
  assert.equal(report.parityMaxPixelDiff, 0, `Parity diff must be 0, got ${report.parityMaxPixelDiff}`);
  console.log(`[visual_quality_asset_ao_bake:${BROWSER}] PASS`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
