#!/usr/bin/env node
/**
 * Live Dual-Browser WebGPU E2E Verification for F3D-VQ2.28:
 *   1. Auto-Placed Parallax-Corrected Local Reflection Probes:
 *      - Enclosed 6-wall room with vivid crimson back wall BEHIND camera (invisible to SSR!)
 *        + central chrome sphere (`metalness=1, roughness=0.04`).
 *      - Verifies chrome sphere center reflects accurate crimson back wall instead of outdoor sky,
 *        0 steady-state re-captures (`0.00 ms` steady-state), and dynamic material-edit invalidation
 *        flipping back wall from crimson -> emerald updates the chrome reflection accurately!
 *   2. 2-Phase GPU Hi-Z Occlusion Culling Reusing SPD Depth Pyramid:
 *      - Multi-wall occluded scene with 12 hidden bright-green cubes behind a solid foreground wall.
 *      - Verifies `totalHiZCulled > 0` via GPU `drawIndexedIndirect` on Pose A with pixel-exact match
 *        against `hizCulling: false` uncull reference.
 *      - Performs a sudden aggressive camera sidestep/turn to Pose B revealing all 12 cubes on
 *        frame 0 of the turn, verifying `0` false-negative popping (`maxPixelDiff <= 2`,
 *        `meanAbsDiff < 0.15`) vs uncull reference!
 *   3. Strict `--visual-preset parity` isolation (`reflectionProbes == null`, `hizCulling == null`,
 *      `parityMaxPixelDiff === 0`, 0 GPU errors).
 *
 * Usage:
 *   node tests/e2e/webgpu_renderer/visual_quality_probes_hiz_cull.mjs [chrome|safari]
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
<head><meta charset="utf-8"><title>F3D-VQ2.28 Reflection Probes & GPU Hi-Z Occlusion Culling E2E</title></head>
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

const W = 256, H = 144;

function attachSwapchainCapture(canvas, device, width, height) {
  let curTex = null, lastFormat = null, want = false;
  const bpr = Math.ceil((width * 4) / 256) * 256;
  const readBuf = device.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const ctx = canvas.getContext('webgpu');
  const origAcq = ctx.getCurrentTexture.bind(ctx);
  ctx.getCurrentTexture = () => {
    curTex = origAcq();
    lastFormat = curTex?.format ?? lastFormat;
    return curTex;
  };
  const origSub = device.queue.submit.bind(device.queue);
  device.queue.submit = (cmds) => {
    origSub(cmds);
    if (!curTex || !want) return;
    const e = device.createCommandEncoder();
    e.copyTextureToBuffer({ texture: curTex }, { buffer: readBuf, bytesPerRow: bpr, rowsPerImage: height }, [width, height, 1]);
    origSub([e.finish()]);
  };
  return {
    async captureFrame(renderFn) {
      curTex = null;
      want = true;
      try {
        await renderFn();
      } finally {
        want = false;
        curTex = null;
      }
      await device.queue.onSubmittedWorkDone();
      await readBuf.mapAsync(GPUMapMode.READ);
      const raw = new Uint8Array(readBuf.getMappedRange());
      const out = new Uint8Array(width * height * 4);
      const isBgra = lastFormat === 'bgra8unorm' || lastFormat === 'bgra8unorm-srgb';
      for (let y = 0; y < height; y++) {
        const srcRow = y * bpr, dstRow = y * width * 4;
        for (let x = 0; x < width; x++) {
          const s = srcRow + x * 4, d = dstRow + x * 4;
          out[d + 0] = isBgra ? raw[s + 2] : raw[s + 0];
          out[d + 1] = raw[s + 1];
          out[d + 2] = isBgra ? raw[s + 0] : raw[s + 2];
          out[d + 3] = raw[s + 3];
        }
      }
      readBuf.unmap();
      return out;
    },
    dispose() {
      readBuf.destroy();
    },
  };
}

function meanPatchRgb(rgba, width, x0, y0, x1, y1) {
  let r = 0, g = 0, b = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * width + x) * 4;
      r += rgba[i]; g += rgba[i + 1]; b += rgba[i + 2]; n++;
    }
  }
  return { r: r / n, g: g / n, b: b / n };
}

function diffImages(a, b) {
  let maxDiff = 0, sumAbs = 0;
  const n = a.length;
  for (let i = 0; i < n; i += 4) {
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(a[i + c] - b[i + c]);
      if (d > maxDiff) maxDiff = d;
      sumAbs += d;
    }
  }
  return { maxDiff, meanAbs: sumAbs / ((n / 4) * 3) };
}

function buildEnclosedRoomScene() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b1a3a);

  const wallMat = new THREE.MeshStandardMaterial({ color: 0x3a3e46, roughness: 0.85, metalness: 0.0 });
  const backWallMat = new THREE.MeshStandardMaterial({
    color: 0xff1610,
    emissive: new THREE.Color(0x7a0804),
    roughness: 0.72,
    metalness: 0.0,
  });

  // 6 solid walls enclosing [-4, 0, -4] .. [4, 4, 4]
  const addBox = (w, h, d, x, y, z, mat) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    m.position.set(x, y, z);
    scene.add(m);
    return m;
  };
  addBox(8.2, 0.2, 8.2, 0, -0.1, 0, wallMat); // floor
  addBox(8.2, 0.2, 8.2, 0, 4.1, 0, wallMat);  // ceiling
  addBox(8.2, 4.2, 0.2, 0, 2.0, -4.1, wallMat); // front wall (in view)
  addBox(0.2, 4.2, 8.2, -4.1, 2.0, 0, wallMat); // left wall
  addBox(0.2, 4.2, 8.2, 4.1, 2.0, 0, wallMat);  // right wall
  // Back wall BEHIND the camera (z = +4.1) — 100% off-screen, invisible to SSR!
  addBox(8.2, 4.2, 0.2, 0, 2.0, 4.1, backWallMat);

  // Central mirror chrome sphere reflecting the back wall behind camera
  const chromeMat = new THREE.MeshStandardMaterial({ color: 0xf6f6f6, metalness: 1.0, roughness: 0.04 });
  const chromeSphere = new THREE.Mesh(new THREE.SphereGeometry(0.72, 32, 24), chromeMat);
  chromeSphere.position.set(0, 1.8, 0);
  scene.add(chromeSphere);

  // Interior lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));
  const lamp = new THREE.PointLight(0xffffff, 26, 20, 2);
  lamp.position.set(0, 3.2, 1.4);
  scene.add(lamp);

  const camera = new THREE.PerspectiveCamera(48, W / H, 0.1, 60);
  camera.position.set(0, 1.8, 2.55);
  camera.lookAt(0, 1.8, 0);
  camera.updateMatrixWorld(true);
  return { scene, camera, backWallMat, chromeSphere };
}

function buildOccludedMultiWallScene() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x161c24);

  const floor = new THREE.Mesh(
    new THREE.BoxGeometry(24, 0.4, 24),
    new THREE.MeshStandardMaterial({ color: 0x454a52, roughness: 0.85, metalness: 0.0 }),
  );
  floor.position.set(0, -0.2, -2);
  scene.add(floor);

  // Solid foreground occluder wall right at z = 0 blocking everything behind it from Pose A
  const occWall = new THREE.Mesh(
    new THREE.BoxGeometry(8.5, 5.2, 0.45),
    new THREE.MeshStandardMaterial({ color: 0x5c6472, roughness: 0.78, metalness: 0.05 }),
  );
  occWall.position.set(0, 2.6, 0);
  scene.add(occWall);

  // 12 vivid lime-green & gold hidden cubes strictly behind the occluder wall (z = -4 .. -6.8)
  const hiddenMatGreen = new THREE.MeshStandardMaterial({
    color: 0x20ff38,
    emissive: new THREE.Color(0x0c6a16),
    roughness: 0.45,
    metalness: 0.05,
  });
  const hiddenMatGold = new THREE.MeshStandardMaterial({
    color: 0xffd220,
    emissive: new THREE.Color(0x5c4408),
    roughness: 0.45,
    metalness: 0.1,
  });
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 4; col++) {
      const cube = new THREE.Mesh(
        new THREE.BoxGeometry(0.65, 0.65, 0.65),
        (row + col) % 2 === 0 ? hiddenMatGreen : hiddenMatGold,
      );
      cube.position.set(-1.65 + col * 1.1, 0.85 + row * 1.05, -4.2 - (row % 2) * 1.4);
      scene.add(cube);
    }
  }

  // 2 visible flanking columns outside the occluder wall
  const colMat = new THREE.MeshStandardMaterial({ color: 0x4068b8, roughness: 0.6, metalness: 0.1 });
  for (const sx of [-5.5, 5.5]) {
    const col = new THREE.Mesh(new THREE.BoxGeometry(0.7, 4.0, 0.7), colMat);
    col.position.set(sx, 2.0, -0.8);
    scene.add(col);
  }

  // 2 frustum-culled cubes behind camera Pose A
  for (const sx of [-1.2, 1.2]) {
    const behind = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.8, 0.8), colMat);
    behind.position.set(sx, 1.5, 11.5);
    scene.add(behind);
  }

  scene.add(new THREE.AmbientLight(0xffffff, 0.4));
  const dir = new THREE.DirectionalLight(0xfff6e8, 2.2);
  dir.position.set(5, 8, 6);
  scene.add(dir);

  const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 80);
  camera.position.set(0, 2.1, 5.4);
  camera.lookAt(0, 2.1, 0);
  camera.updateMatrixWorld(true);
  return { scene, camera };
}

const gpuErrors = [];
async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');

  // =========================================================================
  // PART 1: Enclosed Room Parallax-Corrected Local Reflection Probes
  // =========================================================================
  let probeTest = null;
  {
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const Cls = createWebGPURendererClass(THREE, { visualPreset: 'cinematic', idleRefine: false });
    const renderer = new Cls({ canvas, antialias: false });
    await renderer.init();
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    renderer._device.addEventListener('uncapturederror', (e) => gpuErrors.push('probe:' + (e.error?.message ?? String(e.error))));
    const cap = attachSwapchainCapture(canvas, renderer._device, W, H);
    const { scene, camera, backWallMat } = buildEnclosedRoomScene();

    // Render 4 frames with crimson back wall (frame 0 captures probe; frames 1..3 reuse with 0 re-captures!)
    let crimsonImg = null;
    let capturesAfterF0 = 0;
    for (let f = 0; f < 4; f++) {
      crimsonImg = await cap.captureFrame(() => renderer.renderAsync(scene, camera));
      if (f === 0) capturesAfterF0 = renderer.info.f3d.visualPreset?.reflectionProbes?.totalCaptures ?? 0;
    }
    const provCrimson = structuredClone(renderer.info.f3d.visualPreset?.reflectionProbes ?? null);
    const presetMeta = {
      isParity: renderer.info.f3d.visualPreset?.isParity,
      allowParityBenchmarkClaim: renderer.info.f3d.visualPreset?.allowParityBenchmarkClaim,
    };
    // Center 20x20 patch of chrome sphere (surface normal faces +Z -> directly reflects back wall behind camera!)
    const crimsonCenter = meanPatchRgb(crimsonImg, W, Math.floor(W / 2) - 10, Math.floor(H / 2) - 10, Math.floor(W / 2) + 10, Math.floor(H / 2) + 10);
    const crimsonRedExcess = +(crimsonCenter.r - Math.max(crimsonCenter.g, crimsonCenter.b)).toFixed(2);

    // Mutate back wall color behind camera -> vivid emerald green; verify probe auto-invalidates & updates reflection!
    backWallMat.color.setHex(0x10ff28);
    backWallMat.emissive.setHex(0x067814);
    backWallMat.needsUpdate = true;
    let emeraldImg = null;
    for (let f = 0; f < 4; f++) {
      emeraldImg = await cap.captureFrame(() => renderer.renderAsync(scene, camera));
    }
    const provEmerald = structuredClone(renderer.info.f3d.visualPreset?.reflectionProbes ?? null);
    const emeraldCenter = meanPatchRgb(emeraldImg, W, Math.floor(W / 2) - 10, Math.floor(H / 2) - 10, Math.floor(W / 2) + 10, Math.floor(H / 2) + 10);
    const emeraldGreenExcess = +(emeraldCenter.g - Math.max(emeraldCenter.r, emeraldCenter.b)).toFixed(2);

    cap.dispose();
    renderer.dispose();
    canvas.remove();

    probeTest = {
      presetMeta,
      capturesAfterF0,
      capturesAfterSteady4: provCrimson?.totalCaptures ?? 0,
      capturesAfterWallEdit: provEmerald?.totalCaptures ?? 0,
      activeProbes: provCrimson?.activeProbes ?? 0,
      vramMb: provCrimson?.vramMb ?? 0,
      crimsonCenter: { r: +crimsonCenter.r.toFixed(1), g: +crimsonCenter.g.toFixed(1), b: +crimsonCenter.b.toFixed(1) },
      crimsonRedExcess,
      emeraldCenter: { r: +emeraldCenter.r.toFixed(1), g: +emeraldCenter.g.toFixed(1), b: +emeraldCenter.b.toFixed(1) },
      emeraldGreenExcess,
    };
  }

  // =========================================================================
  // PART 2: 2-Phase GPU Hi-Z Occlusion Culling + Camera-Turn Zero-Pop Test
  // =========================================================================
  let hizTest = null;
  {
    const runSequence = async (enableHiZ) => {
      const canvas = document.createElement('canvas');
      canvas.width = W; canvas.height = H;
      document.body.appendChild(canvas);
      const Cls = createWebGPURendererClass(THREE, { visualPreset: 'studio', idleRefine: false, hizCulling: enableHiZ });
      const renderer = new Cls({ canvas, antialias: false });
      await renderer.init();
      renderer.setPixelRatio(1);
      renderer.setSize(W, H, false);
      renderer._device.addEventListener('uncapturederror', (e) => gpuErrors.push((enableHiZ ? 'hizOn:' : 'hizOff:') + (e.error?.message ?? String(e.error))));
      const cap = attachSwapchainCapture(canvas, renderer._device, W, H);
      const { scene, camera } = buildOccludedMultiWallScene();

      // Pose A: facing solid occluder wall hiding 12 cubes behind it (5 frames -> builds prev Hi-Z & culls!)
      let poseAImg = null;
      for (let f = 0; f < 5; f++) {
        poseAImg = await cap.captureFrame(() => renderer.renderAsync(scene, camera));
      }
      // Allow pending async 16-byte stats mapAsync microtask to settle
      await new Promise((r) => setTimeout(r, 30));
      const diagPoseA = structuredClone(renderer.info.f3d.visualPreset?.hizCulling ?? null);

      // Pose B: sudden aggressive sidestep + turn around the wall revealing ALL 12 previously-occluded cubes on FRAME 0!
      camera.position.set(6.4, 2.2, 0.8);
      camera.lookAt(0, 1.9, -4.8);
      camera.updateMatrixWorld(true);
      const poseBFrame0 = await cap.captureFrame(() => renderer.renderAsync(scene, camera));
      // 1 follow-up frame to ensure stats readback from Pose B Frame 0 is flushed
      await cap.captureFrame(() => renderer.renderAsync(scene, camera));
      await new Promise((r) => setTimeout(r, 30));
      const diagPoseB = structuredClone(renderer.info.f3d.visualPreset?.hizCulling ?? null);

      cap.dispose();
      renderer.dispose();
      canvas.remove();
      return { poseAImg, poseBFrame0, diagPoseA, diagPoseB };
    };

    const onRes = await runSequence(true);
    const offRes = await runSequence(false);
    const diffA = diffImages(onRes.poseAImg, offRes.poseAImg);
    const diffB0 = diffImages(onRes.poseBFrame0, offRes.poseBFrame0);

    // Count vivid green/gold revealed cube pixels on Pose B Frame 0 to prove cubes are actually visible on frame 0!
    let revealedBrightPixels = 0;
    for (let i = 0; i < onRes.poseBFrame0.length; i += 4) {
      const r = onRes.poseBFrame0[i], g = onRes.poseBFrame0[i + 1], b = onRes.poseBFrame0[i + 2];
      if ((g - b > 45 && g > 100) || (r > 150 && g > 130 && b < 80)) revealedBrightPixels++;
    }

    hizTest = {
      hizOnActive: Boolean(onRes.diagPoseA?.active),
      hizOffDiag: offRes.diagPoseA,
      poseALastHiZCulled: onRes.diagPoseA?.lastHiZCulled ?? 0,
      poseATotalHiZCulled: onRes.diagPoseA?.totalHiZCulled ?? 0,
      poseALastFrustumCulled: onRes.diagPoseA?.lastFrustumCulled ?? 0,
      poseADiff: { maxDiff: diffA.maxDiff, meanAbs: +diffA.meanAbs.toFixed(4) },
      poseBFrame0Diff: { maxDiff: diffB0.maxDiff, meanAbs: +diffB0.meanAbs.toFixed(4) },
      revealedBrightPixels,
      indirectFirstInstance: Boolean(onRes.diagPoseA?.indirectFirstInstance),
      poseBTotalHiZCulled: onRes.diagPoseB?.totalHiZCulled ?? 0,
    };
  }

  // =========================================================================
  // PART 3: Strict Parity Isolation
  // =========================================================================
  let parityCheck = null;
  {
    const runParity = async () => {
      const canvas = document.createElement('canvas');
      canvas.width = W; canvas.height = H;
      document.body.appendChild(canvas);
      const Cls = createWebGPURendererClass(THREE, { visualPreset: 'parity' });
      const renderer = new Cls({ canvas, antialias: false });
      await renderer.init();
      renderer.setPixelRatio(1);
      renderer.setSize(W, H, false);
      renderer._device.addEventListener('uncapturederror', (e) => gpuErrors.push('parity:' + (e.error?.message ?? String(e.error))));
      const cap = attachSwapchainCapture(canvas, renderer._device, W, H);
      const { scene, camera } = buildOccludedMultiWallScene();
      const img = await cap.captureFrame(() => renderer.renderAsync(scene, camera));
      const prov = structuredClone(renderer.info.f3d.visualPreset);
      cap.dispose();
      renderer.dispose();
      canvas.remove();
      return { img, prov };
    };
    const p1 = await runParity();
    const p2 = await runParity();
    const pd = diffImages(p1.img, p2.img);
    parityCheck = {
      isParity: p1.prov?.isParity,
      reflectionProbes: p1.prov?.reflectionProbes ?? null,
      hizCulling: p1.prov?.hizCulling ?? null,
      maxPixelDiff: pd.maxDiff,
    };
  }

  // =========================================================================
  // PART 4: Cross-Feature Regression (Split Transparent + Hi-Z + 0.67x Sub-Native + StudioGround + IdleReuse + Cinematic Halo)
  // =========================================================================
  let crossFeatureTest = null;
  {
    // 4A: Opaque+Transparent split with Hi-Z culling + 0.67x renderScale + motionBlur + cinematic halo bloom
    const canvasA = document.createElement('canvas');
    canvasA.width = W; canvasA.height = H;
    document.body.appendChild(canvasA);
    const ClsA = createWebGPURendererClass(THREE, {
      visualPreset: 'cinematic',
      renderScale: 0.67,
      motionBlur: true,
      hizCulling: true,
      idleRefine: false,
    });
    const rendererA = new ClsA({ canvas: canvasA, antialias: false });
    await rendererA.init();
    rendererA.setPixelRatio(1);
    rendererA.setSize(W, H, false);
    rendererA._device.addEventListener('uncapturederror', (e) => gpuErrors.push('crossA:' + (e.error?.message ?? String(e.error))));
    const capA = attachSwapchainCapture(canvasA, rendererA._device, W, H);
    const { scene: sceneA, camera: cameraA } = buildOccludedMultiWallScene();
    const glassPane = new THREE.Mesh(
      new THREE.BoxGeometry(2.6, 2.2, 0.08),
      new THREE.MeshStandardMaterial({
        color: 0x00d8ff,
        emissive: 0x0066aa,
        roughness: 0.15,
        metalness: 0.0,
        transparent: true,
        opacity: 0.72,
      }),
    );
    glassPane.position.set(0, 2.1, 2.4);
    sceneA.add(glassPane);
    let imgA = null;
    for (let f = 0; f < 4; f++) {
      imgA = await capA.captureFrame(() => rendererA.renderAsync(sceneA, cameraA));
    }
    await new Promise((r) => setTimeout(r, 30));
    const centerA = meanPatchRgb(imgA, W, Math.floor(W / 2) - 12, Math.floor(H / 2) - 12, Math.floor(W / 2) + 12, Math.floor(H / 2) + 12);
    const cyanBlueExcess = +(centerA.b - centerA.r).toFixed(2);
    const diagA = structuredClone(rendererA._session?.diagnostics?.renderer ?? null);
    capA.dispose();
    rendererA.dispose();
    canvasA.remove();

    // 4B: Sub-native 0.67x + studioGround (no floor) + idleRefine convergence + cinematic halo + Hi-Z
    const canvasB = document.createElement('canvas');
    canvasB.width = W; canvasB.height = H;
    document.body.appendChild(canvasB);
    const ClsB = createWebGPURendererClass(THREE, {
      visualPreset: 'cinematic',
      visualStaging: 'ground',
      renderScale: 0.67,
      motionBlur: true,
      hizCulling: true,
      idleRefine: true,
      idleMaxSamples: 4,
    });
    const rendererB = new ClsB({ canvas: canvasB, antialias: false });
    await rendererB.init();
    rendererB.setPixelRatio(1);
    rendererB.setSize(W, H, false);
    rendererB._device.addEventListener('uncapturederror', (e) => gpuErrors.push('crossB:' + (e.error?.message ?? String(e.error))));
    const capB = attachSwapchainCapture(canvasB, rendererB._device, W, H);
    const sceneB = new THREE.Scene();
    sceneB.background = new THREE.Color(0x0b1018);
    const heroSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.95, 32, 24),
      new THREE.MeshStandardMaterial({ color: 0xe6b85c, metalness: 0.8, roughness: 0.2 }),
    );
    heroSphere.position.set(0, 1.0, 0);
    sceneB.add(heroSphere);
    const sideAccent = new THREE.Mesh(
      new THREE.BoxGeometry(0.5, 0.5, 0.5),
      new THREE.MeshStandardMaterial({ color: 0xff4422, emissive: 0x330a00, roughness: 0.3 }),
    );
    sideAccent.position.set(1.6, 0.8, -0.4);
    sceneB.add(sideAccent);
    sceneB.add(new THREE.AmbientLight(0xffffff, 0.35));
    const keyB = new THREE.DirectionalLight(0xfff4e0, 2.2);
    keyB.position.set(4, 6, 4);
    sceneB.add(keyB);
    const cameraB = new THREE.PerspectiveCamera(45, W / H, 0.1, 50);
    cameraB.position.set(0, 1.8, 4.6);
    cameraB.lookAt(0, 0.9, 0);
    cameraB.updateMatrixWorld(true);

    let studioGroundSeen = false;
    let idleReusedSeen = false;
    let lastActiveImg = null;
    let reusedImg = null;
    for (let f = 0; f < 10; f++) {
      const img = await capB.captureFrame(() => rendererB.renderAsync(sceneB, cameraB));
      const sd = rendererB._session?.diagnostics?.renderer;
      if (sd?.studioGroundActive) studioGroundSeen = true;
      if (sd?.idleReused) {
        idleReusedSeen = true;
        reusedImg = img;
        break;
      }
      lastActiveImg = img;
    }
    const reuseDiff = lastActiveImg && reusedImg ? diffImages(lastActiveImg, reusedImg) : { maxDiff: -1, meanAbs: -1 };
    const diagB = structuredClone(rendererB._session?.diagnostics?.renderer ?? null);
    capB.dispose();
    rendererB.dispose();
    canvasB.remove();

    crossFeatureTest = {
      transparentPostPassDispatched: Boolean(diagA?.transparentPostPassDispatched),
      splitHiZTotalCulled: diagA?.hizCulling?.totalHiZCulled ?? 0,
      cyanCenter: { r: +centerA.r.toFixed(1), g: +centerA.g.toFixed(1), b: +centerA.b.toFixed(1) },
      cyanBlueExcess,
      subNativeRenderScaleA: diagA?.renderScale ?? 1,
      studioGroundSeenAtSubNative: studioGroundSeen,
      idleReusedSeen,
      reuseMaxDiff: reuseDiff.maxDiff,
      subNativeRenderScaleB: diagB?.renderScale ?? 1,
    };
  }

  return { ok: true, gpuErrors, probeTest, hizTest, parityCheck, crossFeatureTest };
}

run().then((res) => {
  fetch('/report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(res) });
}).catch((err) => {
  fetch('/report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ ok: false, gpuErrors, error: err?.stack ?? String(err) }) });
});
</script>
</body>
</html>`;

async function startServer() {
  let resolveReport;
  const reportPromise = new Promise((res) => { resolveReport = res; });
  const server = http.createServer((req, res) => {
    const urlPath = (req.url ?? '/').split('?')[0];
    if (req.method === 'POST' && urlPath === '/report') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        try { resolveReport(JSON.parse(body)); } catch (e) { resolveReport({ ok: false, error: String(e) }); }
      });
      return;
    }
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(PAGE_HTML);
      return;
    }
    const rel = urlPath.replace(/^\/+/, '');
    const full = path.resolve(REPO_ROOT, rel);
    if (!full.startsWith(REPO_ROOT) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    const ext = path.extname(full);
    res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
    fs.createReadStream(full).pipe(res);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  return { server, url: `http://127.0.0.1:${port}/`, reportPromise };
}

async function runBrowser(url, reportPromise) {
  let timeoutHandle = null;
  if (BROWSER === 'safari') {
    execFileSync('open', ['-a', 'Safari', url]);
    try {
      const out = await Promise.race([
        reportPromise,
        new Promise((_, rej) => {
          timeoutHandle = setTimeout(() => rej(new Error('Safari E2E timeout (60s)')), 60000);
          timeoutHandle.unref?.();
        }),
      ]);
      clearTimeout(timeoutHandle);
      return out;
    } finally {
      if (timeoutHandle) clearTimeout(timeoutHandle);
      try {
        execFileSync('osascript', [
          '-e',
          `tell application "Safari" to close (every tab of every window whose URL starts with "${url}")`,
        ], { stdio: 'ignore' });
      } catch {}
    }
  }
  const chromeBin = findChromeBinary();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq228-chrome-'));
  const proc = spawn(chromeBin, [
    '--headless=new',
    '--no-sandbox',
    '--disable-gpu-sandbox',
    '--enable-unsafe-webgpu',
    '--use-gl=angle',
    '--use-angle=metal',
    '--enable-features=Vulkan,WebGPU',
    `--user-data-dir=${userDataDir}`,
    url,
  ], { stdio: ['ignore', 'pipe', 'pipe'] });
  try {
    const out = await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timeoutHandle = setTimeout(() => rej(new Error('Chrome E2E timeout (60s)')), 60000);
        timeoutHandle.unref?.();
      }),
    ]);
    clearTimeout(timeoutHandle);
    return out;
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    proc.kill('SIGKILL');
    try { fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
  }
}

const { server, url, reportPromise } = await startServer();
try {
  const res = await runBrowser(url, reportPromise);
  console.log(`[visual_quality_probes_hiz_cull:${BROWSER}]`, JSON.stringify(res, null, 2));
  assert.equal(res.ok, true, res.error ?? 'E2E script failed');
  assert.deepEqual(res.gpuErrors, [], `WebGPU errors: ${JSON.stringify(res.gpuErrors)}`);

  // 1. Parallax-Corrected Local Reflection Probes assertions
  const pt = res.probeTest;
  assert.equal(pt.presetMeta.isParity, false);
  assert.equal(pt.presetMeta.allowParityBenchmarkClaim, false);
  assert.ok(pt.activeProbes >= 1, `expected >=1 active reflection probe, got ${pt.activeProbes}`);
  assert.equal(pt.capturesAfterF0, 1, `expected cold-start capture on frame 0, got ${pt.capturesAfterF0}`);
  assert.equal(pt.capturesAfterSteady4, 1, `expected 0 steady-state re-captures on frames 1..3, got ${pt.capturesAfterSteady4}`);
  assert.ok(pt.crimsonRedExcess > 25, `chrome sphere center must reflect crimson back wall behind camera (redExcess=${pt.crimsonRedExcess}, center=${JSON.stringify(pt.crimsonCenter)})`);
  assert.ok(pt.capturesAfterWallEdit >= 2, `back-wall material edit must auto-invalidate probe (${pt.capturesAfterWallEdit})`);
  assert.ok(pt.emeraldGreenExcess > 25, `after back-wall edit chrome sphere must reflect emerald wall (greenExcess=${pt.emeraldGreenExcess}, center=${JSON.stringify(pt.emeraldCenter)})`);

  // 2. GPU 2-Phase Hi-Z Occlusion Culling assertions
  const ht = res.hizTest;
  assert.equal(ht.hizOnActive, true, 'Hi-Z culler must report active');
  assert.equal(ht.hizOffDiag, null, 'hizCulling:false must disable culler');
  assert.ok(ht.poseATotalHiZCulled >= 8, `expected >=8 Hi-Z occluded draws culled behind wall, got ${ht.poseATotalHiZCulled}`);
  assert.ok(ht.poseADiff.maxDiff <= 1, `Pose A Hi-Z culled must match uncull reference (maxDiff=${ht.poseADiff.maxDiff})`);
  assert.ok(ht.revealedBrightPixels >= 100, `Pose B frame 0 must actually reveal the hidden cubes (${ht.revealedBrightPixels} px)`);
  assert.ok(ht.poseBFrame0Diff.maxDiff <= 2, `Pose B frame 0 camera turn must have ZERO false-popping vs uncull ref (maxDiff=${ht.poseBFrame0Diff.maxDiff})`);
  assert.ok(ht.poseBFrame0Diff.meanAbs < 0.15, `Pose B frame 0 meanAbsDiff must stay < 0.15 (got ${ht.poseBFrame0Diff.meanAbs})`);

  // 3. Strict Parity Isolation assertions
  assert.equal(res.parityCheck.isParity, true);
  assert.equal(res.parityCheck.reflectionProbes, null);
  assert.equal(res.parityCheck.hizCulling, null);
  assert.equal(res.parityCheck.maxPixelDiff, 0);

  // 4. Cross-Feature Integration assertions
  const cf = res.crossFeatureTest;
  assert.equal(cf.transparentPostPassDispatched, true, 'split opaque+transparent pass must dispatch under cinematic+Hi-Z');
  assert.ok(cf.splitHiZTotalCulled >= 8, `Hi-Z must still cull occluded opaque draws alongside transparent split (${cf.splitHiZTotalCulled})`);
  assert.ok(cf.cyanBlueExcess > 25, `transparent glass must render cleanly without stale opaque cullIndirect leak (blueExcess=${cf.cyanBlueExcess}, center=${JSON.stringify(cf.cyanCenter)})`);
  assert.equal(cf.studioGroundSeenAtSubNative, true, 'studioGround must dispatch cleanly at sub-native 0.67x renderScale with 0 WebGPU errors');
  assert.equal(cf.idleReusedSeen, true, 'idleRefine convergedReuse must activate cleanly alongside cinematic halo bloom + sub-native + studioGround');
  assert.equal(cf.reuseMaxDiff, 0, `idleReuse frame must match converged frame bit-for-bit (got maxDiff=${cf.reuseMaxDiff})`);

  console.log(`[visual_quality_probes_hiz_cull:${BROWSER}] PASS`);
} finally {
  server.closeAllConnections?.();
  server.close();
}
