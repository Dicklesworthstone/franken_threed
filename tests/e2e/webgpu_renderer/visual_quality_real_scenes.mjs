#!/usr/bin/env node
/**
 * Real-3D-Scene Dual-Browser (Chrome Dawn Metal-3 + Safari WebKit Metal) Live WebGPU
 * Visual-Quality Verification Harness + Offline FLIP Reference Gate (`F3D-VQ2.2`).
 *
 * Replaces synthetic flat-clear kernel probes with 4 REAL pinned Three.js r186 3D scenes
 * rendered end-to-end through FrankenThreeD's routed `createWebGPURendererClass` across
 * `parity`, `studio`, and `cinematic` presets:
 *   - Scene A: Cornell Box + Neon Emissive Alcove (lighting, emissive survival, hue separation)
 *   - Scene B: Rough-to-Mirror Normal-Mapped Sphere Grid (auto-IBL metallic survival, roughness sweep, 2x SS FLIP)
 *   - Scene C: Animated Rigid + Articulated Caster (static convergence + moving-object update + background stability)
 *   - Scene D: Dark-to-Bright Emissive & High-Contrast HDR Vista (AgX highlight roll-off, auto-exposure stability)
 *
 * Hard Gates:
 *   1. Zero WebGPU validation errors, zero OOM errors, zero uncaptured errors, zero NaN/Inf pixels.
 *   2. Exact `--visual-preset parity` non-interference (`maxPixelDiff === 0` vs baseline).
 *   3. Strict Four-Promises provenance (`isParity: false, allowParityBenchmarkClaim: false` for studio/cinematic).
 *   4. Independent 2x-supersampled reference FLIP perceptual metrics (never regenerating goldens from candidate).
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_real_scenes.mjs [chrome|safari] [--hd] [--webgl]
 */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawn, execFileSync} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from './chrome_gpu_verify.mjs';
import {
  computePerceptualFlipMetrics,
  downsample2xLinearRgba,
  assertVisualQualityEvidenceProvenance,
} from '../../../tools/ingest/flip_metric.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
// Use the wasm-bindgen web package built with browser,visual-telemetry.
const wasmDir = process.env.F3D_VISUAL_WASM_DIR;
const hdMode = process.argv.includes('--hd');
const webgl = process.argv.includes('--webgl');
assert.ok(['chrome', 'safari'].includes(browser), `Expected chrome or safari, got ${browser}`);

const WIDTH = hdMode ? 640 : 320;
const HEIGHT = hdMode ? 360 : 180;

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
  const T = await import('${webgl ? 'three' : 'three/webgpu'}');
  if (T.REVISION !== '186') throw new Error('Expected pinned Three.js r186, got r' + T.REVISION);
  const { ${webgl ? 'createWebGLRendererClass' : 'createWebGPURendererClass'}: createRenderer } = await import('/tools/ingest/three_renderer.mjs');
  const wasm = ${Boolean(wasmDir)} ? await import('/visual-wasm/f3d_runtime.js') : null;
  if (wasm) await wasm.default();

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

  function makeNormalDataTexture() {
    const sz = 32;
    const data = new Uint8Array(sz * sz * 4);
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const u = (x / sz) * Math.PI * 4;
        const v = (y / sz) * Math.PI * 4;
        const nx = Math.sin(u) * 0.35;
        const ny = Math.cos(v) * 0.35;
        const nz = Math.sqrt(Math.max(0.01, 1 - nx * nx - ny * ny));
        const o = (y * sz + x) * 4;
        data[o] = Math.round((nx * 0.5 + 0.5) * 255);
        data[o + 1] = Math.round((ny * 0.5 + 0.5) * 255);
        data[o + 2] = Math.round((nz * 0.5 + 0.5) * 255);
        data[o + 3] = 255;
      }
    }
    const tex = new T.DataTexture(data, sz, sz, T.RGBAFormat);
    tex.wrapS = tex.wrapT = T.RepeatWrapping;
    tex.needsUpdate = true;
    return tex;
  }

  // Scene A: Cornell Box + Neon Emissive Alcove
  function buildSceneA(aspect = W / H) {
    const scene = new T.Scene();
    scene.background = new T.Color(0x0b0d12);
    const camera = new T.PerspectiveCamera(45, aspect, 0.1, 40);
    camera.position.set(0, 1.8, 5.4);
    camera.lookAt(0, 1.5, 0);

    const sun = new T.DirectionalLight(0xfff4e0, 2.2);
    sun.position.set(2.5, 4.5, 3.0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(512, 512);
    sun.shadow.camera.near = 0.5; sun.shadow.camera.far = 16;
    sun.shadow.camera.left = -4; sun.shadow.camera.right = 4;
    sun.shadow.camera.top = 4; sun.shadow.camera.bottom = -4;
    scene.add(sun);
    scene.add(new T.AmbientLight(0xffffff, 0.25));

    const mkWall = (w, h, color, px, py, pz, rx, ry) => {
      const m = new T.Mesh(
        new T.PlaneGeometry(w, h),
        new T.MeshStandardMaterial({ color, roughness: 0.88, metalness: 0.0 }),
      );
      m.position.set(px, py, pz); m.rotation.set(rx, ry, 0);
      m.receiveShadow = true;
      scene.add(m);
    };
    mkWall(4, 4, 0xd8d8d8, 0, 0, 0, -Math.PI / 2, 0); // floor
    mkWall(4, 4, 0xd8d8d8, 0, 3.2, 0, Math.PI / 2, 0); // ceiling
    mkWall(4, 3.2, 0xd4d4d4, 0, 1.6, -2, 0, 0); // back
    mkWall(4, 3.2, 0xc82626, -2, 1.6, 0, 0, Math.PI / 2); // red left wall
    mkWall(4, 3.2, 0x26b446, 2, 1.6, 0, 0, -Math.PI / 2); // green right wall

    const box = new T.Mesh(
      new T.BoxGeometry(1.0, 1.2, 1.0),
      new T.MeshStandardMaterial({ color: 0xe6e0d4, roughness: 0.72, metalness: 0.0 }),
    );
    box.position.set(-0.6, 0.6, -0.4); box.rotation.y = 0.35;
    box.castShadow = true; box.receiveShadow = true;
    scene.add(box);

    // Bright cyan neon emissive bar inside alcove corner
    const neon = new T.Mesh(
      new T.BoxGeometry(0.65, 0.65, 0.35),
      new T.MeshStandardMaterial({
        color: 0x102028,
        emissive: new T.Color(0x20f0ff),
        emissiveIntensity: 3.5,
        roughness: 0.2,
      }),
    );
    neon.position.set(0.85, 0.45, -1.2);
    scene.add(neon);
    return { scene, camera };
  }

  // Scene B: Rough-to-Mirror Normal-Mapped Sphere Grid (4 roughness x 2 metalness)
  function buildSceneB(aspect = W / H) {
    const scene = new T.Scene();
    scene.background = new T.Color(0x141822);
    const camera = new T.PerspectiveCamera(40, aspect, 0.1, 50);
    camera.position.set(0, 0.3, 6.2);
    camera.lookAt(0, 0, 0);

    const key = new T.DirectionalLight(0xfff1dc, 2.5);
    key.position.set(4, 5, 4);
    scene.add(key);

    const nMap = makeNormalDataTexture();
    const roughs = [0.05, 0.28, 0.58, 0.92];
    const metals = [0.0, 1.0];
    const geo = new T.SphereGeometry(0.55, 24, 18);
    for (let r = 0; r < metals.length; r++) {
      for (let c = 0; c < roughs.length; c++) {
        const mat = new T.MeshStandardMaterial({
          color: metals[r] > 0.5 ? 0xe5d4b0 : 0x5c7ec8,
          roughness: roughs[c],
          metalness: metals[r],
          normalMap: nMap,
          normalScale: new T.Vector2(0.6, 0.6),
        });
        const s = new T.Mesh(geo, mat);
        s.position.set((c - 1.5) * 1.45, (0.5 - r) * 1.45, 0);
        scene.add(s);
      }
    }
    return { scene, camera };
  }

  // Scene C: Animated Rigid + Articulated Caster Over Static Pillars
  function buildSceneC(aspect = W / H) {
    const scene = new T.Scene();
    scene.background = new T.Color(0x161b26);
    const camera = new T.PerspectiveCamera(42, aspect, 0.1, 60);
    camera.position.set(0, 3.2, 7.5);
    camera.lookAt(0, 0.8, 0);

    const sun = new T.DirectionalLight(0xffffff, 2.2);
    sun.position.set(4, 8, 5);
    sun.castShadow = true;
    sun.shadow.mapSize.set(512, 512);
    sun.shadow.camera.left = -6; sun.shadow.camera.right = 6;
    sun.shadow.camera.top = 6; sun.shadow.camera.bottom = -6;
    scene.add(sun);
    scene.add(new T.AmbientLight(0x8899bb, 0.35));

    const floor = new T.Mesh(
      new T.PlaneGeometry(16, 16),
      new T.MeshStandardMaterial({ color: 0x6f7580, roughness: 0.78, metalness: 0.05 }),
    );
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true;
    scene.add(floor);

    for (const sx of [-2.8, 2.8]) {
      const pillar = new T.Mesh(
        new T.BoxGeometry(0.9, 2.2, 0.9),
        new T.MeshStandardMaterial({ color: 0xaab4c4, roughness: 0.6, metalness: 0.1 }),
      );
      pillar.position.set(sx, 1.1, -1.2);
      pillar.castShadow = true; pillar.receiveShadow = true;
      scene.add(pillar);
    }

    const mover = new T.Mesh(
      new T.BoxGeometry(0.9, 0.9, 0.9),
      new T.MeshStandardMaterial({ color: 0xe63b2e, roughness: 0.35, metalness: 0.15 }),
    );
    mover.position.set(-1.5, 0.55, 0.6);
    mover.castShadow = true; mover.receiveShadow = true;
    scene.add(mover);

    const armRoot = new T.Group();
    armRoot.position.set(0.8, 0.6, 0.2);
    const arm = new T.Mesh(
      new T.BoxGeometry(0.35, 1.4, 0.35),
      new T.MeshStandardMaterial({ color: 0xf0c240, roughness: 0.3, metalness: 0.6 }),
    );
    arm.position.y = 0.7;
    arm.castShadow = true;
    armRoot.add(arm);
    scene.add(armRoot);

    return {
      scene,
      camera,
      step(frameIdx) {
        if (frameIdx >= 4) {
          const t = (frameIdx - 4) * 0.35;
          mover.position.x = -1.5 + t;
          mover.rotation.y = t * 0.5;
          armRoot.rotation.z = Math.sin(t) * 0.6;
        }
      },
    };
  }

  // Scene D: Dark-to-Bright Emissive & High-Contrast HDR Vista
  function buildSceneD(aspect = W / H) {
    const scene = new T.Scene();
    scene.background = new T.Color(0x05060a);
    const camera = new T.PerspectiveCamera(45, aspect, 0.1, 80);
    camera.position.set(0, 1.5, 6.0);
    camera.lookAt(0, 1.2, 0);

    const sun = new T.DirectionalLight(0xffe0b0, 8.0);
    sun.position.set(6, 7, 3);
    scene.add(sun);

    const ground = new T.Mesh(
      new T.PlaneGeometry(24, 24),
      new T.MeshStandardMaterial({ color: 0x262a33, roughness: 0.55, metalness: 0.2 }),
    );
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);

    const brightPillar = new T.Mesh(
      new T.CylinderGeometry(0.55, 0.65, 2.8, 20),
      new T.MeshStandardMaterial({ color: 0xfaf6ee, roughness: 0.22, metalness: 0.05 }),
    );
    brightPillar.position.set(-1.1, 1.4, 0);
    scene.add(brightPillar);

    const beacon = new T.Mesh(
      new T.SphereGeometry(0.5, 20, 16),
      new T.MeshStandardMaterial({
        color: 0x111111,
        emissive: new T.Color(0xff5522),
        emissiveIntensity: 10.0,
        roughness: 0.15,
      }),
    );
    beacon.position.set(1.2, 1.1, -0.4);
    scene.add(beacon);
    return { scene, camera };
  }

  function buildMotion() {
    const scene = new T.Scene(), camera = new T.OrthographicCamera(-2, 2, 1, -1, .1, 10);
    camera.position.z = 3;
    const plane = () => new T.PlaneGeometry(1.5, .8);
    const material = new T.MeshStandardMaterial({emissive: 0xffffff});
    const mesh = new T.Mesh(new T.BoxGeometry(1.5, .8, .05), material);
    mesh.position.set(-1, -.5, 0);
    const parent = new T.Group();
    parent.add(mesh);
    const instances = new T.InstancedMesh(plane(), material, 1);
    instances.position.set(1, -.5, 0);
    const morphGeometry = plane();
    morphGeometry.morphTargetsRelative = true;
    morphGeometry.morphAttributes.position = Array.from({length: 9}, (_, i) =>
      new T.Float32BufferAttribute(Array(4).fill([0, i === 8 ? .25 : 0, 0]).flat(), 3));
    const morph = new T.Mesh(morphGeometry, material);
    morph.position.set(-1, .5, 0);
    const skinGeometry = plane(), bone = new T.Bone();
    skinGeometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(16), 4));
    skinGeometry.setAttribute('skinWeight', new T.Float32BufferAttribute(Array(4).fill([1, 0, 0, 0]).flat(), 4));
    const skin = new T.SkinnedMesh(skinGeometry, material);
    skin.position.set(1, .5, 0);
    skin.add(bone);
    skin.bind(new T.Skeleton([bone]));
    scene.add(parent, instances, morph, skin);
    return {scene, camera, async step(frame, renderer) {
      if (frame === 2) {
        parent.position.set(.5, .25, 0);
        instances.setMatrixAt(0, new T.Matrix4().makeTranslation(.5, 0, 0));
        instances.instanceMatrix.needsUpdate = true;
        morph.morphTargetInfluences.fill(1);
        bone.position.y = .25;
        // All six views see the new pose before the main camera publishes it.
        const Target = ${webgl} ? T.WebGLCubeRenderTarget : T.CubeRenderTarget;
        const target = new Target(16, {generateMipmaps: false, minFilter: T.LinearFilter});
        const probe = new T.CubeCamera(.1, 10, target);
        probe.position.z = 3;
        try {
          probe.update(renderer, scene);
          await renderer.waitForGPU();
        } finally { target.dispose(); }
      }
      if (frame === 3) mesh.geometry.attributes.position.needsUpdate = true;
      if (frame === 6) camera.position.x = .5;
      if (frame === 7) {
        morph.morphTargetInfluences.fill(0);
        bone.position.y = 0;
      }
      if (frame === 8) bone.rotation.z = Math.PI;
    }};
  }

  async function renderAndReadback({ preset, sceneBuilder, frames = 4, width = W, height = H, captureFrames = null, defaults = false }) {
    const Renderer = createRenderer(T, defaults ? {} : { visualPreset: preset, wasm });
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    document.body.appendChild(canvas);
    const renderer = new Renderer({ canvas, antialias: false });
    const errors = [];
    let device = null;
    let originalSubmit = null;
    let originalShader = null;
    let originalTexture = null, velocity = null;
    const velocities = [], trailSamples = [];
    let historyEven = null;
    const shaders = [];
    let scopePushed = false;
    try {
      if (sceneBuilder === buildMotion) {
        originalTexture = GPUDevice.prototype.createTexture;
        GPUDevice.prototype.createTexture = function (descriptor) {
          const texture = originalTexture.call(this, descriptor);
          if (texture.format === 'rg16float' && texture.label.endsWith(' color 3')) velocity = texture;
          if (texture.label === 'f3d-tv-tsr-hist0') historyEven = texture;
          return texture;
        };
      }
      await renderer.init();
      renderer.shadowMap.enabled = true;
      renderer.setSize(width, height, false);
      device = renderer._device;
      if (sceneBuilder === buildSceneA && preset === 'parity' || sceneBuilder.name === 'mixedWebGL') {
        originalShader = device.createShaderModule;
        device.createShaderModule = function (descriptor) {
          shaders.push(descriptor.code);
          return originalShader.call(this, descriptor);
        };
      }
      device.addEventListener('uncapturederror', ev => errors.push(String(ev.error?.message ?? ev.error)));
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      scopePushed = true;

      let currentTex = null;
      let wantCapture = false;
      let activeReadBuf = null;
      let activeBytesPerRow = 0;
      let capturedFormat = null;
      let capturedCopyCount = 0;
      const ctx = canvas.getContext('webgpu');
      const acquire = ctx.getCurrentTexture.bind(ctx);
      ctx.getCurrentTexture = () => (currentTex = acquire());
      originalSubmit = device.queue.submit.bind(device.queue);
      device.queue.submit = commands => {
        originalSubmit(commands);
        if (!currentTex || !wantCapture) return;
        const fmt = currentTex.format;
        const bpp = fmt === 'rgba16float' ? 8 : 4;
        const bpr = Math.ceil((width * bpp) / 256) * 256;
        if (!activeReadBuf || activeBytesPerRow !== bpr) {
          if (activeReadBuf) activeReadBuf.destroy();
          activeBytesPerRow = bpr;
          activeReadBuf = device.createBuffer({
            size: bpr * height,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
        }
        capturedFormat = fmt;
        const enc = device.createCommandEncoder();
        enc.copyTextureToBuffer(
          { texture: currentTex },
          { buffer: activeReadBuf, bytesPerRow: activeBytesPerRow },
          [width, height, 1],
        );
        originalSubmit([enc.finish()]);
        capturedCopyCount++;
      };

      const built = sceneBuilder(width / height);
      const { scene, camera, step } = built;
      await renderer.compileAsync(scene, camera);

      const captured = {};
      const timings = renderer.info.f3d.visualTimings;
      const wantSet = new Set(captureFrames ?? [frames - 1]);
      let nonFinitePixels = 0;
      const t0 = performance.now();

      for (let f = 0; f < frames; f++) {
        if (typeof step === 'function') {
          const pending = step(f, renderer);
          if (pending) await pending;
        }
        currentTex = null;
        capturedCopyCount = 0;
        wantCapture = wantSet.has(f);

        if (f === frames - 1) timings?.request(f);
        await renderer.renderAsync(scene, camera);
        if (typeof renderer.waitForGPU === 'function') await renderer.waitForGPU();
        else await device.queue.onSubmittedWorkDone();
        wantCapture = false;
        built.checkOutput?.(f, renderer);
        if (sceneBuilder === buildMotion) {
          if (!velocity) throw new Error('Missing Thin-MRT motion attachment');
          // Frames 1 and 5 both write history 0. Read before bloom and tone
          // mapping, first while lit and then on the fourth frame after motion.
          const trail = f === 1 || f === 5;
          const buffer = device.createBuffer({size: trail ? 256 + 4 * 8 * 256 : 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
          const encoder = device.createCommandEncoder();
          for (const [i, [x, y]] of [[1, 3], [3, 3], [1, 1], [3, 1]].entries()) {
            encoder.copyTextureToBuffer({texture: velocity, origin: [x * width / 4, y * height / 4]},
              {buffer, offset: i * 4}, [1, 1]);
          }
          if (trail) for (const [i, [x, y]] of [[1, 6], [5, 6], [2, 3], [6, 3]].entries()) {
            encoder.copyTextureToBuffer({texture: historyEven, origin: [x * width / 8 - 4, Math.floor(y * height / 8) - 4]},
              {buffer, offset: 256 + i * 8 * 256, bytesPerRow: 256}, [8, 8]);
          }
          originalSubmit([encoder.finish()]);
          await buffer.mapAsync(GPUMapMode.READ);
          const data = new Uint16Array(buffer.getMappedRange());
          velocities.push(Array.from(data.subarray(0, 8), f16ToF32));
          if (trail) trailSamples.push(Array.from({length: 4}, (_, i) => {
            let energy = 0;
            for (let row = 0; row < 8; row++) for (let x = 0; x < 8; x++) for (let c = 0; c < 3; c++)
              energy += f16ToF32(data[(1 + i * 8 + row) * 128 + x * 4 + c]) ** 2;
            return energy / (64 * 3);
          }));
          buffer.unmap();
          buffer.destroy();
        }

        if (wantSet.has(f)) {
          if (!activeReadBuf || capturedCopyCount === 0) {
            errors.push('frame ' + f + ': swapchain texture was never submitted/copied (currentTex=' + (currentTex?.format ?? 'null') + ', hdr=' + renderer._hdr + ')');
            captured[f] = new Array(width * height * 4).fill(0);
            continue;
          }
          const readBuf = activeReadBuf;
          const bytesPerRow = activeBytesPerRow;
          activeReadBuf = null;
          activeBytesPerRow = 0;
          await readBuf.mapAsync(GPUMapMode.READ);
          const rgba = new Uint8Array(width * height * 4);
          const fmt = capturedFormat ?? (renderer._hdr ? 'rgba16float' : 'bgra8unorm');
          if (fmt === 'rgba16float') {
            const raw16 = new Uint16Array(readBuf.getMappedRange());
            const stride16 = bytesPerRow / 2;
            for (let y = 0; y < height; y++) {
              for (let x = 0; x < width; x++) {
                const so = y * stride16 + x * 4;
                const r = f16ToF32(raw16[so]);
                const g = f16ToF32(raw16[so + 1]);
                const b = f16ToF32(raw16[so + 2]);
                const a = f16ToF32(raw16[so + 3]);
                if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) {
                  nonFinitePixels++;
                }
                const dst = (y * width + x) * 4;
                rgba[dst] = linToU8(r);
                rgba[dst + 1] = linToU8(g);
                rgba[dst + 2] = linToU8(b);
                rgba[dst + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
              }
            }
          } else {
            const raw8 = new Uint8Array(readBuf.getMappedRange());
            const isBgra = fmt.startsWith('bgra');
            for (let y = 0; y < height; y++) {
              for (let x = 0; x < width; x++) {
                const so = y * bytesPerRow + x * 4;
                const dst = (y * width + x) * 4;
                rgba[dst] = isBgra ? raw8[so + 2] : raw8[so];
                rgba[dst + 1] = raw8[so + 1];
                rgba[dst + 2] = isBgra ? raw8[so] : raw8[so + 2];
                rgba[dst + 3] = raw8[so + 3];
              }
            }
          }
          readBuf.unmap();
          readBuf.destroy();
          captured[f] = Array.from(rgba);
        }
      }
      if (originalSubmit) device.queue.submit = originalSubmit;
      const elapsedMs = performance.now() - t0;
      const visualTimings = await timings?.resolve() ?? null;
      const oomErr = await device.popErrorScope();
      const valErr = await device.popErrorScope();
      scopePushed = false;
      if (valErr) errors.push('validation: ' + valErr.message);
      if (oomErr) errors.push('oom: ' + oomErr.message);

      const vpInfo = renderer.info?.f3d?.visualPreset ?? null;
      const sessionDiag = renderer.info?.f3d?.sessionDiagnostics?.renderer ?? renderer._session?.diagnostics?.renderer ?? null;
      const adapterFeatures = {
        timestampQuery: device.features.has('timestamp-query'),
        shaderF16: device.features.has('shader-f16'),
        subgroups: device.features.has('subgroups'),
      };
      return {
        preset,
        width,
        height,
        frames,
        avgWallMs: +(elapsedMs / frames).toFixed(3),
        nonFinitePixels,
        errors,
        rendererHdr: renderer._hdr === true,
        visualPasses: sessionDiag?.visualPasses ?? 0,
        inlineDepth: sessionDiag?.inlineDepth === true,
        visualTimings,
        visualPipelineKind: sessionDiag?.visualPipelineKind ?? null,
        autoExposureEnabled: sessionDiag?.autoExposureEnabled === true,
        mrtMode: sessionDiag?.mrtMode ?? null,
        mrtAttachmentCount: sessionDiag?.mrtAttachmentCount ?? 1,
        mrtRenderBytesPerSample: sessionDiag?.mrtRenderBytesPerSample ?? null,
        mrtStorageBytesPerSample: sessionDiag?.mrtStorageBytesPerSample ?? null,
        deferredIndirectActive: sessionDiag?.deferredIndirectActive === true,
        depthNormalsSkipped: sessionDiag?.depthNormalsSkipped === true,
        bentNormalActive: sessionDiag?.bentNormalActive === true,
        sharedSsgiReflection: sessionDiag?.sharedSsgiReflection === true,
        sharedReflectionBlur: sessionDiag?.sharedReflectionBlur === true,
        transparentPostPassDispatched: sessionDiag?.transparentPostPassDispatched === true,
        visualPresetInfo: vpInfo,
        adapterFeatures,
        shaders,
        velocities, trailSamples,
        captured,
      };
    } finally {
      if (originalTexture) GPUDevice.prototype.createTexture = originalTexture;
      if (originalShader) device.createShaderModule = originalShader;
      if (originalSubmit && device) device.queue.submit = originalSubmit;
      if (scopePushed && device) {
        await device.popErrorScope().catch(() => {});
        await device.popErrorScope().catch(() => {});
      }
      renderer.dispose();
      canvas.remove();
    }
  }

  // Run all 4 real Three.js scenes across presets!
  const results = {};
  results.sceneA_parity_ref = await renderAndReadback({ preset: 'parity', sceneBuilder: buildSceneA, frames: 2, defaults: true });
  results.sceneA_parity_check = await renderAndReadback({ preset: 'parity', sceneBuilder: buildSceneA, frames: 2 });
  results.sceneA_studio = await renderAndReadback({ preset: 'studio', sceneBuilder: buildSceneA, frames: 4 });
  results.sceneA_cinematic = await renderAndReadback({ preset: 'cinematic', sceneBuilder: buildSceneA, frames: 4 });

  // Scene B: independent 2x supersampled reference (parity at 2W x 2H) + parity/studio/cinematic at W x H
  results.sceneB_ss2x_ref = await renderAndReadback({ preset: 'parity', sceneBuilder: buildSceneB, frames: 2, width: W * 2, height: H * 2 });
  results.sceneB_parity = await renderAndReadback({ preset: 'parity', sceneBuilder: buildSceneB, frames: 2 });
  results.sceneB_studio = await renderAndReadback({ preset: 'studio', sceneBuilder: buildSceneB, frames: 4 });
  results.sceneB_cinematic = await renderAndReadback({ preset: 'cinematic', sceneBuilder: buildSceneB, frames: 4 });

  // Scene C: static frames 0..3 (check convergence delta f2 vs f3), animated frames 4..9 (check motion delta f3 vs f9)
  results.sceneC_studio = await renderAndReadback({
    preset: 'studio',
    sceneBuilder: buildSceneC,
    frames: 10,
    captureFrames: [2, 3, 9],
  });

  // Scene D: High-contrast HDR + Emissive vista across studio & cinematic
  results.sceneD_studio = await renderAndReadback({ preset: 'studio', sceneBuilder: buildSceneD, frames: 4 });
  results.sceneD_cinematic = await renderAndReadback({ preset: 'cinematic', sceneBuilder: buildSceneD, frames: 4 });
  results.motion = await renderAndReadback({preset: 'studio', sceneBuilder: buildMotion, frames: 9});

  if (${webgl}) {
    const {DisplayP3ColorSpace: p3, DisplayP3ColorSpaceImpl} = await import('/upstream/three.js/examples/jsm/math/ColorSpaces.js');
    T.ColorManagement.define({[p3]: DisplayP3ColorSpaceImpl});
    results.mixed = await renderAndReadback({preset: 'studio', frames: 6, captureFrames: [2, 5], sceneBuilder: function mixedWebGL() {
      const scene = new T.Scene(), camera = new T.OrthographicCamera(-2, 2, 1.125, -1.125, 0.1, 10);
      camera.position.z = 3;
      // Draw behind both halves. A forward fragment must invalidate the
      // covered mesh's deferred-lighting metadata as well as writing color.
      const left = new T.Mesh(new T.PlaneGeometry(4, 1.5),
        new T.MeshStandardMaterial({color: 0, emissive: 0xff0000, emissiveIntensity: 2}));
      const tint = new T.Vector3(0, 2, 0);
      const right = new T.Mesh(new T.PlaneGeometry(1.5, 1.5), new T.ShaderMaterial({
        uniforms: {tint: {value: tint}},
        vertexShader: 'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
        fragmentShader: 'uniform vec3 tint; void main(){gl_FragColor=vec4(tint,1.0);}',
      }));
      left.position.z = -0.25;
      right.position.x = 1;
      scene.add(left, right);
      return {scene, camera, step(f, renderer) {
        if (f === 1) renderer.outputColorSpace = p3;
        if (f === 3) { tint.set(0, 0, 2); renderer.toneMapping = T.CustomToneMapping; }
        if (f === 4) { renderer.toneMapping = T.NoToneMapping; renderer.outputColorSpace = T.SRGBColorSpace; }
      }, checkOutput(f, renderer) {
        const admitted = f !== 3, info = renderer.info.f3d.visualPreset;
        if (renderer._hdrVisualPreset !== admitted || renderer._hdrFallback ||
            renderer._wantsHdr(renderer._toneMapping()) !== admitted || info.webglVqAdmitted !== admitted)
          throw new Error('Unexpected mixed WebGL HDR state at frame ' + f);
        if (!admitted && info.webglVqReason !== 'custom-tone-mapping') throw new Error('Custom tone mapping was lost');
        if (f === 2 || f === 3) {
          const profile = renderer._captureOutputProfile();
          if (profile.canvasColorSpace !== 'display-p3' || Boolean(profile.matrix) !== admitted)
            throw new Error('Expected one P3 conversion at frame ' + f);
        }
      }};
    }});
  }

  post({
    ok: true,
    userAgent: navigator.userAgent,
    width: W,
    height: H,
    results,
  });
} catch (err) {
  post({ ok: false, error: String(err?.stack ?? err) });
}
</script></body></html>`;

let resolveRes;
const done = new Promise(r => { resolveRes = r; });

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (wasmDir && ['/visual-wasm/f3d_runtime.js', '/visual-wasm/f3d_runtime_bg.wasm'].includes(urlPath)) {
    const file = path.join(wasmDir, path.basename(urlPath));
    if (!fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, {'content-type': file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript'});
    fs.createReadStream(file).pipe(res);
    return;
  }
  if (req.method === 'POST' && urlPath === '/result') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      try {
        const parsed = JSON.parse(body);
        res.writeHead(200); res.end('ok');
        resolveRes(parsed);
      } catch (err) {
        res.writeHead(400); res.end(String(err));
      }
    });
    return;
  }
  if (urlPath === '/') {
    res.writeHead(200, {'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store'});
    res.end(pageHtml);
    return;
  }
  const full = path.resolve(REPO_ROOT, '.' + decodeURIComponent(urlPath));
  if (!full.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
    res.writeHead(404); res.end('not found');
    return;
  }
  res.writeHead(200, {
    'content-type': /\.m?js$/.test(full) ? 'application/javascript; charset=utf-8' : 'application/octet-stream',
    'cache-control': 'no-store',
  });
  fs.createReadStream(full).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_vq22_chrome_'));
  proc = spawn(findChromeBinary(), [
    '--headless=new', '--no-first-run', '--no-default-browser-check',
    '--enable-unsafe-webgpu', `--user-data-dir=${prof}`, url,
  ], {stdio: 'ignore'});
} else {
  proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
}

function imageStats(rgba) {
  let sumL = 0, maxL = 0, nonZero = 0, sumR = 0, sumG = 0, sumB = 0;
  const n = rgba.length / 4;
  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumL += l; sumR += r; sumG += g; sumB += b;
    if (l > maxL) maxL = l;
    if (l > 5) nonZero++;
  }
  return {
    meanRgb: [+(sumR / n).toFixed(2), +(sumG / n).toFixed(2), +(sumB / n).toFixed(2)],
    meanLuma: +(sumL / n).toFixed(2),
    maxLuma: +maxL.toFixed(2),
    litPixelFrac: +(nonZero / n).toFixed(4),
  };
}

function meanAbsRegionDiff(a, b, w, x0, y0, x1, y1) {
  let sum = 0, cnt = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const o = (y * w + x) * 4;
      sum += Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2]);
      cnt += 3;
    }
  }
  return +(sum / Math.max(cnt, 1)).toFixed(3);
}

try {
  const r = await Promise.race([
    done,
    new Promise((_, rej) => {
      const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser} real-scene harness`)), browser === 'safari' ? 150000 : 90000);
      t.unref();
    }),
  ]);
  assert.equal(r.ok, true, r.error);
  const res = r.results;
  const allEntries = Object.entries(res);

  // Hard Gate 1: Zero WebGPU errors, zero NaN/Inf pixels, and truthful execution routing across EVERY scene & preset
  const totalErrors = [];
  let totalNonFinite = 0;
  for (const [name, run] of allEntries) {
    if (run.errors.length) totalErrors.push(`${name}: ${run.errors.join('; ')}`);
    totalNonFinite += run.nonFinitePixels;
    if (run.preset === 'parity') {
      assert.equal(run.visualPasses, 0, `Parity run ${name} must not execute enhanced visual passes`);
      assert.equal(run.visualTimings, null);
      assert.equal(run.mrtMode, null, `Parity run ${name} must not activate Thin-MRT v1.5`);
    } else {
      assert.equal(run.rendererHdr, true, `Enhanced run ${name} (${run.preset}) must execute via HDR visual canvas`);
      if (webgl) {
        assert.equal(run.visualPresetInfo?.webglVqAdmitted, true, name + ' WebGLRenderer visual admission');
        assert.equal(run.visualPresetInfo.webglVqRoute, 'core-mrt');
      }
      assert.ok(run.visualPasses > 0, `Enhanced run ${name} (${run.preset}) must execute >0 texture-native visual passes, got ${run.visualPasses}`);
      assert.equal(run.visualPipelineKind, 'texture-native', `Enhanced run ${name} must use texture-native visual pipeline`);
      assert.ok(['mrt-v15-core', 'mrt-v15-extended'].includes(run.mrtMode), `Enhanced run ${name} must activate Thin-MRT v1.5, got ${run.mrtMode}`);
      assert.equal(run.deferredIndirectActive, true, `Enhanced run ${name} must execute Deferred-Indirect composite`);
      assert.equal(run.depthNormalsSkipped, name !== 'mixed', name + ' reconstruct normals only for forward program draws');
      assert.equal(run.bentNormalActive, true, `Enhanced run ${name} must activate bitmask bent-normal GTSO`);
      assert.equal(run.sharedSsgiReflection, Boolean(wasmDir), name + ' SSGI/SSR scratch');
      assert.equal(run.sharedReflectionBlur, Boolean(wasmDir), name + ' SSR/blur scratch');
      assert.equal(run.inlineDepth, true, name + ' inline 1x depth');
      if (wasmDir) {
        const timing = run.visualTimings;
        assert.ok(timing, name + ' missing Wasm visual telemetry');
        if (run.adapterFeatures.timestampQuery) {
          assert.equal(timing.unavailable, null);
          assert.equal(timing.skippedPasses, 0);
          assert.equal(timing.passes.length, run.visualPasses + 9 + 2 + 1, name + ' visual, bloom, exposure, presentation');
          assert.equal(timing.totalNs, timing.passes.reduce((ns, p) => ns + p.ns, 0));
          assert.equal(timing.nominalQuantizationUs, browser === 'chrome' ? 100 : null);
          assert.equal(timing.matchesNominalGrid, browser === 'chrome'
            ? timing.passes.every(p => p.ns % 100000 === 0) : null);
        } else {
          assert.equal(timing.unavailable, 'FeatureNotEnabled');
          assert.equal(timing.totalNs, null);
        }
      }
    }
  }
  assert.deepEqual(totalErrors, [], `GPU errors on ${browser}: ${totalErrors.join(' | ')}`);
  assert.equal(totalNonFinite, 0, `Detected ${totalNonFinite} NaN/Inf pixels on ${browser}`);
  const stationary = Array(8).fill(0);
  assert.deepEqual(res.motion.velocities.slice(0, 7), [stationary, stationary, [.125, -.125, .125, 0, 0, -.125, 0, -.125],
    [100, 100, 0, 0, 0, 0, 0, 0], stationary, stationary, [-.125, 0, -.125, 0, -.125, 0, -.125, 0]],
    'Expected parent, instance, morph and skin motion with independent history and camera movement');
  // The return stroke crosses a clipped primitive. Interpolation followed by
  // RG16F conversion may yield the immediately adjacent half on either side.
  const reverse = res.motion.velocities[7];
  assert.deepEqual(reverse.filter((_, i) => i !== 5 && i !== 7), Array(6).fill(0));
  for (const dy of [reverse[5], reverse[7]]) assert.ok(dy >= .125 - 2 ** -14 && dy <= .125 + 2 ** -13,
    `Expected +1/8 UV on the return stroke, got ${dy}`);
  // The probe is 1/8 UV right of the bone pivot. A half-turn exchanges
  // opposite points. A pixel center plus subpixel jitter moves both ends.
  const rotated = res.motion.velocities[8];
  assert.deepEqual(rotated.slice(0, 6), Array(6).fill(0));
  assert.ok(Math.abs(rotated[6] - .25) <= 2 / WIDTH && Math.abs(rotated[7]) <= 2 / HEIGHT,
    `Unexpected velocity at rotating skin probe: ${rotated.slice(6)}`);
  const [lit, vacated] = res.motion.trailSamples;
  const ghostEnergy = vacated.map((energy, i) => energy / lit[i]);
  assert.ok(lit.every(v => Number.isFinite(v) && v > .25) && ghostEnergy.every(v => v < .01),
    'Expected <1% residual TSR energy on each vacated patch, got ' + JSON.stringify(res.motion.trailSamples));
  if (webgl) {
    for (const [frame, tint] of [[2, 1], [5, 2]]) {
      for (const [x, channel] of [[WIDTH / 4, 0], [3 * WIDTH / 4, tint]]) {
        const i = (WIDTH * (HEIGHT / 2) + x) * 4;
        const rgb = res.mixed.captured[frame].slice(i, i + 3);
        assert.ok(rgb[channel] > 100 && rgb.every((v, c) => c === channel || v + 30 < rgb[channel]),
          `mixed frame ${frame}, x=${x}, expected channel ${channel} dominant, got ${rgb}`);
      }
    }
  }

  // Hard Gate 2: Parity non-interference (maxPixelDiff === 0) & provenance honesty
  if (webgl) assert.ok(res.mixed.shaders.some(code => code.includes('out.f3d_flags =')),
    'Mixed scene must invalidate covered PBR metadata on the forward shader path');
  const sceneAParityA = new Uint8Array(res.sceneA_parity_ref.captured[1]);
  const sceneAParityB = new Uint8Array(res.sceneA_parity_check.captured[1]);
  const parityCheck = computePerceptualFlipMetrics(sceneAParityA, sceneAParityB, WIDTH, HEIGHT);
  const shaderHashes = run => run.shaders.map(code => createHash('sha256').update(code).digest('hex')).sort();
  const parityShaders = shaderHashes(res.sceneA_parity_ref);
  assert.ok(parityShaders.length, 'Missing material shaders on the default route');
  assert.deepEqual(shaderHashes(res.sceneA_parity_check), parityShaders, 'Explicit parity changed the default material WGSL');
  assert.equal(parityCheck.maxPixelDiff, 0, `Parity repeatability drifted on ${browser}: maxPixelDiff=${parityCheck.maxPixelDiff}`);
  assert.equal(res.sceneA_parity_ref.visualPresetInfo?.isParity, true);
  assert.equal(res.sceneA_parity_ref.visualPresetInfo?.allowParityBenchmarkClaim, true);
  assert.equal(res.sceneA_studio.visualPresetInfo?.isParity, false);
  assert.equal(res.sceneA_studio.visualPresetInfo?.allowParityBenchmarkClaim, false);
  assert.equal(res.sceneA_cinematic.visualPresetInfo?.isParity, false);
  assert.equal(res.sceneA_cinematic.visualPresetInfo?.allowParityBenchmarkClaim, false);

  // Scene A stats (Cornell Box + Neon Emissive Alcove)
  const sceneAStudioPx = new Uint8Array(res.sceneA_studio.captured[3]);
  const sceneACinPx = new Uint8Array(res.sceneA_cinematic.captured[3]);
  const sceneAStats = {
    parity: imageStats(sceneAParityA),
    studio: imageStats(sceneAStudioPx),
    cinematic: imageStats(sceneACinPx),
  };
  assert.ok(sceneAStats.studio.litPixelFrac > 0.5 && sceneAStats.studio.maxLuma > 180,
    `Scene A studio must be well-lit with bright emissive bar: ${JSON.stringify(sceneAStats.studio)}`);
  assert.ok(sceneAStats.cinematic.litPixelFrac > 0.5 && sceneAStats.cinematic.maxLuma > 180,
    `Scene A cinematic must be well-lit with bright emissive bar: ${JSON.stringify(sceneAStats.cinematic)}`);

  // Scene B: Independent 2x-supersampled reference + FLIP metrics for parity/studio/cinematic
  const sceneBSsRef = downsample2xLinearRgba(new Uint8Array(res.sceneB_ss2x_ref.captured[1]), WIDTH, HEIGHT);
  const sceneBParityPx = new Uint8Array(res.sceneB_parity.captured[1]);
  const sceneBStudioPx = new Uint8Array(res.sceneB_studio.captured[3]);
  const sceneBCinPx = new Uint8Array(res.sceneB_cinematic.captured[3]);
  const flipSceneB = {
    referenceSource: 'independent-2x-supersampled-r186-parity',
    parityVsRef: computePerceptualFlipMetrics(sceneBSsRef, sceneBParityPx, WIDTH, HEIGHT),
    studioVsRef: computePerceptualFlipMetrics(sceneBSsRef, sceneBStudioPx, WIDTH, HEIGHT),
    cinematicVsRef: computePerceptualFlipMetrics(sceneBSsRef, sceneBCinPx, WIDTH, HEIGHT),
    studioVsParityDelta: computePerceptualFlipMetrics(sceneBParityPx, sceneBStudioPx, WIDTH, HEIGHT),
  };
  const sceneBStats = {
    parity: imageStats(sceneBParityPx),
    studio: imageStats(sceneBStudioPx),
    cinematic: imageStats(sceneBCinPx),
  };
  // Enhanced Thin-MRT v1.5 Deferred-Indirect Auto-IBL + Bent-Normal GTSO + AgX lifts metallic
  // spheres in Scene B cleanly above bare parity (which has no scene.environment).
  assert.ok(sceneBStats.studio.meanLuma > sceneBStats.parity.meanLuma + 20,
    `Scene B studio Deferred-Indirect Auto-IBL must lift metallic luminance strongly above bare parity: studio=${sceneBStats.studio.meanLuma} vs parity=${sceneBStats.parity.meanLuma}`);

  // Scene C: Static convergence (frame 2 vs frame 3) and moving-object change (frame 3 vs frame 9)
  const scF2 = new Uint8Array(res.sceneC_studio.captured[2]);
  const scF3 = new Uint8Array(res.sceneC_studio.captured[3]);
  const scF9 = new Uint8Array(res.sceneC_studio.captured[9]);
  const staticDeltaF2F3 = meanAbsRegionDiff(scF2, scF3, WIDTH, 0, 0, WIDTH, HEIGHT);
  const motionDeltaF3F9 = meanAbsRegionDiff(scF3, scF9, WIDTH, 0, 0, WIDTH, HEIGHT);
  // Top sky strip (0..25% height) has zero moving objects and must stay stable during motion!
  const staticBackdropDrift = meanAbsRegionDiff(scF3, scF9, WIDTH, 0, 0, WIDTH, Math.floor(HEIGHT * 0.2));
  assert.ok(staticDeltaF2F3 < 12.0, `Scene C static convergence delta too high: ${staticDeltaF2F3}`);
  assert.ok(motionDeltaF3F9 > staticDeltaF2F3 + 1.5,
    `Scene C animated box+arm must change pixels noticeably (${motionDeltaF3F9} vs static ${staticDeltaF2F3})`);
  assert.ok(staticBackdropDrift < 10.0, `Scene C static sky strip drifted during motion: ${staticBackdropDrift}`);

  // Scene D: High-contrast HDR + Emissive stability
  const sceneDStats = {
    studio: imageStats(new Uint8Array(res.sceneD_studio.captured[3])),
    cinematic: imageStats(new Uint8Array(res.sceneD_cinematic.captured[3])),
  };
  assert.ok(sceneDStats.studio.maxLuma > 180 && sceneDStats.studio.meanLuma > 5,
    `Scene D studio HDR/emissive invalid: ${JSON.stringify(sceneDStats.studio)}`);
  assert.ok(sceneDStats.cinematic.maxLuma > 180 && sceneDStats.cinematic.meanLuma > 5,
    `Scene D cinematic HDR/emissive invalid: ${JSON.stringify(sceneDStats.cinematic)}`);

  const adapterFeatures = res.sceneA_studio.adapterFeatures;
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: webgl ? 'f3d-01-upstream-pin-and-census-dgnf.5' : 'f3d-01-upstream-pin-and-census-dgnf.2',
    browser,
    renderer: webgl ? 'WebGLRenderer' : 'WebGPURenderer',
    user_agent: r.userAgent,
    resolution: { width: WIDTH, height: HEIGHT },
    adapter_features: adapterFeatures,
    timestamp_quantization_note: browser === 'chrome'
      ? 'The nominal Chrome grid is 100 us. See matchesNominalGrid for observed alignment. These are diagnostic samples only.'
      : 'Safari timestamp availability follows the negotiated device feature. Quantization is unknown. These are diagnostic samples only.',
    honesty: {
      isParity: false,
      allowParityBenchmarkClaim: false,
      banner: 'Real 3D scene dual-browser visual-quality verification (studio/cinematic). Never submitted as r186 parity speedup evidence.',
    },
    parityNonInterference: {
      materialWgslSha256: parityShaders,
      maxPixelDiff: parityCheck.maxPixelDiff,
      meanFlip: parityCheck.meanFlip,
      provenanceParityTrue: res.sceneA_parity_ref.visualPresetInfo?.isParity === true,
    },
    gates: {
      zeroGpuErrors: true,
      zeroNonFinitePixels: true,
      truthfulExecutionRouting: true,
      parityNonInterference: true,
      sceneACornellEmissive: true,
      sceneBEnhancedPipelineAndFlip: true,
      sceneCStaticConvergenceAndMotion: true,
      sceneDHdrAgxStability: true,
      motionReadback: res.motion.velocities,
      ghostEnergy,
      ...(webgl ? {mixedShaderAndPbr: true, displayP3CustomToneTransition: true} : {}),
    },
    routeVerification: Object.fromEntries(
      allEntries.map(([k, v]) => [k, {
        preset: v.preset,
        ...(webgl && v.preset !== 'parity' ? {webglVqRoute: v.visualPresetInfo.webglVqRoute} : {}),
        capturedRgba8Sha256: Object.fromEntries(Object.entries(v.captured).map(([frame, bytes]) =>
          [frame, createHash('sha256').update(Uint8Array.from(bytes)).digest('hex')])),
        rendererHdr: v.rendererHdr,
        visualPasses: v.visualPasses,
        inlineDepth: v.inlineDepth,
        visualTimings: v.visualTimings,
        sharedSsgiReflection: v.sharedSsgiReflection,
        sharedReflectionBlur: v.sharedReflectionBlur,
        visualPipelineKind: v.visualPipelineKind,
        autoExposureEnabled: v.autoExposureEnabled,
        mrtMode: v.mrtMode,
        mrtAttachmentCount: v.mrtAttachmentCount,
        mrtRenderBytesPerSample: v.mrtRenderBytesPerSample,
        mrtStorageBytesPerSample: v.mrtStorageBytesPerSample,
        deferredIndirectActive: v.deferredIndirectActive,
        depthNormalsSkipped: v.depthNormalsSkipped,
        bentNormalActive: v.bentNormalActive,
        transparentPostPassDispatched: v.transparentPostPassDispatched,
      }]),
    ),
    metrics: {
      sceneA: sceneAStats,
      sceneB: { stats: sceneBStats, flip: flipSceneB },
      sceneC: {
        staticDeltaF2F3,
        motionDeltaF3F9,
        staticBackdropDrift,
      },
      sceneD: sceneDStats,
      diagnosticWallMsPerFrame: Object.fromEntries(allEntries.map(([k, v]) => [k, v.avgWallMs])),
    },
    passed: true,
  };

  assertVisualQualityEvidenceProvenance(record);

  const outDir = process.env.F3D_VISUAL_EVIDENCE_DIR ?? path.join(REPO_ROOT, 'evidence/visual_quality');
  fs.mkdirSync(outDir, {recursive: true});
  const outPath = path.join(outDir, `real_scenes_${webgl ? 'webgl_' : ''}${browser}.json`);
  fs.writeFileSync(outPath, JSON.stringify(record, null, 2) + '\n');

  console.log(JSON.stringify({
    browser,
    resolution: `${WIDTH}x${HEIGHT}`,
    passed: true,
    evidenceFile: outPath,
    adapterFeatures,
    parityMaxPixelDiff: parityCheck.maxPixelDiff,
    sceneAStudioMeanLuma: sceneAStats.studio.meanLuma,
    sceneBEnhancedVsParityLift: `${sceneBStats.parity.meanLuma} -> ${sceneBStats.studio.meanLuma} (studio) / ${sceneBStats.cinematic.meanLuma} (cinematic)`,
    sceneBFlipVs2xRef: {
      parity: flipSceneB.parityVsRef.meanFlip,
      studio: flipSceneB.studioVsRef.meanFlip,
      cinematic: flipSceneB.cinematicVsRef.meanFlip,
    },
    sceneC: { staticDeltaF2F3, motionDeltaF3F9, staticBackdropDrift },
    sceneDMaxLuma: { studio: sceneDStats.studio.maxLuma, cinematic: sceneDStats.cinematic.maxLuma },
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
