#!/usr/bin/env node
/**
 * Dual-browser H2 finite shader corpus compilation + differential render test
 * (`webgl_marchingcubes.html` — Bead `f3d-15a-early-shader-spike-7k8.2`).
 *
 * Verifies on BOTH Chrome and Safari:
 *  1. Runs pinned r186 `WebGLPrograms.getParameters` across all 13 H2 material branches
 *     and records the exact parameter/define closure (`evidence/15a.2/h2_program_parameters.json`).
 *  2. Compiles ALL 15 Rust+Naga (`=31.0.1`) WGSL shader pairs (30 modules) via
 *     `device.createShaderModule` + `getCompilationInfo()` (0 errors):
 *     - 4 legacy `ShaderMaterial` variants extracted from pinned `ToonShader.js`
 *       (git-blob-sha1 `59daae98f2616852b03e92021a59755bfe5fc428`):
 *       `toon1`, `toon2`, `hatching`, `dotted`
 *     - All 9 built-in H2 `ShaderLib` branches + 2 companion variants:
 *       `shiny` (meshphysical STANDARD+CUBE_UV), `shiny_direct` (STANDARD),
 *       `chrome` (meshlambert CUBE_REFLECTION), `liquid` (meshlambert CUBE_REFRACTION),
 *       `matte` (meshphong), `flat` (meshlambert), `flat_shaded` (meshlambert FLAT_SHADED),
 *       `textured` (meshphong USE_MAP), `colors` (meshphong USE_COLOR),
 *       `multiColors` (meshphong USE_COLOR), `plastic` (meshphong).
 *  3. Runs REAL differential pixel renders (320x240, antialias: false, pixelRatio: 1) on
 *     pinned `MarchingCubes` geometry (`upstream/three.js/examples/jsm/objects/MarchingCubes.js`)
 *     comparing raw WebGPU running OUR Rust+Naga WGSL against pinned `THREE.WebGLRenderer`
 *     across ALL 4 legacy ToonShader variants (at 2 control states!) AND built-in ShaderLib
 *     branches (`flat`, `flat_shaded`, `matte`, `plastic`, `colors`, `multiColors`,
 *     `textured`, `chrome`, `liquid`, `shiny_direct`), plus full WebGPU render-pipeline
 *     smoke verification on `shiny` (CUBE_UV PMREM)!
 *
 * Usage: node tests/e2e/shaders/h2-corpus.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser));

const evDir = path.join(REPO_ROOT, 'evidence/15a.2');
const manifestPath = path.join(evDir, 'h2_corpus_manifest.json');
assert.ok(fs.existsSync(manifestPath), `Missing ${manifestPath} — run F3D_PRINT_15A export first`);
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

const pageHtml = `<!doctype html><html><head><script type="importmap">
{"imports":{"three":"/upstream/build/three.module.js","three/addons/":"/upstream/examples/jsm/"}}
</script></head><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
import * as THREE from 'three';
import { MarchingCubes } from 'three/addons/objects/MarchingCubes.js';
import { ToonShader1, ToonShader2, ToonShaderHatching, ToonShaderDotted } from 'three/addons/shaders/ToonShader.js';
import { WebGLPrograms } from '/upstream/src/renderers/webgl/WebGLPrograms.js';
import { WebGLLights } from '/upstream/src/renderers/webgl/WebGLLights.js';
import { getDFGLUT } from '/upstream/src/renderers/shaders/DFGLUTData.js';

const W = 320, H = 240;
const CHANNEL_TOL = 4;
// H2 marching-cubes differential tolerances (03.6 compatible; hatching/dotted have 1px mod() boundaries)
const DEFAULT_MAX_MISMATCH_PCT = 1.5;
const PATTERN_MAX_MISMATCH_PCT = 2.5;

const roundUp = (v, a) => (v % a === 0 ? v : v + (a - (v % a)));

/** Exact WGSL struct std140/uniform layout parser matching Naga back::wgsl output. */
function parseWgslStructs(wgsl) {
  const structs = {};
  const re = new RegExp('struct\\\\s+([A-Za-z0-9_]+)\\\\s*\\\\{([^}]*)\\\\}', 'g');
  let m;
  while ((m = re.exec(wgsl))) {
    const name = m[1];
    const fields = [];
    for (const rawLine of m[2].split('\\n')) {
      const line = rawLine.trim().replace(/,$/, '').trim();
      if (!line) continue;
      let explicitAlign = null, explicitSize = null;
      const am = line.match(/@align\\((\\d+)\\)/); if (am) explicitAlign = +am[1];
      const sm = line.match(/@size\\((\\d+)\\)/); if (sm) explicitSize = +sm[1];
      const stripped = line.replace(/@[A-Za-z0-9_]+(?:\\([^)]*\\))?\\s*/g, '').trim();
      const colon = stripped.indexOf(':');
      if (colon < 0) continue;
      const fname = stripped.slice(0, colon).trim();
      const ftype = stripped.slice(colon + 1).trim();
      fields.push({name: fname, type: ftype, explicitAlign, explicitSize});
    }
    structs[name] = fields;
  }
  const cache = {};
  function typeInfo(ty) {
    if (cache[ty]) return cache[ty];
    const prims = {
      'f32': [4, 4], 'i32': [4, 4], 'u32': [4, 4], 'bool': [4, 4],
      'vec2<f32>': [8, 8], 'vec2<i32>': [8, 8], 'vec2<u32>': [8, 8],
      'vec3<f32>': [16, 12], 'vec3<i32>': [16, 12], 'vec3<u32>': [16, 12],
      'vec4<f32>': [16, 16], 'vec4<i32>': [16, 16], 'vec4<u32>': [16, 16],
      'mat2x2<f32>': [8, 16], 'mat3x3<f32>': [16, 48], 'mat4x4<f32>': [16, 64],
    };
    if (prims[ty]) return (cache[ty] = {align: prims[ty][0], size: prims[ty][1], kind: 'prim'});
    const am = ty.match(/^array<(.+),\\s*(\\d+)>$/);
    if (am) {
      const elem = typeInfo(am[1].trim());
      const count = +am[2];
      const stride = roundUp(elem.size, Math.max(elem.align, 16));
      return (cache[ty] = {align: Math.max(elem.align, 16), size: stride * count, stride, count, elem, elemType: am[1].trim(), kind: 'array'});
    }
    if (structs[ty]) {
      let off = 0, maxAlign = 16; // uniform std140 struct align >= 16
      const layout = {};
      for (const f of structs[ty]) {
        const ti = typeInfo(f.type);
        const al = f.explicitAlign ?? ti.align;
        const sz = f.explicitSize ?? ti.size;
        off = roundUp(off, al);
        layout[f.name] = {offset: off, size: sz, type: f.type, info: ti};
        off += sz;
        if (al > maxAlign) maxAlign = al;
      }
      return (cache[ty] = {align: maxAlign, size: roundUp(off, maxAlign), layout, kind: 'struct'});
    }
    throw new Error('Unknown WGSL uniform type: ' + ty);
  }
  return {hasUniforms: !!structs.F3dUniforms, get: (n) => typeInfo(n)};
}

function packF3dUniforms(wgsl, values, ifaceUniforms = null) {
  const parser = parseWgslStructs(wgsl);
  if (!parser.hasUniforms) return null;
  const info = parser.get('F3dUniforms');
  const ab = new ArrayBuffer(Math.max(16, roundUp(info.size, 16)));
  const f32 = new Float32Array(ab);
  const u32 = new Uint32Array(ab);
  const i32 = new Int32Array(ab);

  function writeVal(off, ty, ti, val) {
    if (val === undefined || val === null) return;
    if (ty === 'f32') { f32[off >> 2] = Number(val); return; }
    if (ty === 'u32') { u32[off >> 2] = (typeof val === 'boolean' ? (val ? 1 : 0) : Number(val)) >>> 0; return; }
    if (ty === 'i32') { i32[off >> 2] = Number(val) | 0; return; }
    if (ty === 'vec2<f32>') { f32.set([val[0], val[1]], off >> 2); return; }
    if (ty === 'vec3<f32>') {
      const arr = val.isColor ? [val.r, val.g, val.b] : (val.isVector3 ? [val.x, val.y, val.z] : val);
      f32.set([arr[0], arr[1], arr[2]], off >> 2);
      return;
    }
    if (ty === 'vec4<f32>') { f32.set([val[0], val[1], val[2], val[3]], off >> 2); return; }
    if (ty === 'mat3x3<f32>') {
      const e = val.elements ?? val;
      f32.set([e[0], e[1], e[2], 0, e[3], e[4], e[5], 0, e[6], e[7], e[8], 0], off >> 2);
      return;
    }
    if (ty === 'mat4x4<f32>') {
      f32.set(val.elements ?? val, off >> 2);
      return;
    }
    if (ti.kind === 'array') {
      for (let i = 0; i < Math.min(ti.count, val.length); i++) {
        writeVal(off + i * ti.stride, ti.elemType, ti.elem, val[i]);
      }
      return;
    }
    if (ti.kind === 'struct') {
      for (const [k, fl] of Object.entries(ti.layout)) {
        if (val[k] !== undefined) writeVal(off + fl.offset, fl.type, fl.info, val[k]);
      }
    }
  }
  const entries = Object.entries(info.layout);
  entries.forEach(([fname, fl], idx) => {
    // Prefer exact original GLSL uniform name from Rust StageInterface because Naga's WGSL
    // namer appends trailing underscore to identifiers ending with digits (e.g. uLineColor1 -> uLineColor1_).
    const origName = ifaceUniforms?.[idx]?.name;
    const val = (origName !== undefined && values[origName] !== undefined) ? values[origName] : values[fname];
    writeVal(fl.offset, fl.type, fl.info, val);
  });
  return new Uint8Array(ab);
}

function makeProceduralUvCanvas(size = 64) {
  const c = document.createElement('canvas'); c.width = size; c.height = size;
  const ctx = c.getContext('2d');
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const even = (x + y) % 2 === 0;
      ctx.fillStyle = even ? \`rgb(\${40 + x * 28},\${220 - y * 20},\${90 + ((x*y)%4)*40})\` : '#1f2937';
      ctx.fillRect(x * (size/8), y * (size/8), size/8, size/8);
    }
  }
  return c;
}

function makeProceduralCubeCanvases(size = 32) {
  const faceColors = [
    ['#ef4444', '#7f1d1d'], // +X red
    ['#22c55e', '#14532d'], // -X green
    ['#3b82f6', '#1e3a8a'], // +Y blue
    ['#eab308', '#713f12'], // -Y yellow
    ['#06b6d4', '#164e63'], // +Z cyan
    ['#d946ef', '#701a75'], // -Z magenta
  ];
  return faceColors.map(([a, b]) => {
    const c = document.createElement('canvas'); c.width = size; c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = a; ctx.fillRect(0, 0, size, size);
    ctx.fillStyle = b;
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) if ((x+y)%2===0) ctx.fillRect(x*8, y*8, 8, 8);
    return c;
  });
}

function updateBlobs(mc, time, numBlobs, floor, wallx, wallz, singleColor = null) {
  mc.reset();
  const rainbow = [
    new THREE.Color(0xff0000), new THREE.Color(0xffbb00), new THREE.Color(0xffff00),
    new THREE.Color(0x00ff00), new THREE.Color(0x0000ff), new THREE.Color(0x9400bd),
    new THREE.Color(0xc800eb),
  ];
  const subtract = 12;
  const strength = 1.2 / ((Math.sqrt(numBlobs) - 1) / 4 + 1);
  for (let i = 0; i < numBlobs; i++) {
    const bx = Math.sin(i + 1.26 * time * (1.03 + 0.5 * Math.cos(0.21 * i))) * 0.27 + 0.5;
    const by = Math.abs(Math.cos(i + 1.12 * time * Math.cos(1.22 + 0.1424 * i))) * 0.77;
    const bz = Math.cos(i + 1.32 * time * 0.1 * Math.sin(0.92 + 0.53 * i)) * 0.27 + 0.5;
    mc.addBall(bx, by, bz, strength, subtract, singleColor ?? rainbow[i % 7]);
  }
  if (floor) mc.addPlaneY(2, 12);
  if (wallz) mc.addPlaneZ(2, 12);
  if (wallx) mc.addPlaneX(2, 12);
  mc.update();
}

function diffBuffers(ref, cand) {
  const n = W * H;
  let maxDiff = 0, sumAbs = 0, overTol = 0, nonBgRef = 0, nonBgCand = 0;
  for (let i = 0; i < n * 4; i += 4) {
    if (ref[i] !== 5 || ref[i+1] !== 5 || ref[i+2] !== 5) nonBgRef++;
    if (cand[i] !== 5 || cand[i+1] !== 5 || cand[i+2] !== 5) nonBgCand++;
    const dr = Math.abs(ref[i] - cand[i]);
    const dg = Math.abs(ref[i+1] - cand[i+1]);
    const db = Math.abs(ref[i+2] - cand[i+2]);
    const dm = Math.max(dr, dg, db);
    if (dm > maxDiff) maxDiff = dm;
    sumAbs += dr + dg + db;
    if (dm > CHANNEL_TOL) overTol++;
  }
  return {
    totalPixels: n,
    nonBgRef, nonBgCand,
    channelTol: CHANNEL_TOL,
    maxChannelDiff: maxDiff,
    meanAbsDiff: +(sumAbs / (n * 3)).toFixed(4),
    diffPixelsOverTol: overTol,
    mismatchPct: +((overTol / n) * 100).toFixed(4),
  };
}

function captureCanvas(canvas) {
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d'); ctx.drawImage(canvas, 0, 0);
  return new Uint8Array(ctx.getImageData(0, 0, W, H).data);
}

try {
  const manifest = await (await fetch('/manifest.json')).json();
  const progs = Object.fromEntries(manifest.programs.map(p => [p.branch, p]));

  // Exact H2 lights & camera from pinned webgl_marchingcubes.html
  const camera = new THREE.PerspectiveCamera(45, W / H, 1, 10000);
  camera.position.set(-500, 500, 1500);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld(true);

  const dirLight = new THREE.DirectionalLight(0xffffff, 3);
  dirLight.position.set(0.5, 0.5, 1);
  const pointLight = new THREE.PointLight(0xff7c00, 3, 0, 0);
  pointLight.position.set(0, 0, 100);
  const ambientLight = new THREE.AmbientLight(0x323232, 3);

  const uvCanvas = makeProceduralUvCanvas(64);
  const uvTex = new THREE.CanvasTexture(uvCanvas);
  uvTex.wrapS = THREE.RepeatWrapping; uvTex.wrapT = THREE.RepeatWrapping;
  uvTex.colorSpace = THREE.SRGBColorSpace;
  uvTex.minFilter = THREE.LinearFilter; uvTex.magFilter = THREE.LinearFilter;
  uvTex.generateMipmaps = false;

  const cubeCanvases = makeProceduralCubeCanvases(64);
  const reflCube = new THREE.CubeTexture(cubeCanvases);
  reflCube.mapping = THREE.CubeReflectionMapping;
  reflCube.colorSpace = THREE.SRGBColorSpace;
  reflCube.minFilter = THREE.LinearFilter; reflCube.magFilter = THREE.LinearFilter;
  reflCube.generateMipmaps = false; reflCube.needsUpdate = true;

  const refrCube = new THREE.CubeTexture(cubeCanvases);
  refrCube.mapping = THREE.CubeRefractionMapping;
  refrCube.colorSpace = THREE.SRGBColorSpace;
  refrCube.minFilter = THREE.LinearFilter; refrCube.magFilter = THREE.LinearFilter;
  refrCube.generateMipmaps = false; refrCube.needsUpdate = true;

  const mkToon = (sh) => {
    const u = THREE.UniformsUtils.clone(sh.uniforms);
    const mat = new THREE.ShaderMaterial({uniforms: u, vertexShader: sh.vertexShader, fragmentShader: sh.fragmentShader});
    mat.uniforms.uDirLightPos.value = dirLight.position;
    mat.uniforms.uDirLightColor.value = dirLight.color;
    mat.uniforms.uAmbientLightColor.value = ambientLight.color;
    return mat;
  };

  const materials = {
    shiny: new THREE.MeshStandardMaterial({color: 0x9c0000, envMap: reflCube, roughness: 0.1, metalness: 1.0}),
    shiny_direct: new THREE.MeshStandardMaterial({color: 0x9c0000, roughness: 0.1, metalness: 1.0}),
    chrome: new THREE.MeshLambertMaterial({color: 0xffffff, envMap: reflCube}),
    liquid: new THREE.MeshLambertMaterial({color: 0xffffff, envMap: refrCube, refractionRatio: 0.85}),
    matte: new THREE.MeshPhongMaterial({specular: 0x494949, shininess: 1}),
    flat: new THREE.MeshLambertMaterial({}),
    flat_shaded: new THREE.MeshLambertMaterial({flatShading: true}),
    textured: new THREE.MeshPhongMaterial({color: 0xffffff, specular: 0x111111, shininess: 1, map: uvTex}),
    colors: new THREE.MeshPhongMaterial({color: 0xffffff, specular: 0xffffff, shininess: 2, vertexColors: true}),
    multiColors: new THREE.MeshPhongMaterial({shininess: 2, vertexColors: true}),
    plastic: new THREE.MeshPhongMaterial({specular: 0xc1c1c1, shininess: 250}),
    toon1: mkToon(ToonShader1),
    toon2: mkToon(ToonShader2),
    hatching: mkToon(ToonShaderHatching),
    dotted: mkToon(ToonShaderDotted),
  };

  // 1. Live pinned WebGLRenderer reference + real WebGLPrograms.getParameters derivation
  const glRenderer = new THREE.WebGLRenderer({antialias: false, alpha: false, preserveDrawingBuffer: true});
  glRenderer.setPixelRatio(1);
  glRenderer.setSize(W, H, false);
  glRenderer.outputColorSpace = THREE.SRGBColorSpace;
  glRenderer.toneMapping = THREE.NoToneMapping;
  document.body.appendChild(glRenderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x050505);
  scene.add(dirLight, dirLight.target, pointLight, ambientLight);
  scene.updateMatrixWorld(true);

  const mc = new MarchingCubes(28, materials.shiny, true, true, 100000);
  mc.position.set(0, 0, 0);
  mc.scale.set(700, 700, 700);
  scene.add(mc);
  updateBlobs(mc, 0.5, 10, false, false, false);
  mc.updateMatrixWorld(true);

  const envs = {get: (t, usePMREM) => (t && usePMREM) ? {...t, isTexture: true, mapping: THREE.CubeUVReflectionMapping, image: {height: 256}} : t};
  const wp = new WebGLPrograms(glRenderer, envs, glRenderer.extensions, glRenderer.capabilities, {}, {numPlanes: 0, numIntersection: 0});
  const wl = new WebGLLights(glRenderer.extensions, glRenderer.capabilities);
  wl.setup([dirLight, pointLight, ambientLight], false);
  const programParameters = {};
  for (const [k, m] of Object.entries(materials)) {
    const p = wp.getParameters(m, wl.state, [], scene, mc, []);
    programParameters[k] = {
      shaderID: p.shaderID, shaderType: p.shaderType,
      envMap: p.envMap, envMapMode: p.envMapMode, envMapCubeUVHeight: p.envMapCubeUVHeight,
      combine: p.combine, map: p.map, mapUv: p.mapUv,
      vertexColors: p.vertexColors, flatShading: p.flatShading,
      numDirLights: p.numDirLights, numPointLights: p.numPointLights,
      outputColorSpace: p.outputColorSpace, opaque: p.opaque,
    };
  }

  // 2. WebGPU device + compile check ALL 15 Rust+Naga WGSL programs (30 modules)
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const uncaptured = [];
  device.addEventListener('uncapturederror', ev => uncaptured.push(String(ev.error?.message ?? ev.error)));

  const compileResults = [];
  for (const p of manifest.programs) {
    const t0 = performance.now();
    device.pushErrorScope('validation');
    const vm = device.createShaderModule({label: p.branch + '.vert', code: p.vert});
    const fm = device.createShaderModule({label: p.branch + '.frag', code: p.frag});
    const [vi, fi] = await Promise.all([vm.getCompilationInfo(), fm.getCompilationInfo()]);
    const ve = vi.messages.filter(x => x.type === 'error').map(x => x.lineNum + ':' + x.message);
    const fe = fi.messages.filter(x => x.type === 'error').map(x => x.lineNum + ':' + x.message);
    const valErr = await device.popErrorScope();
    compileResults.push({
      branch: p.branch, kind: p.kind, precompiled: p.precompiled,
      vertBytes: p.vert.length, fragBytes: p.frag.length,
      compileMs: +(performance.now() - t0).toFixed(3),
      vertErrors: ve, fragErrors: fe, validationError: valErr?.message ?? null,
      passed: ve.length === 0 && fe.length === 0 && !valErr,
    });
  }

  const mkBuf = (arr, usage) => {
    const b = device.createBuffer({size: Math.max(16, roundUp(arr.byteLength, 16)), usage: usage | GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(b, 0, arr);
    return b;
  };
  async function readTex(tex) {
    const bpr = Math.ceil((W * 4) / 256) * 256;
    const rb = device.createBuffer({size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: bpr}, [W, H]);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(rb.getMappedRange());
    const out = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) out.set(src.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
    rb.unmap(); rb.destroy();
    return out;
  }

  // Upload procedural 2D UV texture (sRGB hardware decode matching Three.js SRGBColorSpace + flipY=true!)
  const gpuUvTex = device.createTexture({size: [64, 64], format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT});
  device.queue.copyExternalImageToTexture({source: uvCanvas, flipY: true}, {texture: gpuUvTex}, [64, 64]);
  const gpuUvSmp = device.createSampler({minFilter: 'linear', magFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat'});

  // Upload procedural CubeTexture (6 faces, sRGB decode, flipY=false standard cube convention)
  const gpuCubeTex = device.createTexture({size: [64, 64, 6], format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT});
  for (let f = 0; f < 6; f++) {
    device.queue.copyExternalImageToTexture({source: cubeCanvases[f], flipY: false}, {texture: gpuCubeTex, origin: [0, 0, f]}, [64, 64]);
  }
  const gpuCubeSmp = device.createSampler({minFilter: 'linear', magFilter: 'linear'});

  // Pinned Three.js r186 multi-scattering GGX DFG LUT (16x16 rg16float, linear, clamp-to-edge)
  const dfgLutObj = getDFGLUT();
  const gpuDfgTex = device.createTexture({size: [16, 16], format: 'rg16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
  device.queue.writeTexture({texture: gpuDfgTex}, dfgLutObj.image.data, {bytesPerRow: 16 * 4}, [16, 16]);
  const gpuDfgSmp = device.createSampler({minFilter: 'linear', magFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});

  // REAL pinned r186 PMREMGenerator CUBE_UV atlas (64px cube -> 336x256 rgba16float, maxMip=6.0)
  const pmremGen = new THREE.PMREMGenerator(glRenderer);
  const pmremRT = pmremGen.fromCubemap(reflCube);
  if (pmremRT.width !== 336 || pmremRT.height !== 256) {
    throw new Error(\`Unexpected PMREM size \${pmremRT.width}x\${pmremRT.height}\`);
  }
  const pmremPixels = new Uint16Array(336 * 256 * 4);
  glRenderer.readRenderTargetPixels(pmremRT, 0, 0, 336, 256, pmremPixels);
  materials.shiny.envMap = pmremRT.texture;
  const gpuPmremTex = device.createTexture({size: [336, 256], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
  device.queue.writeTexture({texture: gpuPmremTex}, pmremPixels, {bytesPerRow: 336 * 8}, [336, 256]);
  const gpuPmremSmp = device.createSampler({minFilter: 'linear', magFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});

  const bgLinear = 5 / 255; // #050505 matches Three.js sRGB canvas clear [5,5,5,255]

  function buildVertexBuffers(geom, vInputs) {
    const drawCount = geom.drawRange.count;
    const buffers = [];
    const layouts = [];
    const toDestroy = [];
    for (let slot = 0; slot < vInputs.length; slot++) {
      const inp = vInputs[slot];
      const attr = geom.getAttribute(inp.name);
      if (!attr) throw new Error('Missing geometry attribute: ' + inp.name);
      const itemSize = inp.type === 'vec2' ? 2 : (inp.type === 'vec4' ? 4 : 3);
      const fmt = itemSize === 2 ? 'float32x2' : (itemSize === 4 ? 'float32x4' : 'float32x3');
      const data = new Float32Array(drawCount * itemSize);
      const src = attr.array;
      for (let i = 0; i < drawCount * itemSize; i++) data[i] = src[i];
      const b = mkBuf(data, GPUBufferUsage.VERTEX);
      toDestroy.push(b);
      buffers.push(b);
      layouts.push({arrayStride: itemSize * 4, attributes: [{shaderLocation: inp.location, offset: 0, format: fmt}]});
    }
    return {drawCount, buffers, layouts, toDestroy};
  }

  function buildUniformValues(branch, mat) {
    const mv = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, mc.matrixWorld);
    const nm = new THREE.Matrix3().getNormalMatrix(mv);
    const dirView = new THREE.Vector3().setFromMatrixPosition(dirLight.matrixWorld)
      .sub(new THREE.Vector3().setFromMatrixPosition(dirLight.target.matrixWorld))
      .transformDirection(camera.matrixWorldInverse).normalize();
    const ptView = new THREE.Vector3().setFromMatrixPosition(pointLight.matrixWorld)
      .applyMatrix4(camera.matrixWorldInverse);
    const base = {
      modelMatrix: mc.matrixWorld,
      modelViewMatrix: mv,
      projectionMatrix: camera.projectionMatrix,
      viewMatrix: camera.matrixWorldInverse,
      normalMatrix: nm,
      cameraPosition: camera.position,
      isOrthographic: 0,
      f3d_viewport_height: H,
      diffuse: mat.color ?? new THREE.Color(1, 1, 1),
      emissive: mat.emissive ?? new THREE.Color(0, 0, 0),
      specular: mat.specular ?? new THREE.Color(0x111111),
      shininess: mat.shininess ?? 30,
      roughness: mat.roughness ?? 1.0,
      metalness: mat.metalness ?? 0.0,
      opacity: mat.opacity ?? 1.0,
      ior: mat.ior ?? 1.5,
      reflectivity: mat.reflectivity ?? 1.0,
      refractionRatio: mat.refractionRatio ?? 0.98,
      envMapIntensity: mat.envMapIntensity ?? 1.0,
      envMapRotation: branch === 'shiny' ? new THREE.Matrix3().identity() : new THREE.Matrix3().set(-1, 0, 0, 0, 1, 0, 0, 0, 1),
      flipEnvMap: -1.0,
      mapTransform: new THREE.Matrix3().identity(),
      ambientLightColor: [ambientLight.color.r * ambientLight.intensity, ambientLight.color.g * ambientLight.intensity, ambientLight.color.b * ambientLight.intensity],
      directionalLights: [{
        direction: [dirView.x, dirView.y, dirView.z],
        color: [dirLight.color.r * dirLight.intensity, dirLight.color.g * dirLight.intensity, dirLight.color.b * dirLight.intensity],
      }],
      pointLights: [{
        position: [ptView.x, ptView.y, ptView.z],
        color: [pointLight.color.r * pointLight.intensity, pointLight.color.g * pointLight.intensity, pointLight.color.b * pointLight.intensity],
        distance: pointLight.distance,
        decay: pointLight.decay,
      }],
    };
    if (mat.uniforms) {
      for (const [k, u] of Object.entries(mat.uniforms)) base[k] = u.value;
    }
    return base;
  }

  async function runDiffCase(caseId, branch, controlState, maxPct = DEFAULT_MAX_MISMATCH_PCT) {
    mc.isolation = controlState.isolation;
    mc.enableColors = (branch === 'colors' || branch === 'multiColors');
    mc.enableUvs = (branch === 'textured');
    const mat = materials[branch];
    mc.material = mat;
    const singleColor = branch === 'colors' ? new THREE.Color(0x33bbff) : null;
    updateBlobs(mc, controlState.time, controlState.numBlobs, controlState.floor, false, false, singleColor);
    glRenderer.render(scene, camera);
    const refPx = captureCanvas(glRenderer.domElement);

    const prog = progs[branch];
    device.pushErrorScope('validation');
    const vbInfo = buildVertexBuffers(mc.geometry, prog.vert_iface.inputs);
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: device.createShaderModule({code: prog.vert}), entryPoint: 'main', buffers: vbInfo.layouts},
      fragment: {module: device.createShaderModule({code: prog.frag}), entryPoint: 'main', targets: [{format: 'rgba8unorm'}]},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal'},
      primitive: {topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back'},
    });
    const uVals = buildUniformValues(branch, mat);
    const vBytes = packF3dUniforms(prog.vert, uVals, prog.vert_iface.uniforms);
    const fBytes = packF3dUniforms(prog.frag, uVals, prog.frag_iface.uniforms);
    const cleanup = [...vbInfo.toDestroy];
    let bg0 = null, bg1 = null;
    if (vBytes) {
      const vb = mkBuf(vBytes, GPUBufferUsage.UNIFORM); cleanup.push(vb);
      bg0 = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: vb}}]});
    }
    const fEntries = [];
    if (fBytes) {
      const fb = mkBuf(fBytes, GPUBufferUsage.UNIFORM); cleanup.push(fb);
      fEntries.push({binding: 0, resource: {buffer: fb}});
    }
    for (const s of prog.frag_iface.samplers) {
      if (s.name === 'dfgLUT') {
        fEntries.push({binding: s.tex_binding, resource: gpuDfgTex.createView()});
        fEntries.push({binding: s.smp_binding, resource: gpuDfgSmp});
      } else if (s.type === 'samplerCube') {
        fEntries.push({binding: s.tex_binding, resource: gpuCubeTex.createView({dimension: 'cube'})});
        fEntries.push({binding: s.smp_binding, resource: gpuCubeSmp});
      } else if (branch === 'shiny') {
        fEntries.push({binding: s.tex_binding, resource: gpuPmremTex.createView()});
        fEntries.push({binding: s.smp_binding, resource: gpuPmremSmp});
      } else {
        fEntries.push({binding: s.tex_binding, resource: gpuUvTex.createView()});
        fEntries.push({binding: s.smp_binding, resource: gpuUvSmp});
      }
    }
    if (fEntries.length > 0) {
      bg1 = device.createBindGroup({layout: pipe.getBindGroupLayout(1), entries: fEntries});
    }
    const col = device.createTexture({size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
    const dep = device.createTexture({size: [W, H], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT});
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{view: col.createView(), loadOp: 'clear', clearValue: {r: bgLinear, g: bgLinear, b: bgLinear, a: 1}, storeOp: 'store'}],
      depthStencilAttachment: {view: dep.createView(), depthLoadOp: 'clear', depthClearValue: 1.0, depthStoreOp: 'store'},
    });
    pass.setPipeline(pipe);
    if (bg0) pass.setBindGroup(0, bg0);
    if (bg1) pass.setBindGroup(1, bg1);
    vbInfo.buffers.forEach((b, idx) => pass.setVertexBuffer(idx, b));
    pass.draw(vbInfo.drawCount);
    pass.end();
    device.queue.submit([enc.finish()]);
    const candPx = await readTex(col);
    const valErr = await device.popErrorScope();
    col.destroy(); dep.destroy(); cleanup.forEach(b => b.destroy());
    const diff = diffBuffers(refPx, candPx);
    return {
      caseId, branch, controlState: controlState.id,
      drawVertices: vbInfo.drawCount,
      ...diff,
      maxMismatchPctBudget: maxPct,
      validationError: valErr?.message ?? null,
      passed: !valErr && diff.nonBgRef > 500 && diff.nonBgCand > 500 && diff.mismatchPct <= maxPct,
    };
  }

  const stateA = {id: 'blobs10_iso80_t0.5', numBlobs: 10, isolation: 80, time: 0.5, floor: false};
  const stateB = {id: 'blobs6_iso65_floor_t1.8', numBlobs: 6, isolation: 65, time: 1.8, floor: true};

  const diffResults = [];
  // All 4 legacy ShaderMaterial variants (ToonShader.js) — plus stateB on toon1 & hatching!
  diffResults.push(await runDiffCase('toon1_stateA', 'toon1', stateA));
  diffResults.push(await runDiffCase('toon1_stateB', 'toon1', stateB));
  diffResults.push(await runDiffCase('toon2_stateA', 'toon2', stateA));
  diffResults.push(await runDiffCase('hatching_stateA', 'hatching', stateA, PATTERN_MAX_MISMATCH_PCT));
  diffResults.push(await runDiffCase('hatching_stateB', 'hatching', stateB, PATTERN_MAX_MISMATCH_PCT));
  diffResults.push(await runDiffCase('dotted_stateA', 'dotted', stateA, PATTERN_MAX_MISMATCH_PCT));

  // All built-in H2 ShaderLib material branches!
  diffResults.push(await runDiffCase('flat_stateA', 'flat', stateA));
  diffResults.push(await runDiffCase('flat_shaded_stateA', 'flat_shaded', stateA));
  diffResults.push(await runDiffCase('matte_stateA', 'matte', stateA));
  diffResults.push(await runDiffCase('plastic_stateA', 'plastic', stateA));
  diffResults.push(await runDiffCase('colors_stateA', 'colors', stateA));
  diffResults.push(await runDiffCase('multiColors_stateB', 'multiColors', stateB));
  diffResults.push(await runDiffCase('textured_stateA', 'textured', stateA));
  diffResults.push(await runDiffCase('chrome_stateA', 'chrome', stateA));
  diffResults.push(await runDiffCase('liquid_stateA', 'liquid', stateA));
  diffResults.push(await runDiffCase('shiny_direct_stateA', 'shiny_direct', stateA));
  // REAL PMREMGenerator CUBE_UV differential render on default H2 'shiny' MeshStandardMaterial!
  diffResults.push(await runDiffCase('shiny_pmrem_stateA', 'shiny', stateA));
  diffResults.push(await runDiffCase('shiny_pmrem_stateB', 'shiny', stateB));
  const shinySmoke = diffResults[diffResults.length - 2];

  pmremRT.dispose(); pmremGen.dispose();
  gpuUvTex.destroy(); gpuCubeTex.destroy(); gpuDfgTex.destroy(); gpuPmremTex.destroy();
  device.destroy(); glRenderer.dispose();
  await post({ok: true, userAgent: navigator.userAgent, programParameters, compileResults, diffResults, shinySmoke, uncaptured});
} catch (err) {
  await post({ok: false, error: String(err) + ' | ' + String(err?.stack ?? '')});
}
</script></body></html>`;

const upstreamRoot = path.join(REPO_ROOT, 'upstream/three.js');
let resolveRes;
const done = new Promise(r => { resolveRes = r; });
const server = http.createServer((req, res) => {
  const p = new URL(req.url, 'http://127.0.0.1').pathname;
  if (req.method === 'POST' && p === '/result') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => { res.writeHead(200); res.end('ok'); resolveRes(JSON.parse(body)); });
    return;
  }
  if (p === '/manifest.json') { res.writeHead(200, {'content-type': 'application/json'}); res.end(JSON.stringify(manifest)); return; }
  if (p.startsWith('/upstream/')) {
    const rel = path.normalize(p.slice('/upstream/'.length));
    const full = path.join(upstreamRoot, rel);
    if (full.startsWith(upstreamRoot) && fs.existsSync(full) && fs.statSync(full).isFile()) {
      res.writeHead(200, {'content-type': 'application/javascript; charset=utf-8'});
      fs.createReadStream(full).pipe(res);
      return;
    }
  }
  if (p === '/') { res.writeHead(200, {'content-type': 'text/html; charset=utf-8'}); res.end(pageHtml); return; }
  res.writeHead(404); res.end('not found');
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_h2corpus_chrome_'));
  proc = spawn(findChromeBinary(), [
    '--headless=new', '--no-first-run', '--no-default-browser-check',
    '--enable-unsafe-webgpu', `--user-data-dir=${prof}`, url,
  ], {stdio: 'ignore'});
} else {
  proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
}
try {
  const r = await Promise.race([
    done,
    new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 120000); t.unref(); }),
  ]);
  assert.equal(r.ok, true, r.error);
  fs.writeFileSync(path.join(evDir, 'h2_program_parameters.json'), JSON.stringify(r.programParameters, null, 2) + '\n');
  const allCompiled = r.compileResults.every(c => c.passed);
  const allDiff = r.diffResults.every(d => d.passed);
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-15a-early-shader-spike-7k8.2',
    toon_shader_git_blob_sha1: manifest.toon_shader_git_blob_sha1,
    reference_oracle: 'pinned three.js r186 THREE.WebGLRenderer + MarchingCubes + ToonShader.js',
    implementation_owner: 'new-rust-f3d-shader::essl+naga-31.0.1+raw-webgpu',
    browser,
    user_agent: r.userAgent,
    compile_passed: r.compileResults.filter(c => c.passed).length,
    compile_total: r.compileResults.length,
    diff_passed: r.diffResults.filter(d => d.passed).length,
    diff_total: r.diffResults.length,
    compile_results: r.compileResults,
    diff_results: r.diffResults,
    shiny_cubeuv_smoke: r.shinySmoke,
    uncaptured_errors: r.uncaptured,
    passed: allCompiled && allDiff && r.shinySmoke.passed && r.uncaptured.length === 0,
  };
  fs.writeFileSync(path.join(evDir, `h2_corpus_${browser}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify({
    browser,
    compiled: `${record.compile_passed}/${record.compile_total}`,
    compileFailed: r.compileResults.filter(c => !c.passed),
    diff: `${record.diff_passed}/${record.diff_total}`,
    summary: r.diffResults.map(d => ({id: d.caseId, pct: d.mismatchPct, maxD: d.maxChannelDiff, mean: d.meanAbsDiff, ok: d.passed})),
    shinySmoke: {ok: r.shinySmoke.passed, nonBgCand: r.shinySmoke.nonBgCand, err: r.shinySmoke.validationError},
    uncaptured: r.uncaptured,
  }, null, 2));
  assert.equal(record.passed, true, `H2 shader corpus failed on ${browser}`);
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
