#!/usr/bin/env node
/**
 * Dual-Browser (Chrome 158 Dawn Metal-3 + Safari 27.0.1 WebKit Metal) Live WebGPU
 * End-to-End Verification & Honest Visual-Preset Timing Probe (`F3D-VQ.9`).
 *
 * Honesty & Four-Promises Banner:
 *   This suite validates opt-in `--visual-preset studio|cinematic` capabilities
 *   (`isParity: false, allowParityBenchmarkClaim: false`). Measured GPU frame
 *   timings compare FrankenThreeD's own storage-buffer visual pipeline against
 *   its zero-ingress 2D texture-native fused pipeline + TSR 0.75x scaling and
 *   are NEVER parity speedup claims against Three.js r186.
 *
 * Usage: node tests/e2e/webgpu_renderer/visual_quality_showcase.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildApplication} from '../../../tools/ingest/build_application.mjs';
import {findChromeBinary} from './chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const browser = process.argv[2] ?? 'chrome';
assert.ok(['chrome', 'safari'].includes(browser), `Expected chrome or safari, got ${browser}`);

// Build a real cinematic app bundle so the browser loads the exact shipped f3d_visual/* modules!
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `f3d_vq_showcase_${browser}_`));
const entryPath = path.join(tmpDir, 'entry.mjs');
fs.writeFileSync(entryPath, 'export const app = "visual-quality-showcase";\n', 'utf8');
const builtDir = path.join(tmpDir, 'built');
const buildMeta = await buildApplication(entryPath, builtDir, {visualPreset: 'cinematic'});
assert.equal(buildMeta.visualPreset.isParity, false);
assert.equal(buildMeta.visualPreset.allowParityBenchmarkClaim, false);

const pageHtml = `<!doctype html><html><body><script>
const post = p => fetch('/result', {method: 'POST', body: JSON.stringify(p)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
</script><script type="module">
try {
  const [
    { resolveVisualPreset, visualPresetProvenance },
    { createGpuProceduralIblEnvironment },
    { createGpuAutoExposure },
    { GBUFFER_MOTION_SENTINEL, MOTION_MERGE_BUF_WGSL, packLightSplitCpu },
    { createGpuVisualQualityPipeline, VISUAL_QUALITY_MRT_COMPOSITE_WGSL, packVisualCompositeUniforms },
    { createGpuTextureVisualPipeline },
    { SSGI_BITMASK_HALF_RES_WGSL, SSGI_BITMASK_UNIFORM_BYTES, packSsgiBitmaskUniforms },
    { projectedCsm3PcssWgsl },
  ] = await Promise.all([
    import('/f3d_visual/visual_preset.mjs'),
    import('/f3d_visual/gpu_compute_pmrem.mjs'),
    import('/f3d_visual/gpu_auto_exposure.mjs'),
    import('/f3d_visual/gpu_gbuffer.mjs'),
    import('/f3d_visual/gpu_visual_pipeline.mjs'),
    import('/f3d_visual/gpu_texture_visual_pipeline.mjs'),
    import('/f3d_visual/gpu_xegtao.mjs'),
    import('/ingest/animation_shadow_receiver.mjs'),
  ]);

  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const adapterInfo = adapter.info ? {
    vendor: adapter.info.vendor ?? '',
    architecture: adapter.info.architecture ?? '',
    device: adapter.info.device ?? '',
    isFallbackAdapter: Boolean(adapter.isFallbackAdapter),
  } : { isFallbackAdapter: Boolean(adapter.isFallbackAdapter) };

  const device = await adapter.requestDevice();
  const uncaptured = [];
  device.addEventListener('uncapturederror', ev => uncaptured.push(String(ev.error?.message ?? ev.error)));

  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');

  const checks = {};

  // Check 1: Honesty & Preset Policy
  const pParity = visualPresetProvenance('parity');
  const pStudio = visualPresetProvenance('studio');
  const pCin = visualPresetProvenance('cinematic');
  checks.honestyPolicy = {
    passed: pParity.isParity === true && pParity.allowParityBenchmarkClaim === true &&
      pStudio.isParity === false && pStudio.allowParityBenchmarkClaim === false &&
      pCin.isParity === false && pCin.allowParityBenchmarkClaim === false &&
      pStudio.autoIbl === 'studio-softbox' && pCin.autoIbl === 'sky-dome' &&
      pStudio.minAnisotropy === 8 && pCin.minAnisotropy === 16 &&
      pStudio.autoExposure === true && pCin.ssgi === true,
    parity: pParity,
    studio: pStudio,
    cinematic: pCin,
  };

  // Check 2: Auto Procedural Studio Softbox & Sky Dome full PMREM IBL synthesis
  const studioIbl = await createGpuProceduralIblEnvironment(device, { mode: 'studio-softbox', width: 128, height: 64, size: 32, diffuseSize: 16, lutSize: 32, samples: 64 });
  const skyIbl = await createGpuProceduralIblEnvironment(device, { mode: 'sky-dome', width: 128, height: 64, size: 32, diffuseSize: 16, lutSize: 32, samples: 64 });
  const studioSnap = studioIbl.sample(device);
  const skySnap = skyIbl.sample(device);
  checks.proceduralIbl = {
    passed: studioSnap.profile === 'f3d-animation-environment-v1' &&
      skySnap.profile === 'f3d-animation-environment-v1' &&
      studioIbl.allocatedBytes > 0 && skyIbl.allocatedBytes > 0,
    studioBytes: studioIbl.allocatedBytes,
    skyBytes: skyIbl.allocatedBytes,
    studioMips: studioSnap.mipLevelCount,
    skyMips: skySnap.mipLevelCount,
  };
  studioIbl.dispose();
  skyIbl.dispose();

  // Check 3: MRT Composite (Emissive Immunity, Indirect-Only Jimenez AO, Direct-Only Contact Shadows) + Motion Merge
  {
    const compPipe = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: VISUAL_QUALITY_MRT_COMPOSITE_WGSL }), entryPoint: 'main' },
    });
    const mergePipe = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: MOTION_MERGE_BUF_WGSL }), entryPoint: 'main' },
    });
    const mk = (arr, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
      const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage });
      device.queue.writeBuffer(b, 0, arr);
      return b;
    };
    const uBuf = mk(new Uint8Array(packVisualCompositeUniforms({
      width: 4, height: 1, enableAo: true, enableContactShadows: true, enableSsr: false,
      enableMrtMaterial: true, octahedralNormals: true, aoStrength: 1.0, contactStrength: 1.0, farPlane: 100.0,
    })), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const colorBuf = mk(new Float32Array([2.5, 1.2, 0.4, 1,  1, 1, 1, 1,  1, 1, 1, 1,  1, 1, 1, 1]));
    const depthBuf = mk(new Float32Array([5, 5, 5, 5]));
    const aoBuf = mk(new Float32Array([0,0,1,0,  0,0,1,0,  0,0,1,1,  0,0,1,0.3]));
    const csBuf = mk(new Float32Array([0, 1, 0, 0]));
    const ssrBuf = mk(new Float32Array(16));
    const gAlbedo = mk(new Float32Array([
      1, 1, 1, packLightSplitCpu(0, 1),
      0.8, 0.8, 0.8, packLightSplitCpu(0, 0),
      0.8, 0.8, 0.8, packLightSplitCpu(0, 0),
      0.9, 0.9, 0.9, packLightSplitCpu(1, 0),
    ]));
    const gNm = mk(new Float32Array([0,0,0.5,0,  0,0,0.5,0,  0,0,0.5,0,  0,0,0.5,0]));
    const outBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readOut = device.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bg = device.createBindGroup({
      layout: compPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: colorBuf } },
        { binding: 2, resource: { buffer: depthBuf } },
        { binding: 3, resource: { buffer: aoBuf } },
        { binding: 4, resource: { buffer: csBuf } },
        { binding: 5, resource: { buffer: ssrBuf } },
        { binding: 6, resource: { buffer: gAlbedo } },
        { binding: 7, resource: { buffer: gNm } },
        { binding: 8, resource: { buffer: outBuf } },
      ],
    });
    const uM = mk(new Uint32Array([2, 1, 1, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const oV = mk(new Float32Array([0.08, -0.03, GBUFFER_MOTION_SENTINEL, GBUFFER_MOTION_SENTINEL]));
    const cV = mk(new Float32Array([-0.02, 0.04, -0.02, 0.04]));
    const mOut = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const mBg = device.createBindGroup({
      layout: mergePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uM } },
        { binding: 1, resource: { buffer: oV } },
        { binding: 2, resource: { buffer: cV } },
        { binding: 3, resource: { buffer: mOut } },
      ],
    });
    const enc = device.createCommandEncoder();
    const p1 = enc.beginComputePass(); p1.setPipeline(compPipe); p1.setBindGroup(0, bg); p1.dispatchWorkgroups(1,1,1); p1.end();
    const p2 = enc.beginComputePass(); p2.setPipeline(mergePipe); p2.setBindGroup(0, mBg); p2.dispatchWorkgroups(1,1,1); p2.end();
    enc.copyBufferToBuffer(outBuf, 0, readOut, 0, 64);
    enc.copyBufferToBuffer(mOut, 0, mRead, 0, 16);
    device.queue.submit([enc.finish()]);
    await Promise.all([readOut.mapAsync(GPUMapMode.READ), mRead.mapAsync(GPUMapMode.READ)]);
    const comp = Array.from(new Float32Array(readOut.getMappedRange()));
    const merged = Array.from(new Float32Array(mRead.getMappedRange()));
    readOut.unmap(); mRead.unmap();
    for (const b of [uBuf, colorBuf, depthBuf, aoBuf, csBuf, ssrBuf, gAlbedo, gNm, outBuf, readOut, uM, oV, cV, mOut, mRead]) b.destroy();
    checks.mrtCompositeAndMotion = {
      passed: Math.abs(comp[0] - 2.5) < 1e-3 && Math.abs(comp[4] - 1.0) < 1e-3 &&
        comp[8] < 1e-3 && comp[12] > 0.45 &&
        Math.abs(merged[0] - 0.08) < 1e-4 && Math.abs(merged[2] - (-0.02)) < 1e-4,
      emissiveR: +comp[0].toFixed(4),
      directUnderAo0: +comp[4].toFixed(4),
      directUnderContact0: +comp[8].toFixed(4),
      indirectJimenezMbAo: +comp[12].toFixed(4),
      mergedObjVelX: +merged[0].toFixed(4),
      mergedCamFallbackX: +merged[2].toFixed(4),
    };
  }

  // Check 4: Half-Res Visibility-Bitmask SSGI Cornell-Box Red Color Bleed
  {
    const ssgiPipe = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: SSGI_BITMASK_HALF_RES_WGSL }), entryPoint: 'main' },
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const w = 64, h = 64, hw = 32, hh = 32;
    function f32ToF16(val) {
      const f = new Float32Array([val]);
      const u = new Uint32Array(f.buffer)[0];
      const sign = (u >> 16) & 0x8000;
      const exp = ((u >> 23) & 0xff) - 127 + 15;
      const mant = (u >> 13) & 0x03ff;
      if (exp <= 0) return sign;
      if (exp >= 31) return sign | 0x7c00;
      return sign | (exp << 10) | mant;
    }
    const hdr16 = new Uint16Array(w * h * 4);
    const norm16 = new Uint16Array(w * h * 4);
    const depth = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (x < 32) {
          depth[i] = 2.0 + (x / 31) * 1.8;
          hdr16[i*4]=f32ToF16(6.0); hdr16[i*4+1]=f32ToF16(0.15); hdr16[i*4+2]=f32ToF16(0.08); hdr16[i*4+3]=f32ToF16(1.0);
          norm16[i*4]=f32ToF16(0.8); norm16[i*4+1]=0; norm16[i*4+2]=f32ToF16(0.6); norm16[i*4+3]=f32ToF16(0.5);
        } else {
          depth[i] = 4.0;
          hdr16[i*4]=f32ToF16(0.25); hdr16[i*4+1]=f32ToF16(0.25); hdr16[i*4+2]=f32ToF16(0.25); hdr16[i*4+3]=f32ToF16(1.0);
          norm16[i*4]=f32ToF16(-0.25); norm16[i*4+1]=0; norm16[i*4+2]=f32ToF16(0.968); norm16[i*4+3]=f32ToF16(0.5);
        }
      }
    }
    const hdrTex = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const depTex = device.createTexture({ size: [w, h, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const normTex = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const velTex = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const outTex = device.createTexture({ size: [hw, hh, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    device.queue.writeTexture({ texture: hdrTex }, hdr16, { bytesPerRow: w * 8 }, [w, h, 1]);
    device.queue.writeTexture({ texture: depTex }, depth, { bytesPerRow: w * 4 }, [w, h, 1]);
    device.queue.writeTexture({ texture: normTex }, norm16, { bytesPerRow: w * 8 }, [w, h, 1]);
    device.queue.writeTexture({ texture: velTex }, new Uint16Array(w * h * 4), { bytesPerRow: w * 8 }, [w, h, 1]);
    const uBuf = device.createBuffer({ size: SSGI_BITMASK_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uBuf, 0, packSsgiBitmaskUniforms({
      halfWidth: hw, halfHeight: hh, fullWidth: w, fullHeight: h,
      tanHalfFovX: 0.577, tanHalfFovY: 0.577, near: 0.1, far: 100, radius: 2.5, thickness: 0.4, slices: 4, stepsPerSlice: 6, giBoost: 2.0,
    }));
    const bg = device.createBindGroup({
      layout: ssgiPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: hdrTex.createView() },
        { binding: 2, resource: depTex.createView() },
        { binding: 3, resource: normTex.createView() },
        { binding: 4, resource: sampler },
        { binding: 5, resource: outTex.createView() },
        { binding: 6, resource: velTex.createView() },
      ],
    });
    const readBuf = device.createBuffer({ size: 256 * hh, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass(); pass.setPipeline(ssgiPipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(4, 4, 1); pass.end();
    enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow: 256 }, [hw, hh, 1]);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const raw16 = new Uint16Array(readBuf.getMappedRange());
    function f16ToF32(hVal) {
      const s = (hVal & 0x8000) ? -1 : 1;
      const e = (hVal >> 10) & 0x1f;
      const m = hVal & 0x03ff;
      if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
      if (e === 31) return m ? NaN : s * Infinity;
      return s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    let cR = 0, cG = 0, cB = 0, cAo = 0, cN = 0, oAo = 0, oN = 0;
    for (let hy = 12; hy < 20; hy++) {
      for (let hx = 17; hx <= 20; hx++) {
        const o = hy * 128 + hx * 4;
        cR += f16ToF32(raw16[o]); cG += f16ToF32(raw16[o+1]); cB += f16ToF32(raw16[o+2]); cAo += f16ToF32(raw16[o+3]); cN++;
      }
      for (let hx = 28; hx <= 30; hx++) { oAo += f16ToF32(raw16[hy * 128 + hx * 4 + 3]); oN++; }
    }
    readBuf.unmap();
    for (const r of [hdrTex, depTex, normTex, velTex, outTex, uBuf, readBuf]) r.destroy();
    const gi = [+(cR/cN).toFixed(4), +(cG/cN).toFixed(4), +(cB/cN).toFixed(4)];
    const cornerAo = +(cAo/cN).toFixed(4), openAo = +(oAo/oN).toFixed(4);
    checks.ssgiCornellBleed = {
      passed: gi[0] > 0.15 && gi[0] > gi[1] * 3.0 && gi[0] > gi[2] * 3.0 && cornerAo < openAo - 0.05,
      cornerIndirectRgb: gi,
      cornerAo,
      openAo,
    };
  }

  // Check 5: Compute 256-Bin Auto-Exposure Convergence
  {
    const ae = await createGpuAutoExposure(device, { keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0 });
    const brightTex = device.createTexture({ size: [32, 32, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    const dimTex = device.createTexture({ size: [32, 32, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    const readAe = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    async function clearAndMeasure(tex, val) {
      const enc = device.createCommandEncoder();
      const rp = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: val, g: val, b: val, a: 1 } }] });
      rp.end();
      ae.dispatchTexture(enc, tex, { reset: true });
      enc.copyBufferToBuffer(ae.stateBuffer, 0, readAe, 0, 16);
      device.queue.submit([enc.finish()]);
      await readAe.mapAsync(GPUMapMode.READ);
      const v = new Float32Array(readAe.getMappedRange())[0];
      readAe.unmap();
      return +v.toFixed(4);
    }
    const expBright = await clearAndMeasure(brightTex, 1.8);
    const expDim = await clearAndMeasure(dimTex, 0.06);
    ae.dispose(); brightTex.destroy(); dimTex.destroy(); readAe.destroy();
    checks.autoExposure = {
      passed: Math.abs(expBright - 0.1) < 0.025 && Math.abs(expDim - 3.0) < 0.15,
      exposureAt1_8Nits: expBright,
      exposureAt0_06Nits: expDim,
    };
  }

  // Check 6: 3-Cascade Texel-Snapped CSM + Temporally-Jittered IGN PCSS Driver Compilation
  {
    const csmWgsl = projectedCsm3PcssWgsl(0) + \`
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
        let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
        return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
      }
      @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
        let s = csm3_projected_shadow(vec3<f32>(0.0, 0.0, -5.0), vec3<f32>(0.0, 1.0, 0.0), 5.0, pos.xy);
        return vec4<f32>(s, s, s, 1.0);
      }
    \`;
    const mod = device.createShaderModule({ code: csmWgsl });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter(m => m.type === 'error').map(m => m.message);
    checks.csm3TemporalPcssCompile = { passed: errs.length === 0, errors: errs };
  }

  // Check 7: Full End-to-End Zero-Ingress Texture-Native Fused Pipeline (1.0x + TSR 0.75x) vs Storage-Buffer Path
  {
    const W = 256, H = 256, TSR_W = 192, TSR_H = 192;
    const mkScene = (w, h) => {
      const c = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
      const d = device.createTexture({ size: [w, h, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
      const enc = device.createCommandEncoder();
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: c.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.72, g: 0.54, b: 0.38, a: 1 } }],
        depthStencilAttachment: { view: d.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0.82 },
      });
      rp.end();
      device.queue.submit([enc.finish()]);
      return { c, d };
    };
    const scene256 = mkScene(W, H);
    const scene192 = mkScene(TSR_W, TSR_H);
    const dstTexNative = device.createTexture({ size: [W, H, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const dstLegacy = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });

    const texPipe = await createGpuTextureVisualPipeline(device, { visualPreset: 'cinematic', outputFormat: 'rgba8unorm' });
    const legacyPipe = await createGpuVisualQualityPipeline(device, { visualPreset: 'cinematic', outputFormat: 'rgba16float' });

    // Warmup both
    for (let i = 0; i < 3; i++) {
      const e1 = device.createCommandEncoder();
      texPipe.executeTextureFrame(e1, { colorTexture: scene256.c, depthTexture: scene256.d, targetTexture: dstTexNative, frameIndex: i, resetHistory: i === 0 });
      device.queue.submit([e1.finish()]);
      const e2 = device.createCommandEncoder();
      legacyPipe.executeTextureFrame(e2, { colorTexture: scene256.c, depthTexture: scene256.d, targetTexture: dstLegacy, frameIndex: i, resetHistory: i === 0 });
      device.queue.submit([e2.finish()]);
    }
    await device.queue.onSubmittedWorkDone();

    const N_FRAMES = 16;
    // Measure legacy storage-buffer executeTextureFrame
    const tLeg0 = performance.now();
    for (let i = 0; i < N_FRAMES; i++) {
      const e = device.createCommandEncoder();
      legacyPipe.executeTextureFrame(e, { colorTexture: scene256.c, depthTexture: scene256.d, targetTexture: dstLegacy, frameIndex: i + 3 });
      device.queue.submit([e.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const legacyMsPerFrame = (performance.now() - tLeg0) / N_FRAMES;

    // Measure zero-ingress 2D texture-native fused pipeline (1.0x incl. SSGI + SPD Hi-Z + Half-Res SSR + Auto-Exposure + AgX+RCAS+Dither)
    const tTex0 = performance.now();
    let lastNativeRes = null;
    for (let i = 0; i < N_FRAMES; i++) {
      const e = device.createCommandEncoder();
      lastNativeRes = texPipe.executeTextureFrame(e, { colorTexture: scene256.c, depthTexture: scene256.d, targetTexture: dstTexNative, frameIndex: i + 3 });
      device.queue.submit([e.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const texNative1xMsPerFrame = (performance.now() - tTex0) / N_FRAMES;

    // Measure TSR 0.75x (192x192 -> 256x256)
    const tTsr0 = performance.now();
    let lastTsrRes = null;
    for (let i = 0; i < N_FRAMES; i++) {
      const e = device.createCommandEncoder();
      lastTsrRes = texPipe.executeTextureFrame(e, { colorTexture: scene192.c, depthTexture: scene192.d, targetTexture: dstTexNative, frameIndex: i, resetHistory: i === 0 });
      device.queue.submit([e.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const texNativeTsr75MsPerFrame = (performance.now() - tTsr0) / N_FRAMES;

    // Verify rendered output pixel sanity (warm non-black AgX sRGB)
    const readPx = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const ce = device.createCommandEncoder();
    ce.copyTextureToBuffer({ texture: dstTexNative, origin: [128, 128, 0] }, { buffer: readPx, bytesPerRow: 256 }, [1, 1, 1]);
    device.queue.submit([ce.finish()]);
    await readPx.mapAsync(GPUMapMode.READ);
    const centerRgba = Array.from(new Uint8Array(readPx.getMappedRange()).slice(0, 4));
    readPx.unmap();

    texPipe.dispose();
    legacyPipe.dispose();
    for (const t of [scene256.c, scene256.d, scene192.c, scene192.d, dstTexNative, dstLegacy, readPx]) t.destroy();

    checks.textureNativeAndTsr = {
      passed: lastNativeRes.zeroStorageIngress === true &&
        lastNativeRes.zeroBufferBlit === true &&
        lastTsrRes.renderScale === 0.75 &&
        centerRgba[0] > centerRgba[1] && centerRgba[1] > centerRgba[2] && centerRgba[0] > 40,
      centerRgba,
      nativePassesDispatched: lastNativeRes.passesDispatched,
      tsrRenderScale: lastTsrRes.renderScale,
      diagnosticFrameTimingMs: {
        isParity: false,
        allowParityBenchmarkClaim: false,
        note: 'Diagnostic visual-preset GPU pipeline timing on 256x256 (16 frames); texture-native includes SSGI+SPD-HiZ+AutoExposure+FusedAgX while legacy has no SSGI/AutoExposure/AgX.',
        legacyBufferPathMs: +legacyMsPerFrame.toFixed(3),
        textureNativeFused1xMs: +texNative1xMsPerFrame.toFixed(3),
        textureNativeTsr075xMs: +texNativeTsr75MsPerFrame.toFixed(3),
      },
    };
  }

  const oomErr = await device.popErrorScope();
  const valErr = await device.popErrorScope();
  device.destroy();

  const allPassed = Object.values(checks).every(c => c.passed) && !valErr && !oomErr && uncaptured.length === 0;
  await post({
    ok: true,
    allPassed,
    userAgent: navigator.userAgent,
    adapterInfo,
    valErr: valErr ? valErr.message : null,
    oomErr: oomErr ? oomErr.message : null,
    uncaptured,
    checks,
  });
} catch (err) {
  await post({ok: false, error: String(err) + ' | ' + String(err?.stack ?? '')});
}
</script></body></html>`;

let resolveRes;
const done = new Promise(r => { resolveRes = r; });
const ingestDir = path.join(REPO_ROOT, 'tools/ingest');
const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
  if (req.method === 'POST' && urlPath === '/result') {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      try { const parsed = JSON.parse(body); res.writeHead(200); res.end('ok'); resolveRes(parsed); }
      catch (err) { res.writeHead(400); res.end(String(err)); }
    });
    return;
  }
  if (urlPath === '/') {
    res.writeHead(200, {'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store'});
    res.end(pageHtml);
    return;
  }
  let full = null;
  if (urlPath.startsWith('/f3d_visual/')) {
    full = path.resolve(builtDir, urlPath.slice(1));
    if (!full.startsWith(path.resolve(builtDir))) full = null;
  } else if (urlPath.startsWith('/ingest/')) {
    full = path.resolve(ingestDir, urlPath.slice('/ingest/'.length));
    if (!full.startsWith(path.resolve(ingestDir))) full = null;
  }
  if (!full || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
    res.writeHead(404); res.end('not found'); return;
  }
  res.writeHead(200, {'content-type': 'application/javascript; charset=utf-8', 'cache-control': 'no-store'});
  fs.createReadStream(full).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
let proc = null;
if (browser === 'chrome') {
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_vq_chrome_'));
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
    new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 60000); t.unref(); }),
  ]);
  assert.equal(r.ok, true, r.error);
  const outDir = path.join(REPO_ROOT, 'evidence/visual_quality');
  fs.mkdirSync(outDir, {recursive: true});
  const record = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    bead: 'f3d-01-upstream-pin-and-census-zx1o.9',
    honesty_banner: 'OPT-IN VISUAL PRESET VERIFICATION (isParity=false, allowParityBenchmarkClaim=false). Not an r186 parity speedup claim.',
    browser,
    user_agent: r.userAgent,
    adapter_info: r.adapterInfo,
    validation_error: r.valErr,
    oom_error: r.oomErr,
    uncaptured_errors: r.uncaptured,
    checks: r.checks,
    passed: r.allPassed,
  };
  fs.writeFileSync(path.join(outDir, `visual_quality_showcase_${browser}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(JSON.stringify({
    browser,
    passed: r.allPassed,
    valErr: r.valErr,
    oomErr: r.oomErr,
    uncaptured: r.uncaptured,
    checks: Object.fromEntries(Object.entries(r.checks).map(([k, v]) => [k, v.passed])),
    timing: r.checks.textureNativeAndTsr?.diagnosticFrameTimingMs,
    ssgi: r.checks.ssgiCornellBleed,
  }, null, 2));
  assert.equal(r.valErr, null, `WebGPU validation error on ${browser}: ${r.valErr}`);
  assert.equal(r.oomErr, null, `WebGPU OOM error on ${browser}: ${r.oomErr}`);
  assert.deepEqual(r.uncaptured, [], `Uncaptured WebGPU errors on ${browser}: ${JSON.stringify(r.uncaptured)}`);
  assert.equal(r.allPassed, true, `Visual quality checks failed on ${browser}: ${JSON.stringify(r.checks, null, 2)}`);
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
