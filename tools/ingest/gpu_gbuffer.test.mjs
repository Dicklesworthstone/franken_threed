import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GBUFFER_MRT_FORMATS,
  GBUFFER_MRT_V15_CORE_FORMATS,
  GBUFFER_MRT_V15_EXTENDED_FORMATS,
  MRT_FLAG_FORWARD_INDIRECT,
  MRT_FLAG_EMISSIVE_DOMINANT,
  MRT_FLAG_HAS_GBUFFER,
  MRT_FLAG_NO_FOG,
  MRT_FLAG_MIXED_EMISSION,
  computeColorAttachmentBytesPerSample,
  selectThinMrtAttachmentPlan,
  GBUFFER_MOTION_SENTINEL,
  GBUFFER_PACKING_WGSL,
  MOTION_MERGE_BUF_WGSL,
  MOTION_MERGE_TEX_WGSL,
  OBJECT_MOTION_BLUR_TEX_WGSL,
  PrevTransformTracker,
  packLightSplitCpu,
  unpackLightSplitCpu,
  jimenezMultiBounceAoCpu,
} from './gpu_gbuffer.mjs';
import {inspectGpuRenderTargetColors} from './gpu_render_target.mjs';
import {
  TEX_MRT_V15_COMPOSITE_WGSL,
  packDeferredIndirectUniforms,
} from './gpu_texture_visual_pipeline.mjs';
import {HIZ_SSR_HALF_RES_V15_WGSL} from './gpu_hiz_ssr.mjs';
import {SSGI_BITMASK_BENT_NORMAL_WGSL} from './gpu_xegtao.mjs';
import {
  VISUAL_QUALITY_COMPOSITE_WGSL,
  VISUAL_QUALITY_MRT_COMPOSITE_WGSL,
  packVisualCompositeUniforms,
} from './gpu_visual_pipeline.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';
import {packProbeGiSampleUniforms} from './gpu_probe_gi.mjs';

test('GBuffer packing helpers, Jimenez multi-bounce AO, and PrevTransformTracker invariants', () => {
  // Baseline WebGPU MRT budget: 8 + 8 + 8 + 4 = 28 bytes/sample <= 32 bytes/sample
  assert.deepEqual(GBUFFER_MRT_FORMATS, ['rgba16float', 'rgba16float', 'rgba16float', 'rg16float']);

  // Lossless f16-exact 5+5 bit packing of (indirectFrac, emissiveFrac)
  for (const [ind, emi] of [[0, 0], [1, 0], [0, 1], [0.5, 0], [0.25, 0.5]]) {
    const packed = packLightSplitCpu(ind, emi);
    assert.ok(Number.isInteger(packed) && packed >= 0 && packed <= 1023);
    const u = unpackLightSplitCpu(packed);
    assert.ok(Math.abs(u.indirect - ind) <= 1 / 31 + 1e-6);
    assert.ok(Math.abs(u.emissive - emi) <= 1 / 31 + 1e-6);
    assert.ok(Math.abs(u.direct - Math.max(0, 1 - ind - emi)) <= 2 / 31 + 1e-6);
  }

  // Jimenez multi-bounce AO: high albedo bounces back brighter light; black albedo == raw AO
  const rawVis = 0.3;
  const blackMb = jimenezMultiBounceAoCpu(rawVis, [0, 0, 0]);
  const whiteMb = jimenezMultiBounceAoCpu(rawVis, [0.95, 0.95, 0.95]);
  const redMb = jimenezMultiBounceAoCpu(rawVis, [0.9, 0.1, 0.1]);
  assert.ok(Math.abs(blackMb[0] - rawVis) < 1e-6, `black albedo should match raw AO (${blackMb[0]})`);
  assert.ok(whiteMb[0] > rawVis + 0.15, `white albedo should bounce significantly more light (${whiteMb[0]})`);
  assert.ok(redMb[0] > redMb[1] + 0.1, `red wall AO bounce must carry warm red tint (${JSON.stringify(redMb)})`);

  // PrevTransformTracker: frame 0 has prev == curr (no spawn jump); frame 1 keeps previous matrix
  const tracker = new PrevTransformTracker();
  const obj = {id: 'cube'};
  const m0 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 1,2,3,1]);
  const m1 = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 5,2,3,1]);
  tracker.beginFrame();
  const p0 = tracker.getPreviousAndUpdate(obj, m0);
  assert.equal(p0[12], 1, 'newly spawned object must have prev == curr');
  tracker.beginFrame();
  const p1 = tracker.getPreviousAndUpdate(obj, m1);
  assert.equal(p1[12], 1, 'moving object frame 1 must see frame 0 position');
  tracker.beginFrame();
  const p2 = tracker.getPreviousAndUpdate(obj, m1);
  assert.equal(p2[12], 5, 'stationary frame 2 must see frame 1 position');
});

test('Physically-accurate MRT composite preserves emissives, applies AO to indirect only, contact shadows to direct only, and Fresnel-weights SSR on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'visual_composite', code: VISUAL_QUALITY_COMPOSITE_WGSL, computeEntryPoints: ['main']},
      {name: 'visual_mrt_composite', code: VISUAL_QUALITY_MRT_COMPOSITE_WGSL, computeEntryPoints: ['main']},
      {name: 'motion_merge_buf', code: MOTION_MERGE_BUF_WGSL, computeEntryPoints: ['main']},
      {name: 'motion_merge_tex', code: MOTION_MERGE_TEX_WGSL, computeEntryPoints: ['main']},
      {name: 'object_motion_blur_tex', code: OBJECT_MOTION_BLUR_TEX_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    // 4 test pixels in a 4x1 row:
    //   px 0: Pure Emissive (emissiveFrac=1.0, rgb=[2.0, 1.5, 0.5]) with vis=0.0, cs=0.0 -> MUST stay EXACT [2.0, 1.5, 0.5]!
    //   px 1: Pure Direct-Lit (directFrac=1.0, rgb=[1.0, 1.0, 1.0]) with vis=0.0, cs=1.0 -> MUST stay [1.0, 1.0, 1.0] (AO=0 doesn't darken direct!)
    //   px 2: Pure Direct-Lit (directFrac=1.0, rgb=[1.0, 1.0, 1.0]) with vis=1.0, cs=0.0 -> MUST darken to (1 - contactStrength) = 0.0!
    //   px 3: Pure Indirect White (indirectFrac=1.0, albedo=[0.9, 0.9, 0.9], rgb=[1.0, 1.0, 1.0]) with vis=0.3, cs=0.0 ->
    //         contact shadow=0 does NOT darken it; Jimenez multi-bounce AO keeps it > 0.45 (brighter than raw 0.3)!
    const uBytes = Array.from(new Uint8Array(packVisualCompositeUniforms({
      width: 4,
      height: 1,
      enableAo: true,
      enableContactShadows: true,
      enableSsr: false,
      enableFroxelFog: false,
      enableSkyBackdrop: false,
      enableMrtMaterial: true,
      octahedralNormals: true,
      aoStrength: 1.0,
      contactStrength: 1.0,
      farPlane: 100.0,
    })));
    const pEmissive = packLightSplitCpu(0.0, 1.0);
    const pDirect = packLightSplitCpu(0.0, 0.0);
    const pIndirect = packLightSplitCpu(1.0, 0.0);

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.compWgsl }), entryPoint: 'main' },
        });
        const mergePipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.mergeWgsl }), entryPoint: 'main' },
        });
        const mk = (arr, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
          const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage });
          device.queue.writeBuffer(b, 0, arr);
          return b;
        };
        const uBuf = mk(new Uint8Array(p.uBytes), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const colorBuf = mk(new Float32Array([
          2.0, 1.5, 0.5, 1.0,
          1.0, 1.0, 1.0, 1.0,
          1.0, 1.0, 1.0, 1.0,
          1.0, 1.0, 1.0, 1.0,
        ]));
        const depthBuf = mk(new Float32Array([5.0, 5.0, 5.0, 5.0]));
        const aoBuf = mk(new Float32Array([
          0, 0, 1, 0.0,
          0, 0, 1, 0.0,
          0, 0, 1, 1.0,
          0, 0, 1, 0.3,
        ]));
        const csBuf = mk(new Float32Array([0.0, 1.0, 0.0, 0.0]));
        const ssrBuf = mk(new Float32Array(16));
        const froxelBuf = mk(new Float32Array(16));
        const outBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const skyBuf = mk(new Float32Array(16));
        const gAlbedo = mk(new Float32Array([
          1.0, 1.0, 1.0, p.pEmissive,
          0.8, 0.8, 0.8, p.pDirect,
          0.8, 0.8, 0.8, p.pDirect,
          0.9, 0.9, 0.9, p.pIndirect,
        ]));
        const gNm = mk(new Float32Array([
          0, 0, 0.5, 0.0,
          0, 0, 0.5, 0.0,
          0, 0, 0.5, 0.0,
          0, 0, 0.5, 0.0,
        ]));
        const ssgiBuf = mk(new Float32Array(16));
        const readOut = device.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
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

        // Also test motion merge: px0 has valid object velocity (0.05, -0.02), px1 has sentinel (100, 100) -> falls back to camera velocity (-0.01, 0.03)
        const uMerge = mk(new Uint32Array([2, 1, 1, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const objVel = mk(new Float32Array([0.05, -0.02, p.sentinel, p.sentinel]));
        const camVel = mk(new Float32Array([-0.01, 0.03, -0.01, 0.03]));
        const mOut = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const mRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const mBg = device.createBindGroup({
          layout: mergePipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uMerge } },
            { binding: 1, resource: { buffer: objVel } },
            { binding: 2, resource: { buffer: camVel } },
            { binding: 3, resource: { buffer: mOut } },
          ],
        });

        const enc = device.createCommandEncoder();
        const p1 = enc.beginComputePass();
        p1.setPipeline(pipe); p1.setBindGroup(0, bg); p1.dispatchWorkgroups(1, 1, 1); p1.end();
        const p2 = enc.beginComputePass();
        p2.setPipeline(mergePipe); p2.setBindGroup(0, mBg); p2.dispatchWorkgroups(1, 1, 1); p2.end();
        enc.copyBufferToBuffer(outBuf, 0, readOut, 0, 64);
        enc.copyBufferToBuffer(mOut, 0, mRead, 0, 16);
        device.queue.submit([enc.finish()]);

        await Promise.all([readOut.mapAsync(GPUMapMode.READ), mRead.mapAsync(GPUMapMode.READ)]);
        const comp = Array.from(new Float32Array(readOut.getMappedRange()));
        const merged = Array.from(new Float32Array(mRead.getMappedRange()));
        readOut.unmap(); mRead.unmap();
        for (const b of [uBuf, colorBuf, depthBuf, aoBuf, csBuf, ssrBuf, froxelBuf, outBuf, skyBuf, gAlbedo, gNm, ssgiBuf, readOut, uMerge, objVel, camVel, mOut, mRead]) b.destroy();
        return { comp, merged };
      }`,
      {
        compWgsl: VISUAL_QUALITY_MRT_COMPOSITE_WGSL,
        mergeWgsl: MOTION_MERGE_BUF_WGSL,
        uBytes, pEmissive, pDirect, pIndirect,
        sentinel: GBUFFER_MOTION_SENTINEL,
      },
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {comp, merged} = gpuRes.result;

    // px 0: Emissive is 100% immune to AO=0 and contactShadow=0!
    assert.ok(Math.abs(comp[0] - 2.0) < 1e-4 && Math.abs(comp[1] - 1.5) < 1e-4 && Math.abs(comp[2] - 0.5) < 1e-4,
      `emissive pixel darkened! got ${comp.slice(0, 4)}`);
    // px 1: Direct light is 0% darkened by AO=0!
    assert.ok(Math.abs(comp[4] - 1.0) < 1e-4, `direct light must NOT be darkened by AO=0, got ${comp[4]}`);
    // px 2: Direct light IS occluded by contactShadow=0!
    assert.ok(comp[8] < 1e-4, `direct light must be occluded by contactShadow=0, got ${comp[8]}`);
    // px 3: Indirect white surface ignores contactShadow=0 and uses Jimenez multi-bounce AO (> 0.45 vs raw 0.30)!
    assert.ok(comp[12] > 0.45 && comp[12] < 0.70, `indirect white multi-bounce AO out of range: ${comp[12]}`);

    // Motion merge: px0 keeps object velocity, px1 falls back to camera velocity
    assert.ok(Math.abs(merged[0] - 0.05) < 1e-5 && Math.abs(merged[1] - (-0.02)) < 1e-5, `px0 obj vel wrong: ${merged.slice(0, 2)}`);
    assert.ok(Math.abs(merged[2] - (-0.01)) < 1e-5 && Math.abs(merged[3] - 0.03) < 1e-5, `px1 cam fallback wrong: ${merged.slice(2, 4)}`);
  } finally {
    await session.close();
  }
});

test('Thin-MRT v1.5 byte budgets, adapter limit selection, and fail-closed fallback (F3D-VQ2.3)', () => {
  // Core 5-attachment layout: 8 + 8 + 8 + 4 + 2 = 30 B/sample (<= 32 B WebGPU core baseline!)
  const coreBytes = computeColorAttachmentBytesPerSample(GBUFFER_MRT_V15_CORE_FORMATS);
  assert.equal(GBUFFER_MRT_V15_CORE_FORMATS.length, 5);
  assert.equal(coreBytes.renderBytesPerSample, 30);
  assert.equal(coreBytes.storageBytesPerSample, 30);

  // Extended 6-attachment layout (+ rg11b10ufloat): align(30,4)+8 = 40 B render cost, 34 B VRAM storage
  const extBytes = computeColorAttachmentBytesPerSample(GBUFFER_MRT_V15_EXTENDED_FORMATS);
  assert.equal(GBUFFER_MRT_V15_EXTENDED_FORMATS.length, 6);
  assert.equal(extBytes.renderBytesPerSample, 40);
  assert.equal(extBytes.storageBytesPerSample, 34);

  // Core-only adapter (32 B/sample, no rg11b10ufloat-renderable) -> selects 5-attachment core
  const coreDevice = {
    limits: {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32},
    features: {has: () => false},
  };
  const corePlan = selectThinMrtAttachmentPlan(coreDevice);
  assert.equal(corePlan.mode, 'mrt-v15-core');
  assert.equal(corePlan.colorFormats.length, 5);
  assert.equal(corePlan.renderBytesPerSample, 30);
  assert.equal(corePlan.hasSeparateEmissive, false);
  assert.equal(corePlan.fallbackReason, null);
  assert.deepEqual(inspectGpuRenderTargetColors(coreDevice, corePlan.colorFormats), GBUFFER_MRT_V15_CORE_FORMATS);

  // Extended adapter (Chrome 128 B / Safari 64 B + rg11b10ufloat-renderable) -> selects 6-attachment extended
  const extDevice = {
    limits: {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 64},
    features: {has: f => f === 'rg11b10ufloat-renderable'},
  };
  const extPlan = selectThinMrtAttachmentPlan(extDevice);
  assert.equal(extPlan.mode, 'mrt-v15-extended');
  assert.equal(extPlan.colorFormats.length, 6);
  assert.equal(extPlan.renderBytesPerSample, 40);
  assert.equal(extPlan.storageBytesPerSample, 34);
  assert.equal(extPlan.hasSeparateEmissive, true);
  assert.deepEqual(inspectGpuRenderTargetColors(extDevice, extPlan.colorFormats), GBUFFER_MRT_V15_EXTENDED_FORMATS);
  const history = {objectDepth:true,contactPairs:true};
  const extended = selectThinMrtAttachmentPlan(extDevice,history);
  assert.equal(extended.colorFormats[3],'rgba16float');
  assert.equal(extended.storageBytesPerSample,40);
  assert.equal(selectThinMrtAttachmentPlan(coreDevice,history).colorFormats[3],'rg16float');
  const limited = selectThinMrtAttachmentPlan(extDevice,{...history,maxColorStorageBytesPerSample:36});
  assert.deepEqual(limited.colorFormats.slice(3,5),['rg16float','rg16float']);

  for (const [device, render, storage] of [[coreDevice, 32, 32], [extDevice, 40, 36]]) {
    const plan = selectThinMrtAttachmentPlan(device, {contactPairs: true});
    assert.equal(plan.colorFormats[4], 'rg16float');
    assert.equal(plan.renderBytesPerSample, render);
    assert.equal(plan.storageBytesPerSample, storage);
    inspectGpuRenderTargetColors(device, plan.colorFormats);
    const tight = selectThinMrtAttachmentPlan(device, {contactPairs: true, maxColorStorageBytesPerSample: storage - 2});
    assert.equal(tight.colorFormats[4], 'rg8unorm');
    assert.equal(tight.mode, plan.mode);
  }
  const narrow = {limits: {maxColorAttachments: 5, maxColorAttachmentBytesPerSample: 30}};
  assert.deepEqual(selectThinMrtAttachmentPlan(narrow, {contactPairs: true}).colorFormats, GBUFFER_MRT_V15_CORE_FORMATS);

  // Constrained adapter (4 attachments or 28 B/sample) -> fails closed cleanly with disclosed reason
  for (const constrained of [
    {limits: {maxColorAttachments: 4, maxColorAttachmentBytesPerSample: 32}, features: {has: () => false}},
    {limits: {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 28}, features: {has: () => false}},
  ]) {
    const fb = selectThinMrtAttachmentPlan(constrained);
    assert.equal(fb.mode, 'single-attachment-fallback');
    assert.deepEqual(fb.colorFormats, ['rgba16float']);
    assert.equal(fb.hasSeparateEmissive, false);
    assert.ok(typeof fb.fallbackReason === 'string' && fb.fallbackReason.length > 0);
  }
});

test('Thin-MRT v1.5 Deferred-Indirect + Bent-Normal GTSO + Emissive + Fog + Alpha composite on real Apple Metal-3 GPU (F3D-VQ2.3)', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'tex_mrt_v15_composite', code: TEX_MRT_V15_COMPOSITE_WGSL, computeEntryPoints: ['main']},
      {name: 'hiz_ssr_v15', code: HIZ_SSR_HALF_RES_V15_WGSL, computeEntryPoints: ['main']},
      {name: 'ssgi_bent_normal', code: SSGI_BITMASK_BENT_NORMAL_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const diBytes = Array.from(new Uint8Array(packDeferredIndirectUniforms({
      cameraMatrixWorld: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      envRotation: [1,0,0, 0,1,0, 0,0,1],
      envIntensity: 1.0,
      envMaxMip: 1.0,
      hasEnv: true,
      envMultipleScattering: true,
      hasSeparateEmissive: true,
      hasBentNormal: true,
      hasFallbackNormals: false,
      ambientRgb: [0.6, 0.6, 0.6],
      hemiLights: [],
      fog: {type: 'linear', color: [0.0, 0.0, 1.0], near: 5.0, far: 15.0},
    })));

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        function f32ToF16(v) {
          const f32 = new Float32Array([v]);
          const u32 = new Uint32Array(f32.buffer)[0];
          const sign = (u32 >> 16) & 0x8000;
          const exp = ((u32 >> 23) & 0xff) - 127 + 15;
          const frac = (u32 >> 13) & 0x03ff;
          if (exp <= 0) return sign;
          if (exp >= 31) return sign | 0x7c00;
          return sign | (exp << 10) | frac;
        }
        function f16ToF32(h) {
          const s = (h & 0x8000) ? -1 : 1;
          const e = (h >> 10) & 0x1f;
          const m = h & 0x03ff;
          if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
          if (e === 31) return m ? NaN : s * Infinity;
          return s * Math.pow(2, e - 15) * (1 + m / 1024);
        }
        const mkRgba16 = (pixels) => {
          const t = device.createTexture({ size: [pixels.length, 1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
          const data = new Uint16Array(pixels.length * 4);
          for (let i = 0; i < pixels.length; i++) for (let c = 0; c < 4; c++) data[i * 4 + c] = f32ToF16(pixels[i][c]);
          device.queue.writeTexture({ texture: t }, data, { bytesPerRow: Math.max(8, pixels.length * 8) }, [pixels.length, 1, 1]);
          return t;
        };
        const mkR32 = (vals) => {
          const t = device.createTexture({ size: [vals.length, 1, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
          device.queue.writeTexture({ texture: t }, new Float32Array(vals), { bytesPerRow: Math.max(4, vals.length * 4) }, [vals.length, 1, 1]);
          return t;
        };
        const mkRg8 = (pairs) => {
          const t = device.createTexture({ size: [pairs.length, 1, 1], format: 'rg8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
          const u = new Uint8Array(pairs.length * 2);
          for (let i = 0; i < pairs.length; i++) { u[i * 2] = pairs[i][0]; u[i * 2 + 1] = pairs[i][1]; }
          device.queue.writeTexture({ texture: t }, u, { bytesPerRow: Math.max(2, pairs.length * 2) }, [pairs.length, 1, 1]);
          return t;
        };
        const mkCube = (val) => {
          const t = device.createTexture({ size: [1, 1, 6], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
          const d = new Uint16Array(6 * 4);
          for (let i = 0; i < 6; i++) { d[i*4]=f32ToF16(val[0]); d[i*4+1]=f32ToF16(val[1]); d[i*4+2]=f32ToF16(val[2]); d[i*4+3]=f32ToF16(1); }
          device.queue.writeTexture({ texture: t }, d, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 6]);
          return t;
        };

        // 6 test pixels:
        //   0: Sky (z=100, alpha=0.0) -> preserves alpha=0.0, rgb=[0,0,0]
        //   1: Separate Emissive (direct=0, emissive=[4,2,1], vis_ao=0, cs=0, z=2) -> keeps exact [4,2,1]!
        //   2: Open Metallic (metal=1, rough=0.1, vis_ao=1.0, bentN=[0,0,1], z=2) -> bright IBL spec!
        //   3: Crevice Metallic (metal=1, rough=0.1, vis_ao=0.15, bentN=[0.95,0,0.3], z=2) -> GTSO strongly dims spec vs px2!
        //   4: Fogged distant red (direct=[1,0,0], z=15 -> factor=1.0, flags=HAS_GBUF) -> turns blue [0,0,1]!
        //   5: Unfogged distant red (direct=[1,0,0], z=15, flags=HAS_GBUF|NO_FOG) -> stays red (r > 0.9, b < 0.3)!
        const sceneColor = mkRgba16([
          [0, 0, 0, 0],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
          [1, 0, 0, 1],
          [1, 0, 0, 1],
        ]);
        const linDepth = mkR32([100.0, 2.0, 2.0, 2.0, 15.0, 15.0]);
        const aoSsgi = mkRgba16([
          [0, 0, 0, 1.0],
          [0, 0, 0, 0.0],
          [0, 0, 0, 1.0],
          [0, 0, 0, 0.15],
          [0, 0, 0, 1.0],
          [0, 0, 0, 1.0],
        ]);
        const contact = mkR32([1, 0, 1, 1, 1, 1]);
        const ssr = mkRgba16([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]);
        const gAlbedo = mkRgba16([
          [0, 0, 0, 1],
          [0, 0, 0, 1],
          [0.9, 0.9, 0.9, 1],
          [0.9, 0.9, 0.9, 1],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
        ]);
        // oct_encode([0,0,1]) = (0, 0)
        const gNm = mkRgba16([
          [0, 0, 0.5, 0.0],
          [0, 0, 0.5, 0.0],
          [0, 0, 0.1, 1.0],
          [0, 0, 0.1, 1.0],
          [0, 0, 0.9, 0.0],
          [0, 0, 0.9, 0.0],
        ]);
        const gFlags = mkRg8([
          [0, p.FLAG_FWD],
          [0, p.FLAG_GBUF],
          [0, p.FLAG_GBUF],
          [0, p.FLAG_GBUF],
          [0, p.FLAG_GBUF],
          [0, p.FLAG_GBUF | p.FLAG_NO_FOG],
        ]);
        const gEmissive = mkRgba16([
          [0, 0, 0, 1],
          [4.0, 2.0, 1.0, 1],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
        ]);
        const bentNorm = mkRgba16([
          [0, 0, 1, 0],
          [0, 0, 1, 0],
          [0, 0, 1, 0],
          [0.95, 0, 0.3, 0],
          [0, 0, 1, 0],
          [0, 0, 1, 0],
        ]);
        const fallbackN = mkRgba16([[0,0,1,0.5]]);
        const envDiff = mkCube([0.2, 0.2, 0.2]);
        const envSpec = mkCube([2.0, 2.0, 2.0]);
        const envBrdf = mkRgba16([[0.85, 0.05, 0, 1]]);
        const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
        const outTex = device.createTexture({ size: [6, 1, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });

        const cpBuf = new ArrayBuffer(64);
        const cpU = new Uint32Array(cpBuf), cpF = new Float32Array(cpBuf);
        cpU[0] = 6; cpU[1] = 1; cpU[2] = 1 | 2 | 8 | 32; cpU[3] = 1; // ortho=1 -> view_v=(0,0,1), refl_v=(0,0,1)
        cpF[4] = 1.0; cpF[5] = 1.0; cpF[6] = 0.0; cpF[7] = 0.0;
        cpF[8] = 1.0; cpF[9] = 1.0; cpF[10] = 100.0;
        const uCp = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uCp, 0, cpBuf);
        const uDi = device.createBuffer({ size: p.diBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uDi, 0, new Uint8Array(p.diBytes));

        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const bg0 = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uCp } },
            { binding: 1, resource: sceneColor.createView() },
            { binding: 2, resource: linDepth.createView() },
            { binding: 3, resource: aoSsgi.createView() },
            { binding: 4, resource: contact.createView() },
            { binding: 5, resource: ssr.createView() },
            { binding: 6, resource: gAlbedo.createView() },
            { binding: 7, resource: gNm.createView() },
            { binding: 8, resource: outTex.createView() },
          ],
        });
        const bindMaterial = flagsTexture => device.createBindGroup({
          layout: pipe.getBindGroupLayout(1),
          entries: [
            { binding: 0, resource: { buffer: uDi } },
            { binding: 1, resource: flagsTexture.createView() },
            { binding: 2, resource: gEmissive.createView() },
            { binding: 3, resource: bentNorm.createView() },
            { binding: 4, resource: fallbackN.createView() },
            { binding: 5, resource: sampler },
            { binding: 6, resource: envDiff.createView({ dimension: 'cube' }) },
            { binding: 7, resource: envSpec.createView({ dimension: 'cube' }) },
            { binding: 8, resource: envBrdf.createView() },
          ],
        });
        const probes = device.createBuffer({size: p.inactive.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        device.queue.writeBuffer(probes, 0, new Uint8Array(p.inactive));
        const offsets = device.createBuffer({size: 16, usage: GPUBufferUsage.STORAGE});
        const bg2 = device.createBindGroup({layout: pipe.getBindGroupLayout(2),
          entries: [{buffer: probes}, envBrdf.createView(), envBrdf.createView(), {buffer: offsets}, sampler]
            .map((resource, binding) => ({binding, resource}))});
        const readBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const bg1 = bindMaterial(gFlags);
        async function renderPixels(material = bg1) {
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg0); pass.setBindGroup(1, material); pass.setBindGroup(2, bg2);
          pass.dispatchWorkgroups(1, 1, 1); pass.end();
          enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow: 256 }, [6, 1, 1]);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const raw = new Uint16Array(readBuf.getMappedRange());
          const pixels = [];
          for (let i = 0; i < 6; i++) pixels.push(Array.from(raw.subarray(i * 4, i * 4 + 4), f16ToF32));
          readBuf.unmap();
          return pixels;
        }
        const pixels = await renderPixels();
        // Apply full contact occlusion to the same input value. Only pixel
        // 4 has a separable direct term, with no emission or indirect light.
        device.queue.writeBuffer(uDi, 0, new Uint8Array(p.compact));
        cpU[2] = 2 | 8 | 32;
        device.queue.writeBuffer(uCp, 0, cpBuf);
        device.queue.writeTexture({texture: sceneColor}, new Uint16Array(24).fill(f32ToF16(.5)), {bytesPerRow: 48}, [6,1]);
        device.queue.writeTexture({texture: contact}, new Float32Array(6), {bytesPerRow: 24}, [6,1]);
        const flags = [0, 0, p.FLAG_GBUF | p.FLAG_FWD, p.FLAG_GBUF | p.FLAG_MIXED, p.FLAG_GBUF, p.FLAG_GBUF | p.FLAG_EMISSIVE];
        device.queue.writeTexture({texture: gFlags}, new Uint8Array(flags.flatMap(f => [0, f])), {bytesPerRow: 12}, [6,1]);
        const compact = await renderPixels();
        // A owns red and 2/3 green, B owns blue and 1/3 green. Block
        // each in turn, then give both equal visibility. Exercise both
        // signs of R and the largest finite half in the flag field.
        const pairs = device.createTexture({size: [6, 1], format: 'rg16float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
        const labels = new Uint16Array([0, 0, 0x3c40, 0xbcaf, 0xbc40, 0xdcaf,
          0x3c40, 0xbcaf, 0xbc40, 0xfbff, 0x3c40, 0xbc00 + 0x2000 + 0xfff]);
        device.queue.writeTexture({texture: pairs}, labels, {bytesPerRow: 24}, [6,1]);
        device.queue.writeTexture({texture: contact}, new Float32Array([1, -513, -17, .5, -513, -513]),
          {bytesPerRow: 24}, [6,1]);
        const paired = await renderPixels(bindMaterial(pairs));
        // The first two cumulative RGB shares are (6,0,3) and (12,9,3)
        // in fifteenths. Check both signs of R and a blocked third source
        // whose zero step count leaves the upper five bits clear.
        labels.set([0x4f9c, 0xbf06, 0xcf9c, 0xdf06], 2);
        device.queue.writeTexture({texture: pairs}, labels, {bytesPerRow: 24}, [6,1]);
        device.queue.writeTexture({texture: contact, origin: [1, 0]}, new Float32Array([
          -(1 + (4 << 5) + (16 << 10)), -(1 + 16 + (16 << 5)),
        ]), {bytesPerRow: 8}, [2,1]);
        const triple = (await renderPixels(bindMaterial(pairs))).slice(1, 3);
        pairs.destroy();
        for (const t of [sceneColor, linDepth, aoSsgi, contact, ssr, gAlbedo, gNm, gFlags, gEmissive, bentNorm, fallbackN, envDiff, envSpec, envBrdf, outTex]) t.destroy();
        for (const b of [uCp, uDi, readBuf, probes, offsets]) b.destroy();
        return {pixels, compact, paired, triple};
      }`,
      {
        wgsl: TEX_MRT_V15_COMPOSITE_WGSL,
        diBytes,
        inactive: Array.from(new Uint8Array(packProbeGiSampleUniforms({active: false}))),
        compact: Array.from(new Uint8Array(packDeferredIndirectUniforms())),
        FLAG_MIXED: MRT_FLAG_MIXED_EMISSION,
        FLAG_EMISSIVE: MRT_FLAG_EMISSIVE_DOMINANT,
        FLAG_FWD: MRT_FLAG_FORWARD_INDIRECT,
        FLAG_GBUF: MRT_FLAG_HAS_GBUFFER,
        FLAG_NO_FOG: MRT_FLAG_NO_FOG,
      },
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {pixels: px, compact, paired, triple} = gpuRes.result;
    for (const [i, channels] of [[.15, .275, .4, .5], [.4, .3, .1, .5]].entries()) {
      assert.ok(channels.every((v, c) => Math.abs(triple[i][c] - v) < .001),
        `three-light contact pixel ${i}: got ${triple[i]}, expected ${channels}`);
    }
    const expected = [[0, 1/6, .5, .5], [.5, 1/3, 0, .5], [.25, .25, .25, .5], [.5, .5, .5, .5], [0, 0, 0, .5]];
    for (const [i, channels] of expected.entries()) {
      assert.ok(channels.every((v, c) => Math.abs(paired[i+1][c] - v) < .001),
        `paired contact pixel ${i+1}: got ${paired[i+1]}, expected ${channels}`);
    }
    assert.deepEqual(compact, [.5, .5, .5, .5, 0, .5].map(v => [v, v, v, .5]));
    // px 0: Sky preserves alpha=0.0
    assert.ok(Math.abs(px[0][3]) < 1e-4, `sky alpha must stay 0.0, got ${px[0]}`);
    // px 1: Separate emissive [4, 2, 1] is 100% immune to vis_ao=0 & cs=0!
    assert.ok(Math.abs(px[1][0] - 4.0) < 0.02 && Math.abs(px[1][1] - 2.0) < 0.02 && Math.abs(px[1][2] - 1.0) < 0.02,
      `separate emissive must survive AO=0 & CS=0 untouched, got ${px[1]}`);
    // px 2 vs px 3: Bent-Normal GTSO strongly suppresses specular IBL leak in metallic crevice!
    assert.ok(px[2][0] > 1.2, `open metallic mirror must receive strong deferred specular IBL, got ${px[2]}`);
    assert.ok(px[3][0] < px[2][0] * 0.25, `crevice metallic GTSO must suppress specular leak (<25% of open), open=${px[2][0]} crevice=${px[3][0]}`);
    // px 4: Fogged distant red at z=15 (fogFar=15) turns blue [0, 0, 1]
    assert.ok(px[4][0] < 0.05 && px[4][2] > 0.95, `fogged distant pixel must reach fog color [0,0,1], got ${px[4]}`);
    // px 5: Unfogged distant red (MRT_FLAG_NO_FOG) keeps direct red + dielectric F0 IBL (~0.168), never turning fog blue!
    assert.ok(px[5][0] > 0.95 && px[5][0] - px[5][2] > 0.9 && px[5][2] < 0.25,
      `MRT_FLAG_NO_FOG pixel must stay unfogged red (plus dielectric F0 IBL), got ${px[5]}`);
  } finally {
    await session.close();
  }
});
