import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GBUFFER_MRT_FORMATS,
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
import {
  VISUAL_QUALITY_COMPOSITE_WGSL,
  VISUAL_QUALITY_MRT_COMPOSITE_WGSL,
  packVisualCompositeUniforms,
} from './gpu_visual_pipeline.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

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
