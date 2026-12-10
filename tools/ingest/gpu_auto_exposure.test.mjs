import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AUTO_EXPOSURE_VISUAL_PRESET_POLICY,
  AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL,
  AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
  AUTO_EXPOSURE_ADAPT_WGSL,
  packAutoExposureUniforms,
  createGpuAutoExposure,
} from './gpu_auto_exposure.mjs';
import {buildAnimationOutputWgsl} from './animation_output.mjs';
import {resolveVisualPreset} from './visual_preset.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('auto-exposure preset policy is opt-in only and parity output WGSL is byte-identical', () => {
  assert.equal(AUTO_EXPOSURE_VISUAL_PRESET_POLICY.isParity, false);
  assert.equal(AUTO_EXPOSURE_VISUAL_PRESET_POLICY.allowParityBenchmarkClaim, false);
  assert.equal(resolveVisualPreset('parity').exposure.auto, false);
  assert.equal(resolveVisualPreset('studio').exposure.auto, true);
  assert.equal(resolveVisualPreset('cinematic').exposure.auto, true);

  const parityWgsl = buildAnimationOutputWgsl({format: 'bgra8unorm', outputColorSpace: 'srgb'});
  assert.equal(parityWgsl.includes('auto_exposure'), false);
  const autoWgsl = buildAnimationOutputWgsl({format: 'bgra8unorm', outputColorSpace: 'srgb', autoExposure: true});
  assert.ok(autoWgsl.includes('auto_exposure'));
  assert.ok(autoWgsl.includes('clamp(auto_exposure.x'));
  assert.equal(typeof createGpuAutoExposure, 'function');
});

test('Compute 256-bin Auto-Exposure adapts bright/dim HDR frames, rejects outliers, and respects clamps on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'ae_hist_tex', code: AUTO_EXPOSURE_HISTOGRAM_TEX_WGSL, computeEntryPoints: ['main']},
      {name: 'ae_hist_buf', code: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL, computeEntryPoints: ['main']},
      {name: 'ae_adapt', code: AUTO_EXPOSURE_ADAPT_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const w = 32, h = 32;
    const uBrightReset = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, reset: true})));
    const uDimStep = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, speedUp: 3.0, deltaTime: 0.1, reset: false})));
    const uDimReset = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, reset: true})));
    const uOutlierReset = Array.from(new Uint8Array(packAutoExposureUniforms({width: w, height: h, keyValue: 0.18, minExposure: 0.1, maxExposure: 4.0, lowPercent: 0.10, highPercent: 0.90, reset: true})));

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const histPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.histBufWgsl }), entryPoint: 'main' },
        });
        const adaptPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.adaptWgsl }), entryPoint: 'main' },
        });
        const uBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const histBuf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const stateBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const colorBuf = device.createBuffer({ size: p.w * p.h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(histBuf, 0, new Uint32Array(256));
        device.queue.writeBuffer(stateBuf, 0, new Float32Array([1.0, 0.18, 0.0, 0.0]));

        async function run(rgba, uBytes) {
          device.queue.writeBuffer(uBuf, 0, new Uint8Array(uBytes));
          device.queue.writeBuffer(colorBuf, 0, new Float32Array(rgba));
          const bg1 = device.createBindGroup({
            layout: histPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: colorBuf } },
              { binding: 2, resource: { buffer: histBuf } },
            ],
          });
          const bg2 = device.createBindGroup({
            layout: adaptPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: histBuf } },
              { binding: 2, resource: { buffer: stateBuf } },
            ],
          });
          const enc = device.createCommandEncoder();
          const p1 = enc.beginComputePass();
          p1.setPipeline(histPipe); p1.setBindGroup(0, bg1); p1.dispatchWorkgroups(Math.ceil(p.w / 16), Math.ceil(p.h / 16), 1); p1.end();
          const p2 = enc.beginComputePass();
          p2.setPipeline(adaptPipe); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(1, 1, 1); p2.end();
          enc.copyBufferToBuffer(stateBuf, 0, readBuf, 0, 16);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const out = Array.from(new Float32Array(readBuf.getMappedRange()));
          readBuf.unmap();
          return out;
        }

        const n = p.w * p.h;
        // 1. Bright scene (luminance = 1.8) -> target exposure = 0.18 / 1.8 = 0.10
        const bright = new Array(n * 4).fill(0);
        for (let i = 0; i < n; i++) { bright[i*4]=1.8; bright[i*4+1]=1.8; bright[i*4+2]=1.8; bright[i*4+3]=1.0; }
        const rBright = await run(bright, p.uBrightReset);

        // 2. Dim scene (luminance = 0.06) stepped smoothly from bright (exposure must move UP gradually, not snap)
        const dim = new Array(n * 4).fill(0);
        for (let i = 0; i < n; i++) { dim[i*4]=0.06; dim[i*4+1]=0.06; dim[i*4+2]=0.06; dim[i*4+3]=1.0; }
        const rDimStep = await run(dim, p.uDimStep);
        const rDimReset = await run(dim, p.uDimReset);

        // 3. Mid-gray scene (0.18) with 5% extreme sun pixels (1000.0) and 25% pure black borders (0.0)
        //    -> black borders ignored (bin 0), top 5% sun pixels trimmed by highPercent=0.90 -> exposure stays ~1.0!
        const outlier = new Array(n * 4).fill(0);
        for (let i = 0; i < n; i++) {
          let v = 0.18;
          if (i < Math.floor(n * 0.25)) v = 0.0;
          else if (i >= Math.floor(n * 0.96)) v = 1000.0;
          outlier[i*4]=v; outlier[i*4+1]=v; outlier[i*4+2]=v; outlier[i*4+3]=1.0;
        }
        const rOutlier = await run(outlier, p.uOutlierReset);

        for (const b of [uBuf, histBuf, stateBuf, readBuf, colorBuf]) b.destroy();
        return { rBright, rDimStep, rDimReset, rOutlier };
      }`,
      {
        histBufWgsl: AUTO_EXPOSURE_HISTOGRAM_BUF_WGSL,
        adaptWgsl: AUTO_EXPOSURE_ADAPT_WGSL,
        w, h, uBrightReset, uDimStep, uDimReset, uOutlierReset,
      },
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {rBright, rDimStep, rDimReset, rOutlier} = gpuRes.result;
    // Bright: 0.18 / 1.8 = 0.10
    assert.ok(Math.abs(rBright[0] - 0.1) < 0.02, `bright exposure expected ~0.10, got ${rBright[0]}`);
    // Dim step: moves smoothly upward between 0.10 and 3.0
    assert.ok(rDimStep[0] > rBright[0] + 0.3 && rDimStep[0] < rDimReset[0] - 0.5,
      `dim temporal step (${rDimStep[0]}) should interpolate smoothly between ${rBright[0]} and ${rDimReset[0]}`);
    // Dim reset: 0.18 / 0.06 = 3.0
    assert.ok(Math.abs(rDimReset[0] - 3.0) < 0.15, `dim exposure expected ~3.0, got ${rDimReset[0]}`);
    // Outlier rejection: black borders & 4% 1000-nit sun spike must keep exposure close to 1.0
    assert.ok(Math.abs(rOutlier[0] - 1.0) < 0.08, `outlier exposure expected ~1.0, got ${rOutlier[0]}`);
  } finally {
    await session.close();
  }
});
