import test from 'node:test';
import assert from 'node:assert/strict';
import {
  COMPUTE_PMREM_PREFILTER_WGSL,
  COMPUTE_SPD_RGBA_MIPMAP_WGSL,
  packPmremUniforms,
} from './gpu_compute_pmrem.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('Compute PMREM prefilter conserves energy and widens GGX specular lobe + SPD RGBA mipmaps are exact on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'compute_pmrem_prefilter', code: COMPUTE_PMREM_PREFILTER_WGSL, computeEntryPoints: ['main']},
      {name: 'compute_spd_rgba_mipmap', code: COMPUTE_SPD_RGBA_MIPMAP_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const srcSize = 16;
    const dstSize = 8;
    // 1. White furnace cubemap (all 6 faces = [1, 1, 1, 1]) -> must preserve exact energy = 1.0
    const whiteCube = new Array(6 * srcSize * srcSize * 4).fill(1.0);

    // 2. Spotlight cubemap: bright emitter patch on +Z face (face 4) center, dark elsewhere
    const spotCube = new Array(6 * srcSize * srcSize * 4).fill(0.0);
    for (let f = 0; f < 6; f++) {
      for (let y = 0; y < srcSize; y++) {
        for (let x = 0; x < srcSize; x++) {
          const idx = (f * srcSize * srcSize + y * srcSize + x) * 4;
          spotCube[idx + 3] = 1.0;
          if (f === 4 && x >= 6 && x <= 9 && y >= 6 && y <= 9) {
            spotCube[idx] = 8.0;
            spotCube[idx + 1] = 6.0;
            spotCube[idx + 2] = 4.0;
          }
        }
      }
    }

    const uWhiteRough = Array.from(new Uint8Array(packPmremUniforms({srcSize, dstSize, roughness: 0.75, sampleCount: 128})));
    const uSpotGlossy = Array.from(new Uint8Array(packPmremUniforms({srcSize, dstSize, roughness: 0.05, sampleCount: 128})));
    const uSpotRough = Array.from(new Uint8Array(packPmremUniforms({srcSize, dstSize, roughness: 0.75, sampleCount: 128})));

    // 3. SPD RGBA mipmap input (16x16 linear ramp/checker):
    //    top-left 8x8 quadrant = (4, 0, 0, 1), rest = (0, 2, 0, 1)
    //    -> mip3 is 2x2 where (0,0) must be exact (4, 0, 0, 1) and (1,1) exact (0, 2, 0, 1)!
    const spdMip0 = new Array(16 * 16 * 4).fill(0.0);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const idx = (y * 16 + x) * 4;
        if (x < 8 && y < 8) {
          spdMip0[idx] = 4.0; spdMip0[idx + 1] = 0.0; spdMip0[idx + 2] = 0.0; spdMip0[idx + 3] = 1.0;
        } else {
          spdMip0[idx] = 0.0; spdMip0[idx + 1] = 2.0; spdMip0[idx + 2] = 0.0; spdMip0[idx + 3] = 1.0;
        }
      }
    }

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pmremPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.pmremWgsl }), entryPoint: 'main' },
        });
        const spdPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.spdWgsl }), entryPoint: 'main' },
        });

        async function runPmrem(cubeData, uniformBytes) {
          const uBuf = device.createBuffer({ size: uniformBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const srcBuf = device.createBuffer({ size: cubeData.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const dstBytes = 6 * p.dstSize * p.dstSize * 16;
          const dstBuf = device.createBuffer({ size: dstBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          const readBuf = device.createBuffer({ size: dstBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          device.queue.writeBuffer(uBuf, 0, new Uint8Array(uniformBytes));
          device.queue.writeBuffer(srcBuf, 0, new Float32Array(cubeData));
          const bg = device.createBindGroup({
            layout: pmremPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: srcBuf } },
              { binding: 2, resource: { buffer: dstBuf } },
            ],
          });
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          pass.setPipeline(pmremPipe);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(p.dstSize / 8), Math.ceil(p.dstSize / 8), 6);
          pass.end();
          enc.copyBufferToBuffer(dstBuf, 0, readBuf, 0, dstBytes);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const out = Array.from(new Float32Array(readBuf.getMappedRange()));
          readBuf.unmap();
          for (const b of [uBuf, srcBuf, dstBuf, readBuf]) b.destroy();
          return out;
        }

        const whiteOut = await runPmrem(p.whiteCube, p.uWhiteRough);
        const spotGlossyOut = await runPmrem(p.spotCube, p.uSpotGlossy);
        const spotRoughOut = await runPmrem(p.spotCube, p.uSpotRough);

        // SPD 3-mip RGBA test
        const spdU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(spdU, 0, new Uint32Array([16, 16, 0, 0]));
        const m0 = device.createBuffer({ size: 16 * 16 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(m0, 0, new Float32Array(p.spdMip0));
        const m1 = device.createBuffer({ size: 8 * 8 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const m2 = device.createBuffer({ size: 4 * 4 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const m3 = device.createBuffer({ size: 2 * 2 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const r3 = device.createBuffer({ size: 2 * 2 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const spdBg = device.createBindGroup({
          layout: spdPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: spdU } },
            { binding: 1, resource: { buffer: m0 } },
            { binding: 2, resource: { buffer: m1 } },
            { binding: 3, resource: { buffer: m2 } },
            { binding: 4, resource: { buffer: m3 } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(spdPipe);
        pass.setBindGroup(0, spdBg);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.end();
        enc.copyBufferToBuffer(m3, 0, r3, 0, 2 * 2 * 16);
        device.queue.submit([enc.finish()]);
        await r3.mapAsync(GPUMapMode.READ);
        const mip3 = Array.from(new Float32Array(r3.getMappedRange()));
        r3.unmap();
        for (const b of [spdU, m0, m1, m2, m3, r3]) b.destroy();

        return { whiteOut, spotGlossyOut, spotRoughOut, mip3 };
      }`,
      {
        pmremWgsl: COMPUTE_PMREM_PREFILTER_WGSL,
        spdWgsl: COMPUTE_SPD_RGBA_MIPMAP_WGSL,
        dstSize,
        whiteCube,
        spotCube,
        uWhiteRough,
        uSpotGlossy,
        uSpotRough,
        spdMip0,
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {whiteOut, spotGlossyOut, spotRoughOut, mip3} = gpuRes.result;

    // 1. White furnace energy conservation across all 6 faces * 8 * 8 texels
    let maxWhiteErr = 0;
    for (let i = 0; i < whiteOut.length; i++) {
      const err = Math.abs(whiteOut[i] - 1.0);
      if (err > maxWhiteErr) maxWhiteErr = err;
    }
    assert.ok(maxWhiteErr < 1e-4, `white furnace energy drift ${maxWhiteErr}`);

    // 2. Spotlight on +Z center (face 4, x=4, y=4) vs off-axis corner (face 4, x=0, y=0)
    const centerIdx = (4 * dstSize * dstSize + 4 * dstSize + 4) * 4;
    const edgeIdx = (4 * dstSize * dstSize + 0 * dstSize + 0) * 4;
    const glossyCenterR = spotGlossyOut[centerIdx];
    const roughCenterR = spotRoughOut[centerIdx];
    const glossyEdgeR = spotGlossyOut[edgeIdx];
    const roughEdgeR = spotRoughOut[edgeIdx];
    // Sharp glossy reflection preserves concentrated hotspot; rough reflection spreads energy outward
    assert.ok(glossyCenterR > roughCenterR * 1.5, `glossy center (${glossyCenterR}) should exceed rough center (${roughCenterR})`);
    assert.ok(roughEdgeR > glossyEdgeR + 0.05, `rough edge (${roughEdgeR}) should receive blurred energy vs glossy edge (${glossyEdgeR})`);

    // 3. SPD 3-mip RGBA accuracy: 2x2 mip3 top-left = (4, 0, 0, 1), bottom-right = (0, 2, 0, 1)
    assert.deepEqual(mip3.slice(0, 4), [4, 0, 0, 1]);
    assert.deepEqual(mip3.slice(12, 16), [0, 2, 0, 1]);
  } finally {
    await session.close();
  }
});
