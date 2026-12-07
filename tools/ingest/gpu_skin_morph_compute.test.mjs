import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GPU_FUSED_SKIN_MORPH_WGSL,
  packSkinMorphUniforms,
  makeInitialAtomicBounds,
  sortableU32ToFloat,
  cpuSkinMorphOracle,
} from './gpu_skin_morph_compute.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('H7 Fused GPU Compute Skinning + Morph Targets + Atomic World-Bounds Refit matches CPU oracle to <1e-4 on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'gpu_fused_skin_morph', code: GPU_FUSED_SKIN_MORPH_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result[0].ok, true, JSON.stringify(val.result[0]));

    const vertexCount = 200; // Spans 4 workgroups (64*4=256) testing cross-workgroup atomic reduction + tail guard
    const morphTargetCount = 2;
    const boneCount = 4;

    const basePosNorm = new Float32Array(vertexCount * 8);
    const morphDeltas = new Float32Array(morphTargetCount * vertexCount * 8);
    const skinJoints = new Uint32Array(vertexCount * 4);
    const skinWeights = new Float32Array(vertexCount * 4);

    for (let v = 0; v < vertexCount; v++) {
      const a = (v / vertexCount) * Math.PI * 2.0;
      const y = (v % 10) * 0.25 - 1.25;
      basePosNorm[v * 8 + 0] = Math.cos(a) * 1.5;
      basePosNorm[v * 8 + 1] = y;
      basePosNorm[v * 8 + 2] = Math.sin(a) * 1.5;
      basePosNorm[v * 8 + 3] = 1.0;
      basePosNorm[v * 8 + 4] = Math.cos(a);
      basePosNorm[v * 8 + 5] = 0.0;
      basePosNorm[v * 8 + 6] = Math.sin(a);
      basePosNorm[v * 8 + 7] = 0.0;

      // Target 0: radial expansion + upward tilt; Target 1: shear along X/Z
      const off0 = (0 * vertexCount + v) * 8;
      morphDeltas[off0 + 0] = Math.cos(a) * 0.4;
      morphDeltas[off0 + 1] = 0.3;
      morphDeltas[off0 + 2] = Math.sin(a) * 0.4;
      morphDeltas[off0 + 5] = 0.2;

      const off1 = (1 * vertexCount + v) * 8;
      morphDeltas[off1 + 0] = 0.25 * y;
      morphDeltas[off1 + 1] = -0.15;
      morphDeltas[off1 + 2] = -0.2 * Math.cos(a);
      morphDeltas[off1 + 4] = 0.1;

      const b0 = v % boneCount;
      const b1 = (v + 1) % boneCount;
      const b2 = (v + 2) % boneCount;
      skinJoints[v * 4 + 0] = b0;
      skinJoints[v * 4 + 1] = b1;
      skinJoints[v * 4 + 2] = b2;
      skinJoints[v * 4 + 3] = 0;
      skinWeights[v * 4 + 0] = 0.6;
      skinWeights[v * 4 + 1] = 0.3;
      skinWeights[v * 4 + 2] = 0.1;
      skinWeights[v * 4 + 3] = 0.0;
    }

    const morphWeights = new Float32Array([0.65, -0.35]);
    // 4 column-major 4x4 bone matrices including negative translations & rotations
    const c = Math.cos(0.7), s = Math.sin(0.7);
    const boneMatrices = new Float32Array([
      // Bone 0: translation (-3.5, 1.0, -2.0)
      1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  -3.5, 1.0, -2.0, 1,
      // Bone 1: Y-rotation + translation (+2.0, -4.5, 1.5)
      c, 0, -s, 0,  0, 1, 0, 0,  s, 0, c, 0,  2.0, -4.5, 1.5, 1,
      // Bone 2: 90-deg Z-rotation + translation (0.5, 3.0, -5.0)
      0, 1, 0, 0,  -1, 0, 0, 0,  0, 0, 1, 0,  0.5, 3.0, -5.0, 1,
      // Bone 3: scale 1.25 + translation (4.0, 0.25, 2.5)
      1.25, 0, 0, 0,  0, 1.25, 0, 0,  0, 0, 1.25, 0,  4.0, 0.25, 2.5, 1,
    ]);

    const expected = cpuSkinMorphOracle({
      vertexCount,
      morphTargetCount,
      basePosNorm,
      morphDeltas,
      morphWeights,
      skinJoints,
      skinWeights,
      boneMatrices,
      flags: 7,
    });

    const uniforms = Array.from(new Uint8Array(packSkinMorphUniforms({vertexCount, morphTargetCount, boneCount, flags: 7})));
    const initBounds = Array.from(makeInitialAtomicBounds());

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const mkBuf = (arr, usage) => {
          const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(b, 0, arr);
          return b;
        };
        const uB = mkBuf(new Uint8Array(p.uniforms), GPUBufferUsage.UNIFORM);
        const baseB = mkBuf(new Float32Array(p.basePosNorm), GPUBufferUsage.STORAGE);
        const morphB = mkBuf(new Float32Array(p.morphDeltas), GPUBufferUsage.STORAGE);
        const mwB = mkBuf(new Float32Array(p.morphWeights), GPUBufferUsage.STORAGE);
        const sjB = mkBuf(new Uint32Array(p.skinJoints), GPUBufferUsage.STORAGE);
        const swB = mkBuf(new Float32Array(p.skinWeights), GPUBufferUsage.STORAGE);
        const bmB = mkBuf(new Float32Array(p.boneMatrices), GPUBufferUsage.STORAGE);
        const outBytes = p.vertexCount * 8 * 4;
        const outB = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const boundsB = mkBuf(new Uint32Array(p.initBounds), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const readOut = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readBounds = device.createBuffer({ size: 24, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: baseB } },
            { binding: 2, resource: { buffer: morphB } },
            { binding: 3, resource: { buffer: mwB } },
            { binding: 4, resource: { buffer: sjB } },
            { binding: 5, resource: { buffer: swB } },
            { binding: 6, resource: { buffer: bmB } },
            { binding: 7, resource: { buffer: outB } },
            { binding: 8, resource: { buffer: boundsB } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(p.vertexCount / 64), 1, 1);
        pass.end();
        enc.copyBufferToBuffer(outB, 0, readOut, 0, outBytes);
        enc.copyBufferToBuffer(boundsB, 0, readBounds, 0, 24);
        device.queue.submit([enc.finish()]);
        await Promise.all([readOut.mapAsync(GPUMapMode.READ), readBounds.mapAsync(GPUMapMode.READ)]);
        const outVerts = Array.from(new Float32Array(readOut.getMappedRange()));
        const rawBounds = Array.from(new Uint32Array(readBounds.getMappedRange()));
        readOut.unmap(); readBounds.unmap();
        for (const b of [uB, baseB, morphB, mwB, sjB, swB, bmB, outB, boundsB, readOut, readBounds]) b.destroy();
        return { outVerts, rawBounds };
      }`,
      {
        wgsl: GPU_FUSED_SKIN_MORPH_WGSL,
        vertexCount,
        uniforms,
        initBounds,
        basePosNorm: Array.from(basePosNorm),
        morphDeltas: Array.from(morphDeltas),
        morphWeights: Array.from(morphWeights),
        skinJoints: Array.from(skinJoints),
        skinWeights: Array.from(skinWeights),
        boneMatrices: Array.from(boneMatrices),
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {outVerts, rawBounds} = gpuRes.result;

    // 1. Every vertex position & normal matches CPU oracle to <1e-4
    let maxErr = 0;
    for (let i = 0; i < expected.out.length; i++) {
      const err = Math.abs(outVerts[i] - expected.out[i]);
      if (err > maxErr) maxErr = err;
    }
    assert.ok(maxErr < 1e-4, `GPU skin+morph drifted from CPU oracle: maxErr=${maxErr}`);

    // 2. Atomic sortable-u32 world AABB bounds match exact CPU min/max across negative & positive floats!
    const gpuBounds = rawBounds.map(sortableU32ToFloat);
    for (let i = 0; i < 6; i++) {
      assert.ok(
        Math.abs(gpuBounds[i] - expected.bounds[i]) < 1e-4,
        `world AABB bound[${i}] mismatch: gpu=${gpuBounds[i]} expected=${expected.bounds[i]}`,
      );
    }
  } finally {
    await session.close();
  }
});
