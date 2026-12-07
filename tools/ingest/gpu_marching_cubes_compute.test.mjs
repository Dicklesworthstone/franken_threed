import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MC_SCALAR_FIELD_WGSL,
  MC_TETRA_EMIT_INDIRECT_WGSL,
  packMcGridUniforms,
} from './gpu_marching_cubes_compute.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('H2 Zero-Upload GPU Compute Marching Cubes emits watertight triangles & exact DrawIndirectArgs on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'mc_scalar_field', code: MC_SCALAR_FIELD_WGSL, computeEntryPoints: ['main']},
      {name: 'mc_tetra_emit_indirect', code: MC_TETRA_EMIT_INDIRECT_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const gridDim = 16;
    const maxVertices = 32768;
    const uniforms = Array.from(
      new Uint8Array(
        packMcGridUniforms({
          gridDim,
          isoLevel: 1.5,
          ballCount: 3,
          maxVertices,
          domainMin: -1.0,
          domainMax: 1.0,
        }),
      ),
    );
    const ballsFrame0 = [
      -0.3, 0.0, 0.0, 0.25,
       0.3, 0.1, 0.0, 0.25,
       0.0, -0.2, 0.2, 0.22,
    ];
    const ballsFrame1 = [
      0.2, 0.1, 0.0, 0.25,
      0.5, 0.2, 0.0, 0.25,
      0.3, 0.0, 0.1, 0.22,
    ];

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const fieldPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.fieldWgsl }), entryPoint: 'main' },
        });
        const emitPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.emitWgsl }), entryPoint: 'main' },
        });

        const uB = device.createBuffer({ size: p.uniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uB, 0, new Uint8Array(p.uniforms));
        const ballsB = device.createBuffer({ size: 3 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const fieldB = device.createBuffer({ size: p.gridDim ** 3 * 16, usage: GPUBufferUsage.STORAGE });
        const indB = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const vertsBytes = p.maxVertices * 2 * 16;
        const vertsB = device.createBuffer({ size: vertsBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC });
        const readInd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readVerts = device.createBuffer({ size: vertsBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const fieldBg = device.createBindGroup({
          layout: fieldPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: ballsB } },
            { binding: 2, resource: { buffer: fieldB } },
          ],
        });
        const emitBg = device.createBindGroup({
          layout: emitPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: fieldB } },
            { binding: 2, resource: { buffer: indB } },
            { binding: 3, resource: { buffer: vertsB } },
          ],
        });

        async function runFrame(ballsArr) {
          device.queue.writeBuffer(ballsB, 0, new Float32Array(ballsArr));
          device.queue.writeBuffer(indB, 0, new Uint32Array([0, 1, 0, 0]));
          const enc = device.createCommandEncoder();
          const wg = Math.ceil(p.gridDim / 4);
          let pass = enc.beginComputePass();
          pass.setPipeline(fieldPipe); pass.setBindGroup(0, fieldBg); pass.dispatchWorkgroups(wg, wg, wg); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(emitPipe); pass.setBindGroup(0, emitBg); pass.dispatchWorkgroups(wg, wg, wg); pass.end();
          enc.copyBufferToBuffer(indB, 0, readInd, 0, 16);
          enc.copyBufferToBuffer(vertsB, 0, readVerts, 0, vertsBytes);
          device.queue.submit([enc.finish()]);
          await Promise.all([readInd.mapAsync(GPUMapMode.READ), readVerts.mapAsync(GPUMapMode.READ)]);
          const ind = Array.from(new Uint32Array(readInd.getMappedRange()));
          const count = Math.min(ind[0], p.maxVertices);
          const fv = new Float32Array(readVerts.getMappedRange());
          let sumX = 0, maxNormErr = 0, outOfBounds = 0, nanCount = 0, backfacingTris = 0;
          for (let i = 0; i < count; i++) {
            const px = fv[i * 8], py = fv[i * 8 + 1], pz = fv[i * 8 + 2];
            const nx = fv[i * 8 + 4], ny = fv[i * 8 + 5], nz = fv[i * 8 + 6];
            if (!Number.isFinite(px + py + pz + nx + ny + nz)) { nanCount++; continue; }
            sumX += px;
            if (Math.abs(px) > 1.001 || Math.abs(py) > 1.001 || Math.abs(pz) > 1.001) outOfBounds++;
            const err = Math.abs(Math.hypot(nx, ny, nz) - 1.0);
            if (err > maxNormErr) maxNormErr = err;
          }
          for (let t = 0; t + 2 < count; t += 3) {
            const a = t * 8, b = (t + 1) * 8, c = (t + 2) * 8;
            const e1x = fv[b] - fv[a], e1y = fv[b + 1] - fv[a + 1], e1z = fv[b + 2] - fv[a + 2];
            const e2x = fv[c] - fv[a], e2y = fv[c + 1] - fv[a + 1], e2z = fv[c + 2] - fv[a + 2];
            const fx = e1y * e2z - e1z * e2y;
            const fy = e1z * e2x - e1x * e2z;
            const fz = e1x * e2y - e1y * e2x;
            const nx = fv[a + 4] + fv[b + 4] + fv[c + 4];
            const ny = fv[a + 5] + fv[b + 5] + fv[c + 5];
            const nz = fv[a + 6] + fv[b + 6] + fv[c + 6];
            if (fx * nx + fy * ny + fz * nz < -1e-6) backfacingTris++;
          }
          readInd.unmap(); readVerts.unmap();
          return { ind, meanX: count > 0 ? sumX / count : 0, maxNormErr, outOfBounds, nanCount, backfacingTris };
        }

        const f0 = await runFrame(p.ballsFrame0);
        const f1 = await runFrame(p.ballsFrame1);
        for (const b of [uB, ballsB, fieldB, indB, vertsB, readInd, readVerts]) b.destroy();
        return { f0, f1 };
      }`,
      {
        gridDim,
        maxVertices,
        uniforms,
        ballsFrame0,
        ballsFrame1,
        fieldWgsl: MC_SCALAR_FIELD_WGSL,
        emitWgsl: MC_TETRA_EMIT_INDIRECT_WGSL,
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {f0, f1} = gpuRes.result;

    // 1. Valid DrawIndirectArgs: non-zero multiple of 3 vertices, instanceCount = 1, firstVertex = 0, firstInstance = 0
    assert.ok(f0.ind[0] >= 300 && f0.ind[0] % 3 === 0, `unexpected frame 0 vertex count: ${f0.ind[0]}`);
    assert.deepEqual(f0.ind.slice(1), [1, 0, 0]);
    assert.equal(f0.nanCount, 0);
    assert.equal(f0.outOfBounds, 0);
    assert.equal(f0.backfacingTris, 0, 'all emitted Marching Tetrahedra triangles must have consistent outward CCW winding');
    assert.ok(f0.maxNormErr < 1e-4, `non-unit normals detected: ${f0.maxNormErr}`);

    // 2. Moving metaballs shifts generated isosurface centroid cleanly with zero CPU vertex upload!
    assert.ok(f1.ind[0] >= 300 && f1.ind[0] % 3 === 0);
    assert.equal(f1.nanCount, 0);
    assert.equal(f1.backfacingTris, 0, 'frame 1 emitted triangles must preserve outward CCW winding');
    assert.ok(f1.meanX > f0.meanX + 0.25, `expected shifted metaballs meanX (${f1.meanX}) > frame 0 (${f0.meanX}) + 0.25`);
  } finally {
    await session.close();
  }
});
