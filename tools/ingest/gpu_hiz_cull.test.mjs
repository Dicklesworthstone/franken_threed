import assert from "node:assert/strict";
import { test } from "node:test";
import {
  CULL_FLAG_OCCLUSION_TEST,
  CULL_FLAG_VISIBLE,
  DRAW_INDEXED_INDIRECT_BYTES,
  GPU_CULL_OBJECT_BYTES,
  GPU_INDIRECT_CULL_WGSL,
  SPD_HIZ_PYRAMID_WGSL,
  packCullUniforms,
  packGpuCullObjects,
} from "./gpu_hiz_cull.mjs";
import { launchChromeWebGpuSession } from "../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs";

// Column-major perspective looking down -Z (WebGPU [0, 1] depth, near=1, far=100, fov=90 deg, aspect=1)
function makeWebGpuPerspective(near = 1.0, far = 100.0) {
  const f = 1.0; // cot(45 deg)
  const nf = far / (near - far);
  return new Float32Array([
    f, 0, 0, 0,
    0, f, 0, 0,
    0, 0, nf, -1,
    0, 0, near * nf, 0,
  ]);
}

test("packGpuCullObjects produces exact 64-byte ABI matching Rust f3d-gpu::GpuCullObject", () => {
  const buf = packGpuCullObjects([
    {
      boundSphere: [1, 2, -5, 1.5],
      indexCount: 36,
      firstIndex: 12,
      baseVertex: -4,
      bucketId: 2,
      objectSlot: 9,
      materialId: 3,
      flags: CULL_FLAG_VISIBLE | CULL_FLAG_OCCLUSION_TEST,
      lodThreshold: 0.25,
      aabbHalfExtents: [1, 1, 1],
      instanceCount: 5,
    },
  ]);
  assert.equal(buf.byteLength, GPU_CULL_OBJECT_BYTES);
  const dv = new DataView(buf);
  assert.equal(dv.getFloat32(0, true), 1);
  assert.equal(dv.getFloat32(12, true), 1.5);
  assert.equal(dv.getUint32(16, true), 36);
  assert.equal(dv.getUint32(20, true), 12);
  assert.equal(dv.getInt32(24, true), -4);
  assert.equal(dv.getUint32(28, true), 2);
  assert.equal(dv.getUint32(32, true), 9);
  assert.equal(dv.getUint32(36, true), 3);
  assert.equal(dv.getFloat32(60, true), 5);
});

test("SPD Hi-Z pyramid and 2-pass frustum + occlusion indirect culler execute on real hardware WebGPU", async () => {
  const session = await launchChromeWebGpuSession();
  try {
    // 1. Validate WGSL compilation + compute pipeline creation
    const val = await session.verifyWgslModules([
      { name: "spd_hiz_pyramid", code: SPD_HIZ_PYRAMID_WGSL, computeEntryPoints: ["main"] },
      { name: "gpu_indirect_cull", code: GPU_INDIRECT_CULL_WGSL, computeEntryPoints: ["main"] },
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    // 2. Execute SPD Hi-Z 16x16 -> 8x8 -> 4x4 -> 2x2 AND 2-pass indirect cull on real GPU!
    const viewProj = Array.from(makeWebGpuPerspective(1.0, 100.0));
    const objects = [
      // 0: Open visible box in front of camera at z=-5 (ndc.z ~= 0.808), no occluder in front
      { boundSphere: [-3.0, 0.0, -5.0, 0.5], aabbHalfExtents: [0.5, 0.5, 0.5], indexCount: 36, firstIndex: 0, baseVertex: 0, objectSlot: 0, instanceCount: 3 },
      // 1: Frustum-culled box behind camera at z=+10
      { boundSphere: [0.0, 0.0, 10.0, 0.5], aabbHalfExtents: [0.5, 0.5, 0.5], indexCount: 36, firstIndex: 36, baseVertex: 24, objectSlot: 1, instanceCount: 1 },
      // 2: Frustum-culled box far outside right plane (+50, 0, -5)
      { boundSphere: [50.0, 0.0, -5.0, 0.5], aabbHalfExtents: [0.5, 0.5, 0.5], indexCount: 36, firstIndex: 72, baseVertex: 48, objectSlot: 2, instanceCount: 1 },
      // 3: Hi-Z occluded box centered at (0, 0, -20) (ndc.z ~= 0.959) behind an occluder wall at depth=0.50!
      { boundSphere: [0.0, 0.0, -20.0, 0.5], aabbHalfExtents: [0.5, 0.5, 0.5], indexCount: 60, firstIndex: 108, baseVertex: 72, objectSlot: 3, instanceCount: 2 },
    ];
    const objBytes = Array.from(new Uint8Array(packGpuCullObjects(objects)));
    const pass1Uniforms = Array.from(
      new Uint8Array(
        packCullUniforms({
          viewProj,
          hizWidth: 8,
          hizHeight: 8,
          hizMipCount: 3,
          objectCount: objects.length,
          passIndex: 0,
          reversedZ: false,
          enableOcclusion: true,
        }),
      ),
    );
    const pass2Uniforms = Array.from(
      new Uint8Array(
        packCullUniforms({
          viewProj,
          hizWidth: 8,
          hizHeight: 8,
          hizMipCount: 3,
          objectCount: objects.length,
          passIndex: 1,
          reversedZ: false,
          enableOcclusion: true,
        }),
      ),
    );

    // 16x16 depth buffer: right/center region (x>=6..10, y>=6..10) has near occluder wall at depth 0.50,
    // everywhere else is far plane 1.0 (open sky).
    const mip0 = new Array(16 * 16).fill(1.0);
    for (let y = 4; y < 12; y++) {
      for (let x = 4; x < 12; x++) {
        mip0[y * 16 + x] = 0.50;
      }
    }
    // Pass 2 disocclusion scenario: occluder wall moves away -> depth buffer becomes open (1.0)!
    const mip0Open = new Array(16 * 16).fill(1.0);

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const spdPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.spdWgsl }), entryPoint: 'main' },
        });
        const cullPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.cullWgsl }), entryPoint: 'main' },
        });

        // --- Test SPD Hi-Z 16x16 -> 8x8 -> 4x4 -> 2x2 ---
        const spdUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(spdUniform, 0, new Uint32Array([16, 16, 0, 0]));
        const m0Buf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const m1Buf = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const m2Buf = device.createBuffer({ size: 16 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const m3Buf = device.createBuffer({ size: 4 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        device.queue.writeBuffer(m0Buf, 0, new Float32Array(p.mip0));

        const spdBg = device.createBindGroup({
          layout: spdPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: spdUniform } },
            { binding: 1, resource: { buffer: m0Buf } },
            { binding: 2, resource: { buffer: m1Buf } },
            { binding: 3, resource: { buffer: m2Buf } },
            { binding: 4, resource: { buffer: m3Buf } },
          ],
        });

        // --- Pass 1 Cull against m1Buf (8x8 Hi-Z with wall at center=0.50) ---
        const cullUniform = device.createBuffer({ size: p.pass1Uniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(cullUniform, 0, new Uint8Array(p.pass1Uniforms));
        const objBuf = device.createBuffer({ size: p.objBytes.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(objBuf, 0, new Uint8Array(p.objBytes));
        const indirectBuf = device.createBuffer({ size: 4 * 20, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const occFlagsBuf = device.createBuffer({ size: 4 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        const statsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(occFlagsBuf, 0, new Uint32Array(4));
        device.queue.writeBuffer(statsBuf, 0, new Uint32Array(4));

        const cullBg = device.createBindGroup({
          layout: cullPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: cullUniform } },
            { binding: 1, resource: { buffer: objBuf } },
            { binding: 2, resource: { buffer: m1Buf } },
            { binding: 3, resource: { buffer: indirectBuf } },
            { binding: 4, resource: { buffer: occFlagsBuf } },
            { binding: 5, resource: { buffer: statsBuf } },
          ],
        });

        const readM1 = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readM3 = device.createBuffer({ size: 4 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readInd1 = device.createBuffer({ size: 4 * 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readStats1 = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        let enc = device.createCommandEncoder();
        let pass = enc.beginComputePass();
        pass.setPipeline(spdPipe); pass.setBindGroup(0, spdBg); pass.dispatchWorkgroups(1, 1, 1); pass.end();
        pass = enc.beginComputePass();
        pass.setPipeline(cullPipe); pass.setBindGroup(0, cullBg); pass.dispatchWorkgroups(1, 1, 1); pass.end();
        enc.copyBufferToBuffer(m1Buf, 0, readM1, 0, 64 * 4);
        enc.copyBufferToBuffer(m3Buf, 0, readM3, 0, 4 * 4);
        enc.copyBufferToBuffer(indirectBuf, 0, readInd1, 0, 4 * 20);
        enc.copyBufferToBuffer(statsBuf, 0, readStats1, 0, 16);
        device.queue.submit([enc.finish()]);

        await Promise.all([
          readM1.mapAsync(GPUMapMode.READ),
          readM3.mapAsync(GPUMapMode.READ),
          readInd1.mapAsync(GPUMapMode.READ),
          readStats1.mapAsync(GPUMapMode.READ),
        ]);
        const m1Vals = Array.from(new Float32Array(readM1.getMappedRange()));
        const m3Vals = Array.from(new Float32Array(readM3.getMappedRange()));
        const ind1 = Array.from(new Uint32Array(readInd1.getMappedRange()));
        const stats1 = Array.from(new Uint32Array(readStats1.getMappedRange()));
        readM1.unmap(); readM3.unmap(); readInd1.unmap(); readStats1.unmap();

        // --- Pass 2 Disocclusion Recovery: wall moves away (mip0 = all 1.0) ---
        device.queue.writeBuffer(m0Buf, 0, new Float32Array(p.mip0Open));
        device.queue.writeBuffer(cullUniform, 0, new Uint8Array(p.pass2Uniforms));
        const readInd2 = device.createBuffer({ size: 4 * 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readStats2 = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc = device.createCommandEncoder();
        pass = enc.beginComputePass();
        pass.setPipeline(spdPipe); pass.setBindGroup(0, spdBg); pass.dispatchWorkgroups(1, 1, 1); pass.end();
        pass = enc.beginComputePass();
        pass.setPipeline(cullPipe); pass.setBindGroup(0, cullBg); pass.dispatchWorkgroups(1, 1, 1); pass.end();
        enc.copyBufferToBuffer(indirectBuf, 0, readInd2, 0, 4 * 20);
        enc.copyBufferToBuffer(statsBuf, 0, readStats2, 0, 16);
        device.queue.submit([enc.finish()]);
        await Promise.all([readInd2.mapAsync(GPUMapMode.READ), readStats2.mapAsync(GPUMapMode.READ)]);
        const ind2 = Array.from(new Uint32Array(readInd2.getMappedRange()));
        const stats2 = Array.from(new Uint32Array(readStats2.getMappedRange()));
        readInd2.unmap(); readStats2.unmap();

        for (const b of [spdUniform, m0Buf, m1Buf, m2Buf, m3Buf, cullUniform, objBuf, indirectBuf, occFlagsBuf, statsBuf, readM1, readM3, readInd1, readStats1, readInd2, readStats2]) b.destroy();
        return { m1Center: m1Vals[4 * 8 + 4], m1Corner: m1Vals[0], m3Vals, ind1, stats1, ind2, stats2 };
      }`,
      {
        spdWgsl: SPD_HIZ_PYRAMID_WGSL,
        cullWgsl: GPU_INDIRECT_CULL_WGSL,
        mip0,
        mip0Open,
        objBytes,
        pass1Uniforms,
        pass2Uniforms,
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const { m1Center, m1Corner, m3Vals, ind1, stats1, ind2, stats2 } = gpuRes.result;
    // SPD Hi-Z checks: center inside wall = 0.50, outer sky corner = 1.0, mip3 conservative max = 1.0
    assert.equal(m1Center, 0.5);
    assert.equal(m1Corner, 1.0);
    assert.deepEqual(m3Vals, [1.0, 1.0, 1.0, 1.0]);

    // Pass 1 DrawIndexedIndirectArgs instance_count (word 1 of each 5-u32 entry):
    // obj 0 (visible) -> 3 instances
    // obj 1 (behind camera) -> 0
    // obj 2 (right of frustum) -> 0
    // obj 3 (behind occluder wall) -> 0
    assert.equal(ind1[0 * 5 + 1], 3);
    assert.equal(ind1[1 * 5 + 1], 0);
    assert.equal(ind1[2 * 5 + 1], 0);
    assert.equal(ind1[3 * 5 + 1], 0);
    // stats1 = [visible=1, frustum_culled=2, hiz_culled=1, disoccluded_recovered=0]
    assert.deepEqual(stats1, [1, 2, 1, 0]);

    // Pass 2 disocclusion recovery: wall moved -> obj 3 recovered with instance_count=2!
    assert.equal(ind2[3 * 5 + 1], 2);
    assert.equal(stats2[3], 1, "Pass 2 must recover disoccluded object");
    assert.equal(DRAW_INDEXED_INDIRECT_BYTES, 20);
  } finally {
    await session.close();
  }
});
