import assert from "node:assert/strict";
import { test } from "node:test";
import {
  CLUSTER_ASSIGN_LIGHTS_WGSL,
  CLUSTER_BUILD_AABB_WGSL,
  CLUSTER_DEFAULT_DIMS,
  CLUSTER_GPU_LIGHT_BYTES,
  ShadowAtlasCache,
  packClusterUniforms,
  packClusteredLights,
} from "./gpu_clustered_lighting.mjs";
import { launchChromeWebGpuSession } from "../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs";
import { BULB_SPECULAR_WGSL } from "./animation_render.mjs";

test("enhanced GGX bulb moves toward the reflection ray and normalizes the enlarged lobe", async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const result = await session.runGpuScript(`async ({device}, code) => {
      const pipeline = await device.createComputePipelineAsync({layout: "auto",
        compute: {module: device.createShaderModule({code}), entryPoint: "main"}});
      const output = device.createBuffer({size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
      const read = device.createBuffer({size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
        entries: [{binding: 0, resource: {buffer: output}}]}));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, read, 0, 64);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const values = Array.from(new Float32Array(read.getMappedRange()));
      read.unmap(); read.destroy(); output.destroy();
      return values;
    }`, BULB_SPECULAR_WGSL + `
      @group(0) @binding(0) var<storage, read_write> sample_lobes: array<vec4f>;
      @compute @workgroup_size(1) fn main() {
        let center = vec3f(0.6, 0.0, 0.8);
        let ray = vec3f(0.0, 0.0, 1.0);
        sample_lobes[0] = f3d_bulb(center, ray, 0.0, 0.2);
        sample_lobes[1] = f3d_bulb(center, ray, 0.2, 0.2);
        sample_lobes[2] = f3d_bulb(center, ray, 0.7, 0.2);
        sample_lobes[3] = f3d_bulb(ray, ray, 3.0, 0.9);
      }`);
    assert.equal(result.ok, true, result.thrown);
    assert.deepEqual(result.gpuErrors, []);
    const samples = result.result;
    for (const [i, expectedX, alpha, widened] of [[0, .6, .2, .2], [1, 1 / Math.sqrt(5), .2, .3],
      [2, 0, .2, .55], [3, 0, .9, 1]]) {
      const [x, y, z, weight] = samples.slice(i * 4, i * 4 + 4);
      assert.ok(Math.abs(x - expectedX) < 1e-6 && y === 0 && z > 0);
      assert.ok(Math.abs(Math.hypot(x, y, z) - 1) < 1e-6);
      assert.ok(Math.abs(weight * widened ** 2 - alpha ** 2) < 1e-6);
    }
  } finally { await session.close(); }
});

test("ShadowAtlasCache skips static shadow rasterization on clean frames and invalidates on version change", () => {
  const cache = new ShadowAtlasCache({ atlasSize: 2048, tileSize: 512 });
  assert.equal(cache.maxTiles, 16);

  // Frame 1: cold miss -> render static + dynamic
  const f1 = cache.planFrame([
    { lightId: "sun", lightVersion: 1, staticCasterVersion: 1, dynamicCasterCount: 2 },
    { lightId: "lamp", lightVersion: 1, staticCasterVersion: 1, dynamicCasterCount: 0 },
  ]);
  assert.equal(f1[0].renderStatic, true);
  assert.equal(f1[0].renderDynamic, true);
  assert.equal(f1[1].renderStatic, true);
  assert.equal(f1[1].renderDynamic, false);

  // Frame 2: nothing static moved -> 100% static cache hits!
  const f2 = cache.planFrame([
    { lightId: "sun", lightVersion: 1, staticCasterVersion: 1, dynamicCasterCount: 2 },
    { lightId: "lamp", lightVersion: 1, staticCasterVersion: 1, dynamicCasterCount: 0 },
  ]);
  assert.equal(f2[0].renderStatic, false);
  assert.equal(f2[0].copyStaticCacheToDynamic, true);
  assert.equal(f2[0].renderDynamic, true);
  assert.equal(f2[1].renderStatic, false);
  assert.equal(f2[1].renderDynamic, false);
  assert.equal(cache.stats.staticHits, 2);

  // Frame 3: lamp light moves -> only lamp static tile invalidates!
  // AND sun's 2 dynamic casters departed (2 -> 0) -> MUST emit ONE static-cache copy to clear ghost shadow!
  const f3 = cache.planFrame([
    { lightId: "sun", lightVersion: 1, staticCasterVersion: 1, dynamicCasterCount: 0 },
    { lightId: "lamp", lightVersion: 2, staticCasterVersion: 1, dynamicCasterCount: 0 },
  ]);
  assert.equal(f3[0].renderStatic, false);
  assert.equal(f3[0].copyStaticCacheToDynamic, true, "departed dynamic casters must clear sun tile from static cache");
  assert.equal(f3[1].renderStatic, true);

  // Frame 4: sun stays at 0 dynamic casters -> now truly idle (zero redundant copy!)
  const f4 = cache.planFrame([
    { lightId: "sun", lightVersion: 1, staticCasterVersion: 1, dynamicCasterCount: 0 },
    { lightId: "lamp", lightVersion: 2, staticCasterVersion: 1, dynamicCasterCount: 0 },
  ]);
  assert.equal(f4[0].copyStaticCacheToDynamic, false);
  assert.equal(f4[1].renderStatic, false);
});

test("3D Clustered Forward+ builds 3,456 cluster AABBs, assigns 1,024 lights, and spills overflow with zero dropped lights on real hardware WebGPU", async () => {
  const session = await launchChromeWebGpuSession();
  try {
    // 1. Validate both compute pipelines compile cleanly
    const val = await session.verifyWgslModules([
      { name: "cluster_build_aabb", code: CLUSTER_BUILD_AABB_WGSL, computeEntryPoints: ["main"] },
      { name: "cluster_assign_lights", code: CLUSTER_ASSIGN_LIGHTS_WGSL, computeEntryPoints: ["main"] },
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    // 2. Stress test with 1,024 punctual lights in front of camera!
    //    - 940 scattered lights across frustum
    //    - 84 clustered lights all overlapping the center point (0, 0, -5) with maxLightsPerCluster=32
    //      -> MUST trigger exact overflow spill so ZERO lights are silently dropped!
    const totalClusters = CLUSTER_DEFAULT_DIMS.x * CLUSTER_DEFAULT_DIMS.y * CLUSTER_DEFAULT_DIMS.z; // 3456
    const lights = [];
    for (let i = 0; i < 940; i++) {
      const angle = i * 2.39996;
      const dist = 2.0 + (i % 45) * 1.5;
      const spread = dist * 0.45;
      lights.push({
        viewPosition: [Math.cos(angle) * spread, Math.sin(angle) * spread * 0.6, -dist],
        range: 3.0,
        color: [1, 0.9, 0.8],
        intensity: 2.0,
        type: i % 5 === 0 ? "spot" : "point",
      });
    }
    for (let i = 0; i < 84; i++) {
      lights.push({
        viewPosition: [0.0, 0.0, -5.0],
        range: 2.5,
        color: [0.2, 0.6, 1.0],
        intensity: 1.5,
        type: "point",
      });
    }
    assert.equal(lights.length, 1024);

    const lightBytes = Array.from(new Uint8Array(packClusteredLights(lights)));
    assert.equal(lightBytes.length, 1024 * CLUSTER_GPU_LIGHT_BYTES);
    const maxPerCluster = 32;
    const maxTotalIndices = totalClusters * maxPerCluster;
    const uniformBytes = Array.from(
      new Uint8Array(
        packClusterUniforms({
          width: 1920,
          height: 1080,
          fovYRadians: Math.PI / 3,
          near: 0.1,
          far: 100.0,
          lightCount: 1024,
          maxLightsPerCluster: maxPerCluster,
          maxTotalIndices,
          maxOverflowLights: 1024,
        }),
      ),
    );

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const buildPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.buildWgsl }), entryPoint: 'main' },
        });
        const assignPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.assignWgsl }), entryPoint: 'main' },
        });

        const uBuf = device.createBuffer({ size: p.uniformBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uBuf, 0, new Uint8Array(p.uniformBytes));

        const aabbBuf = device.createBuffer({ size: p.totalClusters * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const lightsBuf = device.createBuffer({ size: p.lightBytes.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(lightsBuf, 0, new Uint8Array(p.lightBytes));

        const headersBuf = device.createBuffer({ size: p.totalClusters * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const indicesBuf = device.createBuffer({ size: p.maxTotalIndices * 4, usage: GPUBufferUsage.STORAGE });
        const overflowBitmapBuf = device.createBuffer({ size: 32 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(overflowBitmapBuf, 0, new Uint32Array(32));
        const countersBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(countersBuf, 0, new Uint32Array(4));

        const buildBg = device.createBindGroup({
          layout: buildPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: aabbBuf } },
          ],
        });
        const assignBg = device.createBindGroup({
          layout: assignPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: aabbBuf } },
            { binding: 2, resource: { buffer: lightsBuf } },
            { binding: 3, resource: { buffer: headersBuf } },
            { binding: 4, resource: { buffer: indicesBuf } },
            { binding: 5, resource: { buffer: overflowBitmapBuf } },
            { binding: 6, resource: { buffer: countersBuf } },
          ],
        });

        const readCounters = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readOverflow = device.createBuffer({ size: 32 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readAabb0 = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const groups = Math.ceil(p.totalClusters / 64);
        const enc = device.createCommandEncoder();
        let pass = enc.beginComputePass();
        pass.setPipeline(buildPipe); pass.setBindGroup(0, buildBg); pass.dispatchWorkgroups(groups, 1, 1); pass.end();
        pass = enc.beginComputePass();
        pass.setPipeline(assignPipe); pass.setBindGroup(0, assignBg); pass.dispatchWorkgroups(groups, 1, 1); pass.end();
        enc.copyBufferToBuffer(countersBuf, 0, readCounters, 0, 16);
        enc.copyBufferToBuffer(overflowBitmapBuf, 0, readOverflow, 0, 32 * 4);
        enc.copyBufferToBuffer(aabbBuf, 0, readAabb0, 0, 32);
        device.queue.submit([enc.finish()]);

        await Promise.all([
          readCounters.mapAsync(GPUMapMode.READ),
          readOverflow.mapAsync(GPUMapMode.READ),
          readAabb0.mapAsync(GPUMapMode.READ),
        ]);
        const counters = Array.from(new Uint32Array(readCounters.getMappedRange()));
        const overflowBitmap = Array.from(new Uint32Array(readOverflow.getMappedRange()));
        const aabb0 = Array.from(new Float32Array(readAabb0.getMappedRange()));
        readCounters.unmap(); readOverflow.unmap(); readAabb0.unmap();

        let bitmapBits = 0;
        for (const word of overflowBitmap) {
          let w = word >>> 0;
          while (w) { bitmapBits += w & 1; w >>>= 1; }
        }
        for (const b of [uBuf, aabbBuf, lightsBuf, headersBuf, indicesBuf, overflowBitmapBuf, countersBuf, readCounters, readOverflow, readAabb0]) b.destroy();
        return { counters, bitmapBits, aabb0 };
      }`,
      {
        buildWgsl: CLUSTER_BUILD_AABB_WGSL,
        assignWgsl: CLUSTER_ASSIGN_LIGHTS_WGSL,
        totalClusters,
        maxTotalIndices,
        uniformBytes,
        lightBytes,
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const { counters, bitmapBits, aabb0 } = gpuRes.result;
    // aabb0 spans negative Z near slice: min.z < max.z <= -0.1
    assert.ok(aabb0[2] < aabb0[6] && aabb0[6] <= -0.099, `Unexpected cluster 0 Z range: ${JSON.stringify(aabb0)}`);
    // counters = [globalCursor, overflowCount, overflowClusters, totalAssignments]
    assert.ok(counters[3] > 5000, `Expected thousands of cluster-light assignments across 1,024 lights, got ${counters[3]}`);
    assert.ok(
      counters[1] >= 52 && counters[1] === bitmapBits,
      `Expected >=52 overflowed lights captured exactly in overflow bitmap (84 overlapping - 32 maxPerCluster), got count=${counters[1]} bits=${bitmapBits}`,
    );
    assert.ok(counters[2] >= 1, `Expected at least 1 cluster flagged overflowed, got ${counters[2]}`);
  } finally {
    await session.close();
  }
});
