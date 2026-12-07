import assert from "node:assert/strict";
import { test } from "node:test";
import {
  SCREEN_SPACE_CONTACT_SHADOWS_WGSL,
  XEGTAO_DENOISE_WGSL,
  XEGTAO_DEPTH_PREFILTER_WGSL,
  XEGTAO_MAIN_WGSL,
  XEGTAO_UNIFORM_BYTES,
  packXeGtaoUniforms,
} from "./gpu_xegtao.mjs";
import { launchChromeWebGpuSession } from "../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs";

test("packXeGtaoUniforms encodes exact 80-byte ABI with reversed-Z and normalized light dir", () => {
  const buf = packXeGtaoUniforms({
    width: 128,
    height: 64,
    slices: 4,
    stepsPerSlice: 3,
    reversedZ: true,
    orthographic: false,
    lightViewDir: [3, 4, 0],
    frameIndex: 7,
  });
  assert.equal(buf.byteLength, XEGTAO_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  assert.equal(f32[0], 128);
  assert.equal(f32[1], 64);
  assert.equal(u32[12], 4);
  assert.equal(u32[13], 3);
  assert.equal(u32[14], 1); // reversedZ bit
  assert.equal(u32[15], 7);
  assert.ok(Math.abs(f32[16] - 0.6) < 1e-6);
  assert.ok(Math.abs(f32[17] - 0.8) < 1e-6);
});

test("XeGTAO + bilateral denoise + screen-space contact shadows compile and execute on real hardware WebGPU", async () => {
  const session = await launchChromeWebGpuSession();
  try {
    // 1. Validate all 4 WGSL shaders compile to compute pipelines with 0 errors
    const validation = await session.verifyWgslModules([
      { name: "xegtao_prefilter", code: XEGTAO_DEPTH_PREFILTER_WGSL, computeEntryPoints: ["main"] },
      { name: "xegtao_main", code: XEGTAO_MAIN_WGSL, computeEntryPoints: ["main"] },
      { name: "xegtao_denoise", code: XEGTAO_DENOISE_WGSL, computeEntryPoints: ["main"] },
      { name: "contact_shadows", code: SCREEN_SPACE_CONTACT_SHADOWS_WGSL, computeEntryPoints: ["main"] },
    ]);
    assert.equal(validation.ok, true, `Validation error: ${JSON.stringify(validation)}`);
    for (const mod of validation.result) {
      assert.equal(mod.ok, true, `Shader ${mod.name} failed: ${JSON.stringify(mod)}`);
    }

    // 2. Execute real XeGTAO + denoise + contact shadows on synthetic depth:
    //    (A) Flat plane at z=5.0 -> visibility near 1.0
    //    (B) Deep concave V-corner pit centered at (16,16) -> visibility strictly < flat plane!
    //    (C) Raised occluder wall along +X light direction -> contact shadow < 1.0 behind wall!
    const W = 32, H = 32;
    const uniformBytes = Array.from(
      new Uint8Array(
        packXeGtaoUniforms({
          width: W,
          height: H,
          fovYRadians: Math.PI / 3,
          near: 0.1,
          far: 50.0,
          radius: 1.5,
          slices: 4,
          stepsPerSlice: 4,
          finalValuePower: 1.5,
          lightViewDir: [1.0, 0.0, 0.25],
          contactShadowLength: 0.8,
          contactShadowThickness: 0.6,
        }),
      ),
    );

    const flatDepth = new Array(W * H).fill(5.0);
    const cornerDepth = new Array(W * H).fill(5.0);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        // Concave pit: center is at z=5.0, surrounding bowl rises smoothly toward camera (z=3.8)
        const dx = (x - 16) / 6.0;
        const dy = (y - 16) / 6.0;
        const r = Math.min(1.0, Math.hypot(dx, dy));
        cornerDepth[y * W + x] = 5.0 - 1.2 * r;
      }
    }
    const wallDepth = new Array(W * H).fill(5.0);
    for (let y = 8; y < 24; y++) {
      for (let x = 18; x <= 21; x++) {
        wallDepth[y * W + x] = 4.6; // Raised occluder wall blocking +X light from pixel (15, 16)
      }
    }

    const gpuExec = await session.runGpuScript(
      `async ({ device }, payload) => {
        const { W, H, uniformBytes, flatDepth, cornerDepth, wallDepth, mainWgsl, denoiseWgsl, contactWgsl } = payload;
        const count = W * H;
        const mainPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: mainWgsl }), entryPoint: 'main' },
        });
        const denoisePipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: denoiseWgsl }), entryPoint: 'main' },
        });
        const contactPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: contactWgsl }), entryPoint: 'main' },
        });

        const uBuf = device.createBuffer({ size: uniformBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uBuf, 0, new Uint8Array(uniformBytes));

        async function runGtao(depthArr) {
          const dBuf = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const rawOut = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          const denOut = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          const readBuf = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          device.queue.writeBuffer(dBuf, 0, new Float32Array(depthArr));

          const bgMain = device.createBindGroup({
            layout: mainPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: dBuf } },
              { binding: 2, resource: { buffer: rawOut } },
            ],
          });
          const bgDen = device.createBindGroup({
            layout: denoisePipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: dBuf } },
              { binding: 2, resource: { buffer: rawOut } },
              { binding: 3, resource: { buffer: denOut } },
            ],
          });

          const enc = device.createCommandEncoder();
          const p1 = enc.beginComputePass();
          p1.setPipeline(mainPipe); p1.setBindGroup(0, bgMain); p1.dispatchWorkgroups(W / 8, H / 8, 1); p1.end();
          const p2 = enc.beginComputePass();
          p2.setPipeline(denoisePipe); p2.setBindGroup(0, bgDen); p2.dispatchWorkgroups(W / 8, H / 8, 1); p2.end();
          enc.copyBufferToBuffer(denOut, 0, readBuf, 0, count * 16);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const out = Array.from(new Float32Array(readBuf.getMappedRange()));
          readBuf.unmap();
          dBuf.destroy(); rawOut.destroy(); denOut.destroy(); readBuf.destroy();
          const cIdx = (16 * W + 16) * 4;
          return { bent: [out[cIdx], out[cIdx + 1], out[cIdx + 2]], ao: out[cIdx + 3] };
        }

        async function runContact(depthArr) {
          const dBuf = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const cOut = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          const readBuf = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          device.queue.writeBuffer(dBuf, 0, new Float32Array(depthArr));
          const bg = device.createBindGroup({
            layout: contactPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: dBuf } },
              { binding: 2, resource: { buffer: cOut } },
            ],
          });
          const enc = device.createCommandEncoder();
          const p = enc.beginComputePass();
          p.setPipeline(contactPipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(W / 8, H / 8, 1); p.end();
          enc.copyBufferToBuffer(cOut, 0, readBuf, 0, count * 4);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const vals = Array.from(new Float32Array(readBuf.getMappedRange()));
          readBuf.unmap();
          dBuf.destroy(); cOut.destroy(); readBuf.destroy();
          return { shadowBehindWall: vals[16 * W + 15], litOpen: vals[16 * W + 26] };
        }

        const flat = await runGtao(flatDepth);
        const corner = await runGtao(cornerDepth);
        const contact = await runContact(wallDepth);
        uBuf.destroy();
        return { flat, corner, contact };
      }`,
      {
        W,
        H,
        uniformBytes,
        flatDepth,
        cornerDepth,
        wallDepth,
        mainWgsl: XEGTAO_MAIN_WGSL,
        denoiseWgsl: XEGTAO_DENOISE_WGSL,
        contactWgsl: SCREEN_SPACE_CONTACT_SHADOWS_WGSL,
      },
    );

    assert.equal(gpuExec.ok, true, `GPU execution failed: ${JSON.stringify(gpuExec)}`);
    const { flat, corner, contact } = gpuExec.result;
    assert.ok(flat.ao > 0.9, `Flat plane should be nearly unoccluded, got ${flat.ao}`);
    assert.ok(
      corner.ao < flat.ao - 0.15,
      `Concave pit visibility (${corner.ao}) must be significantly darker than flat plane (${flat.ao})`,
    );
    const bentNormLen = Math.hypot(...corner.bent);
    assert.ok(Math.abs(bentNormLen - 1.0) < 1e-3, `Bent normal must be unit length, got ${bentNormLen}`);
    assert.ok(
      contact.shadowBehindWall < 0.5 && contact.litOpen > 0.95,
      `Contact shadow must darken receiver behind occluder wall (${contact.shadowBehindWall}) while keeping open region lit (${contact.litOpen})`,
    );
  } finally {
    await session.close();
  }
});
