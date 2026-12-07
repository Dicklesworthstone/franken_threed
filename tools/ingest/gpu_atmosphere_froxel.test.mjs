import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ATMOSPHERE_VISUAL_PRESET_POLICY,
  ATMOSPHERE_TRANSMITTANCE_LUT_WGSL,
  ATMOSPHERE_SKY_VIEW_LUT_WGSL,
  FROXEL_SCATTER_MARCH_WGSL,
  packAtmosphereUniforms,
  packFroxelUniforms,
} from './gpu_atmosphere_froxel.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('Hillaire Sky Atmosphere LUTs + 3D Froxel Volumetric Fog verify physical Rayleigh/Mie scattering & monotonic Beer-Lambert transmittance on real Apple Metal-3 GPU', async () => {
  assert.equal(ATMOSPHERE_VISUAL_PRESET_POLICY.isParity, false);
  assert.equal(ATMOSPHERE_VISUAL_PRESET_POLICY.allowParityBenchmarkClaim, false);

  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'atmosphere_transmittance_lut', code: ATMOSPHERE_TRANSMITTANCE_LUT_WGSL, computeEntryPoints: ['main']},
      {name: 'atmosphere_sky_view_lut', code: ATMOSPHERE_SKY_VIEW_LUT_WGSL, computeEntryPoints: ['main']},
      {name: 'froxel_scatter_march', code: FROXEL_SCATTER_MARCH_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const TW = 64, TH = 32, SW = 64, SH = 32;
    const GX = 16, GY = 8, GZ = 24;
    const dayUniforms = Array.from(
      new Uint8Array(
        packAtmosphereUniforms({
          transWidth: TW,
          transHeight: TH,
          skyWidth: SW,
          skyHeight: SH,
          sunDirection: [0.0, 0.75, -0.66], // high midday sun
          sunIntensity: 20.0,
        }),
      ),
    );
    const sunsetUniforms = Array.from(
      new Uint8Array(
        packAtmosphereUniforms({
          transWidth: TW,
          transHeight: TH,
          skyWidth: SW,
          skyHeight: SH,
          sunDirection: [0.0, 0.04, -0.999], // golden-hour low sun along -Z (azimuth=0)
          sunIntensity: 20.0,
        }),
      ),
    );
    const froxelUniforms = Array.from(
      new Uint8Array(
        packFroxelUniforms({
          gridX: GX,
          gridY: GY,
          gridZ: GZ,
          near: 0.5,
          far: 100.0,
          baseDensity: 0.03,
          heightFalloff: 0.02,
          anisotropy: 0.7,
          sunDirection: [0.6, 0.1, -0.8], // sun on right side of view frustum
        }),
      ),
    );

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const transPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.transWgsl }), entryPoint: 'main' },
        });
        const skyPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.skyWgsl }), entryPoint: 'main' },
        });
        const froxelPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.froxelWgsl }), entryPoint: 'main' },
        });

        async function runSky(uniformBytes) {
          const uB = device.createBuffer({ size: uniformBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(uB, 0, new Uint8Array(uniformBytes));
          const tBytes = p.TW * p.TH * 16;
          const sBytes = p.SW * p.SH * 16;
          const tB = device.createBuffer({ size: tBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          const sB = device.createBuffer({ size: sBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
          const rtB = device.createBuffer({ size: tBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const rsB = device.createBuffer({ size: sBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

          const tBg = device.createBindGroup({
            layout: transPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uB } },
              { binding: 1, resource: { buffer: tB } },
            ],
          });
          const sBg = device.createBindGroup({
            layout: skyPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uB } },
              { binding: 1, resource: { buffer: tB } },
              { binding: 2, resource: { buffer: sB } },
            ],
          });
          const enc = device.createCommandEncoder();
          let pass = enc.beginComputePass();
          pass.setPipeline(transPipe); pass.setBindGroup(0, tBg); pass.dispatchWorkgroups(p.TW / 8, p.TH / 8, 1); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(skyPipe); pass.setBindGroup(0, sBg); pass.dispatchWorkgroups(p.SW / 8, p.SH / 8, 1); pass.end();
          enc.copyBufferToBuffer(tB, 0, rtB, 0, tBytes);
          enc.copyBufferToBuffer(sB, 0, rsB, 0, sBytes);
          device.queue.submit([enc.finish()]);
          await Promise.all([rtB.mapAsync(GPUMapMode.READ), rsB.mapAsync(GPUMapMode.READ)]);
          const trans = Array.from(new Float32Array(rtB.getMappedRange()));
          const sky = Array.from(new Float32Array(rsB.getMappedRange()));
          rtB.unmap(); rsB.unmap();
          for (const b of [uB, tB, sB, rtB, rsB]) b.destroy();
          return { trans, sky };
        }

        const day = await runSky(p.dayUniforms);
        const sunset = await runSky(p.sunsetUniforms);

        // Run 3D Froxel Volumetric Fog
        const fU = device.createBuffer({ size: p.froxelUniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(fU, 0, new Uint8Array(p.froxelUniforms));
        const fBytes = p.GX * p.GY * p.GZ * 16;
        const fB = device.createBuffer({ size: fBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const rfB = device.createBuffer({ size: fBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const fBg = device.createBindGroup({
          layout: froxelPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: fU } },
            { binding: 1, resource: { buffer: fB } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(froxelPipe); pass.setBindGroup(0, fBg); pass.dispatchWorkgroups(p.GX / 8, p.GY / 8, 1); pass.end();
        enc.copyBufferToBuffer(fB, 0, rfB, 0, fBytes);
        device.queue.submit([enc.finish()]);
        await rfB.mapAsync(GPUMapMode.READ);
        const froxels = Array.from(new Float32Array(rfB.getMappedRange()));
        rfB.unmap();
        for (const b of [fU, fB, rfB]) b.destroy();

        return { day, sunset, froxels };
      }`,
      {
        TW, TH, SW, SH, GX, GY, GZ,
        transWgsl: ATMOSPHERE_TRANSMITTANCE_LUT_WGSL,
        skyWgsl: ATMOSPHERE_SKY_VIEW_LUT_WGSL,
        froxelWgsl: FROXEL_SCATTER_MARCH_WGSL,
        dayUniforms,
        sunsetUniforms,
        froxelUniforms,
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {day, sunset, froxels} = gpuRes.result;

    // 1. Transmittance LUT physics at sea level (y=0):
    //    zenith (x=TW-1): high transmittance, and Rayleigh scatters blue most -> T.r > T.g > T.b!
    const zenTIdx = (0 * TW + (TW - 1)) * 4;
    const zenT = day.trans.slice(zenTIdx, zenTIdx + 3);
    assert.ok(zenT[0] > 0.8 && zenT[2] > 0.65, `unexpected zenith transmittance: ${zenT}`);
    assert.ok(zenT[0] > zenT[1] && zenT[1] > zenT[2], `Rayleigh zenith T.r > T.g > T.b violated: ${zenT}`);

    // 2. Day Sky-View LUT: zenith (y=1) is authentically blue (B > R * 1.5)!
    const dayZenIdx = (1 * SW + 32) * 4;
    const dayZen = day.sky.slice(dayZenIdx, dayZenIdx + 3);
    assert.ok(dayZen[2] > dayZen[0] * 1.5, `day zenith should be Rayleigh blue, got ${dayZen}`);

    // 3. Sunset Sky-View LUT near horizon toward sun (x=0, y=15 => elevation slightly above 0, azimuth ~0 -> -Z):
    //    warm golden scattering (R > B)!
    const sunsetHorIdx = (15 * SW + 0) * 4;
    const sunsetHor = sunset.sky.slice(sunsetHorIdx, sunsetHorIdx + 3);
    assert.ok(sunsetHor[0] > sunsetHor[2] * 1.3, `sunset horizon toward sun should be warm/red-shifted, got ${sunsetHor}`);

    // 4. 3D Froxel Volumetric Fog: strict monotonic transmittance decay + HG anisotropic forward scattering
    const sliceStride = GX * GY;
    const xySun = 4 * GX + 14; // right side toward sun (+X, -Z)
    const xyAway = 4 * GX + 1; // left side away from sun (-X, -Z)
    let prevT = 1.0001;
    let prevR = -1.0;
    for (let z = 0; z < GZ; z++) {
      const idx = (z * sliceStride + xySun) * 4;
      const r = froxels[idx];
      const t = froxels[idx + 3];
      assert.ok(t <= prevT + 1e-6 && t >= 0.0 && t <= 1.0, `non-monotonic transmittance at z=${z}: ${t} > ${prevT}`);
      assert.ok(r >= prevR - 1e-6, `non-monotonic in-scatter at z=${z}: ${r} < ${prevR}`);
      prevT = t;
      prevR = r;
    }
    assert.ok(prevT < 0.6, `expected substantial depth attenuation at far slice, got T=${prevT}`);

    const farSunR = froxels[((GZ - 1) * sliceStride + xySun) * 4];
    const farAwayR = froxels[((GZ - 1) * sliceStride + xyAway) * 4];
    assert.ok(farSunR > farAwayR * 2.0, `Henyey-Greenstein forward scatter toward sun (${farSunR}) should strongly exceed away (${farAwayR})`);
  } finally {
    await session.close();
  }
});
