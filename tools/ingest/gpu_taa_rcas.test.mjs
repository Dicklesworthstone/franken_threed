import test from 'node:test';
import assert from 'node:assert/strict';
import {
  TAA_VISUAL_PRESET_POLICY,
  TAA_RESOLVE_WGSL,
  RCAS_SHARPEN_WGSL,
  CAMERA_VELOCITY_WGSL,
  haltonJitterPx,
  applyProjectionJitter,
  packTaaUniforms,
  packRcasUniforms,
  packCameraVelocityUniforms,
} from './gpu_taa_rcas.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('TAA/RCAS honors opt-in policy and Halton(2,3) projection jitter stays within [-0.5, +0.5] px', () => {
  assert.equal(TAA_VISUAL_PRESET_POLICY.isParity, false);
  assert.equal(TAA_VISUAL_PRESET_POLICY.allowParityBenchmarkClaim, false);

  const seen = new Set();
  for (let i = 0; i < 16; i++) {
    const [jx, jy] = haltonJitterPx(i, 16);
    assert.ok(jx >= -0.5 && jx <= 0.5, `jx out of range: ${jx}`);
    assert.ok(jy >= -0.5 && jy <= 0.5, `jy out of range: ${jy}`);
    seen.add(`${jx.toFixed(4)},${jy.toFixed(4)}`);
  }
  assert.equal(seen.size, 16, '16-frame Halton cycle must produce 16 unique subpixel offsets');

  // Perspective projection (m[11]=-1, m[15]=0) jitters column 2 (out[8], out[9]) without mutating input
  const persp = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, -1, 0, 0, -0.2, 0]);
  const jitteredPersp = applyProjectionJitter(persp, 0.25, -0.25, 100, 50);
  assert.equal(persp[8], 0, 'must not mutate input perspective matrix');
  assert.ok(Math.abs(jitteredPersp[8] - 0.005) < 1e-6);
  assert.ok(Math.abs(jitteredPersp[9] - -0.01) < 1e-6);
  assert.equal(jitteredPersp[12], 0);

  // Orthographic projection (m[11]=0, m[15]=1) jitters column 3 (out[12], out[13]) so Z is never sheared!
  const ortho = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -0.02, 0, 0, 0, 0, 1]);
  const jitteredOrtho = applyProjectionJitter(ortho, 0.25, -0.25, 100, 50);
  assert.equal(ortho[12], 0, 'must not mutate input ortho matrix');
  assert.equal(jitteredOrtho[8], 0, 'ortho jitter must not shear Z via out[8]');
  assert.equal(jitteredOrtho[9], 0, 'ortho jitter must not shear Z via out[9]');
  assert.ok(Math.abs(jitteredOrtho[12] - 0.005) < 1e-6);
  assert.ok(Math.abs(jitteredOrtho[13] - -0.01) < 1e-6);
});

test('Compute TAA (YCoCg anti-ghosting + Catmull-Rom) and RCAS sharpening pass on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'taa_resolve', code: TAA_RESOLVE_WGSL, computeEntryPoints: ['main']},
      {name: 'rcas_sharpen', code: RCAS_SHARPEN_WGSL, computeEntryPoints: ['main']},
      {name: 'camera_velocity', code: CAMERA_VELOCITY_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const W = 16, H = 16;
    const curr = new Array(W * H * 4).fill(0);
    const hist = new Array(W * H * 4).fill(0);
    const vel = new Array(W * H * 2).fill(0);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        // Left half (x < 8): disocclusion ghosting test!
        // Current frame is flat dark gray (0.1, 0.1, 0.1), stale history has bright red (10, 0, 0).
        if (x < 8) {
          curr[i] = 0.1; curr[i + 1] = 0.1; curr[i + 2] = 0.1; curr[i + 3] = 1.0;
          hist[i] = 10.0; hist[i + 1] = 0.0; hist[i + 2] = 0.0; hist[i + 3] = 1.0;
        } else {
          // Right half (x >= 8): static convergence test.
          // Neighborhood is mostly 0.5, center pixel (12, 8) drops to 0.3 while history is 0.5.
          const isCenter = x === 12 && y === 8;
          const v = isCenter ? 0.3 : 0.5;
          curr[i] = v; curr[i + 1] = v; curr[i + 2] = v; curr[i + 3] = 1.0;
          hist[i] = 0.5; hist[i + 1] = 0.5; hist[i + 2] = 0.5; hist[i + 3] = 1.0;
        }
      }
    }

    // Blurred S-curve step edge for RCAS test: cols 0..6 = 0.2, col 7 = 0.35, col 8 = 0.65, cols 9..15 = 0.8
    // Non-zero local curvature lets RCAS pull col 7 toward 0.2 and col 8 toward 0.8 without ringing!
    const rcasIn = new Array(W * H * 4).fill(0);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        const v = x < 7 ? 0.2 : x === 7 ? 0.35 : x === 8 ? 0.65 : 0.8;
        rcasIn[i] = v; rcasIn[i + 1] = v; rcasIn[i + 2] = v; rcasIn[i + 3] = 1.0;
      }
    }

    const taaUniforms = Array.from(new Uint8Array(packTaaUniforms({width: W, height: H, frameIndex: 3, blendMin: 0.1, blendMax: 0.25, varianceGamma: 1.0})));
    const rcasUniforms = Array.from(new Uint8Array(packRcasUniforms({width: W, height: H, sharpness: 0.0})));

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const taaPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.taaWgsl }), entryPoint: 'main' },
        });
        const rcasPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.rcasWgsl }), entryPoint: 'main' },
        });

        const bytes = p.W * p.H * 16;
        const taaU = device.createBuffer({ size: p.taaUniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const currB = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const histB = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const velB = device.createBuffer({ size: p.W * p.H * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const taaOut = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const taaRead = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        device.queue.writeBuffer(taaU, 0, new Uint8Array(p.taaUniforms));
        device.queue.writeBuffer(currB, 0, new Float32Array(p.curr));
        device.queue.writeBuffer(histB, 0, new Float32Array(p.hist));
        device.queue.writeBuffer(velB, 0, new Float32Array(p.vel));

        const rcasU = device.createBuffer({ size: p.rcasUniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const rcasInB = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const rcasOut = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const rcasRead = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        device.queue.writeBuffer(rcasU, 0, new Uint8Array(p.rcasUniforms));
        device.queue.writeBuffer(rcasInB, 0, new Float32Array(p.rcasIn));

        const taaBg = device.createBindGroup({
          layout: taaPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: taaU } },
            { binding: 1, resource: { buffer: currB } },
            { binding: 2, resource: { buffer: histB } },
            { binding: 3, resource: { buffer: velB } },
            { binding: 4, resource: { buffer: taaOut } },
          ],
        });
        const rcasBg = device.createBindGroup({
          layout: rcasPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: rcasU } },
            { binding: 1, resource: { buffer: rcasInB } },
            { binding: 2, resource: { buffer: rcasOut } },
          ],
        });

        const enc = device.createCommandEncoder();
        let pass = enc.beginComputePass();
        pass.setPipeline(taaPipe); pass.setBindGroup(0, taaBg); pass.dispatchWorkgroups(2, 2, 1); pass.end();
        pass = enc.beginComputePass();
        pass.setPipeline(rcasPipe); pass.setBindGroup(0, rcasBg); pass.dispatchWorkgroups(2, 2, 1); pass.end();
        enc.copyBufferToBuffer(taaOut, 0, taaRead, 0, bytes);
        enc.copyBufferToBuffer(rcasOut, 0, rcasRead, 0, bytes);
        device.queue.submit([enc.finish()]);

        await Promise.all([taaRead.mapAsync(GPUMapMode.READ), rcasRead.mapAsync(GPUMapMode.READ)]);
        const taaPixels = Array.from(new Float32Array(taaRead.getMappedRange()));
        const rcasPixels = Array.from(new Float32Array(rcasRead.getMappedRange()));
        taaRead.unmap(); rcasRead.unmap();
        for (const b of [taaU, currB, histB, velB, taaOut, taaRead, rcasU, rcasInB, rcasOut, rcasRead]) b.destroy();
        return { taaPixels, rcasPixels };
      }`,
      {W, H, taaWgsl: TAA_RESOLVE_WGSL, rcasWgsl: RCAS_SHARPEN_WGSL, taaUniforms, rcasUniforms, curr, hist, vel, rcasIn},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {taaPixels, rcasPixels} = gpuRes.result;

    // 1. Anti-ghosting check at (3, 8): bright red (10, 0, 0) stale history MUST be clamped to ~0.10!
    const ghostIdx = (8 * W + 3) * 4;
    assert.ok(taaPixels[ghostIdx] <= 0.11, `TAA ghosted red leaked: ${taaPixels[ghostIdx]}`);
    assert.ok(Math.abs(taaPixels[ghostIdx] - 0.1) < 0.015, `expected ~0.10, got ${taaPixels[ghostIdx]}`);

    // 2. Static convergence check at (12, 8): blends toward history 0.5 instead of staying at noisy 0.3
    const convIdx = (8 * W + 12) * 4;
    assert.ok(taaPixels[convIdx] > 0.42 && taaPixels[convIdx] <= 0.501, `expected temporal convergence >0.42, got ${taaPixels[convIdx]}`);

    // 3. RCAS sharpening check on row 8 across edge cols 7 & 8: contrast step widens without ringing!
    const px7 = rcasPixels[(8 * W + 7) * 4];
    const px8 = rcasPixels[(8 * W + 8) * 4];
    const origStep = 0.65 - 0.35;
    const sharpStep = px8 - px7;
    assert.ok(sharpStep > origStep + 0.02, `RCAS should sharpen edge step beyond ${origStep}, got ${sharpStep} (px7=${px7}, px8=${px8})`);
    assert.ok(px7 >= 0.2 && px7 <= 0.65, `RCAS ringing at px7=${px7}`);
    assert.ok(px8 >= 0.35 && px8 <= 0.8, `RCAS ringing at px8=${px8}`);

    // 4. Exact GPU camera-motion velocity pass: camera translates +2.0 along +X (curView -> prevView shifts x by +2.0)
    // At z=10 with tanHalfFovX=1.0, prev_ndc_x = (pos_v.x + 2.0) / 10 = ndc_x + 0.2 => prev_u = u + 0.1 => vel.x = u - prev_u = -0.1!
    const prevClipFromCurView = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, -1, -1,
      2, 0, 0, 0,
    ]);
    const depthArr = new Float32Array(W * H).fill(10.0);
    depthArr[0] = 100.0; // far sky pixel (translation-invariant -> vel = 0)
    const camVelUniforms = Array.from(new Uint8Array(packCameraVelocityUniforms({
      width: W, height: H, tanHalfFovX: 1.0, tanHalfFovY: 1.0, farPlane: 100.0, orthographic: false, prevClipFromCurView,
    })));
    const velRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const uB = device.createBuffer({ size: p.u.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const dB = device.createBuffer({ size: p.d.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const vB = device.createBuffer({ size: p.W * p.H * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const rB = device.createBuffer({ size: p.W * p.H * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        device.queue.writeBuffer(uB, 0, new Uint8Array(p.u));
        device.queue.writeBuffer(dB, 0, new Float32Array(p.d));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: dB } },
            { binding: 2, resource: { buffer: vB } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(p.W / 8, p.H / 8, 1); pass.end();
        enc.copyBufferToBuffer(vB, 0, rB, 0, p.W * p.H * 8);
        device.queue.submit([enc.finish()]);
        await rB.mapAsync(GPUMapMode.READ);
        const out = Array.from(new Float32Array(rB.getMappedRange()));
        rB.unmap();
        for (const b of [uB, dB, vB, rB]) b.destroy();
        return out;
      }`,
      {W, H, wgsl: CAMERA_VELOCITY_WGSL, u: camVelUniforms, d: Array.from(depthArr)},
    );
    assert.equal(velRes.ok, true, JSON.stringify(velRes));
    const centerVelIdx = (8 * W + 8) * 2;
    assert.ok(Math.abs(velRes.result[centerVelIdx] - -0.1) < 1e-4, `expected vel.x=-0.1, got ${velRes.result[centerVelIdx]}`);
    assert.ok(Math.abs(velRes.result[centerVelIdx + 1]) < 1e-4, `expected vel.y=0, got ${velRes.result[centerVelIdx + 1]}`);
    assert.ok(Math.abs(velRes.result[0]) < 1e-4 && Math.abs(velRes.result[1]) < 1e-4, `pure translation must produce 0 sky velocity, got (${velRes.result[0]}, ${velRes.result[1]})`);

    // 5. Asymmetric Orthographic camera (left=0, right=10, bottom=0, top=10 -> P[0]=0.2, P[12]=-1, offsetX=+5, offsetY=+5)
    // Static asymmetric ortho MUST yield exact 0.0 velocity (previously bogus -0.5 without projOffsetX/Y!)
    const asymOrthoPrevClip = new Float32Array([
      0.2, 0, 0, 0,
      0, 0.2, 0, 0,
      0, 0, -0.01, 0,
      -1.0, -1.0, 0, 1,
    ]);
    const asymUniforms = Array.from(new Uint8Array(packCameraVelocityUniforms({
      width: W, height: H, tanHalfFovX: 5.0, tanHalfFovY: 5.0, projOffsetX: 5.0, projOffsetY: 5.0,
      farPlane: 100.0, orthographic: true, prevClipFromCurView: asymOrthoPrevClip,
    })));
    const asymRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const uB = device.createBuffer({ size: p.u.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const dB = device.createBuffer({ size: p.d.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const vB = device.createBuffer({ size: p.W * p.H * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const rB = device.createBuffer({ size: p.W * p.H * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        device.queue.writeBuffer(uB, 0, new Uint8Array(p.u));
        device.queue.writeBuffer(dB, 0, new Float32Array(p.d));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: dB } },
            { binding: 2, resource: { buffer: vB } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(p.W / 8, p.H / 8, 1); pass.end();
        enc.copyBufferToBuffer(vB, 0, rB, 0, p.W * p.H * 8);
        device.queue.submit([enc.finish()]);
        await rB.mapAsync(GPUMapMode.READ);
        const out = Array.from(new Float32Array(rB.getMappedRange()));
        rB.unmap();
        for (const b of [uB, dB, vB, rB]) b.destroy();
        return out;
      }`,
      {W, H, wgsl: CAMERA_VELOCITY_WGSL, u: asymUniforms, d: Array.from(depthArr)},
    );
    assert.equal(asymRes.ok, true, JSON.stringify(asymRes));
    assert.ok(Math.abs(asymRes.result[centerVelIdx]) < 1e-4, `asymmetric ortho static vel.x must be 0, got ${asymRes.result[centerVelIdx]}`);
    assert.ok(Math.abs(asymRes.result[centerVelIdx + 1]) < 1e-4, `asymmetric ortho static vel.y must be 0, got ${asymRes.result[centerVelIdx + 1]}`);
  } finally {
    await session.close();
  }
});
