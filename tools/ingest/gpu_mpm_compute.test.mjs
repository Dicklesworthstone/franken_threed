import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MPM_MORTON_KEY_WGSL,
  MPM_P2G_WGSL,
  MPM_GRID_UPDATE_WGSL,
  MPM_G2P_WGSL,
  MPM_PARTICLE_STRIDE_FLOATS,
  packMpmUniforms,
} from './gpu_mpm_compute.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

function cpuMorton3d(x, y, z) {
  const expand = v => {
    v &= 0x3ff;
    v = (v | (v << 16)) & 0x030000ff;
    v = (v | (v << 8)) & 0x0300f00f;
    v = (v | (v << 4)) & 0x030c30c3;
    v = (v | (v << 2)) & 0x09249249;
    return v >>> 0;
  };
  return ((expand(x) << 2) | (expand(y) << 1) | expand(z)) >>> 0;
}

test('H8 GPU Compute Morton-Sorted MLS-MPM conserves mass, accelerates under gravity, and stays finite over 10 steps on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'mpm_morton_key', code: MPM_MORTON_KEY_WGSL, computeEntryPoints: ['main']},
      {name: 'mpm_p2g', code: MPM_P2G_WGSL, computeEntryPoints: ['main']},
      {name: 'mpm_grid_update', code: MPM_GRID_UPDATE_WGSL, computeEntryPoints: ['main']},
      {name: 'mpm_g2p', code: MPM_G2P_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const gridDim = 16;
    const particleCount = 256;
    const particles = new Float32Array(particleCount * MPM_PARTICLE_STRIDE_FLOATS);
    let idx = 0;
    let initMeanY = 0;
    for (let z = 0; z < 4; z++) {
      for (let y = 0; y < 16; y++) {
        for (let x = 0; x < 4; x++) {
          const base = idx * MPM_PARTICLE_STRIDE_FLOATS;
          const px = 6.0 + x * 0.5 + 0.25;
          const py = 5.0 + y * 0.35;
          const pz = 6.0 + z * 0.5 + 0.25;
          particles[base + 0] = px;
          particles[base + 1] = py;
          particles[base + 2] = pz;
          particles[base + 3] = 1.0; // mass = 1.0
          particles[base + 4] = 0.0;
          particles[base + 5] = 0.0;
          particles[base + 6] = 0.0;
          particles[base + 7] = 1.0; // initial volume Jacobian J = 1.0
          initMeanY += py;
          idx++;
        }
      }
    }
    initMeanY /= particleCount;

    const uniforms = Array.from(
      new Uint8Array(
        packMpmUniforms({
          particleCount,
          gridDim,
          dt: 0.01,
          gravityY: -9.81,
          stiffness: 40.0,
          fixedScale: 65536.0,
        }),
      ),
    );

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const mkPipe = async code => device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
        const [mortonPipe, p2gPipe, gridPipe, g2pPipe] = await Promise.all([
          mkPipe(p.mortonWgsl), mkPipe(p.p2gWgsl), mkPipe(p.gridWgsl), mkPipe(p.g2pWgsl),
        ]);

        const uB = device.createBuffer({ size: p.uniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uB, 0, new Uint8Array(p.uniforms));
        const pBytes = p.particles.length * 4;
        const partB = device.createBuffer({ size: pBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        device.queue.writeBuffer(partB, 0, new Float32Array(p.particles));
        const mortonB = device.createBuffer({ size: p.particleCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const gridCells = p.gridDim ** 3;
        const gridAtomicB = device.createBuffer({ size: gridCells * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(gridAtomicB, 0, new Int32Array(gridCells * 4));
        const gridVelMassB = device.createBuffer({ size: gridCells * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

        const readMorton = device.createBuffer({ size: p.particleCount * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readGrid = device.createBuffer({ size: gridCells * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readPart = device.createBuffer({ size: pBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const mortonBg = device.createBindGroup({ layout: mortonPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uB } },
          { binding: 1, resource: { buffer: partB } },
          { binding: 2, resource: { buffer: mortonB } },
        ]});
        const p2gBg = device.createBindGroup({ layout: p2gPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uB } },
          { binding: 1, resource: { buffer: partB } },
          { binding: 2, resource: { buffer: gridAtomicB } },
        ]});
        const gridBg = device.createBindGroup({ layout: gridPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uB } },
          { binding: 1, resource: { buffer: gridAtomicB } },
          { binding: 2, resource: { buffer: gridVelMassB } },
        ]});
        const g2pBg = device.createBindGroup({ layout: g2pPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uB } },
          { binding: 1, resource: { buffer: gridVelMassB } },
          { binding: 2, resource: { buffer: partB } },
        ]});

        const enc = device.createCommandEncoder();
        const pWg = Math.ceil(p.particleCount / 64);
        const gWg = Math.ceil(p.gridDim / 4);
        // Compute initial Morton keys
        let pass = enc.beginComputePass();
        pass.setPipeline(mortonPipe); pass.setBindGroup(0, mortonBg); pass.dispatchWorkgroups(pWg, 1, 1); pass.end();
        // Run 10 full P2G -> Grid -> G2P continuum simulation steps on GPU!
        for (let step = 0; step < 10; step++) {
          pass = enc.beginComputePass();
          pass.setPipeline(p2gPipe); pass.setBindGroup(0, p2gBg); pass.dispatchWorkgroups(pWg, 1, 1); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(gridPipe); pass.setBindGroup(0, gridBg); pass.dispatchWorkgroups(gWg, gWg, gWg); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(g2pPipe); pass.setBindGroup(0, g2pBg); pass.dispatchWorkgroups(pWg, 1, 1); pass.end();
        }
        enc.copyBufferToBuffer(mortonB, 0, readMorton, 0, p.particleCount * 4);
        enc.copyBufferToBuffer(gridVelMassB, 0, readGrid, 0, gridCells * 16);
        enc.copyBufferToBuffer(partB, 0, readPart, 0, pBytes);
        device.queue.submit([enc.finish()]);

        await Promise.all([readMorton.mapAsync(GPUMapMode.READ), readGrid.mapAsync(GPUMapMode.READ), readPart.mapAsync(GPUMapMode.READ)]);
        const morton = Array.from(new Uint32Array(readMorton.getMappedRange()));
        const grid = new Float32Array(readGrid.getMappedRange());
        const outPart = new Float32Array(readPart.getMappedRange());

        let totalGridMass = 0;
        for (let i = 0; i < gridCells; i++) totalGridMass += grid[i * 4 + 3];

        let sumY = 0, sumVy = 0, outOfDomain = 0, nanCount = 0;
        for (let i = 0; i < p.particleCount; i++) {
          const b = i * p.stride;
          for (let k = 0; k < p.stride; k++) {
            if (!Number.isFinite(outPart[b + k])) nanCount++;
          }
          const px = outPart[b], py = outPart[b + 1], pz = outPart[b + 2], vy = outPart[b + 5];
          sumY += py; sumVy += vy;
          if (px < 1.49 || px > p.gridDim - 2.49 || py < 1.49 || py > p.gridDim - 2.49 || pz < 1.49 || pz > p.gridDim - 2.49) {
            outOfDomain++;
          }
        }
        readMorton.unmap(); readGrid.unmap(); readPart.unmap();
        for (const b of [uB, partB, mortonB, gridAtomicB, gridVelMassB, readMorton, readGrid, readPart]) b.destroy();
        return {
          morton0: morton[0],
          mortonLast: morton[p.particleCount - 1],
          totalGridMass,
          meanY: sumY / p.particleCount,
          meanVy: sumVy / p.particleCount,
          outOfDomain,
          nanCount,
        };
      }`,
      {
        gridDim,
        particleCount,
        stride: MPM_PARTICLE_STRIDE_FLOATS,
        uniforms,
        particles: Array.from(particles),
        mortonWgsl: MPM_MORTON_KEY_WGSL,
        p2gWgsl: MPM_P2G_WGSL,
        gridWgsl: MPM_GRID_UPDATE_WGSL,
        g2pWgsl: MPM_G2P_WGSL,
      },
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const res = gpuRes.result;

    // 1. Exact 3D Morton Z-order key verification (particle 0 is at floor(6.25, 5.0, 6.25) = (6, 5, 6))
    assert.equal(res.morton0, cpuMorton3d(6, 5, 6));
    assert.notEqual(res.morton0, res.mortonLast);

    // 2. Exact fixed-point P2G mass conservation across 256 particles of mass 1.0
    assert.ok(Math.abs(res.totalGridMass - 256.0) < 0.05, `mass conservation drift: ${res.totalGridMass} vs 256.0`);

    // 3. Physical gravity descent & domain containment with zero NaN/Inf across 10 steps
    assert.equal(res.nanCount, 0);
    assert.equal(res.outOfDomain, 0);
    assert.ok(res.meanY < initMeanY - 0.03, `expected particles to fall under gravity: ${res.meanY} vs init ${initMeanY}`);
    assert.ok(res.meanVy < -0.5, `expected downward velocity after 10 steps of g=-9.81*dt=0.01: ${res.meanVy}`);
  } finally {
    await session.close();
  }
});
