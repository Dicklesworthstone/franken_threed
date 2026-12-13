import test from 'node:test';
import assert from 'node:assert/strict';
import {
  COMPUTE_PMREM_PREFILTER_WGSL,
  COMPUTE_SPD_RGBA_MIPMAP_WGSL,
  PROCEDURAL_IBL_PANORAMA_WGSL,
  COMPUTE_IBL_SOURCE_CUBE_WGSL,
  COMPUTE_CUBE_SPD_MIP_WGSL,
  COMPUTE_PMREM_FIS_CUBE_WGSL,
  COMPUTE_IBL_SH_PROJECT_WGSL,
  COMPUTE_IBL_SH_EVAL_CUBE_WGSL,
  SOURCE_CUBE_UNIFORM_BYTES,
  PROCEDURAL_IBL_MODES,
  packPmremUniforms,
  packProceduralIblUniforms,
  normalizeSunDirection,
  extractDominantSunLight,
  extractFoldableAmbientLights,
  createPmremAmortizationPlanner,
  selectAutoIblPmremSize,
  createGpuProceduralIblEnvironment,
} from './gpu_compute_pmrem.mjs';
import {
  applyBounceDielectricAlbedoShoulder,
  BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL,
} from './gpu_xegtao.mjs';
import {
  evaluateContinuousLightingLaw,
  reconstructAtmosphereViewRay,
  hillaireSkyViewUvFromDir,
  hillaireDirFromSkyViewUv,
  computeAerialPerspectiveScaleFromDepths,
  froxelSliceToDepth,
  froxelDepthToSlice,
  evaluateDualLobeHgPhase,
  computeFroxelSceneDensityAndGate,
  FROXEL_DESKTOP_DIMS,
  FROXEL_MOBILE_DIMS,
  TEX_FROXEL_INJECT_REPROJECT_WGSL,
  TEX_FROXEL_INTEGRATE_WGSL,
} from './gpu_atmosphere_froxel.mjs';
import {inspectBackgroundIblCandidate} from './three_environment.mjs';
import {inspectThreeTexture} from './three_textures.mjs';
import {resolveVisualPreset} from './visual_preset.mjs';
import * as THREE from '../../upstream/three.js/build/three.module.js';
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

test('Auto Procedural Studio Softbox & Sky Dome IBL compile and synthesize valid HDR PMREM environments on real Apple Metal-3 GPU + Auto-Anisotropy respects parity', async () => {
  assert.deepEqual(PROCEDURAL_IBL_MODES, ['auto', 'studio-softbox', 'sky-dome', 'twilight', 'nocturnal']);
  assert.equal(resolveVisualPreset('parity').environment.autoIbl, 'none');
  assert.equal(resolveVisualPreset('parity').textures.minAnisotropy, 1);
  assert.equal(resolveVisualPreset('studio').environment.autoIbl, 'studio-softbox');
  assert.equal(resolveVisualPreset('studio').environment.scattering, 'multiple');
  assert.equal(resolveVisualPreset('studio').textures.minAnisotropy, 8);
  assert.equal(resolveVisualPreset('cinematic').environment.autoIbl, 'sky-dome');
  assert.equal(resolveVisualPreset('cinematic').textures.minAnisotropy, 16);

  // Verify auto-anisotropy upgrades default anisotropy=1 linear-mipmapped textures ONLY when minAnisotropy > 1
  const tex = new THREE.DataTexture(new Uint8Array(4 * 4 * 4).fill(200), 4, 4);
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  const parityDesc = inspectThreeTexture(tex, THREE, {minAnisotropy: 1});
  const studioDesc = inspectThreeTexture(tex, THREE, {minAnisotropy: 8});
  const cinDesc = inspectThreeTexture(tex, THREE, {minAnisotropy: 16});
  assert.equal(parityDesc.sampler.maxAnisotropy, 1);
  assert.equal(studioDesc.sampler.maxAnisotropy, 8);
  assert.equal(cinDesc.sampler.maxAnisotropy, 16);
  // Nearest-filtered texture must stay maxAnisotropy=1 even under cinematic
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  assert.equal(inspectThreeTexture(tex, THREE, {minAnisotropy: 16}).sampler.maxAnisotropy, 1);

  // Live Apple Metal-3 GPU verification of PROCEDURAL_IBL_PANORAMA_WGSL (studio-softbox + sky-dome)
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'procedural_ibl_panorama', code: PROCEDURAL_IBL_PANORAMA_WGSL, vertexEntryPoints: ['vs_main'], fragmentEntryPoints: ['fs_main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result[0].ok, true, JSON.stringify(val.result));

    const uStudio = Array.from(new Uint8Array(packProceduralIblUniforms({mode: 'studio-softbox', width: 64, height: 32})));
    const uSky = Array.from(new Uint8Array(packProceduralIblUniforms({mode: 'sky-dome', width: 64, height: 32, sunDirection: [0.0, 0.7, 0.714]})));

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const mod = device.createShaderModule({ code: p.wgsl });
        const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] });
        const pipe = await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
          vertex: { module: mod, entryPoint: 'vs_main' },
          fragment: { module: mod, entryPoint: 'fs_main', targets: [{ format: 'rgba32float' }] },
          primitive: { topology: 'triangle-list' },
        });
        async function renderMode(uBytes) {
          const uBuf = device.createBuffer({ size: uBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(uBuf, 0, new Uint8Array(uBytes));
          const tex = device.createTexture({ size: [64, 32, 1], format: 'rgba32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
          const read = device.createBuffer({ size: 64 * 32 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const bg = device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: uBuf } }] });
          const enc = device.createCommandEncoder();
          const pass = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
          pass.setPipeline(pipe);
          pass.setBindGroup(0, bg);
          pass.draw(3);
          pass.end();
          enc.copyTextureToBuffer({ texture: tex }, { buffer: read, bytesPerRow: 64 * 16 }, [64, 32, 1]);
          device.queue.submit([enc.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const pixels = Array.from(new Float32Array(read.getMappedRange()));
          read.unmap();
          uBuf.destroy(); tex.destroy(); read.destroy();
          return pixels;
        }
        const studio = await renderMode(p.uStudio);
        const sky = await renderMode(p.uSky);
        return { studio, sky };
      }`,
      {wgsl: PROCEDURAL_IBL_PANORAMA_WGSL, uStudio, uSky},
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {studio, sky} = gpuRes.result;
    let studioMax = 0, studioSum = 0, skyTopBlue = 0, skyTopRed = 0, skyGroundSum = 0;
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 64; x++) {
        const i = (y * 64 + x) * 4;
        const sr = studio[i], sg = studio[i + 1], sb = studio[i + 2];
        assert.ok(Number.isFinite(sr) && sr >= 0 && Number.isFinite(sg) && sg >= 0 && Number.isFinite(sb) && sb >= 0);
        studioMax = Math.max(studioMax, sr, sg, sb);
        studioSum += (sr + sg + sb) / 3;
        if (y < 6) { skyTopRed += sky[i]; skyTopBlue += sky[i + 2]; }
        if (y > 24) { skyGroundSum += (sky[i] + sky[i + 1] + sky[i + 2]) / 3; }
      }
    }
    assert.ok(studioMax > 3.0, `studio softbox must have HDR key light > 3.0, got ${studioMax}`);
    assert.ok(studioSum / (64 * 32) > 0.25, `studio mean irradiance too dark: ${studioSum / (64 * 32)}`);
    assert.ok(skyTopBlue > skyTopRed * 1.4, `sky zenith must be Rayleigh blue (B=${skyTopBlue} > R=${skyTopRed})`);
    assert.ok(skyGroundSum / (64 * 7) > 0.05, `sky dome ground hemisphere must provide subtle bounce`);
    assert.equal(typeof createGpuProceduralIblEnvironment, 'function');
  } finally {
    await session.close();
  }
});

test('F3D-VQ2.9 unit: sun-direction world extraction, degenerate guard, background-IBL precedence, and 6-frame amortization planner', () => {
  // 1. normalizeSunDirection degenerate & finite guards
  const d0 = normalizeSunDirection([0, 0, 0]);
  assert.ok(Math.abs(Math.hypot(...d0) - 1) < 1e-6);
  const dNan = normalizeSunDirection([NaN, 1, 0]);
  assert.ok(Math.abs(Math.hypot(...dNan) - 1) < 1e-6);
  const dExact = normalizeSunDirection([3, 4, 0]);
  assert.ok(Math.abs(dExact[0] - 0.6) < 1e-6 && Math.abs(dExact[1] - 0.8) < 1e-6);

  // 2. extractDominantSunLight: parented & rotated DirectionalLight BEFORE and AFTER updateMatrixWorld
  const scene = new THREE.Scene();
  const rig = new THREE.Group();
  rig.rotation.y = Math.PI; // rotates +Z to -Z and +X to -X
  const dimLight = new THREE.DirectionalLight(0x444444, 0.2);
  dimLight.position.set(0, 10, 0);
  const sun = new THREE.DirectionalLight(0xffcc88, 3.0);
  sun.position.set(10, 5, 2);
  const hiddenBright = new THREE.DirectionalLight(0xffffff, 100.0);
  hiddenBright.visible = false;
  hiddenBright.position.set(0, -10, 0);
  rig.add(sun);
  scene.add(rig, dimLight, hiddenBright);

  const nodes = [];
  scene.traverse(o => nodes.push(o));
  // Before updateMatrixWorld: pure ancestor-chain read-only composition must match rotated world pos (-10, 5, -2)
  const beforeUpdate = extractDominantSunLight(nodes);
  assert.equal(beforeUpdate.hasAnalyticSun, true);
  const expectedDir = normalizeSunDirection([-10, 5, -2]);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(beforeUpdate.sunDirection[i] - expectedDir[i]) < 1e-5, `beforeUpdate[${i}]=${beforeUpdate.sunDirection[i]} expected ${expectedDir[i]}`);
  }
  assert.ok(beforeUpdate.lightColor[0] > beforeUpdate.lightColor[2], 'warm sun tint preserved');

  // After updateMatrixWorld: must match identically
  scene.updateMatrixWorld(true);
  const afterUpdate = extractDominantSunLight(nodes);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(afterUpdate.sunDirection[i] - expectedDir[i]) < 1e-5);
  }

  // Degenerate zero-length light (position == target) must not produce NaN
  const deg = new THREE.DirectionalLight(0xffffff, 2.0);
  deg.position.set(0, 0, 0);
  deg.updateMatrixWorld(true);
  const degRes = extractDominantSunLight([deg]);
  assert.equal(degRes.hasAnalyticSun, true);
  assert.ok(degRes.sunDirection.every(Number.isFinite) && Math.abs(Math.hypot(...degRes.sunDirection) - 1) < 1e-6);

  // No directional lights -> hasAnalyticSun = false
  assert.equal(extractDominantSunLight([new THREE.AmbientLight(0xffffff, 1)]).hasAnalyticSun, false);

  // 3. inspectBackgroundIblCandidate precedence
  assert.equal(inspectBackgroundIblCandidate(null, THREE).kind, 'none');
  const colCand = inspectBackgroundIblCandidate(new THREE.Color(0.2, 0.5, 0.9), THREE);
  assert.equal(colCand.kind, 'color');
  assert.ok(colCand.bgTint[2] > colCand.bgTint[0] && colCand.bgTint[3] > 0);

  const eqTex = new THREE.DataTexture(new Uint8Array(8 * 4 * 4).fill(200), 8, 4);
  eqTex.mapping = THREE.EquirectangularReflectionMapping;
  eqTex.needsUpdate = true;
  assert.equal(inspectBackgroundIblCandidate(eqTex, THREE).kind, 'equirect');

  const uvTex = new THREE.DataTexture(new Uint8Array(8 * 4 * 4).fill(200), 8, 4);
  uvTex.mapping = THREE.UVMapping;
  uvTex.needsUpdate = true;
  assert.equal(inspectBackgroundIblCandidate(uvTex, THREE).kind, 'none', 'flat UV 2D backdrop must not hijack spherical IBL');

  const cubeFaces = Array.from({length: 6}, () => {
    const f = new THREE.DataTexture(new Uint8Array(4 * 4 * 4).fill(180), 4, 4);
    f.needsUpdate = true;
    return f;
  });
  const cubeTex = new THREE.CubeTexture(cubeFaces);
  cubeTex.needsUpdate = true;
  assert.equal(inspectBackgroundIblCandidate(cubeTex, THREE).kind, 'cube');

  // 4. 6-frame face-amortization state machine & device-generation cancellation
  const planner = createPmremAmortizationPlanner({
    sunDirection: [0, 1, 0],
    lightColor: [1, 1, 1],
    hasAnalyticSun: true,
  });
  assert.equal(planner.activeBuffer, 0);
  // Tiny jitter < 0.5 deg -> idle (0 GPU work)
  assert.equal(planner.step({sunDirection: [0.002, 1, 0], lightColor: [1, 1, 1], hasAnalyticSun: true}, 0).action, 'idle');

  // Rotate sun by 90 deg -> 6 balanced face steps 0..5
  const newTarget = {sunDirection: [1, 0, 0], lightColor: [1, 1, 1], hasAnalyticSun: true};
  for (let f = 0; f < 6; f++) {
    const s = planner.step(newTarget, 0);
    assert.equal(s.action, 'face');
    assert.equal(s.face, f);
    assert.equal(s.synthSource, f === 0);
    assert.equal(s.finishShAndSwap, f === 5);
    assert.equal(s.backBuffer, 1);
    assert.equal(s.activeBuffer, f === 5 ? 1 : 0);
  }
  assert.equal(planner.activeBuffer, 1);
  assert.equal(planner.completedSwaps, 1);
  assert.equal(planner.inFlight, false);
  // Subsequent static frames are idle
  assert.equal(planner.step(newTarget, 0).action, 'idle');

  // Mid-flight device-generation bump cancels in-flight job cleanly
  const target2 = {sunDirection: [0, 0, 1], lightColor: [1, 1, 1], hasAnalyticSun: true};
  const s0 = planner.step(target2, 0);
  assert.equal(s0.face, 0);
  const s1 = planner.step(target2, 0);
  assert.equal(s1.face, 1);
  const afterReset = planner.step(target2, 1); // generation 0 -> 1 cancels & restarts cleanly at face 0
  assert.equal(afterReset.face, 0);
  assert.equal(afterReset.synthSource, true);

  // 5. selectAutoIblPmremSize desktop/mobile selection
  assert.equal(selectAutoIblPmremSize({limits: {maxTextureDimension2D: 16384}}), 256);
  assert.equal(selectAutoIblPmremSize({limits: {maxTextureDimension2D: 4096}}), 128);
  assert.equal(selectAutoIblPmremSize({limits: {maxTextureDimension2D: 16384}}, 64), 64);
});

test('F3D-VQ2.9 Metal-3 GPU: texture-native 256² Compute FIS PMREM white-furnace (all 6 faces & 9 mips + SH) & solar-disk suppression', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'ibl_source_cube', code: COMPUTE_IBL_SOURCE_CUBE_WGSL, computeEntryPoints: ['main']},
      {name: 'ibl_spd_cube', code: COMPUTE_CUBE_SPD_MIP_WGSL, computeEntryPoints: ['main']},
      {name: 'ibl_fis_cube', code: COMPUTE_PMREM_FIS_CUBE_WGSL, computeEntryPoints: ['main']},
      {name: 'ibl_sh_project', code: COMPUTE_IBL_SH_PROJECT_WGSL, computeEntryPoints: ['main']},
      {name: 'ibl_sh_eval', code: COMPUTE_IBL_SH_EVAL_CUBE_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const res = await session.runGpuScript(
      `async ({ device }, p) => {
        function f16ToF32(h) {
          const s = (h & 0x8000) ? -1 : 1;
          const e = (h >> 10) & 0x1f;
          const f = h & 0x3ff;
          if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
          if (e === 31) return f ? NaN : s * Infinity;
          return s * Math.pow(2, e - 15) * (1 + f / 1024);
        }
        async function readRgba16fLayer(tex, width, height, mipLevel, layer) {
          const bpr = Math.ceil((width * 8) / 256) * 256;
          const buf = device.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const enc = device.createCommandEncoder();
          enc.copyTextureToBuffer(
            { texture: tex, mipLevel, origin: [0, 0, layer] },
            { buffer: buf, bytesPerRow: bpr, rowsPerImage: height },
            [width, height, 1],
          );
          device.queue.submit([enc.finish()]);
          await buf.mapAsync(GPUMapMode.READ);
          const u16 = new Uint16Array(buf.getMappedRange());
          const vals = [];
          const stride = bpr / 2;
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const i = y * stride + x * 4;
              vals.push(f16ToF32(u16[i]), f16ToF32(u16[i + 1]), f16ToF32(u16[i + 2]));
            }
          }
          buf.unmap();
          buf.destroy();
          return vals;
        }

        const modSrc = device.createShaderModule({ code: p.srcWgsl });
        const modSpd = device.createShaderModule({ code: p.spdWgsl });
        const modFis = device.createShaderModule({ code: p.fisWgsl });
        const modShP = device.createShaderModule({ code: p.shProjWgsl });
        const modShE = device.createShaderModule({ code: p.shEvalWgsl });
        const [pSrc, pSpd, pFis, pShP, pShE] = await Promise.all([
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: modSrc, entryPoint: 'main' } }),
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: modSpd, entryPoint: 'main' } }),
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: modFis, entryPoint: 'main' } }),
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: modShP, entryPoint: 'main' } }),
          device.createComputePipelineAsync({ layout: 'auto', compute: { module: modShE, entryPoint: 'main' } }),
        ]);

        // White furnace: constant (1,1,1) 4x4x6 cube -> run full 3-stage 256^2 (9 mips) + 16^2 SH pipeline in 1 encoder!
        const size = 256, mips = 9, diffSize = 16;
        const whiteCube = device.createTexture({ size: [4, 4, 6], format: 'rgba16float', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING });
        const ones = new Uint16Array(4 * 4 * 6 * 4).fill(0x3c00);
        device.queue.writeTexture({ texture: whiteCube }, ones, { bytesPerRow: 4 * 8, rowsPerImage: 4 }, [4, 4, 6]);
        const dummyPano = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
        const dummyM2 = device.createTexture({ size: [1, 1, 6], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING });
        const dummyM3 = device.createTexture({ size: [1, 1, 6], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING });
        const srcCube = device.createTexture({ size: [size, size, 6], mipLevelCount: mips, format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
        const specCube = device.createTexture({ size: [size, size, 6], mipLevelCount: mips, format: 'rgba16float', usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
        const diffCube = device.createTexture({ size: [diffSize, diffSize, 6], format: 'rgba16float', usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
        const shBuf = device.createBuffer({ size: 9 * 16, usage: GPUBufferUsage.STORAGE });
        const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });

        device.pushErrorScope('validation');
        const uSrc = device.createBuffer({ size: p.srcUniformBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const sb = new ArrayBuffer(p.srcUniformBytes);
        new Uint32Array(sb).set([3, size, 0, 0], 0); // mode 3 = cube
        new Float32Array(sb).set([0, 1, 0, 1.0, 1, 1, 1, 0, 0, 0, 0, 0], 4);
        device.queue.writeBuffer(uSrc, 0, sb);

        const enc = device.createCommandEncoder();
        // Stage 1
        const pass1 = enc.beginComputePass();
        pass1.setPipeline(pSrc);
        pass1.setBindGroup(0, device.createBindGroup({
          layout: pSrc.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uSrc } },
            { binding: 1, resource: sampler },
            { binding: 2, resource: dummyPano.createView({ dimension: '2d' }) },
            { binding: 3, resource: whiteCube.createView({ dimension: 'cube', arrayLayerCount: 6 }) },
            { binding: 4, resource: srcCube.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1, arrayLayerCount: 6 }) },
          ],
        }));
        pass1.dispatchWorkgroups(size / 8, size / 8, 6);
        pass1.end();

        // Stage 2 SPD (3 dispatches for 9 mips)
        const spdBufs = [];
        for (let base = 0; base < mips - 1; base += 3) {
          const srcDim = size >> base;
          const hasM2 = base + 2 < mips, hasM3 = base + 3 < mips;
          const ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          spdBufs.push(ub);
          device.queue.writeBuffer(ub, 0, new Uint32Array([srcDim, hasM2 ? 1 : 0, hasM3 ? 1 : 0, 0]));
          const p2 = enc.beginComputePass();
          p2.setPipeline(pSpd);
          p2.setBindGroup(0, device.createBindGroup({
            layout: pSpd.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: ub } },
              { binding: 1, resource: srcCube.createView({ dimension: '2d-array', baseMipLevel: base, mipLevelCount: 1, arrayLayerCount: 6 }) },
              { binding: 2, resource: srcCube.createView({ dimension: '2d-array', baseMipLevel: base + 1, mipLevelCount: 1, arrayLayerCount: 6 }) },
              { binding: 3, resource: hasM2 ? srcCube.createView({ dimension: '2d-array', baseMipLevel: base + 2, mipLevelCount: 1, arrayLayerCount: 6 }) : dummyM2.createView({ dimension: '2d-array', arrayLayerCount: 6 }) },
              { binding: 4, resource: hasM3 ? srcCube.createView({ dimension: '2d-array', baseMipLevel: base + 3, mipLevelCount: 1, arrayLayerCount: 6 }) : dummyM3.createView({ dimension: '2d-array', arrayLayerCount: 6 }) },
            ],
          }));
          const m1 = Math.max(1, srcDim >> 1);
          p2.dispatchWorkgroups(Math.ceil(m1 / 8), Math.ceil(m1 / 8), 6);
          p2.end();
        }

        // Stage 3A FIS across all 9 mips & 6 faces
        const fisBufs = [];
        const srcCubeView = srcCube.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mips, arrayLayerCount: 6 });
        const p3 = enc.beginComputePass();
        p3.setPipeline(pFis);
        for (let m = 0; m < mips; m++) {
          const dstDim = Math.max(1, size >> m);
          const ub = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          fisBufs.push(ub);
          const ab = new ArrayBuffer(32);
          new Uint32Array(ab).set([size, dstDim, m === 0 ? 1 : 48, 0], 0);
          new Float32Array(ab).set([m / (mips - 1), mips - 1, 0, 0], 4);
          device.queue.writeBuffer(ub, 0, ab);
          p3.setBindGroup(0, device.createBindGroup({
            layout: pFis.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: ub } },
              { binding: 1, resource: srcCubeView },
              { binding: 2, resource: sampler },
              { binding: 3, resource: specCube.createView({ dimension: '2d-array', baseMipLevel: m, mipLevelCount: 1, arrayLayerCount: 6 }) },
            ],
          }));
          p3.dispatchWorkgroups(Math.ceil(dstDim / 8), Math.ceil(dstDim / 8), 6);
        }
        p3.end();

        // Stage 3B L2 SH diffuse
        const uShP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const uShE = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uShP, 0, new Uint32Array([16, 4, 0, 0]));
        device.queue.writeBuffer(uShE, 0, new Uint32Array([diffSize, 0, 0, 0]));
        const pSh1 = enc.beginComputePass();
        pSh1.setPipeline(pShP);
        pSh1.setBindGroup(0, device.createBindGroup({
          layout: pShP.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uShP } },
            { binding: 1, resource: srcCubeView },
            { binding: 2, resource: sampler },
            { binding: 3, resource: { buffer: shBuf } },
          ],
        }));
        pSh1.dispatchWorkgroups(1, 1, 1);
        pSh1.end();
        const pSh2 = enc.beginComputePass();
        pSh2.setPipeline(pShE);
        pSh2.setBindGroup(0, device.createBindGroup({
          layout: pShE.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uShE } },
            { binding: 1, resource: { buffer: shBuf } },
            { binding: 2, resource: diffCube.createView({ dimension: '2d-array', arrayLayerCount: 6 }) },
          ],
        }));
        pSh2.dispatchWorkgroups(diffSize / 8, diffSize / 8, 6);
        pSh2.end();

        device.queue.submit([enc.finish()]);
        const valErr = await device.popErrorScope();

        let maxSpecErr = 0, maxDiffErr = 0, checkedSpecTexels = 0, checkedDiffTexels = 0;
        for (let m = 0; m < mips; m++) {
          const d = Math.max(1, size >> m);
          for (let f = 0; f < 6; f++) {
            const vals = await readRgba16fLayer(specCube, d, d, m, f);
            for (const v of vals) {
              const e = Math.abs(v - 1.0);
              if (e > maxSpecErr) maxSpecErr = e;
            }
            checkedSpecTexels += vals.length / 3;
          }
        }
        for (let f = 0; f < 6; f++) {
          const vals = await readRgba16fLayer(diffCube, diffSize, diffSize, 0, f);
          for (const v of vals) {
            const e = Math.abs(v - 1.0);
            if (e > maxDiffErr) maxDiffErr = e;
          }
          checkedDiffTexels += vals.length / 3;
        }

        // Also verify sky-dome solar-disk suppression when has_analytic_sun == 1 vs 0!
        async function measureSkyPeak(hasAnalyticSun) {
          const sTex = device.createTexture({ size: [64, 64, 6], format: 'rgba16float', usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.STORAGE_BINDING });
          const ub = device.createBuffer({ size: p.srcUniformBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const ab = new ArrayBuffer(p.srcUniformBytes);
          new Uint32Array(ab).set([1, 64, hasAnalyticSun ? 1 : 0, 0], 0);
          new Float32Array(ab).set([0, 0.7071, 0.7071, 1.0, 1, 1, 1, 0, 0, 0, 0, 0], 4);
          device.queue.writeBuffer(ub, 0, ab);
          const e2 = device.createCommandEncoder();
          const cp = e2.beginComputePass();
          cp.setPipeline(pSrc);
          cp.setBindGroup(0, device.createBindGroup({
            layout: pSrc.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: ub } },
              { binding: 1, resource: sampler },
              { binding: 2, resource: dummyPano.createView({ dimension: '2d' }) },
              { binding: 3, resource: whiteCube.createView({ dimension: 'cube', arrayLayerCount: 6 }) },
              { binding: 4, resource: sTex.createView({ dimension: '2d-array', arrayLayerCount: 6 }) },
            ],
          }));
          cp.dispatchWorkgroups(8, 8, 6);
          cp.end();
          device.queue.submit([e2.finish()]);
          let peak = 0;
          for (let f = 0; f < 6; f++) {
            const vals = await readRgba16fLayer(sTex, 64, 64, 0, f);
            for (const v of vals) if (v > peak) peak = v;
          }
          sTex.destroy(); ub.destroy();
          return peak;
        }
        const skyPeakNoSun = await measureSkyPeak(false);
        const skyPeakWithAnalyticSun = await measureSkyPeak(true);

        // Zero-key AmbientLight(0.9) preservation check: spherical mean E/pi == 0.9/PI with top > bottom sculpting!
        const targetE = 0.9 / Math.PI;
        const zkSrc = device.createTexture({ size: [64, 64, 6], mipLevelCount: 7, format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
        const zkDiff = device.createTexture({ size: [16, 16, 6], format: 'rgba16float', usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.STORAGE_BINDING });
        const zkU = device.createBuffer({ size: p.srcUniformBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const zkAb = new ArrayBuffer(p.srcUniformBytes);
        new Uint32Array(zkAb).set([0, 64, 0, 0], 0);
        new Float32Array(zkAb).set([
          0, 1, 0, 1.0,           // sun_dir + exposure
          1, 1, 1, 2.0,           // light_color + fold_mode=2 (zero-key!)
          0, 0, 0, 0,             // bg_tint
          targetE, targetE, targetE, 0, // folded_sky + has_hemi=0
          targetE, targetE, targetE, 0, // folded_ground
          0, 1, 0, 0,             // folded_up
        ], 4);
        device.queue.writeBuffer(zkU, 0, zkAb);
        const zkShP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(zkShP, 0, new Uint32Array([16, 0, 0, 0]));
        const zkEnc = device.createCommandEncoder();
        const zkp1 = zkEnc.beginComputePass();
        zkp1.setPipeline(pSrc);
        zkp1.setBindGroup(0, device.createBindGroup({
          layout: pSrc.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: zkU } },
            { binding: 1, resource: sampler },
            { binding: 2, resource: dummyPano.createView({ dimension: '2d' }) },
            { binding: 3, resource: whiteCube.createView({ dimension: 'cube', arrayLayerCount: 6 }) },
            { binding: 4, resource: zkSrc.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1, arrayLayerCount: 6 }) },
          ],
        }));
        zkp1.dispatchWorkgroups(8, 8, 6);
        zkp1.end();
        const zkp2 = zkEnc.beginComputePass();
        zkp2.setPipeline(pShP);
        zkp2.setBindGroup(0, device.createBindGroup({
          layout: pShP.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: zkShP } },
            { binding: 1, resource: zkSrc.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: 7, arrayLayerCount: 6 }) },
            { binding: 2, resource: sampler },
            { binding: 3, resource: { buffer: shBuf } },
          ],
        }));
        zkp2.dispatchWorkgroups(1, 1, 1);
        zkp2.end();
        const zkp3 = zkEnc.beginComputePass();
        zkp3.setPipeline(pShE);
        zkp3.setBindGroup(0, device.createBindGroup({
          layout: pShE.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uShE } },
            { binding: 1, resource: { buffer: shBuf } },
            { binding: 2, resource: zkDiff.createView({ dimension: '2d-array', arrayLayerCount: 6 }) },
          ],
        }));
        zkp3.dispatchWorkgroups(2, 2, 6);
        zkp3.end();
        device.queue.submit([zkEnc.finish()]);
        let zkAllSum = 0, zkAllCount = 0, zkTopMean = 0, zkBotMean = 0;
        for (let f = 0; f < 6; f++) {
          const vals = await readRgba16fLayer(zkDiff, 16, 16, 0, f);
          const fMean = vals.reduce((a, b) => a + b, 0) / vals.length;
          zkAllSum += fMean; zkAllCount++;
          if (f === 2) zkTopMean = fMean;
          if (f === 3) zkBotMean = fMean;
        }
        const zkSphericalMean = zkAllSum / zkAllCount;
        for (const t of [zkSrc, zkDiff, whiteCube, dummyPano, dummyM2, dummyM3, srcCube, specCube, diffCube]) t.destroy();
        for (const b of [zkU, zkShP, shBuf, uSrc, uShP, uShE, ...spdBufs, ...fisBufs]) b.destroy();
        return { valErr: valErr?.message ?? null, maxSpecErr, maxDiffErr, checkedSpecTexels, checkedDiffTexels, skyPeakNoSun, skyPeakWithAnalyticSun, targetE, zkSphericalMean, zkTopMean, zkBotMean };
      }`,
      {
        srcWgsl: COMPUTE_IBL_SOURCE_CUBE_WGSL,
        spdWgsl: COMPUTE_CUBE_SPD_MIP_WGSL,
        fisWgsl: COMPUTE_PMREM_FIS_CUBE_WGSL,
        shProjWgsl: COMPUTE_IBL_SH_PROJECT_WGSL,
        shEvalWgsl: COMPUTE_IBL_SH_EVAL_CUBE_WGSL,
        srcUniformBytes: SOURCE_CUBE_UNIFORM_BYTES,
      },
    );

    assert.equal(res.ok, true, JSON.stringify(res));
    const r = res.result;
    assert.equal(r.valErr, null, `GPU validation error: ${r.valErr}`);
    assert.ok(r.maxSpecErr < 0.01, `White-furnace specular drift ${r.maxSpecErr} across ${r.checkedSpecTexels} texels (6 faces x 9 mips)`);
    assert.ok(r.maxDiffErr < 0.01, `White-furnace L2 SH diffuse drift ${r.maxDiffErr} across ${r.checkedDiffTexels} texels`);
    assert.ok(r.skyPeakNoSun > 9.0, `sky-dome without analytic sun should include solar disk (>9), got ${r.skyPeakNoSun}`);
    assert.ok(r.skyPeakWithAnalyticSun < 4.5, `sky-dome WITH analytic sun must suppress 12-nit solar disk to avoid double-sun (<4.5), got ${r.skyPeakWithAnalyticSun}`);
    assert.ok(Math.abs(r.zkSphericalMean - r.targetE) < 0.015, `Zero-key spherical mean ${r.zkSphericalMean} must preserve ${r.targetE}`);
    assert.ok(r.zkTopMean > r.zkBotMean * 1.4, `Zero-key clay sculpting must brighten zenith (${r.zkTopMean}) over nadir (${r.zkBotMean})`);
  } finally {
    await session.close();
  }
});

test('F3D-VQ2.11 unit: flat-ambient/hemisphere folding, zero-key safety, JS immutability, and C1 0.85 bounce-only dielectric albedo shoulder', () => {
  // 1. Key-lit textbook scene: DirectionalLight(1.5) + AmbientLight(0.9)
  const amb = new THREE.AmbientLight(0xddeeff, 0.9);
  const dir = new THREE.DirectionalLight(0xffffff, 1.5);
  dir.position.set(5, 8, 6);
  const origAmbInt = amb.intensity;
  const origAmbR = amb.color.r;
  const keyFold = extractFoldableAmbientLights([amb, dir], {hasUserEnvironment: false, foldFlatAmbient: true});
  assert.equal(keyFold.active, true);
  assert.equal(keyFold.foldMode, 1);
  assert.equal(keyFold.foldedLightCount, 1);
  assert.equal(keyFold.directKeyCount, 1);
  assert.equal(keyFold.isZeroKeyScene, false);
  assert.equal(keyFold.indirectAlbedoCap, 0.85);
  assert.ok(Math.abs(keyFold.foldedAmbientRgb[2] - amb.color.b * 0.9) < 1e-5);
  // Strict JS immutability!
  assert.equal(amb.intensity, origAmbInt);
  assert.equal(amb.color.r, origAmbR);

  // 2. Zero-key ambient-only clay scene -> foldMode=2, exact E/pi preservation
  const zeroKey = extractFoldableAmbientLights([amb], {hasUserEnvironment: false, foldFlatAmbient: true});
  assert.equal(zeroKey.active, true);
  assert.equal(zeroKey.foldMode, 2);
  assert.equal(zeroKey.isZeroKeyScene, true);
  assert.ok(Math.abs(zeroKey.foldedSkyIrrad[2] - (amb.color.b * 0.9) / Math.PI) < 1e-5);
  assert.deepEqual(zeroKey.foldedSkyIrrad, zeroKey.foldedGroundIrrad);

  // 3. Strong emissive mesh counts as a key emitter (not zero-key)
  const emissiveMesh = new THREE.Mesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshStandardMaterial({color: 0x000000, emissive: 0xffffff, emissiveIntensity: 2.0}),
  );
  const withEmissive = extractFoldableAmbientLights([amb, emissiveMesh], {hasUserEnvironment: false, foldFlatAmbient: true});
  assert.equal(withEmissive.isZeroKeyScene, false);
  assert.equal(withEmissive.foldMode, 1);

  // 4. HemisphereLight preserves sky/ground polarity & world up direction
  const hemi = new THREE.HemisphereLight(0x88ccff, 0x442211, 1.2);
  hemi.position.set(0, 10, 0);
  const hemiFold = extractFoldableAmbientLights([hemi, dir], {hasUserEnvironment: false, foldFlatAmbient: true});
  assert.equal(hemiFold.hasHemiPolarity, true);
  assert.ok(hemiFold.foldedHemisphereSkyRgb[2] > hemiFold.foldedHemisphereGroundRgb[2]);
  assert.ok(Math.abs(hemiFold.hemiUp[1] - 1.0) < 1e-5);

  // 5. Explicit user scene.environment or foldFlatAmbient:false opt-out MUST disable folding
  assert.equal(extractFoldableAmbientLights([amb, dir], {hasUserEnvironment: true, foldFlatAmbient: true}).active, false);
  assert.equal(extractFoldableAmbientLights([amb, dir], {hasUserEnvironment: false, foldFlatAmbient: false}).active, false);

  // 6. Visual presets wire foldFlatAmbient & indirectAlbedoCap honestly (parity=false/1.0, studio/cinematic=true/0.85)
  assert.equal(resolveVisualPreset('parity').environment.foldFlatAmbient, false);
  assert.equal(resolveVisualPreset('parity').environment.indirectAlbedoCap, 1.0);
  assert.equal(resolveVisualPreset('studio').environment.foldFlatAmbient, true);
  assert.equal(resolveVisualPreset('studio').environment.indirectAlbedoCap, 0.85);
  assert.equal(resolveVisualPreset('cinematic').environment.foldFlatAmbient, true);
  assert.equal(resolveVisualPreset('cinematic').environment.indirectAlbedoCap, 0.85);

  // 7. Bounce-only C1 dielectric albedo shoulder (0.80 knee -> 0.85 asymptote)
  // Exact identity <= 0.80
  assert.deepEqual(applyBounceDielectricAlbedoShoulder([0.5, 0.6, 0.7], 0.0), [0.5, 0.6, 0.7]);
  assert.deepEqual(applyBounceDielectricAlbedoShoulder([0.8, 0.8, 0.8], 0.0), [0.8, 0.8, 0.8]);
  // Pure white dielectric (1, 1, 1) compresses smoothly to 0.84 (< 0.85!)
  const wOut = applyBounceDielectricAlbedoShoulder([1.0, 1.0, 1.0], 0.0);
  assert.ok(Math.abs(wOut[0] - 0.84) < 1e-5 && wOut[0] < 0.85, `Expected 0.84 for white dielectric, got ${wOut[0]}`);
  // Extreme HDR albedo stays strictly < 0.85
  const extremeOut = applyBounceDielectricAlbedoShoulder([10.0, 10.0, 10.0], 0.0);
  assert.ok(extremeOut[0] > 0.848 && extremeOut[0] < 0.85, `Asymptote must stay < 0.85, got ${extremeOut[0]}`);
  // C1 slope continuity at knee 0.80: derivative from right == 1.0
  const eps = 1e-4;
  const yPlus = applyBounceDielectricAlbedoShoulder([0.8 + eps, 0.8 + eps, 0.8 + eps], 0.0)[0];
  const slope = (yPlus - 0.8) / eps;
  assert.ok(Math.abs(slope - 1.0) < 0.01, `Expected C1 slope 1.0 at knee 0.80, got ${slope}`);
  // Metals (metallic >= 0.5) are 100% untouched!
  assert.deepEqual(applyBounceDielectricAlbedoShoulder([1.0, 1.0, 1.0], 0.5), [1.0, 1.0, 1.0]);
  assert.deepEqual(applyBounceDielectricAlbedoShoulder([1.0, 0.9, 0.8], 1.0), [1.0, 0.9, 0.8]);
  assert.ok(BOUNCE_DIELECTRIC_ALBEDO_SHOULDER_WGSL.includes('fn f3d_bounce_dielectric_albedo'));
});

test('F3D-VQ2.10 unit: continuous energy/nocturnal law smoothness, alpha-embed gate, Hi-Z percentile aerial scale & non-90° FOV rays', () => {
  // 1. Continuous Energy & Nocturnal Law smoothness/monotonicity sweep (ZERO abrupt step discontinuities!)
  let prevNoct = null, prevIbl = null, prevMaxExp = null;
  for (let i = 0; i <= 100; i++) {
    const sunIrr = (i / 100) * 2.0; // sweep dark -> sunlit smoothly
    const law = evaluateContinuousLightingLaw(
      { sunIrradiance: sunIrr, sunElevation: 0.4, backgroundLuma: 0.0, punctualEmissiveEnergy: 2.0 },
      { presetName: 'cinematic' },
    );
    assert.equal(law.calibration, 'heuristic-non-photometric');
    assert.equal(law.tintSunColor, false);
    if (prevNoct !== null) {
      assert.ok(law.nocturnalFactor <= prevNoct + 1e-6, `nocturnal must decrease monotonically with sunIrr: ${prevNoct} -> ${law.nocturnalFactor}`);
      assert.ok(Math.abs(law.nocturnalFactor - prevNoct) < 0.06, `abrupt nocturnal jump detected: ${prevNoct} -> ${law.nocturnalFactor}`);
      assert.ok(law.iblIntensity >= prevIbl - 1e-6, `iblIntensity must rise smoothly with sunIrr`);
      assert.ok(Math.abs(law.iblIntensity - prevIbl) < 0.06, `abrupt ibl jump: ${prevIbl} -> ${law.iblIntensity}`);
      assert.ok(law.maxExposure >= prevMaxExp - 1e-6, `maxExposure must rise smoothly with sunIrr`);
    }
    prevNoct = law.nocturnalFactor;
    prevIbl = law.iblIntensity;
    prevMaxExp = law.maxExposure;
  }

  // Dark nocturnal neon scene -> low-key floor in [0.08, 0.20] & moderated maxExposure!
  const neonLaw = evaluateContinuousLightingLaw(
    { sunIrradiance: 0, sunElevation: 0.5, backgroundLuma: 0.001, punctualEmissiveEnergy: 5.0 },
    { presetName: 'cinematic' },
  );
  assert.ok(neonLaw.nocturnalFactor >= 0.9, `expected nocturnalFactor>=0.9, got ${neonLaw.nocturnalFactor}`);
  assert.ok(neonLaw.iblIntensity >= 0.08 && neonLaw.iblIntensity <= 0.20, `nocturnal floor=${neonLaw.iblIntensity}`);
  assert.ok(neonLaw.maxExposure <= 1.5, `moderated maxExposure=${neonLaw.maxExposure}`);

  // Explicit overrides
  assert.equal(evaluateContinuousLightingLaw({}, { autoIblOverride: 'none' }).iblIntensity, 0);
  assert.equal(evaluateContinuousLightingLaw({ sunIrradiance: 4 }, { autoIblOverride: 'nocturnal' }).nocturnalFactor, 1);
  assert.equal(evaluateContinuousLightingLaw({ sunIrradiance: 4 }, { autoIblOverride: 'twilight' }).twilightFactor, 1);

  // 2. Transparent & Alpha-Canvas Safety Gate
  const normalCine = evaluateContinuousLightingLaw({ sunIrradiance: 2 }, { presetName: 'cinematic', hasUserBackground: false, isCompositedAlpha: false });
  assert.equal(normalCine.paintSkyBackdrop, true);
  const alphaEmbed = evaluateContinuousLightingLaw({ sunIrradiance: 2 }, { presetName: 'cinematic', hasUserBackground: false, isCompositedAlpha: true });
  assert.equal(alphaEmbed.paintSkyBackdrop, false, 'alpha:true embed MUST NEVER paint opaque sky backdrop!');
  const userBg = evaluateContinuousLightingLaw({ sunIrradiance: 2 }, { presetName: 'cinematic', hasUserBackground: true, isCompositedAlpha: false });
  assert.equal(userBg.paintSkyBackdrop, false, 'explicit scene.background MUST suppress auto sky backdrop!');

  // 3. Hi-Z percentile aerial scale: tight hero + giant ground plane stays 0, distant mountain vista ramps smoothly
  const heroWithGiantGround = [
    ...Array(48).fill(3.5),   // tight hero filling 75% of screen
    ...Array(10).fill(8.0),   // nearby ground
    ...Array(6).fill(400.0),  // distant edge of giant ground plane
  ];
  const heroScale = computeAerialPerspectiveScaleFromDepths(heroWithGiantGround, { far: 500, enabled: true, presetName: 'cinematic' });
  assert.equal(heroScale.aerialStrength, 0, `tight hero with giant ground plane must stay haze-free, got ${JSON.stringify(heroScale)}`);

  const mountainVista = [...Array(16).fill(15), ...Array(48).fill(120)];
  const vistaScale = computeAerialPerspectiveScaleFromDepths(mountainVista, { far: 300, enabled: true, presetName: 'cinematic' });
  assert.equal(vistaScale.aerialStrength, 1, `mountain vista should get full aerial haze, got ${JSON.stringify(vistaScale)}`);
  assert.ok(vistaScale.aerialMaxDist >= 150);

  const studioDisabled = computeAerialPerspectiveScaleFromDepths(mountainVista, { far: 300, enabled: true, presetName: 'studio' });
  assert.equal(studioDisabled.aerialStrength, 0, 'studio preset disables aerial haze');

  // 4. Non-90° FOV ray reconstruction & Hillaire non-linear horizon UV roundtrip
  const wideRay = reconstructAtmosphereViewRay(1.0, 0.5, { tanHalfFovX: Math.tan(Math.PI / 3), tanHalfFovY: Math.tan(Math.PI / 4) });
  const narrowRay = reconstructAtmosphereViewRay(1.0, 0.5, { tanHalfFovX: Math.tan(Math.PI / 12), tanHalfFovY: Math.tan(Math.PI / 16) });
  assert.ok(wideRay[0] > narrowRay[0] * 2.5, `wide ray X (${wideRay[0]}) must be much wider than narrow ray X (${narrowRay[0]})`);
  const orthoRay = reconstructAtmosphereViewRay(0.9, 0.1, { orthographic: true });
  assert.deepEqual(orthoRay, [0, 0, -1]);

  for (const dir of [[0, 1, 0], [0.6, 0.05, -0.798], [-0.4, 0.5, 0.768], [0.2, -0.3, -0.93]]) {
    const l = Math.hypot(...dir);
    const dn = dir.map(c => c / l);
    const [u, v] = hillaireSkyViewUvFromDir(dn);
    const rt = hillaireDirFromSkyViewUv(u, v);
    const dot = dn[0] * rt[0] + dn[1] * rt[1] + dn[2] * rt[2];
    assert.ok(dot > 0.9999, `Hillaire UV roundtrip drifted for ${dn}: dot=${dot}`);
  }
});

test('F3D-VQ2.23 unit: Log-Z froxel slice round-trip, dual-lobe HG energy normalization, void-hero auto-bypass & Metal-3 WGSL validation', async () => {
  assert.deepEqual(FROXEL_DESKTOP_DIMS, [96, 54, 48]);
  assert.deepEqual(FROXEL_MOBILE_DIMS, [64, 36, 32]);
  for (const [near, far] of [[0.25, 64.0], [0.5, 120.0], [1.0, 96.0]]) {
    assert.ok(Math.abs(froxelSliceToDepth(0, near, far) - near) < 1e-6);
    assert.ok(Math.abs(froxelSliceToDepth(1, near, far) - far) < 1e-4);
    for (let i = 0; i <= 10; i++) {
      const s = i / 10;
      const d = froxelSliceToDepth(s, near, far);
      const rt = froxelDepthToSlice(d, near, far);
      assert.ok(Math.abs(rt - s) < 1e-5, `Log-Z slice roundtrip failed: near=${near} far=${far} s=${s} rt=${rt}`);
    }
  }
  // Dual-lobe Henyey-Greenstein energy normalization (sphere integral == 1.0)
  let hgIntegral = 0;
  const Nmu = 2000;
  const dmu = 2.0 / Nmu;
  for (let i = 0; i < Nmu; i++) {
    const mu = -1.0 + (i + 0.5) * dmu;
    hgIntegral += 2.0 * Math.PI * evaluateDualLobeHgPhase(mu, 0.72, -0.25, 0.80) * dmu;
  }
  assert.ok(Math.abs(hgIntegral - 1.0) < 0.002, `Dual-lobe HG integral must equal 1.0, got ${hgIntegral}`);
  assert.ok(
    evaluateDualLobeHgPhase(0.95) > evaluateDualLobeHgPhase(-0.5) * 10.0,
    'Dual-lobe HG must exhibit strong forward Mie scattering peak',
  );
  // Void-hero bypass, preset gating & inverse scene-scale density normalization
  assert.equal(computeFroxelSceneDensityAndGate({ zP75: 20, validRatio: 0.8, presetName: 'studio' }).active, false);
  assert.equal(computeFroxelSceneDensityAndGate({ zP75: 20, validRatio: 0.8, presetName: 'parity' }).active, false);
  assert.equal(computeFroxelSceneDensityAndGate({ zP75: 20, validRatio: 0.8, hasUserFog: true }).active, false);
  assert.equal(computeFroxelSceneDensityAndGate({ zP75: 20, validRatio: 0.8, isCompositedAlpha: true }).active, false);
  assert.equal(computeFroxelSceneDensityAndGate({ zP75: 3.5, validRatio: 0.25 }).active, false, 'tight void hero must bypass froxel fog');
  const hallGate = computeFroxelSceneDensityAndGate({ zP75: 14.0, validRatio: 0.85 });
  const vistaGate = computeFroxelSceneDensityAndGate({ zP75: 75.0, validRatio: 0.55 });
  assert.equal(hallGate.active, true, 'architectural hall must activate froxel god rays');
  assert.equal(vistaGate.active, true, 'outdoor vista must activate froxel god rays');
  assert.ok(
    hallGate.baseDensity > vistaGate.baseDensity * 2.5,
    `density must scale inversely with scene depth: hall=${hallGate.baseDensity} vs vista=${vistaGate.baseDensity}`,
  );
  // Compile both froxel WGSL shaders on live Apple Metal-3 GPU
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      { name: 'froxel_inject_reproject', code: TEX_FROXEL_INJECT_REPROJECT_WGSL, computeEntryPoints: ['main'] },
      { name: 'froxel_integrate', code: TEX_FROXEL_INTEGRATE_WGSL, computeEntryPoints: ['main'] },
    ]);
    assert.equal(val.ok, true, `Froxel WGSL validation failed: ${JSON.stringify(val)}`);
  } finally {
    await session.close();
  }
});
