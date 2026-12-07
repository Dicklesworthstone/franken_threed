import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {buildApplication} from './build_application.mjs';
import {createGpuVisualQualityPipeline} from './gpu_visual_pipeline.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('buildApplication bundles f3d_visual/* ONLY for opt-in studio/cinematic presets (zero bytes added to parity)', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-visual-preset-build-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const ok = 1;\n', 'utf8');

  const parityRes = await buildApplication(entry, path.join(tmp, 'out_parity'), {visualPreset: 'parity'});
  assert.equal(parityRes.visualPreset.isParity, true);
  assert.equal(parityRes.emittedFiles.some(f => f.startsWith('f3d_visual/')), false);

  const cinRes = await buildApplication(entry, path.join(tmp, 'out_cinematic'), {visualPreset: 'cinematic'});
  assert.equal(cinRes.visualPreset.isParity, false);
  assert.equal(cinRes.visualPreset.allowParityBenchmarkClaim, false);
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_visual_pipeline.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_xegtao.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_taa_rcas.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_hiz_ssr.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_atmosphere_froxel.mjs'));
});

test('createGpuVisualQualityPipeline compiles zero opt-in passes in parity mode and compiles all studio/cinematic pipelines cleanly on real Apple Metal-3 GPU', async () => {
  // 1. Parity mode: zero extra pipelines, zero jitter, zero device calls required
  const parityPipe = await createGpuVisualQualityPipeline(null, {visualPreset: 'parity'});
  assert.equal(parityPipe.isParity, true);
  assert.equal(parityPipe.allowParityBenchmarkClaim, true);
  assert.deepEqual(parityPipe.activePasses, []);
  assert.deepEqual(parityPipe.jitterForFrame(5), [0, 0]);

  // 2. Real Apple Metal-3 hardware WebGPU compilation of ALL cinematic compute pipelines together!
  const session = await launchChromeWebGpuSession();
  try {
    // Verify all 10 cinematic WGSL shaders compile into live GPUComputePipelines together on real Apple Metal-3 GPU
    const {
      XEGTAO_DEPTH_PREFILTER_WGSL,
      XEGTAO_MAIN_WGSL,
      XEGTAO_DENOISE_WGSL,
      SCREEN_SPACE_CONTACT_SHADOWS_WGSL,
    } = await import('./gpu_xegtao.mjs');
    const {TAA_RESOLVE_WGSL, RCAS_SHARPEN_WGSL} = await import('./gpu_taa_rcas.mjs');
    const {HIZ_SSR_COMPUTE_WGSL} = await import('./gpu_hiz_ssr.mjs');
    const {
      ATMOSPHERE_TRANSMITTANCE_LUT_WGSL,
      ATMOSPHERE_SKY_VIEW_LUT_WGSL,
      FROXEL_SCATTER_MARCH_WGSL,
    } = await import('./gpu_atmosphere_froxel.mjs');

    const val = await session.verifyWgslModules([
      {name: 'xegtaoDepth', code: XEGTAO_DEPTH_PREFILTER_WGSL, computeEntryPoints: ['main']},
      {name: 'xegtaoMain', code: XEGTAO_MAIN_WGSL, computeEntryPoints: ['main']},
      {name: 'xegtaoDenoise', code: XEGTAO_DENOISE_WGSL, computeEntryPoints: ['main']},
      {name: 'contactShadows', code: SCREEN_SPACE_CONTACT_SHADOWS_WGSL, computeEntryPoints: ['main']},
      {name: 'hizSsr', code: HIZ_SSR_COMPUTE_WGSL, computeEntryPoints: ['main']},
      {name: 'atmosphereTransmittance', code: ATMOSPHERE_TRANSMITTANCE_LUT_WGSL, computeEntryPoints: ['main']},
      {name: 'atmosphereSkyView', code: ATMOSPHERE_SKY_VIEW_LUT_WGSL, computeEntryPoints: ['main']},
      {name: 'froxelFog', code: FROXEL_SCATTER_MARCH_WGSL, computeEntryPoints: ['main']},
      {name: 'taaResolve', code: TAA_RESOLVE_WGSL, computeEntryPoints: ['main']},
      {name: 'rcasSharpen', code: RCAS_SHARPEN_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result.length, 10);
    for (const m of val.result) {
      assert.equal(m.ok, true, `Cinematic pipeline ${m.name} failed on Apple Metal-3: ${JSON.stringify(m)}`);
    }

    // 3. Verify orchestrator selects exact pass sets for studio (7 passes) vs cinematic (10 passes)
    const mockDevice = {
      createShaderModule: d => d,
      createComputePipelineAsync: async d => ({label: d.label}),
    };
    const studio = await createGpuVisualQualityPipeline(mockDevice, {visualPreset: 'studio'});
    assert.equal(studio.isParity, false);
    assert.equal(studio.allowParityBenchmarkClaim, false);
    assert.equal(studio.activePasses.length, 7);
    assert.ok(!studio.activePasses.includes('froxel-volumetric-fog'));
    const [jx, jy] = studio.jitterForFrame(0);
    assert.ok(jx !== 0 || jy !== 0);

    const cinematic = await createGpuVisualQualityPipeline(mockDevice, {visualPreset: 'cinematic'});
    assert.equal(cinematic.isParity, false);
    assert.equal(cinematic.activePasses.length, 10);
    assert.ok(cinematic.activePasses.includes('froxel-volumetric-fog'));
    assert.ok(cinematic.activePasses.includes('atmosphere-sky-view'));
    cinematic.dispose();
    assert.deepEqual(cinematic.jitterForFrame(0), [0, 0]);
  } finally {
    await session.close();
  }
});
