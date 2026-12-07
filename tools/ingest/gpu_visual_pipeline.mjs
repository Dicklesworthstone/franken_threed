/**
 * Unified Opt-In WebGPU Visual Quality Pipeline Orchestrator
 * (`tools/ingest/gpu_visual_pipeline.mjs`).
 *
 * Connects the individual hardware-verified opt-in compute modules
 * (`gpu_xegtao.mjs`, `gpu_taa_rcas.mjs`, `gpu_hiz_ssr.mjs`,
 * `gpu_atmosphere_froxel.mjs`) to `--visual-preset studio|cinematic` in ONE
 * cohesive lifecycle owner while keeping `--visual-preset parity` strictly
 * zero-overhead (compiles 0 opt-in pipelines).
 *
 * Honesty contract: every non-parity pipeline exposes
 * `isParity: false, allowParityBenchmarkClaim: false` and can never be
 * confused with Three.js r186 parity runs.
 */

import {resolveVisualPreset, visualPresetProvenance} from './visual_preset.mjs';
import {
  XEGTAO_DEPTH_PREFILTER_WGSL,
  XEGTAO_MAIN_WGSL,
  XEGTAO_DENOISE_WGSL,
  SCREEN_SPACE_CONTACT_SHADOWS_WGSL,
} from './gpu_xegtao.mjs';
import {TAA_RESOLVE_WGSL, RCAS_SHARPEN_WGSL, haltonJitterPx} from './gpu_taa_rcas.mjs';
import {HIZ_SSR_COMPUTE_WGSL} from './gpu_hiz_ssr.mjs';
import {
  ATMOSPHERE_TRANSMITTANCE_LUT_WGSL,
  ATMOSPHERE_SKY_VIEW_LUT_WGSL,
  FROXEL_SCATTER_MARCH_WGSL,
} from './gpu_atmosphere_froxel.mjs';

/**
 * Compiles the exact set of opt-in compute pipelines enabled by `visualPreset`
 * on a caller-owned `GPUDevice`. Under `"parity"` (default), zero opt-in
 * pipelines are compiled.
 */
export async function createGpuVisualQualityPipeline(device, {visualPreset = 'parity'} = {}) {
  const preset = resolveVisualPreset(visualPreset);
  const provenance = visualPresetProvenance(preset);

  if (preset.isParity) {
    return Object.freeze({
      preset,
      provenance,
      isParity: true,
      allowParityBenchmarkClaim: true,
      activePasses: Object.freeze([]),
      pipelines: Object.freeze({}),
      jitterForFrame() {
        return [0, 0];
      },
      dispose() {},
    });
  }

  if (!device || typeof device.createShaderModule !== 'function' || typeof device.createComputePipelineAsync !== 'function') {
    throw new TypeError('F3D_VISUAL_PIPELINE_DEVICE: valid WebGPU GPUDevice is required');
  }

  const specs = [];
  const activePasses = [];

  if (preset.ao.mode === 'xegtao') {
    activePasses.push('xegtao-depth', 'xegtao-main', 'xegtao-denoise');
    specs.push(
      ['xegtaoDepth', XEGTAO_DEPTH_PREFILTER_WGSL],
      ['xegtaoMain', XEGTAO_MAIN_WGSL],
      ['xegtaoDenoise', XEGTAO_DENOISE_WGSL],
    );
  }
  if (preset.shadows.contactShadows) {
    activePasses.push('contact-shadows');
    specs.push(['contactShadows', SCREEN_SPACE_CONTACT_SHADOWS_WGSL]);
  }
  if (preset.ssr.enabled) {
    activePasses.push('hiz-ssr');
    specs.push(['hizSsr', HIZ_SSR_COMPUTE_WGSL]);
  }
  if (preset.atmosphere.enabled) {
    activePasses.push('atmosphere-transmittance', 'atmosphere-sky-view');
    specs.push(
      ['atmosphereTransmittance', ATMOSPHERE_TRANSMITTANCE_LUT_WGSL],
      ['atmosphereSkyView', ATMOSPHERE_SKY_VIEW_LUT_WGSL],
    );
  }
  if (preset.atmosphere.froxelFog) {
    activePasses.push('froxel-volumetric-fog');
    specs.push(['froxelFog', FROXEL_SCATTER_MARCH_WGSL]);
  }
  if (preset.taa.enabled) {
    activePasses.push('taa-resolve', 'rcas-sharpen');
    specs.push(['taaResolve', TAA_RESOLVE_WGSL], ['rcasSharpen', RCAS_SHARPEN_WGSL]);
  }

  const compiled = await Promise.all(
    specs.map(async ([key, code]) => {
      const module = device.createShaderModule({label: `f3d-visual-${key}`, code});
      const pipeline = await device.createComputePipelineAsync({
        label: `f3d-visual-${key}`,
        layout: 'auto',
        compute: {module, entryPoint: 'main'},
      });
      return [key, pipeline];
    }),
  );

  const pipelines = Object.freeze(Object.fromEntries(compiled));
  let disposed = false;

  return Object.freeze({
    preset,
    provenance,
    isParity: false,
    allowParityBenchmarkClaim: false,
    activePasses: Object.freeze(activePasses),
    pipelines,
    jitterForFrame(frameIndex) {
      if (disposed || !preset.taa.enabled) return [0, 0];
      return haltonJitterPx(frameIndex >>> 0, 16);
    },
    get disposed() {
      return disposed;
    },
    dispose() {
      disposed = true;
    },
  });
}
