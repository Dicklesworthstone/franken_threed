/**
 * Opt-in Visual Quality Preset contract for FrankenThreeD (`--visual-preset`).
 *
 * Honesty & Parity Contract (AGENTS.md "The Four Promises" & Honesty Rule #7):
 * - Default preset is ALWAYS `"parity"` — faithful to Three.js r186 with ZERO
 *   post-processing, shading, or tone-mapping overrides.
 * - `"studio"` and `"cinematic"` are strictly opt-in visual upgrades that
 *   explicitly mark `isParity: false` and `allowParityBenchmarkClaim: false`.
 * - Non-parity presets are recorded in `renderer.info.f3d.visualPreset` and
 *   build manifests so they can never be confused with parity outputs or
 *   head-to-head parity speedup claims.
 */

export class F3DVisualPresetError extends Error {
  constructor(code, message) {
    super(`${code}: ${message}`);
    this.name = "F3DVisualPresetError";
    this.code = code;
  }
}

export const VISUAL_PRESET_NAMES = Object.freeze(["parity", "studio", "cinematic"]);

/**
 * Exact W3C CSS Color 4 linear sRGB (Rec.709) -> linear Display-P3 3x3 matrix,
 * stored in column-major order matching `animationOutputColorMatrix`.
 */
export const LINEAR_SRGB_TO_DISPLAY_P3_MATRIX = Object.freeze([
  0.822461969, 0.033194199, 0.017082631,
  0.177538031, 0.966805801, 0.072397441,
  0.000000000, 0.000000000, 0.910519928,
]);

const PRESETS = Object.freeze({
  parity: Object.freeze({
    name: "parity",
    isParity: true,
    allowParityBenchmarkClaim: true,
    output: Object.freeze({
      toneMappingOverride: null,
      dither: "none",
      preferDisplayP3: false,
      preferExtendedHdr: false,
      outputColorMatrix: null,
    }),
    exposure: Object.freeze({
      auto: false,
      keyValue: 0.18,
      minExposure: 1.0,
      maxExposure: 1.0,
      speedUp: 1.0,
      speedDown: 1.0,
    }),
    bloom: Object.freeze({
      mode: "separable-box",
      karisWeighting: false,
      threshold: 1.0,
      softKnee: 0.5,
      strength: 0.0,
    }),
    shadows: Object.freeze({
      filter: "pcf3x3",
      lightSize: 1.0,
      texelSnapCascades: false,
      contactShadows: false,
      cascades: 1,
      cascadeLambda: 0.72,
      temporalPcss: false,
      staticCache: false,
    }),
    material: Object.freeze({
      specularAA: "source",
      specularAAVariance: 0.0,
      specularAAThreshold: 0.0,
      multiScattering: "source",
    }),
    ao: Object.freeze({
      mode: "none",
      slices: 0,
      stepsPerSlice: 0,
      bentNormals: false,
      ssgi: false,
      ssgiStrength: 0.0,
    }),
    environment: Object.freeze({
      autoIbl: "none",
      autoIblIntensity: 0.0,
      scattering: "single",
    }),
    textures: Object.freeze({
      minAnisotropy: 1,
    }),
    taa: Object.freeze({ enabled: false, rcasSharpness: 2.0, renderScale: 1.0 }),
    ssr: Object.freeze({ enabled: false, maxRoughness: 0.0 }),
    atmosphere: Object.freeze({ enabled: false, froxelFog: false }),
  }),
  studio: Object.freeze({
    name: "studio",
    isParity: false,
    allowParityBenchmarkClaim: false,
    output: Object.freeze({
      toneMappingOverride: "agx",
      dither: "blue-noise-triangular",
      preferDisplayP3: true,
      preferExtendedHdr: true,
      outputColorMatrix: LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
    }),
    exposure: Object.freeze({
      auto: true,
      keyValue: 0.18,
      minExposure: 0.35,
      maxExposure: 3.0,
      speedUp: 2.0,
      speedDown: 4.0,
    }),
    bloom: Object.freeze({
      mode: "dual-kawase-karis",
      karisWeighting: true,
      threshold: 1.0,
      softKnee: 0.5,
      strength: 0.35,
    }),
    shadows: Object.freeze({
      filter: "pcss",
      lightSize: 2.0,
      texelSnapCascades: true,
      contactShadows: true,
      cascades: 3,
      cascadeLambda: 0.72,
      temporalPcss: true,
      staticCache: true,
    }),
    material: Object.freeze({
      specularAA: "kaplanyan-hill",
      specularAAVariance: 0.15,
      specularAAThreshold: 0.18,
      multiScattering: "multiple",
    }),
    ao: Object.freeze({
      mode: "xegtao",
      slices: 3,
      stepsPerSlice: 3,
      bentNormals: true,
      ssgi: true,
      ssgiSlices: 2,
      ssgiSteps: 4,
      ssgiStrength: 0.85,
    }),
    environment: Object.freeze({
      autoIbl: "studio-softbox",
      autoIblIntensity: 1.0,
      scattering: "multiple",
    }),
    textures: Object.freeze({
      minAnisotropy: 8,
    }),
    taa: Object.freeze({ enabled: true, rcasSharpness: 0.35, renderScale: 1.0 }),
    ssr: Object.freeze({ enabled: true, maxRoughness: 0.55 }),
    atmosphere: Object.freeze({ enabled: false, froxelFog: false }),
  }),
  cinematic: Object.freeze({
    name: "cinematic",
    isParity: false,
    allowParityBenchmarkClaim: false,
    output: Object.freeze({
      toneMappingOverride: "agx",
      dither: "blue-noise-triangular",
      preferDisplayP3: true,
      preferExtendedHdr: true,
      outputColorMatrix: LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
    }),
    exposure: Object.freeze({
      auto: true,
      keyValue: 0.18,
      minExposure: 0.35,
      maxExposure: 3.0,
      speedUp: 2.0,
      speedDown: 4.0,
    }),
    bloom: Object.freeze({
      mode: "dual-kawase-karis",
      karisWeighting: true,
      threshold: 0.9,
      softKnee: 0.6,
      strength: 0.5,
    }),
    shadows: Object.freeze({
      filter: "pcss",
      lightSize: 3.5,
      texelSnapCascades: true,
      contactShadows: true,
      cascades: 3,
      cascadeLambda: 0.75,
      temporalPcss: true,
      staticCache: true,
    }),
    material: Object.freeze({
      specularAA: "kaplanyan-hill",
      specularAAVariance: 0.2,
      specularAAThreshold: 0.2,
      multiScattering: "multiple",
    }),
    ao: Object.freeze({
      mode: "xegtao",
      slices: 4,
      stepsPerSlice: 4,
      bentNormals: true,
      ssgi: true,
      ssgiSlices: 3,
      ssgiSteps: 5,
      ssgiStrength: 1.15,
    }),
    environment: Object.freeze({
      autoIbl: "sky-dome",
      autoIblIntensity: 1.0,
      scattering: "multiple",
    }),
    textures: Object.freeze({
      minAnisotropy: 16,
    }),
    taa: Object.freeze({ enabled: true, rcasSharpness: 0.2, renderScale: 1.0 }),
    ssr: Object.freeze({ enabled: true, maxRoughness: 0.65 }),
    atmosphere: Object.freeze({ enabled: true, froxelFog: true }),
  }),
});

/**
 * Resolves and validates a visual preset name (defaults to `"parity"`).
 * @param {string | undefined | null} name
 */
export function resolveVisualPreset(name = "parity") {
  const raw = name && typeof name === "object" && typeof name.name === "string" ? name.name : name;
  const key = raw === undefined || raw === null ? "parity" : String(raw).trim().toLowerCase();
  if (!Object.hasOwn(PRESETS, key)) {
    throw new F3DVisualPresetError(
      "F3D_VISUAL_PRESET_INVALID",
      `Unknown visual preset "${name}". Expected one of: ${VISUAL_PRESET_NAMES.join(", ")}`,
    );
  }
  return PRESETS[key];
}

/**
 * Returns immutable provenance metadata suitable for `renderer.info.f3d.visualPreset`
 * and build manifests.
 */
export function visualPresetProvenance(presetOrName = "parity") {
  const preset =
    typeof presetOrName === "string" || presetOrName == null
      ? resolveVisualPreset(presetOrName)
      : resolveVisualPreset(presetOrName.name);
  return Object.freeze({
    name: preset.name,
    isParity: preset.isParity,
    allowParityBenchmarkClaim: preset.allowParityBenchmarkClaim,
    dither: preset.output.dither,
    bloomMode: preset.bloom.mode,
    shadowFilter: preset.shadows.filter,
    specularAA: preset.material.specularAA,
    multiScattering: preset.material.multiScattering,
    aoMode: preset.ao.mode,
    ssgi: preset.ao.ssgi === true,
    autoIbl: preset.environment.autoIbl,
    minAnisotropy: preset.textures.minAnisotropy,
    autoExposure: preset.exposure.auto,
  });
}

/**
 * Enforces the Four-Promises honesty guard: non-parity visual presets must
 * never be submitted as r186 parity benchmark or pixel-parity evidence.
 */
export function assertParityHonestyGuard(presetOrName, claimKind = "parity-benchmark") {
  const preset =
    typeof presetOrName === "string" || presetOrName == null
      ? resolveVisualPreset(presetOrName)
      : resolveVisualPreset(presetOrName.name);
  if (!preset.allowParityBenchmarkClaim) {
    throw new F3DVisualPresetError(
      "F3D_VISUAL_PRESET_HONESTY_GUARD",
      `Visual preset "${preset.name}" is an opt-in visual upgrade (isParity=false) and cannot be used for "${claimKind}" claims. Use --visual-preset parity.`,
    );
  }
  return true;
}

/**
 * Computes a texel-snapped orthographic shadow projection + view matrix pair
 * (column-major 16-element Float64Array) to eliminate directional/cascade shadow
 * swimming during camera motion.
 *
 * Snaps the world-origin translation in light clip space to integer multiples
 * of the shadow map texel width/height.
 */
export function snapDirectionalShadowViewProjection(
  viewProjection,
  shadowMapWidth,
  shadowMapHeight = shadowMapWidth,
) {
  if (!viewProjection || viewProjection.length !== 16) {
    throw new F3DVisualPresetError("F3D_SHADOW_SNAP_INVALID", "Expected 16-element column-major matrix");
  }
  if (!Number.isSafeInteger(shadowMapWidth) || shadowMapWidth < 1 || !Number.isSafeInteger(shadowMapHeight) || shadowMapHeight < 1) {
    throw new F3DVisualPresetError("F3D_SHADOW_SNAP_INVALID", "Shadow map dimensions must be positive integers");
  }
  const out = Float64Array.from(viewProjection);
  // World origin (0,0,0,1) in clip space is column 3 (indices 12, 13, 14, 15).
  const w = Math.abs(out[15]) > 1e-12 ? out[15] : 1.0;
  const originNdcX = out[12] / w;
  const originNdcY = out[13] / w;

  const halfW = shadowMapWidth * 0.5;
  const halfH = shadowMapHeight * 0.5;
  const texelX = originNdcX * halfW;
  const texelY = originNdcY * halfH;
  const snapOffsetNdcX = (Math.round(texelX) - texelX) / halfW;
  const snapOffsetNdcY = (Math.round(texelY) - texelY) / halfH;

  out[12] += snapOffsetNdcX * w;
  out[13] += snapOffsetNdcY * w;
  return out;
}
