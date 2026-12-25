/**
 * Visual Quality Preset contract for FrankenThreeD (`--visual-preset`).
 *
 * Honesty & Parity Contract (AGENTS.md "The Four Promises" & Honesty Rule #7):
 * - Browser builds automatically select forward Studio for eligible displays.
 *   Low-level rendering and explicit parity builds retain source output.
 * - `"studio"` and `"cinematic"` are visual upgrades that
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
export const VISUAL_STAGING_MODES = Object.freeze(["none", "shadows", "full", "ground"]);
export const VISUAL_IDLE_REFINE_MODES = Object.freeze(["auto", "off"]);
export const AGX_LOOK_MODES = Object.freeze(["none", "medium-high", "punchy"]);
export const AGX_LOOK_PARAMS = Object.freeze({
  none: Object.freeze({ code: 0, slope: 1.0, power: 1.0, saturation: 1.0 }),
  "medium-high": Object.freeze({ code: 1, slope: 1.0, power: 1.10, saturation: 1.10 }),
  punchy: Object.freeze({ code: 2, slope: 1.0, power: 1.28, saturation: 1.25 }),
});

/**
 * Resolves and validates an AgX creative AscCDL look (`"none" | "medium-high" | "punchy"`).
 * Strictly `"none"` under `--visual-preset parity`.
 */
export function resolveAgxLook(look, presetOrName = "parity") {
  const preset = typeof presetOrName === "object" && presetOrName !== null
    ? presetOrName
    : resolveVisualPreset(presetOrName);
  if (look === undefined || look === null || look === "") {
    return preset.isParity ? "none" : (preset.output?.agxLook ?? "none");
  }
  const normalized = String(look).trim().toLowerCase();
  if (!AGX_LOOK_MODES.includes(normalized)) {
    throw new RangeError(
      `Unknown AgX look "${look}". Expected one of: ${AGX_LOOK_MODES.join(", ")}`,
    );
  }
  return preset.isParity ? "none" : normalized;
}

// Ease the Punchy power curve toward identity in low midtones. A single
// peak-channel weight protects saturated highlights and leaves black intact.
export const AGX_PUNCHY_SHADOW_WGSL = /* wgsl */ `
fn f3d_punchy_shadow(s: vec3<f32>, graded: vec3<f32>) -> vec3<f32> {
  let peak = max(s.r, max(s.g, s.b));
  let weight = smoothstep(0.03, 0.17, peak) * (1.0 - smoothstep(0.17, 0.75, peak));
  return mix(graded, s, weight);
}
`;

/** Reference for the F3D creative looks in AgX display-gamma space, before pow(..., 2.2). */
export function applyAgxCdlLook(rgb, look = "none") {
  const p = AGX_LOOK_PARAMS[look] ?? AGX_LOOK_PARAMS.none;
  if (p.code === 0) return [rgb[0], rgb[1], rgb[2]];
  const c0 = Math.max(0, Math.min(1, rgb[0] * p.slope));
  const c1 = Math.max(0, Math.min(1, rgb[1] * p.slope));
  const c2 = Math.max(0, Math.min(1, rgb[2] * p.slope));
  const peak = Math.max(c0, c1, c2);
  const w = p === AGX_LOOK_PARAMS.punchy
    ? smoothstepLaw(0.03, 0.17, peak) * (1 - smoothstepLaw(0.17, 0.75, peak)) : 0;
  const grade = c => Math.pow(c, p.power) * (1 - w) + c * w;
  const p0 = grade(c0), p1 = grade(c1), p2 = grade(c2);
  const luma = 0.2126 * p0 + 0.7152 * p1 + 0.0722 * p2;
  return [
    Math.max(0, Math.min(1, luma + (p0 - luma) * p.saturation)),
    Math.max(0, Math.min(1, luma + (p1 - luma) * p.saturation)),
    Math.max(0, Math.min(1, luma + (p2 - luma) * p.saturation)),
  ];
}
export const AUTO_IBL_MODES = Object.freeze([
  "auto",
  "none",
  "studio-softbox",
  "sky-dome",
  "twilight",
  "nocturnal",
]);

function smoothstepLaw(edge0, edge1, x) {
  if (edge1 === edge0) return x < edge0 ? 0 : 1;
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Continuous Energy & Nocturnal Low-Key Law (F3D-VQ2.10):
 * Smoothly parameterizes outdoor Hillaire sky vs. studio softbox fill, nocturnal
 * low-key floor (`0.08–0.20`), and auto-exposure `maxExposure` moderation from
 * continuous scene lighting measurements — zero brittle threshold cutoffs!
 *
 * All output intensities are explicitly tagged `calibration: 'heuristic-non-photometric'`.
 * Optional atmospheric sun-color tinting stays strictly OFF by default (`tintSunColor: false`).
 */
export function evaluateContinuousLightingLaw(
  summary = {},
  {
    autoIblOverride = "auto",
    presetName = "studio",
    hasUserBackground = false,
    isCompositedAlpha = false,
    skyBackdrop = false,
    tintSunColor = false,
  } = {},
) {
  const mode = AUTO_IBL_MODES.includes(autoIblOverride) ? autoIblOverride : "auto";
  const sunIrradiance = Math.max(0, Number.isFinite(summary.sunIrradiance) ? summary.sunIrradiance : 0);
  const sunElevation = Math.max(-1, Math.min(1, Number.isFinite(summary.sunElevation) ? summary.sunElevation : 0.5));
  const backgroundLuma = Math.max(0, Number.isFinite(summary.backgroundLuma) ? summary.backgroundLuma : 0);
  const punctualEmissiveEnergy = Math.max(0, Number.isFinite(summary.punctualEmissiveEnergy) ? summary.punctualEmissiveEnergy : 0);

  if (mode === "none") {
    return Object.freeze({
      mode: "none",
      skyWeight: 0,
      twilightFactor: 0,
      nocturnalFactor: 0,
      iblIntensity: 0,
      maxExposure: 3.0,
      paintSkyBackdrop: false,
      skyBackdropGain: 0,
      tintSunColor: false,
      calibration: "heuristic-non-photometric",
    });
  }

  const sunEnergyCue = smoothstepLaw(0.04, 0.85, sunIrradiance);
  const dayElevationCue = smoothstepLaw(-0.18, 0.28, sunElevation);
  const dayStrength = sunEnergyCue * dayElevationCue;
  const bgStrength = smoothstepLaw(0.025, 0.32, backgroundLuma);
  const darkness = (1.0 - dayStrength) * (1.0 - bgStrength);
  const totalEnergy = sunIrradiance + backgroundLuma + punctualEmissiveEnergy + 0.04;
  const punctualRatio = punctualEmissiveEnergy / totalEnergy;
  const punctualCue = smoothstepLaw(0.06, 0.70, punctualRatio);

  let nocturnalFactor = Math.max(
    0,
    Math.min(
      1,
      darkness *
        (0.55 + 0.45 * punctualCue) *
        smoothstepLaw(0.02, 0.25, punctualEmissiveEnergy + (1.0 - dayStrength) * (1.0 - bgStrength) * 0.25),
    ),
  );
  let twilightFactor = smoothstepLaw(-0.20, 0.02, sunElevation) * (1.0 - smoothstepLaw(0.08, 0.36, sunElevation)) * sunEnergyCue;
  let skyWeight = presetName === "cinematic"
    ? 0.25 + 0.75 * smoothstepLaw(0.04, 0.60, sunIrradiance)
    : 0.0;

  if (mode === "nocturnal") {
    nocturnalFactor = 1.0;
    twilightFactor = 0.0;
    skyWeight = presetName === "cinematic" ? 0.5 : 0.0;
  } else if (mode === "twilight") {
    twilightFactor = 1.0;
    nocturnalFactor = Math.min(nocturnalFactor, 0.35);
    skyWeight = 1.0;
  } else if (mode === "sky-dome") {
    skyWeight = 1.0;
  } else if (mode === "studio-softbox") {
    skyWeight = 0.0;
  }

  const nocturnalIblFloor = 0.14;
  const iblIntensity = 1.0 + (nocturnalIblFloor - 1.0) * nocturnalFactor;
  const maxExposure = 3.0 + (1.25 - 3.0) * nocturnalFactor;

  const wantsAtmosphereBackdrop = presetName === "cinematic" || skyBackdrop === true || mode === "sky-dome" || mode === "twilight";
  const paintSkyBackdrop = Boolean(!hasUserBackground && !isCompositedAlpha && wantsAtmosphereBackdrop);
  const skyBackdropGain = paintSkyBackdrop ? (1.0 + (0.045 - 1.0) * nocturnalFactor) : 0.0;

  return Object.freeze({
    mode,
    skyWeight: +skyWeight.toFixed(6),
    twilightFactor: +twilightFactor.toFixed(6),
    nocturnalFactor: +nocturnalFactor.toFixed(6),
    iblIntensity: +iblIntensity.toFixed(6),
    maxExposure: +maxExposure.toFixed(6),
    paintSkyBackdrop,
    skyBackdropGain: +skyBackdropGain.toFixed(6),
    tintSunColor: Boolean(tintSunColor),
    calibration: "heuristic-non-photometric",
  });
}

/**
 * Resolves and validates a `--visual-staging` mode (`"none" | "shadows" | "full" | "ground"`).
 * Strictly `"none"` under `--visual-preset parity`; defaults to `"full"` under
 * `"studio"` and `"cinematic"`. `"ground"` is strictly opt-in (`isParity: false`).
 */
export function resolveVisualStaging(mode, presetOrName = "parity") {
  const preset = typeof presetOrName === "object" && presetOrName !== null
    ? presetOrName
    : resolveVisualPreset(presetOrName);
  if (mode === undefined || mode === null || mode === "") {
    return preset.isParity ? "none" : (preset.staging?.mode ?? "full");
  }
  const normalized = String(mode).trim().toLowerCase();
  if (!VISUAL_STAGING_MODES.includes(normalized)) {
    throw new RangeError(
      `Unknown visual staging mode "${mode}". Expected one of: ${VISUAL_STAGING_MODES.join(", ")}`,
    );
  }
  return preset.isParity ? "none" : normalized;
}

/**
 * Resolves and validates an explicit opt-in focal-aperture HDR Bokeh DoF option (`F3D-VQ2.25`).
 * Strictly `null` (dormant) by default and strictly `null` under `--visual-preset parity`.
 * Never enables heuristic auto-focus: requires explicit finite `focusDistance > 0.05`.
 */
export function resolveVisualDofOption(dof, presetOrName = "parity") {
  const preset = typeof presetOrName === "object" && presetOrName !== null
    ? presetOrName
    : resolveVisualPreset(presetOrName);
  if (dof === undefined || dof === null || dof === false) return null;
  if (typeof dof !== "object" || Array.isArray(dof)) {
    throw new TypeError("F3D_DOF_INVALID: dof option must be an object or null");
  }
  const focusDistance = Number(dof.focusDistance);
  const fStop = dof.fStop !== undefined && dof.fStop !== null ? Number(dof.fStop) : 2.8;
  const focalLengthMm = dof.focalLengthMm !== undefined && dof.focalLengthMm !== null ? Number(dof.focalLengthMm) : 50;
  const sensorHeightMm = dof.sensorHeightMm !== undefined && dof.sensorHeightMm !== null ? Number(dof.sensorHeightMm) : 24;
  const maxCocPx = dof.maxCocPx !== undefined && dof.maxCocPx !== null ? Number(dof.maxCocPx) : 12;
  const enabled = dof.enabled !== false;
  if (!enabled) return null;
  if (!Number.isFinite(focusDistance) || focusDistance <= 0.05) {
    throw new RangeError(`F3D_DOF_FOCUS_INVALID: dof.focusDistance must be a finite number > 0.05, got ${dof.focusDistance}`);
  }
  if (!Number.isFinite(fStop) || fStop < 0.7 || fStop > 32) {
    throw new RangeError(`F3D_DOF_FSTOP_INVALID: dof.fStop must be in [0.7, 32], got ${dof.fStop}`);
  }
  if (!Number.isFinite(focalLengthMm) || focalLengthMm < 10 || focalLengthMm > 400) {
    throw new RangeError(`F3D_DOF_FOCAL_INVALID: dof.focalLengthMm must be in [10, 400], got ${dof.focalLengthMm}`);
  }
  if (!Number.isFinite(sensorHeightMm) || sensorHeightMm < 8 || sensorHeightMm > 70) {
    throw new RangeError(`F3D_DOF_SENSOR_INVALID: dof.sensorHeightMm must be in [8, 70], got ${dof.sensorHeightMm}`);
  }
  if (!Number.isFinite(maxCocPx) || maxCocPx < 2 || maxCocPx > 24) {
    throw new RangeError(`F3D_DOF_MAXCOC_INVALID: dof.maxCocPx must be in [2, 24], got ${dof.maxCocPx}`);
  }
  if (preset.isParity) return null;
  return Object.freeze({
    enabled: true,
    focusDistance,
    fStop,
    focalLengthMm,
    sensorHeightMm,
    maxCocPx,
  });
}

/**
 * Resolves and validates a sub-native TSR internal render scale (`F3D-VQ2.13`).
 * Strictly `1.0` under `--visual-preset parity`; admits `[0.5, 1.0]` under `studio`/`cinematic`.
 */
export function resolveRenderScale(scale, presetOrName = "parity") {
  const preset = typeof presetOrName === "object" && presetOrName !== null
    ? presetOrName
    : resolveVisualPreset(presetOrName);
  if (scale === undefined || scale === null || scale === "") {
    return preset.isParity ? 1.0 : (preset.taa?.renderScale ?? 1.0);
  }
  const num = Number(scale);
  if (!Number.isFinite(num) || num < 0.5 || num > 1.0) {
    throw new RangeError(`F3D_RENDER_SCALE_INVALID: renderScale must be in [0.5, 1.0], got ${scale}`);
  }
  return preset.isParity ? 1.0 : num;
}

/**
 * Resolves `--visual-idle-refine <auto|off>` (`F3D-VQ2.14`).
 * Strictly `false` under `--visual-preset parity` or explicit `'off'`/`false`.
 * Defaults to `true` under opt-in `studio` / `cinematic` presets.
 */
export function resolveVisualIdleRefine(mode, presetOrName = "parity") {
  const preset = typeof presetOrName === "object" && presetOrName !== null
    ? presetOrName
    : resolveVisualPreset(presetOrName);
  if (mode === undefined || mode === null || mode === "") {
    return !preset.isParity;
  }
  if (typeof mode === "boolean") {
    return preset.isParity ? false : mode;
  }
  const normalized = String(mode).trim().toLowerCase();
  if (normalized === "auto" || normalized === "on" || normalized === "true") {
    return !preset.isParity;
  }
  if (normalized === "off" || normalized === "false" || normalized === "none") {
    return false;
  }
  throw new RangeError(
    `F3D_IDLE_REFINE_INVALID: Unknown visual idle-refine mode "${mode}". Expected one of: ${VISUAL_IDLE_REFINE_MODES.join(", ")}`,
  );
}

/**
 * Automatic negative texture mip-LOD bias for sub-native TSR (`F3D-VQ2.13`):
 * `log2(inW / outW)` clamped to `[-2.0, 0.0]`, returning `0.0` at native `1.0x`.
 */
export function computeSubNativeMipLodBias(inWidth, outWidth) {
  if (!Number.isFinite(inWidth) || !Number.isFinite(outWidth) || inWidth <= 0 || outWidth <= 0 || inWidth >= outWidth) {
    return 0.0;
  }
  return Math.max(-2.0, Math.min(0.0, Math.log2(inWidth / outWidth)));
}

/**
 * Computes strictly clamped UV bounds `[0.5 / tex, (active - 0.5) / tex]` for a pre-allocated
 * backing texture so bilinear fetches never leak stale border padding at any scale or odd dimension.
 */
export function computeClampedActiveRect(activeW, activeH, texW, texH) {
  const tw = Math.max(1, Math.floor(texW));
  const th = Math.max(1, Math.floor(texH));
  const aw = Math.max(1, Math.min(tw, Math.floor(activeW)));
  const ah = Math.max(1, Math.min(th, Math.floor(activeH)));
  return Object.freeze({
    activeW: aw,
    activeH: ah,
    texW: tw,
    texH: th,
    uMin: 0.5 / tw,
    vMin: 0.5 / th,
    uMax: (aw - 0.5) / tw,
    vMax: (ah - 0.5) / th,
    uScale: aw / tw,
    vScale: ah / th,
  });
}

/**
 * Exact internal Reversed-Z projection (`[near..far] -> [1.0..0.0]`) for perspective and orthographic cameras.
 */
export function projectReversedZDepth(linearZ, near, far, orthographic = false) {
  const n = Math.max(near, 1e-6);
  const f = Math.max(far, n + 1e-6);
  const z = Math.max(n, Math.min(f, linearZ));
  if (orthographic) {
    return (f - z) / (f - n);
  }
  // Standard WebGPU forward-Z: d_fwd = (f * (z - n)) / (z * (f - n))
  // Reversed-Z: d_rev = 1 - d_fwd = (n * (f - z)) / (z * (f - n))
  return (n * (f - z)) / (z * (f - n));
}

/**
 * Exact inverse of `projectReversedZDepth` matching WGSL depth linearization (`[1.0..0.0] -> [near..far]`).
 */
export function unprojectReversedZDepth(ndcZ, near, far, orthographic = false) {
  const n = Math.max(near, 1e-6);
  const f = Math.max(far, n + 1e-6);
  const d = Math.max(0.0, Math.min(1.0, ndcZ));
  if (orthographic) {
    return f - d * (f - n);
  }
  const dFwd = 1.0 - d;
  return (n * f) / Math.max(f - dFwd * (f - n), 1e-12);
}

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
      agxLook: "none",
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
      centerWeighted: false,
      highlightCap: false,
      localExposure: false,
      localExposureStrength: 0.0,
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
      diffuseModel: "lambert",
      horizonSpecularOcclusion: false,
      hashedAlpha: false,
      shadowTerminatorOffset: 0.0,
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
      foldFlatAmbient: false,
      indirectAlbedoCap: 1.0,
    }),
    textures: Object.freeze({
      minAnisotropy: 1,
    }),
    taa: Object.freeze({ enabled: false, rcasSharpness: 2.0, renderScale: 1.0 }),
    ssr: Object.freeze({ enabled: false, maxRoughness: 0.0 }),
    atmosphere: Object.freeze({ enabled: false, froxelFog: false }),
    gi: Object.freeze({ enabled: false, mode: "none", probeGrid: null }),
    staging: Object.freeze({ mode: "none" }),
  }),
  studio: Object.freeze({
    name: "studio",
    isParity: false,
    allowParityBenchmarkClaim: false,
    output: Object.freeze({
      toneMappingOverride: "agx",
      agxLook: "medium-high",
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
      lowPercent: 0.45,
      highPercent: 0.95,
      centerWeighted: true,
      highlightCap: true,
      localExposure: true,
      localExposureStrength: 0.35,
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
      diffuseModel: "eon",
      horizonSpecularOcclusion: true,
      hashedAlpha: true,
      shadowTerminatorOffset: 1.5,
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
      foldFlatAmbient: true,
      indirectAlbedoCap: 0.85,
    }),
    textures: Object.freeze({
      minAnisotropy: 8,
    }),
    taa: Object.freeze({ enabled: true, rcasSharpness: 0.35, renderScale: 1.0 }),
    ssr: Object.freeze({ enabled: true, maxRoughness: 0.55 }),
    atmosphere: Object.freeze({ enabled: false, froxelFog: false }),
    gi: Object.freeze({ enabled: true, mode: "raster-minicube-probes", probeGrid: Object.freeze([8, 4, 8]) }),
    staging: Object.freeze({ mode: "full" }),
  }),
  cinematic: Object.freeze({
    name: "cinematic",
    isParity: false,
    allowParityBenchmarkClaim: false,
    output: Object.freeze({
      toneMappingOverride: "agx",
      agxLook: "punchy",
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
      lowPercent: 0.45,
      highPercent: 0.95,
      centerWeighted: true,
      highlightCap: true,
      localExposure: true,
      localExposureStrength: 0.55,
    }),
    bloom: Object.freeze({
      mode: "dual-kawase-karis",
      canvasMode: "exponential-halo",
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
      diffuseModel: "eon",
      horizonSpecularOcclusion: true,
      hashedAlpha: true,
      shadowTerminatorOffset: 1.5,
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
      foldFlatAmbient: true,
      indirectAlbedoCap: 0.85,
    }),
    textures: Object.freeze({
      minAnisotropy: 16,
    }),
    taa: Object.freeze({ enabled: true, rcasSharpness: 0.2, renderScale: 1.0 }),
    ssr: Object.freeze({ enabled: true, maxRoughness: 0.65 }),
    atmosphere: Object.freeze({ enabled: true, froxelFog: true }),
    gi: Object.freeze({ enabled: true, mode: "raster-minicube-probes", probeGrid: Object.freeze([8, 8, 8]) }),
    staging: Object.freeze({ mode: "full" }),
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
export function visualPresetProvenance(presetOrName = "parity", forwardStudio = false) {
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
    ...(preset.bloom.canvasMode ? {canvasBloomMode: preset.bloom.canvasMode} : {}),
    shadowFilter: preset.shadows.filter,
    specularAA: preset.material.specularAA,
    multiScattering: preset.material.multiScattering,
    diffuseModel: preset.material.diffuseModel,
    horizonSpecularOcclusion: preset.material.horizonSpecularOcclusion,
    aoMode: preset.ao.mode,
    ssgi: preset.ao.ssgi === true,
    autoIbl: preset.environment.autoIbl,
    foldFlatAmbient: preset.environment.foldFlatAmbient,
    indirectAlbedoCap: preset.environment.indirectAlbedoCap,
    minAnisotropy: preset.textures.minAnisotropy,
    autoExposure: preset.exposure.auto,
    centerWeightedExposure: preset.exposure.centerWeighted,
    localExposure: preset.exposure.localExposure,
    agxLook: preset.output.agxLook,
    ...(forwardStudio && preset.name === "studio" ? {
      pipeline: "forward-studio", autoIbl: "none", foldFlatAmbient: false,
      aoMode: "none", ssgi: false, bloomMode: "none", autoExposure: true,
      localExposure: false, centerWeightedExposure: true, agxLook: "none",
    } : {}),
  });
}

// Shape the incoming environment, before the material applies its own Fresnel,
// metal tint, occlusion and coating. A long overhead diffuser and a narrow
// vertical strip complement the captured map. Their radiance follows the
// existing diffuse probe, including a black environment or intensity of zero.
const indirect = 'RE_IndirectSpecular( radiance, iblIrradiance, clearcoatRadiance,';
// Narrow softboxes for clear dielectrics. Filter the reflected environment
// before the stock Fresnel integration. The transmission pass still owns
// refraction, optical thickness, absorption and coverage.
export const studioGlassEdit = [indirect, `
#if defined( USE_TRANSMISSION ) && defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_CUBE_UV ) && !defined( USE_LIGHTMAP ) && !defined( USE_TRANSMISSIONMAP )
    vec3 f3dGlassRay = reflect(-geometryViewDir, geometryNormal);
    float f3dBlur = material.roughness * material.roughness;
    vec3 f3dLevel = max(iblIrradiance * RECIPROCAL_PI, vec3(0.0));
    vec3 f3dGain = f3dLevel / (f3dLevel + vec3(0.6));
    vec2 f3dGap = max(abs(vec2(f3dGlassRay.y + 0.18*f3dGlassRay.x - 0.75,
        f3dGlassRay.x + 0.40*f3dGlassRay.z)) - vec2(0.036,0.045), vec2(0.0));
    vec2 f3dWidth = vec2(0.043,0.054) + f3dBlur;
    vec2 f3dStrip = f3dWidth*f3dWidth / (f3dWidth*f3dWidth + f3dGap*f3dGap);
    f3dStrip *= f3dStrip * smoothstep(vec2(0.15),vec2(0.63),vec2(f3dGlassRay.z,-f3dGlassRay.z));
    float f3dSide = smoothstep(0.56,0.90,-f3dGlassRay.z) * smoothstep(0.02,0.39,-f3dGlassRay.x);
    vec3 f3dWindow = vec3(17.0,15.0,13.0)*f3dStrip.x + vec3(5.4,10.0,16.0)*f3dStrip.y
      + vec3(8.0,6.8,5.6)*f3dSide;
    if (gl_FrontFacing) radiance += f3dGain*f3dWindow*transmission / (1.0 + 24.0*f3dBlur);
#endif
    ${indirect}`];
export function studioEnvironmentEdit(fixedKey = false) {
  // The projected ground mask uses this world-space direction. On the
  // material-only path the entire rig travels with the camera.
  const key = fixedKey ? 'mat3(viewMatrix) * vec3(-0.645, 0.685, 0.34)' : 'vec3(-0.706, 0.620, 0.342)';
  return [indirect, `
#if defined( STANDARD ) && defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_CUBE_UV ) && !defined( USE_LIGHTMAP ) && !defined( USE_TRANSMISSION )
    vec3 f3dProbe = max(iblIrradiance * RECIPROCAL_PI, vec3(0.0));
    vec3 f3dPanelLight = f3dProbe / (vec3(0.65) + f3dProbe);
    float f3dKey = saturate(dot(geometryNormal, ${key}));
    float f3dRim = saturate(dot(geometryNormal, vec3(0.840, 0.200, -0.504)));
    iblIrradiance *= vec3(0.36, 0.42, 0.54) + vec3(1.55, 1.26, 0.92) * f3dKey
      + vec3(0.64, 1.24, 2.15) * f3dRim;
    ${fixedKey ? '' : `#if defined(USE_MAP) && defined(USE_AOMAP) && !defined(USE_SHADOWMAP) && NUM_DIR_LIGHTS == 0 && NUM_POINT_LIGHTS == 0 && NUM_SPOT_LIGHTS == 0 && NUM_SUN_LIGHTS == 0
      // Rough painted surfaces retain shape under uniform room lighting.
      // Reduce flat frontal fill and keep highlights legible before AO.
      float f3dPaint = smoothstep(0.38,0.78,material.roughness);
      vec3 f3dReturn = vec3(0.32,0.48,0.78) + vec3(1.1,0.73,0.33)*f3dKey;
      iblIrradiance *= mix(vec3(1.0),f3dReturn,f3dPaint);
      radiance *= 1.0-0.35*f3dPaint;
    #endif`}
    vec3 f3dRay = reflect(-geometryViewDir, geometryNormal);
    vec2 f3dOver = max(abs(vec2(f3dRay.x, 0.6*f3dRay.y - 0.8*f3dRay.z)) - vec2(0.64,0.095), vec2(0.0));
    vec2 f3dStrip = max(abs(vec2(0.28*f3dRay.x + 0.96*f3dRay.z, f3dRay.y)) - vec2(0.048,0.63), vec2(0.0));
    float f3dAlpha = material.roughness * material.roughness;
    vec2 f3dWidth = vec2(0.042,0.026) + f3dAlpha;
    vec2 f3dSpan = f3dWidth * f3dWidth;
    vec2 f3dLobe = f3dSpan / (f3dSpan + vec2(dot(f3dOver,f3dOver),dot(f3dStrip,f3dStrip)));
    vec2 f3dFacing = vec2(0.8*f3dRay.y + 0.6*f3dRay.z, 0.96*f3dRay.x - 0.28*f3dRay.z);
    vec2 f3dPanels = f3dLobe * f3dLobe * clamp(f3dFacing, vec2(0.0), vec2(1.0))
      / (vec2(1.0) + vec2(12.0,20.0) * f3dAlpha);
    // Dark flags beside the lights give polished metals something to
    // contrast against. Rough finishes average the flags away.
    float f3dMetal = material.metalness * (1.0 - f3dAlpha);
    float f3dFlag = smoothstep(-0.30,0.25,f3dRay.y) * (1.0 - smoothstep(0.44,0.86,f3dRay.y));
    radiance *= 1.0 - f3dMetal * (0.58 - 0.42 * f3dFlag);
    radiance += f3dMetal * f3dPanelLight * f3dFlag * vec3(0.62,0.65,0.71);
    radiance += f3dPanelLight * (vec3(12.0,10.9,9.6) * f3dPanels.x + vec3(6.2,10.0,16.0) * f3dPanels.y);
    // The back strip and its falloff match the node material. Drive the
    // return from the probe so turning the environment off extinguishes it.
    float f3dLevel = dot(f3dProbe, vec3(0.2126,0.7152,0.0722));
    float f3dNight = f3dLevel / ((f3dLevel + 0.025) * (1.0 + 8.0 * f3dLevel));
    float f3dHeightBack = max(0.0, abs(f3dRay.y - 0.24 + f3dRay.x * 0.085) - 0.046);
    float f3dBand = 1.0 / (1.0 + pow2(f3dHeightBack / (0.12 + f3dAlpha)));
    float f3dBack = pow2(f3dBand * saturate(-f3dRay.z)) / (1.0 + 10.0 * f3dAlpha);
    float f3dUp = saturate(transformNormalByInverseViewMatrix(geometryNormal, viewMatrix).y);
    float f3dBounce = saturate(dot(geometryNormal, vec3(0.73,-0.33,0.60)));
    iblIrradiance += f3dNight * vec3(0.06,0.44,0.87) * (f3dBounce + 0.34 * f3dUp);
    radiance += vec3(1.1,2.7,4.9) * (f3dNight + 0.34 * f3dPanelLight) * f3dBack;
    float f3dSatin = smoothstep(0.95,0.999,f3dUp) * smoothstep(0.77,1.0,material.metalness)
      * smoothstep(0.16,0.37,material.roughness);
    // The return card below the lens gives a curved bezel a narrow line
    // and a broad shoulder, separated from the upper panels by a dark flag.
    float f3dRoll = (f3dRay.y + 0.36 - 0.21*f3dRay.x) / (0.068 + f3dAlpha);
    float f3dReflector = 1.0 / (1.0 + f3dRoll*f3dRoll);
    float f3dCard = (5.6*pow2(f3dReflector) + 1.05/(1.0+0.045*f3dRoll*f3dRoll))
      * smoothstep(-0.45,0.45,f3dRay.z) / (1.0 + 9.0*f3dAlpha);
    float f3dPolish = 1.0 - smoothstep(0.15,0.48,material.roughness);
    radiance += f3dPolish * f3dCard * (f3dPanelLight + 0.5*f3dNight) * vec3(1.0,0.93,0.84);
    radiance /= vec3(1.0) + vec3(8.2,6.6,5.2) * f3dSatin * max(0.0,dot(radiance,vec3(0.2126,0.7152,0.0722)));
    #ifdef USE_CLEARCOAT
      // Follow the coat normal and roughness independently of the base.
      vec3 f3dCoatRay = reflect(-geometryViewDir, geometryClearcoatNormal);
      float f3dBlur = material.clearcoatRoughness * material.clearcoatRoughness;
      float f3dHeight = f3dCoatRay.y + 0.09 * f3dCoatRay.x;
      float f3dLine = max(0.0, abs(f3dHeight - 0.44) - 0.032) / (0.038 + f3dBlur);
      float f3dSilk = 1.0 / (1.0 + f3dLine*f3dLine);
      clearcoatRadiance += f3dPanelLight * vec3(6.0,6.6,7.2) * f3dSilk*f3dSilk / (1.0 + 20.0*f3dBlur);
      // A curved shoulder reflects the edge of a second overhead strip.
      // Widen that edge by the pixel footprint on steep bends.
      float f3dArc = f3dCoatRay.y - 0.75 + 0.21*f3dCoatRay.x - 0.28*f3dCoatRay.z;
      float f3dWidthCoat = 0.017 + f3dBlur + 0.46*fwidth(f3dArc);
      float f3dBox = 1.0/(1.0+pow2(max(0.0,abs(f3dArc)-0.012)/f3dWidthCoat));
      float f3dSweep = (0.023/f3dWidthCoat)*pow2(f3dBox)*smoothstep(-0.32,0.32,f3dCoatRay.x);
      clearcoatRadiance += f3dPanelLight*vec3(8.5,10.2,12.6)*f3dSweep;
      radiance *= 1.0-0.38*material.clearcoat*f3dMetal*(1.0-smoothstep(-0.62,0.14,f3dCoatRay.y));
    #endif
#endif
    ${indirect}`];
}

// Both WebGL program owners can put the same unlit plane at the front of
// the existing opaque list. The bundler embeds this self-contained factory
// in the pinned module. It never attaches anything to the source scene.
export function createSurfaceBackdrop({Mesh, PlaneGeometry, ShaderMaterial, Vector3, Vector4},
  makeMesh = parameters => new Mesh(new PlaneGeometry(2,2), new ShaderMaterial(parameters))) {
  const base = new Vector3(), stage = new Vector4(), focus = new Vector4();
  let box;
  const mesh = makeMesh({
    name:'StudioBackdrop', depthTest:false, depthWrite:false, fog:false, toneMapped:false, allowOverride:false,
    uniforms:{stageColor:{value:base}, stagePlane:{value:stage}, stageShape:{value:focus}},
    vertexShader:`
      varying vec3 stageRay;
      varying vec2 stageUv;
      void main(){
        stageUv = position.xy;
        vec2 xy = (position.xy + projectionMatrix[2].xy) / vec2(projectionMatrix[0].x,projectionMatrix[1].y);
        stageRay = vec3(xy,-1.0) * mat3(viewMatrix);
        gl_Position = vec4(position.xy,0.0,1.0);
      }`,
    fragmentShader:`
      varying vec3 stageRay;
      varying vec2 stageUv;
      uniform vec3 stageColor;
      uniform vec4 stagePlane;
      uniform vec4 stageShape;

      float airHash(vec2 p){
        vec3 q = fract(vec3(p.xyx)*vec3(0.1031,0.1030,0.0973));
        q += dot(q,q.yzx+33.33);
        return fract((q.x+q.y)*q.z);
      }
      float airNoise(vec2 p){
        vec2 i=floor(p), u=fract(p);
        u=u*u*(3.0-2.0*u);
        return mix(mix(airHash(i),airHash(i+vec2(1,0)),u.x),
                   mix(airHash(i+vec2(0,1)),airHash(i+vec2(1)),u.x),u.y);
      }
      void main(){
        vec3 ray = normalize(stageRay);
        vec3 color;
        if(stagePlane.w < -1.0){
          // The unlit artwork already contains its own shadows. Tint the
          // clear behind it, before alpha-blended margins are composited.
          float air = smoothstep(-0.04,0.21,ray.y);
          vec2 p = ray.xz*vec2(4.1,2.8)/(0.22+max(0.0,ray.y));
          float veil = airNoise(p)*0.53 + airNoise(p*2.11)*0.26 + airNoise(p*4.28)*0.14 + airNoise(p*8.6)*0.07;
          vec3 low = stageColor * vec3(1.14,0.85,0.60);
          vec3 high = vec3(0.055,0.25,0.46)+vec3(0.81,0.73,0.58)*smoothstep(0.44,0.73,veil);
          color = mix(low,high,air);
          // Two soft banks of mist. Sample by azimuth to keep the
          // horizon continuous across the panorama seam.
          vec2 az = ray.xz/max(length(ray.xz),0.01);
          float bank = 0.14*airNoise(az*6.1)+0.035*airNoise(az*19.6);
          float ridge = 0.088*airNoise(az*9.2)+0.024*airNoise(az*33.0);
          color = mix(color,vec3(0.59,0.46,0.37),1.0-smoothstep(bank-0.17,bank-0.122,ray.y));
          color = mix(color,vec3(0.28,0.33,0.36),1.0-smoothstep(ridge-0.26,ridge-0.155,ray.y));
          color = mix(color,stageColor*vec3(0.34,0.44,0.55),smoothstep(0.19,0.63,-ray.y));
        }else if(stagePlane.w < 0.0){
          // The sky is at infinity. Vary only with viewing direction to
          // keep cloud structure stationary during pans and translations.
          float h = max(ray.y,0.0);
          float sun = max(dot(ray,stageShape.xyz),0.0);
          vec2 p = ray.xz * (1.86/(0.11+h));
          float f = 0.49*airNoise(p) + 0.26*airNoise(2.13*p)
                  + 0.14*airNoise(4.52*p) + 0.07*airNoise(9.21*p) + 0.04*airNoise(19.1*p);
          float cloud = smoothstep(0.49,0.69,f) * smoothstep(0.0,0.065,h);
          vec3 haze = mix(stageColor,vec3(1.0,0.53,0.20),0.75);
          color = mix(haze,vec3(0.025,0.128,0.288),1.0-exp(-17.0*h));
          color = mix(color,mix(vec3(0.99,0.75,0.51),vec3(0.34,0.40,0.48),smoothstep(0.54,0.75,f)),cloud*0.86);
          color += vec3(1.0,0.84,0.61) * (0.22*pow(sun,8.0)+0.78*pow(sun,340.0));
          color = mix(stageColor,color,smoothstep(-0.12,0.01,ray.y));
        }else{
          vec2 uv = stageUv * vec2(1.13,1.0) + vec2(0.30,-0.23);
          float spot = exp(-1.42*dot(uv,uv));
          float lift = 0.18/(0.10+stageColor.r);
          color = stageColor * (vec3(0.06,0.09,0.17) + spot*vec3(1.0,1.21,1.56)*(0.74+lift));
          if(stagePlane.w > 0.0){
            float scale = stagePlane.w;
            vec2 q = (cameraPosition.xz-stagePlane.xz + ray.xz *
                    ((cameraPosition.y-stagePlane.y)/max(-ray.y,0.0001))) / scale;
            vec2 axis = q * stageShape.xy;
            float edge = exp(-0.042*dot(q,q));
            float lamp = exp(-0.39*dot(q+vec2(1.18,-0.5),q+vec2(1.18,-0.5)));
            float value = 0.16 + 0.52*edge + (1.02+lift)*lamp;
            value += lift*1.8*exp(-0.68*abs(q.x-1.37))*exp(-0.7*abs(q.y+0.8));
            vec3 floorLight = stageColor*vec3(0.89,0.94,1.04)*value;
            vec2 shift = (q-vec2(0.40,-0.19)*stageShape.z)*stageShape.xy;
            float shadow = exp(-1.26*dot(shift,shift));
            float foot = exp(-0.72*dot(axis*axis,axis*axis));
            floorLight *= (1.0-0.68*shadow)*(1.0-0.91*foot);
            float blend = smoothstep(0.0,0.33,-ray.y);
            color = mix(color,floorLight,blend);
          }
        }
        gl_FragColor = vec4(color,1.0);
        #include <colorspace_fragment>
      }`,
  });
  mesh.layers.enableAll();
  function update(scene,camera,opaque,transparent,lights,baked=false) {
    const c=scene.background, fog=scene.fog;
    if(!c?.isColor || !opaque.length || !camera?.isPerspectiveCamera || camera.isArrayCamera ||
       camera.view?.enabled || scene.overrideMaterial || scene.backgroundNode) return null;
    base.set(c.r,c.g,c.b);
    if(baked){
      const unlit=({object:o,material:m})=>o.isMesh && m.isMeshBasicMaterial && m.map?.isTexture && !m.envMap;
      if(!transparent.length || !transparent.every(unlit) || !opaque.every(unlit) ||
         !opaque.some(({material:m})=>m.alphaTest>0))return null;
      stage.set(0,0,0,-2);
      return mesh;
    }
    if(!scene.environment){
      if(!fog?.isFog || !fog.color.equals(c) || !(fog.near>0 && fog.far>fog.near) ||
         Math.min(c.r,c.g,c.b)<=0 || Math.max(c.r,c.g,c.b)>1)return null;
      const light=lights.find(l=>(l.isDirectionalLight||l.isSunLight)&&l.castShadow&&l.intensity>0);
      if(!light || !opaque.some(({object:o,material:m})=>{
        if(!o.receiveShadow || o.geometry?.type!=='PlaneGeometry' || !m.isMeshPhongMaterial || m.map || !m.fog)return false;
        const e=o.matrixWorld.elements;
        return e[9]>0 && Math.abs(e[1])+Math.abs(e[5])<1e-5*e[9] && camera.matrixWorld.elements[13]>e[13];
      }))return null;
      const a=light.matrixWorld.elements, b=light.target?.matrixWorld.elements;
      focus.set(a[12]-(b?.[12]??0),a[13]-(b?.[13]??0),a[14]-(b?.[14]??0),0);
      if(!(focus.y>0))return null;
      focus.normalize();
      stage.set(0,0,0,-1);
      return mesh;
    }
    if(c.r!==c.g || c.r!==c.b || !(c.r>0.005 && c.r<0.9) ||
       opaque.length>96 || !scene.environment.isTexture || !(scene.environmentIntensity>0))return null;
    const grid=transparent.find(({object:o,material:m})=>o.type==='GridHelper' && o.isLineSegments &&
      m.isLineBasicMaterial && !m.depthWrite && m.opacity>0)?.object;
    if(!grid){
      if(fog || transparent.length || !opaque.some(({object:o})=>o.morphTargetInfluences?.length) ||
         !opaque.every(({material:m})=>m.isMeshStandardMaterial))return null;
      stage.set(0,0,0,0);
      return mesh;
    }
    const e=grid.matrixWorld.elements, y=e[13];
    if(e[1]!==0 || e[9]!==0 || !(camera.matrixWorld.elements[13]>y))return null;
    let x0=Infinity,z0=Infinity,y0=Infinity,x1=-Infinity,z1=-Infinity,y1=-Infinity;
    for(const {object:o,material:m} of opaque){
      const bounds=o.geometry?.boundingBox;
      if(!m.isMeshStandardMaterial || !bounds?.isBox3 || o.isSkinnedMesh || o.isInstancedMesh ||
         o.isBatchedMesh || o.morphTargetInfluences?.length)return null;
      box??=bounds.clone();
      const {min,max}=box.copy(bounds).applyMatrix4(o.matrixWorld);
      x0=Math.min(x0,min.x); z0=Math.min(z0,min.z); y0=Math.min(y0,min.y);
      x1=Math.max(x1,max.x); z1=Math.max(z1,max.z); y1=Math.max(y1,max.y);
    }
    const rx=(x1-x0)/2, rz=(z1-z0)/2, h=y1-y, scale=Math.max(rx,rz);
    if(!(scale>0 && Number.isFinite(scale) && Math.min(rx,rz)>0.05*scale &&
         h>0.08*scale && h<8*scale && Math.abs(y0-y)<0.20*scale))return null;
    stage.set((x1+x0)/2,y,(z1+z0)/2,scale);
    focus.set(scale/rx,scale/rz,Math.min(1.6,h/scale),0);
    return mesh;
  }
  return {mesh,update};
}

// A single light at the lens makes a textured surface look flat. Shape
// that light into a high key and a low return, using the material normal.
// Use the incident light already accepted by the BRDF, so falloff, light
// color and range remain live. Never scale emissions or the final image.
const lensLight = `
#if defined(OPAQUE) && !defined(USE_SHADOWMAP) && !defined(USE_ENVMAP) && !defined(USE_LIGHTMAP) && !defined(USE_TRANSMISSION) && !defined(USE_LIGHT_PROBES_GRID)
  #if NUM_SUN_LIGHTS == 0 && NUM_SPOT_LIGHTS == 0 && NUM_HEMI_LIGHTS == 0 && NUM_RECT_AREA_LIGHTS == 0 && (NUM_DIR_LIGHTS + NUM_POINT_LIGHTS) == 1
    #if NUM_DIR_LIGHTS == 1
      float f3dAxial = smoothstep(0.87,0.985,directionalLights[0].direction.z);
    #else
      vec3 f3dLens = pointLights[0].position;
      float f3dAxial = 1.0 - smoothstep(0.001,0.06,dot(f3dLens,f3dLens)/max(1e-8,dot(vViewPosition,vViewPosition)));
    #endif
    if (isOrthographic) f3dAxial = 0.0;
    vec3 f3dAxis = geometryNormal;
    float f3dBroad = saturate(dot(f3dAxis,vec3(-0.75,0.60,0.28))+0.13);
    float f3dEdge = saturate(dot(f3dAxis,vec3(0.93,0.26,-0.26)));
    float f3dNV = saturate(dot(f3dAxis,geometryViewDir));
    vec3 f3dKeySide = vec3(0.24,0.25,0.34) + vec3(1.10,0.94,0.77)*f3dBroad
        + vec3(0.54,1.14,2.06)*pow2(f3dEdge);
    vec3 f3dGrazing = pow2(1.0 - f3dNV) * (vec3(0.94,0.62,0.43)*f3dBroad + vec3(0.44,1.17,2.28)*f3dEdge);
    reflectedLight.directDiffuse *= mix(vec3(1.0),f3dKeySide+f3dGrazing,f3dAxial);
    reflectedLight.directSpecular *= mix(vec3(1.0),0.25 + 0.65*f3dKeySide,f3dAxial);
    #if NUM_POINT_LIGHTS == 1
      // Only the one point light wrote directLight. Its incident color
      // already includes intensity, decay and the finite range window.
      float f3dIncident = max(directLight.color.r,max(directLight.color.g,directLight.color.b));
      reflectedLight.indirectDiffuse *= mix(vec3(1.0),vec3(0.40,0.50,0.71),f3dAxial*smoothstep(0.0,0.01,f3dIncident));
    #endif
  #endif
#endif
`;

// A shadowed, ambient-lit subject has little separation when every face
// receives the same fill. Attenuate indirect light from below and let a
// grazing surface pick up more of the sky. Leave emissions outside the edit.
const skyFill = `
#if defined(USE_SHADOWMAP) && !defined(USE_ENVMAP) && !defined(USE_LIGHTMAP) && !defined(USE_LIGHT_PROBES_GRID) && !defined(USE_TRANSMISSION)
    float f3dUp = saturate(0.5 + 0.5 * dot(geometryNormal, viewMatrix[1].xyz));
    float f3dEdge = 1.0 - saturate(abs(dot(geometryNormal, geometryViewDir)));
    vec3 f3dSky = mix(vec3(0.43,0.26,0.19),vec3(0.58,0.84,1.22),f3dUp*f3dUp);
    float f3dRim = f3dEdge*f3dEdge*f3dUp*(1.0-smoothstep(0.9,1.0,f3dUp));
    reflectedLight.indirectDiffuse *= f3dSky + vec3(0.56,0.95,1.48)*f3dRim;
    reflectedLight.directDiffuse *= mix(vec3(1.30,1.12,0.91),vec3(1.04,1.0,0.94),f3dUp*f3dUp);
  #if defined(USE_FOG) && !defined(FOG_EXP2) && (NUM_DIR_LIGHTS > 0 || NUM_SUN_LIGHTS > 0)
    // Broad variation in the direct light, anchored to the world.
    vec3 f3dWorld = cameraPosition - vViewPosition * mat3(viewMatrix);
    vec2 f3dField = f3dWorld.xz / max(0.001, fogFar-fogNear);
    float f3dLight = cos(dot(f3dField,vec2(4.3,-6.7))) + 0.26*sin(dot(f3dField,vec2(9.0,16.0)));
    float f3dSunlit = smoothstep(-1.4,1.27,f3dLight);
    reflectedLight.directDiffuse *= mix(vec3(0.55,0.61,0.73),vec3(1.20,1.00,0.82),f3dSunlit);
    reflectedLight.indirectDiffuse *= vec3(0.51,0.76,1.05);
    float f3dFringe = f3dEdge*f3dEdge*(0.18+f3dUp)*f3dSunlit;
    reflectedLight.directSpecular += reflectedLight.directDiffuse*vec3(1.5,1.8,2.5)*f3dFringe*(1.0-smoothstep(0.85,1.0,f3dUp));
  #endif
#endif
`;

// Apply only to r186's built-in lit fragments, after include expansion.
// The same pairs are compiled into the retained WebGL material path.
export const surfaceLightingEdits = [
  studioEnvironmentEdit(),
  ['vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse',
    lensLight + skyFill + 'vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse'],
  ...['material.diffuseContribution', 'material.diffuseColor'].map(albedo => {
    const direct = `reflectedLight.directDiffuse += irradiance * BRDF_Lambert( ${albedo} )`;
    // Single-scattering rough diffuse, using the same normalized angular
    // factor as the forward EON model. Legacy diffuse has no roughness map.
    const width = albedo === 'material.diffuseColor' ? '0.14' : '0.28 * pow2(pow2(material.roughness))';
    return [direct, `float f3dSurfaceNV = saturate(dot(geometryNormal, geometryViewDir));
      float f3dSurfaceS = dot(directLight.direction, geometryViewDir) - dotNL * f3dSurfaceNV;
      float f3dSurfaceR = ${width};
      float f3dSurfaceT = max(max(dotNL, f3dSurfaceNV), 1e-5);
      float f3dSurfaceDiffuse = (1.0 + f3dSurfaceR * (min(f3dSurfaceS, 0.0) + max(f3dSurfaceS, 0.0) / f3dSurfaceT))
        / (1.0 + 0.2877934 * f3dSurfaceR);
      ${direct} * f3dSurfaceDiffuse`];
  }),
  // Bound the GGX slope variance from the normal footprint. Keep the
  // existing curvature term when it is wider, and cap the additional blur.
  ['material.roughness += geometryRoughness;', `material.roughness += geometryRoughness;
    vec3 f3dSurfaceDx = dFdx(normal), f3dSurfaceDy = dFdy(normal);
    float f3dSurfaceVariance = dot(f3dSurfaceDx, f3dSurfaceDx) + dot(f3dSurfaceDy, f3dSurfaceDy);
    material.roughness = max(material.roughness, sqrt(sqrt(min(0.0081, 0.16 * f3dSurfaceVariance))));`],
  // Project the geometric normal gradient on the pixel footprint. A
  // concave surface bends toward the viewer (vViewPosition = -position).
  // Leave direct light, emissions and authored occlusion untouched.
  ['vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;', lensLight + skyFill + `
#if defined(USE_LIGHT_PROBES_GRID) && defined(TONE_MAPPING)
    // Sunlit courtyards can span several stops beyond the display.
    // Lift existing diffuse bounce and ease direct highlights, keeping
    // channel ratios and true black. Never feed this back into probe bakes.
    float f3dBounce = max(0.0, max3(irradiance) * RECIPROCAL_PI);
    reflectedLight.indirectDiffuse *= 1.0 + 7.0 / (1.0 + 13.0 * f3dBounce);
    float f3dSun = max(0.0, max3(reflectedLight.directDiffuse));
    reflectedLight.directDiffuse *= 0.06 + 0.94 / (1.0 + 0.85 * f3dSun);
#endif
#if !defined(USE_AOMAP) && !defined(USE_LIGHTMAP) && !defined(FLAT_SHADED)
    vec3 f3dSurfaceX = dFdx(vViewPosition), f3dSurfaceY = dFdy(vViewPosition);
    float f3dSurfaceBend = dot(dFdx(nonPerturbedNormal), f3dSurfaceX) + dot(dFdy(nonPerturbedNormal), f3dSurfaceY);
    float f3dSurfaceSize = max(dot(f3dSurfaceX, f3dSurfaceX) + dot(f3dSurfaceY, f3dSurfaceY), 1e-12);
    reflectedLight.indirectDiffuse *= 1.0 - 0.24 * smoothstep(0.001, 0.028, f3dSurfaceBend * inversesqrt(f3dSurfaceSize));
#endif
    vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;`],
];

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
