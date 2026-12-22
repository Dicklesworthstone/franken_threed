/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Pre-Integrated
 * Wrapped-Diffuse Subsurface Scattering (Penner 2011) & Shadow-Thickness Beer-Lambert
 * Backlit Translucency (`F3D-VQ2.27`).
 *
 * Mirrors `crates/f3d-shader/src/sss.rs`:
 * - Shared `64×64` `rgba8unorm` Penner curvature LUT (`16,384` bytes = 16 KB, generated ONCE per
 *   `GPUDevice` and cached in `WeakMap<GPUDevice, ...>`, automatically purged on device loss).
 * - Strict author-hint activation filter: activates ONLY under `studio`/`cinematic` on materials
 *   carrying explicit translucency/thickness/sheen/attenuation hints or double-sided cutout foliage
 *   cards — painted steel, stone, and opaque plastics remain 100% unaffected.
 * - Shadow-thickness backlit translucency reuses VQ2.6 CSM3-PCSS blocker search
 *   (`f3d_last_shadow_thickness = max(reference - avg_blocker, 0.0) * z_depth`, zero extra fetches).
 *
 * Honesty & Parity Contract:
 * Strictly inactive under `--visual-preset parity` (`0` LUT bytes allocated, `0` shader/pixel changes).
 */

export const PENNER_LUT_DIM = 64;
export const PENNER_LUT_BYTES = PENNER_LUT_DIM * PENNER_LUT_DIM * 4; // 16,384 B

export const PENNER_SSS_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  lutDim: PENNER_LUT_DIM,
  lutBytes: PENNER_LUT_BYTES,
  presets: Object.freeze(['studio', 'cinematic']),
});

const PENNER_DIFFUSION_TERMS = [
  [0.0064, [0.233, 0.455, 0.649]],
  [0.0484, [0.100, 0.336, 0.344]],
  [0.1870, [0.118, 0.198, 0.000]],
  [0.5670, [0.113, 0.007, 0.007]],
  [1.9900, [0.358, 0.004, 0.000]],
  [7.4100, [0.078, 0.000, 0.000]],
];

function roundU8(v) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(255, Math.round(Math.max(0, Math.min(1, v)) * 255)));
}

function pennerDiffusionProfile(rMm) {
  const r2 = rMm * rMm;
  let r = 0, g = 0, b = 0;
  for (let i = 0; i < PENNER_DIFFUSION_TERMS.length; i++) {
    const [v, w] = PENNER_DIFFUSION_TERMS[i];
    const gauss = (1 / Math.sqrt(2 * Math.PI * v)) * Math.exp(-r2 / (2 * v));
    r += w[0] * gauss;
    g += w[1] * gauss;
    b += w[2] * gauss;
  }
  return [r, g, b];
}

let cachedCpuLut = null;

/**
 * Generates (and memoizes) the deterministic `64×64` `rgba8unorm` Penner pre-integrated
 * wrapped-diffuse LUT (`16,384` bytes).
 */
export function generatePennerSssLut64x64() {
  if (cachedCpuLut) return cachedCpuLut;
  const out = new Uint8Array(PENNER_LUT_BYTES);
  const STEPS = 64;
  const dx = (2 * Math.PI) / STEPS;

  for (let row = 0; row < PENNER_LUT_DIM; row++) {
    const curv = row / (PENNER_LUT_DIM - 1);
    for (let col = 0; col < PENNER_LUT_DIM; col++) {
      const ndotl = (col / (PENNER_LUT_DIM - 1)) * 2 - 1;
      let rr, gg, bb;
      if (curv < 1e-4) {
        const lam = Math.max(0, Math.min(1, ndotl));
        rr = gg = bb = lam;
      } else {
        const theta = Math.acos(Math.max(-1, Math.min(1, ndotl)));
        const radiusMm = 1 / curv;
        let nr = 0, ng = 0, nb = 0, dr = 0, dg = 0, db = 0;
        for (let s = 0; s < STEPS; s++) {
          const x = -Math.PI + (s + 0.5) * dx;
          const chord = 2 * radiusMm * Math.sin(0.5 * Math.abs(x));
          const [pr, pg, pb] = pennerDiffusionProfile(chord);
          const cosL = Math.max(0, Math.cos(theta + x));
          nr += cosL * pr; dr += pr;
          ng += cosL * pg; dg += pg;
          nb += cosL * pb; db += pb;
        }
        rr = dr > 1e-12 ? Math.max(0, Math.min(1, nr / dr)) : 0;
        gg = dg > 1e-12 ? Math.max(0, Math.min(1, ng / dg)) : 0;
        bb = db > 1e-12 ? Math.max(0, Math.min(1, nb / db)) : 0;
      }
      const off = (row * PENNER_LUT_DIM + col) * 4;
      out[off] = roundU8(rr);
      out[off + 1] = roundU8(gg);
      out[off + 2] = roundU8(bb);
      out[off + 3] = 255;
    }
  }
  cachedCpuLut = out;
  return out;
}

/**
 * CPU bilinear sampler matching GPU `textureSampleLevel(penner_sss_lut, linear_clamp, uv, 0.0)`.
 */
export function samplePennerSssLutCpu(lut, ndotl, curvature) {
  const u = (Math.max(-1, Math.min(1, ndotl)) * 0.5 + 0.5) * (PENNER_LUT_DIM - 1);
  const v = Math.max(0, Math.min(1, curvature)) * (PENNER_LUT_DIM - 1);
  const x0 = Math.min(PENNER_LUT_DIM - 1, Math.floor(u));
  const y0 = Math.min(PENNER_LUT_DIM - 1, Math.floor(v));
  const x1 = Math.min(PENNER_LUT_DIM - 1, x0 + 1);
  const y1 = Math.min(PENNER_LUT_DIM - 1, y0 + 1);
  const fx = u - x0;
  const fy = v - y0;
  const read = (x, y) => {
    const o = (y * PENNER_LUT_DIM + x) * 4;
    return [lut[o] / 255, lut[o + 1] / 255, lut[o + 2] / 255];
  };
  const c00 = read(x0, y0), c10 = read(x1, y0), c01 = read(x0, y1), c11 = read(x1, y1);
  return [0, 1, 2].map((c) => {
    const top = c00[c] + (c10[c] - c00[c]) * fx;
    const bot = c01[c] + (c11[c] - c01[c]) * fx;
    return top + (bot - top) * fy;
  });
}

const deviceLutCache = new WeakMap();

/**
 * Lazily creates and caches the shared `64×64` `rgba8unorm` Penner LUT (`16,384` bytes)
 * once per `GPUDevice` in a `WeakMap`, purging automatically on `device.lost`.
 * Strictly returns `null` (0 bytes allocated!) when `visualPreset === 'parity'`.
 */
export function getOrCreatePennerSssLut(device, visualPreset = 'studio') {
  const lower = String(visualPreset ?? 'parity').toLowerCase();
  if (lower !== 'studio' && lower !== 'cinematic') return null;
  if (!device) return null;
  const existing = deviceLutCache.get(device);
  if (existing) return existing;

  const bytes = generatePennerSssLut64x64();
  const texture = device.createTexture({
    label: 'f3d.penner_sss_lut_64x64',
    size: [PENNER_LUT_DIM, PENNER_LUT_DIM, 1],
    format: 'rgba8unorm',
    usage: (globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 4) | (globalThis.GPUTextureUsage?.COPY_DST ?? 2),
  });
  device.queue.writeTexture(
    { texture },
    bytes,
    { bytesPerRow: PENNER_LUT_DIM * 4, rowsPerImage: PENNER_LUT_DIM },
    [PENNER_LUT_DIM, PENNER_LUT_DIM, 1],
  );
  const view = texture.createView();
  const sampler = device.createSampler({
    label: 'f3d.penner_sss_sampler',
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  const entry = { texture, view, sampler, bytes: PENNER_LUT_BYTES };
  deviceLutCache.set(device, entry);
  device.lost?.then?.(() => {
    if (deviceLutCache.get(device) === entry) {
      deviceLutCache.delete(device);
    }
    try { texture.destroy(); } catch {}
  });
  return entry;
}

/**
 * Strict author-hint activation filter (`F3D-VQ2.27`):
 * - Strictly inactive under `parity` or unrecognized presets.
 * - Strictly inactive on conductors (`metalness >= 0.9`) or opaque materials without
 *   `thickness > 0`, finite `attenuationDistance`, `sheen > 0`, or double-sided cutout foliage.
 */
export function evaluateSssActivation(material = {}, visualPreset = 'parity') {
  const lower = String(visualPreset ?? 'parity').toLowerCase();
  const isParity = lower === 'parity';
  const inactive = (parityFlag) => ({
    active: false,
    isParity: parityFlag,
    allowParityBenchmarkClaim: parityFlag,
    wrappedSssStrength: 0,
    backlitStrength: 0,
    attenuationDistance: 1,
    backlitPower: 4,
    normalDistortion: 0.35,
    transmissionTint: [0, 0, 0],
    unmeasuredThickness: 0.5,
    isFoliageThinSheet: false,
  });

  if (isParity) return inactive(true);
  if (lower !== 'studio' && lower !== 'cinematic') return inactive(false);

  const metalness = Number(material.metalness ?? 0);
  if (!Number.isFinite(metalness) || metalness >= 0.9) return inactive(false);

  const thickness = Number(material.thickness ?? 0);
  const attenRaw = material.attenuationDistance ?? Infinity;
  const attenNum = Number(attenRaw);
  const sheen = Number(material.sheen ?? 0);
  const isDoubleSided = material.side === 2 || material.doubleSided === true;
  const alphaTest = Number(material.alphaTest ?? 0);
  const isFoliage = Boolean(material.isDoubleSidedCutoutFoliage) || (isDoubleSided && alphaTest > 0);

  const hasThickness = Number.isFinite(thickness) && thickness > 1e-4;
  const hasAtten = Number.isFinite(attenNum) && attenNum > 1e-4;
  const hasSheen = Number.isFinite(sheen) && sheen > 1e-3;
  if (!hasThickness && !hasAtten && !hasSheen && !isFoliage) {
    return inactive(false);
  }

  const dielectric = Math.max(0, Math.min(1, 1 - Math.max(0, Math.min(1, metalness))));
  const presetBoost = lower === 'cinematic' ? 1.1 : 1.0;

  const extractRgb = (c, fallback) => {
    if (Array.isArray(c) && c.length >= 3) return [c[0], c[1], c[2]];
    if (c && typeof c === 'object' && 'r' in c && 'g' in c && 'b' in c) return [c.r, c.g, c.b];
    return fallback;
  };

  if (isFoliage && !hasThickness && !hasAtten) {
    const baseRgb = extractRgb(material.color ?? material.baseColor, [0.35, 0.72, 0.22]);
    return {
      active: true,
      isParity: false,
      allowParityBenchmarkClaim: false,
      wrappedSssStrength: Math.min(1, 0.45 * dielectric),
      backlitStrength: Math.min(1.25, 0.65 * dielectric * presetBoost),
      attenuationDistance: 0.25,
      backlitPower: 3.0,
      normalDistortion: 0.45,
      transmissionTint: [
        Math.min(1, Math.max(0, baseRgb[0] * 1.15)),
        Math.min(1, Math.max(0, baseRgb[1] * 1.10)),
        Math.min(1, Math.max(0, baseRgb[2] * 0.55)),
      ],
      unmeasuredThickness: 0.125,
      isFoliageThinSheet: true,
    };
  }

  const attenDist = hasAtten
    ? Math.min(50, attenNum)
    : hasThickness
      ? Math.max(0.02, Math.min(20, thickness))
      : 0.5;
  const attenRgb = extractRgb(material.attenuationColor, [1.0, 0.45, 0.25]);
  return {
    active: true,
    isParity: false,
    allowParityBenchmarkClaim: false,
    wrappedSssStrength: Math.min(1, (hasThickness || hasAtten ? 0.85 : 0.55 * Math.min(1, sheen)) * dielectric),
    backlitStrength: Math.min(1.25, (hasThickness || hasAtten ? 0.85 : 0.30 * Math.min(1, sheen)) * dielectric * presetBoost),
    attenuationDistance: attenDist,
    backlitPower: 4.0,
    normalDistortion: 0.35,
    transmissionTint: attenRgb.map((c) => Math.max(0, Math.min(1, c))),
    // How far light travels inside the body when no shadow map can tell.
    unmeasuredThickness: hasThickness ? thickness : attenDist * 0.5,
    isFoliageThinSheet: isFoliage,
  };
}

/**
 * CPU reference for Beer-Lambert shadow-thickness backlit translucency.
 */
export function beerLambertBacklitTranslucency({
  thickness = 0,
  attenuationDistance = 0.35,
  transmissionTint = [1.0, 0.45, 0.22],
  viewDir = [0, 0, 1],
  lightDir = [0, 0, -1],
  normal = [0, 0, 1],
  normalDistortion = 0.35,
  power = 4.0,
  scale = 1.0,
}) {
  if (scale <= 0 || !Number.isFinite(thickness)) return [0, 0, 0];
  const beer = Math.exp(-Math.max(0, thickness) / Math.max(attenuationDistance, 1e-4));
  const hx = lightDir[0] + normal[0] * normalDistortion;
  const hy = lightDir[1] + normal[1] * normalDistortion;
  const hz = lightDir[2] + normal[2] * normalDistortion;
  const hLen = Math.hypot(hx, hy, hz);
  const bhx = hLen > 1e-6 ? -hx / hLen : -lightDir[0];
  const bhy = hLen > 1e-6 ? -hy / hLen : -lightDir[1];
  const bhz = hLen > 1e-6 ? -hz / hLen : -lightDir[2];
  const vDot = Math.max(0, Math.min(1, viewDir[0] * bhx + viewDir[1] * bhy + viewDir[2] * bhz));
  const gain = beer * Math.pow(vDot, Math.max(power, 0.5)) * scale;
  return [
    Math.max(0, Math.min(1, transmissionTint[0])) * gain,
    Math.max(0, Math.min(1, transmissionTint[1])) * gain,
    Math.max(0, Math.min(1, transmissionTint[2])) * gain,
  ];
}

/**
 * Emits WGSL helpers matching `crates/f3d-shader/src/sss.rs::emit_penner_sss_wgsl`.
 */
export function emitPennerSssWgsl(group, lutBinding, samplerBinding) {
  return /* wgsl */ `
@group(${group}) @binding(${lutBinding}) var f3d_penner_sss_lut: texture_2d<f32>;
@group(${group}) @binding(${samplerBinding}) var f3d_penner_sss_sampler: sampler;

// The table's rows are 1/R in 1/mm of skin. Red light in that skin (Jensen et al. 2001) fades to
// 1/e in 3.67 mm, so the material's own distance carries the scale of the scene, whatever its unit.
fn f3d_sss_surface_curvature(world_n: vec3<f32>, world_p: vec3<f32>, attenuation_dist: f32) -> f32 {
  let dn = length(fwidth(world_n));
  let dp = max(length(fwidth(world_p)), 1e-7);
  return clamp((dn / dp) * attenuation_dist / 3.67, 0.0, 1.0);
}

fn f3d_penner_wrapped_diffuse(
  albedo: vec3<f32>,
  ndotl_signed: f32,
  curvature: f32,
  sss_strength: f32,
) -> vec3<f32> {
  let lam = max(ndotl_signed, 0.0);
  let lut_uv = vec2<f32>(clamp(ndotl_signed * 0.5 + 0.5, 0.0, 1.0), clamp(curvature, 0.0, 1.0));
  let wrapped = textureSampleLevel(f3d_penner_sss_lut, f3d_penner_sss_sampler, lut_uv, 0.0).rgb;
  let falloff = mix(vec3<f32>(lam), wrapped, clamp(sss_strength, 0.0, 1.0));
  return albedo * falloff * 0.31830988618;
}

fn f3d_backlit_translucency(
  thickness: f32,
  attenuation_dist: f32,
  tint: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  n: vec3<f32>,
  normal_distortion: f32,
  power: f32,
  scale: f32,
) -> vec3<f32> {
  let beer = exp(-max(thickness, 0.0) / max(attenuation_dist, 1e-4));
  let back_raw = l + n * normal_distortion;
  let back_len = length(back_raw);
  let back_h = select(-l, -back_raw / max(back_len, 1e-5), back_len > 1e-5);
  let v_dot = clamp(dot(v, back_h), 0.0, 1.0);
  let lobe = pow(v_dot, max(power, 0.5));
  return max(tint, vec3<f32>(0.0)) * (beer * lobe * max(scale, 0.0));
}
`;
}
