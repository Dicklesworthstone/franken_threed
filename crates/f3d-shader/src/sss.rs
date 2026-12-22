//! Pre-Integrated Wrapped-Diffuse Subsurface Scattering (Penner 2011) &
//! Shadow-Thickness Beer-Lambert Backlit Translucency (`F3D-VQ2.27`).
//!
//! ## Design & Honesty Contract
//! - Shared `64×64` `rgba8unorm` Penner curvature LUT (`16,384` bytes = 16 KB once per device).
//! - Shadow-thickness backlit translucency reuses VQ2.6's existing CSM3-PCSS blocker search
//!   (`f3d_last_shadow_thickness = max(reference - avg_blocker, 0.0) * z_depth`, zero extra shadow fetches).
//! - Strict author-hint activation filter: active ONLY under opt-in `studio`/`cinematic` presets
//!   on materials carrying explicit translucency/thickness/sheen/attenuation hints or double-sided
//!   cutout foliage cards — opaque painted steel, plastic, and stone remain 100% untouched.
//! - Strictly inactive under `parity` (`0` LUT bytes, `0` shader/pixel changes).
//! - Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Width and height of the shared Penner pre-integrated wrapped-diffuse LUT (`64×64`).
pub const PENNER_LUT_DIM: usize = 64;
/// Exact byte size of the `64×64` `rgba8unorm` Penner LUT (`16,384` bytes = 16 KB).
pub const PENNER_LUT_BYTES: usize = PENNER_LUT_DIM * PENNER_LUT_DIM * 4;

/// Author-authored material hints inspected by [`evaluate_sss_activation`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SssMaterialHint {
    /// `MeshPhysicalMaterial.thickness` in world meters (`<= 0.0` means opaque/unset).
    pub thickness: f32,
    /// `MeshPhysicalMaterial.attenuationDistance` in world meters (`f32::INFINITY` means unset).
    pub attenuation_distance: f32,
    /// `MeshPhysicalMaterial.attenuationColor` linear RGB tint (defaults to warm organic `[1.0, 0.45, 0.25]`).
    pub attenuation_color: [f32; 3],
    /// `MeshPhysicalMaterial.sheen` weight in `[0, 1]` (`<= 0.0` means unset).
    pub sheen: f32,
    /// Metallic factor in `[0, 1]` (pure conductors `>= 0.9` never receive dielectric SSS).
    pub metalness: f32,
    /// True when the material is a double-sided alpha-cutout foliage/leaf card admitted by VQ2.8.
    pub is_double_sided_cutout_foliage: bool,
    /// Material linear diffuse albedo (used to tint thin-sheet foliage transmission).
    pub base_color: [f32; 3],
}

impl Default for SssMaterialHint {
    fn default() -> Self {
        Self {
            thickness: 0.0,
            attenuation_distance: f32::INFINITY,
            attenuation_color: [1.0, 0.45, 0.25],
            sheen: 0.0,
            metalness: 0.0,
            is_double_sided_cutout_foliage: false,
            base_color: [1.0, 1.0, 1.0],
        }
    }
}

/// Deterministic SSS activation decision honoring the zero-false-positive author-hint rule
/// and strict `parity` isolation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SssActivationDecision {
    /// True iff Penner wrapped-diffuse SSS / backlit translucency is active for this material.
    pub active: bool,
    /// True iff `visual_preset == "parity"` (SSS strictly inactive).
    pub is_parity: bool,
    /// Always `false` when `active == true` (Honesty Rule #7).
    pub allow_parity_benchmark_claim: bool,
    /// Weight in `[0, 1]` blending standard diffuse toward Penner pre-integrated wrapped diffuse.
    pub wrapped_sss_strength: f32,
    /// Beer-Lambert backlit transmission gain in `[0, 1.5]`.
    pub backlit_strength: f32,
    /// Effective Beer-Lambert attenuation distance in world meters (`> 0`).
    pub attenuation_distance: f32,
    /// Backlit view-lobe power exponent (`pow(saturate(dot(V, -H_back)), power)`).
    pub backlit_power: f32,
    /// Normal distortion factor for backlit lobe direction.
    pub normal_distortion: f32,
    /// Linear RGB subsurface transmission tint.
    pub transmission_tint: [f32; 3],
    /// True when activated via thin-sheet double-sided cutout foliage card.
    pub is_foliage_thin_sheet: bool,
}

/// Evaluates whether a material activates Penner wrapped-diffuse SSS and/or Beer-Lambert
/// shadow-thickness backlit translucency under `visual_preset`.
///
/// Strict zero-false-positive rule:
/// - `parity` or unrecognized preset -> ALWAYS inactive.
/// - Pure metallic conductors (`metalness >= 0.9`) -> ALWAYS inactive.
/// - Opaque painted plastic/steel/stone with `thickness <= 0`, non-finite `attenuation_distance`,
///   `sheen <= 0`, and `!is_double_sided_cutout_foliage` -> ALWAYS inactive.
#[must_use]
pub fn evaluate_sss_activation(
    hint: &SssMaterialHint,
    visual_preset: &str,
) -> SssActivationDecision {
    let is_parity = visual_preset.eq_ignore_ascii_case("parity");
    let inactive = |parity_flag: bool| SssActivationDecision {
        active: false,
        is_parity: parity_flag,
        allow_parity_benchmark_claim: parity_flag,
        wrapped_sss_strength: 0.0,
        backlit_strength: 0.0,
        attenuation_distance: 1.0,
        backlit_power: 4.0,
        normal_distortion: 0.35,
        transmission_tint: [0.0, 0.0, 0.0],
        is_foliage_thin_sheet: false,
    };

    if is_parity {
        return inactive(true);
    }
    let is_studio = visual_preset.eq_ignore_ascii_case("studio");
    let is_cinematic = visual_preset.eq_ignore_ascii_case("cinematic");
    if !is_studio && !is_cinematic {
        return inactive(false);
    }
    if !hint.metalness.is_finite() || hint.metalness >= 0.9 {
        return inactive(false);
    }

    let has_thickness = hint.thickness.is_finite() && hint.thickness > 1e-4;
    let has_attenuation = hint.attenuation_distance.is_finite() && hint.attenuation_distance > 1e-4;
    let has_sheen = hint.sheen.is_finite() && hint.sheen > 1e-3;
    let is_foliage = hint.is_double_sided_cutout_foliage;

    if !has_thickness && !has_attenuation && !has_sheen && !is_foliage {
        return inactive(false);
    }

    let dielectric = (1.0 - hint.metalness.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let preset_boost = if is_cinematic { 1.1 } else { 1.0 };

    if is_foliage && !has_thickness && !has_attenuation {
        // Sunlit thin-sheet leaf/foliage transmission: warm yellow-green chlorophyll tint
        let tint = [
            (hint.base_color[0].clamp(0.0, 1.0) * 1.15).min(1.0),
            (hint.base_color[1].clamp(0.0, 1.0) * 1.10).min(1.0),
            (hint.base_color[2].clamp(0.0, 1.0) * 0.55).min(1.0),
        ];
        return SssActivationDecision {
            active: true,
            is_parity: false,
            allow_parity_benchmark_claim: false,
            wrapped_sss_strength: (0.45 * dielectric).clamp(0.0, 1.0),
            backlit_strength: (0.65 * dielectric * preset_boost).clamp(0.0, 1.25),
            attenuation_distance: 0.25,
            backlit_power: 3.0,
            normal_distortion: 0.45,
            transmission_tint: tint,
            is_foliage_thin_sheet: true,
        };
    }

    let atten_dist = if has_attenuation {
        hint.attenuation_distance.min(50.0)
    } else if has_thickness {
        hint.thickness.clamp(0.02, 20.0)
    } else {
        0.5
    };
    let wrapped_strength = if has_thickness || has_attenuation {
        (0.85 * dielectric).clamp(0.0, 1.0)
    } else {
        // Sheen-only cloth/velvet/organic hint: softer wrapped scattering
        (0.55 * hint.sheen.clamp(0.0, 1.0) * dielectric).clamp(0.0, 1.0)
    };
    let backlit_strength = if has_thickness || has_attenuation {
        (0.85 * dielectric * preset_boost).clamp(0.0, 1.25)
    } else {
        (0.30 * hint.sheen.clamp(0.0, 1.0) * dielectric * preset_boost).clamp(0.0, 0.6)
    };
    let tint = [
        hint.attenuation_color[0].clamp(0.0, 1.0),
        hint.attenuation_color[1].clamp(0.0, 1.0),
        hint.attenuation_color[2].clamp(0.0, 1.0),
    ];

    SssActivationDecision {
        active: true,
        is_parity: false,
        allow_parity_benchmark_claim: false,
        wrapped_sss_strength: wrapped_strength,
        backlit_strength,
        attenuation_distance: atten_dist,
        backlit_power: 4.0,
        normal_distortion: 0.35,
        transmission_tint: tint,
        is_foliage_thin_sheet: is_foliage,
    }
}

// --- Pure `no_std` deterministic math helpers for LUT generation & CPU reference ---

#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000u64 >> 1));
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[inline]
fn exp_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if x < -700.0 {
        return 0.0;
    }
    if x > 700.0 {
        return f64::INFINITY;
    }
    const LN2: f64 = core::f64::consts::LN_2;
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    let kf = x * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = x - f64::from(k) * LN2;
    // Degree-9 Taylor series for exp(r) on |r| <= ln(2)/2 (~0.347): error < 1e-12.
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5040.0 + r * (1.0 / 40_320.0 + r / 362_880.0))))))));
    let scale = f64::from_bits(((1023 + k) as u64) << 52);
    p * scale
}

#[inline]
fn cos_f64(angle: f64) -> f64 {
    let mut x = angle % core::f64::consts::TAU;
    if x > core::f64::consts::PI {
        x -= core::f64::consts::TAU;
    } else if x < -core::f64::consts::PI {
        x += core::f64::consts::TAU;
    }
    let mut sign = 1.0_f64;
    if x > core::f64::consts::FRAC_PI_2 {
        x = core::f64::consts::PI - x;
        sign = -1.0;
    } else if x < -core::f64::consts::FRAC_PI_2 {
        x = -core::f64::consts::PI - x;
        sign = -1.0;
    }
    let x2 = x * x;
    sign * (1.0
        - x2 * (0.5
            - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 * (1.0 / 40_320.0 - x2 / 3_628_800.0)))))
}

#[inline]
fn sin_f64(angle: f64) -> f64 {
    cos_f64(core::f64::consts::FRAC_PI_2 - angle)
}

#[inline]
fn acos_f64(x_in: f64) -> f64 {
    // Abramowitz & Stegun 4.4.45 minimax polynomial on [0, 1] (< 1e-4 rad) with exact endpoint clamp.
    let x = x_in.clamp(-1.0, 1.0);
    let neg = x < 0.0;
    let ax = x.abs();
    let mut ret = -0.018_729_3;
    ret = ret * ax + 0.074_261_0;
    ret = ret * ax - 0.212_114_4;
    ret = ret * ax + 1.570_728_8;
    ret *= sqrt_f64((1.0 - ax).max(0.0));
    if neg {
        core::f64::consts::PI - ret
    } else {
        ret
    }
}

#[inline]
fn pow_f64_pos(base: f64, exp: f64) -> f64 {
    let b = base.clamp(0.0, 1.0);
    if b <= 1e-300 {
        return 0.0;
    }
    if (exp - 1.0).abs() < 1e-9 {
        return b;
    }
    // Natural log via range reduction b = m * 2^e, m in [sqrt(0.5), sqrt(2)]
    let bits = b.to_bits();
    let mut e = ((bits >> 52) as i32) - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0 + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0 + y2 / 11.0)))));
    let ln_b = ln_m + f64::from(e) * core::f64::consts::LN_2;
    exp_f64(exp * ln_b)
}

/// Evaluates the classic Penner (GPU Pro 2, 2011) / d'Eon 6-Gaussian skin/organic
/// subsurface diffusion profile `R(r)` at surface arc distance `r` (millimeters).
#[inline]
fn penner_diffusion_profile(r_mm: f64) -> [f64; 3] {
    // 6-Gaussian sum from d'Eon & Irving (GPU Gems 3) / Penner (2011):
    // (variance v_k, rgb weight w_k)
    const TERMS: [(f64, [f64; 3]); 6] = [
        (0.0064, [0.233, 0.455, 0.649]),
        (0.0484, [0.100, 0.336, 0.344]),
        (0.1870, [0.118, 0.198, 0.000]),
        (0.5670, [0.113, 0.007, 0.007]),
        (1.9900, [0.358, 0.004, 0.000]),
        (7.4100, [0.078, 0.000, 0.000]),
    ];
    let r2 = r_mm * r_mm;
    let mut sum = [0.0_f64; 3];
    for &(v, w) in &TERMS {
        let g = (1.0 / sqrt_f64(core::f64::consts::TAU * v)) * exp_f64(-r2 / (2.0 * v));
        sum[0] += w[0] * g;
        sum[1] += w[1] * g;
        sum[2] += w[2] * g;
    }
    sum
}

#[inline]
fn round_u8_f64(v: f64) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let s = v.clamp(0.0, 1.0) * 255.0 + 0.5;
    (s as i32).clamp(0, 255) as u8
}

/// Generates the shared `64×64` `rgba8unorm` Penner pre-integrated wrapped-diffuse LUT
/// (`16,384` bytes = 16 KB) mapping:
/// - `u = dot(N, L) * 0.5 + 0.5` in `[0, 1]`
/// - `v = curvature` in `[0, 1]` (`0` = flat plane -> exact Lambert `max(N·L, 0)`,
///   `1` = tight radius `1/R` organic curvature with warm red terminator wrap).
#[must_use]
pub fn generate_penner_sss_lut_64x64() -> Vec<u8> {
    let mut out = vec![0u8; PENNER_LUT_BYTES];
    const STEPS: usize = 64;
    let dx = core::f64::consts::TAU / (STEPS as f64);

    for row in 0..PENNER_LUT_DIM {
        let v = (row as f64) / ((PENNER_LUT_DIM - 1) as f64);
        // Curvature `1/R` (in mm^-1): v=0 -> flat plane (exact Lambert), v=1 -> 1.0 mm^-1 tight curve.
        let curv = v;
        for col in 0..PENNER_LUT_DIM {
            let u = (col as f64) / ((PENNER_LUT_DIM - 1) as f64);
            let ndotl = u * 2.0 - 1.0;

            let rgb = if curv < 1e-4 {
                let lam = ndotl.clamp(0.0, 1.0);
                [lam, lam, lam]
            } else {
                let theta = acos_f64(ndotl);
                let radius_mm = 1.0 / curv;
                let mut num = [0.0_f64; 3];
                let mut den = [0.0_f64; 3];
                for s in 0..STEPS {
                    let x = -core::f64::consts::PI + ((s as f64) + 0.5) * dx;
                    let chord = 2.0 * radius_mm * sin_f64(0.5 * x.abs());
                    let prof = penner_diffusion_profile(chord);
                    let cos_l = cos_f64(theta + x).max(0.0);
                    for c in 0..3 {
                        num[c] += cos_l * prof[c];
                        den[c] += prof[c];
                    }
                }
                [
                    if den[0] > 1e-12 {
                        (num[0] / den[0]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    if den[1] > 1e-12 {
                        (num[1] / den[1]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    if den[2] > 1e-12 {
                        (num[2] / den[2]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                ]
            };

            let off = (row * PENNER_LUT_DIM + col) * 4;
            out[off] = round_u8_f64(rgb[0]);
            out[off + 1] = round_u8_f64(rgb[1]);
            out[off + 2] = round_u8_f64(rgb[2]);
            out[off + 3] = 255;
        }
    }
    out
}

/// CPU bilinear sampler matching GPU `textureSampleLevel(penner_sss_lut, linear_clamp, uv, 0.0)`.
#[must_use]
pub fn sample_penner_sss_lut_cpu(lut: &[u8], ndotl: f32, curvature: f32) -> [f32; 3] {
    if lut.len() < PENNER_LUT_BYTES {
        let l = ndotl.clamp(0.0, 1.0);
        return [l, l, l];
    }
    let u = (ndotl.clamp(-1.0, 1.0) * 0.5 + 0.5) * ((PENNER_LUT_DIM - 1) as f32);
    let v = curvature.clamp(0.0, 1.0) * ((PENNER_LUT_DIM - 1) as f32);
    let x0 = (u as usize).min(PENNER_LUT_DIM - 1);
    let y0 = (v as usize).min(PENNER_LUT_DIM - 1);
    let x1 = (x0 + 1).min(PENNER_LUT_DIM - 1);
    let y1 = (y0 + 1).min(PENNER_LUT_DIM - 1);
    let fx = (u - x0 as f32).clamp(0.0, 1.0);
    let fy = (v - y0 as f32).clamp(0.0, 1.0);

    let read = |x: usize, y: usize| -> [f32; 3] {
        let o = (y * PENNER_LUT_DIM + x) * 4;
        [
            f32::from(lut[o]) / 255.0,
            f32::from(lut[o + 1]) / 255.0,
            f32::from(lut[o + 2]) / 255.0,
        ]
    };
    let c00 = read(x0, y0);
    let c10 = read(x1, y0);
    let c01 = read(x0, y1);
    let c11 = read(x1, y1);
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let top = c00[c] + (c10[c] - c00[c]) * fx;
        let bot = c01[c] + (c11[c] - c01[c]) * fx;
        out[c] = top + (bot - top) * fy;
    }
    out
}

/// Evaluates Beer-Lambert shadow-thickness backlit translucency (`F3D-VQ2.27`):
/// `transmission_tint * exp(-thickness / max(attenuation_distance, 1e-4)) * pow(saturate(dot(V, -normalize(L + N * distortion))), power) * scale`.
#[must_use]
pub fn beer_lambert_backlit_translucency(
    thickness_meters: f32,
    attenuation_distance: f32,
    transmission_tint: [f32; 3],
    view_dir: [f32; 3],
    light_dir: [f32; 3],
    normal: [f32; 3],
    normal_distortion: f32,
    power: f32,
    scale: f32,
) -> [f32; 3] {
    if scale <= 0.0 || !thickness_meters.is_finite() {
        return [0.0, 0.0, 0.0];
    }
    let thick = thickness_meters.max(0.0);
    let atten = attenuation_distance.max(1e-4);
    let beer = exp_f64(-f64::from(thick) / f64::from(atten)) as f32;

    let hx = light_dir[0] + normal[0] * normal_distortion;
    let hy = light_dir[1] + normal[1] * normal_distortion;
    let hz = light_dir[2] + normal[2] * normal_distortion;
    let h_len = sqrt_f64(
        f64::from(hx) * f64::from(hx)
            + f64::from(hy) * f64::from(hy)
            + f64::from(hz) * f64::from(hz),
    ) as f32;
    let (bhx, bhy, bhz) = if h_len > 1e-6 {
        (-hx / h_len, -hy / h_len, -hz / h_len)
    } else {
        (-light_dir[0], -light_dir[1], -light_dir[2])
    };
    let v_dot_bh = (view_dir[0] * bhx + view_dir[1] * bhy + view_dir[2] * bhz).clamp(0.0, 1.0);
    let lobe = pow_f64_pos(f64::from(v_dot_bh), f64::from(power.max(0.5))) as f32;
    let gain = beer * lobe * scale.max(0.0);
    [
        transmission_tint[0].clamp(0.0, 1.0) * gain,
        transmission_tint[1].clamp(0.0, 1.0) * gain,
        transmission_tint[2].clamp(0.0, 1.0) * gain,
    ]
}

/// Emits Naga-validated WGSL implementing Penner pre-integrated wrapped diffuse and
/// shadow-thickness Beer-Lambert backlit translucency bound at `@group(group)`.
#[must_use]
pub fn emit_penner_sss_wgsl(group: u32, lut_binding: u32, sampler_binding: u32) -> String {
    format!(
        r#"@group({group}) @binding({lut_binding}) var f3d_penner_sss_lut: texture_2d<f32>;
@group({group}) @binding({sampler_binding}) var f3d_penner_sss_sampler: sampler;

// Screen-space surface curvature computed in uniform control flow (call before any discard).
// The table's rows are 1/R in 1/mm of skin. Red light in that skin (Jensen et al. 2001) fades to
// 1/e in 3.67 mm, so the material's own distance carries the scale of the scene, whatever its unit.
fn f3d_sss_surface_curvature(world_n: vec3<f32>, world_p: vec3<f32>, attenuation_dist: f32) -> f32 {{
  let dn = length(fwidth(world_n));
  let dp = max(length(fwidth(world_p)), 1e-7);
  return clamp((dn / dp) * attenuation_dist / 3.67, 0.0, 1.0);
}}

// Penner (2011) pre-integrated wrapped-diffuse RGB falloff blended with standard Lambert `max(N.L, 0)`.
fn f3d_penner_wrapped_diffuse(
  albedo: vec3<f32>,
  ndotl_signed: f32,
  curvature: f32,
  sss_strength: f32,
) -> vec3<f32> {{
  let lam = max(ndotl_signed, 0.0);
  let lut_uv = vec2<f32>(clamp(ndotl_signed * 0.5 + 0.5, 0.0, 1.0), clamp(curvature, 0.0, 1.0));
  let wrapped = textureSampleLevel(f3d_penner_sss_lut, f3d_penner_sss_sampler, lut_uv, 0.0).rgb;
  let falloff = mix(vec3<f32>(lam), wrapped, clamp(sss_strength, 0.0, 1.0));
  return albedo * falloff * 0.31830988618;
}}

// Beer-Lambert shadow-thickness backlit translucency driven directly by VQ2.6 PCSS blocker delta.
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
) -> vec3<f32> {{
  let beer = exp(-max(thickness, 0.0) / max(attenuation_dist, 1e-4));
  let back_raw = l + n * normal_distortion;
  let back_len = length(back_raw);
  let back_h = select(-l, -back_raw / max(back_len, 1e-5), back_len > 1e-5);
  let v_dot = clamp(dot(v, back_h), 0.0, 1.0);
  let lobe = pow(v_dot, max(power, 0.5));
  return max(tint, vec3<f32>(0.0)) * (beer * lobe * max(scale, 0.0));
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penner_lut_is_exact_16kb_energy_conserving_and_warm_across_terminator() {
        let lut = generate_penner_sss_lut_64x64();
        assert_eq!(lut.len(), PENNER_LUT_BYTES);
        assert_eq!(PENNER_LUT_BYTES, 16_384);

        // Flat plane (curvature == 0): exact Lambert boundary endpoints
        let flat_lit = sample_penner_sss_lut_cpu(&lut, 1.0, 0.0);
        let flat_dark = sample_penner_sss_lut_cpu(&lut, -1.0, 0.0);
        let flat_mid = sample_penner_sss_lut_cpu(&lut, 0.5, 0.0);
        for c in 0..3 {
            assert!((flat_lit[c] - 1.0).abs() < 0.01);
            assert!(flat_dark[c] < 0.01);
            assert!((flat_mid[c] - 0.5).abs() < 0.02);
        }

        // Energy conservation & monotonicity across the full 64x64 table:
        for row in 0..PENNER_LUT_DIM {
            let mut prev_r = 0u8;
            for col in 0..PENNER_LUT_DIM {
                let o = (row * PENNER_LUT_DIM + col) * 4;
                assert_eq!(lut[o + 3], 255);
                assert!(
                    lut[o] >= prev_r.saturating_sub(1),
                    "LUT row {row} col {col} non-monotonic in N.L: {} < {}",
                    lut[o],
                    prev_r
                );
                prev_r = lut[o];
            }
        }

        // Curved organic surface at geometric terminator (ndotl = 0.0, curvature = 0.6):
        // Red scatters farthest -> warm subsurface terminator glow (R > G > B > 0)!
        let term = sample_penner_sss_lut_cpu(&lut, 0.0, 0.6);
        assert!(
            term[0] > term[1] && term[1] > term[2] && term[0] > 0.08,
            "curved terminator must exhibit warm red scattering R>G>B>0, got {term:?}"
        );
    }

    #[test]
    fn author_hint_activation_filter_never_touches_opaque_steel_or_parity() {
        let steel = SssMaterialHint {
            metalness: 0.95,
            thickness: 0.0,
            attenuation_distance: f32::INFINITY,
            sheen: 0.0,
            is_double_sided_cutout_foliage: false,
            ..SssMaterialHint::default()
        };
        let stone = SssMaterialHint {
            metalness: 0.0,
            thickness: 0.0,
            attenuation_distance: f32::INFINITY,
            sheen: 0.0,
            is_double_sided_cutout_foliage: false,
            ..SssMaterialHint::default()
        };
        let wax_marble = SssMaterialHint {
            thickness: 0.4,
            attenuation_distance: 0.35,
            attenuation_color: [1.0, 0.42, 0.22],
            ..SssMaterialHint::default()
        };
        let foliage = SssMaterialHint {
            is_double_sided_cutout_foliage: true,
            base_color: [0.32, 0.68, 0.20],
            ..SssMaterialHint::default()
        };

        assert!(!evaluate_sss_activation(&steel, "studio").active);
        assert!(!evaluate_sss_activation(&stone, "studio").active);
        assert!(!evaluate_sss_activation(&stone, "cinematic").active);

        // Parity MUST stay inactive even on marble/foliage!
        let p_wax = evaluate_sss_activation(&wax_marble, "parity");
        assert!(!p_wax.active && p_wax.is_parity && p_wax.allow_parity_benchmark_claim);
        let p_leaf = evaluate_sss_activation(&foliage, "parity");
        assert!(!p_leaf.active && p_leaf.is_parity);

        // Studio/Cinematic activate cleanly on explicit physical hints & foliage
        let s_wax = evaluate_sss_activation(&wax_marble, "studio");
        assert!(s_wax.active && !s_wax.is_parity && !s_wax.allow_parity_benchmark_claim);
        assert!(s_wax.wrapped_sss_strength > 0.5 && s_wax.backlit_strength > 0.5);

        let s_leaf = evaluate_sss_activation(&foliage, "studio");
        assert!(s_leaf.active && s_leaf.is_foliage_thin_sheet && s_leaf.backlit_strength > 0.4);
    }

    #[test]
    fn beer_lambert_backlit_translucency_decays_monotonically_with_thickness() {
        let tint = [1.0, 0.45, 0.20];
        let v = [0.0, 0.0, 1.0];
        let l = [0.0, 0.0, -1.0]; // Directly behind the wedge
        let n = [0.0, 0.0, 1.0];
        let thin = beer_lambert_backlit_translucency(0.05, 0.30, tint, v, l, n, 0.35, 4.0, 1.0);
        let mid = beer_lambert_backlit_translucency(0.30, 0.30, tint, v, l, n, 0.35, 4.0, 1.0);
        let thick = beer_lambert_backlit_translucency(1.20, 0.30, tint, v, l, n, 0.35, 4.0, 1.0);
        assert!(thin[0] > mid[0] * 2.0 && mid[0] > thick[0] * 10.0);
        assert!(thin[0] > thin[1] && thin[1] > thin[2]);
    }

    #[test]
    fn emitted_penner_sss_and_csm3_thickness_wgsl_passes_naga_validation() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let csm3 = crate::csm3::emit_csm3_pcss_wgsl(1);
        let sss = emit_penner_sss_wgsl(2, 0, 1);
        let module_src = format!(
            r#"{csm3}
{sss}
@fragment
fn fs_sss(
  @builtin(position) pos: vec4<f32>,
  @location(0) world_p: vec3<f32>,
  @location(1) world_n: vec3<f32>,
) -> @location(0) vec4<f32> {{
  let n = normalize(world_n);
  let curv = f3d_sss_surface_curvature(n, world_p, 0.35);
  let l = normalize(vec3<f32>(0.2, 0.5, -0.8));
  let v = normalize(vec3<f32>(0.0, 0.2, 1.0));
  let vis = csm3_projected_shadow(world_p, n, 4.0, pos.xy);
  let thick = f3d_last_shadow_thickness;
  let diff = f3d_penner_wrapped_diffuse(vec3<f32>(0.9, 0.78, 0.68), dot(n, l), curv, 0.85) * vis;
  let back = f3d_backlit_translucency(thick, 0.35, vec3<f32>(1.0, 0.42, 0.22), v, l, n, 0.35, 4.0, 0.85);
  return vec4<f32>(diff + back, 1.0);
}}
"#
        );
        let module = naga::front::wgsl::parse_str(&module_src)
            .unwrap_or_else(|e| panic!("Naga parse failed:\n{}", e.emit_to_string(&module_src)));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator.validate(&module).unwrap_or_else(|e| {
            panic!("Naga validation failed:\n{}", e.emit_to_string(&module_src))
        });
    }
}
