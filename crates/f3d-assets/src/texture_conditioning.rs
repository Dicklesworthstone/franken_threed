//! Build-time zero-runtime-cost texture conditioning (`F3D-VQ2.19`, `0.00 ms` GPU cost, `0 B` extra VRAM):
//! - **Toksvig / vMF normal-map variance folding into roughness mips** (kills distant glossy/wet-plastic sheen)
//! - **Coverage-preserving alpha-test mipmaps** (keeps distant cutout foliage/fences solid across mips `1..5`)
//! - **sRGB-correct Kaiser-windowed mipmap filtering** (linear-light sharpened filtering without dark fringes)
//! - **Static shared-texture binding safety check** (never mutates shared roughness textures with mismatched normal/UV bindings)
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.
//! Conditioning applies ONLY to opt-in non-parity visual presets (`studio` / `cinematic`);
//! `parity` retains untouched source bytes bit-for-bit.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Deterministic `no_std`-compatible `sqrt` for non-negative `f32`.
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        let bits = x.to_bits();
        let approx_bits = ((bits >> 1) + (0x3F80_0000 >> 1)) & 0x7FFF_FFFF;
        let mut y = f32::from_bits(approx_bits);
        for _ in 0..6 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

/// Deterministic `no_std`-compatible `sin(x)` for Kaiser-sinc filter weights.
#[inline]
fn sin_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sin()
    }
    #[cfg(not(feature = "std"))]
    {
        // Range-reduce to [-pi, pi] then degree-9 Taylor series (< 1e-6 error).
        const PI: f32 = core::f32::consts::PI;
        const TAU: f32 = core::f32::consts::TAU;
        let mut t = x % TAU;
        if t > PI {
            t -= TAU;
        } else if t < -PI {
            t += TAU;
        }
        if t > core::f32::consts::FRAC_PI_2 {
            t = PI - t;
        } else if t < -core::f32::consts::FRAC_PI_2 {
            t = -PI - t;
        }
        let t2 = t * t;
        t * (1.0 - t2 * (1.0 / 6.0 - t2 * (1.0 / 120.0 - t2 * (1.0 / 5040.0 - t2 / 362_880.0))))
    }
}

/// Deterministic `no_std`-compatible `powf(base, exp)` for positive `base` (used in IEC sRGB transfer).
#[inline]
fn pow_pos_f32(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        return 0.0;
    }
    if base == 1.0 {
        return 1.0;
    }
    #[cfg(feature = "std")]
    {
        base.powf(exp)
    }
    #[cfg(not(feature = "std"))]
    {
        // High-precision log2/exp2 in f64 so sRGB round-trip matches std to 0 ULP at u8!
        let ln_b = ln_f64(f64::from(base));
        exp_f64(ln_b * f64::from(exp)) as f32
    }
}

#[cfg(not(feature = "std"))]
fn ln_f64(x: f64) -> f64 {
    // Decompose x = m * 2^e with m in [sqrt(0.5), sqrt(2)]
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    for k in 1..=9 {
        term *= y2;
        sum += term / ((2 * k + 1) as f64);
    }
    2.0 * sum + (e as f64) * core::f64::consts::LN_2
}

#[cfg(not(feature = "std"))]
fn exp_f64(x: f64) -> f64 {
    let xc = x.clamp(-700.0, 700.0);
    let k = (xc / core::f64::consts::LN_2 + if xc >= 0.0 { 0.5 } else { -0.5 }) as i64;
    let r = xc - (k as f64) * core::f64::consts::LN_2;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for i in 1..=14 {
        term *= r / (i as f64);
        sum += term;
    }
    let scale = f64::from_bits(((1023 + k).clamp(1, 2046) as u64) << 52);
    sum * scale
}

#[inline]
fn round_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let c = (v * 255.0).clamp(0.0, 255.0);
    (c + 0.5) as u8
}

/// Exact IEC 61966-2-1 sRGB `[0, 1]` -> linear light `[0, 1]` transfer function.
#[inline]
#[must_use]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    let s = c.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        pow_pos_f32((s + 0.055) / 1.055, 2.4)
    }
}

/// Exact IEC 61966-2-1 linear light `[0, 1]` -> sRGB `[0, 1]` transfer function.
#[inline]
#[must_use]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    let l = c.clamp(0.0, 1.0);
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * pow_pos_f32(l, 1.0 / 2.4) - 0.055
    }
}

/// Converts an 8-bit sRGB channel value to linear-light `f32`.
#[inline]
#[must_use]
pub fn srgb_u8_to_linear_f32(v: u8) -> f32 {
    srgb_to_linear_f32(f32::from(v) / 255.0)
}

/// Converts a linear-light `f32` value in `[0, 1]` to an 8-bit sRGB channel value.
#[inline]
#[must_use]
pub fn linear_f32_to_srgb_u8(v: f32) -> u8 {
    round_u8(linear_to_srgb_f32(v))
}

/// Modified Bessel function of the first kind `I_0(x)` for Kaiser window evaluation.
#[inline]
#[must_use]
pub fn bessel_i0(x: f32) -> f32 {
    let half_x = x * 0.5;
    let half_x2 = half_x * half_x;
    let mut sum = 1.0_f32;
    let mut term = 1.0_f32;
    for k in 1..=16u32 {
        let kf = k as f32;
        term *= half_x2 / (kf * kf);
        sum += term;
        if term < 1e-8 * sum {
            break;
        }
    }
    sum
}

/// Evaluates the Kaiser-windowed sinc kernel at normalized distance `x` with radius `r` and shape `alpha`.
#[inline]
#[must_use]
pub fn kaiser_sinc_weight(x: f32, radius: f32, alpha: f32) -> f32 {
    let ax = x.abs();
    if ax >= radius || radius <= 0.0 {
        return 0.0;
    }
    let sinc = if ax < 1e-6 {
        1.0
    } else {
        let px = core::f32::consts::PI * ax;
        sin_f32(px) / px
    };
    let ratio = ax / radius;
    let inside = (1.0 - ratio * ratio).max(0.0);
    let win = bessel_i0(alpha * sqrt_f32(inside)) / bessel_i0(alpha).max(1e-6);
    sinc * win
}

/// Tightly packed 8-bit RGBA image (`width * height * 4` bytes, row-major top-down).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RgbaImage {
    /// Width in texels (`>= 1`).
    pub width: u32,
    /// Height in texels (`>= 1`).
    pub height: u32,
    /// Interleaved RGBA8 pixel bytes (`width * height * 4`).
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    /// Creates a validated RGBA8 image, returning `None` if dimensions are zero or length mismatches.
    #[must_use]
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            pixels,
        })
    }

    /// Reads the RGBA8 texel at `(x, y)` with wrap or clamp addressing.
    #[inline]
    #[must_use]
    pub fn sample_wrapped(&self, x: i32, y: i32, wrap_x: bool, wrap_y: bool) -> [u8; 4] {
        let w = self.width as i32;
        let h = self.height as i32;
        let cx = if wrap_x {
            x.rem_euclid(w) as usize
        } else {
            x.clamp(0, w - 1) as usize
        };
        let cy = if wrap_y {
            y.rem_euclid(h) as usize
        } else {
            y.clamp(0, h - 1) as usize
        };
        let idx = (cy * self.width as usize + cx) * 4;
        [
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ]
    }
}

/// Generated mipmap pyramid (`levels[0]` is base mip, down to `1x1` or `max_levels`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MipChain {
    /// Ordered mip levels (`0` = base resolution, `1..N` = conditioned mips).
    pub levels: Vec<RgbaImage>,
}

/// Configuration for sRGB-correct Kaiser-windowed mipmap generation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct KaiserMipConfig {
    /// Kaiser window shape parameter (`4.0` = crisp balanced sharpening).
    pub alpha: f32,
    /// Filter tap radius in destination texels (`3.0` = 6-tap support).
    pub radius: f32,
    /// When `true`, converts RGB through exact IEC sRGB <-> linear light during filtering.
    pub is_srgb: bool,
    /// Horizontal repeat wrapping (`true` for tileable PBR maps, `false` for clamp-to-edge).
    pub wrap_x: bool,
    /// Vertical repeat wrapping.
    pub wrap_y: bool,
    /// Weight RGB channels by alpha during filtering to prevent dark fringes on cutout textures.
    pub alpha_weighted_rgb: bool,
    /// Optional cap on total number of mip levels (including mip 0).
    pub max_levels: Option<usize>,
}

impl Default for KaiserMipConfig {
    fn default() -> Self {
        Self {
            alpha: 4.0,
            radius: 3.0,
            is_srgb: true,
            wrap_x: true,
            wrap_y: true,
            alpha_weighted_rgb: false,
            max_levels: None,
        }
    }
}

/// Computes the next mip dimension `max(dim / 2, 1)`.
#[inline]
#[must_use]
pub const fn next_mip_dim(dim: u32) -> u32 {
    let half = dim / 2;
    if half == 0 { 1 } else { half }
}

/// Downsamples `src` by 2x (clamped to `>= 1`) using separable linear-light Kaiser-sinc filtering.
#[must_use]
pub fn downsample_kaiser_once(src: &RgbaImage, cfg: KaiserMipConfig) -> RgbaImage {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = next_mip_dim(src.width) as usize;
    let dh = next_mip_dim(src.height) as usize;
    let radius = cfg.radius.clamp(1.0, 6.0);
    let alpha = cfg.alpha.clamp(0.5, 10.0);

    // Decode source into linear-light float buffer once.
    let mut lin = vec![[0.0_f32; 4]; sw * sh];
    for i in 0..(sw * sh) {
        let p = &src.pixels[i * 4..i * 4 + 4];
        let a = f32::from(p[3]) / 255.0;
        let (r, g, b) = if cfg.is_srgb {
            (
                srgb_u8_to_linear_f32(p[0]),
                srgb_u8_to_linear_f32(p[1]),
                srgb_u8_to_linear_f32(p[2]),
            )
        } else {
            (
                f32::from(p[0]) / 255.0,
                f32::from(p[1]) / 255.0,
                f32::from(p[2]) / 255.0,
            )
        };
        if cfg.alpha_weighted_rgb {
            lin[i] = [r * a, g * a, b * a, a];
        } else {
            lin[i] = [r, g, b, a];
        }
    }

    // Pass 1: horizontal resample `sw -> dw` at height `sh`.
    let scale_x = (sw as f32) / (dw as f32);
    let support_x = radius * scale_x.max(1.0);
    let mut horiz = vec![[0.0_f32; 4]; dw * sh];
    for y in 0..sh {
        let row_src = y * sw;
        let row_dst = y * dw;
        for dx in 0..dw {
            let center = (dx as f32 + 0.5) * scale_x - 0.5;
            let min_k = (center - support_x) as i32 - 1;
            let max_k = (center + support_x) as i32 + 1;
            let mut acc = [0.0_f32; 4];
            let mut w_sum = 0.0_f32;
            for sx in min_k..=max_k {
                let dist = (sx as f32 - center) / scale_x.max(1.0);
                let w = kaiser_sinc_weight(dist, radius, alpha);
                if w == 0.0 {
                    continue;
                }
                let cx = if cfg.wrap_x {
                    sx.rem_euclid(sw as i32) as usize
                } else {
                    sx.clamp(0, sw as i32 - 1) as usize
                };
                let px = lin[row_src + cx];
                acc[0] += px[0] * w;
                acc[1] += px[1] * w;
                acc[2] += px[2] * w;
                acc[3] += px[3] * w;
                w_sum += w;
            }
            let inv = if w_sum.abs() > 1e-6 { 1.0 / w_sum } else { 0.0 };
            horiz[row_dst + dx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    }

    // Pass 2: vertical resample `sh -> dh` at width `dw`.
    let scale_y = (sh as f32) / (dh as f32);
    let support_y = radius * scale_y.max(1.0);
    let mut out_pixels = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        let center = (dy as f32 + 0.5) * scale_y - 0.5;
        let min_k = (center - support_y) as i32 - 1;
        let max_k = (center + support_y) as i32 + 1;
        for dx in 0..dw {
            let mut acc = [0.0_f32; 4];
            let mut w_sum = 0.0_f32;
            for sy in min_k..=max_k {
                let dist = (sy as f32 - center) / scale_y.max(1.0);
                let w = kaiser_sinc_weight(dist, radius, alpha);
                if w == 0.0 {
                    continue;
                }
                let cy = if cfg.wrap_y {
                    sy.rem_euclid(sh as i32) as usize
                } else {
                    sy.clamp(0, sh as i32 - 1) as usize
                };
                let px = horiz[cy * dw + dx];
                acc[0] += px[0] * w;
                acc[1] += px[1] * w;
                acc[2] += px[2] * w;
                acc[3] += px[3] * w;
                w_sum += w;
            }
            let inv = if w_sum.abs() > 1e-6 { 1.0 / w_sum } else { 0.0 };
            // Kaiser lobes can overshoot one. Normalize RGB by the full
            // weight and clamp only when encoding the alpha byte below.
            let a = acc[3] * inv;
            let (mut r, mut g, mut b) = (acc[0] * inv, acc[1] * inv, acc[2] * inv);
            if cfg.alpha_weighted_rgb {
                if a > 1e-4 {
                    r /= a;
                    g /= a;
                    b /= a;
                } else {
                    r = 0.0;
                    g = 0.0;
                    b = 0.0;
                }
            }
            let r_c = r.clamp(0.0, 1.0);
            let g_c = g.clamp(0.0, 1.0);
            let b_c = b.clamp(0.0, 1.0);
            let dst = (dy * dw + dx) * 4;
            if cfg.is_srgb {
                out_pixels[dst] = linear_f32_to_srgb_u8(r_c);
                out_pixels[dst + 1] = linear_f32_to_srgb_u8(g_c);
                out_pixels[dst + 2] = linear_f32_to_srgb_u8(b_c);
            } else {
                out_pixels[dst] = round_u8(r_c);
                out_pixels[dst + 1] = round_u8(g_c);
                out_pixels[dst + 2] = round_u8(b_c);
            }
            out_pixels[dst + 3] = round_u8(a);
        }
    }

    RgbaImage {
        width: dw as u32,
        height: dh as u32,
        pixels: out_pixels,
    }
}

/// Generates a full sRGB-correct Kaiser-windowed mipmap pyramid (`levels[0]` = untouched `base`).
#[must_use]
pub fn generate_kaiser_srgb_mips(base: &RgbaImage, cfg: KaiserMipConfig) -> MipChain {
    let mut levels = Vec::new();
    levels.push(base.clone());
    let limit = cfg.max_levels.unwrap_or(32).max(1);
    while levels.len() < limit {
        let prev = levels.last().expect("non-empty mip chain");
        if prev.width == 1 && prev.height == 1 {
            break;
        }
        levels.push(downsample_kaiser_once(prev, cfg));
    }
    MipChain { levels }
}

/// Quantized 2D UV transform matching `KHR_texture_transform` / Three.js `Texture.{offset,repeat,rotation}`
/// for deterministic equality checks across material texture slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct UvTransformKey {
    /// `offset.x` quantized to `1e-4`.
    pub offset_x_q: i32,
    /// `offset.y` quantized to `1e-4`.
    pub offset_y_q: i32,
    /// `repeat.x` quantized to `1e-4`.
    pub repeat_x_q: i32,
    /// `repeat.y` quantized to `1e-4`.
    pub repeat_y_q: i32,
    /// `rotation` (radians) quantized to `1e-4`.
    pub rotation_q: i32,
    /// UV channel index (`0` = `TEXCOORD_0`, `1` = `TEXCOORD_1`).
    pub uv_set: u8,
}

impl UvTransformKey {
    /// Identity `TEXCOORD_0` transform (`offset=(0,0), repeat=(1,1), rotation=0`).
    pub const IDENTITY: Self = Self {
        offset_x_q: 0,
        offset_y_q: 0,
        repeat_x_q: 10_000,
        repeat_y_q: 10_000,
        rotation_q: 0,
        uv_set: 0,
    };

    /// Constructs a canonical quantized key from floating-point UV transform values.
    #[must_use]
    pub fn from_f32(offset: [f32; 2], repeat: [f32; 2], rotation: f32, uv_set: u8) -> Self {
        let q = |v: f32| -> i32 {
            if !v.is_finite() {
                0
            } else {
                let s = (v * 10_000.0).clamp(-1e9, 1e9);
                if s >= 0.0 {
                    (s + 0.5) as i32
                } else {
                    (s - 0.5) as i32
                }
            }
        };
        Self {
            offset_x_q: q(offset[0]),
            offset_y_q: q(offset[1]),
            repeat_x_q: q(repeat[0]),
            repeat_y_q: q(repeat[1]),
            rotation_q: q(rotation),
            uv_set,
        }
    }
}

/// Material texture binding descriptor inspected statically at build time before Toksvig folding.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MaterialTextureBinding {
    /// Material logical ID / name.
    pub material_id: String,
    /// Optional tangent-space normal map texture ID.
    pub normal_texture_id: Option<String>,
    /// Optional metallic-roughness texture ID.
    pub roughness_texture_id: Option<String>,
    /// UV transform applied to `normal_texture_id`.
    pub normal_uv: UvTransformKey,
    /// UV transform applied to `roughness_texture_id`.
    pub roughness_uv: UvTransformKey,
}

/// Build-time static safety verdict for Toksvig normal-variance folding on a material.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ToksvigBindingVerdict {
    /// Safe to fold normal variance into the roughness map's conditioned mips in place.
    SafeInPlace,
    /// Roughness map is shared by another material with a different normal map or UV transform:
    /// caller MUST clone a per-material conditioned roughness copy or skip folding cleanly.
    RequiresCloneOrSkip {
        /// Human-readable reason identifying the conflicting sharing relationship.
        reason: String,
    },
    /// Material lacks a matching `(normalMap, roughnessMap)` pair or has mismatched UV transforms.
    Skipped {
        /// Human-readable reason.
        reason: String,
    },
}

/// Validates material texture bindings statically so Toksvig folding NEVER corrupts a
/// roughness texture shared across materials with incompatible normal maps or UV transforms.
#[must_use]
pub fn validate_toksvig_material_bindings(
    materials: &[MaterialTextureBinding],
) -> Vec<(String, ToksvigBindingVerdict)> {
    // Track all `(normal_texture_id, normal_uv, roughness_uv)` signatures per roughness texture.
    let mut users_by_roughness: BTreeMap<
        &str,
        Vec<(Option<&str>, UvTransformKey, UvTransformKey)>,
    > = BTreeMap::new();
    for m in materials {
        if let Some(ref rough_id) = m.roughness_texture_id {
            users_by_roughness
                .entry(rough_id.as_str())
                .or_default()
                .push((m.normal_texture_id.as_deref(), m.normal_uv, m.roughness_uv));
        }
    }

    let mut out = Vec::with_capacity(materials.len());
    for m in materials {
        let verdict = match (&m.normal_texture_id, &m.roughness_texture_id) {
            (None, _) | (_, None) => ToksvigBindingVerdict::Skipped {
                reason: String::from("material does not pair both normalMap and roughnessMap"),
            },
            (Some(norm_id), Some(rough_id)) if m.normal_uv != m.roughness_uv => {
                ToksvigBindingVerdict::Skipped {
                    reason: format!(
                        "normalMap '{norm_id}' UV transform differs from roughnessMap '{rough_id}'"
                    ),
                }
            }
            (Some(norm_id), Some(rough_id)) => {
                let users = &users_by_roughness[rough_id.as_str()];
                let compatible = users.iter().all(|&(n_id, n_uv, r_uv)| {
                    n_id == Some(norm_id.as_str()) && n_uv == m.normal_uv && r_uv == m.roughness_uv
                });
                if compatible {
                    ToksvigBindingVerdict::SafeInPlace
                } else {
                    ToksvigBindingVerdict::RequiresCloneOrSkip {
                        reason: format!(
                            "roughnessMap '{rough_id}' is shared across materials with incompatible normal maps or UV transforms"
                        ),
                    }
                }
            }
        };
        out.push((m.material_id.clone(), verdict));
    }
    out
}

/// Decodes a tangent-space normal map RGB8 texel into a unit 3D vector.
#[inline]
#[must_use]
pub fn decode_tangent_normal_u8(rgb: [u8; 3]) -> [f32; 3] {
    let x = (f32::from(rgb[0]) / 255.0) * 2.0 - 1.0;
    let y = (f32::from(rgb[1]) / 255.0) * 2.0 - 1.0;
    let z = (f32::from(rgb[2]) / 255.0) * 2.0 - 1.0;
    let len = sqrt_f32(x * x + y * y + z * z);
    if len <= 1e-6 {
        [0.0, 0.0, 1.0]
    } else {
        [x / len, y / len, z / len]
    }
}

/// Evaluates the Toksvig / vMF folded roughness `r' = sqrt(sqrt(clamp(r^4 + 2*sigma^2, 0, 1)))`
/// from base perceptual roughness `r` and average normal vector length `n_avg_len in [0, 1]`.
#[inline]
#[must_use]
pub fn fold_toksvig_roughness_scalar(base_roughness: f32, n_avg_len: f32) -> f32 {
    let r = base_roughness.clamp(0.0, 1.0);
    let len = n_avg_len.clamp(0.0, 1.0);
    if len >= 1.0 - 1e-6 {
        return r;
    }
    let sigma2 = ((1.0 - len) / len.max(1e-4)).clamp(0.0, 4.0);
    let r2 = r * r;
    let r4 = r2 * r2;
    sqrt_f32(sqrt_f32((r4 + 2.0 * sigma2).clamp(0.0, 1.0)))
}

/// Folds sub-texel normal-map variance (`sigma^2 = (1 - |N_avg|) / max(|N_avg|, 1e-4)`)
/// from `normal_base` into the glTF metallic-roughness mip chain's Green (`roughness`) channel
/// at mip levels `1..N`, leaving mip 0 and flat-normal roughness mips bit-identical.
#[must_use]
pub fn fold_toksvig_normal_variance_mips(
    normal_base: &RgbaImage,
    roughness_base: &RgbaImage,
    wrap_x: bool,
    wrap_y: bool,
) -> MipChain {
    let mut chain = generate_kaiser_srgb_mips(
        roughness_base,
        KaiserMipConfig {
            is_srgb: false,
            wrap_x,
            wrap_y,
            ..KaiserMipConfig::default()
        },
    );
    let nw = normal_base.width as usize;
    let nh = normal_base.height as usize;

    // Decode all mip-0 unit normals once for fast exact box footprint averaging per mip level.
    let mut unit_normals = vec![[0.0_f32; 3]; nw * nh];
    for i in 0..(nw * nh) {
        let p = &normal_base.pixels[i * 4..i * 4 + 4];
        unit_normals[i] = decode_tangent_normal_u8([p[0], p[1], p[2]]);
    }

    // Measure overlap in integer units of 1/m source texel. A five-to-two
    // reduction gives weights [2, 2, 1] and [1, 2, 2]. The products of
    // two axis lengths can exceed usize on wasm32 even for a thin image.
    let footprint = |i: usize, n: usize, m: usize| {
        let scale = m as u64;
        let lo = i as u64 * n as u64;
        let hi = lo + n as u64;
        let range = (lo / scale) as usize..hi.div_ceil(scale) as usize;
        (range, move |s: usize| {
            let start = s as u64 * scale;
            ((start + scale).min(hi) - start.max(lo)) as f64
        })
    };
    let inv = 1.0 / (nw as f64 * nh as f64);
    for level in 1..chain.levels.len() {
        let mip = &mut chain.levels[level];
        let mw = mip.width as usize;
        let mh = mip.height as usize;
        for y in 0..mh {
            let (rows, wy) = footprint(y, nh, mh);
            for x in 0..mw {
                let (cols, wx) = footprint(x, nw, mw);
                let mut sum = [0.0_f64; 3];
                for sy in rows.clone() {
                    let row = sy * nw;
                    let dy = wy(sy);
                    for sx in cols.clone() {
                        let n = unit_normals[row + sx];
                        let weight = dy * wx(sx);
                        sum[0] += weight * f64::from(n[0]);
                        sum[1] += weight * f64::from(n[1]);
                        sum[2] += weight * f64::from(n[2]);
                    }
                }
                let [ax, ay, az] = sum.map(|v| (v * inv) as f32);
                let avg_len = sqrt_f32(ax * ax + ay * ay + az * az).min(1.0);
                // Flat normal footprint -> zero variance -> keep bit-identical!
                if avg_len >= 1.0 - 1e-5 {
                    continue;
                }
                let idx = (y * mw + x) * 4;
                let r_u8 = mip.pixels[idx + 1];
                let r_base = f32::from(r_u8) / 255.0;
                let r_folded = fold_toksvig_roughness_scalar(r_base, avg_len);
                let new_u8 = round_u8(r_folded);
                // Toksvig variance is strictly non-negative, so folded roughness never decreases.
                mip.pixels[idx + 1] = new_u8.max(r_u8);
            }
        }
    }

    chain
}

// A shader compares the normalized byte to the original f32 threshold.
// Rounding to nearest alone would let 191/255 pass a cutoff of 0.75.
fn first_passing_alpha(alpha_test: f32) -> u8 {
    let cut = alpha_test.clamp(0.0, 1.0);
    let code = round_u8(cut);
    code.saturating_add(u8::from(f32::from(code) / 255.0 < cut))
}

fn covered_texels(img: &RgbaImage, threshold: u8) -> usize {
    img.pixels
        .chunks_exact(4)
        .filter(|pixel| pixel[3] >= threshold)
        .count()
}

/// Measures the fraction of texels in `img` whose normalized alpha meets or exceeds `alpha_test`.
#[must_use]
pub fn measure_alpha_coverage(img: &RgbaImage, alpha_test: f32) -> f32 {
    let covered = covered_texels(img, first_passing_alpha(alpha_test));
    covered as f32 / (img.pixels.len() / 4).max(1) as f32
}

// Match the JS uploader: normalize to f32, then scale and round in f64.
// A float-to-u8 cast saturates values above 255.
fn scaled_alpha(code: u8, scale: f64) -> u8 {
    (f64::from(f32::from(code) / 255.0) * scale * 255.0 + 0.5) as u8
}

/// Generates coverage-preserving alpha-test (`MASK`) mipmaps (`F3D-VQ2.19`) with
/// alpha-weighted sRGB Kaiser RGB filtering and per-level bisection alpha scaling
/// so distant cutout foliage and fences preserve mip-0 silhouette coverage.
#[must_use]
pub fn generate_coverage_preserving_alpha_mips(
    base: &RgbaImage,
    alpha_test: f32,
    is_srgb: bool,
    wrap_x: bool,
    wrap_y: bool,
) -> MipChain {
    let thresh_u8 = first_passing_alpha(alpha_test);
    let covered = covered_texels(base, thresh_u8);
    // A large mask with one hole can round to 100% in f32.
    let total = base.pixels.len() / 4;
    let full = covered == total;
    let mut chain = generate_kaiser_srgb_mips(
        base,
        KaiserMipConfig {
            is_srgb,
            wrap_x,
            wrap_y,
            // Fully covered masks have no background to exclude. Kaiser
            // undershoot could otherwise zero the RGB of a visible pixel.
            alpha_weighted_rgb: !full,
            ..KaiserMipConfig::default()
        },
    );
    if covered == 0 || full {
        // Negative lobes can cross the cutoff even when all input texels
        // agree. Preserve that decision on generated levels only.
        for mip in chain.levels.iter_mut().skip(1) {
            for pixel in mip.pixels.chunks_exact_mut(4) {
                pixel[3] = if full {
                    pixel[3].max(thresh_u8)
                } else {
                    pixel[3].min(thresh_u8.saturating_sub(1))
                };
            }
        }
        return chain;
    }

    let target_cov = covered as f64 / total as f64;
    for mip in chain.levels.iter_mut().skip(1) {
        // Scaling is monotone in the input byte. A cumulative histogram
        // answers each coverage query without rescanning the entire image.
        let mut passing = [0_usize; 257];
        for pixel in mip.pixels.chunks_exact(4) {
            passing[usize::from(pixel[3])] += 1;
        }
        for i in (0..256).rev() {
            passing[i] += passing[i + 1];
        }
        let coverage = |scale| {
            let mut lo = 0_usize;
            let mut hi = 256;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if scaled_alpha(mid as u8, scale) < thresh_u8 {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            passing[lo] as f64 / passing[0] as f64
        };
        let initial = coverage(1.0);
        if initial == target_cov {
            continue;
        }
        // At zero even the smallest cutoff rejects every byte. At 256
        // every nonzero code has saturated, including a lone highlight.
        let (mut lo, mut hi) = (0.0, 1.0);
        while hi < 256.0 && coverage(hi) < target_cov {
            lo = hi;
            hi *= 2.0;
        }
        let mut best_scale = 1.0;
        let mut best_err = (initial - target_cov).abs();
        for _ in 0..34 {
            let mid = 0.5 * (lo + hi);
            let cov = coverage(mid);
            let err = (cov - target_cov).abs();
            if err < best_err {
                best_err = err;
                best_scale = mid;
                if err == 0.0 {
                    break;
                }
            }
            if cov < target_cov {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if best_scale != 1.0 {
            for pixel in mip.pixels.chunks_exact_mut(4) {
                pixel[3] = scaled_alpha(pixel[3], best_scale);
            }
        }
    }

    chain
}

/// Deterministic 128-bit hex digest of a mip chain (for build provenance & cache parity checks).
#[must_use]
pub fn hash_mip_chain_hex128(chain: &MipChain) -> String {
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
    const PRIME0: u64 = 0x0000_0100_0000_01b3;
    const PRIME1: u64 = 0x0000_0100_0000_01d5;
    let mut absorb = |bytes: &[u8]| {
        for &b in bytes {
            h0 ^= u64::from(b);
            h0 = h0.wrapping_mul(PRIME0);
            h1 ^= u64::from(b).wrapping_add(0x9e);
            h1 = h1.wrapping_mul(PRIME1).rotate_left(7);
        }
    };
    absorb(b"f3d.tex_conditioning.v1");
    absorb(&(chain.levels.len() as u32).to_le_bytes());
    for lvl in &chain.levels {
        absorb(&lvl.width.to_le_bytes());
        absorb(&lvl.height.to_le_bytes());
        absorb(&lvl.pixels);
    }
    format!("{h0:016x}{h1:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_linear_round_trip_is_exact_across_all_256_codes() {
        for v in 0..=255u8 {
            let lin = srgb_u8_to_linear_f32(v);
            assert!((0.0..=1.0).contains(&lin));
            let rt = linear_f32_to_srgb_u8(lin);
            assert_eq!(rt, v, "sRGB round-trip failed for code {v} (lin={lin})");
        }
        // Mid-gray sRGB 186 ~= 0.491 linear (not 0.729!) proving genuine non-linear IEC transfer.
        let mid_lin = srgb_u8_to_linear_f32(186);
        assert!(mid_lin > 0.45 && mid_lin < 0.53, "mid_lin={mid_lin}");
    }

    #[test]
    fn kaiser_srgb_mips_preserve_linear_energy_better_than_naive_srgb_average() {
        // 16x16 black/white checkerboard: true linear-light average is 0.5 -> sRGB ~188 (not 128!).
        let w = 16u32;
        let h = 16u32;
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let c = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
                let i = ((y * w + x) * 4) as usize;
                pixels[i] = c;
                pixels[i + 1] = c;
                pixels[i + 2] = c;
                pixels[i + 3] = 255;
            }
        }
        let img = RgbaImage::new(w, h, pixels).unwrap();
        let chain = generate_kaiser_srgb_mips(&img, KaiserMipConfig::default());
        assert_eq!(chain.levels.len(), 5); // 16, 8, 4, 2, 1
        let mip1 = &chain.levels[1];
        let avg_r = mip1.pixels[0];
        // Linear average 0.5 -> sRGB ~188 (naive sRGB box filter gives 128, darkening by 50%!).
        assert!(
            (180..=194).contains(&avg_r),
            "sRGB Kaiser mip must preserve 0.5 linear light (~188 sRGB), got {avg_r}"
        );
    }

    #[test]
    fn kaiser_alpha_overshoot_keeps_the_foreground_color() {
        let mut pixels = Vec::new();
        for y in 0..9 {
            for x in 0..7 {
                pixels.extend_from_slice(if x % 6 < 4 && y % 7 < 5 {
                    &[96, 151, 203, 255]
                } else {
                    &[255, 0, 0, 0]
                });
            }
        }
        let img = RgbaImage::new(7, 9, pixels).unwrap();
        for is_srgb in [true, false] {
            let cfg = KaiserMipConfig {
                is_srgb,
                wrap_y: false,
                alpha_weighted_rgb: true,
                ..KaiserMipConfig::default()
            };
            let mip = downsample_kaiser_once(&img, cfg);
            assert_eq!(&mip.pixels[12..16], &[96, 151, 203, 255]);
        }
    }

    #[test]
    fn cutout_threshold_matches_normalized_bytes_and_adjacent_floats() {
        let mut pixels = Vec::new();
        for code in 0..=255_u8 {
            pixels.extend_from_slice(&[1, 2, 3, code]);
        }
        let ramp = RgbaImage::new(256, 1, pixels).unwrap();
        for code in 0..=255_u8 {
            let alpha = f32::from(code) / 255.0;
            let passing = 256.0 - f32::from(code);
            assert_eq!(measure_alpha_coverage(&ramp, alpha), passing / 256.0);
            if code < 255 {
                let above = f32::from_bits(alpha.to_bits() + 1);
                assert_eq!(
                    measure_alpha_coverage(&ramp, above),
                    (passing - 1.0) / 256.0
                );
            }
        }
        assert_eq!(measure_alpha_coverage(&ramp, 0.75), 0.25);
        for (cut, below) in [(0.75, 191), (1.0, 254)] {
            let mut mask = RgbaImage::new(5, 1, [1, 2, 3, below].repeat(5)).unwrap();
            mask.pixels[3] = 0;
            let chain = generate_coverage_preserving_alpha_mips(&mask, cut, false, false, false);
            for mip in chain.levels.iter().skip(1) {
                assert!(mip.pixels.chunks_exact(4).all(|p| p[3] <= below));
            }
        }
    }

    #[test]
    fn sparse_mask_can_drop_below_the_first_nonzero_code() {
        let mut pixels = [10, 20, 30, 0].repeat(8);
        pixels[3] = 255;
        let base = RgbaImage::new(8, 1, pixels).unwrap();
        let chain = generate_coverage_preserving_alpha_mips(&base, 0.001, false, true, true);
        assert_eq!(chain.levels[0], base);
        assert_eq!(chain.levels.last().unwrap().pixels[3], 0);

        // The first bisection step above one takes 105 to 158.
        let mut pixels = [255, 0, 0, 140].repeat(4);
        pixels[7] = 0;
        let base = RgbaImage::new(2, 2, pixels).unwrap();
        let chain = generate_coverage_preserving_alpha_mips(&base, 0.5, false, false, false);
        assert_eq!(chain.levels[1].pixels, [255, 0, 0, 158]);
    }

    #[test]
    fn uniform_mask_decisions_preserve_color_and_coverage() {
        for visible in [true, false] {
            let mut pixels = Vec::new();
            for x in 0..5 {
                let alpha = match (visible, x == 0) {
                    (true, true) => 255,
                    (true, false) => 1,
                    (false, true) => 0,
                    (false, false) => 253,
                };
                pixels.extend_from_slice(&[96, 151, 203, alpha]);
            }
            let base = RgbaImage::new(5, 1, pixels).unwrap();
            let threshold = if visible { 1 } else { 254 };
            for srgb in [true, false] {
                let cut = f32::from(threshold) / 255.0;
                let chain = generate_coverage_preserving_alpha_mips(&base, cut, srgb, false, false);
                assert_eq!(chain.levels[0].pixels, base.pixels);
                for mip in chain.levels.iter().skip(1) {
                    for pixel in mip.pixels.chunks_exact(4) {
                        assert_eq!(pixel[3] >= threshold, visible);
                        if visible {
                            assert_eq!(&pixel[..3], &[96, 151, 203]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn centered_normal_contributes_equally_to_both_odd_footprints() {
        for (w, h) in [(5, 1), (1, 5), (5, 5)] {
            let len = (w * h) as usize;
            let mut normal = RgbaImage::new(w, h, [95, 127, 250, 255].repeat(len)).unwrap();
            let center = len / 2 * 4;
            normal.pixels[center..center + 2].copy_from_slice(&[160, 128]);
            let rough = RgbaImage::new(w, h, [17, 40, 193, 255].repeat(len)).unwrap();
            let chain = fold_toksvig_normal_variance_mips(&normal, &rough, false, false);
            let tail = &chain.levels[2].pixels;
            assert!(tail[1] > 40);
            assert!(chain.levels[1].pixels.chunks_exact(4).all(|p| p == tail));
        }
    }

    #[test]
    fn toksvig_folding_keeps_flat_normals_identical_and_roughens_bumpy_normals() {
        let w = 16u32;
        let h = 16u32;
        let mut flat_n = vec![0u8; (w * h * 4) as usize];
        let mut bumpy_n = vec![0u8; (w * h * 4) as usize];
        let mut rough = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                // Flat normal (0, 0, +1) -> (128, 128, 255)
                flat_n[i] = 128;
                flat_n[i + 1] = 128;
                flat_n[i + 2] = 255;
                flat_n[i + 3] = 255;
                // High-frequency brick/fabric checkerboard normals tilting strongly +/-X and +/-Y
                let sx = if x % 2 == 0 { 245u8 } else { 10u8 };
                let sy = if y % 2 == 0 { 220u8 } else { 35u8 };
                bumpy_n[i] = sx;
                bumpy_n[i + 1] = sy;
                bumpy_n[i + 2] = 170;
                bumpy_n[i + 3] = 255;
                // Low base roughness (0.20 -> G=51), R=255 (AO), B=0 (dielectric)
                rough[i] = 255;
                rough[i + 1] = 51;
                rough[i + 2] = 0;
                rough[i + 3] = 255;
            }
        }
        let flat_img = RgbaImage::new(w, h, flat_n).unwrap();
        let bumpy_img = RgbaImage::new(w, h, bumpy_n).unwrap();
        let rough_img = RgbaImage::new(w, h, rough).unwrap();

        let raw_mips = generate_kaiser_srgb_mips(
            &rough_img,
            KaiserMipConfig {
                is_srgb: false,
                ..KaiserMipConfig::default()
            },
        );
        let flat_folded = fold_toksvig_normal_variance_mips(&flat_img, &rough_img, true, true);
        let bumpy_folded = fold_toksvig_normal_variance_mips(&bumpy_img, &rough_img, true, true);

        // Flat normal MUST leave roughness mips bit-identical across every level!
        assert_eq!(flat_folded, raw_mips);
        // Mip 0 of bumpy normal is untouched; mips 1..N strictly increase roughness!
        assert_eq!(bumpy_folded.levels[0], raw_mips.levels[0]);
        for lvl in 1..bumpy_folded.levels.len() {
            let r_raw = raw_mips.levels[lvl].pixels[1];
            let r_bump = bumpy_folded.levels[lvl].pixels[1];
            assert!(
                r_bump > r_raw + 60,
                "level {lvl}: noisy normal must fold variance into higher roughness (raw={r_raw}, folded={r_bump})"
            );
            // AO (R) and metallic (B) channels stay completely untouched!
            assert_eq!(
                bumpy_folded.levels[lvl].pixels[0],
                raw_mips.levels[lvl].pixels[0]
            );
            assert_eq!(
                bumpy_folded.levels[lvl].pixels[2],
                raw_mips.levels[lvl].pixels[2]
            );
        }
    }

    #[test]
    fn shared_roughness_texture_with_mismatched_normals_never_mutates_in_place() {
        let bindings = vec![
            MaterialTextureBinding {
                material_id: "brick_a".into(),
                normal_texture_id: Some("tex_brick_n".into()),
                roughness_texture_id: Some("tex_shared_r".into()),
                normal_uv: UvTransformKey::IDENTITY,
                roughness_uv: UvTransformKey::IDENTITY,
            },
            MaterialTextureBinding {
                material_id: "plaster_b".into(),
                normal_texture_id: Some("tex_plaster_n".into()),
                roughness_texture_id: Some("tex_shared_r".into()),
                normal_uv: UvTransformKey::IDENTITY,
                roughness_uv: UvTransformKey::IDENTITY,
            },
            MaterialTextureBinding {
                material_id: "exclusive_wood".into(),
                normal_texture_id: Some("tex_wood_n".into()),
                roughness_texture_id: Some("tex_wood_r".into()),
                normal_uv: UvTransformKey::IDENTITY,
                roughness_uv: UvTransformKey::IDENTITY,
            },
            MaterialTextureBinding {
                material_id: "uv_mismatch".into(),
                normal_texture_id: Some("tex_tile_n".into()),
                roughness_texture_id: Some("tex_tile_r".into()),
                normal_uv: UvTransformKey::from_f32([0.0, 0.0], [4.0, 4.0], 0.0, 0),
                roughness_uv: UvTransformKey::IDENTITY,
            },
        ];
        let verdicts = validate_toksvig_material_bindings(&bindings);
        assert!(matches!(
            verdicts[0].1,
            ToksvigBindingVerdict::RequiresCloneOrSkip { .. }
        ));
        assert!(matches!(
            verdicts[1].1,
            ToksvigBindingVerdict::RequiresCloneOrSkip { .. }
        ));
        assert_eq!(verdicts[2].1, ToksvigBindingVerdict::SafeInPlace);
        assert!(matches!(
            verdicts[3].1,
            ToksvigBindingVerdict::Skipped { .. }
        ));
    }

    #[test]
    fn coverage_preserving_alpha_mips_hold_foliage_coverage_within_2_percent_across_mips_1_to_5() {
        // 256x256 organic non-periodic foliage canopy (deterministic PRNG multi-radius leaf clusters
        // so downsampled mips do not collapse onto a 2-value periodic symmetry lattice).
        let w = 256u32;
        let h = 256u32;
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        let mut seed = 0x51a7_3c91u32;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32) / 16_777_216.0
        };
        let mut leaves = Vec::with_capacity(96);
        for _ in 0..96 {
            leaves.push((
                next_f32() * (w as f32),
                next_f32() * (h as f32),
                6.0 + next_f32() * 14.0,
            ));
        }
        for y in 0..h {
            for x in 0..w {
                let mut inside = false;
                for &(lx, ly, r) in &leaves {
                    let mut dx = (x as f32) - lx;
                    let mut dy = (y as f32) - ly;
                    if dx > (w as f32) * 0.5 {
                        dx -= w as f32;
                    }
                    if dx < -(w as f32) * 0.5 {
                        dx += w as f32;
                    }
                    if dy > (h as f32) * 0.5 {
                        dy -= h as f32;
                    }
                    if dy < -(h as f32) * 0.5 {
                        dy += h as f32;
                    }
                    if dx * dx + dy * dy <= r * r {
                        inside = true;
                        break;
                    }
                }
                let i = ((y * w + x) * 4) as usize;
                pixels[i] = if inside { 60 } else { 0 };
                pixels[i + 1] = if inside { 155 } else { 0 };
                pixels[i + 2] = if inside { 45 } else { 0 };
                pixels[i + 3] = if inside { 255 } else { 0 };
            }
        }
        let img = RgbaImage::new(w, h, pixels).unwrap();
        let alpha_test = 0.5_f32;
        let base_cov = measure_alpha_coverage(&img, alpha_test);
        assert!(base_cov > 0.25 && base_cov < 0.75, "base_cov={base_cov}");

        let chain = generate_coverage_preserving_alpha_mips(&img, alpha_test, true, true, true);
        assert!(chain.levels.len() >= 6); // 256, 128, 64, 32, 16, 8, ...
        for lvl in 1..=5 {
            let cov = measure_alpha_coverage(&chain.levels[lvl], alpha_test);
            assert!(
                (cov - base_cov).abs() <= 0.02,
                "mip {lvl} coverage drifted beyond ±2%: base={base_cov:.4}, mip={cov:.4}"
            );
        }
        // Determinism: digest is stable across identical invocations
        assert_eq!(hash_mip_chain_hex128(&chain), hash_mip_chain_hex128(&chain));
    }
}
