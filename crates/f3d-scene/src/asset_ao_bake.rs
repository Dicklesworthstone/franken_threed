//! Build-time safe-Rust Asset-Local Channel A GI baker (`F3D-VQ2.18`).
//!
//! Computes light-independent, asset-local geometry transfer per packed mesh using
//! [`TriangleBvh`]:
//! - `multi_bounce_ao` (`unorm8`, Jimenez et al. 2016 albedo-boosted multi-bounce AO)
//! - `sky_exposure` (`unorm8`, upper-hemisphere unobstructed sky visibility)
//! - `bent_normal` (object-space Cigolle octahedral `unorm8×2` / `snorm8×2`, 4 B/sample `rgba8unorm`)
//!
//! ## Architectural & Parity Contract
//! - Strictly `#![forbid(unsafe_code)]` with zero Rayon dependency.
//! - Native build-time parallelism (`bake_vertices_channel_a_parallel`) uses
//!   `std::thread::scope` with deterministic index-keyed sampling and fixed chunking,
//!   producing bit-identical output independent of thread count, and is strictly gated
//!   out of `wasm32` targets so zero raytracer code ships to browser Wasm.
//! - Strictly inactive under [`ChannelABakePreset::Parity`] (returns `None`, 0 bytes emitted).
//! - Leaves caller's source vertex/normal/UV/index slices completely untouched.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use f3d_math::{Ray, Vector3};

use crate::bvh::{TriangleBvh, TrianglePrim};

/// Visual preset controlling Asset-Local Channel A baking (`F3D-VQ2.18`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ChannelABakePreset {
    /// Strict Three.js r186 parity — baking MUST stay disabled (returns `None`).
    Parity,
    /// Opt-in `studio` preset (64 stratified R2 hemisphere rays/sample).
    Studio,
    /// Opt-in `cinematic` preset (128 stratified R2 hemisphere rays/sample).
    Cinematic,
}

impl ChannelABakePreset {
    /// Canonical default ray count per sample point (`0` for `Parity`).
    #[inline]
    #[must_use]
    pub const fn default_samples(self) -> u16 {
        match self {
            Self::Parity => 0,
            Self::Studio => 64,
            Self::Cinematic => 128,
        }
    }

    /// Returns `true` iff this preset is parity (baking strictly disabled).
    #[inline]
    #[must_use]
    pub const fn is_parity(self) -> bool {
        matches!(self, Self::Parity)
    }
}

/// Configuration for Asset-Local Channel A baking.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChannelABakeConfig {
    /// Target visual preset (`Parity` returns `None`).
    pub preset: ChannelABakePreset,
    /// Optional explicit hemisphere ray count override (ignored under `Parity`).
    pub sample_count_override: Option<u16>,
    /// Maximum local occlusion ray distance (`<= 0.0` auto-selects `0.5 * mesh_diagonal`).
    pub max_distance: f32,
    /// Diffuse reflectance luminance in `[0, 1]` used by Jimenez multi-bounce AO (default `0.5`).
    pub albedo_luma: f32,
    /// Asset-local sky-up axis (default `[0.0, 1.0, 0.0]`).
    pub sky_up: [f32; 3],
    /// Whether occlusion rays cull backfaces (default `false` so single-sided interior walls block sky leaks).
    pub backface_culling: bool,
    /// Multiplier for Wächter-Binder ray-origin self-intersection offset (default `1.0`).
    pub self_intersection_scale: f32,
}

impl Default for ChannelABakeConfig {
    fn default() -> Self {
        Self {
            preset: ChannelABakePreset::Studio,
            sample_count_override: None,
            max_distance: 0.0,
            albedo_luma: 0.5,
            sky_up: [0.0, 1.0, 0.0],
            backface_culling: false,
            self_intersection_scale: 1.0,
        }
    }
}

impl ChannelABakeConfig {
    /// Effective hemisphere ray count (`0` under `Parity`).
    #[inline]
    #[must_use]
    pub fn effective_samples(&self) -> u16 {
        if self.preset.is_parity() {
            0
        } else {
            self.sample_count_override
                .unwrap_or_else(|| self.preset.default_samples())
                .max(1)
        }
    }
}

/// Compact 4-byte (`rgba8unorm`) Asset-Local Channel A sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChannelASample {
    /// Jimenez multi-bounce ambient occlusion (`0 = occluded, 255 = open`).
    pub multi_bounce_ao: u8,
    /// Upper-hemisphere unobstructed sky visibility (`0 = interior/occluded, 255 = open sky`).
    pub sky_exposure: u8,
    /// Object-space Cigolle octahedral bent normal packed into `unorm8×2` (`oct * 0.5 + 0.5`).
    pub bent_normal_oct_u8: [u8; 2],
}

impl ChannelASample {
    /// Packs the sample into 4 GPU-ready `rgba8unorm` bytes.
    #[inline]
    #[must_use]
    pub const fn to_rgba8(self) -> [u8; 4] {
        [
            self.multi_bounce_ao,
            self.sky_exposure,
            self.bent_normal_oct_u8[0],
            self.bent_normal_oct_u8[1],
        ]
    }

    /// Unpacks 4 `rgba8unorm` bytes into a [`ChannelASample`].
    #[inline]
    #[must_use]
    pub const fn from_rgba8(px: [u8; 4]) -> Self {
        Self {
            multi_bounce_ao: px[0],
            sky_exposure: px[1],
            bent_normal_oct_u8: [px[2], px[3]],
        }
    }

    /// Returns the object-space Cigolle octahedral bent normal as signed `snorm8×2` in `[-127, 127]`.
    #[inline]
    #[must_use]
    pub fn bent_normal_snorm8(self) -> [i8; 2] {
        let to_s8 = |u: u8| -> i8 {
            let f = (f32::from(u) / 255.0) * 2.0 - 1.0;
            let q = (f * 127.0).clamp(-127.0, 127.0);
            if q >= 0.0 {
                (q + 0.5) as i8
            } else {
                (q - 0.5) as i8
            }
        };
        [
            to_s8(self.bent_normal_oct_u8[0]),
            to_s8(self.bent_normal_oct_u8[1]),
        ]
    }

    /// Decodes the packed octahedral bent normal back into a unit object-space 3D vector.
    #[inline]
    #[must_use]
    pub fn decode_bent_normal(self) -> [f32; 3] {
        decode_oct_normal_u8(self.bent_normal_oct_u8)
    }
}

/// Complete output of an Asset-Local Channel A bake pass.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChannelABakeResult {
    /// Baked 4-byte samples (`len == vertex_count` for vertex mode, or `atlas_width * atlas_height` for UV1 atlas mode).
    pub samples: Vec<ChannelASample>,
    /// Ray count used per sample point.
    pub sample_count_per_point: u16,
    /// Non-zero atlas width when baked in `AtlasUv1` mode (`0` for `VertexStream`).
    pub atlas_width: u16,
    /// Non-zero atlas height when baked in `AtlasUv1` mode (`0` for `VertexStream`).
    pub atlas_height: u16,
}

impl ChannelABakeResult {
    /// Serializes all samples into a flat `rgba8unorm` byte buffer (`samples.len() * 4` bytes)
    /// ready for `f3d_assets::encode_f3gi_v1`.
    #[must_use]
    pub fn to_rgba8_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.samples.len() * 4);
        for s in &self.samples {
            out.extend_from_slice(&s.to_rgba8());
        }
        out
    }

    /// Deterministic FNV-1a 64-bit hash over the baked `rgba8unorm` sample stream
    /// (used to prove 1-thread vs N-thread bit-identity).
    #[must_use]
    pub fn content_hash_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for s in &self.samples {
            for b in s.to_rgba8() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

/// Composed result of combining build-time Asset-Local Channel A transfer with screen-space SSGI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComposedGiSample {
    /// `min(baked_ao, ssgi_ao)` — never multiplies or double-darkens!
    pub effective_ao: f32,
    /// Distant sky IBL multiplier from baked `sky_exposure` in `[0, 1]`.
    pub sky_ibl_scale: f32,
    /// Confidence-blended unit world-space bent normal.
    pub bent_normal: [f32; 3],
}

/// Composes baked Asset-Local Channel A with screen-space SSGI (`F3D-VQ2.18`):
/// - AO uses `min(baked_ao, ssgi_ao)` (never double-darkening via multiplication).
/// - Bent normals slerp/blend by `ssgi_confidence` when agreeing on hemisphere.
/// - Sky IBL scales directly by `baked_sky_exposure`.
#[must_use]
pub fn compose_channel_a_with_ssgi(
    baked_ao: f32,
    ssgi_ao: f32,
    baked_sky_exposure: f32,
    baked_bent_normal: [f32; 3],
    ssgi_bent_normal: [f32; 3],
    ssgi_confidence: f32,
) -> ComposedGiSample {
    let effective_ao = baked_ao.clamp(0.0, 1.0).min(ssgi_ao.clamp(0.0, 1.0));
    let sky_ibl_scale = baked_sky_exposure.clamp(0.0, 1.0);
    let t = ssgi_confidence.clamp(0.0, 1.0);
    let dot = baked_bent_normal[0] * ssgi_bent_normal[0]
        + baked_bent_normal[1] * ssgi_bent_normal[1]
        + baked_bent_normal[2] * ssgi_bent_normal[2];
    let blended = if dot <= 0.0 {
        baked_bent_normal
    } else {
        [
            baked_bent_normal[0] * (1.0 - t) + ssgi_bent_normal[0] * t,
            baked_bent_normal[1] * (1.0 - t) + ssgi_bent_normal[1] * t,
            baked_bent_normal[2] * (1.0 - t) + ssgi_bent_normal[2] * t,
        ]
    };
    let len = sqrt_f64(
        f64::from(blended[0]) * f64::from(blended[0])
            + f64::from(blended[1]) * f64::from(blended[1])
            + f64::from(blended[2]) * f64::from(blended[2]),
    ) as f32;
    let bent_normal = if len > 1e-6 {
        [blended[0] / len, blended[1] / len, blended[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    };
    ComposedGiSample {
        effective_ao,
        sky_ibl_scale,
        bent_normal,
    }
}

#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    // Pure IEEE-754 Newton-Raphson square root (no_std & deterministic across targets).
    let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000u64 >> 1));
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[inline]
fn sin_cos_turns_f64(turns: f64) -> (f64, f64) {
    // Reduce `turns` modulo 1.0 into [-0.5, 0.5], then compute sin(2*pi*t), cos(2*pi*t)
    // via range reduction to [-pi/2, pi/2] + degree-9 minimax Taylor polynomial (err < 1e-11).
    let mut t = turns - (turns as i64) as f64;
    if t > 0.5 {
        t -= 1.0;
    } else if t < -0.5 {
        t += 1.0;
    }
    let mut x = t * core::f64::consts::TAU;
    let mut cos_sign = 1.0_f64;
    if x > core::f64::consts::FRAC_PI_2 {
        x = core::f64::consts::PI - x;
        cos_sign = -1.0;
    } else if x < -core::f64::consts::FRAC_PI_2 {
        x = -core::f64::consts::PI - x;
        cos_sign = -1.0;
    }
    let x2 = x * x;
    let s = x
        * (1.0
            - x2 * (1.0 / 6.0
                - x2 * (1.0 / 120.0
                    - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362_880.0 - x2 / 39_916_800.0)))));
    let c = cos_sign
        * (1.0
            - x2 * (0.5
                - x2 * (1.0 / 24.0
                    - x2 * (1.0 / 720.0 - x2 * (1.0 / 40_320.0 - x2 / 3_628_800.0)))));
    (s, c)
}

#[inline]
fn round_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let s = v.clamp(0.0, 1.0) * 255.0 + 0.5;
    (s as i32).clamp(0, 255) as u8
}

/// Encodes a unit 3D vector into Cigolle octahedral `unorm8×2` (`oct * 0.5 + 0.5`).
#[must_use]
pub fn encode_oct_normal_u8(n_in: [f32; 3]) -> [u8; 2] {
    let len = sqrt_f64(
        f64::from(n_in[0]) * f64::from(n_in[0])
            + f64::from(n_in[1]) * f64::from(n_in[1])
            + f64::from(n_in[2]) * f64::from(n_in[2]),
    ) as f32;
    let n = if len > 1e-6 {
        [n_in[0] / len, n_in[1] / len, n_in[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let inv = 1.0 / l1.max(1e-6);
    let mut ox = n[0] * inv;
    let mut oy = n[1] * inv;
    if n[2] < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let tx = (1.0 - oy.abs()) * sx;
        let ty = (1.0 - ox.abs()) * sy;
        ox = tx;
        oy = ty;
    }
    [round_u8(ox * 0.5 + 0.5), round_u8(oy * 0.5 + 0.5)]
}

/// Decodes Cigolle octahedral `unorm8×2` back into a unit 3D vector.
#[must_use]
pub fn decode_oct_normal_u8(oct: [u8; 2]) -> [f32; 3] {
    let mut ox = (f32::from(oct[0]) / 255.0) * 2.0 - 1.0;
    let mut oy = (f32::from(oct[1]) / 255.0) * 2.0 - 1.0;
    let oz = 1.0 - ox.abs() - oy.abs();
    if oz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let tx = (1.0 - oy.abs()) * sx;
        let ty = (1.0 - ox.abs()) * sy;
        ox = tx;
        oy = ty;
    }
    let len = sqrt_f64(
        f64::from(ox) * f64::from(ox)
            + f64::from(oy) * f64::from(oy)
            + f64::from(oz) * f64::from(oz),
    ) as f32;
    if len > 1e-6 {
        [ox / len, oy / len, oz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Jimenez et al. (2016) multi-bounce AO approximation preserving `f(0)=0` and `f(1)=1`.
#[inline]
#[must_use]
pub fn jimenez_multibounce_ao(ao1: f32, albedo_luma: f32) -> f32 {
    let x = ao1.clamp(0.0, 1.0);
    let rho = albedo_luma.clamp(0.0, 1.0);
    let a = 2.0404 * rho - 0.3324;
    let b = -4.7951 * rho + 0.6417;
    let c = 2.7552 * rho + 0.6903;
    (x * (a * x * x + b * x + c)).clamp(0.0, 1.0)
}

/// Wächter & Binder (Ray Tracing Gems 2019, Ch. 6) safe-Rust bit-level ray origin offset
/// preventing triangle self-intersection across any coordinate magnitude without `unsafe`.
#[inline]
#[must_use]
pub fn offset_ray_origin_wb(p: [f32; 3], n: [f32; 3], scale: f32) -> Vector3 {
    const ORIGIN: f32 = 1.0 / 32.0;
    const FLOAT_SCALE: f32 = 1.0 / 65536.0;
    const INT_SCALE: f32 = 256.0;
    let s = scale.clamp(0.25, 16.0);
    let step_axis = |pc: f32, nc: f32| -> f64 {
        if !pc.is_finite() || !nc.is_finite() {
            return 0.0;
        }
        if pc.abs() < ORIGIN {
            f64::from(pc) + f64::from(nc * FLOAT_SCALE * s)
        } else if pc.abs() > 1.0e30 {
            f64::from(pc)
        } else {
            let of_i = (nc * INT_SCALE * s) as i32;
            let bits = pc.to_bits() as i32;
            let shifted = if pc < 0.0 {
                bits.wrapping_sub(of_i)
            } else {
                bits.wrapping_add(of_i)
            };
            f64::from(f32::from_bits(shifted as u32))
        }
    };
    Vector3::new(
        step_axis(p[0], n[0]),
        step_axis(p[1], n[1]),
        step_axis(p[2], n[2]),
    )
}

#[inline]
fn normalize_f64_3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = sqrt_f64(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

/// Duff et al. (JCGT 2017) branchless orthonormal basis around unit normal `n`.
#[inline]
fn build_orthonormal_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let sign = if n[2] >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let t = [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let bitan = [b, sign + n[1] * n[1] * a, -n[1]];
    (t, bitan)
}

/// Builds a [`TriangleBvh`] from indexed mesh buffers without mutating caller slices.
fn build_mesh_bvh(positions: &[[f32; 3]], indices: &[u32]) -> TriangleBvh {
    let tri_count = indices.len() / 3;
    let mut prims = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let a = positions[i0];
        let b = positions[i1];
        let c = positions[i2];
        prims.push(TrianglePrim {
            canonical_face_index: t as u32,
            a: Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2])),
            b: Vector3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2])),
            c: Vector3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2])),
        });
    }
    TriangleBvh::build(prims)
}

/// Evaluates a single deterministic Channel A sample point `(pos, normal)` against `bvh`.
fn bake_single_point(
    bvh: &TriangleBvh,
    pos: [f32; 3],
    normal: [f32; 3],
    point_index: usize,
    spp: u16,
    ao_max_dist: f64,
    albedo_luma: f32,
    sky_up: [f64; 3],
    backface_culling: bool,
    self_intersection_scale: f32,
) -> ChannelASample {
    // Roberts (2018) R2 low-discrepancy sequence constants (1/g, 1/g^2 for plastic constant g).
    const A1: f64 = 0.754_877_666_246_692_7;
    const A2: f64 = 0.569_840_290_998_053_2;

    let n = normalize_f64_3(
        [
            f64::from(normal[0]),
            f64::from(normal[1]),
            f64::from(normal[2]),
        ],
        [0.0, 1.0, 0.0],
    );
    let n_f32 = [n[0] as f32, n[1] as f32, n[2] as f32];
    let (tangent, bitangent) = build_orthonormal_basis(n);
    let origin = offset_ray_origin_wb(pos, n_f32, self_intersection_scale);

    // Deterministic Cranley-Patterson rotation keyed solely on `point_index` -> thread-count invariant!
    let idx_u32 = (point_index as u32).wrapping_add(1);
    let h1 = f64::from(idx_u32.wrapping_mul(0x9e37_79b1)) / 4_294_967_296.0;
    let h2 = f64::from(idx_u32.wrapping_mul(0x85eb_ca77)) / 4_294_967_296.0;

    let mut unoccluded_ao = 0u32;
    let mut sky_total = 0u32;
    let mut sky_escaped = 0u32;
    let mut bn_acc = [0.0_f64; 3];

    let near_eps = 1e-6_f64;
    let far_sky = 1.0e12_f64;

    for s in 0..spp {
        let sf = f64::from(s) + 0.5;
        let u1_raw = h1 + sf * A1;
        let u1 = (u1_raw - (u1_raw as u64) as f64).clamp(1e-7, 1.0 - 1e-7);
        let u2_raw = h2 + sf * A2;
        let u2 = u2_raw - (u2_raw as u64) as f64;

        // Malley cosine-weighted hemisphere projection.
        let r = sqrt_f64(u1);
        let (sin_phi, cos_phi) = sin_cos_turns_f64(u2);
        let lx = r * cos_phi;
        let ly = r * sin_phi;
        let lz = sqrt_f64((1.0 - u1).max(0.0));

        let dx = tangent[0] * lx + bitangent[0] * ly + n[0] * lz;
        let dy = tangent[1] * lx + bitangent[1] * ly + n[1] * lz;
        let dz = tangent[2] * lx + bitangent[2] * ly + n[2] * lz;
        let ray = Ray::new(origin, Vector3::new(dx, dy, dz));

        let hit_local = bvh.any_hit(&ray, near_eps, ao_max_dist, backface_culling);
        if !hit_local {
            unoccluded_ao += 1;
            bn_acc[0] += dx;
            bn_acc[1] += dy;
            bn_acc[2] += dz;
        }
        let sky_dot = dx * sky_up[0] + dy * sky_up[1] + dz * sky_up[2];
        if sky_dot > 0.0 {
            sky_total += 1;
            let sky_hit_far = ao_max_dist < far_sky
                && bvh.any_hit(
                    &ray,
                    (ao_max_dist * 0.999_999).max(near_eps),
                    far_sky,
                    backface_culling,
                );
            if !hit_local && !sky_hit_far {
                sky_escaped += 1;
            }
        }
    }

    let ao1 = (unoccluded_ao as f32) / f32::from(spp);
    let ao_mb = jimenez_multibounce_ao(ao1, albedo_luma);
    let sky_exp = if sky_total > 0 {
        (sky_escaped as f32) / (sky_total as f32)
    } else {
        0.0
    };
    let bn_norm = normalize_f64_3(bn_acc, n);
    let oct_u8 = encode_oct_normal_u8([bn_norm[0] as f32, bn_norm[1] as f32, bn_norm[2] as f32]);

    ChannelASample {
        multi_bounce_ao: round_u8(ao_mb),
        sky_exposure: round_u8(sky_exp),
        bent_normal_oct_u8: oct_u8,
    }
}

fn resolve_ao_distance(bvh: &TriangleBvh, cfg: &ChannelABakeConfig) -> f64 {
    if cfg.max_distance.is_finite() && cfg.max_distance > 0.0 {
        return f64::from(cfg.max_distance);
    }
    let b = bvh.bounds();
    if b.is_empty() {
        return 1.0;
    }
    let dx = b.max.x - b.min.x;
    let dy = b.max.y - b.min.y;
    let dz = b.max.z - b.min.z;
    let diag = sqrt_f64(dx * dx + dy * dy + dz * dz);
    (diag * 0.5).max(0.1)
}

/// Bakes per-vertex Asset-Local Channel A samples (`VertexStream` mode) deterministically
/// on a single thread (`no_std + alloc` compatible). Returns `None` under `Parity` or empty input.
#[must_use]
pub fn bake_vertices_channel_a(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    cfg: &ChannelABakeConfig,
) -> Option<ChannelABakeResult> {
    let spp = cfg.effective_samples();
    let vert_count = positions.len().min(normals.len());
    if spp == 0 || vert_count == 0 || indices.len() < 3 {
        return None;
    }
    let bvh = build_mesh_bvh(positions, indices);
    let ao_dist = resolve_ao_distance(&bvh, cfg);
    let sky_up = normalize_f64_3(
        [
            f64::from(cfg.sky_up[0]),
            f64::from(cfg.sky_up[1]),
            f64::from(cfg.sky_up[2]),
        ],
        [0.0, 1.0, 0.0],
    );

    let mut samples = Vec::with_capacity(vert_count);
    for vi in 0..vert_count {
        samples.push(bake_single_point(
            &bvh,
            positions[vi],
            normals[vi],
            vi,
            spp,
            ao_dist,
            cfg.albedo_luma,
            sky_up,
            cfg.backface_culling,
            cfg.self_intersection_scale,
        ));
    }
    Some(ChannelABakeResult {
        samples,
        sample_count_per_point: spp,
        atlas_width: 0,
        atlas_height: 0,
    })
}

/// Native build-time parallel per-vertex Channel A baker using `std::thread::scope`
/// with fixed deterministic chunking (zero Rayon dependency, strictly gated out of `wasm32`,
/// guaranteed bit-identical to [`bake_vertices_channel_a`] for any `thread_count >= 1`).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[must_use]
pub fn bake_vertices_channel_a_parallel(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    cfg: &ChannelABakeConfig,
    thread_count: usize,
) -> Option<ChannelABakeResult> {
    let spp = cfg.effective_samples();
    let vert_count = positions.len().min(normals.len());
    if spp == 0 || vert_count == 0 || indices.len() < 3 {
        return None;
    }
    let workers = thread_count.max(1).min(vert_count);
    if workers == 1 {
        return bake_vertices_channel_a(positions, normals, indices, cfg);
    }

    let bvh = build_mesh_bvh(positions, indices);
    let ao_dist = resolve_ao_distance(&bvh, cfg);
    let sky_up = normalize_f64_3(
        [
            f64::from(cfg.sky_up[0]),
            f64::from(cfg.sky_up[1]),
            f64::from(cfg.sky_up[2]),
        ],
        [0.0, 1.0, 0.0],
    );
    let chunk_size = vert_count.div_ceil(workers);
    let mut samples = vec![ChannelASample::default(); vert_count];

    std::thread::scope(|scope| {
        let bvh_ref = &bvh;
        for (chunk_idx, out_chunk) in samples.chunks_mut(chunk_size).enumerate() {
            let start = chunk_idx * chunk_size;
            let pos_slice = &positions[start..start + out_chunk.len()];
            let norm_slice = &normals[start..start + out_chunk.len()];
            let albedo_luma = cfg.albedo_luma;
            let backface_culling = cfg.backface_culling;
            let self_intersection_scale = cfg.self_intersection_scale;
            scope.spawn(move || {
                for local_i in 0..out_chunk.len() {
                    out_chunk[local_i] = bake_single_point(
                        bvh_ref,
                        pos_slice[local_i],
                        norm_slice[local_i],
                        start + local_i,
                        spp,
                        ao_dist,
                        albedo_luma,
                        sky_up,
                        backface_culling,
                        self_intersection_scale,
                    );
                }
            });
        }
    });

    Some(ChannelABakeResult {
        samples,
        sample_count_per_point: spp,
        atlas_width: 0,
        atlas_height: 0,
    })
}

/// Validates whether `uv1` (`TEXCOORD_1`) forms a valid, finite, in-bounds `[0, 1]^2`,
/// non-overlapping atlas at `(width, height)` before opting into `AtlasUv1` baking.
#[must_use]
pub fn validate_non_overlapping_uv1(
    uv1: &[[f32; 2]],
    indices: &[u32],
    width: u16,
    height: u16,
) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || uv1.is_empty() || indices.len() < 3 {
        return false;
    }
    for uv in uv1 {
        if !uv[0].is_finite()
            || !uv[1].is_finite()
            || uv[0] < -1e-4
            || uv[0] > 1.0 + 1e-4
            || uv[1] < -1e-4
            || uv[1] > 1.0 + 1e-4
        {
            return false;
        }
    }
    let mut owner = vec![u32::MAX; w * h];
    let tri_count = indices.len() / 3;
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= uv1.len() || i1 >= uv1.len() || i2 >= uv1.len() {
            return false;
        }
        let a = [uv1[i0][0] * (w as f32), uv1[i0][1] * (h as f32)];
        let b = [uv1[i1][0] * (w as f32), uv1[i1][1] * (h as f32)];
        let c = [uv1[i2][0] * (w as f32), uv1[i2][1] * (h as f32)];
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-6 {
            continue;
        }
        let min_x = (a[0].min(b[0]).min(c[0]).max(0.0)) as usize;
        let max_x = ((a[0].max(b[0]).max(c[0])) as usize).min(w - 1);
        let min_y = (a[1].min(b[1]).min(c[1]).max(0.0)) as usize;
        let max_y = ((a[1].max(b[1]).max(c[1])) as usize).min(h - 1);
        let inv_area = 1.0 / area;
        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let w0 = ((b[0] - cx) * (c[1] - cy) - (b[1] - cy) * (c[0] - cx)) * inv_area;
                let w1 = ((c[0] - cx) * (a[1] - cy) - (c[1] - cy) * (a[0] - cx)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                // Strict interior test (> 1e-3) avoids false overlaps on shared UV edges.
                if w0 > 1e-3 && w1 > 1e-3 && w2 > 1e-3 {
                    let slot = py * w + px;
                    if owner[slot] != u32::MAX && owner[slot] != t as u32 {
                        return false;
                    }
                    owner[slot] = t as u32;
                }
            }
        }
    }
    true
}

/// Bakes Asset-Local Channel A into a `width x height` `AtlasUv1` `rgba8unorm` texture
/// with seam gutter dilation when `uv1` passes [`validate_non_overlapping_uv1`].
/// Returns `None` under `Parity`, overlapping/invalid `uv1`, or empty input.
#[must_use]
pub fn bake_atlas_uv1_channel_a(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uv1: &[[f32; 2]],
    indices: &[u32],
    width: u16,
    height: u16,
    cfg: &ChannelABakeConfig,
) -> Option<ChannelABakeResult> {
    let spp = cfg.effective_samples();
    let vert_count = positions.len().min(normals.len()).min(uv1.len());
    if spp == 0 || vert_count == 0 || indices.len() < 3 {
        return None;
    }
    if !validate_non_overlapping_uv1(uv1, indices, width, height) {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let bvh = build_mesh_bvh(positions, indices);
    let ao_dist = resolve_ao_distance(&bvh, cfg);
    let sky_up = normalize_f64_3(
        [
            f64::from(cfg.sky_up[0]),
            f64::from(cfg.sky_up[1]),
            f64::from(cfg.sky_up[2]),
        ],
        [0.0, 1.0, 0.0],
    );

    let mut samples = vec![
        ChannelASample {
            multi_bounce_ao: 255,
            sky_exposure: 255,
            bent_normal_oct_u8: [128, 128],
        };
        w * h
    ];
    let mut populated = vec![false; w * h];
    let tri_count = indices.len() / 3;
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            continue;
        }
        let a = [uv1[i0][0] * (w as f32), uv1[i0][1] * (h as f32)];
        let b = [uv1[i1][0] * (w as f32), uv1[i1][1] * (h as f32)];
        let c = [uv1[i2][0] * (w as f32), uv1[i2][1] * (h as f32)];
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-6 {
            continue;
        }
        let min_x = (a[0].min(b[0]).min(c[0]).max(0.0)) as usize;
        let max_x = ((a[0].max(b[0]).max(c[0])) as usize).min(w - 1);
        let min_y = (a[1].min(b[1]).min(c[1]).max(0.0)) as usize;
        let max_y = ((a[1].max(b[1]).max(c[1])) as usize).min(h - 1);
        let inv_area = 1.0 / area;
        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let w0 = ((b[0] - cx) * (c[1] - cy) - (b[1] - cy) * (c[0] - cx)) * inv_area;
                let w1 = ((c[0] - cx) * (a[1] - cy) - (c[1] - cy) * (a[0] - cx)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let slot = py * w + px;
                    let p = [
                        positions[i0][0] * w0 + positions[i1][0] * w1 + positions[i2][0] * w2,
                        positions[i0][1] * w0 + positions[i1][1] * w1 + positions[i2][1] * w2,
                        positions[i0][2] * w0 + positions[i1][2] * w1 + positions[i2][2] * w2,
                    ];
                    let n = [
                        normals[i0][0] * w0 + normals[i1][0] * w1 + normals[i2][0] * w2,
                        normals[i0][1] * w0 + normals[i1][1] * w1 + normals[i2][1] * w2,
                        normals[i0][2] * w0 + normals[i1][2] * w1 + normals[i2][2] * w2,
                    ];
                    samples[slot] = bake_single_point(
                        &bvh,
                        p,
                        n,
                        slot,
                        spp,
                        ao_dist,
                        cfg.albedo_luma,
                        sky_up,
                        cfg.backface_culling,
                        cfg.self_intersection_scale,
                    );
                    populated[slot] = true;
                }
            }
        }
    }

    // 2-pass 4-neighbor gutter dilation so bilinear UV1 hardware filtering never bleeds white seam pixels.
    for _ in 0..2 {
        let prev_samples = samples.clone();
        let prev_pop = populated.clone();
        for py in 0..h {
            for px in 0..w {
                let slot = py * w + px;
                if prev_pop[slot] {
                    continue;
                }
                let mut ao_sum = 0u32;
                let mut sky_sum = 0u32;
                let mut bn_acc = [0.0_f64; 3];
                let mut count = 0u32;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = px as isize + dx;
                    let ny = py as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let ns = (ny as usize) * w + (nx as usize);
                        if prev_pop[ns] {
                            let s = prev_samples[ns];
                            ao_sum += u32::from(s.multi_bounce_ao);
                            sky_sum += u32::from(s.sky_exposure);
                            let bn = s.decode_bent_normal();
                            bn_acc[0] += f64::from(bn[0]);
                            bn_acc[1] += f64::from(bn[1]);
                            bn_acc[2] += f64::from(bn[2]);
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    let bn = normalize_f64_3(bn_acc, [0.0, 1.0, 0.0]);
                    samples[slot] = ChannelASample {
                        multi_bounce_ao: (ao_sum / count) as u8,
                        sky_exposure: (sky_sum / count) as u8,
                        bent_normal_oct_u8: encode_oct_normal_u8([
                            bn[0] as f32,
                            bn[1] as f32,
                            bn[2] as f32,
                        ]),
                    };
                    populated[slot] = true;
                }
            }
        }
    }

    Some(ChannelABakeResult {
        samples,
        sample_count_per_point: spp,
        atlas_width: width,
        atlas_height: height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_quad(
        pos: &mut Vec<[f32; 3]>,
        norm: &mut Vec<[f32; 3]>,
        idx: &mut Vec<u32>,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        d: [f32; 3],
        n: [f32; 3],
    ) {
        let base = pos.len() as u32;
        pos.extend_from_slice(&[a, b, c, d]);
        norm.extend_from_slice(&[n, n, n, n]);
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn build_closed_box_inward() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
        let mut p = Vec::new();
        let mut n = Vec::new();
        let mut idx = Vec::new();
        // 6 faces of [-1, 1]^3 with INWARD-facing normals (interior room).
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [-1., -1., -1.],
            [1., -1., -1.],
            [1., 1., -1.],
            [-1., 1., -1.],
            [0., 0., 1.],
        );
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [1., -1., 1.],
            [-1., -1., 1.],
            [-1., 1., 1.],
            [1., 1., 1.],
            [0., 0., -1.],
        );
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [-1., -1., 1.],
            [1., -1., 1.],
            [1., -1., -1.],
            [-1., -1., -1.],
            [0., 1., 0.],
        );
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [-1., 1., -1.],
            [1., 1., -1.],
            [1., 1., 1.],
            [-1., 1., 1.],
            [0., -1., 0.],
        );
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [-1., -1., 1.],
            [-1., -1., -1.],
            [-1., 1., -1.],
            [-1., 1., 1.],
            [1., 0., 0.],
        );
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [1., -1., -1.],
            [1., -1., 1.],
            [1., 1., 1.],
            [1., 1., -1.],
            [-1., 0., 0.],
        );
        // Center sample point right on the interior floor (0, -1, 0) facing +Y
        p.push([0.0, -1.0, 0.0]);
        n.push([0.0, 1.0, 0.0]);
        (p, n, idx)
    }

    #[test]
    fn closed_box_has_zero_sky_exposure_and_flat_plane_has_full_sky_exposure() {
        // 1. Flat open plane facing +Y -> AO == 255, sky_exposure == 255
        let plane_p = vec![
            [-2.0, 0.0, -2.0],
            [2.0, 0.0, -2.0],
            [2.0, 0.0, 2.0],
            [-2.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
        ];
        let plane_n = vec![[0.0, 1.0, 0.0]; 5];
        let plane_idx = vec![0, 1, 2, 0, 2, 3];
        let cfg = ChannelABakeConfig {
            preset: ChannelABakePreset::Studio,
            max_distance: 4.0,
            ..ChannelABakeConfig::default()
        };

        // Parity MUST emit None (0 bytes!)
        let parity_cfg = ChannelABakeConfig {
            preset: ChannelABakePreset::Parity,
            ..cfg
        };
        assert!(bake_vertices_channel_a(&plane_p, &plane_n, &plane_idx, &parity_cfg).is_none());

        let plane_res = bake_vertices_channel_a(&plane_p, &plane_n, &plane_idx, &cfg).unwrap();
        assert_eq!(plane_res.samples.len(), 5);
        assert_eq!(plane_res.samples[4].multi_bounce_ao, 255);
        assert_eq!(plane_res.samples[4].sky_exposure, 255);
        let bn = plane_res.samples[4].decode_bent_normal();
        assert!(
            bn[1] > 0.95,
            "flat plane bent normal must point +Y, got {bn:?}"
        );

        // 2. Closed interior room -> sky_exposure == 0 and AO == 0 at interior floor center!
        let (box_p, box_n, box_idx) = build_closed_box_inward();
        let box_res = bake_vertices_channel_a(&box_p, &box_n, &box_idx, &cfg).unwrap();
        let center_sample = *box_res.samples.last().unwrap();
        assert_eq!(
            center_sample.sky_exposure, 0,
            "closed interior box MUST have sky_exposure == 0, got {}",
            center_sample.sky_exposure
        );
        assert_eq!(
            center_sample.multi_bounce_ao, 0,
            "closed interior box within max_distance must have AO == 0, got {}",
            center_sample.multi_bounce_ao
        );
    }

    #[test]
    fn open_corner_cavity_tilts_bent_normal_away_from_occluding_wall() {
        // L-shaped open corner: floor y=0 (normal +Y) meeting vertical wall x=0 (normal +X, y in [0, 2]).
        // A floor point near the wall at (0.15, 0, 0) has its -X hemisphere occluded, so:
        // - AO is roughly half (~0.45..0.75 with Jimenez multi-bounce)
        // - Bent normal tilts strongly toward +X (> 0.25)!
        let mut p = Vec::new();
        let mut n = Vec::new();
        let mut idx = Vec::new();
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [0., 0., -2.],
            [2., 0., -2.],
            [2., 0., 2.],
            [0., 0., 2.],
            [0., 1., 0.],
        );
        push_quad(
            &mut p,
            &mut n,
            &mut idx,
            [0., 0., -2.],
            [0., 2., -2.],
            [0., 2., 2.],
            [0., 0., 2.],
            [1., 0., 0.],
        );
        p.push([0.15, 0.0, 0.0]);
        n.push([0.0, 1.0, 0.0]);
        p.push([1.85, 0.0, 0.0]);
        n.push([0.0, 1.0, 0.0]);

        let cfg = ChannelABakeConfig {
            preset: ChannelABakePreset::Cinematic,
            max_distance: 3.0,
            ..ChannelABakeConfig::default()
        };
        let res = bake_vertices_channel_a(&p, &n, &idx, &cfg).unwrap();
        let near_wall = res.samples[res.samples.len() - 2];
        let far_open = res.samples[res.samples.len() - 1];
        assert!(
            near_wall.multi_bounce_ao < far_open.multi_bounce_ao - 20,
            "cavity corner must be darker than open floor: near={} vs far={}",
            near_wall.multi_bounce_ao,
            far_open.multi_bounce_ao
        );
        let bn_near = near_wall.decode_bent_normal();
        assert!(
            bn_near[0] > 0.25 && bn_near[1] > 0.4,
            "bent normal next to -X wall must tilt into +X/+Y opening, got {bn_near:?}"
        );
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_baker_is_bit_identical_across_1_2_and_4_threads() {
        let (box_p, box_n, box_idx) = build_closed_box_inward();
        let cfg = ChannelABakeConfig {
            preset: ChannelABakePreset::Studio,
            max_distance: 2.5,
            ..ChannelABakeConfig::default()
        };
        let r1 = bake_vertices_channel_a_parallel(&box_p, &box_n, &box_idx, &cfg, 1).unwrap();
        let r2 = bake_vertices_channel_a_parallel(&box_p, &box_n, &box_idx, &cfg, 2).unwrap();
        let r4 = bake_vertices_channel_a_parallel(&box_p, &box_n, &box_idx, &cfg, 4).unwrap();
        assert_eq!(r1.to_rgba8_bytes(), r2.to_rgba8_bytes());
        assert_eq!(r1.to_rgba8_bytes(), r4.to_rgba8_bytes());
        assert_eq!(r1.content_hash_u64(), r4.content_hash_u64());
    }

    #[test]
    fn atlas_uv1_rejects_overlapping_charts_and_bakes_clean_atlas() {
        let pos = vec![
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
        ];
        let norm = vec![[0.0, 1.0, 0.0]; 4];
        let good_uv1 = vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        let idx = vec![0, 1, 2, 0, 2, 3];

        // Overlapping triangles sharing identical UV footprint must be rejected!
        let bad_idx = vec![0, 1, 2, 0, 1, 2];
        assert!(!validate_non_overlapping_uv1(&good_uv1, &bad_idx, 8, 8));
        assert!(validate_non_overlapping_uv1(&good_uv1, &idx, 8, 8));

        let cfg = ChannelABakeConfig {
            preset: ChannelABakePreset::Studio,
            sample_count_override: Some(16),
            ..ChannelABakeConfig::default()
        };
        let atlas = bake_atlas_uv1_channel_a(&pos, &norm, &good_uv1, &idx, 8, 8, &cfg)
            .expect("valid non-overlapping UV1 bakes cleanly");
        assert_eq!(atlas.samples.len(), 64);
        assert_eq!(atlas.atlas_width, 8);
        assert_eq!(atlas.atlas_height, 8);
        // Center texel (4, 4) of open flat plane has full AO & sky exposure
        assert_eq!(atlas.samples[4 * 8 + 4].multi_bounce_ao, 255);
        assert_eq!(atlas.samples[4 * 8 + 4].sky_exposure, 255);

        // Composition never double-darkens
        let comp =
            compose_channel_a_with_ssgi(0.4, 0.7, 0.15, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 0.5);
        assert!((comp.effective_ao - 0.4).abs() < 1e-6);
        assert!((comp.sky_ibl_scale - 0.15).abs() < 1e-6);
    }
}
