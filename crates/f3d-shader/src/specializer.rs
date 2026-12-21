//! Build-time WGSL dead-feature specialization and content-hash cache keying.

use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::capability::DeviceLimits;

use crate::material_key::{
    MaterialFeatureFlags, PackedVaryingLayout, ShaderError, VaryingKind, VaryingPacker,
};
use crate::validator::{ValidationReport, validate_wgsl_module};

/// Specialized WGSL shader artifact ready for WebGPU pipeline caching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecializedShader {
    /// Material/pass feature key that generated this shader.
    pub flags: MaterialFeatureFlags,
    /// Emitted, dead-code-pruned WGSL source.
    pub wgsl: String,
    /// Deterministic FNV-1a 64-bit hash of the emitted WGSL.
    pub content_hash: u64,
    /// Packed inter-stage varying layout.
    pub varying_layout: PackedVaryingLayout,
    /// Structural validation summary.
    pub validation: ValidationReport,
}

/// Deterministic 64-bit FNV-1a hash for shader cache keys (zero external deps).
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Evaluates nested `#ifdef FLAG`, `#ifndef FLAG`, `#else`, and `#endif` directives
/// at build time, pruning inactive branches cleanly with zero runtime branching.
pub fn specialize_wgsl_template(
    template: &str,
    active_defines: &[&str],
) -> Result<String, ShaderError> {
    struct Branch {
        parent_active: bool,
        this_active: bool,
        seen_else: bool,
    }

    let mut stack: Vec<Branch> = Vec::new();
    let mut output = String::with_capacity(template.len());

    for (idx, raw_line) in template.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        let currently_active = stack
            .last()
            .map_or(true, |b| b.parent_active && b.this_active);

        if let Some(rest) = trimmed.strip_prefix("#ifdef ") {
            let sym = rest.trim();
            if sym.is_empty() {
                return Err(ShaderError::UnbalancedDirective {
                    line: line_no,
                    reason: "missing symbol after #ifdef",
                });
            }
            let defined = active_defines.contains(&sym);
            stack.push(Branch {
                parent_active: currently_active,
                this_active: defined,
                seen_else: false,
            });
        } else if let Some(rest) = trimmed.strip_prefix("#ifndef ") {
            let sym = rest.trim();
            if sym.is_empty() {
                return Err(ShaderError::UnbalancedDirective {
                    line: line_no,
                    reason: "missing symbol after #ifndef",
                });
            }
            let defined = active_defines.contains(&sym);
            stack.push(Branch {
                parent_active: currently_active,
                this_active: !defined,
                seen_else: false,
            });
        } else if trimmed == "#else" {
            let top = stack.last_mut().ok_or(ShaderError::UnbalancedDirective {
                line: line_no,
                reason: "#else without matching #ifdef/#ifndef",
            })?;
            if top.seen_else {
                return Err(ShaderError::UnbalancedDirective {
                    line: line_no,
                    reason: "duplicate #else in same conditional block",
                });
            }
            top.seen_else = true;
            top.this_active = !top.this_active;
        } else if trimmed == "#endif" {
            if stack.pop().is_none() {
                return Err(ShaderError::UnbalancedDirective {
                    line: line_no,
                    reason: "#endif without matching #ifdef/#ifndef",
                });
            }
        } else if currently_active {
            output.push_str(raw_line);
            output.push('\n');
        }
    }

    if !stack.is_empty() {
        return Err(ShaderError::UnbalancedDirective {
            line: template.lines().count().max(1),
            reason: "unclosed #ifdef/#ifndef block at EOF",
        });
    }

    Ok(output)
}

/// WebGPU baseline maximum inter-stage shader variable locations.
pub const DEFAULT_MAX_INTER_STAGE_LOCATIONS: u32 = 16;

/// Feature bits **not** yet lowered by [`emit_specialized_pbr_wgsl`].
/// Any flag listed here fails closed with [`ShaderError::UnsupportedFeature`]
/// instead of silently emitting incomplete WGSL (`CONTRACT.md` Invariant #1).
pub const UNSUPPORTED_PBR_TEMPLATE_FLAGS: &[(MaterialFeatureFlags, &str)] = &[
    (MaterialFeatureFlags::PBR_PHYSICAL, "F3D_PBR_PHYSICAL"),
    (MaterialFeatureFlags::CLEARCOAT, "F3D_CLEARCOAT"),
    (MaterialFeatureFlags::AO_MAP, "F3D_AO_MAP"),
    (MaterialFeatureFlags::EMISSIVE_MAP, "F3D_EMISSIVE_MAP"),
    (MaterialFeatureFlags::SKINNING, "F3D_SKINNING"),
    (MaterialFeatureFlags::MORPH_TARGETS, "F3D_MORPH_TARGETS"),
    (MaterialFeatureFlags::SHADOW_RECEIVER, "F3D_SHADOW_RECEIVER"),
    (MaterialFeatureFlags::SHADOW_PCSS, "F3D_SHADOW_PCSS"),
    (MaterialFeatureFlags::IBL_ENV, "F3D_IBL_ENV"),
    (MaterialFeatureFlags::FOG, "F3D_FOG"),
    (
        MaterialFeatureFlags::CLUSTERED_FORWARD_PLUS,
        "F3D_CLUSTERED_FORWARD_PLUS",
    ),
];

/// Analytical Karis / Lazarov (UE4 / Three.js r186) GGX split-sum DFG directional
/// albedo approximation returning `(scale, bias)` such that `Fss = f0 * scale + bias`
/// and total single-scattering energy `Ess = scale + bias`.
#[must_use]
pub fn ggx_dfg_approx(roughness: f32, ndotv: f32) -> (f32, f32) {
    let r = roughness.clamp(0.0, 1.0);
    let nv = ndotv.clamp(0.0, 1.0);
    let c0 = [-1.0_f32, -0.0275_f32, -0.572_f32, 0.022_f32];
    let c1 = [1.0_f32, 0.0425_f32, 1.04_f32, -0.04_f32];
    let rx = r * c0[0] + c1[0];
    let ry = r * c0[1] + c1[1];
    let rz = r * c0[2] + c1[2];
    let rw = r * c0[3] + c1[3];
    let a004 = (rx * rx).min(libm_exp2_approx(-9.28 * nv)) * rx + ry;
    let ab0 = (-1.04 * a004 + rz).clamp(0.0, 1.0);
    let ab1 = (1.04 * a004 + rw).clamp(0.0, 1.0);
    (ab0, ab1)
}

/// Pure `no_std` polynomial approximation for `2^x` on `x <= 0` (exact to < 1e-4 on `[-10, 0]`)
/// used by [`ggx_dfg_approx`] when `std` is disabled.
#[inline]
fn libm_exp2_approx(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 0.0);
    let k = xc as i32;
    let f = xc - (k as f32);
    // Degree-4 minimax polynomial for 2^f on [-1, 0]
    let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * 0.0096181)));
    let scale = f32::from_bits(((127 + k) as u32) << 23);
    p * scale
}

/// Fdez-Agüera (JCGT 2019) / Turquin multi-scattering GGX energy-compensation
/// multiplier `1 + F0 * (1 / Ess - 1)` with bounded `Ess in [0.05, 1.0]`.
#[must_use]
pub fn ggx_multiscatter_compensation(f0: [f32; 3], roughness: f32, ndotv: f32) -> [f32; 3] {
    let (a, b) = ggx_dfg_approx(roughness, ndotv);
    let ess = (a + b).clamp(0.05, 1.0);
    let inv_minus_one = 1.0 / ess - 1.0;
    [
        1.0 + f0[0].clamp(0.0, 1.0) * inv_minus_one,
        1.0 + f0[1].clamp(0.0, 1.0) * inv_minus_one,
        1.0 + f0[2].clamp(0.0, 1.0) * inv_minus_one,
    ]
}

/// Portsmouth, Kutz & Hill (JCGT 2025) EON energy-preserving Oren-Nayar rough
/// diffuse BRDF (`no_std`-compatible pure scalar math).
///
/// Strictly reciprocal (`f(L, V) == f(V, L)`), energy-conserving (directional
/// albedo `<= 1.0` for all `roughness in [0, 1]` and view angles), and reduces
/// identically to Lambert `albedo / PI` when `roughness == 0`.
#[must_use]
pub fn eon_diffuse_brdf(
    albedo: [f32; 3],
    roughness: f32,
    ndotl: f32,
    ndotv: f32,
    ldotv: f32,
) -> [f32; 3] {
    const INV_PI: f32 = core::f32::consts::FRAC_1_PI;
    const C1: f32 = 0.287_793_4; // 0.5 - 2 / (3 * PI)
    const C2: f32 = 0.072_496_95; // 2/3 - 28 / (15 * PI)
    let r = roughness.clamp(0.0, 1.0);
    if r <= 1e-4 {
        return [albedo[0] * INV_PI, albedo[1] * INV_PI, albedo[2] * INV_PI];
    }
    let af = 1.0 / (1.0 + C1 * r);
    let bf = r * af;
    let mui = ndotl.clamp(0.0, 1.0);
    let muo = ndotv.clamp(0.0, 1.0);
    let s = ldotv - mui * muo;
    let t = if s > 0.0 { mui.max(muo).max(1e-5) } else { 1.0 };
    let ss_scale = INV_PI * (af + bf * (s / t)).max(0.0);
    let g_fit = |mu: f32| -> f32 {
        let x = (1.0 - mu).clamp(0.0, 1.0);
        x * (0.057_108_53 + x * (0.491_881_87 + x * (-0.332_181_44 + x * 0.071_442_995)))
    };
    let ei = (af * (1.0 + r * g_fit(mui))).clamp(0.0, 1.0);
    let eo = (af * (1.0 + r * g_fit(muo))).clamp(0.0, 1.0);
    let e_avg = (af * (1.0 + C2 * r)).clamp(0.0, 0.9999);
    let ms_factor = INV_PI * (1.0 - ei) * (1.0 - eo) / (1.0 - e_avg).max(1e-5);
    let eval_ch = |a: f32| -> f32 {
        let rho = a.clamp(0.0, 1.0);
        let rho_ms = (rho * rho * e_avg) / (1.0 - rho * (1.0 - e_avg)).max(1e-4);
        a * ss_scale + rho_ms * ms_factor
    };
    [eval_ch(albedo[0]), eval_ch(albedo[1]), eval_ch(albedo[2])]
}

/// Analytic geometric-vs-shading normal horizon specular occlusion factor in `[0, 1]`.
#[must_use]
pub fn horizon_specular_occlusion(rdotg: f32, ldotg: f32) -> f32 {
    let hr = (1.0 + 1.3 * rdotg).clamp(0.0, 1.0);
    let hl = (1.0 + 1.3 * ldotg).clamp(0.0, 1.0);
    (hr * hr) * (hl * hl)
}

/// Emits a specialized, validated WGSL shader for the requested [`MaterialFeatureFlags`].
///
/// Dead features (e.g., lighting/PBR/fog during `DEPTH_ONLY_PREPASS`, or
/// unused specular AA / multi-scattering / motion vectors in `parity` builds)
/// are completely pruned from the emitted WGSL. Unimplemented or unknown feature
/// bits return [`ShaderError::UnsupportedFeature`] rather than being silently dropped.
pub fn emit_specialized_pbr_wgsl(
    flags: MaterialFeatureFlags,
    limits: &DeviceLimits,
) -> Result<SpecializedShader, ShaderError> {
    if flags.has_unknown_bits() {
        return Err(ShaderError::UnsupportedFeature {
            feature: "UNKNOWN_FEATURE_BIT",
        });
    }
    let depth_only = flags.contains(MaterialFeatureFlags::DEPTH_ONLY_PREPASS);
    if !depth_only {
        for &(bit, name) in UNSUPPORTED_PBR_TEMPLATE_FLAGS {
            if flags.contains(bit) {
                return Err(ShaderError::UnsupportedFeature { feature: name });
            }
        }
        if !flags.contains(MaterialFeatureFlags::LIT) {
            for &(bit, name) in &[
                (
                    MaterialFeatureFlags::NORMAL_MAP,
                    "F3D_NORMAL_MAP (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN,
                    "F3D_SPECULAR_AA_KAPLANYAN (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::MULTI_SCATTERING_GGX,
                    "F3D_MULTI_SCATTERING_GGX (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::SHADOW_TERMINATOR_OFFSET,
                    "F3D_SHADOW_TERMINATOR_OFFSET (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::EON_DIFFUSE,
                    "F3D_EON_DIFFUSE (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION,
                    "F3D_HORIZON_SPECULAR_OCCLUSION (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::SHADOW_CSM_PCSS,
                    "F3D_SHADOW_CSM_PCSS (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::METALLIC_ROUGHNESS_MAP,
                    "F3D_METALLIC_ROUGHNESS_MAP (requires F3D_LIT)",
                ),
            ] {
                if flags.contains(bit) {
                    return Err(ShaderError::UnsupportedFeature { feature: name });
                }
            }
        }
    } else {
        for &(bit, name) in &[
            (MaterialFeatureFlags::SKINNING, "F3D_SKINNING"),
            (MaterialFeatureFlags::MORPH_TARGETS, "F3D_MORPH_TARGETS"),
            (
                MaterialFeatureFlags::ALPHA_TEST,
                "F3D_ALPHA_TEST (depth-only prepass omits fragment discard)",
            ),
            (
                MaterialFeatureFlags::HASHED_ALPHA,
                "F3D_HASHED_ALPHA (depth-only prepass omits fragment discard)",
            ),
        ] {
            if flags.contains(bit) {
                return Err(ShaderError::UnsupportedFeature { feature: name });
            }
        }
    }

    let mut packer = VaryingPacker::new(DEFAULT_MAX_INTER_STAGE_LOCATIONS);

    if !depth_only {
        packer.add("uv0", VaryingKind::Float2);
        if flags.contains(MaterialFeatureFlags::UV1) {
            packer.add("uv1", VaryingKind::Float2);
        }
        if flags.contains(MaterialFeatureFlags::LIT) {
            packer.add("world_pos", VaryingKind::Float3);
            packer.add("world_normal", VaryingKind::Float3);
        }
        if flags.contains(MaterialFeatureFlags::NORMAL_MAP)
            && flags.contains(MaterialFeatureFlags::TANGENT_ATTR)
        {
            packer.add("world_tangent", VaryingKind::Float4);
        }
        if flags.contains(MaterialFeatureFlags::VERTEX_COLORS) {
            packer.add("vertex_color", VaryingKind::Float4);
        }
        if flags.contains(MaterialFeatureFlags::MOTION_VECTORS) {
            packer.add("curr_clip", VaryingKind::Float4);
            packer.add("prev_clip", VaryingKind::Float4);
        }
        if flags.contains(MaterialFeatureFlags::INSTANCING) {
            packer.add("instance_id", VaryingKind::FlatU32);
        }
        if flags.contains(MaterialFeatureFlags::HASHED_ALPHA) {
            packer.add("local_pos", VaryingKind::Float3);
        }
    }

    let varying_layout = packer.pack()?;
    let vout_struct = varying_layout.emit_wgsl_struct("VertexOutput");

    let template = r#"
struct FrameUniforms {
  view: mat4x4<f32>,
  view_proj: mat4x4<f32>,
  prev_view_proj: mat4x4<f32>,
  camera_pos: vec4<f32>,
  light_dir: vec4<f32>,   // xyz=light travel dir, w=temporal frame index
  light_color: vec4<f32>, // rgb=linear radiance, w=reactive flag
}

struct ObjectUniforms {
  model: mat4x4<f32>,
  normal_matrix: mat4x4<f32>,
  prev_model: mat4x4<f32>,
}

#ifdef F3D_INSTANCING
struct InstanceTransform {
  model: mat4x4<f32>,
  prev_model: mat4x4<f32>,
}
#endif

struct MaterialUniforms {
  base_color: vec4<f32>,
  params: vec4<f32>,   // (metallic, roughness, alpha_cutoff, specular_aa_var)
  emissive: vec4<f32>, // (emissive.rgb, occlusion)
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(8) var<uniform> object_xform: ObjectUniforms;
#ifdef F3D_INSTANCING
@group(0) @binding(9) var<storage, read> instance_transforms: array<InstanceTransform>;
#endif
#ifndef F3D_DEPTH_ONLY_PREPASS
@group(0) @binding(1) var<uniform> material: MaterialUniforms;
#ifdef F3D_NORMAL_MAP
@group(0) @binding(2) var normal_map: texture_2d<f32>;
@group(0) @binding(3) var normal_sampler: sampler;
#endif
#ifdef F3D_ALBEDO_MAP
@group(0) @binding(4) var albedo_map: texture_2d<f32>;
@group(0) @binding(5) var albedo_sampler: sampler;
#endif
#ifdef F3D_METALLIC_ROUGHNESS_MAP
@group(0) @binding(6) var metallic_roughness_map: texture_2d<f32>;
@group(0) @binding(7) var metallic_roughness_sampler: sampler;
#endif
#endif

__CSM3_PCSS_WGSL__

__VOUT_STRUCT__

#ifndef F3D_DEPTH_ONLY_PREPASS
#ifdef F3D_GBUFFER_MRT
struct FragmentOutput {
  @location(0) color: vec4<f32>,
  @location(1) normal_material: vec4<f32>,
  @location(2) albedo_ao: vec4<f32>,
  @location(3) motion: vec2<f32>,
  @location(4) reactive_flags: vec2<f32>,
}

fn f3d_mrt_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
  let len = length(n_in);
  let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / len, len > 1e-6);
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  var p = n.xy / max(l1, 1e-6);
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, p.x >= 0.0);
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
  }
  return p;
}
#endif
#endif

struct VertexInput {
  @location(0) position: vec3<f32>,
#ifdef F3D_INSTANCING
  @builtin(instance_index) instance_index: u32,
#endif
#ifndef F3D_DEPTH_ONLY_PREPASS
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
#ifdef F3D_NORMAL_MAP
#ifdef F3D_TANGENT_ATTR
  @location(3) tangent: vec4<f32>,
#endif
#endif
#ifdef F3D_VERTEX_COLORS
  @location(4) color: vec4<f32>,
#endif
#ifdef F3D_UV1
  @location(5) uv1: vec2<f32>,
#endif
#endif
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
  var out: VertexOutput;
#ifdef F3D_INSTANCING
  let inst_xform = instance_transforms[input.instance_index];
  let model_mat = object_xform.model * inst_xform.model;
#else
  let model_mat = object_xform.model;
#endif
  let world = model_mat * vec4<f32>(input.position, 1.0);
  out.position = frame.view_proj * world;
#ifndef F3D_DEPTH_ONLY_PREPASS
#ifdef F3D_UV1
  out.packed_uv0_uv1 = vec4<f32>(input.uv, input.uv1);
#else
  out.uv0 = input.uv;
#endif
#ifdef F3D_LIT
  out.world_pos = world.xyz;
#ifdef F3D_INSTANCING
  let normal_mat = mat3x3<f32>(model_mat[0].xyz, model_mat[1].xyz, model_mat[2].xyz);
#else
  let normal_mat = mat3x3<f32>(
    object_xform.normal_matrix[0].xyz,
    object_xform.normal_matrix[1].xyz,
    object_xform.normal_matrix[2].xyz,
  );
#endif
  out.world_normal = normalize(normal_mat * input.normal);
#endif
#ifdef F3D_NORMAL_MAP
#ifdef F3D_TANGENT_ATTR
  let t_world = (model_mat * vec4<f32>(input.tangent.xyz, 0.0)).xyz;
  out.world_tangent = vec4<f32>(normalize(t_world), input.tangent.w);
#endif
#endif
#ifdef F3D_VERTEX_COLORS
  out.vertex_color = input.color;
#endif
#ifdef F3D_MOTION_VECTORS
#ifdef F3D_INSTANCING
  let prev_world = (object_xform.prev_model * inst_xform.prev_model) * vec4<f32>(input.position, 1.0);
#else
  let prev_world = object_xform.prev_model * vec4<f32>(input.position, 1.0);
#endif
  out.curr_clip = out.position;
  out.prev_clip = frame.prev_view_proj * prev_world;
#endif
#ifdef F3D_INSTANCING
  out.instance_id = input.instance_index;
#endif
#ifdef F3D_HASHED_ALPHA
  out.local_pos = input.position;
#endif
#endif
  return out;
}

#ifndef F3D_DEPTH_ONLY_PREPASS
#ifdef F3D_SPECULAR_AA_KAPLANYAN
// Kaplanyan & Hill (2016) / Toksvig screen-space geometric normal-derivative
// specular anti-aliasing: broadens microfacet roughness on subpixel edges.
// `dn_variance = dot(dpdx(n), dpdx(n)) + dot(dpdy(n), dpdy(n))` is evaluated
// in uniform control flow prior to any alpha discard.
fn f3d_kaplanyan_hill_roughness(
  perceptual_roughness: f32,
  dn_variance: f32,
  variance_scale: f32,
  threshold: f32,
) -> f32 {
  let variance = variance_scale * dn_variance;
  let kernel_roughness2 = min(2.0 * variance, threshold);
  let alpha = perceptual_roughness * perceptual_roughness;
  let alpha2 = alpha * alpha;
  return sqrt(sqrt(clamp(alpha2 + kernel_roughness2, 0.0, 1.0)));
}
#endif

#ifdef F3D_MULTI_SCATTERING_GGX
// Karis / Lazarov analytical GGX split-sum DFG approximation +
// Fdez-Aguera (JCGT 2019) / Turquin multi-scattering energy compensation.
fn f3d_dfg_approx(roughness: f32, nv: f32) -> vec2<f32> {
  let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
  let r = roughness * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn f3d_multiscatter_ggx_comp(f0: vec3<f32>, roughness: f32, nv: f32) -> vec3<f32> {
  let dfg = f3d_dfg_approx(roughness, nv);
  let ess = clamp(dfg.x + dfg.y, 0.05, 1.0);
  return f0 * (1.0 / ess - 1.0) + vec3<f32>(1.0);
}
#endif

#ifdef F3D_HASHED_ALPHA
// Wyman & McGuire (I3D 2017) mip-stabilized object-space 3D hashed alpha,
// optionally modulated by Jimenez IGN temporal rotation when frame_index >= 0.
fn f3d_hash2d(p: vec2<f32>) -> f32 {
  return fract(1.0e4 * sin(17.0 * p.x + 0.1 * p.y) * (0.1 + abs(sin(13.0 * p.y + p.x))));
}

fn f3d_hash3d(p: vec3<f32>) -> f32 {
  return f3d_hash2d(vec2<f32>(f3d_hash2d(p.xy), p.z));
}

fn f3d_hashed_alpha_3d(obj_pos: vec3<f32>, frag_xy: vec2<f32>, dpos_len: f32, frame_index: f32) -> f32 {
  let max_deriv = max(dpos_len, 1e-6);
  let pix_scale = 1.0 / (0.5 * max_deriv);
  let log_scale = log2(pix_scale);
  let pix_scales = vec2<f32>(exp2(floor(log_scale)), exp2(ceil(log_scale)));
  let alpha_low = f3d_hash3d(floor(pix_scales.x * obj_pos));
  let alpha_high = f3d_hash3d(floor(pix_scales.y * obj_pos));
  let lerp_factor = fract(log_scale);
  let x = (1.0 - lerp_factor) * alpha_low + lerp_factor * alpha_high;
  let a = min(lerp_factor, 1.0 - lerp_factor);
  let cases = vec3<f32>(
    x * x / max(2.0 * a * (1.0 - a), 1e-5),
    (x - 0.5 * a) / max(1.0 - a, 1e-5),
    1.0 - ((1.0 - x) * (1.0 - x) / max(2.0 * a * (1.0 - a), 1e-5)),
  );
  var h = select(select(cases.z, cases.y, x < (1.0 - a)), cases.x, x < a);
  if (frame_index >= 0.0) {
    let j = frag_xy + vec2<f32>(5.588238 * frame_index, 5.588238 * frame_index);
    let ign = fract(52.9829189 * fract(dot(j, vec2<f32>(0.06711056, 0.00583715))));
    h = fract(h + ign);
  }
  return clamp(h, 1.0 / 255.0, 254.0 / 255.0);
}
#endif

#ifdef F3D_SHADOW_TERMINATOR_OFFSET
// Chiang, Li & Burley (SIGGRAPH 2019) / Cycles smooth shadow-terminator offset:
// lifts shadow lookup along the tangent-to-smooth sagitta, strictly zero when N_geom == N_smooth.
fn f3d_shadow_terminator_offset(
  n_smooth: vec3<f32>,
  n_geom: vec3<f32>,
  dpos_len: f32,
  dn_len: f32,
  strength: f32,
) -> vec3<f32> {
  let cos_ng = clamp(dot(n_geom, n_smooth), 0.0, 1.0);
  let sin2 = max(1.0 - cos_ng * cos_ng, 0.0);
  if (sin2 <= 1e-6 || dn_len <= 1e-6 || strength <= 0.0) {
    return vec3<f32>(0.0);
  }
  let tangent_dir = n_smooth - n_geom * cos_ng;
  let r_local = clamp(dpos_len / max(dn_len, 1e-4), 0.0, min(dpos_len * 200.0, 50.0));
  let lift = min(strength * r_local * (1.0 - cos_ng), r_local * 0.25);
  return (n_smooth + tangent_dir) * lift;
}
#endif

#ifdef F3D_LIT
// Heitz (2014) height-correlated Smith GGX visibility function V = G2 / (4 * NdotV * NdotL).
fn f3d_v_ggx_correlated(nv: f32, nl: f32, a2: f32) -> f32 {
  let ggx_v = nl * sqrt(nv * nv * (1.0 - a2) + a2);
  let ggx_l = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return 0.5 / max(ggx_v + ggx_l, 1e-5);
}
#ifdef F3D_EON_DIFFUSE
fn f3d_eon_g_fit(mu: f32) -> f32 {
  let x = clamp(1.0 - mu, 0.0, 1.0);
  return x * (0.0571085289 + x * (0.491881867 + x * (-0.332181442 + x * 0.0714429953)));
}
fn f3d_eon_diffuse_brdf(albedo: vec3<f32>, roughness: f32, n: vec3<f32>, l: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
  let r = clamp(roughness, 0.0, 1.0);
  let inv_pi = 0.3183098861837907;
  let af = 1.0 / (1.0 + 0.2877934092108174 * r);
  let bf = r * af;
  let mu_i = clamp(dot(n, l), 0.0, 1.0);
  let mu_o = clamp(dot(n, v), 0.0, 1.0);
  let s = dot(l, v) - mu_i * mu_o;
  let t = select(1.0, max(max(mu_i, mu_o), 1e-5), s > 0.0);
  let f_ss = albedo * (inv_pi * max(af + bf * (s / t), 0.0));
  let e_i = clamp(af * (1.0 + r * f3d_eon_g_fit(mu_i)), 0.0, 1.0);
  let e_o = clamp(af * (1.0 + r * f3d_eon_g_fit(mu_o)), 0.0, 1.0);
  let e_avg = clamp(af * (1.0 + 0.0724969454524921 * r), 0.0, 0.9999);
  let rho = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
  let rho_ms = (rho * rho * e_avg) / max(vec3<f32>(1.0) - rho * (1.0 - e_avg), vec3<f32>(1e-4));
  let f_ms = rho_ms * (inv_pi * (1.0 - e_i) * (1.0 - e_o) / max(1.0 - e_avg, 1e-5));
  return select(albedo * inv_pi, f_ss + f_ms, r > 1e-4);
}
#endif
#ifdef F3D_HORIZON_SPECULAR_OCCLUSION
fn f3d_horizon_specular_occlusion(geo_n: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> f32 {
  let refl = reflect(-v, n);
  let h_r = clamp(1.0 + 1.3 * dot(refl, geo_n), 0.0, 1.0);
  let h_l = clamp(1.0 + 1.3 * dot(l, geo_n), 0.0, 1.0);
  return (h_r * h_r) * (h_l * h_l);
}
#endif
#endif

@fragment
#ifdef F3D_GBUFFER_MRT
fn fs_main(input: VertexOutput) -> FragmentOutput {
#else
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
#endif
#ifdef F3D_UV1
  let base_uv = input.packed_uv0_uv1.xy;
#else
  let base_uv = input.uv0;
#endif
#ifdef F3D_HASHED_ALPHA
  let hash_dpos = max(length(dpdx(input.local_pos)), length(dpdy(input.local_pos)));
#endif
#ifdef F3D_SHADOW_TERMINATOR_OFFSET
  let term_dpos = max(length(dpdx(input.world_pos)), length(dpdy(input.world_pos)));
  let term_n_raw = normalize(input.world_normal);
  let term_dn = max(length(dpdx(term_n_raw)), length(dpdy(term_n_raw)));
  let term_geom_raw = normalize(cross(dpdy(input.world_pos), dpdx(input.world_pos)));
#endif
#ifdef F3D_ALBEDO_MAP
  let albedo_tex = textureSample(albedo_map, albedo_sampler, base_uv);
#endif
#ifdef F3D_LIT
  let geo_n = normalize(input.world_normal);
#ifdef F3D_NORMAL_MAP
  let map_n = textureSample(normal_map, normal_sampler, base_uv).xyz * 2.0 - vec3<f32>(1.0);
#ifdef F3D_TANGENT_ATTR
  let t = normalize(input.world_tangent.xyz - geo_n * dot(geo_n, input.world_tangent.xyz));
  let b = cross(geo_n, t) * input.world_tangent.w;
  let n = normalize(t * map_n.x + b * map_n.y + geo_n * map_n.z);
#else
  let dp1 = dpdx(input.world_pos);
  let dp2 = dpdy(input.world_pos);
  let duv1 = dpdx(base_uv);
  let duv2 = dpdy(base_uv);
  let dp2perp = cross(dp2, geo_n);
  let dp1perp = cross(geo_n, dp1);
  let t_raw = dp2perp * duv1.x + dp1perp * duv2.x;
  let b_raw = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(t_raw, t_raw), dot(b_raw, b_raw)) + 1e-8);
  let n = normalize(t_raw * (invmax * map_n.x) + b_raw * (invmax * map_n.y) + geo_n * map_n.z);
#endif
#else
  let n = geo_n;
#endif
#ifdef F3D_METALLIC_ROUGHNESS_MAP
  let mr_tex = textureSample(metallic_roughness_map, metallic_roughness_sampler, base_uv);
#endif
#ifdef F3D_SPECULAR_AA_KAPLANYAN
  let spec_aa_du = dpdx(n);
  let spec_aa_dv = dpdy(n);
  let spec_aa_dn_var = dot(spec_aa_du, spec_aa_du) + dot(spec_aa_dv, spec_aa_dv);
#endif
#endif
#ifdef F3D_VERTEX_COLORS
#ifdef F3D_ALBEDO_MAP
  let albedo = material.base_color.rgb * input.vertex_color.rgb * albedo_tex.rgb;
  let alpha = material.base_color.a * input.vertex_color.a * albedo_tex.a;
#else
  let albedo = material.base_color.rgb * input.vertex_color.rgb;
  let alpha = material.base_color.a * input.vertex_color.a;
#endif
#else
#ifdef F3D_ALBEDO_MAP
  let albedo = material.base_color.rgb * albedo_tex.rgb;
  let alpha = material.base_color.a * albedo_tex.a;
#else
  let albedo = material.base_color.rgb;
  let alpha = material.base_color.a;
#endif
#endif
#ifdef F3D_HASHED_ALPHA
  let hash_thresh = f3d_hashed_alpha_3d(input.local_pos, input.position.xy, hash_dpos, frame.light_dir.w);
  if (alpha < hash_thresh) { discard; }
#else
#ifdef F3D_ALPHA_TEST
  if (alpha < material.params.z) { discard; }
#endif
#endif
#ifdef F3D_LIT
  let v = normalize(frame.camera_pos.xyz - input.world_pos);
#ifdef F3D_SHADOW_TERMINATOR_OFFSET
  let term_geom = select(-term_geom_raw, term_geom_raw, dot(term_geom_raw, geo_n) >= 0.0);
  let shadow_pos = input.world_pos + f3d_shadow_terminator_offset(geo_n, term_geom, term_dpos, term_dn, 1.5);
#else
  let shadow_pos = input.world_pos;
#endif
#ifdef F3D_SHADOW_CSM_PCSS
  let view_depth = max(-(frame.view * vec4<f32>(input.world_pos, 1.0)).z, 0.0);
  let shadow_vis = csm3_projected_shadow(shadow_pos, geo_n, view_depth, input.position.xy);
#else
  let shadow_vis = 1.0;
#endif
  let l = normalize(-frame.light_dir.xyz);
  let h = normalize(l + v);
  let nl = max(dot(n, l), 0.0);
  let nv = max(dot(n, v), 1e-4);
  let nh = max(dot(n, h), 0.0);
  let vh = max(dot(v, h), 0.0);
#ifdef F3D_METALLIC_ROUGHNESS_MAP
  let metallic = clamp(material.params.x * mr_tex.b, 0.0, 1.0);
  let rough_in = max(material.params.y * mr_tex.g, 0.045);
#else
  let metallic = clamp(material.params.x, 0.0, 1.0);
  let rough_in = max(material.params.y, 0.045);
#endif
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);
#ifdef F3D_SPECULAR_AA_KAPLANYAN
  let rough = f3d_kaplanyan_hill_roughness(rough_in, spec_aa_dn_var, material.params.w, 0.18);
#else
  let rough = rough_in;
#endif
  let rough_alpha = rough * rough;
  let a2 = rough_alpha * rough_alpha;
  let denom = nh * nh * (a2 - 1.0) + 1.0;
  let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
  let v_ggx = f3d_v_ggx_correlated(nv, nl, a2);
#ifdef F3D_EON_DIFFUSE
  let diffuse = (vec3<f32>(1.0) - fresnel) * f3d_eon_diffuse_brdf(albedo, a2 * 0.28, n, l, v) * (1.0 - metallic);
#else
  let diffuse = (vec3<f32>(1.0) - fresnel) * albedo * ((1.0 - metallic) * 0.31830988);
#endif
#ifdef F3D_HORIZON_SPECULAR_OCCLUSION
#ifdef F3D_MULTI_SCATTERING_GGX
  let ms_comp = f3d_multiscatter_ggx_comp(f0, rough, nv);
  let direct_color = (diffuse + fresnel * (d_ggx * v_ggx) * ms_comp * f3d_horizon_specular_occlusion(geo_n, n, v, l)) * (frame.light_color.rgb * nl * shadow_vis);
#else
  let direct_color = (diffuse + fresnel * (d_ggx * v_ggx) * f3d_horizon_specular_occlusion(geo_n, n, v, l)) * (frame.light_color.rgb * nl * shadow_vis);
#endif
#else
#ifdef F3D_MULTI_SCATTERING_GGX
  let ms_comp = f3d_multiscatter_ggx_comp(f0, rough, nv);
  let direct_color = (diffuse + fresnel * (d_ggx * v_ggx) * ms_comp) * (frame.light_color.rgb * nl * shadow_vis);
#else
  let direct_color = (diffuse + fresnel * (d_ggx * v_ggx)) * (frame.light_color.rgb * nl * shadow_vis);
#endif
#endif
  let emission = max(material.emissive.rgb, vec3<f32>(0.0));
  let total_color = direct_color + emission;
#ifdef F3D_GBUFFER_MRT
  let view_n = normalize((frame.view * vec4<f32>(n, 0.0)).xyz);
  let oct_n = f3d_mrt_oct_encode(view_n);
  var velocity = vec2<f32>(100.0);
#ifdef F3D_MOTION_VECTORS
  if (input.curr_clip.w > 1e-5 && input.prev_clip.w > 1e-5) {
    let curr_ndc = input.curr_clip.xy / input.curr_clip.w;
    let prev_ndc = input.prev_clip.xy / input.prev_clip.w;
    let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    velocity = curr_uv - prev_uv;
  }
#endif
  let em_luma = dot(emission, vec3<f32>(0.2126, 0.7152, 0.0722));
  let tot_luma = dot(max(total_color, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
  let emissive_frac = select(0.0, clamp(em_luma / max(tot_luma, 1e-5), 0.0, 1.0), em_luma > 1e-5);
  var mrt_flags: u32 = 8u | 16u;
  if (emissive_frac > 0.35 && em_luma > 0.05) { mrt_flags = mrt_flags | 2u; }
  return FragmentOutput(
    vec4<f32>(total_color, alpha),
    vec4<f32>(oct_n.x, oct_n.y, rough, metallic),
    vec4<f32>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(material.emissive.w, 0.0, 1.0)),
    velocity,
    vec2<f32>(clamp(frame.light_color.w, 0.0, 1.0), f32(mrt_flags) / 255.0),
  );
#else
  return vec4<f32>(total_color, alpha);
#endif
#else
#ifdef F3D_GBUFFER_MRT
  var velocity = vec2<f32>(100.0);
#ifdef F3D_MOTION_VECTORS
  if (input.curr_clip.w > 1e-5 && input.prev_clip.w > 1e-5) {
    let curr_ndc = input.curr_clip.xy / input.curr_clip.w;
    let prev_ndc = input.prev_clip.xy / input.prev_clip.w;
    let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    velocity = curr_uv - prev_uv;
  }
#endif
  let unlit_flags: u32 = 8u | 1u | 2u | 16u;
  return FragmentOutput(
    vec4<f32>(albedo, alpha),
    vec4<f32>(0.0, 0.0, 1.0, 0.0),
    vec4<f32>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0),
    velocity,
    vec2<f32>(clamp(frame.light_color.w, 0.0, 1.0), f32(unlit_flags) / 255.0),
  );
#else
  return vec4<f32>(albedo, alpha);
#endif
#endif
}
#endif
"#;

    let defines = flags.to_defines();
    let expanded = specialize_wgsl_template(template, &defines)?;
    let csm3_wgsl = if !depth_only && flags.contains(MaterialFeatureFlags::SHADOW_CSM_PCSS) {
        crate::csm3::emit_csm3_pcss_wgsl(1)
    } else {
        String::new()
    };
    let wgsl = expanded
        .replace("__CSM3_PCSS_WGSL__", &csm3_wgsl)
        .replace("__VOUT_STRUCT__", &vout_struct);
    let validation = validate_wgsl_module(&wgsl, limits)?;
    let content_hash = fnv1a_64(wgsl.as_bytes());

    Ok(SpecializedShader {
        flags,
        wgsl,
        content_hash,
        varying_layout,
        validation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiscatter_ggx_energy_compensation_is_monotonic_and_bounded() {
        let gold = [1.0_f32, 0.766, 0.336];
        let smooth = ggx_multiscatter_compensation(gold, 0.05, 0.8);
        let mid = ggx_multiscatter_compensation(gold, 0.5, 0.8);
        let rough = ggx_multiscatter_compensation(gold, 0.95, 0.8);
        // Smooth mirror has minimal multi-bounce loss (~1.0); rougher metals recover more energy
        assert!(smooth[0] >= 1.0 && smooth[0] < 1.05, "smooth={smooth:?}");
        assert!(
            mid[0] > smooth[0],
            "mid={mid:?} should exceed smooth={smooth:?}"
        );
        assert!(
            rough[0] > mid[0],
            "rough={rough:?} should exceed mid={mid:?}"
        );
        // Higher F0 channel (R=1.0) compensates more than lower F0 channel (B=0.336)
        assert!(
            rough[0] > rough[1] && rough[1] > rough[2],
            "rough={rough:?}"
        );
        // Must stay finite & bounded even at grazing angles
        let grazing = ggx_multiscatter_compensation([1.0, 1.0, 1.0], 1.0, 0.01);
        for c in grazing {
            assert!(
                c.is_finite() && c >= 1.0 && c <= 20.0,
                "grazing={grazing:?}"
            );
        }
    }

    #[test]
    fn specialized_pbr_emits_exact_multiscatter_and_specular_aa_only_when_enabled() {
        let limits = DeviceLimits::default_webgpu_limits();
        let parity = emit_specialized_pbr_wgsl(MaterialFeatureFlags::LIT, &limits)
            .expect("parity LIT shader");
        assert!(!parity.wgsl.contains("f3d_kaplanyan_hill_roughness"));
        assert!(!parity.wgsl.contains("f3d_multiscatter_ggx_comp"));
        assert!(parity.wgsl.contains("f3d_v_ggx_correlated"));

        let studio = emit_specialized_pbr_wgsl(
            MaterialFeatureFlags::LIT
                .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
                .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX),
            &limits,
        )
        .expect("studio LIT shader");
        assert!(studio.wgsl.contains("f3d_kaplanyan_hill_roughness"));
        assert!(studio.wgsl.contains("f3d_multiscatter_ggx_comp"));
        assert!(studio.wgsl.contains("f3d_dfg_approx"));
        assert!(!studio.wgsl.contains("ms_boost"));
        assert_ne!(parity.content_hash, studio.content_hash);
    }

    #[test]
    fn specialized_pbr_wgsl_passes_naga_parse_and_validation_and_preserves_material_alpha() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let limits = DeviceLimits::default_webgpu_limits();
        let cases = [
            ("unlit", MaterialFeatureFlags::NONE),
            ("lit", MaterialFeatureFlags::LIT),
            (
                "lit_normal_deriv",
                MaterialFeatureFlags::LIT.union(MaterialFeatureFlags::NORMAL_MAP),
            ),
            (
                "lit_normal_tangent",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::NORMAL_MAP)
                    .union(MaterialFeatureFlags::TANGENT_ATTR),
            ),
            (
                "lit_vcolor_alphatest",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::VERTEX_COLORS)
                    .union(MaterialFeatureFlags::ALPHA_TEST),
            ),
            (
                "lit_studio_pbr",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
                    .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX),
            ),
            (
                "lit_full_kitchen_sink",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::UV1)
                    .union(MaterialFeatureFlags::NORMAL_MAP)
                    .union(MaterialFeatureFlags::TANGENT_ATTR)
                    .union(MaterialFeatureFlags::VERTEX_COLORS)
                    .union(MaterialFeatureFlags::ALPHA_TEST)
                    .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
                    .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX),
            ),
            (
                "lit_hashed_alpha_and_terminator",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::HASHED_ALPHA)
                    .union(MaterialFeatureFlags::SHADOW_TERMINATOR_OFFSET)
                    .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
                    .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX),
            ),
            (
                "lit_eon_and_horizon_spec",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::NORMAL_MAP)
                    .union(MaterialFeatureFlags::EON_DIFFUSE)
                    .union(MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION)
                    .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX),
            ),
            (
                "unlit_albedo_mrt_motion",
                MaterialFeatureFlags::ALBEDO_MAP
                    .union(MaterialFeatureFlags::GBUFFER_MRT)
                    .union(MaterialFeatureFlags::MOTION_VECTORS),
            ),
            (
                "lit_textured_csm3_mrt_studio",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::PBR_STANDARD)
                    .union(MaterialFeatureFlags::ALBEDO_MAP)
                    .union(MaterialFeatureFlags::METALLIC_ROUGHNESS_MAP)
                    .union(MaterialFeatureFlags::NORMAL_MAP)
                    .union(MaterialFeatureFlags::TANGENT_ATTR)
                    .union(MaterialFeatureFlags::GBUFFER_MRT)
                    .union(MaterialFeatureFlags::MOTION_VECTORS)
                    .union(MaterialFeatureFlags::SHADOW_CSM_PCSS)
                    .union(MaterialFeatureFlags::SHADOW_TERMINATOR_OFFSET)
                    .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
                    .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX)
                    .union(MaterialFeatureFlags::EON_DIFFUSE)
                    .union(MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION),
            ),
            (
                "lit_instanced_full_vq2_kitchen_sink",
                MaterialFeatureFlags::LIT
                    .union(MaterialFeatureFlags::PBR_STANDARD)
                    .union(MaterialFeatureFlags::UV1)
                    .union(MaterialFeatureFlags::ALBEDO_MAP)
                    .union(MaterialFeatureFlags::METALLIC_ROUGHNESS_MAP)
                    .union(MaterialFeatureFlags::NORMAL_MAP)
                    .union(MaterialFeatureFlags::TANGENT_ATTR)
                    .union(MaterialFeatureFlags::VERTEX_COLORS)
                    .union(MaterialFeatureFlags::INSTANCING)
                    .union(MaterialFeatureFlags::HASHED_ALPHA)
                    .union(MaterialFeatureFlags::GBUFFER_MRT)
                    .union(MaterialFeatureFlags::MOTION_VECTORS)
                    .union(MaterialFeatureFlags::SHADOW_CSM_PCSS)
                    .union(MaterialFeatureFlags::SHADOW_TERMINATOR_OFFSET)
                    .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
                    .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX)
                    .union(MaterialFeatureFlags::EON_DIFFUSE)
                    .union(MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION),
            ),
            (
                "depth_only_instanced",
                MaterialFeatureFlags::DEPTH_ONLY_PREPASS
                    .union(MaterialFeatureFlags::INSTANCING)
                    .union(MaterialFeatureFlags::LIT),
            ),
        ];

        for (label, flags) in cases {
            let emitted = emit_specialized_pbr_wgsl(flags, &limits)
                .unwrap_or_else(|e| panic!("emit_specialized_pbr_wgsl failed for {label}: {e:?}"));
            let depth_only = flags.contains(MaterialFeatureFlags::DEPTH_ONLY_PREPASS);
            if !depth_only {
                // Regression guard (F3D-VQ2.1): microfacet roughness squared must never shadow `alpha` inside fs_main
                let fs_main = emitted
                    .wgsl
                    .split_once("fn fs_main")
                    .map(|(_, body)| body)
                    .expect("fs_main entry point");
                let alpha_decls = fs_main.matches("let alpha =").count();
                assert_eq!(
                    alpha_decls, 1,
                    "{label}: expected exactly 1 `let alpha =` inside fs_main (material opacity), found {alpha_decls}"
                );
                if flags.contains(MaterialFeatureFlags::LIT) {
                    assert!(
                        emitted.wgsl.contains("let rough_alpha = rough * rough;"),
                        "{label}: missing rough_alpha binding"
                    );
                }
                if let Some((_, after_discard)) = fs_main.split_once("discard;") {
                    assert!(
                        !after_discard.contains("textureSample(")
                            && !after_discard.contains("dpdx(")
                            && !after_discard.contains("dpdy("),
                        "{label}: implicit derivative/textureSample appeared after non-uniform discard in fs_main"
                    );
                }
                if flags.contains(MaterialFeatureFlags::GBUFFER_MRT) {
                    assert!(
                        emitted.wgsl.contains("struct FragmentOutput"),
                        "{label}: missing MRT FragmentOutput"
                    );
                    assert!(
                        emitted.wgsl.contains("@location(2) albedo_ao: vec4<f32>"),
                        "{label}: missing Thin-MRT v1.5 location(2) albedo_ao"
                    );
                    assert!(
                        emitted
                            .wgsl
                            .contains("@location(4) reactive_flags: vec2<f32>"),
                        "{label}: missing Thin-MRT v1.5 location(4) reactive_flags"
                    );
                } else {
                    assert!(
                        !emitted.wgsl.contains("struct FragmentOutput"),
                        "{label}: dead MRT code leaked"
                    );
                }
                if flags.contains(MaterialFeatureFlags::SHADOW_CSM_PCSS) {
                    assert!(
                        emitted.wgsl.contains("csm3_projected_shadow"),
                        "{label}: missing CSM3 receiver"
                    );
                } else {
                    assert!(
                        !emitted.wgsl.contains("csm3_projected_shadow"),
                        "{label}: dead CSM3 code leaked"
                    );
                }
            } else {
                assert!(
                    !emitted.wgsl.contains("fn fs_main"),
                    "{label}: depth prepass must strip fs_main"
                );
                assert!(
                    !emitted.wgsl.contains("struct FragmentOutput"),
                    "{label}: depth prepass must strip MRT"
                );
                assert!(
                    !emitted.wgsl.contains("csm3_projected_shadow"),
                    "{label}: depth prepass must strip CSM3"
                );
            }

            let module = naga::front::wgsl::parse_str(&emitted.wgsl).unwrap_or_else(|err| {
                panic!(
                    "Naga WGSL parse failed for {label}:\n{}",
                    err.emit_to_string(&emitted.wgsl)
                )
            });
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
            validator.validate(&module).unwrap_or_else(|err| {
                panic!(
                    "Naga WGSL validation failed for {label}:\n{}",
                    err.emit_to_string(&emitted.wgsl)
                )
            });
        }
    }

    #[test]
    fn eon_diffuse_is_reciprocal_energy_conserving_and_matches_lambert_at_zero_roughness() {
        let albedo = [0.85_f32, 0.42, 0.18];
        // Zero roughness reduces identically to Lambert albedo / PI
        let lam = eon_diffuse_brdf(albedo, 0.0, 0.7, 0.4, 0.3);
        for c in 0..3 {
            assert!((lam[c] - albedo[c] * core::f32::consts::FRAC_1_PI).abs() < 1e-6);
        }
        // Strict Helmholtz reciprocity f(L, V) == f(V, L)
        for &r in &[0.2_f32, 0.55, 0.85, 1.0] {
            for &nl in &[0.05_f32, 0.3, 0.7, 0.98] {
                for &nv in &[0.05_f32, 0.25, 0.6, 0.95] {
                    let f_ab = eon_diffuse_brdf(albedo, r, nl, nv, 0.4);
                    let f_ba = eon_diffuse_brdf(albedo, r, nv, nl, 0.4);
                    for c in 0..3 {
                        assert!((f_ab[c] - f_ba[c]).abs() < 1e-6, "reciprocity failed r={r}");
                        assert!(f_ab[c] >= 0.0 && f_ab[c].is_finite());
                    }
                }
            }
        }
        // White-furnace hemisphere quadrature: directional albedo <= 1.005 across roughness & view angles
        let white = [1.0_f32, 1.0, 1.0];
        let nth = 64;
        let nph = 64;
        let dth = core::f32::consts::FRAC_PI_2 / (nth as f32);
        let dph = core::f32::consts::TAU / (nph as f32);
        for &r in &[0.0_f32, 0.5, 0.85, 1.0] {
            for &muo in &[0.15_f32, 0.5, 0.95] {
                let sino = (1.0 - muo * muo).max(0.0).sqrt();
                let mut integral = 0.0_f32;
                for i in 0..nth {
                    let th = ((i as f32) + 0.5) * dth;
                    let mui = th.cos();
                    let sini = th.sin();
                    for j in 0..nph {
                        let ph = ((j as f32) + 0.5) * dph;
                        let ldotv = mui * muo + sini * sino * ph.cos();
                        let f = eon_diffuse_brdf(white, r, mui, muo, ldotv)[0];
                        integral += f * mui * sini * dth * dph;
                    }
                }
                assert!(
                    (0.985..=1.005).contains(&integral),
                    "white furnace directional albedo out of bounds: r={r}, muo={muo}, E={integral}"
                );
            }
        }
        // Horizon specular occlusion: exact 1.0 on unperturbed normal, attenuates below horizon
        assert_eq!(horizon_specular_occlusion(0.5, 0.5), 1.0);
        assert!(horizon_specular_occlusion(-0.4, 0.5) < 0.3);
        assert_eq!(horizon_specular_occlusion(-0.85, 0.5), 0.0);
    }
}
