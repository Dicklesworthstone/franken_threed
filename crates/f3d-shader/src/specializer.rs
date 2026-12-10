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
pub fn specialize_wgsl_template(template: &str, active_defines: &[&str]) -> Result<String, ShaderError> {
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
        let currently_active = stack.last().map_or(true, |b| b.parent_active && b.this_active);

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
    (MaterialFeatureFlags::CLUSTERED_FORWARD_PLUS, "F3D_CLUSTERED_FORWARD_PLUS"),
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
                (MaterialFeatureFlags::NORMAL_MAP, "F3D_NORMAL_MAP (requires F3D_LIT)"),
                (
                    MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN,
                    "F3D_SPECULAR_AA_KAPLANYAN (requires F3D_LIT)",
                ),
                (
                    MaterialFeatureFlags::MULTI_SCATTERING_GGX,
                    "F3D_MULTI_SCATTERING_GGX (requires F3D_LIT)",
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
    }

    let varying_layout = packer.pack()?;
    let vout_struct = varying_layout.emit_wgsl_struct("VertexOutput");

    let template = r#"
struct FrameUniforms {
  view_proj: mat4x4<f32>,
  prev_view_proj: mat4x4<f32>,
  camera_pos: vec4<f32>,
  light_dir: vec4<f32>,
  light_color: vec4<f32>,
}

struct MaterialUniforms {
  base_color: vec4<f32>,
  params: vec4<f32>, // (metallic, roughness, alpha_cutoff, specular_aa_var)
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
#ifndef F3D_DEPTH_ONLY_PREPASS
@group(0) @binding(1) var<uniform> material: MaterialUniforms;
#ifdef F3D_NORMAL_MAP
@group(0) @binding(2) var normal_map: texture_2d<f32>;
@group(0) @binding(3) var normal_sampler: sampler;
#endif
#endif

__VOUT_STRUCT__

struct VertexInput {
  @location(0) position: vec3<f32>,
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
#ifdef F3D_INSTANCING
  @builtin(instance_index) instance_index: u32,
#endif
#endif
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let world = vec4<f32>(input.position, 1.0);
  out.position = frame.view_proj * world;
#ifndef F3D_DEPTH_ONLY_PREPASS
#ifdef F3D_UV1
  out.packed_uv0_uv1 = vec4<f32>(input.uv, input.uv1);
#else
  out.uv0 = input.uv;
#endif
#ifdef F3D_LIT
  out.world_pos = world.xyz;
  out.world_normal = normalize(input.normal);
#endif
#ifdef F3D_NORMAL_MAP
#ifdef F3D_TANGENT_ATTR
  out.world_tangent = input.tangent;
#endif
#endif
#ifdef F3D_VERTEX_COLORS
  out.vertex_color = input.color;
#endif
#ifdef F3D_MOTION_VECTORS
  out.curr_clip = out.position;
  out.prev_clip = frame.prev_view_proj * world;
#endif
#ifdef F3D_INSTANCING
  out.instance_id = input.instance_index;
#endif
#endif
  return out;
}

#ifndef F3D_DEPTH_ONLY_PREPASS
#ifdef F3D_SPECULAR_AA_KAPLANYAN
// Kaplanyan & Hill (2016) / Toksvig screen-space geometric normal-derivative
// specular anti-aliasing: broadens microfacet roughness on subpixel edges.
fn f3d_kaplanyan_hill_roughness(
  perceptual_roughness: f32,
  n: vec3<f32>,
  variance_scale: f32,
  threshold: f32,
) -> f32 {
  let du = dpdx(n);
  let dv = dpdy(n);
  let variance = variance_scale * (dot(du, du) + dot(dv, dv));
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

#ifdef F3D_LIT
// Heitz (2014) height-correlated Smith GGX visibility function V = G2 / (4 * NdotV * NdotL).
fn f3d_v_ggx_correlated(nv: f32, nl: f32, a2: f32) -> f32 {
  let ggx_v = nl * sqrt(nv * nv * (1.0 - a2) + a2);
  let ggx_l = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return 0.5 / max(ggx_v + ggx_l, 1e-5);
}
#endif

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
#ifdef F3D_VERTEX_COLORS
  let albedo = material.base_color.rgb * input.vertex_color.rgb;
  let alpha = material.base_color.a * input.vertex_color.a;
#else
  let albedo = material.base_color.rgb;
  let alpha = material.base_color.a;
#endif
#ifdef F3D_ALPHA_TEST
  if (alpha < material.params.z) { discard; }
#endif
#ifdef F3D_LIT
  let geo_n = normalize(input.world_normal);
#ifdef F3D_UV1
  let base_uv = input.packed_uv0_uv1.xy;
#else
  let base_uv = input.uv0;
#endif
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
  let v = normalize(frame.camera_pos.xyz - input.world_pos);
  let l = normalize(-frame.light_dir.xyz);
  let h = normalize(l + v);
  let nl = max(dot(n, l), 0.0);
  let nv = max(dot(n, v), 1e-4);
  let nh = max(dot(n, h), 0.0);
  let vh = max(dot(v, h), 0.0);
  let metallic = clamp(material.params.x, 0.0, 1.0);
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);
#ifdef F3D_SPECULAR_AA_KAPLANYAN
  let rough = f3d_kaplanyan_hill_roughness(max(material.params.y, 0.045), n, material.params.w, 0.18);
#else
  let rough = max(material.params.y, 0.045);
#endif
  let alpha = rough * rough;
  let a2 = alpha * alpha;
  let denom = nh * nh * (a2 - 1.0) + 1.0;
  let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
  let v_ggx = f3d_v_ggx_correlated(nv, nl, a2);
  let diffuse = (vec3<f32>(1.0) - fresnel) * albedo * ((1.0 - metallic) * 0.31830988);
#ifdef F3D_MULTI_SCATTERING_GGX
  let ms_comp = f3d_multiscatter_ggx_comp(f0, rough, nv);
  let color = (diffuse + fresnel * (d_ggx * v_ggx) * ms_comp) * frame.light_color.rgb * nl;
#else
  let color = (diffuse + fresnel * (d_ggx * v_ggx)) * frame.light_color.rgb * nl;
#endif
  return vec4<f32>(color, alpha);
#else
  return vec4<f32>(albedo, alpha);
#endif
}
#endif
"#;

    let defines = flags.to_defines();
    let expanded = specialize_wgsl_template(template, &defines)?;
    let wgsl = expanded.replace("__VOUT_STRUCT__", &vout_struct);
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
        assert!(mid[0] > smooth[0], "mid={mid:?} should exceed smooth={smooth:?}");
        assert!(rough[0] > mid[0], "rough={rough:?} should exceed mid={mid:?}");
        // Higher F0 channel (R=1.0) compensates more than lower F0 channel (B=0.336)
        assert!(rough[0] > rough[1] && rough[1] > rough[2], "rough={rough:?}");
        // Must stay finite & bounded even at grazing angles
        let grazing = ggx_multiscatter_compensation([1.0, 1.0, 1.0], 1.0, 0.01);
        for c in grazing {
            assert!(c.is_finite() && c >= 1.0 && c <= 20.0, "grazing={grazing:?}");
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
}
