//! Canonical material specialization flags and inter-stage `@location` varying packer.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Errors produced by `f3d-shader` specialization, packing, or validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderError {
    /// Active inter-stage varyings exceed the WebGPU device limit.
    InterStageLimitExceeded {
        /// Number of `@location` slots required.
        required: u32,
        /// Device maximum inter-stage shader variables.
        limit: u32,
    },
    /// Unbalanced `#ifdef`/`#ifndef`/`#else`/`#endif` directive in a WGSL template.
    UnbalancedDirective {
        /// 1-based line number of the offending directive.
        line: usize,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Unbalanced delimiter (`{`, `}`, `(`, `)`, `[`, `]`) in WGSL source.
    UnbalancedDelimiter {
        /// Offending character.
        delimiter: char,
        /// 1-based line number.
        line: usize,
    },
    /// Duplicate `@group(g) @binding(b)` declaration in the same shader module.
    DuplicateBinding {
        /// Bind group index.
        group: u32,
        /// Binding index within the group.
        binding: u32,
    },
    /// Declared `@group(g)` index exceeds the WebGPU device `max_bind_groups` limit.
    BindGroupLimitExceeded {
        /// Offending bind group index.
        group: u32,
        /// Device maximum bind group count.
        limit: u32,
    },
    /// Compute `@workgroup_size` exceeds device limits.
    WorkgroupLimitExceeded {
        /// Requested `[x, y, z]` workgroup dimensions.
        requested: [u32; 3],
        /// Maximum total invocations allowed per workgroup.
        max_invocations: u32,
    },
    /// Shader module declares no valid `@vertex`, `@fragment`, or `@compute` entry point.
    NoEntryPoint,
    /// Unexpanded preprocessor directive remained in validated WGSL output.
    UnexpandedDirective {
        /// 1-based line number.
        line: usize,
    },
    /// Requested material feature flag is not implemented by this shader template
    /// (enforces `f3d-shader/CONTRACT.md` Invariant #1: zero silent feature loss).
    UnsupportedFeature {
        /// Canonical define name of the unsupported feature bit.
        feature: &'static str,
    },
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InterStageLimitExceeded { required, limit } => {
                write!(
                    f,
                    "inter-stage varying count {required} exceeds device limit {limit}"
                )
            }
            Self::UnbalancedDirective { line, reason } => {
                write!(f, "unbalanced shader directive at line {line}: {reason}")
            }
            Self::UnbalancedDelimiter { delimiter, line } => {
                write!(f, "unbalanced WGSL delimiter '{delimiter}' at line {line}")
            }
            Self::DuplicateBinding { group, binding } => {
                write!(
                    f,
                    "duplicate WGSL binding @group({group}) @binding({binding})"
                )
            }
            Self::BindGroupLimitExceeded { group, limit } => {
                write!(
                    f,
                    "WGSL @group({group}) exceeds device max_bind_groups limit {limit}"
                )
            }
            Self::WorkgroupLimitExceeded {
                requested,
                max_invocations,
            } => write!(
                f,
                "workgroup_size({},{},{}) exceeds limit {max_invocations}",
                requested[0], requested[1], requested[2]
            ),
            Self::NoEntryPoint => write!(f, "WGSL module declares no shader stage entry point"),
            Self::UnexpandedDirective { line } => {
                write!(f, "unexpanded preprocessor directive at line {line}")
            }
            Self::UnsupportedFeature { feature } => {
                write!(
                    f,
                    "shader feature '{feature}' is not implemented by emit_specialized_pbr_wgsl (refusing silent drop)"
                )
            }
        }
    }
}

/// Bitflag representation of active material/pass features driving dead-code specialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaterialFeatureFlags(u64);

impl MaterialFeatureFlags {
    /// No optional features enabled (unlit flat-color baseline).
    pub const NONE: Self = Self(0);
    /// Surface receives direct lighting.
    pub const LIT: Self = Self(1 << 0);
    /// Metallic-roughness PBR shading (`MeshStandardMaterial`).
    pub const PBR_STANDARD: Self = Self(1 << 1);
    /// Extended physical PBR (`MeshPhysicalMaterial`).
    pub const PBR_PHYSICAL: Self = Self(1 << 2);
    /// KHR_materials_clearcoat layer.
    pub const CLEARCOAT: Self = Self(1 << 3);
    /// Normal mapping enabled.
    pub const NORMAL_MAP: Self = Self(1 << 4);
    /// Vertex tangents provided (otherwise screen-space derivative TBN).
    pub const TANGENT_ATTR: Self = Self(1 << 5);
    /// Ambient occlusion texture channel active.
    pub const AO_MAP: Self = Self(1 << 6);
    /// Emissive map active.
    pub const EMISSIVE_MAP: Self = Self(1 << 7);
    /// Vertex color attribute active.
    pub const VERTEX_COLORS: Self = Self(1 << 8);
    /// GPU instancing active.
    pub const INSTANCING: Self = Self(1 << 9);
    /// GPU skinning active.
    pub const SKINNING: Self = Self(1 << 10);
    /// Morph targets active.
    pub const MORPH_TARGETS: Self = Self(1 << 11);
    /// Projected shadow receiver active.
    pub const SHADOW_RECEIVER: Self = Self(1 << 12);
    /// Opt-in PCSS contact-hardening shadow filter.
    pub const SHADOW_PCSS: Self = Self(1 << 13);
    /// IBL environment map active.
    pub const IBL_ENV: Self = Self(1 << 14);
    /// Distance fog active.
    pub const FOG: Self = Self(1 << 15);
    /// Alpha-test discard active.
    pub const ALPHA_TEST: Self = Self(1 << 16);
    /// Opt-in Kaplanyan-Hill screen-space specular anti-aliasing.
    pub const SPECULAR_AA_KAPLANYAN: Self = Self(1 << 17);
    /// Opt-in Fdez-Agüera direct multi-scattering GGX energy compensation.
    pub const MULTI_SCATTERING_GGX: Self = Self(1 << 18);
    /// 3D Clustered Forward+ light list evaluation.
    pub const CLUSTERED_FORWARD_PLUS: Self = Self(1 << 19);
    /// Depth-only early-Z pre-pass (strips all color/lighting/fragment outputs).
    pub const DEPTH_ONLY_PREPASS: Self = Self(1 << 20);
    /// Motion/velocity vector output for Compute TAA.
    pub const MOTION_VECTORS: Self = Self(1 << 21);
    /// Secondary UV channel (`uv1`).
    pub const UV1: Self = Self(1 << 22);
    /// Opt-in temporal 3D hashed alpha testing (`BLEND_HASHED`, Wyman & McGuire I3D 2017).
    pub const HASHED_ALPHA: Self = Self(1 << 23);
    /// Opt-in Chiang-Li-Burley (2019) smooth shadow-terminator offset.
    pub const SHADOW_TERMINATOR_OFFSET: Self = Self(1 << 24);
    /// Opt-in Portsmouth et al. (2025) EON energy-preserving Oren-Nayar diffuse BRDF.
    pub const EON_DIFFUSE: Self = Self(1 << 25);
    /// Opt-in analytic geometric-vs-shading normal horizon specular occlusion.
    pub const HORIZON_SPECULAR_OCCLUSION: Self = Self(1 << 26);
    /// Opt-in 5-attachment Thin-MRT v1.5 G-buffer output (color, oct-normal+RM, albedo+AO, motion+flags, emissive).
    pub const GBUFFER_MRT: Self = Self(1 << 27);
    /// Opt-in 3-cascade `texture_depth_2d_array` Auto-CSM3 + Temporal IGN PCSS shadow receiver.
    pub const SHADOW_CSM_PCSS: Self = Self(1 << 28);
    /// Base-color / albedo 2D texture map (`@group(0) @binding(4..5)`).
    pub const ALBEDO_MAP: Self = Self(1 << 29);
    /// glTF metallic-roughness 2D texture map (`G=roughness, B=metallic`, `@group(0) @binding(6..7)`).
    pub const METALLIC_ROUGHNESS_MAP: Self = Self(1 << 30);
    /// Bitmask covering all 31 defined [`MaterialFeatureFlags`] bits (`0..=30`).
    pub const ALL_KNOWN_MASK: u64 = (1u64 << 31) - 1;

    /// Constructs flags from raw bitmask.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns `true` if any reserved/undefined high bit (`>= 1 << 31`) is set.
    #[inline]
    #[must_use]
    pub const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::ALL_KNOWN_MASK) != 0
    }

    /// Raw canonical bitmask suitable for pipeline cache hashing.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Combines two feature flag sets.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns true if all bits of `flag` are present.
    #[inline]
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns the list of preprocessor define symbols corresponding to active flags.
    #[must_use]
    pub fn to_defines(self) -> Vec<&'static str> {
        const TABLE: &[(MaterialFeatureFlags, &str)] = &[
            (MaterialFeatureFlags::LIT, "F3D_LIT"),
            (MaterialFeatureFlags::PBR_STANDARD, "F3D_PBR_STANDARD"),
            (MaterialFeatureFlags::PBR_PHYSICAL, "F3D_PBR_PHYSICAL"),
            (MaterialFeatureFlags::CLEARCOAT, "F3D_CLEARCOAT"),
            (MaterialFeatureFlags::NORMAL_MAP, "F3D_NORMAL_MAP"),
            (MaterialFeatureFlags::TANGENT_ATTR, "F3D_TANGENT_ATTR"),
            (MaterialFeatureFlags::AO_MAP, "F3D_AO_MAP"),
            (MaterialFeatureFlags::EMISSIVE_MAP, "F3D_EMISSIVE_MAP"),
            (MaterialFeatureFlags::VERTEX_COLORS, "F3D_VERTEX_COLORS"),
            (MaterialFeatureFlags::INSTANCING, "F3D_INSTANCING"),
            (MaterialFeatureFlags::SKINNING, "F3D_SKINNING"),
            (MaterialFeatureFlags::MORPH_TARGETS, "F3D_MORPH_TARGETS"),
            (MaterialFeatureFlags::SHADOW_RECEIVER, "F3D_SHADOW_RECEIVER"),
            (MaterialFeatureFlags::SHADOW_PCSS, "F3D_SHADOW_PCSS"),
            (MaterialFeatureFlags::IBL_ENV, "F3D_IBL_ENV"),
            (MaterialFeatureFlags::FOG, "F3D_FOG"),
            (MaterialFeatureFlags::ALPHA_TEST, "F3D_ALPHA_TEST"),
            (
                MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN,
                "F3D_SPECULAR_AA_KAPLANYAN",
            ),
            (
                MaterialFeatureFlags::MULTI_SCATTERING_GGX,
                "F3D_MULTI_SCATTERING_GGX",
            ),
            (
                MaterialFeatureFlags::CLUSTERED_FORWARD_PLUS,
                "F3D_CLUSTERED_FORWARD_PLUS",
            ),
            (
                MaterialFeatureFlags::DEPTH_ONLY_PREPASS,
                "F3D_DEPTH_ONLY_PREPASS",
            ),
            (MaterialFeatureFlags::MOTION_VECTORS, "F3D_MOTION_VECTORS"),
            (MaterialFeatureFlags::UV1, "F3D_UV1"),
            (MaterialFeatureFlags::HASHED_ALPHA, "F3D_HASHED_ALPHA"),
            (
                MaterialFeatureFlags::SHADOW_TERMINATOR_OFFSET,
                "F3D_SHADOW_TERMINATOR_OFFSET",
            ),
            (MaterialFeatureFlags::EON_DIFFUSE, "F3D_EON_DIFFUSE"),
            (
                MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION,
                "F3D_HORIZON_SPECULAR_OCCLUSION",
            ),
            (MaterialFeatureFlags::GBUFFER_MRT, "F3D_GBUFFER_MRT"),
            (MaterialFeatureFlags::SHADOW_CSM_PCSS, "F3D_SHADOW_CSM_PCSS"),
            (MaterialFeatureFlags::ALBEDO_MAP, "F3D_ALBEDO_MAP"),
            (
                MaterialFeatureFlags::METALLIC_ROUGHNESS_MAP,
                "F3D_METALLIC_ROUGHNESS_MAP",
            ),
        ];
        let mut out = Vec::new();
        for &(flag, name) in TABLE {
            if self.contains(flag) {
                out.push(name);
            }
        }
        out
    }
}

/// Scalar/vector channel width of an inter-stage varying attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaryingKind {
    /// 1-component scalar (`f32`).
    Float1,
    /// 2-component vector (`vec2<f32>`), eligible for pairwise packing into `vec4<f32>`.
    Float2,
    /// 3-component vector (`vec3<f32>`).
    Float3,
    /// 4-component vector (`vec4<f32>`).
    Float4,
    /// Flat unsigned 32-bit integer (`@interpolate(flat) u32`).
    FlatU32,
}

/// A single allocated inter-stage WGSL struct member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedVarying {
    /// WGSL `@location(location)` index.
    pub location: u32,
    /// Struct field name.
    pub field_name: String,
    /// WGSL type string (`vec4<f32>`, `vec3<f32>`, `vec2<f32>`, `f32`, `u32`).
    pub wgsl_type: &'static str,
    /// Whether `@interpolate(flat)` is required.
    pub flat: bool,
    /// Logical channel names stored inside this slot (e.g. `["uv0", "uv1"]` in `.xy` / `.zw`).
    pub logical_channels: Vec<String>,
}

/// Complete packed inter-stage struct layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedVaryingLayout {
    /// Ordered `@location(0..n)` fields.
    pub fields: Vec<PackedVarying>,
    /// Total `@location` slots consumed.
    pub location_count: u32,
}

impl PackedVaryingLayout {
    /// Emits a valid WGSL `struct VertexOutput { ... }` declaration.
    #[must_use]
    pub fn emit_wgsl_struct(&self, struct_name: &str) -> String {
        let mut out = String::new();
        out.push_str("struct ");
        out.push_str(struct_name);
        out.push_str(" {\n  @builtin(position) position: vec4<f32>,\n");
        for f in &self.fields {
            out.push_str("  @location(");
            push_u32(&mut out, f.location);
            out.push(')');
            if f.flat {
                out.push_str(" @interpolate(flat)");
            }
            out.push(' ');
            out.push_str(&f.field_name);
            out.push_str(": ");
            out.push_str(f.wgsl_type);
            out.push_str(",\n");
        }
        out.push_str("}\n");
        out
    }
}

/// Deterministic greedy packer that pairs `vec2<f32>` varyings into `vec4<f32>` slots
/// and enforces WebGPU's `max_inter_stage_shader_variables` budget.
pub struct VaryingPacker {
    max_locations: u32,
    requests: Vec<(String, VaryingKind)>,
}

impl VaryingPacker {
    /// Creates a packer bounded by `max_locations` (WebGPU default is 16).
    #[must_use]
    pub const fn new(max_locations: u32) -> Self {
        Self {
            max_locations,
            requests: Vec::new(),
        }
    }

    /// Registers a required logical varying channel.
    pub fn add(&mut self, name: impl Into<String>, kind: VaryingKind) {
        self.requests.push((name.into(), kind));
    }

    /// Packs all registered varyings into minimal `@location(n)` slots.
    pub fn pack(&self) -> Result<PackedVaryingLayout, ShaderError> {
        let mut fields: Vec<PackedVarying> = Vec::new();
        let mut pending_vec2: Option<String> = None;
        let mut next_loc: u32 = 0;

        for (name, kind) in &self.requests {
            match kind {
                VaryingKind::Float2 => {
                    if let Some(first) = pending_vec2.take() {
                        let mut packed_name = String::from("packed_");
                        packed_name.push_str(&first);
                        packed_name.push('_');
                        packed_name.push_str(name);
                        fields.push(PackedVarying {
                            location: next_loc,
                            field_name: packed_name,
                            wgsl_type: "vec4<f32>",
                            flat: false,
                            logical_channels: alloc::vec![first, name.clone()],
                        });
                        next_loc += 1;
                    } else {
                        pending_vec2 = Some(name.clone());
                    }
                }
                VaryingKind::Float1 => {
                    fields.push(PackedVarying {
                        location: next_loc,
                        field_name: name.clone(),
                        wgsl_type: "f32",
                        flat: false,
                        logical_channels: alloc::vec![name.clone()],
                    });
                    next_loc += 1;
                }
                VaryingKind::Float3 => {
                    fields.push(PackedVarying {
                        location: next_loc,
                        field_name: name.clone(),
                        wgsl_type: "vec3<f32>",
                        flat: false,
                        logical_channels: alloc::vec![name.clone()],
                    });
                    next_loc += 1;
                }
                VaryingKind::Float4 => {
                    fields.push(PackedVarying {
                        location: next_loc,
                        field_name: name.clone(),
                        wgsl_type: "vec4<f32>",
                        flat: false,
                        logical_channels: alloc::vec![name.clone()],
                    });
                    next_loc += 1;
                }
                VaryingKind::FlatU32 => {
                    fields.push(PackedVarying {
                        location: next_loc,
                        field_name: name.clone(),
                        wgsl_type: "u32",
                        flat: true,
                        logical_channels: alloc::vec![name.clone()],
                    });
                    next_loc += 1;
                }
            }
        }

        if let Some(leftover) = pending_vec2 {
            fields.push(PackedVarying {
                location: next_loc,
                field_name: leftover.clone(),
                wgsl_type: "vec2<f32>",
                flat: false,
                logical_channels: alloc::vec![leftover],
            });
            next_loc += 1;
        }

        if next_loc > self.max_locations {
            return Err(ShaderError::InterStageLimitExceeded {
                required: next_loc,
                limit: self.max_locations,
            });
        }

        Ok(PackedVaryingLayout {
            fields,
            location_count: next_loc,
        })
    }
}

fn push_u32(out: &mut String, mut v: u32) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 10];
    let mut len = 0;
    while v > 0 {
        digits[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        out.push(digits[i] as char);
    }
}
