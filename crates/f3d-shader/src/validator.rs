//! Pure-Rust structural WGSL validator enforcing delimiter balance, entry-point
//! presence, unique `@group/@binding` slots, and `DeviceLimits` workgroup bounds.

use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::capability::DeviceLimits;

use crate::material_key::ShaderError;

/// Shader stage entry-point category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ShaderStage {
    /// `@vertex` stage.
    Vertex,
    /// `@fragment` stage.
    Fragment,
    /// `@compute` stage.
    Compute,
}

/// A parsed `@group(g) @binding(b)` resource slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BindingSlot {
    /// Bind group index.
    pub group: u32,
    /// Binding index within the group.
    pub binding: u32,
}

/// A parsed `@workgroup_size(x, y, z)` attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupSize {
    /// X dimension.
    pub x: u32,
    /// Y dimension.
    pub y: u32,
    /// Z dimension.
    pub z: u32,
}

/// Structural validation metadata produced by [`validate_wgsl_module`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationReport {
    /// Discovered shader stages in declaration order.
    pub stages: Vec<ShaderStage>,
    /// Unique `@group(g) @binding(b)` resource declarations.
    pub bindings: Vec<BindingSlot>,
    /// Compute workgroup sizes validated against device limits.
    pub workgroup_sizes: Vec<WorkgroupSize>,
}

/// Strips `//` line comments and nested `/* ... */` WGSL block comments while
/// preserving newlines so reported error line numbers stay exact.
fn strip_wgsl_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
        } else {
            let ch = source[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Performs pure-Rust structural validation on a WGSL module against `limits`.
pub fn validate_wgsl_module(
    source: &str,
    limits: &DeviceLimits,
) -> Result<ValidationReport, ShaderError> {
    let stripped = strip_wgsl_comments(source);

    // 1. Check for unexpanded preprocessor directives and balanced delimiters.
    let mut delims: Vec<(char, usize)> = Vec::new();
    for (idx, code_part) in stripped.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = code_part.trim();
        if trimmed.starts_with("#ifdef")
            || trimmed.starts_with("#ifndef")
            || trimmed == "#else"
            || trimmed == "#endif"
        {
            return Err(ShaderError::UnexpandedDirective { line: line_no });
        }
        for ch in code_part.chars() {
            match ch {
                '{' | '(' | '[' => delims.push((ch, line_no)),
                '}' | ')' | ']' => {
                    let expected = match ch {
                        '}' => '{',
                        ')' => '(',
                        _ => '[',
                    };
                    match delims.pop() {
                        Some((open, _)) if open == expected => {}
                        _ => {
                            return Err(ShaderError::UnbalancedDelimiter {
                                delimiter: ch,
                                line: line_no,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some((open, line)) = delims.pop() {
        return Err(ShaderError::UnbalancedDelimiter {
            delimiter: open,
            line,
        });
    }

    // 2. Scan entry-point stages, @group/@binding uniqueness (same or adjacent lines),
    //    and @workgroup_size bounds.
    let mut stages = Vec::new();
    let mut bindings: Vec<BindingSlot> = Vec::new();
    let mut workgroup_sizes: Vec<WorkgroupSize> = Vec::new();
    let mut pending_group: Option<u32> = None;
    let mut pending_binding: Option<u32> = None;

    for line in stripped.lines() {
        if line.contains("@vertex") {
            stages.push(ShaderStage::Vertex);
        }
        if line.contains("@fragment") {
            stages.push(ShaderStage::Fragment);
        }
        if line.contains("@compute") {
            stages.push(ShaderStage::Compute);
        }

        if let Some(g) = parse_attr_u32(line, "@group(") {
            pending_group = Some(g);
        }
        if let Some(b) = parse_attr_u32(line, "@binding(") {
            pending_binding = Some(b);
        }
        if let (Some(g), Some(b)) = (pending_group, pending_binding) {
            pending_group = None;
            pending_binding = None;
            let limit = limits.max_bind_groups.max(1);
            if g >= limit {
                return Err(ShaderError::BindGroupLimitExceeded { group: g, limit });
            }
            let slot = BindingSlot {
                group: g,
                binding: b,
            };
            if bindings.contains(&slot) {
                return Err(ShaderError::DuplicateBinding {
                    group: g,
                    binding: b,
                });
            }
            bindings.push(slot);
        }

        if let Some(wg) = parse_workgroup_size(line) {
            let total = wg.x.saturating_mul(wg.y).saturating_mul(wg.z);
            let max_inv: u32 = 256;
            if wg.x == 0
                || wg.y == 0
                || wg.z == 0
                || wg.x > 256
                || wg.y > 256
                || wg.z > 64
                || total > max_inv
            {
                return Err(ShaderError::WorkgroupLimitExceeded {
                    requested: [wg.x, wg.y, wg.z],
                    max_invocations: max_inv,
                });
            }
            workgroup_sizes.push(wg);
        }
    }

    if stages.is_empty() {
        return Err(ShaderError::NoEntryPoint);
    }

    Ok(ValidationReport {
        stages,
        bindings,
        workgroup_sizes,
    })
}

fn parse_attr_u32(line: &str, prefix: &str) -> Option<u32> {
    let start = line.find(prefix)? + prefix.len();
    let rest = &line[start..];
    let end = rest.find(')')?;
    let token = rest[..end].trim().trim_end_matches('u');
    token.parse::<u32>().ok()
}

fn parse_workgroup_size(line: &str) -> Option<WorkgroupSize> {
    let prefix = "@workgroup_size(";
    let start = line.find(prefix)? + prefix.len();
    let rest = &line[start..];
    let end = rest.find(')')?;
    let mut parts = rest[..end]
        .split(',')
        .map(|s| s.trim().trim_end_matches('u'));
    let x = parts.next()?.parse::<u32>().ok()?;
    let y = match parts.next() {
        Some(s) if !s.is_empty() => s.parse::<u32>().ok()?,
        _ => 1,
    };
    let z = match parts.next() {
        Some(s) if !s.is_empty() => s.parse::<u32>().ok()?,
        _ => 1,
    };
    Some(WorkgroupSize { x, y, z })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_key::{MaterialFeatureFlags, VaryingKind, VaryingPacker};
    use crate::specializer::{emit_specialized_pbr_wgsl, specialize_wgsl_template};

    #[test]
    fn varying_packer_pairs_vec2_channels_and_enforces_limit() {
        let mut packer = VaryingPacker::new(4);
        packer.add("uv0", VaryingKind::Float2);
        packer.add("uv1", VaryingKind::Float2);
        packer.add("world_pos", VaryingKind::Float3);
        packer.add("draw_id", VaryingKind::FlatU32);
        let layout = packer.pack().unwrap();
        // uv0 + uv1 packed into 1 vec4 + world_pos + draw_id = 3 locations!
        assert_eq!(layout.location_count, 3);
        let wgsl = layout.emit_wgsl_struct("VertexOutput");
        assert!(wgsl.contains("packed_uv0_uv1: vec4<f32>"));
        assert!(wgsl.contains("@interpolate(flat) draw_id: u32"));

        let mut tiny = VaryingPacker::new(1);
        tiny.add("a", VaryingKind::Float4);
        tiny.add("b", VaryingKind::Float4);
        assert_eq!(
            tiny.pack(),
            Err(ShaderError::InterStageLimitExceeded {
                required: 2,
                limit: 1,
            })
        );
    }

    #[test]
    fn dead_feature_specialization_prunes_unused_branches_and_validates() {
        let limits = DeviceLimits::default_webgpu_limits();

        // Depth-only early-Z pre-pass strips fragment shader & material uniforms completely.
        let depth =
            emit_specialized_pbr_wgsl(MaterialFeatureFlags::DEPTH_ONLY_PREPASS, &limits).unwrap();
        assert!(!depth.wgsl.contains("fs_main"));
        assert!(!depth.wgsl.contains("material:"));
        assert_eq!(depth.validation.stages, alloc::vec![ShaderStage::Vertex]);
        assert_eq!(depth.varying_layout.location_count, 0);

        // Studio PBR with Specular AA + Multi-Scattering + UV1
        let studio_flags = MaterialFeatureFlags::LIT
            .union(MaterialFeatureFlags::PBR_STANDARD)
            .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
            .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX)
            .union(MaterialFeatureFlags::UV1);
        let studio = emit_specialized_pbr_wgsl(studio_flags, &limits).unwrap();
        assert!(studio.wgsl.contains("f3d_kaplanyan_hill_roughness"));
        assert!(studio.wgsl.contains("f3d_multiscatter_ggx_comp"));
        assert!(studio.wgsl.contains("packed_uv0_uv1"));
        assert_eq!(
            studio.validation.stages,
            alloc::vec![ShaderStage::Vertex, ShaderStage::Fragment]
        );

        // Parity PBR strips opt-in Specular AA & Multi-Scattering cleanly.
        let parity_flags = MaterialFeatureFlags::LIT.union(MaterialFeatureFlags::PBR_STANDARD);
        let parity = emit_specialized_pbr_wgsl(parity_flags, &limits).unwrap();
        assert!(!parity.wgsl.contains("f3d_kaplanyan_hill_roughness"));
        assert!(!parity.wgsl.contains("f3d_multiscatter_ggx_comp"));
        assert_ne!(studio.content_hash, parity.content_hash);
    }

    #[test]
    fn validator_catches_duplicate_bindings_workgroup_overflow_and_unbalanced_braces() {
        let limits = DeviceLimits::default_webgpu_limits();

        let dup = "@group(0) @binding(0) var<uniform> a: vec4<f32>;\n@group(0) @binding(0) var<uniform> b: vec4<f32>;\n@compute @workgroup_size(8) fn main() {}";
        assert_eq!(
            validate_wgsl_module(dup, &limits),
            Err(ShaderError::DuplicateBinding {
                group: 0,
                binding: 0
            })
        );

        let big_wg = "@compute @workgroup_size(64, 64, 1) fn main() {}";
        assert!(matches!(
            validate_wgsl_module(big_wg, &limits),
            Err(ShaderError::WorkgroupLimitExceeded { .. })
        ));

        let bad_brace = "@compute @workgroup_size(8) fn main() { let x = 1u;";
        assert!(matches!(
            validate_wgsl_module(bad_brace, &limits),
            Err(ShaderError::UnbalancedDelimiter { delimiter: '{', .. })
        ));

        let bad_directive = "#ifdef FOO\nfn x() {}\n";
        assert!(matches!(
            specialize_wgsl_template(bad_directive, &[]),
            Err(ShaderError::UnbalancedDirective { .. })
        ));

        // Block comments containing unbalanced braces must be ignored, multiline @group/@binding tracked,
        // and out-of-range @group returns BindGroupLimitExceeded (not InterStageLimitExceeded).
        let with_comment = "/* { unclosed in comment */\n@group(0)\n@binding(0) var<uniform> u: vec4<f32>;\n@compute @workgroup_size(8) fn main() {}";
        let rep = validate_wgsl_module(with_comment, &limits).unwrap();
        assert_eq!(
            rep.bindings,
            alloc::vec![BindingSlot {
                group: 0,
                binding: 0
            }]
        );

        let bad_group = "@group(9) @binding(0) var<uniform> u: vec4<f32>;\n@compute @workgroup_size(8) fn main() {}";
        assert_eq!(
            validate_wgsl_module(bad_group, &limits),
            Err(ShaderError::BindGroupLimitExceeded { group: 9, limit: 4 })
        );

        // Full feature combination initializes every VertexOutput field cleanly.
        let full_flags = MaterialFeatureFlags::LIT
            .union(MaterialFeatureFlags::NORMAL_MAP)
            .union(MaterialFeatureFlags::TANGENT_ATTR)
            .union(MaterialFeatureFlags::VERTEX_COLORS)
            .union(MaterialFeatureFlags::INSTANCING);
        let full = emit_specialized_pbr_wgsl(full_flags, &limits).unwrap();
        assert!(
            full.wgsl
                .contains("out.world_tangent = vec4<f32>(normalize(t_world), input.tangent.w);")
        );
        assert!(
            full.wgsl
                .contains("textureSample(normal_map, normal_sampler")
        );
        assert!(full.wgsl.contains("out.vertex_color = input.color;"));
        assert!(
            full.wgsl
                .contains("out.instance_id = input.instance_index;")
        );

        // UV1 reads distinct @location(5) uv1 attribute instead of aliasing input.uv.
        let uv1 = emit_specialized_pbr_wgsl(MaterialFeatureFlags::UV1, &limits).unwrap();
        assert!(uv1.wgsl.contains("@location(5) uv1: vec2<f32>"));
        assert!(uv1.wgsl.contains("vec4<f32>(input.uv, input.uv1)"));

        // CONTRACT.md Invariant #1: unimplemented, unknown, and incompatible feature flags fail closed.
        for &(bit, name) in crate::specializer::UNSUPPORTED_PBR_TEMPLATE_FLAGS {
            assert_eq!(
                emit_specialized_pbr_wgsl(MaterialFeatureFlags::LIT.union(bit), &limits)
                    .unwrap_err(),
                ShaderError::UnsupportedFeature { feature: name },
                "expected UnsupportedFeature for {name}"
            );
        }
        assert_eq!(
            emit_specialized_pbr_wgsl(MaterialFeatureFlags::from_bits(1u64 << 40), &limits)
                .unwrap_err(),
            ShaderError::UnsupportedFeature {
                feature: "UNKNOWN_FEATURE_BIT"
            }
        );
        assert!(matches!(
            emit_specialized_pbr_wgsl(
                MaterialFeatureFlags::DEPTH_ONLY_PREPASS.union(MaterialFeatureFlags::ALPHA_TEST),
                &limits
            ),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        for lit_only in [
            MaterialFeatureFlags::NORMAL_MAP,
            MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN,
            MaterialFeatureFlags::MULTI_SCATTERING_GGX,
        ] {
            assert!(matches!(
                emit_specialized_pbr_wgsl(lit_only, &limits),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }
}
