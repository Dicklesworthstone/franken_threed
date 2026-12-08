//! Optional Naga GLSL frontend -> validator -> WGSL backend bridge
//! (Plan §9.5, §13.4; Bead `f3d-15a-early-shader-spike-7k8.5`).
//!
//! Enabled natively at build time (`f3d-cli`) and gated behind `feature = "naga-glsl"`
//! so deployed Wasm runtimes pay zero bytes unless reachable dynamic shaders require it.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::validator::ShaderStage;

/// Typed failure returned by [`translate_glsl_to_wgsl`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NagaTranslateError {
    /// Pipeline phase (`"input"`, `"parse"`, `"validate"`, or `"emit"`).
    pub phase: &'static str,
    /// Human-readable diagnostic from Naga.
    pub message: String,
}

impl fmt::Display for NagaTranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "naga {} error: {}", self.phase, self.message)
    }
}

impl core::error::Error for NagaTranslateError {}

/// Validated WGSL output produced by `naga::front::glsl` -> `naga::valid::Validator` ->
/// `naga::back::wgsl`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TranslatedWgsl {
    /// Emitted WGSL source text.
    pub wgsl: String,
    /// Number of entry points in the validated Naga IR module.
    pub entry_point_count: usize,
    /// Number of module-scope global variables (uniforms, storage, textures, samplers).
    pub global_variable_count: usize,
    /// Byte length of the emitted WGSL string.
    pub wgsl_bytes: usize,
}

const fn to_naga_stage(stage: ShaderStage) -> naga::ShaderStage {
    match stage {
        ShaderStage::Vertex => naga::ShaderStage::Vertex,
        ShaderStage::Fragment => naga::ShaderStage::Fragment,
        ShaderStage::Compute => naga::ShaderStage::Compute,
    }
}

/// Parses a GLSL 450/460 shader stage with Naga, validates the IR module with full
/// structural/type checks, and lowers it to WebGPU WGSL.
///
/// # Errors
/// Returns [`NagaTranslateError`] on empty input, parse, validation, or WGSL emission failure.
pub fn translate_glsl_to_wgsl(
    source: &str,
    stage: ShaderStage,
) -> Result<TranslatedWgsl, NagaTranslateError> {
    if source.trim().is_empty() {
        return Err(NagaTranslateError {
            phase: "input",
            message: String::from("GLSL shader source is empty"),
        });
    }
    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(to_naga_stage(stage));
    let mut module = frontend
        .parse(&options, source)
        .map_err(|err| NagaTranslateError {
            phase: "parse",
            message: format!("{err:?}"),
        })?;

    lower_depth_compare_to_level_zero(&mut module);

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .map_err(|err| {
            // Pick the innermost (most specific) source span attached to `WithSpan`.
            let span_suffix = err
                .spans()
                .filter_map(|(span, _)| span.to_range())
                .last()
                .map_or_else(String::new, |r| {
                    format!(" [Span {{ start: {}, end: {} }}]", r.start, r.end)
                });
            NagaTranslateError {
                phase: "validate",
                message: format!("{} ({:?}){span_suffix}", err.as_inner(), err.as_inner()),
            }
        })?;

    let raw_wgsl =
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .map_err(|err| NagaTranslateError {
                phase: "emit",
                message: format!("{err}"),
            })?;
    let wgsl = restore_uniform_struct_align16(&module, raw_wgsl)?;

    Ok(TranslatedWgsl {
        wgsl_bytes: wgsl.len(),
        entry_point_count: module.entry_points.len(),
        global_variable_count: module.global_variables.len(),
        wgsl,
    })
}

/// Lowers implicit-LOD depth comparison sampling (`textureSampleCompare`) to mip-0
/// `textureSampleCompareLevel`.
///
/// Three.js shadow maps are single-mip depth textures (`generateMipmaps = false`) and
/// `shadowmap_pars_fragment` samples them inside `if (inFrustum)` (non-uniform control flow).
/// WGSL forbids `textureSampleCompare` in non-uniform control flow on Dawn and WebKit, while
/// `textureSampleCompareLevel` is valid everywhere and samples mip 0 identically.
/// Non-depth color `textureSample` calls (`depth_ref: None`) are deliberately left untouched.
fn lower_depth_compare_to_level_zero(module: &mut naga::Module) {
    let rewrite_fn = |func: &mut naga::Function| {
        for (_, expr) in func.expressions.iter_mut() {
            if let naga::Expression::ImageSample {
                gather: None,
                level,
                depth_ref: Some(_),
                clamp_to_edge: false,
                ..
            } = expr
                && matches!(*level, naga::SampleLevel::Auto)
            {
                *level = naga::SampleLevel::Zero;
            }
        }
    };
    for (_, func) in module.functions.iter_mut() {
        rewrite_fn(func);
    }
    for ep in &mut module.entry_points {
        rewrite_fn(&mut ep.function);
    }
}

fn is_builtin_wgsl_struct(module: &naga::Module, ty: naga::Handle<naga::Type>) -> bool {
    module
        .special_types
        .predeclared_types
        .values()
        .any(|t| *t == ty)
        || Some(ty) == module.special_types.external_texture_params
        || Some(ty) == module.special_types.external_texture_transfer_function
}

fn collect_nested_uniform_structs(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    out: &mut BTreeSet<usize>,
) {
    match module.types[ty].inner {
        naga::TypeInner::Struct { ref members, .. } => {
            if out.insert(ty.index()) {
                for member in members {
                    collect_nested_uniform_structs(module, member.ty, out);
                }
            }
        }
        naga::TypeInner::Array { base, .. } | naga::TypeInner::BindingArray { base, .. } => {
            collect_nested_uniform_structs(module, base, out);
        }
        _ => {}
    }
}

fn natural_wgsl_align(module: &naga::Module, ty: naga::Handle<naga::Type>) -> u32 {
    match module.types[ty].inner {
        naga::TypeInner::Scalar(scalar) | naga::TypeInner::Atomic(scalar) => {
            u32::from(scalar.width)
        }
        naga::TypeInner::Vector { size, scalar }
        | naga::TypeInner::Matrix {
            rows: size, scalar, ..
        } => {
            let comps = match size {
                naga::VectorSize::Bi => 2,
                naga::VectorSize::Tri | naga::VectorSize::Quad => 4,
            };
            comps * u32::from(scalar.width)
        }
        naga::TypeInner::Array { base, .. } => natural_wgsl_align(module, base),
        naga::TypeInner::Struct { ref members, .. } => members
            .iter()
            .map(|m| natural_wgsl_align(module, m.ty))
            .max()
            .unwrap_or(1),
        _ => 1,
    }
}

/// Restores WGSL 1.0 `uniform` address-space 16-byte struct alignment/stride that Naga 31's
/// `back::wgsl::Writer::write_struct` omits.
///
/// For every struct nested inside an `AddressSpace::Uniform` global (member or array element)
/// whose unannotated WGSL alignment is `< 16` (e.g. `DirectionalLightShadow`, `SpotLightShadow`,
/// `PointLightShadow`), prefixes its first member with `@align(16)`. This rounds the struct's
/// alignment to 16 and its size/array-stride up to a multiple of 16 (matching GLSL `std140`)
/// without altering internal member offsets or positional constructor arity.
fn restore_uniform_struct_align16(
    module: &naga::Module,
    wgsl: String,
) -> Result<String, NagaTranslateError> {
    let mut nested_uniform_structs = BTreeSet::new();
    for (_, gv) in module.global_variables.iter() {
        if gv.space != naga::AddressSpace::Uniform {
            continue;
        }
        match module.types[gv.ty].inner {
            naga::TypeInner::Struct { ref members, .. } => {
                for member in members {
                    collect_nested_uniform_structs(module, member.ty, &mut nested_uniform_structs);
                }
            }
            naga::TypeInner::Array { base, .. } | naga::TypeInner::BindingArray { base, .. } => {
                collect_nested_uniform_structs(module, base, &mut nested_uniform_structs);
            }
            _ => {}
        }
    }
    if nested_uniform_structs.is_empty() {
        return Ok(wgsl);
    }

    // `naga::back::wgsl::Writer::write` emits non-builtin structs in exact `module.types` order.
    let mut needs_align16 = Vec::new();
    let mut expected_annotations = 0usize;
    for (handle, ty) in module.types.iter() {
        if let naga::TypeInner::Struct { ref members, .. } = ty.inner
            && !is_builtin_wgsl_struct(module, handle)
        {
            let flag = nested_uniform_structs.contains(&handle.index())
                && members.first().is_some_and(|m| m.binding.is_none())
                && natural_wgsl_align(module, handle) < 16;
            if flag {
                expected_annotations += 1;
            }
            needs_align16.push(flag);
        }
    }
    if expected_annotations == 0 {
        return Ok(wgsl);
    }

    let mut out = String::with_capacity(wgsl.len() + expected_annotations * 11);
    let mut struct_idx = 0usize;
    let mut annotate_next_member = false;
    let mut applied = 0usize;

    for line in wgsl.split_inclusive('\n') {
        if annotate_next_member {
            annotate_next_member = false;
            let trimmed = line.trim_start_matches(' ');
            let indent_len = line.len() - trimmed.len();
            if indent_len > 0 && !trimmed.starts_with('}') && !trimmed.starts_with('@') {
                out.push_str(&line[..indent_len]);
                out.push_str("@align(16) ");
                out.push_str(trimmed);
                applied += 1;
                continue;
            }
        }
        if line.starts_with("struct ") && line.trim_end().ends_with('{') {
            if needs_align16.get(struct_idx).copied().unwrap_or(false) {
                annotate_next_member = true;
            }
            struct_idx += 1;
        }
        out.push_str(line);
    }

    if struct_idx != needs_align16.len() || applied != expected_annotations {
        return Err(NagaTranslateError {
            phase: "emit",
            message: format!(
                "uniform struct @align(16) patch mismatch (structs {struct_idx}/{}, annotations {applied}/{expected_annotations})",
                needs_align16.len()
            ),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_valid_glsl_vertex_and_fragment_to_wgsl() {
        let vert = r#"
            #version 450
            layout(location = 0) in vec3 position;
            layout(location = 1) in vec3 normal;
            layout(set = 0, binding = 0) uniform Camera {
                mat4 mvp;
            } u_cam;
            layout(location = 0) out vec3 v_normal;
            void main() {
                v_normal = normal;
                gl_Position = u_cam.mvp * vec4(position, 1.0);
            }
        "#;
        let out_v = translate_glsl_to_wgsl(vert, ShaderStage::Vertex).expect("vertex lowers");
        assert_eq!(out_v.entry_point_count, 1);
        assert!(out_v.wgsl.contains("@vertex"));
        assert!(out_v.wgsl_bytes > 0);

        let frag = r#"
            #version 450
            layout(location = 0) in vec3 v_normal;
            layout(set = 0, binding = 1) uniform Toon {
                vec4 base_color;
                vec4 rim_color;
            } u_toon;
            layout(location = 0) out vec4 frag_color;
            void main() {
                float ndl = max(dot(normalize(v_normal), normalize(vec3(0.4, 0.8, 0.3))), 0.0);
                float band = ndl > 0.5 ? 1.0 : 0.4;
                frag_color = vec4(u_toon.base_color.rgb * band, u_toon.base_color.a);
            }
        "#;
        let out_f = translate_glsl_to_wgsl(frag, ShaderStage::Fragment).expect("fragment lowers");
        assert_eq!(out_f.entry_point_count, 1);
        assert!(out_f.wgsl.contains("@fragment"));
        assert!(out_f.global_variable_count >= 1);
    }

    #[test]
    fn rejects_invalid_and_empty_glsl() {
        let e = translate_glsl_to_wgsl("", ShaderStage::Fragment).unwrap_err();
        assert_eq!(e.phase, "input");
        let bad = "#version 450\nvoid main() { gl_Position = vec3(1.0); }\n";
        assert!(translate_glsl_to_wgsl(bad, ShaderStage::Vertex).is_err());
    }

    #[test]
    fn restores_align16_on_nested_uniform_structs_and_preserves_already_aligned() {
        let glsl = r#"
            #version 450
            struct Shadow24 {
                float intensity;
                float bias;
                float normalBias;
                float radius;
                vec2 mapSize;
            };
            struct Light32 {
                vec3 dir;
                vec3 color;
            };
            struct LocalOnly {
                float a;
                vec2 b;
            };
            layout(std140, set = 0, binding = 0) uniform Uniforms {
                Light32 lights[1];
                Shadow24 shadows[1];
            } u;
            layout(location = 0) out vec4 fragColor;
            void main() {
                LocalOnly loc = LocalOnly(1.0, vec2(2.0, 3.0));
                Shadow24 s = u.shadows[0];
                fragColor = vec4(u.lights[0].color * s.intensity + vec3(loc.a), s.mapSize.x);
            }
        "#;
        let out = translate_glsl_to_wgsl(glsl, ShaderStage::Fragment).expect("lowers");
        // Naga's `Namer` appends `_` to digit-ending identifiers (`Shadow24` -> `Shadow24_`);
        // matching by `module.types` emission order must still annotate its first member.
        assert!(
            out.wgsl.contains("struct Shadow24_ {\n    @align(16) intensity: f32,"),
            "expected @align(16) on Shadow24_ first field, got:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("struct Light32_ {\n    @align(16)"),
            "already 16B-aligned struct should stay untouched:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("struct LocalOnly {\n    @align(16)"),
            "non-uniform local struct should stay untouched:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("struct Uniforms {\n    @align(16)"),
            "root uniform block should stay untouched:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn lowers_depth_compare_to_level_zero_without_touching_color_sample() {
        let glsl = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uShadowTex;
            layout(set = 0, binding = 1) uniform samplerShadow uShadowSmp;
            layout(set = 0, binding = 2) uniform texture2D uColorTex;
            layout(set = 0, binding = 3) uniform sampler uColorSmp;
            layout(location = 0) in vec3 vCoord;
            layout(location = 0) out vec4 fragColor;
            void main() {
                float lit = 1.0;
                if (vCoord.x > 0.0 && vCoord.x < 1.0) {
                    lit = texture(sampler2DShadow(uShadowTex, uShadowSmp), vCoord);
                }
                vec4 c = texture(sampler2D(uColorTex, uColorSmp), vCoord.xy);
                fragColor = vec4(c.rgb * lit, 1.0);
            }
        "#;
        let out = translate_glsl_to_wgsl(glsl, ShaderStage::Fragment).expect("lowers");
        assert!(
            out.wgsl.contains("textureSampleCompareLevel("),
            "expected textureSampleCompareLevel, got:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("textureSampleCompare("),
            "implicit-LOD textureSampleCompare should be rewritten:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureSample("),
            "color textureSample must stay untouched:\n{}",
            out.wgsl
        );
    }
}
