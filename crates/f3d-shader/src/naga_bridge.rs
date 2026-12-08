//! Optional Naga GLSL frontend -> validator -> WGSL backend bridge
//! (Plan §9.5, §13.4; Bead `f3d-15a-early-shader-spike-7k8.5`).
//!
//! Enabled natively at build time (`f3d-cli`) and gated behind `feature = "naga-glsl"`
//! so deployed Wasm runtimes pay zero bytes unless reachable dynamic shaders require it.

use alloc::format;
use alloc::string::String;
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

impl std::error::Error for NagaTranslateError {}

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
    let module = frontend
        .parse(&options, source)
        .map_err(|err| NagaTranslateError {
            phase: "parse",
            message: format!("{err:?}"),
        })?;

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

    let wgsl =
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .map_err(|err| NagaTranslateError {
                phase: "emit",
                message: format!("{err}"),
            })?;

    Ok(TranslatedWgsl {
        wgsl_bytes: wgsl.len(),
        entry_point_count: module.entry_points.len(),
        global_variable_count: module.global_variables.len(),
        wgsl,
    })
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
}
