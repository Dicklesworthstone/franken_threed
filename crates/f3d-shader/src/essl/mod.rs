//! Real (non-regex) ESSL 1.00 / 3.00 → explicit `StageInterface` → Vulkan GLSL 450 →
//! Naga IR validation → WGSL compatibility pipeline (Plan §9.4; Bead `7k8.1`).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible (Naga lowering is
//! enabled via optional `feature = "naga-glsl"`, default ON at build time in `f3d-cli`,
//! default OFF in `f3d-runtime` browser Wasm).

pub mod conventions;
pub mod normalize;
pub mod preprocess;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use f3d_core::capability::DeviceLimits;

use crate::validator::{ShaderStage, ValidationReport, validate_wgsl_module};

pub use conventions::{
    AttributeNormalizationEntry, CoordinateConventionOptions, FragCoordYPolicy,
    FrontFaceWindingPolicy, PointSpriteQuadOptions, SAMPLER_FUNCTION_TABLE,
    STD140_WGSL_LAYOUT_TABLE, SamplerFunctionMapping, SourceCoordinateSystem, Std140WgslRule,
    TextureFlipYPolicy, TransformEvent, UniformBlockLayout, UniformFieldLayout,
    VERTEX_ATTRIBUTE_NORMALIZATION_TABLE, WideLineRoute, classify_line_route,
    compute_std140_layout, emit_point_sprite_quad_wgsl, is_integer_io_type,
    is_integer_sampler_type, lookup_std140_rule,
};
pub use normalize::{
    BUILTIN_SEMANTIC_TABLE, BuiltinSemanticNote, BuiltinUsage, CrossStageLinkReport,
    NormalizedStage, PrecisionRecord, SamplerBinding, StageInterface, StageIoVar, UniformBlockVar,
    UniformVar, cross_stage_link, normalize_essl_stage, normalize_essl_stage_with_conventions,
};
pub use preprocess::{
    ChunkTable, ClippingCounts, ExtensionDirective, GlslVersion, LightCounts, LineMap,
    LineMapEntry, PreprocessedShader, ProgramAssemblyOptions, SourceOrigin, VersionDirective,
    assemble_three_program_stage, build_three_prefix, extract_js_glsl_template, preprocess_essl,
};

/// Which translation entrance produced the WGSL artifact (Plan §9.4 telemetry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NagaPath {
    /// Lowered via `naga::front::glsl` → `naga::valid::Validator` → `naga::back::wgsl`.
    GlslIn,
    /// Normalized only (`feature = "naga-glsl"` not enabled in this build).
    NormalizeOnly,
}

impl NagaPath {
    /// Canonical lowercase label for structured logs (`evidence/15a.1/`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GlslIn => "glsl-in",
            Self::NormalizeOnly => "normalize-only",
        }
    }
}

/// Source-mapped diagnostic emitted by any stage of the ESSL pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EsslDiagnostic {
    /// Pipeline phase (`"preprocess"`, `"normalize"`, `"link"`, `"parse"`, `"validate"`, `"emit"`, `"wgsl-validate"`).
    pub phase: String,
    /// Human-readable diagnostic text.
    pub message: String,
    /// Originating Three.js `ShaderChunk` name and 1-based line number, when known.
    pub origin: Option<SourceOrigin>,
    /// 1-based column within the normalized line, when known.
    pub column: Option<u32>,
    /// Enclosing `#include <chunk>` chain (outermost first).
    pub include_stack: Vec<SourceOrigin>,
    /// 1-based line inside the normalized GLSL 450 source, when available.
    pub normalized_line: Option<u32>,
}

impl EsslDiagnostic {
    /// Creates a new [`EsslDiagnostic`].
    #[must_use]
    pub fn new(
        phase: impl Into<String>,
        message: impl Into<String>,
        origin: Option<SourceOrigin>,
        include_stack: Vec<SourceOrigin>,
    ) -> Self {
        Self {
            phase: phase.into(),
            message: message.into(),
            origin,
            column: None,
            include_stack,
            normalized_line: None,
        }
    }
}

impl fmt::Display for EsslDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "essl {} error", self.phase)?;
        if let Some(ref origin) = self.origin {
            write!(f, " at {}:{}", origin.chunk, origin.line)?;
            if let Some(col) = self.column {
                write!(f, ":{col}")?;
            }
        }
        if !self.include_stack.is_empty() {
            write!(f, " (included from ")?;
            for (idx, frame) in self.include_stack.iter().rev().enumerate() {
                if idx > 0 {
                    write!(f, " -> ")?;
                }
                write!(f, "{}:{}", frame.chunk, frame.line)?;
            }
            write!(f, ")")?;
        }
        write!(f, ": {}", self.message)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for EsslDiagnostic {}

/// Structured per-stage telemetry record (`evidence/15a.1/`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PipelineStageEvent {
    /// Program identifier (e.g. `"meshbasic"`).
    pub program: String,
    /// Stage label (`"vertex"`, `"fragment"`, `"compute"`).
    pub stage: &'static str,
    /// Translation path (`glsl-in` or `normalize-only`).
    pub naga_path: NagaPath,
    /// Line count of preprocessed ESSL.
    pub preprocessed_lines: usize,
    /// Line count of normalized Vulkan GLSL 450.
    pub normalized_lines: usize,
    /// Emitted WGSL byte length (`0` when `naga-glsl` is disabled).
    pub wgsl_bytes: usize,
    /// Resolved Three.js `#include` chunk count.
    pub included_chunk_count: usize,
    /// Non-fatal warnings collected across preprocess + normalize.
    pub warnings: Vec<String>,
    /// Coordinate-system and interface transforms evaluated on this stage (7k8.4).
    pub applied_transforms: Vec<TransformEvent>,
}

/// Complete compiled output for a single ESSL shader stage.
#[derive(Clone, Debug)]
pub struct CompiledStage {
    /// Preprocessed ESSL + metadata (`#version`, `#extension`, line map).
    pub preprocessed: PreprocessedShader,
    /// Normalized Vulkan GLSL 450 + explicit [`StageInterface`].
    pub normalized: NormalizedStage,
    /// Validated WGSL output (populated when `feature = "naga-glsl"` is enabled).
    pub wgsl: Option<String>,
    /// Structural WGSL validation report (populated alongside `wgsl`).
    pub wgsl_validation: Option<ValidationReport>,
    /// Structured per-stage event record.
    pub event: PipelineStageEvent,
}

/// Complete linked vertex + fragment program compilation result.
#[derive(Clone, Debug)]
pub struct CompiledProgram {
    /// Program name (e.g. `"meshnormal"`).
    pub name: String,
    /// Compiled vertex stage.
    pub vertex: CompiledStage,
    /// Compiled fragment stage.
    pub fragment: CompiledStage,
    /// Cross-stage varying link report.
    pub link: CrossStageLinkReport,
}

const fn stage_label(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
    }
}

/// Maps a Naga error string (containing `Span { start: N, end: M }` or `line N`) back
/// through `normalized.line_map` to the originating Three.js `ShaderChunk` & 1-based line.
#[must_use]
pub fn map_naga_error_to_diagnostic(
    phase: &str,
    raw_message: &str,
    glsl450: &str,
    line_map: &LineMap,
) -> EsslDiagnostic {
    let mut norm_line: Option<u32> = None;
    let mut col: Option<u32> = None;
    if let Some(byte_start) = extract_span_start(raw_message) {
        let (l, c) = byte_offset_to_line_col(glsl450, byte_start);
        norm_line = Some(l);
        col = Some(c);
    } else if let Some(l) = extract_line_number(raw_message) {
        norm_line = Some(l);
    }

    let (origin, stack) = norm_line
        .and_then(|l| line_map.lookup(l))
        .map_or((None, Vec::new()), |e| {
            (Some(e.origin.clone()), e.include_stack.clone())
        });

    EsslDiagnostic {
        phase: phase.to_string(),
        message: raw_message.to_string(),
        origin,
        column: col,
        include_stack: stack,
        normalized_line: norm_line,
    }
}

fn extract_span_start(msg: &str) -> Option<usize> {
    for marker in ["Span { start: ", "start: "] {
        if let Some(idx) = msg.find(marker) {
            let tail = &msg[idx + marker.len()..];
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(parsed) = digits.parse() {
                return Some(parsed);
            }
        }
    }
    None
}

fn extract_line_number(msg: &str) -> Option<u32> {
    for pat in ["line ", "Line "] {
        if let Some(idx) = msg.find(pat) {
            let tail = &msg[idx + pat.len()..];
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(n) = digits.parse::<u32>()
                && n > 0
            {
                return Some(n);
            }
        }
    }
    None
}

fn byte_offset_to_line_col(text: &str, byte_offset: usize) -> (u32, u32) {
    let clamped = byte_offset.min(text.len());
    let mut line = 1u32;
    let mut col = 1u32;
    for (idx, b) in text.as_bytes().iter().enumerate() {
        if idx >= clamped {
            break;
        }
        if *b == b'\n' {
            line = line.saturating_add(1);
            col = 1;
        } else {
            col = col.saturating_add(1);
        }
    }
    (line, col)
}

/// Compiles a single Three.js ESSL stage with neutral coordinate conventions.
///
/// # Errors
/// Returns [`EsslDiagnostic`] mapped back to original chunk/line on any failure.
pub fn compile_essl_stage(
    program_name: &str,
    root_name: &str,
    source: &str,
    stage: ShaderStage,
    chunks: &ChunkTable,
    opts: &ProgramAssemblyOptions,
    limits: &DeviceLimits,
) -> Result<CompiledStage, EsslDiagnostic> {
    compile_essl_stage_with_conventions(
        program_name,
        root_name,
        source,
        stage,
        chunks,
        opts,
        &CoordinateConventionOptions::neutral(),
        limits,
    )
}

/// Compiles a single Three.js ESSL stage with explicit [`CoordinateConventionOptions`]
/// (`7k8.4`: clip-depth remap, `gl_FragCoord.y` flip, `dFdy` sign, base-instance, MRT, etc.).
///
/// # Errors
/// Returns [`EsslDiagnostic`] mapped back to original chunk/line on any failure.
#[allow(clippy::too_many_arguments)]
pub fn compile_essl_stage_with_conventions(
    program_name: &str,
    root_name: &str,
    source: &str,
    stage: ShaderStage,
    chunks: &ChunkTable,
    opts: &ProgramAssemblyOptions,
    conventions: &CoordinateConventionOptions,
    limits: &DeviceLimits,
) -> Result<CompiledStage, EsslDiagnostic> {
    let pre = assemble_three_program_stage(root_name, source, stage, chunks, opts)?;
    let bind_group = match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Fragment => 1,
        ShaderStage::Compute => 0,
    };
    let norm = normalize_essl_stage_with_conventions(
        &pre,
        stage,
        bind_group,
        &BTreeMap::new(),
        &BTreeSet::new(),
        conventions,
    )?;
    finalize_stage(program_name, stage, pre, norm, limits)
}

/// Compiles and cross-stage links a vertex + fragment Three.js ESSL program using
/// neutral coordinate conventions.
///
/// # Errors
/// Returns [`EsslDiagnostic`] mapped back to original chunk/line on any failure.
pub fn compile_essl_program(
    program_name: &str,
    vertex_source: &str,
    fragment_source: &str,
    chunks: &ChunkTable,
    opts: &ProgramAssemblyOptions,
    limits: &DeviceLimits,
) -> Result<CompiledProgram, EsslDiagnostic> {
    compile_essl_program_with_conventions(
        program_name,
        vertex_source,
        fragment_source,
        chunks,
        opts,
        &CoordinateConventionOptions::neutral(),
        limits,
    )
}

/// Compiles and cross-stage links a vertex + fragment Three.js ESSL program with explicit
/// [`CoordinateConventionOptions`], assigning identical deterministic `@location(N)` slots
/// across both stages and pruning unreferenced unmatched fragment varyings.
///
/// # Errors
/// Returns [`EsslDiagnostic`] mapped back to original chunk/line on any failure.
pub fn compile_essl_program_with_conventions(
    program_name: &str,
    vertex_source: &str,
    fragment_source: &str,
    chunks: &ChunkTable,
    opts: &ProgramAssemblyOptions,
    conventions: &CoordinateConventionOptions,
    limits: &DeviceLimits,
) -> Result<CompiledProgram, EsslDiagnostic> {
    let v_root = format!("{program_name}_vert");
    let f_root = format!("{program_name}_frag");

    let v_pre =
        assemble_three_program_stage(&v_root, vertex_source, ShaderStage::Vertex, chunks, opts)?;
    let f_pre = assemble_three_program_stage(
        &f_root,
        fragment_source,
        ShaderStage::Fragment,
        chunks,
        opts,
    )?;

    let v_initial = normalize_essl_stage_with_conventions(
        &v_pre,
        ShaderStage::Vertex,
        0,
        &BTreeMap::new(),
        &BTreeSet::new(),
        conventions,
    )?;
    let f_initial = normalize_essl_stage_with_conventions(
        &f_pre,
        ShaderStage::Fragment,
        1,
        &BTreeMap::new(),
        &BTreeSet::new(),
        conventions,
    )?;

    let link = cross_stage_link(&v_initial.interface, &f_initial.interface)?;
    let prune_set: BTreeSet<String> = link.pruned_unused_fragment_inputs.iter().cloned().collect();

    let v_norm = normalize_essl_stage_with_conventions(
        &v_pre,
        ShaderStage::Vertex,
        0,
        &link.location_map,
        &BTreeSet::new(),
        conventions,
    )?;
    let f_norm = normalize_essl_stage_with_conventions(
        &f_pre,
        ShaderStage::Fragment,
        1,
        &link.location_map,
        &prune_set,
        conventions,
    )?;

    let vertex = finalize_stage(program_name, ShaderStage::Vertex, v_pre, v_norm, limits)?;
    let fragment = finalize_stage(program_name, ShaderStage::Fragment, f_pre, f_norm, limits)?;

    Ok(CompiledProgram {
        name: program_name.to_string(),
        vertex,
        fragment,
        link,
    })
}

fn finalize_stage(
    program_name: &str,
    stage: ShaderStage,
    pre: PreprocessedShader,
    norm: NormalizedStage,
    limits: &DeviceLimits,
) -> Result<CompiledStage, EsslDiagnostic> {
    let mut warnings = pre.warnings.clone();
    warnings.extend(norm.warnings.iter().cloned());

    #[cfg(feature = "naga-glsl")]
    let (naga_path, wgsl, wgsl_validation) = {
        let translated =
            crate::naga_bridge::translate_glsl_to_wgsl(&norm.glsl450, stage).map_err(|err| {
                map_naga_error_to_diagnostic(err.phase, &err.message, &norm.glsl450, &norm.line_map)
            })?;
        let report = validate_wgsl_module(&translated.wgsl, limits).map_err(|err| {
            EsslDiagnostic::new("wgsl-validate", format!("{err:?}"), None, Vec::new())
        })?;
        (NagaPath::GlslIn, Some(translated.wgsl), Some(report))
    };

    #[cfg(not(feature = "naga-glsl"))]
    let (naga_path, wgsl, wgsl_validation) = {
        let _ = limits;
        let _ = validate_wgsl_module;
        (NagaPath::NormalizeOnly, None, None)
    };

    let event = PipelineStageEvent {
        program: program_name.to_string(),
        stage: stage_label(stage),
        naga_path,
        preprocessed_lines: pre.line_map.entries.len(),
        normalized_lines: norm.line_map.entries.len(),
        wgsl_bytes: wgsl.as_ref().map_or(0, String::len),
        included_chunk_count: pre.included_chunks.len(),
        warnings,
        applied_transforms: norm.applied_transforms.clone(),
    };

    Ok(CompiledStage {
        preprocessed: pre,
        normalized: norm,
        wgsl,
        wgsl_validation,
        event,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocessor_handles_macros_conditionals_includes_metadata_and_line_map() {
        let mut chunks = ChunkTable::new();
        chunks.insert(
            String::from("math_chunk"),
            String::from(
                "#define SCALE(a, b) ((a) * (b))\n\
                 #define MAKE_NAME(p, s) p ## _ ## s\n\
                 #define SELF_REF SELF_REF + 1\n\
                 float MAKE_NAME(gain, val) = SCALE(2.0, 1.0 + 3.0);\n",
            ),
        );
        let src = "\
#version 300 es
#extension GL_OES_standard_derivatives : enable
/* multi-line
   comment preserves lines */
#define LEVEL 0x02
#if defined ( LEVEL ) && (LEVEL + 1 == 3)
#include <math_chunk>
#elif LEVEL == 99
float dead_branch = 1.0;
#else
float dead_else = 1.0;
#endif
#undef LEVEL
#ifndef LEVEL
float after_undef = 1.0;
#endif
";
        let pre = preprocess_essl("test_root", src, &chunks, &BTreeMap::new()).unwrap();
        assert_eq!(pre.version.as_ref().map(|v| v.version), Some(300));
        assert_eq!(
            pre.version.as_ref().and_then(|v| v.profile.as_deref()),
            Some("es")
        );
        assert_eq!(pre.extensions.len(), 1);
        assert_eq!(pre.extensions[0].name, "GL_OES_standard_derivatives");
        assert_eq!(pre.extensions[0].behavior, "enable");
        assert_eq!(pre.included_chunks, alloc::vec![String::from("math_chunk")]);
        assert!(
            pre.source
                .contains("float gain_val = ((2.0) * (1.0 + 3.0));"),
            "{}",
            pre.source
        );
        assert!(!pre.source.contains("dead_branch"));
        assert!(!pre.source.contains("dead_else"));
        assert!(pre.source.contains("float after_undef = 1.0;"));

        // Verify exact chunk provenance + include stack for the line originating in math_chunk.
        let gain_line = pre
            .source
            .lines()
            .position(|l| l.contains("gain_val"))
            .unwrap()
            + 1;
        let entry = pre
            .line_map
            .lookup(u32::try_from(gain_line).unwrap())
            .unwrap();
        assert_eq!(entry.origin, SourceOrigin::new("math_chunk", 4));
        assert_eq!(
            entry.include_stack,
            alloc::vec![SourceOrigin::new("test_root", 7)]
        );
    }

    #[test]
    fn preprocessor_unrolls_pragma_loops_and_substitutes_light_nums() {
        let mut opts = ProgramAssemblyOptions {
            is_raw_shader: true,
            ..ProgramAssemblyOptions::default()
        };
        opts.light_nums.num_dir_lights = 3;
        opts.clipping_nums.num_clipping_planes = 2;
        let src = "\
float acc = 0.0;
#pragma unroll_loop_start
for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
    acc += float( UNROLLED_LOOP_INDEX );
}
#pragma unroll_loop_end
int planes = NUM_CLIPPING_PLANES;
";
        let pre = assemble_three_program_stage(
            "loop_test",
            src,
            ShaderStage::Fragment,
            &ChunkTable::new(),
            &opts,
        )
        .unwrap();
        assert!(pre.source.contains("acc += float( 0 );"), "{}", pre.source);
        assert!(pre.source.contains("acc += float( 1 );"), "{}", pre.source);
        assert!(pre.source.contains("acc += float( 2 );"), "{}", pre.source);
        assert!(!pre.source.contains("acc += float( 3 );"));
        assert!(pre.source.contains("int planes = 2;"));
    }

    #[test]
    fn preprocessor_rejects_circular_include_unknown_chunk_and_hash_error_with_origin() {
        let mut chunks = ChunkTable::new();
        chunks.insert(String::from("a"), String::from("#include <b>\n"));
        chunks.insert(String::from("b"), String::from("#include <a>\n"));
        let err = preprocess_essl("main", "#include <a>\n", &chunks, &BTreeMap::new()).unwrap_err();
        assert!(err.message.contains("circular #include <a>"), "{err}");
        assert_eq!(err.origin, Some(SourceOrigin::new("b", 1)));
        assert_eq!(err.include_stack.len(), 2);

        let missing =
            preprocess_essl("main", "\n#include <nope>\n", &chunks, &BTreeMap::new()).unwrap_err();
        assert!(
            missing.message.contains("unknown Three.js ShaderChunk"),
            "{missing}"
        );
        assert_eq!(missing.origin, Some(SourceOrigin::new("main", 2)));

        let mut broken = ChunkTable::new();
        broken.insert(
            String::from("bad_chunk"),
            String::from("float ok = 1.0;\n#error boom here\n"),
        );
        let herr = preprocess_essl(
            "root",
            "int x = 0;\nint y = 1;\n#include <bad_chunk>\n",
            &broken,
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert!(herr.message.contains("boom here"), "{herr}");
        assert_eq!(herr.origin, Some(SourceOrigin::new("bad_chunk", 2)));
        assert_eq!(
            herr.include_stack,
            alloc::vec![SourceOrigin::new("root", 3)]
        );
    }

    #[test]
    fn normalizer_splits_samplers_packs_bool_uniform_respects_shadows_and_links_varyings() {
        let vert = "\
precision highp float;
attribute vec3 position;
attribute vec2 uv;
uniform mat4 mvp;
uniform bool flipY;
varying vec2 vUv;
struct Local { float mvp; };
float helper(float mvp) { return mvp * 2.0; }
void main() {
    Local s = Local(1.0);
    float keep = s.mvp + helper(1.0);
    vUv = flipY ? vec2(uv.x, 1.0 - uv.y) : uv;
    gl_Position = mvp * vec4(position + vec3(keep * 0.0), 1.0);
}
";
        let frag = "\
precision mediump float;
uniform sampler2D tMap;
uniform float opacity;
varying vec2 vUv;
varying vec3 vUnusedNormal;
void main() {
    vec4 tex = texture2D(tMap, vUv);
    vec2 dx = dFdx(vUv);
    if (tex.a < 0.01) discard;
    float local_mod = mod(dx.x, 1.0);
    float local_at = atan(dx.y, dx.x + 1.0);
    float local_is = inversesqrt(abs(local_at) + 1.0);
    gl_FragColor = vec4(tex.rgb * local_is + vec3(local_mod * 0.0), opacity);
}
";
        let opts = ProgramAssemblyOptions {
            is_raw_shader: true,
            ..ProgramAssemblyOptions::default()
        };
        let compiled = compile_essl_program(
            "unit_textured",
            vert,
            frag,
            &ChunkTable::new(),
            &opts,
            &DeviceLimits::default_webgpu_limits(),
        )
        .unwrap();

        // Check bool -> uint lowering & struct/param shadow preservation.
        assert!(compiled.vertex.normalized.glsl450.contains("uint flipY;"));
        assert!(
            compiled
                .vertex
                .normalized
                .glsl450
                .contains("(f3d_u.flipY!=0u)")
        );
        assert!(compiled.vertex.normalized.glsl450.contains("s.mvp"));
        assert!(
            compiled
                .vertex
                .normalized
                .glsl450
                .contains("return mvp*2.0;")
        );
        assert!(
            compiled
                .vertex
                .normalized
                .glsl450
                .contains("f3d_u.mvp*vec4")
        );

        // Check sampler split & unused varying pruning & cross-stage location match.
        assert_eq!(compiled.fragment.normalized.interface.samplers.len(), 1);
        let smp = &compiled.fragment.normalized.interface.samplers[0];
        assert_eq!(smp.texture_binding, 1);
        assert_eq!(smp.sampler_binding, 2);
        assert_eq!(
            compiled.link.pruned_unused_fragment_inputs,
            alloc::vec![String::from("vUnusedNormal")]
        );
        assert_eq!(compiled.link.matched_varyings.len(), 1);
        assert_eq!(compiled.link.matched_varyings[0].0, "vUv");
        assert!(compiled.fragment.normalized.interface.precisions.len() == 1);
        assert!(
            compiled
                .fragment
                .normalized
                .interface
                .builtins
                .iter()
                .any(|b| b.name == "discard")
        );
        assert!(
            compiled
                .fragment
                .normalized
                .interface
                .builtins
                .iter()
                .any(|b| b.name == "dFdx")
        );

        #[cfg(feature = "naga-glsl")]
        {
            let v_wgsl = compiled.vertex.wgsl.as_deref().unwrap();
            let f_wgsl = compiled.fragment.wgsl.as_deref().unwrap();
            assert!(v_wgsl.contains("@vertex"), "{v_wgsl}");
            assert!(f_wgsl.contains("@fragment"), "{f_wgsl}");
            assert!(f_wgsl.contains("dpdx"), "{f_wgsl}");
            assert!(f_wgsl.contains("atan2"), "{f_wgsl}");
            assert!(f_wgsl.contains("inverseSqrt"), "{f_wgsl}");
            assert!(f_wgsl.contains("discard"), "{f_wgsl}");
            // GLSL mod(x, y) MUST NOT lower to WGSL truncating `%` (uses floor).
            assert!(f_wgsl.contains("floor"), "{f_wgsl}");
        }
    }

    #[test]
    fn cross_stage_link_rejects_type_mismatch_and_missing_referenced_varying() {
        let opts = ProgramAssemblyOptions {
            is_raw_shader: true,
            ..ProgramAssemblyOptions::default()
        };
        let v_mis = "varying vec2 vX; void main(){ vX = vec2(0.0); gl_Position = vec4(0.0); }";
        let f_mis = "varying vec3 vX; void main(){ gl_FragColor = vec4(vX, 1.0); }";
        let err = compile_essl_program(
            "mis",
            v_mis,
            f_mis,
            &ChunkTable::new(),
            &opts,
            &DeviceLimits::default_webgpu_limits(),
        )
        .unwrap_err();
        assert_eq!(err.phase, "link");
        assert!(err.message.contains("type mismatch"), "{err}");

        let v_miss = "void main(){ gl_Position = vec4(0.0); }";
        let f_miss =
            "varying vec2 vMissing; void main(){ gl_FragColor = vec4(vMissing, 0.0, 1.0); }";
        let err2 = compile_essl_program(
            "miss",
            v_miss,
            f_miss,
            &ChunkTable::new(),
            &opts,
            &DeviceLimits::default_webgpu_limits(),
        )
        .unwrap_err();
        assert_eq!(err2.phase, "link");
        assert!(err2.message.contains("vMissing"), "{err2}");
    }

    #[test]
    fn builtin_semantic_table_covers_plan_entries() {
        let joined: String = BUILTIN_SEMANTIC_TABLE
            .iter()
            .map(|n| n.glsl)
            .collect::<Vec<_>>()
            .join(" ");
        for key in [
            "mod(",
            "atan(",
            "inversesqrt(",
            "dFdx(",
            "pow(",
            "min(",
            "texture2D(",
            "gl_Position.z",
            "gl_FragCoord.y",
        ] {
            assert!(joined.contains(key), "missing semantic note for {key}");
        }
    }
}
