//! `f3d-shader`: Build-time WGSL dead-feature specialization, inter-stage
//! varying packing, material cache keying, and structural WGSL validation.
//!
//! Position in dependency direction: `f3d-core` <- `f3d-shader`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod essl;
pub mod material_key;
#[cfg(feature = "naga-glsl")]
pub mod naga_bridge;
pub mod specializer;
pub mod toon_node;
pub mod validator;

pub use essl::{
    AttributeNormalizationEntry, BUILTIN_SEMANTIC_TABLE, BuiltinSemanticNote, BuiltinUsage,
    ChunkTable, ClippingCounts, CompiledProgram, CompiledStage, CoordinateConventionOptions,
    CrossStageLinkReport, EsslDiagnostic, ExtensionDirective, FragCoordYPolicy,
    FrontFaceWindingPolicy, GlslVersion, LightCounts, LineMap, NagaPath, NormalizedStage,
    PipelineStageEvent, PointSpriteQuadOptions, PrecisionRecord, PreprocessedShader,
    ProgramAssemblyOptions, SAMPLER_FUNCTION_TABLE, STD140_WGSL_LAYOUT_TABLE, SamplerBinding,
    SamplerFunctionMapping, SourceCoordinateSystem, SourceOrigin, StageInterface, StageIoVar,
    Std140WgslRule, TextureFlipYPolicy, TransformEvent, UniformBlockLayout, UniformBlockVar,
    UniformFieldLayout, UniformVar, VERTEX_ATTRIBUTE_NORMALIZATION_TABLE, VersionDirective,
    WideLineRoute, assemble_three_program_stage, classify_line_route, compile_essl_program,
    compile_essl_program_with_conventions, compile_essl_stage, compile_essl_stage_with_conventions,
    compute_std140_layout, cross_stage_link, emit_point_sprite_quad_wgsl, extract_js_glsl_template,
    is_integer_io_type, is_integer_sampler_type, lookup_std140_rule, normalize_essl_stage,
    normalize_essl_stage_with_conventions, preprocess_essl,
};
pub use material_key::{
    MaterialFeatureFlags, PackedVarying, PackedVaryingLayout, ShaderError, VaryingKind,
    VaryingPacker,
};
#[cfg(feature = "naga-glsl")]
pub use naga_bridge::{NagaTranslateError, TranslatedWgsl, translate_glsl_to_wgsl};
pub use specializer::{
    SpecializedShader, emit_specialized_pbr_wgsl, fnv1a_64, ggx_dfg_approx,
    ggx_multiscatter_compensation, specialize_wgsl_template,
};
pub use toon_node::{
    NodeCoverageEntry, NodeLowerStatus, ToonGraphSpec, ToonLoweredProgram, ToonNodeKind, TypedIrOp,
    lower_mesh_toon_node_graph,
};
pub use validator::{
    BindingSlot, ShaderStage, ValidationReport, WorkgroupSize, validate_wgsl_module,
};
