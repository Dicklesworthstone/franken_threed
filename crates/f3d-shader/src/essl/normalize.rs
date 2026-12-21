//! Token- and declaration-AST-based ESSL 1.00 / 3.00 semantic normalizer producing
//! an explicit [`StageInterface`] and Vulkan-compatible GLSL 450 source for Naga.
//!
//! Avoids brittle regex substitutions: uses a real ESSL tokenizer, top-level declaration
//! parser, balanced-parenthesis function-call rewriter for combined samplers, and
//! scope-aware identifier substitution so struct `.fields`, local variables, and
//! function parameters are never rewritten into UBO accesses.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::validator::ShaderStage;

use super::EsslDiagnostic;
use super::conventions::{
    CoordinateConventionOptions, FragCoordYPolicy, SourceCoordinateSystem, TextureFlipYPolicy,
    TransformEvent, UniformBlockLayout, compute_std140_layout, is_integer_io_type,
    is_integer_sampler_type,
};
use super::preprocess::{LineMap, PreprocessedShader, SourceOrigin};

/// Explicit semantic note for a GLSL→WGSL builtin function or builtin variable mapping
/// (Plan §9.4; Bead `f3d-15a-early-shader-spike-7k8.1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BuiltinSemanticNote {
    /// GLSL / ESSL builtin name or construct.
    pub glsl: &'static str,
    /// WGSL equivalent expression or builtin.
    pub wgsl: &'static str,
    /// Critical semantic difference or invariance note.
    pub semantic_note: &'static str,
}

/// Complete builtin function & coordinate-system mapping table required by Plan §9.4 / 7k8.1.
pub const BUILTIN_SEMANTIC_TABLE: &[BuiltinSemanticNote] = &[
    BuiltinSemanticNote {
        glsl: "mod(x, y)",
        wgsl: "x - y * floor(x / y)",
        semantic_note: "GLSL mod uses floor (sign of y); WGSL `%` truncates toward zero (sign of x). Naga lowers GLSL mod to `x - y * floor(x / y)`.",
    },
    BuiltinSemanticNote {
        glsl: "atan(y, x)",
        wgsl: "atan2(y, x)",
        semantic_note: "2-argument GLSL atan maps to WGSL atan2; 1-argument atan(x) maps to WGSL atan(x).",
    },
    BuiltinSemanticNote {
        glsl: "inversesqrt(x)",
        wgsl: "inverseSqrt(x)",
        semantic_note: "Camel-case spelling change; undefined for x <= 0 in both languages.",
    },
    BuiltinSemanticNote {
        glsl: "dFdx(p) / dFdy(p) / fwidth(p)",
        wgsl: "dpdx(p) / dpdy(p) / fwidth(p)",
        semantic_note: "Fragment-only screen-space derivatives; sign of dpdy depends on Y-axis orientation handled by F3D-15a.4.",
    },
    BuiltinSemanticNote {
        glsl: "int(a / b) / (a % b)",
        wgsl: "a / b / a % b",
        semantic_note: "Both truncate toward zero for non-zero divisor; WGSL defines div-by-zero / INT_MIN / -1 without UB.",
    },
    BuiltinSemanticNote {
        glsl: "int(float_expr) / uint(float_expr)",
        wgsl: "i32(float_expr) / u32(float_expr)",
        semantic_note: "GLSL out-of-range float-to-int is undefined; WGSL saturates to representable range.",
    },
    BuiltinSemanticNote {
        glsl: "pow(x, y)",
        wgsl: "pow(x, y)",
        semantic_note: "Undefined when x < 0, or x == 0 && y <= 0, in both ESSL and WGSL.",
    },
    BuiltinSemanticNote {
        glsl: "min(a, b) / max(a, b)",
        wgsl: "min(a, b) / max(a, b)",
        semantic_note: "NaN propagation is unspecified in GLSL; WGSL returns the non-NaN operand when one is NaN.",
    },
    BuiltinSemanticNote {
        glsl: "texture2D(s, uv) / textureCube(s, d)",
        wgsl: "textureSample(tex, samp, coord)",
        semantic_note: "Combined GLSL sampler splits into distinct texture + sampler bindings.",
    },
    BuiltinSemanticNote {
        glsl: "gl_VertexID / gl_InstanceID",
        wgsl: "@builtin(vertex_index) / @builtin(instance_index)",
        semantic_note: "Normalized to Vulkan GLSL 450 gl_VertexIndex / gl_InstanceIndex (u32 in WGSL).",
    },
    BuiltinSemanticNote {
        glsl: "gl_Position.z",
        wgsl: "@builtin(position).z",
        semantic_note: "OpenGL clip Z is [-w, w]; WebGPU clip Z is [0, w] (converted in F3D-15a.4 / projection).",
    },
    BuiltinSemanticNote {
        glsl: "gl_FragCoord.y",
        wgsl: "@builtin(position).y",
        semantic_note: "OpenGL origin is bottom-left; WebGPU origin is top-left (flipped using target height in F3D-15a.4).",
    },
];

/// Captured `precision <qualifier> <type>;` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PrecisionRecord {
    /// `"highp"`, `"mediump"`, or `"lowp"`.
    pub qualifier: String,
    /// Target type (e.g. `"float"`, `"int"`, `"sampler2D"`).
    pub target_type: String,
    /// Original location.
    pub origin: SourceOrigin,
}

/// Vertex attribute, varying, or fragment output variable in [`StageInterface`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageIoVar {
    /// Variable identifier.
    pub name: String,
    /// GLSL type (e.g. `"vec3"`, `"vec2"`, `"mat4"`).
    pub ty: String,
    /// Optional interpolation qualifiers (e.g. `["flat"]`, `["centroid"]`).
    pub interpolation: Vec<String>,
    /// Array suffix if present (e.g. `"[2]"`).
    pub array_suffix: Option<String>,
    /// Explicit `layout(location = N)` from source, if authored.
    pub explicit_location: Option<u32>,
    /// Deterministic assigned location slot.
    pub assigned_location: u32,
    /// Whether this variable is synthesized (e.g. `pc_fragColor` for `gl_FragColor`).
    pub synthesized: bool,
    /// Whether this variable is referenced inside shader bodies after declaration.
    pub referenced: bool,
    /// Original declaration provenance.
    pub origin: SourceOrigin,
}

/// Non-opaque uniform variable packed into the stage's `F3dUniforms` std140 block.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UniformVar {
    /// Uniform identifier.
    pub name: String,
    /// Authored GLSL type (e.g. `"mat4"`, `"vec3"`, `"bool"`).
    pub glsl_type: String,
    /// Lowered std140 GLSL 450 field type (`"bool"` → `"uint"`).
    pub std140_type: String,
    /// Optional array suffix (e.g. `"[4]"`).
    pub array_suffix: Option<String>,
    /// `true` when originally `bool` and packed as `uint`.
    pub lowered_from_bool: bool,
    /// Original declaration provenance.
    pub origin: SourceOrigin,
}

/// Explicit split binding pair for a combined GLSL `sampler*` uniform.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplerBinding {
    /// Original GLSL combined sampler uniform name.
    pub name: String,
    /// Original GLSL combined sampler type (e.g. `"sampler2D"`, `"samplerCube"`).
    pub sampler_type: String,
    /// Vulkan GLSL 450 texture type (e.g. `"texture2D"`, `"textureCube"`).
    pub texture_type: String,
    /// Whether this is a comparison/shadow sampler (`samplerShadow`).
    pub is_shadow: bool,
    /// Whether this is a non-filterable integer sampler (`isampler*` / `usampler*`, `textureLoad` only).
    pub is_integer: bool,
    /// Assigned descriptor set (`@group`).
    pub group: u32,
    /// Assigned texture `@binding`.
    pub texture_binding: u32,
    /// Assigned sampler `@binding`.
    pub sampler_binding: u32,
    /// Generated texture identifier in GLSL 450.
    pub texture_ident: String,
    /// Generated sampler identifier in GLSL 450.
    pub sampler_ident: String,
    /// Original declaration provenance.
    pub origin: SourceOrigin,
}

/// Authored UBO `uniform BlockName { ... } instance;` preserved with explicit binding.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UniformBlockVar {
    /// Block type name.
    pub block_name: String,
    /// Optional instance identifier.
    pub instance_name: Option<String>,
    /// Assigned descriptor set (`@group`).
    pub group: u32,
    /// Assigned `@binding`.
    pub binding: u32,
    /// Original declaration provenance.
    pub origin: SourceOrigin,
}

/// Builtin variable or fragment operation detected in the stage.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BuiltinUsage {
    /// Authored builtin name (e.g. `"gl_Position"`, `"gl_FragColor"`, `"discard"`, `"dFdx"`).
    pub name: String,
    /// Normalized Vulkan GLSL 450 name, if renamed.
    pub normalized_as: String,
}

/// Complete explicit stage interface extracted by [`normalize_essl_stage`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageInterface {
    /// Pipeline stage.
    pub stage: ShaderStage,
    /// Assigned `@group` index for this stage's resources (`0` vertex, `1` fragment by default).
    pub bind_group: u32,
    /// Optional `@binding` used by the synthesized `F3dUniforms` std140 UBO (`None` if no bare uniforms).
    pub uniform_buffer_binding: Option<u32>,
    /// Stage input variables (`attribute` / `in`).
    pub inputs: Vec<StageIoVar>,
    /// Stage output variables (`varying` / `out` / synthesized `pc_fragColor`).
    pub outputs: Vec<StageIoVar>,
    /// Bare non-opaque uniforms packed into `F3dUniforms`.
    pub uniforms: Vec<UniformVar>,
    /// Deterministic `std140` byte layout for `F3dUniforms` (aligned with `f3d-core` / 05.2).
    pub uniform_layout: UniformBlockLayout,
    /// Split `(texture, sampler)` bindings for every combined `sampler*` uniform.
    pub samplers: Vec<SamplerBinding>,
    /// Authored `uniform Block { ... }` declarations.
    pub uniform_blocks: Vec<UniformBlockVar>,
    /// Detected `gl_*` builtins, derivatives, and `discard`.
    pub builtins: Vec<BuiltinUsage>,
    /// Recorded and stripped `precision` statements.
    pub precisions: Vec<PrecisionRecord>,
}

/// Result of [`normalize_essl_stage`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct NormalizedStage {
    /// Normalized Vulkan-compatible GLSL 450 source (`#version 450`).
    pub glsl450: String,
    /// Extracted explicit stage interface.
    pub interface: StageInterface,
    /// Line mapping from 1-based line in `glsl450` back to original chunk/line.
    pub line_map: LineMap,
    /// Non-fatal normalization warnings (e.g. pruned unused fragment varying).
    pub warnings: Vec<String>,
    /// Audit trail of coordinate-system & interface transformations evaluated on this stage (7k8.4).
    pub applied_transforms: Vec<TransformEvent>,
}

/// Result of matching vertex outputs against fragment inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossStageLinkReport {
    /// `(name, ty, shared_location)` matched between vertex outputs and fragment inputs.
    pub matched_varyings: Vec<(String, String, u32)>,
    /// Fragment inputs not emitted by vertex that were unreferenced and dropped.
    pub pruned_unused_fragment_inputs: Vec<String>,
    /// Assigned location overrides (`name -> location`) to re-emit deterministically.
    pub location_map: BTreeMap<String, u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TokKind {
    Ident,
    Number,
    Punct,
}

#[derive(Clone, Debug)]
struct Tok {
    kind: TokKind,
    text: String,
    /// 1-based line inside the preprocessed source.
    line: u32,
}

fn tokenize_glsl(src: &str) -> Vec<Tok> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut line: u32 = 1;
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            line = line.saturating_add(1);
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok {
                kind: TokKind::Ident,
                text: chars[start..i].iter().collect(),
                line,
            });
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit)) {
            let start = i;
            if c == '0' && matches!(chars.get(i + 1), Some('x' | 'X')) {
                i += 2;
                while i < chars.len() && chars[i].is_ascii_hexdigit() {
                    i += 1;
                }
            } else {
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                if matches!(chars.get(i), Some('e' | 'E')) {
                    i += 1;
                    if matches!(chars.get(i), Some('+' | '-')) {
                        i += 1;
                    }
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            while i < chars.len() && matches!(chars[i], 'f' | 'F' | 'u' | 'U' | 'l' | 'L') {
                i += 1;
            }
            out.push(Tok {
                kind: TokKind::Number,
                text: chars[start..i].iter().collect(),
                line,
            });
            continue;
        }
        // Multi-character operators (3-char and 2-char).
        let c2 = chars.get(i + 1).copied();
        let c3 = chars.get(i + 2).copied();
        let multi3 = match (c, c2, c3) {
            ('<', Some('<'), Some('=')) => Some("<<="),
            ('>', Some('>'), Some('=')) => Some(">>="),
            _ => None,
        };
        if let Some(op) = multi3 {
            out.push(Tok {
                kind: TokKind::Punct,
                text: op.to_string(),
                line,
            });
            i += 3;
            continue;
        }
        let multi2 = match (c, c2) {
            ('+', Some('+')) => Some("++"),
            ('-', Some('-')) => Some("--"),
            ('<', Some('<')) => Some("<<"),
            ('>', Some('>')) => Some(">>"),
            ('<', Some('=')) => Some("<="),
            ('>', Some('=')) => Some(">="),
            ('=', Some('=')) => Some("=="),
            ('!', Some('=')) => Some("!="),
            ('&', Some('&')) => Some("&&"),
            ('|', Some('|')) => Some("||"),
            ('^', Some('^')) => Some("^^"),
            ('+', Some('=')) => Some("+="),
            ('-', Some('=')) => Some("-="),
            ('*', Some('=')) => Some("*="),
            ('/', Some('=')) => Some("/="),
            ('%', Some('=')) => Some("%="),
            ('&', Some('=')) => Some("&="),
            ('|', Some('=')) => Some("|="),
            ('^', Some('=')) => Some("^="),
            _ => None,
        };
        if let Some(op) = multi2 {
            out.push(Tok {
                kind: TokKind::Punct,
                text: op.to_string(),
                line,
            });
            i += 2;
            continue;
        }
        out.push(Tok {
            kind: TokKind::Punct,
            text: c.to_string(),
            line,
        });
        i += 1;
    }
    out
}

fn is_precision_qual(s: &str) -> bool {
    matches!(s, "highp" | "mediump" | "lowp")
}

fn is_interp_qual(s: &str) -> bool {
    matches!(
        s,
        "flat" | "smooth" | "noperspective" | "centroid" | "sample" | "invariant"
    )
}

fn sampler_to_texture_type(s: &str) -> Option<(&'static str, bool)> {
    match s {
        "sampler2D" => Some(("texture2D", false)),
        "samplerCube" => Some(("textureCube", false)),
        "sampler3D" => Some(("texture3D", false)),
        "sampler2DArray" => Some(("texture2DArray", false)),
        "samplerCubeArray" => Some(("textureCubeArray", false)),
        "sampler2DShadow" => Some(("texture2D", true)),
        "samplerCubeShadow" => Some(("textureCube", true)),
        "sampler2DArrayShadow" => Some(("texture2DArray", true)),
        "isampler2D" => Some(("itexture2D", false)),
        "isampler3D" => Some(("itexture3D", false)),
        "isamplerCube" => Some(("itextureCube", false)),
        "isampler2DArray" => Some(("itexture2DArray", false)),
        "usampler2D" => Some(("utexture2D", false)),
        "usampler3D" => Some(("utexture3D", false)),
        "usamplerCube" => Some(("utextureCube", false)),
        "usampler2DArray" => Some(("utexture2DArray", false)),
        _ => None,
    }
}

fn parse_const_u32_literal(raw: &str) -> Option<u32> {
    let s = raw.trim().trim_end_matches(['u', 'U']);
    if s.is_empty() || s.starts_with('+') || s.starts_with('-') {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if s.len() > 1 && s.starts_with('0') {
        // GLSL ES 3.00 §4.1.3 octal integer literal (`010` == 8).
        u32::from_str_radix(&s[1..], 8).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

fn parse_const_array_len(suffix: Option<&str>) -> Option<u32> {
    let mut rest = suffix?.trim();
    if !rest.starts_with('[') {
        return None;
    }
    let mut total = 1u32;
    while !rest.is_empty() {
        let after_lb = rest.strip_prefix('[')?;
        let rb = after_lb.find(']')?;
        let n = parse_const_u32_literal(&after_lb[..rb])?;
        total = total.checked_mul(n)?;
        rest = after_lb[rb + 1..].trim();
    }
    Some(total)
}

fn count_array_dims(suffix: Option<&str>) -> usize {
    let Some(s) = suffix else {
        return 0;
    };
    s.bytes().filter(|&b| b == b'[').count()
}

fn unique_sampler_idents(samplers: &[SamplerBinding], base_suffix: &str) -> (String, String) {
    let mut tex = format!("f3d_tex_{base_suffix}");
    let mut smp = format!("f3d_smp_{base_suffix}");
    let mut disambig = 1u32;
    while samplers
        .iter()
        .any(|s| s.texture_ident == tex || s.sampler_ident == smp)
    {
        tex = format!("f3d_tex_{base_suffix}_d{disambig}");
        smp = format!("f3d_smp_{base_suffix}_d{disambig}");
        disambig = disambig.saturating_add(1);
    }
    (tex, smp)
}

fn matrix_input_columns(ty: &str) -> Option<(u32, &'static str)> {
    match ty {
        "mat4" | "mat4x4" => Some((4, "vec4")),
        "mat4x3" => Some((4, "vec3")),
        "mat4x2" => Some((4, "vec2")),
        "mat3" | "mat3x3" => Some((3, "vec3")),
        "mat3x4" => Some((3, "vec4")),
        "mat3x2" => Some((3, "vec2")),
        "mat2" | "mat2x2" => Some((2, "vec2")),
        "mat2x4" => Some((2, "vec4")),
        "mat2x3" => Some((2, "vec3")),
        _ => None,
    }
}

fn location_slots_for_type(ty: &str) -> u32 {
    matrix_input_columns(ty).map_or(1, |(cols, _)| cols)
}

fn location_slots_for_var(ty: &str, array_suffix: Option<&str>) -> u32 {
    let base = location_slots_for_type(ty);
    let len = parse_const_array_len(array_suffix).unwrap_or(1).max(1);
    base.saturating_mul(len)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UniformBoolKind {
    None,
    Scalar,
    Vec2,
    Vec3,
    Vec4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UniformAccessInfo {
    kind: UniformBoolKind,
    array_dims: usize,
    /// When a `< 16`-byte scalar or `vec2` uniform array is packed into a 16-byte `*vec4`
    /// slot for WGSL 1.0 uniform-buffer stride legality (matching `std140` 16B element stride),
    /// holds `"x"` (scalar) or `"xy"` (2-component vector).
    pad_swizzle: Option<&'static str>,
}

fn uniform_array_stride16_pad(base_std140_ty: &str) -> Option<(&'static str, &'static str)> {
    match base_std140_ty {
        "float" => Some(("vec4", "x")),
        "int" => Some(("ivec4", "x")),
        "uint" => Some(("uvec4", "x")),
        "vec2" => Some(("vec4", "xy")),
        "ivec2" => Some(("ivec4", "xy")),
        "uvec2" => Some(("uvec4", "xy")),
        _ => None,
    }
}

fn bool_uniform_lowering(ty: &str) -> Option<(&'static str, UniformBoolKind)> {
    match ty {
        "bool" => Some(("uint", UniformBoolKind::Scalar)),
        "bvec2" => Some(("uvec2", UniformBoolKind::Vec2)),
        "bvec3" => Some(("uvec3", UniformBoolKind::Vec3)),
        "bvec4" => Some(("uvec4", UniformBoolKind::Vec4)),
        _ => None,
    }
}

fn parse_layout_location(tokens: &[Tok], start: usize) -> Option<(Option<u32>, usize)> {
    if tokens.get(start)?.text != "layout" || tokens.get(start + 1)?.text != "(" {
        return None;
    }
    let mut i = start + 2;
    let mut depth = 1usize;
    let mut loc = None;
    while i < tokens.len() && depth > 0 {
        match tokens[i].text.as_str() {
            "(" => depth += 1,
            ")" => depth -= 1,
            "location" if depth == 1 => {
                if tokens.get(i + 1).is_some_and(|t| t.text == "=")
                    && let Some(num) = tokens.get(i + 2).and_then(|t| t.text.parse::<u32>().ok())
                {
                    loc = Some(num);
                }
            }
            _ => {}
        }
        i += 1;
    }
    if depth == 0 { Some((loc, i)) } else { None }
}

fn origin_of(pre: &PreprocessedShader, line: u32) -> (SourceOrigin, Vec<SourceOrigin>) {
    pre.line_map.lookup(line).map_or_else(
        || (SourceOrigin::new("<unknown>", line), Vec::new()),
        |e| (e.origin.clone(), e.include_stack.clone()),
    )
}

#[derive(Clone, Debug)]
struct BodyItem {
    tokens: Vec<Tok>,
    start_line: u32,
}

/// Normalizes a preprocessed ESSL 1.00 / 3.00 shader stage using
/// [`CoordinateConventionOptions::neutral`] (WGSL-required `flat` on integer varyings
/// and dead-function call-graph pruning, with no WebGL depth/Y rewrite).
///
/// # Errors
/// Returns [`EsslDiagnostic`] with mapped `SourceOrigin` on malformed top-level syntax.
pub fn normalize_essl_stage(
    pre: &PreprocessedShader,
    stage: ShaderStage,
    bind_group: u32,
    location_overrides: &BTreeMap<String, u32>,
    prune_inputs: &BTreeSet<String>,
) -> Result<NormalizedStage, EsslDiagnostic> {
    normalize_essl_stage_with_conventions(
        pre,
        stage,
        bind_group,
        location_overrides,
        prune_inputs,
        &CoordinateConventionOptions::neutral(),
    )
}

/// Normalizes a preprocessed ESSL 1.00 / 3.00 shader stage into explicit [`StageInterface`]
/// metadata and Vulkan-compatible GLSL 450 source (`#version 450`), applying explicit
/// coordinate-system and interface transforms controlled by `conventions` (Bead `7k8.4`).
///
/// Pass `location_overrides` (from [`cross_stage_link`]) to force matching vertex-out /
/// fragment-in `@location(N)` slots, and `prune_inputs` to drop unreferenced unmatched
/// fragment varyings.
///
/// # Errors
/// Returns [`EsslDiagnostic`] with mapped `SourceOrigin` on malformed top-level syntax or
/// unsupported non-constant `gl_FragData[idx]` indexing.
pub fn normalize_essl_stage_with_conventions(
    pre: &PreprocessedShader,
    stage: ShaderStage,
    bind_group: u32,
    location_overrides: &BTreeMap<String, u32>,
    prune_inputs: &BTreeSet<String>,
    conventions: &CoordinateConventionOptions,
) -> Result<NormalizedStage, EsslDiagnostic> {
    let tokens = tokenize_glsl(&pre.source);
    let mut inputs: Vec<StageIoVar> = Vec::new();
    let mut outputs: Vec<StageIoVar> = Vec::new();
    let mut uniforms: Vec<UniformVar> = Vec::new();
    let mut samplers: Vec<SamplerBinding> = Vec::new();
    let mut uniform_blocks: Vec<UniformBlockVar> = Vec::new();
    let mut precisions: Vec<PrecisionRecord> = Vec::new();
    let mut body_items: Vec<BodyItem> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut applied_transforms: Vec<TransformEvent> = Vec::new();

    // Reserve binding 0 for F3dUniforms when bare uniforms exist; assign others sequentially.
    let mut next_binding: u32 = 1;
    let mut raw_blocks: Vec<(UniformBlockVar, Option<String>, Vec<Tok>, u32)> = Vec::new();
    let mut sampler_arrays: BTreeMap<String, u32> = BTreeMap::new();

    let mut i = 0;
    while i < tokens.len() {
        let item_start = i;
        let start_line = tokens[i].line;

        // 1. Top-level `precision highp float;`
        if tokens[i].text == "precision" {
            let Some(qual) = tokens.get(i + 1) else {
                let (o, s) = origin_of(pre, start_line);
                return Err(EsslDiagnostic::new(
                    "normalize",
                    "incomplete precision statement",
                    Some(o),
                    s,
                ));
            };
            let Some(ty) = tokens.get(i + 2) else {
                let (o, s) = origin_of(pre, start_line);
                return Err(EsslDiagnostic::new(
                    "normalize",
                    "incomplete precision statement",
                    Some(o),
                    s,
                ));
            };
            let (origin, _) = origin_of(pre, start_line);
            precisions.push(PrecisionRecord {
                qualifier: qual.text.clone(),
                target_type: ty.text.clone(),
                origin,
            });
            i += 3;
            while i < tokens.len() && tokens[i].text != ";" {
                i += 1;
            }
            if i < tokens.len() {
                i += 1;
            }
            continue;
        }

        // 2. Peek optional layout(...), interpolation/precision qualifiers (in any valid GLSL order),
        //    followed by storage class.
        let mut cursor = i;
        let mut explicit_loc = None;
        let mut interp = Vec::new();
        while cursor < tokens.len() {
            if let Some((loc, after_layout)) = parse_layout_location(&tokens, cursor) {
                if loc.is_some() {
                    explicit_loc = loc;
                }
                cursor = after_layout;
                continue;
            }
            if is_interp_qual(&tokens[cursor].text) {
                interp.push(tokens[cursor].text.clone());
                cursor += 1;
                continue;
            }
            if is_precision_qual(&tokens[cursor].text) {
                cursor += 1;
                continue;
            }
            break;
        }

        let storage = tokens.get(cursor).map(|t| t.text.as_str());
        let is_io_or_uniform = matches!(
            storage,
            Some("attribute" | "varying" | "in" | "out" | "uniform")
        );

        if is_io_or_uniform {
            let storage_str = storage.unwrap_or("");
            cursor += 1;
            while cursor < tokens.len() && is_precision_qual(&tokens[cursor].text) {
                cursor += 1;
            }

            // Check `uniform BlockName { ... } instance?;`
            if storage_str == "uniform"
                && tokens.get(cursor).is_some_and(|t| t.kind == TokKind::Ident)
                && tokens.get(cursor + 1).is_some_and(|t| t.text == "{")
            {
                let block_name = tokens[cursor].text.clone();
                let brace_start = cursor + 1;
                let Some(brace_end) = find_matching(&tokens, brace_start, "{", "}") else {
                    let (o, s) = origin_of(pre, start_line);
                    return Err(EsslDiagnostic::new(
                        "normalize",
                        format!("unclosed uniform block `{block_name}`"),
                        Some(o),
                        s,
                    ));
                };
                let mut end = brace_end + 1;
                let mut instance_array = None;
                let instance_name = if tokens.get(end).is_some_and(|t| t.kind == TokKind::Ident) {
                    let n = tokens[end].text.clone();
                    end += 1;
                    let arr_start = end;
                    while tokens.get(end).is_some_and(|t| t.text == "[")
                        && let Some(rb) = find_matching(&tokens, end, "[", "]")
                    {
                        end = rb + 1;
                    }
                    if end > arr_start {
                        let suffix: String = tokens[arr_start..end]
                            .iter()
                            .map(|t| t.text.as_str())
                            .collect();
                        instance_array = Some(suffix);
                    }
                    Some(n)
                } else {
                    None
                };
                if tokens.get(end).is_some_and(|t| t.text == ";") {
                    end += 1;
                }
                let (origin, _) = origin_of(pre, start_line);
                let binding = next_binding;
                next_binding += 1;
                let blk = UniformBlockVar {
                    block_name,
                    instance_name,
                    group: bind_group,
                    binding,
                    origin,
                };
                let inner_toks = tokens[brace_start..=brace_end].to_vec();
                uniform_blocks.push(blk.clone());
                raw_blocks.push((blk, instance_array, inner_toks, start_line));
                i = end;
                continue;
            }

            // Standard single or comma-separated declaration ending at `;` (skip if function def).
            if let Some(semi) = find_top_semicolon(&tokens, cursor) {
                // Ensure no `{` before `;` (not a function or struct block).
                if !tokens[cursor..semi].iter().any(|t| t.text == "{")
                    && !tokens[cursor..semi].iter().any(|t| t.text == "(")
                    && cursor < semi
                {
                    let ty = tokens[cursor].text.clone();
                    let decl_slice = &tokens[cursor + 1..semi];
                    let declarators = split_declarators(decl_slice);
                    let (origin, _) = origin_of(pre, start_line);
                    for (name, array_suffix) in declarators {
                        if name.is_empty() {
                            continue;
                        }
                        if storage_str == "uniform" {
                            if let Some((tex_ty, is_shadow)) = sampler_to_texture_type(&ty) {
                                if let Some(ref arr_suf) = array_suffix {
                                    const MAX_SCALARIZED_SAMPLERS: u32 = 64;
                                    if count_array_dims(Some(arr_suf.as_str())) != 1 {
                                        let (o, s) = origin_of(pre, start_line);
                                        return Err(EsslDiagnostic::new(
                                            "normalize",
                                            format!(
                                                "multi-dimensional sampler array `{name}{arr_suf}` is not supported for WGSL core scalarization"
                                            ),
                                            Some(o),
                                            s,
                                        ));
                                    }
                                    let Some(arr_len) =
                                        parse_const_array_len(Some(arr_suf.as_str()))
                                            .filter(|&n| n >= 1 && n <= MAX_SCALARIZED_SAMPLERS)
                                    else {
                                        let (o, s) = origin_of(pre, start_line);
                                        return Err(EsslDiagnostic::new(
                                            "normalize",
                                            format!(
                                                "sampler array `{name}{arr_suf}` requires a constant size in 1..={MAX_SCALARIZED_SAMPLERS} for WGSL core scalarization"
                                            ),
                                            Some(o),
                                            s,
                                        ));
                                    };
                                    if !sampler_arrays.contains_key(&name) {
                                        sampler_arrays.insert(name.clone(), arr_len);
                                        for k in 0..arr_len {
                                            let elem_name = format!("{name}[{k}]");
                                            let (texture_ident, sampler_ident) =
                                                unique_sampler_idents(
                                                    &samplers,
                                                    &format!("{name}_{k}"),
                                                );
                                            let tb = next_binding;
                                            let sb = next_binding + 1;
                                            next_binding += 2;
                                            samplers.push(SamplerBinding {
                                                texture_ident,
                                                sampler_ident,
                                                name: elem_name,
                                                sampler_type: ty.clone(),
                                                texture_type: tex_ty.to_string(),
                                                is_shadow,
                                                is_integer: is_integer_sampler_type(&ty),
                                                group: bind_group,
                                                texture_binding: tb,
                                                sampler_binding: sb,
                                                origin: origin.clone(),
                                            });
                                        }
                                    }
                                } else if !samplers.iter().any(|s| s.name == name) {
                                    let (texture_ident, sampler_ident) =
                                        unique_sampler_idents(&samplers, &name);
                                    let tb = next_binding;
                                    let sb = next_binding + 1;
                                    next_binding += 2;
                                    samplers.push(SamplerBinding {
                                        texture_ident,
                                        sampler_ident,
                                        name,
                                        sampler_type: ty.clone(),
                                        texture_type: tex_ty.to_string(),
                                        is_shadow,
                                        is_integer: is_integer_sampler_type(&ty),
                                        group: bind_group,
                                        texture_binding: tb,
                                        sampler_binding: sb,
                                        origin: origin.clone(),
                                    });
                                }
                            } else if !uniforms.iter().any(|u| u.name == name) {
                                let lowered = bool_uniform_lowering(&ty);
                                let base_std = lowered.map_or(ty.as_str(), |(std_ty, _)| std_ty);
                                let std140_type = if array_suffix.is_some()
                                    && let Some((padded_ty, _)) =
                                        uniform_array_stride16_pad(base_std)
                                {
                                    String::from(padded_ty)
                                } else {
                                    String::from(base_std)
                                };
                                uniforms.push(UniformVar {
                                    name,
                                    glsl_type: ty.clone(),
                                    std140_type,
                                    array_suffix,
                                    lowered_from_bool: lowered.is_some(),
                                    origin: origin.clone(),
                                });
                            }
                        } else {
                            let is_input = match (stage, storage_str) {
                                (ShaderStage::Vertex, "attribute" | "in") => true,
                                (ShaderStage::Vertex, "varying" | "out") => false,
                                (ShaderStage::Fragment, "varying" | "in") => true,
                                (ShaderStage::Fragment, "out") => false,
                                (_, "in") => true,
                                _ => false,
                            };
                            let target = if is_input { &mut inputs } else { &mut outputs };
                            if !target.iter().any(|v| v.name == name) {
                                target.push(StageIoVar {
                                    name,
                                    ty: ty.clone(),
                                    interpolation: interp.clone(),
                                    array_suffix,
                                    explicit_location: explicit_loc,
                                    assigned_location: 0,
                                    synthesized: false,
                                    referenced: false,
                                    origin: origin.clone(),
                                });
                            }
                        }
                    }
                    i = semi + 1;
                    continue;
                }
            }
        }

        // 3. General top-level item (struct, const, global var, function prototype/definition).
        let end = consume_top_level_item(&tokens, item_start).ok_or_else(|| {
            let (o, s) = origin_of(pre, start_line);
            EsslDiagnostic::new(
                "normalize",
                "unclosed brace or missing `;` in top-level declaration",
                Some(o),
                s,
            )
        })?;
        body_items.push(BodyItem {
            tokens: tokens[item_start..end].to_vec(),
            start_line,
        });
        i = end;
    }

    // Optional dead-function call-graph pruning (BFS from `main` + non-function globals).
    if conventions.prune_unreachable_functions {
        let before = body_items.len();
        prune_unreachable_body_items(&mut body_items);
        let pruned = before.saturating_sub(body_items.len());
        applied_transforms.push(TransformEvent::new(
            "prune-unreachable-functions",
            pruned > 0,
            pruned,
            format!("pruned {pruned} unreachable top-level function definitions/prototypes via BFS from main"),
        ));
    }

    // Detect referenced identifiers & builtins across retained body items, excluding
    // function parameter declarations and parameter-shadowed reads so e.g. `float f(vec3 normal)`
    // does not falsely pull vertex attribute `normal` into StageInterface.
    let referenced_idents = collect_referenced_idents(&body_items);

    let mut builtins = Vec::new();
    let known_builtins = [
        ("gl_Position", "gl_Position"),
        ("gl_PointSize", "f3d_point_size"),
        ("gl_VertexID", "int(gl_VertexIndex)"),
        (
            "gl_InstanceID",
            if conventions.base_instance_emulation {
                "int(uint(gl_InstanceIndex) - f3d_u.f3d_base_instance)"
            } else {
                "int(gl_InstanceIndex)"
            },
        ),
        (
            "gl_FragCoord",
            if stage == ShaderStage::Fragment
                && conventions.frag_coord_y == FragCoordYPolicy::BottomLeftFlip
            {
                "vec4(gl_FragCoord.x, f3d_u.f3d_viewport_height - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w)"
            } else {
                "gl_FragCoord"
            },
        ),
        (
            "gl_FrontFacing",
            if stage == ShaderStage::Fragment && conventions.invert_front_facing {
                "!gl_FrontFacing"
            } else {
                "gl_FrontFacing"
            },
        ),
        ("gl_PointCoord", "gl_PointCoord"),
        ("gl_FragDepth", "gl_FragDepth"),
        ("gl_FragColor", "pc_fragColor"),
        ("gl_FragData", "pc_fragData_N"),
        ("gl_ClipDistance", "gl_ClipDistance"),
        ("discard", "discard"),
        ("dFdx", "dFdx"),
        (
            "dFdy",
            if stage == ShaderStage::Fragment && conventions.flip_dfdy_sign {
                "-dFdy"
            } else {
                "dFdy"
            },
        ),
        ("fwidth", "fwidth"),
    ];
    for (raw, norm) in known_builtins {
        if referenced_idents.contains(raw) {
            builtins.push(BuiltinUsage {
                name: raw.to_string(),
                normalized_as: norm.to_string(),
            });
        }
    }

    // Synthesize `layout(location = 0) out vec4 pc_fragColor;` if fragment uses `gl_FragColor`.
    let uses_frag_color =
        stage == ShaderStage::Fragment && referenced_idents.contains("gl_FragColor");
    if uses_frag_color && !outputs.iter().any(|o| o.name == "pc_fragColor") {
        outputs.push(StageIoVar {
            name: String::from("pc_fragColor"),
            ty: String::from("vec4"),
            interpolation: Vec::new(),
            array_suffix: None,
            explicit_location: Some(0),
            assigned_location: 0,
            synthesized: true,
            referenced: true,
            origin: SourceOrigin::new("<synthesized>", 1),
        });
    }

    // Synthesize `layout(location = N) out vec4 pc_fragData_N;` for ESSL 1.00 MRT `gl_FragData[N]`.
    let mut frag_data_slots = BTreeSet::new();
    if stage == ShaderStage::Fragment && referenced_idents.contains("gl_FragData") {
        collect_frag_data_slots(&body_items, pre, &mut frag_data_slots)?;
        for &slot in &frag_data_slots {
            let out_name = format!("pc_fragData_{slot}");
            if !outputs.iter().any(|o| o.name == out_name) {
                outputs.push(StageIoVar {
                    name: out_name,
                    ty: String::from("vec4"),
                    interpolation: Vec::new(),
                    array_suffix: None,
                    explicit_location: Some(slot),
                    assigned_location: slot,
                    synthesized: true,
                    referenced: true,
                    origin: SourceOrigin::new("<synthesized_mrt>", 1),
                });
            }
        }
    }
    if !frag_data_slots.is_empty() {
        applied_transforms.push(TransformEvent::new(
            "mrt-frag-data",
            true,
            frag_data_slots.len(),
            format!(
                "synthesized {} MRT fragment outputs for gl_FragData[n]",
                frag_data_slots.len()
            ),
        ));
    }

    // Mark referenced IO vars & prune explicitly requested unreferenced inputs (e.g. meshbasic vNormal).
    for v in &mut inputs {
        v.referenced = referenced_idents.contains(&v.name);
    }
    for v in &mut outputs {
        if !v.synthesized {
            v.referenced = referenced_idents.contains(&v.name);
        }
    }
    if !prune_inputs.is_empty() {
        inputs.retain(|v| {
            if prune_inputs.contains(&v.name) && !v.referenced {
                warnings.push(format!(
                    "pruned unreferenced unmatched {} input `{}`",
                    match stage {
                        ShaderStage::Vertex => "vertex",
                        ShaderStage::Fragment => "fragment",
                        ShaderStage::Compute => "compute",
                    },
                    v.name
                ));
                false
            } else {
                true
            }
        });
    }
    // Keep only referenced vertex attributes so standard Three.js prelude (`normal`, `uv`) does
    // not clutter shaders that only read `position`.
    if stage == ShaderStage::Vertex {
        inputs.retain(|v| v.referenced || v.explicit_location.is_some());
    }

    // WGSL strictly requires `@interpolate(flat)` on integer inter-stage varyings
    // (vertex outputs and fragment inputs, NOT vertex attributes or fragment color outputs).
    if conventions.auto_flat_integer_varyings {
        let mut flat_added = 0usize;
        let inter_stage = match stage {
            ShaderStage::Vertex => &mut outputs,
            ShaderStage::Fragment => &mut inputs,
            ShaderStage::Compute => &mut inputs,
        };
        for v in inter_stage.iter_mut() {
            if is_integer_io_type(&v.ty) && !v.interpolation.iter().any(|q| q == "flat") {
                v.interpolation.insert(0, String::from("flat"));
                flat_added += 1;
            }
        }
        if flat_added > 0 {
            applied_transforms.push(TransformEvent::new(
                "auto-flat-integer-varying",
                true,
                flat_added,
                format!(
                    "added required `flat` qualifier to {flat_added} integer inter-stage varying(s)"
                ),
            ));
        }
    }

    // Assign deterministic locations honoring explicit layout & cross-stage overrides.
    assign_locations(
        &mut inputs,
        if stage == ShaderStage::Fragment {
            Some(location_overrides)
        } else {
            None
        },
    );
    assign_locations(
        &mut outputs,
        if stage == ShaderStage::Vertex {
            Some(location_overrides)
        } else {
            None
        },
    );

    // Collect user-defined `struct <Name>` type names so local variable shadowing tracks
    // both built-in GLSL types and struct-typed locals.
    let struct_names: BTreeSet<String> = body_items
        .iter()
        .filter_map(|item| {
            if item.tokens.first().is_some_and(|t| t.text == "struct")
                && let Some(name_tok) = item.tokens.get(1)
                && name_tok.kind == TokKind::Ident
            {
                Some(name_tok.text.clone())
            } else {
                None
            }
        })
        .collect();

    // Only keep uniforms referenced in body (avoids dead standard prelude uniforms in WGSL)
    // unless `uniforms` would omit something needed; keep referenced bare uniforms and samplers.
    let mut used_sampler_elems = BTreeSet::new();
    if !sampler_arrays.is_empty() {
        collect_sampler_array_uses(
            &body_items,
            &sampler_arrays,
            &struct_names,
            pre,
            &mut used_sampler_elems,
        )?;
        if !used_sampler_elems.is_empty() {
            applied_transforms.push(TransformEvent::new(
                "scalarize-sampler-array",
                true,
                used_sampler_elems.len(),
                format!(
                    "scalarized {} constant-indexed sampler array element(s) into individual (texture, sampler) bindings",
                    used_sampler_elems.len()
                ),
            ));
        }
    }
    uniforms.retain(|u| referenced_idents.contains(&u.name));
    samplers
        .retain(|s| referenced_idents.contains(&s.name) || used_sampler_elems.contains(&s.name));

    // Synthesize convention helper uniforms only when the stage actually references the builtin.
    let flip_frag_coord_y = stage == ShaderStage::Fragment
        && conventions.frag_coord_y == FragCoordYPolicy::BottomLeftFlip
        && referenced_idents.contains("gl_FragCoord");
    if flip_frag_coord_y && !uniforms.iter().any(|u| u.name == "f3d_viewport_height") {
        uniforms.push(UniformVar {
            name: String::from("f3d_viewport_height"),
            glsl_type: String::from("float"),
            std140_type: String::from("float"),
            array_suffix: None,
            lowered_from_bool: false,
            origin: SourceOrigin::new("<synthesized_convention>", 1),
        });
    }

    let emulate_base_instance = stage == ShaderStage::Vertex
        && conventions.base_instance_emulation
        && referenced_idents.contains("gl_InstanceID");
    if emulate_base_instance && !uniforms.iter().any(|u| u.name == "f3d_base_instance") {
        uniforms.push(UniformVar {
            name: String::from("f3d_base_instance"),
            glsl_type: String::from("uint"),
            std140_type: String::from("uint"),
            array_suffix: None,
            lowered_from_bool: false,
            origin: SourceOrigin::new("<synthesized_convention>", 1),
        });
    }

    let uniform_layout = compute_std140_layout(&uniforms);
    let uniform_buffer_binding = if uniforms.is_empty() { None } else { Some(0) };
    // Re-pack sampler & block bindings tightly starting right after UBO (0 if no UBO, else 1).
    let mut tight_binding = if uniform_buffer_binding.is_some() {
        1
    } else {
        0
    };
    for s in &mut samplers {
        s.texture_binding = tight_binding;
        s.sampler_binding = tight_binding + 1;
        tight_binding += 2;
    }
    for (idx, b) in uniform_blocks.iter_mut().enumerate() {
        b.binding = tight_binding;
        if let Some((rb, _, _, _)) = raw_blocks.get_mut(idx) {
            rb.binding = tight_binding;
        }
        tight_binding += 1;
    }

    let mut padded_uniform_arrays = 0usize;
    let uniform_map: BTreeMap<String, UniformAccessInfo> = uniforms
        .iter()
        .map(|u| {
            let lowered = bool_uniform_lowering(&u.glsl_type);
            let kind = lowered.map_or(UniformBoolKind::None, |(_, k)| k);
            let base_std = lowered.map_or(u.glsl_type.as_str(), |(std_ty, _)| std_ty);
            let array_dims = count_array_dims(u.array_suffix.as_deref());
            let pad_swizzle = if array_dims > 0 {
                uniform_array_stride16_pad(base_std).map(|(_, sw)| sw)
            } else {
                None
            };
            if pad_swizzle.is_some() {
                padded_uniform_arrays += 1;
            }
            (
                u.name.clone(),
                UniformAccessInfo {
                    kind,
                    array_dims,
                    pad_swizzle,
                },
            )
        })
        .collect();
    if padded_uniform_arrays > 0 {
        applied_transforms.push(TransformEvent::new(
            "pad-uniform-array-stride-16",
            true,
            padded_uniform_arrays,
            format!(
                "packed {padded_uniform_arrays} sub-16B scalar/vec2 uniform array(s) into 16-byte *vec4 slots for WGSL 1.0 std140 stride legality"
            ),
        ));
    }
    let sampler_map: BTreeMap<String, SamplerBinding> = samplers
        .iter()
        .map(|s| (s.name.clone(), s.clone()))
        .collect();

    // WGSL forbids matrix types (e.g. Three.js `attribute mat4 instanceMatrix`) on vertex
    // `@location(N)` inputs (`NotIOShareableType`). Split each into consecutive `vecR` column
    // inputs at `assigned_location + 0..cols` and reconstruct `mat*(col0, col1, ...)` on read.
    let matrix_inputs: BTreeMap<String, (String, u32)> = if stage == ShaderStage::Vertex {
        inputs
            .iter()
            .filter(|v| v.array_suffix.is_none())
            .filter_map(|v| {
                matrix_input_columns(&v.ty).map(|(cols, _)| (v.name.clone(), (v.ty.clone(), cols)))
            })
            .collect()
    } else {
        BTreeMap::new()
    };
    if !matrix_inputs.is_empty() {
        applied_transforms.push(TransformEvent::new(
            "split-matrix-vertex-input",
            true,
            matrix_inputs.len(),
            format!(
                "split {} matrix vertex attribute(s) into consecutive vecN @location column inputs for WGSL IO compatibility",
                matrix_inputs.len()
            ),
        ));
    }

    // Collect user-defined functions with combined `sampler*` parameters so headers and call
    // sites split `(sampler2D s, ...)` into `(texture2D f3d_ptex_s, sampler f3d_psmp_s, ...)`.
    let sampler_param_fns = collect_sampler_param_fns(&body_items);

    // Pre-rewrite body items so we know exact transform site counts for the header & audit trail.
    let ctx = RewriteCtx {
        uniforms: &uniform_map,
        samplers: &sampler_map,
        matrix_inputs: &matrix_inputs,
        struct_names: &struct_names,
        sampler_param_fns: &sampler_param_fns,
        conventions,
        stage,
        flip_frag_coord_y,
        emulate_base_instance,
    };
    let mut counters = RewriteCounters::default();
    let mut early_items_rewritten: Vec<(Vec<Tok>, u32)> = Vec::new();
    let mut late_items_rewritten: Vec<(Vec<Tok>, u32)> = Vec::new();
    for item in &body_items {
        let is_early = item
            .tokens
            .first()
            .is_some_and(|t| t.text == "struct" || t.text == "const");
        let mut rewritten = rewrite_body_item(&item.tokens, &ctx, &mut counters);
        if !is_early
            && stage == ShaderStage::Vertex
            && extract_fn_def_name(&item.tokens).as_deref() == Some("main")
            && (conventions.should_remap_clip_z() || conventions.flip_clip_y)
        {
            inject_vertex_main_epilogue(
                &mut rewritten,
                conventions.should_remap_clip_z(),
                conventions.flip_clip_y,
                &mut counters,
            );
        }
        if is_early {
            early_items_rewritten.push((rewritten, item.start_line));
        } else {
            late_items_rewritten.push((rewritten, item.start_line));
        }
    }

    // Record coordinate/interface transform audit events.
    if stage == ShaderStage::Vertex {
        let z_detail = match (
            conventions.source_system,
            conventions.projection_already_adjusted,
        ) {
            (SourceCoordinateSystem::WebGL, false) => String::from(
                "applied gl_Position.z = gl_Position.z * 0.5 + gl_Position.w * 0.5 (WebGL [-w,w] -> WebGPU [0,w])",
            ),
            (SourceCoordinateSystem::WebGL, true) => String::from(
                "skipped: projection matrix already carries WebGPU [0,1] depth (07.8 single-conversion guard)",
            ),
            (SourceCoordinateSystem::WebGPU, _) => {
                String::from("skipped: source uses WebGPUCoordinateSystem [0,1]")
            }
        };
        applied_transforms.push(TransformEvent::new(
            "clip-depth-z-remap",
            counters.clip_z_sites > 0,
            counters.clip_z_sites,
            z_detail,
        ));
        if conventions.flip_clip_y {
            applied_transforms.push(TransformEvent::new(
                "flip-clip-y",
                counters.clip_y_sites > 0,
                counters.clip_y_sites,
                "applied gl_Position.y = -gl_Position.y for offscreen render target",
            ));
        }
        if emulate_base_instance {
            applied_transforms.push(TransformEvent::new(
                "base-instance-emulation",
                counters.instance_id_sites > 0,
                counters.instance_id_sites,
                "mapped gl_InstanceID -> int(uint(gl_InstanceIndex) - f3d_u.f3d_base_instance)",
            ));
        }
    }
    if stage == ShaderStage::Fragment {
        if referenced_idents.contains("gl_FragCoord") {
            applied_transforms.push(TransformEvent::new(
                "frag-coord-y-flip",
                counters.frag_coord_sites > 0,
                counters.frag_coord_sites,
                if flip_frag_coord_y {
                    "flipped gl_FragCoord.y via f3d_u.f3d_viewport_height - gl_FragCoord.y (bottom-left WebGL parity)"
                } else {
                    "preserved native WebGPU top-left gl_FragCoord.y"
                },
            ));
        }
        if counters.dfdy_sites > 0 {
            applied_transforms.push(TransformEvent::new(
                "dfdy-sign-flip",
                true,
                counters.dfdy_sites,
                "negated dFdy(x) -> (-dFdy(x)) for OpenGL bottom-up window Y derivative parity",
            ));
        }
        if counters.front_facing_sites > 0 {
            applied_transforms.push(TransformEvent::new(
                "invert-front-facing",
                true,
                counters.front_facing_sites,
                "inverted gl_FrontFacing -> (!gl_FrontFacing)",
            ));
        }
    }
    if counters.flip_v_sites > 0 {
        applied_transforms.push(TransformEvent::new(
            "texture-flip-v",
            true,
            counters.flip_v_sites,
            "flipped 2D texture sample V via f3d_flip_v(uv) = vec2(uv.x, 1.0 - uv.y)",
        ));
    }
    let total_isinf_isnan = counters.isinf_sites + counters.isnan_sites;
    if total_isinf_isnan > 0 {
        applied_transforms.push(TransformEvent::new(
            "polyfill-isinf-isnan",
            true,
            total_isinf_isnan,
            "polyfilled WGSL-unsupported isinf/isnan via IEEE-754 floatBitsToUint bitcast checks",
        ));
    }
    let total_texture_proj_sites = counters.texture_proj_sites + counters.texture_proj_flipv_sites;
    if total_texture_proj_sites > 0 {
        applied_transforms.push(TransformEvent::new(
            "texture-proj-explicit-divide",
            true,
            total_texture_proj_sites,
            if counters.texture_proj_flipv_sites > 0 {
                "lowered textureProj/texture2DProj to explicit perspective divide helper f3d_textureProj / f3d_textureProj_flipv"
            } else {
                "lowered textureProj/texture2DProj to explicit perspective divide helper f3d_textureProj"
            },
        ));
    }
    if counters.sampler_param_splits > 0 {
        applied_transforms.push(TransformEvent::new(
            "split-sampler-fn-params",
            true,
            counters.sampler_param_splits,
            "split combined sampler* function parameters & call sites into separate (texture*, sampler) pairs",
        ));
    }

    // Emit Vulkan GLSL 450 with 1:1 LineMap entries!
    let mut out_lines: Vec<String> = Vec::new();
    let mut out_map = LineMap::default();
    let push_syn =
        |lines: &mut Vec<String>, map: &mut LineMap, text: String, origin: SourceOrigin| {
            lines.push(text);
            map.push(origin, Vec::new());
        };

    push_syn(
        &mut out_lines,
        &mut out_map,
        String::from("#version 450"),
        SourceOrigin::new("<normalized>", 1),
    );

    // WGSL has no `@builtin(point_size)` (point-list is always 1x1 px); lower `gl_PointSize`
    // to a module-scope vertex sink with an explicit warning (use `emit_point_sprite_quad_wgsl` for >1px).
    if stage == ShaderStage::Vertex && referenced_idents.contains("gl_PointSize") {
        push_syn(
            &mut out_lines,
            &mut out_map,
            String::from("float f3d_point_size;"),
            SourceOrigin::new("<synthesized>", 1),
        );
        warnings.push(String::from(
            "gl_PointSize lowered to vertex sink `f3d_point_size` (WebGPU point-list is 1x1 px; expand via emit_point_sprite_quad_wgsl for >1px sprites)",
        ));
    }

    // Naga's GLSL frontend does not currently expose builtin `modf(x, out i)` (used by r186
    // `packing.glsl.js`); emit exact GLSL trunc-based overloads and rewrite calls to `f3d_modf`.
    if referenced_idents.contains("modf") {
        for ty in ["float", "vec2", "vec3", "vec4"] {
            push_syn(
                &mut out_lines,
                &mut out_map,
                format!(
                    "{ty} f3d_modf({ty} x, out {ty} i) {{ {ty} ip = trunc(x); i = ip; return x - ip; }}"
                ),
                SourceOrigin::new("<polyfill_modf>", 1),
            );
        }
    }

    // Single-evaluation V-flip helper whenever `TextureFlipYPolicy::FlipSampleV` rewrote a call
    // (covers uniform samplers, split helper sampler parameters, and `f3d_textureProj_flipv`).
    if counters.flip_v_sites > 0 {
        push_syn(
            &mut out_lines,
            &mut out_map,
            String::from("vec2 f3d_flip_v(vec2 uv) { return vec2(uv.x, 1.0 - uv.y); }"),
            SourceOrigin::new("<polyfill_flip_v>", 1),
        );
    }

    // WGSL 1.0 omits `isInf`/`isNan` (Naga 31 rejects `RelationalFunction::IsInf`/`IsNan` on WGSL emit).
    // Emit exact IEEE-754 `floatBitsToUint` bitcast overloads (immune to GPU fast-math) when called.
    if counters.isinf_sites > 0 {
        for helper in [
            "bool f3d_isinf(float x) { return (floatBitsToUint(x) & 0x7fffffffu) == 0x7f800000u; }",
            "bvec2 f3d_isinf(vec2 x) { return equal(floatBitsToUint(x) & uvec2(0x7fffffffu), uvec2(0x7f800000u)); }",
            "bvec3 f3d_isinf(vec3 x) { return equal(floatBitsToUint(x) & uvec3(0x7fffffffu), uvec3(0x7f800000u)); }",
            "bvec4 f3d_isinf(vec4 x) { return equal(floatBitsToUint(x) & uvec4(0x7fffffffu), uvec4(0x7f800000u)); }",
        ] {
            push_syn(
                &mut out_lines,
                &mut out_map,
                String::from(helper),
                SourceOrigin::new("<polyfill_isinf>", 1),
            );
        }
    }
    if counters.isnan_sites > 0 {
        for helper in [
            "bool f3d_isnan(float x) { return (floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u; }",
            "bvec2 f3d_isnan(vec2 x) { return greaterThan(floatBitsToUint(x) & uvec2(0x7fffffffu), uvec2(0x7f800000u)); }",
            "bvec3 f3d_isnan(vec3 x) { return greaterThan(floatBitsToUint(x) & uvec3(0x7fffffffu), uvec3(0x7f800000u)); }",
            "bvec4 f3d_isnan(vec4 x) { return greaterThan(floatBitsToUint(x) & uvec4(0x7fffffffu), uvec4(0x7f800000u)); }",
        ] {
            push_syn(
                &mut out_lines,
                &mut out_map,
                String::from(helper),
                SourceOrigin::new("<polyfill_isnan>", 1),
            );
        }
    }

    // Explicit perspective-divide overloads for `textureProj` / `texture2DProj` (WGSL lacks builtin).
    // Bias overloads are fragment-only in GLSL 450 / WGSL (`textureSampleBias`).
    if counters.texture_proj_sites > 0 {
        for (frag_only, helper) in [
            (
                false,
                "vec4 f3d_textureProj(texture2D t, sampler s, vec3 c) { return texture(sampler2D(t, s), c.xy / c.z); }",
            ),
            (
                false,
                "vec4 f3d_textureProj(texture2D t, sampler s, vec4 c) { return texture(sampler2D(t, s), c.xy / c.w); }",
            ),
            (
                true,
                "vec4 f3d_textureProj(texture2D t, sampler s, vec3 c, float b) { return texture(sampler2D(t, s), c.xy / c.z, b); }",
            ),
            (
                true,
                "vec4 f3d_textureProj(texture2D t, sampler s, vec4 c, float b) { return texture(sampler2D(t, s), c.xy / c.w, b); }",
            ),
            (
                false,
                "vec4 f3d_textureProj(texture3D t, sampler s, vec4 c) { return texture(sampler3D(t, s), c.xyz / c.w); }",
            ),
        ] {
            if frag_only && stage != ShaderStage::Fragment {
                continue;
            }
            push_syn(
                &mut out_lines,
                &mut out_map,
                String::from(helper),
                SourceOrigin::new("<polyfill_texture_proj>", 1),
            );
        }
    }
    if counters.texture_proj_flipv_sites > 0 {
        for (frag_only, helper) in [
            (
                false,
                "vec4 f3d_textureProj_flipv(texture2D t, sampler s, vec3 c) { return texture(sampler2D(t, s), f3d_flip_v(c.xy / c.z)); }",
            ),
            (
                false,
                "vec4 f3d_textureProj_flipv(texture2D t, sampler s, vec4 c) { return texture(sampler2D(t, s), f3d_flip_v(c.xy / c.w)); }",
            ),
            (
                true,
                "vec4 f3d_textureProj_flipv(texture2D t, sampler s, vec3 c, float b) { return texture(sampler2D(t, s), f3d_flip_v(c.xy / c.z), b); }",
            ),
            (
                true,
                "vec4 f3d_textureProj_flipv(texture2D t, sampler s, vec4 c, float b) { return texture(sampler2D(t, s), f3d_flip_v(c.xy / c.w), b); }",
            ),
        ] {
            if frag_only && stage != ShaderStage::Fragment {
                continue;
            }
            push_syn(
                &mut out_lines,
                &mut out_map,
                String::from(helper),
                SourceOrigin::new("<polyfill_texture_proj_flipv>", 1),
            );
        }
    }

    // Emit stage inputs. (WGSL forbids `@invariant` on `@location(N)` varyings; keep it in metadata.)
    for v in &inputs {
        let emitted_interp: Vec<&str> = v
            .interpolation
            .iter()
            .map(String::as_str)
            .filter(|q| *q != "invariant")
            .collect();
        if emitted_interp.len() < v.interpolation.len() {
            warnings.push(format!(
                "omitted GLSL `invariant` qualifier on @location input `{}` (WGSL restricts @invariant to @builtin(position))",
                v.name
            ));
        }
        let interp_str = if emitted_interp.is_empty() {
            String::new()
        } else {
            format!("{} ", emitted_interp.join(" "))
        };
        let arr = v.array_suffix.as_deref().unwrap_or("");
        if stage == ShaderStage::Vertex
            && v.array_suffix.is_none()
            && let Some((cols, col_ty)) = matrix_input_columns(&v.ty)
        {
            for c in 0..cols {
                push_syn(
                    &mut out_lines,
                    &mut out_map,
                    format!(
                        "layout(location = {}) {interp_str}in {col_ty} f3d_col_{}_{c};",
                        v.assigned_location.saturating_add(c),
                        v.name
                    ),
                    v.origin.clone(),
                );
            }
        } else {
            push_syn(
                &mut out_lines,
                &mut out_map,
                format!(
                    "layout(location = {}) {interp_str}in {} {}{arr};",
                    v.assigned_location, v.ty, v.name
                ),
                v.origin.clone(),
            );
        }
    }

    // Emit stage outputs.
    for v in &outputs {
        let emitted_interp: Vec<&str> = v
            .interpolation
            .iter()
            .map(String::as_str)
            .filter(|q| *q != "invariant")
            .collect();
        if emitted_interp.len() < v.interpolation.len() {
            warnings.push(format!(
                "omitted GLSL `invariant` qualifier on @location output `{}` (WGSL restricts @invariant to @builtin(position))",
                v.name
            ));
        }
        let interp_str = if emitted_interp.is_empty() {
            String::new()
        } else {
            format!("{} ", emitted_interp.join(" "))
        };
        let arr = v.array_suffix.as_deref().unwrap_or("");
        push_syn(
            &mut out_lines,
            &mut out_map,
            format!(
                "layout(location = {}) {interp_str}out {} {}{arr};",
                v.assigned_location, v.ty, v.name
            ),
            v.origin.clone(),
        );
    }

    // Emit struct definitions and compile-time `const` globals BEFORE F3dUniforms so UBO
    // fields using shader-declared structs (e.g. Three.js `DirectionalLight`) or const array
    // lengths resolve cleanly in GLSL 450.
    for (rewritten, start_line) in &early_items_rewritten {
        for (src_line, line_text) in group_tokens_by_line(rewritten, *start_line) {
            let (origin, stack) = origin_of(pre, src_line);
            out_lines.push(line_text);
            out_map.push(origin, stack);
        }
    }

    // Emit synthesized std140 UBO for bare non-opaque uniforms.
    if let Some(ubo_binding) = uniform_buffer_binding {
        push_syn(
            &mut out_lines,
            &mut out_map,
            format!(
                "layout(set = {bind_group}, binding = {ubo_binding}, std140) uniform F3dUniforms {{"
            ),
            SourceOrigin::new("<f3d_uniforms>", 1),
        );
        for u in &uniforms {
            let arr = u.array_suffix.as_deref().unwrap_or("");
            push_syn(
                &mut out_lines,
                &mut out_map,
                format!("    {} {}{arr};", u.std140_type, u.name),
                u.origin.clone(),
            );
        }
        push_syn(
            &mut out_lines,
            &mut out_map,
            String::from("} f3d_u;"),
            SourceOrigin::new("<f3d_uniforms>", 1),
        );
    }

    // Emit split texture + sampler bindings.
    for s in &samplers {
        push_syn(
            &mut out_lines,
            &mut out_map,
            format!(
                "layout(set = {}, binding = {}) uniform {} {};",
                s.group, s.texture_binding, s.texture_type, s.texture_ident
            ),
            s.origin.clone(),
        );
        let smp_kw = if s.is_shadow {
            "samplerShadow"
        } else {
            "sampler"
        };
        push_syn(
            &mut out_lines,
            &mut out_map,
            format!(
                "layout(set = {}, binding = {}) uniform {} {};",
                s.group, s.sampler_binding, smp_kw, s.sampler_ident
            ),
            s.origin.clone(),
        );
    }

    // Emit authored uniform blocks with explicit set/binding.
    for (blk, inst_arr, inner, start_line) in &raw_blocks {
        let (origin, stack) = origin_of(pre, *start_line);
        let body_text = render_tokens_preserving_precision_strip(inner);
        let inst = blk.instance_name.as_deref().map_or_else(String::new, |n| {
            format!(" {n}{}", inst_arr.as_deref().unwrap_or(""))
        });
        out_lines.push(format!(
            "layout(set = {}, binding = {}, std140) uniform {} {body_text}{inst};",
            blk.group, blk.binding, blk.block_name
        ));
        out_map.push(origin, stack);
    }

    // Emit remaining top-level body items (structs and consts were emitted above F3dUniforms),
    // keeping original line breaks so Naga spans map back to the original Three.js ShaderChunk & line!
    for (rewritten, start_line) in &late_items_rewritten {
        let grouped = group_tokens_by_line(rewritten, *start_line);
        for (src_line, line_text) in grouped {
            let (origin, stack) = origin_of(pre, src_line);
            out_lines.push(line_text);
            out_map.push(origin, stack);
        }
    }

    Ok(NormalizedStage {
        glsl450: out_lines.join("\n") + "\n",
        interface: StageInterface {
            stage,
            bind_group,
            uniform_buffer_binding,
            inputs,
            outputs,
            uniforms,
            uniform_layout,
            samplers,
            uniform_blocks,
            builtins,
            precisions,
        },
        line_map: out_map,
        warnings,
        applied_transforms,
    })
}

/// Links vertex outputs and fragment inputs by name, computing deterministic shared
/// `@location(N)` assignments and catching type mismatches or missing referenced outputs.
///
/// # Errors
/// Returns [`EsslDiagnostic`] when a referenced fragment input has no matching vertex
/// output or when matching vertex/fragment varyings have incompatible types.
pub fn cross_stage_link(
    vert: &StageInterface,
    frag: &StageInterface,
) -> Result<CrossStageLinkReport, EsslDiagnostic> {
    let mut matched = Vec::new();
    let mut pruned = Vec::new();
    let mut loc_map = BTreeMap::new();
    let mut used_slots = BTreeSet::new();

    let mut slot_owners: BTreeMap<u32, String> = BTreeMap::new();
    let reserve_explicit = |name: &str,
                            loc: u32,
                            width: u32,
                            origin: &SourceOrigin,
                            used: &mut BTreeSet<u32>,
                            owners: &mut BTreeMap<u32, String>|
     -> Result<(), EsslDiagnostic> {
        for s in 0..width {
            let slot = loc.saturating_add(s);
            if let Some(prev) = owners.get(&slot)
                && prev != name
            {
                return Err(EsslDiagnostic::new(
                    "link",
                    format!(
                        "explicit varying @location({slot}) collision between `{prev}` and `{name}`"
                    ),
                    Some(origin.clone()),
                    Vec::new(),
                ));
            }
            used.insert(slot);
            owners.insert(slot, name.to_string());
        }
        Ok(())
    };

    // Reserve explicit vertex locations first (accounting for matrix and array slot widths).
    for vo in &vert.outputs {
        if let Some(loc) = vo.explicit_location {
            let width = location_slots_for_var(&vo.ty, vo.array_suffix.as_deref());
            reserve_explicit(
                &vo.name,
                loc,
                width,
                &vo.origin,
                &mut used_slots,
                &mut slot_owners,
            )?;
            loc_map.insert(vo.name.clone(), loc);
        }
    }

    let vert_map: BTreeMap<&str, &StageIoVar> =
        vert.outputs.iter().map(|v| (v.name.as_str(), v)).collect();

    // Also validate types/explicit mismatches and reserve fragment-only explicit locations
    // BEFORE auto-allocating slots so an earlier unannotated varying never steals a later
    // fragment input's explicit `@location(N)`.
    for fi in &frag.inputs {
        if let Some(vo) = vert_map.get(fi.name.as_str()) {
            if vo.ty != fi.ty || vo.array_suffix != fi.array_suffix {
                let v_arr = vo.array_suffix.as_deref().unwrap_or("");
                let f_arr = fi.array_suffix.as_deref().unwrap_or("");
                return Err(EsslDiagnostic::new(
                    "link",
                    format!(
                        "varying `{}` type mismatch: vertex emits `{}{v_arr}` ({}:{}), fragment reads `{}{f_arr}` ({}:{})",
                        fi.name,
                        vo.ty,
                        vo.origin.chunk,
                        vo.origin.line,
                        fi.ty,
                        fi.origin.chunk,
                        fi.origin.line
                    ),
                    Some(fi.origin.clone()),
                    Vec::new(),
                ));
            }
            if let (Some(vl), Some(fl)) = (vo.explicit_location, fi.explicit_location)
                && vl != fl
            {
                return Err(EsslDiagnostic::new(
                    "link",
                    format!(
                        "varying `{}` explicit location mismatch: vertex uses location = {vl} ({}:{}), fragment uses location = {fl} ({}:{})",
                        fi.name, vo.origin.chunk, vo.origin.line, fi.origin.chunk, fi.origin.line
                    ),
                    Some(fi.origin.clone()),
                    Vec::new(),
                ));
            }
            if !loc_map.contains_key(&fi.name)
                && let Some(fl) = fi.explicit_location
            {
                let width = location_slots_for_var(&fi.ty, fi.array_suffix.as_deref());
                reserve_explicit(
                    &fi.name,
                    fl,
                    width,
                    &fi.origin,
                    &mut used_slots,
                    &mut slot_owners,
                )?;
                loc_map.insert(fi.name.clone(), fl);
            }
        }
    }

    let alloc_slot = |ty: &str, arr: Option<&str>, used: &mut BTreeSet<u32>| -> u32 {
        let width = location_slots_for_var(ty, arr);
        let mut candidate = 0u32;
        loop {
            if (0..width).all(|s| !used.contains(&candidate.saturating_add(s))) {
                for s in 0..width {
                    used.insert(candidate.saturating_add(s));
                }
                return candidate;
            }
            candidate = candidate.saturating_add(1);
        }
    };

    for fi in &frag.inputs {
        if vert_map.contains_key(fi.name.as_str()) {
            let loc = if let Some(&existing) = loc_map.get(&fi.name) {
                existing
            } else {
                let l = alloc_slot(&fi.ty, fi.array_suffix.as_deref(), &mut used_slots);
                loc_map.insert(fi.name.clone(), l);
                l
            };
            matched.push((fi.name.clone(), fi.ty.clone(), loc));
        } else if !fi.referenced {
            pruned.push(fi.name.clone());
        } else {
            return Err(EsslDiagnostic::new(
                "link",
                format!(
                    "fragment input `{}` (`{}`) is referenced but has no matching vertex output",
                    fi.name, fi.ty
                ),
                Some(fi.origin.clone()),
                Vec::new(),
            ));
        }
    }

    // Assign any unmatched vertex outputs too so vertex IR remains collision-free.
    for vo in &vert.outputs {
        if !loc_map.contains_key(&vo.name) {
            let l = alloc_slot(&vo.ty, vo.array_suffix.as_deref(), &mut used_slots);
            loc_map.insert(vo.name.clone(), l);
        }
    }

    Ok(CrossStageLinkReport {
        matched_varyings: matched,
        pruned_unused_fragment_inputs: pruned,
        location_map: loc_map,
    })
}

fn assign_locations(vars: &mut [StageIoVar], overrides: Option<&BTreeMap<String, u32>>) {
    let mut used = BTreeSet::new();
    for v in vars.iter_mut() {
        let width = location_slots_for_var(&v.ty, v.array_suffix.as_deref());
        if let Some(ov) = overrides.and_then(|m| m.get(&v.name).copied()) {
            v.assigned_location = ov;
            for s in 0..width {
                used.insert(ov.saturating_add(s));
            }
        } else if let Some(exp) = v.explicit_location {
            v.assigned_location = exp;
            for s in 0..width {
                used.insert(exp.saturating_add(s));
            }
        }
    }
    for v in vars.iter_mut() {
        if overrides.is_some_and(|m| m.contains_key(&v.name)) || v.explicit_location.is_some() {
            continue;
        }
        let width = location_slots_for_var(&v.ty, v.array_suffix.as_deref());
        let mut candidate = 0u32;
        while !(0..width).all(|s| !used.contains(&candidate.saturating_add(s))) {
            candidate = candidate.saturating_add(1);
        }
        for s in 0..width {
            used.insert(candidate.saturating_add(s));
        }
        v.assigned_location = candidate;
    }
}

fn find_matching(tokens: &[Tok], open_idx: usize, open: &str, close: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (i, t) in tokens.iter().enumerate().skip(open_idx) {
        if t.text == open {
            depth += 1;
        } else if t.text == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn find_top_semicolon(tokens: &[Tok], start: usize) -> Option<usize> {
    let mut p = 0usize;
    let mut b = 0usize;
    for (i, t) in tokens.iter().enumerate().skip(start) {
        match t.text.as_str() {
            "(" => p += 1,
            ")" => p = p.saturating_sub(1),
            "[" => b += 1,
            "]" => b = b.saturating_sub(1),
            ";" if p == 0 && b == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn consume_top_level_item(tokens: &[Tok], start: usize) -> Option<usize> {
    let mut i = start;
    let mut paren = 0usize;
    while i < tokens.len() {
        match tokens[i].text.as_str() {
            "(" => {
                paren += 1;
                i += 1;
            }
            ")" => {
                paren = paren.saturating_sub(1);
                i += 1;
            }
            "{" if paren == 0 => {
                let end = find_matching(tokens, i, "{", "}")?;
                i = end + 1;
                // Function definition terminates right after `}`; `struct S { ... };` terminates at `;`.
                if tokens.get(start).is_some_and(|t| t.text == "struct") {
                    while i < tokens.len() && tokens[i].text != ";" {
                        i += 1;
                    }
                    if i < tokens.len() {
                        i += 1;
                    }
                }
                return Some(i);
            }
            ";" if paren == 0 => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn split_declarators(slice: &[Tok]) -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    let mut cur: Vec<&Tok> = Vec::new();
    let mut bracket = 0usize;
    for t in slice {
        match t.text.as_str() {
            "[" => {
                bracket += 1;
                cur.push(t);
            }
            "]" => {
                bracket = bracket.saturating_sub(1);
                cur.push(t);
            }
            "," if bracket == 0 => {
                if let Some(d) = parse_single_declarator(&cur) {
                    out.push(d);
                }
                cur.clear();
            }
            _ => cur.push(t),
        }
    }
    if let Some(d) = parse_single_declarator(&cur) {
        out.push(d);
    }
    out
}

fn parse_single_declarator(toks: &[&Tok]) -> Option<(String, Option<String>)> {
    let first = toks.first()?;
    if first.kind != TokKind::Ident {
        return None;
    }
    let name = first.text.clone();
    if toks.len() == 1 {
        return Some((name, None));
    }
    if toks.get(1).is_some_and(|t| t.text == "[") {
        let suffix: String = toks[1..].iter().map(|t| t.text.as_str()).collect();
        return Some((name, Some(suffix)));
    }
    Some((name, None))
}

fn render_tokens_preserving_precision_strip(tokens: &[Tok]) -> String {
    let mut out = String::new();
    let mut prev_word = false;
    for t in tokens {
        if t.kind == TokKind::Ident && is_precision_qual(&t.text) {
            continue;
        }
        let cur_word = matches!(t.kind, TokKind::Ident | TokKind::Number);
        if prev_word && cur_word {
            out.push(' ');
        }
        out.push_str(&t.text);
        prev_word = cur_word;
    }
    out
}

/// Collects function parameter names from a function header `ret fn(type a, in vec3 b) { ... }`.
fn collect_function_param_names(tokens: &[Tok]) -> BTreeSet<String> {
    let mut params = BTreeSet::new();
    let Some(lp) = tokens.iter().position(|t| t.text == "(") else {
        return params;
    };
    let Some(rp) = find_matching(tokens, lp, "(", ")") else {
        return params;
    };
    // Only treat as function definition if `{` follows `)`.
    if !tokens.get(rp + 1).is_some_and(|t| t.text == "{") {
        return params;
    }
    let slice = &tokens[lp + 1..rp];
    if slice.is_empty() || (slice.len() == 1 && slice[0].text == "void") {
        return params;
    }
    for part in slice.split(|t| t.text == ",") {
        // Last identifier before any `[` is the parameter name.
        let before_bracket = part
            .iter()
            .take_while(|t| t.text != "[")
            .collect::<Vec<_>>();
        if before_bracket.len() >= 2
            && let Some(last) = before_bracket.last()
            && last.kind == TokKind::Ident
        {
            params.insert(last.text.clone());
        }
    }
    params
}

fn is_glsl_type_keyword(s: &str) -> bool {
    matches!(
        s,
        "float"
            | "int"
            | "uint"
            | "bool"
            | "double"
            | "vec2"
            | "vec3"
            | "vec4"
            | "ivec2"
            | "ivec3"
            | "ivec4"
            | "uvec2"
            | "uvec3"
            | "uvec4"
            | "bvec2"
            | "bvec3"
            | "bvec4"
            | "mat2"
            | "mat3"
            | "mat4"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x3"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "mat4x4"
    )
}

struct RewriteCtx<'a> {
    uniforms: &'a BTreeMap<String, UniformAccessInfo>,
    samplers: &'a BTreeMap<String, SamplerBinding>,
    matrix_inputs: &'a BTreeMap<String, (String, u32)>,
    struct_names: &'a BTreeSet<String>,
    sampler_param_fns: &'a BTreeMap<String, BTreeSet<usize>>,
    conventions: &'a CoordinateConventionOptions,
    stage: ShaderStage,
    flip_frag_coord_y: bool,
    emulate_base_instance: bool,
}

#[derive(Default)]
struct RewriteCounters {
    clip_z_sites: usize,
    clip_y_sites: usize,
    frag_coord_sites: usize,
    dfdy_sites: usize,
    front_facing_sites: usize,
    instance_id_sites: usize,
    flip_v_sites: usize,
    texture_proj_sites: usize,
    texture_proj_flipv_sites: usize,
    sampler_param_splits: usize,
    isinf_sites: usize,
    isnan_sites: usize,
}

/// Scans top-level function definitions and prototypes for combined `sampler*` parameters,
/// recording `fn_name -> {0-based param indices}` so call sites split `(s)` -> `(tex, smp)`.
fn collect_sampler_param_fns(body_items: &[BodyItem]) -> BTreeMap<String, BTreeSet<usize>> {
    let mut map: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for item in body_items {
        let Some(fname) =
            extract_fn_def_name(&item.tokens).or_else(|| extract_fn_proto_name(&item.tokens))
        else {
            continue;
        };
        let Some(lp) = item.tokens.iter().position(|t| t.text == "(") else {
            continue;
        };
        let Some(rp) = find_matching(&item.tokens, lp, "(", ")") else {
            continue;
        };
        let slice = &item.tokens[lp + 1..rp];
        if slice.is_empty() || (slice.len() == 1 && slice[0].text == "void") {
            continue;
        }
        for (pidx, part) in slice.split(|t| t.text == ",").enumerate() {
            if part
                .iter()
                .any(|t| t.kind == TokKind::Ident && sampler_to_texture_type(&t.text).is_some())
            {
                map.entry(fname.clone()).or_default().insert(pidx);
            }
        }
    }
    map
}

fn parse_sampler_fn_params(tokens: &[Tok]) -> BTreeMap<String, SamplerBinding> {
    let mut out = BTreeMap::new();
    let Some(lp) = tokens.iter().position(|t| t.text == "(") else {
        return out;
    };
    let Some(rp) = find_matching(tokens, lp, "(", ")") else {
        return out;
    };
    if !tokens
        .get(rp + 1)
        .is_some_and(|t| t.text == "{" || t.text == ";")
    {
        return out;
    }
    for part in tokens[lp + 1..rp].split(|t| t.text == ",") {
        if let Some(ty_pos) = part
            .iter()
            .position(|t| t.kind == TokKind::Ident && sampler_to_texture_type(&t.text).is_some())
            && let Some(name_tok) = part[ty_pos + 1..]
                .iter()
                .find(|t| !(t.kind == TokKind::Ident && is_precision_qual(&t.text)))
            && name_tok.kind == TokKind::Ident
            && let Some((tex_ty, is_shadow)) = sampler_to_texture_type(&part[ty_pos].text)
        {
            let name = name_tok.text.clone();
            out.insert(
                name.clone(),
                SamplerBinding {
                    texture_ident: format!("f3d_ptex_{name}"),
                    sampler_ident: format!("f3d_psmp_{name}"),
                    sampler_type: part[ty_pos].text.clone(),
                    texture_type: tex_ty.to_string(),
                    is_shadow,
                    is_integer: is_integer_sampler_type(&part[ty_pos].text),
                    group: 0,
                    texture_binding: 0,
                    sampler_binding: 0,
                    origin: SourceOrigin::new("<fn_param>", name_tok.line),
                    name,
                },
            );
        }
    }
    out
}

fn resolve_sampler<'a>(
    name: &str,
    ctx: &'a RewriteCtx<'a>,
    param_samplers: &'a BTreeMap<String, SamplerBinding>,
    scopes: &[BTreeSet<String>],
) -> Option<&'a SamplerBinding> {
    if let Some(ps) = param_samplers.get(name) {
        // Only shadowed if an inner local block (index >= 1) redeclares the same name.
        if !scopes.iter().skip(1).any(|s| s.contains(name)) {
            return Some(ps);
        }
        return None;
    }
    if !scopes.iter().any(|s| s.contains(name)) {
        return ctx.samplers.get(name);
    }
    None
}

fn resolve_sampler_arg<'a>(
    arg: &[Tok],
    ctx: &'a RewriteCtx<'a>,
    param_samplers: &'a BTreeMap<String, SamplerBinding>,
    scopes: &[BTreeSet<String>],
) -> Option<&'a SamplerBinding> {
    if arg.len() == 1 && arg[0].kind == TokKind::Ident {
        return resolve_sampler(&arg[0].text, ctx, param_samplers, scopes);
    }
    if arg.len() == 4
        && arg[0].kind == TokKind::Ident
        && arg[1].text == "["
        && arg[3].text == "]"
        && !scopes.iter().any(|s| s.contains(&arg[0].text))
        && let Some(idx) = parse_const_u32_literal(&arg[2].text)
    {
        return ctx.samplers.get(&format!("{}[{idx}]", arg[0].text));
    }
    None
}

fn is_local_decl_type_start(tokens: &[Tok], i: usize, struct_names: &BTreeSet<String>) -> bool {
    let tok = &tokens[i];
    tok.kind == TokKind::Ident
        && (is_glsl_type_keyword(&tok.text) || struct_names.contains(&tok.text))
        && !(i > 0 && matches!(tokens[i - 1].text.as_str(), "." | "struct"))
        && tokens.get(i + 1).is_some_and(|t| t.kind == TokKind::Ident)
        && tokens
            .get(i + 2)
            .is_some_and(|t| matches!(t.text.as_str(), "=" | ";" | "," | "["))
}

fn scan_sampler_array_expr(
    toks: &[Tok],
    sampler_arrays: &BTreeMap<String, u32>,
    scopes: &[BTreeSet<String>],
    pre: &PreprocessedShader,
    used: &mut BTreeSet<String>,
) -> Result<(), EsslDiagnostic> {
    let mut i = 0usize;
    while i < toks.len() {
        if toks[i].kind == TokKind::Ident
            && !(i > 0 && toks[i - 1].text == ".")
            && !toks.get(i + 1).is_some_and(|t| t.text == "(")
            && !scopes.iter().any(|s| s.contains(&toks[i].text))
            && let Some(&arr_len) = sampler_arrays.get(&toks[i].text)
        {
            if toks.get(i + 1).is_some_and(|t| t.text == "[")
                && let Some(idx_tok) = toks.get(i + 2)
                && let Some(idx) = parse_const_u32_literal(&idx_tok.text)
                && toks.get(i + 3).is_some_and(|t| t.text == "]")
            {
                if idx >= arr_len {
                    let (o, s) = origin_of(pre, toks[i].line);
                    return Err(EsslDiagnostic::new(
                        "normalize",
                        format!(
                            "sampler array `{}` index {idx} out of bounds (len {arr_len})",
                            toks[i].text
                        ),
                        Some(o),
                        s,
                    ));
                }
                used.insert(format!("{}[{idx}]", toks[i].text));
                i += 4;
                continue;
            }
            let (o, s) = origin_of(pre, toks[i].line);
            return Err(EsslDiagnostic::new(
                "normalize",
                format!(
                    "sampler array `{}` requires a constant integer literal index (e.g. {}[0]) for WGSL core compatibility (unroll via #pragma unroll_loop)",
                    toks[i].text, toks[i].text
                ),
                Some(o),
                s,
            ));
        }
        i += 1;
    }
    Ok(())
}

fn collect_sampler_array_uses(
    body_items: &[BodyItem],
    sampler_arrays: &BTreeMap<String, u32>,
    struct_names: &BTreeSet<String>,
    pre: &PreprocessedShader,
    used: &mut BTreeSet<String>,
) -> Result<(), EsslDiagnostic> {
    for item in body_items {
        if extract_fn_proto_name(&item.tokens).is_some()
            || item.tokens.first().is_some_and(|t| t.text == "struct")
        {
            continue;
        }
        let (start_idx, params) = if extract_fn_def_name(&item.tokens).is_some()
            && let Some(lp) = item.tokens.iter().position(|t| t.text == "(")
            && let Some(rp) = find_matching(&item.tokens, lp, "(", ")")
        {
            (rp + 1, collect_function_param_names(&item.tokens))
        } else {
            (0, BTreeSet::new())
        };
        let toks = &item.tokens;
        let mut scopes = vec![params];
        let mut in_body = false;
        let mut i = start_idx;
        while i < toks.len() {
            if toks[i].text == "{" {
                in_body = true;
                scopes.push(BTreeSet::new());
                i += 1;
                continue;
            }
            if toks[i].text == "}" {
                if scopes.len() > 1 {
                    scopes.pop();
                }
                i += 1;
                continue;
            }
            if in_body && is_local_decl_type_start(toks, i, struct_names) {
                let mut j = i + 1;
                while let Some(name_tok) = toks.get(j) {
                    if name_tok.kind != TokKind::Ident {
                        break;
                    }
                    let var_name = name_tok.text.clone();
                    j += 1;
                    while toks.get(j).is_some_and(|t| t.text == "[")
                        && let Some(rb) = find_matching(toks, j, "[", "]")
                    {
                        scan_sampler_array_expr(
                            &toks[j + 1..rb],
                            sampler_arrays,
                            &scopes,
                            pre,
                            used,
                        )?;
                        j = rb + 1;
                    }
                    if toks.get(j).is_some_and(|t| t.text == "=") {
                        j += 1;
                        let init_end = find_decl_init_end(toks, j);
                        scan_sampler_array_expr(
                            &toks[j..init_end],
                            sampler_arrays,
                            &scopes,
                            pre,
                            used,
                        )?;
                        j = init_end;
                    }
                    if let Some(top) = scopes.last_mut() {
                        top.insert(var_name);
                    }
                    if toks.get(j).is_some_and(|t| t.text == ",")
                        && toks.get(j + 1).is_some_and(|t| t.kind == TokKind::Ident)
                        && toks
                            .get(j + 2)
                            .is_some_and(|t| matches!(t.text.as_str(), "=" | ";" | "," | "["))
                    {
                        j += 1;
                        continue;
                    }
                    if toks.get(j).is_some_and(|t| t.text == ";") {
                        j += 1;
                    }
                    break;
                }
                i = j;
                continue;
            }
            if toks[i].kind == TokKind::Ident
                && !(i > 0 && toks[i - 1].text == ".")
                && !toks.get(i + 1).is_some_and(|t| t.text == "(")
                && !scopes.iter().any(|s| s.contains(&toks[i].text))
                && let Some(&arr_len) = sampler_arrays.get(&toks[i].text)
            {
                if toks.get(i + 1).is_some_and(|t| t.text == "[")
                    && let Some(idx_tok) = toks.get(i + 2)
                    && let Some(idx) = parse_const_u32_literal(&idx_tok.text)
                    && toks.get(i + 3).is_some_and(|t| t.text == "]")
                {
                    if idx >= arr_len {
                        let (o, s) = origin_of(pre, toks[i].line);
                        return Err(EsslDiagnostic::new(
                            "normalize",
                            format!(
                                "sampler array `{}` index {idx} out of bounds (len {arr_len})",
                                toks[i].text
                            ),
                            Some(o),
                            s,
                        ));
                    }
                    used.insert(format!("{}[{idx}]", toks[i].text));
                    i += 4;
                    continue;
                }
                let (o, s) = origin_of(pre, toks[i].line);
                return Err(EsslDiagnostic::new(
                    "normalize",
                    format!(
                        "sampler array `{}` requires a constant integer literal index (e.g. {}[0]) for WGSL core compatibility (unroll via #pragma unroll_loop)",
                        toks[i].text, toks[i].text
                    ),
                    Some(o),
                    s,
                ));
            }
            i += 1;
        }
    }
    Ok(())
}

fn should_flip_sampler_v(sb: &SamplerBinding, conv: &CoordinateConventionOptions) -> bool {
    conv.texture_flip_y == TextureFlipYPolicy::FlipSampleV
        && sb.sampler_type == "sampler2D"
        && (conv.flip_v_samplers.is_empty()
            || conv.flip_v_samplers.contains(&sb.name)
            || sb
                .name
                .split('[')
                .next()
                .is_some_and(|base| conv.flip_v_samplers.contains(base)))
}

fn extract_fn_def_name(tokens: &[Tok]) -> Option<String> {
    if tokens
        .first()
        .is_some_and(|t| matches!(t.text.as_str(), "struct" | "const"))
    {
        return None;
    }
    let lp = tokens.iter().position(|t| t.text == "(")?;
    if lp == 0 || tokens[..lp].iter().any(|t| t.text == "=" || t.text == ";") {
        return None;
    }
    let rp = find_matching(tokens, lp, "(", ")")?;
    if tokens.get(rp + 1).is_some_and(|t| t.text == "{") && tokens[lp - 1].kind == TokKind::Ident {
        Some(tokens[lp - 1].text.clone())
    } else {
        None
    }
}

fn extract_fn_proto_name(tokens: &[Tok]) -> Option<String> {
    if tokens
        .first()
        .is_some_and(|t| matches!(t.text.as_str(), "struct" | "const"))
    {
        return None;
    }
    let lp = tokens.iter().position(|t| t.text == "(")?;
    if lp == 0 || tokens[..lp].iter().any(|t| t.text == "=" || t.text == ";") {
        return None;
    }
    let rp = find_matching(tokens, lp, "(", ")")?;
    if tokens.get(rp + 1).is_some_and(|t| t.text == ";") && tokens[lp - 1].kind == TokKind::Ident {
        Some(tokens[lp - 1].text.clone())
    } else {
        None
    }
}

fn prune_unreachable_body_items(body_items: &mut Vec<BodyItem>) {
    let has_main = body_items
        .iter()
        .any(|it| extract_fn_def_name(&it.tokens).as_deref() == Some("main"));
    if !has_main {
        return;
    }
    let mut fn_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut seeds: Vec<String> = vec![String::from("main")];

    for it in body_items.iter() {
        if let Some(fname) = extract_fn_def_name(&it.tokens) {
            let entry = fn_callees.entry(fname).or_default();
            if let Some(lp) = it.tokens.iter().position(|t| t.text == "(")
                && let Some(rp) = find_matching(&it.tokens, lp, "(", ")")
            {
                for (idx, tok) in it.tokens.iter().enumerate().skip(rp + 1) {
                    if tok.kind == TokKind::Ident
                        && !(idx > 0 && it.tokens[idx - 1].text == ".")
                        && it.tokens.get(idx + 1).is_some_and(|t| t.text == "(")
                    {
                        entry.insert(tok.text.clone());
                    }
                }
            }
        } else if extract_fn_proto_name(&it.tokens).is_none()
            && !it.tokens.first().is_some_and(|t| t.text == "struct")
        {
            // Non-function global initializer might call a helper function.
            for (idx, tok) in it.tokens.iter().enumerate() {
                if tok.kind == TokKind::Ident
                    && !(idx > 0 && it.tokens[idx - 1].text == ".")
                    && it.tokens.get(idx + 1).is_some_and(|t| t.text == "(")
                {
                    seeds.push(tok.text.clone());
                }
            }
        }
    }

    let mut reachable: BTreeSet<String> = BTreeSet::new();
    while let Some(name) = seeds.pop() {
        if !reachable.insert(name.clone()) {
            continue;
        }
        if let Some(callees) = fn_callees.get(&name) {
            for c in callees {
                if !reachable.contains(c) && fn_callees.contains_key(c) {
                    seeds.push(c.clone());
                }
            }
        }
    }

    body_items.retain(|it| {
        if let Some(fname) = extract_fn_def_name(&it.tokens) {
            reachable.contains(&fname)
        } else if let Some(pname) = extract_fn_proto_name(&it.tokens) {
            reachable.contains(&pname)
        } else {
            true
        }
    });
}

fn collect_referenced_idents(body_items: &[BodyItem]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for item in body_items {
        if extract_fn_def_name(&item.tokens).is_some()
            && let Some(lp) = item.tokens.iter().position(|t| t.text == "(")
            && let Some(rp) = find_matching(&item.tokens, lp, "(", ")")
        {
            let params = collect_function_param_names(&item.tokens);
            for (idx, tok) in item.tokens.iter().enumerate().skip(rp + 1) {
                if tok.kind == TokKind::Ident {
                    let after_dot = idx > 0 && item.tokens[idx - 1].text == ".";
                    if !after_dot && !params.contains(&tok.text) {
                        out.insert(tok.text.clone());
                    }
                }
            }
            continue;
        }
        if extract_fn_proto_name(&item.tokens).is_some()
            || item.tokens.first().is_some_and(|t| t.text == "struct")
        {
            continue;
        }
        for (idx, tok) in item.tokens.iter().enumerate() {
            if tok.kind == TokKind::Ident {
                let after_dot = idx > 0 && item.tokens[idx - 1].text == ".";
                if !after_dot {
                    out.insert(tok.text.clone());
                }
            }
        }
    }
    out
}

fn collect_frag_data_slots(
    body_items: &[BodyItem],
    pre: &PreprocessedShader,
    slots: &mut BTreeSet<u32>,
) -> Result<(), EsslDiagnostic> {
    for item in body_items {
        let toks = &item.tokens;
        let mut i = 0;
        while i < toks.len() {
            if toks[i].kind == TokKind::Ident
                && toks[i].text == "gl_FragData"
                && !(i > 0 && toks[i - 1].text == ".")
            {
                if toks.get(i + 1).is_some_and(|t| t.text == "[")
                    && let Some(idx_tok) = toks.get(i + 2)
                    && let Ok(slot) = idx_tok.text.trim_end_matches(['u', 'U']).parse::<u32>()
                    && toks.get(i + 3).is_some_and(|t| t.text == "]")
                {
                    slots.insert(slot);
                    i += 4;
                    continue;
                }
                let (o, s) = origin_of(pre, toks[i].line);
                return Err(EsslDiagnostic::new(
                    "normalize",
                    "gl_FragData requires a constant integer literal index (e.g. gl_FragData[0]) for WGSL @location(n) MRT lowering",
                    Some(o),
                    s,
                ));
            }
            i += 1;
        }
    }
    Ok(())
}

fn push_vertex_epilogue_toks(
    out: &mut Vec<Tok>,
    remap_z: bool,
    flip_y: bool,
    line: u32,
    counters: &mut RewriteCounters,
) {
    if flip_y {
        counters.clip_y_sites += 1;
        for (kind, text) in [
            (TokKind::Ident, "gl_Position"),
            (TokKind::Punct, "."),
            (TokKind::Ident, "y"),
            (TokKind::Punct, "="),
            (TokKind::Punct, "-"),
            (TokKind::Ident, "gl_Position"),
            (TokKind::Punct, "."),
            (TokKind::Ident, "y"),
            (TokKind::Punct, ";"),
        ] {
            out.push(Tok {
                kind,
                text: String::from(text),
                line,
            });
        }
    }
    if remap_z {
        counters.clip_z_sites += 1;
        for (kind, text) in [
            (TokKind::Ident, "gl_Position"),
            (TokKind::Punct, "."),
            (TokKind::Ident, "z"),
            (TokKind::Punct, "="),
            (TokKind::Ident, "gl_Position"),
            (TokKind::Punct, "."),
            (TokKind::Ident, "z"),
            (TokKind::Punct, "*"),
            (TokKind::Number, "0.5"),
            (TokKind::Punct, "+"),
            (TokKind::Ident, "gl_Position"),
            (TokKind::Punct, "."),
            (TokKind::Ident, "w"),
            (TokKind::Punct, "*"),
            (TokKind::Number, "0.5"),
            (TokKind::Punct, ";"),
        ] {
            out.push(Tok {
                kind,
                text: String::from(text),
                line,
            });
        }
    }
}

fn inject_vertex_main_epilogue(
    tokens: &mut Vec<Tok>,
    remap_z: bool,
    flip_y: bool,
    counters: &mut RewriteCounters,
) {
    let Some(open_brace) = tokens.iter().position(|t| t.text == "{") else {
        return;
    };
    let Some(close_brace) = find_matching(tokens, open_brace, "{", "}") else {
        return;
    };
    let mut out = Vec::with_capacity(tokens.len() + 24);
    out.extend_from_slice(&tokens[..=open_brace]);
    let mut i = open_brace + 1;
    let mut depth = 1usize;
    let mut ended_with_top_return = false;
    while i < close_brace {
        let tok = &tokens[i];
        if tok.text == "{" {
            depth += 1;
            ended_with_top_return = false;
            out.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.text == "}" {
            depth = depth.saturating_sub(1);
            ended_with_top_return = false;
            out.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Ident
            && tok.text == "return"
            && tokens.get(i + 1).is_some_and(|t| t.text == ";")
        {
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("{"),
                line: tok.line,
            });
            push_vertex_epilogue_toks(&mut out, remap_z, flip_y, tok.line, counters);
            out.push(tok.clone());
            out.push(tokens[i + 1].clone());
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("}"),
                line: tok.line,
            });
            let starts_stmt =
                i == open_brace + 1 || matches!(tokens[i - 1].text.as_str(), ";" | "{" | "}");
            ended_with_top_return = depth == 1 && i + 2 == close_brace && starts_stmt;
            i += 2;
            continue;
        }
        ended_with_top_return = false;
        out.push(tok.clone());
        i += 1;
    }
    if !ended_with_top_return {
        let line = tokens[close_brace].line;
        push_vertex_epilogue_toks(&mut out, remap_z, flip_y, line, counters);
    }
    out.extend_from_slice(&tokens[close_brace..]);
    *tokens = out;
}

fn push_flipped_frag_coord(out: &mut Vec<Tok>, line: u32) {
    for (kind, text) in [
        (TokKind::Ident, "vec4"),
        (TokKind::Punct, "("),
        (TokKind::Ident, "gl_FragCoord"),
        (TokKind::Punct, "."),
        (TokKind::Ident, "x"),
        (TokKind::Punct, ","),
        (TokKind::Ident, "f3d_u"),
        (TokKind::Punct, "."),
        (TokKind::Ident, "f3d_viewport_height"),
        (TokKind::Punct, "-"),
        (TokKind::Ident, "gl_FragCoord"),
        (TokKind::Punct, "."),
        (TokKind::Ident, "y"),
        (TokKind::Punct, ","),
        (TokKind::Ident, "gl_FragCoord"),
        (TokKind::Punct, "."),
        (TokKind::Ident, "z"),
        (TokKind::Punct, ","),
        (TokKind::Ident, "gl_FragCoord"),
        (TokKind::Punct, "."),
        (TokKind::Ident, "w"),
        (TokKind::Punct, ")"),
    ] {
        out.push(Tok {
            kind,
            text: String::from(text),
            line,
        });
    }
}

fn push_base_instance_id(out: &mut Vec<Tok>, line: u32) {
    // Explicit `int(uint(gl_InstanceIndex) - f3d_u.f3d_base_instance)` guarantees exact GLSL `int`
    // (`i32`) type in Naga 31 `front::glsl` (where `@builtin(instance_index)` is `u32`).
    for (kind, text) in [
        (TokKind::Ident, "int"),
        (TokKind::Punct, "("),
        (TokKind::Ident, "uint"),
        (TokKind::Punct, "("),
        (TokKind::Ident, "gl_InstanceIndex"),
        (TokKind::Punct, ")"),
        (TokKind::Punct, "-"),
        (TokKind::Ident, "f3d_u"),
        (TokKind::Punct, "."),
        (TokKind::Ident, "f3d_base_instance"),
        (TokKind::Punct, ")"),
    ] {
        out.push(Tok {
            kind,
            text: String::from(text),
            line,
        });
    }
}

fn push_int_builtin(out: &mut Vec<Tok>, ident: &str, line: u32) {
    for (kind, text) in [
        (TokKind::Ident, "int"),
        (TokKind::Punct, "("),
        (TokKind::Ident, ident),
        (TokKind::Punct, ")"),
    ] {
        out.push(Tok {
            kind,
            text: String::from(text),
            line,
        });
    }
}

fn push_inverted_front_facing(out: &mut Vec<Tok>, line: u32) {
    for (kind, text) in [
        (TokKind::Punct, "("),
        (TokKind::Punct, "!"),
        (TokKind::Ident, "gl_FrontFacing"),
        (TokKind::Punct, ")"),
    ] {
        out.push(Tok {
            kind,
            text: String::from(text),
            line,
        });
    }
}

fn rewrite_texture_call(
    out: &mut Vec<Tok>,
    fn_tok: &Tok,
    upgraded_fn: &str,
    sb: &SamplerBinding,
    args: &[&[Tok]],
    close_line: u32,
    ctx: &RewriteCtx<'_>,
    param_samplers: &BTreeMap<String, SamplerBinding>,
    scopes: &[BTreeSet<String>],
    counters: &mut RewriteCounters,
) {
    if upgraded_fn == "textureProj" {
        let flip_proj = should_flip_sampler_v(sb, ctx.conventions);
        let helper_name = if flip_proj {
            counters.texture_proj_flipv_sites += 1;
            counters.flip_v_sites += 1;
            "f3d_textureProj_flipv"
        } else {
            counters.texture_proj_sites += 1;
            "f3d_textureProj"
        };
        out.push(Tok {
            kind: TokKind::Ident,
            text: String::from(helper_name),
            line: fn_tok.line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from("("),
            line: fn_tok.line,
        });
        out.push(Tok {
            kind: TokKind::Ident,
            text: sb.texture_ident.clone(),
            line: fn_tok.line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from(","),
            line: fn_tok.line,
        });
        out.push(Tok {
            kind: TokKind::Ident,
            text: sb.sampler_ident.clone(),
            line: fn_tok.line,
        });
        for arg in args.iter().skip(1) {
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(","),
                line: fn_tok.line,
            });
            out.extend(rewrite_expr_slice(
                arg,
                ctx,
                param_samplers,
                scopes,
                counters,
            ));
        }
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from(")"),
            line: close_line,
        });
        return;
    }

    let flip_uv = matches!(upgraded_fn, "texture" | "textureLod" | "textureGrad")
        && should_flip_sampler_v(sb, ctx.conventions);

    out.push(Tok {
        kind: TokKind::Ident,
        text: upgraded_fn.to_string(),
        line: fn_tok.line,
    });
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from("("),
        line: fn_tok.line,
    });
    push_combined_sampler_ctor(out, sb, fn_tok.line);
    for (arg_idx, arg) in args.iter().skip(1).enumerate() {
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from(","),
            line: fn_tok.line,
        });
        let rewritten_arg = rewrite_expr_slice(arg, ctx, param_samplers, scopes, counters);
        if flip_uv && arg_idx == 0 {
            counters.flip_v_sites += 1;
            out.push(Tok {
                kind: TokKind::Ident,
                text: String::from("f3d_flip_v"),
                line: fn_tok.line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("("),
                line: fn_tok.line,
            });
            out.extend(rewritten_arg);
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(")"),
                line: fn_tok.line,
            });
        } else {
            out.extend(rewritten_arg);
        }
    }
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from(")"),
        line: close_line,
    });
}

fn rewrite_user_sampler_call(
    out: &mut Vec<Tok>,
    fn_tok: &Tok,
    sampler_indices: &BTreeSet<usize>,
    args: &[&[Tok]],
    close_line: u32,
    ctx: &RewriteCtx<'_>,
    param_samplers: &BTreeMap<String, SamplerBinding>,
    scopes: &[BTreeSet<String>],
    counters: &mut RewriteCounters,
) {
    out.push(fn_tok.clone());
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from("("),
        line: fn_tok.line,
    });
    for (aidx, arg) in args.iter().enumerate() {
        if aidx > 0 {
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(","),
                line: fn_tok.line,
            });
        }
        if sampler_indices.contains(&aidx)
            && let Some(sb) = resolve_sampler_arg(arg, ctx, param_samplers, scopes)
        {
            out.push(Tok {
                kind: TokKind::Ident,
                text: sb.texture_ident.clone(),
                line: arg[0].line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(","),
                line: arg[0].line,
            });
            out.push(Tok {
                kind: TokKind::Ident,
                text: sb.sampler_ident.clone(),
                line: arg[0].line,
            });
        } else {
            out.extend(rewrite_expr_slice(
                arg,
                ctx,
                param_samplers,
                scopes,
                counters,
            ));
        }
    }
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from(")"),
        line: close_line,
    });
}

fn is_followed_by_sampler_type(tokens: &[Tok], mut idx: usize) -> bool {
    while let Some(t) = tokens.get(idx) {
        if t.kind == TokKind::Ident
            && (matches!(t.text.as_str(), "in" | "const") || is_precision_qual(&t.text))
        {
            idx += 1;
            continue;
        }
        return t.kind == TokKind::Ident && sampler_to_texture_type(&t.text).is_some();
    }
    false
}

/// Scans forward from `start` at nesting depth 0 to the end of a declarator initializer (`,` or `;`).
fn find_decl_init_end(tokens: &[Tok], start: usize) -> usize {
    let mut j = start;
    let mut p = 0usize;
    let mut b = 0usize;
    let mut c = 0usize;
    while j < tokens.len() {
        match tokens[j].text.as_str() {
            "(" => p += 1,
            ")" => p = p.saturating_sub(1),
            "[" => b += 1,
            "]" => b = b.saturating_sub(1),
            "{" => c += 1,
            "}" => c = c.saturating_sub(1),
            "," | ";" if p == 0 && b == 0 && c == 0 => break,
            _ => {}
        }
        j += 1;
    }
    j
}

/// Shared expression-level token rewriter used by both `rewrite_body_item` and `rewrite_expr_slice`.
/// Returns `Some(next_index)` when token `i` (and any following call/index tokens) was rewritten.
fn try_rewrite_expr_token(
    tokens: &[Tok],
    i: usize,
    allow_ident_rewrite: bool,
    out: &mut Vec<Tok>,
    ctx: &RewriteCtx<'_>,
    param_samplers: &BTreeMap<String, SamplerBinding>,
    scopes: &[BTreeSet<String>],
    counters: &mut RewriteCounters,
) -> Option<usize> {
    let tok = &tokens[i];
    if tok.kind != TokKind::Ident {
        return None;
    }
    let after_dot = i > 0 && tokens[i - 1].text == ".";
    if after_dot {
        return None;
    }

    // Fragment `dFdy(arg)` -> `(-dFdy(arg))` when matching OpenGL bottom-up window Y derivative sign.
    if ctx.stage == ShaderStage::Fragment
        && ctx.conventions.flip_dfdy_sign
        && tok.text == "dFdy"
        && tokens.get(i + 1).is_some_and(|t| t.text == "(")
        && let Some(rp) = find_matching(tokens, i + 1, "(", ")")
    {
        counters.dfdy_sites += 1;
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from("("),
            line: tok.line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from("-"),
            line: tok.line,
        });
        out.push(Tok {
            kind: TokKind::Ident,
            text: String::from("dFdy"),
            line: tok.line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from("("),
            line: tok.line,
        });
        out.extend(rewrite_expr_slice(
            &tokens[i + 2..rp],
            ctx,
            param_samplers,
            scopes,
            counters,
        ));
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from(")"),
            line: tokens[rp].line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from(")"),
            line: tokens[rp].line,
        });
        return Some(rp + 1);
    }

    // ESSL 1.00 MRT `gl_FragData[N]` -> `pc_fragData_N`.
    if ctx.stage == ShaderStage::Fragment
        && tok.text == "gl_FragData"
        && tokens.get(i + 1).is_some_and(|t| t.text == "[")
        && let Some(idx_tok) = tokens.get(i + 2)
        && let Some(slot) = parse_const_u32_literal(&idx_tok.text)
        && tokens.get(i + 3).is_some_and(|t| t.text == "]")
    {
        out.push(Tok {
            kind: TokKind::Ident,
            text: format!("pc_fragData_{slot}"),
            line: tok.line,
        });
        return Some(i + 4);
    }

    let is_call_name = tokens.get(i + 1).is_some_and(|t| t.text == "(");

    // Polyfill WGSL-unsupported `isinf(x)` / `isnan(x)` via IEEE-754 `floatBitsToUint` helpers.
    if allow_ident_rewrite
        && is_call_name
        && matches!(tok.text.as_str(), "isinf" | "isnan")
        && !scopes.iter().any(|s| s.contains(&tok.text))
        && let Some(rp) = find_matching(tokens, i + 1, "(", ")")
    {
        let helper = if tok.text == "isinf" {
            counters.isinf_sites += 1;
            "f3d_isinf"
        } else {
            counters.isnan_sites += 1;
            "f3d_isnan"
        };
        out.push(Tok {
            kind: TokKind::Ident,
            text: String::from(helper),
            line: tok.line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from("("),
            line: tok.line,
        });
        out.extend(rewrite_expr_slice(
            &tokens[i + 2..rp],
            ctx,
            param_samplers,
            scopes,
            counters,
        ));
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from(")"),
            line: tokens[rp].line,
        });
        return Some(rp + 1);
    }

    // Calls to user helper functions whose combined sampler* parameters were split.
    if allow_ident_rewrite
        && is_call_name
        && let Some(s_indices) = ctx.sampler_param_fns.get(&tok.text)
        && let Some(rp) = find_matching(tokens, i + 1, "(", ")")
    {
        let args = split_call_args(&tokens[i + 2..rp]);
        rewrite_user_sampler_call(
            out,
            tok,
            s_indices,
            &args,
            tokens[rp].line,
            ctx,
            param_samplers,
            scopes,
            counters,
        );
        return Some(rp + 1);
    }

    // Legacy texture sampling calls + Vulkan combined-sampler constructor rewriting.
    if is_call_name
        && let Some(upgraded_fn) = upgraded_texture_fn(&tok.text)
        && let Some(rp) = find_matching(tokens, i + 1, "(", ")")
    {
        let args = split_call_args(&tokens[i + 2..rp]);
        if let Some(first_arg) = args.first()
            && let Some(sb) = resolve_sampler_arg(first_arg, ctx, param_samplers, scopes)
        {
            rewrite_texture_call(
                out,
                tok,
                upgraded_fn,
                sb,
                &args,
                tokens[rp].line,
                ctx,
                param_samplers,
                scopes,
                counters,
            );
            return Some(rp + 1);
        }
        // Even if first arg is an unresolved sampler expression, still upgrade legacy function name.
        out.push(Tok {
            kind: TokKind::Ident,
            text: upgraded_fn.to_string(),
            line: tok.line,
        });
        return Some(i + 1);
    }

    match tok.text.as_str() {
        "gl_PointSize" => {
            out.push(Tok {
                kind: TokKind::Ident,
                text: String::from("f3d_point_size"),
                line: tok.line,
            });
            return Some(i + 1);
        }
        "modf" if is_call_name => {
            out.push(Tok {
                kind: TokKind::Ident,
                text: String::from("f3d_modf"),
                line: tok.line,
            });
            return Some(i + 1);
        }
        "gl_FragColor" => {
            out.push(Tok {
                kind: TokKind::Ident,
                text: String::from("pc_fragColor"),
                line: tok.line,
            });
            return Some(i + 1);
        }
        "gl_VertexID" => {
            push_int_builtin(out, "gl_VertexIndex", tok.line);
            return Some(i + 1);
        }
        "gl_InstanceID" => {
            if ctx.emulate_base_instance {
                counters.instance_id_sites += 1;
                push_base_instance_id(out, tok.line);
            } else {
                push_int_builtin(out, "gl_InstanceIndex", tok.line);
            }
            return Some(i + 1);
        }
        "gl_FragCoord" if ctx.flip_frag_coord_y => {
            counters.frag_coord_sites += 1;
            push_flipped_frag_coord(out, tok.line);
            return Some(i + 1);
        }
        "gl_FrontFacing"
            if ctx.stage == ShaderStage::Fragment && ctx.conventions.invert_front_facing =>
        {
            counters.front_facing_sites += 1;
            push_inverted_front_facing(out, tok.line);
            return Some(i + 1);
        }
        _ => {}
    }

    if allow_ident_rewrite && !is_call_name && !scopes.iter().any(|s| s.contains(&tok.text)) {
        if let Some((mat_ty, cols)) = ctx.matrix_inputs.get(&tok.text) {
            out.push(Tok {
                kind: TokKind::Ident,
                text: mat_ty.clone(),
                line: tok.line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("("),
                line: tok.line,
            });
            for c in 0..*cols {
                if c > 0 {
                    out.push(Tok {
                        kind: TokKind::Punct,
                        text: String::from(","),
                        line: tok.line,
                    });
                }
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: format!("f3d_col_{}_{c}", tok.text),
                    line: tok.line,
                });
            }
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(")"),
                line: tok.line,
            });
            return Some(i + 1);
        }
        if let Some(&info) = ctx.uniforms.get(&tok.text) {
            if info.kind == UniformBoolKind::None && info.pad_swizzle.is_none() {
                push_uniform_access(out, &tok.text, &[], None, UniformBoolKind::None, tok.line);
                return Some(i + 1);
            }
            let is_vec = matches!(
                info.kind,
                UniformBoolKind::Vec2 | UniformBoolKind::Vec3 | UniformBoolKind::Vec4
            ) || info.pad_swizzle == Some("xy");
            let max_subscripts = info.array_dims + usize::from(is_vec);
            let mut subscripts: Vec<Vec<Tok>> = Vec::new();
            let mut cursor = i + 1;
            while subscripts.len() < max_subscripts
                && tokens.get(cursor).is_some_and(|t| t.text == "[")
                && let Some(rb) = find_matching(tokens, cursor, "[", "]")
            {
                subscripts.push(rewrite_expr_slice(
                    &tokens[cursor + 1..rb],
                    ctx,
                    param_samplers,
                    scopes,
                    counters,
                ));
                cursor = rb + 1;
            }
            let (effective_swizzle, effective_kind) = if subscripts.len() < info.array_dims {
                // Unindexed or partially-indexed array (e.g. `flags.length()`, `w.length()`).
                (None, UniformBoolKind::None)
            } else if subscripts.len() > info.array_dims {
                // Extra subscript indexes a component of a vector element directly on `*vec4[i][c]`.
                let k = if info.kind == UniformBoolKind::None {
                    UniformBoolKind::None
                } else {
                    UniformBoolKind::Scalar
                };
                (None, k)
            } else {
                (info.pad_swizzle, info.kind)
            };
            push_uniform_access(
                out,
                &tok.text,
                &subscripts,
                effective_swizzle,
                effective_kind,
                tok.line,
            );
            return Some(cursor);
        }
        if tokens.get(i + 1).is_some_and(|t| t.text == "[")
            && let Some(slice) = tokens.get(i..i + 4)
            && let Some(sb) = resolve_sampler_arg(slice, ctx, param_samplers, scopes)
        {
            push_combined_sampler_ctor(out, sb, tok.line);
            return Some(i + 4);
        }
        if let Some(sb) = ctx.samplers.get(&tok.text) {
            push_combined_sampler_ctor(out, sb, tok.line);
            return Some(i + 1);
        }
    }
    None
}

fn rewrite_body_item(
    tokens: &[Tok],
    ctx: &RewriteCtx<'_>,
    counters: &mut RewriteCounters,
) -> Vec<Tok> {
    // Do not rewrite struct definitions' field names into `f3d_u.<field>`!
    if tokens.first().is_some_and(|t| t.text == "struct") {
        return tokens
            .iter()
            .filter(|t| !(t.kind == TokKind::Ident && is_precision_qual(&t.text)))
            .cloned()
            .collect();
    }

    let param_shadows = collect_function_param_names(tokens);
    let param_samplers = parse_sampler_fn_params(tokens);
    let mut scopes: Vec<BTreeSet<String>> = vec![param_shadows];

    let mut out = Vec::with_capacity(tokens.len());
    let mut in_body = false;
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.kind == TokKind::Ident && is_precision_qual(&tok.text) {
            i += 1;
            continue;
        }
        // Split combined `sampler* pname` (and unnamed prototype `sampler*`) in function headers
        // into separate `(texture*, sampler)` parameters.
        if !in_body
            && tok.kind == TokKind::Ident
            && let Some((tex_ty, is_shadow)) = sampler_to_texture_type(&tok.text)
        {
            let smp_kw = if is_shadow {
                "samplerShadow"
            } else {
                "sampler"
            };
            if tokens.get(i + 1).is_some_and(|t| t.kind == TokKind::Ident)
                && tokens
                    .get(i + 2)
                    .is_some_and(|t| t.text == "," || t.text == ")")
            {
                let pname = &tokens[i + 1].text;
                counters.sampler_param_splits += 1;
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: tex_ty.to_string(),
                    line: tok.line,
                });
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: format!("f3d_ptex_{pname}"),
                    line: tok.line,
                });
                out.push(Tok {
                    kind: TokKind::Punct,
                    text: String::from(","),
                    line: tok.line,
                });
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: String::from(smp_kw),
                    line: tok.line,
                });
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: format!("f3d_psmp_{pname}"),
                    line: tok.line,
                });
                i += 2;
                continue;
            }
            if tokens
                .get(i + 1)
                .is_some_and(|t| t.text == "," || t.text == ")")
            {
                counters.sampler_param_splits += 1;
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: tex_ty.to_string(),
                    line: tok.line,
                });
                out.push(Tok {
                    kind: TokKind::Punct,
                    text: String::from(","),
                    line: tok.line,
                });
                out.push(Tok {
                    kind: TokKind::Ident,
                    text: String::from(smp_kw),
                    line: tok.line,
                });
                i += 1;
                continue;
            }
        }
        // Strip `in` / `const` qualifiers preceding a split sampler parameter (including
        // `in highp sampler2D s`, `const in highp sampler2D s`, `in const sampler2D s`).
        if !in_body
            && tok.kind == TokKind::Ident
            && matches!(tok.text.as_str(), "in" | "const")
            && is_followed_by_sampler_type(tokens, i + 1)
        {
            i += 1;
            continue;
        }
        // Naga `front::glsl` rejects combined `const in` / `in const` parameter qualifiers
        // pervasive across Three.js ShaderChunks (`const in vec3 normal`); normalize to `in`.
        if !in_body
            && tok.kind == TokKind::Ident
            && tok.text == "const"
            && tokens.get(i + 1).is_some_and(|t| t.text == "in")
        {
            i += 1;
            continue;
        }
        if !in_body
            && tok.kind == TokKind::Ident
            && tok.text == "in"
            && tokens.get(i + 1).is_some_and(|t| t.text == "const")
        {
            out.push(tok.clone());
            i += 2;
            continue;
        }
        if tok.text == "{" {
            in_body = true;
            scopes.push(BTreeSet::new());
            out.push(tok.clone());
            i += 1;
            continue;
        }
        if tok.text == "}" {
            if scopes.len() > 1 {
                scopes.pop();
            }
            out.push(tok.clone());
            i += 1;
            continue;
        }
        // Track local variable declarations shadowing a uniform (`float opacity = opacity * 0.5;`).
        // Per GLSL ES 3.00 §4.2, each declarator enters scope AFTER its initializer is evaluated.
        if in_body && is_local_decl_type_start(tokens, i, ctx.struct_names) {
            out.push(tok.clone());
            let mut j = i + 1;
            while let Some(name_tok) = tokens.get(j) {
                if name_tok.kind != TokKind::Ident {
                    break;
                }
                let var_name = name_tok.text.clone();
                out.push(name_tok.clone());
                j += 1;
                while tokens.get(j).is_some_and(|t| t.text == "[")
                    && let Some(rb) = find_matching(tokens, j, "[", "]")
                {
                    out.push(tokens[j].clone());
                    out.extend(rewrite_expr_slice(
                        &tokens[j + 1..rb],
                        ctx,
                        &param_samplers,
                        &scopes,
                        counters,
                    ));
                    out.push(tokens[rb].clone());
                    j = rb + 1;
                }
                if tokens.get(j).is_some_and(|t| t.text == "=") {
                    out.push(tokens[j].clone());
                    j += 1;
                    let init_end = find_decl_init_end(tokens, j);
                    out.extend(rewrite_expr_slice(
                        &tokens[j..init_end],
                        ctx,
                        &param_samplers,
                        &scopes,
                        counters,
                    ));
                    j = init_end;
                }
                if let Some(top) = scopes.last_mut() {
                    top.insert(var_name);
                }
                if tokens.get(j).is_some_and(|t| t.text == ",")
                    && tokens.get(j + 1).is_some_and(|t| t.kind == TokKind::Ident)
                    && tokens
                        .get(j + 2)
                        .is_some_and(|t| matches!(t.text.as_str(), "=" | ";" | "," | "["))
                {
                    out.push(tokens[j].clone());
                    j += 1;
                    continue;
                }
                if tokens.get(j).is_some_and(|t| t.text == ";") {
                    out.push(tokens[j].clone());
                    j += 1;
                }
                break;
            }
            i = j;
            continue;
        }

        if let Some(next_i) = try_rewrite_expr_token(
            tokens,
            i,
            in_body,
            &mut out,
            ctx,
            &param_samplers,
            &scopes,
            counters,
        ) {
            i = next_i;
            continue;
        }
        out.push(tok.clone());
        i += 1;
    }
    out
}

fn rewrite_expr_slice(
    tokens: &[Tok],
    ctx: &RewriteCtx<'_>,
    param_samplers: &BTreeMap<String, SamplerBinding>,
    scopes: &[BTreeSet<String>],
    counters: &mut RewriteCounters,
) -> Vec<Tok> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if let Some(next_i) = try_rewrite_expr_token(
            tokens,
            i,
            true,
            &mut out,
            ctx,
            param_samplers,
            scopes,
            counters,
        ) {
            i = next_i;
            continue;
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

fn push_uniform_access(
    out: &mut Vec<Tok>,
    name: &str,
    subscripts: &[Vec<Tok>],
    pad_swizzle: Option<&str>,
    bool_kind: UniformBoolKind,
    line: u32,
) {
    let push_member = |out: &mut Vec<Tok>| {
        out.push(Tok {
            kind: TokKind::Ident,
            text: String::from("f3d_u"),
            line,
        });
        out.push(Tok {
            kind: TokKind::Punct,
            text: String::from("."),
            line,
        });
        out.push(Tok {
            kind: TokKind::Ident,
            text: name.to_string(),
            line,
        });
        for idx in subscripts {
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("["),
                line,
            });
            out.extend_from_slice(idx);
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("]"),
                line,
            });
        }
        if let Some(sw) = pad_swizzle {
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("."),
                line,
            });
            out.push(Tok {
                kind: TokKind::Ident,
                text: sw.to_string(),
                line,
            });
        }
    };
    match bool_kind {
        UniformBoolKind::None => push_member(out),
        UniformBoolKind::Scalar => {
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("("),
                line,
            });
            push_member(out);
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("!="),
                line,
            });
            out.push(Tok {
                kind: TokKind::Number,
                text: String::from("0u"),
                line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(")"),
                line,
            });
        }
        UniformBoolKind::Vec2 | UniformBoolKind::Vec3 | UniformBoolKind::Vec4 => {
            let uvec = match bool_kind {
                UniformBoolKind::Vec2 => "uvec2",
                UniformBoolKind::Vec3 => "uvec3",
                _ => "uvec4",
            };
            out.push(Tok {
                kind: TokKind::Ident,
                text: String::from("notEqual"),
                line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("("),
                line,
            });
            push_member(out);
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(","),
                line,
            });
            out.push(Tok {
                kind: TokKind::Ident,
                text: String::from(uvec),
                line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from("("),
                line,
            });
            out.push(Tok {
                kind: TokKind::Number,
                text: String::from("0u"),
                line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(")"),
                line,
            });
            out.push(Tok {
                kind: TokKind::Punct,
                text: String::from(")"),
                line,
            });
        }
    }
}

fn push_combined_sampler_ctor(out: &mut Vec<Tok>, sb: &SamplerBinding, line: u32) {
    out.push(Tok {
        kind: TokKind::Ident,
        text: sb.sampler_type.clone(),
        line,
    });
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from("("),
        line,
    });
    out.push(Tok {
        kind: TokKind::Ident,
        text: sb.texture_ident.clone(),
        line,
    });
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from(","),
        line,
    });
    out.push(Tok {
        kind: TokKind::Ident,
        text: sb.sampler_ident.clone(),
        line,
    });
    out.push(Tok {
        kind: TokKind::Punct,
        text: String::from(")"),
        line,
    });
}

fn upgraded_texture_fn(name: &str) -> Option<&'static str> {
    match name {
        "texture" | "texture2D" | "textureCube" | "shadow2D" | "shadow2DEXT" => Some("texture"),
        "texture2DProj" | "textureProj" => Some("textureProj"),
        "texture2DLodEXT" | "textureCubeLodEXT" | "textureLod" => Some("textureLod"),
        "texture2DGradEXT" | "textureCubeGradEXT" | "textureGrad" => Some("textureGrad"),
        "texture2DProjLodEXT" | "textureProjLod" => Some("textureProjLod"),
        "texture2DProjGradEXT" | "textureProjGrad" => Some("textureProjGrad"),
        "texelFetch" => Some("texelFetch"),
        "textureSize" => Some("textureSize"),
        _ => None,
    }
}

fn split_call_args(slice: &[Tok]) -> Vec<&[Tok]> {
    let mut args = Vec::new();
    let mut start = 0usize;
    let mut p = 0usize;
    let mut b = 0usize;
    for (i, t) in slice.iter().enumerate() {
        match t.text.as_str() {
            "(" => p += 1,
            ")" => p = p.saturating_sub(1),
            "[" => b += 1,
            "]" => b = b.saturating_sub(1),
            "," if p == 0 && b == 0 => {
                args.push(&slice[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < slice.len() {
        args.push(&slice[start..]);
    }
    args
}

fn group_tokens_by_line(tokens: &[Tok], fallback_line: u32) -> Vec<(u32, String)> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut rows: Vec<(u32, String)> = Vec::new();
    let mut cur_line = tokens.first().map_or(fallback_line, |t| t.line);
    let mut buf = String::new();
    let mut prev: Option<&Tok> = None;

    for t in tokens {
        if t.line != cur_line && !buf.is_empty() {
            rows.push((cur_line, buf));
            buf = String::new();
            cur_line = t.line;
            prev = None;
        }
        if let Some(p) = prev
            && needs_space(p, t)
        {
            buf.push(' ');
        }
        buf.push_str(&t.text);
        prev = Some(t);
    }
    if !buf.is_empty() {
        rows.push((cur_line, buf));
    }
    rows
}

fn needs_space(prev: &Tok, cur: &Tok) -> bool {
    let pw = matches!(prev.kind, TokKind::Ident | TokKind::Number);
    let cw = matches!(cur.kind, TokKind::Ident | TokKind::Number);
    if pw && cw {
        return true;
    }
    // Avoid accidentally gluing adjacent punctuation (`+` `+` -> `++`, `-` `-` -> `--`, `/` `*` -> `/*`).
    matches!(
        (prev.text.as_str(), cur.text.as_str()),
        ("+" | "++", "+" | "++" | "+=" | "=")
            | ("-" | "--", "-" | "--" | "-=" | "=")
            | ("/", "*" | "/" | "=")
            | ("*", "/" | "=")
            | ("<", "<" | "=")
            | (">", ">" | "=")
            | ("&", "&" | "=")
            | ("|", "|" | "=")
            | ("=", "=")
            | ("!", "=")
            | (",", _)
    )
}
