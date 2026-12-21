//! Lexer-driven ESSL 1.00 / 3.00 preprocessor and Three.js r186 `WebGLProgram`
//! prefix assembler with exact per-line `SourceOrigin` provenance.
//!
//! Covers (Plan §9.4; Bead `f3d-15a-early-shader-spike-7k8.1`):
//! - Comment stripping (`//`, `/* ... */`) and backslash line continuation preserving line numbers
//! - Recursive `#include <chunk>` expansion with cycle detection & include-stack tracking
//! - `#pragma unroll_loop_start` / `#pragma unroll_loop_end` with `UNROLLED_LOOP_INDEX`
//! - `replaceLightNums` and `replaceClippingPlaneNums` token substitution
//! - Object-like and function-like `#define` macros (balanced-paren arg splitting, `##` pasting,
//!   and blue-paint recursion termination) + `#undef`
//! - `#if`, `#ifdef`, `#ifndef`, `#elif`, `#else`, `#endif` with recursive-descent integer
//!   constant-expression evaluation (`defined(X)` / `defined X`, hex/octal/dec, full C precedence)
//! - `#version`, `#extension`, `#line`, and `#error` handling (metadata preserved, never dropped)

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::validator::ShaderStage;

use super::EsslDiagnostic;

/// Mapping from Three.js `ShaderChunk` names (e.g. `"common"`) to GLSL source text.
pub type ChunkTable = BTreeMap<String, String>;

/// Original chunk name and 1-based line number for any emitted line.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SourceOrigin {
    /// Chunk name (e.g. `"<vertex>"`, `"common"`, `"tonemapping_fragment"`).
    pub chunk: String,
    /// 1-based line number within `chunk`.
    pub line: u32,
}

impl SourceOrigin {
    /// Creates a new [`SourceOrigin`].
    #[must_use]
    pub fn new(chunk: impl Into<String>, line: u32) -> Self {
        Self {
            chunk: chunk.into(),
            line,
        }
    }
}

/// 1-based emitted line to original [`SourceOrigin`] + active `#include` chain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LineMap {
    /// Parallel vector: `entries[line_1based - 1] = (origin, include_stack)`.
    pub entries: Vec<LineMapEntry>,
}

/// Single entry inside [`LineMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LineMapEntry {
    /// Direct source chunk and 1-based line.
    pub origin: SourceOrigin,
    /// Enclosing `#include` call sites (outermost first).
    pub include_stack: Vec<SourceOrigin>,
}

impl LineMap {
    /// Looks up a 1-based output line, clamping gracefully only if exact lookup misses.
    #[must_use]
    pub fn lookup(&self, line_1based: u32) -> Option<&LineMapEntry> {
        let idx = usize::try_from(line_1based.checked_sub(1)?).ok()?;
        self.entries.get(idx)
    }

    /// Appends one mapped line.
    pub fn push(&mut self, origin: SourceOrigin, include_stack: Vec<SourceOrigin>) {
        self.entries.push(LineMapEntry {
            origin,
            include_stack,
        });
    }
}

/// Authored Three.js `material.glslVersion` selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GlslVersion {
    /// ESSL 1.00 (Three.js default `GLSL1`).
    #[default]
    Glsl1,
    /// ESSL 3.00 (`THREE.GLSL3`, `#version 300 es`).
    Glsl3,
}

/// Light counts injected by pinned Three.js r186 `WebGLProgram.replaceLightNums`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LightCounts {
    /// `NUM_SUN_LIGHTS` (Three.js r186 `SunLight`)
    pub num_sun_lights: u32,
    /// `NUM_DIR_LIGHTS`
    pub num_dir_lights: u32,
    /// `NUM_SPOT_LIGHTS`
    pub num_spot_lights: u32,
    /// `NUM_SPOT_LIGHT_MAPS`
    pub num_spot_light_maps: u32,
    /// `NUM_SPOT_LIGHT_COORDS`
    pub num_spot_light_coords: u32,
    /// `NUM_RECT_AREA_LIGHTS`
    pub num_rect_area_lights: u32,
    /// `NUM_POINT_LIGHTS`
    pub num_point_lights: u32,
    /// `NUM_HEMI_LIGHTS`
    pub num_hemi_lights: u32,
    /// `NUM_SUN_LIGHT_SHADOWS` (Three.js r186 `SunLight`)
    pub num_sun_light_shadows: u32,
    /// `NUM_DIR_LIGHT_SHADOWS`
    pub num_dir_light_shadows: u32,
    /// `NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS`
    pub num_spot_light_shadows_with_maps: u32,
    /// `NUM_SPOT_LIGHT_SHADOWS`
    pub num_spot_light_shadows: u32,
    /// `NUM_POINT_LIGHT_SHADOWS`
    pub num_point_light_shadows: u32,
}

/// Clipping plane counts injected by Three.js `replaceClippingPlaneNums`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClippingCounts {
    /// `NUM_CLIPPING_PLANES`
    pub num_clipping_planes: u32,
    /// `UNION_CLIPPING_PLANES`
    pub union_clipping_planes: u32,
}

/// Options matching pinned Three.js r186 `WebGLProgram` prefix assembly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProgramAssemblyOptions {
    /// When `true`, behaves like `RawShaderMaterial` (omits standard Three.js uniforms/attributes).
    pub is_raw_shader: bool,
    /// Target GLSL version (`Glsl1` vs `Glsl3`).
    pub glsl_version: GlslVersion,
    /// Material `defines` map (`KEY -> VALUE`; empty value emits `#define KEY`).
    pub defines: BTreeMap<String, String>,
    /// Light counts substituted into `#include`d lighting chunks.
    pub light_nums: LightCounts,
    /// Clipping plane counts substituted into clipping chunks.
    pub clipping_nums: ClippingCounts,
    /// Optional extra prefix lines emitted right after `defines`.
    pub extra_prefix_lines: Vec<String>,
    /// Optional `DEPTH_PACKING` value (e.g. `3200` Basic, `3201` RGBA, `3202` RGB, `3203` RG).
    pub depth_packing: Option<u32>,
    /// Emit `precision highp float;` default prelude when standard material.
    pub opaque: bool,
    /// Include `toneMapping(vec3)` identity stub when `TONE_MAPPING` is not defined.
    pub include_colorspace_helpers: bool,
    /// When `true` (and `include_colorspace_helpers` is set), `linearToOutputTexel` applies
    /// pinned Three.js r186 `sRGBTransferOETF` (matching `renderer.outputColorSpace = SRGBColorSpace`).
    pub output_srgb: bool,
}

/// Captured `#version` directive metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VersionDirective {
    /// Numeric version (e.g. `100`, `300`, `450`).
    pub version: u32,
    /// Optional profile token (e.g. `"es"`, `"core"`).
    pub profile: Option<String>,
    /// Where the directive appeared.
    pub origin: SourceOrigin,
}

/// Captured `#extension name : behavior` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExtensionDirective {
    /// Extension identifier (e.g. `"GL_OES_standard_derivatives"`).
    pub name: String,
    /// Behavior (`"enable"`, `"require"`, `"warn"`, `"disable"`).
    pub behavior: String,
    /// Where the directive appeared.
    pub origin: SourceOrigin,
}

/// Result of [`preprocess_essl`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PreprocessedShader {
    /// Expanded GLSL source ready for normalization (with `#version`/`#extension` extracted).
    pub source: String,
    /// Line-by-line mapping back to original chunk and 1-based line.
    pub line_map: LineMap,
    /// Captured `#version` directive, if present.
    pub version: Option<VersionDirective>,
    /// Captured `#extension` directives in encounter order.
    pub extensions: Vec<ExtensionDirective>,
    /// Final active macro names (sorted, deterministic).
    pub defined_macros: Vec<String>,
    /// Resolved `#include <chunk>` names in first-seen order.
    pub included_chunks: Vec<String>,
    /// Non-fatal preprocessor warnings.
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
struct MacroDef {
    params: Option<Vec<String>>,
    body: String,
}

#[derive(Clone, Copy, Debug)]
struct CondFrame {
    parent_active: bool,
    any_taken: bool,
    currently_active: bool,
    seen_else: bool,
    line: u32,
}

const MAX_INCLUDE_DEPTH: usize = 32;
const MAX_MACRO_EXPANSION_DEPTH: usize = 64;
const MAX_UNROLL_ITERATIONS: i64 = 1024;

/// Builds the pinned Three.js r186 standard `WebGLProgram` prefix for `stage`
/// (or minimal prefix for `RawShaderMaterial`), preserving separate line provenance.
#[must_use]
pub fn build_three_prefix(stage: ShaderStage, opts: &ProgramAssemblyOptions) -> String {
    let mut lines: Vec<String> = Vec::new();
    if opts.glsl_version == GlslVersion::Glsl3 {
        lines.push(String::from("#version 300 es"));
    }
    if opts.is_raw_shader {
        for (k, v) in &opts.defines {
            if v.trim().is_empty() {
                lines.push(format!("#define {k}"));
            } else {
                lines.push(format!("#define {k} {v}"));
            }
        }
        lines.extend(opts.extra_prefix_lines.iter().cloned());
        return lines.join("\n");
    }

    lines.push(String::from("precision highp float;"));
    lines.push(String::from("precision highp int;"));
    lines.push(String::from("#define HIGH_PRECISION"));
    if opts.opaque {
        lines.push(String::from("#define OPAQUE"));
    }
    if let Some(dp) = opts.depth_packing {
        lines.push(format!("#define DEPTH_PACKING {dp}"));
    }
    for (k, v) in &opts.defines {
        if v.trim().is_empty() {
            lines.push(format!("#define {k}"));
        } else {
            lines.push(format!("#define {k} {v}"));
        }
    }
    lines.extend(opts.extra_prefix_lines.iter().cloned());

    match stage {
        ShaderStage::Vertex => {
            lines.extend([
                String::from("uniform mat4 modelMatrix;"),
                String::from("uniform mat4 modelViewMatrix;"),
                String::from("uniform mat4 projectionMatrix;"),
                String::from("uniform mat4 viewMatrix;"),
                String::from("uniform mat3 normalMatrix;"),
                String::from("uniform vec3 cameraPosition;"),
                String::from("uniform bool isOrthographic;"),
                String::from("#ifdef USE_INSTANCING"),
                String::from("attribute mat4 instanceMatrix;"),
                String::from("#endif"),
                String::from("#ifdef USE_INSTANCING_COLOR"),
                String::from("attribute vec3 instanceColor;"),
                String::from("#endif"),
                String::from("#ifdef USE_INSTANCING_MORPH"),
                String::from("uniform sampler2D morphTexture;"),
                String::from("#endif"),
                String::from("#ifdef USE_SKINNING"),
                String::from("attribute vec4 skinIndex;"),
                String::from("attribute vec4 skinWeight;"),
                String::from("#endif"),
                String::from("attribute vec3 position;"),
                String::from("attribute vec3 normal;"),
                String::from("attribute vec2 uv;"),
                String::from("#ifdef USE_UV1"),
                String::from("attribute vec2 uv1;"),
                String::from("#endif"),
                String::from("#ifdef USE_UV2"),
                String::from("attribute vec2 uv2;"),
                String::from("#endif"),
                String::from("#ifdef USE_UV3"),
                String::from("attribute vec2 uv3;"),
                String::from("#endif"),
                String::from("#ifdef USE_TANGENT"),
                String::from("attribute vec4 tangent;"),
                String::from("#endif"),
                String::from("#if defined( USE_COLOR_ALPHA )"),
                String::from("attribute vec4 color;"),
                String::from("#elif defined( USE_COLOR )"),
                String::from("attribute vec3 color;"),
                String::from("#endif"),
            ]);
        }
        ShaderStage::Fragment => {
            lines.extend([
                // Pinned Three.js r186 WebGL2 fragment prefix aliases (`WebGLProgram.js:821-830`).
                // Ensures e.g. `#ifdef texture2DGradEXT` in `cube_uv_reflection_fragment.glsl.js`
                // takes the explicit-gradient (`textureSampleGrad`) branch just like WebGL2.
                String::from("#define gl_FragDepthEXT gl_FragDepth"),
                String::from("#define texture2DLodEXT textureLod"),
                String::from("#define texture2DProjLodEXT textureProjLod"),
                String::from("#define textureCubeLodEXT textureLod"),
                String::from("#define texture2DGradEXT textureGrad"),
                String::from("#define texture2DProjGradEXT textureProjGrad"),
                String::from("#define textureCubeGradEXT textureGrad"),
                String::from("uniform mat4 viewMatrix;"),
                String::from("uniform vec3 cameraPosition;"),
                String::from("uniform bool isOrthographic;"),
            ]);
            if opts.include_colorspace_helpers {
                if opts.output_srgb {
                    // Exact pinned Three.js r186 `sRGBTransferOETF` (`colorspace_pars_fragment.glsl.js`),
                    // clamping negative inputs before `pow` to avoid NaN in WGSL `select`/`mix`.
                    lines.push(String::from(
                        "vec4 linearToOutputTexel( vec4 value ) { vec3 safeRgb = max( value.rgb, vec3( 0.0 ) ); return vec4( mix( pow( safeRgb, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), safeRgb * 12.92, vec3( lessThanEqual( safeRgb, vec3( 0.0031308 ) ) ) ), value.a ); }",
                    ));
                } else {
                    lines.push(String::from(
                        "vec4 linearToOutputTexel( vec4 value ) { return value; }",
                    ));
                }
                lines.push(String::from(
                    "float luminance( const in vec3 rgb ) { const vec3 weights = vec3( 0.2126729, 0.7151522, 0.0721750 ); return dot( weights, rgb ); }",
                ));
            }
        }
        ShaderStage::Compute => {}
    }
    lines.join("\n")
}

/// Assembles a Three.js stage (prefix + source) and runs full [`preprocess_essl`].
///
/// The prefix lines are attributed to `<three_prefix>` while the application/ShaderLib
/// lines keep exact 1-based line numbers under `root_name`.
///
/// # Errors
/// Returns [`EsslDiagnostic`] with mapped `SourceOrigin` and include stack on error.
pub fn assemble_three_program_stage(
    root_name: &str,
    source: &str,
    stage: ShaderStage,
    chunks: &ChunkTable,
    opts: &ProgramAssemblyOptions,
) -> Result<PreprocessedShader, EsslDiagnostic> {
    let prefix = build_three_prefix(stage, opts);
    let mut tagged_lines: Vec<(String, SourceOrigin, Vec<SourceOrigin>)> = Vec::new();
    if !prefix.is_empty() {
        for (i, line) in strip_comments_and_splice(&prefix).into_iter().enumerate() {
            tagged_lines.push((
                line,
                SourceOrigin::new("<three_prefix>", u32::try_from(i + 1).unwrap_or(u32::MAX)),
                Vec::new(),
            ));
        }
    }
    // Strip any leading `#version` from prefix if user source itself supplies `#version` in raw mode.
    let user_has_version = opts.is_raw_shader
        && source
            .lines()
            .any(|l| l.trim_start().starts_with("#version"));
    if user_has_version {
        tagged_lines.retain(|(l, _, _)| !l.trim_start().starts_with("#version"));
    }

    for (i, line) in strip_comments_and_splice(source).into_iter().enumerate() {
        tagged_lines.push((
            line,
            SourceOrigin::new(root_name, u32::try_from(i + 1).unwrap_or(u32::MAX)),
            Vec::new(),
        ));
    }

    let mut included_chunks = Vec::new();
    let mut active_stack = Vec::new();
    let mut expanded = Vec::new();
    expand_includes_in_lines(
        tagged_lines,
        chunks,
        &mut active_stack,
        &mut included_chunks,
        &mut expanded,
    )?;

    // Apply Three.js WebGLProgram light/clipping numeric substitutions (token-safe, not substring!).
    for (line, _, _) in &mut expanded {
        *line = replace_three_numeric_tokens(line, &opts.light_nums, &opts.clipping_nums);
    }

    // Apply `#pragma unroll_loop_start` ... `#pragma unroll_loop_end`.
    let unrolled = unroll_pragmas(expanded)?;

    run_directives_and_macros(unrolled, included_chunks)
}

/// Preprocesses standalone ESSL source against `chunks` with optional initial defines.
///
/// # Errors
/// Returns [`EsslDiagnostic`] on invalid directive, cycle, unknown chunk, or `#error`.
pub fn preprocess_essl(
    root_name: &str,
    source: &str,
    chunks: &ChunkTable,
    defines: &BTreeMap<String, String>,
) -> Result<PreprocessedShader, EsslDiagnostic> {
    let opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        defines: defines.clone(),
        ..ProgramAssemblyOptions::default()
    };
    assemble_three_program_stage(root_name, source, ShaderStage::Vertex, chunks, &opts)
}

fn skip_js_ws_and_comments(src: &str, mut i: usize) -> usize {
    let bytes = src.as_bytes();
    while i < bytes.len() {
        let ch = match src[i..].chars().next() {
            Some(c) => c,
            None => break,
        };
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = if i + 1 < bytes.len() {
                i + 2
            } else {
                bytes.len()
            };
            continue;
        }
        break;
    }
    i
}

fn read_js_ident(src: &str, i: usize) -> Option<(&str, usize)> {
    let mut end = i;
    for (rel, ch) in src[i..].char_indices() {
        let ok = if rel == 0 {
            ch.is_ascii_alphabetic() || ch == '_' || ch == '$'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'
        };
        if !ok {
            break;
        }
        end = i + rel + ch.len_utf8();
    }
    (end > i).then_some((&src[i..end], end))
}

fn find_js_export_rhs(js_source: &str, export_name: Option<&str>) -> Option<usize> {
    let bytes = js_source.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        i = skip_js_ws_and_comments(js_source, i);
        if i >= bytes.len() {
            break;
        }
        // Skip quoted strings and template literals so `export const ...` inside text is ignored.
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 1;
                    if let Some(c) = js_source[i..].chars().next() {
                        i += c.len_utf8();
                    }
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                if let Some(c) = js_source[i..].chars().next() {
                    i += c.len_utf8();
                }
            }
            continue;
        }
        if let Some((kw, after_kw)) = read_js_ident(js_source, i) {
            if kw == "export" {
                let p = skip_js_ws_and_comments(js_source, after_kw);
                if let Some(target_name) = export_name {
                    if let Some((decl_kw, after_decl)) = read_js_ident(js_source, p)
                        && matches!(decl_kw, "const" | "let" | "var")
                    {
                        let p2 = skip_js_ws_and_comments(js_source, after_decl);
                        if let Some((ident, after_ident)) = read_js_ident(js_source, p2)
                            && ident == target_name
                        {
                            let p3 = skip_js_ws_and_comments(js_source, after_ident);
                            if bytes.get(p3) == Some(&b'=') && bytes.get(p3 + 1) != Some(&b'=') {
                                return Some(p3 + 1);
                            }
                        }
                    }
                } else if let Some((decl_kw, after_decl)) = read_js_ident(js_source, p)
                    && decl_kw == "default"
                {
                    return Some(after_decl);
                }
            }
            i = after_kw;
            continue;
        }
        i += js_source[i..].chars().next()?.len_utf8();
    }
    None
}

/// Extracts a GLSL string exported inside a pinned Three.js `ShaderChunk/*.glsl.js`
/// (`export default /* glsl */\`...\`;`) or named export (`export const vertex = /* glsl */\`...\`;`).
#[must_use]
pub fn extract_js_glsl_template(js_source: &str, export_name: Option<&str>) -> Option<String> {
    let rhs_start = find_js_export_rhs(js_source, export_name)?;
    let open = skip_js_ws_and_comments(js_source, rhs_start);
    if js_source.as_bytes().get(open) != Some(&b'`') {
        return None;
    }
    let tail = &js_source[open..];
    let mut i = 1;
    let mut out = String::new();
    while i < tail.len() {
        let ch = tail[i..].chars().next()?;
        if ch == '\\' {
            let next_idx = i + 1;
            if let Some(next_ch) = tail[next_idx..].chars().next() {
                match next_ch {
                    '`' => out.push('`'),
                    '\\' => out.push('\\'),
                    '$' => out.push('$'),
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => {}
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
                i = next_idx + next_ch.len_utf8();
                continue;
            }
        }
        if ch == '`' {
            return Some(out);
        }
        if ch != '\r' {
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    None
}

/// Strips `//` and `/* ... */` comments and joins trailing `\` continuations while
/// preserving exact 1-based line indices (continuations emit empty placeholder lines).
fn strip_comments_and_splice(input: &str) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    let mut stripped = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\r' {
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            stripped.push(' ');
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                if chars[i] == '\n' {
                    stripped.push('\n');
                }
                i += 1;
            }
            if i + 1 < chars.len() {
                i += 2;
            } else {
                i = chars.len();
            }
            continue;
        }
        stripped.push(c);
        i += 1;
    }

    let raw_lines: Vec<&str> = stripped.split('\n').collect();
    let mut out = Vec::with_capacity(raw_lines.len());
    let mut idx = 0;
    while idx < raw_lines.len() {
        let mut combined = String::from(raw_lines[idx]);
        let mut blanks = 0usize;
        while combined.ends_with('\\') && idx + 1 < raw_lines.len() {
            combined.pop();
            idx += 1;
            combined.push_str(raw_lines[idx]);
            blanks += 1;
        }
        out.push(combined);
        for _ in 0..blanks {
            out.push(String::new());
        }
        idx += 1;
    }
    out
}

fn parse_include_directive(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix('#')?.trim_start();
    let after = rest.strip_prefix("include")?.trim_start();
    if let Some(inner) = after.strip_prefix('<') {
        let end = inner.find('>')?;
        let trailing = inner[end + 1..].trim();
        if trailing.is_empty() {
            return Some(inner[..end].trim());
        }
    }
    None
}

fn expand_includes_in_lines(
    lines: Vec<(String, SourceOrigin, Vec<SourceOrigin>)>,
    chunks: &ChunkTable,
    active_names: &mut Vec<String>,
    included_order: &mut Vec<String>,
    out: &mut Vec<(String, SourceOrigin, Vec<SourceOrigin>)>,
) -> Result<(), EsslDiagnostic> {
    for (line, origin, stack) in lines {
        if let Some(chunk_name) = parse_include_directive(&line) {
            if chunk_name.is_empty() {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    "empty #include <> directive",
                    Some(origin),
                    stack,
                ));
            }
            if active_names.iter().any(|n| n == chunk_name) {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    format!("circular #include <{chunk_name}> detected"),
                    Some(origin),
                    stack,
                ));
            }
            if active_names.len() >= MAX_INCLUDE_DEPTH {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    format!(
                        "#include depth limit ({MAX_INCLUDE_DEPTH}) exceeded at <{chunk_name}>"
                    ),
                    Some(origin),
                    stack,
                ));
            }
            let Some(chunk_src) = chunks.get(chunk_name) else {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    format!("unknown Three.js ShaderChunk in #include <{chunk_name}>"),
                    Some(origin),
                    stack,
                ));
            };
            if !included_order.iter().any(|n| n == chunk_name) {
                included_order.push(chunk_name.to_string());
            }
            let mut next_stack = stack;
            next_stack.push(origin);
            active_names.push(chunk_name.to_string());
            let child_lines = strip_comments_and_splice(chunk_src)
                .into_iter()
                .enumerate()
                .map(|(i, l)| {
                    (
                        l,
                        SourceOrigin::new(chunk_name, u32::try_from(i + 1).unwrap_or(u32::MAX)),
                        next_stack.clone(),
                    )
                })
                .collect();
            expand_includes_in_lines(child_lines, chunks, active_names, included_order, out)?;
            active_names.pop();
        } else {
            out.push((line, origin, stack));
        }
    }
    Ok(())
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn replace_three_numeric_tokens(
    line: &str,
    lights: &LightCounts,
    clipping: &ClippingCounts,
) -> String {
    let mut out = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            let replacement = match ident.as_str() {
                "NUM_SUN_LIGHTS" => Some(lights.num_sun_lights),
                "NUM_DIR_LIGHTS" => Some(lights.num_dir_lights),
                "NUM_SPOT_LIGHTS" => Some(lights.num_spot_lights),
                "NUM_SPOT_LIGHT_MAPS" => Some(lights.num_spot_light_maps),
                "NUM_SPOT_LIGHT_COORDS" => Some(lights.num_spot_light_coords),
                "NUM_RECT_AREA_LIGHTS" => Some(lights.num_rect_area_lights),
                "NUM_POINT_LIGHTS" => Some(lights.num_point_lights),
                "NUM_HEMI_LIGHTS" => Some(lights.num_hemi_lights),
                "NUM_SUN_LIGHT_SHADOWS" => Some(lights.num_sun_light_shadows),
                "NUM_DIR_LIGHT_SHADOWS" => Some(lights.num_dir_light_shadows),
                "NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS" => Some(lights.num_spot_light_shadows_with_maps),
                "NUM_SPOT_LIGHT_SHADOWS" => Some(lights.num_spot_light_shadows),
                "NUM_POINT_LIGHT_SHADOWS" => Some(lights.num_point_light_shadows),
                "NUM_CLIPPING_PLANES" => Some(clipping.num_clipping_planes),
                "UNION_CLIPPING_PLANES" => Some(clipping.union_clipping_planes),
                _ => None,
            };
            if let Some(num) = replacement {
                out.push_str(&num.to_string());
            } else {
                out.push_str(&ident);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Token-based `#pragma unroll_loop_start` ... `#pragma unroll_loop_end` unroller
/// matching Three.js r186 `WebGLProgram.unrollLoops`.
fn unroll_pragmas(
    lines: Vec<(String, SourceOrigin, Vec<SourceOrigin>)>,
) -> Result<Vec<(String, SourceOrigin, Vec<SourceOrigin>)>, EsslDiagnostic> {
    let mut out = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].0.trim();
        if trimmed == "#pragma unroll_loop_start" {
            let start_origin = lines[i].1.clone();
            let start_stack = lines[i].2.clone();
            i += 1;
            let mut block = Vec::new();
            let mut found_end = false;
            while i < lines.len() {
                if lines[i].0.trim() == "#pragma unroll_loop_end" {
                    found_end = true;
                    i += 1;
                    break;
                }
                block.push(lines[i].clone());
                i += 1;
            }
            if !found_end {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    "unterminated #pragma unroll_loop_start (missing #pragma unroll_loop_end)",
                    Some(start_origin),
                    start_stack,
                ));
            }
            let joined: String = block
                .iter()
                .map(|(l, _, _)| l.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let Some((loop_var, start_val, end_val, body)) = parse_unroll_for_loop(&joined) else {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    "unsupported loop header inside #pragma unroll_loop_start",
                    Some(start_origin),
                    start_stack,
                ));
            };
            let iter_count = end_val.saturating_sub(start_val);
            if iter_count > MAX_UNROLL_ITERATIONS {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    format!(
                        "#pragma unroll_loop iteration count ({iter_count}) exceeds limit ({MAX_UNROLL_ITERATIONS})"
                    ),
                    Some(start_origin),
                    start_stack,
                ));
            }
            let body_origin = block
                .first()
                .map_or_else(|| start_origin.clone(), |(_, o, _)| o.clone());
            for iter_idx in start_val..end_val {
                let iter_str = iter_idx.to_string();
                let with_index = replace_bracketed_index_token(&body, &loop_var, &iter_str);
                let substituted =
                    replace_ident_token(&with_index, "UNROLLED_LOOP_INDEX", &iter_str);
                for (offset, b_line) in substituted.split('\n').enumerate() {
                    let origin = SourceOrigin::new(
                        body_origin.chunk.clone(),
                        body_origin
                            .line
                            .saturating_add(u32::try_from(offset).unwrap_or(0)),
                    );
                    out.push((b_line.to_string(), origin, start_stack.clone()));
                }
            }
        } else {
            out.push(lines[i].clone());
            i += 1;
        }
    }
    Ok(out)
}

fn parse_unroll_for_loop(src: &str) -> Option<(String, i64, i64, String)> {
    let trimmed = src.trim();
    let after_for = trimmed.strip_prefix("for")?.trim_start();
    let after_lp = after_for.strip_prefix('(')?;
    let rp = after_lp.find(')')?;
    let header = &after_lp[..rp];
    let rest = after_lp[rp + 1..].trim();
    let inner = rest.strip_prefix('{')?.strip_suffix('}')?;
    let parts: Vec<&str> = header.split(';').collect();
    if parts.len() != 3 {
        return None;
    }
    let (lhs_init, rhs_init) = parts[0].split_once('=')?;
    let loop_var = lhs_init.split_whitespace().last()?.to_string();
    if loop_var.is_empty() || !loop_var.chars().all(is_ident_cont) {
        return None;
    }
    let start_val: i64 = rhs_init.trim().parse().ok()?;
    let cond = parts[1].trim();
    let end_val: i64 = if let Some((c_lhs, c_rhs)) = cond.split_once("<=") {
        if c_lhs.trim() != loop_var {
            return None;
        }
        c_rhs.trim().parse::<i64>().ok()?.checked_add(1)?
    } else {
        let (c_lhs, c_rhs) = cond.split_once('<')?;
        if c_lhs.trim() != loop_var {
            return None;
        }
        c_rhs.trim().parse::<i64>().ok()?
    };
    let step: String = parts[2].chars().filter(|c| !c.is_whitespace()).collect();
    if step != format!("{loop_var}++")
        && step != format!("++{loop_var}")
        && step != format!("{loop_var}+=1")
    {
        return None;
    }
    Some((loop_var, start_val, end_val, inner.to_string()))
}

/// Replaces `[ <var> ]` (matching pinned Three.js r186 `WebGLProgram.loopReplacer`
/// `/\[\s*i\s*\]/g`) without rewriting unrelated variable or member names.
fn replace_bracketed_index_token(src: &str, var: &str, replacement: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_whitespace() {
                j += 1;
            }
            let id_start = j;
            while j < chars.len() && is_ident_cont(chars[j]) {
                j += 1;
            }
            let ident: String = chars[id_start..j].iter().collect();
            while j < chars.len() && chars[j].is_ascii_whitespace() {
                j += 1;
            }
            if ident == var && j < chars.len() && chars[j] == ']' {
                out.push_str("[ ");
                out.push_str(replacement);
                out.push_str(" ]");
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn replace_ident_token(src: &str, target: &str, replacement: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if ident == target {
                out.push_str(replacement);
            } else {
                out.push_str(&ident);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn run_directives_and_macros(
    lines: Vec<(String, SourceOrigin, Vec<SourceOrigin>)>,
    included_chunks: Vec<String>,
) -> Result<PreprocessedShader, EsslDiagnostic> {
    let mut macros: BTreeMap<String, MacroDef> = BTreeMap::new();
    let mut cond_stack: Vec<CondFrame> = Vec::new();
    let mut out_lines: Vec<String> = Vec::new();
    let mut line_map = LineMap::default();
    let mut version: Option<VersionDirective> = None;
    let mut extensions: Vec<ExtensionDirective> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut line_override: Option<(String, i64)> = None;

    let is_active = |stack: &[CondFrame]| stack.last().map_or(true, |f| f.currently_active);

    for (raw_line, raw_origin, include_stack) in lines {
        let origin = if let Some((ref chunk_ov, delta)) = line_override {
            let adjusted = i64::from(raw_origin.line).saturating_add(delta).max(1);
            SourceOrigin::new(
                chunk_ov.clone(),
                u32::try_from(adjusted).unwrap_or(u32::MAX),
            )
        } else {
            raw_origin
        };
        let trimmed = raw_line.trim_start();
        if let Some(after_hash) = trimmed.strip_prefix('#') {
            let after_hash = after_hash.trim_start();
            let (directive, rest) = split_ident_head(after_hash);
            match directive {
                "" => {} // Null directive `#`
                "ifdef" => {
                    let parent = is_active(&cond_stack);
                    let name = rest.split_whitespace().next().unwrap_or("");
                    if name.is_empty() {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "#ifdef requires a macro identifier",
                            Some(origin),
                            include_stack,
                        ));
                    }
                    let take = parent && macros.contains_key(name);
                    cond_stack.push(CondFrame {
                        parent_active: parent,
                        any_taken: take,
                        currently_active: take,
                        seen_else: false,
                        line: origin.line,
                    });
                }
                "ifndef" => {
                    let parent = is_active(&cond_stack);
                    let name = rest.split_whitespace().next().unwrap_or("");
                    if name.is_empty() {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "#ifndef requires a macro identifier",
                            Some(origin),
                            include_stack,
                        ));
                    }
                    let take = parent && !macros.contains_key(name);
                    cond_stack.push(CondFrame {
                        parent_active: parent,
                        any_taken: take,
                        currently_active: take,
                        seen_else: false,
                        line: origin.line,
                    });
                }
                "if" => {
                    let parent = is_active(&cond_stack);
                    let take = if parent {
                        eval_if_expr(rest, &macros, &origin, &include_stack)? != 0
                    } else {
                        false
                    };
                    cond_stack.push(CondFrame {
                        parent_active: parent,
                        any_taken: take,
                        currently_active: take,
                        seen_else: false,
                        line: origin.line,
                    });
                }
                "elif" => {
                    let Some(top) = cond_stack.last_mut() else {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "unexpected #elif without matching #if",
                            Some(origin),
                            include_stack,
                        ));
                    };
                    if top.seen_else {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "#elif after #else is invalid",
                            Some(origin),
                            include_stack,
                        ));
                    }
                    if top.parent_active && !top.any_taken {
                        let take = eval_if_expr(rest, &macros, &origin, &include_stack)? != 0;
                        top.currently_active = take;
                        if take {
                            top.any_taken = true;
                        }
                    } else {
                        top.currently_active = false;
                    }
                }
                "else" => {
                    let Some(top) = cond_stack.last_mut() else {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "unexpected #else without matching #if",
                            Some(origin),
                            include_stack,
                        ));
                    };
                    if top.seen_else {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "duplicate #else in conditional block",
                            Some(origin),
                            include_stack,
                        ));
                    }
                    top.seen_else = true;
                    top.currently_active = top.parent_active && !top.any_taken;
                    if top.currently_active {
                        top.any_taken = true;
                    }
                }
                "endif" => {
                    if cond_stack.pop().is_none() {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "unexpected #endif without matching #if",
                            Some(origin),
                            include_stack,
                        ));
                    }
                }
                _ if !is_active(&cond_stack) => {}
                "define" => {
                    let (name, def) = parse_define(rest, &origin, &include_stack)?;
                    macros.insert(name, def);
                }
                "undef" => {
                    let name = rest.split_whitespace().next().unwrap_or("");
                    if name.is_empty() {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            "#undef requires a macro identifier",
                            Some(origin),
                            include_stack,
                        ));
                    }
                    macros.remove(name);
                }
                "version" => {
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    let Some(ver_num) = parts.first().and_then(|s| s.parse::<u32>().ok()) else {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            format!("invalid #version directive: `{rest}`"),
                            Some(origin),
                            include_stack,
                        ));
                    };
                    let profile = parts.get(1).map(|s| (*s).to_string());
                    version = Some(VersionDirective {
                        version: ver_num,
                        profile,
                        origin,
                    });
                }
                "extension" => {
                    let Some((name_part, beh_part)) = rest.split_once(':') else {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            format!("invalid #extension directive (missing `:`): `{rest}`"),
                            Some(origin),
                            include_stack,
                        ));
                    };
                    extensions.push(ExtensionDirective {
                        name: name_part.trim().to_string(),
                        behavior: beh_part.trim().to_string(),
                        origin,
                    });
                }
                "line" => {
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    if let Some(new_line) = parts.first().and_then(|s| s.parse::<i64>().ok()) {
                        let new_chunk = parts
                            .get(1)
                            .map(|s| s.trim_matches('"').to_string())
                            .unwrap_or_else(|| origin.chunk.clone());
                        let delta = new_line - i64::from(origin.line) - 1;
                        line_override = Some((new_chunk, delta));
                    }
                }
                "error" => {
                    return Err(EsslDiagnostic::new(
                        "preprocess",
                        format!("#error {}", rest.trim()),
                        Some(origin),
                        include_stack,
                    ));
                }
                "pragma" => {
                    warnings.push(format!(
                        "retained/ignored pragma `{}` at {}:{}",
                        rest.trim(),
                        origin.chunk,
                        origin.line
                    ));
                }
                other => {
                    return Err(EsslDiagnostic::new(
                        "preprocess",
                        format!("unsupported preprocessor directive `#{other}`"),
                        Some(origin),
                        include_stack,
                    ));
                }
            }
            continue;
        }

        if !is_active(&cond_stack) {
            continue;
        }
        let expanded = expand_macros(&raw_line, &macros, &mut BTreeSet::new(), 0);
        out_lines.push(expanded);
        line_map.push(origin, include_stack);
    }

    if let Some(unclosed) = cond_stack.last() {
        return Err(EsslDiagnostic::new(
            "preprocess",
            format!(
                "unterminated #if/#ifdef block opened at line {}",
                unclosed.line
            ),
            None,
            Vec::new(),
        ));
    }

    Ok(PreprocessedShader {
        source: out_lines.join("\n"),
        line_map,
        version,
        extensions,
        defined_macros: macros.keys().cloned().collect(),
        included_chunks,
        warnings,
    })
}

fn split_ident_head(s: &str) -> (&str, &str) {
    let end = s
        .char_indices()
        .find(|(_, c)| !is_ident_cont(*c))
        .map_or(s.len(), |(idx, _)| idx);
    (&s[..end], &s[end..])
}

fn parse_define(
    rest: &str,
    origin: &SourceOrigin,
    stack: &[SourceOrigin],
) -> Result<(String, MacroDef), EsslDiagnostic> {
    let trimmed = rest.trim_start();
    let (name, after_name) = split_ident_head(trimmed);
    if name.is_empty() || !name.chars().next().is_some_and(is_ident_start) {
        return Err(EsslDiagnostic::new(
            "preprocess",
            "expected macro name after #define",
            Some(origin.clone()),
            stack.to_vec(),
        ));
    }
    // Function-like macro ONLY when `(` immediately follows the macro name with NO whitespace!
    if let Some(after_lp) = after_name.strip_prefix('(') {
        let Some(rp) = after_lp.find(')') else {
            return Err(EsslDiagnostic::new(
                "preprocess",
                format!("unterminated parameter list in #define {name}(...)"),
                Some(origin.clone()),
                stack.to_vec(),
            ));
        };
        let params_raw = after_lp[..rp].trim();
        let params = if params_raw.is_empty() {
            Vec::new()
        } else {
            params_raw
                .split(',')
                .map(|p| p.trim().to_string())
                .collect()
        };
        let body = after_lp[rp + 1..].trim().to_string();
        Ok((
            name.to_string(),
            MacroDef {
                params: Some(params),
                body,
            },
        ))
    } else {
        Ok((
            name.to_string(),
            MacroDef {
                params: None,
                body: after_name.trim().to_string(),
            },
        ))
    }
}

fn expand_macros(
    input: &str,
    macros: &BTreeMap<String, MacroDef>,
    disabled: &mut BTreeSet<String>,
    depth: usize,
) -> String {
    if depth >= MAX_MACRO_EXPANSION_DEPTH || macros.is_empty() {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if !disabled.contains(&ident)
                && let Some(def) = macros.get(&ident)
            {
                if let Some(ref params) = def.params {
                    let mut look = i;
                    while look < chars.len() && chars[look].is_ascii_whitespace() {
                        look += 1;
                    }
                    if look < chars.len()
                        && chars[look] == '('
                        && let Some((raw_args, after_rp)) = split_macro_call_args(&chars, look)
                        && (raw_args.len() == params.len()
                            || (params.is_empty()
                                && raw_args.len() == 1
                                && raw_args[0].trim().is_empty()))
                    {
                        let expanded_args: Vec<String> = raw_args
                            .iter()
                            .map(|a| expand_macros(a.trim(), macros, disabled, depth + 1))
                            .collect();
                        let substituted = substitute_params(&def.body, params, &expanded_args);
                        let pasted = apply_token_paste(&substituted);
                        disabled.insert(ident.clone());
                        let rescanned = expand_macros(&pasted, macros, disabled, depth + 1);
                        disabled.remove(&ident);
                        out.push_str(&rescanned);
                        i = after_rp;
                        continue;
                    }
                } else {
                    disabled.insert(ident.clone());
                    let rescanned = expand_macros(&def.body, macros, disabled, depth + 1);
                    disabled.remove(&ident);
                    out.push_str(&rescanned);
                    continue;
                }
            }
            out.push_str(&ident);
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn split_macro_call_args(chars: &[char], lp_idx: usize) -> Option<(Vec<String>, usize)> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    let mut i = lp_idx + 1;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '(' => {
                depth += 1;
                cur.push(c);
            }
            ')' => {
                if depth == 0 {
                    args.push(cur);
                    return Some((args, i + 1));
                }
                depth -= 1;
                cur.push(c);
            }
            ',' if depth == 0 => {
                args.push(cur);
                cur = String::new();
            }
            _ => cur.push(c),
        }
        i += 1;
    }
    None
}

fn substitute_params(body: &str, params: &[String], args: &[String]) -> String {
    if params.is_empty() {
        return body.to_string();
    }
    let chars: Vec<char> = body.chars().collect();
    let mut out = String::with_capacity(body.len());
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if let Some(pos) = params.iter().position(|p| p == &ident) {
                out.push_str(&args[pos]);
            } else {
                out.push_str(&ident);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn apply_token_paste(s: &str) -> String {
    if !s.contains("##") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'#' && bytes[i + 1] == b'#' {
            while out.ends_with(|c: char| c.is_ascii_whitespace()) {
                out.pop();
            }
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Evaluates a C/ESSL `#if` / `#elif` constant integer expression.
fn eval_if_expr(
    raw: &str,
    macros: &BTreeMap<String, MacroDef>,
    origin: &SourceOrigin,
    stack: &[SourceOrigin],
) -> Result<i64, EsslDiagnostic> {
    let with_defined = resolve_defined_ops(raw, macros, origin, stack)?;
    let expanded = expand_macros(&with_defined, macros, &mut BTreeSet::new(), 0);
    let tokens = tokenize_expr(&expanded, origin, stack)?;
    let mut parser = ExprParser {
        tokens: &tokens,
        pos: 0,
        origin,
        stack,
    };
    let val = parser.parse_ternary(true)?;
    if parser.pos < parser.tokens.len() {
        return Err(EsslDiagnostic::new(
            "preprocess",
            format!("unexpected trailing token in #if expression: `{raw}`"),
            Some(origin.clone()),
            stack.to_vec(),
        ));
    }
    Ok(val)
}

fn resolve_defined_ops(
    raw: &str,
    macros: &BTreeMap<String, MacroDef>,
    origin: &SourceOrigin,
    stack: &[SourceOrigin],
) -> Result<String, EsslDiagnostic> {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < chars.len() {
        if is_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if ident == "defined" {
                while i < chars.len() && chars[i].is_ascii_whitespace() {
                    i += 1;
                }
                let paren = if i < chars.len() && chars[i] == '(' {
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    true
                } else {
                    false
                };
                if i >= chars.len() || !is_ident_start(chars[i]) {
                    return Err(EsslDiagnostic::new(
                        "preprocess",
                        "expected identifier after `defined` in #if expression",
                        Some(origin.clone()),
                        stack.to_vec(),
                    ));
                }
                let n_start = i;
                i += 1;
                while i < chars.len() && is_ident_cont(chars[i]) {
                    i += 1;
                }
                let name: String = chars[n_start..i].iter().collect();
                if paren {
                    while i < chars.len() && chars[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i >= chars.len() || chars[i] != ')' {
                        return Err(EsslDiagnostic::new(
                            "preprocess",
                            format!("missing `)` after `defined({name}`"),
                            Some(origin.clone()),
                            stack.to_vec(),
                        ));
                    }
                    i += 1;
                }
                out.push(if macros.contains_key(&name) { '1' } else { '0' });
                continue;
            }
            out.push_str(&ident);
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ExprTok {
    Num(i64),
    LParen,
    RParen,
    OrOr,
    AndAnd,
    Pipe,
    Caret,
    Amp,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Shl,
    Shr,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Tilde,
    Question,
    Colon,
}

fn tokenize_expr(
    s: &str,
    origin: &SourceOrigin,
    stack: &[SourceOrigin],
) -> Result<Vec<ExprTok>, EsslDiagnostic> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            let trimmed = raw.trim_end_matches(['u', 'U', 'l', 'L']);
            let parsed = if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                i64::from_str_radix(hex, 16)
            } else if trimmed.len() > 1 && trimmed.starts_with('0') {
                i64::from_str_radix(&trimmed[1..], 8)
            } else {
                trimmed.parse::<i64>()
            };
            let val = parsed.map_err(|_| {
                EsslDiagnostic::new(
                    "preprocess",
                    format!("invalid integer literal `{raw}` in #if expression"),
                    Some(origin.clone()),
                    stack.to_vec(),
                )
            })?;
            out.push(ExprTok::Num(val));
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            while i < chars.len() && is_ident_cont(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            // Per ESSL/C spec, remaining undefined identifiers in #if evaluate to 0 (`true` -> 1).
            out.push(ExprTok::Num(if ident == "true" { 1 } else { 0 }));
            continue;
        }
        let next = chars.get(i + 1).copied();
        let tok = match (c, next) {
            ('|', Some('|')) => {
                i += 2;
                ExprTok::OrOr
            }
            ('&', Some('&')) => {
                i += 2;
                ExprTok::AndAnd
            }
            ('=', Some('=')) => {
                i += 2;
                ExprTok::EqEq
            }
            ('!', Some('=')) => {
                i += 2;
                ExprTok::BangEq
            }
            ('<', Some('=')) => {
                i += 2;
                ExprTok::LtEq
            }
            ('>', Some('=')) => {
                i += 2;
                ExprTok::GtEq
            }
            ('<', Some('<')) => {
                i += 2;
                ExprTok::Shl
            }
            ('>', Some('>')) => {
                i += 2;
                ExprTok::Shr
            }
            ('(', _) => {
                i += 1;
                ExprTok::LParen
            }
            (')', _) => {
                i += 1;
                ExprTok::RParen
            }
            ('|', _) => {
                i += 1;
                ExprTok::Pipe
            }
            ('^', _) => {
                i += 1;
                ExprTok::Caret
            }
            ('&', _) => {
                i += 1;
                ExprTok::Amp
            }
            ('<', _) => {
                i += 1;
                ExprTok::Lt
            }
            ('>', _) => {
                i += 1;
                ExprTok::Gt
            }
            ('+', _) => {
                i += 1;
                ExprTok::Plus
            }
            ('-', _) => {
                i += 1;
                ExprTok::Minus
            }
            ('*', _) => {
                i += 1;
                ExprTok::Star
            }
            ('/', _) => {
                i += 1;
                ExprTok::Slash
            }
            ('%', _) => {
                i += 1;
                ExprTok::Percent
            }
            ('!', _) => {
                i += 1;
                ExprTok::Bang
            }
            ('~', _) => {
                i += 1;
                ExprTok::Tilde
            }
            ('?', _) => {
                i += 1;
                ExprTok::Question
            }
            (':', _) => {
                i += 1;
                ExprTok::Colon
            }
            _ => {
                return Err(EsslDiagnostic::new(
                    "preprocess",
                    format!("unexpected character `{c}` in #if expression"),
                    Some(origin.clone()),
                    stack.to_vec(),
                ));
            }
        };
        out.push(tok);
    }
    Ok(out)
}

struct ExprParser<'a> {
    tokens: &'a [ExprTok],
    pos: usize,
    origin: &'a SourceOrigin,
    stack: &'a [SourceOrigin],
}

impl ExprParser<'_> {
    fn peek(&self) -> Option<&ExprTok> {
        self.tokens.get(self.pos)
    }

    fn err(&self, msg: impl Into<String>) -> EsslDiagnostic {
        EsslDiagnostic::new(
            "preprocess",
            msg,
            Some(self.origin.clone()),
            self.stack.to_vec(),
        )
    }

    fn parse_ternary(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let cond = self.parse_or(eval)?;
        if matches!(self.peek(), Some(ExprTok::Question)) {
            self.pos += 1;
            let then_v = self.parse_ternary(eval && cond != 0)?;
            if !matches!(self.peek(), Some(ExprTok::Colon)) {
                return Err(self.err("expected `:` in ternary #if expression"));
            }
            self.pos += 1;
            let else_v = self.parse_ternary(eval && cond == 0)?;
            Ok(if cond != 0 { then_v } else { else_v })
        } else {
            Ok(cond)
        }
    }

    fn parse_or(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_and(eval)?;
        while matches!(self.peek(), Some(ExprTok::OrOr)) {
            self.pos += 1;
            let rhs = self.parse_and(eval && lhs == 0)?;
            lhs = i64::from(lhs != 0 || rhs != 0);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_bitor(eval)?;
        while matches!(self.peek(), Some(ExprTok::AndAnd)) {
            self.pos += 1;
            let rhs = self.parse_bitor(eval && lhs != 0)?;
            lhs = i64::from(lhs != 0 && rhs != 0);
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_bitxor(eval)?;
        while matches!(self.peek(), Some(ExprTok::Pipe)) {
            self.pos += 1;
            lhs |= self.parse_bitxor(eval)?;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_bitand(eval)?;
        while matches!(self.peek(), Some(ExprTok::Caret)) {
            self.pos += 1;
            lhs ^= self.parse_bitand(eval)?;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_eq(eval)?;
        while matches!(self.peek(), Some(ExprTok::Amp)) {
            self.pos += 1;
            lhs &= self.parse_eq(eval)?;
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_rel(eval)?;
        loop {
            match self.peek() {
                Some(ExprTok::EqEq) => {
                    self.pos += 1;
                    lhs = i64::from(lhs == self.parse_rel(eval)?);
                }
                Some(ExprTok::BangEq) => {
                    self.pos += 1;
                    lhs = i64::from(lhs != self.parse_rel(eval)?);
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_rel(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_shift(eval)?;
        loop {
            match self.peek() {
                Some(ExprTok::Lt) => {
                    self.pos += 1;
                    lhs = i64::from(lhs < self.parse_shift(eval)?);
                }
                Some(ExprTok::LtEq) => {
                    self.pos += 1;
                    lhs = i64::from(lhs <= self.parse_shift(eval)?);
                }
                Some(ExprTok::Gt) => {
                    self.pos += 1;
                    lhs = i64::from(lhs > self.parse_shift(eval)?);
                }
                Some(ExprTok::GtEq) => {
                    self.pos += 1;
                    lhs = i64::from(lhs >= self.parse_shift(eval)?);
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_shift(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_add(eval)?;
        loop {
            match self.peek() {
                Some(ExprTok::Shl) => {
                    self.pos += 1;
                    let rhs = self.parse_add(eval)?;
                    let shift = u32::try_from(rhs.clamp(0, 63)).unwrap_or(0);
                    lhs = lhs.wrapping_shl(shift);
                }
                Some(ExprTok::Shr) => {
                    self.pos += 1;
                    let rhs = self.parse_add(eval)?;
                    let shift = u32::try_from(rhs.clamp(0, 63)).unwrap_or(0);
                    lhs = lhs.wrapping_shr(shift);
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_add(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_mul(eval)?;
        loop {
            match self.peek() {
                Some(ExprTok::Plus) => {
                    self.pos += 1;
                    lhs = lhs.wrapping_add(self.parse_mul(eval)?);
                }
                Some(ExprTok::Minus) => {
                    self.pos += 1;
                    lhs = lhs.wrapping_sub(self.parse_mul(eval)?);
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_mul(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        let mut lhs = self.parse_unary(eval)?;
        loop {
            match self.peek() {
                Some(ExprTok::Star) => {
                    self.pos += 1;
                    lhs = lhs.wrapping_mul(self.parse_unary(eval)?);
                }
                Some(ExprTok::Slash) => {
                    self.pos += 1;
                    let rhs = self.parse_unary(eval)?;
                    if rhs == 0 {
                        if eval {
                            return Err(self.err("division by zero in #if expression"));
                        }
                        lhs = 0;
                    } else {
                        lhs = lhs.wrapping_div(rhs);
                    }
                }
                Some(ExprTok::Percent) => {
                    self.pos += 1;
                    let rhs = self.parse_unary(eval)?;
                    if rhs == 0 {
                        if eval {
                            return Err(self.err("modulo by zero in #if expression"));
                        }
                        lhs = 0;
                    } else {
                        lhs = lhs.wrapping_rem(rhs);
                    }
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_unary(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        match self.peek() {
            Some(ExprTok::Plus) => {
                self.pos += 1;
                self.parse_unary(eval)
            }
            Some(ExprTok::Minus) => {
                self.pos += 1;
                Ok(self.parse_unary(eval)?.wrapping_neg())
            }
            Some(ExprTok::Bang) => {
                self.pos += 1;
                Ok(i64::from(self.parse_unary(eval)? == 0))
            }
            Some(ExprTok::Tilde) => {
                self.pos += 1;
                Ok(!self.parse_unary(eval)?)
            }
            _ => self.parse_primary(eval),
        }
    }

    fn parse_primary(&mut self, eval: bool) -> Result<i64, EsslDiagnostic> {
        match self.peek().cloned() {
            Some(ExprTok::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(ExprTok::LParen) => {
                self.pos += 1;
                let v = self.parse_ternary(eval)?;
                if !matches!(self.peek(), Some(ExprTok::RParen)) {
                    return Err(self.err("unmatched `(` in #if expression"));
                }
                self.pos += 1;
                Ok(v)
            }
            _ => Err(self.err("expected integer or `(` in #if expression")),
        }
    }
}
