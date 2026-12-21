//! Explicit coordinate-system, interface, layout, sampler, and primitive-expansion
//! treatments for ESSL 1.00 / 3.00 → WebGPU WGSL translation (Plan §9.4; Bead `7k8.4`).
//!
//! All transformations are opt-in/explicit via [`CoordinateConventionOptions`] so
//! WebGL-authored inputs (e.g. H2 `webgl_marchingcubes.html`) and WebGPU-authored
//! inputs (e.g. H1 `webgpu_performance_renderbundle.html`) apply each conversion
//! **at most once** with a recorded [`TransformEvent`] audit trail.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::normalize::UniformVar;

/// Coordinate-system convention authored by the source Three.js renderer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SourceCoordinateSystem {
    /// WebGPU `[0, 1]` NDC depth (`camera.coordinateSystem = WebGPUCoordinateSystem`, e.g. H1).
    /// No private clip-Z remap is emitted.
    #[default]
    WebGPU,
    /// OpenGL / WebGL `[-1, 1]` NDC depth (`camera.coordinateSystem = WebGLCoordinateSystem`, e.g. H2).
    /// Remaps `gl_Position.z = gl_Position.z * 0.5 + gl_Position.w * 0.5` unless
    /// `projection_already_adjusted` is set (07.8 coordination).
    WebGL,
}

/// Window-space `gl_FragCoord.y` convention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FragCoordYPolicy {
    /// Leave WebGPU top-left `@builtin(position).y` unchanged (`0.5` at top pixel center).
    #[default]
    TopLeftNative,
    /// Convert to OpenGL bottom-left `gl_FragCoord.y` via `f3d_u.f3d_viewport_height - gl_FragCoord.y`.
    /// Injects `float f3d_viewport_height;` into `F3dUniforms` whenever `gl_FragCoord` is referenced.
    BottomLeftFlip,
}

/// Polygon front-face winding convention carried into `GPUPrimitiveState.frontFace`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontFaceWindingPolicy {
    /// Standard counter-clockwise front faces (`frontFace: "ccw"`). Because both OpenGL and
    /// WebGPU place clip-space `+Y` upward, unflipped viewport passes preserve CCW winding.
    #[default]
    CcwFront,
    /// Clockwise front faces (`frontFace: "cw"`), used only when a render pass flips clip-Y.
    CwFrontFlipped,
}

/// Texture vertical orientation (`Texture.flipY`) treatment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TextureFlipYPolicy {
    /// `flipY` is resolved at `copyExternalImageToTexture` / CPU upload time (matches
    /// `WebGPURenderer` default and avoids extra ALU instructions per texture sample).
    #[default]
    HandledAtUpload,
    /// Flip sample coordinate V (`vec2(uv.x, 1.0 - uv.y)`) inside the shader for 2D samplers
    /// listed in `flip_v_samplers` (or all 2D samplers when `flip_v_samplers` is empty).
    FlipSampleV,
}

/// Explicit coordinate-system & builtin-lowering options consumed by
/// [`super::normalize_essl_stage_with_conventions`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoordinateConventionOptions {
    /// Source renderer coordinate convention (`WebGL` vs `WebGPU`).
    pub source_system: SourceCoordinateSystem,
    /// Set `true` when the runtime/07.8 projection matrix upload already converts `[-1, 1] -> [0, 1]`.
    /// Prevents double depth conversion on `SourceCoordinateSystem::WebGL`.
    pub projection_already_adjusted: bool,
    /// `gl_FragCoord.y` window-origin policy.
    pub frag_coord_y: FragCoordYPolicy,
    /// Negate `dFdy(expr)` → `(-dFdy(expr))` to match OpenGL bottom-up window Y derivative sign
    /// (critical for `FLAT_SHADED` `cross(dFdx(vViewPosition), dFdy(vViewPosition))`).
    pub flip_dfdy_sign: bool,
    /// Flip clip-space Y (`gl_Position.y = -gl_Position.y`) at vertex exit (offscreen RT only).
    pub flip_clip_y: bool,
    /// Invert `gl_FrontFacing` → `(!gl_FrontFacing)` when `flip_clip_y` reverses handedness.
    pub invert_front_facing: bool,
    /// Front-face winding policy for the paired `GPUPrimitiveState`.
    pub winding: FrontFaceWindingPolicy,
    /// Vertical texture coordinate orientation policy (`Texture.flipY`).
    pub texture_flip_y: TextureFlipYPolicy,
    /// Optional subset of 2D sampler names to V-flip when `texture_flip_y == FlipSampleV`.
    /// Empty means flip all 2D samplers when `FlipSampleV` is selected.
    pub flip_v_samplers: BTreeSet<String>,
    /// Subtract `f3d_u.f3d_base_instance` from `gl_InstanceIndex` so `gl_InstanceID` stays
    /// zero-based per draw even when `firstInstance != 0` (matching WebGL2).
    pub base_instance_emulation: bool,
    /// Automatically add `flat` qualifier to inter-stage integer varyings (`int`/`uint`/`ivec*`/`uvec*`),
    /// which WGSL strictly requires. Enabled via [`Self::webgl_source`] and [`Self::webgpu_source`].
    pub auto_flat_integer_varyings: bool,
    /// Prune unreachable non-`main` top-level functions via call-graph BFS so dead helpers
    /// (e.g. unused `common.glsl.js` utilities) do not pull dead attributes/uniforms into the interface.
    pub prune_unreachable_functions: bool,
}

impl CoordinateConventionOptions {
    /// Neutral default with WGSL-required integer varying `flat` promotion and dead-function pruning.
    #[must_use]
    pub fn neutral() -> Self {
        Self {
            auto_flat_integer_varyings: true,
            prune_unreachable_functions: true,
            ..Self::default()
        }
    }

    /// Preset for WebGL-authored Three.js sources (e.g. H2 `webgl_marchingcubes.html`):
    /// - Single `[-w, w] -> [0, w]` clip-Z remap (unless `projection_already_adjusted` is set)
    /// - Bottom-left `gl_FragCoord.y` via `f3d_viewport_height - gl_FragCoord.y`
    /// - `dFdy` sign flip for OpenGL bottom-up derivative parity (`FLAT_SHADED`)
    /// - Zero-based `gl_InstanceID` via `int(uint(gl_InstanceIndex) - f3d_u.f3d_base_instance)`
    /// - Automatic `flat` on inter-stage integer varyings
    /// - Unreachable function call-graph pruning
    #[must_use]
    pub fn webgl_source() -> Self {
        Self {
            source_system: SourceCoordinateSystem::WebGL,
            projection_already_adjusted: false,
            frag_coord_y: FragCoordYPolicy::BottomLeftFlip,
            flip_dfdy_sign: true,
            flip_clip_y: false,
            invert_front_facing: false,
            winding: FrontFaceWindingPolicy::CcwFront,
            texture_flip_y: TextureFlipYPolicy::HandledAtUpload,
            flip_v_samplers: BTreeSet::new(),
            base_instance_emulation: true,
            auto_flat_integer_varyings: true,
            prune_unreachable_functions: true,
        }
    }

    /// Preset for `WebGPURenderer`-authored sources (e.g. H1 `webgpu_performance_renderbundle.html`):
    /// - No clip-Z remap (`camera.coordinateSystem == WebGPUCoordinateSystem` already uses `[0, 1]`)
    /// - Native top-left `gl_FragCoord.y` and native `dpdy`
    /// - Automatic `flat` on inter-stage integer varyings + unreachable function pruning
    #[must_use]
    pub fn webgpu_source() -> Self {
        Self {
            source_system: SourceCoordinateSystem::WebGPU,
            projection_already_adjusted: false,
            frag_coord_y: FragCoordYPolicy::TopLeftNative,
            flip_dfdy_sign: false,
            flip_clip_y: false,
            invert_front_facing: false,
            winding: FrontFaceWindingPolicy::CcwFront,
            texture_flip_y: TextureFlipYPolicy::HandledAtUpload,
            flip_v_samplers: BTreeSet::new(),
            base_instance_emulation: true,
            auto_flat_integer_varyings: true,
            prune_unreachable_functions: true,
        }
    }

    /// Returns `true` iff this vertex stage must emit the `gl_Position.z` remap (`[-w, w] -> [0, w]`).
    #[must_use]
    pub const fn should_remap_clip_z(&self) -> bool {
        matches!(self.source_system, SourceCoordinateSystem::WebGL)
            && !self.projection_already_adjusted
    }
}

/// Structured audit record emitted for every coordinate/interface transformation evaluated
/// on a stage (`evidence/15a.4/`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TransformEvent {
    /// Machine-readable transform identifier (e.g. `"clip-depth-z-remap"`, `"frag-coord-y-flip"`).
    pub kind: &'static str,
    /// Whether the stage's emitted GLSL 450 was actually modified.
    pub applied: bool,
    /// Number of sites modified (or `0` when skipped/unreferenced).
    pub sites: usize,
    /// Concise explanation including coordination reason when skipped.
    pub detail: String,
}

impl TransformEvent {
    /// Creates a new [`TransformEvent`].
    #[must_use]
    pub fn new(kind: &'static str, applied: bool, sites: usize, detail: impl Into<String>) -> Self {
        Self {
            kind,
            applied,
            sites,
            detail: detail.into(),
        }
    }
}

/// Single entry in the canonical GLSL sampler & texture-function → WGSL mapping table (7k8.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SamplerFunctionMapping {
    /// GLSL sampler type or texture builtin function.
    pub glsl: &'static str,
    /// Category: `"sampler-type"` or `"texture-fn"`.
    pub category: &'static str,
    /// WGSL texture / builtin equivalent.
    pub wgsl_texture_or_fn: &'static str,
    /// Paired WGSL sampler type (`"none"` for non-filterable integer textures / load-only calls).
    pub wgsl_sampler: &'static str,
    /// Filterability / semantic note.
    pub note: &'static str,
}

/// Complete sampler & texture-function mapping table required by Bead `7k8.4` / Plan §9.4.
pub const SAMPLER_FUNCTION_TABLE: &[SamplerFunctionMapping] = &[
    // Float filterable samplers
    SamplerFunctionMapping {
        glsl: "sampler2D",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_2d<f32>",
        wgsl_sampler: "sampler",
        note: "Split into separate texture_2d<f32> + sampler bindings.",
    },
    SamplerFunctionMapping {
        glsl: "sampler2DArray",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_2d_array<f32>",
        wgsl_sampler: "sampler",
        note: "Split into texture_2d_array<f32> + sampler; layer index converted to i32/u32.",
    },
    SamplerFunctionMapping {
        glsl: "sampler3D",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_3d<f32>",
        wgsl_sampler: "sampler",
        note: "Split into texture_3d<f32> + sampler bindings.",
    },
    SamplerFunctionMapping {
        glsl: "samplerCube",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_cube<f32>",
        wgsl_sampler: "sampler",
        note: "Split into texture_cube<f32> + sampler bindings.",
    },
    // Signed integer non-filterable samplers
    SamplerFunctionMapping {
        glsl: "isampler2D",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_2d<i32>",
        wgsl_sampler: "none",
        note: "Non-filterable integer texture; textureLoad / textureDimensions only (no sampler binding in WGSL).",
    },
    SamplerFunctionMapping {
        glsl: "isampler2DArray",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_2d_array<i32>",
        wgsl_sampler: "none",
        note: "Non-filterable signed integer array texture; textureLoad only.",
    },
    SamplerFunctionMapping {
        glsl: "isampler3D",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_3d<i32>",
        wgsl_sampler: "none",
        note: "Non-filterable signed integer 3D texture; textureLoad only.",
    },
    SamplerFunctionMapping {
        glsl: "isamplerCube",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_cube<i32>",
        wgsl_sampler: "none",
        note: "Non-filterable signed integer cube texture; cube integer dimensions queryable (no hardware cube textureLoad in WGSL).",
    },
    // Unsigned integer non-filterable samplers
    SamplerFunctionMapping {
        glsl: "usampler2D",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_2d<u32>",
        wgsl_sampler: "none",
        note: "Non-filterable unsigned integer texture; textureLoad / textureDimensions only.",
    },
    SamplerFunctionMapping {
        glsl: "usampler2DArray",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_2d_array<u32>",
        wgsl_sampler: "none",
        note: "Non-filterable unsigned integer array texture; textureLoad only.",
    },
    SamplerFunctionMapping {
        glsl: "usampler3D",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_3d<u32>",
        wgsl_sampler: "none",
        note: "Non-filterable unsigned integer 3D texture; textureLoad only.",
    },
    SamplerFunctionMapping {
        glsl: "usamplerCube",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_cube<u32>",
        wgsl_sampler: "none",
        note: "Non-filterable unsigned integer cube texture; textureDimensions only.",
    },
    // Depth / shadow comparison samplers
    SamplerFunctionMapping {
        glsl: "sampler2DShadow",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_depth_2d",
        wgsl_sampler: "sampler_comparison",
        note: "Implicit-LOD compare lowered to mip-0 textureSampleCompareLevel (valid in non-uniform control flow).",
    },
    SamplerFunctionMapping {
        glsl: "samplerCubeShadow",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_depth_cube",
        wgsl_sampler: "sampler_comparison",
        note: "Implicit-LOD compare lowered to mip-0 textureSampleCompareLevel with comparison sampler.",
    },
    SamplerFunctionMapping {
        glsl: "sampler2DArrayShadow",
        category: "sampler-type",
        wgsl_texture_or_fn: "texture_depth_2d_array",
        wgsl_sampler: "sampler_comparison",
        note: "Implicit-LOD compare lowered to mip-0 textureSampleCompareLevel with layer index + comparison sampler.",
    },
    // Texture sampling/query functions
    SamplerFunctionMapping {
        glsl: "texture / texture2D / textureCube",
        category: "texture-fn",
        wgsl_texture_or_fn: "textureSample (or textureSampleCompareLevel for shadow)",
        wgsl_sampler: "sampler / sampler_comparison",
        note: "Color textureSample requires uniform control flow in fragment stage (non-uniformity rewrite is F3D-15b.1); depth compare uses mip-0 textureSampleCompareLevel.",
    },
    SamplerFunctionMapping {
        glsl: "texelFetch",
        category: "texture-fn",
        wgsl_texture_or_fn: "textureLoad",
        wgsl_sampler: "none",
        note: "Unfiltered integer texel fetch with explicit mip level (no sampler needed).",
    },
    SamplerFunctionMapping {
        glsl: "textureSize",
        category: "texture-fn",
        wgsl_texture_or_fn: "textureDimensions",
        wgsl_sampler: "none",
        note: "Returns integer dimensions of mip level (cast to i32 for GLSL ivec* match).",
    },
    SamplerFunctionMapping {
        glsl: "textureLod / texture2DLodEXT / textureCubeLodEXT",
        category: "texture-fn",
        wgsl_texture_or_fn: "textureSampleLevel",
        wgsl_sampler: "sampler",
        note: "Explicit LOD sample; allowed in vertex/compute and non-uniform fragment flow.",
    },
    SamplerFunctionMapping {
        glsl: "textureGrad / texture2DGradEXT / textureCubeGradEXT",
        category: "texture-fn",
        wgsl_texture_or_fn: "textureSampleGrad",
        wgsl_sampler: "sampler",
        note: "Explicit derivative sample; allowed outside uniform control flow.",
    },
    SamplerFunctionMapping {
        glsl: "textureProj / texture2DProj",
        category: "texture-fn",
        wgsl_texture_or_fn: "textureSample(tex, smp, coord.xy / coord.z|w)",
        wgsl_sampler: "sampler",
        note: "WGSL has no projective sampling builtin; lowered to explicit perspective divide helper `f3d_textureProj`.",
    },
];

/// Returns `true` for GLSL signed/unsigned integer scalar & vector types that require
/// `@interpolate(flat)` when passed across vertex→fragment inter-stage boundaries.
#[must_use]
pub fn is_integer_io_type(ty: &str) -> bool {
    matches!(
        ty,
        "int" | "uint" | "ivec2" | "ivec3" | "ivec4" | "uvec2" | "uvec3" | "uvec4"
    )
}

/// Returns `true` for GLSL integer combined samplers (`isampler*` / `usampler*`), which
/// are non-filterable in WebGPU and use `textureLoad` / `textureDimensions` without a sampler.
#[must_use]
pub fn is_integer_sampler_type(ty: &str) -> bool {
    ty.starts_with("isampler") || ty.starts_with("usampler")
}

/// Vertex attribute normalization mapping from Three.js `BufferAttribute` storage
/// to WebGPU `GPUVertexFormat` & WGSL input type (Bead `7k8.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct AttributeNormalizationEntry {
    /// JS typed array kind (`"Float32Array"`, `"Uint8Array"`, `"Int16Array"`, etc.).
    pub typed_array: &'static str,
    /// `BufferAttribute.itemSize` (`1..=4`).
    pub item_size: u8,
    /// `BufferAttribute.normalized`.
    pub normalized: bool,
    /// Target WebGPU `GPUVertexFormat`.
    pub gpu_vertex_format: &'static str,
    /// WGSL vertex-stage input type.
    pub wgsl_type: &'static str,
    /// `true` when WebGPU lacks a native format (e.g. 3-component `u8`/`i8`/`u16`/`i16`)
    /// and upload-time padding to 4 components is required.
    pub requires_cpu_repack: bool,
    /// Padded byte stride per vertex in WebGPU buffer.
    pub gpu_byte_size: u8,
}

/// Canonical vertex attribute normalization table covering Three.js `BufferAttribute` formats.
pub const VERTEX_ATTRIBUTE_NORMALIZATION_TABLE: &[AttributeNormalizationEntry] = &[
    AttributeNormalizationEntry {
        typed_array: "Float32Array",
        item_size: 1,
        normalized: false,
        gpu_vertex_format: "float32",
        wgsl_type: "f32",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Float32Array",
        item_size: 2,
        normalized: false,
        gpu_vertex_format: "float32x2",
        wgsl_type: "vec2<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Float32Array",
        item_size: 3,
        normalized: false,
        gpu_vertex_format: "float32x3",
        wgsl_type: "vec3<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 12,
    },
    AttributeNormalizationEntry {
        typed_array: "Float32Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "float32x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 16,
    },
    AttributeNormalizationEntry {
        typed_array: "Float16Array",
        item_size: 2,
        normalized: false,
        gpu_vertex_format: "float16x2",
        wgsl_type: "vec2<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Float16Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "float16x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint8Array",
        item_size: 2,
        normalized: true,
        gpu_vertex_format: "unorm8x2",
        wgsl_type: "vec2<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 2,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint8Array",
        item_size: 3,
        normalized: true,
        gpu_vertex_format: "unorm8x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: true,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint8Array",
        item_size: 4,
        normalized: true,
        gpu_vertex_format: "unorm8x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint8Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "uint8x4",
        wgsl_type: "vec4<u32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Int8Array",
        item_size: 2,
        normalized: true,
        gpu_vertex_format: "snorm8x2",
        wgsl_type: "vec2<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 2,
    },
    AttributeNormalizationEntry {
        typed_array: "Int8Array",
        item_size: 3,
        normalized: true,
        gpu_vertex_format: "snorm8x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: true,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Int8Array",
        item_size: 4,
        normalized: true,
        gpu_vertex_format: "snorm8x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Int8Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "sint8x4",
        wgsl_type: "vec4<i32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint16Array",
        item_size: 2,
        normalized: true,
        gpu_vertex_format: "unorm16x2",
        wgsl_type: "vec2<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint16Array",
        item_size: 3,
        normalized: true,
        gpu_vertex_format: "unorm16x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: true,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint16Array",
        item_size: 4,
        normalized: true,
        gpu_vertex_format: "unorm16x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint16Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "uint16x4",
        wgsl_type: "vec4<u32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Int16Array",
        item_size: 2,
        normalized: true,
        gpu_vertex_format: "snorm16x2",
        wgsl_type: "vec2<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Int16Array",
        item_size: 3,
        normalized: true,
        gpu_vertex_format: "snorm16x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: true,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Int16Array",
        item_size: 4,
        normalized: true,
        gpu_vertex_format: "snorm16x4",
        wgsl_type: "vec4<f32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Int16Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "sint16x4",
        wgsl_type: "vec4<i32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint32Array",
        item_size: 1,
        normalized: false,
        gpu_vertex_format: "uint32",
        wgsl_type: "u32",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint32Array",
        item_size: 2,
        normalized: false,
        gpu_vertex_format: "uint32x2",
        wgsl_type: "vec2<u32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Uint32Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "uint32x4",
        wgsl_type: "vec4<u32>",
        requires_cpu_repack: false,
        gpu_byte_size: 16,
    },
    AttributeNormalizationEntry {
        typed_array: "Int32Array",
        item_size: 1,
        normalized: false,
        gpu_vertex_format: "sint32",
        wgsl_type: "i32",
        requires_cpu_repack: false,
        gpu_byte_size: 4,
    },
    AttributeNormalizationEntry {
        typed_array: "Int32Array",
        item_size: 2,
        normalized: false,
        gpu_vertex_format: "sint32x2",
        wgsl_type: "vec2<i32>",
        requires_cpu_repack: false,
        gpu_byte_size: 8,
    },
    AttributeNormalizationEntry {
        typed_array: "Int32Array",
        item_size: 4,
        normalized: false,
        gpu_vertex_format: "sint32x4",
        wgsl_type: "vec4<i32>",
        requires_cpu_repack: false,
        gpu_byte_size: 16,
    },
];

/// Compares OpenGL `layout(std140)` rules against WGSL `var<uniform>` address-space rules
/// (aligned with `f3d-core::layout` / 05.2 parameter-block conventions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Std140WgslRule {
    /// GLSL type name.
    pub glsl_type: &'static str,
    /// WGSL uniform type name (with wrapper/padding when divergent).
    pub wgsl_uniform_type: &'static str,
    /// `std140` base alignment in bytes.
    pub std140_align: u32,
    /// `std140` byte size.
    pub std140_size: u32,
    /// WGSL `uniform` base alignment in bytes.
    pub wgsl_align: u32,
    /// WGSL `uniform` byte size.
    pub wgsl_size: u32,
    /// Array element stride in both `std140` and WGSL `var<uniform>` (always rounded up to 16B).
    pub uniform_array_stride: u32,
    /// True when `std140` and naive WGSL differ (requires explicit wrapper/padding).
    pub requires_padding_or_wrapper: bool,
    /// Explanation of the alignment/stride rule.
    pub note: &'static str,
}

/// Complete `std140` vs WGSL `var<uniform>` layout comparison table (Bead `7k8.4`).
pub const STD140_WGSL_LAYOUT_TABLE: &[Std140WgslRule] = &[
    Std140WgslRule {
        glsl_type: "float",
        wgsl_uniform_type: "f32",
        std140_align: 4,
        std140_size: 4,
        wgsl_align: 4,
        wgsl_size: 4,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "Scalar matches; float[N] requires 16-byte stride (vec4<f32> wrapper in WGSL uniform).",
    },
    Std140WgslRule {
        glsl_type: "int",
        wgsl_uniform_type: "i32",
        std140_align: 4,
        std140_size: 4,
        wgsl_align: 4,
        wgsl_size: 4,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "Scalar matches; int[N] requires 16-byte stride in WGSL uniform.",
    },
    Std140WgslRule {
        glsl_type: "uint",
        wgsl_uniform_type: "u32",
        std140_align: 4,
        std140_size: 4,
        wgsl_align: 4,
        wgsl_size: 4,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "Scalar matches; uint[N] requires 16-byte stride in WGSL uniform.",
    },
    Std140WgslRule {
        glsl_type: "bool",
        wgsl_uniform_type: "u32",
        std140_align: 4,
        std140_size: 4,
        wgsl_align: 4,
        wgsl_size: 4,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "WGSL forbids host-shareable bool in var<uniform>; lowered to u32 (`!= 0u`).",
    },
    Std140WgslRule {
        glsl_type: "bvec2",
        wgsl_uniform_type: "vec2<u32>",
        std140_align: 8,
        std140_size: 8,
        wgsl_align: 8,
        wgsl_size: 8,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "WGSL forbids host-shareable vec2<bool> in var<uniform>; lowered to vec2<u32> (`notEqual(..., uvec2(0u))`).",
    },
    Std140WgslRule {
        glsl_type: "bvec3",
        wgsl_uniform_type: "vec3<u32>",
        std140_align: 16,
        std140_size: 12,
        wgsl_align: 16,
        wgsl_size: 12,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "WGSL forbids host-shareable vec3<bool> in var<uniform>; lowered to vec3<u32> (`notEqual(..., uvec3(0u))`).",
    },
    Std140WgslRule {
        glsl_type: "bvec4",
        wgsl_uniform_type: "vec4<u32>",
        std140_align: 16,
        std140_size: 16,
        wgsl_align: 16,
        wgsl_size: 16,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "WGSL forbids host-shareable vec4<bool> in var<uniform>; lowered to vec4<u32> (`notEqual(..., uvec4(0u))`).",
    },
    Std140WgslRule {
        glsl_type: "vec2",
        wgsl_uniform_type: "vec2<f32>",
        std140_align: 8,
        std140_size: 8,
        wgsl_align: 8,
        wgsl_size: 8,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "Matches standalone; vec2[N] requires 16-byte stride in both std140 and WGSL uniform.",
    },
    Std140WgslRule {
        glsl_type: "ivec2",
        wgsl_uniform_type: "vec2<i32>",
        std140_align: 8,
        std140_size: 8,
        wgsl_align: 8,
        wgsl_size: 8,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "Matches standalone; array stride rounded to 16 bytes.",
    },
    Std140WgslRule {
        glsl_type: "uvec2",
        wgsl_uniform_type: "vec2<u32>",
        std140_align: 8,
        std140_size: 8,
        wgsl_align: 8,
        wgsl_size: 8,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "Matches standalone; array stride rounded to 16 bytes.",
    },
    Std140WgslRule {
        glsl_type: "vec3",
        wgsl_uniform_type: "vec3<f32>",
        std140_align: 16,
        std140_size: 12,
        wgsl_align: 16,
        wgsl_size: 12,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "16B align, 12B size: a following 4B scalar packs at offset +12 in BOTH std140 and WGSL; array stride is 16B.",
    },
    Std140WgslRule {
        glsl_type: "ivec3",
        wgsl_uniform_type: "vec3<i32>",
        std140_align: 16,
        std140_size: 12,
        wgsl_align: 16,
        wgsl_size: 12,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "16B align, 12B size; trailing 4B scalar packs at +12.",
    },
    Std140WgslRule {
        glsl_type: "uvec3",
        wgsl_uniform_type: "vec3<u32>",
        std140_align: 16,
        std140_size: 12,
        wgsl_align: 16,
        wgsl_size: 12,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: true,
        note: "16B align, 12B size; trailing 4B scalar packs at +12.",
    },
    Std140WgslRule {
        glsl_type: "vec4",
        wgsl_uniform_type: "vec4<f32>",
        std140_align: 16,
        std140_size: 16,
        wgsl_align: 16,
        wgsl_size: 16,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: false,
        note: "Identical 16B align, 16B size, 16B array stride.",
    },
    Std140WgslRule {
        glsl_type: "ivec4",
        wgsl_uniform_type: "vec4<i32>",
        std140_align: 16,
        std140_size: 16,
        wgsl_align: 16,
        wgsl_size: 16,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: false,
        note: "Identical 16B align, 16B size.",
    },
    Std140WgslRule {
        glsl_type: "uvec4",
        wgsl_uniform_type: "vec4<u32>",
        std140_align: 16,
        std140_size: 16,
        wgsl_align: 16,
        wgsl_size: 16,
        uniform_array_stride: 16,
        requires_padding_or_wrapper: false,
        note: "Identical 16B align, 16B size.",
    },
    Std140WgslRule {
        glsl_type: "mat2",
        wgsl_uniform_type: "array<vec4<f32>, 2> (or mat2x2 padded)",
        std140_align: 16,
        std140_size: 32,
        wgsl_align: 8,
        wgsl_size: 16,
        uniform_array_stride: 32,
        requires_padding_or_wrapper: true,
        note: "CRITICAL DIFF: std140 pads each mat2 column to 16B (32B total); raw WGSL mat2x2<f32> is 16B (Naga inserts std140 col padding automatically).",
    },
    Std140WgslRule {
        glsl_type: "mat3",
        wgsl_uniform_type: "mat3x3<f32> (3x16B cols)",
        std140_align: 16,
        std140_size: 48,
        wgsl_align: 16,
        wgsl_size: 48,
        uniform_array_stride: 48,
        requires_padding_or_wrapper: true,
        note: "3 columns each padded to 16B = 48 bytes (NOT 36B tight JS Matrix3.elements!). Matches f3d-core LayoutRow.",
    },
    Std140WgslRule {
        glsl_type: "mat4",
        wgsl_uniform_type: "mat4x4<f32>",
        std140_align: 16,
        std140_size: 64,
        wgsl_align: 16,
        wgsl_size: 64,
        uniform_array_stride: 64,
        requires_padding_or_wrapper: false,
        note: "4 columns x 16B = 64 bytes; identical to column-major Matrix4.elements.",
    },
];

/// Computed byte slot inside a `std140` `F3dUniforms` parameter block (aligned with `05.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UniformFieldLayout {
    /// Uniform field identifier.
    pub name: String,
    /// Lowered `std140` type (e.g. `"mat4"`, `"vec3"`, `"uint"`).
    pub std140_type: String,
    /// Byte offset from the start of `F3dUniforms`.
    pub offset: u32,
    /// Byte size occupied by this field (including array stride rounding).
    pub size: u32,
    /// Required alignment in bytes.
    pub align: u32,
    /// Parsed constant array length (`1` for non-arrays).
    pub array_len: u32,
    /// Array element stride (`0` for non-arrays).
    pub array_stride: u32,
}

/// Complete `std140` uniform buffer layout summary for a stage's `F3dUniforms` block.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UniformBlockLayout {
    /// Ordered field offsets.
    pub fields: Vec<UniformFieldLayout>,
    /// Total struct size rounded up to a 16-byte WebGPU uniform buffer multiple.
    pub total_bytes: u32,
    /// `true` if every field used a primitive rule from [`STD140_WGSL_LAYOUT_TABLE`].
    /// `false` when shader-defined struct uniforms (e.g. `DirectionalLight`) were skipped/estimated.
    pub exact_primitives_only: bool,
}

/// Looks up a [`Std140WgslRule`] by GLSL type name.
#[must_use]
pub fn lookup_std140_rule(glsl_type: &str) -> Option<&'static Std140WgslRule> {
    STD140_WGSL_LAYOUT_TABLE
        .iter()
        .find(|r| r.glsl_type == glsl_type)
}

const fn round_up(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

fn parse_array_len(suffix: Option<&str>) -> Option<u32> {
    let mut rest = suffix?.trim();
    if !rest.starts_with('[') {
        return None;
    }
    let mut total = 1u32;
    while !rest.is_empty() {
        let after_lb = rest.strip_prefix('[')?;
        let rb = after_lb.find(']')?;
        let inner = after_lb[..rb].trim().trim_end_matches(['u', 'U']);
        if inner.is_empty() || inner.starts_with('+') || inner.starts_with('-') {
            return None;
        }
        let n = if let Some(hex) = inner
            .strip_prefix("0x")
            .or_else(|| inner.strip_prefix("0X"))
        {
            u32::from_str_radix(hex, 16).ok()?
        } else if inner.len() > 1 && inner.starts_with('0') {
            u32::from_str_radix(&inner[1..], 8).ok()?
        } else {
            inner.parse::<u32>().ok()?
        };
        total = total.checked_mul(n)?;
        rest = after_lb[rb + 1..].trim();
    }
    Some(total)
}

/// Computes deterministic `std140` byte offsets for `F3dUniforms` primitive/matrix fields.
///
/// Mirrors Naga's `layout(std140)` lowering and `f3d-core::layout` (`05.2`). Unknown user
/// struct uniforms (like `DirectionalLight`) record a 16-byte-aligned zero-size marker and
/// flip `exact_primitives_only` to `false` (callers must not treat offsets following an
/// unknown struct field as exact; inspect emitted WGSL struct layouts when false).
#[must_use]
pub fn compute_std140_layout(uniforms: &[UniformVar]) -> UniformBlockLayout {
    let mut fields = Vec::with_capacity(uniforms.len());
    let mut cursor = 0u32;
    let mut exact = true;

    for u in uniforms {
        let is_arr = u.array_suffix.is_some();
        let arr_len = if is_arr {
            match parse_array_len(u.array_suffix.as_deref()) {
                Some(n) if n > 0 => n,
                _ => {
                    exact = false;
                    1
                }
            }
        } else {
            1
        };

        if let Some(rule) = lookup_std140_rule(&u.std140_type) {
            let (align, size, stride) = if is_arr {
                let st = rule.uniform_array_stride;
                (
                    round_up(rule.std140_align, 16),
                    st.saturating_mul(arr_len),
                    st,
                )
            } else {
                (rule.std140_align, rule.std140_size, 0)
            };
            let offset = round_up(cursor, align);
            fields.push(UniformFieldLayout {
                name: u.name.clone(),
                std140_type: u.std140_type.clone(),
                offset,
                size,
                align,
                array_len: arr_len,
                array_stride: stride,
            });
            cursor = offset.saturating_add(size);
        } else {
            // Shader-defined struct uniform: 16B aligned in std140 (exact size depends on struct fields).
            exact = false;
            let offset = round_up(cursor, 16);
            fields.push(UniformFieldLayout {
                name: u.name.clone(),
                std140_type: u.std140_type.clone(),
                offset,
                size: 0,
                align: 16,
                array_len: arr_len,
                array_stride: 0,
            });
            cursor = offset;
        }
    }

    UniformBlockLayout {
        fields,
        total_bytes: round_up(cursor, 16),
        exact_primitives_only: exact,
    }
}

/// Configuration for WebGPU instanced-quad point-sprite expansion (`gl_PointSize` > 1 px).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PointSpriteQuadOptions {
    /// Coordinate convention for the point center clip transform (`WebGL` applies single `[-1,1]->[0,1]` remap).
    pub source_system: SourceCoordinateSystem,
    /// Apply perspective `sizeAttenuation` (`size * (scale / -mvPosition.z)` matching `points.glsl.js`).
    pub size_attenuation: bool,
    /// OpenGL ES `gl_PointCoord` origin is **top-left** (`(0,0)` top-left, `(1,1)` bottom-right).
    /// Set `true` only if a custom shader expects bottom-left V.
    pub flip_point_coord_v: bool,
    /// Minimum clamped point diameter in physical pixels.
    pub min_point_size: f32,
    /// Maximum clamped point diameter in physical pixels.
    pub max_point_size: f32,
}

impl Default for PointSpriteQuadOptions {
    fn default() -> Self {
        Self {
            source_system: SourceCoordinateSystem::WebGL,
            size_attenuation: false,
            flip_point_coord_v: false,
            min_point_size: 1.0,
            max_point_size: 2048.0,
        }
    }
}

/// Emits a validated, self-contained WebGPU WGSL module expanding `N` point sprites into
/// `N` instanced 6-vertex (`triangle-list`) screen-space quads preserving `gl_PointSize`
/// and `gl_PointCoord` in `[0, 1]^2` (drawn via `pass.draw(6, pointCount, 0, firstInstance)`).
///
/// Bind group `0`:
/// - `@binding(0) var<uniform> params`: `model_view` (`mat4x4<f32>`), `projection` (`mat4x4<f32>`),
///   `viewport_and_scale` (`vec4<f32>(width, height, scale, default_size)`),
///   `base_instance` (`u32`), padding.
/// - Per-instance vertex buffer slot `0` (`stepMode: "instance"`, stride 32B):
///   - `@location(0) point_pos: vec3<f32>` (offset 0)
///   - `@location(1) point_size: f32` (offset 12; `<= 0.0` falls back to `default_size`)
///   - `@location(2) point_color: vec4<f32>` (offset 16)
#[must_use]
pub fn emit_point_sprite_quad_wgsl(opts: &PointSpriteQuadOptions) -> String {
    let z_remap = match opts.source_system {
        SourceCoordinateSystem::WebGL => "    clip.z = clip.z * 0.5 + clip.w * 0.5;\n",
        SourceCoordinateSystem::WebGPU => "",
    };
    let atten = if opts.size_attenuation {
        "    px_size = px_size * (params.viewport_and_scale.z / max(-mv.z, 1e-5));\n"
    } else {
        ""
    };
    // OpenGL ES `gl_PointCoord`: (0,0) top-left, (1,1) bottom-right.
    // Corner offsets in clip space: x in [-1, 1] left->right, y in [-1, 1] bottom->top.
    let v_expr = if opts.flip_point_coord_v {
        "corner.y * 0.5 + 0.5"
    } else {
        "0.5 - corner.y * 0.5"
    };
    format!(
        r#"// Generated by f3d-shader::essl::conventions::emit_point_sprite_quad_wgsl (F3D-15a.4)
// Draw with: pass.draw(6u, pointCount, 0u, firstInstance); topology: triangle-list
struct F3dPointSpriteParams {{
    model_view: mat4x4<f32>,
    projection: mat4x4<f32>,
    viewport_and_scale: vec4<f32>, // (width_px, height_px, atten_scale, default_size_px)
    base_instance: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

@group(0) @binding(0)
var<uniform> params: F3dPointSpriteParams;

struct PointInstanceInput {{
    @builtin(vertex_index) corner_idx: u32,
    @builtin(instance_index) instance_idx: u32,
    @location(0) point_pos: vec3<f32>,
    @location(1) point_size: f32,
    @location(2) point_color: vec4<f32>,
}}

struct PointQuadVarying {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) point_coord: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) gl_instance_id: i32,
}}

@vertex
fn vs_main(inp: PointInstanceInput) -> PointQuadVarying {{
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[inp.corner_idx % 6u];
    let mv = params.model_view * vec4<f32>(inp.point_pos, 1.0);
    var clip = params.projection * mv;
{z_remap}    var px_size = select(params.viewport_and_scale.w, inp.point_size, inp.point_size > 0.0);
{atten}    px_size = clamp(px_size, {min_s:.4}, {max_s:.4});
    // Convert diameter in pixels to NDC half-extent: (px_size / viewport_px) * clip.w
    let vp = max(params.viewport_and_scale.xy, vec2<f32>(1.0, 1.0));
    let ndc_half = vec2<f32>(px_size / vp.x, px_size / vp.y);
    clip.x = clip.x + corner.x * ndc_half.x * clip.w;
    clip.y = clip.y + corner.y * ndc_half.y * clip.w;

    var out: PointQuadVarying;
    out.clip_pos = clip;
    out.point_coord = vec2<f32>(corner.x * 0.5 + 0.5, {v_expr});
    out.color = inp.point_color;
    out.gl_instance_id = i32(inp.instance_idx - params.base_instance);
    return out;
}}

@fragment
fn fs_main(v: PointQuadVarying) -> @location(0) vec4<f32> {{
    // Multiplies gl_PointCoord into RG (scaled by point color) and preserves blue/alpha.
    return vec4<f32>(v.point_coord.x * v.color.r, v.point_coord.y * v.color.g, v.color.b, v.color.a);
}}
"#,
        min_s = opts.min_point_size,
        max_s = opts.max_point_size,
    )
}

/// Explicit wide-line compatibility contract (Plan §9.4; Bead `7k8.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum WideLineRoute {
    /// `LineBasicMaterial` / `LineDashedMaterial`: WebGL implementations on Metal/ANGLE/D3D
    /// clamp `gl.lineWidth` to `1.0`, matching WebGPU native `line-list` / `line-strip` (1 px).
    NativeOnePixelLine,
    /// `examples/jsm/lines/{Line2,LineSegments2,LineMaterial,LineGeometry}`: expands wide lines
    /// into screen-space instanced quads in geometry/shader — retained without dropping `linewidth`.
    ScreenSpaceQuadExpansion,
}

/// Selects the honest WebGPU line execution route for a Three.js material class and requested width.
#[must_use]
pub fn classify_line_route(
    material_type: &str,
    requested_linewidth: f32,
) -> (WideLineRoute, &'static str) {
    match material_type {
        "LineMaterial" | "Line2NodeMaterial" | "Line2" | "LineSegments2" => (
            WideLineRoute::ScreenSpaceQuadExpansion,
            "Three.js wide-line addon uses instanced screen-space quad expansion preserving arbitrary pixel/world width.",
        ),
        _ if requested_linewidth > 1.0 => (
            WideLineRoute::NativeOnePixelLine,
            "WebGL core LineBasicMaterial/LineDashedMaterial effectively clamps linewidth to 1.0px on ANGLE/Metal/WebGPU; native 1px topology matches reference contract.",
        ),
        _ => (
            WideLineRoute::NativeOnePixelLine,
            "Standard 1px line-list / line-strip topology.",
        ),
    }
}
