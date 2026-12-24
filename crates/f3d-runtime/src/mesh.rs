//! Dynamic Three.js Mesh-to-Wasm rendering packet synthesis.
//!
//! # Architecture & Guarantees (§5.1, §6.3, §6.7, §8.5)
//! - **Dynamic Input Processing**: Accepts arbitrary geometry vertex positions and optional triangle
//!   indices from Three.js `BufferGeometry`, rather than hard-coded geometry or captured static scenes.
//! - **f64 to f32 Upload Boundary**: Accepts Three.js double-precision camera and model-view matrices
//!   (`[f64; 16]`) and quantizes element-by-element to 32-bit single-precision (`[f32; 16]`) at the GPU
//!   uniform upload boundary, preserving upstream matrix-update boundaries without premature f64 MVP rounding.
//! - **WebGL-to-WebGPU Depth Conversion**: When the source camera operates under `WebGLCoordinateSystem`
//!   (clip z in `[-1, 1]`), the shader remaps clip coordinates: `clip.z = (clip.z + clip.w) * 0.5`.
//!   WebGPU-native projection matrices (clip z in `[0, 1]`) pass through unremapped.
//! - **Real WGSL Position/Color Pipeline**: Emits a checked 144-byte uniform record (model_view: 64,
//!   projection: 64, color: 16) and 20-byte `VertexPosUv` stride rendered through [`FrameSession`]
//!   and lowered via [`crate::gpu_host::lower_plan`].
//! - **Validation & Error Discipline**: Strictly checks matrix lengths (exactly 16), color lengths
//!   (3 or 4), vertex position alignment (multiple of 3), index bounds, and non-zero dimensions.
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::{string::String, vec::Vec};
use core::fmt;

use f3d_core::{
    handle::{Handle, MaterialDomain},
    layout::{
        MESH_UNIFORMS_BYTES, TOON_MESH_UNIFORMS_BYTES, ToonMeshUniforms, VERTEX_POS_COLOR_STRIDE,
        VERTEX_POS_UV_STRIDE, VertexPosColor, VertexPosNormalUv, VertexPosUv,
        WGSL_MESH_UNIFORMS_DECLARATION, WGSL_TOON_MESH_UNIFORMS_DECLARATION, aligned_bytes_per_row,
    },
    ownership::{DataVersion, Epoch},
};
use f3d_graph::{
    canvas::{CanvasEpochTracker, CanvasFormat, CanvasId},
    pass::DepthStencilAttachment,
    resource::ResourceId,
};

use crate::frame::{FrameSession, RenderContext};
use crate::gpu_host::{
    BUFFER_USAGE_COPY_DST, BUFFER_USAGE_MAP_READ, BUFFER_USAGE_UNIFORM, BUFFER_USAGE_VERTEX,
    CULL_MODE_BACK, CULL_MODE_NONE, DEPTH_COMPARE_ALWAYS, DEPTH_COMPARE_LESS,
    DEPTH_COMPARE_LESS_EQUAL, FRONT_FACE_CCW, FRONT_FACE_CW, GpuCommand, GpuSubmissionPacket,
    LOAD_OP_CLEAR, OPCODE_CREATE_PIPELINE_CULL, OPCODE_CREATE_PIPELINE_DEPTH_CULL,
    PASS_FLAG_NEW_PASS, STORE_OP_STORE, TARGET_CANVAS, TARGET_FORMAT_DEPTH24PLUS,
    TARGET_FORMAT_PREFERRED_CANVAS, TARGET_FORMAT_RGBA8UNORM, TARGET_OFFSCREEN,
    TEXTURE_USAGE_COPY_SRC, TEXTURE_USAGE_RENDER_ATTACHMENT, with_global_resource_table,
};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
use wasm_bindgen::prelude::*;

/// Structured errors encountered during dynamic mesh packet construction or validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshPacketError {
    /// Render target attachment dimensions must be greater than zero.
    ZeroDimensions { width: u32, height: u32 },
    /// Position array length is not a multiple of 3 (x, y, z triplets).
    InvalidPositionLength { len: usize },
    /// Index value exceeds available vertex count.
    IndexOutOfBounds { index: u32, vertex_count: usize },
    /// Matrix array does not have exactly 16 elements.
    InvalidMatrixLength { name: &'static str, len: usize },
    /// Color array does not have 3 or 4 elements.
    InvalidColorLength { len: usize },
    /// Invalid depth comparison operator (must be 1..=8).
    InvalidDepthCompare { value: u32 },
    /// Invalid depth test boolean code (must be 0 = false, 1 = true).
    InvalidDepthTest { value: u8 },
    /// Invalid depth write boolean code (must be 0 = false, 1 = true).
    InvalidDepthWrite { value: u8 },
    /// Array length mismatch for depth arrays in batch submission.
    InvalidDepthArrayLength {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Invalid face culling mode code (must be 0 = None, 1 = Front, 2 = Back).
    InvalidCullMode { value: u8 },
    /// Invalid front face winding code (must be 0 = CCW, 1 = CW).
    InvalidFrontFace { value: u8 },
    /// Array length mismatch for culling arrays in batch submission.
    InvalidCullArrayLength {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Invalid color write boolean code (must be 0 = false, 1 = true).
    InvalidColorWrite { value: u8 },
    /// Array length mismatch for color write array in batch submission.
    InvalidColorWriteArrayLength { expected: usize, actual: usize },
    /// Array length mismatch for vertex colors in batch submission.
    InvalidVertexColorLength { expected: usize, actual: usize },
    /// Clear color array does not have exactly 4 elements.
    InvalidClearColorLength { len: usize },
    /// Target dimension alignment, vertex count, or row pitch calculation failed.
    InvalidDimensions(String),
    /// Render session, graph compilation, or plan lowering error.
    SessionError(String),
    /// Packet encoding error.
    EncodeError(String),
    /// Multi-mesh submission input list is empty.
    EmptyMeshList,
    /// Meshes in a multi-mesh submission have conflicting target dimensions.
    MismatchedDimensions {
        expected_width: u32,
        expected_height: u32,
        actual_width: u32,
        actual_height: u32,
    },
    /// Normal array length does not match position array length.
    InvalidNormalLength { expected: usize, actual: usize },
    /// UV array length does not match vertex count * 2.
    InvalidUvLength { expected: usize, actual: usize },
    /// Invalid material side code (must be 0 = FrontSide, 1 = BackSide, 2 = DoubleSide).
    InvalidSide { value: u32 },
}

impl fmt::Display for MeshPacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimensions { width, height } => {
                write!(
                    f,
                    "target dimensions must be non-zero (got {width}x{height})"
                )
            }
            Self::InvalidPositionLength { len } => {
                write!(f, "positions length must be a multiple of 3 (got {len})")
            }
            Self::IndexOutOfBounds {
                index,
                vertex_count,
            } => {
                write!(
                    f,
                    "index {index} out of bounds for vertex count {vertex_count}"
                )
            }
            Self::InvalidMatrixLength { name, len } => {
                write!(
                    f,
                    "{name} matrix must contain exactly 16 elements (got {len})"
                )
            }
            Self::InvalidColorLength { len } => {
                write!(f, "color must contain 3 or 4 elements (got {len})")
            }
            Self::InvalidDepthCompare { value } => {
                write!(
                    f,
                    "depth compare function code must be between 1 and 8 (got {value})"
                )
            }
            Self::InvalidDepthTest { value } => {
                write!(
                    f,
                    "depth test code must be 0 (false) or 1 (true) (got {value})"
                )
            }
            Self::InvalidDepthWrite { value } => {
                write!(
                    f,
                    "depth write code must be 0 (false) or 1 (true) (got {value})"
                )
            }
            Self::InvalidDepthArrayLength {
                name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{name} array length must match mesh count {expected} (got {actual})"
                )
            }
            Self::InvalidCullMode { value } => {
                write!(f, "cull mode code must be between 0 and 2 (got {value})")
            }
            Self::InvalidFrontFace { value } => {
                write!(f, "front face code must be 0 (CCW) or 1 (CW) (got {value})")
            }
            Self::InvalidCullArrayLength {
                name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{name} array length must match mesh count {expected} (got {actual})"
                )
            }
            Self::InvalidColorWrite { value } => {
                write!(
                    f,
                    "color write code must be 0 (false) or 1 (true) (got {value})"
                )
            }
            Self::InvalidColorWriteArrayLength { expected, actual } => {
                write!(
                    f,
                    "color_writes array length must match mesh count {expected} (got {actual})"
                )
            }
            Self::InvalidVertexColorLength { expected, actual } => {
                write!(
                    f,
                    "vertex_colors array length must match total vertex count * 4 = {expected} (got {actual})"
                )
            }
            Self::InvalidClearColorLength { len } => {
                write!(f, "clear_color must contain exactly 4 elements (got {len})")
            }
            Self::InvalidDimensions(msg) => write!(f, "invalid dimensions: {msg}"),
            Self::SessionError(msg) => write!(f, "render session error: {msg}"),
            Self::EncodeError(msg) => write!(f, "packet encode error: {msg}"),
            Self::EmptyMeshList => write!(f, "mesh inputs list must contain at least one mesh"),
            Self::MismatchedDimensions {
                expected_width,
                expected_height,
                actual_width,
                actual_height,
            } => write!(
                f,
                "mismatched mesh dimensions: expected {expected_width}x{expected_height}, got {actual_width}x{actual_height}"
            ),
            Self::InvalidNormalLength { expected, actual } => {
                write!(
                    f,
                    "normal length mismatch: expected {expected}, actual {actual}"
                )
            }
            Self::InvalidUvLength { expected, actual } => {
                write!(
                    f,
                    "uv length mismatch: expected {expected}, actual {actual}"
                )
            }
            Self::InvalidSide { value } => {
                write!(f, "invalid side: {value} (must be 0, 1, or 2)")
            }
        }
    }
}

impl core::error::Error for MeshPacketError {}

/// Canonical uniform buffer resource identifier for dynamic mesh parameters.
pub const MESH_UNIFORM_BUFFER_ID: u32 = 1;

/// Canonical vertex buffer resource identifier for dynamic mesh geometry.
pub const MESH_VERTEX_BUFFER_ID: u32 = 2;

/// Canonical offscreen render target texture identifier.
pub const MESH_TARGET_TEXTURE_ID: u32 = 10;

/// Canonical offscreen depth texture identifier.
pub const MESH_DEPTH_TEXTURE_ID: u32 = 11;

/// Canonical staging readback buffer resource identifier.
pub const MESH_READBACK_BUFFER_ID: u32 = 20;

/// Canonical pipeline resource identifier for the dynamic mesh render pipeline.
pub const MESH_PIPELINE_ID: u32 = 100;

/// Default pass clear color `[R, G, B, A]` (opaque black).
pub const MESH_CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Canonical canvas presentation target resource identifier.
pub const MESH_CANVAS_TARGET_ID: u32 = 0;

/// Canonical pipeline resource identifier for the canvas presentation mesh render pipeline.
pub const MESH_CANVAS_PIPELINE_ID: u32 = 101;

/// Canonical pipeline resource identifier for the toon mesh render pipeline.
pub const TOON_MESH_PIPELINE_ID: u32 = 300;

/// Canonical pipeline resource identifier for the canvas presentation toon mesh render pipeline.
pub const TOON_MESH_CANVAS_PIPELINE_ID: u32 = 400;

/// Canonical material side: front-facing only.
pub const MATERIAL_SIDE_FRONT: u32 = 0;

/// Canonical material side: back-facing only.
pub const MATERIAL_SIDE_BACK: u32 = 1;

/// Canonical material side: double-sided.
pub const MATERIAL_SIDE_DOUBLE: u32 = 2;

/// Typed, validated dynamic mesh input parameters ready for GPU schedule synthesis.
///
/// Invariant: Constructible only via [`DynamicMeshInput::try_from_raw`], ensuring
/// unforgeable dimensions, matrix layouts, color ranges, and index bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicMeshInput<'a> {
    positions: &'a [f32],
    indices: &'a [u32],
    model_view: [f32; 16],
    projection: [f32; 16],
    color: [f32; 4],
    width: u32,
    height: u32,
    webgl_depth: bool,
    cull: Option<(u32, u32)>,
    depth: Option<MeshDepthOptions>,
    color_write: bool,
    vertex_colors: Option<&'a [f32]>,
}

impl<'a> DynamicMeshInput<'a> {
    /// Validates raw slices and constructs an unforgeable `DynamicMeshInput`.
    pub fn try_from_raw(
        positions: &'a [f32],
        indices: &'a [u32],
        model_view: &[f64],
        projection: &[f64],
        color: &[f32],
        width: u32,
        height: u32,
        webgl_depth: bool,
    ) -> Result<Self, MeshPacketError> {
        if width == 0 || height == 0 {
            return Err(MeshPacketError::ZeroDimensions { width, height });
        }
        if positions.len() % 3 != 0 {
            return Err(MeshPacketError::InvalidPositionLength {
                len: positions.len(),
            });
        }
        let vertex_count = positions.len() / 3;

        if !indices.is_empty() {
            // Triangle-list drops incomplete tail: check only indices that form complete triangles
            let num_triangles = indices.len() / 3;
            let effective_index_count = num_triangles * 3;
            for &idx in &indices[..effective_index_count] {
                if (idx as usize) >= vertex_count {
                    return Err(MeshPacketError::IndexOutOfBounds {
                        index: idx,
                        vertex_count,
                    });
                }
            }
        }

        if model_view.len() != 16 {
            return Err(MeshPacketError::InvalidMatrixLength {
                name: "model_view",
                len: model_view.len(),
            });
        }
        if projection.len() != 16 {
            return Err(MeshPacketError::InvalidMatrixLength {
                name: "projection",
                len: projection.len(),
            });
        }

        let mut mv_f32 = [0.0f32; 16];
        for (dst, &src) in mv_f32.iter_mut().zip(model_view.iter()) {
            *dst = src as f32;
        }

        let mut proj_f32 = [0.0f32; 16];
        for (dst, &src) in proj_f32.iter_mut().zip(projection.iter()) {
            *dst = src as f32;
        }

        let color_f32 = match color.len() {
            3 => [color[0], color[1], color[2], 1.0],
            4 => [color[0], color[1], color[2], color[3]],
            other => return Err(MeshPacketError::InvalidColorLength { len: other }),
        };

        Ok(Self {
            positions,
            indices,
            model_view: mv_f32,
            projection: proj_f32,
            color: color_f32,
            width,
            height,
            webgl_depth,
            cull: None,
            depth: None,
            color_write: true,
            vertex_colors: None,
        })
    }

    /// Configures explicit face culling and front-face winding for this mesh.
    pub fn with_cull(mut self, cull_mode: u32, front_face: u32) -> Result<Self, MeshPacketError> {
        if cull_mode > 2 {
            return Err(MeshPacketError::InvalidCullMode {
                value: cull_mode as u8,
            });
        }
        if front_face > 1 {
            return Err(MeshPacketError::InvalidFrontFace {
                value: front_face as u8,
            });
        }
        self.cull = Some((cull_mode, front_face));
        Ok(self)
    }

    /// Configures explicit depth testing and writing for this mesh.
    ///
    /// # Errors
    /// Returns [`MeshPacketError::InvalidDepthCompare`] if `depth.depth_compare` is not in `1..=8`.
    pub fn with_depth(mut self, depth: MeshDepthOptions) -> Result<Self, MeshPacketError> {
        MeshDepthOptions::new(depth.depth_test, depth.depth_write, depth.depth_compare)?;
        self.depth = Some(depth);
        Ok(self)
    }

    /// Configures explicit depth testing and writing for this mesh with parameter validation.
    pub fn with_depth_options(
        mut self,
        depth_test: bool,
        depth_write: bool,
        depth_compare: u32,
    ) -> Result<Self, MeshPacketError> {
        self.depth = Some(MeshDepthOptions::new(
            depth_test,
            depth_write,
            depth_compare,
        )?);
        Ok(self)
    }

    /// Returns the explicit depth testing and writing options if configured.
    #[inline]
    #[must_use]
    pub fn depth(&self) -> Option<MeshDepthOptions> {
        self.depth
    }

    /// Configures color channel write mask for this mesh (`true` = write color, `false` = depth-only occluder).
    #[inline]
    pub fn with_color_write(mut self, color_write: bool) -> Self {
        self.color_write = color_write;
        self
    }

    /// Returns whether color writes are enabled for this mesh (defaults to true).
    #[inline]
    #[must_use]
    pub fn color_write(&self) -> bool {
        self.color_write
    }

    /// Configures optional per-vertex RGBA colors for this mesh.
    ///
    /// # Errors
    /// Returns [`MeshPacketError::InvalidVertexColorLength`] if length does not match `(positions.len() / 3) * 4`.
    pub fn with_vertex_colors(mut self, vertex_colors: &'a [f32]) -> Result<Self, MeshPacketError> {
        let expected_len = (self.positions.len() / 3).checked_mul(4).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("vertex color length calculation overflow".into())
        })?;
        if vertex_colors.len() != expected_len {
            return Err(MeshPacketError::InvalidVertexColorLength {
                expected: expected_len,
                actual: vertex_colors.len(),
            });
        }
        self.vertex_colors = Some(vertex_colors);
        Ok(self)
    }

    /// Returns the per-vertex RGBA colors if configured.
    #[inline]
    #[must_use]
    pub fn vertex_colors(&self) -> Option<&'a [f32]> {
        self.vertex_colors
    }

    /// Returns the explicit face culling and front-face winding if configured.
    #[inline]
    #[must_use]
    pub fn cull(&self) -> Option<(u32, u32)> {
        self.cull
    }

    /// Returns face culling mode (defaults to [`CULL_MODE_NONE`] if unconfigured).
    #[inline]
    #[must_use]
    pub fn cull_mode(&self) -> u32 {
        self.cull.map_or(CULL_MODE_NONE, |(cm, _)| cm)
    }

    /// Returns front-facing winding order (defaults to [`FRONT_FACE_CCW`] if unconfigured).
    #[inline]
    #[must_use]
    pub fn front_face(&self) -> u32 {
        self.cull.map_or(FRONT_FACE_CCW, |(_, ff)| ff)
    }

    /// Flattened 3D vertex positions `[x0, y0, z0, x1, ...]`.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> &'a [f32] {
        self.positions
    }

    /// Optional triangle index list. If empty, `positions` is treated as non-indexed triangles.
    #[inline]
    #[must_use]
    pub fn indices(&self) -> &'a [u32] {
        self.indices
    }

    /// Quantized single-precision 4x4 column-major model-view matrix.
    #[inline]
    #[must_use]
    pub fn model_view(&self) -> &[f32; 16] {
        &self.model_view
    }

    /// Quantized single-precision 4x4 column-major projection matrix.
    #[inline]
    #[must_use]
    pub fn projection(&self) -> &[f32; 16] {
        &self.projection
    }

    /// Diffuse base color `[r, g, b, a]` normalized to `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn color(&self) -> &[f32; 4] {
        &self.color
    }

    /// Target texture width in pixels.
    #[inline]
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Target texture height in pixels.
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether source camera uses WebGL coordinate system (depth `[-1, 1]`) requiring remap.
    #[inline]
    #[must_use]
    pub fn webgl_depth(&self) -> bool {
        self.webgl_depth
    }
}

/// Typed, validated dynamic toon mesh input parameters ready for GPU schedule synthesis.
///
/// Invariant: Constructible only via [`ToonMeshInput::try_from_raw`], ensuring
/// unforgeable dimensions, matrix layouts, color ranges, and index bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct ToonMeshInput<'a> {
    positions: &'a [f32],
    normals: &'a [f32],
    uvs: Option<&'a [f32]>,
    indices: &'a [u32],
    model_world: [f32; 16],
    projection: [f32; 16],
    camera_view: [f32; 16],
    model_normal_matrix: [[f32; 4]; 3],
    color: [f32; 4],
    light_direction: [f32; 4],
    light_color: [f32; 4],
    side: u32,
    negative_determinant: bool,
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth: Option<MeshDepthOptions>,
}

impl<'a> ToonMeshInput<'a> {
    /// Validates raw slices and constructs an unforgeable `ToonMeshInput`.
    pub fn try_from_raw(
        positions: &'a [f32],
        normals: &'a [f32],
        uvs: Option<&'a [f32]>,
        indices: &'a [u32],
        model_world: &[f64],
        projection: &[f64],
        camera_view: &[f64],
        model_normal_matrix: &[f64],
        color: &[f32],
        light_direction: &[f32],
        light_color: &[f32],
        side: u32,
        width: u32,
        height: u32,
        webgl_depth: bool,
    ) -> Result<Self, MeshPacketError> {
        if width == 0 || height == 0 {
            return Err(MeshPacketError::ZeroDimensions { width, height });
        }
        if positions.len() % 3 != 0 {
            return Err(MeshPacketError::InvalidPositionLength {
                len: positions.len(),
            });
        }
        if normals.len() != positions.len() {
            return Err(MeshPacketError::InvalidNormalLength {
                expected: positions.len(),
                actual: normals.len(),
            });
        }
        let vertex_count = positions.len() / 3;
        if let Some(uv) = uvs {
            if uv.len() != vertex_count * 2 {
                return Err(MeshPacketError::InvalidUvLength {
                    expected: vertex_count * 2,
                    actual: uv.len(),
                });
            }
        }
        if !indices.is_empty() {
            let num_triangles = indices.len() / 3;
            let effective_index_count = num_triangles * 3;
            for &idx in &indices[..effective_index_count] {
                if (idx as usize) >= vertex_count {
                    return Err(MeshPacketError::IndexOutOfBounds {
                        index: idx,
                        vertex_count,
                    });
                }
            }
        }
        if model_world.len() != 16 {
            return Err(MeshPacketError::InvalidMatrixLength {
                name: "model_world",
                len: model_world.len(),
            });
        }
        if projection.len() != 16 {
            return Err(MeshPacketError::InvalidMatrixLength {
                name: "projection",
                len: projection.len(),
            });
        }
        if camera_view.len() != 16 {
            return Err(MeshPacketError::InvalidMatrixLength {
                name: "camera_view",
                len: camera_view.len(),
            });
        }
        if model_normal_matrix.len() != 9 {
            return Err(MeshPacketError::InvalidMatrixLength {
                name: "model_normal_matrix",
                len: model_normal_matrix.len(),
            });
        }
        if color.len() != 3 && color.len() != 4 {
            return Err(MeshPacketError::InvalidColorLength { len: color.len() });
        }
        if light_direction.len() != 3 && light_direction.len() != 4 {
            return Err(MeshPacketError::InvalidColorLength {
                len: light_direction.len(),
            });
        }
        if light_color.len() != 3 && light_color.len() != 4 {
            return Err(MeshPacketError::InvalidColorLength {
                len: light_color.len(),
            });
        }
        if side > 2 {
            return Err(MeshPacketError::InvalidSide { value: side });
        }

        // r186 Matrix4.determinantAffine(): preserve the source f64 winding
        // decision before GPU upload narrows a nearly singular matrix to f32.
        let n11 = model_world[0];
        let n12 = model_world[4];
        let n13 = model_world[8];
        let n21 = model_world[1];
        let n22 = model_world[5];
        let n23 = model_world[9];
        let n31 = model_world[2];
        let n32 = model_world[6];
        let n33 = model_world[10];

        let det_affine = n11 * (n22 * n33 - n23 * n32) - n12 * (n21 * n33 - n23 * n31)
            + n13 * (n21 * n32 - n22 * n31);
        let negative_determinant = det_affine < 0.0;

        let mut mw_f32 = [0.0f32; 16];
        for (dst, &src) in mw_f32.iter_mut().zip(model_world.iter()) {
            *dst = src as f32;
        }
        let mut proj_f32 = [0.0f32; 16];
        for (dst, &src) in proj_f32.iter_mut().zip(projection.iter()) {
            *dst = src as f32;
        }
        let mut cv_f32 = [0.0f32; 16];
        for (dst, &src) in cv_f32.iter_mut().zip(camera_view.iter()) {
            *dst = src as f32;
        }
        let mut norm_f32 = [0.0f32; 9];
        for (dst, &src) in norm_f32.iter_mut().zip(model_normal_matrix.iter()) {
            *dst = src as f32;
        }
        let norm_padded = ToonMeshUniforms::pad_normal_matrix(&norm_f32);

        let mut color_f32 = [1.0f32; 4];
        for (dst, &src) in color_f32.iter_mut().zip(color.iter()) {
            *dst = src;
        }
        let mut light_dir_f32 = [0.0f32; 4];
        for (dst, &src) in light_dir_f32.iter_mut().zip(light_direction.iter()) {
            *dst = src;
        }
        light_dir_f32[3] = 0.0;

        let mut light_col_f32 = [1.0f32; 4];
        for (dst, &src) in light_col_f32.iter_mut().zip(light_color.iter()) {
            *dst = src;
        }

        Ok(Self {
            positions,
            normals,
            uvs,
            indices,
            model_world: mw_f32,
            projection: proj_f32,
            camera_view: cv_f32,
            model_normal_matrix: norm_padded,
            color: color_f32,
            light_direction: light_dir_f32,
            light_color: light_col_f32,
            side,
            negative_determinant,
            width,
            height,
            webgl_depth,
            depth: None,
        })
    }

    /// Configures explicit depth testing and writing for this toon mesh.
    ///
    /// # Errors
    /// Returns [`MeshPacketError::InvalidDepthCompare`] if `depth.depth_compare` is not in `1..=8`.
    pub fn with_depth(mut self, depth: MeshDepthOptions) -> Result<Self, MeshPacketError> {
        MeshDepthOptions::new(depth.depth_test, depth.depth_write, depth.depth_compare)?;
        self.depth = Some(depth);
        Ok(self)
    }
}

/// Depth testing and writing configuration for dynamic mesh render pipeline and pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MeshDepthOptions {
    /// Whether depth testing is enabled.
    pub depth_test: bool,
    /// Effective depth writing flag for the GPU pipeline (resolved by host/adapter).
    pub depth_write: bool,
    /// WebGPU depth comparison operator (wire codes 1..=8: 1=Never, 2=Less, 3=Equal, 4=LessEqual, 5=Greater, 6=NotEqual, 7=GreaterEqual, 8=Always).
    /// Forced to [`DEPTH_COMPARE_ALWAYS`] (8) if `depth_test` is false.
    pub depth_compare: u32,
}

impl MeshDepthOptions {
    /// Constructs and validates depth options.
    ///
    /// # Errors
    /// Returns [`MeshPacketError::InvalidDepthCompare`] if `depth_compare` is not in `1..=8`.
    pub fn new(
        depth_test: bool,
        depth_write: bool,
        depth_compare: u32,
    ) -> Result<Self, MeshPacketError> {
        if !(1..=8).contains(&depth_compare) {
            return Err(MeshPacketError::InvalidDepthCompare {
                value: depth_compare,
            });
        }
        Ok(Self {
            depth_test,
            depth_write,
            depth_compare,
        })
    }

    /// Resolves effective depth write and compare operations according to pinned Three.js r186 WebGPU invariants.
    ///
    /// `depth_write` is accepted directly as the effective GPU pipeline write flag (§6.3, r186 WebGPUPipelineUtils.js:224).
    /// When `depth_test` is false, the comparison operator is forced to [`DEPTH_COMPARE_ALWAYS`] (8).
    #[inline]
    #[must_use]
    pub fn resolve_effective(&self) -> (bool, u32) {
        let effective_compare = if self.depth_test {
            self.depth_compare
        } else {
            DEPTH_COMPARE_ALWAYS
        };
        (self.depth_write, effective_compare)
    }
}

/// Maps effective depth testing/writing settings into a deterministic tag in `0..=15`.
///
/// Default WebGPU dynamic mesh depth `(depth_write_enabled = true, depth_compare = DEPTH_COMPARE_LESS (2))`
/// is mapped to `0`, ensuring backward-compatible pipeline IDs matching legacy base pipeline IDs.
/// Remaining 15 combinations of `(depth_write_enabled, depth_compare)` are bijectively mapped into `1..=15`.
#[inline]
#[must_use]
fn compute_depth_tag(depth_write_enabled: bool, depth_compare: u32) -> u32 {
    if depth_write_enabled && depth_compare == DEPTH_COMPARE_LESS {
        0
    } else {
        let raw = (depth_write_enabled as u32) * 8 + (depth_compare.saturating_sub(1));
        if raw < 9 { raw + 1 } else { raw }
    }
}

/// Shared internal shader helper with canvas sRGB output flag.
///
/// When `output_srgb` is `true` (canvas presentation target), the fragment shader applies
/// the pinned Three.js r186 sRGB OETF transfer (`ColorSpaceFunctions.js:38-48`, exponent 0.41666,
/// threshold 0.0031308) to `uniforms.color.rgb`, leaving alpha unchanged.
///
/// When `output_srgb` is `false` (offscreen render target), the shader retains linear-sRGB output
/// matching default upstream `RenderTarget` working space.
fn generate_mesh_wgsl_internal(
    webgl_depth: bool,
    output_srgb: bool,
    has_vertex_color: bool,
) -> String {
    if !has_vertex_color {
        let depth_remap = if webgl_depth {
            "    clip.z = (clip.z + clip.w) * 0.5;\n"
        } else {
            ""
        };

        let (srgb_fn, fragment_body) = if output_srgb {
            (
                "\
fn srgb_transfer_oetf(color: vec3<f32>) -> vec3<f32> {\n\
    let clamped = max(color, vec3<f32>(0.0));\n\
    let a = pow(clamped, vec3<f32>(0.41666)) * 1.055 - vec3<f32>(0.055);\n\
    let b = color * 12.92;\n\
    return select(a, b, color <= vec3<f32>(0.0031308));\n\
}\n\
\n\
",
                "    let srgb_rgb = srgb_transfer_oetf(uniforms.color.rgb);\n\
    return vec4<f32>(srgb_rgb, uniforms.color.a);\n",
            )
        } else {
            ("", "    return uniforms.color;\n")
        };

        alloc::format!(
            "{WGSL_MESH_UNIFORMS_DECLARATION}\n\
@group(0) @binding(0)\n\
var<uniform> uniforms: MeshUniforms;\n\
\n\
struct VertexInput {{\n\
    @location(0) position: vec3<f32>,\n\
    @location(1) uv: vec2<f32>,\n\
}};\n\
\n\
struct VertexOutput {{\n\
    @builtin(position) clip_position: vec4<f32>,\n\
    @location(0) uv: vec2<f32>,\n\
}};\n\
\n\
@vertex\n\
fn vs_main(in: VertexInput) -> VertexOutput {{\n\
    var out: VertexOutput;\n\
    let mv_pos = uniforms.model_view * vec4<f32>(in.position, 1.0);\n\
    var clip = uniforms.projection * mv_pos;\n\
{depth_remap}\
    out.clip_position = clip;\n\
    out.uv = in.uv;\n\
    return out;\n\
}}\n\
\n\
{srgb_fn}\
@fragment\n\
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {{\n\
{fragment_body}\
}}\n\
"
        )
    } else {
        let depth_remap = if webgl_depth {
            "    clip.z = (clip.z + clip.w) * 0.5;\n"
        } else {
            ""
        };

        let (srgb_fn, fragment_body) = if output_srgb {
            (
                "\
fn srgb_transfer_oetf(color: vec3<f32>) -> vec3<f32> {\n\
    let clamped = max(color, vec3<f32>(0.0));\n\
    let a = pow(clamped, vec3<f32>(0.41666)) * 1.055 - vec3<f32>(0.055);\n\
    let b = color * 12.92;\n\
    return select(a, b, color <= vec3<f32>(0.0031308));\n\
}\n\
\n\
",
                "    let linear_color = in.color * uniforms.color;\n\
    let srgb_rgb = srgb_transfer_oetf(linear_color.rgb);\n\
    return vec4<f32>(srgb_rgb, 1.0);\n",
            )
        } else {
            (
                "",
                "    let linear_color = in.color * uniforms.color;\n\
    return vec4<f32>(linear_color.rgb, 1.0);\n",
            )
        };

        alloc::format!(
            "{WGSL_MESH_UNIFORMS_DECLARATION}\n\
@group(0) @binding(0)\n\
var<uniform> uniforms: MeshUniforms;\n\
\n\
struct VertexInput {{\n\
    @location(0) position: vec3<f32>,\n\
    @location(1) color: vec4<f32>,\n\
}};\n\
\n\
struct VertexOutput {{\n\
    @builtin(position) clip_position: vec4<f32>,\n\
    @location(0) color: vec4<f32>,\n\
}};\n\
\n\
@vertex\n\
fn vs_main(in: VertexInput) -> VertexOutput {{\n\
    var out: VertexOutput;\n\
    let mv_pos = uniforms.model_view * vec4<f32>(in.position, 1.0);\n\
    var clip = uniforms.projection * mv_pos;\n\
{depth_remap}\
    out.clip_position = clip;\n\
    out.color = in.color;\n\
    return out;\n\
}}\n\
\n\
{srgb_fn}\
@fragment\n\
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {{\n\
{fragment_body}\
}}\n\
"
        )
    }
}

/// Generates the WGSL shader source code for dynamic offscreen mesh rendering (linear-sRGB output).
///
/// Features a 144-byte uniform buffer with modelView, projection, and color,
/// location 0 position vec3<f32>, location 1 uv vec2<f32>, and conditional
/// WebGL-to-WebGPU depth conversion. Retains linear-sRGB output matching default
/// upstream `RenderTarget` working space.
#[must_use]
pub fn generate_mesh_wgsl(webgl_depth: bool) -> String {
    generate_mesh_wgsl_internal(webgl_depth, false, false)
}

/// Generates the WGSL shader source code for dynamic toon mesh rendering.
///
/// Implements Three.js r186 MeshToonNodeMaterial semantics:
/// - Uniform buffer (304 bytes): `model_world: mat4x4`, `projection: mat4x4`, `camera_view: mat4x4`,
///   `model_normal_matrix: mat3x3` (std140 padded), `color: vec4`, `light_direction: vec4`,
///   `light_color: vec4`, `params: vec4<u32>` (side code, flags).
/// - Model-view transform: `uniforms.camera_view * uniforms.model_world` (ModelNode.js:142).
/// - Normal transform: `normal_world = uniforms.model_normal_matrix * in.normal`, followed by
///   `normalize((uniforms.camera_view * vec4<f32>(normal_world, 0.0)).xyz)` in vertex shader (MathNode.js:1001),
///   and re-normalized in fragment shader after interpolation (Normal.js:61).
/// - Side handling: FrontSide (params.x == 0), BackSide (params.x == 1), DoubleSide (params.x == 2)
///   negates normal via `@builtin(front_facing)` (FrontFacingNode.js:91-108).
/// - Derivative-based toon gradient: `fw = fwidth(coord) * 0.5`,
///   `mix(vec3(0.7), vec3(1.0), smoothstep(0.7 - fw, 0.7 + fw, coord))` (ToonLightingModel.js:9-29).
/// - Lambertian diffuse: `irradiance * light_color * color * (1.0 / PI)` (BSDF/BRDF_Lambert.js:5).
/// - Conditional sRGB OETF transfer for canvas presentation targets.
#[must_use]
pub fn generate_toon_mesh_wgsl(webgl_depth: bool, output_srgb: bool) -> String {
    let depth_remap = if webgl_depth {
        "    clip.z = (clip.z + clip.w) * 0.5;\n"
    } else {
        ""
    };

    let (srgb_fn, fragment_body) = if output_srgb {
        (
            "\
fn srgb_transfer_oetf(color: vec3<f32>) -> vec3<f32> {\n\
    let clamped = max(color, vec3<f32>(0.0));\n\
    let a = pow(clamped, vec3<f32>(0.41666)) * 1.055 - vec3<f32>(0.055);\n\
    let b = color * 12.92;\n\
    return select(a, b, color <= vec3<f32>(0.0031308));\n\
}\n\
\n\
",
            "    let srgb_rgb = srgb_transfer_oetf(clamped_diffuse);\n\
    return vec4<f32>(srgb_rgb, uniforms.color.a);\n",
        )
    } else {
        (
            "",
            "    return vec4<f32>(clamped_diffuse, uniforms.color.a);\n",
        )
    };

    alloc::format!(
        "{WGSL_TOON_MESH_UNIFORMS_DECLARATION}\n\
@group(0) @binding(0)\n\
var<uniform> uniforms: ToonMeshUniforms;\n\
\n\
struct VertexInput {{\n\
    @location(0) position: vec3<f32>,\n\
    @location(1) normal: vec3<f32>,\n\
    @location(2) uv: vec2<f32>,\n\
}};\n\
\n\
struct VertexOutput {{\n\
    @builtin(position) clip_position: vec4<f32>,\n\
    @location(0) v_normal_view: vec3<f32>,\n\
    @location(1) uv: vec2<f32>,\n\
}};\n\
\n\
@vertex\n\
fn vs_main(in: VertexInput) -> VertexOutput {{\n\
    var out: VertexOutput;\n\
    let model_view = uniforms.camera_view * uniforms.model_world;\n\
    let mv_pos = model_view * vec4<f32>(in.position, 1.0);\n\
    var clip = uniforms.projection * mv_pos;\n\
{depth_remap}\
    out.clip_position = clip;\n\
    let normal_world = uniforms.model_normal_matrix * in.normal;\n\
    let normal_view = normalize((uniforms.camera_view * vec4<f32>(normal_world, 0.0)).xyz);\n\
    out.v_normal_view = normal_view;\n\
    out.uv = in.uv;\n\
    return out;\n\
}}\n\
\n\
{srgb_fn}\
@fragment\n\
fn fs_main(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {{\n\
    var normal_view = normalize(in.v_normal_view);\n\
    if (uniforms.params.x == 1u) {{\n\
        normal_view = -normal_view;\n\
    }} else if (uniforms.params.x == 2u) {{\n\
        normal_view = select(-normal_view, normal_view, is_front);\n\
    }}\n\
    let dot_nl = dot(normal_view, uniforms.light_direction.xyz);\n\
    let coord_x = dot_nl * 0.5 + 0.5;\n\
    let fw = fwidth(coord_x) * 0.5;\n\
    let step_val = smoothstep(0.7 - fw, 0.7 + fw, coord_x);\n\
    let irradiance = mix(vec3<f32>(0.7), vec3<f32>(1.0), step_val);\n\
    let direct_diffuse = irradiance * uniforms.light_color.rgb * (uniforms.color.rgb * 0.3183098861837907);\n\
    let clamped_diffuse = max(direct_diffuse, vec3<f32>(0.0));\n\
{fragment_body}\
}}\n\
"
    )
}

/// Helper: de-indexes vertex positions, normals, and UVs into 32-byte [`VertexPosNormalUv`]
/// records and formats the 304-byte uniform buffer record padded to 512 bytes.
fn format_toon_mesh_geometry_and_uniforms(
    input: &ToonMeshInput<'_>,
) -> Result<(u32, u32, u32, Vec<u8>, Vec<u8>), MeshPacketError> {
    let vertex_count_avail = input.positions.len() / 3;
    let num_triangles = input.indices.len() / 3;
    let (v_count, is_indexed) = if input.indices.is_empty() {
        (vertex_count_avail, false)
    } else {
        (num_triangles * 3, true)
    };

    let mut v_bytes = Vec::with_capacity(v_count * VertexPosNormalUv::BYTE_SIZE);
    for i in 0..v_count {
        let vi = if is_indexed {
            let idx = input.indices[i];
            if (idx as usize) >= vertex_count_avail {
                return Err(MeshPacketError::IndexOutOfBounds {
                    index: idx,
                    vertex_count: vertex_count_avail,
                });
            }
            idx as usize
        } else {
            i
        };
        let p_base = vi * 3;
        let pos = [
            input.positions[p_base],
            input.positions[p_base + 1],
            input.positions[p_base + 2],
        ];
        let norm = [
            input.normals[p_base],
            input.normals[p_base + 1],
            input.normals[p_base + 2],
        ];
        let uv = if let Some(uvs) = input.uvs {
            [uvs[vi * 2], uvs[vi * 2 + 1]]
        } else {
            [0.0, 0.0]
        };
        let vertex = VertexPosNormalUv::new(pos, norm, uv);
        v_bytes.extend_from_slice(&vertex.to_bytes());
    }

    let vertex_count_u32 = u32::try_from(v_count)
        .map_err(|_| MeshPacketError::InvalidDimensions("vertex count exceeds u32::MAX".into()))?;
    let raw_vertex_bytes_len = u32::try_from(v_bytes.len()).map_err(|_| {
        MeshPacketError::InvalidDimensions("vertex buffer bytes exceed u32::MAX".into())
    })?;
    let vertex_stride_u32 = u32::try_from(VertexPosNormalUv::STRIDE)
        .map_err(|_| MeshPacketError::InvalidDimensions("vertex stride exceeds u32::MAX".into()))?;
    let vertex_buffer_size = raw_vertex_bytes_len.max(4);
    let vertex_upload_data = if v_bytes.is_empty() {
        alloc::vec![0u8; 4]
    } else {
        v_bytes
    };

    let uniforms = ToonMeshUniforms::new(
        input.model_world,
        input.projection,
        input.camera_view,
        input.model_normal_matrix,
        input.color,
        input.light_direction,
        input.light_color,
        [input.side, 0, 0, 0],
    );
    let stride = TOON_MESH_UNIFORMS_BYTES.next_multiple_of(256);
    let mut uniform_bytes = Vec::with_capacity(stride);
    uniform_bytes.extend_from_slice(&uniforms.to_bytes());
    uniform_bytes.resize(stride, 0);

    Ok((
        vertex_count_u32,
        vertex_stride_u32,
        vertex_buffer_size,
        vertex_upload_data,
        uniform_bytes,
    ))
}

/// Helper: de-indexes vertex positions (and colors) and formats the padded uniform buffer record.
fn prepare_vertex_and_uniform_data(
    input: &DynamicMeshInput<'_>,
    use_vertex_color: bool,
) -> Result<(u32, u32, u32, Vec<u8>, Vec<u8>), MeshPacketError> {
    let (vertex_count, vertex_bytes, vertex_stride) = if use_vertex_color {
        let white_color = [1.0f32, 1.0, 1.0, 1.0];
        if input.indices.is_empty() {
            let v_count = input.positions.len() / 3;
            let mut v_bytes = Vec::with_capacity(v_count * VertexPosColor::BYTE_SIZE);
            for i in 0..v_count {
                let pos = [
                    input.positions[i * 3],
                    input.positions[i * 3 + 1],
                    input.positions[i * 3 + 2],
                ];
                let col = if let Some(vc) = input.vertex_colors {
                    [vc[i * 4], vc[i * 4 + 1], vc[i * 4 + 2], vc[i * 4 + 3]]
                } else {
                    white_color
                };
                let vertex = VertexPosColor::new(pos, col);
                v_bytes.extend_from_slice(&vertex.to_bytes());
            }
            (v_count, v_bytes, VertexPosColor::STRIDE)
        } else {
            let num_triangles = input.indices.len() / 3;
            let effective_index_count = num_triangles * 3;
            let vertex_count_avail = input.positions.len() / 3;
            let mut v_bytes = Vec::with_capacity(effective_index_count * VertexPosColor::BYTE_SIZE);
            for &idx in &input.indices[..effective_index_count] {
                if (idx as usize) >= vertex_count_avail {
                    return Err(MeshPacketError::IndexOutOfBounds {
                        index: idx,
                        vertex_count: vertex_count_avail,
                    });
                }
                let base = (idx as usize) * 3;
                let pos = [
                    input.positions[base],
                    input.positions[base + 1],
                    input.positions[base + 2],
                ];
                let col = if let Some(vc) = input.vertex_colors {
                    let col_base = (idx as usize) * 4;
                    [
                        vc[col_base],
                        vc[col_base + 1],
                        vc[col_base + 2],
                        vc[col_base + 3],
                    ]
                } else {
                    white_color
                };
                let vertex = VertexPosColor::new(pos, col);
                v_bytes.extend_from_slice(&vertex.to_bytes());
            }
            (effective_index_count, v_bytes, VertexPosColor::STRIDE)
        }
    } else if input.indices.is_empty() {
        let v_count = input.positions.len() / 3;
        let mut v_bytes = Vec::with_capacity(v_count * VertexPosUv::BYTE_SIZE);
        for chunk in input.positions.chunks_exact(3) {
            let vertex = VertexPosUv::new([chunk[0], chunk[1], chunk[2]], [0.0, 0.0]);
            v_bytes.extend_from_slice(&vertex.to_bytes());
        }
        (v_count, v_bytes, VERTEX_POS_UV_STRIDE)
    } else {
        let num_triangles = input.indices.len() / 3;
        let effective_index_count = num_triangles * 3;
        let vertex_count_avail = input.positions.len() / 3;
        let mut v_bytes = Vec::with_capacity(effective_index_count * VertexPosUv::BYTE_SIZE);
        for &idx in &input.indices[..effective_index_count] {
            if (idx as usize) >= vertex_count_avail {
                return Err(MeshPacketError::IndexOutOfBounds {
                    index: idx,
                    vertex_count: vertex_count_avail,
                });
            }
            let base = (idx as usize) * 3;
            let vertex = VertexPosUv::new(
                [
                    input.positions[base],
                    input.positions[base + 1],
                    input.positions[base + 2],
                ],
                [0.0, 0.0],
            );
            v_bytes.extend_from_slice(&vertex.to_bytes());
        }
        (effective_index_count, v_bytes, VERTEX_POS_UV_STRIDE)
    };

    let vertex_count_u32 = u32::try_from(vertex_count)
        .map_err(|_| MeshPacketError::InvalidDimensions("vertex count exceeds u32::MAX".into()))?;
    let raw_vertex_bytes_len = u32::try_from(vertex_bytes.len()).map_err(|_| {
        MeshPacketError::InvalidDimensions("vertex buffer bytes exceed u32::MAX".into())
    })?;
    let vertex_stride_u32 = u32::try_from(vertex_stride)
        .map_err(|_| MeshPacketError::InvalidDimensions("vertex stride exceeds u32::MAX".into()))?;

    // WebGPU requires buffer size > 0; allocate minimum 4 bytes for empty geometry
    let vertex_buffer_size = raw_vertex_bytes_len.max(4);
    let vertex_upload_data = if vertex_bytes.is_empty() {
        alloc::vec![0u8; 4]
    } else {
        vertex_bytes
    };

    // Build uniform buffer payload: 144 bytes padded to 256 bytes for WebGPU alignment
    let mut uniform_bytes = Vec::with_capacity(256);
    for val in &input.model_view {
        uniform_bytes.extend_from_slice(&val.to_le_bytes());
    }
    for val in &input.projection {
        uniform_bytes.extend_from_slice(&val.to_le_bytes());
    }
    for val in &input.color {
        uniform_bytes.extend_from_slice(&val.to_le_bytes());
    }
    uniform_bytes.resize(256, 0);

    Ok((
        vertex_count_u32,
        vertex_stride_u32,
        vertex_buffer_size,
        vertex_upload_data,
        uniform_bytes,
    ))
}

/// Builds a verified [`GpuSubmissionPacket`] from typed dynamic mesh inputs for offscreen rendering.
pub fn build_mesh_submission(
    input: &DynamicMeshInput<'_>,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_multi_mesh_submission(core::slice::from_ref(input))
}

/// Builds a verified [`GpuSubmissionPacket`] with depth testing/writing from typed dynamic mesh inputs for offscreen rendering.
pub fn build_mesh_depth_submission(
    input: &DynamicMeshInput<'_>,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_multi_mesh_depth_submission(
        core::slice::from_ref(input),
        depth_test,
        depth_write,
        depth_compare,
    )
}

/// Builds a verified [`GpuSubmissionPacket`] from a slice of dynamic mesh inputs for offscreen rendering.
pub fn build_multi_mesh_submission(
    inputs: &[DynamicMeshInput<'_>],
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_multi_mesh_submission_internal(inputs, None, None)
}

/// Builds a verified [`GpuSubmissionPacket`] with depth testing/writing from a slice of dynamic mesh inputs for offscreen rendering.
pub fn build_multi_mesh_depth_submission(
    inputs: &[DynamicMeshInput<'_>],
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    let opts = MeshDepthOptions::new(depth_test, depth_write, depth_compare)?;
    build_multi_mesh_submission_internal(inputs, Some(opts), None)
}

fn build_multi_mesh_submission_internal(
    inputs: &[DynamicMeshInput<'_>],
    depth_opts: Option<MeshDepthOptions>,
    clear_color: Option<[f32; 4]>,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    if inputs.is_empty() {
        return Err(MeshPacketError::EmptyMeshList);
    }
    let first = &inputs[0];
    if first.width == 0 || first.height == 0 {
        return Err(MeshPacketError::ZeroDimensions {
            width: first.width,
            height: first.height,
        });
    }
    for input in &inputs[1..] {
        if input.width != first.width || input.height != first.height {
            return Err(MeshPacketError::MismatchedDimensions {
                expected_width: first.width,
                expected_height: first.height,
                actual_width: input.width,
                actual_height: input.height,
            });
        }
        if input.webgl_depth != first.webgl_depth {
            return Err(MeshPacketError::InvalidDimensions(
                "all meshes in a multi-mesh submission must share the same webgl_depth setting"
                    .into(),
            ));
        }
    }

    let bytes_per_row = aligned_bytes_per_row(first.width).map_err(|e| {
        MeshPacketError::InvalidDimensions(alloc::format!("width {}: {e:?}", first.width))
    })?;
    let readback_size = bytes_per_row.checked_mul(first.height).ok_or_else(|| {
        MeshPacketError::InvalidDimensions("readback size calculation overflow".into())
    })?;

    // 2. Prepare vertex data and uniform payloads for each mesh
    let has_vertex_color = inputs.iter().any(|i| i.vertex_colors().is_some());
    let mut total_vertices: u32 = 0;
    let mut total_vertex_bytes: Vec<u8> = Vec::new();
    let mut mesh_draw_ranges: Vec<(u32, u32)> = Vec::with_capacity(inputs.len());
    let mut mesh_uniform_payloads: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());

    for input in inputs {
        let (v_count, _v_stride, _v_size, v_upload, u_bytes) =
            prepare_vertex_and_uniform_data(input, has_vertex_color)?;
        let first_vertex = total_vertices;
        total_vertices = total_vertices.checked_add(v_count).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("total vertex count exceeds u32::MAX".into())
        })?;
        if v_count > 0 {
            total_vertex_bytes.extend_from_slice(&v_upload);
        }
        mesh_draw_ranges.push((first_vertex, v_count));
        mesh_uniform_payloads.push(u_bytes);
    }

    let raw_vertex_bytes_len = u32::try_from(total_vertex_bytes.len()).map_err(|_| {
        MeshPacketError::InvalidDimensions("vertex buffer bytes exceed u32::MAX".into())
    })?;
    let vertex_buffer_size = raw_vertex_bytes_len.max(4);
    let vertex_upload_data = if total_vertex_bytes.is_empty() {
        alloc::vec![0u8; 4]
    } else {
        total_vertex_bytes
    };
    let vertex_stride_u32 = if has_vertex_color {
        u32::try_from(VERTEX_POS_COLOR_STRIDE)
    } else {
        u32::try_from(VERTEX_POS_UV_STRIDE)
    }
    .map_err(|_| MeshPacketError::InvalidDimensions("vertex stride exceeds u32::MAX".into()))?;

    let uniform_buffer_size = u32::try_from(inputs.len())
        .map_err(|_| MeshPacketError::InvalidDimensions("mesh count exceeds u32::MAX".into()))?
        .checked_mul(256)
        .ok_or_else(|| {
            MeshPacketError::InvalidDimensions("uniform buffer size exceeds u32::MAX".into())
        })?;

    let has_explicit_cull = inputs.iter().any(|i| i.cull().is_some());
    let has_per_mesh_depth = inputs.iter().any(|i| i.depth().is_some());
    let has_color_write_override = inputs.iter().any(|i| !i.color_write());
    let has_depth = depth_opts.is_some()
        || has_color_write_override // Opcode 16 pipelines require a matching depth attachment.
        || inputs.iter().any(|i| i.depth().map_or(false, |d| d.depth_test || d.depth_write));

    let mut unique_pipeline_configs: Vec<(u32, u32, u32, bool, u32, u32)> = Vec::new();
    let mut draw_pipeline_ids = Vec::with_capacity(inputs.len());

    if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
        for input in inputs {
            let (cull_mode, front_face) = input.cull().unwrap_or((CULL_MODE_NONE, FRONT_FACE_CCW));
            let cull_tag = cull_mode * 2 + front_face;
            let write_mask = if input.color_write() { 0xF } else { 0x0 };
            let color_tag = if input.color_write() { 0 } else { 1 };
            if has_depth {
                let (depth_write_enabled, depth_compare) =
                    if let Some(d) = input.depth().or(depth_opts) {
                        d.resolve_effective()
                    } else {
                        (false, DEPTH_COMPARE_ALWAYS)
                    };
                let depth_tag = compute_depth_tag(depth_write_enabled, depth_compare);
                let pipeline_id = MESH_PIPELINE_ID + cull_tag + depth_tag * 6 + color_tag * 96;
                draw_pipeline_ids.push(pipeline_id);
                let config = (
                    pipeline_id,
                    cull_mode,
                    front_face,
                    depth_write_enabled,
                    depth_compare,
                    write_mask,
                );
                if !unique_pipeline_configs.contains(&config) {
                    unique_pipeline_configs.push(config);
                }
            } else {
                let pipeline_id = MESH_PIPELINE_ID + cull_tag + color_tag * 96;
                draw_pipeline_ids.push(pipeline_id);
                let config = (pipeline_id, cull_mode, front_face, false, 0, write_mask);
                if !unique_pipeline_configs.contains(&config) {
                    unique_pipeline_configs.push(config);
                }
            }
        }
    }

    // 3. Register canonical resource IDs in the global generational slot table
    with_global_resource_table(|table| {
        table.register(MESH_UNIFORM_BUFFER_ID);
        table.register(MESH_VERTEX_BUFFER_ID);
        table.register(MESH_TARGET_TEXTURE_ID);
        if has_depth {
            table.register(MESH_DEPTH_TEXTURE_ID);
        }
        table.register(MESH_READBACK_BUFFER_ID);
        if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
            for &(pipeline_id, ..) in &unique_pipeline_configs {
                table.register(pipeline_id);
            }
        } else {
            table.register(MESH_PIPELINE_ID);
        }
    });

    let mut packet = GpuSubmissionPacket::new();

    // 4. Initial GPU resource allocations
    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_UNIFORM_BUFFER_ID,
        size: uniform_buffer_size,
        usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST,
    });

    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_VERTEX_BUFFER_ID,
        size: vertex_buffer_size,
        usage: BUFFER_USAGE_VERTEX | BUFFER_USAGE_COPY_DST,
    });

    packet.push(GpuCommand::WriteBuffer {
        buffer_id: MESH_VERTEX_BUFFER_ID,
        offset: 0,
        data: vertex_upload_data,
    });

    packet.push(GpuCommand::CreateTexture {
        texture_id: MESH_TARGET_TEXTURE_ID,
        width: first.width,
        height: first.height,
        format: TARGET_FORMAT_RGBA8UNORM,
        usage: TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE_COPY_SRC,
    });

    if has_depth {
        packet.push(GpuCommand::CreateTexture {
            texture_id: MESH_DEPTH_TEXTURE_ID,
            width: first.width,
            height: first.height,
            format: TARGET_FORMAT_DEPTH24PLUS,
            usage: TEXTURE_USAGE_RENDER_ATTACHMENT,
        });
    }

    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_READBACK_BUFFER_ID,
        size: readback_size,
        usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST,
    });

    let wgsl_code = generate_mesh_wgsl_internal(first.webgl_depth, false, has_vertex_color);
    if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
        if has_depth {
            for &(
                pipeline_id,
                cull_mode,
                front_face,
                depth_write_enabled,
                depth_compare,
                write_mask,
            ) in &unique_pipeline_configs
            {
                if write_mask != 0xF {
                    packet.push(GpuCommand::CreatePipelineDepthCullColor {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_RGBA8UNORM,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        depth_format: TARGET_FORMAT_DEPTH24PLUS,
                        depth_write_enabled,
                        depth_compare,
                        cull_mode,
                        front_face,
                        write_mask,
                    });
                } else {
                    packet.push(GpuCommand::CreatePipelineDepthCull {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_RGBA8UNORM,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        depth_format: TARGET_FORMAT_DEPTH24PLUS,
                        depth_write_enabled,
                        depth_compare,
                        cull_mode,
                        front_face,
                    });
                }
            }
        } else {
            for &(pipeline_id, cull_mode, front_face, _, _, write_mask) in &unique_pipeline_configs
            {
                if write_mask != 0xF {
                    packet.push(GpuCommand::CreatePipelineDepthCullColor {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_RGBA8UNORM,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        depth_format: TARGET_FORMAT_DEPTH24PLUS,
                        depth_write_enabled: false,
                        depth_compare: DEPTH_COMPARE_ALWAYS,
                        cull_mode,
                        front_face,
                        write_mask,
                    });
                } else {
                    packet.push(GpuCommand::CreatePipelineCull {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_RGBA8UNORM,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        cull_mode,
                        front_face,
                    });
                }
            }
        }
    } else if let Some(depth) = depth_opts {
        let (depth_write_enabled, depth_compare) = depth.resolve_effective();
        packet.push(GpuCommand::CreatePipelineDepth {
            pipeline_id: MESH_PIPELINE_ID,
            wgsl_code,
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: MESH_UNIFORMS_BYTES as u32,
            vertex_stride: vertex_stride_u32,
            depth_format: TARGET_FORMAT_DEPTH24PLUS,
            depth_write_enabled,
            depth_compare,
        });
    } else {
        packet.push(GpuCommand::CreatePipeline {
            pipeline_id: MESH_PIPELINE_ID,
            wgsl_code,
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: MESH_UNIFORMS_BYTES as u32,
            vertex_stride: vertex_stride_u32,
        });
    }

    // 5. Build pass structure through FrameSession and lower_plan
    let root_ctx = RenderContext::new_offscreen(
        ResourceId::new(MESH_TARGET_TEXTURE_ID),
        first.width,
        first.height,
        Epoch::ZERO,
    );
    let mut session = FrameSession::new(root_ctx, 256)
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("FrameSession::new: {e:?}")))?
        .with_uniform_buffer_id(MESH_UNIFORM_BUFFER_ID);

    let mut mat_records = Vec::with_capacity(inputs.len());
    for (i, u_bytes) in mesh_uniform_payloads.iter().enumerate() {
        let mat_handle = Handle::<MaterialDomain>::from_raw(i as u32 + 1, 1).map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("Handle::from_raw: {e:?}"))
        })?;
        let rec_mat = session
            .snapshot_material_use(mat_handle, DataVersion::new(1), Epoch::ZERO, u_bytes)
            .map_err(|e| {
                MeshPacketError::SessionError(alloc::format!("snapshot_material_use: {e:?}"))
            })?;
        mat_records.push(rec_mat);
    }

    let depth_attachment = if has_depth {
        Some(DepthStencilAttachment::new_depth_clear(
            ResourceId::new(MESH_DEPTH_TEXTURE_ID),
            1.0,
        ))
    } else {
        None
    };

    let clear = clear_color.unwrap_or(MESH_CLEAR_COLOR);
    session
        .begin_render_pass_with_depth("mesh_render_pass", clear, depth_attachment)
        .map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("begin_render_pass_with_depth: {e:?}"))
        })?;

    for (i, &(first_vertex, v_count)) in mesh_draw_ranges.iter().enumerate() {
        let draw_pipeline_id =
            if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
                draw_pipeline_ids[i]
            } else {
                MESH_PIPELINE_ID
            };
        session
            .record_direct_draw_with_range(
                draw_pipeline_id,
                MESH_VERTEX_BUFFER_ID,
                [v_count, 1, first_vertex, 0],
                Some(mat_records[i]),
            )
            .map_err(|e| {
                MeshPacketError::SessionError(alloc::format!(
                    "record_direct_draw_with_range: {e:?}"
                ))
            })?;
    }

    session
        .end_render_pass()
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("end_render_pass: {e:?}")))?;

    let session_packet = session.build_submission_packet().map_err(|e| {
        MeshPacketError::SessionError(alloc::format!("build_submission_packet: {e:?}"))
    })?;

    for cmd in session_packet.into_commands() {
        packet.push(cmd);
    }

    // 6. Copy target texture to readback buffer
    packet.push(GpuCommand::CopyTextureToBuffer {
        texture_id: MESH_TARGET_TEXTURE_ID,
        buffer_id: MESH_READBACK_BUFFER_ID,
        width: first.width,
        height: first.height,
        epoch: Epoch::ZERO,
    });

    Ok(packet)
}

/// Builds a verified [`GpuSubmissionPacket`] targeting a visible canvas swapchain
/// from typed dynamic mesh inputs.
pub fn build_mesh_canvas_submission(
    input: &DynamicMeshInput<'_>,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_multi_mesh_canvas_submission(core::slice::from_ref(input))
}

/// Builds a verified [`GpuSubmissionPacket`] with depth testing/writing targeting a visible canvas swapchain
/// from typed dynamic mesh inputs.
pub fn build_mesh_canvas_depth_submission(
    input: &DynamicMeshInput<'_>,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_multi_mesh_canvas_depth_submission(
        core::slice::from_ref(input),
        depth_test,
        depth_write,
        depth_compare,
    )
}

/// Builds a verified [`GpuSubmissionPacket`] targeting a visible canvas swapchain
/// from a slice of dynamic mesh inputs.
pub fn build_multi_mesh_canvas_submission(
    inputs: &[DynamicMeshInput<'_>],
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_multi_mesh_canvas_submission_internal(inputs, None, None)
}

/// Builds a verified [`GpuSubmissionPacket`] with depth testing/writing targeting a visible canvas swapchain
/// from a slice of dynamic mesh inputs.
pub fn build_multi_mesh_canvas_depth_submission(
    inputs: &[DynamicMeshInput<'_>],
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    let opts = MeshDepthOptions::new(depth_test, depth_write, depth_compare)?;
    build_multi_mesh_canvas_submission_internal(inputs, Some(opts), None)
}

fn build_multi_mesh_canvas_submission_internal(
    inputs: &[DynamicMeshInput<'_>],
    depth_opts: Option<MeshDepthOptions>,
    clear_color: Option<[f32; 4]>,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    if inputs.is_empty() {
        return Err(MeshPacketError::EmptyMeshList);
    }
    let first = &inputs[0];
    if first.width == 0 || first.height == 0 {
        return Err(MeshPacketError::ZeroDimensions {
            width: first.width,
            height: first.height,
        });
    }
    for input in &inputs[1..] {
        if input.width != first.width || input.height != first.height {
            return Err(MeshPacketError::MismatchedDimensions {
                expected_width: first.width,
                expected_height: first.height,
                actual_width: input.width,
                actual_height: input.height,
            });
        }
        if input.webgl_depth != first.webgl_depth {
            return Err(MeshPacketError::InvalidDimensions(
                "all meshes in a multi-mesh submission must share the same webgl_depth setting"
                    .into(),
            ));
        }
    }

    // 2. Prepare vertex data and uniform payloads for each mesh
    let has_vertex_color = inputs.iter().any(|i| i.vertex_colors().is_some());
    let mut total_vertices: u32 = 0;
    let mut total_vertex_bytes: Vec<u8> = Vec::new();
    let mut mesh_draw_ranges: Vec<(u32, u32)> = Vec::with_capacity(inputs.len());
    let mut mesh_uniform_payloads: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());

    for input in inputs {
        let (v_count, _v_stride, _v_size, v_upload, u_bytes) =
            prepare_vertex_and_uniform_data(input, has_vertex_color)?;
        let first_vertex = total_vertices;
        total_vertices = total_vertices.checked_add(v_count).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("total vertex count exceeds u32::MAX".into())
        })?;
        if v_count > 0 {
            total_vertex_bytes.extend_from_slice(&v_upload);
        }
        mesh_draw_ranges.push((first_vertex, v_count));
        mesh_uniform_payloads.push(u_bytes);
    }

    let raw_vertex_bytes_len = u32::try_from(total_vertex_bytes.len()).map_err(|_| {
        MeshPacketError::InvalidDimensions("vertex buffer bytes exceed u32::MAX".into())
    })?;
    let vertex_buffer_size = raw_vertex_bytes_len.max(4);
    let vertex_upload_data = if total_vertex_bytes.is_empty() {
        alloc::vec![0u8; 4]
    } else {
        total_vertex_bytes
    };
    let vertex_stride_u32 = if has_vertex_color {
        u32::try_from(VERTEX_POS_COLOR_STRIDE)
    } else {
        u32::try_from(VERTEX_POS_UV_STRIDE)
    }
    .map_err(|_| MeshPacketError::InvalidDimensions("vertex stride exceeds u32::MAX".into()))?;

    let uniform_buffer_size = u32::try_from(inputs.len())
        .map_err(|_| MeshPacketError::InvalidDimensions("mesh count exceeds u32::MAX".into()))?
        .checked_mul(256)
        .ok_or_else(|| {
            MeshPacketError::InvalidDimensions("uniform buffer size exceeds u32::MAX".into())
        })?;

    let has_explicit_cull = inputs.iter().any(|i| i.cull().is_some());
    let has_per_mesh_depth = inputs.iter().any(|i| i.depth().is_some());
    let has_color_write_override = inputs.iter().any(|i| !i.color_write());
    let has_depth = depth_opts.is_some()
        || has_color_write_override // Opcode 16 pipelines require a matching depth attachment.
        || inputs.iter().any(|i| i.depth().map_or(false, |d| d.depth_test || d.depth_write));

    let mut unique_pipeline_configs: Vec<(u32, u32, u32, bool, u32, u32)> = Vec::new();
    let mut draw_pipeline_ids = Vec::with_capacity(inputs.len());

    if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
        for input in inputs {
            let (cull_mode, front_face) = input.cull().unwrap_or((CULL_MODE_NONE, FRONT_FACE_CCW));
            let cull_tag = cull_mode * 2 + front_face;
            let write_mask = if input.color_write() { 0xF } else { 0x0 };
            let color_tag = if input.color_write() { 0 } else { 1 };
            if has_depth {
                let (depth_write_enabled, depth_compare) =
                    if let Some(d) = input.depth().or(depth_opts) {
                        d.resolve_effective()
                    } else {
                        (false, DEPTH_COMPARE_ALWAYS)
                    };
                let depth_tag = compute_depth_tag(depth_write_enabled, depth_compare);
                let pipeline_id =
                    MESH_CANVAS_PIPELINE_ID + cull_tag + depth_tag * 6 + color_tag * 96;
                draw_pipeline_ids.push(pipeline_id);
                let config = (
                    pipeline_id,
                    cull_mode,
                    front_face,
                    depth_write_enabled,
                    depth_compare,
                    write_mask,
                );
                if !unique_pipeline_configs.contains(&config) {
                    unique_pipeline_configs.push(config);
                }
            } else {
                let pipeline_id = MESH_CANVAS_PIPELINE_ID + cull_tag + color_tag * 96;
                draw_pipeline_ids.push(pipeline_id);
                let config = (pipeline_id, cull_mode, front_face, false, 0, write_mask);
                if !unique_pipeline_configs.contains(&config) {
                    unique_pipeline_configs.push(config);
                }
            }
        }
    }

    // 3. Register canonical resource IDs in the global generational slot table
    with_global_resource_table(|table| {
        table.register(MESH_UNIFORM_BUFFER_ID);
        table.register(MESH_VERTEX_BUFFER_ID);
        table.register(MESH_CANVAS_TARGET_ID);
        if has_depth {
            table.register(MESH_DEPTH_TEXTURE_ID);
        }
        if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
            for &(pipeline_id, ..) in &unique_pipeline_configs {
                table.register(pipeline_id);
            }
        } else {
            table.register(MESH_CANVAS_PIPELINE_ID);
        }
    });

    let mut packet = GpuSubmissionPacket::new();

    // 4. Initial GPU resource allocations
    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_UNIFORM_BUFFER_ID,
        size: uniform_buffer_size,
        usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST,
    });

    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_VERTEX_BUFFER_ID,
        size: vertex_buffer_size,
        usage: BUFFER_USAGE_VERTEX | BUFFER_USAGE_COPY_DST,
    });

    packet.push(GpuCommand::WriteBuffer {
        buffer_id: MESH_VERTEX_BUFFER_ID,
        offset: 0,
        data: vertex_upload_data,
    });

    if has_depth {
        packet.push(GpuCommand::CreateTexture {
            texture_id: MESH_DEPTH_TEXTURE_ID,
            width: first.width,
            height: first.height,
            format: TARGET_FORMAT_DEPTH24PLUS,
            usage: TEXTURE_USAGE_RENDER_ATTACHMENT,
        });
    }

    let wgsl_code = generate_mesh_wgsl_internal(first.webgl_depth, true, has_vertex_color);
    if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
        if has_depth {
            for &(
                pipeline_id,
                cull_mode,
                front_face,
                depth_write_enabled,
                depth_compare,
                write_mask,
            ) in &unique_pipeline_configs
            {
                if write_mask != 0xF {
                    packet.push(GpuCommand::CreatePipelineDepthCullColor {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_PREFERRED_CANVAS,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        depth_format: TARGET_FORMAT_DEPTH24PLUS,
                        depth_write_enabled,
                        depth_compare,
                        cull_mode,
                        front_face,
                        write_mask,
                    });
                } else {
                    packet.push(GpuCommand::CreatePipelineDepthCull {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_PREFERRED_CANVAS,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        depth_format: TARGET_FORMAT_DEPTH24PLUS,
                        depth_write_enabled,
                        depth_compare,
                        cull_mode,
                        front_face,
                    });
                }
            }
        } else {
            for &(pipeline_id, cull_mode, front_face, _, _, write_mask) in &unique_pipeline_configs
            {
                if write_mask != 0xF {
                    packet.push(GpuCommand::CreatePipelineDepthCullColor {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_PREFERRED_CANVAS,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        depth_format: TARGET_FORMAT_DEPTH24PLUS,
                        depth_write_enabled: false,
                        depth_compare: DEPTH_COMPARE_ALWAYS,
                        cull_mode,
                        front_face,
                        write_mask,
                    });
                } else {
                    packet.push(GpuCommand::CreatePipelineCull {
                        pipeline_id,
                        wgsl_code: wgsl_code.clone(),
                        target_format: TARGET_FORMAT_PREFERRED_CANVAS,
                        has_vertex_buffer: true,
                        has_uniform_buffer: true,
                        uniform_size: MESH_UNIFORMS_BYTES as u32,
                        vertex_stride: vertex_stride_u32,
                        cull_mode,
                        front_face,
                    });
                }
            }
        }
    } else if let Some(depth) = depth_opts {
        let (depth_write_enabled, depth_compare) = depth.resolve_effective();
        packet.push(GpuCommand::CreatePipelineDepth {
            pipeline_id: MESH_CANVAS_PIPELINE_ID,
            wgsl_code,
            target_format: TARGET_FORMAT_PREFERRED_CANVAS,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: MESH_UNIFORMS_BYTES as u32,
            vertex_stride: vertex_stride_u32,
            depth_format: TARGET_FORMAT_DEPTH24PLUS,
            depth_write_enabled,
            depth_compare,
        });
    } else {
        packet.push(GpuCommand::CreatePipeline {
            pipeline_id: MESH_CANVAS_PIPELINE_ID,
            wgsl_code,
            target_format: TARGET_FORMAT_PREFERRED_CANVAS,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: MESH_UNIFORMS_BYTES as u32,
            vertex_stride: vertex_stride_u32,
        });
    }

    // 5. Build pass structure through FrameSession with CanvasEpochTracker and lower_plan
    let mut tracker = CanvasEpochTracker::new();
    tracker.register_canvas(
        CanvasId::new(MESH_CANVAS_TARGET_ID),
        ResourceId::new(MESH_CANVAS_TARGET_ID),
        first.width,
        first.height,
        CanvasFormat::Bgra8Unorm,
    );
    let canvas_output = tracker
        .begin_frame_acquire(CanvasId::new(MESH_CANVAS_TARGET_ID))
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("canvas acquire: {e:?}")))?;

    let root_ctx = RenderContext::new_canvas_acquired(
        ResourceId::new(MESH_CANVAS_TARGET_ID),
        first.width,
        first.height,
        Epoch::new(1),
        canvas_output.epoch,
    );
    let mut session = FrameSession::new(root_ctx, 256)
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("FrameSession::new: {e:?}")))?
        .with_uniform_buffer_id(MESH_UNIFORM_BUFFER_ID);

    let mut mat_records = Vec::with_capacity(inputs.len());
    for (i, u_bytes) in mesh_uniform_payloads.iter().enumerate() {
        let mat_handle = Handle::<MaterialDomain>::from_raw(i as u32 + 1, 1).map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("Handle::from_raw: {e:?}"))
        })?;
        let rec_mat = session
            .snapshot_material_use(mat_handle, DataVersion::new(1), Epoch::ZERO, u_bytes)
            .map_err(|e| {
                MeshPacketError::SessionError(alloc::format!("snapshot_material_use: {e:?}"))
            })?;
        mat_records.push(rec_mat);
    }

    let depth_attachment = if has_depth {
        Some(DepthStencilAttachment::new_depth_clear(
            ResourceId::new(MESH_DEPTH_TEXTURE_ID),
            1.0,
        ))
    } else {
        None
    };

    let clear = clear_color.unwrap_or(MESH_CLEAR_COLOR);
    session
        .begin_render_pass_with_depth("mesh_canvas_render_pass", clear, depth_attachment)
        .map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("begin_render_pass_with_depth: {e:?}"))
        })?;

    for (i, &(first_vertex, v_count)) in mesh_draw_ranges.iter().enumerate() {
        let draw_pipeline_id =
            if has_explicit_cull || has_per_mesh_depth || has_color_write_override {
                draw_pipeline_ids[i]
            } else {
                MESH_CANVAS_PIPELINE_ID
            };
        session
            .record_direct_draw_with_range(
                draw_pipeline_id,
                MESH_VERTEX_BUFFER_ID,
                [v_count, 1, first_vertex, 0],
                Some(mat_records[i]),
            )
            .map_err(|e| {
                MeshPacketError::SessionError(alloc::format!(
                    "record_direct_draw_with_range: {e:?}"
                ))
            })?;
    }

    session
        .end_render_pass()
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("end_render_pass: {e:?}")))?;

    let session_packet = session
        .build_submission_packet_with_tracker(Some(&tracker))
        .map_err(|e| {
            MeshPacketError::SessionError(alloc::format!(
                "build_submission_packet_with_tracker: {e:?}"
            ))
        })?;

    for cmd in session_packet.into_commands() {
        packet.push(cmd);
    }

    Ok(packet)
}

fn build_toon_mesh_submission_internal(
    input: &ToonMeshInput<'_>,
    is_canvas: bool,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    let target_format = if is_canvas {
        TARGET_FORMAT_PREFERRED_CANVAS
    } else {
        TARGET_FORMAT_RGBA8UNORM
    };

    let base_pipeline_id = if is_canvas {
        TOON_MESH_CANVAS_PIPELINE_ID
    } else {
        TOON_MESH_PIPELINE_ID
    };

    let (
        vertex_count_u32,
        vertex_stride_u32,
        vertex_buffer_size,
        vertex_upload_data,
        uniform_bytes,
    ) = format_toon_mesh_geometry_and_uniforms(input)?;

    let flip_sided = (input.side == MATERIAL_SIDE_BACK) ^ input.negative_determinant;
    let front_face = if flip_sided {
        FRONT_FACE_CW
    } else {
        FRONT_FACE_CCW
    };
    let cull_mode = if input.side == MATERIAL_SIDE_DOUBLE {
        CULL_MODE_NONE
    } else {
        CULL_MODE_BACK
    };
    let (depth_write_enabled, depth_compare) = if let Some(depth_opts) = input.depth {
        depth_opts.resolve_effective()
    } else {
        (true, DEPTH_COMPARE_LESS_EQUAL)
    };

    let pipeline_id = base_pipeline_id;

    with_global_resource_table(|table| {
        if is_canvas {
            table.register(MESH_CANVAS_TARGET_ID);
        } else {
            table.register(MESH_TARGET_TEXTURE_ID);
            table.register(MESH_READBACK_BUFFER_ID);
        }
        table.register(MESH_DEPTH_TEXTURE_ID);
        table.register(MESH_VERTEX_BUFFER_ID);
        table.register(MESH_UNIFORM_BUFFER_ID);
        table.register(pipeline_id);
    });

    let mut packet = GpuSubmissionPacket::new();

    // FrameSession uploads the padded arena. The shader only binds its
    // 304-byte record, and this ID may still refer to a smaller basic mesh.
    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_UNIFORM_BUFFER_ID,
        size: u32::try_from(uniform_bytes.len()).map_err(|_| {
            MeshPacketError::InvalidDimensions("uniform buffer size exceeds u32::MAX".into())
        })?,
        usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST,
    });

    packet.push(GpuCommand::CreateBuffer {
        buffer_id: MESH_VERTEX_BUFFER_ID,
        size: vertex_buffer_size,
        usage: BUFFER_USAGE_VERTEX | BUFFER_USAGE_COPY_DST,
    });

    packet.push(GpuCommand::WriteBuffer {
        buffer_id: MESH_VERTEX_BUFFER_ID,
        offset: 0,
        data: vertex_upload_data,
    });

    packet.push(GpuCommand::CreateTexture {
        texture_id: MESH_DEPTH_TEXTURE_ID,
        width: input.width,
        height: input.height,
        format: TARGET_FORMAT_DEPTH24PLUS,
        usage: TEXTURE_USAGE_RENDER_ATTACHMENT,
    });

    if !is_canvas {
        let bytes_per_row = aligned_bytes_per_row(input.width).map_err(|e| {
            MeshPacketError::InvalidDimensions(alloc::format!("width {}: {e:?}", input.width))
        })?;
        let readback_size = bytes_per_row.checked_mul(input.height).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("readback size calculation overflow".into())
        })?;

        packet.push(GpuCommand::CreateTexture {
            texture_id: MESH_TARGET_TEXTURE_ID,
            width: input.width,
            height: input.height,
            format: TARGET_FORMAT_RGBA8UNORM,
            usage: TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE_COPY_SRC,
        });

        packet.push(GpuCommand::CreateBuffer {
            buffer_id: MESH_READBACK_BUFFER_ID,
            size: readback_size,
            usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST,
        });
    }

    let wgsl_code = generate_toon_mesh_wgsl(input.webgl_depth, is_canvas);

    packet.push(GpuCommand::CreatePipelineDepthCull {
        pipeline_id,
        wgsl_code,
        target_format,
        has_vertex_buffer: true,
        has_uniform_buffer: true,
        uniform_size: TOON_MESH_UNIFORMS_BYTES as u32,
        vertex_stride: vertex_stride_u32,
        depth_format: TARGET_FORMAT_DEPTH24PLUS,
        depth_write_enabled,
        depth_compare,
        cull_mode,
        front_face,
    });

    let (mut session, tracker_opt) = if is_canvas {
        let mut tracker = CanvasEpochTracker::new();
        tracker.register_canvas(
            CanvasId::new(MESH_CANVAS_TARGET_ID),
            ResourceId::new(MESH_CANVAS_TARGET_ID),
            input.width,
            input.height,
            CanvasFormat::Bgra8Unorm,
        );
        let canvas_output = tracker
            .begin_frame_acquire(CanvasId::new(MESH_CANVAS_TARGET_ID))
            .map_err(|e| MeshPacketError::SessionError(alloc::format!("canvas acquire: {e:?}")))?;

        let root_ctx = RenderContext::new_canvas_acquired(
            ResourceId::new(MESH_CANVAS_TARGET_ID),
            input.width,
            input.height,
            Epoch::new(1),
            canvas_output.epoch,
        );
        let sess = FrameSession::new(root_ctx, 256)
            .map_err(|e| MeshPacketError::SessionError(alloc::format!("FrameSession::new: {e:?}")))?
            .with_uniform_buffer_id(MESH_UNIFORM_BUFFER_ID);
        (sess, Some(tracker))
    } else {
        let root_ctx = RenderContext::new_offscreen(
            ResourceId::new(MESH_TARGET_TEXTURE_ID),
            input.width,
            input.height,
            Epoch::ZERO,
        );
        let sess = FrameSession::new(root_ctx, 256)
            .map_err(|e| MeshPacketError::SessionError(alloc::format!("FrameSession::new: {e:?}")))?
            .with_uniform_buffer_id(MESH_UNIFORM_BUFFER_ID);
        (sess, None)
    };

    let mat_handle = Handle::<MaterialDomain>::from_raw(1, 1)
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("Handle::from_raw: {e:?}")))?;
    let rec_mat = session
        .snapshot_material_use(mat_handle, DataVersion::new(1), Epoch::ZERO, &uniform_bytes)
        .map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("snapshot_material_use: {e:?}"))
        })?;

    let depth_attachment = Some(DepthStencilAttachment::new_depth_clear(
        ResourceId::new(MESH_DEPTH_TEXTURE_ID),
        1.0,
    ));

    let pass_name = if is_canvas {
        "toon_mesh_canvas_render_pass"
    } else {
        "toon_mesh_render_pass"
    };
    session
        .begin_render_pass_with_depth(pass_name, MESH_CLEAR_COLOR, depth_attachment)
        .map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("begin_render_pass_with_depth: {e:?}"))
        })?;

    session
        .record_direct_draw_with_range(
            pipeline_id,
            MESH_VERTEX_BUFFER_ID,
            [vertex_count_u32, 1, 0, 0],
            Some(rec_mat),
        )
        .map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("record_direct_draw_with_range: {e:?}"))
        })?;

    session
        .end_render_pass()
        .map_err(|e| MeshPacketError::SessionError(alloc::format!("end_render_pass: {e:?}")))?;

    let session_packet = if let Some(ref trk) = tracker_opt {
        session
            .build_submission_packet_with_tracker(Some(trk))
            .map_err(|e| {
                MeshPacketError::SessionError(alloc::format!(
                    "build_submission_packet_with_tracker: {e:?}"
                ))
            })?
    } else {
        session.build_submission_packet().map_err(|e| {
            MeshPacketError::SessionError(alloc::format!("build_submission_packet: {e:?}"))
        })?
    };

    for cmd in session_packet.into_commands() {
        packet.push(cmd);
    }

    if !is_canvas {
        packet.push(GpuCommand::CopyTextureToBuffer {
            texture_id: MESH_TARGET_TEXTURE_ID,
            buffer_id: MESH_READBACK_BUFFER_ID,
            width: input.width,
            height: input.height,
            epoch: Epoch::ZERO,
        });
    }

    Ok(packet)
}

/// Builds a verified [`GpuSubmissionPacket`] from typed dynamic toon mesh input for offscreen rendering.
pub fn build_toon_mesh_submission(
    input: &ToonMeshInput<'_>,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_toon_mesh_submission_internal(input, false)
}

/// Builds a verified [`GpuSubmissionPacket`] from typed dynamic toon mesh input targeting a visible canvas swapchain.
pub fn build_toon_mesh_canvas_submission(
    input: &ToonMeshInput<'_>,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    build_toon_mesh_submission_internal(input, true)
}

/// Encodes a dynamic toon mesh into a wire submission packet.
pub fn build_toon_mesh_packet_impl(
    positions: &[f32],
    normals: &[f32],
    uvs: Option<&[f32]>,
    indices: &[u32],
    model_world: &[f64],
    projection: &[f64],
    camera_view: &[f64],
    model_normal_matrix: &[f64],
    color: &[f32],
    light_direction: &[f32],
    light_color: &[f32],
    side: u32,
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    let input = ToonMeshInput::try_from_raw(
        positions,
        normals,
        uvs,
        indices,
        model_world,
        projection,
        camera_view,
        model_normal_matrix,
        color,
        light_direction,
        light_color,
        side,
        width,
        height,
        webgl_depth,
    )?;

    let packet = if canvas {
        build_toon_mesh_canvas_submission(&input)?
    } else {
        build_toon_mesh_submission(&input)?
    };

    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

fn build_mesh_packet_impl(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    let input = DynamicMeshInput::try_from_raw(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )?;

    let packet = build_mesh_submission(&input)?;
    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet (canonical bridge alias).
pub fn gpu_bridge_build_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    f3d_build_mesh_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet for host verification and unit tests.
pub fn f3d_build_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, String> {
    build_mesh_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet (canonical bridge alias).
pub fn gpu_bridge_build_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, String> {
    f3d_build_mesh_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
}

fn build_mesh_depth_packet_impl(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, MeshPacketError> {
    let input = DynamicMeshInput::try_from_raw(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )?;

    let packet = build_mesh_depth_submission(&input, depth_test, depth_write, depth_compare)?;
    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet with depth state (wasm-bindgen export).
pub fn f3d_build_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_depth_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet with depth state (canonical bridge alias).
pub fn gpu_bridge_build_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    f3d_build_mesh_depth_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet with depth state for host verification and unit tests.
pub fn f3d_build_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, String> {
    build_mesh_depth_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet with depth state (canonical bridge alias).
pub fn gpu_bridge_build_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, String> {
    f3d_build_mesh_depth_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
}

fn build_mesh_canvas_depth_packet_impl(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, MeshPacketError> {
    let input = DynamicMeshInput::try_from_raw(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )?;

    let packet =
        build_mesh_canvas_depth_submission(&input, depth_test, depth_write, depth_compare)?;
    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain with depth state (wasm-bindgen export).
pub fn f3d_build_canvas_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_canvas_depth_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain with depth state (canonical bridge alias).
pub fn gpu_bridge_build_canvas_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    f3d_build_canvas_mesh_depth_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain with depth state for host verification and unit tests.
pub fn f3d_build_canvas_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, String> {
    build_mesh_canvas_depth_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain with depth state (canonical bridge alias).
pub fn gpu_bridge_build_canvas_mesh_depth_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
) -> Result<Vec<u8>, String> {
    f3d_build_canvas_mesh_depth_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
    )
}

fn build_mesh_canvas_packet_impl(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    let input = DynamicMeshInput::try_from_raw(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )?;

    let packet = build_mesh_canvas_submission(&input)?;
    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain (wasm-bindgen export).
pub fn f3d_build_canvas_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_canvas_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain (canonical bridge alias).
pub fn gpu_bridge_build_canvas_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    f3d_build_canvas_mesh_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain for host verification and unit tests.
pub fn f3d_build_canvas_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, String> {
    build_mesh_canvas_packet_impl(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js Mesh-to-Wasm submission packet targeting a visible canvas swapchain (canonical bridge alias).
pub fn gpu_bridge_build_canvas_mesh_packet(
    positions: &[f32],
    indices: &[u32],
    model_view: &[f64],
    projection: &[f64],
    color: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
) -> Result<Vec<u8>, String> {
    f3d_build_canvas_mesh_packet(
        positions,
        indices,
        model_view,
        projection,
        color,
        width,
        height,
        webgl_depth,
    )
}

fn build_mesh_batch_packet_impl(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    canvas: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    if vertex_counts.is_empty() {
        return Err(MeshPacketError::EmptyMeshList);
    }
    let num_meshes = vertex_counts.len();
    let expected_mv_len = num_meshes
        .checked_mul(16)
        .ok_or_else(|| MeshPacketError::InvalidDimensions("model_views length overflow".into()))?;
    if model_views.len() != expected_mv_len {
        return Err(MeshPacketError::InvalidMatrixLength {
            name: "model_views",
            len: model_views.len(),
        });
    }
    if projection.len() != 16 {
        return Err(MeshPacketError::InvalidMatrixLength {
            name: "projection",
            len: projection.len(),
        });
    }
    let expected_colors_len = num_meshes
        .checked_mul(4)
        .ok_or_else(|| MeshPacketError::InvalidDimensions("colors length overflow".into()))?;
    if colors.len() != expected_colors_len {
        return Err(MeshPacketError::InvalidColorLength { len: colors.len() });
    }

    let mut total_vertices: usize = 0;
    for &vc in vertex_counts {
        total_vertices = total_vertices.checked_add(vc as usize).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("total vertex count overflow".into())
        })?;
    }
    let expected_pos_len = total_vertices.checked_mul(3).ok_or_else(|| {
        MeshPacketError::InvalidDimensions("total positions length overflow".into())
    })?;
    if positions.len() != expected_pos_len {
        return Err(MeshPacketError::InvalidPositionLength {
            len: positions.len(),
        });
    }

    let mut inputs = Vec::with_capacity(num_meshes);
    let mut current_v_offset: usize = 0;
    for i in 0..num_meshes {
        let v_count = vertex_counts[i] as usize;
        let pos_start = current_v_offset * 3;
        let pos_end = pos_start + v_count * 3;
        let pos_slice = &positions[pos_start..pos_end];
        let mv_slice = &model_views[i * 16..(i + 1) * 16];
        let col_slice = &colors[i * 4..(i + 1) * 4];

        let input = DynamicMeshInput::try_from_raw(
            pos_slice,
            &[],
            mv_slice,
            projection,
            col_slice,
            width,
            height,
            webgl_depth,
        )?;
        inputs.push(input);
        current_v_offset += v_count;
    }

    let packet = if canvas {
        if depth_test || depth_write {
            build_multi_mesh_canvas_depth_submission(
                &inputs,
                depth_test,
                depth_write,
                depth_compare,
            )?
        } else {
            build_multi_mesh_canvas_submission(&inputs)?
        }
    } else {
        if depth_test || depth_write {
            build_multi_mesh_depth_submission(&inputs, depth_test, depth_write, depth_compare)?
        } else {
            build_multi_mesh_submission(&inputs)?
        }
    };

    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a batch of dynamic Three.js meshes into a unified submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_batch_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_batch_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
        canvas,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a batch of dynamic Three.js meshes into a unified submission packet for host verification and unit tests.
pub fn f3d_build_mesh_batch_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    canvas: bool,
) -> Result<Vec<u8>, String> {
    build_mesh_batch_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
        canvas,
    )
    .map_err(|e| e.to_string())
}

/// Internal helper encoding a batch of dynamic Three.js meshes with optional per-vertex colors into a unified submission packet.
fn build_mesh_batch_unified_internal(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: Option<&[f32]>,
    clear_color: Option<[f32; 4]>,
) -> Result<Vec<u8>, MeshPacketError> {
    let num_meshes = vertex_counts.len();
    if num_meshes == 0 {
        return Err(MeshPacketError::EmptyMeshList);
    }
    let expected_mv_len = num_meshes
        .checked_mul(16)
        .ok_or_else(|| MeshPacketError::InvalidDimensions("model_views length overflow".into()))?;
    if model_views.len() != expected_mv_len {
        return Err(MeshPacketError::InvalidMatrixLength {
            name: "model_views",
            len: model_views.len(),
        });
    }
    if projection.len() != 16 {
        return Err(MeshPacketError::InvalidMatrixLength {
            name: "projection",
            len: projection.len(),
        });
    }
    let expected_colors_len = num_meshes
        .checked_mul(4)
        .ok_or_else(|| MeshPacketError::InvalidDimensions("colors length overflow".into()))?;
    if colors.len() != expected_colors_len {
        return Err(MeshPacketError::InvalidColorLength { len: colors.len() });
    }
    if cull_modes.len() != num_meshes {
        return Err(MeshPacketError::InvalidCullArrayLength {
            name: "cull_modes",
            expected: num_meshes,
            actual: cull_modes.len(),
        });
    }
    if front_faces.len() != num_meshes {
        return Err(MeshPacketError::InvalidCullArrayLength {
            name: "front_faces",
            expected: num_meshes,
            actual: front_faces.len(),
        });
    }
    if depth_tests.len() != num_meshes {
        return Err(MeshPacketError::InvalidDepthArrayLength {
            name: "depth_tests",
            expected: num_meshes,
            actual: depth_tests.len(),
        });
    }
    if depth_writes.len() != num_meshes {
        return Err(MeshPacketError::InvalidDepthArrayLength {
            name: "depth_writes",
            expected: num_meshes,
            actual: depth_writes.len(),
        });
    }
    if depth_compares.len() != num_meshes {
        return Err(MeshPacketError::InvalidDepthArrayLength {
            name: "depth_compares",
            expected: num_meshes,
            actual: depth_compares.len(),
        });
    }
    if color_writes.len() != num_meshes {
        return Err(MeshPacketError::InvalidColorWriteArrayLength {
            expected: num_meshes,
            actual: color_writes.len(),
        });
    }
    for &cm in cull_modes {
        if cm > 2 {
            return Err(MeshPacketError::InvalidCullMode { value: cm });
        }
    }
    for &ff in front_faces {
        if ff > 1 {
            return Err(MeshPacketError::InvalidFrontFace { value: ff });
        }
    }
    for &dt in depth_tests {
        if dt > 1 {
            return Err(MeshPacketError::InvalidDepthTest { value: dt });
        }
    }
    for &dw in depth_writes {
        if dw > 1 {
            return Err(MeshPacketError::InvalidDepthWrite { value: dw });
        }
    }
    for &dc in depth_compares {
        if !(1..=8).contains(&dc) {
            return Err(MeshPacketError::InvalidDepthCompare { value: dc });
        }
    }
    for &cw in color_writes {
        if cw > 1 {
            return Err(MeshPacketError::InvalidColorWrite { value: cw });
        }
    }

    let mut total_vertices: usize = 0;
    for &vc in vertex_counts {
        total_vertices = total_vertices.checked_add(vc as usize).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("total vertex count overflow".into())
        })?;
    }
    let expected_pos_len = total_vertices.checked_mul(3).ok_or_else(|| {
        MeshPacketError::InvalidDimensions("total positions length overflow".into())
    })?;
    if positions.len() != expected_pos_len {
        return Err(MeshPacketError::InvalidPositionLength {
            len: positions.len(),
        });
    }

    if let Some(vc) = vertex_colors {
        let expected_vc_len = total_vertices.checked_mul(4).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("total vertex colors length overflow".into())
        })?;
        if vc.len() != expected_vc_len {
            return Err(MeshPacketError::InvalidVertexColorLength {
                expected: expected_vc_len,
                actual: vc.len(),
            });
        }
    }

    let mut inputs = Vec::with_capacity(num_meshes);
    let mut current_v_offset: usize = 0;
    for i in 0..num_meshes {
        let v_count = vertex_counts[i] as usize;
        let pos_start = current_v_offset * 3;
        let pos_end = pos_start + v_count * 3;
        let pos_slice = &positions[pos_start..pos_end];
        let mv_slice = &model_views[i * 16..(i + 1) * 16];
        let col_slice = &colors[i * 4..(i + 1) * 4];

        let mut input = DynamicMeshInput::try_from_raw(
            pos_slice,
            &[],
            mv_slice,
            projection,
            col_slice,
            width,
            height,
            webgl_depth,
        )?
        .with_cull(cull_modes[i] as u32, front_faces[i] as u32)?
        .with_depth_options(depth_tests[i] != 0, depth_writes[i] != 0, depth_compares[i])?
        .with_color_write(color_writes[i] != 0);

        if let Some(vc) = vertex_colors {
            let vc_start = current_v_offset * 4;
            let vc_end = vc_start + v_count * 4;
            input = input.with_vertex_colors(&vc[vc_start..vc_end])?;
        }

        inputs.push(input);
        current_v_offset += v_count;
    }

    let packet = if canvas {
        build_multi_mesh_canvas_submission_internal(&inputs, None, clear_color)?
    } else {
        build_multi_mesh_submission_internal(&inputs, None, clear_color)?
    };

    packet
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// and per-mesh depth testing/writing into a unified submission packet.
pub fn build_mesh_batch_cull_depth_color_packet_impl(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    build_mesh_batch_unified_internal(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        None,
        None,
    )
}

/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// per-mesh depth testing/writing, per-mesh color write, and optional per-vertex colors into a unified submission packet.
pub fn build_mesh_batch_vertex_color_packet_impl(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: &[f32],
) -> Result<Vec<u8>, MeshPacketError> {
    build_mesh_batch_unified_internal(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        Some(vertex_colors),
        None,
    )
}

/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// per-mesh depth testing/writing, per-mesh color write, per-vertex colors, and pass clear color into a unified submission packet.
pub fn build_mesh_batch_vertex_color_clear_packet_impl(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: &[f32],
    clear_color: &[f32],
) -> Result<Vec<u8>, MeshPacketError> {
    if clear_color.len() != 4 {
        return Err(MeshPacketError::InvalidClearColorLength {
            len: clear_color.len(),
        });
    }
    let clear_rgba = [
        clear_color[0],
        clear_color[1],
        clear_color[2],
        clear_color[3],
    ];
    build_mesh_batch_unified_internal(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        Some(vertex_colors),
        Some(clear_rgba),
    )
}

/// Builds a clear-only [`GpuSubmissionPacket`] for empty scenes
/// with a background color (without any mesh draws, pipelines, or dummy resources).
pub fn build_scene_clear_submission(
    width: u32,
    height: u32,
    clear_color: &[f32],
    canvas: bool,
) -> Result<GpuSubmissionPacket, MeshPacketError> {
    if width == 0 || height == 0 {
        return Err(MeshPacketError::ZeroDimensions { width, height });
    }
    if clear_color.len() != 4 {
        return Err(MeshPacketError::InvalidClearColorLength {
            len: clear_color.len(),
        });
    }
    let clear_rgba = [
        clear_color[0],
        clear_color[1],
        clear_color[2],
        clear_color[3],
    ];

    let mut packet = GpuSubmissionPacket::new();

    if canvas {
        packet.push(GpuCommand::RenderPass {
            target_type: TARGET_CANVAS,
            target_id: MESH_CANVAS_TARGET_ID,
            clear_color: clear_rgba,
            pipeline_id: 0,
            vertex_buffer_id: 0,
            vertex_count: 0,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 0,
            load_op: LOAD_OP_CLEAR,
            store_op: STORE_OP_STORE,
            pass_flags: PASS_FLAG_NEW_PASS,
        });
    } else {
        let bytes_per_row = aligned_bytes_per_row(width).map_err(|e| {
            MeshPacketError::InvalidDimensions(alloc::format!("width {width}: {e:?}"))
        })?;
        let readback_size = bytes_per_row.checked_mul(height).ok_or_else(|| {
            MeshPacketError::InvalidDimensions("readback size calculation overflow".into())
        })?;

        with_global_resource_table(|table| {
            table.register(MESH_TARGET_TEXTURE_ID);
            table.register(MESH_READBACK_BUFFER_ID);
        });

        packet.push(GpuCommand::CreateTexture {
            texture_id: MESH_TARGET_TEXTURE_ID,
            width,
            height,
            format: TARGET_FORMAT_RGBA8UNORM,
            usage: TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE_COPY_SRC,
        });
        packet.push(GpuCommand::CreateBuffer {
            buffer_id: MESH_READBACK_BUFFER_ID,
            size: readback_size,
            usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST,
        });
        packet.push(GpuCommand::RenderPass {
            target_type: TARGET_OFFSCREEN,
            target_id: MESH_TARGET_TEXTURE_ID,
            clear_color: clear_rgba,
            pipeline_id: 0,
            vertex_buffer_id: 0,
            vertex_count: 0,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 0,
            load_op: LOAD_OP_CLEAR,
            store_op: STORE_OP_STORE,
            pass_flags: PASS_FLAG_NEW_PASS,
        });
        packet.push(GpuCommand::CopyTextureToBuffer {
            texture_id: MESH_TARGET_TEXTURE_ID,
            buffer_id: MESH_READBACK_BUFFER_ID,
            width,
            height,
            epoch: Epoch::ZERO,
        });
    }

    Ok(packet)
}

/// Encodes a clear-only pass for empty scenes with a background color into a submission packet.
pub fn build_scene_clear_packet_impl(
    width: u32,
    height: u32,
    clear_color: &[f32],
    canvas: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    build_scene_clear_submission(width, height, clear_color, canvas)?
        .encode()
        .map_err(|e| MeshPacketError::EncodeError(alloc::format!("{e:?}")))
}

/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding, and per-mesh depth into a unified submission packet.
pub fn build_mesh_batch_cull_depth_packet_impl(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    let color_writes = alloc::vec![1u8; vertex_counts.len()];
    build_mesh_batch_cull_depth_color_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        &color_writes,
        width,
        height,
        webgl_depth,
        canvas,
    )
}

/// Encodes a batch of dynamic Three.js meshes with explicit face culling and front-face winding into a unified submission packet.
pub fn build_mesh_batch_cull_packet_impl(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    canvas: bool,
) -> Result<Vec<u8>, MeshPacketError> {
    let num_meshes = vertex_counts.len();
    let effective_compare = if !depth_test && !depth_write && !(1..=8).contains(&depth_compare) {
        DEPTH_COMPARE_ALWAYS
    } else {
        depth_compare
    };
    let depth_tests = alloc::vec![if depth_test { 1u8 } else { 0u8 }; num_meshes];
    let depth_writes = alloc::vec![if depth_write { 1u8 } else { 0u8 }; num_meshes];
    let depth_compares = alloc::vec![effective_compare; num_meshes];

    build_mesh_batch_cull_depth_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        &depth_tests,
        &depth_writes,
        &depth_compares,
        width,
        height,
        webgl_depth,
        canvas,
    )
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling and front-face winding into a unified submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_batch_cull_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_batch_cull_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
        canvas,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding, and per-mesh depth into a unified submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_batch_cull_depth_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_batch_cull_depth_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        width,
        height,
        webgl_depth,
        canvas,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding, per-mesh depth, and per-mesh color write into a unified submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_batch_cull_depth_color_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_batch_cull_depth_color_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// per-mesh depth, per-mesh color write, and per-vertex colors into a unified submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_batch_vertex_color_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: &[f32],
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_batch_vertex_color_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        vertex_colors,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// per-mesh depth, per-mesh color write, per-vertex colors, and pass clear color into a unified submission packet (wasm-bindgen export).
pub fn f3d_build_mesh_batch_vertex_color_clear_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: &[f32],
    clear_color: &[f32],
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_mesh_batch_vertex_color_clear_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        vertex_colors,
        clear_color,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a clear-only pass for empty scenes with a background color into a submission packet (wasm-bindgen export).
pub fn f3d_build_scene_clear_packet(
    width: u32,
    height: u32,
    clear_color: &[f32],
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    build_scene_clear_packet_impl(width, height, clear_color, canvas)
        .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling and front-face winding into a unified submission packet for host verification and unit tests.
pub fn f3d_build_mesh_batch_cull_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    canvas: bool,
) -> Result<Vec<u8>, String> {
    build_mesh_batch_cull_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        width,
        height,
        webgl_depth,
        depth_test,
        depth_write,
        depth_compare,
        canvas,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding, and per-mesh depth into a unified submission packet for host verification and unit tests.
pub fn f3d_build_mesh_batch_cull_depth_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, String> {
    build_mesh_batch_cull_depth_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        width,
        height,
        webgl_depth,
        canvas,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding, per-mesh depth, and per-mesh color write into a unified submission packet for host verification and unit tests.
pub fn f3d_build_mesh_batch_cull_depth_color_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, String> {
    build_mesh_batch_cull_depth_color_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// per-mesh depth, per-mesh color write, and per-vertex colors into a unified submission packet for host verification and unit tests.
pub fn f3d_build_mesh_batch_vertex_color_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: &[f32],
) -> Result<Vec<u8>, String> {
    build_mesh_batch_vertex_color_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        vertex_colors,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a batch of dynamic Three.js meshes with explicit face culling, front-face winding,
/// per-mesh depth, per-mesh color write, per-vertex colors, and pass clear color into a unified submission packet for host verification and unit tests.
pub fn f3d_build_mesh_batch_vertex_color_clear_packet(
    positions: &[f32],
    vertex_counts: &[u32],
    model_views: &[f64],
    projection: &[f64],
    colors: &[f32],
    cull_modes: &[u8],
    front_faces: &[u8],
    depth_tests: &[u8],
    depth_writes: &[u8],
    depth_compares: &[u32],
    color_writes: &[u8],
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
    vertex_colors: &[f32],
    clear_color: &[f32],
) -> Result<Vec<u8>, String> {
    build_mesh_batch_vertex_color_clear_packet_impl(
        positions,
        vertex_counts,
        model_views,
        projection,
        colors,
        cull_modes,
        front_faces,
        depth_tests,
        depth_writes,
        depth_compares,
        color_writes,
        width,
        height,
        webgl_depth,
        canvas,
        vertex_colors,
        clear_color,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a clear-only pass for empty scenes with a background color into a submission packet for host verification and unit tests.
pub fn f3d_build_scene_clear_packet(
    width: u32,
    height: u32,
    clear_color: &[f32],
    canvas: bool,
) -> Result<Vec<u8>, String> {
    build_scene_clear_packet_impl(width, height, clear_color, canvas).map_err(|e| e.to_string())
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js MeshToonNodeMaterial submission packet (wasm-bindgen export).
pub fn f3d_build_toon_mesh_packet(
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    indices: &[u32],
    model_world: &[f64],
    projection: &[f64],
    camera_view: &[f64],
    model_normal_matrix: &[f64],
    color: &[f32],
    light_direction: &[f32],
    light_color: &[f32],
    side: u32,
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    let uv_opt = if uvs.is_empty() { None } else { Some(uvs) };
    build_toon_mesh_packet_impl(
        positions,
        normals,
        uv_opt,
        indices,
        model_world,
        projection,
        camera_view,
        model_normal_matrix,
        color,
        light_direction,
        light_color,
        side,
        width,
        height,
        webgl_depth,
        canvas,
    )
    .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
/// Encodes a dynamic Three.js MeshToonNodeMaterial submission packet via gpu_bridge alias.
pub fn gpu_bridge_build_toon_mesh_packet(
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    indices: &[u32],
    model_world: &[f64],
    projection: &[f64],
    camera_view: &[f64],
    model_normal_matrix: &[f64],
    color: &[f32],
    light_direction: &[f32],
    light_color: &[f32],
    side: u32,
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, wasm_bindgen::JsValue> {
    f3d_build_toon_mesh_packet(
        positions,
        normals,
        uvs,
        indices,
        model_world,
        projection,
        camera_view,
        model_normal_matrix,
        color,
        light_direction,
        light_color,
        side,
        width,
        height,
        webgl_depth,
        canvas,
    )
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js MeshToonNodeMaterial submission packet for host verification and unit tests.
pub fn f3d_build_toon_mesh_packet(
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    indices: &[u32],
    model_world: &[f64],
    projection: &[f64],
    camera_view: &[f64],
    model_normal_matrix: &[f64],
    color: &[f32],
    light_direction: &[f32],
    light_color: &[f32],
    side: u32,
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, String> {
    let uv_opt = if uvs.is_empty() { None } else { Some(uvs) };
    build_toon_mesh_packet_impl(
        positions,
        normals,
        uv_opt,
        indices,
        model_world,
        projection,
        camera_view,
        model_normal_matrix,
        color,
        light_direction,
        light_color,
        side,
        width,
        height,
        webgl_depth,
        canvas,
    )
    .map_err(|e| e.to_string())
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Encodes a dynamic Three.js MeshToonNodeMaterial submission packet via gpu_bridge alias for host verification.
pub fn gpu_bridge_build_toon_mesh_packet(
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    indices: &[u32],
    model_world: &[f64],
    projection: &[f64],
    camera_view: &[f64],
    model_normal_matrix: &[f64],
    color: &[f32],
    light_direction: &[f32],
    light_color: &[f32],
    side: u32,
    width: u32,
    height: u32,
    webgl_depth: bool,
    canvas: bool,
) -> Result<Vec<u8>, String> {
    f3d_build_toon_mesh_packet(
        positions,
        normals,
        uvs,
        indices,
        model_world,
        projection,
        camera_view,
        model_normal_matrix,
        color,
        light_direction,
        light_color,
        side,
        width,
        height,
        webgl_depth,
        canvas,
    )
}
