//! Typed TSL / NodeMaterial shader IR and WGSL lowering for H1's
//! `MeshToonNodeMaterial` (Plan §9.3, §2.7, §5.12; Bead `f3d-15a-early-shader-spike-7k8.3`).
//!
//! Matches pinned Three.js r186 (`148ef33ecb6d2502ff796d4554abd1549c95d519`)
//! `getGradientIrradiance` + `ToonLightingModel` + `MeshToonNodeMaterial`
//! (`upstream/three.js/build/three.webgpu.js:29029-29088`).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible. Any node class
//! not yet translated in this H1 slice is explicitly classified as
//! [`NodeLowerStatus::RetainedBuilderFallback`] so the runtime/compiler can route
//! shader construction to the pinned upstream node builder with honest disclosure
//! (still submitted through the new WebGPU backend).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::capability::DeviceLimits;

use crate::material_key::ShaderError;
use crate::validator::{ValidationReport, validate_wgsl_module};

/// Exact pinned Three.js r186 node classes reached by H1's `MeshToonNodeMaterial`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ToonNodeKind {
    /// `AttributeNode('position', 'vec3')` — local-space vertex position (`@location(0)`).
    PositionLocal,
    /// `AttributeNode('normal', 'vec3')` — local-space vertex normal (`@location(1)`).
    NormalLocal,
    /// `AttributeNode('uv', 'vec2')` — optional texture coordinates (`@location(2)`).
    UvAttribute,
    /// `ModelNode(WORLD_MATRIX)` / `modelViewMatrix` uniform transform.
    ModelViewMatrix,
    /// `CameraNode(PROJECTION_MATRIX)` — WebGPU `[0, 1]` NDC depth projection (no remap).
    ProjectionMatrix,
    /// `ModelNode(NORMAL_MATRIX)` — view-space normal matrix (`mat3x3<f32>`, 3×16B std140 cols).
    NormalMatrix,
    /// `InstancedMeshNode` — per-instance `mat4x4<f32>` storage/vertex transform (H1 `count=10` instanced path).
    InstanceMatrix,
    /// `InstancedMeshNode.instanceColor` — optional per-instance linear RGB multiplier.
    InstanceColor,
    /// `NormalNode(VIEW)` — interpolated & re-normalized view-space surface normal.
    NormalView,
    /// `FrontFacingNode` — `DoubleSide` normal orientation (`select(-n, n, front_facing)`).
    DoubleSideNormalFlip,
    /// `MaterialReferenceNode('color', 'color')` — per-object linear RGB base color.
    MaterialColor,
    /// `MaterialReferenceNode('opacity', 'float')` — scalar alpha opacity.
    MaterialOpacity,
    /// `MaterialReferenceNode('emissive', 'color')` — linear RGB emissive contribution.
    MaterialEmissive,
    /// `MaterialReferenceNode('gradientMap', 'texture')` — optional 1D/2D toon gradient LUT.
    GradientMapTexture,
    /// `DirectionalLightNode` — view-space light direction + `color * intensity` (H1: `0xffffff`, `3.4`).
    DirectionalLightNode,
    /// `AmbientLightNode` — indirect diffuse ambient irradiance (`color * intensity`).
    AmbientLightNode,
    /// `LightsNode` / `LightingContextNode` — aggregates direct + indirect diffuse accumulation.
    LightingContextNode,
    /// `getGradientIrradiance` — `dotNL * 0.5 + 0.5`, `fwidth`-antialiased `0.7..1.0` step or `gradientMap.r`.
    ToonGradientIrradiance,
    /// `ToonLightingModel` + `BRDF_Lambert` (`diffuseColor.rgb * RECIPROCAL_PI`).
    ToonLightingModel,
    /// `ColorSpaceNode(LINEAR_TO_SRGB)` — `sRGBTransferOETF` output encoding on `unorm8` canvas.
    LinearToSrgbOutput,
    /// Unrecognized / custom TSL node outside H1's finite slice (disclosed upstream builder fallback).
    CustomOrUnsupported {
        /// Upstream TSL node class name (e.g. `"BumpMapNode"`, `"PositionWorldTriplanar"`).
        node_class: String,
        /// Short explanation of why H1's static translator routes to retained upstream builder.
        reason: String,
    },
}

impl ToonNodeKind {
    /// Canonical upstream node class label used in `{node, status}` coverage reports.
    #[must_use]
    pub fn node_name(&self) -> &str {
        match self {
            Self::PositionLocal => "PositionLocal(AttributeNode:position)",
            Self::NormalLocal => "NormalLocal(AttributeNode:normal)",
            Self::UvAttribute => "UvAttribute(AttributeNode:uv)",
            Self::ModelViewMatrix => "ModelViewMatrix(ModelNode:modelViewMatrix)",
            Self::ProjectionMatrix => "ProjectionMatrix(CameraNode:projectionMatrix)",
            Self::NormalMatrix => "NormalMatrix(ModelNode:normalMatrix)",
            Self::InstanceMatrix => "InstanceMatrix(InstancedMeshNode:instanceMatrix)",
            Self::InstanceColor => "InstanceColor(InstancedMeshNode:instanceColor)",
            Self::NormalView => "NormalView(NormalNode:view)",
            Self::DoubleSideNormalFlip => "DoubleSideNormalFlip(FrontFacingNode)",
            Self::MaterialColor => "MaterialColor(MaterialReferenceNode:color)",
            Self::MaterialOpacity => "MaterialOpacity(MaterialReferenceNode:opacity)",
            Self::MaterialEmissive => "MaterialEmissive(MaterialReferenceNode:emissive)",
            Self::GradientMapTexture => "GradientMapTexture(MaterialReferenceNode:gradientMap)",
            Self::DirectionalLightNode => "DirectionalLightNode",
            Self::AmbientLightNode => "AmbientLightNode",
            Self::LightingContextNode => "LightingContextNode",
            Self::ToonGradientIrradiance => "ToonGradientIrradiance(Fn:getGradientIrradiance)",
            Self::ToonLightingModel => "ToonLightingModel(BRDF_Lambert)",
            Self::LinearToSrgbOutput => "LinearToSrgbOutput(ColorSpaceNode:sRGBTransferOETF)",
            Self::CustomOrUnsupported { node_class, .. } => node_class.as_str(),
        }
    }
}

/// Translation status for each node class recorded in [`NodeCoverageEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NodeLowerStatus {
    /// Lowered natively to typed IR and WGSL by `f3d-shader::toon_node` (new Rust ownership).
    Translated,
    /// Not in H1's static slice; routed to pinned upstream `WGSLNodeBuilder` (disclosed retained construction).
    RetainedBuilderFallback,
}

impl NodeLowerStatus {
    /// Canonical lowercase JSON string for `evidence/15a.3/` coverage logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Translated => "translated",
            Self::RetainedBuilderFallback => "retained-builder-fallback",
        }
    }
}

/// Single `{node, status}` entry in the H1 translator coverage report (Bead `7k8.3`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeCoverageEntry {
    /// Upstream TSL node class identifier.
    pub node: String,
    /// Whether translated natively or explicitly routed to retained upstream node builder.
    pub status: NodeLowerStatus,
    /// Short human-readable mapping note or fallback justification.
    pub detail: String,
}

/// High-level typed specification of a `MeshToonNodeMaterial` node graph instance.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ToonGraphSpec {
    /// Variant label (e.g. `"h1_toon_mesh"`, `"h1_toon_instanced"`, `"h1_toon_gradient_map"`).
    pub label: String,
    /// `material.side === THREE.DoubleSide` (H1 default is `true`).
    pub double_sided: bool,
    /// `true` when rendering an `InstancedMesh` with per-instance `mat4x4<f32>` transforms.
    pub instanced: bool,
    /// `true` when `InstancedMesh.instanceColor` is present.
    pub instance_color: bool,
    /// `true` when `material.gradientMap` is bound (`texture_2d<f32>` + `sampler`).
    pub has_gradient_map: bool,
    /// Number of directional lights in the lighting context (`0..=4`; H1 uses `1`).
    pub num_dir_lights: u32,
    /// Include ambient indirect irradiance term (`AmbientLightNode`).
    pub has_ambient_light: bool,
    /// Apply `sRGBTransferOETF` in fragment shader (for `bgra8unorm` / `rgba8unorm` swapchains).
    pub output_srgb: bool,
    /// Ordered node graph nodes (populated via [`Self::h1_regular`], [`Self::h1_instanced`],
    /// or caller-constructed graphs including optional custom/unsupported nodes).
    pub nodes: Vec<ToonNodeKind>,
}

impl ToonGraphSpec {
    /// Canonical node graph for H1's non-instanced `MeshToonNodeMaterial`
    /// (`webgpu_performance_renderbundle.html`: `DoubleSide`, per-object `color`,
    /// 1 `DirectionalLight(0xffffff, 3.4)`, no `gradientMap`, sRGB canvas output).
    #[must_use]
    pub fn h1_regular() -> Self {
        Self {
            label: String::from("h1_toon_regular"),
            double_sided: true,
            instanced: false,
            instance_color: false,
            has_gradient_map: false,
            num_dir_lights: 1,
            has_ambient_light: true,
            output_srgb: true,
            nodes: vec![
                ToonNodeKind::PositionLocal,
                ToonNodeKind::NormalLocal,
                ToonNodeKind::ModelViewMatrix,
                ToonNodeKind::ProjectionMatrix,
                ToonNodeKind::NormalMatrix,
                ToonNodeKind::NormalView,
                ToonNodeKind::DoubleSideNormalFlip,
                ToonNodeKind::MaterialColor,
                ToonNodeKind::MaterialOpacity,
                ToonNodeKind::MaterialEmissive,
                ToonNodeKind::DirectionalLightNode,
                ToonNodeKind::AmbientLightNode,
                ToonNodeKind::ToonGradientIrradiance,
                ToonNodeKind::ToonLightingModel,
                ToonNodeKind::LightingContextNode,
                ToonNodeKind::LinearToSrgbOutput,
            ],
        }
    }

    /// Canonical node graph for H1's `InstancedMesh` (`count = 10`, optional `instanceColor`).
    #[must_use]
    pub fn h1_instanced(with_instance_color: bool) -> Self {
        let mut spec = Self::h1_regular();
        spec.label = String::from(if with_instance_color {
            "h1_toon_instanced_color"
        } else {
            "h1_toon_instanced"
        });
        spec.instanced = true;
        spec.instance_color = with_instance_color;
        spec.nodes.insert(5, ToonNodeKind::InstanceMatrix);
        if with_instance_color {
            spec.nodes.insert(6, ToonNodeKind::InstanceColor);
        }
        spec
    }

    /// `MeshToonNodeMaterial` with an explicit `gradientMap` 1D/2D ramp texture.
    #[must_use]
    pub fn h1_with_gradient_map() -> Self {
        let mut spec = Self::h1_regular();
        spec.label = String::from("h1_toon_gradient_map");
        spec.has_gradient_map = true;
        spec.nodes.insert(10, ToonNodeKind::GradientMapTexture);
        spec
    }
}

/// Typed intermediate statement emitted during node-graph lowering prior to WGSL serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TypedIrOp {
    /// Pipeline stage (`"vertex"` or `"fragment"`).
    pub stage: &'static str,
    /// Destination SSA binding name.
    pub dest: String,
    /// Static WGSL value type (e.g. `"vec3<f32>"`, `"vec4<f32>"`).
    pub ty: &'static str,
    /// Originating upstream node class.
    pub source_node: String,
    /// Typed expression summary.
    pub expr: String,
}

/// Complete lowered output of [`lower_mesh_toon_node_graph`].
#[derive(Clone, Debug)]
pub struct ToonLoweredProgram {
    /// Variant label.
    pub label: String,
    /// `true` if every node in `spec.nodes` was natively lowered; `false` if one or more
    /// nodes require the disclosed retained upstream `WGSLNodeBuilder` fallback.
    pub fully_translated: bool,
    /// Lowered typed shader IR ops (vertex followed by fragment).
    pub ir_ops: Vec<TypedIrOp>,
    /// Per-node `{node, status, detail}` coverage report (`evidence/15a.3/`).
    pub coverage: Vec<NodeCoverageEntry>,
    /// Emitted combined WebGPU WGSL (`vs_main` + `fs_main`) when `fully_translated == true`.
    /// `None` when a custom node forces retained upstream builder fallback (never silently drops nodes!).
    pub wgsl: Option<String>,
    /// Structural WGSL validation report (populated when `wgsl.is_some()`).
    pub validation: Option<ValidationReport>,
    /// Number of translated nodes.
    pub translated_count: usize,
    /// Number of retained-builder-fallback nodes.
    pub fallback_count: usize,
}

/// Translates a [`ToonGraphSpec`] into typed shader IR, a `{node, status}` coverage
/// report, and validated WebGPU WGSL matching pinned Three.js r186 `MeshToonNodeMaterial`.
///
/// If the graph contains any [`ToonNodeKind::CustomOrUnsupported`] node, the function
/// records `NodeLowerStatus::RetainedBuilderFallback` and sets `wgsl = None` (refusing
/// to silently omit an unknown node from rendered output!).
///
/// # Errors
/// Returns [`ShaderError`] only if internal WGSL validation fails against `limits`.
pub fn lower_mesh_toon_node_graph(
    spec: &ToonGraphSpec,
    limits: &DeviceLimits,
) -> Result<ToonLoweredProgram, ShaderError> {
    let mut coverage = Vec::with_capacity(spec.nodes.len());
    let mut ir_ops = Vec::new();
    let mut fallback_count = 0usize;

    for node in &spec.nodes {
        match node {
            ToonNodeKind::PositionLocal => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("vertex @location(0) vec3<f32>"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "vertex",
                    dest: String::from("pos_local"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("in.position"),
                });
            }
            ToonNodeKind::NormalLocal => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("vertex @location(1) vec3<f32>"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "vertex",
                    dest: String::from("normal_local"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("in.normal"),
                });
            }
            ToonNodeKind::UvAttribute => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(
                        "unused optional vertex UV (pruned; gradientMap samples dotNL)",
                    ),
                });
            }
            ToonNodeKind::ModelViewMatrix => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("uniform object.model_view: mat4x4<f32>"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "vertex",
                    dest: String::from("mv_pos"),
                    ty: "vec4<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("object.model_view * local_pos4"),
                });
            }
            ToonNodeKind::ProjectionMatrix => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("uniform frame.projection: mat4x4<f32> (native WebGPU [0,1] depth; zero extra Z remap)"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "vertex",
                    dest: String::from("clip_pos"),
                    ty: "vec4<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("frame.projection * mv_pos"),
                });
            }
            ToonNodeKind::NormalMatrix => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(
                        "uniform object.normal_matrix: mat3x3<f32> (3x16B std140 cols)",
                    ),
                });
                ir_ops.push(TypedIrOp {
                    stage: "vertex",
                    dest: String::from("v_normal_view"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("normalize(object.normal_matrix * inst_normal)"),
                });
            }
            ToonNodeKind::InstanceMatrix => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("storage instances[instance_index].matrix: mat4x4<f32> (normal adjugate/upper-3x3 inverse-transpose)"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "vertex",
                    dest: String::from("local_pos4"),
                    ty: "vec4<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("inst.matrix * vec4<f32>(pos_local, 1.0)"),
                });
            }
            ToonNodeKind::InstanceColor => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(
                        "storage instances[instance_index].color: vec4<f32> (linear RGB)",
                    ),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("diffuse_rgb"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("material.color.rgb * in.v_instance_color"),
                });
            }
            ToonNodeKind::NormalView => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("fragment normalize(in.v_normal_view)"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("normal_view"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("normalize(in.v_normal_view)"),
                });
            }
            ToonNodeKind::DoubleSideNormalFlip => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("@builtin(front_facing) -> select(-n, n, front_facing)"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("facing_normal"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("select(-normal_view, normal_view, in.front_facing)"),
                });
            }
            ToonNodeKind::MaterialColor => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("uniform material.color.rgb (linear)"),
                });
            }
            ToonNodeKind::MaterialOpacity => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("uniform material.color.a"),
                });
            }
            ToonNodeKind::MaterialEmissive => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("uniform material.emissive.rgb (linear)"),
                });
            }
            ToonNodeKind::GradientMapTexture => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(
                        "@group(1) @binding(1..2) texture_2d<f32> + sampler (reads .r)",
                    ),
                });
            }
            ToonNodeKind::DirectionalLightNode => {
                let active = spec.num_dir_lights.min(4);
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: if active == 0 {
                        String::from("0 active directional lights (1-slot WGSL placeholder array)")
                    } else {
                        format!("uniform frame.dir_lights[0..{active}] (view-space dir + linear color*intensity)")
                    },
                });
            }
            ToonNodeKind::AmbientLightNode => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(
                        "uniform frame.ambient_color.rgb (linear color*intensity)",
                    ),
                });
            }
            ToonNodeKind::ToonGradientIrradiance => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(if spec.has_gradient_map {
                        "vec3<f32>(textureSample(gradient_map, gradient_sampler, vec2(dotNL*0.5+0.5, 0.0)).r)"
                    } else {
                        "fw = fwidth(coord)*0.5; mix(0.7, 1.0, smoothstep(0.7-fw.x, 0.7+fw.x, coord.x))"
                    }),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("irradiance"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("get_gradient_irradiance(facing_normal, light.direction.xyz) * light.color.rgb"),
                });
            }
            ToonNodeKind::ToonLightingModel => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from(
                        "BRDF_Lambert: diffuseColor.rgb * 0.3183098861837907 (1/PI)",
                    ),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("direct_diffuse"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from(
                        "direct_diffuse + irradiance * (diffuse_rgb * RECIPROCAL_PI)",
                    ),
                });
            }
            ToonNodeKind::LightingContextNode => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("direct_diffuse + indirect_diffuse * ao + emissive"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("outgoing_light"),
                    ty: "vec3<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from("direct_diffuse + indirect_diffuse + material.emissive.rgb"),
                });
            }
            ToonNodeKind::LinearToSrgbOutput => {
                coverage.push(NodeCoverageEntry {
                    node: node.node_name().to_string(),
                    status: NodeLowerStatus::Translated,
                    detail: String::from("sRGBTransferOETF(vec4(outgoing_light, opacity))"),
                });
                ir_ops.push(TypedIrOp {
                    stage: "fragment",
                    dest: String::from("frag_out"),
                    ty: "vec4<f32>",
                    source_node: node.node_name().to_string(),
                    expr: String::from(
                        "srgb_transfer_oetf(vec4<f32>(outgoing_light, material.color.a))",
                    ),
                });
            }
            ToonNodeKind::CustomOrUnsupported { node_class, reason } => {
                fallback_count += 1;
                coverage.push(NodeCoverageEntry {
                    node: node_class.clone(),
                    status: NodeLowerStatus::RetainedBuilderFallback,
                    detail: reason.clone(),
                });
            }
        }
    }

    let translated_count = coverage.len().saturating_sub(fallback_count);
    let fully_translated = fallback_count == 0;

    if !fully_translated {
        return Ok(ToonLoweredProgram {
            label: spec.label.clone(),
            fully_translated: false,
            ir_ops,
            coverage,
            wgsl: None,
            validation: None,
            translated_count,
            fallback_count,
        });
    }

    let wgsl = emit_toon_wgsl(spec);
    let validation = validate_wgsl_module(&wgsl, limits)?;

    Ok(ToonLoweredProgram {
        label: spec.label.clone(),
        fully_translated: true,
        ir_ops,
        coverage,
        wgsl: Some(wgsl),
        validation: Some(validation),
        translated_count,
        fallback_count,
    })
}

fn emit_toon_wgsl(spec: &ToonGraphSpec) -> String {
    let dir_max = spec.num_dir_lights.min(4);
    let dir_cap = dir_max.max(1);

    let instance_decl = if spec.instanced {
        r#"
struct InstanceRecord {
    matrix: mat4x4<f32>,
    color: vec4<f32>, // linear RGB in .xyz (defaults to 1,1,1,1 when unused)
}

@group(0) @binding(2)
var<storage, read> instances: array<InstanceRecord>;

fn inverse_transpose_mat3(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    let det = dot(m[0], c0);
    let inv_det = select(1.0, 1.0 / det, abs(det) > 1e-12);
    return mat3x3<f32>(c0 * inv_det, c1 * inv_det, c2 * inv_det);
}
"#
    } else {
        ""
    };

    let vs_inst_builtin = if spec.instanced {
        "    @builtin(instance_index) instance_idx: u32,\n"
    } else {
        ""
    };
    let inst_color_varying = if spec.instanced && spec.instance_color {
        "    @location(1) v_instance_color: vec3<f32>,\n"
    } else {
        ""
    };
    let vs_transform = if spec.instanced {
        let color_assign = if spec.instance_color {
            "    out.v_instance_color = inst.color.rgb;\n"
        } else {
            ""
        };
        format!(
            r#"    let inst = instances[inp.instance_idx];
    let local_pos4 = inst.matrix * vec4<f32>(inp.position, 1.0);
    let inst_m3 = mat3x3<f32>(inst.matrix[0].xyz, inst.matrix[1].xyz, inst.matrix[2].xyz);
    let inst_normal_mat = inverse_transpose_mat3(inst_m3);
    let transformed_normal = object.normal_matrix * (inst_normal_mat * inp.normal);
{color_assign}"#
        )
    } else {
        String::from(
            r#"    let local_pos4 = vec4<f32>(inp.position, 1.0);
    let transformed_normal = object.normal_matrix * inp.normal;
"#,
        )
    };

    let gradient_bindings = if spec.has_gradient_map {
        r#"@group(1) @binding(1)
var gradient_map: texture_2d<f32>;

@group(1) @binding(2)
var gradient_sampler: sampler;

fn get_gradient_irradiance(normal_v: vec3<f32>, light_dir: vec3<f32>) -> vec3<f32> {
    let dot_nl = dot(normal_v, light_dir);
    let coord = vec2<f32>(dot_nl * 0.5 + 0.5, 0.0);
    let g = textureSample(gradient_map, gradient_sampler, coord).r;
    return vec3<f32>(g, g, g);
}
"#
    } else {
        r#"fn get_gradient_irradiance(normal_v: vec3<f32>, light_dir: vec3<f32>) -> vec3<f32> {
    // Exact pinned Three.js r186 getGradientIrradiance (three.webgpu.js:29029-29048).
    // Guard fw.x == 0 on flat faces so WGSL smoothstep(low, high, x) never hits low == high UB.
    let dot_nl = dot(normal_v, light_dir);
    let coord = vec2<f32>(dot_nl * 0.5 + 0.5, 0.0);
    let fw = fwidth(coord) * 0.5;
    let edge_eps = max(fw.x, 1e-6);
    let smooth_val = smoothstep(0.7 - edge_eps, 0.7 + edge_eps, coord.x);
    let hard_val = select(0.0, 1.0, coord.x >= 0.7);
    let t = select(hard_val, smooth_val, fw.x > 0.0);
    return mix(vec3<f32>(0.7, 0.7, 0.7), vec3<f32>(1.0, 1.0, 1.0), t);
}
"#
    };

    let front_facing_param = if spec.double_sided {
        "    @builtin(front_facing) front_facing: bool,\n"
    } else {
        ""
    };
    let double_side_flip = if spec.double_sided {
        "    let normal_v = select(-raw_normal_v, raw_normal_v, inp.front_facing);"
    } else {
        "    let normal_v = raw_normal_v;"
    };
    let diffuse_expr = if spec.instanced && spec.instance_color {
        "material.color.rgb * inp.v_instance_color"
    } else {
        "material.color.rgb"
    };
    let indirect_expr = if spec.has_ambient_light {
        "    let indirect_diffuse = frame.ambient_color.rgb * (diffuse_rgb * RECIPROCAL_PI) * material.emissive.a;"
    } else {
        "    let indirect_diffuse = vec3<f32>(0.0, 0.0, 0.0);"
    };
    let output_encode = if spec.output_srgb {
        "    return srgb_transfer_oetf(vec4<f32>(outgoing_light, material.color.a));"
    } else {
        "    return vec4<f32>(outgoing_light, material.color.a);"
    };

    format!(
        r#"// Lowered by f3d-shader::toon_node (F3D-15a.3) — variant: {label}
// Pinned Three.js r186 MeshToonNodeMaterial / ToonLightingModel (WebGPU [0,1] clip depth).
const RECIPROCAL_PI: f32 = 0.3183098861837907;

struct DirLight {{
    direction: vec4<f32>, // view-space normalized direction toward light in .xyz
    color: vec4<f32>,     // linear color * intensity in .xyz
}}

struct FrameUniforms {{
    projection: mat4x4<f32>,
    ambient_color: vec4<f32>, // linear ambient color * intensity in .xyz
    dir_light_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    dir_lights: array<DirLight, {dir_cap}>,
}}

struct ObjectUniforms {{
    model_view: mat4x4<f32>,
    normal_matrix: mat3x3<f32>, // 3x16B std140 columns (48B)
}}

struct ToonMaterialUniforms {{
    color: vec4<f32>,    // linear RGB + opacity
    emissive: vec4<f32>, // linear emissive RGB + ambientOcclusion (default 1.0) in .a
}}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<uniform> object: ObjectUniforms;
{instance_decl}
@group(1) @binding(0)
var<uniform> material: ToonMaterialUniforms;

{gradient_bindings}
fn srgb_transfer_oetf(val: vec4<f32>) -> vec4<f32> {{
    let safe_rgb = max(val.rgb, vec3<f32>(0.0, 0.0, 0.0));
    let hi = pow(safe_rgb, vec3<f32>(0.41666, 0.41666, 0.41666)) * 1.055 - vec3<f32>(0.055, 0.055, 0.055);
    let lo = safe_rgb * 12.92;
    let encoded = select(hi, lo, safe_rgb <= vec3<f32>(0.0031308, 0.0031308, 0.0031308));
    return vec4<f32>(encoded, val.a);
}}

struct VertexInput {{
{vs_inst_builtin}    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}}

struct VertexOutput {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) v_normal_view: vec3<f32>,
{inst_color_varying}}}

struct FragmentInput {{
{front_facing_param}    @location(0) v_normal_view: vec3<f32>,
{inst_color_varying}}}

@vertex
fn vs_main(inp: VertexInput) -> VertexOutput {{
    var out: VertexOutput;
{vs_transform}    let mv_pos = object.model_view * local_pos4;
    out.clip_pos = frame.projection * mv_pos;
    let n_len = length(transformed_normal);
    out.v_normal_view = select(vec3<f32>(0.0, 0.0, 1.0), transformed_normal / n_len, n_len > 1e-12);
    return out;
}}

@fragment
fn fs_main(inp: FragmentInput) -> @location(0) vec4<f32> {{
    let v_len = length(inp.v_normal_view);
    let raw_normal_v = select(vec3<f32>(0.0, 0.0, 1.0), inp.v_normal_view / v_len, v_len > 1e-12);
{double_side_flip}
    let diffuse_rgb = {diffuse_expr};
    var direct_diffuse = vec3<f32>(0.0, 0.0, 0.0);
    let count = min(frame.dir_light_count, {dir_max}u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {{
        let light = frame.dir_lights[i];
        let irr = get_gradient_irradiance(normal_v, light.direction.xyz) * light.color.rgb;
        direct_diffuse = direct_diffuse + irr * (diffuse_rgb * RECIPROCAL_PI);
    }}
{indirect_expr}
    let outgoing_light = direct_diffuse + indirect_diffuse + material.emissive.rgb;
{output_encode}
}}
"#,
        label = spec.label,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_h1_regular_instanced_and_gradient_map_with_full_coverage() {
        let limits = DeviceLimits::default_webgpu_limits();
        for spec in [
            ToonGraphSpec::h1_regular(),
            ToonGraphSpec::h1_instanced(false),
            ToonGraphSpec::h1_instanced(true),
            ToonGraphSpec::h1_with_gradient_map(),
        ] {
            let prog = lower_mesh_toon_node_graph(&spec, &limits).expect("lower toon");
            assert!(prog.fully_translated, "{}", spec.label);
            assert_eq!(prog.fallback_count, 0);
            assert_eq!(prog.translated_count, spec.nodes.len());
            assert!(
                prog.coverage
                    .iter()
                    .all(|e| e.status == NodeLowerStatus::Translated)
            );
            let wgsl = prog.wgsl.as_deref().expect("emitted WGSL");
            assert!(wgsl.contains("@vertex"));
            assert!(wgsl.contains("@fragment"));
            assert!(wgsl.contains("RECIPROCAL_PI"));
            assert!(wgsl.contains("srgb_transfer_oetf"));
            assert!(wgsl.contains("front_facing"));
            // WebGPU-authored H1 must NOT remap clip Z from [-1, 1] -> [0, 1].
            assert!(!wgsl.contains("clip_pos.z * 0.5"));
            if spec.has_gradient_map {
                assert!(wgsl.contains("textureSample(gradient_map, gradient_sampler"));
            } else {
                assert!(wgsl.contains("fwidth(coord) * 0.5"));
                assert!(wgsl.contains("smoothstep(0.7 - edge_eps, 0.7 + edge_eps, coord.x)"));
            }
            if spec.instanced {
                assert!(wgsl.contains("var<storage, read> instances"));
                assert!(wgsl.contains("inverse_transpose_mat3"));
            }
            if spec.instance_color {
                assert!(wgsl.contains("v_instance_color"));
            }
        }
    }

    #[test]
    fn custom_unknown_tsl_node_reports_disclosed_retained_builder_fallback() {
        let limits = DeviceLimits::default_webgpu_limits();
        let mut spec = ToonGraphSpec::h1_regular();
        spec.nodes.push(ToonNodeKind::CustomOrUnsupported {
            node_class: String::from("TriplanarNormalNode"),
            reason: String::from("outside H1 static toon slice (deferred to F3D-16)"),
        });
        let prog = lower_mesh_toon_node_graph(&spec, &limits).expect("fallback record");
        assert!(!prog.fully_translated);
        assert_eq!(prog.fallback_count, 1);
        assert!(
            prog.wgsl.is_none(),
            "must never silently drop an unsupported node"
        );
        assert!(prog.coverage.iter().any(|e| {
            e.node == "TriplanarNormalNode" && e.status == NodeLowerStatus::RetainedBuilderFallback
        }));
    }
}
