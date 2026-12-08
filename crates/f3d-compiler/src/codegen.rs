//! Typed application specialization tying `f3d-scene`, `f3d-shader`, and `f3d-graph`
//! into a deduplicated, limit-validated `CompiledAppArtifact`.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::capability::DeviceLimits;
use f3d_graph::plan::ExecutionPlan;
use f3d_scene::SceneState;
use f3d_shader::{
    MaterialFeatureFlags, ShaderError, SpecializedShader, emit_specialized_pbr_wgsl,
};

use crate::route::{ImportRequirement, RoutePlan, VisualPresetMode, analyze_application_routes};

/// Input material specification to specialize during application compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaterialSpec {
    /// Human-readable material label from source AST / scene graph.
    pub label: String,
    /// Dead-feature bitflags determining the specialized WGSL variant.
    pub flags: MaterialFeatureFlags,
}

/// Deduplicated, validated shader pipeline produced by the compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompiledPipeline {
    /// Deterministic FNV-1a cache key of the specialized WGSL source.
    pub cache_key: u64,
    /// Feature bitflags represented by this pipeline.
    pub flags: MaterialFeatureFlags,
    /// Names of all source materials sharing this deduplicated pipeline.
    pub shared_by_materials: Vec<String>,
    /// Number of packed inter-stage varying locations consumed.
    pub varying_locations: u32,
    /// Number of `@group/@binding` resource slots validated.
    pub binding_count: usize,
    /// Specialized WGSL source module.
    pub wgsl: String,
}

/// Complete compiled application specialization artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompiledAppArtifact {
    /// Application identifier.
    pub app_name: String,
    /// Honest route classification summary.
    pub route_plan: RoutePlan,
    /// Deduplicated, structurally validated WebGPU shader pipelines.
    pub pipelines: Vec<CompiledPipeline>,
    /// Number of live scene nodes captured from `f3d-scene`.
    pub scene_node_count: usize,
    /// Number of ordered pass segments in the compiled `f3d-graph::ExecutionPlan`.
    pub graph_segment_count: usize,
    /// Number of automatic hazard pass splits recorded by `f3d-graph`.
    pub graph_split_count: usize,
}

/// Errors raised during application specialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompilerError {
    /// Application had an empty execution plan with zero scheduled passes.
    EmptyExecutionPlan,
    /// Specialized shader generation or structural limit validation failed.
    Shader {
        /// Label of the offending material.
        material: String,
        /// Underlying `f3d-shader` error.
        error: ShaderError,
    },
}

impl fmt::Display for CompilerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyExecutionPlan => {
                write!(f, "compiler requires a non-empty f3d-graph ExecutionPlan")
            }
            Self::Shader { material, error } => {
                write!(f, "shader compilation failed for '{material}': {error}")
            }
        }
    }
}

/// Specializes and validates an application package across route analysis,
/// `f3d-scene` static capacity, `f3d-shader` deduplicated WGSL pipelines,
/// and a validated `f3d-graph::ExecutionPlan`.
pub fn compile_specialized_app(
    app_name: &str,
    visual_preset: VisualPresetMode,
    requirements: &[ImportRequirement],
    materials: &[MaterialSpec],
    scene: &SceneState,
    graph_plan: &ExecutionPlan,
    limits: &DeviceLimits,
) -> Result<CompiledAppArtifact, CompilerError> {
    if graph_plan.is_empty() {
        return Err(CompilerError::EmptyExecutionPlan);
    }

    let route_plan = analyze_application_routes(requirements, visual_preset);
    let mut pipelines: Vec<CompiledPipeline> = Vec::new();

    for mat in materials {
        if let Some(existing) = pipelines.iter_mut().find(|p| p.flags == mat.flags) {
            existing.shared_by_materials.push(mat.label.clone());
            continue;
        }
        let spec: SpecializedShader = emit_specialized_pbr_wgsl(mat.flags, limits)
            .map_err(|error| CompilerError::Shader {
                material: mat.label.clone(),
                error,
            })?;

        let mut shared = Vec::new();
        shared.push(mat.label.clone());
        pipelines.push(CompiledPipeline {
            cache_key: spec.content_hash,
            flags: mat.flags,
            shared_by_materials: shared,
            varying_locations: spec.varying_layout.location_count,
            binding_count: spec.validation.bindings.len(),
            wgsl: spec.wgsl,
        });
    }

    Ok(CompiledAppArtifact {
        app_name: String::from(app_name),
        route_plan,
        pipelines,
        scene_node_count: scene.live_count(),
        graph_segment_count: graph_plan.segment_count(),
        graph_split_count: graph_plan.split_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use f3d_core::manifest::FeatureRoute;
    use f3d_graph::build_red_a_blue_b_render_plan;

    #[test]
    fn route_analyzer_separates_four_promises_and_enforces_honesty_guard() {
        let reqs = vec![
            ImportRequirement {
                symbol: String::from("MeshStandardMaterial"),
                category: String::from("material"),
                requires_native_webgl_handle: false,
                is_host_or_tool_component: false,
                uses_dynamic_shader_hook: false,
                supports_static_specialization: true,
            },
            ImportRequirement {
                symbol: String::from("ShaderMaterial_onBeforeCompile"),
                category: String::from("material"),
                requires_native_webgl_handle: false,
                is_host_or_tool_component: false,
                uses_dynamic_shader_hook: true,
                supports_static_specialization: true,
            },
            ImportRequirement {
                symbol: String::from("OrbitControls"),
                category: String::from("controls"),
                requires_native_webgl_handle: false,
                is_host_or_tool_component: true,
                uses_dynamic_shader_hook: false,
                supports_static_specialization: false,
            },
        ];

        let parity_plan = analyze_application_routes(&reqs, VisualPresetMode::Parity);
        assert_eq!(parity_plan.specialized_count, 1);
        assert_eq!(parity_plan.general_webgpu_count, 1);
        assert_eq!(parity_plan.retained_js_count, 1);
        assert_eq!(parity_plan.exact_backend_count, 0);
        assert!(parity_plan.allow_parity_benchmark_claim);
        assert_eq!(parity_plan.decisions[0].route, FeatureRoute::SpecializedWebGpu);
        assert_eq!(parity_plan.decisions[1].route, FeatureRoute::GeneralWebGpu);
        assert_eq!(parity_plan.decisions[2].route, FeatureRoute::RetainedJs);

        // Opt-in visual presets MUST disable parity benchmark claims.
        let studio_plan = analyze_application_routes(&reqs, VisualPresetMode::Studio);
        assert!(!studio_plan.allow_parity_benchmark_claim);

        // Requiring native WebGL handle isolates to ExactBackend and blocks parity acceleration claim.
        let mut gl_reqs = reqs;
        gl_reqs.push(ImportRequirement {
            symbol: String::from("WebGLRenderer.getContext"),
            category: String::from("renderer"),
            requires_native_webgl_handle: true,
            is_host_or_tool_component: false,
            uses_dynamic_shader_hook: false,
            supports_static_specialization: false,
        });
        let exact_plan = analyze_application_routes(&gl_reqs, VisualPresetMode::Parity);
        assert_eq!(exact_plan.exact_backend_count, 1);
        assert!(!exact_plan.allow_parity_benchmark_claim);
    }

    #[test]
    fn compiler_deduplicates_material_pipelines_and_links_scene_and_graph() {
        use f3d_core::ownership::DataVersion;
        use f3d_graph::ResourceId;

        let mut scene = SceneState::with_capacity(8);
        let root = scene.insert_node(None).unwrap();
        let _child = scene.insert_node(Some(root)).unwrap();

        let graph_plan = build_red_a_blue_b_render_plan(
            ResourceId::new(1),
            ResourceId::new(2),
            ResourceId::new(3),
            DataVersion::from_words(0, 1),
            DataVersion::from_words(0, 2),
            0,
            256,
            1,
        )
        .expect("valid Red-A/Blue-B plan");
        let base_flags = MaterialFeatureFlags::LIT
            .union(MaterialFeatureFlags::PBR_STANDARD)
            .union(MaterialFeatureFlags::NORMAL_MAP);
        let instanced_flags = MaterialFeatureFlags::LIT
            .union(MaterialFeatureFlags::PBR_STANDARD)
            .union(MaterialFeatureFlags::INSTANCING)
            .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN);
        let mats = vec![
            MaterialSpec { label: String::from("wall_a"), flags: base_flags },
            MaterialSpec { label: String::from("wall_b"), flags: base_flags },
            MaterialSpec { label: String::from("foliage"), flags: instanced_flags },
        ];
        let reqs = vec![ImportRequirement {
            symbol: String::from("MeshStandardMaterial"),
            category: String::from("material"),
            requires_native_webgl_handle: false,
            is_host_or_tool_component: false,
            uses_dynamic_shader_hook: false,
            supports_static_specialization: true,
        }];

        let artifact = compile_specialized_app(
            "demo_scene",
            VisualPresetMode::Parity,
            &reqs,
            &mats,
            &scene,
            &graph_plan,
            &DeviceLimits::default_webgpu_limits(),
        )
        .expect("specialized app compiles cleanly");

        assert_eq!(artifact.scene_node_count, 2);
        assert_eq!(artifact.graph_segment_count, graph_plan.segment_count());
        // wall_a and wall_b share identical MaterialFeatureFlags -> deduplicated to 2 pipelines!
        assert_eq!(artifact.pipelines.len(), 2);
        assert_eq!(artifact.pipelines[0].shared_by_materials, vec!["wall_a", "wall_b"]);
        assert_eq!(artifact.pipelines[1].shared_by_materials, vec!["foliage"]);
        assert!(artifact.pipelines[1].wgsl.contains("@builtin(instance_index)"));
    }
}
