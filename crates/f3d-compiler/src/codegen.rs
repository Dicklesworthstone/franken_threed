//! Typed application specialization tying `f3d-scene`, `f3d-shader`, and `f3d-graph`
//! into a deduplicated, limit-validated `CompiledAppArtifact`.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::capability::DeviceLimits;
use f3d_graph::plan::ExecutionPlan;
use f3d_scene::SceneState;
use f3d_shader::{MaterialFeatureFlags, ShaderError, SpecializedShader, emit_specialized_pbr_wgsl};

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

/// Deterministically augments `base_flags` with visual-preset shader capabilities
/// for [`VisualPresetMode::Studio`] and [`VisualPresetMode::Cinematic`].
///
/// Under [`VisualPresetMode::Parity`] or [`MaterialFeatureFlags::DEPTH_ONLY_PREPASS`],
/// returns `base_flags` bit-for-bit unchanged so parity builds emit zero extra ALU,
/// varyings, bindings, or MRT attachments.
#[must_use]
pub const fn lower_material_flags_for_preset(
    base_flags: MaterialFeatureFlags,
    visual_preset: VisualPresetMode,
) -> MaterialFeatureFlags {
    if visual_preset.is_parity() || base_flags.contains(MaterialFeatureFlags::DEPTH_ONLY_PREPASS) {
        return base_flags;
    }
    let mut lowered = base_flags
        .union(MaterialFeatureFlags::GBUFFER_MRT)
        .union(MaterialFeatureFlags::MOTION_VECTORS);
    if base_flags.contains(MaterialFeatureFlags::LIT) {
        lowered = lowered
            .union(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
            .union(MaterialFeatureFlags::MULTI_SCATTERING_GGX)
            .union(MaterialFeatureFlags::EON_DIFFUSE)
            .union(MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION)
            .union(MaterialFeatureFlags::SHADOW_TERMINATOR_OFFSET)
            .union(MaterialFeatureFlags::SHADOW_CSM_PCSS);
    }
    if base_flags.contains(MaterialFeatureFlags::ALPHA_TEST) {
        lowered = lowered.union(MaterialFeatureFlags::HASHED_ALPHA);
    }
    lowered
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
        let effective_flags = lower_material_flags_for_preset(mat.flags, visual_preset);
        if let Some(existing) = pipelines.iter_mut().find(|p| p.flags == effective_flags) {
            existing.shared_by_materials.push(mat.label.clone());
            continue;
        }
        let spec: SpecializedShader =
            emit_specialized_pbr_wgsl(effective_flags, limits).map_err(|error| {
                CompilerError::Shader {
                    material: mat.label.clone(),
                    error,
                }
            })?;

        let mut shared = Vec::new();
        shared.push(mat.label.clone());
        pipelines.push(CompiledPipeline {
            cache_key: spec.content_hash,
            flags: effective_flags,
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
        assert_eq!(
            parity_plan.decisions[0].route,
            FeatureRoute::SpecializedWebGpu
        );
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
            MaterialSpec {
                label: String::from("wall_a"),
                flags: base_flags,
            },
            MaterialSpec {
                label: String::from("wall_b"),
                flags: base_flags,
            },
            MaterialSpec {
                label: String::from("foliage"),
                flags: instanced_flags,
            },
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
        assert_eq!(
            artifact.pipelines[0].shared_by_materials,
            vec!["wall_a", "wall_b"]
        );
        assert_eq!(artifact.pipelines[1].shared_by_materials, vec!["foliage"]);
        assert!(
            artifact.pipelines[1]
                .wgsl
                .contains("@builtin(instance_index)")
        );
    }

    #[test]
    fn vq2_26_visual_preset_lowering_isolates_parity_and_lowers_studio_cinematic() {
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
        .expect("valid render plan");

        let lit_base = MaterialFeatureFlags::LIT
            .union(MaterialFeatureFlags::PBR_STANDARD)
            .union(MaterialFeatureFlags::ALBEDO_MAP)
            .union(MaterialFeatureFlags::METALLIC_ROUGHNESS_MAP);
        let cutout_lit = lit_base.union(MaterialFeatureFlags::ALPHA_TEST);
        let unlit_base = MaterialFeatureFlags::ALBEDO_MAP;
        let depth_pass =
            MaterialFeatureFlags::DEPTH_ONLY_PREPASS.union(MaterialFeatureFlags::INSTANCING);

        let mats = vec![
            MaterialSpec {
                label: String::from("hero_pbr"),
                flags: lit_base,
            },
            MaterialSpec {
                label: String::from("foliage_cutout"),
                flags: cutout_lit,
            },
            MaterialSpec {
                label: String::from("emissive_sign"),
                flags: unlit_base,
            },
            MaterialSpec {
                label: String::from("depth_prepass"),
                flags: depth_pass,
            },
        ];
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
                symbol: String::from("ShaderMaterial_custom"),
                category: String::from("material"),
                requires_native_webgl_handle: false,
                is_host_or_tool_component: false,
                uses_dynamic_shader_hook: true,
                supports_static_specialization: true,
            },
        ];
        let limits = DeviceLimits::default_webgpu_limits();

        // 1. Parity keeps exact base flags with zero MRT/CSM3/EON/AA injection and permits parity benchmark claims.
        let parity_a = compile_specialized_app(
            "mixed_scene",
            VisualPresetMode::Parity,
            &reqs,
            &mats,
            &scene,
            &graph_plan,
            &limits,
        )
        .expect("parity compile");
        let parity_b = compile_specialized_app(
            "mixed_scene",
            VisualPresetMode::Parity,
            &reqs,
            &mats,
            &scene,
            &graph_plan,
            &limits,
        )
        .expect("parity repeat compile");
        assert!(parity_a.route_plan.allow_parity_benchmark_claim);
        assert_eq!(parity_a.route_plan.specialized_count, 1);
        assert_eq!(parity_a.route_plan.general_webgpu_count, 1);
        assert_eq!(parity_a.pipelines[0].flags, lit_base);
        assert_eq!(parity_a.pipelines[0].wgsl, parity_b.pipelines[0].wgsl);
        assert!(!parity_a.pipelines[0].wgsl.contains("FragmentOutput"));
        assert!(!parity_a.pipelines[0].wgsl.contains("csm3_projected_shadow"));
        assert!(!parity_a.pipelines[0].wgsl.contains("f3d_eon_diffuse_brdf"));

        // 2. Studio & Cinematic augment lit/unlit pipelines deterministically and block parity benchmark claims.
        for preset in [VisualPresetMode::Studio, VisualPresetMode::Cinematic] {
            let art = compile_specialized_app(
                "mixed_scene",
                preset,
                &reqs,
                &mats,
                &scene,
                &graph_plan,
                &limits,
            )
            .expect("preset compile");
            assert!(!art.route_plan.allow_parity_benchmark_claim);
            assert_eq!(art.pipelines.len(), 4);

            // Lit PBR pipeline receives Thin-MRT + motion + CSM3 + EON + multi-scattering + Specular AA + horizon occlusion.
            let hero = &art.pipelines[0];
            assert!(hero.flags.contains(MaterialFeatureFlags::GBUFFER_MRT));
            assert!(hero.flags.contains(MaterialFeatureFlags::MOTION_VECTORS));
            assert!(hero.flags.contains(MaterialFeatureFlags::SHADOW_CSM_PCSS));
            assert!(hero.flags.contains(MaterialFeatureFlags::EON_DIFFUSE));
            assert!(
                hero.flags
                    .contains(MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN)
            );
            assert!(
                hero.flags
                    .contains(MaterialFeatureFlags::MULTI_SCATTERING_GGX)
            );
            assert!(
                hero.flags
                    .contains(MaterialFeatureFlags::HORIZON_SPECULAR_OCCLUSION)
            );
            assert!(hero.wgsl.contains("struct FragmentOutput"));
            assert!(hero.wgsl.contains("csm3_projected_shadow"));
            assert!(hero.wgsl.contains("f3d_eon_diffuse_brdf"));
            assert!(hero.wgsl.contains("object_xform.prev_model"));

            // Alpha-test cutout receives hashed alpha in studio/cinematic.
            assert!(
                art.pipelines[1]
                    .flags
                    .contains(MaterialFeatureFlags::HASHED_ALPHA)
            );
            assert!(art.pipelines[1].wgsl.contains("f3d_hashed_alpha_3d"));

            // Unlit receives Thin-MRT + motion without lit-only features.
            assert!(
                art.pipelines[2]
                    .flags
                    .contains(MaterialFeatureFlags::GBUFFER_MRT)
            );
            assert!(
                !art.pipelines[2]
                    .flags
                    .contains(MaterialFeatureFlags::EON_DIFFUSE)
            );
            assert!(
                !art.pipelines[2]
                    .flags
                    .contains(MaterialFeatureFlags::SHADOW_CSM_PCSS)
            );

            // Depth-only prepass remains stripped and identical to parity.
            assert_eq!(art.pipelines[3].flags, depth_pass);
            assert_eq!(art.pipelines[3].cache_key, parity_a.pipelines[3].cache_key);
        }
    }

    #[test]
    fn vq2_26_object_shape_light_classification_separates_static_and_mutated_lights() {
        use crate::ir::{
            ExprKind, IrExpr, IrFunction, IrModule, IrObject, IrProperty, IrStmt, LightKind,
            NumericType, ObjectShape, SemanticIr, StmtKind, file_span,
        };
        use crate::island_analysis::{analyze_islands, classify_scene_lights};
        use crate::partial_eval::CounterClass;
        use f3d_core::ownership::OwnerMode;

        let mut ir = SemanticIr::new("light_scene.js");
        let span = file_span("light_scene.js", 10, 1);
        let mid = ir
            .modules
            .push(IrModule {
                id: String::from("light_scene.js"),
                source_path: String::from("light_scene.js"),
                content_hash: String::from("sha256:lights"),
                is_inline: false,
                has_top_level_side_effects: false,
                has_live_bindings: false,
                imports: Vec::new(),
                dynamic_imports: Vec::new(),
                prototype_writes: Vec::new(),
                classes: Vec::new(),
                functions: Vec::new(),
                span: span.clone(),
            })
            .unwrap();

        let sun = ir
            .objects
            .push(IrObject {
                name: String::from("sun"),
                module: mid,
                shape: ObjectShape::Light {
                    kind: LightKind::Directional,
                    casts_shadow: true,
                },
                owner_mode: OwnerMode::Js,
                escaped: false,
                has_captured_alias: false,
                has_replaced_method: false,
                is_proxy_wrapped: false,
                span: span.clone(),
            })
            .unwrap();
        let moving_point = ir
            .objects
            .push(IrObject {
                name: String::from("torch"),
                module: mid,
                shape: ObjectShape::Light {
                    kind: LightKind::Point,
                    casts_shadow: false,
                },
                owner_mode: OwnerMode::Js,
                escaped: false,
                has_captured_alias: false,
                has_replaced_method: false,
                is_proxy_wrapped: false,
                span: span.clone(),
            })
            .unwrap();
        let ambient = ir
            .objects
            .push(IrObject {
                name: String::from("fill"),
                module: mid,
                shape: ObjectShape::Light {
                    kind: LightKind::Ambient,
                    casts_shadow: true, // AmbientLight cannot cast shadows -> clamped false!
                },
                owner_mode: OwnerMode::Js,
                escaped: false,
                has_captured_alias: false,
                has_replaced_method: false,
                is_proxy_wrapped: false,
                span: span.clone(),
            })
            .unwrap();

        assert!(ir.objects.get(sun).unwrap().shape.allocates_three_id());
        assert_eq!(
            CounterClass::from_shape(&ir.objects.get(sun).unwrap().shape),
            Some(CounterClass::Object3D)
        );

        let prop_pos = ir
            .properties
            .push(IrProperty {
                path: String::from("position.x"),
                ty: NumericType::JsNumber,
                is_ordinary_data_property: true,
                is_f32_boundary: false,
                span: span.clone(),
            })
            .unwrap();
        let rhs = ir
            .exprs
            .push(IrExpr {
                kind: ExprKind::ConstNumber(2.0),
                ty: NumericType::JsNumber,
                span: span.clone(),
            })
            .unwrap();
        let write_stmt = ir
            .stmts
            .push(IrStmt {
                kind: StmtKind::PropertyWrite {
                    object: moving_point,
                    property: prop_pos,
                    expr: rhs,
                },
                span: span.clone(),
            })
            .unwrap();
        let fn_id = ir
            .functions
            .push(IrFunction {
                name: String::from("animate"),
                module: mid,
                is_async: false,
                params: Vec::new(),
                body: vec![write_stmt],
                effects: Vec::new(),
                observations: Vec::new(),
                span: span.clone(),
            })
            .unwrap();
        ir.modules.get_mut(mid).unwrap().functions.push(fn_id);

        let report = analyze_islands(&mut ir);
        let lights = classify_scene_lights(&ir, &report);
        assert_eq!(lights.len(), 3);

        assert_eq!(lights[0].object, sun);
        assert_eq!(lights[0].kind, LightKind::Directional);
        assert!(
            lights[0].is_static,
            "unmutated directional sun must be static"
        );
        assert!(lights[0].casts_shadow);

        assert_eq!(lights[1].object, moving_point);
        assert_eq!(lights[1].kind, LightKind::Point);
        assert!(
            !lights[1].is_static,
            "animated torch light must be classified dynamic"
        );
        assert_eq!(lights[1].mutated_properties, vec!["position.x"]);

        assert_eq!(lights[2].object, ambient);
        assert!(lights[2].is_static);
        assert!(
            !lights[2].casts_shadow,
            "AmbientLight must not report casts_shadow"
        );
    }
}
