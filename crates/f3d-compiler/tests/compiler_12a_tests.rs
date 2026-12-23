//! Comprehensive conformance, adversarial, and fuzz tests for `f3d-compiler`
//! Phase 0/1 pipeline (`F3D-12a.1` / `63y.1`, `12a.2` / `63y.2`, `12a.6` / `63y.6`,
//! and `12a.7` / `63y.7`).
//!
//! Exercises:
//! - Semantic IR arena/span determinism & real `04.1` H1/H2 bundle round-trips
//! - Schema-version mismatch rejection & 2,000-case malformed JSON fuzzing (0 panics)
//! - Bounded `WorklistOptimizer` fixpoint convergence on real H1/H2 and `CapReached` on oscillation
//! - Plan §4.3 5-question island admission for H1 update loop, H2 pinned `MarchingCubes` + JS material selector, and all adversarial refusal variants
//! - Plan §4.8 partial-evaluation taint lattice across all 8 unbound runtime sources, counter/RNG prologue preservation, and capture-advisory non-DCE
//! - Plan §5.6/§6.9 irreversible construction-site route & escape classification across H1, H2, native contracts, plugins, and unknown subclasses

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use f3d_compiler::{
    ALL_UNBOUND_SOURCES, BundleReadError, CaptureAdvisory, CompilerPass, CounterClass, EffectKind,
    ExprKind, FixpointStatus, FoldDecision, ForceWebGlState, INGEST_BUNDLE_SCHEMA_VERSION,
    IrEffect, IrExpr, IrFunction, IrImport, IrModule, IrObject, IrObservation, IrProperty, IrStmt,
    IrValue, IslandKind, IslandRefusalReason, ModuleId, NumericOp, NumericType, ObjectShape,
    ObservationKind, RendererSite, RuntimeEnvironment, SemanticIr, SiteRouteClass, SiteRouteReason,
    StmtKind, UnboundSource, WorklistConfig, WorklistOptimizer, analyze_islands,
    analyze_partial_eval, classify_renderer_sites, file_span, read_ingested_bundle_json,
};
use f3d_core::manifest::FeatureRoute;
use f3d_core::ownership::{Author, OwnerMode};

fn fixture_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/compiler")
        .join(name)
}

/// Builds a canonical H1 animation-loop Semantic IR fixture with per-object rotation/position
/// updates over the object array, `Object3D.updateMatrixWorld`, `renderer.render`, and an
/// Inspector observation boundary.
fn build_h1_update_loop_ir() -> SemanticIr {
    let mut ir = SemanticIr::new("webgpu_performance_renderbundle.html");
    let mid = ir
        .modules
        .push(IrModule {
            id: String::from("h1#inline-1"),
            source_path: String::from("webgpu_performance_renderbundle.html"),
            content_hash: String::from("sha256:h1fixture"),
            is_inline: true,
            has_top_level_side_effects: true,
            has_live_bindings: false,
            imports: Vec::new(),
            dynamic_imports: Vec::new(),
            prototype_writes: Vec::new(),
            classes: Vec::new(),
            functions: Vec::new(),
            span: file_span("webgpu_performance_renderbundle.html", 1, 1),
        })
        .unwrap();

    let mesh_obj = ir
        .objects
        .push(IrObject {
            name: String::from("groupChildMesh"),
            module: mid,
            shape: ObjectShape::Mesh,
            owner_mode: OwnerMode::Js,
            escaped: false,
            has_captured_alias: false,
            has_replaced_method: false,
            is_proxy_wrapped: false,
            span: file_span("webgpu_performance_renderbundle.html", 240, 8),
        })
        .unwrap();
    let renderer_obj = ir
        .objects
        .push(IrObject {
            name: String::from("renderer"),
            module: mid,
            shape: ObjectShape::WebGPURenderer,
            owner_mode: OwnerMode::Js,
            escaped: false,
            has_captured_alias: false,
            has_replaced_method: false,
            is_proxy_wrapped: false,
            span: file_span("webgpu_performance_renderbundle.html", 188, 15),
        })
        .unwrap();

    let prop_rot_x = ir
        .properties
        .push(IrProperty {
            path: String::from("rotation.x"),
            ty: NumericType::JsNumber,
            is_ordinary_data_property: true,
            is_f32_boundary: false,
            span: file_span("webgpu_performance_renderbundle.html", 312, 12),
        })
        .unwrap();
    let prop_pos_y = ir
        .properties
        .push(IrProperty {
            path: String::from("position.y"),
            ty: NumericType::F32Stored,
            is_ordinary_data_property: true,
            is_f32_boundary: true,
            span: file_span("webgpu_performance_renderbundle.html", 313, 12),
        })
        .unwrap();

    let v_time = ir
        .values
        .push(IrValue {
            name: String::from("time"),
            ty: NumericType::JsNumber,
            aliases_object: None,
            span: file_span("webgpu_performance_renderbundle.html", 308, 18),
        })
        .unwrap();
    let v_i = ir
        .values
        .push(IrValue {
            name: String::from("i"),
            ty: NumericType::Int32Coerced,
            aliases_object: None,
            span: file_span("webgpu_performance_renderbundle.html", 310, 14),
        })
        .unwrap();

    // count = 4000
    let e_count = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::ConstNumber(4000.0),
            ty: NumericType::Int32Coerced,
            span: file_span("webgpu_performance_renderbundle.html", 310, 22),
        })
        .unwrap();
    // rotation.x + Math.sin(time) * 0.01
    let e_read_rotx = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::PropertyRead {
                object: mesh_obj,
                property: prop_rot_x,
            },
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 312, 28),
        })
        .unwrap();
    let e_time = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::LocalRef(v_time),
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 312, 42),
        })
        .unwrap();
    let e_sin_time = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::UnaryMath {
                op: NumericOp::Sin,
                arg: e_time,
            },
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 312, 33),
        })
        .unwrap();
    let e_step = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::ConstNumber(0.01),
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 312, 50),
        })
        .unwrap();
    let e_delta = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::Binary {
                op: NumericOp::Mul,
                lhs: e_sin_time,
                rhs: e_step,
            },
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 312, 48),
        })
        .unwrap();
    let e_next_rotx = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::Binary {
                op: NumericOp::Add,
                lhs: e_read_rotx,
                rhs: e_delta,
            },
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 312, 25),
        })
        .unwrap();
    // (i % 64) * 0.5 -> exercises jsnum lowering (`Rem`) + f32 storage boundary (`position.y`)
    let e_i = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::LocalRef(v_i),
            ty: NumericType::Int32Coerced,
            span: file_span("webgpu_performance_renderbundle.html", 313, 28),
        })
        .unwrap();
    let e_64 = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::ConstNumber(64.0),
            ty: NumericType::Int32Coerced,
            span: file_span("webgpu_performance_renderbundle.html", 313, 32),
        })
        .unwrap();
    let e_rem = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::Binary {
                op: NumericOp::Rem,
                lhs: e_i,
                rhs: e_64,
            },
            ty: NumericType::JsNumber,
            span: file_span("webgpu_performance_renderbundle.html", 313, 30),
        })
        .unwrap();

    let s_write_rotx = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::PropertyWrite {
                object: mesh_obj,
                property: prop_rot_x,
                expr: e_next_rotx,
            },
            span: file_span("webgpu_performance_renderbundle.html", 312, 12),
        })
        .unwrap();
    let s_write_posy = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::PropertyWrite {
                object: mesh_obj,
                property: prop_pos_y,
                expr: e_rem,
            },
            span: file_span("webgpu_performance_renderbundle.html", 313, 12),
        })
        .unwrap();
    let s_update_world = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::CallKnown {
                target: String::from("Object3D.updateMatrixWorld"),
                receiver: Some(mesh_obj),
                args: Vec::new(),
            },
            span: file_span("webgpu_performance_renderbundle.html", 314, 12),
        })
        .unwrap();
    let s_loop = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::ForRangeLoop {
                iter_var: v_i,
                count_expr: e_count,
                body: vec![s_write_rotx, s_write_posy, s_update_world],
            },
            span: file_span("webgpu_performance_renderbundle.html", 310, 4),
        })
        .unwrap();

    let obs_render = ir
        .observations
        .push(IrObservation {
            kind: ObservationKind::RenderBoundary,
            observed_objects: vec![mesh_obj],
            label: String::from("renderer.render(scene, camera)"),
            span: file_span("webgpu_performance_renderbundle.html", 320, 4),
        })
        .unwrap();
    let obs_inspector = ir
        .observations
        .push(IrObservation {
            kind: ObservationKind::InspectorRead,
            observed_objects: vec![mesh_obj],
            label: String::from("Inspector frame stats & scene readout"),
            span: file_span("webgpu_performance_renderbundle.html", 321, 4),
        })
        .unwrap();

    let s_render = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::CallKnown {
                target: String::from("renderer.render"),
                receiver: Some(renderer_obj),
                args: Vec::new(),
            },
            span: file_span("webgpu_performance_renderbundle.html", 320, 4),
        })
        .unwrap();
    let s_obs_render = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::Observe {
                observation: obs_render,
            },
            span: file_span("webgpu_performance_renderbundle.html", 320, 4),
        })
        .unwrap();

    let fid = ir
        .functions
        .push(IrFunction {
            module: mid,
            name: String::from("animate"),
            is_async: false,
            params: vec![v_time],
            body: vec![s_loop, s_render, s_obs_render],
            effects: Vec::new(),
            observations: vec![obs_inspector],
            span: file_span("webgpu_performance_renderbundle.html", 308, 1),
        })
        .unwrap();
    ir.modules.get_mut(mid).unwrap().functions.push(fid);
    ir
}

// ============================================================================
// 12a.1 (63y.1): Semantic IR, 04.1 bundle reader, determinism, cap, and fuzzing
// ============================================================================

#[test]
fn t12a1_real_h1_and_h2_bundles_round_trip_deterministically_and_converge() {
    let h1_raw = fs::read_to_string(fixture_path("h1_bundle_04_1.json"))
        .expect("read real H1 04.1 bundle fixture");
    let h2_raw = fs::read_to_string(fixture_path("h2_bundle_04_1.json"))
        .expect("read real H2 04.1 bundle fixture");

    let h1_a = read_ingested_bundle_json(&h1_raw).expect("parse H1 bundle (1)");
    let h1_b = read_ingested_bundle_json(&h1_raw).expect("parse H1 bundle (2)");
    assert_eq!(h1_a.schema_version, INGEST_BUNDLE_SCHEMA_VERSION);
    assert_eq!(h1_a.summary(), h1_b.summary());
    assert_eq!(
        h1_a.render_deterministic_dump(),
        h1_b.render_deterministic_dump()
    );
    assert_eq!(h1_a.modules.len(), 44, "real H1 module count");
    assert_eq!(h1_a.cycles.len(), 4, "real H1 cycle count");
    assert_eq!(h1_a.renderer_sites.len(), 1, "real H1 WebGPURenderer site");

    let h2_a = read_ingested_bundle_json(&h2_raw).expect("parse H2 bundle (1)");
    let h2_b = read_ingested_bundle_json(&h2_raw).expect("parse H2 bundle (2)");
    assert_eq!(h2_a.summary(), h2_b.summary());
    assert_eq!(h2_a.modules.len(), 8, "real H2 module count");
    assert_eq!(h2_a.cycles.len(), 0, "real H2 has 0 cycles");
    assert_eq!(h2_a.renderer_sites.len(), 1, "real H2 WebGLRenderer site");

    // Worklist reaches fixpoint deterministically on BOTH real H1 and real H2 within cap.
    let opt = WorklistOptimizer::default();
    let h1_out = opt.run(h1_a);
    assert!(
        matches!(h1_out.status, FixpointStatus::Converged { iterations } if iterations <= 4),
        "H1 must converge within cap, got {:?}",
        h1_out.status
    );
    assert!(
        !h1_out.trace.is_empty(),
        "worklist must emit structured pass trace"
    );

    let h2_out = opt.run(h2_a);
    assert!(
        matches!(h2_out.status, FixpointStatus::Converged { iterations } if iterations <= 4),
        "H2 must converge within cap, got {:?}",
        h2_out.status
    );

    // Real H2 admits pinned MarchingCubes addon kernel & classifies WebGLRenderer NewBackendEligible.
    let mc_cand = h2_out
        .islands
        .candidates
        .iter()
        .find(|c| c.name == "addon:MarchingCubes")
        .expect("real H2 must recognize MarchingCubes addon");
    assert!(mc_cand.admitted, "pinned r186 MarchingCubes must admit");
    assert_eq!(mc_cand.kind, IslandKind::KnownAddonKernel);
    assert_eq!(h2_out.site_routes.len(), 1);
    assert_eq!(
        h2_out.site_routes[0].classification,
        SiteRouteClass::NewBackendEligible,
        "real H2 plain WebGLRenderer with closed observations is NewBackendEligible per Plan §5.12"
    );
    assert_eq!(h2_out.site_routes[0].route, FeatureRoute::GeneralWebGpu);

    // Real H1 WebGPURenderer has unresolved forceWebGL + 3 escape spans -> ExactRequired.
    assert_eq!(h1_out.site_routes.len(), 1);
    let h1_site = &h1_out.site_routes[0];
    assert_eq!(h1_site.classification, SiteRouteClass::ExactRequired);
    assert_eq!(h1_site.route, FeatureRoute::ExactBackend);
    assert!(
        h1_site
            .reasons
            .contains(&SiteRouteReason::UnresolvedForceWebGL)
    );
    assert!(h1_site.reasons.contains(&SiteRouteReason::OpaqueGlEscape));
    assert!(
        h1_site.spans.len() >= 4,
        "H1 site must include construction span (188:15) plus 3 escape spans, got {:?}",
        h1_site.spans
    );
    assert_eq!(h1_site.spans[0].start_line, 188);
}

#[test]
fn t12a2_h2_requires_the_resolved_addon_and_its_actual_three_dependency() {
    let raw = fs::read_to_string(fixture_path("h2_bundle_04_1.json")).unwrap();
    let original: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let module_id = |suffix: &str| {
        original["modules"]
            .as_object()
            .unwrap()
            .keys()
            .find(|id| id.ends_with(suffix))
            .unwrap()
            .clone()
    };
    let addon = module_id("/MarchingCubes.js");
    let renderer = module_id("/three.module.js");
    let core = module_id("/three.core.js");
    let analyze = |graph: &serde_json::Value| {
        let ir = f3d_compiler::read_ingested_bundle_value(graph).unwrap();
        WorklistOptimizer::default()
            .run(ir)
            .islands
            .candidates
            .into_iter()
            .find(|c| c.name == "addon:MarchingCubes")
            .unwrap()
    };
    let relocated = raw.replace("/upstream/three.js/", "/node_modules/three/");
    assert!(analyze(&serde_json::from_str(&relocated).unwrap()).admitted);

    for case in [
        "changed",
        "missing",
        "redirect",
        "partial",
        "core",
        "other_copy",
    ] {
        let mut graph = original.clone();
        let modules = &mut graph["modules"];
        match case {
            "changed" => modules[&addon]["content_hash"] = "sha256:modified".into(),
            "missing" => {
                modules.as_object_mut().unwrap().remove(&addon);
            }
            "redirect" => {
                modules[&addon]["static_imports"][0]["resolved_id"] =
                    "file:///app/unrelated.js".into()
            }
            "partial" => modules[&addon]["analysis_complete"] = false.into(),
            "core" => modules[&core]["content_hash"] = "sha256:modified".into(),
            "other_copy" => {
                let other = core.replace("/upstream/", "/other/");
                modules[&other] = modules[&core].clone();
                modules[&renderer]["static_imports"][0]["resolved_id"] = other.into();
            }
            _ => unreachable!(),
        }
        let cand = analyze(&graph);
        assert!(!cand.admitted, "{case}");
        assert_eq!(cand.owner_mode, OwnerMode::Js);
        assert!(
            cand.refusals.iter().any(|r| r.reason
                == IslandRefusalReason::UnrecognizedAddonModification
                && r.span.start_line == 39),
            "{case}"
        );
        if case == "core" {
            assert!(
                cand.refusals
                    .iter()
                    .any(|r| r.reason == IslandRefusalReason::PrototypeMutation
                        && r.span.start_line == 3063
                        && r.span.start_col == 2)
            );
        }
    }
}

#[test]
fn t12a1_schema_version_mismatch_and_worklist_iteration_cap_reported_cleanly() {
    let bad_ver = r#"{"schema_version":"2.0.0","entry_path":"app.html","modules":{}}"#;
    let err = read_ingested_bundle_json(bad_ver).expect_err("wrong schema_version must reject");
    assert_eq!(
        err,
        BundleReadError::UnsupportedSchemaVersion {
            expected: String::from("1.0.0"),
            found: String::from("2.0.0"),
        }
    );

    let missing_modules = r#"{"schema_version":"1.0.0","entry_path":"app.html"}"#;
    assert_eq!(
        read_ingested_bundle_json(missing_modules).unwrap_err(),
        BundleReadError::MissingField {
            field: String::from("modules")
        }
    );

    // Pathological oscillating pass must terminate cleanly with CapReached rather than looping.
    let cfg = WorklistConfig {
        max_iterations: 3,
        passes: vec![
            CompilerPass::ShapeRecognition,
            CompilerPass::SyntheticNonConverging,
        ],
        environment: RuntimeEnvironment::default(),
    };
    let opt = WorklistOptimizer::new(cfg);
    let out = opt.run(SemanticIr::new("oscillating.js"));
    assert_eq!(out.status, FixpointStatus::CapReached { max_iterations: 3 });
    assert_eq!(out.trace.len(), 6, "2 passes * 3 iterations");
    assert_eq!(out.trace[5].iteration, 3);
    assert!(out.trace[5].changed);
}

#[test]
fn t12a1_bundle_reader_fuzz_2000_malformed_and_mutated_inputs_never_panic() {
    // Deterministic xorshift64 fuzz corpus exercising invalid UTF-8-like escapes, truncated JSON,
    // wrong field types, huge numbers, deep nesting, and bit-mutated valid bundles.
    let seed_valid = r#"{"schema_version":"1.0.0","entry_path":"a.html","root_entries":["m1"],"modules":{"m1":{"source_path":"a.html","static_imports":[{"specifier":"three","resolved_id":"m2","imported_bindings":[{"local":"T","imported":"*"}]}],"routing_facts":{"has_opaque_gl_escapes":false,"renderer_construction_sites":[{"constructor_name":"WebGLRenderer","force_webgl":false}]}}}}"#;
    let seed_bytes = seed_valid.as_bytes();

    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let malformed_templates = [
        "",
        "null",
        "[]",
        "42",
        "\"hello\"",
        "{}",
        r#"{"schema_version":123,"entry_path":"a","modules":{}}"#,
        r#"{"schema_version":"1.0.0","entry_path":"a","modules":[]}"#,
        r#"{"schema_version":"1.0.0","entry_path":"a","modules":{"bad":42}}"#,
        r#"{"schema_version":"1.0.0","entry_path":"a","modules":{"m":{"static_imports":123,"prototype_writes":[null,1,{}],"classes":[null,123,{"name":9}],"routing_facts":{"renderer_construction_sites":[null,{"force_webgl":999999999999999999999}]}}}}"#,
    ];
    for t in malformed_templates {
        let _ = read_ingested_bundle_json(t);
    }

    let mut rejected = 0usize;
    let mut accepted = 0usize;
    for case in 0..2000usize {
        let mut buf = seed_bytes.to_vec();
        match case % 4 {
            0 => {
                // Truncate at random offset.
                let cut = (next_u64() as usize) % buf.len().max(1);
                buf.truncate(cut);
            }
            1 => {
                // Corrupt 1..=4 bytes inside ASCII range.
                let flips = 1 + ((next_u64() as usize) % 4);
                for _ in 0..flips {
                    let pos = (next_u64() as usize) % buf.len();
                    buf[pos] = 32 + ((next_u64() as u8) % 95);
                }
            }
            2 => {
                // Mutate schema_version or field types in valid JSON.
                let mut val: serde_json::Value = serde_json::from_slice(&buf).unwrap();
                match (next_u64() % 5) as u8 {
                    0 => val["schema_version"] = serde_json::json!(format!("0.{}", next_u64() % 9)),
                    1 => val["modules"] = serde_json::json!(next_u64()),
                    2 => val["modules"]["m1"] = serde_json::json!(["not-an-object"]),
                    3 => val["entry_path"] = serde_json::Value::Null,
                    _ => {
                        val["modules"]["m1"]["routing_facts"]["renderer_construction_sites"][0]["source_span"] =
                            serde_json::json!({"start":{"line":-1,"column":"x"}});
                    }
                }
                buf = serde_json::to_vec(&val).unwrap();
            }
            _ => {
                // Synthetic random JSON tokens.
                let len = 1 + ((next_u64() as usize) % 64);
                let alphabet = b"{}[]:,\"0123456789truefalsenull ";
                buf.clear();
                for _ in 0..len {
                    buf.push(alphabet[(next_u64() as usize) % alphabet.len()]);
                }
            }
        }
        let s = String::from_utf8_lossy(&buf);
        match read_ingested_bundle_json(&s) {
            Ok(_) => accepted += 1,
            Err(_) => rejected += 1,
        }
    }
    assert_eq!(accepted + rejected, 2000);
    assert!(
        rejected >= 1500,
        "majority of mutated/truncated bundles must be rejected cleanly (rejected={rejected})"
    );
}

// ============================================================================
// 12a.2 (63y.2): Plan §4.3 5-question island admission, H1/H2, and adversarial refusals
// ============================================================================

#[test]
fn t12a2_h1_update_loop_admits_with_all_five_answers_and_boundaries() {
    let ir = build_h1_update_loop_ir();
    let out = WorklistOptimizer::default().run(ir);
    assert!(matches!(out.status, FixpointStatus::Converged { .. }));
    assert_eq!(out.islands.admitted_count, 1);
    assert_eq!(out.islands.refused_count, 0);

    let cand = &out.islands.candidates[0];
    assert_eq!(cand.name, "animate");
    assert_eq!(cand.kind, IslandKind::UpdateLoop);
    assert!(cand.admitted);
    assert_eq!(
        cand.owner_mode,
        OwnerMode::Mirrored {
            author: Author::Wasm
        },
        "Inspector observation boundary requires Mirrored(Wasm) ownership"
    );
    // Q1: mutators
    assert_eq!(cand.answers.mutators.len(), 2);
    // Q2: intermediate readers (RenderBoundary + InspectorRead)
    assert_eq!(cand.answers.intermediate_readers.len(), 2);
    assert_eq!(cand.observation_boundaries.len(), 2);
    // Q3: pure ops + covered writes + covered reads + render call barrier
    assert!(cand.answers.pure_ops_count >= 4);
    assert_eq!(cand.answers.covered_writes.len(), 2);
    assert_eq!(cand.answers.covered_reads.len(), 1);
    assert!(!cand.answers.effect_barriers.is_empty());
    // Q4: numeric semantics (`Rem` -> jsnum, `Sin` -> transcendental, `position.y` -> f32 boundary)
    assert!(cand.answers.numeric_semantics.needs_jsnum_lowering);
    assert!(
        cand.answers
            .numeric_semantics
            .jsnum_ops
            .contains(&NumericOp::Rem)
    );
    assert!(
        cand.answers
            .numeric_semantics
            .transcendental_ops
            .contains(&NumericOp::Sin)
    );
    assert_eq!(cand.answers.numeric_semantics.f32_storage_boundaries, 1);
    // Q5: invalidation guards
    assert!(
        cand.answers.invalidation_guards.len() >= 4,
        "admitted H1 island must synthesize shape/method/membership/materialization guards"
    );
    assert!(!out.synthesized_guards.is_empty());
    assert_eq!(out.codegen_ready_islands, vec![String::from("animate")]);

    // Ownership table upgrades the admitted mesh to Mirrored.
    let mesh_entry = out
        .islands
        .ownership_table
        .iter()
        .find(|e| e.name == "groupChildMesh")
        .unwrap();
    assert_eq!(
        mesh_entry.mode,
        OwnerMode::Mirrored {
            author: Author::Wasm
        }
    );
    assert_eq!(mesh_entry.region, "transforms");
}

#[test]
fn t12a2_adversarial_variants_refuse_with_exact_reasons_and_spans_forcing_js() {
    // Variant 1: captured alias to `position`
    {
        let mut ir = build_h1_update_loop_ir();
        ir.objects
            .get_mut(f3d_compiler::ObjectId(0))
            .unwrap()
            .has_captured_alias = true;
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert_eq!(out.islands.candidates[0].owner_mode, OwnerMode::Js);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::CapturedAlias && r.span.start_line == 240)
        );
    }

    // Variant 2: replaced `updateMatrixWorld`
    {
        let mut ir = build_h1_update_loop_ir();
        ir.objects
            .get_mut(f3d_compiler::ObjectId(0))
            .unwrap()
            .has_replaced_method = true;
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::ReplacedMethod)
        );
    }

    // Variant 3: Proxy-wrapped object
    {
        let mut ir = build_h1_update_loop_ir();
        ir.objects
            .get_mut(f3d_compiler::ObjectId(0))
            .unwrap()
            .is_proxy_wrapped = true;
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::ProxyWrappedObject)
        );
    }

    // Variant 4: `eval` inside animate
    {
        let mut ir = build_h1_update_loop_ir();
        let eid = ir
            .effects
            .push(IrEffect {
                function: Some(f3d_compiler::FunctionId(0)),
                kind: EffectKind::DynamicEval,
                span: file_span("webgpu_performance_renderbundle.html", 315, 8),
            })
            .unwrap();
        ir.functions
            .get_mut(f3d_compiler::FunctionId(0))
            .unwrap()
            .effects
            .push(eid);
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::DynamicEval && r.span.start_line == 315)
        );
    }

    // Variant 5: reflective access (`Reflect.set`)
    {
        let mut ir = build_h1_update_loop_ir();
        let eid = ir
            .effects
            .push(IrEffect {
                function: Some(f3d_compiler::FunctionId(0)),
                kind: EffectKind::ReflectiveAccess {
                    target: String::from("Reflect.set"),
                },
                span: file_span("webgpu_performance_renderbundle.html", 316, 8),
            })
            .unwrap();
        ir.functions
            .get_mut(f3d_compiler::FunctionId(0))
            .unwrap()
            .effects
            .push(eid);
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::ReflectiveAccess
                    && r.span.start_line == 316)
        );
    }

    // Variant 6: user prototype mutation (`Object3D.prototype.updateMatrixWorld = ...`)
    {
        let mut ir = build_h1_update_loop_ir();
        let _ = ir.effects.push(IrEffect {
            function: None,
            kind: EffectKind::PrototypeMutation {
                target: String::from("Object3D.prototype.updateMatrixWorld"),
            },
            span: file_span("patch.js", 5, 1),
        });
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::PrototypeMutation)
        );
    }

    // Variant 7: non-ordinary getter/setter property (must NEVER probe getter extra time)
    {
        let mut ir = build_h1_update_loop_ir();
        ir.properties
            .get_mut(f3d_compiler::PropertyId(0))
            .unwrap()
            .is_ordinary_data_property = false;
        let out = WorklistOptimizer::default().run(ir);
        assert_eq!(out.islands.admitted_count, 0);
        assert!(
            out.islands.candidates[0]
                .refusals
                .iter()
                .any(|r| r.reason == IslandRefusalReason::NonOrdinaryProperty)
        );
    }
}

#[test]
fn t12a2_h2_recognizes_pinned_marching_cubes_kernel_and_js_owned_material_selector() {
    let mut ir = SemanticIr::new("webgl_marchingcubes.html");
    let mid = ir
        .modules
        .push(IrModule {
            id: String::from("h2#inline"),
            source_path: String::from("webgl_marchingcubes.html"),
            content_hash: String::from("sha256:h2"),
            is_inline: true,
            has_top_level_side_effects: true,
            has_live_bindings: false,
            imports: Vec::new(),
            dynamic_imports: Vec::new(),
            prototype_writes: Vec::new(),
            classes: Vec::new(),
            functions: Vec::new(),
            span: file_span("webgl_marchingcubes.html", 1, 1),
        })
        .unwrap();

    let mc_obj = ir
        .objects
        .push(IrObject {
            name: String::from("effect"),
            module: mid,
            shape: ObjectShape::MarchingCubes {
                pinned_unmodified: true,
            },
            owner_mode: OwnerMode::Js,
            escaped: false,
            has_captured_alias: false,
            has_replaced_method: false,
            is_proxy_wrapped: false,
            span: file_span("webgl_marchingcubes.html", 140, 8),
        })
        .unwrap();

    let s_mc_update = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::CallKnown {
                target: String::from("MarchingCubes.update"),
                receiver: Some(mc_obj),
                args: Vec::new(),
            },
            span: file_span("webgl_marchingcubes.html", 290, 4),
        })
        .unwrap();
    let _f_cubes = ir
        .functions
        .push(IrFunction {
            module: mid,
            name: String::from("updateCubes"),
            is_async: false,
            params: Vec::new(),
            body: vec![s_mc_update],
            effects: Vec::new(),
            observations: Vec::new(),
            span: file_span("webgl_marchingcubes.html", 250, 1),
        })
        .unwrap();

    // Material selector control flow (branch over 13 material choices -> JsOwnedControlFlow)
    let e_mat_cond = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::UnboundRead {
                source: UnboundSource::Dom,
                symbol: String::from("effectController.material"),
            },
            ty: NumericType::Unknown,
            span: file_span("webgl_marchingcubes.html", 315, 8),
        })
        .unwrap();
    let s_mat_branch = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::Branch {
                condition: e_mat_cond,
                then_body: Vec::new(),
                else_body: Vec::new(),
            },
            span: file_span("webgl_marchingcubes.html", 315, 4),
        })
        .unwrap();
    let _f_selector = ir
        .functions
        .push(IrFunction {
            module: mid,
            name: String::from("selectMaterial"),
            is_async: false,
            params: Vec::new(),
            body: vec![s_mat_branch],
            effects: Vec::new(),
            observations: Vec::new(),
            span: file_span("webgl_marchingcubes.html", 312, 1),
        })
        .unwrap();

    let report = analyze_islands(&mut ir);
    let cubes = report
        .candidates
        .iter()
        .find(|c| c.name == "updateCubes")
        .unwrap();
    assert_eq!(cubes.kind, IslandKind::KnownAddonKernel);
    assert!(cubes.admitted);

    let sel = report
        .candidates
        .iter()
        .find(|c| c.name == "selectMaterial")
        .unwrap();
    assert_eq!(sel.kind, IslandKind::JsOwnedControlFlow);
    assert!(!sel.admitted);
    assert_eq!(sel.owner_mode, OwnerMode::Js);

    // Modified (non-pinned) MarchingCubes refuses cleanly.
    ir.objects.get_mut(mc_obj).unwrap().shape = ObjectShape::MarchingCubes {
        pinned_unmodified: false,
    };
    let mod_report = analyze_islands(&mut ir);
    let mod_cubes = mod_report
        .candidates
        .iter()
        .find(|c| c.name == "updateCubes")
        .unwrap();
    assert!(!mod_cubes.admitted);
    assert!(
        mod_cubes
            .refusals
            .iter()
            .any(|r| r.reason == IslandRefusalReason::UnrecognizedAddonModification)
    );
}

// ============================================================================
// 12a.7 (63y.7): Partial-evaluation environment taint, counters, and non-DCE
// ============================================================================

#[test]
fn t12a7_all_eight_unbound_sources_stop_folding_while_pure_constants_fold() {
    let mut ir = SemanticIr::new("partial_eval_fixture.js");
    let env = RuntimeEnvironment::default();
    assert_eq!(env.unbound_sources.len(), 8);

    // Pure constant expression: 2.0 * 3.141592653589793 -> legal to fold.
    let e_two = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::ConstNumber(2.0),
            ty: NumericType::JsNumber,
            span: file_span("partial_eval_fixture.js", 1, 1),
        })
        .unwrap();
    let e_pi = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::ConstNumber(core::f64::consts::PI),
            ty: NumericType::JsNumber,
            span: file_span("partial_eval_fixture.js", 1, 7),
        })
        .unwrap();
    let e_tau = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::Binary {
                op: NumericOp::Mul,
                lhs: e_two,
                rhs: e_pi,
            },
            ty: NumericType::JsNumber,
            span: file_span("partial_eval_fixture.js", 1, 5),
        })
        .unwrap();

    // One derived arithmetic expression for EACH of the 8 unbound runtime sources.
    let mut derived_ids = Vec::new();
    for (idx, &src) in ALL_UNBOUND_SOURCES.iter().enumerate() {
        let sym = match src {
            UnboundSource::Dom => "document.body.clientWidth",
            UnboundSource::Viewport => "window.innerWidth",
            UnboundSource::Adapter => "adapter.limits.maxTextureDimension2D",
            UnboundSource::QueryString => "new URLSearchParams(location.search).get('count')",
            UnboundSource::Locale => "navigator.language",
            UnboundSource::Clock => "performance.now()",
            UnboundSource::Random => "Math.random()",
            UnboundSource::NetworkResponse => "await fetch('/scene.json')",
        };
        let read_id = ir
            .exprs
            .push(IrExpr {
                kind: ExprKind::UnboundRead {
                    source: src,
                    symbol: String::from(sym),
                },
                ty: NumericType::JsNumber,
                span: file_span("partial_eval_fixture.js", (idx as u32) + 10, 1),
            })
            .unwrap();
        let derived = ir
            .exprs
            .push(IrExpr {
                kind: ExprKind::Binary {
                    op: NumericOp::Mul,
                    lhs: read_id,
                    rhs: e_two,
                },
                ty: NumericType::JsNumber,
                span: file_span("partial_eval_fixture.js", (idx as u32) + 10, 30),
            })
            .unwrap();
        derived_ids.push((src, derived));
    }

    let report = analyze_partial_eval(&ir, &env);
    // Pure constant folded with proof source.
    let tau_dec = report
        .decisions
        .iter()
        .find(|d| matches!(d, FoldDecision::FoldedNumber { expr, .. } if *expr == e_tau))
        .expect("2.0 * PI must fold");
    if let FoldDecision::FoldedNumber {
        value,
        proof_source,
        ..
    } = tau_dec
    {
        assert!((*value - core::f64::consts::TAU).abs() < 1e-12);
        assert!(proof_source.contains("pure_binary(Mul"));
    }

    // Every single one of the 8 unbound sources stops folding with exact taint_path.
    for (src, eid) in derived_ids {
        let dec = report
            .decisions
            .iter()
            .find(|d| matches!(d, FoldDecision::KeptRuntime { expr, .. } if *expr == eid))
            .unwrap_or_else(|| panic!("unbound source {src:?} must stop folding"));
        if let FoldDecision::KeptRuntime { taint_path, .. } = dec {
            assert_eq!(taint_path, &vec![src]);
        }
    }
}

#[test]
fn t12a7_counter_prologue_and_capture_advisory_never_eliminate_branches() {
    let mut ir = SemanticIr::new("h1_url_branches.js");

    // Three.js constructions across counter-assigned classes + 2 Math.random() draws.
    let shapes = [
        ObjectShape::Scene,
        ObjectShape::Camera,
        ObjectShape::Mesh,
        ObjectShape::Mesh,
        ObjectShape::Material,
        ObjectShape::BufferGeometry,
        ObjectShape::Texture,
        ObjectShape::Source,
        ObjectShape::Skeleton,
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let _ = ir.exprs.push(IrExpr {
            kind: ExprKind::ConstructThree { shape },
            ty: NumericType::Unknown,
            span: file_span("h1_url_branches.js", (i as u32) + 1, 1),
        });
    }
    for i in 0..2u32 {
        let _ = ir.exprs.push(IrExpr {
            kind: ExprKind::UnboundRead {
                source: UnboundSource::Random,
                symbol: String::from("Math.random()"),
            },
            ty: NumericType::JsNumber,
            span: file_span("h1_url_branches.js", 30 + i, 1),
        });
    }

    // H1 URL-parameter branch (`?count=...&dynamic=true`) + capture trace that ONLY saw `then=true`.
    let e_query = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::UnboundRead {
                source: UnboundSource::QueryString,
                symbol: String::from("params.get('dynamic')"),
            },
            ty: NumericType::Boolean,
            span: file_span("h1_url_branches.js", 50, 8),
        })
        .unwrap();
    let s_branch = ir
        .stmts
        .push(IrStmt {
            kind: StmtKind::Branch {
                condition: e_query,
                then_body: Vec::new(),
                else_body: Vec::new(),
            },
            span: file_span("h1_url_branches.js", 50, 4),
        })
        .unwrap();

    let env = RuntimeEnvironment::default().with_capture_advisory(CaptureAdvisory {
        observed_branches: vec![(s_branch, true)],
        precompile_hints: vec![String::from("MeshToonMaterial:instanced")],
    });
    let report = analyze_partial_eval(&ir, &env);

    // Counter-advance prologue preserves EXACT IDs & Math.random consumption vs runtime.
    let mut sim_counters: BTreeMap<CounterClass, u64> = BTreeMap::new();
    report.counter_prologue.apply_to(&mut sim_counters);
    assert_eq!(sim_counters[&CounterClass::Object3D], 4); // Scene + Camera + 2 Mesh
    assert_eq!(sim_counters[&CounterClass::Material], 1);
    assert_eq!(sim_counters[&CounterClass::BufferGeometry], 1);
    assert_eq!(sim_counters[&CounterClass::Texture], 1);
    assert_eq!(sim_counters[&CounterClass::Source], 1);
    assert_eq!(sim_counters[&CounterClass::Skeleton], 1);
    assert_eq!(sim_counters[&CounterClass::MathRandomDraw], 2);

    // Capture advisory NEVER eliminates the unobserved `else` branch!
    assert_eq!(report.branch_decisions.len(), 1);
    let bd = &report.branch_decisions[0];
    assert_eq!(bd.stmt, s_branch);
    assert!(bd.statically_reachable_then);
    assert!(bd.statically_reachable_else);
    assert!(bd.kept_executable);
    assert!(bd.capture_advisory_ignored_for_dce);
    assert_eq!(bd.condition_taint, vec![UnboundSource::QueryString]);
}

// ============================================================================
// 12a.6 (63y.6): Irreversible route & escape analysis (plugins, native contracts, subclasses)
// ============================================================================

#[test]
fn t12a6_irreversible_route_classification_covers_escapes_native_contracts_and_closed_sites() {
    let make_single_site_ir =
        |ctor: &str, force_webgl: ForceWebGlState| -> (SemanticIr, ModuleId) {
            let mut ir = SemanticIr::new("app.js");
            let mid = ir
                .modules
                .push(IrModule {
                    id: String::from("app.js"),
                    source_path: String::from("app.js"),
                    content_hash: String::from("sha256:app"),
                    is_inline: false,
                    has_top_level_side_effects: false,
                    has_live_bindings: false,
                    imports: Vec::new(),
                    dynamic_imports: Vec::new(),
                    prototype_writes: Vec::new(),
                    classes: Vec::new(),
                    functions: Vec::new(),
                    span: file_span("app.js", 1, 1),
                })
                .unwrap();
            let _ = ir.renderer_sites.push(RendererSite {
                module: mid,
                constructor_name: String::from(ctor),
                force_webgl,
                has_canvas_option: false,
                has_opaque_gl_escapes: false,
                has_native_context_access: false,
                has_unresolved_context_access: false,
                escaped_to_unknown_plugin: false,
                is_unknown_subclass: !matches!(ctor, "WebGPURenderer" | "WebGLRenderer"),
                escape_spans: Vec::new(),
                span: file_span("app.js", 12, 18),
            });
            (ir, mid)
        };

    // 1. Closed WebGLRenderer (like H2) -> NewBackendEligible
    {
        let (ir, _) = make_single_site_ir("WebGLRenderer", ForceWebGlState::False);
        let d = classify_renderer_sites(&ir);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].classification, SiteRouteClass::NewBackendEligible);
        assert_eq!(d[0].route, FeatureRoute::GeneralWebGpu);
        assert_eq!(
            d[0].reasons,
            vec![SiteRouteReason::ClosedNewBackendEligible]
        );
        assert!(d[0].reasoning.contains("Plan §5.12"));
    }

    // 2. H1 WebGL branch (`forceWebGL: true`) -> ExactRequired
    {
        let (ir, _) = make_single_site_ir("WebGPURenderer", ForceWebGlState::True);
        let d = classify_renderer_sites(&ir);
        assert_eq!(d[0].classification, SiteRouteClass::ExactRequired);
        assert_eq!(d[0].route, FeatureRoute::ExactBackend);
        assert!(d[0].reasons.contains(&SiteRouteReason::ExplicitForceWebGL));
    }

    // 3. Renderer passed to an unknown plugin -> ExactRequired
    {
        let (mut ir, _) = make_single_site_ir("WebGPURenderer", ForceWebGlState::False);
        ir.renderer_sites
            .get_mut(f3d_compiler::SiteId(0))
            .unwrap()
            .escaped_to_unknown_plugin = true;
        let d = classify_renderer_sites(&ir);
        assert_eq!(d[0].classification, SiteRouteClass::ExactRequired);
        assert!(d[0].reasons.contains(&SiteRouteReason::UnknownPluginEscape));
    }

    // 4. Synchronous `readRenderTargetPixels` contract -> ExactRequired with exact call span
    {
        let (mut ir, _) = make_single_site_ir("WebGLRenderer", ForceWebGlState::False);
        let _ = ir.stmts.push(IrStmt {
            kind: StmtKind::CallKnown {
                target: String::from("renderer.readRenderTargetPixels"),
                receiver: None,
                args: Vec::new(),
            },
            span: file_span("app.js", 88, 4),
        });
        let d = classify_renderer_sites(&ir);
        assert_eq!(d[0].classification, SiteRouteClass::ExactRequired);
        assert!(
            d[0].reasons
                .contains(&SiteRouteReason::SyncReadbackContract)
        );
        assert!(d[0].spans.iter().any(|s| s.start_line == 88));
    }

    // 5. `getContext()` -> ExactRequired
    {
        let (mut ir, _) = make_single_site_ir("WebGLRenderer", ForceWebGlState::False);
        let _ = ir.exprs.push(IrExpr {
            kind: ExprKind::CallKnown {
                target: String::from("renderer.getContext"),
                args: Vec::new(),
            },
            ty: NumericType::Unknown,
            span: file_span("app.js", 44, 10),
        });
        let d = classify_renderer_sites(&ir);
        assert_eq!(d[0].classification, SiteRouteClass::ExactRequired);
        assert!(d[0].reasons.contains(&SiteRouteReason::NativeContextAccess));
        assert!(d[0].spans.iter().any(|s| s.start_line == 44));
    }

    // 6. `WebGLXRFallback` import -> ExactRequired
    {
        let (mut ir, mid) = make_single_site_ir("WebGLRenderer", ForceWebGlState::False);
        ir.modules.get_mut(mid).unwrap().imports.push(IrImport {
            specifier: String::from("three/addons/webxr/WebGLXRFallback.js"),
            resolved_id: String::from("three/addons/webxr/WebGLXRFallback.js"),
            target_module: None,
            bindings: vec![(
                String::from("WebGLXRFallback"),
                String::from("WebGLXRFallback"),
            )],
            span: file_span("app.js", 3, 1),
        });
        let d = classify_renderer_sites(&ir);
        assert_eq!(d[0].classification, SiteRouteClass::ExactRequired);
        assert!(
            d[0].reasons
                .contains(&SiteRouteReason::WebGlXrFallbackContract)
        );
    }

    // 7. Unknown Renderer/Backend subclass (§5.6) -> ExactRequired by default
    {
        let (ir, _) = make_single_site_ir("MyCustomWebGLRenderer", ForceWebGlState::False);
        let d = classify_renderer_sites(&ir);
        assert_eq!(d[0].classification, SiteRouteClass::ExactRequired);
        assert!(
            d[0].reasons
                .contains(&SiteRouteReason::UnknownRendererSubclass)
        );
    }
}
