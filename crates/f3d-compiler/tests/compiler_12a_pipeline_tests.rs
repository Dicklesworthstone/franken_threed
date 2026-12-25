//! Conformance & adversarial tests for the second half of `F3D-12a`:
//! - `12a.4` (`63y.4`): guards, safe deopt without double-execution, materialization, calibrated cost model
//! - `12a.5` (`63y.5`): `#![forbid(unsafe_code)]` Rust kernel codegen + static `eval`-free JS host glue + source maps
//! - `12a.8` (`63y.8`): synchronous run-to-completion lint, exception partial effects, cancellation-latency bound
//! - `12a.9` (`63y.9`): versioned `BuildReport` (JSON + text), Plan §3.5 escape copy byte reporting, no unmeasured claims

use std::fs;
use std::path::Path;

use f3d_compiler::{
    BUILD_REPORT_SCHEMA_VERSION, BarrierCategory, CommitStrategy, CompoundOp, CostModelConstants,
    CostModelInputs, DirtyBatchBitset, EffectKind, ExprKind, GuardRuntimeState, IrEffect, IrExpr,
    IrFunction, IrModule, IrObject, IrObservation, IrProperty, IrStmt, IrValue, NumericOp,
    NumericType, ObjectShape, ObservationKind, RuntimeAssumptionSnapshot, SemanticIr, StmtKind,
    SyncViolationKind, VisualPresetMode, WorklistOptimizer, WriteSiteKind, WriteSiteSpec,
    build_compiler_report, emit_application_kernels, evaluate_island_cost,
    execute_with_commit_strategy, file_span, plan_write_barriers, read_ingested_bundle_json,
    synthesize_guard_plan, verify_synchronous_island,
};
use f3d_core::ownership::OwnerMode;

fn fixture_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/compiler")
        .join(name)
}

fn build_h1_loop_ir(item_count: f64) -> SemanticIr {
    let mut ir = SemanticIr::new("webgpu_performance_renderbundle.html");
    let mid = ir
        .modules
        .push(IrModule {
            id: String::from("h1#inline-1"),
            source_path: String::from("webgpu_performance_renderbundle.html"),
            content_hash: String::from("sha256:h1"),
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

    let e_count = ir
        .exprs
        .push(IrExpr {
            kind: ExprKind::ConstNumber(item_count),
            ty: NumericType::Int32Coerced,
            span: file_span("webgpu_performance_renderbundle.html", 310, 22),
        })
        .unwrap();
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
            label: String::from("Inspector scene readout"),
            span: file_span("webgpu_performance_renderbundle.html", 321, 4),
        })
        .unwrap();

    let fid = ir
        .functions
        .push(IrFunction {
            module: mid,
            name: String::from("animate"),
            is_async: false,
            params: vec![v_time],
            body: vec![s_loop],
            effects: Vec::new(),
            observations: vec![obs_render, obs_inspector],
            span: file_span("webgpu_performance_renderbundle.html", 308, 1),
        })
        .unwrap();
    ir.modules.get_mut(mid).unwrap().functions.push(fid);
    ir
}

// ============================================================================
// 12a.4 (63y.4): Guards, deopt without double-execution, materialization, cost model
// ============================================================================

#[test]
fn t12a4_cost_model_admits_h1_4000_and_keeps_tiny_island_in_js() {
    let constants = CostModelConstants::m5_diagnostic_calibrated();

    // H1 4,000-object loop -> admitted with structural estimate breakdown.
    let h1_out = WorklistOptimizer::default().run(build_h1_loop_ir(4000.0));
    let h1_plan = synthesize_guard_plan(&h1_out.ir, &h1_out.islands.candidates[0], &constants);
    assert!(h1_plan.emit_specialized);
    assert!(h1_plan.cost.structural_estimate_only);
    assert!(h1_plan.cost.admitted_by_cost);
    assert!(h1_plan.cost.estimated_structural_ratio > 10.0);
    assert!(h1_plan.guards.iter().all(|g| g.non_trapping));
    assert!(h1_plan.deopt.no_double_execution_guaranteed);
    assert!(h1_plan.deopt.respecialize_off_hot_path);
    assert_eq!(h1_plan.materialization.boundaries.len(), 2);
    assert_eq!(
        h1_plan.materialization.total_materialized_bytes_per_frame,
        4000 * 48
    );

    // Tiny 4-object island -> semantically valid, REFUSED by cost model & kept in JS!
    let tiny_out = WorklistOptimizer::default().run(build_h1_loop_ir(4.0));
    assert_eq!(tiny_out.islands.admitted_count, 1);
    let tiny_plan =
        synthesize_guard_plan(&tiny_out.ir, &tiny_out.islands.candidates[0], &constants);
    assert!(
        !tiny_plan.cost.admitted_by_cost,
        "tiny island must stay in JS"
    );
    assert!(!tiny_plan.emit_specialized);
    assert!(tiny_plan.optimized_kernel_symbol.is_none());
    assert!(
        tiny_plan
            .cost
            .rationale
            .contains("kept in JS by cost model")
    );

    // Direct cost-model unit check on tiny frequently materialized crossing.
    let freq_tiny = evaluate_island_cost(
        CostModelInputs {
            estimated_item_count: 8,
            guard_count: 4,
            crossing_count: 3,
            pack_bytes: 384,
            unpack_bytes: 384,
            materialization_boundaries: 2,
        },
        &constants,
    );
    assert!(!freq_tiny.admitted_by_cost);
}

#[test]
fn t12a4_guard_failure_without_double_execution_and_method_replacement_deopt() {
    let expected = RuntimeAssumptionSnapshot {
        prototype_token: 101,
        method_token: 202,
        material_token: 303,
        array_token: 404,
        non_trapping_proxy_detected: false,
    };
    let mut rt = GuardRuntimeState::default();

    // Frames 0..3: all assumptions hold -> specialized kernel runs 3 times.
    for _ in 0..3 {
        assert!(rt.execute_operation(expected, expected));
    }
    assert_eq!(rt.pre_side_effect_runs, 3);
    assert_eq!(rt.specialized_kernel_runs, 3);
    assert_eq!(rt.conservative_path_runs, 0);
    assert_eq!(rt.trap_invocations, 0);

    // Frame 3: user replaces `updateMatrixWorld` at runtime -> guard fails!
    // Pre-guard side effect MUST run exactly once (4 total, NOT 5!), kernel skipped,
    // conservative path runs once, plan invalidated, off-hot-path respecialize queued.
    let replaced = RuntimeAssumptionSnapshot {
        method_token: 999,
        ..expected
    };
    assert!(!rt.execute_operation(expected, replaced));
    assert_eq!(
        rt.pre_side_effect_runs, 4,
        "prior side effect MUST NOT double-execute"
    );
    assert_eq!(rt.specialized_kernel_runs, 3);
    assert_eq!(rt.conservative_path_runs, 1);
    assert!(!rt.plan_valid);
    assert!(rt.respecialize_queued);
    assert_eq!(rt.deopt_count, 1);
    assert_eq!(
        rt.trap_invocations, 0,
        "guards must never invoke getter/Proxy traps"
    );

    // Frame 4: stays on conservative path cleanly without double-execution.
    assert!(!rt.execute_operation(expected, replaced));
    assert_eq!(rt.pre_side_effect_runs, 5);
    assert_eq!(rt.conservative_path_runs, 2);
}

// ============================================================================
// 12a.5 (63y.5): Rust kernel codegen + static eval-free JS glue + source maps
// ============================================================================

#[test]
fn t12a5_emits_safe_rust_kernel_and_eval_free_js_glue_with_source_maps() {
    let out = WorklistOptimizer::default().run(build_h1_loop_ir(4000.0));
    let constants = CostModelConstants::m5_diagnostic_calibrated();
    let plans = vec![synthesize_guard_plan(
        &out.ir,
        &out.islands.candidates[0],
        &constants,
    )];

    let emitted = emit_application_kernels(&out.ir, &out.islands.candidates, &plans, "/repo/f3d");
    assert_eq!(emitted.summary.islands, vec![String::from("animate")]);
    assert!(!emitted.summary.contains_unsafe);
    assert!(!emitted.summary.contains_eval_or_new_function);
    assert!(emitted.rust_lib_rs.contains("#![forbid(unsafe_code)]"));
    assert!(emitted.rust_lib_rs.contains("pub fn f3d_kernel_animate("));
    assert!(
        emitted.rust_lib_rs.contains("f3d_math::jsnum::js_rem"),
        "Rem must lower to f3d_math::jsnum::js_rem"
    );
    assert!(
        emitted.rust_lib_rs.contains("as f32) as f64"),
        "position.y f32 storage boundary must preserve f32 rounding"
    );
    assert!(
        emitted
            .rust_lib_rs
            .contains("affine_rows[base + 8..base + 12].copy_from_slice(&rows.r2)"),
        "H1 update kernel must write packed 48 B AffineRows"
    );
    assert!(emitted.cargo_toml.contains("name = \"f3d-app-kernels\""));
    assert!(emitted.cargo_toml.contains("wasm-bindgen = \"=0.2.128\""));
    assert!(
        emitted
            .rust_lib_rs
            .contains("wasm_bindgen::prelude::wasm_bindgen")
    );
    assert!(emitted.rust_lib_rs.contains("count.checked_mul(12)"));
    assert!(emitted.rust_lib_rs.contains("rot_x[i], rot_y[i], rot_z[i]"));
    assert!(
        emitted
            .js_host_glue
            .contains("wasm.f3d_kernel_animate(time, 4000, ...channels)")
    );
    assert!(!emitted.js_host_glue.contains("packedPtr"));
    assert!(emitted.js_host_glue.contains("Object.getPrototypeOf"));
    assert!(emitted.js_host_glue.contains("conservativeFallback"));
    assert!(!emitted.js_host_glue.contains("eval("));
    assert!(!emitted.js_host_glue.contains("new Function"));
    assert!(!emitted.js_host_glue.contains("await "));

    // Source maps point back to original H1 application lines (308, 312, 313, 314).
    assert!(
        emitted
            .summary
            .source_map
            .iter()
            .any(|m| m.target == "rust_kernel" && m.original_span.start_line == 312)
    );
    assert!(
        emitted
            .summary
            .source_map
            .iter()
            .any(|m| m.target == "js_host_glue" && m.original_span.start_line == 308)
    );

    // Sync contract passes on emitted JS glue.
    assert_eq!(emitted.sync_reports.len(), 1);
    assert!(emitted.sync_reports[0].is_synchronous_valid);
}

#[test]
fn t12a5_bitwise_operands_use_js_number_coercions_and_masked_shifts() {
    let mut out = WorklistOptimizer::default().run(build_h1_loop_ir(4000.0));
    let constants = CostModelConstants::m5_diagnostic_calibrated();
    let plans = [synthesize_guard_plan(
        &out.ir,
        &out.islands.candidates[0],
        &constants,
    )];
    let (id, _) = out
        .ir
        .exprs
        .iter()
        .find(|(_, e)| {
            matches!(
                e.kind,
                ExprKind::Binary {
                    op: NumericOp::Rem,
                    ..
                }
            )
        })
        .unwrap();
    for (op, expected) in [
        (NumericOp::BitAnd, " & f3d_math::jsnum::to_int32("),
        (NumericOp::BitOr, " | f3d_math::jsnum::to_int32("),
        (NumericOp::BitXor, " ^ f3d_math::jsnum::to_int32("),
        (NumericOp::Shl, "f3d_math::jsnum::js_shift_left("),
        (NumericOp::Shr, "f3d_math::jsnum::js_shift_right("),
        (NumericOp::UShr, "f3d_math::jsnum::js_shift_unsigned_right("),
    ] {
        let ExprKind::Binary { op: current, .. } = &mut out.ir.exprs.get_mut(id).unwrap().kind
        else {
            unreachable!();
        };
        *current = op;
        let emitted = emit_application_kernels(&out.ir, &out.islands.candidates, &plans, ".");
        let rust = &emitted.rust_lib_rs;
        assert!(rust.contains(expected), "{op:?} must use {expected}");
        if matches!(op, NumericOp::BitAnd | NumericOp::BitOr | NumericOp::BitXor) {
            assert_eq!(rust.matches("f3d_math::jsnum::to_int32(").count(), 2);
        }
    }
}

#[test]
fn t12a5_unlowerable_operations_retain_the_entire_update_even_with_a_stale_plan() {
    let original = WorklistOptimizer::default().run(build_h1_loop_ir(4000.0));
    let constants = CostModelConstants::m5_diagnostic_calibrated();
    let candidate = &original.islands.candidates[0];
    let plan = synthesize_guard_plan(&original.ir, candidate, &constants);
    assert!(plan.emit_specialized);
    let f = original
        .ir
        .functions
        .get(candidate.function.unwrap())
        .unwrap();
    let loop_id = f.body[0];
    let StmtKind::ForRangeLoop { body, .. } = &original.ir.stmts.get(loop_id).unwrap().kind else {
        unreachable!()
    };
    let StmtKind::PropertyWrite { property, expr, .. } =
        original.ir.stmts.get(body[1]).unwrap().kind
    else {
        unreachable!()
    };

    for defect in [
        "field", "local", "string", "arity", "nested", "call", "cycle", "missing",
    ] {
        let mut ir = original.ir.clone();
        match defect {
            "field" => {
                ir.properties.get_mut(property).unwrap().path = "scale.x".into();
                let out = WorklistOptimizer::default().run(ir.clone());
                let report =
                    build_compiler_report(&out, VisualPresetMode::Parity, &constants, true, ".");
                assert!(report.barriers.optimization_barriers.iter().any(|entry| {
                    entry.target == "animate" && entry.reason.contains("complete loop")
                }));
            }
            "local" => ir.exprs.get_mut(expr).unwrap().kind = ExprKind::LocalRef(u32::MAX.into()),
            "string" => ir.exprs.get_mut(expr).unwrap().kind = ExprKind::ConstString("9".into()),
            "arity" => {
                let ExprKind::Binary { op, .. } = &mut ir.exprs.get_mut(expr).unwrap().kind else {
                    unreachable!()
                };
                *op = NumericOp::Cos;
            }
            "nested" => {
                ir.stmts.get_mut(body[1]).unwrap().kind =
                    original.ir.stmts.get(loop_id).unwrap().kind.clone()
            }
            "call" => {
                ir.stmts.get_mut(body[2]).unwrap().kind = StmtKind::Opaque {
                    description: "onChange()".into(),
                }
            }
            "cycle" => ir.exprs.get_mut(expr).unwrap().kind = ExprKind::UnaryNeg(expr),
            _ => ir.exprs.get_mut(expr).unwrap().kind = ExprKind::UnaryNeg(u32::MAX.into()),
        }
        let emitted = emit_application_kernels(
            &ir,
            &original.islands.candidates,
            std::slice::from_ref(&plan),
            ".",
        );
        assert!(emitted.summary.islands.is_empty(), "{defect}");
        assert!(emitted.summary.source_map.is_empty());
        assert!(emitted.sync_reports.is_empty());
        assert!(!emitted.rust_lib_rs.contains("fn f3d_kernel_"));
        assert!(!emitted.js_host_glue.contains("run_f3d_kernel_"));
        assert!(!synthesize_guard_plan(&ir, candidate, &constants).emit_specialized);
    }
}

#[test]
fn t12a5_locals_follow_bindings_and_nonfinite_numbers_keep_their_bits() {
    let mut ir = build_h1_loop_ir(4000.0);
    let (time, _) = ir.values.iter().find(|(_, v)| v.name == "time").unwrap();
    let (index, _) = ir.values.iter().find(|(_, v)| v.name == "i").unwrap();
    ir.values.get_mut(time).unwrap().name = "i".into();
    ir.values.get_mut(index).unwrap().name = "elapsed".into();
    let (step, _) = ir
        .exprs
        .iter()
        .find(|(_, e)| matches!(e.kind, ExprKind::ConstNumber(0.01)))
        .unwrap();
    ir.exprs.get_mut(step).unwrap().kind = ExprKind::ConstNumber(f64::NEG_INFINITY);
    let out = WorklistOptimizer::default().run(ir);
    let plans = [synthesize_guard_plan(
        &out.ir,
        &out.islands.candidates[0],
        &CostModelConstants::m5_diagnostic_calibrated(),
    )];
    let emitted = emit_application_kernels(&out.ir, &out.islands.candidates, &plans, ".");
    let rust = emitted.rust_lib_rs;
    assert!(rust.contains("HostMath::sin(time)"));
    assert!(rust.contains("js_rem((i as f64),"));
    assert!(rust.contains(&format!("f64::from_bits({})", f64::NEG_INFINITY.to_bits())));
}

// ============================================================================
// 12a.8 (63y.8): Synchronous run-to-completion lint & exception partial effects
// ============================================================================

#[test]
fn t12a8_invalid_glue_never_publishes_code_or_reserves_its_neighbors_symbol() {
    let mut out = WorklistOptimizer::default().run(build_h1_loop_ir(4000.0));
    let mut constants = CostModelConstants::m5_diagnostic_calibrated();
    constants.wasm_kernel_per_item_us = 0.5; // Trigger the long-kernel disclosure.
    let candidate = out.islands.candidates[0].clone();
    let plan = synthesize_guard_plan(&out.ir, &candidate, &constants);
    let emit = |plans: &[f3d_compiler::DualEmissionPlan]| {
        emit_application_kernels(&out.ir, &[candidate.clone(), candidate.clone()], plans, ".")
    };
    let valid = emit(std::slice::from_ref(&plan));
    // A stale plan with a forbidden token trips the *emitted* JS check.
    let mut bad = plan.clone();
    bad.deopt.plan_segment_id = "segment:await resume".into();
    let rejected = emit(std::slice::from_ref(&bad));
    assert!(!rejected.sync_reports[0].is_synchronous_valid);
    assert!(rejected.summary.islands.is_empty());
    assert!(rejected.summary.source_map.is_empty());
    assert!(!rejected.js_host_glue.contains("run_f3d_kernel_"));
    assert!(!rejected.rust_lib_rs.contains("fn f3d_kernel_"));
    for plans in [[bad.clone(), plan.clone()], [plan.clone(), plan]] {
        let mixed = emit(&plans);
        assert_eq!(mixed.js_host_glue, valid.js_host_glue);
        assert_eq!(mixed.rust_lib_rs, valid.rust_lib_rs);
        assert_eq!(mixed.summary, valid.summary);
    }

    // Only one export can own this symbol, even when the source names match.
    out.islands.candidates.push(candidate);
    let report = build_compiler_report(&out, VisualPresetMode::Parity, &constants, true, ".");
    assert_eq!(
        report
            .render_text()
            .matches("cancellation cannot be observed")
            .count(),
        1
    );
    let plans = report.estimates.island_plans;
    assert!(plans[0].emit_specialized);
    assert!(!plans[1].emit_specialized);
    assert!(plans[1].optimized_kernel_symbol.is_none());
    assert_eq!(report.generated_code.unwrap(), valid.summary);
}

#[test]
fn t12a8_sync_lint_rejects_yielding_kernel_and_preserves_exception_partial_state() {
    let out = WorklistOptimizer::default().run(build_h1_loop_ir(4000.0));
    let cand = &out.islands.candidates[0];

    // 1. Clean synchronous H1 island (> 500 us triggers honest cancellation latency bound disclosure).
    let ok = verify_synchronous_island(&out.ir, cand, 520.8, Some("function run() { return 1; }"));
    assert!(ok.is_synchronous_valid);
    assert_eq!(ok.commit_strategy, CommitStrategy::ScratchThenBulkCommit);
    assert!(ok.cancellation_bound.cannot_cancel_before_return);
    assert!(ok.cancellation_bound.requires_long_kernel_disclosure);
    assert!(
        ok.cancellation_bound
            .disclosure
            .contains("cancellation cannot be observed before the kernel returns")
    );

    // 2. Synthetic yielding JS glue MUST be rejected by compiler lint.
    let bad_js = "async function chunked() { await Promise.resolve(); setTimeout(fn, 0); }";
    let bad = verify_synchronous_island(&out.ir, cand, 100.0, Some(bad_js));
    assert!(!bad.is_synchronous_valid);
    for statement in [
        "await(next)",
        "requestAnimationFrame(draw)",
        "queueMicrotask(f)",
    ] {
        assert!(
            !verify_synchronous_island(&out.ir, cand, 1.0, Some(statement)).is_synchronous_valid
        );
    }
    let name = "function run_f3d_kernel_setTimeoutCounter() { return 0; }";
    assert!(verify_synchronous_island(&out.ir, cand, 1.0, Some(name)).is_synchronous_valid);
    assert!(
        bad.violations
            .iter()
            .any(|v| v.kind == SyncViolationKind::AwaitOrPromiseSuspension)
    );

    // 3. Exception partial-effect preservation: throwing at element 3 leaves elements 0..3 mutated
    //    and elements 3..6 untouched — matching JS source semantics exactly.
    let mut partial = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let res = execute_with_commit_strategy(
        &mut partial,
        1.5,
        Some(3),
        CommitStrategy::PerElementSourceOrderCommit,
    );
    assert_eq!(res, Err(3));
    assert_eq!(partial, [11.5, 21.5, 31.5, 40.0, 50.0, 60.0]);

    // 4. Scratch-then-bulk commit produces identical final state when exception-free.
    let mut bulk = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    assert_eq!(
        execute_with_commit_strategy(&mut bulk, 1.5, None, CommitStrategy::ScratchThenBulkCommit),
        Ok(())
    );
    assert_eq!(bulk, [11.5, 21.5, 31.5, 41.5, 51.5, 61.5]);
}

// ============================================================================
// 12a.9 (63y.9): Versioned BuildReport (JSON + text), Plan §3.5 escape copy, no false claims
// ============================================================================

#[test]
fn t12a9_build_report_on_real_h1_h2_and_plan_3_5_escape_copy_fixture() {
    let constants = CostModelConstants::m5_diagnostic_calibrated();

    // Real H1 and H2 reports are deterministic across runs, keep measurements=None, and never convert statuses.
    let h1_raw = fs::read_to_string(fixture_path("h1_bundle_04_1.json")).unwrap();
    let h1_out = WorklistOptimizer::default().run(read_ingested_bundle_json(&h1_raw).unwrap());
    let h1_rep_a = build_compiler_report(&h1_out, VisualPresetMode::Parity, &constants, false, ".");
    let h1_rep_b = build_compiler_report(&h1_out, VisualPresetMode::Parity, &constants, false, ".");
    assert_eq!(h1_rep_a, h1_rep_b);
    assert_eq!(h1_rep_a.render_text(), h1_rep_b.render_text());
    assert_eq!(h1_rep_a.header.schema_version, BUILD_REPORT_SCHEMA_VERSION);
    assert!(h1_rep_a.header.analysis_only);
    assert!(h1_rep_a.measurements.is_none());
    assert!(h1_rep_a.barriers.status_conversion_forbidden);
    assert!(!h1_rep_a.barriers.host_or_source_limitations.is_empty());
    assert!(!h1_rep_a.header.allow_parity_benchmark_claim);

    let h2_raw = fs::read_to_string(fixture_path("h2_bundle_04_1.json")).unwrap();
    let h2_out = WorklistOptimizer::default().run(read_ingested_bundle_json(&h2_raw).unwrap());
    let h2_rep = build_compiler_report(&h2_out, VisualPresetMode::Parity, &constants, true, ".");
    assert!(!h2_rep.header.allow_parity_benchmark_claim);
    assert!(h2_rep.measurements.is_none());
    assert!(h2_rep.estimates.structural_estimate_only);
    assert_eq!(h2_rep.ownership.specialized_webgpu_islands, 0);
    assert_eq!(h2_rep.ownership.general_webgpu_sites, 1);
    let addon = h2_out
        .islands
        .candidates
        .iter()
        .find(|c| c.name == "addon:MarchingCubes")
        .unwrap();
    assert!(addon.admitted);
    assert_eq!(addon.owner_mode, OwnerMode::Js);
    assert!(
        h2_rep
            .ownership
            .object_table
            .iter()
            .all(|o| o.mode == OwnerMode::Js)
    );
    assert!(
        h2_rep
            .barriers
            .optimization_barriers
            .iter()
            .any(|entry| entry.target == addon.name
                && entry.span == addon.span
                && entry.reason.contains("publication bindings"))
    );
    let generated = h2_rep.generated_code.as_ref().unwrap();
    assert!(generated.islands.is_empty() && generated.source_map.is_empty());
    let plans = &h2_rep.estimates.island_plans;
    assert!(
        plans
            .iter()
            .all(|p| !p.emit_specialized && p.optimized_kernel_symbol.is_none())
    );
    let emitted = emit_application_kernels(&h2_out.ir, &h2_out.islands.candidates, plans, ".");
    assert!(!emitted.rust_lib_rs.contains("pub fn "));
    assert!(!emitted.js_host_glue.contains("wasm."));

    // The source location and reason are known, but this IR has no storage extent.
    let mut esc_ir = build_h1_loop_ir(4000.0);
    esc_ir
        .objects
        .get_mut(f3d_compiler::ObjectId(0))
        .unwrap()
        .has_captured_alias = true;
    let _ = esc_ir.effects.push(IrEffect {
        function: Some(f3d_compiler::FunctionId(0)),
        kind: EffectKind::UncoveredEscapeWrite {
            object: f3d_compiler::ObjectId(0),
            reason: String::from("typed array escaped to unknown plugin"),
        },
        span: file_span("plugin_host.js", 77, 4),
    });
    let esc_out = WorklistOptimizer::default().run(esc_ir);
    let esc_rep = build_compiler_report(&esc_out, VisualPresetMode::Parity, &constants, false, ".");
    let esc_barrier = esc_rep
        .barriers
        .optimization_barriers
        .iter()
        .find(|b| b.span.file == "plugin_host.js" && b.span.start_line == 77)
        .expect("Plan §3.5 escape barrier must appear with exact span");
    assert_eq!(esc_barrier.category, BarrierCategory::OptimizationBarrier);
    assert_eq!(esc_barrier.conservative_copy_bytes, None);
    assert!(esc_rep.barriers.optimization_barriers.iter().any(|entry| {
        entry.reason.starts_with("CapturedAlias:") && entry.conservative_copy_bytes.is_none()
    }));
    assert!(
        esc_barrier
            .unlock_suggestion
            .contains("unknown external plugins")
    );
    assert!(!esc_rep.render_text().contains("[conservative_copy_bytes="));
}

// ============================================================================
// 12a.3 (63y.3): Source-level write barriers (no Proxies) + DirtyBatchBitset + escaped scan/copy
// ============================================================================

#[test]
fn t12a3_write_barriers_preserve_eval_order_avoid_proxies_and_report_escaped_scan_copy() {
    let sites = vec![
        WriteSiteSpec {
            object_id: 0,
            field_id: 0,
            receiver_expr: String::from("mesh.position"),
            receiver_has_side_effects: false,
            member: String::from("x"),
            rhs_expr: String::from("1.5"),
            kind: WriteSiteKind::SimplePropertyWrite,
            region_bytes: 0,
            span: file_span("h1.js", 10, 4),
        },
        WriteSiteSpec {
            object_id: 0,
            field_id: 1,
            receiver_expr: String::from("getObj().position"),
            receiver_has_side_effects: true,
            member: String::from("y"),
            rhs_expr: String::from("f()"),
            kind: WriteSiteKind::CompoundAssignment {
                op: CompoundOp::AddAssign,
            },
            region_bytes: 0,
            span: file_span("h1.js", 11, 4),
        },
        WriteSiteSpec {
            object_id: 1,
            field_id: 3,
            receiver_expr: String::from("mesh.rotation"),
            receiver_has_side_effects: false,
            member: String::from("x"),
            rhs_expr: String::from("t * 0.1"),
            kind: WriteSiteKind::EulerQuaternionSetter,
            region_bytes: 0,
            span: file_span("h1.js", 12, 4),
        },
        WriteSiteSpec {
            object_id: 2,
            field_id: 0,
            receiver_expr: String::from("escapedArray"),
            receiver_has_side_effects: false,
            member: String::from("0"),
            rhs_expr: String::from("9.0"),
            kind: WriteSiteKind::EscapedAliasWrite,
            region_bytes: 2048,
            span: file_span("h1.js", 20, 4),
        },
    ];

    let plan = plan_write_barriers(&sites);
    assert_eq!(plan.covered_barrier_sites, 3);
    assert_eq!(plan.escaped_scan_copy_sites, 1);
    assert_eq!(plan.total_scan_copy_bytes, 2048);
    assert!(plan.rewrites.iter().all(|r| !r.uses_proxy_or_accessor));

    // The mark must stay inside an unbraced conditional or loop.
    assert!(!plan.rewrites[0].uses_receiver_temporary);
    assert!(plan.rewrites[0].barrier_after_write);
    assert_eq!(
        plan.rewrites[0].rewritten_js,
        r#"{ (mesh.position)["x"] = (1.5); __f3d_mark_dirty(0, 0); }"#
    );

    // Native compound assignment evaluates the receiver once without a new binding.
    assert!(!plan.rewrites[1].uses_receiver_temporary);
    assert_eq!(
        plan.rewrites[1].rewritten_js,
        r#"{ (getObj().position)["y"] += (f()); __f3d_mark_dirty(0, 1); }"#
    );

    // Escaped alias routed to scan/copy with exact byte count.
    assert!(plan.rewrites[3].routed_to_scan_copy);
    assert_eq!(plan.rewrites[3].scan_copy_bytes, 2048);
    assert_eq!(
        plan.rewrites[3].rewritten_js,
        r#"(escapedArray)["0"] = (9.0);"#
    );

    // DirtyBatchBitset deduplicates writes and drains in deterministic order.
    let mut batch = DirtyBatchBitset::new(16, 6);
    assert!(batch.mark_dirty(3, 2));
    assert!(!batch.mark_dirty(3, 2), "duplicate write coalesces");
    assert!(batch.mark_dirty(0, 5));
    assert!(batch.mark_dirty(1, 0));
    assert_eq!(batch.dirty_count(), 3);
    assert!(batch.is_dirty(3, 2));
    assert_eq!(batch.drain_dirty(), vec![(0, 5), (1, 0), (3, 2)]);
    assert_eq!(batch.dirty_count(), 0);
}

#[test]
fn t12a3_dirty_batches_reject_phantom_objects_fields_and_word_padding() {
    for (count, fields) in [(0, 1), (2, 0), (1, 64), (13, 5), (16, 6)] {
        let mut batch = DirtyBatchBitset::new(count, fields);
        assert!(!batch.mark_dirty(count as u32, 0));
        assert!(!batch.mark_dirty(0, fields));
        assert!(!batch.is_dirty(count as u32, 0));
        assert!(batch.drain_dirty().is_empty());
    }
    let mut batch = DirtyBatchBitset::new(13, 5);
    assert!(batch.mark_dirty(12, 4));
    assert!(batch.mark_dirty(12, 3));
    assert_eq!(batch.drain_dirty(), [(12, 3), (12, 4)]);
}
