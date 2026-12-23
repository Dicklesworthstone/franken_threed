//! Unit & adversarial tests for `f3d_conformance::lanes` (`F3D-18a.4`):
//! - Lane 2 (`ForcedNewBackend`) refuses retained renderer submissions with offending stack
//! - Lane 2 excludes exact-GL contract cases ONLY by explicit manifest declaration
//! - Lane 3 (`Exact`) requires authentic `native_gl_verified == true`
//! - 5-column per-family coverage matrix refuses cross-lane credit substitution & merged %

use f3d_conformance::{
    LaneCaseRecord, build_family_coverage_matrix, canonical_lane_definitions, evaluate_lane_run,
    render_family_matrix_text,
};
use f3d_gpu::ExecutionLane;

#[test]
fn t18a_4_lane_contracts_enforce_no_retained_in_lane2_and_native_gl_in_lane3() {
    let defs = canonical_lane_definitions(vec!["materials".into(), "scene".into()]);
    assert_eq!(defs.len(), 3);
    assert!(defs[0].permits_retained_submission);
    assert!(!defs[1].permits_retained_submission);
    assert!(defs[2].requires_native_gl_verification);

    // Lane 2 (ForcedNewBackend):
    // - portable new-backend case PASSES
    // - declared exact-GL contract case is excluded explicitly (NOT failed, NOT silently skipped)
    // - retained leak FAILS with offending stack!
    let lane2_cases = vec![
        LaneCaseRecord {
            case_id: "h1:toon_new_backend".into(),
            retained_submission_disabled: true,
            native_effects_verified: false,
            family: "materials".into(),
            lane: ExecutionLane::ForcedNewBackend,
            owner_route: "specialized_webgpu".into(),
            passed: true,
            retained_submissions: 0,
            new_backend_submissions: 1,
            exact_backend_submissions: 0,
            declared_exact_gl_contract: false,
            native_gl_verified: false,
            capable_host_verified: false,
            import_verified: true,
            offending_stack: None,
        },
        LaneCaseRecord {
            case_id: "h1:exact_webgl_contract".into(),
            retained_submission_disabled: true,
            native_effects_verified: false,
            family: "exact_gl".into(),
            lane: ExecutionLane::ForcedNewBackend,
            owner_route: "exact_backend".into(),
            passed: true,
            retained_submissions: 0,
            new_backend_submissions: 0,
            exact_backend_submissions: 1,
            declared_exact_gl_contract: true,
            native_gl_verified: true,
            capable_host_verified: false,
            import_verified: true,
            offending_stack: None,
        },
        LaneCaseRecord {
            case_id: "h1:accidental_retained_draw".into(),
            family: "materials".into(),
            lane: ExecutionLane::ForcedNewBackend,
            owner_route: "retained_js".into(),
            retained_submission_disabled: true,
            native_effects_verified: false,
            passed: true,
            retained_submissions: 1,
            new_backend_submissions: 0,
            exact_backend_submissions: 0,
            declared_exact_gl_contract: false,
            native_gl_verified: false,
            capable_host_verified: false,
            import_verified: true,
            offending_stack: Some("at WebGLRenderer.render (three.module.js:29412)".into()),
        },
    ];
    let s2 = evaluate_lane_run(ExecutionLane::ForcedNewBackend, &lane2_cases);
    assert_eq!(s2.executed, 2);
    assert_eq!(s2.passed, 1);
    assert_eq!(s2.failed, 1);
    assert_eq!(s2.declared_exact_exclusions, 1);
    assert_eq!(s2.violations.len(), 1);
    assert_eq!(s2.violations[0].rule, "forced_lane_retained_submission");
    assert!(s2.violations[0].detail.contains("WebGLRenderer.render"));

    // Lane 3 (Exact): refuses unverified native GL handle!
    let lane3_cases = vec![
        LaneCaseRecord {
            case_id: "exact:real_webgl2".into(),
            retained_submission_disabled: false,
            native_effects_verified: true,
            family: "exact_gl".into(),
            lane: ExecutionLane::Exact,
            owner_route: "exact_backend".into(),
            passed: true,
            retained_submissions: 0,
            new_backend_submissions: 0,
            exact_backend_submissions: 1,
            declared_exact_gl_contract: true,
            native_gl_verified: true,
            capable_host_verified: false,
            import_verified: true,
            offending_stack: None,
        },
        LaneCaseRecord {
            case_id: "exact:unverified_fake_gl".into(),
            retained_submission_disabled: false,
            native_effects_verified: true,
            family: "exact_gl".into(),
            lane: ExecutionLane::Exact,
            owner_route: "exact_backend".into(),
            passed: true,
            retained_submissions: 0,
            new_backend_submissions: 0,
            exact_backend_submissions: 1,
            declared_exact_gl_contract: true,
            native_gl_verified: false,
            capable_host_verified: false,
            import_verified: true,
            offending_stack: None,
        },
    ];
    let s3 = evaluate_lane_run(ExecutionLane::Exact, &lane3_cases);
    assert_eq!(s3.executed, 2);
    assert_eq!(s3.passed, 1);
    assert_eq!(s3.failed, 1);
    assert_eq!(s3.violations[0].rule, "exact_lane_missing_native_gl_proof");

    let mut forced = lane2_cases[0].clone();
    forced.owner_route = "general_webgpu".into();
    assert_eq!(evaluate_lane_run(forced.lane, &[forced.clone()]).passed, 1);
    forced.retained_submission_disabled = false;
    let mut exact = lane3_cases[0].clone();
    exact.native_effects_verified = false;
    let matrix = build_family_coverage_matrix(&[], &[forced.clone()], &[exact.clone()]);
    assert!(matrix.families.is_empty());
    assert_eq!(matrix.lane_summaries[1].failed, 1);
    assert_eq!(matrix.lane_summaries[2].failed, 1);
    forced.retained_submission_disabled = true;
    forced.exact_backend_submissions = 1;
    exact.native_effects_verified = true;
    exact.exact_backend_submissions = 0;
    assert!(
        build_family_coverage_matrix(&[], &[forced], &[exact])
            .families
            .is_empty()
    );
}

#[test]
fn t18a_4_five_column_matrix_forbids_cross_lane_credit_substitution_and_merged_totals() {
    // Synthetic test: a family executed ONLY in Functional lane (even with specialized_webgpu
    // owner_route) MUST NOT be credited in the new_backend_rendering or exact_integration columns!
    let func_only = vec![LaneCaseRecord {
        case_id: "func:loaders_gltf".into(),
        family: "loaders".into(),
        lane: ExecutionLane::Functional,
        owner_route: "specialized_webgpu".into(),
        retained_submission_disabled: false,
        native_effects_verified: false,
        passed: true,
        retained_submissions: 0,
        new_backend_submissions: 1,
        exact_backend_submissions: 0,
        declared_exact_gl_contract: false,
        native_gl_verified: true,
        capable_host_verified: false,
        import_verified: true,
        offending_stack: None,
    }];
    // Deliberately pass a Functional case into ForcedNewBackend slot -> MUST be rejected!
    let forced_with_wrong_lane = vec![func_only[0].clone()];
    let exact_empty: Vec<LaneCaseRecord> = vec![];

    let matrix = build_family_coverage_matrix(&func_only, &forced_with_wrong_lane, &exact_empty);
    assert!(!matrix.merged_total_allowed);

    let row = matrix.families.get("loaders").expect("loaders row present");
    assert_eq!(row.import_symbol_passed, 1);
    assert_eq!(row.behavior_passed, 1);
    assert_eq!(row.new_backend_rendering_passed, 0);
    assert_eq!(row.exact_integration_passed, 0);
    assert_eq!(row.capable_host_passed, 0);
    assert_eq!(row.contributing_lanes, vec![ExecutionLane::Functional]);

    // Lane 2 summary flagged cross-lane substitution!
    assert_eq!(
        matrix.lane_summaries[1].violations[0].rule,
        "cross_lane_substitution"
    );

    // Rendered text keeps 5 separate columns and NEVER emits '%'
    let txt = render_family_matrix_text(&matrix);
    assert!(
        txt.contains("family=loaders import=1 behavior=1 new_backend=0 exact=0 capable_host=0")
    );
    assert!(!txt.contains('%'));
}
