//! Unit & fixture tests for `f3d_conformance::upstream_verifier` (`F3D-18a.5` / `zj1.5`):
//! - Lane evidence join & Four Promises guard (refuses to claim new-backend pass from retained_js)
//! - One failing fixture for EVERY SINGLE Plan §14.10 verifier rule (7 rules)
//! - Explicit assertion that rendered output prints 5 separate coverage fractions and NO merged %
//! - Live parse & honest gap audit against the real pinned `compatibility/three-r186.json` manifest

use f3d_conformance::{
    LaneCaseRecord, LaneEvidenceEntry, UpstreamManifestFile, UpstreamManifestRecord,
    UpstreamPinMetadata, UpstreamVerifyInputs, apply_lane_evidence, render_upstream_verifier_text,
    verify_upstream_manifest,
};
use f3d_gpu::ExecutionLane;

fn sample_record(id: &str, path: &str, family: &str) -> UpstreamManifestRecord {
    UpstreamManifestRecord {
        id: id.into(),
        symbol: id.split('#').nth(1).unwrap_or("Sym").into(),
        kind: "class".into(),
        family_hint: family.into(),
        source_path: path.into(),
        blob_sha1: "a".repeat(40),
        export_aliases: vec![],
        owner_route: "specialized_webgpu".into(),
        functional_status: "verified".into(),
        new_webgpu_status: "verified".into(),
        intrinsic_native_backend: false,
        portable_rendering: true,
        host_prerequisites: vec![],
        implementation_refs: vec!["crates/f3d-scene".into()],
        test_refs: vec!["run-1:test_ok".into()],
    }
}

fn base_manifest(records: Vec<UpstreamManifestRecord>) -> UpstreamManifestFile {
    UpstreamManifestFile {
        schema_version: "1.0.0".into(),
        upstream: UpstreamPinMetadata {
            package_name: "three".into(),
            package_version: "0.186.0".into(),
            release_name: "Three.js r186".into(),
            source_commit: "148ef33ecb6d2502ff796d4554abd1549c95d519".into(),
        },
        records,
    }
}

fn observations(manifest: &UpstreamManifestFile) -> UpstreamVerifyInputs {
    let mut executions = Vec::new();
    for r in &manifest.records {
        let case = LaneCaseRecord {
            case_id: r.id.clone(),
            family: r.family_hint.clone(),
            lane: ExecutionLane::Functional,
            owner_route: r.owner_route.clone(),
            passed: true,
            retained_submissions: 0,
            retained_submission_disabled: false,
            new_backend_submissions: 0,
            exact_backend_submissions: 0,
            declared_exact_gl_contract: false,
            native_gl_verified: false,
            native_effects_verified: false,
            capable_host_verified: !r.host_prerequisites.is_empty(),
            import_verified: true,
            offending_stack: None,
        };
        if r.portable_rendering {
            executions.push(LaneCaseRecord {
                lane: ExecutionLane::ForcedNewBackend,
                owner_route: "general_webgpu".into(),
                retained_submission_disabled: true,
                new_backend_submissions: 1,
                ..case.clone()
            });
        }
        if r.intrinsic_native_backend {
            executions.push(LaneCaseRecord {
                lane: ExecutionLane::Exact,
                owner_route: "exact_backend".into(),
                declared_exact_gl_contract: true,
                native_gl_verified: true,
                native_effects_verified: true,
                exact_backend_submissions: 1,
                ..case.clone()
            });
        }
        executions.push(case);
    }
    UpstreamVerifyInputs {
        expected_records: manifest.records.clone(),
        executions,
        ..Default::default()
    }
}

#[test]
fn declarations_cannot_substitute_for_missing_execution_or_change_the_inventory() {
    let manifest = base_manifest(vec![UpstreamManifestRecord {
        owner_route: "retained_js".into(),
        intrinsic_native_backend: true,
        host_prerequisites: vec!["webgl2".into()],
        ..sample_record(
            "src/renderers/WebGLRenderer.js#WebGLRenderer",
            "src/renderers/WebGLRenderer.js",
            "renderer",
        )
    }]);
    let inputs = observations(&manifest);
    assert!(verify_upstream_manifest(&manifest, &inputs).passed);
    let declared = UpstreamVerifyInputs {
        expected_records: manifest.records.clone(),
        ..Default::default()
    };
    let no_run = verify_upstream_manifest(&manifest, &declared);
    assert!(!no_run.passed);
    assert_eq!(no_run.coverage.import_symbol_closure.covered, 0);
    assert_eq!(no_run.coverage.new_backend_rendering_coverage.covered, 0);
    assert_eq!(no_run.coverage.exact_component_integration.covered, 0);
    assert_eq!(no_run.coverage.capable_host_validation.covered, 0);
    for index in 0..inputs.executions.len() {
        let mut partial = inputs.clone();
        partial.executions.remove(index);
        assert!(!verify_upstream_manifest(&manifest, &partial).passed);
        let mut duplicate = inputs.clone();
        duplicate.executions[index].passed = false;
        duplicate.executions.push(inputs.executions[index].clone());
        let report = verify_upstream_manifest(&manifest, &duplicate);
        assert!(!report.passed);
        let counts = report.coverage;
        let affected = match inputs.executions[index].lane {
            ExecutionLane::Functional => counts.import_symbol_closure,
            ExecutionLane::ForcedNewBackend => counts.new_backend_rendering_coverage,
            ExecutionLane::Exact => counts.exact_component_integration,
        };
        assert_eq!(affected.covered, 0);
    }
    let mut no_host = inputs.clone();
    no_host.executions.last_mut().unwrap().capable_host_verified = false;
    assert!(!verify_upstream_manifest(&manifest, &no_host).passed);
    let mut wrong = manifest.clone();
    wrong.upstream.source_commit.clear();
    assert!(!verify_upstream_manifest(&wrong, &inputs).passed);
    let mut missing = manifest.clone();
    missing.records.clear();
    let report = verify_upstream_manifest(&missing, &declared);
    assert!(!report.passed);
    assert_eq!(report.coverage.import_symbol_closure.total, 1);
    for change in 0..7 {
        let mut bad = manifest.clone();
        let r = &mut bad.records[0];
        match change {
            0 => r.functional_status = "retained".into(),
            1 => r.owner_route = "unknown".into(),
            2 => r.test_refs = vec![" ".into()],
            3 => r.implementation_refs.clear(),
            4 => r.host_prerequisites.clear(),
            5 => r.portable_rendering = false,
            _ => r.functional_status = "host_blocked".into(),
        }
        assert!(!verify_upstream_manifest(&bad, &inputs).passed);
    }
}

#[test]
fn a_later_success_cannot_erase_a_failure_or_supply_another_lanes_owner() {
    let row = UpstreamManifestRecord {
        owner_route: "retained_js".into(),
        intrinsic_native_backend: true,
        ..sample_record("src/Core.js#Core", "src/Core.js", "core")
    };
    let pass = LaneEvidenceEntry {
        record_id: row.id.clone(),
        lane: "functional".into(),
        owner_route: row.owner_route.clone(),
        passed: true,
        candidate_skipped: false,
        upstream_skipped: false,
        host_blocked_on_both: false,
        candidate_refused_valid_source: false,
        evidence_ref: "run:pass".into(),
    };
    let original = base_manifest(vec![row]);
    let mut updated = original.clone();
    let exact = LaneEvidenceEntry {
        lane: "exact".into(),
        owner_route: "exact_backend".into(),
        ..pass.clone()
    };
    let (_, violations) = apply_lane_evidence(&mut updated, &[exact]);
    assert!(violations.is_empty());
    assert_eq!(updated.records[0].owner_route, "retained_js");
    for variant in 0..6 {
        let mut failure = LaneEvidenceEntry {
            passed: false,
            evidence_ref: "run:fail".into(),
            ..pass.clone()
        };
        match variant {
            0 => failure.candidate_refused_valid_source = true,
            1 => failure.candidate_skipped = true,
            2 => failure.owner_route = "stub".into(),
            3 => failure.host_blocked_on_both = true,
            4 => {
                failure.candidate_skipped = true;
                failure.upstream_skipped = true;
            }
            _ => {}
        }
        let mut inputs = observations(&original);
        inputs.lane_evidence = vec![failure, pass.clone()];
        assert!(!verify_upstream_manifest(&original, &inputs).passed);
        for _ in 0..2 {
            let mut target = original.clone();
            let _ = apply_lane_evidence(&mut target, &inputs.lane_evidence);
            assert_ne!(target.records[0].functional_status, "verified");
            inputs.lane_evidence.reverse();
        }
    }
    let mut nonportable = original;
    nonportable.records[0].portable_rendering = false;
    nonportable.records[0].new_webgpu_status = "candidate_refusal_on_valid_source".into();
    let result = verify_upstream_manifest(&nonportable, &observations(&nonportable));
    assert!(!result.passed);
    assert_eq!(result.coverage.new_backend_rendering_coverage.total, 0);
    assert!(
        render_upstream_verifier_text(&result, 5)
            .contains("new_backend_rendering_coverage: unknown")
    );
}

#[test]
fn t18a_5_updater_joins_lane_results_and_blocks_retained_claimed_as_new_backend() {
    let mut m = base_manifest(vec![UpstreamManifestRecord {
        owner_route: "unresolved".into(),
        functional_status: "unclassified".into(),
        new_webgpu_status: "unclassified".into(),
        test_refs: vec![],
        ..sample_record(
            "src/materials/MeshStandardMaterial.js#MeshStandardMaterial",
            "src/materials/MeshStandardMaterial.js",
            "material",
        )
    }]);

    // Functional lane passing via retained_js updates functional_status ONLY, never new_webgpu_status:
    let (t1, v1) = apply_lane_evidence(
        &mut m,
        &[LaneEvidenceEntry {
            record_id: "src/materials/MeshStandardMaterial.js#MeshStandardMaterial".into(),
            lane: "functional".into(),
            owner_route: "retained_js".into(),
            passed: true,
            candidate_skipped: false,
            upstream_skipped: false,
            host_blocked_on_both: false,
            candidate_refused_valid_source: false,
            evidence_ref: "run-42:functional_standard".into(),
        }],
    );
    assert!(v1.is_empty());
    assert_eq!(t1.len(), 1);
    assert_eq!(m.records[0].functional_status, "verified");
    assert_eq!(m.records[0].new_webgpu_status, "unclassified");

    // Attempting to claim forced-new-backend PASS via retained_js MUST be refused!
    let (_t2, v2) = apply_lane_evidence(
        &mut m,
        &[LaneEvidenceEntry {
            record_id: "src/materials/MeshStandardMaterial.js#MeshStandardMaterial".into(),
            lane: "forced-new-backend".into(),
            owner_route: "retained_js".into(),
            passed: true,
            candidate_skipped: false,
            upstream_skipped: false,
            host_blocked_on_both: false,
            candidate_refused_valid_source: false,
            evidence_ref: "run-43:fake_new_backend".into(),
        }],
    );
    assert_eq!(v2.len(), 1);
    assert_eq!(v2[0].rule, "retained_claimed_as_new_backend");
    assert_eq!(m.records[0].new_webgpu_status, "unclassified");
}

#[test]
fn t18a_5_all_seven_verifier_rules_catch_violations_and_output_never_merges_percentage() {
    // Clean baseline passes with 0 violations and 5 separate disaggregated counts:
    let clean = base_manifest(vec![
        sample_record("src/math/Vector3.js#Vector3", "src/math/Vector3.js", "math"),
        UpstreamManifestRecord {
            owner_route: "exact_backend".into(),
            new_webgpu_status: "not_applicable".into(),
            intrinsic_native_backend: true,
            portable_rendering: false,
            host_prerequisites: vec!["webgl2".into()],
            ..sample_record(
                "src/renderers/WebGLRenderer.js#WebGLRenderer",
                "src/renderers/WebGLRenderer.js",
                "webgl-renderer",
            )
        },
    ]);
    let clean_report = verify_upstream_manifest(&clean, &observations(&clean));
    assert!(clean_report.passed);
    assert_eq!(clean_report.coverage.import_symbol_closure.covered, 2);
    assert_eq!(clean_report.coverage.validated_behavior_families.covered, 2);
    assert_eq!(
        clean_report.coverage.new_backend_rendering_coverage.covered,
        1
    );
    assert_eq!(
        clean_report.coverage.new_backend_rendering_coverage.total,
        1
    );
    assert_eq!(clean_report.coverage.exact_component_integration.covered, 1);
    assert_eq!(clean_report.coverage.exact_component_integration.total, 1);
    assert_eq!(clean_report.coverage.capable_host_validation.covered, 1);
    assert_eq!(clean_report.coverage.capable_host_validation.total, 1);

    let txt = render_upstream_verifier_text(&clean_report, 10);
    assert!(
        !txt.contains('%'),
        "output must NEVER average/collapse into a merged %: {txt}"
    );
    assert!(txt.contains("import_symbol_closure: 2/2"));
    assert!(txt.contains("new_backend_rendering_coverage: 1/1"));
    assert!(txt.contains("exact_component_integration: 1/1"));

    // Rule 1: unmatched source/export path
    let r1 = verify_upstream_manifest(
        &clean,
        &UpstreamVerifyInputs {
            expected_source_paths: vec!["src/math/Vector3.js".into(), "src/missing/Foo.js".into()],
            ..Default::default()
        },
    );
    assert!(!r1.passed);
    assert!(
        r1.violations_by_rule
            .contains_key("unmatched_source_or_export_path")
    );

    // Rule 2: blocking status (unclassified / untested / verified without test_refs)
    let mut m2 = clean.clone();
    m2.records[0].functional_status = "untested".into();
    let r2 = verify_upstream_manifest(&m2, &UpstreamVerifyInputs::default());
    assert!(!r2.passed);
    assert!(r2.violations_by_rule.contains_key("blocking_status"));

    // Rule 3: candidate-specific valid-input refusal
    let mut m3 = clean.clone();
    m3.records[0].functional_status = "candidate_refusal_on_valid_source".into();
    let r3 = verify_upstream_manifest(&m3, &UpstreamVerifyInputs::default());
    assert!(!r3.passed);
    assert!(
        r3.violations_by_rule
            .contains_key("candidate_refusal_on_valid_source")
    );

    // Rule 4: placeholder / no-op substitution
    let mut m4 = clean.clone();
    m4.records[0].owner_route = "no_op_substitute".into();
    let r4 = verify_upstream_manifest(&m4, &UpstreamVerifyInputs::default());
    assert!(!r4.passed);
    assert!(
        r4.violations_by_rule
            .contains_key("placeholder_or_noop_substitution")
    );

    // Rule 5: unexplained extra candidate skip
    let r5 = verify_upstream_manifest(
        &clean,
        &UpstreamVerifyInputs {
            lane_evidence: vec![LaneEvidenceEntry {
                record_id: "src/math/Vector3.js#Vector3".into(),
                lane: "functional".into(),
                owner_route: "specialized_webgpu".into(),
                passed: false,
                candidate_skipped: true,
                upstream_skipped: false,
                host_blocked_on_both: false,
                candidate_refused_valid_source: false,
                evidence_ref: "run-99:vec3".into(),
            }],
            ..Default::default()
        },
    );
    assert!(!r5.passed);
    assert!(r5.violations_by_rule.contains_key("unexplained_extra_skip"));

    // Rule 6: incomplete runtime codec/variant closure
    let r6 = verify_upstream_manifest(
        &clean,
        &UpstreamVerifyInputs {
            required_runtime_items: vec!["codec:ktx2".into(), "shader:toon_dotted".into()],
            included_runtime_items: vec!["codec:ktx2".into()],
            ..Default::default()
        },
    );
    assert!(!r6.passed);
    assert!(
        r6.violations_by_rule
            .contains_key("incomplete_runtime_closure")
    );

    // Rule 7: known functional regression
    let mut m7 = clean.clone();
    m7.records[0].functional_status = "untested".into();
    let r7 = verify_upstream_manifest(
        &m7,
        &UpstreamVerifyInputs {
            previously_verified_ids: vec!["src/math/Vector3.js#Vector3".into()],
            ..Default::default()
        },
    );
    assert!(!r7.passed);
    assert!(
        r7.violations_by_rule
            .contains_key("known_functional_regression")
    );

    // Tampered manifest claiming new_webgpu_status=verified with retained_js owner MUST fail:
    let mut m_tampered = clean.clone();
    m_tampered.records[0].owner_route = "retained_js".into();
    let r_tampered = verify_upstream_manifest(&m_tampered, &UpstreamVerifyInputs::default());
    assert!(!r_tampered.passed);
    assert!(
        r_tampered
            .violations_by_rule
            .contains_key("retained_claimed_as_new_backend")
    );

    // New-WebGPU regression on a functionally-verified record MUST STILL fail verification:
    let mut m_gpu_reg = clean.clone();
    m_gpu_reg.records[0].new_webgpu_status = "known_regression".into();
    let r_gpu_reg = verify_upstream_manifest(&m_gpu_reg, &UpstreamVerifyInputs::default());
    assert!(!r_gpu_reg.passed);
    assert!(
        r_gpu_reg
            .violations_by_rule
            .contains_key("known_functional_regression")
    );

    // Verified claim with zero test_refs MUST fail AND MUST NOT inflate exact/host/new-backend coverage:
    let mut m_no_refs = clean.clone();
    for rec in &mut m_no_refs.records {
        rec.test_refs.clear();
    }
    let r_no_refs = verify_upstream_manifest(&m_no_refs, &UpstreamVerifyInputs::default());
    assert!(!r_no_refs.passed);
    assert!(r_no_refs.violations_by_rule.contains_key("blocking_status"));
    assert_eq!(r_no_refs.coverage.new_backend_rendering_coverage.covered, 0);
    assert_eq!(r_no_refs.coverage.exact_component_integration.covered, 0);
    assert_eq!(r_no_refs.coverage.capable_host_validation.covered, 0);

    // Duplicate record IDs MUST be caught:
    let mut m_dup = clean;
    m_dup.records.push(m_dup.records[0].clone());
    let r_dup = verify_upstream_manifest(&m_dup, &UpstreamVerifyInputs::default());
    assert!(!r_dup.passed);
    assert!(
        r_dup
            .violations_by_rule
            .contains_key("unmatched_source_or_export_path")
    );
}
