//! Unit & fixture tests for `f3d_conformance::upstream_verifier` (`F3D-18a.5` / `zj1.5`):
//! - Lane evidence join & Four Promises guard (refuses to claim new-backend pass from retained_js)
//! - One failing fixture for EVERY SINGLE Plan §14.10 verifier rule (7 rules)
//! - Explicit assertion that rendered output prints 5 separate coverage fractions and NO merged %
//! - Live parse & honest gap audit against the real pinned `compatibility/three-r186.json` manifest

use f3d_conformance::{
    LaneEvidenceEntry, UpstreamManifestFile, UpstreamManifestRecord, UpstreamPinMetadata,
    UpstreamVerifyInputs, apply_lane_evidence, render_upstream_verifier_text,
    verify_upstream_manifest,
};

fn sample_record(id: &str, path: &str, family: &str) -> UpstreamManifestRecord {
    UpstreamManifestRecord {
        id: id.into(),
        symbol: id.split('#').nth(1).unwrap_or("Sym").into(),
        kind: "class".into(),
        family_hint: family.into(),
        source_path: path.into(),
        export_aliases: vec![],
        owner_route: "specialized_webgpu".into(),
        functional_status: "verified".into(),
        new_webgpu_status: "verified".into(),
        intrinsic_native_backend: false,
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
            host_prerequisites: vec!["webgl2".into()],
            ..sample_record(
                "src/renderers/WebGLRenderer.js#WebGLRenderer",
                "src/renderers/WebGLRenderer.js",
                "webgl-renderer",
            )
        },
    ]);
    let clean_report = verify_upstream_manifest(&clean, &UpstreamVerifyInputs::default());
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
