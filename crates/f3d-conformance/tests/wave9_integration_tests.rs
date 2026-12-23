//! Cross-crate integration tests connecting Wave 9 Phase 1 modules end-to-end:
//! 1. `F3D-10.7` (`compute_runtime_codec_closure`) -> `F3D-18a.5` (`verify_upstream_manifest` Rule 6)
//! 2. `F3D-07.6` (`RouteAttributionTracker`) -> `F3D-18a.5` (`apply_lane_evidence`)
//! 3. `F3D-10.6` (`BuildUnitCache` + `verify_deterministic_rebuild`) + `F3D-10.2` (`emit_standalone_html`)

use std::collections::BTreeMap;

use f3d_assets::{
    CodecClosureInput, ExternalInputSource, ReachableLoaderKind, StandalonePackInput,
    StrictClosureReport, compute_runtime_codec_closure, emit_standalone_html,
};
use f3d_compiler::{
    BuildArtifactManifest, BuildUnitCache, BuildUnitKind, BuildUnitSpec, CacheHitStatus,
    SemanticBuildInputs, VisualPresetMode, hash_bytes_hex128, verify_deterministic_rebuild,
};
use f3d_conformance::{
    LaneEvidenceEntry, UpstreamManifestFile, UpstreamManifestRecord, UpstreamPinMetadata,
    UpstreamVerifyInputs, apply_lane_evidence, verify_upstream_manifest,
};
use f3d_gpu::{ExecutionLane, RouteAttributionTracker, SubmissionAttribution, SubmissionRoute};

#[test]
fn integration_codec_closure_feeds_upstream_verifier_rule6_and_route_attribution_feeds_lanes() {
    // 1. F3D-10.7 -> F3D-18a.5 Rule 6 (incomplete_runtime_closure):
    let codec_report = compute_runtime_codec_closure(&CodecClosureInput {
        external_input_sources: vec![ExternalInputSource::FileInput],
        reachable_loaders: vec![
            ReachableLoaderKind::Gltf,
            ReachableLoaderKind::Draco,
            ReachableLoaderKind::Ktx2,
        ],
        static_asset_codecs: vec![ReachableLoaderKind::Gltf],
        predecoded_static_codecs: vec![ReachableLoaderKind::Draco],
        known_closed_capability_profile: true,
    });
    assert!(codec_report.accepts_unseen_inputs);

    let mut manifest = UpstreamManifestFile {
        schema_version: "1.0.0".into(),
        upstream: UpstreamPinMetadata {
            package_name: "three".into(),
            package_version: "0.186.0".into(),
            release_name: "Three.js r186".into(),
            source_commit: "148ef33ecb6d2502ff796d4554abd1549c95d519".into(),
        },
        records: vec![UpstreamManifestRecord {
            id: "examples/jsm/loaders/GLTFLoader.js#GLTFLoader".into(),
            symbol: "GLTFLoader".into(),
            kind: "class".into(),
            family_hint: "loaders".into(),
            source_path: "examples/jsm/loaders/GLTFLoader.js".into(),
            blob_sha1: "c".repeat(40),
            portable_rendering: true,
            export_aliases: vec![],
            owner_route: "retained_js".into(),
            functional_status: "verified".into(),
            new_webgpu_status: "unimplemented".into(),
            intrinsic_native_backend: false,
            host_prerequisites: vec![],
            implementation_refs: vec!["crates/f3d-assets/src/codec_policy.rs".into()],
            test_refs: vec!["evidence/10.7/preprocessing_chrome.json".into()],
        }],
    };

    // With auto-included runtime codecs wired into UpstreamVerifyInputs, Rule 6 PASSES:
    let pass_report = verify_upstream_manifest(
        &manifest,
        &UpstreamVerifyInputs {
            required_runtime_items: vec![
                "codec:gltf".into(),
                "codec:draco".into(),
                "codec:ktx2".into(),
            ],
            included_runtime_items: codec_report.included_runtime_items.clone(),
            ..Default::default()
        },
    );
    // The codec closure alone cannot verify loader behavior.
    assert!(!pass_report.passed);
    assert!(
        !pass_report
            .violations_by_rule
            .contains_key("incomplete_runtime_closure")
    );

    // Dropping a required runtime codec MUST trigger Rule 6 (incomplete_runtime_closure):
    let fail_report = verify_upstream_manifest(
        &manifest,
        &UpstreamVerifyInputs {
            required_runtime_items: vec![
                "codec:gltf".into(),
                "codec:draco".into(),
                "codec:ktx2".into(),
            ],
            included_runtime_items: vec!["codec:gltf".into()],
            ..Default::default()
        },
    );
    assert!(!fail_report.passed);
    assert!(
        fail_report
            .violations_by_rule
            .contains_key("incomplete_runtime_closure")
    );

    // 2. F3D-07.6 RouteAttributionTracker -> F3D-18a.5 apply_lane_evidence:
    let mut tracker = RouteAttributionTracker::new(ExecutionLane::ForcedNewBackend, 8);
    tracker
        .record_submission(SubmissionAttribution {
            frame_index: 1,
            route: SubmissionRoute::NewBackend,
            logical_context: "loaders:gpu_upload".into(),
            call_stack: "at f3dQueueSubmit (bridge.js:12)".into(),
            declared_exact_gl_contract: false,
        })
        .unwrap();
    assert!(
        tracker
            .expect_route_new_backend("loaders:gpu_upload")
            .is_ok()
    );

    let (transitions, violations) = apply_lane_evidence(
        &mut manifest,
        &[LaneEvidenceEntry {
            record_id: "examples/jsm/loaders/GLTFLoader.js#GLTFLoader".into(),
            lane: tracker.lane().as_str().into(),
            owner_route: tracker.observed_owner_route().into(),
            passed: true,
            candidate_skipped: false,
            upstream_skipped: false,
            host_blocked_on_both: false,
            candidate_refused_valid_source: false,
            evidence_ref: "evidence/07.6/attribution_chrome.json".into(),
        }],
    );
    assert!(violations.is_empty());
    assert_eq!(transitions.len(), 1);
    assert_eq!(manifest.records[0].new_webgpu_status, "verified");
    assert_eq!(manifest.records[0].owner_route, "retained_js");
}

#[test]
fn integration_standalone_html_packer_is_bit_deterministic_under_build_cache_verifier() {
    let closed = StrictClosureReport {
        closed: true,
        audited_references: 1,
        audited_external_indexes: 0,
        violations: vec![],
    };
    let mut shaders = BTreeMap::new();
    shaders.insert(
        "toon.wgsl".into(),
        "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.8, 0.4, 1.0); }"
            .into(),
    );
    let pack_input = StandalonePackInput {
        title: "H1 Deterministic Build Proof".into(),
        css: "body{margin:0}".into(),
        wgsl_shaders: shaders,
        wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
        assets: vec![],
        bootstrap_js: "globalThis.__h1 = true;".into(),
        notices: vec!["Three.js r186 MIT".into()],
        chunk_raw_bytes: 64 * 1024,
        emit_csp_meta: true,
        uses_data_url_modules: false,
        uses_blob_workers: false,
    };

    let out_a = emit_standalone_html(&pack_input, &closed).unwrap();
    let out_b = emit_standalone_html(&pack_input, &closed).unwrap();
    assert_eq!(out_a.html, out_b.html);

    let mut digests_a = BTreeMap::new();
    digests_a.insert(
        "dist/h1.standalone.html".into(),
        hash_bytes_hex128(b"f3d.standalone.v1", out_a.html.as_bytes()),
    );
    let mut digests_b = BTreeMap::new();
    digests_b.insert(
        "dist/h1.standalone.html".into(),
        hash_bytes_hex128(b"f3d.standalone.v1", out_b.html.as_bytes()),
    );

    let det = verify_deterministic_rebuild(
        &BuildArtifactManifest {
            build_label: "standalone-run-1".into(),
            artifact_digests: digests_a,
            stripped_nondeterministic_inputs: vec!["wall_clock_timestamp".into()],
        },
        &BuildArtifactManifest {
            build_label: "standalone-run-2".into(),
            artifact_digests: digests_b,
            stripped_nondeterministic_inputs: vec!["wall_clock_timestamp".into()],
        },
    );
    assert!(det.deterministic);
    assert_eq!(det.total_artifacts, 1);

    // And BuildUnitCache confirms warm rebuild hits 100%:
    let inputs = SemanticBuildInputs {
        compiler_revision: "f3d-0.1.0".into(),
        upstream_commit: "148ef33ecb6d2502ff796d4554abd1549c95d519".into(),
        toolchain: "nightly-2026-08-31".into(),
        target_features: vec!["simd128".into()],
        abi_layout_version: "abi-v1".into(),
        visual_preset: VisualPresetMode::Parity,
        shader_options: BTreeMap::new(),
        admission_profile: "forced-new-backend".into(),
        module_graph_hash: "mg-h1".into(),
        asset_manifest_hash: "am-h1".into(),
    };
    let unit = BuildUnitSpec {
        kind: BuildUnitKind::ApplicationEnvelope,
        unit_id: "dist/h1.standalone.html".into(),
        unit_content_hash: hash_bytes_hex128(b"input", out_a.html.as_bytes()),
    };
    let mut cache = BuildUnitCache::new();
    let (built_1, ev1) = cache.get_or_build(&inputs, &unit, || out_a.html.as_bytes().to_vec());
    let (built_2, ev2) = cache.get_or_build(&inputs, &unit, || panic!("warm build must hit cache"));
    assert_eq!(ev1.status, CacheHitStatus::Miss);
    assert_eq!(ev2.status, CacheHitStatus::Hit);
    assert_eq!(built_1.output_digest, built_2.output_digest);
}
