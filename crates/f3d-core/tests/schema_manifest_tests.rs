use std::fs;
use std::path::{Path, PathBuf};

use f3d_core::{
    CapabilityRecord, FeatureEntry, FeatureManifest, FeatureRoute, FeatureStatus,
    PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE, capability_record_json_schema,
    feature_manifest_json_schema,
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn exported_capability_record_json_schema_is_valid_and_matches_struct() {
    let schema: serde_json::Value =
        serde_json::from_str(capability_record_json_schema()).expect("valid JSON schema");
    assert_eq!(
        schema["$schema"].as_str(),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
    assert_eq!(schema["title"].as_str(), Some("CapabilityRecord"));

    let required: Vec<&str> = schema["required"]
        .as_array()
        .expect("required array")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();

    let cap = CapabilityRecord::unknown();
    let serialized = serde_json::to_value(&cap).expect("serialize CapabilityRecord");
    let obj = serialized.as_object().expect("JSON object");
    for key in &required {
        assert!(
            obj.contains_key(*key),
            "serialized CapabilityRecord missing '{key}'"
        );
    }
    assert_eq!(obj.len(), required.len());
}

#[test]
fn exported_feature_manifest_json_schema_is_valid_and_lists_all_blocking_states() {
    let schema: serde_json::Value =
        serde_json::from_str(feature_manifest_json_schema()).expect("valid JSON schema");
    assert_eq!(
        schema["$schema"].as_str(),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
    assert_eq!(schema["title"].as_str(), Some("FeatureManifest"));

    let status_enum: Vec<&str> = schema["properties"]["features"]["items"]["properties"]["status"]
        ["enum"]
        .as_array()
        .expect("status enum")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    for expected in [
        "Unclassified",
        "Unimplemented",
        "Untested",
        "KnownRegression",
        "Stub",
        "NoOpSubstitute",
        "CandidateRefusalOnValidSource",
        "Verified",
        "HostBlocked",
    ] {
        assert!(
            status_enum.contains(&expected),
            "FeatureManifest schema missing status '{expected}'"
        );
    }

    let route_enum: Vec<&str> =
        schema["properties"]["features"]["items"]["properties"]["route"]["enum"]
            .as_array()
            .expect("route enum")
            .iter()
            .map(|v| v.as_str().expect("string"))
            .collect();
    for expected in [
        "Unresolved",
        "SpecializedWebGpu",
        "GeneralWebGpu",
        "RetainedJs",
        "ExactBackend",
    ] {
        assert!(
            route_enum.contains(&expected),
            "FeatureManifest schema missing route '{expected}'"
        );
    }

    let mut manifest = FeatureManifest::new_pinned();
    manifest.add_feature(FeatureEntry {
        symbol: String::from("BufferGeometry"),
        category: String::from("geometry"),
        route: FeatureRoute::GeneralWebGpu,
        status: FeatureStatus::Verified,
        notes: None,
    });
    let serialized = serde_json::to_value(&manifest).expect("serialize FeatureManifest");
    let obj = serialized.as_object().expect("object");
    for key in ["upstream_release", "upstream_commit", "features"] {
        assert!(
            obj.contains_key(key),
            "serialized FeatureManifest missing '{key}'"
        );
    }
}

#[test]
fn capability_record_roundtrips_real_03_7_chrome_and_safari_probes() {
    let root = workspace_root();
    let chrome_path = root.join("evidence/03.7/chrome_metal3_capabilities.json");
    let safari_path = root.join("evidence/03.7/safari_metal_capabilities.json");

    for (label, path, expect_privacy_hidden) in [
        ("chrome", chrome_path, true),
        ("safari", safari_path, false),
    ] {
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {label} capability fixture {}: {e}", path.display()));
        let probe_json: serde_json::Value =
            serde_json::from_str(&raw).expect("parse capability probe JSON");
        let rec = CapabilityRecord::from_probe_json(&probe_json)
            .unwrap_or_else(|e| panic!("ingest {label} probe JSON: {e}"));

        assert!(
            rec.webgpu_supported,
            "{label} probe must report WebGPU supported"
        );
        assert!(
            !rec.adapter.is_fallback_adapter,
            "{label} adapter must not be fallback"
        );
        assert_eq!(rec.adapter.vendor, "apple");
        assert_eq!(rec.preferred_canvas_format, "bgra8unorm");
        assert_eq!(
            rec.color_space, "unknown",
            "absent color_space stays unknown"
        );
        assert!(
            !rec.wgsl_features.is_empty(),
            "{label} wgsl_features populated"
        );

        if expect_privacy_hidden {
            assert_eq!(rec.adapter.device, "unknown");
            assert_eq!(rec.adapter.description, "unknown");
        }

        let limits = rec.limits.expect("WebGPU limits present");
        assert!(limits.max_texture_dimension_2d >= 8192);
        assert!(limits.max_buffer_size >= 268_435_456);
        assert!(limits.min_uniform_buffer_offset_alignment >= 32);

        // Full serde round-trip on the typed CapabilityRecord
        let roundtrip_json = serde_json::to_string(&rec).expect("serialize CapabilityRecord");
        let restored: CapabilityRecord =
            serde_json::from_str(&roundtrip_json).expect("deserialize CapabilityRecord");
        assert_eq!(rec, restored);
    }
}

#[test]
fn feature_manifest_roundtrips_real_compatibility_three_r186_json() {
    let manifest_path = workspace_root().join("compatibility/three-r186.json");
    let raw = fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", manifest_path.display()));
    let census_json: serde_json::Value =
        serde_json::from_str(&raw).expect("parse compatibility/three-r186.json");

    let manifest = FeatureManifest::from_census_json(&census_json)
        .expect("ingest compatibility/three-r186.json into FeatureManifest");

    assert_eq!(manifest.upstream_release, PINNED_UPSTREAM_RELEASE);
    assert_eq!(manifest.upstream_commit, PINNED_UPSTREAM_COMMIT);
    assert_eq!(
        manifest.features.len(),
        3647,
        "must preserve all 3,647 r186 census symbol records"
    );
    assert!(
        manifest.has_blocking_features(),
        "raw census has unclassified symbols and must block release"
    );
    assert_eq!(manifest.count_blocking_features(), 3647);
    assert_eq!(manifest.count_by_route(FeatureRoute::Unresolved), 3647);

    // Full serde JSON round-trip of all 3,647 typed records
    let roundtrip_json = serde_json::to_string(&manifest).expect("serialize FeatureManifest");
    let restored: FeatureManifest =
        serde_json::from_str(&roundtrip_json).expect("deserialize FeatureManifest");
    assert_eq!(manifest, restored);
}
