//! Unit & adversarial tests for `f3d_compiler::build_cache` (`F3D-10.6`):
//! - Every semantic input field changes the derived cache key (length-prefixed domain separation)
//! - Material color-only edit misses ONLY `MaterialVariantWgsl` and hits 100% of `IslandKernel`
//!   and `PreprocessedAsset` units
//! - Update-function edit misses ONLY that island kernel
//! - ABI/layout version bump invalidates EVERY cached unit (zero stale cache hits)
//! - Deterministic rebuild verification catches any single-byte artifact divergence

use std::collections::BTreeMap;

use f3d_compiler::{
    BuildArtifactManifest, BuildUnitCache, BuildUnitKind, BuildUnitSpec, CacheHitStatus,
    SemanticBuildInputs, derive_unit_cache_key, hash_bytes_hex128, verify_deterministic_rebuild,
};

fn base_inputs() -> SemanticBuildInputs {
    let mut shader_options = BTreeMap::new();
    shader_options.insert("tone_mapping".into(), "aces".into());
    shader_options.insert("reversed_depth".into(), "true".into());
    SemanticBuildInputs {
        compiler_revision: "f3d-0.1.0-c92ef3d".into(),
        upstream_commit: "148ef33ecb6d2502ff796d4554abd1549c95d519".into(),
        toolchain: "nightly-2026-08-31".into(),
        target_features: vec!["simd128".into(), "bulk-memory".into()],
        abi_layout_version: "abi-v1.0".into(),
        shader_options,
        admission_profile: "forced-new-backend".into(),
        module_graph_hash: "modgraph-h1-aaaa".into(),
        asset_manifest_hash: "manifest-h1-bbbb".into(),
    }
}

#[test]
fn t10_6_every_semantic_input_changes_key_and_feature_order_is_canonical() {
    let inputs = base_inputs();
    let env_unit = BuildUnitSpec {
        kind: BuildUnitKind::ApplicationEnvelope,
        unit_id: "app:h1".into(),
        unit_content_hash: "env-0001".into(),
    };
    let k0 = derive_unit_cache_key(&inputs, &env_unit);
    assert_eq!(k0.len(), 32);

    // Reordering target_features MUST produce the exact same canonical key:
    let mut reordered = inputs.clone();
    reordered.target_features.reverse();
    assert_eq!(derive_unit_cache_key(&reordered, &env_unit), k0);

    // Every single semantic input field MUST change the envelope key:
    let mutations: Vec<(&str, SemanticBuildInputs)> = vec![
        ("compiler_revision", {
            let mut x = inputs.clone();
            x.compiler_revision = "f3d-0.1.1".into();
            x
        }),
        ("upstream_commit", {
            let mut x = inputs.clone();
            x.upstream_commit = "0000000000000000000000000000000000000000".into();
            x
        }),
        ("toolchain", {
            let mut x = inputs.clone();
            x.toolchain = "nightly-2026-09-01".into();
            x
        }),
        ("target_features", {
            let mut x = inputs.clone();
            x.target_features.push("relaxed-simd".into());
            x
        }),
        ("abi_layout_version", {
            let mut x = inputs.clone();
            x.abi_layout_version = "abi-v2.0".into();
            x
        }),
        ("shader_options", {
            let mut x = inputs.clone();
            x.shader_options.insert("tone_mapping".into(), "neutral".into());
            x
        }),
        ("admission_profile", {
            let mut x = inputs.clone();
            x.admission_profile = "functional".into();
            x
        }),
        ("module_graph_hash", {
            let mut x = inputs.clone();
            x.module_graph_hash = "modgraph-h1-cccc".into();
            x
        }),
        ("asset_manifest_hash", {
            let mut x = inputs.clone();
            x.asset_manifest_hash = "manifest-h1-dddd".into();
            x
        }),
    ];

    for (field, mutated) in mutations {
        let km = derive_unit_cache_key(&mutated, &env_unit);
        assert_ne!(km, k0, "mutating {field} must change semantic cache key");
    }

    // Length-prefixed domain separation prevents ("ab", "c") == ("a", "bc") collisions:
    let u1 = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: "ab".into(),
        unit_content_hash: "c".into(),
    };
    let u2 = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: "a".into(),
        unit_content_hash: "bc".into(),
    };
    assert_ne!(
        derive_unit_cache_key(&inputs, &u1),
        derive_unit_cache_key(&inputs, &u2)
    );
}

#[test]
fn t10_6_color_only_edit_hits_islands_and_assets_while_abi_bump_invalidates_all() {
    let inputs = base_inputs();
    let mut cache = BuildUnitCache::new();

    let island_mc = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: "island:marching_cubes".into(),
        unit_content_hash: hash_bytes_hex128(b"ir", b"mc_update_v1"),
    };
    let island_orbit = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: "island:camera_orbit".into(),
        unit_content_hash: hash_bytes_hex128(b"ir", b"orbit_v1"),
    };
    let mat_toon = BuildUnitSpec {
        kind: BuildUnitKind::MaterialVariantWgsl,
        unit_id: "material:toon_dotted".into(),
        unit_content_hash: hash_bytes_hex128(b"mat", b"color=#ff2244"),
    };
    let asset_hdr = BuildUnitSpec {
        kind: BuildUnitKind::PreprocessedAsset,
        unit_id: "asset:env/studio.exr".into(),
        unit_content_hash: hash_bytes_hex128(b"asset", b"exr-bytes-v1"),
    };

    // Cold build: all 4 units miss with "cold_miss"
    for u in [&island_mc, &island_orbit, &mat_toon, &asset_hdr] {
        let (_, ev) = cache.get_or_build(&inputs, u, || u.unit_content_hash.as_bytes().to_vec());
        assert_eq!(ev.status, CacheHitStatus::Miss);
        assert_eq!(ev.reason, "cold_miss");
    }

    // Scripted edit #1: Material color-only edit (#ff2244 -> #22aaff):
    // Module graph hash changes, material content hash changes, island IR & assets unchanged.
    let mut color_edit_inputs = inputs.clone();
    color_edit_inputs.module_graph_hash = "modgraph-h1-color-edit".into();
    let mat_toon_blue = BuildUnitSpec {
        kind: BuildUnitKind::MaterialVariantWgsl,
        unit_id: "material:toon_dotted".into(),
        unit_content_hash: hash_bytes_hex128(b"mat", b"color=#22aaff"),
    };

    let (_, ev_mc) = cache.get_or_build(&color_edit_inputs, &island_mc, || panic!("island_mc must hit!"));
    let (_, ev_orbit) = cache.get_or_build(&color_edit_inputs, &island_orbit, || panic!("island_orbit must hit!"));
    let (_, ev_asset) = cache.get_or_build(&color_edit_inputs, &asset_hdr, || panic!("asset_hdr must hit!"));
    let (_, ev_mat) = cache.get_or_build(&color_edit_inputs, &mat_toon_blue, || b"wgsl-blue".to_vec());

    assert_eq!(ev_mc.status, CacheHitStatus::Hit);
    assert_eq!(ev_orbit.status, CacheHitStatus::Hit);
    assert_eq!(ev_asset.status, CacheHitStatus::Hit);
    assert_eq!(ev_mat.status, CacheHitStatus::Miss);
    assert_eq!(ev_mat.reason, "unit_content_changed");

    // Scripted edit #2: Update-function edit on island_mc ONLY -> island_orbit, mat_toon_blue, asset_hdr ALL HIT!
    let island_mc_v2 = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: "island:marching_cubes".into(),
        unit_content_hash: hash_bytes_hex128(b"ir", b"mc_update_v2"),
    };
    let (_, ev_mc2) = cache.get_or_build(&color_edit_inputs, &island_mc_v2, || b"wasm-mc-v2".to_vec());
    let (_, ev_orbit2) = cache.get_or_build(&color_edit_inputs, &island_orbit, || panic!("orbit must hit!"));
    let (_, ev_mat2) = cache.get_or_build(&color_edit_inputs, &mat_toon_blue, || panic!("mat must hit!"));
    assert_eq!(ev_mc2.status, CacheHitStatus::Miss);
    assert_eq!(ev_mc2.reason, "unit_content_changed");
    assert_eq!(ev_orbit2.status, CacheHitStatus::Hit);
    assert_eq!(ev_mat2.status, CacheHitStatus::Hit);

    // Negative stale-key test: Bump ABI/layout schema version -> EVERY unit MUST MISS (zero stale hits!)
    let mut abi_bumped = color_edit_inputs;
    abi_bumped.abi_layout_version = "abi-v2.0".into();
    for u in [&island_mc_v2, &island_orbit, &mat_toon_blue, &asset_hdr] {
        let (_, ev) = cache.get_or_build(&abi_bumped, u, || b"rebuilt-abi-v2".to_vec());
        assert_eq!(ev.status, CacheHitStatus::Miss, "ABI bump must miss {}", u.unit_id);
        assert!(ev.reason.contains("abi_layout_version_changed"));
    }
    // Bounded capacity eviction MUST cap entries and report evicted_capacity_miss on re-request:
    let mut small = BuildUnitCache::with_capacity(2);
    assert_eq!(small.max_entries(), 2);
    let (_, _) = small.get_or_build(&abi_bumped, &island_mc_v2, || b"a".to_vec());
    let (_, _) = small.get_or_build(&abi_bumped, &island_orbit, || b"b".to_vec());
    let (_, _) = small.get_or_build(&abi_bumped, &mat_toon_blue, || b"c".to_vec());
    assert_eq!(small.len(), 2);
    let (_, ev_evicted) = small.get_or_build(&abi_bumped, &island_mc_v2, || b"a".to_vec());
    assert_eq!(ev_evicted.status, CacheHitStatus::Miss);
    assert_eq!(ev_evicted.reason, "evicted_capacity_miss");
}

#[test]
fn t10_6_deterministic_rebuild_verifier_accepts_identical_and_flags_drift() {
    // Empty manifests (0 artifacts) MUST NOT pass as deterministic:
    let empty_a = BuildArtifactManifest {
        build_label: "empty-a".into(),
        artifact_digests: BTreeMap::new(),
        stripped_nondeterministic_inputs: vec![],
    };
    assert!(!verify_deterministic_rebuild(&empty_a, &empty_a).deterministic);
    let mut digests_a = BTreeMap::new();
    digests_a.insert("dist/h1.html".into(), hash_bytes_hex128(b"out", b"<html>deterministic</html>"));
    digests_a.insert("dist/toon.wgsl".into(), hash_bytes_hex128(b"out", b"@fragment fn fs() {}"));

    let run1 = BuildArtifactManifest {
        build_label: "h1-build-1".into(),
        artifact_digests: digests_a.clone(),
        stripped_nondeterministic_inputs: vec!["wall_clock_timestamp".into()],
    };
    let run2 = BuildArtifactManifest {
        build_label: "h1-build-2".into(),
        artifact_digests: digests_a.clone(),
        stripped_nondeterministic_inputs: vec!["wall_clock_timestamp".into()],
    };

    let ok = verify_deterministic_rebuild(&run1, &run2);
    assert!(ok.deterministic);
    assert_eq!(ok.total_artifacts, 2);
    assert!(ok.mismatches.is_empty());

    // Inject a 1-byte timestamp drift in build 2 -> MUST fail with both manifests attached:
    let mut drifted = run2;
    drifted
        .artifact_digests
        .insert("dist/h1.html".into(), hash_bytes_hex128(b"out", b"<html>ts=12345</html>"));
    let bad = verify_deterministic_rebuild(&run1, &drifted);
    assert!(!bad.deterministic);
    assert_eq!(bad.mismatches.len(), 1);
    assert_eq!(bad.mismatches[0].artifact_path, "dist/h1.html");
}
