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
    SemanticBuildInputs, VisualPresetMode, derive_unit_cache_key, hash_bytes_hex128,
    verify_deterministic_rebuild,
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
        visual_preset: VisualPresetMode::Parity,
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
        ("visual_preset", {
            let mut x = inputs.clone();
            x.visual_preset = VisualPresetMode::Studio;
            x
        }),
        ("shader_options", {
            let mut x = inputs.clone();
            x.shader_options
                .insert("tone_mapping".into(), "neutral".into());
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

    let (_, ev_mc) = cache.get_or_build(&color_edit_inputs, &island_mc, || {
        panic!("island_mc must hit!")
    });
    let (_, ev_orbit) = cache.get_or_build(&color_edit_inputs, &island_orbit, || {
        panic!("island_orbit must hit!")
    });
    let (_, ev_asset) = cache.get_or_build(&color_edit_inputs, &asset_hdr, || {
        panic!("asset_hdr must hit!")
    });
    let (_, ev_mat) =
        cache.get_or_build(&color_edit_inputs, &mat_toon_blue, || b"wgsl-blue".to_vec());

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
    let (_, ev_mc2) =
        cache.get_or_build(&color_edit_inputs, &island_mc_v2, || b"wasm-mc-v2".to_vec());
    let (_, ev_orbit2) = cache.get_or_build(&color_edit_inputs, &island_orbit, || {
        panic!("orbit must hit!")
    });
    let (_, ev_mat2) = cache.get_or_build(&color_edit_inputs, &mat_toon_blue, || {
        panic!("mat must hit!")
    });
    assert_eq!(ev_mc2.status, CacheHitStatus::Miss);
    assert_eq!(ev_mc2.reason, "unit_content_changed");
    assert_eq!(ev_orbit2.status, CacheHitStatus::Hit);
    assert_eq!(ev_mat2.status, CacheHitStatus::Hit);

    // Negative stale-key test: Bump ABI/layout schema version -> EVERY unit MUST MISS (zero stale hits!)
    let mut abi_bumped = color_edit_inputs;
    abi_bumped.abi_layout_version = "abi-v2.0".into();
    for u in [&island_mc_v2, &island_orbit, &mat_toon_blue, &asset_hdr] {
        let (_, ev) = cache.get_or_build(&abi_bumped, u, || b"rebuilt-abi-v2".to_vec());
        assert_eq!(
            ev.status,
            CacheHitStatus::Miss,
            "ABI bump must miss {}",
            u.unit_id
        );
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
    digests_a.insert(
        "dist/h1.html".into(),
        hash_bytes_hex128(b"out", b"<html>deterministic</html>"),
    );
    digests_a.insert(
        "dist/toon.wgsl".into(),
        hash_bytes_hex128(b"out", b"@fragment fn fs() {}"),
    );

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
    drifted.artifact_digests.insert(
        "dist/h1.html".into(),
        hash_bytes_hex128(b"out", b"<html>ts=12345</html>"),
    );
    let bad = verify_deterministic_rebuild(&run1, &drifted);
    assert!(!bad.deterministic);
    assert_eq!(bad.mismatches.len(), 1);
    assert_eq!(bad.mismatches[0].artifact_path, "dist/h1.html");
}

#[test]
fn t_vq2_26_build_cache_isolates_parity_studio_cinematic_with_100pct_repeat_hits() {
    let mut cache = BuildUnitCache::new();
    let unit_mat = BuildUnitSpec {
        kind: BuildUnitKind::MaterialVariantWgsl,
        unit_id: "material:hero_pbr".into(),
        unit_content_hash: "mat-hash-1".into(),
    };
    let unit_asset = BuildUnitSpec {
        kind: BuildUnitKind::PreprocessedAsset,
        unit_id: "asset:brick.glb".into(),
        unit_content_hash: "asset-hash-1".into(),
    };
    let unit_env = BuildUnitSpec {
        kind: BuildUnitKind::ApplicationEnvelope,
        unit_id: "app:gallery".into(),
        unit_content_hash: "env-hash-1".into(),
    };

    let mut parity = base_inputs();
    parity.visual_preset = VisualPresetMode::Parity;
    let mut studio = base_inputs();
    studio.visual_preset = VisualPresetMode::Studio;
    let mut cinematic = base_inputs();
    cinematic.visual_preset = VisualPresetMode::Cinematic;

    let mut keys = Vec::new();
    for (preset_idx, inp) in [&parity, &studio, &cinematic].iter().enumerate() {
        let (m, ev_m) =
            cache.get_or_build(inp, &unit_mat, || format!("wgsl-{preset_idx}").into_bytes());
        let (a, ev_a) = cache.get_or_build(inp, &unit_asset, || {
            format!("asset-{preset_idx}").into_bytes()
        });
        let (e, ev_e) =
            cache.get_or_build(inp, &unit_env, || format!("env-{preset_idx}").into_bytes());
        assert_eq!(ev_m.status, CacheHitStatus::Miss);
        assert_eq!(ev_a.status, CacheHitStatus::Miss);
        assert_eq!(ev_e.status, CacheHitStatus::Miss);
        if preset_idx > 0 {
            assert!(
                ev_m.reason.contains("visual_preset_changed"),
                "expected visual_preset_changed miss reason, got {}",
                ev_m.reason
            );
        }
        keys.push((m.key, a.key, e.key));
    }
    // All 3 presets produce completely distinct keys across every unit kind:
    assert_ne!(keys[0].0, keys[1].0);
    assert_ne!(keys[1].0, keys[2].0);
    assert_ne!(keys[0].0, keys[2].0);
    assert_ne!(keys[0].1, keys[1].1);
    assert_ne!(keys[1].2, keys[2].2);

    // Repeat builds across all 3 presets hit 100% of cached entries with zero rebuilds:
    for inp in [&parity, &studio, &cinematic] {
        for u in [&unit_mat, &unit_asset, &unit_env] {
            let (_, ev) =
                cache.get_or_build(inp, u, || panic!("repeat preset build must hit cache"));
            assert_eq!(ev.status, CacheHitStatus::Hit);
        }
    }
}

#[test]
fn t_vq2_18_channel_a_f3gi_cache_hits_100pct_across_code_and_shader_edits() {
    let mut cache = BuildUnitCache::new();
    let f3gi_unit = BuildUnitSpec {
        kind: BuildUnitKind::PreprocessedAsset,
        unit_id: "f3gi:models/alcove.glb".into(),
        unit_content_hash: "f3gi.v1:vtx:spp=64:geom=0123456789abcdef0123456789abcdef".into(),
    };
    let mut studio = base_inputs();
    studio.visual_preset = VisualPresetMode::Studio;

    let (first, ev0) =
        cache.get_or_build(&studio, &f3gi_unit, || b"F3GI-v1-studio-payload".to_vec());
    assert_eq!(ev0.status, CacheHitStatus::Miss);

    // Camera/light/shader-option edits MUST hit 100% cache for PreprocessedAsset F3GI!
    let mut after_script_and_shader_edit = studio.clone();
    after_script_and_shader_edit
        .shader_options
        .insert("lighting_rig".into(), "night_moon".into());
    after_script_and_shader_edit.toolchain = "nightly-2026-06-01".into();
    let (second, ev1) = cache.get_or_build(&after_script_and_shader_edit, &f3gi_unit, || {
        panic!("F3GI PreprocessedAsset must hit 100% cache across script/shader edits")
    });
    assert_eq!(ev1.status, CacheHitStatus::Hit);
    assert_eq!(first.key, second.key);

    // Switching preset to Cinematic or changing bake sample count cleanly invalidates!
    let mut cinematic = studio.clone();
    cinematic.visual_preset = VisualPresetMode::Cinematic;
    let f3gi_cinematic = BuildUnitSpec {
        kind: BuildUnitKind::PreprocessedAsset,
        unit_id: "f3gi:models/alcove.glb".into(),
        unit_content_hash: "f3gi.v1:vtx:spp=128:geom=0123456789abcdef0123456789abcdef".into(),
    };
    let (third, ev2) = cache.get_or_build(&cinematic, &f3gi_cinematic, || {
        b"F3GI-v1-cinematic-payload".to_vec()
    });
    assert_eq!(ev2.status, CacheHitStatus::Miss);
    assert_ne!(first.key, third.key);
}
