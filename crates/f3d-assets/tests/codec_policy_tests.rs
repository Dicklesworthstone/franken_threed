//! Unit & adversarial tests for `f3d_assets::codec_policy` (`F3D-10.7`):
//! - Preprocessing legality (GLB container consolidation, texture capability variants,
//!   loader-visible vertex/index reorder refusal, lossy substitution refusal)
//! - Async loader callback contract (no synchronous-ification on turn 0, causal order)
//! - Byte deduplication isolation (shared immutable backing digest, distinct mutable objects)
//! - Automatic runtime codec inclusion when unseen inputs are accepted (file input / drag-drop)

use f3d_assets::{
    AssetPreprocessPass, AssetPreprocessRequest, AsyncLoaderTrace, CodecClosureInput,
    DeduplicatedLoadInstance, ExternalInputSource, LoaderCallbackEvent, LoaderEventKind,
    ReachableLoaderKind, TextureVariantPreservation, VisualConditioningPolicyRequest,
    compute_runtime_codec_closure, decide_asset_preprocessing, decide_visual_conditioning,
    verify_async_loader_contract, verify_dedupe_isolation,
};

#[test]
fn t10_7_preprocessing_legality_enforces_proofs_and_forbids_observable_or_lossy_passes() {
    // 1. GLB consolidation allowed ONLY with proof_ref + preserved metadata & response shape:
    let glb_ok = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "models/hero.gltf".into(),
        pass: AssetPreprocessPass::GlbContainerConsolidation,
        proof_ref: Some("evidence/10.7/hero_semantic_eq.json".into()),
        loader_visible_attributes: true,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: None,
    });
    assert!(glb_ok.allowed);
    assert_eq!(
        glb_ok.proof_ref.as_deref(),
        Some("evidence/10.7/hero_semantic_eq.json")
    );

    let glb_no_proof = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "models/hero.gltf".into(),
        pass: AssetPreprocessPass::GlbContainerConsolidation,
        proof_ref: None,
        loader_visible_attributes: true,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: None,
    });
    assert!(!glb_no_proof.allowed);

    // 2. Loader-visible vertex/index reordering MUST be refused (attribute arrays are public!):
    let reorder_visible = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "models/hero.glb".into(),
        pass: AssetPreprocessPass::VertexIndexReorder,
        proof_ref: Some("evidence/10.7/ignored.json".into()),
        loader_visible_attributes: true,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: None,
    });
    assert!(!reorder_visible.allowed);
    assert!(reorder_visible.reason.contains("observable"));

    // 3. Lossy substitution is ALWAYS forbidden even with proof_ref:
    let lossy = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "textures/albedo.png".into(),
        pass: AssetPreprocessPass::LossySubstitution,
        proof_ref: Some("fake-proof".into()),
        loader_visible_attributes: false,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: None,
    });
    assert!(!lossy.allowed);

    // 4. Texture capability variant requires all 6 Plan §10.2 invariants + original retained:
    let all_ok = TextureVariantPreservation {
        mipmaps: true,
        block_edges: true,
        orientation: true,
        premultiplication: true,
        color_conversion: true,
        samplers: true,
    };
    let tex_ok = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "textures/env.ktx2".into(),
        pass: AssetPreprocessPass::TextureCapabilityVariant,
        proof_ref: Some("evidence/10.7/tex_parity.json".into()),
        loader_visible_attributes: false,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: Some(all_ok),
    });
    assert!(tex_ok.allowed);

    let mut broken_flip = all_ok;
    broken_flip.orientation = false;
    let tex_bad_flip = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "textures/env.ktx2".into(),
        pass: AssetPreprocessPass::TextureCapabilityVariant,
        proof_ref: Some("evidence/10.7/tex_parity.json".into()),
        loader_visible_attributes: false,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: Some(broken_flip),
    });
    assert!(!tex_bad_flip.allowed);
    assert!(tex_bad_flip.reason.contains("orientation"));

    let tex_no_fallback = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "textures/env.ktx2".into(),
        pass: AssetPreprocessPass::TextureCapabilityVariant,
        proof_ref: Some("evidence/10.7/tex_parity.json".into()),
        loader_visible_attributes: false,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: false,
        texture_preservation: Some(all_ok),
    });
    assert!(!tex_no_fallback.allowed);
}

#[test]
fn t10_7_async_callback_order_and_dedupe_instance_isolation() {
    // Valid async loader: onProgress (turn 1) -> onLoad (turn 2)
    let ok_trace = AsyncLoaderTrace {
        asset_uri: "models/a.glb".into(),
        originally_async: true,
        events: vec![
            LoaderCallbackEvent {
                kind: LoaderEventKind::OnProgress,
                turn_index: 1,
            },
            LoaderCallbackEvent {
                kind: LoaderEventKind::OnLoad,
                turn_index: 2,
            },
        ],
    };
    assert!(verify_async_loader_contract(&ok_trace).valid);

    // Synchronous-ified onLoad on turn 0 MUST fail!
    let sync_bad = AsyncLoaderTrace {
        asset_uri: "models/a.glb".into(),
        originally_async: true,
        events: vec![LoaderCallbackEvent {
            kind: LoaderEventKind::OnLoad,
            turn_index: 0,
        }],
    };
    let sync_v = verify_async_loader_contract(&sync_bad);
    assert!(!sync_v.valid);
    assert!(sync_v.violations[0].contains("synchronous"));

    // Progress after onLoad MUST fail!
    let late_progress = AsyncLoaderTrace {
        asset_uri: "models/a.glb".into(),
        originally_async: true,
        events: vec![
            LoaderCallbackEvent {
                kind: LoaderEventKind::OnLoad,
                turn_index: 1,
            },
            LoaderCallbackEvent {
                kind: LoaderEventKind::OnProgress,
                turn_index: 2,
            },
        ],
    };
    assert!(!verify_async_loader_contract(&late_progress).valid);

    // Two loads sharing identical immutable backing bytes MUST have independent mutable objects:
    let loads_ok = vec![
        DeduplicatedLoadInstance {
            logical_uri: "models/tree.glb".into(),
            backing_digest_hex: "deadbeef".into(),
            scene_object_id: 1,
            material_id: 10,
            animation_state_id: 100,
            callback_identity_id: 1000,
        },
        DeduplicatedLoadInstance {
            logical_uri: "models/tree.glb".into(),
            backing_digest_hex: "deadbeef".into(),
            scene_object_id: 2,
            material_id: 11,
            animation_state_id: 101,
            callback_identity_id: 1001,
        },
    ];
    assert_eq!(verify_dedupe_isolation(&loads_ok).unwrap(), 1);

    let mut loads_shared_mat = loads_ok.clone();
    loads_shared_mat[1].material_id = 10;
    let err = verify_dedupe_isolation(&loads_shared_mat).unwrap_err();
    assert_eq!(err.len(), 1);
    assert!(err[0].contains("material_id=10"));

    // Empty backing digest MUST be rejected:
    let mut loads_empty_digest = loads_ok;
    loads_empty_digest[0].backing_digest_hex = "   ".into();
    assert!(verify_dedupe_isolation(&loads_empty_digest).is_err());
}

#[test]
fn t10_7_codec_closure_auto_includes_runtime_decoders_on_file_input() {
    // App with <input type="file"> and reachable GLTF+Draco+KTX2+Meshopt MUST ship all runtime codecs
    // even if static assets were predecoded!
    let file_input_app = compute_runtime_codec_closure(&CodecClosureInput {
        external_input_sources: vec![
            ExternalInputSource::FileInput,
            ExternalInputSource::DragDrop,
        ],
        reachable_loaders: vec![
            ReachableLoaderKind::Gltf,
            ReachableLoaderKind::Draco,
            ReachableLoaderKind::Ktx2,
            ReachableLoaderKind::Meshopt,
        ],
        static_asset_codecs: vec![ReachableLoaderKind::Draco],
        predecoded_static_codecs: vec![ReachableLoaderKind::Draco, ReachableLoaderKind::Ktx2],
        known_closed_capability_profile: true,
    });
    assert!(file_input_app.accepts_unseen_inputs);
    assert!(file_input_app.omitted_static_only_codecs.is_empty());
    assert_eq!(
        file_input_app.included_runtime_items,
        vec!["codec:gltf", "codec:draco", "codec:ktx2", "codec:meshopt"]
    );
    assert!(file_input_app.total_codec_wasm_bytes > 0);
    assert!(file_input_app.total_codec_js_bytes > 0);

    // Closed app with NO unseen inputs and legally predecoded static Draco on known profile can omit Draco,
    // while keeping KTX2 if target GPU capability profile is open/unknown:
    let closed_open_gpu = compute_runtime_codec_closure(&CodecClosureInput {
        external_input_sources: vec![],
        reachable_loaders: vec![ReachableLoaderKind::Draco, ReachableLoaderKind::Ktx2],
        static_asset_codecs: vec![ReachableLoaderKind::Draco, ReachableLoaderKind::Ktx2],
        predecoded_static_codecs: vec![ReachableLoaderKind::Draco, ReachableLoaderKind::Ktx2],
        known_closed_capability_profile: false,
    });
    assert!(!closed_open_gpu.accepts_unseen_inputs);
    assert_eq!(
        closed_open_gpu.omitted_static_only_codecs,
        vec!["codec:draco"]
    );
    assert_eq!(closed_open_gpu.included_runtime_items, vec!["codec:ktx2"]);
}

#[test]
fn t_vq2_19_visual_conditioning_policy_blocks_parity_and_logs_digests_for_studio() {
    let parity_dec = decide_visual_conditioning(&VisualConditioningPolicyRequest {
        asset_uri: "textures/brick_mr.png".into(),
        visual_preset: "parity".into(),
        retains_source_bytes: true,
        hidden_gpu_only_stream: true,
        source_digest_hex: "0123456789abcdef0123456789abcdef".into(),
        conditioned_digest_hex: Some("fedcba9876543210fedcba9876543210".into()),
    });
    assert!(!parity_dec.apply_conditioning);
    assert!(parity_dec.is_parity);
    assert!(parity_dec.allow_parity_benchmark_claim);
    assert_eq!(parity_dec.conditioned_digest_hex, None);

    let unsafe_studio = decide_visual_conditioning(&VisualConditioningPolicyRequest {
        asset_uri: "textures/brick_mr.png".into(),
        visual_preset: "studio".into(),
        retains_source_bytes: false,
        hidden_gpu_only_stream: true,
        source_digest_hex: "0123456789abcdef0123456789abcdef".into(),
        conditioned_digest_hex: Some("fedcba9876543210fedcba9876543210".into()),
    });
    assert!(!unsafe_studio.apply_conditioning);
    assert!(!unsafe_studio.allow_parity_benchmark_claim);

    let ok_studio = decide_visual_conditioning(&VisualConditioningPolicyRequest {
        asset_uri: "textures/brick_mr.png".into(),
        visual_preset: "studio".into(),
        retains_source_bytes: true,
        hidden_gpu_only_stream: true,
        source_digest_hex: "0123456789abcdef0123456789abcdef".into(),
        conditioned_digest_hex: Some("fedcba9876543210fedcba9876543210".into()),
    });
    assert!(ok_studio.apply_conditioning);
    assert!(!ok_studio.is_parity);
    assert!(!ok_studio.allow_parity_benchmark_claim);
    assert_eq!(
        ok_studio.conditioned_digest_hex.as_deref(),
        Some("fedcba9876543210fedcba9876543210")
    );

    let unknown_preset = decide_visual_conditioning(&VisualConditioningPolicyRequest {
        asset_uri: "textures/brick_mr.png".into(),
        visual_preset: "custom_typo".into(),
        retains_source_bytes: true,
        hidden_gpu_only_stream: true,
        source_digest_hex: "0123456789abcdef0123456789abcdef".into(),
        conditioned_digest_hex: Some("fedcba9876543210fedcba9876543210".into()),
    });
    assert!(!unknown_preset.apply_conditioning);
    assert!(!unknown_preset.is_parity);
    assert!(!unknown_preset.allow_parity_benchmark_claim);
    assert_eq!(unknown_preset.conditioned_digest_hex, None);

    let pass_ok = decide_asset_preprocessing(&AssetPreprocessRequest {
        asset_uri: "models/tree.glb".into(),
        pass: AssetPreprocessPass::VisualPresetConditioning,
        proof_ref: Some("evidence/vq2_19/conditioning.json".into()),
        loader_visible_attributes: true,
        preserves_public_metadata: true,
        preserves_response_shape: true,
        original_retained_for_unknown_profile: true,
        texture_preservation: None,
    });
    assert!(pass_ok.allowed);
}
