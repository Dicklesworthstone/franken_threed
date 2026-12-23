//! Unit tests for `f3d_conformance::verify` (`F3D-18a.7` / `zj1.7`):
//! - Visual diff with excluded diagnostic regions and edge/silhouette sensitivity
//! - Causal-order trace comparison (concurrent commutation allowed, causal inversion fails)
//! - Route lane enforcement (`Functional`, `ForcedNewBackend`, `Exact`)
//! - Frozen Protocol v1 tolerance lock requiring explicit `--unscored` to loosen

use f3d_conformance::{
    CausalEvent, ExcludedRegion, ImplementationOwner, LifecycleStep, RgbaFrame,
    VerifyCheckpointInput, VerifyDataset, VerifyError, VerifyLane, VerifyOptions, VerifyTolerances,
    compare_causal_traces, compare_rgba_frames, render_verify_text, run_equivalence_verification,
};
use f3d_core::manifest::FeatureRoute;

fn solid_frame(w: u32, h: u32, px: [u8; 4]) -> RgbaFrame {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        rgba.extend_from_slice(&px);
    }
    RgbaFrame {
        width: w,
        height: h,
        rgba,
    }
}

#[test]
fn causal_trace_allows_independent_commutation_but_rejects_causal_inversion() {
    let expected = vec![
        CausalEvent {
            id: "a".into(),
            kind: "control.change".into(),
            causal_parents: vec![],
            state_key: "blobs".into(),
            state_value: "10".into(),
        },
        CausalEvent {
            id: "b".into(),
            kind: "control.change".into(),
            causal_parents: vec![],
            state_key: "floor".into(),
            state_value: "true".into(),
        },
        CausalEvent {
            id: "c".into(),
            kind: "render.commit".into(),
            causal_parents: vec!["a".into(), "b".into()],
            state_key: "count".into(),
            state_value: "13509".into(),
        },
    ];

    // Independent events `a` and `b` commute legally before `c`:
    let commuted = vec![
        expected[1].clone(),
        expected[0].clone(),
        expected[2].clone(),
    ];
    let ok = compare_causal_traces(&expected, &commuted);
    assert!(ok.passed, "independent events must commute legally");

    // Causal inversion (`c` before its parent `b`) MUST fail:
    let inverted = vec![
        expected[0].clone(),
        expected[2].clone(),
        expected[1].clone(),
    ];
    let bad = compare_causal_traces(&expected, &inverted);
    assert!(!bad.passed);
    assert_eq!(bad.divergences[0].kind, "causal_order_violation");
    assert_eq!(bad.divergences[0].event_id, "c");

    // Empty event ID MUST be rejected cleanly:
    let empty_id = vec![CausalEvent {
        id: "   ".into(),
        kind: "control.change".into(),
        causal_parents: vec![],
        state_key: "k".into(),
        state_value: "v".into(),
    }];
    let empty_res = compare_causal_traces(&empty_id, &empty_id);
    assert!(!empty_res.passed);
    assert!(
        empty_res
            .divergences
            .iter()
            .all(|d| d.kind == "invalid_event_id")
    );
}

#[test]
fn visual_diff_masks_excluded_region_and_catches_silhouette_edge_shift() {
    let mut exp = solid_frame(32, 32, [20, 20, 20, 255]);
    let mut obs = exp.clone();

    // Draw a bright 10x10 square in reference at [10..20, 10..20].
    for y in 10..20u32 {
        for x in 10..20u32 {
            let i = ((y * 32 + x) * 4) as usize;
            exp.rgba[i..i + 4].copy_from_slice(&[220, 220, 220, 255]);
            obs.rgba[i..i + 4].copy_from_slice(&[220, 220, 220, 255]);
        }
    }

    // Corrupt top-left 6x6 diagnostic HUD exclusively -> masked by ExcludedRegion.
    for y in 0..6u32 {
        for x in 0..6u32 {
            let i = ((y * 32 + x) * 4) as usize;
            obs.rgba[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
    }
    let hud = vec![ExcludedRegion {
        x: 0,
        y: 0,
        width: 6,
        height: 6,
        reason: "Stats.js FPS panel".into(),
    }];
    let ok = compare_rgba_frames(&exp, &obs, &hud, &VerifyTolerances::protocol_v1()).unwrap();
    assert!(ok.passed);
    assert_eq!(ok.excluded_pixels, 36);
    assert_eq!(ok.exceeding_pixels, 0);

    // Unlabeled excluded region must be refused.
    let bad_hud = vec![ExcludedRegion {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
        reason: "   ".into(),
    }];
    assert!(matches!(
        compare_rgba_frames(&exp, &obs, &bad_hud, &VerifyTolerances::protocol_v1()),
        Err(VerifyError::InvalidExcludedRegion(_))
    ));

    // Shift silhouette by 1 column (x=20 bright in obs) -> caught by pixel + edge diff.
    for y in 10..20u32 {
        let i = ((y * 32 + 20) * 4) as usize;
        obs.rgba[i..i + 4].copy_from_slice(&[220, 220, 220, 255]);
    }
    let shifted = compare_rgba_frames(&exp, &obs, &hud, &VerifyTolerances::protocol_v1()).unwrap();
    assert!(!shifted.passed);
    assert!(shifted.edge_mismatch_fraction > 0.0);
    assert_eq!(shifted.first_mismatch.unwrap().x, 20);
    assert_eq!(shifted.first_mismatch.unwrap().y, 10);
}

#[test]
fn forced_new_backend_lane_refuses_retained_or_exact_fallback_and_locks_tolerances() {
    let frame = solid_frame(8, 8, [64, 64, 64, 255]);
    let ds = VerifyDataset {
        case_id: "h1-route-check".into(),
        original_ref: "orig".into(),
        candidate_ref: "cand".into(),
        harness_seed: 7,
        host_capability: "safari-27-metal".into(),
        checkpoints: vec![VerifyCheckpointInput {
            checkpoint_id: "cp0".into(),
            logical_time_ms: 500,
            execution_route: FeatureRoute::ExactBackend,
            implementation_owner: ImplementationOwner::RetainedJs,
            expected_frame: frame.clone(),
            observed_frame: frame,
            excluded_regions: vec![],
            expected_trace: vec![],
            observed_trace: vec![],
            lifecycle_steps: vec![LifecycleStep {
                step_name: "reload".into(),
                executed: true,
                passed: true,
                detail: "clean".into(),
            }],
        }],
    };

    // Exact lane accepts ExactUpstreamBackend:
    let exact_ok = run_equivalence_verification(
        &ds,
        &VerifyOptions {
            lane: VerifyLane::Exact,
            ..VerifyOptions::default()
        },
    )
    .unwrap();
    assert!(exact_ok.all_checkpoints_matched);
    assert!(!exact_ok.production_verified);
    assert!(!exact_ok.events[0].production_verified);

    // ForcedNewBackend lane MUST reject ExactUpstreamBackend (no silent fallback!):
    let forced_fail = run_equivalence_verification(
        &ds,
        &VerifyOptions {
            lane: VerifyLane::ForcedNewBackend,
            ..VerifyOptions::default()
        },
    )
    .unwrap();
    assert!(!forced_fail.all_checkpoints_matched);
    assert_eq!(
        forced_fail.first_divergence.as_ref().unwrap().category,
        "route"
    );
    let txt = render_verify_text(&forced_fail);
    assert!(txt.contains("FIRST DIVERGENCE [route]"));

    let mut general = ds.clone();
    general.checkpoints[0].implementation_owner = ImplementationOwner::NewJs;
    general.checkpoints[0].execution_route = FeatureRoute::GeneralWebGpu;
    let comparison = run_equivalence_verification(
        &general,
        &VerifyOptions {
            lane: VerifyLane::ForcedNewBackend,
            ..VerifyOptions::default()
        },
    )
    .unwrap();
    assert!(comparison.all_checkpoints_matched);
    assert!(!comparison.production_verified);
    assert!(render_verify_text(&comparison).contains("owner=NewJs"));

    // Tightening tolerances is allowed without --unscored:
    let tight = VerifyOptions {
        lane: VerifyLane::Exact,
        tolerances: VerifyTolerances {
            max_channel_diff: 1,
            max_exceeding_pixel_fraction: 0.0,
            max_mean_abs_diff: 0.0,
            max_edge_mismatch_fraction: 0.0,
        },
        unscored: false,
    };
    let tight_res = run_equivalence_verification(&ds, &tight).unwrap();
    assert!(tight_res.all_checkpoints_matched);
    assert!(!tight_res.tolerances_loosened);
    assert!(tight_res.unscored);

    // Loosening tolerances without --unscored MUST error:
    let loose_unlabeled = VerifyOptions {
        lane: VerifyLane::Exact,
        tolerances: VerifyTolerances {
            max_channel_diff: 8,
            ..VerifyTolerances::protocol_v1()
        },
        unscored: false,
    };
    assert!(matches!(
        run_equivalence_verification(&ds, &loose_unlabeled),
        Err(VerifyError::UnlabeledToleranceWeakening { .. })
    ));
}
