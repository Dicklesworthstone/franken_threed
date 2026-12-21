//! Unit & property tests for `f3d_scene::deps` (`F3D-06.3` / `roa.3`):
//! - All three Plan §4.10 non-invalidation examples (color change != world transform;
//!   camera change != geometry upload; texture content update != shader recompile)
//! - 10,000-object quiet-frame O(dirty) proof (`0` entities touched, `0` words scanned)
//! - Randomized property test proving derived results recompute iff a consumed version changed
//! - Precomputed update classes & structural event routing

use f3d_scene::{
    ConsumedVersions, DependencyKind, DerivedTarget, PrecomputedUpdateClass,
    SemanticDependencyGraph, StructuralEvent,
};

#[test]
fn t06_3_three_plan_non_invalidation_examples_and_precomputed_closures() {
    let mut g = SemanticDependencyGraph::new(16);

    let mut world_mat_rec = ConsumedVersions::for_target(DerivedTarget::WorldMatrices);
    let mut geom_upload_rec = ConsumedVersions::for_target(DerivedTarget::GeometryUploads);
    let mut shader_pipe_rec = ConsumedVersions::for_target(DerivedTarget::ShaderPipelines);
    let mut uniform_rec = ConsumedVersions::for_target(DerivedTarget::PackedUniformBlocks);

    // Initial computation primes all derived records:
    assert!(world_mat_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(geom_upload_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(shader_pipe_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(uniform_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert_eq!(g.end_frame_and_drain().total_entities_touched, 0);

    // Non-invalidation #1: Material color change MUST NOT invalidate world transform or shader pipeline!
    g.mark_dirty(0, DependencyKind::MaterialUniformValues);
    assert!(!world_mat_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!geom_upload_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!shader_pipe_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(uniform_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    let f1 = g.end_frame_and_drain();
    assert_eq!(
        f1.invalidated_targets_mask,
        PrecomputedUpdateClass::MaterialColorSweep.affected_targets_mask()
    );

    // Non-invalidation #2: Camera state change MUST NOT trigger geometry upload or world transform!
    g.mark_dirty(0, DependencyKind::CameraState);
    assert!(!world_mat_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!geom_upload_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!shader_pipe_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(uniform_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    let f2 = g.end_frame_and_drain();
    assert_eq!(
        f2.invalidated_targets_mask,
        PrecomputedUpdateClass::CameraOrbit.affected_targets_mask()
    );

    // Non-invalidation #3: Texture content update (same type/layout) MUST NOT recompile sampling code!
    g.mark_dirty(0, DependencyKind::TextureContent);
    assert!(!world_mat_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!geom_upload_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!shader_pipe_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    assert!(!uniform_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    let f3 = g.end_frame_and_drain();
    assert_eq!(
        f3.invalidated_targets_mask,
        PrecomputedUpdateClass::TexturePixelUpdate.affected_targets_mask()
    );

    // Structural ResourceLayoutChange DOES invalidate shader pipelines:
    g.record_structural_event(StructuralEvent::ResourceLayoutChange { entity: 0 });
    assert!(shader_pipe_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    let f4 = g.end_frame_and_drain();
    assert_eq!(f4.structural_event_count, 1);
    assert_ne!(
        f4.invalidated_targets_mask & DerivedTarget::ShaderPipelines.mask(),
        0
    );

    // Structural Remove MUST invalidate DrawBuckets + WorldBounds + ShadowPasses,
    // and MUST NOT falsely recompile ShaderPipelines!
    g.record_structural_event(StructuralEvent::Remove { entity: 0 });
    assert!(!shader_pipe_rec.derive_if_stale(g.entity_versions(0).unwrap(), || {}));
    let f5 = g.end_frame_and_drain();
    assert_eq!(f5.structural_event_count, 1);
    assert_ne!(
        f5.invalidated_targets_mask & DerivedTarget::DrawBuckets.mask(),
        0
    );
    assert_ne!(
        f5.invalidated_targets_mask & DerivedTarget::WorldBounds.mask(),
        0
    );
    assert_ne!(
        f5.invalidated_targets_mask & DerivedTarget::ShadowPasses.mask(),
        0
    );
    assert_eq!(
        f5.invalidated_targets_mask & DerivedTarget::ShaderPipelines.mask(),
        0
    );
}

#[test]
fn t06_3_quiet_frame_on_10k_scene_does_zero_work_and_property_test_matches_consumed_versions() {
    let mut g = SemanticDependencyGraph::new(10_000);
    assert!(g.is_quiet());

    // 100 consecutive quiet frames on a 10,000-object scene: ZERO entities touched, ZERO words scanned!
    for _ in 0..100 {
        let stats = g.end_frame_and_drain();
        assert_eq!(stats.total_entities_touched, 0);
        assert_eq!(stats.invalidated_targets_mask, 0);
    }
    assert_eq!(g.total_words_scanned(), 0);

    // Dirty only 3 entities out of 10,000 -> O(dirty) touches strictly 3 entities and <= 3 words!
    g.mark_dirty(5, DependencyKind::LocalTransform);
    g.mark_dirty(4_999, DependencyKind::LocalTransform);
    g.mark_dirty(9_999, DependencyKind::LocalTransform);
    let mut drained = Vec::new();
    let count = g.drain_kind(DependencyKind::LocalTransform, &mut drained);
    assert_eq!(count, 3);
    assert_eq!(drained, vec![5, 4_999, 9_999]);
    assert!(g.total_words_scanned() <= 3);

    // Property test: across 200 random category mutations, each DerivedTarget recomputes
    // IFF at least one category in its consumed_dependency_mask changed since its last compute.
    let targets = [
        DerivedTarget::WorldMatrices,
        DerivedTarget::WorldBounds,
        DerivedTarget::GeometryUploads,
        DerivedTarget::PackedUniformBlocks,
        DerivedTarget::ShaderPipelines,
        DerivedTarget::DrawBuckets,
        DerivedTarget::ShadowPasses,
    ];
    let mut records: Vec<ConsumedVersions> = targets
        .iter()
        .map(|&t| ConsumedVersions::for_target(t))
        .collect();
    for rec in &mut records {
        assert!(rec.derive_if_stale(g.entity_versions(7).unwrap(), || {}));
    }

    let mut seed: u64 = 0xF3D0_0603_ABCD_EF01;
    for _ in 0..200 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let kind = DependencyKind::ALL[(seed as usize) % DependencyKind::COUNT];
        g.mark_dirty(7, kind);

        let versions = g.entity_versions(7).unwrap();
        for (idx, &target) in targets.iter().enumerate() {
            let expected_recompute = (kind.mask() & target.consumed_dependency_mask()) != 0;
            let did_recompute = records[idx].derive_if_stale(versions, || {});
            assert_eq!(
                did_recompute, expected_recompute,
                "target {target:?} recompute mismatch for mutation {kind:?}"
            );
        }
    }
}
