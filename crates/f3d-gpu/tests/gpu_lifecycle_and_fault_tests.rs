//! Comprehensive unit and property tests for `f3d-gpu`:
//! - `F3D-07.1` (`2v8.1`): 5-state lifecycle transitions, 3-pool budgets, bundle-pinned
//!   eviction refusal, deferred retirement, device-generation loss invalidation
//! - `F3D-22a.1` (`ctu.1`): queued-effect commit boundaries (`GpuJob` — cancellation is not rollback)
//! - `F3D-22a.2` (`ctu.2`): LIFO error-scope serialization, failed-compile-not-cached, delayed errors
//! - `F3D-22a.3` (`ctu.3`): device-loss state-class table & fresh-device transition
//! - `F3D-22a.5` (`ctu.5`): submission-epoch high-water-mark retirement, 2-frame credit window,
//!   and terminal cleanup counting 0 completed frames

use f3d_core::handle::DeviceGeneration;
use f3d_core::ownership::Epoch;
use f3d_gpu::{
    ALL_LIFECYCLE_ACTIONS, ALL_LIFECYCLE_BOUNDARIES, BindingStrategy, BundleLookupOutcome,
    CancelBoundary, CreditWindowError, DrawBucketKey, DrawItemSpec, ErrorScopeFilter,
    ErrorScopeSerializer, GpuJob, GpuJobState, GpuResourceKind, GpuResourceRegistry,
    InstancingDecision, InstancingRefusalReason, LifecycleScenarioOutcome, LossRecoveryClass,
    OrderingClass, PipelineVariantCache, RenderBundleCache, RenderBundleKey, RenderPassStateCache,
    ResourceError, ResourceLifecycleState, SubmissionEpochTracker, ThreePoolMemoryBudgets,
    TransferDestinationKind, canonical_device_loss_state_table,
    check_automatic_instancing_legality, generate_lifecycle_matrix, organize_draw_buckets,
    plan_cost_guided_upload_ranges, verify_lifecycle_matrix_outcomes,
};

// ============================================================================
// F3D-07.1: Lifecycle states, 3-pool budgets, bundle protection, device loss
// ============================================================================

#[test]
fn t07_1_lifecycle_transitions_and_deferred_retirement_outliving_public_release() {
    let budgets = ThreePoolMemoryBudgets::new(1024, 2048, 4096);
    let mut reg = GpuResourceRegistry::new(budgets);

    let buf = reg.register_cpu(GpuResourceKind::Buffer, 1024).unwrap();
    assert_eq!(reg.state(buf).unwrap(), ResourceLifecycleState::CpuExists);

    // Illegal jump straight to Initialized or Submitted must fail.
    assert!(matches!(
        reg.mark_initialized(buf),
        Err(ResourceError::IllegalTransition { .. })
    ));
    assert!(matches!(
        reg.mark_submitted(buf, Epoch::new(1)),
        Err(ResourceError::IllegalTransition { .. })
    ));

    // Legal progression: CpuExists -> GpuAllocated -> Initialized -> SubmittedInUse(epoch 5)
    reg.allocate_gpu(buf).unwrap();
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 1024);
    assert_eq!(
        reg.budgets().cpu_wasm_used_bytes,
        0,
        "three pools stay separate"
    );
    assert_eq!(reg.budgets().upload_staging_used_bytes, 0);

    reg.mark_initialized(buf).unwrap();
    reg.mark_submitted(buf, Epoch::new(5)).unwrap();
    assert_eq!(
        reg.state(buf).unwrap(),
        ResourceLifecycleState::SubmittedInUse {
            epoch: Epoch::new(5)
        }
    );

    // Public JS dispose/retire while in-flight MUST defer until epoch 5 acks!
    let retired_immediately = reg.request_retire(buf).unwrap();
    assert!(
        !retired_immediately,
        "in-flight use must outlive public release"
    );
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 1024);

    // Earlier epoch ack (4) does NOT retire epoch 5.
    assert_eq!(reg.acknowledge_epoch(Epoch::new(4)), 0);
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 1024);

    // High-water-mark ack (5) retires the deferred resource and frees GPU budget.
    assert_eq!(reg.acknowledge_epoch(Epoch::new(5)), 1);
    assert_eq!(reg.state(buf).unwrap(), ResourceLifecycleState::Retired);
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 0);

    // Retired is terminal: cannot resurrect or re-retire.
    assert!(matches!(
        reg.allocate_gpu(buf),
        Err(ResourceError::IllegalTransition { .. })
    ));
}

#[test]
fn t07_1_three_pool_budgets_backpressure_and_bundle_pinned_eviction_refusal() {
    let mut budgets = ThreePoolMemoryBudgets::new(512, 1024, 2048);
    budgets.try_alloc_cpu_wasm(512).unwrap();
    assert!(matches!(
        budgets.try_alloc_cpu_wasm(1),
        Err(ResourceError::BudgetExceeded {
            pool: "cpu_wasm",
            ..
        })
    ));
    budgets.try_alloc_upload_staging(1024).unwrap();
    assert!(matches!(
        budgets.try_alloc_upload_staging(1),
        Err(ResourceError::BudgetExceeded {
            pool: "upload_staging",
            ..
        })
    ));

    let mut reg = GpuResourceRegistry::new(budgets);
    let p1 = reg.register_cpu(GpuResourceKind::Pipeline, 1024).unwrap();
    let p2 = reg.register_cpu(GpuResourceKind::Pipeline, 1024).unwrap();
    let p3 = reg.register_cpu(GpuResourceKind::Pipeline, 1024).unwrap();
    let bundle = reg.register_cpu(GpuResourceKind::RenderBundle, 0).unwrap();
    reg.allocate_gpu(p1).unwrap();
    reg.allocate_gpu(p2).unwrap();
    // Third 1024 B GPU allocation exceeds 2048 B GPU ceiling -> backpressure, not unbounded alloc!
    assert!(matches!(
        reg.allocate_gpu(p3),
        Err(ResourceError::BudgetExceeded {
            pool: "gpu_allocation",
            ..
        })
    ));

    // Bundle-referenced pipeline cannot be retired until bundle detaches.
    reg.attach_bundle_ref(p1, bundle).unwrap();
    assert!(matches!(
        reg.request_retire(p1),
        Err(ResourceError::ResourceInUse { .. })
    ));
    reg.detach_bundle_ref(p1, bundle);
    assert!(reg.request_retire(p1).unwrap());

    // PipelineVariantCache: failed compile NEVER cached; pinned entries refused from eviction.
    let mut cache = PipelineVariantCache::new(2, 2048);
    // Failed async compilation rejected without inserting into cache!
    cache
        .record_compilation_result(0xBAD, p3, 512, false)
        .unwrap();
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.rejected_failed_compiles(), 1);
    assert!(cache.get(0xBAD).is_none());

    cache.record_compilation_result(1, p1, 1024, true).unwrap();
    cache.record_compilation_result(2, p2, 1024, true).unwrap();
    cache.set_bundle_pin(1, 1);
    cache.set_bundle_pin(2, 1);
    // Both entries pinned -> eviction refused cleanly with ResourceInUse!
    assert!(matches!(
        cache.record_compilation_result(3, p3, 512, true),
        Err(ResourceError::ResourceInUse { .. })
    ));
    // Unpinning entry 1 lets LRU evict entry 1 cleanly.
    cache.set_bundle_pin(1, -1);
    let evicted = cache.record_compilation_result(3, p3, 512, true).unwrap();
    assert_eq!(evicted, vec![(1, p1)]);
    assert_eq!(cache.get(3), Some(p3));
}

// ============================================================================
// F3D-22a.1: Queued-effect commit boundaries (cancellation is NEVER rollback)
// ============================================================================

#[test]
fn t22a_1_cancelled_submission_requires_its_own_completion_once() {
    let mut job = GpuJob::new(
        1,
        DeviceGeneration::INITIAL,
        TransferDestinationKind::PrivateVersioned,
    );
    job.record_submit(Epoch::new(7)).unwrap();
    assert!(job.cancel().effects_issued);
    assert!(job.record_completion(Epoch::new(6)).is_err());
    assert!(job.cancel().effects_issued);
    job.record_completion(Epoch::new(8)).unwrap();
    assert!(job.record_completion(Epoch::new(8)).is_err());
    assert!(job.record_publish().is_err());
    let terminal = job.state;
    job.mark_failed();
    assert_eq!(terminal, job.state);
    assert!(job.cancel().effects_issued);
}

#[test]
fn t22a_1_submit_only_failure_preserves_effects_and_late_failure_cannot_unpublish() {
    let mut job = GpuJob::new(
        2,
        DeviceGeneration::INITIAL,
        TransferDestinationKind::SharedSourceVisible,
    );
    job.record_submit(Epoch::new(4)).unwrap();
    let mut failed = job.clone();
    failed.mark_failed();
    assert!(failed.cancel().effects_issued);
    assert!(failed.record_publish().is_err());
    job.record_completion(Epoch::new(4)).unwrap();
    let mut cancelled = job.clone();
    assert!(cancelled.cancel().effects_issued);
    assert!(cancelled.record_completion(Epoch::new(4)).is_err());
    assert!(cancelled.record_publish().is_err());
    job.record_publish().unwrap();
    job.mark_failed();
    assert!(job.cancel().published);
}

#[test]
fn t22a_1_queued_effect_cancellation_at_every_boundary_never_claims_rollback() {
    let dev_gen = DeviceGeneration::INITIAL;

    // 1. Cancel BEFORE issue: zero queue effects, staging reclaimable, publication refused.
    let mut j1 = GpuJob::new(1, dev_gen, TransferDestinationKind::PrivateVersioned);
    let o1 = j1.cancel();
    assert!(!o1.effects_issued);
    assert!(!o1.published);
    assert_eq!(
        o1.state,
        GpuJobState::Cancelled {
            at_boundary: CancelBoundary::BeforeIssue,
            effects_issued: false,
            rollback_claimed: false,
        }
    );
    assert!(j1.record_publish().is_err());

    // 2. Cancel AFTER writeBuffer BEFORE submit (private versioned vs shared source-visible):
    let mut j2 = GpuJob::new(2, dev_gen, TransferDestinationKind::SharedSourceVisible);
    j2.record_queue_transfer().unwrap();
    assert_eq!(j2.state, GpuJobState::TransferIssued);
    let o2 = j2.cancel();
    assert!(o2.effects_issued);
    assert!(!o2.published);
    assert!(o2.summary.contains("effect issued, publication cancelled"));
    assert!(o2.summary.contains("no rollback claimed"));
    assert_eq!(
        o2.state,
        GpuJobState::Cancelled {
            at_boundary: CancelBoundary::AfterTransferBeforeSubmit,
            effects_issued: true,
            rollback_claimed: false,
        }
    );
    assert!(j2.record_submit(Epoch::new(1)).is_err());
    assert!(
        j2.record_publish().is_err(),
        "stale publication must be refused"
    );

    // 3. Cancel AFTER submit: not retractable; completion still tracked for retirement, no publish.
    let mut j3 = GpuJob::new(3, dev_gen, TransferDestinationKind::PrivateVersioned);
    j3.record_queue_transfer().unwrap();
    j3.record_submit(Epoch::new(2)).unwrap();
    let o3 = j3.cancel();
    assert!(o3.effects_issued);
    assert!(!o3.published);
    assert_eq!(
        o3.state,
        GpuJobState::Cancelled {
            at_boundary: CancelBoundary::AfterSubmit,
            effects_issued: true,
            rollback_claimed: false,
        }
    );
    assert!(j3.record_completion(Epoch::new(2)).is_ok());
    assert!(j3.record_publish().is_err());

    // 4. Normal full happy path: Preparing -> TransferIssued -> Submitted -> Completed -> Published.
    let mut j4 = GpuJob::new(4, dev_gen, TransferDestinationKind::PrivateVersioned);
    j4.record_queue_transfer().unwrap();
    j4.record_submit(Epoch::new(3)).unwrap();
    j4.record_completion(Epoch::new(3)).unwrap();
    j4.record_publish().unwrap();
    assert_eq!(
        j4.state,
        GpuJobState::Published {
            epoch: Epoch::new(3)
        }
    );
}

// ============================================================================
// F3D-22a.2 & 22a.3: Error-scope LIFO, delayed errors, device loss & fresh generation
// ============================================================================

#[test]
fn t22a_2_and_3_error_scopes_delayed_errors_and_device_loss_generation_transition() {
    let gen1 = DeviceGeneration::INITIAL;
    let mut scopes = ErrorScopeSerializer::new(gen1);

    scopes.push_scope(ErrorScopeFilter::OutOfMemory, "outer_oom");
    scopes.push_scope(ErrorScopeFilter::Validation, "inner_pipeline");
    scopes.record_gpu_error(gen1, ErrorScopeFilter::Validation, "bad WGSL binding");
    // Out-of-order pop rejected!
    assert!(scopes.pop_scope(ErrorScopeFilter::OutOfMemory).is_err());
    let val_errs = scopes.pop_scope(ErrorScopeFilter::Validation).unwrap();
    assert_eq!(val_errs.len(), 1);
    assert!(!val_errs[0].is_delayed_uncaptured);
    assert_eq!(val_errs[0].scope_label.as_deref(), Some("inner_pipeline"));
    let oom_errs = scopes.pop_scope(ErrorScopeFilter::OutOfMemory).unwrap();
    assert!(oom_errs.is_empty());

    // Delayed uncaptured error outside open scopes routes with device generation tag!
    scopes.record_gpu_error(gen1, ErrorScopeFilter::Internal, "delayed Metal timeout");
    assert_eq!(scopes.uncaptured_events().len(), 1);
    assert!(scopes.uncaptured_events()[0].is_delayed_uncaptured);
    assert_eq!(scopes.uncaptured_events()[0].device_generation, gen1);

    // Device loss invalidates all gen1 handles and cache entries; fresh device advances to gen2!
    let mut reg = GpuResourceRegistry::new(ThreePoolMemoryBudgets::new(1024, 1024, 4096));
    let mut cache = PipelineVariantCache::new(4, 4096);
    let old_tex = reg.register_cpu(GpuResourceKind::Texture, 512).unwrap();
    reg.allocate_gpu(old_tex).unwrap();
    cache
        .record_compilation_result(42, old_tex, 512, true)
        .unwrap();

    assert_eq!(reg.mark_device_lost(), 1);
    assert_eq!(cache.invalidate_generation(gen1), 1);
    assert!(matches!(
        reg.state(old_tex),
        Err(ResourceError::StaleDeviceGeneration { .. })
    ));

    let gen2 = reg.advance_fresh_device().unwrap();
    assert_eq!(gen2.get(), 2);
    scopes.reset_for_generation(gen2);
    // Stale gen1 handle STILL fails after gen2 creation (never resurrected!).
    assert!(matches!(
        reg.state(old_tex),
        Err(ResourceError::StaleDeviceGeneration {
            handle_gen,
            active_gen,
        }) if handle_gen == gen1 && active_gen == gen2
    ));

    // Canonical state-class table distinguishes automatic recreatable vs non-recoverable GPU state.
    let table = canonical_device_loss_state_table();
    assert!(
        table
            .iter()
            .any(|e| e.recovery_class == LossRecoveryClass::AutomaticRecreatable)
    );
    assert!(
        table
            .iter()
            .any(|e| e.recovery_class == LossRecoveryClass::NonRecoverableAppNotified)
    );
}

// ============================================================================
// F3D-22a.5: Submission-epoch high-water-mark retirement & 2-frame credit window
// ============================================================================

#[test]
fn t22a_5_only_submitted_epochs_can_release_credits_or_retire_buffers() {
    let mut reg = GpuResourceRegistry::new(ThreePoolMemoryBudgets::new(1024, 4096, 8192));
    let mut tracker = SubmissionEpochTracker::new(2, true);
    let first = tracker.record_submit().unwrap();
    let second = tracker.record_submit().unwrap();
    let buffer = reg.register_cpu(GpuResourceKind::Buffer, 256).unwrap();
    reg.allocate_gpu(buffer).unwrap();
    reg.mark_initialized(buffer).unwrap();
    reg.mark_submitted(buffer, second).unwrap();
    reg.request_retire(buffer).unwrap();
    tracker.queue_resource_retirement(second, buffer);

    let future = tracker.on_submitted_work_done(Epoch::new(3), &mut reg);
    assert_eq!(future.credits_released, 0);
    assert_eq!(future.completed_frames_added, 0);
    assert_eq!(tracker.available_credits(), 0);
    assert_eq!(
        tracker
            .on_submitted_work_done(first, &mut reg)
            .credits_released,
        1
    );
    let third = tracker.record_submit().unwrap();
    assert_eq!(
        tracker
            .on_submitted_work_done(first, &mut reg)
            .credits_released,
        0
    );
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 256);
    let ack = tracker.on_submitted_work_done(third, &mut reg);
    assert_eq!(ack.resources_retired, 1);
    assert_eq!(ack.completed_frames_added, 2);
    assert_eq!(
        tracker
            .on_submitted_work_done(second, &mut reg)
            .credits_released,
        0
    );
    assert_eq!(tracker.completed_frames(), 3);
}

#[test]
fn t22a_5_late_callbacks_from_a_lost_device_cannot_touch_the_replacement() {
    let mut reg = GpuResourceRegistry::new(ThreePoolMemoryBudgets::new(1024, 4096, 8192));
    let mut old = SubmissionEpochTracker::new(2, true);
    let epoch = old.record_submit().unwrap();
    // Another observer of the failed queue has not yet seen device.lost.
    let mut delayed = SubmissionEpochTracker::new(2, true);
    delayed.record_submit().unwrap();
    old.on_terminal_failure(&mut reg);
    let generation = reg.advance_fresh_device().unwrap();
    let mut replacement = SubmissionEpochTracker::for_device(generation, 2, true);
    let fresh = replacement.record_submit().unwrap();
    assert_eq!(fresh, epoch);
    let buffer = reg.register_cpu(GpuResourceKind::Buffer, 128).unwrap();
    reg.allocate_gpu(buffer).unwrap();
    reg.mark_initialized(buffer).unwrap();
    reg.mark_submitted(buffer, epoch).unwrap();
    reg.request_retire(buffer).unwrap();
    let late = old.on_submitted_work_done(epoch, &mut reg);
    assert_eq!(late.resources_retired, 0);
    assert!(late.was_terminal_failure);
    assert!(
        delayed
            .on_submitted_work_done(epoch, &mut reg)
            .was_terminal_failure
    );
    assert_eq!(
        (delayed.completed_frames(), delayed.failed_frames()),
        (0, 1)
    );
    assert_eq!(old.on_terminal_failure(&mut reg).resources_retired, 0);
    assert!(!reg.is_device_lost());
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 128);
    assert_eq!((old.completed_frames(), old.failed_frames()), (0, 1));
    assert_eq!(old.record_submit(), Err(CreditWindowError::TerminalFailure));
    let ack = replacement.on_submitted_work_done(fresh, &mut reg);
    assert_eq!((ack.resources_retired, ack.completed_frames_added), (1, 1));
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 0);
}

#[test]
fn t22a_5_two_frame_credit_window_high_water_mark_and_terminal_failure_cleanup() {
    let mut reg = GpuResourceRegistry::new(ThreePoolMemoryBudgets::new(1024, 4096, 8192));
    let mut tracker = SubmissionEpochTracker::new(2, true);

    let b1 = reg.register_cpu(GpuResourceKind::Buffer, 256).unwrap();
    let b2 = reg.register_cpu(GpuResourceKind::Buffer, 256).unwrap();
    reg.allocate_gpu(b1).unwrap();
    reg.mark_initialized(b1).unwrap();
    reg.allocate_gpu(b2).unwrap();
    reg.mark_initialized(b2).unwrap();

    // Frame 1 and Frame 2 fill the 2-frame credit window (no self-await!).
    let e1 = tracker.record_submit().unwrap();
    reg.mark_submitted(b1, e1).unwrap();
    reg.request_retire(b1).unwrap();
    tracker.queue_resource_retirement(e1, b1);

    let e2 = tracker.record_submit().unwrap();
    reg.mark_submitted(b2, e2).unwrap();
    reg.request_retire(b2).unwrap();
    tracker.queue_resource_retirement(e2, b2);

    assert_eq!(tracker.in_flight_count(), 2);
    assert_eq!(tracker.available_credits(), 0);
    // Frame 3 blocked cleanly by 2-frame credit window backpressure!
    assert_eq!(
        tracker.record_submit(),
        Err(CreditWindowError::WindowFull {
            max_in_flight: 2,
            oldest_pending_epoch: e1,
        })
    );

    // High-water-mark ack at epoch 2 retires BOTH epochs 1 and 2 together!
    let ack = tracker.on_submitted_work_done(e2, &mut reg);
    assert_eq!(ack.credits_released, 2);
    assert_eq!(ack.resources_retired, 2);
    assert_eq!(ack.completed_frames_added, 2);
    assert!(!ack.was_terminal_failure);
    assert_eq!(tracker.completed_frames(), 2);
    assert_eq!(tracker.in_flight_count(), 0);
    assert_eq!(reg.budgets().gpu_allocation_used_bytes, 0);

    // Terminal failure / device loss: releases credits & retires resources, adds ZERO completed frames!
    let b3 = reg.register_cpu(GpuResourceKind::Buffer, 512).unwrap();
    reg.allocate_gpu(b3).unwrap();
    reg.mark_initialized(b3).unwrap();
    let e3 = tracker.record_submit().unwrap();
    reg.mark_submitted(b3, e3).unwrap();
    let term = tracker.on_terminal_failure(&mut reg);
    assert!(term.was_terminal_failure);
    assert_eq!(term.credits_released, 1);
    assert_eq!(term.resources_retired, 1);
    assert_eq!(
        term.completed_frames_added, 0,
        "lost frame MUST NOT count as completed"
    );
    assert_eq!(tracker.completed_frames(), 2);
    assert_eq!(tracker.failed_frames(), 1);
    assert_eq!(tracker.available_credits(), 2);
}

// ============================================================================
// F3D-08.1, 08.2, 08.4: Buckets, upload merging, instancing legality, bundle cache & state reset
// ============================================================================

#[test]
fn t08_1_and_2_buckets_cost_guided_range_merging_and_instancing_legality() {
    let opaque_key = DrawBucketKey {
        ordering_class: OrderingClass::Opaque { render_order: 0 },
        pipeline_hash: 100,
        vertex_layout_hash: 200,
        binding_strategy: BindingStrategy::StorageTable,
    };
    let transp_key = DrawBucketKey {
        ordering_class: OrderingClass::TransparentBackToFront { render_order: 0 },
        pipeline_hash: 101,
        vertex_layout_hash: 200,
        binding_strategy: BindingStrategy::PerDrawBindGroup,
    };

    let d1 = DrawItemSpec {
        object_id: 10,
        geometry_id: 1,
        material_id: 1,
        bucket_key: opaque_key,
        winding_sign: 1,
        has_render_callback: false,
        shader_reads_instance_id: false,
        source_order: 2,
    };
    let d2 = DrawItemSpec {
        object_id: 11,
        geometry_id: 1,
        material_id: 1,
        bucket_key: opaque_key,
        winding_sign: 1,
        has_render_callback: false,
        shader_reads_instance_id: false,
        source_order: 0,
    };
    let d_transp = DrawItemSpec {
        object_id: 12,
        geometry_id: 1,
        material_id: 2,
        bucket_key: transp_key,
        winding_sign: 1,
        has_render_callback: false,
        shader_reads_instance_id: false,
        source_order: 1,
    };

    let buckets = organize_draw_buckets(&[d_transp, d1, d2]);
    assert_eq!(buckets.len(), 2);
    assert_eq!(
        buckets[0].key, opaque_key,
        "opaque bucket precedes transparent"
    );
    assert_eq!(
        buckets[0]
            .items
            .iter()
            .map(|i| i.object_id)
            .collect::<Vec<_>>(),
        vec![11, 10],
        "source_order preserved inside bucket"
    );

    // Legal automatic instancing on matching opaque meshes without callbacks or mixed winding.
    assert_eq!(
        check_automatic_instancing_legality(&buckets[0].items),
        InstancingDecision::Grouped {
            geometry_id: 1,
            material_id: 1,
            winding_sign: 1,
            preserved_object_ids: vec![11, 10],
        }
    );

    // Refuses mixed winding determinant (-1 mirrored scale), render callbacks, gl_InstanceID, transparent!
    let mut mirrored = d2;
    mirrored.winding_sign = -1;
    assert!(matches!(
        check_automatic_instancing_legality(&[d1, mirrored]),
        InstancingDecision::Refused {
            reason: InstancingRefusalReason::MixedWindingDeterminant,
            ..
        }
    ));
    let mut with_cb = d2;
    with_cb.has_render_callback = true;
    assert!(matches!(
        check_automatic_instancing_legality(&[d1, with_cb]),
        InstancingDecision::Refused {
            reason: InstancingRefusalReason::PerObjectRenderCallback,
            ..
        }
    ));
    let mut reads_id = d2;
    reads_id.shader_reads_instance_id = true;
    assert!(matches!(
        check_automatic_instancing_legality(&[d1, reads_id]),
        InstancingDecision::Refused {
            reason: InstancingRefusalReason::ShaderReadsInstanceId,
            ..
        }
    ));

    // Cost-guided upload range merging: stride 48 B, call overhead 200 ns, copy 1 ns/byte.
    // Slots [0, 2] have 48 B gap (48 ns <= 200 ns) -> MERGE; slot 20 has 816 B gap (> 200 ns) -> SPLIT!
    let ranges = plan_cost_guided_upload_ranges(&[20, 2, 0], 48, 200.0, 1.0);
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0].byte_offset, 0);
    assert_eq!(ranges[0].byte_len, 144);
    assert_eq!(ranges[0].dirty_item_count, 2);
    assert_eq!(ranges[1].byte_offset, 20 * 48);
    assert_eq!(ranges[1].byte_len, 48);
}

#[test]
fn t08_4_render_bundle_cache_frame_ring_and_empty_bundle_pass_state_reset() {
    let mut cache = RenderBundleCache::new();
    let base_key = RenderBundleKey {
        device_generation: DeviceGeneration::INITIAL,
        ring_slot: 0,
        pipeline_hash: 42,
        color_formats: vec![1],
        depth_stencil_format: Some(2),
        sample_count: 1,
        bound_resource_ids: vec![10, 20],
        dynamic_offsets: vec![0],
        geometry_range: (0, 360),
        draw_count: 4000,
        external_texture_frame_token: None,
    };

    // Initial build -> Rebuilt; static reuse (buffer contents mutated in place) -> Reused!
    let r1 = cache.lookup_or_rebuild(7, base_key.clone(), true);
    let b0 = match r1 {
        BundleLookupOutcome::Rebuilt { bundle_id, .. } => bundle_id,
        other => panic!("expected initial rebuild, got {other:?}"),
    };
    assert_eq!(
        cache.lookup_or_rebuild(7, base_key.clone(), true),
        BundleLookupOutcome::Reused { bundle_id: b0 }
    );

    // Frame-ring slot 1 gets its own independent cached variant without evicting slot 0!
    let mut slot1 = base_key.clone();
    slot1.ring_slot = 1;
    slot1.dynamic_offsets = vec![256];
    let r_slot1 = cache.lookup_or_rebuild(7, slot1.clone(), true);
    assert!(matches!(r_slot1, BundleLookupOutcome::Rebuilt { .. }));
    assert_eq!(
        cache.lookup_or_rebuild(7, base_key.clone(), true),
        BundleLookupOutcome::Reused { bundle_id: b0 },
        "slot 0 variant stays cached while slot 1 is used"
    );

    // Changing recorded draw_count or dynamic offset on slot 0 MUST rebuild!
    let mut mutated_count = base_key.clone();
    mutated_count.draw_count = 4001;
    assert!(matches!(
        cache.lookup_or_rebuild(7, mutated_count, true),
        BundleLookupOutcome::Rebuilt { ref reason, .. } if reason == "draw_count_changed"
    ));

    // External video texture forces exclusion (§8.5).
    let mut video_key = base_key.clone();
    video_key.external_texture_frame_token = Some(99);
    assert!(matches!(
        cache.lookup_or_rebuild(7, video_key, true),
        BundleLookupOutcome::Excluded { .. }
    ));

    // AGENTS.md Core Invariant #2: executeBundles resets ALL cached render-pass state,
    // EVEN FOR AN EMPTY BUNDLE SEQUENCE (bundle_count == 0)!
    let mut pass_state = RenderPassStateCache::new();
    assert!(pass_state.bind_pipeline(42));
    assert!(
        !pass_state.bind_pipeline(42),
        "warm cache skips redundant setPipeline"
    );
    assert!(pass_state.bind_group(0, 100, &[0]));
    assert!(!pass_state.bind_group(0, 100, &[0]));
    assert!(pass_state.bind_vertex_buffer(0, 500));
    assert!(pass_state.bind_index_buffer(600));

    // Execute EMPTY bundle sequence!
    pass_state.on_execute_bundles(0);
    assert_eq!(pass_state.state_resets(), 1);
    // Every subsequent direct draw MUST re-emit pipeline, bind group, vertex & index buffers!
    assert!(
        pass_state.bind_pipeline(42),
        "pipeline cache MUST be cold after empty executeBundles"
    );
    assert!(
        pass_state.bind_group(0, 100, &[0]),
        "bind group cache MUST be cold after empty executeBundles"
    );
    assert!(pass_state.bind_vertex_buffer(0, 500));
    assert!(pass_state.bind_index_buffer(600));
}

#[test]
fn t22a_4_lifecycle_cancellation_matrix_covers_all_boundaries_and_rejects_leaks_or_stale_pub() {
    let scenarios = generate_lifecycle_matrix();
    assert_eq!(
        scenarios.len(),
        ALL_LIFECYCLE_BOUNDARIES.len() * ALL_LIFECYCLE_ACTIONS.len()
    );
    for &b in &ALL_LIFECYCLE_BOUNDARIES {
        for &a in &ALL_LIFECYCLE_ACTIONS {
            assert!(
                scenarios.iter().any(|s| s.boundary == b && s.action == a),
                "missing scenario ({b:?}, {a:?})"
            );
        }
    }

    let clean_outcomes: Vec<LifecycleScenarioOutcome> = scenarios
        .iter()
        .map(|s| LifecycleScenarioOutcome {
            id: s.id.clone(),
            boundary: s.boundary,
            action: s.action,
            terminal_state: s.expected_terminal_state.into(),
            leaked_resources: 0,
            stale_publications: 0,
            claimed_false_rollback: false,
            region_drained: true,
        })
        .collect();
    assert!(verify_lifecycle_matrix_outcomes(&clean_outcomes).is_ok());

    let mut bad = clean_outcomes;
    bad[0].leaked_resources = 1;
    bad[1].stale_publications = 1;
    bad[2].claimed_false_rollback = true;
    bad[3].region_drained = false;
    let errs = verify_lifecycle_matrix_outcomes(&bad).unwrap_err();
    assert_eq!(errs.len(), 4);
}
