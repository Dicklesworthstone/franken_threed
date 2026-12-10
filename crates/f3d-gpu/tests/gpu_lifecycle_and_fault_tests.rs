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
    CancelBoundary, CreditWindowError, ErrorScopeFilter, ErrorScopeSerializer, GpuJob,
    GpuJobState, GpuResourceKind, GpuResourceRegistry, LossRecoveryClass, PipelineVariantCache,
    ResourceError, ResourceLifecycleState, SubmissionEpochTracker, ThreePoolMemoryBudgets,
    TransferDestinationKind, canonical_device_loss_state_table,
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
    assert_eq!(reg.budgets().cpu_wasm_used_bytes, 0, "three pools stay separate");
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
    assert!(!retired_immediately, "in-flight use must outlive public release");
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
        Err(ResourceError::BudgetExceeded { pool: "cpu_wasm", .. })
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
    cache.record_compilation_result(0xBAD, p3, 512, false).unwrap();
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
    assert!(j2.record_publish().is_err(), "stale publication must be refused");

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
    cache.record_compilation_result(42, old_tex, 512, true).unwrap();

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
    assert_eq!(term.completed_frames_added, 0, "lost frame MUST NOT count as completed");
    assert_eq!(tracker.completed_frames(), 2);
    assert_eq!(tracker.failed_frames(), 1);
    assert_eq!(tracker.available_credits(), 2);
}
