//! Verification tests for `f3d_gpu::telemetry` (`F3D-07.7` / `2v8.7`):
//! - Separate F3D telemetry namespace (`f3d.telemetry.v1`) never conflated with
//!   upstream Three.js `renderer.info` logical counts.
//! - Exact synthetic frame counter validation & ring wrap-around.
//! - Honest GPU timestamp quantization / unavailability (never fabricated as 0).
//! - Bounded `EveryNFrames` sampling & compile-time feature gate verification.
//! - Zero heap allocation guarantee (`size_of`/`Copy` inline ring).

use f3d_core::manifest::FeatureRoute;
use f3d_gpu::{
    F3D_HOST_TELEMETRY_GLOBAL, F3D_TELEMETRY_NAMESPACE, FrameTelemetryEntry,
    GpuTimestampCapability, GpuTimestampUnavailableReason, GpuTimingSample,
    TelemetryMeasurementKind, TelemetryRing, TelemetrySamplingMode,
};

#[test]
fn telemetry_separates_logical_info_from_actual_gpu_work_and_validates_exact_counts() {
    assert_eq!(F3D_TELEMETRY_NAMESPACE, "f3d.telemetry.v1");
    assert_eq!(F3D_HOST_TELEMETRY_GLOBAL, "window.__f3d.telemetry");

    let mut ring: TelemetryRing<4> = TelemetryRing::new(
        TelemetrySamplingMode::EveryFrame,
        GpuTimestampCapability::chrome_quantized_100us(),
    );

    ring.begin_frame(1, FeatureRoute::SpecializedWebGpu);
    // Simulate 100 logical Three.js Mesh draws batched into 1 instanced WebGPU draw via 1 bundle.
    for _ in 0..100 {
        ring.record_source_logical_draw(12);
    }
    ring.record_source_logical_memory(1, 2);
    ring.record_cpu_timings(140_000, 12_000);
    ring.record_upload(4096);
    ring.record_upload(1024);
    ring.record_binding_change(2);
    ring.record_bundle_activity(true, true);
    ring.record_actual_draw();
    ring.record_compute_dispatch();
    ring.record_pipeline_creation();
    ring.observe_staging_bytes(8192);
    ring.observe_staging_bytes(2048); // peak stays 8192
    ring.record_gpu_timestamp_ns(120_000);
    ring.record_gpu_timestamp_ns(180_000);

    let committed = ring.finish_frame();
    if TelemetryRing::<4>::is_compiled_in() {
        let entry = committed.expect("frame recorded when telemetry feature is compiled in");
        assert_eq!(entry.namespace, F3D_TELEMETRY_NAMESPACE);
        assert_eq!(entry.frame_index, 1);
        assert_eq!(entry.route, FeatureRoute::SpecializedWebGpu);
        assert_eq!(
            entry.measurement_kind,
            TelemetryMeasurementKind::MeasuredRuntime
        );

        // Upstream renderer.info logical counts untouched & strictly separate:
        assert_eq!(entry.source_logical.logical_calls, 100);
        assert_eq!(entry.source_logical.logical_triangles, 1200);
        assert_eq!(entry.source_logical.memory_geometries, 1);
        assert_eq!(entry.source_logical.memory_textures, 2);

        // Actual new-backend GPU counters reflect real GPU commands, never 100:
        assert_eq!(entry.actual_gpu.actual_draw_calls, 1);
        assert_eq!(entry.actual_gpu.actual_compute_dispatches, 1);
        assert_eq!(entry.actual_gpu.upload_calls, 2);
        assert_eq!(entry.actual_gpu.upload_bytes, 5120);
        assert_eq!(entry.actual_gpu.binding_changes, 2);
        assert_eq!(entry.actual_gpu.bundle_rebuilds, 1);
        assert_eq!(entry.actual_gpu.bundle_executions, 1);
        assert_eq!(entry.actual_gpu.pipeline_creations, 1);
        assert_eq!(entry.actual_gpu.staging_bytes_peak, 8192);
        assert_eq!(entry.actual_gpu.cpu_prep_ns, 140_000);
        assert_eq!(entry.actual_gpu.bridge_encode_ns, 12_000);
        assert_eq!(
            entry.actual_gpu.gpu_timing,
            GpuTimingSample::Measured {
                pass_duration_ns: 300_000,
                measured_passes: 2,
                quantization_us: Some(100),
            }
        );
    } else {
        assert!(
            committed.is_none(),
            "telemetry must compile out to no-op when feature is disabled"
        );
        assert_eq!(ring.total_recorded(), 0);
    }
}

#[test]
fn unavailable_gpu_timestamps_are_never_fabricated_and_ring_wraps_boundedly() {
    let mut ring: TelemetryRing<3> = TelemetryRing::new(
        TelemetrySamplingMode::EveryFrame,
        GpuTimestampCapability::unsupported(),
    );

    for frame in 1..=5u64 {
        ring.begin_frame(frame, FeatureRoute::GeneralWebGpu);
        ring.record_actual_draw();
        // Attempt to record a timestamp on a device without timestamp-query: must stay Unavailable.
        ring.record_gpu_timestamp_ns(999_999);
        ring.finish_frame();
    }

    if TelemetryRing::<3>::is_compiled_in() {
        assert_eq!(ring.total_recorded(), 5);
        let retained: Vec<u64> = ring
            .iter_oldest_to_newest()
            .map(|e| e.frame_index)
            .collect();
        assert_eq!(retained, vec![3, 4, 5]);
        let latest = ring.latest().unwrap();
        assert_eq!(latest.frame_index, 5);
        assert_eq!(
            latest.actual_gpu.gpu_timing,
            GpuTimingSample::Unavailable {
                reason: GpuTimestampUnavailableReason::FeatureNotEnabled,
            }
        );
    } else {
        assert_eq!(ring.total_recorded(), 0);
        assert!(ring.latest().is_none());
    }
}

#[test]
fn production_sampling_mode_bounds_recorded_frames_and_entry_is_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<FrameTelemetryEntry>();

    let mut ring: TelemetryRing<8> = TelemetryRing::new(
        TelemetrySamplingMode::EveryNFrames(4),
        GpuTimestampCapability::unsupported(),
    );
    for frame in 0..12u64 {
        ring.begin_frame(frame, FeatureRoute::SpecializedWebGpu);
        ring.record_actual_draw();
        ring.finish_frame();
    }

    if TelemetryRing::<8>::is_compiled_in() {
        let frames: Vec<u64> = ring
            .iter_oldest_to_newest()
            .map(|e| e.frame_index)
            .collect();
        assert_eq!(frames, vec![0, 4, 8]);
    } else {
        assert_eq!(ring.total_recorded(), 0);
    }
}
