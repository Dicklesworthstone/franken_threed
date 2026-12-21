//! Verification tests for `f3d_scene::marching_cubes_upload` (`F3D-09.2` / `fb3.2`):
//! - Zero steady-state GPU allocations across repeated H2 frame rebuilds
//! - Fresh residency generation + reallocation on `reinit(new_resolution)`
//! - Exact r186 `UpstreamFullBuffer` vs source-declared `SourceActiveDrawRange` upload bytes
//! - GPU-visible shadow bytes match active emitted vertex bytes after every step
//! - Unrequested CPU edits (no `needsUpdate`) NEVER trigger early uploads

use f3d_scene::{MarchingCubesUploadPlanner, MarchingCubesUploadPolicy};

const REPLICA_WEBGPU: u32 = 1;

fn active_f32_to_le_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn steady_state_rebuilds_reuse_gpu_residency_and_reinit_reallocates() {
    let max_poly = 4_000usize;
    let mut planner = MarchingCubesUploadPlanner::new(24, true, true, max_poly, true);
    assert_eq!(planner.residency_generation(), 1);

    // Frame 1: initial residency allocation across 4 attributes (pos, norm, uv, color).
    planner.kernel_mut().reset();
    planner
        .kernel_mut()
        .add_ball(0.5, 0.5, 0.5, 1.0, 12.0, Some([1.0, 0.25, 0.0]));
    let rep1 =
        planner.update_and_mark_requests(false, MarchingCubesUploadPolicy::UpstreamFullBuffer);
    assert!(rep1.vertex_count > 0);

    let frame1 = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
    assert_eq!(frame1.residency_generation, 1);
    assert_eq!(frame1.gpu_allocations_this_frame, 4);
    assert_eq!(frame1.gpu_allocations_total, 4);
    // UpstreamFullBuffer uploads full backing arrays:
    // pos(max_poly*9*4) + norm(max_poly*9*4) + uv(max_poly*6*4) + color(max_poly*9*4)
    let full_expected = max_poly * (9 + 9 + 6 + 9) * 4;
    assert_eq!(frame1.total_upload_bytes, full_expected);
    assert_eq!(frame1.total_upload_calls, 4);

    // GPU shadow active prefix MUST equal kernel active emitted bytes bit-for-bit:
    let active_pos_bytes = active_f32_to_le_bytes(planner.kernel().active_positions());
    let gpu_pos_shadow = planner
        .position_history()
        .replica_gpu_shadow(REPLICA_WEBGPU)
        .expect("shadow retained");
    assert_eq!(
        &gpu_pos_shadow[..active_pos_bytes.len()],
        active_pos_bytes.as_slice()
    );

    // Frames 2..=6: steady-state rebuilds MUST allocate ZERO GPU buffers!
    for step in 2..=6u32 {
        planner.kernel_mut().reset();
        let x = 0.4 + 0.03 * f64::from(step);
        planner
            .kernel_mut()
            .add_ball(x, 0.5, 0.5, 0.9, 12.0, Some([0.2, 0.8, 0.4]));
        let rep = planner
            .update_and_mark_requests(false, MarchingCubesUploadPolicy::SourceActiveDrawRange);
        let plan = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
        assert_eq!(plan.residency_generation, 1);
        assert_eq!(plan.gpu_allocations_this_frame, 0);
        assert_eq!(plan.gpu_allocations_total, 4);
        assert_eq!(plan.draw_range.count, rep.vertex_count);

        // SourceActiveDrawRange uploads strictly active emitted bytes (significantly smaller than full buffer!).
        let active_expected = rep.vertex_count * (3 + 3 + 2 + 3) * 4;
        assert_eq!(plan.total_upload_bytes, active_expected);
        assert!(plan.total_upload_bytes < full_expected);

        let cur_pos_bytes = active_f32_to_le_bytes(planner.kernel().active_positions());
        let cur_shadow = planner
            .position_history()
            .replica_gpu_shadow(REPLICA_WEBGPU)
            .unwrap();
        assert_eq!(&cur_shadow[..cur_pos_bytes.len()], cur_pos_bytes.as_slice());
    }

    // Resolution change (`reinit`) MUST bump residency_generation and reallocate (4 new buffers):
    planner.reinit(28);
    assert_eq!(planner.residency_generation(), 2);
    planner.kernel_mut().reset();
    planner
        .kernel_mut()
        .add_ball(0.5, 0.5, 0.5, 1.0, 12.0, None);
    planner.update_and_mark_requests(false, MarchingCubesUploadPolicy::SourceActiveDrawRange);
    let after_reinit = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
    assert_eq!(after_reinit.residency_generation, 2);
    assert_eq!(after_reinit.gpu_allocations_this_frame, 4);
    assert_eq!(after_reinit.gpu_allocations_total, 8);
    // First upload of a new array identity uploads the full buffer per r186 contract:
    assert_eq!(after_reinit.total_upload_bytes, full_expected);
}

#[test]
fn unrequested_cpu_edits_are_never_uploaded_early() {
    let mut planner = MarchingCubesUploadPlanner::new(16, false, false, 1_000, true);
    planner.kernel_mut().reset();
    planner
        .kernel_mut()
        .add_ball(0.5, 0.5, 0.5, 0.9, 12.0, None);
    planner.update_and_mark_requests(false, MarchingCubesUploadPolicy::UpstreamFullBuffer);
    let f1 = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
    assert!(f1.total_upload_bytes > 0);
    let shadow_before = planner
        .position_history()
        .replica_gpu_shadow(REPLICA_WEBGPU)
        .unwrap()
        .to_vec();

    // Mutate CPU position bytes directly WITHOUT setting needsUpdate (`request_upload`):
    planner
        .position_history_mut()
        .mutate_cpu_bytes(0, &[0xAA, 0xBB, 0xCC, 0xDD]);
    let f2 = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
    assert_eq!(f2.gpu_allocations_this_frame, 0);
    assert_eq!(f2.total_upload_calls, 0);
    assert_eq!(f2.total_upload_bytes, 0);
    // GPU-visible shadow MUST remain untouched (stale edit was NOT leaked early!):
    assert_eq!(
        planner
            .position_history()
            .replica_gpu_shadow(REPLICA_WEBGPU)
            .unwrap(),
        shadow_before.as_slice()
    );
}

#[test]
fn per_replica_allocations_and_zero_vertex_active_range_avoid_full_upload_fallback() {
    const REPLICA_EXACT_GL: u32 = 2;
    let mut planner = MarchingCubesUploadPlanner::new(16, true, true, 500, true);
    planner.kernel_mut().reset();
    planner
        .kernel_mut()
        .add_ball(0.5, 0.5, 0.5, 1.0, 12.0, None);
    planner.update_and_mark_requests(false, MarchingCubesUploadPolicy::UpstreamFullBuffer);

    let r1 = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
    assert_eq!(r1.gpu_allocations_this_frame, 4);
    assert_eq!(r1.gpu_allocations_total, 4);

    // Second independent replica MUST also account for its own 4 initial GPU allocations:
    let r2 = planner.plan_replica_uploads(REPLICA_EXACT_GL, 256);
    assert_eq!(r2.gpu_allocations_this_frame, 4);
    assert_eq!(r2.gpu_allocations_total, 8);

    // Empty scalar field (vertex_count == 0) under SourceActiveDrawRange MUST upload 0 bytes
    // (NOT fall back to uploading the full preallocated buffer!).
    planner.kernel_mut().reset();
    let empty_rep =
        planner.update_and_mark_requests(false, MarchingCubesUploadPolicy::SourceActiveDrawRange);
    assert_eq!(empty_rep.vertex_count, 0);
    let empty_plan = planner.plan_replica_uploads(REPLICA_WEBGPU, 256);
    assert_eq!(empty_plan.gpu_allocations_this_frame, 0);
    assert_eq!(empty_plan.total_upload_calls, 0);
    assert_eq!(empty_plan.total_upload_bytes, 0);
}
