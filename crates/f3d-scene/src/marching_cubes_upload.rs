//! Rebuilt-geometry attribute history, GPU residency reuse, and exact r186
//! upload-range planning for `MarchingCubes` (`F3D-09.2` / `fb3.2`, Plan §5.8, §6.6, §15.2).
//!
//! Connects [`MarchingCubesKernel`] to [`AttributeHistory`] so per-frame H2
//! metaball rebuilds:
//! 1. Reuse existing GPU buffer residency across steady-state frames (`0` GPU
//!    allocations per frame), reallocating with a fresh array identity and
//!    `residency_generation` only when `init(resolution)` or `max_poly_count` changes.
//! 2. Honor exact Three.js r186 `needsUpdate` / `updateRanges` contracts:
//!    - Unmodified r186 `MarchingCubes.update()` sets `needsUpdate = true` with
//!      empty `updateRanges` ([`MarchingCubesUploadPolicy::UpstreamFullBuffer`]).
//!    - Source-declared `addUpdateRange(0, count * itemSize)` uploads strictly
//!      the active vertex prefix ([`MarchingCubesUploadPolicy::SourceActiveDrawRange`]).
//! 3. Never upload unrequested CPU edits early (if `cpu_version` advances without
//!    `request_upload()`, planned upload bytes remain `0`).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::attribute_history::{AttributeHistory, ReplicaUploadResult};
use crate::marching_cubes::{DrawRange, MarchingCubesKernel, MarchingCubesUpdateReport};

/// Controls how [`MarchingCubesUploadPlanner`] translates `MarchingCubes.update()`
/// dirty flags into `AttributeHistory` upload ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MarchingCubesUploadPolicy {
    /// Exact pinned r186 `MarchingCubes.js` behavior: `needsUpdate = true` with
    /// empty `updateRanges`, which causes Three.js's attribute uploader to upload
    /// the full backing buffer.
    UpstreamFullBuffer,
    /// Source-declared active draw-range upload (`addUpdateRange(0, count * itemSize)`),
    /// uploading only the active `[0..active_bytes)` prefix emitted by `update()`.
    SourceActiveDrawRange,
}

/// Per-frame upload & residency accounting produced by [`MarchingCubesUploadPlanner`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarchingCubesUploadFrame {
    /// Current GPU residency generation (constant across steady-state frames; bumps on `init`).
    pub residency_generation: u64,
    /// Geometry draw range emitted by the last `update()`.
    pub draw_range: DrawRange,
    /// Number of new GPU buffer allocations required on this frame (`0` in steady state).
    pub gpu_allocations_this_frame: u32,
    /// Cumulative GPU buffer allocations over the planner's lifetime.
    pub gpu_allocations_total: u64,
    /// Planned upload result for the `position` attribute.
    pub position: ReplicaUploadResult,
    /// Planned upload result for the `normal` attribute.
    pub normal: ReplicaUploadResult,
    /// Planned upload result for the `uv` attribute (when `enable_uvs`).
    pub uv: Option<ReplicaUploadResult>,
    /// Planned upload result for the `color` attribute (when `enable_colors`).
    pub color: Option<ReplicaUploadResult>,
    /// Total upload calls across all active attributes this frame.
    pub total_upload_calls: usize,
    /// Total bytes uploaded across all active attributes this frame.
    pub total_upload_bytes: usize,
}

fn f32_slice_to_le_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len().saturating_mul(4));
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Stateful H2 `MarchingCubes` kernel paired with per-attribute [`AttributeHistory`]
/// tracking and GPU residency reuse accounting (`F3D-09.2`).
#[derive(Clone, Debug)]
pub struct MarchingCubesUploadPlanner {
    kernel: MarchingCubesKernel,
    position_history: AttributeHistory,
    normal_history: AttributeHistory,
    uv_history: Option<AttributeHistory>,
    color_history: Option<AttributeHistory>,
    residency_generation: u64,
    replica_generations: BTreeMap<u32, u64>,
    gpu_allocations_total: u64,
    retain_shadow: bool,
}

impl MarchingCubesUploadPlanner {
    /// Constructs a planner with an initialized [`MarchingCubesKernel`] and matching
    /// per-attribute [`AttributeHistory`] stores.
    #[must_use]
    pub fn new(
        resolution: usize,
        enable_uvs: bool,
        enable_colors: bool,
        max_poly_count: usize,
        retain_shadow: bool,
    ) -> Self {
        let kernel =
            MarchingCubesKernel::new(resolution, enable_uvs, enable_colors, max_poly_count);
        let gen_id = 1u64;
        let position_history = AttributeHistory::new(
            f32_slice_to_le_bytes(kernel.position_array()),
            gen_id,
            4,
            retain_shadow,
        );
        let normal_history = AttributeHistory::new(
            f32_slice_to_le_bytes(kernel.normal_array()),
            gen_id,
            4,
            retain_shadow,
        );
        let uv_history = enable_uvs.then(|| {
            AttributeHistory::new(
                f32_slice_to_le_bytes(kernel.uv_array()),
                gen_id,
                4,
                retain_shadow,
            )
        });
        let color_history = enable_colors.then(|| {
            AttributeHistory::new(
                f32_slice_to_le_bytes(kernel.color_array()),
                gen_id,
                4,
                retain_shadow,
            )
        });

        Self {
            kernel,
            position_history,
            normal_history,
            uv_history,
            color_history,
            residency_generation: gen_id,
            replica_generations: BTreeMap::new(),
            gpu_allocations_total: 0,
            retain_shadow,
        }
    }

    /// Read-only access to the underlying [`MarchingCubesKernel`].
    #[must_use]
    pub const fn kernel(&self) -> &MarchingCubesKernel {
        &self.kernel
    }

    /// Mutable access to the underlying [`MarchingCubesKernel`] for `reset`, `add_ball`,
    /// `add_plane_*`, `set_cell`, `blur`, and `isolation` edits.
    pub fn kernel_mut(&mut self) -> &mut MarchingCubesKernel {
        &mut self.kernel
    }

    /// Reinitializes the kernel for a new grid resolution, bumping `residency_generation`
    /// and replacing backing attribute array identities (matching r186 `init(resolution)`).
    pub fn reinit(&mut self, resolution: usize) {
        self.kernel.init(resolution);
        self.residency_generation = self.residency_generation.saturating_add(1);
        let new_id = self.residency_generation;
        self.position_history
            .replace_backing_array(f32_slice_to_le_bytes(self.kernel.position_array()), new_id);
        self.normal_history
            .replace_backing_array(f32_slice_to_le_bytes(self.kernel.normal_array()), new_id);
        if let Some(ref mut uv) = self.uv_history {
            uv.replace_backing_array(f32_slice_to_le_bytes(self.kernel.uv_array()), new_id);
        }
        if let Some(ref mut col) = self.color_history {
            col.replace_backing_array(f32_slice_to_le_bytes(self.kernel.color_array()), new_id);
        }
    }

    /// Current GPU residency generation (`1` initially; increments only on [`Self::reinit`]).
    #[must_use]
    pub const fn residency_generation(&self) -> u64 {
        self.residency_generation
    }

    /// Cumulative GPU buffer allocations recorded across all planned frames.
    #[must_use]
    pub const fn gpu_allocations_total(&self) -> u64 {
        self.gpu_allocations_total
    }

    /// True if per-replica GPU-visible shadow bytes are retained for differential readback checks.
    #[must_use]
    pub const fn retains_shadow(&self) -> bool {
        self.retain_shadow
    }

    /// Read-only access to the `position` attribute history.
    #[must_use]
    pub const fn position_history(&self) -> &AttributeHistory {
        &self.position_history
    }

    /// Mutable access to the `position` attribute history (e.g., to test unrequested CPU edits).
    pub fn position_history_mut(&mut self) -> &mut AttributeHistory {
        &mut self.position_history
    }

    /// Read-only access to the `normal` attribute history.
    #[must_use]
    pub const fn normal_history(&self) -> &AttributeHistory {
        &self.normal_history
    }

    /// Read-only access to the `uv` attribute history (if `enable_uvs`).
    #[must_use]
    pub fn uv_history(&self) -> Option<&AttributeHistory> {
        self.uv_history.as_ref()
    }

    /// Read-only access to the `color` attribute history (if `enable_colors`).
    #[must_use]
    pub fn color_history(&self) -> Option<&AttributeHistory> {
        self.color_history.as_ref()
    }

    /// Executes `kernel.update(flat_shading)`, writes the updated CPU attribute slices
    /// into [`AttributeHistory`], applies the configured r186 upload request policy,
    /// and returns the kernel's [`MarchingCubesUpdateReport`].
    pub fn update_and_mark_requests(
        &mut self,
        flat_shading: bool,
        policy: MarchingCubesUploadPolicy,
    ) -> MarchingCubesUpdateReport {
        let report = self.kernel.update(flat_shading);

        let pos_active_bytes = f32_slice_to_le_bytes(self.kernel.active_positions());
        let norm_active_bytes = f32_slice_to_le_bytes(self.kernel.active_normals());
        self.position_history.mutate_cpu_bytes(0, &pos_active_bytes);
        self.normal_history.mutate_cpu_bytes(0, &norm_active_bytes);

        self.position_history.clear_update_ranges();
        self.normal_history.clear_update_ranges();
        let skip_empty_active = policy == MarchingCubesUploadPolicy::SourceActiveDrawRange
            && report.vertex_count == 0;
        if !skip_empty_active {
            if policy == MarchingCubesUploadPolicy::SourceActiveDrawRange {
                self.position_history
                    .add_update_range(0, pos_active_bytes.len());
                self.normal_history
                    .add_update_range(0, norm_active_bytes.len());
            }
            self.position_history.request_upload();
            self.normal_history.request_upload();
        }

        if let Some(ref mut uv_hist) = self.uv_history {
            let uv_active_bytes = f32_slice_to_le_bytes(self.kernel.active_uvs());
            uv_hist.mutate_cpu_bytes(0, &uv_active_bytes);
            uv_hist.clear_update_ranges();
            if !skip_empty_active {
                if policy == MarchingCubesUploadPolicy::SourceActiveDrawRange {
                    uv_hist.add_update_range(0, uv_active_bytes.len());
                }
                uv_hist.request_upload();
            }
        }

        if let Some(ref mut col_hist) = self.color_history {
            let col_active_bytes = f32_slice_to_le_bytes(self.kernel.active_colors());
            col_hist.mutate_cpu_bytes(0, &col_active_bytes);
            col_hist.clear_update_ranges();
            if !skip_empty_active {
                if policy == MarchingCubesUploadPolicy::SourceActiveDrawRange {
                    col_hist.add_update_range(0, col_active_bytes.len());
                }
                col_hist.request_upload();
            }
        }

        report
    }

    /// Plans and commits GPU uploads for `replica_id` based purely on the source-requested
    /// `AttributeHistory` state (never uploading unrequested CPU edits early).
    pub fn plan_replica_uploads(
        &mut self,
        replica_id: u32,
        merge_gap_threshold_bytes: usize,
    ) -> MarchingCubesUploadFrame {
        let mut active_attr_count = 2u32;
        if self.uv_history.is_some() {
            active_attr_count += 1;
        }
        if self.color_history.is_some() {
            active_attr_count += 1;
        }

        let replica_seen_gen = self
            .replica_generations
            .get(&replica_id)
            .copied()
            .unwrap_or(0);
        let gpu_allocations_this_frame = if replica_seen_gen != self.residency_generation {
            self.replica_generations
                .insert(replica_id, self.residency_generation);
            self.gpu_allocations_total = self
                .gpu_allocations_total
                .saturating_add(u64::from(active_attr_count));
            active_attr_count
        } else {
            0
        };

        let position = self
            .position_history
            .plan_and_commit_replica_upload(replica_id, merge_gap_threshold_bytes);
        let normal = self
            .normal_history
            .plan_and_commit_replica_upload(replica_id, merge_gap_threshold_bytes);
        let uv = self
            .uv_history
            .as_mut()
            .map(|h| h.plan_and_commit_replica_upload(replica_id, merge_gap_threshold_bytes));
        let color = self
            .color_history
            .as_mut()
            .map(|h| h.plan_and_commit_replica_upload(replica_id, merge_gap_threshold_bytes));

        let total_upload_calls = position.slices.len()
            + normal.slices.len()
            + uv.as_ref().map_or(0, |r| r.slices.len())
            + color.as_ref().map_or(0, |r| r.slices.len());
        let total_upload_bytes = position.total_uploaded_bytes
            + normal.total_uploaded_bytes
            + uv.as_ref().map_or(0, |r| r.total_uploaded_bytes)
            + color.as_ref().map_or(0, |r| r.total_uploaded_bytes);

        MarchingCubesUploadFrame {
            residency_generation: self.residency_generation,
            draw_range: self.kernel.draw_range(),
            gpu_allocations_this_frame,
            gpu_allocations_total: self.gpu_allocations_total,
            position,
            normal,
            uv,
            color,
            total_upload_calls,
            total_upload_bytes,
        }
    }
}
