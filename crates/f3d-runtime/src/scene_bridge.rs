//! Unified Rust/Wasm bridge connecting `f3d-scene` (SoA packed transforms & dirty
//! bitsets) with `f3d-gpu` (3-frame persistent staging ring enforcing Red-A / Blue-B
//! disjointness and backpressure) for the production `SpecializedWebGpu` path.
//!
//! Strictly `#![forbid(unsafe_code)]`. All Wasm exports return owned copy-out
//! `Vec<u8>` / `Vec<u32>` values so JS never holds a live borrow into Wasm linear
//! memory across host callbacks or memory growth (Plan §6.6).

use f3d_core::handle::{Handle, ObjectDomain};
use f3d_core::layout::DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT;
use f3d_core::ownership::{DataVersion, Epoch};
use f3d_gpu::StagingRing;
use f3d_math::{Quaternion, Sphere, Vector3};
use f3d_scene::{AffineDeltaRecord, SceneState};

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
use wasm_bindgen::prelude::*;

struct PendingStagingUpload {
    epoch: u64,
    byte_offset: u32,
    deltas: Vec<AffineDeltaRecord>,
}

/// Unified single-instance Rust scene & 3-frame staging ring coordinator.
pub struct SceneCoreBridge {
    scene: SceneState,
    handles: Vec<Handle<ObjectDomain>>,
    staging: StagingRing,
    active_frame_slot: Option<usize>,
    frame_epoch: u64,
    total_wasm_calls: u64,
    total_staging_bytes: u64,
    last_staging_offset: u64,
    last_staging_len: u64,
    last_dirty_slots: Vec<u32>,
    pending_upload: Option<PendingStagingUpload>,
    frame_transform_uploads: bool,
}

impl SceneCoreBridge {
    /// Creates a new bridge with `node_capacity` preallocated scene slots and a
    /// 3-frame persistent [`StagingRing`] of `staging_slot_bytes` bytes per frame.
    pub fn new(node_capacity: usize, staging_slot_bytes: u64) -> Result<Self, String> {
        if node_capacity > u32::MAX as usize || staging_slot_bytes > u32::MAX as u64 {
            return Err("scene or staging capacity exceeds the u32 host layout".to_string());
        }
        let staging = StagingRing::new(3, staging_slot_bytes).map_err(|e| e.to_string())?;
        Ok(Self {
            scene: SceneState::with_capacity(node_capacity),
            handles: Vec::with_capacity(node_capacity),
            staging,
            active_frame_slot: None,
            frame_epoch: 0,
            total_wasm_calls: 0,
            total_staging_bytes: 0,
            last_staging_offset: 0,
            last_staging_len: 0,
            last_dirty_slots: Vec::new(),
            pending_upload: None,
            frame_transform_uploads: false,
        })
    }

    /// Inserts a scene node (with optional parent index `< 0` for root), sets its
    /// initial TRS and local bounding sphere radius, and returns its dense handle index.
    #[allow(clippy::too_many_arguments)]
    pub fn add_node(
        &mut self,
        parent_idx: i32,
        tx: f64,
        ty: f64,
        tz: f64,
        rx: f64,
        ry: f64,
        rz: f64,
        rw: f64,
        sx: f64,
        sy: f64,
        sz: f64,
        local_radius: f64,
    ) -> Result<u32, String> {
        self.total_wasm_calls += 1;
        let idx = u32::try_from(self.handles.len())
            .map_err(|_| "scene handle index capacity exceeded".to_string())?;
        let parent = if parent_idx < 0 {
            None
        } else {
            let p = self
                .handles
                .get(parent_idx as usize)
                .copied()
                .ok_or_else(|| format!("invalid parent_idx {parent_idx}"))?;
            Some(p)
        };
        let handle = self.scene.insert_node(parent).map_err(|e| e.to_string())?;
        self.scene
            .set_trs(
                handle,
                Vector3::new(tx, ty, tz),
                Quaternion::new(rx, ry, rz, rw),
                Vector3::new(sx, sy, sz),
            )
            .map_err(|e| e.to_string())?;
        self.scene
            .set_local_bound(
                handle,
                Sphere::new(Vector3::new(0.0, 0.0, 0.0), local_radius),
            )
            .map_err(|e| e.to_string())?;
        self.handles.push(handle);
        Ok(idx)
    }

    /// Updates local TRS on node `idx` and marks only its subtree dirty.
    #[allow(clippy::too_many_arguments)]
    pub fn set_trs(
        &mut self,
        idx: u32,
        tx: f64,
        ty: f64,
        tz: f64,
        rx: f64,
        ry: f64,
        rz: f64,
        rw: f64,
        sx: f64,
        sy: f64,
        sz: f64,
    ) -> Result<(), String> {
        self.total_wasm_calls += 1;
        let handle = *self
            .handles
            .get(idx as usize)
            .ok_or_else(|| format!("invalid node idx {idx}"))?;
        self.scene
            .set_trs(
                handle,
                Vector3::new(tx, ty, tz),
                Quaternion::new(rx, ry, rz, rw),
                Vector3::new(sx, sy, sz),
            )
            .map_err(|e| e.to_string())
    }

    /// Updates a contiguous run of nodes in one call. Each row contains
    /// position xyz, quaternion xyzw and scale xyz in source precision.
    /// Validate the whole packet before mutating any node.
    pub fn set_trs_batch(&mut self, first: u32, values: &[f64]) -> Result<(), String> {
        self.total_wasm_calls += 1;
        let (rows, tail) = values.as_chunks::<10>();
        if !tail.is_empty() || !values.iter().all(|x| x.is_finite()) {
            return Err("expected ten finite TRS components per node".to_string());
        }
        let handles = self
            .handles
            .get(first as usize..)
            .and_then(|rest| rest.get(..rows.len()))
            .ok_or_else(|| "TRS batch exceeds live scene nodes".to_string())?;
        // The bridge only appends nodes. Each live handle uses the same
        // dirty propagation and upload history as the scalar setter.
        for (&handle, &[tx, ty, tz, rx, ry, rz, rw, sx, sy, sz]) in handles.iter().zip(rows) {
            self.scene
                .set_trs(
                    handle,
                    Vector3::new(tx, ty, tz),
                    Quaternion::new(rx, ry, rz, rw),
                    Vector3::new(sx, sy, sz),
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Acquires the next retired slot in the 3-frame staging ring for `epoch`.
    pub fn begin_frame(&mut self, epoch: u64) -> Result<u32, String> {
        self.total_wasm_calls += 1;
        let slot = self
            .staging
            .begin_frame(Epoch::new(epoch))
            .map_err(|e| e.to_string())?;
        self.active_frame_slot = Some(slot);
        self.frame_epoch = epoch;
        self.last_staging_offset = 0;
        self.last_staging_len = 0;
        self.last_dirty_slots.clear();
        self.frame_transform_uploads = false;
        Ok(slot as u32)
    }

    /// Propagates dirty transforms in `f3d-scene`, packs all dirty 48-byte
    /// `AffineRows` into ONE aligned disjoint `StagingRing` slice and returns
    /// owned copy-out bytes for ONE `queue.writeBuffer`. Repeated calls retry the
    /// same immutable capture until the host acknowledges or discards it.
    pub fn propagate_and_pack_staging(&mut self) -> Result<Vec<u8>, String> {
        self.total_wasm_calls += 1;
        if self.active_frame_slot.is_none() {
            return Err("no active staging frame; call begin_frame() first".to_string());
        }
        if let Some(pending) = &self.pending_upload {
            return Ok(SceneState::serialize_affine_deltas(&pending.deltas));
        }
        let _stats = self
            .scene
            .propagate_transforms()
            .map_err(|e| e.to_string())?;
        let deltas = self
            .scene
            .collect_dirty_affine_deltas()
            .map_err(|e| e.to_string())?;

        self.last_dirty_slots.clear();
        if deltas.is_empty() {
            self.last_staging_offset = 0;
            self.last_staging_len = 0;
            return Ok(Vec::new());
        }

        let bytes = SceneState::serialize_affine_deltas(&deltas);
        let slice = self
            .staging
            .allocate_write(
                bytes.len() as u64,
                DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT as u64,
                DataVersion::new(self.frame_epoch.max(1)),
            )
            .map_err(|e| e.to_string())?;

        self.last_staging_offset = slice.byte_offset;
        self.last_staging_len = slice.byte_len;
        self.total_staging_bytes += slice.byte_len;
        for d in &deltas {
            self.last_dirty_slots.push(d.slot);
        }
        self.pending_upload = Some(PendingStagingUpload {
            epoch: self.frame_epoch,
            byte_offset: slice.byte_offset as u32,
            deltas,
        });
        Ok(bytes)
    }

    fn validate_pending_upload(&self, epoch: u64, byte_offset: u32) -> Result<(), String> {
        let pending = self
            .pending_upload
            .as_ref()
            .ok_or_else(|| "no pending transform upload".to_string())?;
        if pending.epoch != epoch || pending.byte_offset != byte_offset {
            return Err("stale transform upload acknowledgement".to_string());
        }
        Ok(())
    }

    /// Acknowledges only the captured transform versions after the host has
    /// successfully staged their bytes. Cancel the frame if its destination
    /// copies are abandoned before submission.
    pub fn acknowledge_staging_upload(
        &mut self,
        epoch: u64,
        byte_offset: u32,
    ) -> Result<(), String> {
        self.total_wasm_calls += 1;
        self.validate_pending_upload(epoch, byte_offset)?;
        if let Some(pending) = self.pending_upload.take() {
            self.scene.acknowledge_gpu_upload(&pending.deltas);
            self.frame_transform_uploads = true;
        }
        Ok(())
    }

    /// Abandons an unacknowledged capture without advancing GPU visibility. Its
    /// range stays reserved for this frame; a later capture receives a new range.
    pub fn discard_staging_upload(&mut self, epoch: u64, byte_offset: u32) -> Result<(), String> {
        self.total_wasm_calls += 1;
        self.validate_pending_upload(epoch, byte_offset)?;
        self.pending_upload = None;
        self.last_staging_offset = 0;
        self.last_staging_len = 0;
        self.last_dirty_slots.clear();
        Ok(())
    }

    /// Requests a full transform snapshot for a new or invalidated persistent
    /// GPU table. An outstanding capture must first be acknowledged or discarded.
    pub fn invalidate_scene_uploads(&mut self) -> Result<(), String> {
        self.total_wasm_calls += 1;
        if self.pending_upload.is_some() {
            return Err("cannot invalidate scene uploads while a capture is pending".to_string());
        }
        self.scene.invalidate_gpu_uploads();
        Ok(())
    }

    /// Allocates a strictly disjoint 256-byte-aligned uniform upload slice inside
    /// the active staging frame (enforcing Red-A / Blue-B queue-ordering safety).
    /// Returns `[frame_slot, byte_offset, aligned_byte_len]`.
    pub fn stage_uniform_slice(&mut self, byte_len: u32, version: u64) -> Result<[u32; 3], String> {
        self.total_wasm_calls += 1;
        let slice = self
            .staging
            .allocate_write(
                byte_len as u64,
                DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT as u64,
                DataVersion::new(version.max(1)),
            )
            .map_err(|e| e.to_string())?;
        self.total_staging_bytes += slice.byte_len;
        Ok([
            slice.frame_slot as u32,
            slice.byte_offset as u32,
            slice.byte_len as u32,
        ])
    }

    /// Marks the active frame as submitted to the GPU queue, returning
    /// `[frame_slot, bytes_used_this_frame]`.
    pub fn finish_frame(&mut self) -> Result<[u32; 2], String> {
        self.total_wasm_calls += 1;
        if self.pending_upload.is_some() {
            return Err(
                "cannot submit a frame with an unacknowledged transform upload".to_string(),
            );
        }
        let (slot, used) = self.staging.finish_frame().map_err(|e| e.to_string())?;
        self.active_frame_slot = None;
        self.frame_transform_uploads = false;
        Ok([slot as u32, used as u32])
    }

    /// Abandons an unsubmitted frame after the host discards all of its command
    /// buffers. Transform copies that were acknowledged in this frame must be
    /// uploaded again; already submitted ring slots remain in flight.
    pub fn cancel_frame(&mut self) -> Result<[u32; 2], String> {
        self.total_wasm_calls += 1;
        let (slot, used) = self.staging.cancel_frame().map_err(|e| e.to_string())?;
        if self.frame_transform_uploads {
            self.scene.invalidate_gpu_uploads();
        }
        self.active_frame_slot = None;
        self.pending_upload = None;
        self.frame_transform_uploads = false;
        self.last_dirty_slots.clear();
        self.last_staging_offset = 0;
        self.last_staging_len = 0;
        Ok([slot as u32, used as u32])
    }

    /// Retires all staging slots whose submission epoch `<= completed_epoch`.
    pub fn retire_completed_epoch(&mut self, completed_epoch: u64) -> Result<u32, String> {
        self.total_wasm_calls += 1;
        self.staging
            .retire_completed_epoch(Epoch::new(completed_epoch))
            .map(|retired| retired as u32)
            .map_err(|e| e.to_string())
    }

    /// Returns the dense slot indices packed by the most recent `propagate_and_pack_staging`.
    #[must_use]
    pub fn last_dirty_slots(&self) -> Vec<u32> {
        self.last_dirty_slots.clone()
    }

    /// Returns `[active_slot_or_u32_max, byte_offset, byte_len, dirty_count]`.
    #[must_use]
    pub fn last_staging_meta(&self) -> [u32; 4] {
        [
            self.active_frame_slot.map_or(u32::MAX, |s| s as u32),
            self.last_staging_offset as u32,
            self.last_staging_len as u32,
            self.last_dirty_slots.len() as u32,
        ]
    }

    /// Returns `[live_nodes, last_dirty_count, in_flight_frames, wasm_calls, staging_bytes, ring_slots]`.
    #[must_use]
    pub fn stats_words(&self) -> [u32; 6] {
        [
            u32::try_from(self.scene.live_count()).unwrap_or(u32::MAX),
            u32::try_from(self.last_dirty_slots.len()).unwrap_or(u32::MAX),
            u32::try_from(self.staging.in_flight_count()).unwrap_or(u32::MAX),
            u32::try_from(self.total_wasm_calls).unwrap_or(u32::MAX),
            u32::try_from(self.total_staging_bytes).unwrap_or(u32::MAX),
            u32::try_from(self.staging.slot_count()).unwrap_or(u32::MAX),
        ]
    }
}

/// Query the post chain's two permitted scratch pairs at allocation time.
/// The caller owns the initialized application Wasm instance and GPU textures.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen]
pub fn f3d_visual_scratch_reuse(width: u32, height: u32) -> Result<u32, JsValue> {
    f3d_gpu::aliasing::visual_scratch_reuse(width, height)
        .map_err(|error| JsValue::from_str(&error.to_string()))
}

/// Per-renderer visual diagnostics. Source logical counters remain separate.
#[cfg(all(
    feature = "visual-telemetry",
    feature = "browser-app",
    target_arch = "wasm32"
))]
#[wasm_bindgen]
pub struct WasmVisualTelemetry(f3d_gpu::TelemetryRing<16>);

#[cfg(all(
    feature = "visual-telemetry",
    feature = "browser-app",
    target_arch = "wasm32"
))]
#[wasm_bindgen]
impl WasmVisualTelemetry {
    /// Use the feature negotiated on the device, not the adapter feature list.
    #[wasm_bindgen(constructor)]
    pub fn new(enabled: bool, quantization_us: Option<u32>) -> Self {
        Self(f3d_gpu::TelemetryRing::new(
            f3d_gpu::TelemetrySamplingMode::EveryFrame,
            f3d_gpu::GpuTimestampCapability {
                timestamp_query_enabled: enabled,
                quantization_us: quantization_us.filter(|_| enabled),
                developer_unquantized_flag: false,
            },
        ))
    }

    /// Commit one resolved sample. A measured zero survives quantization, while
    /// an unavailable timestamp returns no duration.
    pub fn record(&mut self, frame: u32, durations_ns: &[u64]) -> Option<u64> {
        self.0.begin_frame(
            u64::from(frame),
            f3d_core::manifest::FeatureRoute::GeneralWebGpu,
        );
        for &ns in durations_ns {
            self.0.record_gpu_timestamp_ns(ns);
        }
        match self.0.finish_frame()?.actual_gpu.gpu_timing {
            f3d_gpu::GpuTimingSample::Measured {
                pass_duration_ns, ..
            } => Some(pass_duration_ns),
            f3d_gpu::GpuTimingSample::Unavailable { .. } => None,
        }
    }
}

/// Browser `wasm-bindgen` wrapper over [`SceneCoreBridge`] for single-instance
/// `f3d_runtime_bg.wasm` execution.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen]
pub struct WasmSceneCoreBridge {
    inner: SceneCoreBridge,
}

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen]
impl WasmSceneCoreBridge {
    /// Creates a new browser Wasm scene + 3-frame staging ring bridge.
    #[wasm_bindgen(constructor)]
    pub fn new(
        node_capacity: u32,
        staging_slot_bytes: u32,
    ) -> Result<WasmSceneCoreBridge, JsValue> {
        let inner = SceneCoreBridge::new(node_capacity as usize, staging_slot_bytes as u64)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Self { inner })
    }

    /// Inserts a scene node with parent index (`< 0` for root) and initial TRS.
    #[allow(clippy::too_many_arguments)]
    pub fn add_node(
        &mut self,
        parent_idx: i32,
        tx: f64,
        ty: f64,
        tz: f64,
        rx: f64,
        ry: f64,
        rz: f64,
        rw: f64,
        sx: f64,
        sy: f64,
        sz: f64,
        local_radius: f64,
    ) -> Result<u32, JsValue> {
        self.inner
            .add_node(
                parent_idx,
                tx,
                ty,
                tz,
                rx,
                ry,
                rz,
                rw,
                sx,
                sy,
                sz,
                local_radius,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Updates local TRS for node `idx`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_trs(
        &mut self,
        idx: u32,
        tx: f64,
        ty: f64,
        tz: f64,
        rx: f64,
        ry: f64,
        rz: f64,
        rw: f64,
        sx: f64,
        sy: f64,
        sz: f64,
    ) -> Result<(), JsValue> {
        self.inner
            .set_trs(idx, tx, ty, tz, rx, ry, rz, rw, sx, sy, sz)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Copies a dense run of local poses from one Float64Array.
    pub fn set_trs_batch(&mut self, first: u32, values: &[f64]) -> Result<(), JsValue> {
        self.inner
            .set_trs_batch(first, values)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Begins staging frame `epoch` and returns the acquired ring slot (`0..3`).
    pub fn begin_frame(&mut self, epoch: u64) -> Result<u32, JsValue> {
        self.inner
            .begin_frame(epoch)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Solves dirty transforms and returns owned copy-out 48-byte `AffineRows` staging bytes.
    pub fn propagate_and_pack_staging(&mut self) -> Result<Vec<u8>, JsValue> {
        self.inner
            .propagate_and_pack_staging()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Accepts the captured upload after successful host staging and copy encoding.
    pub fn acknowledge_staging_upload(
        &mut self,
        epoch: u64,
        byte_offset: u32,
    ) -> Result<(), JsValue> {
        self.inner
            .acknowledge_staging_upload(epoch, byte_offset)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Discards an unacknowledged upload so its dirty transforms can be recaptured.
    pub fn discard_staging_upload(&mut self, epoch: u64, byte_offset: u32) -> Result<(), JsValue> {
        self.inner
            .discard_staging_upload(epoch, byte_offset)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Requests a complete upload when persistent transform residency changes.
    pub fn invalidate_scene_uploads(&mut self) -> Result<(), JsValue> {
        self.inner
            .invalidate_scene_uploads()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Allocates a strictly disjoint 256-byte-aligned uniform upload slice `[slot, offset, len]`.
    pub fn stage_uniform_slice(
        &mut self,
        byte_len: u32,
        version: u64,
    ) -> Result<Vec<u32>, JsValue> {
        self.inner
            .stage_uniform_slice(byte_len, version)
            .map(|a| a.to_vec())
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Finishes the active staging frame and returns `[slot, bytes_used]`.
    pub fn finish_frame(&mut self) -> Result<Vec<u32>, JsValue> {
        self.inner
            .finish_frame()
            .map(|a| a.to_vec())
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Cancels an unsubmitted frame after its encoded uses have been discarded.
    pub fn cancel_frame(&mut self) -> Result<Vec<u32>, JsValue> {
        self.inner
            .cancel_frame()
            .map(|a| a.to_vec())
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Retires all staging slots whose epoch `<= completed_epoch`.
    pub fn retire_completed_epoch(&mut self, completed_epoch: u64) -> Result<u32, JsValue> {
        self.inner
            .retire_completed_epoch(completed_epoch)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Returns dense slot indices packed by the most recent `propagate_and_pack_staging`.
    pub fn last_dirty_slots(&self) -> Vec<u32> {
        self.inner.last_dirty_slots()
    }

    /// Read motion after propagation, independently of upload acknowledgement.
    pub fn motion_affine_pairs(&self) -> Result<Vec<u8>, JsValue> {
        self.inner
            .scene
            .pack_moved_affines()
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Called only after submission of a main canvas frame using motion.
    pub fn snapshot_previous_transforms(&mut self) {
        self.inner.scene.snapshot_previous_transforms();
    }

    /// Returns `[active_slot, byte_offset, byte_len, dirty_count]`.
    pub fn last_staging_meta(&self) -> Vec<u32> {
        self.inner.last_staging_meta().to_vec()
    }

    /// Returns `[live_nodes, last_dirty_count, in_flight_frames, wasm_calls, staging_bytes, ring_slots]`.
    pub fn stats_words(&self) -> Vec<u32> {
        self.inner.stats_words().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_poses_match_scalar_updates_and_reject_partial_publication() {
        let mut batch = SceneCoreBridge::new(4, 4096).unwrap();
        let mut scalar = SceneCoreBridge::new(4, 4096).unwrap();
        for bridge in [&mut batch, &mut scalar] {
            for parent in [-1, 0, 1, -1] {
                bridge
                    .add_node(parent, 1., 2., 3., 0., 0., 0., 1., 1., 1., 1., 1.)
                    .unwrap();
            }
            bridge.begin_frame(1).unwrap();
            bridge.propagate_and_pack_staging().unwrap();
            bridge.acknowledge_staging_upload(1, 0).unwrap();
        }
        let rows = [
            4., 5., 6., 0., 0., 1., 0., -2., 1., 1., 7., 8., 9., 0., 1., 0., 0., 1., 2., 3.,
        ];
        let mut invalid = rows;
        invalid[19] = f64::NAN;
        assert!(batch.set_trs_batch(1, &invalid).is_err());
        assert!(batch.set_trs_batch(3, &rows).is_err());
        assert!(batch.set_trs_batch(1, &rows[..19]).is_err());
        batch.set_trs_batch(4, &[]).unwrap();
        assert!(batch.propagate_and_pack_staging().unwrap().is_empty());
        let calls = batch.stats_words()[3];
        batch.set_trs_batch(1, &rows).unwrap();
        assert_eq!(batch.stats_words()[3], calls + 1);
        scalar
            .set_trs(1, 4., 5., 6., 0., 0., 1., 0., -2., 1., 1.)
            .unwrap();
        scalar
            .set_trs(2, 7., 8., 9., 0., 1., 0., 0., 1., 2., 3.)
            .unwrap();
        assert_eq!(
            batch.propagate_and_pack_staging().unwrap(),
            scalar.propagate_and_pack_staging().unwrap()
        );
        assert_eq!(batch.last_dirty_slots(), &[1, 2]);
    }

    #[test]
    fn scene_core_bridge_propagates_hierarchy_and_packs_single_staging_slice() {
        let mut bridge = SceneCoreBridge::new(16, 4096).unwrap();
        let root = bridge
            .add_node(-1, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap();
        let child = bridge
            .add_node(
                root as i32,
                0.0,
                5.0,
                -2.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.5,
            )
            .unwrap();
        let static_node = bridge
            .add_node(-1, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap();
        assert_eq!((root, child, static_node), (0, 1, 2));

        // Frame 1: all 3 nodes dirty -> 3 * 48 = 144 bytes packed in ONE slice
        assert_eq!(bridge.begin_frame(1).unwrap(), 0);
        let bytes1 = bridge.propagate_and_pack_staging().unwrap();
        assert_eq!(bytes1.len(), 144);
        assert_eq!(bridge.last_dirty_slots(), vec![0, 1, 2]);
        // Verify child world translation is (10, 5, -2) in AffineRows row translations (f32 words 3, 7, 11)
        let child_off = 48;
        let tx = f32::from_le_bytes(bytes1[child_off + 12..child_off + 16].try_into().unwrap());
        let ty = f32::from_le_bytes(bytes1[child_off + 28..child_off + 32].try_into().unwrap());
        let tz = f32::from_le_bytes(bytes1[child_off + 44..child_off + 48].try_into().unwrap());
        assert!((tx - 10.0).abs() < 1e-5 && (ty - 5.0).abs() < 1e-5 && (tz - -2.0).abs() < 1e-5);
        bridge.acknowledge_staging_upload(1, 0).unwrap();
        assert_eq!(bridge.finish_frame().unwrap(), [0, 144]);

        // Frame 2: move ONLY root -> ONLY root + child dirty (static_node untouched = 96 bytes!)
        assert_eq!(bridge.begin_frame(2).unwrap(), 1);
        bridge
            .set_trs(root, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap();
        let bytes2 = bridge.propagate_and_pack_staging().unwrap();
        assert_eq!(bytes2.len(), 96);
        assert_eq!(bridge.last_dirty_slots(), vec![0, 1]);
        let tx2 = f32::from_le_bytes(bytes2[48 + 12..48 + 16].try_into().unwrap());
        assert!((tx2 - 20.0).abs() < 1e-5);
        bridge.acknowledge_staging_upload(2, 0).unwrap();
        bridge.finish_frame().unwrap();
    }

    #[test]
    fn scene_core_bridge_enforces_red_a_blue_b_disjoint_uniform_slices_and_backpressure() {
        let mut bridge = SceneCoreBridge::new(4, 2048).unwrap();
        assert_eq!(bridge.begin_frame(1).unwrap(), 0);
        let red_a = bridge.stage_uniform_slice(16, 1).unwrap();
        let blue_b = bridge.stage_uniform_slice(16, 2).unwrap();
        assert_eq!(red_a[0], blue_b[0], "same active frame slot");
        assert!(
            blue_b[1] >= red_a[1] + red_a[2] && blue_b[1] >= 256,
            "Red-A and Blue-B MUST receive strictly disjoint 256B-aligned slices: {red_a:?} vs {blue_b:?}"
        );
        bridge.finish_frame().unwrap();

        // Fill remaining 2 ring slots (epochs 2 and 3)
        assert_eq!(bridge.begin_frame(2).unwrap(), 1);
        bridge.finish_frame().unwrap();
        assert_eq!(bridge.begin_frame(3).unwrap(), 2);
        bridge.finish_frame().unwrap();

        // 4th frame before GPU retires epoch 1 MUST fail with RingFull backpressure
        assert!(bridge.begin_frame(4).is_err());
        assert_eq!(bridge.retire_completed_epoch(1).unwrap(), 1);
        assert_eq!(bridge.begin_frame(4).unwrap(), 0);
        bridge.finish_frame().unwrap();
    }

    fn translated_root(bridge: &mut SceneCoreBridge, x: f64) -> u32 {
        bridge
            .add_node(-1, x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap()
    }

    #[test]
    fn failed_upload_retries_the_same_capture_without_losing_later_mutations() {
        let mut bridge = SceneCoreBridge::new(4, 4096).unwrap();
        let node = translated_root(&mut bridge, 3.0);
        assert!(bridge.propagate_and_pack_staging().is_err());
        bridge.begin_frame(1).unwrap();
        let first = bridge.propagate_and_pack_staging().unwrap();
        let meta = bridge.last_staging_meta();
        assert_eq!(meta, [0, 0, 48, 1]);
        let handle = bridge.handles[node as usize];
        let (cpu, gpu) = bridge.scene.versions(handle).unwrap();
        assert!(cpu > gpu, "packing is not acknowledgement");
        assert!(bridge.finish_frame().is_err());
        assert!(bridge.begin_frame(2).is_err());
        bridge
            .set_trs(node, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap();
        assert_eq!(bridge.propagate_and_pack_staging().unwrap(), first);
        assert_eq!(bridge.last_staging_meta(), meta);
        assert!(bridge.acknowledge_staging_upload(2, 0).is_err());
        assert!(bridge.acknowledge_staging_upload(1, 256).is_err());
        bridge.acknowledge_staging_upload(1, 0).unwrap();
        let later = bridge.propagate_and_pack_staging().unwrap();
        assert_eq!(f32::from_le_bytes(later[12..16].try_into().unwrap()), 9.0);
        assert_eq!(bridge.last_staging_meta(), [0, 256, 48, 1]);
        assert!(bridge.acknowledge_staging_upload(1, 0).is_err());
        bridge.acknowledge_staging_upload(1, 256).unwrap();
        assert!(bridge.propagate_and_pack_staging().unwrap().is_empty());
        assert_eq!(bridge.finish_frame().unwrap(), [0, 304]);
    }

    #[test]
    fn discarded_upload_is_recaptured_in_a_disjoint_slice() {
        let mut bridge = SceneCoreBridge::new(4, 4096).unwrap();
        translated_root(&mut bridge, 2.0);
        bridge.begin_frame(1).unwrap();
        let first = bridge.propagate_and_pack_staging().unwrap();
        assert!(bridge.discard_staging_upload(2, 0).is_err());
        bridge.discard_staging_upload(1, 0).unwrap();
        assert_eq!(bridge.propagate_and_pack_staging().unwrap(), first);
        assert_eq!(bridge.last_staging_meta(), [0, 256, 48, 1]);
        bridge.acknowledge_staging_upload(1, 256).unwrap();
        bridge.finish_frame().unwrap();
        bridge.begin_frame(2).unwrap();
        assert!(bridge.propagate_and_pack_staging().unwrap().is_empty());
    }

    #[test]
    fn cancelled_command_buffers_restore_transform_uploads_without_retiring_submitted_slots() {
        let mut bridge = SceneCoreBridge::new(4, 4096).unwrap();
        translated_root(&mut bridge, 2.0);
        bridge.begin_frame(1).unwrap();
        let initial = bridge.propagate_and_pack_staging().unwrap();
        bridge.acknowledge_staging_upload(1, 0).unwrap();
        bridge.finish_frame().unwrap();

        bridge.begin_frame(2).unwrap();
        bridge
            .set_trs(0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap();
        let update = bridge.propagate_and_pack_staging().unwrap();
        assert_ne!(initial, update);
        bridge.acknowledge_staging_upload(2, 0).unwrap();
        assert_eq!(bridge.cancel_frame().unwrap(), [1, 48]);
        assert_eq!(bridge.stats_words()[2], 1);
        assert!(bridge.begin_frame(2).is_err());
        bridge.begin_frame(3).unwrap();
        assert_eq!(bridge.propagate_and_pack_staging().unwrap(), update);
        bridge.cancel_frame().unwrap();
        bridge.begin_frame(4).unwrap();
        assert_eq!(bridge.propagate_and_pack_staging().unwrap(), update);
        bridge.acknowledge_staging_upload(4, 0).unwrap();
        bridge.finish_frame().unwrap();
        assert_eq!(bridge.retire_completed_epoch(1).unwrap(), 1);
        assert_eq!(bridge.stats_words()[2], 1);
    }

    #[test]
    fn bridge_preserves_u64_epochs_and_rejects_truncated_host_layouts() {
        assert!(SceneCoreBridge::new(1, u32::MAX as u64 + 1).is_err());
        let mut bridge = SceneCoreBridge::new(1, 256).unwrap();
        let epoch = u32::MAX as u64 + 10;
        bridge.begin_frame(epoch).unwrap();
        bridge.stage_uniform_slice(16, epoch).unwrap();
        bridge.finish_frame().unwrap();
        assert!(bridge.retire_completed_epoch(epoch + 1).is_err());
        assert_eq!(bridge.retire_completed_epoch(epoch).unwrap(), 1);
        bridge.begin_frame(u64::MAX).unwrap();
        bridge.cancel_frame().unwrap();
        assert!(bridge.begin_frame(1).is_err());
    }

    #[test]
    fn invalidated_persistent_residency_reuploads_static_transforms() {
        let mut bridge = SceneCoreBridge::new(4, 1024).unwrap();
        translated_root(&mut bridge, 2.0);
        translated_root(&mut bridge, 7.0);
        bridge.begin_frame(1).unwrap();
        let initial = bridge.propagate_and_pack_staging().unwrap();
        assert!(bridge.invalidate_scene_uploads().is_err());
        bridge.acknowledge_staging_upload(1, 0).unwrap();
        bridge.finish_frame().unwrap();
        bridge.invalidate_scene_uploads().unwrap();
        bridge.begin_frame(2).unwrap();
        assert_eq!(bridge.propagate_and_pack_staging().unwrap(), initial);
        assert_eq!(bridge.last_dirty_slots(), vec![0, 1]);
    }
}
