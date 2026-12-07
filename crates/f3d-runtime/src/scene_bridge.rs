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
use f3d_scene::SceneState;

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
use wasm_bindgen::prelude::*;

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
}

impl SceneCoreBridge {
    /// Creates a new bridge with `node_capacity` preallocated scene slots and a
    /// 3-frame persistent [`StagingRing`] of `staging_slot_bytes` bytes per frame.
    pub fn new(node_capacity: usize, staging_slot_bytes: u64) -> Result<Self, String> {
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
            .set_local_bound(handle, Sphere::new(Vector3::new(0.0, 0.0, 0.0), local_radius))
            .map_err(|e| e.to_string())?;
        let idx = self.handles.len() as u32;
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
        Ok(slot as u32)
    }

    /// Propagates dirty transforms in `f3d-scene`, packs all dirty 48-byte
    /// `AffineRows` into ONE aligned disjoint `StagingRing` slice, acknowledges
    /// GPU enqueue, and returns owned copy-out bytes for ONE `queue.writeBuffer`.
    pub fn propagate_and_pack_staging(&mut self) -> Result<Vec<u8>, String> {
        self.total_wasm_calls += 1;
        let _stats = self.scene.propagate_transforms().map_err(|e| e.to_string())?;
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
        self.scene.acknowledge_gpu_upload(&deltas);
        Ok(bytes)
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
        let (slot, used) = self.staging.finish_frame().map_err(|e| e.to_string())?;
        self.active_frame_slot = None;
        Ok([slot as u32, used as u32])
    }

    /// Retires all staging slots whose submission epoch `<= completed_epoch`.
    pub fn retire_completed_epoch(&mut self, completed_epoch: u64) -> u32 {
        self.total_wasm_calls += 1;
        self.staging
            .retire_completed_epoch(Epoch::new(completed_epoch)) as u32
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

/// Browser `wasm-bindgen` wrapper over [`SceneCoreBridge`] for single-instance
/// `f3d_runtime_bg.wasm` execution.
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
pub struct WasmSceneCoreBridge {
    inner: SceneCoreBridge,
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen]
impl WasmSceneCoreBridge {
    /// Creates a new browser Wasm scene + 3-frame staging ring bridge.
    #[wasm_bindgen(constructor)]
    pub fn new(node_capacity: u32, staging_slot_bytes: u32) -> Result<WasmSceneCoreBridge, JsValue> {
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
            .add_node(parent_idx, tx, ty, tz, rx, ry, rz, rw, sx, sy, sz, local_radius)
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

    /// Begins staging frame `epoch` and returns the acquired ring slot (`0..3`).
    pub fn begin_frame(&mut self, epoch: u32) -> Result<u32, JsValue> {
        self.inner
            .begin_frame(epoch as u64)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Solves dirty transforms and returns owned copy-out 48-byte `AffineRows` staging bytes.
    pub fn propagate_and_pack_staging(&mut self) -> Result<Vec<u8>, JsValue> {
        self.inner
            .propagate_and_pack_staging()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Allocates a strictly disjoint 256-byte-aligned uniform upload slice `[slot, offset, len]`.
    pub fn stage_uniform_slice(&mut self, byte_len: u32, version: u32) -> Result<Vec<u32>, JsValue> {
        self.inner
            .stage_uniform_slice(byte_len, version as u64)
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

    /// Retires all staging slots whose epoch `<= completed_epoch`.
    pub fn retire_completed_epoch(&mut self, completed_epoch: u32) -> u32 {
        self.inner.retire_completed_epoch(completed_epoch as u64)
    }

    /// Returns dense slot indices packed by the most recent `propagate_and_pack_staging`.
    pub fn last_dirty_slots(&self) -> Vec<u32> {
        self.inner.last_dirty_slots()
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
    fn scene_core_bridge_propagates_hierarchy_and_packs_single_staging_slice() {
        let mut bridge = SceneCoreBridge::new(16, 4096).unwrap();
        let root = bridge
            .add_node(-1, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            .unwrap();
        let child = bridge
            .add_node(root as i32, 0.0, 5.0, -2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5)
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
        assert_eq!(bridge.retire_completed_epoch(1), 1);
        assert_eq!(bridge.begin_frame(4).unwrap(), 0);
        bridge.finish_frame().unwrap();
    }
}
