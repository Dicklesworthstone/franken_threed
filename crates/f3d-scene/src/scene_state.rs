//! Packed SoA scene transform graph with dirty-root bitsets and sparse GPU deltas.

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::handle::{Arena, Handle, ObjectDomain};
use f3d_core::layout::{AFFINE_ROWS_BYTES, AffineRows, LayoutError};
use f3d_core::ownership::DataVersion;
use f3d_math::{Frustum, Matrix4, Quaternion, Sphere, Vector3};

const VEC3_ZERO: Vector3 = Vector3::new(0.0, 0.0, 0.0);
const VEC3_ONE: Vector3 = Vector3::new(1.0, 1.0, 1.0);

// A repeated pose must preserve signed zero and NaN payloads. Compare before
// composition or f32 conversion, while every source component is still present.
fn same_components<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    a.map(f64::to_bits) == b.map(f64::to_bits)
}

/// Errors produced by [`SceneState`] operations.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneError {
    /// The supplied object handle is invalid or stale.
    InvalidHandle,
    /// Assigning a parent would create a cycle (including self-parenting).
    CycleDetected {
        /// Dense slot of the node involved in the cycle.
        slot: u32,
    },
    /// A transform could not be packed as an affine 3x4 GPU record.
    NonAffineTransform {
        /// Dense slot whose world matrix is non-affine.
        slot: u32,
        /// Underlying layout error.
        layout: LayoutError,
    },
    /// Scene node capacity exceeded `u32::MAX`.
    CapacityExceeded,
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => write!(f, "invalid or stale scene object handle"),
            Self::CycleDetected { slot } => write!(f, "hierarchy cycle detected at slot {slot}"),
            Self::NonAffineTransform { slot, layout } => {
                write!(f, "non-affine world transform at slot {slot}: {layout}")
            }
            Self::CapacityExceeded => write!(f, "scene object capacity exceeded"),
        }
    }
}

/// Statistics returned by [`SceneState::propagate_transforms`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PropagationStats {
    /// Number of nodes whose local TRS was recomposed into `local_matrices`.
    pub local_recomposed: usize,
    /// Number of nodes whose world matrix was recomputed.
    pub world_updated: usize,
    /// Number of nodes whose world bounding sphere was refitted.
    pub bounds_updated: usize,
    /// Total live nodes tracked in the scene.
    pub live_nodes: usize,
}

/// A single sparse dirty transform delta ready for GPU upload.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AffineDeltaRecord {
    /// Stable dense slot index in the scene storage buffer.
    pub slot: u32,
    /// Monotonic CPU content version for this slot.
    pub version: DataVersion,
    /// Packed 48-byte GPU affine transform record.
    pub affine: AffineRows,
}

/// Current + previous 48-byte affine transforms for a slot that moved since
/// the last [`SceneState::snapshot_previous_transforms`] boundary, driving
/// per-object screen-space motion vectors (TAA / SSGI / motion blur).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionAffineRecord {
    /// Stable dense slot index in the scene storage buffer.
    pub slot: u32,
    /// Monotonic CPU content version for this slot.
    pub version: DataVersion,
    /// Current-frame 48-byte GPU affine transform record.
    pub current: AffineRows,
    /// Previous-frame 48-byte GPU affine transform record.
    pub previous: AffineRows,
}

/// Packed Structure-of-Arrays (SoA) scene graph with bitset dirty tracking.
///
/// Separates CPU transform mutations (`local_dirty`, `world_dirty`, per-slot
/// [`DataVersion`]) from GPU upload visibility (`gpu_dirty`, `gpu_visible_versions`),
/// and tracks previous-frame world transforms plus static/dynamic shadow dirty state.
pub struct SceneState {
    handles: Arena<ObjectDomain, u32>,
    alive: Vec<bool>,
    free_slots: Vec<u32>,

    // Authored TRS in f64 (Three.js r186 semantics)
    positions: Vec<Vector3>,
    rotations: Vec<Quaternion>,
    scales: Vec<Vector3>,

    // Cached matrices & bounds
    local_matrices: Vec<Matrix4>,
    world_matrices: Vec<Matrix4>,
    prev_world_matrices: Vec<Matrix4>,
    has_prev_snapshot: Vec<bool>,
    local_bounds: Vec<Sphere>,
    world_bounds: Vec<Sphere>,

    // Hierarchy & visibility
    parents: Vec<Option<u32>>,
    visible: Vec<bool>,
    world_visible: Vec<bool>,

    // Dirty tracking bitsets (64 slots per u64 word)
    local_dirty: Vec<u64>,
    world_dirty: Vec<u64>,
    gpu_dirty: Vec<u64>,
    moved_since_snapshot: Vec<u64>,
    // Sparse index of touched words. Keep slot order for packed GPU records.
    motion_words: BTreeSet<usize>,
    static_nodes: Vec<u64>,
    static_shadow_dirty: bool,

    // Separate CPU vs GPU-visible versions (Core Invariant #3)
    cpu_versions: Vec<DataVersion>,
    gpu_visible_versions: Vec<DataVersion>,

    // Cached topological traversal order (parents strictly before children)
    topo_order: Vec<u32>,
    topo_dirty: bool,
    live_count: usize,
}

impl Default for SceneState {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneState {
    /// Creates an empty [`SceneState`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            handles: Arena::new(),
            alive: Vec::new(),
            free_slots: Vec::new(),
            positions: Vec::new(),
            rotations: Vec::new(),
            scales: Vec::new(),
            local_matrices: Vec::new(),
            world_matrices: Vec::new(),
            prev_world_matrices: Vec::new(),
            has_prev_snapshot: Vec::new(),
            local_bounds: Vec::new(),
            world_bounds: Vec::new(),
            parents: Vec::new(),
            visible: Vec::new(),
            world_visible: Vec::new(),
            local_dirty: Vec::new(),
            world_dirty: Vec::new(),
            gpu_dirty: Vec::new(),
            moved_since_snapshot: Vec::new(),
            motion_words: BTreeSet::new(),
            static_nodes: Vec::new(),
            static_shadow_dirty: true,
            cpu_versions: Vec::new(),
            gpu_visible_versions: Vec::new(),
            topo_order: Vec::new(),
            topo_dirty: true,
            live_count: 0,
        }
    }

    /// Creates an empty [`SceneState`] with pre-allocated slot capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let words = capacity.div_ceil(64);
        Self {
            handles: Arena::new(),
            alive: Vec::with_capacity(capacity),
            free_slots: Vec::new(),
            positions: Vec::with_capacity(capacity),
            rotations: Vec::with_capacity(capacity),
            scales: Vec::with_capacity(capacity),
            local_matrices: Vec::with_capacity(capacity),
            world_matrices: Vec::with_capacity(capacity),
            prev_world_matrices: Vec::with_capacity(capacity),
            has_prev_snapshot: Vec::with_capacity(capacity),
            local_bounds: Vec::with_capacity(capacity),
            world_bounds: Vec::with_capacity(capacity),
            parents: Vec::with_capacity(capacity),
            visible: Vec::with_capacity(capacity),
            world_visible: Vec::with_capacity(capacity),
            local_dirty: Vec::with_capacity(words),
            world_dirty: Vec::with_capacity(words),
            gpu_dirty: Vec::with_capacity(words),
            moved_since_snapshot: Vec::with_capacity(words),
            motion_words: BTreeSet::new(),
            static_nodes: Vec::with_capacity(words),
            static_shadow_dirty: true,
            cpu_versions: Vec::with_capacity(capacity),
            gpu_visible_versions: Vec::with_capacity(capacity),
            topo_order: Vec::with_capacity(capacity),
            topo_dirty: true,
            live_count: 0,
        }
    }

    /// Number of currently live nodes in the scene.
    #[must_use]
    pub const fn live_count(&self) -> usize {
        self.live_count
    }

    /// Total dense slot table length (including retired slots).
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.alive.len()
    }

    /// Resolves a generational object handle into its dense slot index.
    pub fn slot_of(&self, handle: Handle<ObjectDomain>) -> Result<u32, SceneError> {
        self.handles
            .get(handle)
            .copied()
            .map_err(|_| SceneError::InvalidHandle)
    }

    /// Inserts a new root node with identity transform and unit bounding sphere.
    pub fn insert_node(
        &mut self,
        parent: Option<Handle<ObjectDomain>>,
    ) -> Result<Handle<ObjectDomain>, SceneError> {
        let parent_slot = match parent {
            Some(h) => Some(self.slot_of(h)?),
            None => None,
        };

        let slot = if let Some(reused) = self.free_slots.pop() {
            let idx = reused as usize;
            self.alive[idx] = true;
            self.positions[idx] = VEC3_ZERO;
            self.rotations[idx] = Quaternion::identity();
            self.scales[idx] = VEC3_ONE;
            self.local_matrices[idx] = Matrix4::identity();
            self.world_matrices[idx] = Matrix4::identity();
            self.prev_world_matrices[idx] = Matrix4::identity();
            self.has_prev_snapshot[idx] = false;
            self.local_bounds[idx] = Sphere::new(VEC3_ZERO, 0.0);
            self.world_bounds[idx] = Sphere::new(VEC3_ZERO, 0.0);
            self.parents[idx] = parent_slot;
            self.visible[idx] = true;
            self.world_visible[idx] = true;
            self.cpu_versions[idx] = DataVersion::INITIAL;
            self.gpu_visible_versions[idx] = DataVersion::INITIAL;
            clear_bit(&mut self.moved_since_snapshot, idx);
            clear_bit(&mut self.static_nodes, idx);
            reused
        } else {
            let idx = self.alive.len();
            if idx >= u32::MAX as usize {
                return Err(SceneError::CapacityExceeded);
            }
            self.alive.push(true);
            self.positions.push(VEC3_ZERO);
            self.rotations.push(Quaternion::identity());
            self.scales.push(VEC3_ONE);
            self.local_matrices.push(Matrix4::identity());
            self.world_matrices.push(Matrix4::identity());
            self.prev_world_matrices.push(Matrix4::identity());
            self.has_prev_snapshot.push(false);
            self.local_bounds.push(Sphere::new(VEC3_ZERO, 0.0));
            self.world_bounds.push(Sphere::new(VEC3_ZERO, 0.0));
            self.parents.push(parent_slot);
            self.visible.push(true);
            self.world_visible.push(true);
            self.cpu_versions.push(DataVersion::INITIAL);
            self.gpu_visible_versions.push(DataVersion::INITIAL);
            let required_words = (idx + 1).div_ceil(64);
            if self.local_dirty.len() < required_words {
                self.local_dirty.resize(required_words, 0);
                self.world_dirty.resize(required_words, 0);
                self.gpu_dirty.resize(required_words, 0);
                self.moved_since_snapshot.resize(required_words, 0);
                self.static_nodes.resize(required_words, 0);
            }
            idx as u32
        };

        let handle = self
            .handles
            .insert(slot)
            .map_err(|_| SceneError::CapacityExceeded)?;
        set_bit(&mut self.local_dirty, slot as usize);
        set_bit(&mut self.world_dirty, slot as usize);
        set_bit(&mut self.gpu_dirty, slot as usize);
        self.topo_dirty = true;
        self.live_count += 1;
        Ok(handle)
    }

    /// Removes a node; any direct children are detached to root and marked dirty.
    pub fn remove_node(&mut self, handle: Handle<ObjectDomain>) -> Result<(), SceneError> {
        let slot = self
            .handles
            .remove(handle)
            .map_err(|_| SceneError::InvalidHandle)?;
        let idx = slot as usize;
        let was_static = test_bit(&self.static_nodes, idx);
        self.alive[idx] = false;
        self.has_prev_snapshot[idx] = false;
        self.parents[idx] = None;
        clear_bit(&mut self.local_dirty, idx);
        clear_bit(&mut self.world_dirty, idx);
        clear_bit(&mut self.gpu_dirty, idx);
        clear_bit(&mut self.moved_since_snapshot, idx);
        clear_bit(&mut self.static_nodes, idx);
        if was_static {
            self.static_shadow_dirty = true;
        }
        self.free_slots.push(slot);
        self.live_count -= 1;

        for child_idx in 0..self.parents.len() {
            if self.alive[child_idx] && self.parents[child_idx] == Some(slot) {
                self.parents[child_idx] = None;
                set_bit(&mut self.world_dirty, child_idx);
            }
        }
        self.topo_dirty = true;
        Ok(())
    }

    /// Reparents `child` under `new_parent`, rejecting cycles immediately.
    pub fn set_parent(
        &mut self,
        child: Handle<ObjectDomain>,
        new_parent: Option<Handle<ObjectDomain>>,
    ) -> Result<(), SceneError> {
        let child_slot = self.slot_of(child)?;
        let parent_slot = match new_parent {
            Some(h) => Some(self.slot_of(h)?),
            None => None,
        };

        if let Some(mut cursor) = parent_slot {
            loop {
                if cursor == child_slot {
                    return Err(SceneError::CycleDetected { slot: child_slot });
                }
                match self.parents[cursor as usize] {
                    Some(next) => cursor = next,
                    None => break,
                }
            }
        }

        if self.parents[child_slot as usize] != parent_slot {
            self.parents[child_slot as usize] = parent_slot;
            set_bit(&mut self.world_dirty, child_slot as usize);
            self.topo_dirty = true;
        }
        Ok(())
    }

    /// Marks the subtree dirty when the local position changes.
    pub fn set_position(
        &mut self,
        handle: Handle<ObjectDomain>,
        position: Vector3,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        if same_components(self.positions[slot].to_array(), position.to_array()) {
            return Ok(());
        }
        self.positions[slot] = position;
        set_bit(&mut self.local_dirty, slot);
        Ok(())
    }

    /// Marks the subtree dirty when the local quaternion changes.
    pub fn set_rotation(
        &mut self,
        handle: Handle<ObjectDomain>,
        rotation: Quaternion,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        if same_components(self.rotations[slot].to_array(), rotation.to_array()) {
            return Ok(());
        }
        self.rotations[slot] = rotation;
        set_bit(&mut self.local_dirty, slot);
        Ok(())
    }

    /// Marks the subtree dirty when the local scale changes.
    pub fn set_scale(
        &mut self,
        handle: Handle<ObjectDomain>,
        scale: Vector3,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        if same_components(self.scales[slot].to_array(), scale.to_array()) {
            return Ok(());
        }
        self.scales[slot] = scale;
        set_bit(&mut self.local_dirty, slot);
        Ok(())
    }

    /// Sets position, rotation, and scale atomically. Repeating a pose leaves
    /// pending propagation and unacknowledged GPU uploads intact.
    pub fn set_trs(
        &mut self,
        handle: Handle<ObjectDomain>,
        position: Vector3,
        rotation: Quaternion,
        scale: Vector3,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        if same_components(self.positions[slot].to_array(), position.to_array())
            && same_components(self.rotations[slot].to_array(), rotation.to_array())
            && same_components(self.scales[slot].to_array(), scale.to_array())
        {
            return Ok(());
        }
        self.positions[slot] = position;
        self.rotations[slot] = rotation;
        self.scales[slot] = scale;
        set_bit(&mut self.local_dirty, slot);
        Ok(())
    }

    /// Sets the node's local bounding sphere (in object space) and triggers world-bound refit.
    pub fn set_local_bound(
        &mut self,
        handle: Handle<ObjectDomain>,
        bound: Sphere,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        self.local_bounds[slot] = bound;
        set_bit(&mut self.world_dirty, slot);
        Ok(())
    }

    /// Sets a node's local visibility flag (inherited by descendants).
    pub fn set_visible(
        &mut self,
        handle: Handle<ObjectDomain>,
        visible: bool,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        if self.visible[slot] != visible {
            self.visible[slot] = visible;
            set_bit(&mut self.world_dirty, slot);
        }
        Ok(())
    }

    /// Reads the cached world matrix for `handle`.
    pub fn world_matrix(&self, handle: Handle<ObjectDomain>) -> Result<&Matrix4, SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok(&self.world_matrices[slot])
    }

    /// Reads the previous-frame world matrix captured at the last
    /// [`SceneState::snapshot_previous_transforms`] boundary (or the node's
    /// initial propagated world matrix on its first frame so spawns produce
    /// zero artificial motion vectors).
    pub fn prev_world_matrix(&self, handle: Handle<ObjectDomain>) -> Result<&Matrix4, SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok(&self.prev_world_matrices[slot])
    }

    /// Returns `true` if `handle`'s world matrix changed since the last
    /// [`SceneState::snapshot_previous_transforms`] call.
    pub fn has_moved_since_snapshot(
        &self,
        handle: Handle<ObjectDomain>,
    ) -> Result<bool, SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok(test_bit(&self.moved_since_snapshot, slot))
    }

    /// Snapshots current world matrices into `prev_world_matrices` at a frame
    /// boundary and clears `moved_since_snapshot`.
    pub fn snapshot_previous_transforms(&mut self) {
        // First propagation seeds new slots. Removal clears their bit before
        // reuse, so a snapshot cannot publish an unpropagated identity matrix.
        for index in core::mem::take(&mut self.motion_words) {
            let mut word = core::mem::take(&mut self.moved_since_snapshot[index]);
            while word != 0 {
                let slot = index * 64 + word.trailing_zeros() as usize;
                self.prev_world_matrices[slot] = self.world_matrices[slot];
                word &= word - 1;
            }
        }
    }

    /// Tags a node as static (eligible for cached static shadow cascades) or dynamic.
    /// Changing a node's static classification invalidates cached static shadows.
    pub fn set_static(
        &mut self,
        handle: Handle<ObjectDomain>,
        is_static: bool,
    ) -> Result<(), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        let currently = test_bit(&self.static_nodes, slot);
        if currently != is_static {
            if is_static {
                set_bit(&mut self.static_nodes, slot);
            } else {
                clear_bit(&mut self.static_nodes, slot);
            }
            self.static_shadow_dirty = true;
        }
        Ok(())
    }

    /// Returns `true` if `handle` is classified as a static node.
    pub fn is_static(&self, handle: Handle<ObjectDomain>) -> Result<bool, SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok(test_bit(&self.static_nodes, slot))
    }

    /// Returns `true` if any static shadow caster was inserted, removed, toggled,
    /// reparented, hidden/shown, or moved since [`SceneState::clear_static_shadow_dirty`].
    #[must_use]
    pub const fn any_static_shadow_dirty(&self) -> bool {
        self.static_shadow_dirty
    }

    /// Marks cached static shadow cascades as up-to-date.
    pub fn clear_static_shadow_dirty(&mut self) {
        self.static_shadow_dirty = false;
    }

    /// Returns `true` if any dynamic (non-static) node moved since the last
    /// [`SceneState::snapshot_previous_transforms`] boundary.
    #[must_use]
    pub fn any_dynamic_moved(&self) -> bool {
        self.motion_words
            .iter()
            .any(|&i| self.moved_since_snapshot[i] & !self.static_nodes[i] != 0)
    }

    /// Reads the cached world bounding sphere for `handle`.
    pub fn world_bound(&self, handle: Handle<ObjectDomain>) -> Result<&Sphere, SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok(&self.world_bounds[slot])
    }

    /// Reads whether `handle` is effectively visible after parent inheritance.
    pub fn is_world_visible(&self, handle: Handle<ObjectDomain>) -> Result<bool, SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok(self.world_visible[slot])
    }

    /// Returns `(cpu_version, gpu_visible_version)` for `handle`.
    pub fn versions(
        &self,
        handle: Handle<ObjectDomain>,
    ) -> Result<(DataVersion, DataVersion), SceneError> {
        let slot = self.slot_of(handle)? as usize;
        Ok((self.cpu_versions[slot], self.gpu_visible_versions[slot]))
    }

    /// Rebuilds the cached parent-before-child topological ordering using Kahn's algorithm.
    fn rebuild_topo_order(&mut self) -> Result<(), SceneError> {
        let n = self.alive.len();
        self.topo_order.clear();
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut indegree: Vec<u32> = vec![0; n];

        for slot in 0..n {
            if !self.alive[slot] {
                continue;
            }
            if let Some(p) = self.parents[slot] {
                if (p as usize) < n && self.alive[p as usize] {
                    children[p as usize].push(slot as u32);
                    indegree[slot] = 1;
                }
            }
        }

        let mut queue: Vec<u32> = Vec::with_capacity(self.live_count);
        for slot in 0..n {
            if self.alive[slot] && indegree[slot] == 0 {
                queue.push(slot as u32);
            }
        }

        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            self.topo_order.push(u);
            for &v in &children[u as usize] {
                indegree[v as usize] -= 1;
                if indegree[v as usize] == 0 {
                    queue.push(v);
                }
            }
        }

        if self.topo_order.len() != self.live_count {
            let offending = (0..n)
                .find(|&i| self.alive[i] && indegree[i] > 0)
                .unwrap_or(0) as u32;
            return Err(SceneError::CycleDetected { slot: offending });
        }

        self.topo_dirty = false;
        Ok(())
    }

    /// Propagates dirty local transforms and visibility through affected subtrees only.
    ///
    /// Untouched subtrees perform zero recompositions and zero matrix multiplications.
    pub fn propagate_transforms(&mut self) -> Result<PropagationStats, SceneError> {
        if self.topo_dirty {
            self.rebuild_topo_order()?;
        }

        let mut stats = PropagationStats {
            live_nodes: self.live_count,
            ..PropagationStats::default()
        };

        // Fast exit if no dirty bits are set anywhere.
        let any_dirty =
            self.local_dirty.iter().any(|&w| w != 0) || self.world_dirty.iter().any(|&w| w != 0);
        if !any_dirty {
            return Ok(stats);
        }

        // Track nodes updated during this propagation pass so descendants inherit dirty state.
        let mut propagated_dirty = vec![0u64; self.world_dirty.len()];

        for idx_pos in 0..self.topo_order.len() {
            let slot = self.topo_order[idx_pos] as usize;
            let is_local_dirty = test_bit(&self.local_dirty, slot);
            let mut is_world_dirty = test_bit(&self.world_dirty, slot);

            if let Some(parent_slot) = self.parents[slot] {
                if test_bit(&propagated_dirty, parent_slot as usize) {
                    is_world_dirty = true;
                }
            }

            if is_local_dirty {
                let mut local = Matrix4::identity();
                local.compose(
                    &self.positions[slot],
                    &self.rotations[slot],
                    &self.scales[slot],
                );
                self.local_matrices[slot] = local;
                clear_bit(&mut self.local_dirty, slot);
                is_world_dirty = true;
                stats.local_recomposed += 1;
            }

            if is_world_dirty {
                let (world_mat, world_vis) = match self.parents[slot] {
                    Some(p) => {
                        let p_idx = p as usize;
                        let mut mat = Matrix4::identity();
                        mat.multiply_matrices(
                            &self.world_matrices[p_idx],
                            &self.local_matrices[slot],
                        );
                        (mat, self.world_visible[p_idx] && self.visible[slot])
                    }
                    None => (self.local_matrices[slot], self.visible[slot]),
                };
                self.world_matrices[slot] = world_mat;
                self.world_visible[slot] = world_vis;
                self.world_bounds[slot] =
                    transform_bounding_sphere(&self.local_bounds[slot], &world_mat);

                if !self.has_prev_snapshot[slot] {
                    // First propagation for a freshly spawned node: match prev == curr
                    // so spawning does not create a spurious first-frame velocity jump.
                    self.prev_world_matrices[slot] = world_mat;
                    self.has_prev_snapshot[slot] = true;
                } else if !crate::hierarchy::same_bits(
                    &self.prev_world_matrices[slot],
                    &world_mat.elements,
                ) {
                    if self.moved_since_snapshot[slot / 64] == 0 {
                        self.motion_words.insert(slot / 64);
                    }
                    set_bit(&mut self.moved_since_snapshot, slot);
                } else {
                    // A visibility/bounds edit or a transform restored within
                    // the frame still needs propagation, but has zero velocity.
                    clear_bit(&mut self.moved_since_snapshot, slot);
                }
                if test_bit(&self.static_nodes, slot) {
                    self.static_shadow_dirty = true;
                }

                clear_bit(&mut self.world_dirty, slot);
                set_bit(&mut propagated_dirty, slot);
                set_bit(&mut self.gpu_dirty, slot);
                self.cpu_versions[slot] =
                    DataVersion::new(self.cpu_versions[slot].get().saturating_add(1));
                stats.world_updated += 1;
                stats.bounds_updated += 1;
            }
        }

        Ok(stats)
    }

    /// Collects sparse 48-byte [`AffineRows`] deltas for all slots whose `gpu_dirty` bit is set.
    ///
    /// Does **not** clear `gpu_dirty` or advance `gpu_visible_versions` until the caller
    /// explicitly invokes [`SceneState::acknowledge_gpu_upload`] after enqueueing the upload
    /// (preserving separation between CPU mutations and GPU-visible history).
    pub fn collect_dirty_affine_deltas(&self) -> Result<Vec<AffineDeltaRecord>, SceneError> {
        let mut deltas = Vec::new();
        for (word_idx, &word_val) in self.gpu_dirty.iter().enumerate() {
            let mut word = word_val;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let slot = word_idx * 64 + bit;
                if slot < self.alive.len() && self.alive[slot] {
                    let affine = self.world_matrices[slot]
                        .to_affine_rows()
                        .map_err(|layout| SceneError::NonAffineTransform {
                            slot: slot as u32,
                            layout,
                        })?;
                    deltas.push(AffineDeltaRecord {
                        slot: slot as u32,
                        version: self.cpu_versions[slot],
                        affine,
                    });
                }
                word &= word - 1;
            }
        }
        Ok(deltas)
    }

    /// Collects `(current, previous)` 48-byte [`AffineRows`] pairs for every live
    /// slot whose world transform changed since [`SceneState::snapshot_previous_transforms`].
    pub fn collect_moved_affine_pairs(&self) -> Result<Vec<MotionAffineRecord>, SceneError> {
        let mut records = Vec::new();
        for &word_idx in &self.motion_words {
            let mut word = self.moved_since_snapshot[word_idx];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let slot = word_idx * 64 + bit;
                if slot < self.alive.len() && self.alive[slot] {
                    let current = self.world_matrices[slot]
                        .to_affine_rows()
                        .map_err(|layout| SceneError::NonAffineTransform {
                            slot: slot as u32,
                            layout,
                        })?;
                    let previous =
                        self.prev_world_matrices[slot]
                            .to_affine_rows()
                            .map_err(|layout| SceneError::NonAffineTransform {
                                slot: slot as u32,
                                layout,
                            })?;
                    records.push(MotionAffineRecord {
                        slot: slot as u32,
                        version: self.cpu_versions[slot],
                        current,
                        previous,
                    });
                }
                word &= word - 1;
            }
        }
        Ok(records)
    }

    /// Two consecutive 48-byte AffineRows per slot, current then previous.
    /// The caller keeps the slot indices and versions in the same record order.
    pub fn serialize_motion_affine_pairs(pairs: &[MotionAffineRecord]) -> Vec<u8> {
        let stride = 2 * AFFINE_ROWS_BYTES;
        let mut out = vec![0; pairs.len() * stride];
        for (pair, bytes) in pairs.iter().zip(out.chunks_exact_mut(stride)) {
            let (current, previous) = bytes.split_at_mut(AFFINE_ROWS_BYTES);
            let _ = pair.current.write_to_slice(current);
            let _ = pair.previous.write_to_slice(previous);
        }
        out
    }

    /// A single host transfer, with the GPU-ready pairs first and one ordered
    /// little-endian u32 slot per pair at the end. Reading never advances history.
    pub fn pack_moved_affines(&self) -> Result<Vec<u8>, SceneError> {
        let pairs = self.collect_moved_affine_pairs()?;
        let mut bytes = Self::serialize_motion_affine_pairs(&pairs);
        bytes.reserve_exact(pairs.len() * 4);
        for pair in pairs {
            bytes.extend_from_slice(&pair.slot.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Serializes a slice of [`AffineDeltaRecord`] entries into tightly packed
    /// 48-byte-per-entry little-endian GPU bytes (zero `unsafe` pointer casts).
    pub fn serialize_affine_deltas(deltas: &[AffineDeltaRecord]) -> Vec<u8> {
        let mut out = vec![0u8; deltas.len() * AFFINE_ROWS_BYTES];
        for (i, delta) in deltas.iter().enumerate() {
            let base = i * AFFINE_ROWS_BYTES;
            let _ = delta
                .affine
                .write_to_slice(&mut out[base..base + AFFINE_ROWS_BYTES]);
        }
        out
    }

    /// Acknowledges that a batch of deltas was actually enqueued to the GPU,
    /// advancing `gpu_visible_versions` and clearing `gpu_dirty` ONLY for slots
    /// whose CPU version has not mutated further since the delta was captured.
    pub fn acknowledge_gpu_upload(&mut self, uploaded: &[AffineDeltaRecord]) {
        for record in uploaded {
            let slot = record.slot as usize;
            if slot < self.alive.len() && self.alive[slot] {
                self.gpu_visible_versions[slot] = record.version;
                if self.cpu_versions[slot] == record.version {
                    clear_bit(&mut self.gpu_dirty, slot);
                }
            }
        }
    }

    /// Requests fresh uploads of every live transform after an acknowledged
    /// staging batch is abandoned before its copies are submitted. CPU transform
    /// values and versions remain authoritative and are not recomputed here.
    pub fn invalidate_gpu_uploads(&mut self) {
        for slot in 0..self.alive.len() {
            if self.alive[slot] {
                set_bit(&mut self.gpu_dirty, slot);
            }
        }
    }

    /// Performs conservative frustum culling over all live, visible nodes using
    /// their refitted world bounding spheres.
    #[must_use]
    pub fn cull_visible_spheres(&self, frustum: &Frustum) -> Vec<u32> {
        let mut visible_slots = Vec::new();
        for slot in 0..self.alive.len() {
            if !self.alive[slot] || !self.world_visible[slot] {
                continue;
            }
            if frustum.intersects_sphere(&self.world_bounds[slot]) {
                visible_slots.push(slot as u32);
            }
        }
        visible_slots
    }
}

/// Transforms a local bounding sphere by a world `Matrix4` using Three.js r186's
/// `Sphere.applyMatrix4` maximum-scale-axis rule.
#[must_use]
fn transform_bounding_sphere(local: &Sphere, world: &Matrix4) -> Sphere {
    let mut out = *local;
    out.apply_matrix4(world);
    out
}

#[inline]
fn set_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn clear_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] &= !(1u64 << (idx & 63));
}

#[inline]
fn test_bit(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_poses_preserve_pending_edits_and_sparse_uploads() {
        let mut scene = SceneState::new();
        let root = scene.insert_node(None).unwrap();
        let child = scene.insert_node(Some(root)).unwrap();
        let other = scene.insert_node(None).unwrap();
        let q = Quaternion::identity();
        let pose = |s: &mut SceneState, node, p| s.set_trs(node, p, q, VEC3_ONE).unwrap();
        scene.set_static(other, true).unwrap();
        pose(&mut scene, root, VEC3_ZERO);
        assert_eq!(scene.propagate_transforms().unwrap().world_updated, 3);
        let initial = scene.collect_dirty_affine_deltas().unwrap();
        scene.acknowledge_gpu_upload(&initial);
        scene.clear_static_shadow_dirty();
        let versions = scene.versions(other).unwrap();
        scene.set_position(other, VEC3_ZERO).unwrap();
        scene.set_rotation(other, q).unwrap();
        scene.set_scale(other, VEC3_ONE).unwrap();
        pose(&mut scene, other, VEC3_ZERO);
        assert_eq!(scene.propagate_transforms().unwrap().local_recomposed, 0);
        assert!(!scene.any_static_shadow_dirty());
        assert!(scene.collect_dirty_affine_deltas().unwrap().is_empty());

        let moved = Vector3::new(-0.0, 0.0, 0.0);
        pose(&mut scene, root, moved);
        pose(&mut scene, root, moved);
        pose(&mut scene, child, VEC3_ZERO);
        let stats = scene.propagate_transforms().unwrap();
        assert_eq!((stats.local_recomposed, stats.world_updated), (1, 2));
        assert_eq!(scene.versions(other).unwrap(), versions);
        let pending = scene.collect_dirty_affine_deltas().unwrap();
        assert_eq!(pending.len(), 2);
        assert!(pending[0].affine.r0[3].is_sign_negative());
        pose(&mut scene, root, moved);
        assert_eq!(scene.propagate_transforms().unwrap().world_updated, 0);
        assert_eq!(scene.collect_dirty_affine_deltas().unwrap(), pending);
        scene.acknowledge_gpu_upload(&pending);
        scene.invalidate_gpu_uploads();
        pose(&mut scene, root, moved);
        assert_eq!(scene.collect_dirty_affine_deltas().unwrap().len(), 3);
        scene.remove_node(other).unwrap();
        scene.insert_node(None).unwrap();
        assert!(scene.set_trs(other, VEC3_ZERO, q, VEC3_ONE).is_err());
    }

    #[test]
    fn dirty_root_propagation_skips_untouched_subtrees() {
        let mut scene = SceneState::new();
        let root_a = scene.insert_node(None).unwrap();
        let child_a = scene.insert_node(Some(root_a)).unwrap();
        let root_b = scene.insert_node(None).unwrap();
        let child_b = scene.insert_node(Some(root_b)).unwrap();

        scene
            .set_position(root_a, Vector3::new(10.0, 0.0, 0.0))
            .unwrap();
        scene
            .set_position(child_a, Vector3::new(0.0, 5.0, 0.0))
            .unwrap();
        scene
            .set_position(root_b, Vector3::new(-4.0, 0.0, 0.0))
            .unwrap();
        scene
            .set_position(child_b, Vector3::new(0.0, 2.0, 0.0))
            .unwrap();

        let first = scene.propagate_transforms().unwrap();
        assert_eq!(first.world_updated, 4);
        assert_eq!(first.local_recomposed, 4);

        // Verify child_a world translation = (10, 5, 0)
        let wa = scene.world_matrix(child_a).unwrap();
        assert!((wa.elements[12] - 10.0).abs() < 1e-12);
        assert!((wa.elements[13] - 5.0).abs() < 1e-12);

        // Second propagation with zero edits does zero work.
        let idle = scene.propagate_transforms().unwrap();
        assert_eq!(idle.world_updated, 0);
        assert_eq!(idle.local_recomposed, 0);

        // Mutating ONLY root_a updates root_a + child_a (2 nodes), skipping root_b + child_b!
        scene
            .set_position(root_a, Vector3::new(25.0, 0.0, 0.0))
            .unwrap();
        let partial = scene.propagate_transforms().unwrap();
        assert_eq!(partial.local_recomposed, 1);
        assert_eq!(partial.world_updated, 2);

        let wa2 = scene.world_matrix(child_a).unwrap();
        assert!((wa2.elements[12] - 25.0).abs() < 1e-12);
        assert!((wa2.elements[13] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn cpu_mutation_and_gpu_visibility_remain_separated() {
        let mut scene = SceneState::new();
        let n = scene.insert_node(None).unwrap();
        scene.set_position(n, Vector3::new(1.0, 2.0, 3.0)).unwrap();
        scene.propagate_transforms().unwrap();

        let deltas = scene.collect_dirty_affine_deltas().unwrap();
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].affine.r0[3], 1.0);
        assert_eq!(deltas[0].affine.r1[3], 2.0);
        assert_eq!(deltas[0].affine.r2[3], 3.0);

        // Before acknowledgement, GPU-visible version still lags CPU version.
        let (cpu_v1, gpu_v1) = scene.versions(n).unwrap();
        assert!(cpu_v1 > gpu_v1);

        // Mutate again on CPU before acknowledging the earlier capture.
        scene.set_position(n, Vector3::new(9.0, 0.0, 0.0)).unwrap();
        scene.propagate_transforms().unwrap();

        // Acknowledging the old delta must NOT clear gpu_dirty because CPU moved ahead!
        scene.acknowledge_gpu_upload(&deltas);
        let deltas2 = scene.collect_dirty_affine_deltas().unwrap();
        assert_eq!(deltas2.len(), 1);
        assert_eq!(deltas2[0].affine.r0[3], 9.0);

        // Acknowledging the latest delta clears gpu_dirty.
        scene.acknowledge_gpu_upload(&deltas2);
        assert!(scene.collect_dirty_affine_deltas().unwrap().is_empty());
        let (cpu_v2, gpu_v2) = scene.versions(n).unwrap();
        assert_eq!(cpu_v2, gpu_v2);
    }

    #[test]
    fn reparenting_rejects_cycles() {
        let mut scene = SceneState::new();
        let a = scene.insert_node(None).unwrap();
        let b = scene.insert_node(Some(a)).unwrap();
        let c = scene.insert_node(Some(b)).unwrap();

        assert!(matches!(
            scene.set_parent(a, Some(c)),
            Err(SceneError::CycleDetected { .. })
        ));
        assert!(matches!(
            scene.set_parent(a, Some(a)),
            Err(SceneError::CycleDetected { .. })
        ));
    }

    #[test]
    fn world_bounds_scale_and_frustum_culling_work() {
        let mut scene = SceneState::new();
        let near_mesh = scene.insert_node(None).unwrap();
        let far_mesh = scene.insert_node(None).unwrap();

        scene
            .set_local_bound(near_mesh, Sphere::new(VEC3_ZERO, 1.0))
            .unwrap();
        scene
            .set_position(near_mesh, Vector3::new(0.0, 0.0, -5.0))
            .unwrap();
        scene
            .set_scale(near_mesh, Vector3::new(2.0, 3.0, 1.0))
            .unwrap();

        scene
            .set_local_bound(far_mesh, Sphere::new(VEC3_ZERO, 1.0))
            .unwrap();
        scene
            .set_position(far_mesh, Vector3::new(0.0, 0.0, 50.0))
            .unwrap(); // Behind camera

        scene.propagate_transforms().unwrap();

        let bound = scene.world_bound(near_mesh).unwrap();
        assert!((bound.radius - 3.0).abs() < 1e-12);
        assert!((bound.center.z - (-5.0)).abs() < 1e-12);

        // Perspective looking down -Z (near=0.1, far=100)
        let mut proj = Matrix4::identity();
        proj.make_perspective(
            -0.1,
            0.1,
            0.1,
            -0.1,
            0.1,
            100.0,
            f3d_math::CoordinateSystem::WebGPU,
            false,
        );
        let frustum =
            Frustum::from_projection_matrix(&proj, f3d_math::CoordinateSystem::WebGPU, false);
        let visible = scene.cull_visible_spheres(&frustum);
        assert_eq!(visible, vec![scene.slot_of(near_mesh).unwrap()]);
    }

    #[test]
    fn parent_visibility_hides_descendants() {
        let mut scene = SceneState::new();
        let root = scene.insert_node(None).unwrap();
        let child = scene.insert_node(Some(root)).unwrap();
        scene.propagate_transforms().unwrap();
        assert!(scene.is_world_visible(child).unwrap());

        scene.set_visible(root, false).unwrap();
        scene.propagate_transforms().unwrap();
        assert!(!scene.is_world_visible(root).unwrap());
        assert!(!scene.is_world_visible(child).unwrap());
    }

    #[test]
    fn motion_tracks_world_changes_across_sparse_words_and_slot_reuse() {
        let mut scene = SceneState::new();
        let nodes: Vec<_> = (0..130).map(|_| scene.insert_node(None).unwrap()).collect();
        let child = scene.insert_node(Some(nodes[0])).unwrap();
        scene.snapshot_previous_transforms();
        scene
            .set_position(nodes[0], Vector3::new(1.0, 0.0, 0.0))
            .unwrap();
        scene.propagate_transforms().unwrap();
        scene.set_visible(nodes[0], false).unwrap();
        scene
            .set_local_bound(nodes[65], Sphere::new(VEC3_ZERO, 1.0))
            .unwrap();
        scene.propagate_transforms().unwrap();
        assert!(scene.motion_words.is_empty());
        assert!(!scene.any_dynamic_moved());
        scene.set_position(nodes[129], VEC3_ONE).unwrap();
        scene.propagate_transforms().unwrap();
        scene
            .set_position(nodes[0], Vector3::new(3.0, 0.0, 0.0))
            .unwrap();
        scene.propagate_transforms().unwrap();
        assert_eq!(scene.motion_words.len(), 2);
        scene.remove_node(nodes[129]).unwrap();
        let fresh = scene.insert_node(None).unwrap();
        let pairs = scene.collect_moved_affine_pairs().unwrap();
        assert_eq!(pairs.iter().map(|p| p.slot).collect::<Vec<_>>(), [0, 130]);
        let bytes = SceneState::serialize_motion_affine_pairs(&pairs);
        assert_eq!(bytes.len(), 192);
        let packet = scene.pack_moved_affines().unwrap();
        assert_eq!(packet[..192], bytes);
        assert_eq!(packet[192..], [0, 0, 0, 0, 130, 0, 0, 0]);
        for base in [0, 96] {
            assert_eq!(bytes[base + 12..base + 16], 3.0f32.to_le_bytes());
            assert_eq!(bytes[base + 60..base + 64], 1.0f32.to_le_bytes());
        }
        scene.snapshot_previous_transforms();
        assert!(scene.motion_words.is_empty());
        assert_eq!(scene.prev_world_matrix(child).unwrap().elements[12], 3.0);
        scene.set_position(fresh, VEC3_ONE).unwrap();
        scene.propagate_transforms().unwrap();
        assert!(!scene.has_moved_since_snapshot(fresh).unwrap());
    }

    #[test]
    fn motion_history_snapshots_and_static_dynamic_shadow_dirty_tracking() {
        let mut scene = SceneState::new();
        let floor = scene.insert_node(None).unwrap();
        let mover = scene.insert_node(None).unwrap();

        scene.set_static(floor, true).unwrap();
        assert!(scene.is_static(floor).unwrap());
        assert!(!scene.is_static(mover).unwrap());
        assert!(scene.any_static_shadow_dirty());

        // First propagation: freshly spawned nodes must have prev == curr (no velocity spike)
        scene
            .set_position(floor, Vector3::new(0.0, -1.0, 0.0))
            .unwrap();
        scene
            .set_position(mover, Vector3::new(1.0, 2.0, 3.0))
            .unwrap();
        scene.propagate_transforms().unwrap();
        assert_eq!(
            scene.prev_world_matrix(mover).unwrap(),
            scene.world_matrix(mover).unwrap()
        );
        assert!(!scene.has_moved_since_snapshot(mover).unwrap());
        assert!(scene.collect_moved_affine_pairs().unwrap().is_empty());

        // Static shadow rendered & cleared
        scene.clear_static_shadow_dirty();
        assert!(!scene.any_static_shadow_dirty());

        // Frame 2: only dynamic mover translates -> static shadow cache stays CLEAN!
        scene.snapshot_previous_transforms();
        scene
            .set_position(mover, Vector3::new(4.0, 2.0, 3.0))
            .unwrap();
        scene.propagate_transforms().unwrap();
        assert!(!scene.any_static_shadow_dirty());
        assert!(scene.any_dynamic_moved());
        assert!(scene.has_moved_since_snapshot(mover).unwrap());
        assert!(!scene.has_moved_since_snapshot(floor).unwrap());
        assert!((scene.prev_world_matrix(mover).unwrap().elements[12] - 1.0).abs() < 1e-12);
        assert!((scene.world_matrix(mover).unwrap().elements[12] - 4.0).abs() < 1e-12);
        let pairs = scene.collect_moved_affine_pairs().unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].slot, scene.slot_of(mover).unwrap());

        // Frame 3: snapshot clears moved set when nothing moves
        scene.snapshot_previous_transforms();
        assert!(!scene.any_dynamic_moved());
        assert!(scene.collect_moved_affine_pairs().unwrap().is_empty());
        assert!((scene.prev_world_matrix(mover).unwrap().elements[12] - 4.0).abs() < 1e-12);

        // Mutating static floor invalidates static shadow cache immediately
        scene
            .set_position(floor, Vector3::new(0.0, -2.0, 0.0))
            .unwrap();
        scene.propagate_transforms().unwrap();
        assert!(scene.any_static_shadow_dirty());

        // Removing static node also invalidates static shadow cache and slot reuse resets flags
        scene.clear_static_shadow_dirty();
        scene.remove_node(floor).unwrap();
        assert!(scene.any_static_shadow_dirty());
        let recycled = scene.insert_node(None).unwrap();
        assert!(!scene.is_static(recycled).unwrap());
        assert!(!scene.has_moved_since_snapshot(recycled).unwrap());
    }
}
