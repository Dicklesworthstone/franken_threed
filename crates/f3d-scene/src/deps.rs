//! Semantic dependency graph and fine-grained category versioning (`F3D-06.3` / `roa.3`,
//! Plan §4.10, §6.2).
//!
//! Replaces per-frame rediscovery and live-state hashing with compact integer
//! generation counters, `O(dirty)` 64-bit word dirty bitsets, consumed-version
//! records for derived results, precomputed dependency closures for common update
//! classes, and explicit structural plan-rebuild events.
//!
//! ## Core Non-Invalidation Guarantees (Plan §4.10)
//! 1. A material color/uniform change (`MaterialUniformValues`) does NOT invalidate
//!    a mesh's world transform (`WorldTransform`) or geometry bounds (`GeometryBounds`).
//! 2. A camera state change (`CameraState`) does NOT trigger a static geometry upload
//!    (`GeometryContent`).
//! 3. A texture content update (`TextureContent`) does NOT recompile sampling code
//!    (`MaterialProgramIdentity`) when type/layout are unchanged.
//! 4. Quiet frames touch **zero** entities (`O(dirty) == 0`), proven by frame step counters.
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::vec;
use alloc::vec::Vec;

/// Independent semantic dependency categories tracked per entity (Plan §4.10 / `F3D-06.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DependencyKind {
    /// Local position/rotation/quaternion/scale or local matrix.
    LocalTransform = 0,
    /// Derived world transform matrix.
    WorldTransform = 1,
    /// Geometry attribute/index buffer content (distinct from upload requests per `06.6`).
    GeometryContent = 2,
    /// Local/world bounding box and bounding sphere.
    GeometryBounds = 3,
    /// Shader program / pipeline specialization identity (defines, layout, texture kind).
    MaterialProgramIdentity = 4,
    /// Material uniform values (color, roughness, metalness, emissive, opacity).
    MaterialUniformValues = 5,
    /// Texture pixel/image content with unchanged format/type/sampler layout.
    TextureContent = 6,
    /// Light parameters (color, intensity, direction, range, cone).
    LightParameters = 7,
    /// Shadow caster/receiver inputs (shadow camera, bias, caster bounds).
    ShadowInputs = 8,
    /// Active camera view/projection/viewport state.
    CameraState = 9,
    /// Render target attachment formats, sample counts, and pass topology.
    RenderTargetTopology = 10,
}

impl DependencyKind {
    /// Total number of distinct dependency categories.
    pub const COUNT: usize = 11;

    /// All categories in canonical index order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::LocalTransform,
        Self::WorldTransform,
        Self::GeometryContent,
        Self::GeometryBounds,
        Self::MaterialProgramIdentity,
        Self::MaterialUniformValues,
        Self::TextureContent,
        Self::LightParameters,
        Self::ShadowInputs,
        Self::CameraState,
        Self::RenderTargetTopology,
    ];

    /// Bitmask bit corresponding to this category (`1u16 << self as usize`).
    #[inline]
    #[must_use]
    pub const fn mask(self) -> u16 {
        1u16 << (self as usize)
    }
}

/// Categories of derived results maintained by the frame pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DerivedTarget {
    /// Derived world matrices (`WorldTransform`).
    WorldMatrices = 0,
    /// Derived world bounding volumes (`GeometryBounds`).
    WorldBounds = 1,
    /// Packed GPU geometry buffer uploads (`GeometryContent`).
    GeometryUploads = 2,
    /// Packed material/light/camera uniform blocks.
    PackedUniformBlocks = 3,
    /// Compiled shader programs / render pipelines.
    ShaderPipelines = 4,
    /// Persistent draw buckets & render bundles.
    DrawBuckets = 5,
    /// Shadow map passes & light-space culling.
    ShadowPasses = 6,
}

impl DerivedTarget {
    /// Total derived target categories.
    pub const COUNT: usize = 7;

    /// Bitmask bit for this derived target.
    #[inline]
    #[must_use]
    pub const fn mask(self) -> u8 {
        1u8 << (self as usize)
    }

    /// Exact set of [`DependencyKind`] bits that can legally invalidate this derived target.
    #[inline]
    #[must_use]
    pub const fn consumed_dependency_mask(self) -> u16 {
        match self {
            Self::WorldMatrices => DependencyKind::LocalTransform.mask(),
            Self::WorldBounds => {
                DependencyKind::WorldTransform.mask() | DependencyKind::GeometryBounds.mask()
            }
            Self::GeometryUploads => DependencyKind::GeometryContent.mask(),
            Self::PackedUniformBlocks => {
                DependencyKind::WorldTransform.mask()
                    | DependencyKind::MaterialUniformValues.mask()
                    | DependencyKind::LightParameters.mask()
                    | DependencyKind::CameraState.mask()
            }
            Self::ShaderPipelines => {
                DependencyKind::MaterialProgramIdentity.mask()
                    | DependencyKind::RenderTargetTopology.mask()
            }
            Self::DrawBuckets => {
                DependencyKind::MaterialProgramIdentity.mask()
                    | DependencyKind::RenderTargetTopology.mask()
                    | DependencyKind::GeometryContent.mask()
            }
            Self::ShadowPasses => {
                DependencyKind::WorldTransform.mask()
                    | DependencyKind::LightParameters.mask()
                    | DependencyKind::ShadowInputs.mask()
            }
        }
    }
}

/// Compiler-recognized common update classes with precomputed affected derived-target closures
/// (Plan §4.10 / `F3D-06.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PrecomputedUpdateClass {
    /// Time-driven transform sweep (e.g. animated meshes): affects world matrices, bounds,
    /// packed uniforms, and shadows — NEVER geometry uploads or shader pipelines!
    TransformSweep,
    /// Material color / uniform sweep: affects ONLY packed uniform blocks — NEVER world
    /// matrices, bounds, geometry uploads, or shader pipelines!
    MaterialColorSweep,
    /// Camera orbit / zoom: affects ONLY packed camera uniforms — NEVER world matrices,
    /// geometry uploads, or shader pipelines!
    CameraOrbit,
    /// Dynamic texture content upload with unchanged sampler/type layout: affects ZERO
    /// shader pipelines and ZERO world transforms!
    TexturePixelUpdate,
}

impl PrecomputedUpdateClass {
    /// Returns the static bitmask of [`DerivedTarget`]s affected by this update class.
    #[inline]
    #[must_use]
    pub const fn affected_targets_mask(self) -> u8 {
        match self {
            Self::TransformSweep => {
                DerivedTarget::WorldMatrices.mask()
                    | DerivedTarget::WorldBounds.mask()
                    | DerivedTarget::PackedUniformBlocks.mask()
                    | DerivedTarget::ShadowPasses.mask()
            }
            Self::MaterialColorSweep => DerivedTarget::PackedUniformBlocks.mask(),
            Self::CameraOrbit => DerivedTarget::PackedUniformBlocks.mask(),
            Self::TexturePixelUpdate => 0,
        }
    }
}

/// Structural topology/layout event that marks specific plan segments for rebuild
/// without full-scene rediscovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StructuralEvent {
    /// Entity inserted into the scene graph.
    Insert {
        /// Arena entity index.
        entity: u32,
    },
    /// Entity removed from the scene graph.
    Remove {
        /// Arena entity index.
        entity: u32,
    },
    /// Entity reparented to a new parent index.
    Reparent {
        /// Arena entity index.
        entity: u32,
    },
    /// Resource or bind-group layout changed (e.g. texture dimension/type changed).
    ResourceLayoutChange {
        /// Arena entity index.
        entity: u32,
    },
}

/// Compact 64-bit word bitset supporting `O(dirty)` iteration with zero full-arena scan
/// on quiet frames (`trailing_zeros()` word skipping).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtyBitset {
    words: Vec<u64>,
    dirty_count: usize,
    min_dirty_word: usize,
    max_dirty_word: usize,
    any_dirty_words_scanned: usize,
}

impl DirtyBitset {
    /// Creates an empty dirty bitset sized for `entity_capacity` entities.
    #[must_use]
    pub fn with_capacity_entities(entity_capacity: usize) -> Self {
        let word_count = entity_capacity.div_ceil(64);
        Self {
            words: vec![0u64; word_count],
            dirty_count: 0,
            min_dirty_word: usize::MAX,
            max_dirty_word: 0,
            any_dirty_words_scanned: 0,
        }
    }

    /// Ensures the bitset can address `entity_capacity` entities.
    pub fn resize_entities(&mut self, entity_capacity: usize) {
        let needed = entity_capacity.div_ceil(64);
        if needed > self.words.len() {
            self.words.resize(needed, 0);
        }
    }

    /// Marks entity `index` dirty in `O(1)`.
    #[inline]
    pub fn mark(&mut self, index: usize) {
        let word_idx = index >> 6;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        let bit = 1u64 << (index & 63);
        if (self.words[word_idx] & bit) == 0 {
            self.words[word_idx] |= bit;
            if self.dirty_count == 0 {
                self.min_dirty_word = word_idx;
                self.max_dirty_word = word_idx;
            } else {
                if word_idx < self.min_dirty_word {
                    self.min_dirty_word = word_idx;
                }
                if word_idx > self.max_dirty_word {
                    self.max_dirty_word = word_idx;
                }
            }
            self.dirty_count += 1;
        }
    }

    /// Returns true if entity `index` is currently marked dirty.
    #[inline]
    #[must_use]
    pub fn is_dirty(&self, index: usize) -> bool {
        let word_idx = index >> 6;
        if word_idx >= self.words.len() {
            return false;
        }
        (self.words[word_idx] & (1u64 << (index & 63))) != 0
    }

    /// Current number of dirty entities (`0` on quiet frames => `O(1)` fast exit).
    #[inline]
    #[must_use]
    pub const fn dirty_count(&self) -> usize {
        self.dirty_count
    }

    /// Returns true when zero entities are dirty (enables `O(1)` quiet-frame skip).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dirty_count == 0
    }

    /// Drains all dirty entity indices in ascending order in `O(words_with_bits + dirty)`,
    /// returning immediately in `O(1)` without touching `words` when `dirty_count == 0`!
    pub fn drain_dirty(&mut self, out: &mut Vec<u32>) -> usize {
        if self.dirty_count == 0 {
            return 0;
        }
        let mut drained = 0usize;
        let lo = self.min_dirty_word.min(self.words.len());
        let hi = self.max_dirty_word.min(self.words.len().saturating_sub(1));
        for wi in lo..=hi {
            let mut w = self.words[wi];
            if w == 0 {
                continue;
            }
            self.any_dirty_words_scanned += 1;
            self.words[wi] = 0;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push((base + tz) as u32);
                drained += 1;
                w &= w - 1;
            }
        }
        self.dirty_count = 0;
        self.min_dirty_word = usize::MAX;
        self.max_dirty_word = 0;
        drained
    }

    /// Total non-zero words ever visited across drains (diagnostic metric proving `0` work on quiet frames).
    #[must_use]
    pub const fn non_zero_words_scanned(&self) -> usize {
        self.any_dirty_words_scanned
    }
}

/// Recorded versions consumed when a derived result was last computed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConsumedVersions {
    /// Snapshot of each [`DependencyKind`] generation counter consumed by the derived result.
    pub versions: [u64; DependencyKind::COUNT],
    /// Bitmask of [`DependencyKind`]s that this derived result actually depends on.
    pub dependency_mask: u16,
    /// Number of times this derived result has been recomputed.
    pub recompute_count: u64,
}

impl ConsumedVersions {
    /// Creates a new uncomputed record tracking the dependencies of `target`.
    #[must_use]
    pub const fn for_target(target: DerivedTarget) -> Self {
        Self {
            versions: [0u64; DependencyKind::COUNT],
            dependency_mask: target.consumed_dependency_mask(),
            recompute_count: 0,
        }
    }

    /// Returns true iff ANY dependency in `dependency_mask` has a newer version than last consumed
    /// (or if the result has never been computed yet).
    #[inline]
    #[must_use]
    pub fn is_stale(&self, current_versions: &[u64; DependencyKind::COUNT]) -> bool {
        if self.recompute_count == 0 {
            return true;
        }
        let mut mask = self.dependency_mask;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            if self.versions[k] != current_versions[k] {
                return true;
            }
            mask &= mask - 1;
        }
        false
    }

    /// Recomputes `compute` strictly iff [`Self::is_stale`] is true, updating recorded
    /// consumed versions and incrementing `recompute_count`.
    #[inline]
    pub fn derive_if_stale<F>(
        &mut self,
        current_versions: &[u64; DependencyKind::COUNT],
        compute: F,
    ) -> bool
    where
        F: FnOnce(),
    {
        if !self.is_stale(current_versions) {
            return false;
        }
        compute();
        let mut mask = self.dependency_mask;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            self.versions[k] = current_versions[k];
            mask &= mask - 1;
        }
        self.recompute_count = self.recompute_count.saturating_add(1);
        true
    }
}

/// Per-frame diagnostic summary of dirty bitsets and derived recomputations (`evidence/06.3/`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DependencyFrameStats {
    /// Dirty entity count observed for each [`DependencyKind`] this frame.
    pub dirty_counts: [usize; DependencyKind::COUNT],
    /// Number of entities actually touched across all drains this frame (`0` on quiet frames).
    pub total_entities_touched: usize,
    /// Bitmask of [`DerivedTarget`]s invalidated during this frame.
    pub invalidated_targets_mask: u8,
    /// Number of structural events queued this frame.
    pub structural_event_count: usize,
}

/// Arena-backed semantic dependency graph tracking per-entity category versions,
/// `O(dirty)` bitsets, global category versions, and structural plan rebuild events (`F3D-06.3`).
#[derive(Clone, Debug)]
pub struct SemanticDependencyGraph {
    entity_count: usize,
    /// Per-entity compact integer versions indexed by `[entity][DependencyKind]`.
    entity_versions: Vec<[u64; DependencyKind::COUNT]>,
    /// Global monotonic version counter per [`DependencyKind`] (enables O(1) category checks).
    category_versions: [u64; DependencyKind::COUNT],
    /// Independent `O(dirty)` bitset per [`DependencyKind`].
    dirty_sets: [DirtyBitset; DependencyKind::COUNT],
    /// Structural topology/layout events requiring targeted plan-segment rebuilds.
    structural_events: Vec<StructuralEvent>,
}

impl SemanticDependencyGraph {
    /// Creates a dependency graph pre-sized for `entity_count` entities (all versions start at `1`).
    #[must_use]
    pub fn new(entity_count: usize) -> Self {
        let dirty_sets =
            core::array::from_fn(|_| DirtyBitset::with_capacity_entities(entity_count));
        Self {
            entity_count,
            entity_versions: vec![[1u64; DependencyKind::COUNT]; entity_count],
            category_versions: [1u64; DependencyKind::COUNT],
            dirty_sets,
            structural_events: Vec::new(),
        }
    }

    /// Number of entities tracked in the arena.
    #[must_use]
    pub const fn entity_count(&self) -> usize {
        self.entity_count
    }

    /// Global category version counters (`[u64; DependencyKind::COUNT]`).
    #[must_use]
    pub const fn category_versions(&self) -> &[u64; DependencyKind::COUNT] {
        &self.category_versions
    }

    /// Per-entity category version counters.
    #[must_use]
    pub fn entity_versions(&self, entity: usize) -> Option<&[u64; DependencyKind::COUNT]> {
        self.entity_versions.get(entity)
    }

    /// Marks `kind` dirty for `entity` in `O(1)` without touching any unrelated category.
    #[inline]
    pub fn mark_dirty(&mut self, entity: usize, kind: DependencyKind) {
        if entity >= self.entity_count {
            return;
        }
        let k = kind as usize;
        self.entity_versions[entity][k] = self.entity_versions[entity][k].saturating_add(1);
        self.category_versions[k] = self.category_versions[k].saturating_add(1);
        self.dirty_sets[k].mark(entity);
    }

    /// Records a structural event (insert, remove, reparent, resource layout change)
    /// and bumps only the affected dependency categories — removing/inserting/reparenting
    /// a mesh NEVER falsely invalidates `RenderTargetTopology` or `ShaderPipelines`.
    pub fn record_structural_event(&mut self, event: StructuralEvent) {
        self.structural_events.push(event);
        match event {
            StructuralEvent::Insert { entity } | StructuralEvent::Reparent { entity } => {
                let idx = entity as usize;
                if idx >= self.entity_count {
                    self.entity_count = idx + 1;
                    self.entity_versions
                        .resize(self.entity_count, [1u64; DependencyKind::COUNT]);
                    for bs in &mut self.dirty_sets {
                        bs.resize_entities(self.entity_count);
                    }
                }
                self.mark_dirty(idx, DependencyKind::LocalTransform);
                self.mark_dirty(idx, DependencyKind::WorldTransform);
            }
            StructuralEvent::Remove { entity } => {
                self.mark_dirty(entity as usize, DependencyKind::GeometryBounds);
                self.mark_dirty(entity as usize, DependencyKind::ShadowInputs);
            }
            StructuralEvent::ResourceLayoutChange { entity } => {
                self.mark_dirty(entity as usize, DependencyKind::MaterialProgramIdentity);
            }
        }
    }

    /// Returns true if zero dirty bits and zero structural events are pending (quiet frame).
    #[must_use]
    pub fn is_quiet(&self) -> bool {
        self.structural_events.is_empty() && self.dirty_sets.iter().all(DirtyBitset::is_empty)
    }

    /// Drains all pending dirty bits for `kind` into `out` in `O(dirty)` (`O(1)` when empty).
    pub fn drain_kind(&mut self, kind: DependencyKind, out: &mut Vec<u32>) -> usize {
        self.dirty_sets[kind as usize].drain_dirty(out)
    }

    /// Drains all pending structural events.
    pub fn drain_structural_events(&mut self) -> Vec<StructuralEvent> {
        core::mem::take(&mut self.structural_events)
    }

    /// Evaluates one frame step in `O(dirty)`: clears only dirty categories, computes the
    /// exact invalidated [`DerivedTarget`] bitmask, and returns per-frame counters.
    ///
    /// On a quiet frame across 10,000+ entities, touches **0** entities and **0** bitset words!
    pub fn end_frame_and_drain(&mut self) -> DependencyFrameStats {
        let mut structural_invalidates_buckets = false;
        for ev in &self.structural_events {
            if matches!(
                ev,
                StructuralEvent::Insert { .. }
                    | StructuralEvent::Remove { .. }
                    | StructuralEvent::Reparent { .. }
            ) {
                structural_invalidates_buckets = true;
            }
        }
        let mut stats = DependencyFrameStats {
            structural_event_count: self.structural_events.len(),
            ..DependencyFrameStats::default()
        };
        self.structural_events.clear();

        let mut dirty_mask: u16 = 0;
        let mut scratch = Vec::new();
        for kind in DependencyKind::ALL {
            let k = kind as usize;
            let cnt = self.dirty_sets[k].dirty_count();
            stats.dirty_counts[k] = cnt;
            if cnt > 0 {
                dirty_mask |= kind.mask();
                scratch.clear();
                stats.total_entities_touched += self.dirty_sets[k].drain_dirty(&mut scratch);
            }
        }

        let mut invalidated_targets: u8 = if structural_invalidates_buckets {
            DerivedTarget::DrawBuckets.mask()
        } else {
            0
        };
        for target in [
            DerivedTarget::WorldMatrices,
            DerivedTarget::WorldBounds,
            DerivedTarget::GeometryUploads,
            DerivedTarget::PackedUniformBlocks,
            DerivedTarget::ShaderPipelines,
            DerivedTarget::DrawBuckets,
            DerivedTarget::ShadowPasses,
        ] {
            if (dirty_mask & target.consumed_dependency_mask()) != 0 {
                invalidated_targets |= target.mask();
            }
        }
        stats.invalidated_targets_mask = invalidated_targets;
        stats
    }

    /// Total non-zero bitset words scanned across all categories since construction.
    #[must_use]
    pub fn total_words_scanned(&self) -> usize {
        self.dirty_sets
            .iter()
            .map(DirtyBitset::non_zero_words_scanned)
            .sum()
    }
}
