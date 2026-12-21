//! Per-cascade static/dynamic shadow caching, guard-band hysteresis, toroidal
//! integer-texel scroll planning, and exponential static-promotion backoff
//! (`F3D-VQ2.6`).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::vec::Vec;

/// Fixed cascade count for Auto-CSM3.
pub const CSM_CASCADE_COUNT: usize = 3;

/// Exponential cooldown frames (`16 -> 64 -> 256`) before a demoted mover may
/// re-enter the static shadow atlas. A fourth demotion pins the caster to
/// [`CasterClass::PinnedDynamic`] permanently.
pub const PROMOTION_BACKOFF_FRAMES: [u32; 3] = [16, 64, 256];

/// Default guard-band expansion factors for cascades 0, 1, 2.
pub const DEFAULT_GUARD_BAND_FACTORS: [f64; CSM_CASCADE_COUNT] = [1.12, 1.25, 1.25];

/// Mobility classification of a shadow-casting object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CasterClass {
    /// Baked into the static cascade atlas.
    Static,
    /// Rendered into the working cascade atlas; eligible for static promotion
    /// after remaining stationary for `cooldown_threshold` consecutive frames.
    Dynamic,
    /// Never promoted to the static atlas (skinned, morphed, vertex-displaced
    /// foliage, or chronic mover that exhausted backoff).
    PinnedDynamic,
}

/// Per-caster mobility and exponential promotion-backoff state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CasterMobilityState {
    /// Dense slot identifier matching `SceneState`.
    pub slot: u32,
    /// Current static/dynamic classification.
    pub class: CasterClass,
    /// Consecutive frames the caster has remained stationary.
    pub still_frames: u32,
    /// Number of times this caster was demoted from `Static` to `Dynamic`.
    pub demotion_count: u8,
    /// Required consecutive stationary frames before promotion back to `Static`.
    pub cooldown_threshold: u32,
    /// Cascade occupancy bitmask (bits `0..3`) from the previous frame.
    pub last_cascade_mask: u8,
}

impl CasterMobilityState {
    /// Creates a new caster state. Deformed/animated casters start pinned dynamic;
    /// ordinary casters start static so initial static geometry populates the atlas
    /// on frame 0 without a 16-frame warmup delay.
    #[must_use]
    pub const fn new(slot: u32, never_promote: bool) -> Self {
        Self {
            slot,
            class: if never_promote {
                CasterClass::PinnedDynamic
            } else {
                CasterClass::Static
            },
            still_frames: 0,
            demotion_count: 0,
            cooldown_threshold: PROMOTION_BACKOFF_FRAMES[0],
            last_cascade_mask: 0,
        }
    }
}

/// Toroidal / guard-band update decision for a single static cascade layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CascadeScrollUpdate {
    /// Camera frustum slice stayed inside the cached guard band; zero static work.
    NoChange,
    /// Snapped origin shifted by `(dx_texels, dy_texels)` with sufficient overlap
    /// to reuse the interior and rasterize only the exposed L-shaped border strips.
    ToroidalShift {
        /// Integer shadow-texel shift along light-space X.
        dx_texels: i32,
        /// Integer shadow-texel shift along light-space Y.
        dy_texels: i32,
    },
    /// First build, light rotation, radius growth, or shift too large: full rebuild.
    FullRebuild,
}

/// Guard-band + snapped integer-texel state for a single cascade layer.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GuardBandCascadeState {
    /// Whether this cascade has been initialized at least once.
    pub initialized: bool,
    /// Guard-band expansion factor applied when recentering (`>= 1.0`).
    pub guard_band_factor: f64,
    /// Cached world-space center of the cascade bounding sphere.
    pub cached_center: [f64; 3],
    /// Cached expanded bounding sphere radius.
    pub cached_radius: f64,
    /// Cached light forward direction (unit vector).
    pub cached_light_dir: [f64; 3],
    /// Snapped integer texel origin along light-space X and Y.
    pub origin_texels: [i64; 2],
    /// Shadow layer resolution in texels (square).
    pub layer_size: u32,
}

impl GuardBandCascadeState {
    /// Creates an uninitialized guard-band tracker for one cascade.
    #[must_use]
    pub const fn new(guard_band_factor: f64, layer_size: u32) -> Self {
        Self {
            initialized: false,
            guard_band_factor,
            cached_center: [0.0, 0.0, 0.0],
            cached_radius: 0.0,
            cached_light_dir: [0.0, -1.0, 0.0],
            origin_texels: [0, 0],
            layer_size,
        }
    }

    /// Evaluates whether a newly fitted tight frustum sphere `(center, tight_radius)`
    /// under `light_dir` fits inside the existing guard band, qualifies for toroidal
    /// strip scrolling, or requires a full static rebuild.
    pub fn evaluate_and_update(
        &mut self,
        center: [f64; 3],
        tight_radius: f64,
        light_dir: [f64; 3],
        snapped_origin_texels: [i64; 2],
    ) -> CascadeScrollUpdate {
        let dot = self.cached_light_dir[0] * light_dir[0]
            + self.cached_light_dir[1] * light_dir[1]
            + self.cached_light_dir[2] * light_dir[2];

        if !self.initialized || dot < 0.999_999 {
            self.initialized = true;
            self.cached_center = center;
            self.cached_radius = tight_radius * self.guard_band_factor;
            self.cached_light_dir = light_dir;
            self.origin_texels = snapped_origin_texels;
            return CascadeScrollUpdate::FullRebuild;
        }

        let dx = center[0] - self.cached_center[0];
        let dy = center[1] - self.cached_center[1];
        let dz = center[2] - self.cached_center[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();

        // Guard-band hysteresis hit: tight frustum sphere stays completely inside cached sphere.
        if dist + tight_radius <= self.cached_radius {
            return CascadeScrollUpdate::NoChange;
        }

        let new_radius = tight_radius * self.guard_band_factor;
        let radius_changed = (new_radius - self.cached_radius).abs() > self.cached_radius * 0.02;
        let shift_x = snapped_origin_texels[0] - self.origin_texels[0];
        let shift_y = snapped_origin_texels[1] - self.origin_texels[1];
        let max_toroidal = (self.layer_size as i64) / 2;

        self.cached_center = center;
        self.cached_radius = new_radius;
        self.cached_light_dir = light_dir;
        self.origin_texels = snapped_origin_texels;

        if !radius_changed
            && (shift_x != 0 || shift_y != 0)
            && shift_x.abs() < max_toroidal
            && shift_y.abs() < max_toroidal
        {
            CascadeScrollUpdate::ToroidalShift {
                dx_texels: shift_x as i32,
                dy_texels: shift_y as i32,
            }
        } else {
            CascadeScrollUpdate::FullRebuild
        }
    }
}

/// Which atlas texture supplies depth samples for a cascade after frame planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CascadeSampleSource {
    /// Sample directly from `staticAtlas` (zero copy, zero working-atlas allocation).
    StaticAtlas,
    /// Copy clean `staticAtlas` layer to `workingAtlas` and overlay dynamic casters.
    WorkingAtlas,
}

/// Per-cascade execution plan produced by [`CsmStaticCacheState::plan_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CascadeFramePlan {
    /// Whether static casters must be re-rasterized into `staticAtlas[c]`.
    pub rebuild_static: bool,
    /// Whether `staticAtlas[c]` must be copied into `workingAtlas[c]`.
    pub copy_static_to_working: bool,
    /// Whether dynamic casters must be rasterized with `depthLoadOp: 'load'` into `workingAtlas[c]`.
    pub rasterize_dynamic: bool,
    /// Guard-band / toroidal scroll update classification for this cascade.
    pub scroll: CascadeScrollUpdate,
    /// Number of dynamic casters overlapping this cascade.
    pub dynamic_caster_count: u32,
}

/// Complete 3-cascade execution plan for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CsmFramePlan {
    /// Individual plans for cascades 0, 1, 2.
    pub cascades: [CascadeFramePlan; CSM_CASCADE_COUNT],
    /// Whether any cascade requires the lazily-allocated `workingAtlas`.
    pub working_atlas_needed: bool,
    /// Active sampled depth array source for the receiver pass.
    pub sample_source: CascadeSampleSource,
}

/// Per-cascade dirty bitset + exponential promotion-backoff manager for Auto-CSM3.
pub struct CsmStaticCacheState {
    casters: Vec<Option<CasterMobilityState>>,
    /// Bit `c` is set when `staticAtlas[c]` must be rebuilt due to caster changes.
    static_dirty_mask: u8,
    /// Monotonic version of `staticAtlas[c]` per layer.
    static_layer_versions: [u64; CSM_CASCADE_COUNT],
    /// Static version last copied cleanly into `workingAtlas[c]`.
    working_synced_versions: [u64; CSM_CASCADE_COUNT],
    /// Whether `workingAtlas[c]` currently contains dynamic casters that must be erased if none remain.
    working_has_dynamic: [bool; CSM_CASCADE_COUNT],
    /// Count of dynamic casters overlapping each cascade on the current frame.
    frame_dynamic_counts: [u32; CSM_CASCADE_COUNT],
    /// Guard-band states for cascades 0, 1, 2.
    guard_bands: [GuardBandCascadeState; CSM_CASCADE_COUNT],
    /// Cumulative static cascade rebuild count.
    pub static_cascade_rebuilds: u64,
    /// Cumulative static cascade cache hit count.
    pub static_cascade_hits: u64,
}

impl CsmStaticCacheState {
    /// Creates a fresh 3-cascade static/dynamic cache tracker for `layer_size` texels.
    #[must_use]
    pub fn new(layer_size: u32) -> Self {
        Self {
            casters: Vec::new(),
            static_dirty_mask: 0b111,
            static_layer_versions: [0; CSM_CASCADE_COUNT],
            working_synced_versions: [0; CSM_CASCADE_COUNT],
            working_has_dynamic: [false; CSM_CASCADE_COUNT],
            frame_dynamic_counts: [0; CSM_CASCADE_COUNT],
            guard_bands: [
                GuardBandCascadeState::new(DEFAULT_GUARD_BAND_FACTORS[0], layer_size),
                GuardBandCascadeState::new(DEFAULT_GUARD_BAND_FACTORS[1], layer_size),
                GuardBandCascadeState::new(DEFAULT_GUARD_BAND_FACTORS[2], layer_size),
            ],
            static_cascade_rebuilds: 0,
            static_cascade_hits: 0,
        }
    }

    /// Returns the current 3-bit dirty mask (`bit c => staticAtlas[c]` dirty).
    #[must_use]
    pub const fn static_dirty_mask(&self) -> u8 {
        self.static_dirty_mask & 0b111
    }

    /// Marks the specified cascade bits dirty (e.g. after light change or structural edit).
    pub fn mark_cascades_dirty(&mut self, cascade_mask: u8) {
        self.static_dirty_mask |= cascade_mask & 0b111;
    }

    /// Resets per-frame dynamic caster counters before recording frame casters.
    pub fn begin_frame(&mut self) {
        self.frame_dynamic_counts = [0; CSM_CASCADE_COUNT];
    }

    /// Looks up the mobility state of `slot`, if registered.
    #[must_use]
    pub fn caster_state(&self, slot: u32) -> Option<CasterMobilityState> {
        self.casters.get(slot as usize).and_then(|entry| *entry)
    }

    /// Removes a caster from tracking, invalidating any static cascades it occupied.
    pub fn remove_caster(&mut self, slot: u32) {
        if let Some(entry) = self.casters.get_mut(slot as usize) {
            if let Some(state) = entry.take() {
                if state.class == CasterClass::Static {
                    self.static_dirty_mask |= state.last_cascade_mask & 0b111;
                }
            }
        }
    }

    /// Records one caster's frame observation (`moved`, `never_promote`, `cascade_mask`).
    ///
    /// Returns the updated [`CasterClass`] for the current frame.
    pub fn record_caster_frame(
        &mut self,
        slot: u32,
        moved: bool,
        never_promote: bool,
        cascade_mask: u8,
    ) -> CasterClass {
        let mask = cascade_mask & 0b111;
        let idx = slot as usize;
        if idx >= self.casters.len() {
            self.casters.resize(idx + 1, None);
        }

        let is_new = self.casters[idx].is_none();
        let state =
            self.casters[idx].get_or_insert_with(|| CasterMobilityState::new(slot, never_promote));

        if is_new && state.class == CasterClass::Static {
            self.static_dirty_mask |= mask;
        }

        if never_promote {
            if state.class == CasterClass::Static {
                self.static_dirty_mask |= (state.last_cascade_mask | mask) & 0b111;
            }
            state.class = CasterClass::PinnedDynamic;
            state.still_frames = 0;
        } else {
            match state.class {
                CasterClass::Static => {
                    if moved {
                        // Immediate demotion + invalidate both old and new static cascades.
                        self.static_dirty_mask |= (state.last_cascade_mask | mask) & 0b111;
                        let backoff_idx = state.demotion_count as usize;
                        state.demotion_count = state.demotion_count.saturating_add(1);
                        state.still_frames = 0;
                        if backoff_idx >= PROMOTION_BACKOFF_FRAMES.len() {
                            state.class = CasterClass::PinnedDynamic;
                        } else {
                            state.class = CasterClass::Dynamic;
                            state.cooldown_threshold = PROMOTION_BACKOFF_FRAMES[backoff_idx];
                        }
                    } else if mask != state.last_cascade_mask {
                        self.static_dirty_mask |= (state.last_cascade_mask ^ mask) & 0b111;
                    }
                }
                CasterClass::Dynamic => {
                    if moved {
                        state.still_frames = 0;
                    } else {
                        state.still_frames = state.still_frames.saturating_add(1);
                        if state.still_frames >= state.cooldown_threshold {
                            state.class = CasterClass::Static;
                            state.still_frames = 0;
                            self.static_dirty_mask |= mask;
                        }
                    }
                }
                CasterClass::PinnedDynamic => {
                    state.still_frames = 0;
                }
            }
        }

        state.last_cascade_mask = mask;
        let final_class = state.class;
        if final_class != CasterClass::Static {
            for c in 0..CSM_CASCADE_COUNT {
                if (mask & (1u8 << c)) != 0 {
                    self.frame_dynamic_counts[c] = self.frame_dynamic_counts[c].saturating_add(1);
                }
            }
        }
        final_class
    }

    /// Evaluates guard-band hysteresis for cascade `c` and updates cached frustum state.
    pub fn update_guard_band(
        &mut self,
        cascade_index: usize,
        center: [f64; 3],
        tight_radius: f64,
        light_dir: [f64; 3],
        snapped_origin_texels: [i64; 2],
    ) -> CascadeScrollUpdate {
        debug_assert!(cascade_index < CSM_CASCADE_COUNT);
        self.guard_bands[cascade_index].evaluate_and_update(
            center,
            tight_radius,
            light_dir,
            snapped_origin_texels,
        )
    }

    /// Plans static rebuilds, lazy working-atlas copies, and dynamic draws for all 3 cascades.
    pub fn plan_frame(
        &mut self,
        scrolls: [CascadeScrollUpdate; CSM_CASCADE_COUNT],
        force_static_rebuild: bool,
    ) -> CsmFramePlan {
        let any_dynamic = self.frame_dynamic_counts.iter().any(|&n| n > 0);
        let mut cascades = [CascadeFramePlan {
            rebuild_static: false,
            copy_static_to_working: false,
            rasterize_dynamic: false,
            scroll: CascadeScrollUpdate::NoChange,
            dynamic_caster_count: 0,
        }; CSM_CASCADE_COUNT];

        for c in 0..CSM_CASCADE_COUNT {
            let bit = 1u8 << c;
            let dirty = (self.static_dirty_mask & bit) != 0;
            let scroll = scrolls[c];
            let rebuild_static = force_static_rebuild
                || dirty
                || self.static_layer_versions[c] == 0
                || scroll != CascadeScrollUpdate::NoChange;

            if rebuild_static {
                self.static_layer_versions[c] = self.static_layer_versions[c].saturating_add(1);
                self.static_cascade_rebuilds = self.static_cascade_rebuilds.saturating_add(1);
            } else {
                self.static_cascade_hits = self.static_cascade_hits.saturating_add(1);
            }

            let dyn_count = self.frame_dynamic_counts[c];
            let copy_static_to_working = any_dynamic
                && (dyn_count > 0
                    || self.working_has_dynamic[c]
                    || self.working_synced_versions[c] != self.static_layer_versions[c]);

            if copy_static_to_working {
                self.working_synced_versions[c] = self.static_layer_versions[c];
                self.working_has_dynamic[c] = dyn_count > 0;
            }

            cascades[c] = CascadeFramePlan {
                rebuild_static,
                copy_static_to_working,
                rasterize_dynamic: dyn_count > 0,
                scroll,
                dynamic_caster_count: dyn_count,
            };
        }

        self.static_dirty_mask = 0;

        CsmFramePlan {
            cascades,
            working_atlas_needed: any_dynamic,
            sample_source: if any_dynamic {
                CascadeSampleSource::WorkingAtlas
            } else {
                CascadeSampleSource::StaticAtlas
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_only_scene_skips_working_atlas_and_hits_cache() {
        let mut cache = CsmStaticCacheState::new(1024);
        let light_dir = [0.0, -1.0, 0.0];

        // Frame 0: initial build populates static atlas, zero working atlas needed.
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(0, false, false, 0b111),
            CasterClass::Static
        );
        let s0 = [
            cache.update_guard_band(0, [0.0, 0.0, 0.0], 5.0, light_dir, [0, 0]),
            cache.update_guard_band(1, [0.0, 0.0, 0.0], 20.0, light_dir, [0, 0]),
            cache.update_guard_band(2, [0.0, 0.0, 0.0], 60.0, light_dir, [0, 0]),
        ];
        let p0 = cache.plan_frame(s0, false);
        assert!(!p0.working_atlas_needed);
        assert_eq!(p0.sample_source, CascadeSampleSource::StaticAtlas);
        assert_eq!(cache.static_cascade_rebuilds, 3);
        assert_eq!(cache.static_cascade_hits, 0);

        // Frame 1: stationary camera & caster -> 0 rebuilds, 3 hits, 0 working atlas.
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(0, false, false, 0b111),
            CasterClass::Static
        );
        let s1 = [
            cache.update_guard_band(0, [0.1, 0.0, 0.0], 5.0, light_dir, [1, 0]),
            cache.update_guard_band(1, [0.1, 0.0, 0.0], 20.0, light_dir, [0, 0]),
            cache.update_guard_band(2, [0.1, 0.0, 0.0], 60.0, light_dir, [0, 0]),
        ];
        let p1 = cache.plan_frame(s1, false);
        assert!(!p1.working_atlas_needed);
        assert!(
            p1.cascades
                .iter()
                .all(|c| !c.rebuild_static && !c.copy_static_to_working)
        );
        assert_eq!(cache.static_cascade_rebuilds, 3);
        assert_eq!(cache.static_cascade_hits, 3);
    }

    #[test]
    fn dynamic_sphere_over_static_boxes_triggers_zero_static_rebuilds() {
        let mut cache = CsmStaticCacheState::new(1024);
        let light_dir = [0.0, -1.0, 0.0];

        // Frame 0: static box (slot 0) + dynamic sphere (slot 1, starts moving)
        cache.begin_frame();
        cache.record_caster_frame(0, false, false, 0b111);
        assert_eq!(
            cache.record_caster_frame(1, true, false, 0b001),
            CasterClass::Dynamic
        );
        let s0 = [
            cache.update_guard_band(0, [0.0, 0.0, 0.0], 5.0, light_dir, [0, 0]),
            cache.update_guard_band(1, [0.0, 0.0, 0.0], 20.0, light_dir, [0, 0]),
            cache.update_guard_band(2, [0.0, 0.0, 0.0], 60.0, light_dir, [0, 0]),
        ];
        let p0 = cache.plan_frame(s0, false);
        assert!(p0.working_atlas_needed);
        assert_eq!(p0.sample_source, CascadeSampleSource::WorkingAtlas);
        let rebuilds_after_f0 = cache.static_cascade_rebuilds;

        // Frames 1..5: only dynamic sphere moves in cascade 0.
        for _ in 1..=5 {
            cache.begin_frame();
            cache.record_caster_frame(0, false, false, 0b111);
            assert_eq!(
                cache.record_caster_frame(1, true, false, 0b001),
                CasterClass::Dynamic
            );
            let s = [CascadeScrollUpdate::NoChange; 3];
            let p = cache.plan_frame(s, false);
            assert!(p.working_atlas_needed);
            assert!(!p.cascades[0].rebuild_static);
            assert!(p.cascades[0].copy_static_to_working);
            assert!(p.cascades[0].rasterize_dynamic);
            // Cascades 1 and 2 have no dynamic casters and are already synced -> 0 copy, 0 draws!
            assert!(!p.cascades[1].copy_static_to_working);
            assert!(!p.cascades[2].copy_static_to_working);
        }
        assert_eq!(cache.static_cascade_rebuilds, rebuilds_after_f0);
        assert_eq!(cache.static_cascade_hits, 15);

        // Mutating the static box (slot 0) in cascade 1 invalidates immediately on that exact frame!
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(0, true, false, 0b010),
            CasterClass::Dynamic
        );
        cache.record_caster_frame(1, true, false, 0b001);
        let p_mut = cache.plan_frame([CascadeScrollUpdate::NoChange; 3], false);
        assert!(p_mut.cascades[0].rebuild_static);
        assert!(p_mut.cascades[1].rebuild_static);
        assert!(p_mut.cascades[2].rebuild_static);
        assert_eq!(cache.static_cascade_rebuilds, rebuilds_after_f0 + 3);
    }

    #[test]
    fn exponential_promotion_backoff_16_64_256_then_pinned() {
        let mut cache = CsmStaticCacheState::new(1024);

        // Initial static placement.
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, false, false, 0b001),
            CasterClass::Static
        );

        // 1st demotion -> cooldown 16 frames.
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, true, false, 0b001),
            CasterClass::Dynamic
        );
        assert_eq!(cache.caster_state(7).unwrap().cooldown_threshold, 16);
        for _ in 0..15 {
            cache.begin_frame();
            assert_eq!(
                cache.record_caster_frame(7, false, false, 0b001),
                CasterClass::Dynamic
            );
        }
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, false, false, 0b001),
            CasterClass::Static
        );

        // 2nd demotion -> cooldown 64 frames.
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, true, false, 0b001),
            CasterClass::Dynamic
        );
        assert_eq!(cache.caster_state(7).unwrap().cooldown_threshold, 64);
        for _ in 0..63 {
            cache.begin_frame();
            assert_eq!(
                cache.record_caster_frame(7, false, false, 0b001),
                CasterClass::Dynamic
            );
        }
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, false, false, 0b001),
            CasterClass::Static
        );

        // 3rd demotion -> cooldown 256 frames.
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, true, false, 0b001),
            CasterClass::Dynamic
        );
        assert_eq!(cache.caster_state(7).unwrap().cooldown_threshold, 256);
        for _ in 0..255 {
            cache.begin_frame();
            assert_eq!(
                cache.record_caster_frame(7, false, false, 0b001),
                CasterClass::Dynamic
            );
        }
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, false, false, 0b001),
            CasterClass::Static
        );

        // 4th demotion -> permanently PinnedDynamic (never promoted again).
        cache.begin_frame();
        assert_eq!(
            cache.record_caster_frame(7, true, false, 0b001),
            CasterClass::PinnedDynamic
        );
        for _ in 0..512 {
            cache.begin_frame();
            assert_eq!(
                cache.record_caster_frame(7, false, false, 0b001),
                CasterClass::PinnedDynamic
            );
        }
    }

    #[test]
    fn deformed_or_wind_meshes_are_never_promoted() {
        let mut cache = CsmStaticCacheState::new(1024);
        for _ in 0..300 {
            cache.begin_frame();
            assert_eq!(
                cache.record_caster_frame(3, false, true, 0b001),
                CasterClass::PinnedDynamic
            );
        }
    }

    #[test]
    fn guard_band_detects_no_change_toroidal_shift_and_full_rebuild() {
        let mut gb = GuardBandCascadeState::new(1.25, 1024);
        let dir = [0.0, -1.0, 0.0];
        assert_eq!(
            gb.evaluate_and_update([0.0, 0.0, 0.0], 10.0, dir, [0, 0]),
            CascadeScrollUpdate::FullRebuild
        );
        // Drift 2.0m inside 2.5m guard margin (10 * 1.25 = 12.5) -> NoChange.
        assert_eq!(
            gb.evaluate_and_update([2.0, 0.0, 0.0], 10.0, dir, [80, 0]),
            CascadeScrollUpdate::NoChange
        );
        // Cross guard band with same radius and moderate texel shift -> ToroidalShift.
        assert_eq!(
            gb.evaluate_and_update([3.0, 0.0, 0.0], 10.0, dir, [120, 16]),
            CascadeScrollUpdate::ToroidalShift {
                dx_texels: 120,
                dy_texels: 16
            }
        );
        // Rotating light direction forces FullRebuild even for small displacement.
        assert_eq!(
            gb.evaluate_and_update([3.0, 0.0, 0.0], 10.0, [0.2, -0.979_795_9, 0.0], [120, 16]),
            CascadeScrollUpdate::FullRebuild
        );
    }
}
