//! Binned-SAH CPU Graphics BVH for scene-level frustum/ray prefiltering and
//! per-mesh triangle raycasting (`F3D-06.5` / `roa.5`, Plan §5.10, §7.1, §7.6).
//!
//! ## Compatibility & Correctness Guarantees
//! - **Synchronous CPU-authoritative queries:** Raycasting remains synchronous
//!   and never substitutes a Promise for Three.js's synchronous `Raycaster`.
//! - **Safe prefilter scope:** Only recognized, unmodified `Mesh` objects with
//!   finite non-empty bounds are prefiltered by the BVH. `Points`/`Line`,
//!   `Sprite`/`LOD`, objects with overridden `raycast`, deformed/unbounded
//!   objects, and `frustum_culled == false` objects bypass pruning so visible or
//!   hittable geometry is NEVER falsely discarded.
//! - **Canonical identity separation:** Private leaf reordering inside
//!   [`TriangleBvh`] NEVER alters reported `canonical_face_index`; hits sort
//!   using Three.js r186 ascending `distance` with stable source traversal and
//!   emission order. Face and instance IDs need not increase in that order.
//! - **Refit + measured SAH degradation heuristic:** Transform-only edits refit
//!   bottom-up in `O(N)` and report whether SAH surface-area degradation
//!   exceeds the configured rebuild threshold.
//! - Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use f3d_math::{Box3, Frustum, Ray, Vector3};

/// Number of SAH histogram bins along each split axis.
const SAH_BINS: usize = 8;
/// Maximum primitives stored in a single BVH leaf before attempting a SAH split.
const LEAF_MAX_PRIMS: usize = 4;
/// Default SAH cost degradation multiplier triggering a rebuild recommendation.
pub const DEFAULT_REBUILD_SAH_RATIO: f64 = 1.35;

/// Classification determining whether an object is eligible for BVH AABB prefiltering
/// (`F3D-06.5` prefilter scope contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BvhObjectKind {
    /// Unmodified recognized `THREE.Mesh` with valid world bounds (eligible for BVH prefilter).
    RecognizedMesh,
    /// `Points` or `Line` whose raycast depends on `raycaster.params.*.threshold` (always tested directly).
    PointsOrLine,
    /// `Sprite` or `LOD` with view-dependent geometry/bounds (always tested directly).
    SpriteOrLod,
    /// Subclass or instance with a custom `raycast` override (always tested directly).
    CustomRaycastOverride,
    /// Deformed/skinned/morph mesh without proven conservative bounds or unbounded object (always tested directly).
    DeformedOrUnbounded,
}

/// Scene-level object metadata indexed by [`SceneBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvhObjectEntry {
    /// Stable caller object handle/ID.
    pub object_id: u32,
    /// Source traversal order index matching Three.js scene graph traversal order.
    pub source_order: u32,
    /// Prefilter eligibility classification.
    pub kind: BvhObjectKind,
    /// Three.js 32-bit `Layers.mask` bitfield.
    pub layers_mask: u32,
    /// Three.js `object.frustumCulled` flag (`false` disables frustum pruning).
    pub frustum_culled: bool,
    /// Effective hierarchy visibility for render culling. Raycaster ignores this.
    pub visible: bool,
    /// World-space AABB (ignored for non-prefiltered kinds or when empty/non-finite).
    pub world_bounds: Box3,
}

impl BvhObjectEntry {
    #[inline]
    fn is_ray_prefilter_eligible(&self) -> bool {
        self.kind == BvhObjectKind::RecognizedMesh && finite_non_empty_box(&self.world_bounds)
    }
}

/// Reason a [`SceneBvh`] refit recommends a full SAH rebuild.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BvhRebuildReason {
    /// Tree SAH quality remains within the configured threshold.
    None,
    /// Refit SAH cost exceeded `initial_sah_cost * rebuild_ratio`.
    SahDegradationExceeded,
    /// Previously empty/degenerate tree gained non-zero bounds.
    DegenerateInitialCost,
    /// Refit encountered non-finite or empty bounds requiring full re-classification/rebuild.
    InvalidRefitBounds,
}

/// Structural metrics reported by [`SceneBvh`] build and refit operations (`evidence/06.5/`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvhMetrics {
    /// Total BVH nodes allocated.
    pub node_count: usize,
    /// Maximum leaf depth (`0` for empty tree).
    pub max_depth: usize,
    /// Number of BVH-indexed objects.
    pub indexed_objects: usize,
    /// Number of bypass (`always_test`) objects preserved outside pruning.
    pub always_test_objects: usize,
    /// Current surface-area heuristic cost.
    pub sah_cost: f64,
    /// Baseline SAH cost immediately after the last full build.
    pub initial_sah_cost: f64,
    /// True if SAH cost degraded beyond threshold and full rebuild is advised.
    pub rebuild_recommended: bool,
    /// Reason for rebuild recommendation.
    pub rebuild_reason: BvhRebuildReason,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Box3,
    /// For internal nodes: left child index (right child is `left_or_first + 1` or stored explicitly).
    left: u32,
    right: u32,
    /// For leaves: start offset into `prim_indices`.
    first_prim: u32,
    /// `0` => internal node; `> 0` => leaf containing `prim_count` primitives.
    prim_count: u32,
}

#[inline]
fn box_surface_area(b: &Box3) -> f64 {
    if b.is_empty() {
        return 0.0;
    }
    let dx = (b.max.x - b.min.x).max(0.0);
    let dy = (b.max.y - b.min.y).max(0.0);
    let dz = (b.max.z - b.min.z).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

#[inline]
fn box_union(a: &Box3, b: &Box3) -> Box3 {
    if a.is_empty() {
        return *b;
    }
    if b.is_empty() {
        return *a;
    }
    Box3::new(
        Vector3::new(
            a.min.x.min(b.min.x),
            a.min.y.min(b.min.y),
            a.min.z.min(b.min.z),
        ),
        Vector3::new(
            a.max.x.max(b.max.x),
            a.max.y.max(b.max.y),
            a.max.z.max(b.max.z),
        ),
    )
}

#[inline]
fn box_centroid(b: &Box3) -> Vector3 {
    Vector3::new(
        0.5 * (b.min.x + b.max.x),
        0.5 * (b.min.y + b.max.y),
        0.5 * (b.min.z + b.max.z),
    )
}

#[inline]
fn axis_val(v: Vector3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Conservative slab test against an already validated parametric interval.
#[inline]
fn ray_intersects_aabb(ray: &Ray, b: &Box3, mut tmin: f64, mut tmax: f64) -> bool {
    if b.is_empty() {
        return false;
    }

    let orig = [ray.origin.x, ray.origin.y, ray.origin.z];
    let dir = [ray.direction.x, ray.direction.y, ray.direction.z];
    let bmin = [b.min.x, b.min.y, b.min.z];
    let bmax = [b.max.x, b.max.y, b.max.z];

    for a in 0..3 {
        if dir[a] == 0.0 {
            if orig[a] < bmin[a] || orig[a] > bmax[a] {
                return false;
            }
        } else {
            // A tiny component can have an infinite reciprocal and a finite crossing.
            let mut t0 = (bmin[a] - orig[a]) / dir[a];
            let mut t1 = (bmax[a] - orig[a]) / dir[a];
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            if t0 > tmin {
                tmin = t0;
            }
            if t1 < tmax {
                tmax = t1;
            }
            // Independent slab crossings and Euclidean distance conversions
            // can round to opposite sides of the same hit. As in the animation
            // picker, allow roundoff only here. Triangle distances stay exact.
            if tmin > tmax && tmin * (1.0 - 8.0 * f64::EPSILON) > tmax.next_up() {
                return false;
            }
        }
    }

    true
}

#[inline]
fn finite_non_empty_box(b: &Box3) -> bool {
    !b.is_empty()
        && b.min.x.is_finite()
        && b.min.y.is_finite()
        && b.min.z.is_finite()
        && b.max.x.is_finite()
        && b.max.y.is_finite()
        && b.max.z.is_finite()
}

/// Converts Euclidean `[near, far]` distances along `ray` into parametric `[t_near, t_far]`.
/// Returns `None` if `ray.direction` has zero/non-finite length or `near > far`.
#[inline]
fn ray_parametric_interval(ray: &Ray, near: f64, far: f64) -> Option<(f64, f64)> {
    let dir_len = ray.direction.length();
    if dir_len <= 0.0
        || !dir_len.is_finite()
        || near.max(0.0) > far
        || near.is_nan()
        || far.is_nan()
    {
        return None;
    }
    Some(((near / dir_len).max(0.0), far / dir_len))
}

/// Builds a binned-SAH BVH over `prim_bounds`, returning `(nodes, reordered_prim_indices, max_depth)`.
fn build_binned_sah(prim_bounds: &[Box3]) -> (Vec<BvhNode>, Vec<usize>, usize) {
    let n = prim_bounds.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0);
    }

    let centroids: Vec<Vector3> = prim_bounds.iter().map(box_centroid).collect();
    let mut prim_indices: Vec<usize> = (0..n).collect();
    let mut nodes: Vec<BvhNode> = Vec::with_capacity(n * 2);
    let mut max_depth = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn build_node(
        prim_bounds: &[Box3],
        centroids: &[Vector3],
        prim_indices: &mut [usize],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
        depth: usize,
        max_depth: &mut usize,
    ) -> u32 {
        if depth > *max_depth {
            *max_depth = depth;
        }
        let node_idx = nodes.len() as u32;
        let count = end - start;

        let mut bounds = Box3::empty();
        let mut cent_bounds = Box3::empty();
        for &pi in &prim_indices[start..end] {
            bounds = box_union(&bounds, &prim_bounds[pi]);
            let c = centroids[pi];
            cent_bounds = box_union(&cent_bounds, &Box3::new(c, c));
        }

        nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            first_prim: start as u32,
            prim_count: count as u32,
        });

        if count <= LEAF_MAX_PRIMS {
            return node_idx;
        }

        let parent_area = box_surface_area(&bounds);
        let mut best_cost = f64::INFINITY;
        let mut best_axis: Option<usize> = None;
        let mut best_split_bin = 0usize;

        for axis in 0..3 {
            let cmin = axis_val(cent_bounds.min, axis);
            let cmax = axis_val(cent_bounds.max, axis);
            let extent = cmax - cmin;
            if extent <= 1e-12 || !extent.is_finite() {
                continue;
            }

            let mut bin_bounds = [Box3::empty(); SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            let scale = (SAH_BINS as f64) / extent;

            for &pi in &prim_indices[start..end] {
                let c = axis_val(centroids[pi], axis);
                let mut bin = ((c - cmin) * scale) as usize;
                if bin >= SAH_BINS {
                    bin = SAH_BINS - 1;
                }
                bin_counts[bin] += 1;
                bin_bounds[bin] = box_union(&bin_bounds[bin], &prim_bounds[pi]);
            }

            let mut left_area = [0.0_f64; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut acc_box = Box3::empty();
            let mut acc_cnt = 0usize;
            for b in 0..(SAH_BINS - 1) {
                acc_cnt += bin_counts[b];
                acc_box = box_union(&acc_box, &bin_bounds[b]);
                left_count[b] = acc_cnt;
                left_area[b] = box_surface_area(&acc_box);
            }

            let mut right_box = Box3::empty();
            let mut right_cnt = 0usize;
            for b in (0..(SAH_BINS - 1)).rev() {
                right_cnt += bin_counts[b + 1];
                right_box = box_union(&right_box, &bin_bounds[b + 1]);
                let lc = left_count[b];
                let rc = right_cnt;
                if lc == 0 || rc == 0 {
                    continue;
                }
                let cost = (lc as f64) * left_area[b] + (rc as f64) * box_surface_area(&right_box);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = Some(axis);
                    best_split_bin = b;
                }
            }
        }

        // Compare against keeping a leaf (normalized SAH traversal cost = 0.5 + best_cost / parent_area)
        let leaf_cost = (count as f64) * parent_area;
        let mid = if let Some(axis) = best_axis
            && (best_cost < leaf_cost || count > LEAF_MAX_PRIMS * 4)
        {
            let cmin = axis_val(cent_bounds.min, axis);
            let extent = axis_val(cent_bounds.max, axis) - cmin;
            let scale = (SAH_BINS as f64) / extent;
            let mut i = start;
            let mut j = end;
            while i < j {
                let c = axis_val(centroids[prim_indices[i]], axis);
                let mut bin = ((c - cmin) * scale) as usize;
                if bin >= SAH_BINS {
                    bin = SAH_BINS - 1;
                }
                if bin <= best_split_bin {
                    i += 1;
                } else {
                    j -= 1;
                    prim_indices.swap(i, j);
                }
            }
            i
        } else {
            return node_idx;
        };

        if mid == start || mid == end {
            // Fallback median split when centroids coincide.
            return node_idx;
        }

        let left = build_node(
            prim_bounds,
            centroids,
            prim_indices,
            nodes,
            start,
            mid,
            depth + 1,
            max_depth,
        );
        let right = build_node(
            prim_bounds,
            centroids,
            prim_indices,
            nodes,
            mid,
            end,
            depth + 1,
            max_depth,
        );

        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].prim_count = 0;
        node_idx
    }

    build_node(
        prim_bounds,
        &centroids,
        &mut prim_indices,
        &mut nodes,
        0,
        n,
        1,
        &mut max_depth,
    );

    (nodes, prim_indices, max_depth)
}

fn compute_sah_cost(nodes: &[BvhNode]) -> f64 {
    if nodes.is_empty() {
        return 0.0;
    }
    let root_area = box_surface_area(&nodes[0].bounds);
    if root_area <= 0.0 || !root_area.is_finite() {
        return nodes.len() as f64;
    }
    let mut cost = 0.0;
    for node in nodes {
        let p = box_surface_area(&node.bounds) / root_area;
        if node.prim_count > 0 {
            cost += p * (node.prim_count as f64);
        } else {
            cost += p * 0.5;
        }
    }
    cost
}

/// Scene-level binned-SAH BVH supporting synchronous ray prefiltering,
/// conservative frustum culling, `O(N)` refit, and SAH rebuild heuristics (`F3D-06.5`).
#[derive(Clone, Debug)]
pub struct SceneBvh {
    indexed: Vec<BvhObjectEntry>,
    always_test: Vec<BvhObjectEntry>,
    nodes: Vec<BvhNode>,
    prim_indices: Vec<usize>,
    max_depth: usize,
    initial_sah_cost: f64,
    // Indexed slots awaiting a valid refit must bypass even their ancestor bounds.
    unbounded: Vec<usize>,
}

impl SceneBvh {
    /// Builds a [`SceneBvh`] from a complete slice of scene objects.
    #[must_use]
    pub fn build(entries: &[BvhObjectEntry]) -> Self {
        let mut indexed = Vec::new();
        let mut always_test = Vec::new();

        for &entry in entries {
            if entry.is_ray_prefilter_eligible() {
                indexed.push(entry);
            } else {
                always_test.push(entry);
            }
        }

        let prim_bounds: Vec<Box3> = indexed.iter().map(|e| e.world_bounds).collect();
        let (nodes, prim_indices, max_depth) = build_binned_sah(&prim_bounds);
        let initial_sah_cost = compute_sah_cost(&nodes);

        Self {
            indexed,
            always_test,
            nodes,
            prim_indices,
            max_depth,
            initial_sah_cost,
            unbounded: Vec::new(),
        }
    }

    /// Returns current structural and SAH metrics without modifying the tree.
    #[must_use]
    pub fn metrics(&self, rebuild_ratio: f64) -> BvhMetrics {
        let sah_cost = compute_sah_cost(&self.nodes);
        let (rebuild_recommended, rebuild_reason) = if !self.unbounded.is_empty() {
            (true, BvhRebuildReason::InvalidRefitBounds)
        } else if self.nodes.is_empty() {
            (false, BvhRebuildReason::None)
        } else if self.initial_sah_cost <= 1e-9 && sah_cost > 1e-9 {
            (true, BvhRebuildReason::DegenerateInitialCost)
        } else if sah_cost > self.initial_sah_cost * rebuild_ratio {
            (true, BvhRebuildReason::SahDegradationExceeded)
        } else {
            (false, BvhRebuildReason::None)
        };

        BvhMetrics {
            node_count: self.nodes.len(),
            max_depth: self.max_depth,
            indexed_objects: self.indexed.len() - self.unbounded.len(),
            always_test_objects: self.always_test.len() + self.unbounded.len(),
            sah_cost,
            initial_sah_cost: self.initial_sah_cost,
            rebuild_recommended,
            rebuild_reason,
        }
    }

    /// Refits world bounds bottom-up in `O(N)` for transform-only updates (`object_id -> new_bounds`).
    ///
    /// Non-finite/empty updates bypass pruning until a valid refit or rebuild.
    /// An unchanged slot (`None`) retains its current state, including a missing bound.
    pub fn refit<F>(&mut self, mut get_updated_bounds: F, rebuild_ratio: f64) -> BvhMetrics
    where
        F: FnMut(u32) -> Option<Box3>,
    {
        self.unbounded.clear();
        for (index, entry) in self.indexed.iter_mut().enumerate() {
            if let Some(new_bounds) = get_updated_bounds(entry.object_id) {
                entry.world_bounds = if finite_non_empty_box(&new_bounds) {
                    new_bounds
                } else {
                    Box3::empty()
                };
            }
            if entry.world_bounds.is_empty() {
                self.unbounded.push(index);
            }
        }
        // Bottom-up refit: post-order reverse scan works because build_binned_sah emits parents before children.
        for idx in (0..self.nodes.len()).rev() {
            let node = self.nodes[idx];
            if node.prim_count > 0 {
                let start = node.first_prim as usize;
                let end = start + (node.prim_count as usize);
                let mut bounds = Box3::empty();
                for &pi in &self.prim_indices[start..end] {
                    bounds = box_union(&bounds, &self.indexed[pi].world_bounds);
                }
                self.nodes[idx].bounds = bounds;
            } else {
                let lb = self.nodes[node.left as usize].bounds;
                let rb = self.nodes[node.right as usize].bounds;
                self.nodes[idx].bounds = box_union(&lb, &rb);
            }
        }
        self.metrics(rebuild_ratio)
    }

    fn direct_candidates(&self) -> impl Iterator<Item = &BvhObjectEntry> {
        self.always_test
            .iter()
            .chain(self.unbounded.iter().map(|&i| &self.indexed[i]))
    }

    /// Queries raycast candidate `object_id`s intersecting `ray` within `[near, far]`
    /// and matching `layers_mask`, returned strictly in canonical `source_order`.
    ///
    /// Non-prefiltered objects (`CustomRaycastOverride`, `PointsOrLine`, `SpriteOrLod`,
    /// `DeformedOrUnbounded`) are always returned on matching layers. r186
    /// Raycaster checks layers independently of render visibility and ancestry.
    #[must_use]
    pub fn query_ray_candidates(
        &self,
        ray: &Ray,
        layers_mask: u32,
        near: f64,
        far: f64,
    ) -> Vec<u32> {
        let mut hits: Vec<(u32, u32)> = Vec::new();

        for obj in self.direct_candidates() {
            if (obj.layers_mask & layers_mask) != 0 {
                hits.push((obj.source_order, obj.object_id));
            }
        }

        if !self.nodes.is_empty()
            && let Some((t_near, t_far)) = ray_parametric_interval(ray, near, far)
        {
            let mut stack = vec![0u32];
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                if !ray_intersects_aabb(ray, &node.bounds, t_near, t_far) {
                    continue;
                }
                if node.prim_count > 0 {
                    let start = node.first_prim as usize;
                    let end = start + (node.prim_count as usize);
                    for &pi in &self.prim_indices[start..end] {
                        let obj = &self.indexed[pi];
                        if (obj.layers_mask & layers_mask) != 0
                            && ray_intersects_aabb(ray, &obj.world_bounds, t_near, t_far)
                        {
                            hits.push((obj.source_order, obj.object_id));
                        }
                    }
                } else {
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
        }

        hits.sort_unstable_by_key(|&(source_order, object_id)| (source_order, object_id));
        hits.into_iter().map(|(_, id)| id).collect()
    }

    /// Queries frustum-visible `object_id`s matching `layers_mask`, returned strictly in
    /// canonical `source_order`.
    ///
    /// Objects with `frustum_culled == false` or non-prefiltered kinds NEVER get culled.
    #[must_use]
    pub fn query_frustum_visible(&self, frustum: &Frustum, layers_mask: u32) -> Vec<u32> {
        let mut visible_ids: Vec<(u32, u32)> = Vec::new();

        for obj in self.direct_candidates() {
            if obj.visible && (obj.layers_mask & layers_mask) != 0 {
                visible_ids.push((obj.source_order, obj.object_id));
            }
        }

        // Objects in `indexed` that explicitly disabled `frustum_culled` must NEVER be pruned
        // even if an ancestor AABB lies outside the frustum!
        for obj in &self.indexed {
            if !obj.frustum_culled
                && obj.visible
                && (obj.layers_mask & layers_mask) != 0
                && !obj.world_bounds.is_empty()
            {
                visible_ids.push((obj.source_order, obj.object_id));
            }
        }

        if !self.nodes.is_empty() {
            let mut stack = vec![0u32];
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                if node.bounds.is_empty() || !frustum.intersects_box(&node.bounds) {
                    continue;
                }
                if node.prim_count > 0 {
                    let start = node.first_prim as usize;
                    let end = start + (node.prim_count as usize);
                    for &pi in &self.prim_indices[start..end] {
                        let obj = &self.indexed[pi];
                        if obj.frustum_culled
                            && obj.visible
                            && (obj.layers_mask & layers_mask) != 0
                            && !obj.world_bounds.is_empty()
                            && frustum.intersects_box(&obj.world_bounds)
                        {
                            visible_ids.push((obj.source_order, obj.object_id));
                        }
                    }
                } else {
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
        }

        visible_ids.sort_unstable_by_key(|&(source_order, object_id)| (source_order, object_id));
        visible_ids.into_iter().map(|(_, id)| id).collect()
    }
}

/// One triangle primitive carrying its canonical Three.js `faceIndex`, strictly decoupled
/// from private BVH leaf reordering (`F3D-06.5`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrianglePrim {
    /// Canonical upstream Three.js `faceIndex` (index in original geometry order).
    pub canonical_face_index: u32,
    /// First triangle vertex in query space.
    pub a: Vector3,
    /// Second triangle vertex in query space.
    pub b: Vector3,
    /// Third triangle vertex in query space.
    pub c: Vector3,
}

impl TrianglePrim {
    /// Returns true iff all 9 triangle coordinates are finite.
    #[inline]
    #[must_use]
    pub fn has_finite_vertices(&self) -> bool {
        self.a.x.is_finite()
            && self.a.y.is_finite()
            && self.a.z.is_finite()
            && self.b.x.is_finite()
            && self.b.y.is_finite()
            && self.b.z.is_finite()
            && self.c.x.is_finite()
            && self.c.y.is_finite()
            && self.c.z.is_finite()
    }

    /// Computes the tight AABB enclosing this triangle.
    #[must_use]
    pub fn bounds(&self) -> Box3 {
        if !self.has_finite_vertices() {
            return Box3::empty();
        }
        Box3::new(
            Vector3::new(
                self.a.x.min(self.b.x).min(self.c.x),
                self.a.y.min(self.b.y).min(self.c.y),
                self.a.z.min(self.b.z).min(self.c.z),
            ),
            Vector3::new(
                self.a.x.max(self.b.x).max(self.c.x),
                self.a.y.max(self.b.y).max(self.c.y),
                self.a.z.max(self.b.z).max(self.c.z),
            ),
        )
    }
}

/// Ray-triangle intersection hit carrying canonical `face_index` and exact `distance`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TriangleHit {
    /// Euclidean distance from `ray.origin` to `point`.
    pub distance: f64,
    /// Intersection point in query space.
    pub point: Vector3,
    /// Canonical upstream Three.js `faceIndex` (independent of internal BVH leaf permutation).
    pub canonical_face_index: u32,
}

/// Per-mesh binned-SAH triangle BVH preserving canonical `faceIndex` identity and
/// Three.js r186 `ascSort` tie-breaking (`F3D-06.5`).
#[derive(Clone, Debug)]
pub struct TriangleBvh {
    prims: Vec<TrianglePrim>,
    nodes: Vec<BvhNode>,
    prim_indices: Vec<usize>,
    max_depth: usize,
}

impl TriangleBvh {
    /// Supply primitives in Mesh.raycast visitation order (including geometry group order).
    /// Builds a binned-SAH [`TriangleBvh`] over finite `prims` (dropping non-finite degenerate
    /// triangles so `NaN`/`inf` vertices can never poison node AABBs while preserving exact
    /// `canonical_face_index` on every finite triangle).
    #[must_use]
    pub fn build(prims: Vec<TrianglePrim>) -> Self {
        let prims: Vec<TrianglePrim> = prims
            .into_iter()
            .filter(TrianglePrim::has_finite_vertices)
            .collect();
        let prim_bounds: Vec<Box3> = prims.iter().map(TrianglePrim::bounds).collect();
        let (nodes, prim_indices, max_depth) = build_binned_sah(&prim_bounds);
        Self {
            prims,
            nodes,
            prim_indices,
            max_depth,
        }
    }

    /// Number of BVH nodes allocated.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Maximum depth of the triangle BVH.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Root world/local AABB enclosing all finite triangles (empty when the BVH has no triangles).
    #[must_use]
    pub fn bounds(&self) -> Box3 {
        self.nodes.first().map_or_else(Box3::empty, |n| n.bounds)
    }

    /// Fast early-exit occlusion test (`F3D-VQ2.18`) returning `true` as soon as ANY triangle
    /// intersects `ray` within Euclidean distance `[near, far]`. Uses an inline fixed-size
    /// traversal stack (`[u32; 64]`) so steady-state occlusion rays perform zero heap allocations.
    #[must_use]
    pub fn any_hit(&self, ray: &Ray, near: f64, far: f64, backface_culling: bool) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let Some((t_near, t_far)) = ray_parametric_interval(ray, near, far) else {
            return false;
        };

        let mut inline_stack = [0u32; 64];
        let mut sp = 1usize;
        let mut spill: Vec<u32> = Vec::new();

        loop {
            let ni = if let Some(v) = spill.pop() {
                v
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                return false;
            };
            let node = &self.nodes[ni as usize];
            if !ray_intersects_aabb(ray, &node.bounds, t_near, t_far) {
                continue;
            }
            if node.prim_count > 0 {
                let start = node.first_prim as usize;
                let end = start + (node.prim_count as usize);
                for &pi in &self.prim_indices[start..end] {
                    let tri = &self.prims[pi];
                    if let Some(point) =
                        ray.intersect_triangle(&tri.a, &tri.b, &tri.c, backface_culling)
                    {
                        let distance = ray.origin.distance_to(&point);
                        if distance >= near && distance <= far {
                            return true;
                        }
                    }
                }
            } else {
                for child in [node.right, node.left] {
                    if sp < inline_stack.len() {
                        inline_stack[sp] = child;
                        sp += 1;
                    } else {
                        spill.push(child);
                    }
                }
            }
        }
    }

    /// Synchronously intersects `ray` against all triangles within `[near, far]`,
    /// returning hits ordered identically to Three.js r186 `Raycaster` (`distance` ascending,
    /// breaking exact distance ties by input primitive order).
    #[must_use]
    pub fn intersect_ray(
        &self,
        ray: &Ray,
        near: f64,
        far: f64,
        backface_culling: bool,
    ) -> Vec<TriangleHit> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let Some((t_near, t_far)) = ray_parametric_interval(ray, near, far) else {
            return Vec::new();
        };

        let mut hits = Vec::new();
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if !ray_intersects_aabb(ray, &node.bounds, t_near, t_far) {
                continue;
            }
            if node.prim_count > 0 {
                let start = node.first_prim as usize;
                let end = start + (node.prim_count as usize);
                for &pi in &self.prim_indices[start..end] {
                    let tri = &self.prims[pi];
                    if let Some(point) =
                        ray.intersect_triangle(&tri.a, &tri.b, &tri.c, backface_culling)
                    {
                        let distance = ray.origin.distance_to(&point);
                        if distance >= near && distance <= far {
                            hits.push((distance, pi, point));
                        }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }

        // The BVH permutes leaf visits. Only the original slot recovers source
        // order for coincident hits across repeated or out-of-order groups.
        hits.sort_unstable_by(|a, b| cmp_distance_asc(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
        hits.into_iter()
            .map(|(distance, index, point)| TriangleHit {
                distance,
                point,
                canonical_face_index: self.prims[index].canonical_face_index,
            })
            .collect()
    }
}

/// Unified scene raycast intersection matching Three.js r186 `Raycaster.intersectObjects` fields.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RaycastHit {
    /// Distance from ray origin to hit point.
    pub distance: f64,
    /// World-space hit point.
    pub point: Vector3,
    /// Object handle ID.
    pub object_id: u32,
    /// Canonical source traversal order index (breaks exact distance ties identically to r186).
    pub source_order: u32,
    /// Optional canonical triangle `faceIndex`.
    pub face_index: Option<u32>,
    /// Optional `InstancedMesh` `instanceId`.
    pub instance_id: Option<u32>,
}

#[inline]
fn cmp_distance_asc(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Sorts raycast hits identically to Three.js r186 `ascSort` (`a.distance - b.distance`)
/// restoring traversal order between objects and preserving emission order
/// within each object, including custom raycast overrides.
pub fn sort_raycast_hits_r186(hits: &mut [RaycastHit]) {
    hits.sort_by(|a, b| {
        cmp_distance_asc(a.distance, b.distance).then_with(|| a.source_order.cmp(&b.source_order))
    });
}
