//! Legal draw bucketing, cost-guided upload range merging, automatic instance
//! formation legality, and structural render-bundle caching with mandatory
//! `executeBundles` pass-state invalidation (Plan §8.2, §8.3, §8.5; AGENTS.md
//! Core Invariant #2; Beads `F3D-08.1`, `08.2`, `08.4`).

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::handle::DeviceGeneration;

// ============================================================================
// F3D-08.1: Bounded draw buckets & cost-guided upload range merging
// ============================================================================

/// Rendering order discipline preserved by draw bucketing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OrderingClass {
    /// Opaque geometry (may group freely within explicit `renderOrder`).
    Opaque {
        /// Explicit Three.js `Object3D.renderOrder`.
        render_order: i32,
    },
    /// Alpha-tested geometry.
    AlphaTest {
        /// Explicit Three.js `Object3D.renderOrder`.
        render_order: i32,
    },
    /// Transparent geometry requiring strict back-to-front ordering (never reordered).
    TransparentBackToFront {
        /// Explicit Three.js `Object3D.renderOrder`.
        render_order: i32,
    },
}

/// Uniform/transform binding strategy for a draw bucket.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BindingStrategy {
    /// Packed storage buffer indexed by `instanceIndex` / `firstInstance`.
    StorageTable,
    /// Dynamic-offset uniform buffer slice (`minUniformBufferOffsetAlignment`).
    DynamicUniformOffset,
    /// Per-draw explicit bind group.
    PerDrawBindGroup,
}

/// Structural key partitioning draws into a bounded set of buckets (`F3D-08.1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DrawBucketKey {
    /// Ordering class (sorted first so opaque precedes transparent and respects `renderOrder`).
    pub ordering_class: OrderingClass,
    /// Compiled pipeline variant hash.
    pub pipeline_hash: u64,
    /// Vertex buffer layout hash.
    pub vertex_layout_hash: u64,
    /// Binding strategy selected for device profile.
    pub binding_strategy: BindingStrategy,
}

/// One draw item submitted to [`organize_draw_buckets`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DrawItemSpec {
    /// Original source `Object3D.id` / slot index.
    pub object_id: u32,
    /// Geometry residency handle.
    pub geometry_id: u32,
    /// Material identity handle.
    pub material_id: u32,
    /// Structural bucket key.
    pub bucket_key: DrawBucketKey,
    /// Sign of world-matrix determinant (`+1` normal winding, `-1` mirrored winding).
    pub winding_sign: i8,
    /// True if object has `onBeforeRender` or `onAfterRender` user callback.
    pub has_render_callback: bool,
    /// True if shader observes `gl_InstanceID` / `instance_index` directly.
    pub shader_reads_instance_id: bool,
    /// Original source draw-list order index (preserved deterministically within bucket).
    pub source_order: u32,
}

/// A contiguous bucket of draws sharing pipeline, vertex layout, binding strategy, and ordering class.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DrawBucket {
    /// Bucket key.
    pub key: DrawBucketKey,
    /// Ordered draw items in exact source submission order within this bucket.
    pub items: Vec<DrawItemSpec>,
}

/// Organizes draws into a bounded, deterministic set of buckets without violating
/// `OrderingClass` or upstream render-list order within each ordering class (`F3D-08.1`).
pub fn organize_draw_buckets(items: &[DrawItemSpec]) -> Vec<DrawBucket> {
    let mut map: BTreeMap<DrawBucketKey, Vec<DrawItemSpec>> = BTreeMap::new();
    for &item in items {
        map.entry(item.bucket_key).or_default().push(item);
    }
    let mut buckets = Vec::with_capacity(map.len());
    for (key, mut list) in map {
        list.sort_by_key(|d| d.source_order);
        buckets.push(DrawBucket { key, items: list });
    }
    buckets
}

/// Planned contiguous upload range `[byte_offset, byte_offset + byte_len)` for packed tables.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MergedUploadRange {
    /// Start byte offset in the packed table buffer.
    pub byte_offset: usize,
    /// Contiguous byte length.
    pub byte_len: usize,
    /// Number of dirty items covered (may be `< byte_len / stride` if merged across clean items).
    pub dirty_item_count: usize,
}

/// Decides merge vs split for dirty slot indices in a packed transform/material table using
/// measured per-upload call overhead (`upload_call_overhead_ns`) vs per-byte copy cost
/// (`ns_per_byte`), merging across clean slots ONLY when cheaper (`F3D-08.1`).
pub fn plan_cost_guided_upload_ranges(
    dirty_slot_indices: &[usize],
    item_stride_bytes: usize,
    upload_call_overhead_ns: f64,
    ns_per_byte: f64,
) -> Vec<MergedUploadRange> {
    if dirty_slot_indices.is_empty() || item_stride_bytes == 0 {
        return Vec::new();
    }
    let mut sorted = dirty_slot_indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut ranges: Vec<MergedUploadRange> = Vec::new();
    for slot in sorted {
        let start = slot.saturating_mul(item_stride_bytes);
        if let Some(prev) = ranges.last_mut() {
            let prev_end = prev.byte_offset + prev.byte_len;
            let gap_bytes = start.saturating_sub(prev_end);
            let merge_extra_cost = (gap_bytes as f64) * ns_per_byte;
            if gap_bytes == 0 || merge_extra_cost <= upload_call_overhead_ns {
                prev.byte_len = (start + item_stride_bytes) - prev.byte_offset;
                prev.dirty_item_count += 1;
                continue;
            }
        }
        ranges.push(MergedUploadRange {
            byte_offset: start,
            byte_len: item_stride_bytes,
            dirty_item_count: 1,
        });
    }
    ranges
}

// ============================================================================
// F3D-08.2: Automatic instance formation legality
// ============================================================================

/// Reason why automatic instancing refused to collapse a set of draws.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum InstancingRefusalReason {
    /// Fewer than 2 compatible meshes.
    SingletonDraw,
    /// Transparent ordering requires per-object back-to-front draw order.
    TransparentOrderSensitive,
    /// Per-object `onBeforeRender`/`onAfterRender` callback multiplicity must be preserved.
    PerObjectRenderCallback,
    /// Shader directly observes `gl_InstanceID` / `instance_index`.
    ShaderReadsInstanceId,
    /// Negative-determinant mirrored scale flips triangle winding and cannot share a non-mirrored draw.
    MixedWindingDeterminant,
    /// Geometry or material identity differs.
    MismatchedGeometryOrMaterial,
}

/// Outcome of automatic instance formation legality check (`F3D-08.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum InstancingDecision {
    /// Legally collapsed into one instanced draw preserving all source `Object3D.id`s.
    Grouped {
        /// Shared geometry handle.
        geometry_id: u32,
        /// Shared material handle.
        material_id: u32,
        /// Winding sign shared by every instance (`+1` or `-1`).
        winding_sign: i8,
        /// Preserved source object IDs in exact draw order.
        preserved_object_ids: Vec<u32>,
    },
    /// Must remain separate direct draws to preserve source semantics.
    Refused {
        /// Concrete semantic legality reason.
        reason: InstancingRefusalReason,
        /// Preserved source object IDs.
        object_ids: Vec<u32>,
    },
}

/// Evaluates whether a slice of draws in the same bucket can legally form an automatic
/// instanced draw without breaking `Object3D.id`, winding, transparent ordering, `gl_InstanceID`,
/// or `onBeforeRender`/`onAfterRender` callback multiplicity (`F3D-08.2`).
pub fn check_automatic_instancing_legality(items: &[DrawItemSpec]) -> InstancingDecision {
    let ids: Vec<u32> = items.iter().map(|i| i.object_id).collect();
    if items.len() < 2 {
        return InstancingDecision::Refused {
            reason: InstancingRefusalReason::SingletonDraw,
            object_ids: ids,
        };
    }
    let first = items[0];
    if matches!(
        first.bucket_key.ordering_class,
        OrderingClass::TransparentBackToFront { .. }
    ) {
        return InstancingDecision::Refused {
            reason: InstancingRefusalReason::TransparentOrderSensitive,
            object_ids: ids,
        };
    }
    for item in items {
        if item.has_render_callback {
            return InstancingDecision::Refused {
                reason: InstancingRefusalReason::PerObjectRenderCallback,
                object_ids: ids,
            };
        }
        if item.shader_reads_instance_id {
            return InstancingDecision::Refused {
                reason: InstancingRefusalReason::ShaderReadsInstanceId,
                object_ids: ids,
            };
        }
        if item.geometry_id != first.geometry_id || item.material_id != first.material_id {
            return InstancingDecision::Refused {
                reason: InstancingRefusalReason::MismatchedGeometryOrMaterial,
                object_ids: ids,
            };
        }
        if item.winding_sign != first.winding_sign {
            return InstancingDecision::Refused {
                reason: InstancingRefusalReason::MixedWindingDeterminant,
                object_ids: ids,
            };
        }
    }
    InstancingDecision::Grouped {
        geometry_id: first.geometry_id,
        material_id: first.material_id,
        winding_sign: first.winding_sign,
        preserved_object_ids: ids,
    }
}

// ============================================================================
// F3D-08.4: Render bundle structural cache + mandatory executeBundles state reset
// ============================================================================

/// Complete structural key governing WebGPU `GPURenderBundle` validity (Plan §8.2; Bead `08.4`).
///
/// Changing data *inside* an already bound buffer keeps the key unchanged (legal reuse).
/// Changing ANY field below (device generation, pipeline, formats, sample count, frame-ring
/// slot, bound resource IDs, dynamic offsets, geometry range, draw count, or external video
/// texture identity) invalidates and rebuilds the bundle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RenderBundleKey {
    /// Owning device generation.
    pub device_generation: DeviceGeneration,
    /// Frame-ring slot index recorded into this bundle's bindings/offsets.
    pub ring_slot: u8,
    /// Pipeline variant hash.
    pub pipeline_hash: u64,
    /// Color attachment format tokens.
    pub color_formats: Vec<u32>,
    /// Optional depth/stencil attachment format token.
    pub depth_stencil_format: Option<u32>,
    /// MSAA sample count (1 or 4).
    pub sample_count: u8,
    /// Bound resource identities recorded into the bundle.
    pub bound_resource_ids: Vec<u64>,
    /// Dynamic uniform/storage offsets recorded into `setBindGroup`.
    pub dynamic_offsets: Vec<u32>,
    /// Geometry byte/index range `(first_index, index_count)`.
    pub geometry_range: (u32, u32),
    /// Recorded instance/draw count.
    pub draw_count: u32,
    /// Present iff a draw binds a per-frame `GPUExternalTexture` (forces bundle exclusion, §8.5).
    pub external_texture_frame_token: Option<u64>,
}

/// Result of consulting [`RenderBundleCache`] for a bucket + frame-ring slot.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BundleLookupOutcome {
    /// Existing recorded bundle matches structural key byte-for-byte; reused with 0 re-record cost.
    Reused {
        /// Bundle identifier.
        bundle_id: u64,
    },
    /// Structural key changed or absent; fresh bundle recorded.
    Rebuilt {
        /// New bundle identifier.
        bundle_id: u64,
        /// Structural reason for rebuild.
        reason: String,
    },
    /// Excluded from bundling (expired external video texture or negative cost heuristic).
    Excluded {
        /// Exclusion reason.
        reason: String,
    },
}

#[derive(Clone, Debug)]
struct CachedBundleEntry {
    bundle_id: u64,
    key: RenderBundleKey,
}

/// Structural render-bundle cache keyed by `(bucket_id, ring_slot)` with external-texture
/// exclusion and rebuild-cost gating (`F3D-08.4`).
pub struct RenderBundleCache {
    next_bundle_id: u64,
    entries: BTreeMap<(u64, u8), CachedBundleEntry>,
    reuse_count: u64,
    rebuild_count: u64,
    excluded_count: u64,
}

impl Default for RenderBundleCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderBundleCache {
    /// Creates an empty structural render-bundle cache.
    pub fn new() -> Self {
        Self {
            next_bundle_id: 1,
            entries: BTreeMap::new(),
            reuse_count: 0,
            rebuild_count: 0,
            excluded_count: 0,
        }
    }

    /// Total bundle reuses across static frames.
    pub const fn reuse_count(&self) -> u64 {
        self.reuse_count
    }

    /// Total bundle rebuilds triggered by structural key changes.
    pub const fn rebuild_count(&self) -> u64 {
        self.rebuild_count
    }

    /// Total bundle exclusions (external textures or unfavorable cost heuristic).
    pub const fn excluded_count(&self) -> u64 {
        self.excluded_count
    }

    /// Looks up or rebuilds the bundle for `(bucket_id, key.ring_slot)`.
    ///
    /// Pass `allow_bundle_by_cost = false` when per-device bundle rebuild cost exceeds saved
    /// direct-encode cost (disabling bundles for that bucket cleanly).
    pub fn lookup_or_rebuild(
        &mut self,
        bucket_id: u64,
        key: RenderBundleKey,
        allow_bundle_by_cost: bool,
    ) -> BundleLookupOutcome {
        if key.external_texture_frame_token.is_some() {
            self.excluded_count += 1;
            return BundleLookupOutcome::Excluded {
                reason: String::from(
                    "external video texture has per-frame lifetime and cannot be retained in a render bundle (§8.5)",
                ),
            };
        }
        if !allow_bundle_by_cost {
            self.excluded_count += 1;
            return BundleLookupOutcome::Excluded {
                reason: String::from(
                    "bundle rebuild cost exceeds direct encode savings on this profile",
                ),
            };
        }

        let slot_key = (bucket_id, key.ring_slot);
        if let Some(existing) = self.entries.get(&slot_key) {
            if existing.key == key {
                self.reuse_count += 1;
                return BundleLookupOutcome::Reused {
                    bundle_id: existing.bundle_id,
                };
            }
            let diff_reason = describe_key_diff(&existing.key, &key);
            let new_id = self.next_bundle_id;
            self.next_bundle_id += 1;
            self.rebuild_count += 1;
            self.entries.insert(
                slot_key,
                CachedBundleEntry {
                    bundle_id: new_id,
                    key,
                },
            );
            return BundleLookupOutcome::Rebuilt {
                bundle_id: new_id,
                reason: diff_reason,
            };
        }

        let new_id = self.next_bundle_id;
        self.next_bundle_id += 1;
        self.rebuild_count += 1;
        self.entries.insert(
            slot_key,
            CachedBundleEntry {
                bundle_id: new_id,
                key,
            },
        );
        BundleLookupOutcome::Rebuilt {
            bundle_id: new_id,
            reason: String::from("initial_build"),
        }
    }

    /// Invalidates all cached bundles belonging to a lost device generation.
    pub fn invalidate_device_generation(&mut self, lost_gen: DeviceGeneration) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|_, e| e.key.device_generation != lost_gen);
        before.saturating_sub(self.entries.len())
    }
}

fn describe_key_diff(old: &RenderBundleKey, new: &RenderBundleKey) -> String {
    if old.device_generation != new.device_generation {
        String::from("device_generation_changed")
    } else if old.pipeline_hash != new.pipeline_hash {
        String::from("pipeline_changed")
    } else if old.bound_resource_ids != new.bound_resource_ids {
        String::from("bound_resources_changed")
    } else if old.dynamic_offsets != new.dynamic_offsets {
        String::from("dynamic_offsets_changed")
    } else if old.geometry_range != new.geometry_range {
        String::from("geometry_range_changed")
    } else if old.draw_count != new.draw_count {
        String::from("draw_count_changed")
    } else {
        format!(
            "pass_attachment_or_sample_count_changed(old_samples={},new_samples={})",
            old.sample_count, new.sample_count
        )
    }
}

/// Render-pass state cache enforcing **AGENTS.md Core Invariant #2 ("Bundles reset render-pass state")**.
///
/// Any call to `on_execute_bundles` — **even with `bundle_count == 0` (empty bundle list)** —
/// unconditionally clears cached pipeline, bind groups, vertex buffers, and index buffer so
/// subsequent direct draws ALWAYS re-bind required state!
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderPassStateCache {
    pipeline: Option<u64>,
    bind_groups: BTreeMap<u32, (u64, Vec<u32>)>,
    vertex_buffers: BTreeMap<u32, u64>,
    index_buffer: Option<u64>,
    state_resets: u64,
}

impl RenderPassStateCache {
    /// Creates an empty render-pass state cache at the start of a `GPURenderPassEncoder`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if `setPipeline(pipeline_hash)` MUST be emitted (cache miss).
    pub fn bind_pipeline(&mut self, pipeline_hash: u64) -> bool {
        if self.pipeline == Some(pipeline_hash) {
            false
        } else {
            self.pipeline = Some(pipeline_hash);
            true
        }
    }

    /// Returns `true` if `setBindGroup(group, id, offsets)` MUST be emitted (cache miss).
    pub fn bind_group(&mut self, group: u32, bind_group_id: u64, offsets: &[u32]) -> bool {
        if let Some((prev_id, prev_off)) = self.bind_groups.get(&group) {
            if *prev_id == bind_group_id && prev_off.as_slice() == offsets {
                return false;
            }
        }
        self.bind_groups
            .insert(group, (bind_group_id, offsets.to_vec()));
        true
    }

    /// Returns `true` if `setVertexBuffer(slot, buf_id)` MUST be emitted (cache miss).
    pub fn bind_vertex_buffer(&mut self, slot: u32, buffer_id: u64) -> bool {
        if self.vertex_buffers.get(&slot) == Some(&buffer_id) {
            false
        } else {
            self.vertex_buffers.insert(slot, buffer_id);
            true
        }
    }

    /// Returns `true` if `setIndexBuffer(buf_id)` MUST be emitted (cache miss).
    pub fn bind_index_buffer(&mut self, buffer_id: u64) -> bool {
        if self.index_buffer == Some(buffer_id) {
            false
        } else {
            self.index_buffer = Some(buffer_id);
            true
        }
    }

    /// Mandatory state invalidation immediately after `pass.executeBundles(bundles)`.
    ///
    /// WebGPU clears ALL render-pass pipeline/bind-group/vertex/index state after
    /// `executeBundles` — **even when `bundle_count == 0`!**
    pub fn on_execute_bundles(&mut self, _bundle_count: usize) {
        self.pipeline = None;
        self.bind_groups.clear();
        self.vertex_buffers.clear();
        self.index_buffer = None;
        self.state_resets = self.state_resets.saturating_add(1);
    }

    /// Number of bundle-triggered pass state resets executed.
    pub const fn state_resets(&self) -> u64 {
        self.state_resets
    }
}
