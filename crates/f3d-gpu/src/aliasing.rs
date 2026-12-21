//! Transient texture lifetime-interval aliasing over `f3d-graph::ExecutionPlan`.
//!
//! Computes exact `[first_segment, last_segment]` liveness intervals across an
//! ordered pass execution plan and greedily packs disjoint-lifetime transient
//! textures with matching format/dimensions/sample-count into minimal physical
//! texture pool slots — dramatically reducing peak mobile/TBDR VRAM while
//! strictly excluding canvas outputs, persistent temporal history targets, and
//! readback/external textures.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use f3d_graph::plan::ExecutionPlan;
use f3d_graph::resource::ResourceId;

/// Lifetime ownership class determining whether a texture may be physically aliased.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TextureLifetimeKind {
    /// Ephemeral frame-local render target (eligible for aliasing across disjoint passes).
    Transient,
    /// Cross-frame persistent target (TAA history, previous Hi-Z depth, shadow cache) — NEVER aliased.
    PersistentHistory,
    /// Swapchain/canvas output texture — NEVER aliased.
    CanvasOutput,
    /// External/readback/imported texture — NEVER aliased.
    ExternalOrReadback,
}

/// Physical compatibility signature for a graph texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureDescriptor {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth or array layer count (`>= 1`).
    pub depth_or_layers: u32,
    /// Mip level count (`>= 1`).
    pub mip_levels: u32,
    /// MSAA sample count (1 or 4).
    pub sample_count: u32,
    /// Numeric format key (e.g. `rgba16float`, `depth32float`, `r16float`).
    pub format_id: u32,
    /// Bytes per pixel for VRAM accounting.
    pub bytes_per_pixel: u32,
    /// WebGPU `GPUTextureUsage` bitmask.
    pub usage_bits: u32,
    /// Lifetime class governing aliasing eligibility.
    pub lifetime: TextureLifetimeKind,
}

impl TextureDescriptor {
    /// Estimated VRAM footprint in bytes (accounting for mip chain and MSAA samples).
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let mut total = 0u64;
        let mut w = self.width.max(1) as u64;
        let mut h = self.height.max(1) as u64;
        let layers = self.depth_or_layers.max(1) as u64;
        let samples = self.sample_count.max(1) as u64;
        let bpp = self.bytes_per_pixel.max(1) as u64;
        for _ in 0..self.mip_levels.max(1) {
            total = total.saturating_add(w * h * layers * samples * bpp);
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        total
    }
}

/// Compatibility bucket key for physical texture sharing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AliasKey {
    width: u32,
    height: u32,
    depth_or_layers: u32,
    mip_levels: u32,
    sample_count: u32,
    format_id: u32,
}

/// A physical pooled texture slot assigned to one or more disjoint logical resources.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhysicalTextureSlot {
    /// Physical slot index.
    pub physical_id: u32,
    /// Combined descriptor (union of `usage_bits` across all aliased logical textures).
    pub descriptor: TextureDescriptor,
    /// Logical resource IDs assigned to this physical slot with their `[first, last]` segment span.
    pub occupants: Vec<(ResourceId, usize, usize)>,
}

/// Result of [`alias_transient_textures`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AliasingPlan {
    /// Logical resource ID -> physical slot ID mapping (for aliased transient resources).
    pub logical_to_physical: BTreeMap<ResourceId, u32>,
    /// Physical texture slots created for transient resources.
    pub physical_slots: Vec<PhysicalTextureSlot>,
    /// Non-transient resources explicitly excluded from aliasing.
    pub excluded_resources: Vec<ResourceId>,
    /// Sum of unaliased transient VRAM bytes.
    pub virtual_transient_bytes: u64,
    /// Peak physical pooled transient VRAM bytes after interval aliasing.
    pub physical_transient_bytes: u64,
}

impl AliasingPlan {
    /// Bytes saved by transient aliasing (`virtual_transient_bytes - physical_transient_bytes`).
    #[must_use]
    pub const fn bytes_saved(&self) -> u64 {
        self.virtual_transient_bytes
            .saturating_sub(self.physical_transient_bytes)
    }

    /// Verifies the core aliasing safety invariant: no two occupants of the same
    /// physical slot have overlapping `[first_seg, last_seg]` liveness intervals.
    #[must_use]
    pub fn verify_no_overlaps(&self) -> bool {
        for slot in &self.physical_slots {
            for i in 0..slot.occupants.len() {
                let (_, a0, a1) = slot.occupants[i];
                for j in (i + 1)..slot.occupants.len() {
                    let (_, b0, b1) = slot.occupants[j];
                    if a0 <= b1 && b0 <= a1 {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Errors produced during transient texture aliasing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasingError {
    /// Internal invariant violation detected while verifying interval non-overlap.
    OverlapDetected {
        /// Physical slot index.
        physical_id: u32,
    },
}

impl fmt::Display for AliasingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OverlapDetected { physical_id } => {
                write!(
                    f,
                    "aliasing safety violation: overlapping lifetimes in physical slot {physical_id}"
                )
            }
        }
    }
}

/// Plans physical transient texture aliasing over an `ExecutionPlan`.
///
/// Any resource in `descriptors` whose `lifetime != TextureLifetimeKind::Transient`
/// is guaranteed to be placed in `excluded_resources` and never aliased.
pub fn alias_transient_textures(
    plan: &ExecutionPlan,
    descriptors: &BTreeMap<ResourceId, TextureDescriptor>,
) -> Result<AliasingPlan, AliasingError> {
    // 1. Compute exact [first_seg, last_seg] liveness intervals from plan segments.
    let mut intervals: BTreeMap<ResourceId, (usize, usize)> = BTreeMap::new();
    for (seg_idx, segment) in plan.segments.iter().enumerate() {
        for use_rec in segment.all_uses() {
            let rid = use_rec.resource_id;
            if !descriptors.contains_key(&rid) {
                continue;
            }
            intervals
                .entry(rid)
                .and_modify(|span| {
                    if seg_idx < span.0 {
                        span.0 = seg_idx;
                    }
                    if seg_idx > span.1 {
                        span.1 = seg_idx;
                    }
                })
                .or_insert((seg_idx, seg_idx));
        }
    }

    // 2. Partition transient vs non-transient resources.
    let mut transients: Vec<(ResourceId, TextureDescriptor, usize, usize)> = Vec::new();
    let mut excluded_resources: Vec<ResourceId> = Vec::new();
    let mut virtual_transient_bytes = 0u64;

    for (&rid, &desc) in descriptors {
        if desc.lifetime != TextureLifetimeKind::Transient {
            excluded_resources.push(rid);
            continue;
        }
        if let Some(&(first_seg, last_seg)) = intervals.get(&rid) {
            virtual_transient_bytes =
                virtual_transient_bytes.saturating_add(desc.estimated_bytes());
            transients.push((rid, desc, first_seg, last_seg));
        }
    }

    // 3. Deterministic interval-coloring sorted by (first_seg, last_seg, resource_id).
    transients.sort_by_key(|&(rid, _, first, last)| (first, last, rid));

    let mut physical_slots: Vec<PhysicalTextureSlot> = Vec::new();
    let mut logical_to_physical: BTreeMap<ResourceId, u32> = BTreeMap::new();
    let mut slots_by_key: BTreeMap<AliasKey, Vec<usize>> = BTreeMap::new();

    for (rid, desc, first_seg, last_seg) in transients {
        let key = AliasKey {
            width: desc.width,
            height: desc.height,
            depth_or_layers: desc.depth_or_layers,
            mip_levels: desc.mip_levels,
            sample_count: desc.sample_count,
            format_id: desc.format_id,
        };

        let mut assigned_slot: Option<usize> = None;
        if let Some(candidates) = slots_by_key.get(&key) {
            for &slot_idx in candidates {
                let slot = &physical_slots[slot_idx];
                let overlaps = slot
                    .occupants
                    .iter()
                    .any(|&(_, o_first, o_last)| first_seg <= o_last && o_first <= last_seg);
                if !overlaps {
                    assigned_slot = Some(slot_idx);
                    break;
                }
            }
        }

        match assigned_slot {
            Some(slot_idx) => {
                let slot = &mut physical_slots[slot_idx];
                slot.descriptor.usage_bits |= desc.usage_bits;
                slot.occupants.push((rid, first_seg, last_seg));
                logical_to_physical.insert(rid, slot.physical_id);
            }
            None => {
                let physical_id = physical_slots.len() as u32;
                physical_slots.push(PhysicalTextureSlot {
                    physical_id,
                    descriptor: desc,
                    occupants: alloc::vec![(rid, first_seg, last_seg)],
                });
                slots_by_key
                    .entry(key)
                    .or_default()
                    .push(physical_id as usize);
                logical_to_physical.insert(rid, physical_id);
            }
        }
    }

    let physical_transient_bytes = physical_slots
        .iter()
        .map(|s| s.descriptor.estimated_bytes())
        .fold(0u64, u64::saturating_add);

    let result = AliasingPlan {
        logical_to_physical,
        physical_slots,
        excluded_resources,
        virtual_transient_bytes,
        physical_transient_bytes,
    };

    if !result.verify_no_overlaps() {
        return Err(AliasingError::OverlapDetected { physical_id: 0 });
    }
    Ok(result)
}

/// Scratch lifetimes in the texture-native post chain. Only resources considered
/// for storage reuse are tracked here, plus the protected temporal/output sinks.
/// Motion blur runs at 1:1 only. Both filter pairs use rgba16float, one mip.
fn visual_scratch_plan(width: u32, height: u32) -> Result<AliasingPlan, AliasingError> {
    use TextureLifetimeKind::{CanvasOutput, PersistentHistory, Transient};
    use f3d_core::ownership::DataVersion;
    use f3d_graph::pass::{Dispatch, Pass, PassId};
    use f3d_graph::plan::PlanSegment;
    use f3d_graph::resource::{ResourceAccess, ResourceUse, SubresourceRange};

    let mut descriptors = BTreeMap::new();
    let mut texture = |id, half: bool, lifetime| {
        let resource = ResourceId::new(id);
        let descriptor = TextureDescriptor {
            width: if half { (width / 2).max(1) } else { width },
            height: if half { (height / 2).max(1) } else { height },
            depth_or_layers: 1,
            mip_levels: 1,
            sample_count: 1,
            format_id: 1,
            bytes_per_pixel: 8,
            usage_bits: 1 | 4 | 8, // COPY_SRC | TEXTURE_BINDING | STORAGE_BINDING
            lifetime,
        };
        descriptors.insert(resource, descriptor);
        resource
    };
    let raw = texture(0, true, Transient);
    let reflection = texture(1, true, Transient);
    let upsampled = texture(2, false, Transient);
    let blurred = texture(3, false, Transient);
    let history = texture(4, false, PersistentHistory);
    texture(5, false, CanvasOutput);
    let mut segments = Vec::new();
    let mut stage = |name: &'static str, reads: &[ResourceId], writes: &[ResourceId]| {
        let id = segments.len() as u32;
        let uses = reads
            .iter()
            .chain(writes)
            .map(|&rid| {
                let mut usage = ResourceUse::texture_sampled(
                    rid,
                    DataVersion::INITIAL,
                    SubresourceRange::full_texture(),
                );
                if writes.contains(&rid) {
                    usage.access = ResourceAccess::StorageTextureWrite;
                }
                usage
            })
            .collect();
        let pass = Pass::new_compute(PassId::new(id), name)
            .with_dispatch(Dispatch::new(id, id, [1; 3], uses));
        segments.push(PlanSegment::from_pass(&pass));
    };
    stage("ssgi-bitmask", &[], &[raw]);
    stage("ssgi-temporal", &[raw], &[]);
    stage("ssr-half", &[], &[reflection]);
    stage("bilateral-up", &[reflection], &[upsampled]);
    stage("mrt-composite", &[upsampled], &[]);
    stage("tsr-taa", &[], &[history]);
    stage("motion-blur", &[history], &[blurred]);
    let plan = ExecutionPlan {
        pass_count: segments.len(),
        segments,
        canvas_epoch: None,
        split_count: 0,
        split_reasons: Vec::new(),
    };
    alias_transient_textures(&plan, &descriptors)
}

/// Bit 0 shares half-res SSGI scratch with SSR. Bit 1 shares the full-res
/// reflection with motion blur after compositing. At 1×1 the two extents
/// coincide and the planner can instead place blur in half-res SSR (bit 2).
pub fn visual_scratch_reuse(width: u32, height: u32) -> Result<u32, AliasingError> {
    if !(1..=32768).contains(&width) || !(1..=32768).contains(&height) {
        return Ok(0);
    }
    let plan = visual_scratch_plan(width, height)?;
    let slot = |i| plan.logical_to_physical.get(&ResourceId::new(i));
    let shares = |a, b| slot(a).is_some() && slot(a) == slot(b);
    Ok(u32::from(shares(0, 1)) | (u32::from(shares(2, 3)) << 1) | (u32::from(shares(1, 3)) << 2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use f3d_core::ownership::{DataVersion, Epoch};
    use f3d_graph::pass::{ColorAttachment, LoadOp, Pass, PassId, StoreOp};
    use f3d_graph::plan::PlanSegment;
    use f3d_graph::resource::{ResourceAccess, ResourceKind, ResourceUse, SubresourceRange};

    fn make_render_segment(
        pass_id: u32,
        write_tex: ResourceId,
        read_tex: Option<ResourceId>,
    ) -> PlanSegment {
        let mut pass = Pass::new_render(PassId::new(pass_id), "seg");
        pass.color_attachments.push(ColorAttachment {
            target_id: write_tex,
            view_subresource: SubresourceRange::full_texture(),
            load_op: LoadOp::Clear,
            store_op: StoreOp::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            resolve_target: None,
            canvas_epoch: None,
        });
        if let Some(rt) = read_tex {
            let draw = f3d_graph::pass::Draw::new(
                pass_id,
                0,
                3,
                0,
                alloc::vec![ResourceUse {
                    resource_id: rt,
                    kind: ResourceKind::Texture,
                    version: DataVersion::INITIAL,
                    subresource: SubresourceRange::full_texture(),
                    access: ResourceAccess::SampledTexture,
                    byte_offset: None,
                    byte_size: None,
                    canvas_epoch: None,
                }],
            );
            pass.draws.push(draw);
        }
        PlanSegment::from_pass(&pass)
    }

    #[test]
    fn visual_scratch_excludes_canvas_and_history_and_separates_bilateral_input_output() {
        for (w, h) in [(1, 1), (33, 17), (1920, 1080)] {
            let plan = visual_scratch_plan(w, h).unwrap();
            let slot = |i| plan.logical_to_physical[&ResourceId::new(i)];
            assert_eq!(
                plan.excluded_resources,
                [ResourceId::new(4), ResourceId::new(5)]
            );
            assert!(plan.verify_no_overlaps());
            assert_ne!(slot(1), slot(2));
            assert_eq!(slot(0), slot(1));
            if (w, h) == (1, 1) {
                assert_eq!(slot(3), slot(1));
                assert_eq!(visual_scratch_reuse(w, h).unwrap(), 5);
            } else {
                assert_eq!(slot(3), slot(2));
                assert_eq!(visual_scratch_reuse(w, h).unwrap(), 3);
            }
            let pixels = u64::from(w * h + (w / 2).max(1) * (h / 2).max(1));
            assert_eq!(plan.bytes_saved(), pixels * 8);
        }
    }

    #[test]
    fn disjoint_transient_post_chain_aliases_to_two_physical_slots_and_excludes_history() {
        let t0 = ResourceId::new(10); // seg 0 -> 1
        let t1 = ResourceId::new(11); // seg 1 -> 2
        let t2 = ResourceId::new(12); // seg 2 -> 3 (disjoint from t0!)
        let history = ResourceId::new(99); // persistent TAA history: must NEVER be aliased!

        let plan = ExecutionPlan {
            segments: alloc::vec![
                make_render_segment(0, t0, None),
                make_render_segment(1, t1, Some(t0)),
                make_render_segment(2, t2, Some(t1)),
                make_render_segment(3, history, Some(t2)),
            ],
            canvas_epoch: Some(Epoch::new(1)),
            pass_count: 4,
            split_count: 0,
            split_reasons: Vec::new(),
        };

        let hdr_transient = TextureDescriptor {
            width: 1920,
            height: 1080,
            depth_or_layers: 1,
            mip_levels: 1,
            sample_count: 1,
            format_id: 1,
            bytes_per_pixel: 8, // rgba16float
            usage_bits: 0x10 | 0x04,
            lifetime: TextureLifetimeKind::Transient,
        };
        let mut hdr_history = hdr_transient;
        hdr_history.lifetime = TextureLifetimeKind::PersistentHistory;

        let mut descs = BTreeMap::new();
        descs.insert(t0, hdr_transient);
        descs.insert(t1, hdr_transient);
        descs.insert(t2, hdr_transient);
        descs.insert(history, hdr_history);

        let aliasing = alias_transient_textures(&plan, &descs).unwrap();
        assert!(aliasing.verify_no_overlaps());
        assert_eq!(aliasing.excluded_resources, alloc::vec![history]);
        assert!(!aliasing.logical_to_physical.contains_key(&history));

        // t0=[0,1], t1=[1,2], t2=[2,3] -> t0 and t2 share physical slot 0, t1 uses slot 1!
        assert_eq!(aliasing.physical_slots.len(), 2);
        assert_eq!(
            aliasing.logical_to_physical[&t0],
            aliasing.logical_to_physical[&t2]
        );
        assert_ne!(
            aliasing.logical_to_physical[&t0],
            aliasing.logical_to_physical[&t1]
        );
        assert_eq!(aliasing.bytes_saved(), hdr_transient.estimated_bytes());
    }
}
