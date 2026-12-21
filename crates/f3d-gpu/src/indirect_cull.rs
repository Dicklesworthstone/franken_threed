//! GPU-driven canonical pipeline bucketing and indirect cull/draw planning.
//!
//! Produces deterministic sorted draw buckets, 20-byte `DrawIndexedIndirectArgs`,
//! and 64-byte WGSL-aligned `GpuCullObject` records consumed by compute frustum
//! and Hi-Z occlusion culling passes (`gpu_hiz_cull.mjs`).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::layout::{DrawIndexedIndirectArgs, LayoutError};

/// Capability-gated strategy for supplying per-slot `object_slot` indices to indirect draws (`F3D-08.6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IndirectFirstInstancePath {
    /// Device supports WebGPU `indirect-first-instance`; `DrawIndexedIndirectArgs::first_instance` carries `object_slot`.
    NativeFirstInstance,
    /// Device lacks `indirect-first-instance`; `first_instance` stays `0` and shaders read `slot_object_bases[draw_slot] + instance_index`.
    BucketBaseFallback,
}

/// Explicit submission & validation cost accounting for indirect draw plans (`F3D-08.6`).
///
/// Conservative zero-instance indirect slots still incur GPU validation/submission cost
/// and are counted separately from active slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IndirectPlanCost {
    /// Total indirect draw slots submitted (active + zero-instance).
    pub total_indirect_slots: u32,
    /// Slots with `instance_count > 0`.
    pub active_slots: u32,
    /// Slots with `instance_count == 0` (conservative zero-instance slots whose cost still counts).
    pub zero_instance_slots: u32,
    /// Chosen capability-gated `firstInstance` path.
    pub path: Option<IndirectFirstInstancePath>,
}

/// Texture binding metadata used for bounded, format-compatible texture-array grouping (`F3D-08.6`).
///
/// Never assumes arbitrary bindless texture access: only textures sharing `(format_id, width, height, mip_levels)`
/// may share a bounded `texture_2d_array` up to `max_array_layers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureSlotSpec {
    /// Caller texture handle ID.
    pub texture_id: u32,
    /// Canonical pixel format discriminant.
    pub format_id: u16,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Mipmap level count.
    pub mip_levels: u16,
}

/// One bounded compatible texture-array group emitted by [`group_compatible_texture_slots`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureArrayGroup {
    /// Shared canonical format ID.
    pub format_id: u16,
    /// Shared width in texels.
    pub width: u32,
    /// Shared height in texels.
    pub height: u32,
    /// Shared mipmap level count.
    pub mip_levels: u16,
    /// Member `texture_id`s packed as layers `0..texture_ids.len()` (`<= max_array_layers`).
    pub texture_ids: Vec<u32>,
}

/// Groups textures into bounded `texture_2d_array` groups with compatible `(format, width, height, mip_levels)`.
///
/// Enforces `max_array_layers >= 1` and splits oversized groups so no path requires bindless texture arrays.
#[must_use]
pub fn group_compatible_texture_slots(
    textures: &[TextureSlotSpec],
    max_array_layers: usize,
) -> Vec<TextureArrayGroup> {
    let cap = max_array_layers.max(1);
    let mut by_key: BTreeMap<(u16, u32, u32, u16), Vec<u32>> = BTreeMap::new();
    for t in textures {
        by_key
            .entry((t.format_id, t.width, t.height, t.mip_levels))
            .or_default()
            .push(t.texture_id);
    }

    let mut groups = Vec::new();
    for ((format_id, width, height, mip_levels), mut ids) in by_key {
        ids.sort_unstable();
        ids.dedup();
        for chunk in ids.chunks(cap) {
            groups.push(TextureArrayGroup {
                format_id,
                width,
                height,
                mip_levels,
                texture_ids: chunk.to_vec(),
            });
        }
    }
    groups
}

/// Alpha blending category determining render bucket compatibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AlphaMode {
    /// Fully opaque geometry (eligible for early-Z and Hi-Z occlusion).
    Opaque = 0,
    /// Alpha-tested cutout geometry.
    Mask = 1,
    /// Blended transparent geometry (sorted back-to-front, excluded from Hi-Z occluders).
    Blend = 2,
}

/// Polygon front-face winding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontFaceWinding {
    /// Counter-clockwise front faces (Three.js default).
    Ccw = 0,
    /// Clockwise front faces (negative-determinant mirrored transforms).
    Cw = 1,
}

/// Canonical bucket key grouping draws that can execute under a single bound pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CullBucketKey {
    /// Alpha pass ordering bucket (opaque < mask < blend).
    pub alpha_mode: AlphaMode,
    /// Compiled render pipeline identifier.
    pub pipeline_id: u32,
    /// Bind group layout compatibility identifier.
    pub bind_group_layout_id: u32,
    /// Winding order (handles negative-scale mirroring cleanly).
    pub winding: FrontFaceWinding,
    /// Double-sided culling flag (`true` = `cullMode: "none"`).
    pub double_sided: bool,
}

/// Bitflags packed into `GpuCullObject::flags`.
pub struct CullFlag;

impl CullFlag {
    /// Object is visible and eligible to draw.
    pub const VISIBLE: u32 = 1 << 0;
    /// Object participates in Hi-Z occlusion testing.
    pub const OCCLUSION_TEST: u32 = 1 << 1;
    /// Object casts shadows into shadow maps.
    pub const CAST_SHADOW: u32 = 1 << 2;
    /// Object uses negative-determinant world transform.
    pub const NEGATIVE_SCALE: u32 = 1 << 3;
}

/// 64-byte WGSL-aligned GPU culling object record (4 x `vec4` stride = 64 bytes).
///
/// Exact WGSL struct counterpart:
/// ```wgsl
/// struct GpuCullObject {
///   bound_sphere: vec4<f32>,   // xyz = world center, w = world radius
///   index_count: u32,
///   first_index: u32,
///   base_vertex: i32,
///   bucket_id: u32,
///   object_slot: u32,
///   material_id: u32,
///   flags: u32,
///   lod_threshold: f32,
///   aabb_extent: vec4<f32>,    // xyz = half-extents, w = instance_count
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpuCullObject {
    /// World-space bounding sphere `(cx, cy, cz, radius)`.
    pub bound_sphere: [f32; 4],
    /// Number of indices in the megabuffer index range.
    pub index_count: u32,
    /// First index in the unified megabuffer index buffer.
    pub first_index: u32,
    /// Signed base vertex offset in the unified megabuffer vertex buffer.
    pub base_vertex: i32,
    /// Target canonical pipeline bucket index.
    pub bucket_id: u32,
    /// Scene SoA transform slot index.
    pub object_slot: u32,
    /// Material parameter table index.
    pub material_id: u32,
    /// Bitmask of [`CullFlag`] values.
    pub flags: u32,
    /// Screen-space coverage / LOD switch threshold.
    pub lod_threshold: f32,
    /// World AABB half-extents `(hx, hy, hz)` and base `instance_count` in `.w`.
    pub aabb_extent: [f32; 4],
}

impl GpuCullObject {
    /// Exact byte size matching WGSL 16-byte alignment (64 bytes).
    pub const BYTE_SIZE: usize = 64;

    /// Safe little-endian serialization into a 64-byte slice (zero `unsafe`).
    pub fn write_to_slice(&self, out: &mut [u8]) -> Result<(), LayoutError> {
        if out.len() < Self::BYTE_SIZE {
            return Err(LayoutError::BufferTooSmall {
                required: Self::BYTE_SIZE,
                provided: out.len(),
            });
        }
        for i in 0..4 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&self.bound_sphere[i].to_le_bytes());
        }
        out[16..20].copy_from_slice(&self.index_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.first_index.to_le_bytes());
        out[24..28].copy_from_slice(&self.base_vertex.to_le_bytes());
        out[28..32].copy_from_slice(&self.bucket_id.to_le_bytes());
        out[32..36].copy_from_slice(&self.object_slot.to_le_bytes());
        out[36..40].copy_from_slice(&self.material_id.to_le_bytes());
        out[40..44].copy_from_slice(&self.flags.to_le_bytes());
        out[44..48].copy_from_slice(&self.lod_threshold.to_le_bytes());
        for i in 0..4 {
            out[48 + i * 4..52 + i * 4].copy_from_slice(&self.aabb_extent[i].to_le_bytes());
        }
        Ok(())
    }
}

/// Input draw submission fed into [`IndirectBucketPlanner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndirectDrawSubmission {
    /// Pipeline & render state bucket key.
    pub bucket: CullBucketKey,
    /// World bounding sphere `(cx, cy, cz, radius)`.
    pub bound_sphere: [f32; 4],
    /// World AABB half-extents `(hx, hy, hz)`.
    pub aabb_half_extents: [f32; 3],
    /// Number of indices to draw.
    pub index_count: u32,
    /// Starting index in megabuffer.
    pub first_index: u32,
    /// Signed base vertex offset in megabuffer.
    pub base_vertex: i32,
    /// Instance count (`>= 1`).
    pub instance_count: u32,
    /// Scene SoA transform slot.
    pub object_slot: u32,
    /// Material table index.
    pub material_id: u32,
    /// [`CullFlag`] bitmask.
    pub flags: u32,
    /// LOD screen-space radius threshold.
    pub lod_threshold: f32,
}

/// Per-bucket slice into the contiguous indirect draw argument buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BucketSummary {
    /// Assigned dense bucket index.
    pub bucket_id: u32,
    /// Canonical pipeline state key.
    pub key: CullBucketKey,
    /// Starting index in `CullPlan::indirect_args` and `CullPlan::cull_objects`.
    pub first_command: u32,
    /// Number of commands belonging to this bucket.
    pub command_count: u32,
    /// Byte offset inside the `DrawIndexedIndirectArgs` GPU buffer (`first_command * 20`).
    pub indirect_byte_offset: u64,
}

/// Compiled GPU-driven indirect draw plan emitted by [`IndirectBucketPlanner::build`].
#[derive(Clone, Debug, PartialEq)]
pub struct CullPlan {
    /// Canonical sorted buckets (one pipeline bind per bucket).
    pub buckets: Vec<BucketSummary>,
    /// 64-byte cull records aligned 1:1 with `indirect_args`.
    pub cull_objects: Vec<GpuCullObject>,
    /// Initial 20-byte `DrawIndexedIndirectArgs` (populated or overwritten by compute cull).
    pub indirect_args: Vec<DrawIndexedIndirectArgs>,
    /// Per-slot base `object_slot` indices aligned 1:1 with `indirect_args` for
    /// `BucketBaseFallback` when WebGPU `indirect-first-instance` is unavailable.
    pub slot_object_bases: Vec<u32>,
    /// Explicit slot & zero-instance cost accounting plus chosen capability path (`F3D-08.6`).
    pub cost: IndirectPlanCost,
}

impl CullPlan {
    /// Serializes all `cull_objects` into contiguous little-endian GPU bytes (64 bytes/object).
    #[must_use]
    pub fn serialize_cull_objects(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; self.cull_objects.len() * GpuCullObject::BYTE_SIZE];
        for (i, obj) in self.cull_objects.iter().enumerate() {
            let base = i * GpuCullObject::BYTE_SIZE;
            let _ = obj.write_to_slice(&mut bytes[base..base + GpuCullObject::BYTE_SIZE]);
        }
        bytes
    }

    /// Serializes all `indirect_args` into contiguous little-endian GPU bytes (20 bytes/command).
    #[must_use]
    pub fn serialize_indirect_args(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; self.indirect_args.len() * DrawIndexedIndirectArgs::BYTE_SIZE];
        for (i, cmd) in self.indirect_args.iter().enumerate() {
            let base = i * DrawIndexedIndirectArgs::BYTE_SIZE;
            let _ = cmd.write_to_slice(&mut bytes[base..base + DrawIndexedIndirectArgs::BYTE_SIZE]);
        }
        bytes
    }
}

/// Deterministic canonical bucket planner for indirect GPU-driven rendering.
#[derive(Default)]
pub struct IndirectBucketPlanner {
    submissions: Vec<IndirectDrawSubmission>,
}

impl IndirectBucketPlanner {
    /// Creates an empty planner.
    #[must_use]
    pub fn new() -> Self {
        Self {
            submissions: Vec::new(),
        }
    }

    /// Appends a draw submission to the frame plan.
    pub fn push(&mut self, submission: IndirectDrawSubmission) {
        self.submissions.push(submission);
    }

    /// Clears submissions while keeping allocated capacity for the next frame.
    pub fn clear(&mut self) {
        self.submissions.clear();
    }

    /// Sorts submissions into minimal pipeline-switch buckets and emits packed GPU buffers
    /// assuming native `indirect-first-instance` support (use [`Self::build_with_capability`]
    /// to gate on the device's actual capability record).
    #[must_use]
    pub fn build(&self) -> CullPlan {
        self.build_with_capability(true)
    }

    /// Sorts submissions into minimal pipeline-switch buckets and emits capability-gated
    /// packed GPU buffers (`F3D-08.6`):
    /// - `supports_indirect_first_instance == true`: `first_instance = object_slot` (`NativeFirstInstance`).
    /// - `supports_indirect_first_instance == false`: `first_instance = 0` (`BucketBaseFallback`),
    ///   with `slot_object_bases[i] = object_slot` for shader bucket-base lookup.
    #[must_use]
    pub fn build_with_capability(&self, supports_indirect_first_instance: bool) -> CullPlan {
        let mut sorted = self.submissions.clone();
        sorted.sort_by_key(|s| (s.bucket, s.material_id, s.object_slot));

        let path = if supports_indirect_first_instance {
            IndirectFirstInstancePath::NativeFirstInstance
        } else {
            IndirectFirstInstancePath::BucketBaseFallback
        };

        let mut buckets: Vec<BucketSummary> = Vec::new();
        let mut cull_objects = Vec::with_capacity(sorted.len());
        let mut indirect_args = Vec::with_capacity(sorted.len());
        let mut slot_object_bases = Vec::with_capacity(sorted.len());
        let mut active_slots = 0u32;
        let mut zero_instance_slots = 0u32;

        for (cmd_idx, sub) in sorted.iter().enumerate() {
            let bucket_id = match buckets.last_mut() {
                Some(last) if last.key == sub.bucket => {
                    last.command_count += 1;
                    last.bucket_id
                }
                _ => {
                    let id = buckets.len() as u32;
                    buckets.push(BucketSummary {
                        bucket_id: id,
                        key: sub.bucket,
                        first_command: cmd_idx as u32,
                        command_count: 1,
                        indirect_byte_offset: (cmd_idx as u64)
                            * (DrawIndexedIndirectArgs::BYTE_SIZE as u64),
                    });
                    id
                }
            };

            let instances = sub.instance_count;
            let initial_visible_instances = if (sub.flags & CullFlag::VISIBLE) != 0 {
                instances
            } else {
                0
            };
            if initial_visible_instances > 0 {
                active_slots = active_slots.saturating_add(1);
            } else {
                zero_instance_slots = zero_instance_slots.saturating_add(1);
            }

            cull_objects.push(GpuCullObject {
                bound_sphere: sub.bound_sphere,
                index_count: sub.index_count,
                first_index: sub.first_index,
                base_vertex: sub.base_vertex,
                bucket_id,
                object_slot: sub.object_slot,
                material_id: sub.material_id,
                flags: sub.flags,
                lod_threshold: sub.lod_threshold,
                aabb_extent: [
                    sub.aabb_half_extents[0],
                    sub.aabb_half_extents[1],
                    sub.aabb_half_extents[2],
                    instances as f32,
                ],
            });
            slot_object_bases.push(sub.object_slot);
            indirect_args.push(DrawIndexedIndirectArgs {
                index_count: sub.index_count,
                instance_count: initial_visible_instances,
                first_index: sub.first_index,
                base_vertex: sub.base_vertex,
                first_instance: if supports_indirect_first_instance {
                    sub.object_slot
                } else {
                    0
                },
            });
        }

        let cost = IndirectPlanCost {
            total_indirect_slots: indirect_args.len() as u32,
            active_slots,
            zero_instance_slots,
            path: Some(path),
        };

        CullPlan {
            buckets,
            cull_objects,
            indirect_args,
            slot_object_bases,
            cost,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bucketing_sorts_opaque_before_blend_and_serializes_exact_abi() {
        let mut planner = IndirectBucketPlanner::new();
        let blend_key = CullBucketKey {
            alpha_mode: AlphaMode::Blend,
            pipeline_id: 2,
            bind_group_layout_id: 1,
            winding: FrontFaceWinding::Ccw,
            double_sided: true,
        };
        let opaque_key = CullBucketKey {
            alpha_mode: AlphaMode::Opaque,
            pipeline_id: 5,
            bind_group_layout_id: 1,
            winding: FrontFaceWinding::Ccw,
            double_sided: false,
        };

        planner.push(IndirectDrawSubmission {
            bucket: blend_key,
            bound_sphere: [0.0, 0.0, -4.0, 1.0],
            aabb_half_extents: [1.0, 1.0, 1.0],
            index_count: 36,
            first_index: 120,
            base_vertex: 24,
            instance_count: 1,
            object_slot: 10,
            material_id: 3,
            flags: CullFlag::VISIBLE,
            lod_threshold: 0.0,
        });
        planner.push(IndirectDrawSubmission {
            bucket: opaque_key,
            bound_sphere: [2.0, 1.0, -5.0, 2.0],
            aabb_half_extents: [2.0, 1.0, 2.0],
            index_count: 120,
            first_index: 0,
            base_vertex: 0,
            instance_count: 4,
            object_slot: 7,
            material_id: 1,
            flags: CullFlag::VISIBLE | CullFlag::OCCLUSION_TEST | CullFlag::CAST_SHADOW,
            lod_threshold: 0.01,
        });
        planner.push(IndirectDrawSubmission {
            bucket: opaque_key,
            bound_sphere: [-2.0, 1.0, -5.0, 1.5],
            aabb_half_extents: [1.5, 1.5, 1.5],
            index_count: 60,
            first_index: 120,
            base_vertex: 100,
            instance_count: 1,
            object_slot: 2,
            material_id: 1,
            flags: CullFlag::VISIBLE | CullFlag::OCCLUSION_TEST,
            lod_threshold: 0.01,
        });

        let plan = planner.build();
        assert_eq!(plan.buckets.len(), 2);
        assert_eq!(plan.buckets[0].key, opaque_key);
        assert_eq!(plan.buckets[0].first_command, 0);
        assert_eq!(plan.buckets[0].command_count, 2);
        assert_eq!(plan.buckets[0].indirect_byte_offset, 0);
        assert_eq!(plan.buckets[1].key, blend_key);
        assert_eq!(plan.buckets[1].first_command, 2);
        assert_eq!(plan.buckets[1].command_count, 1);
        assert_eq!(plan.buckets[1].indirect_byte_offset, 40);

        let cull_bytes = plan.serialize_cull_objects();
        let arg_bytes = plan.serialize_indirect_args();
        assert_eq!(cull_bytes.len(), 3 * 64);
        assert_eq!(arg_bytes.len(), 3 * 20);
        // Verify deterministic sorting inside bucket 0: object_slot 2 before object_slot 7
        assert_eq!(plan.cull_objects[0].object_slot, 2);
        assert_eq!(plan.cull_objects[1].object_slot, 7);
    }

    #[test]
    fn capability_gating_switches_first_instance_and_accounts_zero_instance_slots() {
        let mut planner = IndirectBucketPlanner::new();
        let key = CullBucketKey {
            alpha_mode: AlphaMode::Opaque,
            pipeline_id: 1,
            bind_group_layout_id: 1,
            winding: FrontFaceWinding::Ccw,
            double_sided: false,
        };
        // Two visible slots + one hidden (zero-instance) slot:
        for (slot, flags) in [(5u32, CullFlag::VISIBLE), (9, CullFlag::VISIBLE), (12, 0)] {
            planner.push(IndirectDrawSubmission {
                bucket: key,
                bound_sphere: [0.0, 0.0, 0.0, 1.0],
                aabb_half_extents: [1.0, 1.0, 1.0],
                index_count: 36,
                first_index: 0,
                base_vertex: 0,
                instance_count: 1,
                object_slot: slot,
                material_id: 0,
                flags,
                lod_threshold: 0.0,
            });
        }

        let native = planner.build_with_capability(true);
        assert_eq!(
            native.cost.path,
            Some(IndirectFirstInstancePath::NativeFirstInstance)
        );
        assert_eq!(native.cost.total_indirect_slots, 3);
        assert_eq!(native.cost.active_slots, 2);
        assert_eq!(native.cost.zero_instance_slots, 1);
        assert_eq!(
            native
                .indirect_args
                .iter()
                .map(|a| a.first_instance)
                .collect::<Vec<_>>(),
            vec![5, 9, 12]
        );

        let fallback = planner.build_with_capability(false);
        assert_eq!(
            fallback.cost.path,
            Some(IndirectFirstInstancePath::BucketBaseFallback)
        );
        assert_eq!(fallback.cost.total_indirect_slots, 3);
        assert_eq!(fallback.cost.active_slots, 2);
        assert_eq!(fallback.cost.zero_instance_slots, 1);
        assert!(fallback.indirect_args.iter().all(|a| a.first_instance == 0));
        assert_eq!(fallback.slot_object_bases, vec![5, 9, 12]);
    }

    #[test]
    fn bounded_texture_array_grouping_separates_formats_sizes_and_splits_oversized_batches() {
        let specs = vec![
            TextureSlotSpec {
                texture_id: 3,
                format_id: 1,
                width: 512,
                height: 512,
                mip_levels: 10,
            },
            TextureSlotSpec {
                texture_id: 1,
                format_id: 1,
                width: 512,
                height: 512,
                mip_levels: 10,
            },
            TextureSlotSpec {
                texture_id: 2,
                format_id: 1,
                width: 512,
                height: 512,
                mip_levels: 10,
            },
            TextureSlotSpec {
                texture_id: 4,
                format_id: 2,
                width: 512,
                height: 512,
                mip_levels: 10,
            },
            TextureSlotSpec {
                texture_id: 5,
                format_id: 1,
                width: 256,
                height: 256,
                mip_levels: 9,
            },
        ];
        // Cap array layers at 2 -> the 3 compatible 512x512 format-1 textures split into [1,2] and [3].
        let groups = group_compatible_texture_slots(&specs, 2);
        assert_eq!(groups.len(), 4);
        assert!(groups.iter().all(|g| g.texture_ids.len() <= 2));
        assert_eq!(groups[0].texture_ids, vec![5]);
        assert_eq!(groups[1].texture_ids, vec![1, 2]);
        assert_eq!(groups[2].texture_ids, vec![3]);
        assert_eq!(groups[3].texture_ids, vec![4]);
    }
}
