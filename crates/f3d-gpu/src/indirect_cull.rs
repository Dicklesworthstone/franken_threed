//! GPU-driven canonical pipeline bucketing and indirect cull/draw planning.
//!
//! Produces deterministic sorted draw buckets, 20-byte `DrawIndexedIndirectArgs`,
//! and 64-byte WGSL-aligned `GpuCullObject` records consumed by compute frustum
//! and Hi-Z occlusion culling passes (`gpu_hiz_cull.mjs`).

use alloc::vec;
use alloc::vec::Vec;

use f3d_core::layout::{DrawIndexedIndirectArgs, LayoutError};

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

    /// Sorts submissions into minimal pipeline-switch buckets and emits packed GPU buffers.
    #[must_use]
    pub fn build(&self) -> CullPlan {
        let mut sorted = self.submissions.clone();
        sorted.sort_by_key(|s| (s.bucket, s.material_id, s.object_slot));

        let mut buckets: Vec<BucketSummary> = Vec::new();
        let mut cull_objects = Vec::with_capacity(sorted.len());
        let mut indirect_args = Vec::with_capacity(sorted.len());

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
                        indirect_byte_offset: (cmd_idx as u64) * (DrawIndexedIndirectArgs::BYTE_SIZE as u64),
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
            indirect_args.push(DrawIndexedIndirectArgs {
                index_count: sub.index_count,
                instance_count: initial_visible_instances,
                first_index: sub.first_index,
                base_vertex: sub.base_vertex,
                first_instance: sub.object_slot,
            });
        }

        CullPlan {
            buckets,
            cull_objects,
            indirect_args,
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
}
