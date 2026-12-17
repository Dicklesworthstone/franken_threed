//! `f3d-scene`: Packed Structure-of-Arrays (SoA) scene state, dirty-root
//! transform propagation, world-bound refitting, sparse GPU delta packing,
//! frustum culling queries, incremental forest hierarchies, SIMD batch
//! composition, and skeleton palette evaluation.
//!
//! Position in dependency direction: `f3d-core`, `f3d-math` <- `f3d-scene`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod attribute_history;
pub mod asset_ao_bake;
pub mod bvh;
pub mod csm_cache;
pub mod deps;
pub mod hierarchy;
pub mod marching_cubes;
#[cfg(feature = "std")]
mod marching_cubes_field;
pub mod marching_cubes_tables;
pub mod marching_cubes_upload;
pub mod scene_state;
pub mod simd_compose;
pub mod skeleton;
pub mod transform_batch;

pub use attribute_history::{
    AttributeHistory, ByteRange, PlannedUploadSlice, ReplicaGpuHistory, ReplicaUploadResult,
    UploadFillSource,
};
pub use asset_ao_bake::{
    ChannelABakeConfig, ChannelABakePreset, ChannelABakeResult, ChannelASample, ComposedGiSample,
    bake_atlas_uv1_channel_a, bake_vertices_channel_a, compose_channel_a_with_ssgi,
    decode_oct_normal_u8, encode_oct_normal_u8, jimenez_multibounce_ao, offset_ray_origin_wb,
    validate_non_overlapping_uv1,
};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub use asset_ao_bake::bake_vertices_channel_a_parallel;
pub use bvh::{
    BvhMetrics, BvhObjectEntry, BvhObjectKind, BvhRebuildReason, DEFAULT_REBUILD_SAH_RATIO,
    RaycastHit, SceneBvh, TriangleBvh, TriangleHit, TrianglePrim, sort_raycast_hits_r186,
};
pub use csm_cache::{
    CSM_CASCADE_COUNT, CascadeFramePlan, CascadeSampleSource, CascadeScrollUpdate, CasterClass,
    CasterMobilityState, CsmFramePlan, CsmStaticCacheState, DEFAULT_GUARD_BAND_FACTORS,
    GuardBandCascadeState, PROMOTION_BACKOFF_FRAMES,
};
pub use deps::{
    ConsumedVersions, DependencyFrameStats, DependencyKind, DerivedTarget, DirtyBitset,
    PrecomputedUpdateClass, SemanticDependencyGraph, StructuralEvent,
};
pub use hierarchy::{HierarchyError, HierarchySolveStats, TransformHierarchy};
pub use marching_cubes::{
    AttributeDirtyFlags, DEFAULT_ISOLATION, DEFAULT_MAX_POLY_COUNT, DrawRange, MarchingCubesKernel,
    MarchingCubesUpdateReport,
};
#[cfg(feature = "std")]
pub use marching_cubes::{MarchingCubesError, marching_cubes_field};
pub use marching_cubes_upload::{
    MarchingCubesUploadFrame, MarchingCubesUploadPlanner, MarchingCubesUploadPolicy,
};
pub use scene_state::{
    AffineDeltaRecord, MotionAffineRecord, PropagationStats, SceneError, SceneState,
};
pub use simd_compose::{
    ComposeMode, SimdComposeError, batch_compose_f64_scalar, batch_compose_f64_simd,
};
pub use skeleton::{
    SkeletonBatchError, evaluate_skeleton_palette_affine, evaluate_skeleton_palette_mat4,
};
pub use transform_batch::{
    TRANSFORM_BATCH_STRIDE, TransformBatchError, update_transform_batch,
    update_transform_batch_owned,
};
