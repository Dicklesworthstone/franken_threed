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

pub mod hierarchy;
// The browser runtime enables std; this kernel needs its exact sqrt/floor
// primitives rather than introducing approximations into no_std builds.
#[cfg(feature = "std")]
pub mod marching_cubes;
pub mod scene_state;
pub mod simd_compose;
pub mod skeleton;
pub mod transform_batch;

pub use hierarchy::{HierarchyError, HierarchySolveStats, TransformHierarchy};
#[cfg(feature = "std")]
pub use marching_cubes::{MarchingCubesError, marching_cubes_field};
pub use scene_state::{AffineDeltaRecord, PropagationStats, SceneError, SceneState};
pub use simd_compose::{
    ComposeMode, SimdComposeError, batch_compose_f64_scalar, batch_compose_f64_simd,
};
pub use skeleton::{
    SkeletonBatchError, evaluate_skeleton_palette_affine, evaluate_skeleton_palette_mat4,
};
pub use transform_batch::{
    TRANSFORM_BATCH_STRIDE, TransformBatchError, update_transform_batch, update_transform_batch_owned,
};
