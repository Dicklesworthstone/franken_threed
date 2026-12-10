//! `f3d-gpu`: Pure-Rust WebGPU resource allocators, persistent staging rings,
//! GPU-driven indirect draw/cull bucket planning, and transient texture aliasing.
//!
//! Position in dependency direction: `f3d-core`, `f3d-graph` <- `f3d-gpu`.
//! Strictly `#![forbid(unsafe_code)]`, `no_std + alloc`, zero browser/driver FFI.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod aliasing;
pub mod indirect_cull;
pub mod megabuffer;
pub mod staging_ring;
pub mod uniform_arena;

pub use aliasing::{
    AliasingError, AliasingPlan, PhysicalTextureSlot, TextureDescriptor, TextureLifetimeKind,
    alias_transient_textures,
};
pub use indirect_cull::{
    AlphaMode, BucketSummary, CullBucketKey, CullFlag, CullPlan, FrontFaceWinding, GpuCullObject,
    IndirectBucketPlanner, IndirectDrawSubmission,
};
pub use megabuffer::{MegabufferAllocation, MegabufferError, MegabufferPool, MegabufferStats};
pub use staging_ring::{StagingRing, StagingRingError, StagingSlice};
pub use uniform_arena::{UniformArenaError, UniformPageAllocator, UniformPageRun, UniformPageSlice};
