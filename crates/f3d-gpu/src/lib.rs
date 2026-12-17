//! `f3d-gpu`: Pure-Rust WebGPU resource lifecycle registry, persistent staging rings,
//! unified geometry megabuffer sub-allocator, GPU-driven indirect draw/cull bucket
//! planning, transient texture aliasing, and first-backend fault-injection lifecycle
//! contracts (queued-effect commit boundaries, LIFO error scopes, device-loss recovery,
//! and submission-epoch credit window).
//!
//! Position in dependency direction: `f3d-core`, `f3d-graph` <- `f3d-gpu`.
//! Strictly `#![forbid(unsafe_code)]`, `no_std + alloc`, zero browser/driver FFI.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod aliasing;
pub mod buckets_and_bundles;
pub mod fault_lifecycle;
pub mod indirect_cull;
pub mod megabuffer;
pub mod resources;
pub mod route_attribution;
pub mod staging_ring;
pub mod telemetry;
pub mod uniform_arena;

pub use aliasing::{
    AliasingError, AliasingPlan, PhysicalTextureSlot, TextureDescriptor, TextureLifetimeKind,
    alias_transient_textures,
};
pub use buckets_and_bundles::{
    BindingStrategy, BundleLookupOutcome, DrawBucket, DrawBucketKey, DrawItemSpec,
    InstancingDecision, InstancingRefusalReason, MergedUploadRange, OrderingClass,
    RenderBundleCache, RenderBundleKey, RenderPassStateCache, check_automatic_instancing_legality,
    organize_draw_buckets, plan_cost_guided_upload_ranges,
};
pub use fault_lifecycle::{
    ALL_LIFECYCLE_ACTIONS, ALL_LIFECYCLE_BOUNDARIES, CancelBoundary, CreditWindowError,
    DeviceErrorEvent, EpochAckSummary, ErrorScopeFilter, ErrorScopeSerializer, GpuJob,
    GpuJobOutcome, GpuJobState, LifecycleBoundary, LifecycleFaultAction, LifecycleScenario,
    LifecycleScenarioOutcome, LossRecoveryClass, StateClassEntry, SubmissionEpochTracker,
    TransferDestinationKind, canonical_device_loss_state_table, generate_lifecycle_matrix,
    verify_lifecycle_matrix_outcomes,
};
pub use indirect_cull::{
    AlphaMode, BucketSummary, CullBucketKey, CullFlag, CullPlan, FrontFaceWinding, GpuCullObject,
    IndirectBucketPlanner, IndirectDrawSubmission, IndirectFirstInstancePath, IndirectPlanCost,
    TextureArrayGroup, TextureSlotSpec, group_compatible_texture_slots,
};
pub use megabuffer::{MegabufferAllocation, MegabufferError, MegabufferPool, MegabufferStats};
pub use resources::{
    GpuResourceKind, GpuResourceRegistry, PipelineVariantCache, ResourceError, ResourceEvent,
    ResourceId, ResourceLifecycleState, ThreePoolMemoryBudgets,
};
pub use route_attribution::{
    AttributionViolation, ExecutionLane, F3D_ROUTE_LANE_GLOBAL, NativeGlContextProof,
    RouteAttributionTracker, RouteCounts, SubmissionAttribution, SubmissionRoute, expect_native_gl,
};
pub use staging_ring::{StagingRing, StagingRingError, StagingSlice};
pub use telemetry::{
    F3D_HOST_TELEMETRY_GLOBAL, F3D_TELEMETRY_NAMESPACE, F3dActualGpuCounters, FrameTelemetryEntry,
    GpuTimestampCapability, GpuTimestampUnavailableReason, GpuTimingSample, SourceLogicalInfo,
    TelemetryMeasurementKind, TelemetryRing, TelemetrySamplingMode,
};
pub use uniform_arena::{
    UniformArenaError, UniformPageAllocator, UniformPageRun, UniformPageSlice,
};
