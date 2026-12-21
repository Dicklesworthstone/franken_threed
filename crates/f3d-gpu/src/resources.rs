//! Generation-checked GPU resource lifecycle registry, separate three-pool memory
//! budgets (CPU/Wasm, upload staging, GPU allocation), LRU pipeline-variant cache
//! with failed-compile rejection, and bundle-reference eviction safety
//! (Plan §6.5, §11.5, §11.7, §12.2, §12.5; Bead `F3D-07.1` / `2v8.1`).

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::handle::DeviceGeneration;
use f3d_core::ownership::Epoch;

/// Kind of managed WebGPU resource.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GpuResourceKind {
    /// `GPUBuffer`
    Buffer,
    /// `GPUTexture`
    Texture,
    /// `GPUSampler`
    Sampler,
    /// `GPUBindGroupLayout`
    BindGroupLayout,
    /// `GPUBindGroup`
    BindGroup,
    /// `GPURenderPipeline` or `GPUComputePipeline`
    Pipeline,
    /// `GPURenderBundle`
    RenderBundle,
}

/// Explicit 5-state lifecycle for every managed GPU resource (Plan §11.4, Bead `07.1`).
///
/// Legal forward transitions:
/// `CpuExists` → `GpuAllocated` → `Initialized` → `SubmittedInUse` → `Retired`
/// (`Initialized` → `Retired` and `GpuAllocated` → `Retired` are also legal on teardown,
/// and `SubmittedInUse` → `Initialized` after completion ack; `Retired` is strictly terminal!).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResourceLifecycleState {
    /// CPU metadata exists; GPU object not yet created.
    CpuExists,
    /// GPU allocation created on `device_generation`; contents uninitialized.
    GpuAllocated,
    /// GPU contents initialized and ready to bind/encode.
    Initialized,
    /// Referenced by an in-flight submitted command buffer (cannot be destroyed/recycled).
    SubmittedInUse {
        /// Submission epoch keeping this resource alive.
        epoch: Epoch,
    },
    /// Permanently retired and destroyed (terminal state; never resurrected).
    Retired,
}

/// Generation-checked resource identifier within [`GpuResourceRegistry`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResourceId {
    /// Dense slot index.
    pub slot: u32,
    /// Slot reuse generation preventing ABA collisions.
    pub slot_generation: u32,
    /// Owning GPU device generation (invalidated immediately on device loss).
    pub device_generation: DeviceGeneration,
}

/// Errors produced by [`GpuResourceRegistry`] and [`PipelineVariantCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResourceError {
    /// Resource handle belongs to a lost/previous device generation.
    StaleDeviceGeneration {
        /// Handle's device generation.
        handle_gen: DeviceGeneration,
        /// Current active device generation.
        active_gen: DeviceGeneration,
    },
    /// Handle slot index or slot generation is unknown or stale.
    InvalidHandle,
    /// Attempted an illegal lifecycle state transition.
    IllegalTransition {
        /// Current state.
        from: ResourceLifecycleState,
        /// Attempted target state.
        to: ResourceLifecycleState,
    },
    /// Resource is still referenced by an unretired submission or live render bundle.
    ResourceInUse {
        /// Human-readable rationale.
        reason: String,
    },
    /// Memory budget exceeded — triggers backpressure rather than unbounded allocation.
    BudgetExceeded {
        /// Pool name (`"cpu_wasm"`, `"upload_staging"`, `"gpu_allocation"`).
        pool: &'static str,
        /// Requested bytes.
        requested: u64,
        /// Currently used bytes.
        used: u64,
        /// Configured budget ceiling.
        limit: u64,
    },
    /// Device generation counter exhausted (`u32::MAX`).
    GenerationOverflow,
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleDeviceGeneration {
                handle_gen,
                active_gen,
            } => write!(
                f,
                "stale GPU device generation: handle gen {} != active gen {}",
                handle_gen.get(),
                active_gen.get()
            ),
            Self::InvalidHandle => write!(f, "invalid or stale GPU resource handle"),
            Self::IllegalTransition { from, to } => {
                write!(f, "illegal GPU resource transition from {from:?} to {to:?}")
            }
            Self::ResourceInUse { reason } => write!(f, "GPU resource in use: {reason}"),
            Self::BudgetExceeded {
                pool,
                requested,
                used,
                limit,
            } => write!(
                f,
                "memory budget exceeded in pool '{pool}': requested={requested} used={used} limit={limit}"
            ),
            Self::GenerationOverflow => write!(f, "device generation counter overflow"),
        }
    }
}

/// Three strictly distinct memory budgets — NEVER conflated even on unified-memory hardware
/// (Plan §11.7 / Bead `07.1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThreePoolMemoryBudgets {
    /// CPU/Wasm linear memory budget ceiling (bytes).
    pub cpu_wasm_limit_bytes: u64,
    /// CPU/Wasm currently accounted bytes.
    pub cpu_wasm_used_bytes: u64,
    /// Upload staging ring budget ceiling (bytes).
    pub upload_staging_limit_bytes: u64,
    /// Upload staging currently accounted bytes.
    pub upload_staging_used_bytes: u64,
    /// GPU allocation budget ceiling (bytes).
    pub gpu_allocation_limit_bytes: u64,
    /// GPU allocations currently accounted bytes.
    pub gpu_allocation_used_bytes: u64,
}

impl ThreePoolMemoryBudgets {
    /// Creates conservative initial budgets for the three memory pools.
    pub const fn new(
        cpu_wasm_limit_bytes: u64,
        upload_staging_limit_bytes: u64,
        gpu_allocation_limit_bytes: u64,
    ) -> Self {
        Self {
            cpu_wasm_limit_bytes,
            cpu_wasm_used_bytes: 0,
            upload_staging_limit_bytes,
            upload_staging_used_bytes: 0,
            gpu_allocation_limit_bytes,
            gpu_allocation_used_bytes: 0,
        }
    }

    /// Attempts to reserve `bytes` in the CPU/Wasm pool.
    pub fn try_alloc_cpu_wasm(&mut self, bytes: u64) -> Result<(), ResourceError> {
        let next = self.cpu_wasm_used_bytes.saturating_add(bytes);
        if next > self.cpu_wasm_limit_bytes {
            return Err(ResourceError::BudgetExceeded {
                pool: "cpu_wasm",
                requested: bytes,
                used: self.cpu_wasm_used_bytes,
                limit: self.cpu_wasm_limit_bytes,
            });
        }
        self.cpu_wasm_used_bytes = next;
        Ok(())
    }

    /// Releases `bytes` from the CPU/Wasm pool.
    pub fn free_cpu_wasm(&mut self, bytes: u64) {
        self.cpu_wasm_used_bytes = self.cpu_wasm_used_bytes.saturating_sub(bytes);
    }

    /// Attempts to reserve `bytes` in the upload-staging pool.
    pub fn try_alloc_upload_staging(&mut self, bytes: u64) -> Result<(), ResourceError> {
        let next = self.upload_staging_used_bytes.saturating_add(bytes);
        if next > self.upload_staging_limit_bytes {
            return Err(ResourceError::BudgetExceeded {
                pool: "upload_staging",
                requested: bytes,
                used: self.upload_staging_used_bytes,
                limit: self.upload_staging_limit_bytes,
            });
        }
        self.upload_staging_used_bytes = next;
        Ok(())
    }

    /// Releases `bytes` from the upload-staging pool.
    pub fn free_upload_staging(&mut self, bytes: u64) {
        self.upload_staging_used_bytes = self.upload_staging_used_bytes.saturating_sub(bytes);
    }

    /// Attempts to reserve `bytes` in the GPU-allocation pool.
    pub fn try_alloc_gpu(&mut self, bytes: u64) -> Result<(), ResourceError> {
        let next = self.gpu_allocation_used_bytes.saturating_add(bytes);
        if next > self.gpu_allocation_limit_bytes {
            return Err(ResourceError::BudgetExceeded {
                pool: "gpu_allocation",
                requested: bytes,
                used: self.gpu_allocation_used_bytes,
                limit: self.gpu_allocation_limit_bytes,
            });
        }
        self.gpu_allocation_used_bytes = next;
        Ok(())
    }

    /// Releases `bytes` from the GPU-allocation pool.
    pub fn free_gpu(&mut self, bytes: u64) {
        self.gpu_allocation_used_bytes = self.gpu_allocation_used_bytes.saturating_sub(bytes);
    }
}

/// Structured diagnostic event emitted for resource allocation, retirement, eviction, or loss.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResourceEvent {
    /// Resource kind.
    pub kind: GpuResourceKind,
    /// Resource handle.
    pub handle: ResourceId,
    /// Byte size.
    pub bytes: u64,
    /// Structured reason (`"allocated"`, `"retired"`, `"evicted"`, `"device_lost"`, `"bundle_invalidated"`).
    pub reason: String,
}

#[derive(Clone, Debug)]
struct ResourceRecord {
    id: ResourceId,
    kind: GpuResourceKind,
    state: ResourceLifecycleState,
    bytes: u64,
    /// Live render bundles referencing this resource (prevents unsafe eviction/destruction).
    referenced_by_bundles: Vec<ResourceId>,
    /// True if public JS release was requested while resource was still `SubmittedInUse`.
    pending_retirement_epoch: Option<Epoch>,
}

/// Generation-checked GPU resource registry with lifecycle validation, retirement queue,
/// bundle-reference protection, and device-loss invalidation (`F3D-07.1`).
pub struct GpuResourceRegistry {
    active_generation: DeviceGeneration,
    device_lost: bool,
    records: Vec<ResourceRecord>,
    budgets: ThreePoolMemoryBudgets,
    /// Bounded recent diagnostic event ring.
    events: Vec<ResourceEvent>,
    max_events: usize,
}

impl GpuResourceRegistry {
    /// Creates a new registry on [`DeviceGeneration::INITIAL`] with the given three-pool budgets.
    pub fn new(budgets: ThreePoolMemoryBudgets) -> Self {
        Self {
            active_generation: DeviceGeneration::INITIAL,
            device_lost: false,
            records: Vec::new(),
            budgets,
            events: Vec::new(),
            max_events: 256,
        }
    }

    /// Current active device generation.
    pub const fn active_generation(&self) -> DeviceGeneration {
        self.active_generation
    }

    /// True if the active device generation has been marked lost.
    pub const fn is_device_lost(&self) -> bool {
        self.device_lost
    }

    /// Immutable view of the three separate memory budgets.
    pub const fn budgets(&self) -> &ThreePoolMemoryBudgets {
        &self.budgets
    }

    /// Mutable access to CPU/Wasm & staging budgets for coordinated accounting.
    pub fn budgets_mut(&mut self) -> &mut ThreePoolMemoryBudgets {
        &mut self.budgets
    }

    /// Structured lifecycle events recorded by this registry.
    pub fn events(&self) -> &[ResourceEvent] {
        &self.events
    }

    fn push_event(&mut self, event: ResourceEvent) {
        if self.events.len() >= self.max_events {
            self.events.remove(0);
        }
        self.events.push(event);
    }

    /// Registers a new resource in [`ResourceLifecycleState::CpuExists`].
    pub fn register_cpu(
        &mut self,
        kind: GpuResourceKind,
        bytes: u64,
    ) -> Result<ResourceId, ResourceError> {
        let slot =
            u32::try_from(self.records.len()).map_err(|_| ResourceError::GenerationOverflow)?;
        let id = ResourceId {
            slot,
            slot_generation: 1,
            device_generation: self.active_generation,
        };
        self.records.push(ResourceRecord {
            id,
            kind,
            state: ResourceLifecycleState::CpuExists,
            bytes,
            referenced_by_bundles: Vec::new(),
            pending_retirement_epoch: None,
        });
        Ok(id)
    }

    fn lookup_mut(&mut self, id: ResourceId) -> Result<&mut ResourceRecord, ResourceError> {
        if self.device_lost || id.device_generation != self.active_generation {
            return Err(ResourceError::StaleDeviceGeneration {
                handle_gen: id.device_generation,
                active_gen: self.active_generation,
            });
        }
        let rec = self
            .records
            .get_mut(id.slot as usize)
            .ok_or(ResourceError::InvalidHandle)?;
        if rec.id != id {
            return Err(ResourceError::InvalidHandle);
        }
        Ok(rec)
    }

    /// Validates that `id` is live on the active device generation and returns its state.
    pub fn state(&self, id: ResourceId) -> Result<ResourceLifecycleState, ResourceError> {
        if self.device_lost || id.device_generation != self.active_generation {
            return Err(ResourceError::StaleDeviceGeneration {
                handle_gen: id.device_generation,
                active_gen: self.active_generation,
            });
        }
        let rec = self
            .records
            .get(id.slot as usize)
            .ok_or(ResourceError::InvalidHandle)?;
        if rec.id != id {
            return Err(ResourceError::InvalidHandle);
        }
        Ok(rec.state)
    }

    /// Transitions `CpuExists` → `GpuAllocated`, reserving GPU budget bytes (backpressure on overflow).
    pub fn allocate_gpu(&mut self, id: ResourceId) -> Result<(), ResourceError> {
        let (kind, bytes, cur_state) = {
            let rec = self.lookup_mut(id)?;
            (rec.kind, rec.bytes, rec.state)
        };
        if cur_state != ResourceLifecycleState::CpuExists {
            return Err(ResourceError::IllegalTransition {
                from: cur_state,
                to: ResourceLifecycleState::GpuAllocated,
            });
        }
        self.budgets.try_alloc_gpu(bytes)?;
        self.records[id.slot as usize].state = ResourceLifecycleState::GpuAllocated;
        self.push_event(ResourceEvent {
            kind,
            handle: id,
            bytes,
            reason: String::from("allocated"),
        });
        Ok(())
    }

    /// Transitions `GpuAllocated` → `Initialized`.
    pub fn mark_initialized(&mut self, id: ResourceId) -> Result<(), ResourceError> {
        let rec = self.lookup_mut(id)?;
        if rec.state != ResourceLifecycleState::GpuAllocated {
            return Err(ResourceError::IllegalTransition {
                from: rec.state,
                to: ResourceLifecycleState::Initialized,
            });
        }
        rec.state = ResourceLifecycleState::Initialized;
        Ok(())
    }

    /// Transitions `Initialized` (or already `SubmittedInUse` with older epoch) → `SubmittedInUse { epoch }`.
    pub fn mark_submitted(&mut self, id: ResourceId, epoch: Epoch) -> Result<(), ResourceError> {
        let rec = self.lookup_mut(id)?;
        match rec.state {
            ResourceLifecycleState::Initialized => {
                rec.state = ResourceLifecycleState::SubmittedInUse { epoch };
                Ok(())
            }
            ResourceLifecycleState::SubmittedInUse { epoch: prev } if epoch.get() >= prev.get() => {
                rec.state = ResourceLifecycleState::SubmittedInUse { epoch };
                Ok(())
            }
            other => Err(ResourceError::IllegalTransition {
                from: other,
                to: ResourceLifecycleState::SubmittedInUse { epoch },
            }),
        }
    }

    /// Attaches a live `RenderBundle` reference to a pipeline or bind group so eviction/destruction
    /// cannot invalidate a live bundle silently.
    pub fn attach_bundle_ref(
        &mut self,
        target: ResourceId,
        bundle: ResourceId,
    ) -> Result<(), ResourceError> {
        let _ = self.state(bundle)?;
        let rec = self.lookup_mut(target)?;
        if rec.state == ResourceLifecycleState::Retired {
            return Err(ResourceError::IllegalTransition {
                from: ResourceLifecycleState::Retired,
                to: ResourceLifecycleState::Initialized,
            });
        }
        if !rec.referenced_by_bundles.contains(&bundle) {
            rec.referenced_by_bundles.push(bundle);
        }
        Ok(())
    }

    /// Detaches a retired/destroyed render bundle reference.
    pub fn detach_bundle_ref(&mut self, target: ResourceId, bundle: ResourceId) {
        if let Some(rec) = self.records.get_mut(target.slot as usize) {
            if rec.id == target {
                rec.referenced_by_bundles.retain(|b| *b != bundle);
            }
        }
    }

    /// Requests retirement of a resource.
    /// - Refuses while referenced by any live render bundle (`ResourceInUse`).
    /// - If `SubmittedInUse { epoch }`, queues deferred retirement until `retire_completed_epoch(ack)`
    ///   reaches `epoch` (in-flight use outlives public release!).
    /// - Otherwise retires immediately and releases GPU budget bytes.
    pub fn request_retire(&mut self, id: ResourceId) -> Result<bool, ResourceError> {
        let (kind, bytes, state, bundle_refs) = {
            let rec = self.lookup_mut(id)?;
            (
                rec.kind,
                rec.bytes,
                rec.state,
                rec.referenced_by_bundles.len(),
            )
        };
        if bundle_refs > 0 {
            return Err(ResourceError::ResourceInUse {
                reason: format!("referenced by {bundle_refs} live render bundle(s)"),
            });
        }
        match state {
            ResourceLifecycleState::Retired => Err(ResourceError::IllegalTransition {
                from: ResourceLifecycleState::Retired,
                to: ResourceLifecycleState::Retired,
            }),
            ResourceLifecycleState::SubmittedInUse { epoch } => {
                self.records[id.slot as usize].pending_retirement_epoch = Some(epoch);
                Ok(false) // Deferred until submission epoch completes
            }
            ResourceLifecycleState::CpuExists => {
                self.records[id.slot as usize].state = ResourceLifecycleState::Retired;
                self.push_event(ResourceEvent {
                    kind,
                    handle: id,
                    bytes: 0,
                    reason: String::from("retired"),
                });
                Ok(true)
            }
            ResourceLifecycleState::GpuAllocated | ResourceLifecycleState::Initialized => {
                self.records[id.slot as usize].state = ResourceLifecycleState::Retired;
                self.budgets.free_gpu(bytes);
                self.push_event(ResourceEvent {
                    kind,
                    handle: id,
                    bytes,
                    reason: String::from("retired"),
                });
                Ok(true)
            }
        }
    }

    /// High-water-mark epoch acknowledgement: releases `SubmittedInUse` resources whose
    /// epoch `<= acked_epoch` back to `Initialized`, and completes deferred retirements.
    /// Returns the number of resources actually retired.
    pub fn acknowledge_epoch(&mut self, acked_epoch: Epoch) -> usize {
        let mut retired_now = Vec::new();
        for rec in &mut self.records {
            if rec.id.device_generation != self.active_generation {
                continue;
            }
            if let ResourceLifecycleState::SubmittedInUse { epoch } = rec.state {
                if epoch.get() <= acked_epoch.get() {
                    if let Some(req_ep) = rec.pending_retirement_epoch {
                        if req_ep.get() <= acked_epoch.get() && rec.referenced_by_bundles.is_empty()
                        {
                            rec.state = ResourceLifecycleState::Retired;
                            rec.pending_retirement_epoch = None;
                            retired_now.push((rec.kind, rec.id, rec.bytes));
                            continue;
                        }
                    }
                    rec.state = ResourceLifecycleState::Initialized;
                }
            }
        }
        let count = retired_now.len();
        for (kind, id, bytes) in retired_now {
            self.budgets.free_gpu(bytes);
            self.push_event(ResourceEvent {
                kind,
                handle: id,
                bytes,
                reason: String::from("retired_after_epoch_ack"),
            });
        }
        count
    }

    /// Marks the current device generation lost: every live handle from this generation fails
    /// subsequent lookups without resurrection.
    pub fn mark_device_lost(&mut self) -> usize {
        self.device_lost = true;
        let mut invalidated = 0usize;
        for rec in &mut self.records {
            if rec.id.device_generation == self.active_generation
                && rec.state != ResourceLifecycleState::Retired
            {
                if matches!(
                    rec.state,
                    ResourceLifecycleState::GpuAllocated
                        | ResourceLifecycleState::Initialized
                        | ResourceLifecycleState::SubmittedInUse { .. }
                ) {
                    self.budgets.free_gpu(rec.bytes);
                }
                rec.state = ResourceLifecycleState::Retired;
                rec.referenced_by_bundles.clear();
                rec.pending_retirement_epoch = None;
                invalidated += 1;
            }
        }
        invalidated
    }

    /// Advances to a fresh `DeviceGeneration` after acquiring a new WebGPU device.
    pub fn advance_fresh_device(&mut self) -> Result<DeviceGeneration, ResourceError> {
        let next = self
            .active_generation
            .next()
            .ok_or(ResourceError::GenerationOverflow)?;
        self.active_generation = next;
        self.device_lost = false;
        Ok(next)
    }
}

/// Bounded LRU pipeline-variant cache obeying:
/// 1. Failed async/sync compilations are NEVER published as valid cache entries (`F3D-22a.2`).
/// 2. Entries referenced by live render bundles are NEVER silently evicted (`F3D-07.1`).
/// 3. Byte and entry-count budgets are strictly enforced.
pub struct PipelineVariantCache {
    max_entries: usize,
    max_bytes: u64,
    used_bytes: u64,
    access_clock: u64,
    entries: BTreeMap<u64, CacheEntry>,
    rejected_failed_compiles: u64,
}

#[derive(Clone, Debug)]
struct CacheEntry {
    resource_id: ResourceId,
    bytes: u64,
    last_used: u64,
    pinned_by_bundles: u32,
}

impl PipelineVariantCache {
    /// Creates a pipeline-variant cache with strict entry-count and byte ceilings.
    pub fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            used_bytes: 0,
            access_clock: 0,
            entries: BTreeMap::new(),
            rejected_failed_compiles: 0,
        }
    }

    /// Number of valid cached entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes currently held by cached variants.
    pub const fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Count of failed compilations explicitly refused from publication.
    pub const fn rejected_failed_compiles(&self) -> u64 {
        self.rejected_failed_compiles
    }

    /// Looks up a cached variant by shader+state hash, updating LRU recency.
    pub fn get(&mut self, variant_key: u64) -> Option<ResourceId> {
        let entry = self.entries.get_mut(&variant_key)?;
        self.access_clock = self.access_clock.saturating_add(1);
        entry.last_used = self.access_clock;
        Some(entry.resource_id)
    }

    /// Pins/unpins a cached pipeline referenced by a live render bundle.
    pub fn set_bundle_pin(&mut self, variant_key: u64, delta: i32) {
        if let Some(entry) = self.entries.get_mut(&variant_key) {
            if delta >= 0 {
                entry.pinned_by_bundles = entry.pinned_by_bundles.saturating_add(delta as u32);
            } else {
                entry.pinned_by_bundles =
                    entry.pinned_by_bundles.saturating_sub(delta.unsigned_abs());
            }
        }
    }

    /// Records the outcome of an async or sync pipeline compilation.
    ///
    /// If `compilation_succeeded == false`, refuses to publish into the cache (`F3D-22a.2`)
    /// and returns `Ok(Vec::new())` with zero cache mutation.
    /// On success, evicts unpinned LRU entries as needed to stay within count and byte budgets;
    /// returns evicted `(variant_key, ResourceId)` pairs or `Err(ResourceError::ResourceInUse)`
    /// if all existing entries are pinned by live bundles and cannot be evicted.
    pub fn record_compilation_result(
        &mut self,
        variant_key: u64,
        resource_id: ResourceId,
        bytes: u64,
        compilation_succeeded: bool,
    ) -> Result<Vec<(u64, ResourceId)>, ResourceError> {
        if !compilation_succeeded {
            self.rejected_failed_compiles = self.rejected_failed_compiles.saturating_add(1);
            return Ok(Vec::new());
        }
        if bytes > self.max_bytes {
            return Err(ResourceError::BudgetExceeded {
                pool: "gpu_allocation",
                requested: bytes,
                used: self.used_bytes,
                limit: self.max_bytes,
            });
        }
        if let Some(existing) = self.entries.get_mut(&variant_key) {
            self.access_clock = self.access_clock.saturating_add(1);
            existing.last_used = self.access_clock;
            existing.resource_id = resource_id;
            return Ok(Vec::new());
        }

        let mut evicted = Vec::new();
        while self.entries.len() >= self.max_entries
            || self.used_bytes.saturating_add(bytes) > self.max_bytes
        {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.pinned_by_bundles == 0)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                return Err(ResourceError::ResourceInUse {
                    reason: String::from(
                        "pipeline cache full and all entries are pinned by live render bundles",
                    ),
                });
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
                evicted.push((victim_key, removed.resource_id));
            }
        }

        self.access_clock = self.access_clock.saturating_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(
            variant_key,
            CacheEntry {
                resource_id,
                bytes,
                last_used: self.access_clock,
                pinned_by_bundles: 0,
            },
        );
        Ok(evicted)
    }

    /// Drops all entries belonging to a lost device generation.
    pub fn invalidate_generation(&mut self, lost_gen: DeviceGeneration) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|_, e| e.resource_id.device_generation != lost_gen);
        self.used_bytes = self.entries.values().map(|e| e.bytes).sum();
        before.saturating_sub(self.entries.len())
    }
}
