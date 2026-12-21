//! Unified geometry megabuffer sub-allocator for GPU-driven indirect rendering.
//!
//! Packs heterogeneous mesh vertex/index slices into contiguous byte ranges inside
//! one GPU storage/vertex/index buffer so `drawIndexedIndirect` batches can render
//! many meshes without rebinding vertex/index buffers between draws.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::handle::{Arena, DeviceGeneration, GeometryDomain, GpuHandle};
use f3d_core::layout::WRITE_BUFFER_ALIGNMENT;

/// Errors produced by [`MegabufferPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MegabufferError {
    /// Requested byte size is zero.
    ZeroSize,
    /// Alignment must be a non-zero power of two and at least 4 bytes.
    InvalidAlignment {
        /// Invalid alignment requested.
        alignment: u64,
    },
    /// Pool has no contiguous free range large enough for the request.
    PoolExhausted {
        /// Requested bytes.
        requested: u64,
        /// Largest available free block.
        largest_free: u64,
        /// Total free bytes across fragmented blocks.
        total_free: u64,
    },
    /// Allocation handle is invalid, already freed, or belongs to a prior device generation.
    StaleAllocation,
}

impl fmt::Display for MegabufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSize => write!(f, "megabuffer allocation size must be > 0"),
            Self::InvalidAlignment { alignment } => {
                write!(
                    f,
                    "megabuffer alignment must be a power of two >= 4, got {alignment}"
                )
            }
            Self::PoolExhausted {
                requested,
                largest_free,
                total_free,
            } => write!(
                f,
                "megabuffer exhausted: requested {requested} bytes (largest free {largest_free}, total free {total_free})"
            ),
            Self::StaleAllocation => {
                write!(f, "stale or cross-device megabuffer allocation handle")
            }
        }
    }
}

/// An active sub-allocation inside a [`MegabufferPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MegabufferAllocation {
    /// Generational device-scoped handle identifying this allocation.
    pub handle: GpuHandle<GeometryDomain>,
    /// Aligned starting byte offset in the megabuffer.
    pub offset: u64,
    /// Logical usable byte length requested by caller.
    pub size: u64,
    /// Internal reserved range start (may precede `offset` by alignment padding).
    reserved_start: u64,
    /// Internal reserved byte length returned to the free list on free.
    reserved_len: u64,
}

/// Utilization and fragmentation telemetry for a [`MegabufferPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MegabufferStats {
    /// Total capacity of the megabuffer in bytes.
    pub capacity_bytes: u64,
    /// Currently reserved bytes (including alignment padding).
    pub used_bytes: u64,
    /// Currently free bytes.
    pub free_bytes: u64,
    /// Number of active live allocations.
    pub active_allocations: usize,
    /// Number of coalesced free ranges (1 when unfragmented).
    pub free_block_count: usize,
    /// Largest single contiguous free range in bytes.
    pub largest_free_block: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeRange {
    offset: u64,
    len: u64,
}

/// First-fit coalescing free-list sub-allocator over a fixed-capacity GPU megabuffer.
pub struct MegabufferPool {
    capacity: u64,
    device_generation: DeviceGeneration,
    free_list: Vec<FreeRange>,
    records: Arena<GeometryDomain, MegabufferAllocation>,
    used_bytes: u64,
    active_count: usize,
}

impl MegabufferPool {
    /// Creates a new megabuffer sub-allocator for `capacity_bytes` under `device_generation`.
    #[must_use]
    pub fn new(capacity_bytes: u64, device_generation: DeviceGeneration) -> Self {
        let free_list = if capacity_bytes > 0 {
            vec![FreeRange {
                offset: 0,
                len: capacity_bytes,
            }]
        } else {
            Vec::new()
        };
        Self {
            capacity: capacity_bytes,
            device_generation,
            free_list,
            records: Arena::new(),
            used_bytes: 0,
            active_count: 0,
        }
    }

    /// Current owning WebGPU device generation.
    #[must_use]
    pub const fn device_generation(&self) -> DeviceGeneration {
        self.device_generation
    }

    /// Allocates `size` bytes aligned to `alignment` (power-of-two, `>= 4`).
    pub fn allocate(
        &mut self,
        size: u64,
        alignment: u64,
    ) -> Result<MegabufferAllocation, MegabufferError> {
        if size == 0 {
            return Err(MegabufferError::ZeroSize);
        }
        let min_align = WRITE_BUFFER_ALIGNMENT as u64;
        if alignment < min_align || !alignment.is_power_of_two() {
            return Err(MegabufferError::InvalidAlignment { alignment });
        }
        // Round logical size up to 4-byte WebGPU writeBuffer multiple (overflow-safe).
        let padded_size = match checked_align_up(size, min_align) {
            Some(s) => s,
            None => {
                let largest_free = self.free_list.iter().map(|r| r.len).max().unwrap_or(0);
                let total_free = self.capacity.saturating_sub(self.used_bytes);
                return Err(MegabufferError::PoolExhausted {
                    requested: size,
                    largest_free,
                    total_free,
                });
            }
        };

        // Best-fit search minimizes fragmentation across heterogeneous meshes.
        let mut best_idx: Option<usize> = None;
        let mut best_waste = u64::MAX;
        let mut best_aligned_offset = 0u64;
        let mut best_reserved_len = 0u64;

        for (i, range) in self.free_list.iter().enumerate() {
            let aligned_offset = match checked_align_up(range.offset, alignment) {
                Some(o) => o,
                None => continue,
            };
            let leading_pad = aligned_offset.saturating_sub(range.offset);
            let needed = match leading_pad.checked_add(padded_size) {
                Some(n) => n,
                None => continue,
            };
            if needed <= range.len {
                let waste = range.len - needed;
                if waste < best_waste {
                    best_waste = waste;
                    best_idx = Some(i);
                    best_aligned_offset = aligned_offset;
                    best_reserved_len = needed;
                    if waste == 0 {
                        break;
                    }
                }
            }
        }

        let idx = match best_idx {
            Some(i) => i,
            None => {
                let largest_free = self.free_list.iter().map(|r| r.len).max().unwrap_or(0);
                let total_free = self.capacity.saturating_sub(self.used_bytes);
                return Err(MegabufferError::PoolExhausted {
                    requested: padded_size,
                    largest_free,
                    total_free,
                });
            }
        };

        let block = self.free_list[idx];
        let reserved_start = block.offset;
        let remainder = block.len - best_reserved_len;

        // Reserve handle in Arena BEFORE mutating free_list so an arena error never leaks bytes.
        let placeholder = MegabufferAllocation {
            handle: GpuHandle::new(
                f3d_core::handle::Handle::from_raw(0, 1).expect("valid placeholder"),
                self.device_generation,
            ),
            offset: best_aligned_offset,
            size,
            reserved_start,
            reserved_len: best_reserved_len,
        };
        let raw_handle =
            self.records
                .insert(placeholder)
                .map_err(|_| MegabufferError::PoolExhausted {
                    requested: padded_size,
                    largest_free: self.free_list.iter().map(|r| r.len).max().unwrap_or(0),
                    total_free: self.capacity.saturating_sub(self.used_bytes),
                })?;
        if remainder == 0 {
            self.free_list.remove(idx);
        } else {
            self.free_list[idx] = FreeRange {
                offset: block.offset + best_reserved_len,
                len: remainder,
            };
        }
        let gpu_handle = GpuHandle::new(raw_handle, self.device_generation);
        let alloc = MegabufferAllocation {
            handle: gpu_handle,
            offset: best_aligned_offset,
            size,
            reserved_start,
            reserved_len: best_reserved_len,
        };
        if let Ok(slot) = self.records.get_mut(raw_handle) {
            *slot = alloc;
        }

        self.used_bytes += best_reserved_len;
        self.active_count += 1;
        Ok(alloc)
    }

    /// Frees an allocation and immediately coalesces adjacent free blocks.
    pub fn free(&mut self, handle: GpuHandle<GeometryDomain>) -> Result<(), MegabufferError> {
        let raw = handle
            .validate_device(self.device_generation)
            .map_err(|_| MegabufferError::StaleAllocation)?;
        let alloc = self
            .records
            .remove(raw)
            .map_err(|_| MegabufferError::StaleAllocation)?;

        self.used_bytes = self.used_bytes.saturating_sub(alloc.reserved_len);
        self.active_count -= 1;
        self.insert_and_coalesce(FreeRange {
            offset: alloc.reserved_start,
            len: alloc.reserved_len,
        });
        Ok(())
    }

    /// Looks up a live allocation, validating both slot generation and device generation.
    pub fn get(
        &self,
        handle: GpuHandle<GeometryDomain>,
    ) -> Result<MegabufferAllocation, MegabufferError> {
        let raw = handle
            .validate_device(self.device_generation)
            .map_err(|_| MegabufferError::StaleAllocation)?;
        self.records
            .get(raw)
            .copied()
            .map_err(|_| MegabufferError::StaleAllocation)
    }

    /// Resets the entire pool upon WebGPU device loss/recreation, invalidating all prior handles.
    pub fn reset_for_new_device(&mut self, next_generation: DeviceGeneration) {
        self.device_generation = next_generation;
        self.records = Arena::new();
        self.free_list.clear();
        if self.capacity > 0 {
            self.free_list.push(FreeRange {
                offset: 0,
                len: self.capacity,
            });
        }
        self.used_bytes = 0;
        self.active_count = 0;
    }

    /// Computes live capacity, utilization, and fragmentation statistics.
    #[must_use]
    pub fn stats(&self) -> MegabufferStats {
        MegabufferStats {
            capacity_bytes: self.capacity,
            used_bytes: self.used_bytes,
            free_bytes: self.capacity.saturating_sub(self.used_bytes),
            active_allocations: self.active_count,
            free_block_count: self.free_list.len(),
            largest_free_block: self.free_list.iter().map(|r| r.len).max().unwrap_or(0),
        }
    }

    fn insert_and_coalesce(&mut self, range: FreeRange) {
        let pos = self
            .free_list
            .binary_search_by_key(&range.offset, |r| r.offset)
            .unwrap_or_else(|i| i);
        self.free_list.insert(pos, range);

        // Coalesce with next neighbor
        if pos + 1 < self.free_list.len() {
            let cur = self.free_list[pos];
            let next = self.free_list[pos + 1];
            if cur.offset + cur.len == next.offset {
                self.free_list[pos].len += next.len;
                self.free_list.remove(pos + 1);
            }
        }
        // Coalesce with previous neighbor
        if pos > 0 {
            let prev = self.free_list[pos - 1];
            let cur = self.free_list[pos];
            if prev.offset + prev.len == cur.offset {
                self.free_list[pos - 1].len += cur.len;
                self.free_list.remove(pos);
            }
        }
    }
}

#[inline]
fn checked_align_up(value: u64, alignment: u64) -> Option<u64> {
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_free_and_coalesce_restores_full_contiguous_block() {
        let mut pool = MegabufferPool::new(4096, DeviceGeneration::INITIAL);
        let a = pool.allocate(512, 16).unwrap();
        let b = pool.allocate(1024, 64).unwrap();
        let c = pool.allocate(512, 16).unwrap();

        assert_eq!(a.offset % 16, 0);
        assert_eq!(b.offset % 64, 0);
        assert_eq!(c.offset % 16, 0);
        assert_eq!(pool.stats().active_allocations, 3);

        // Free middle then ends — must coalesce back to 1 block of 4096 bytes.
        pool.free(b.handle).unwrap();
        pool.free(a.handle).unwrap();
        pool.free(c.handle).unwrap();

        let stats = pool.stats();
        assert_eq!(stats.active_allocations, 0);
        assert_eq!(stats.used_bytes, 0);
        assert_eq!(stats.free_block_count, 1);
        assert_eq!(stats.largest_free_block, 4096);

        // Double-free rejected cleanly.
        assert_eq!(pool.free(b.handle), Err(MegabufferError::StaleAllocation));
    }

    #[test]
    fn device_loss_invalidates_prior_handles() {
        let gen1 = DeviceGeneration::INITIAL;
        let gen2 = gen1.next().unwrap();
        let mut pool = MegabufferPool::new(1024, gen1);
        let alloc = pool.allocate(128, 16).unwrap();
        assert!(pool.get(alloc.handle).is_ok());

        pool.reset_for_new_device(gen2);
        assert_eq!(
            pool.get(alloc.handle),
            Err(MegabufferError::StaleAllocation)
        );
        assert_eq!(
            pool.free(alloc.handle),
            Err(MegabufferError::StaleAllocation)
        );
        assert_eq!(pool.stats().largest_free_block, 1024);
    }
}
