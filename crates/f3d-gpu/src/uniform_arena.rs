//! Append-only uniform slices in stable GPU pages.
//!
//! The host owns page buffers, bindings and byte histories. This allocator owns
//! page capacities and aligned cursors; it never rotates or replaces a page.
//! A new window may begin after the preceding commands have been submitted, or
//! discarded without submission. Queue-ordered writes then preserve prior draws
//! without waiting for GPU completion or changing cached binding identities.

use alloc::vec::Vec;
use core::fmt;

/// Errors from the bounded uniform page allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformArenaError {
    /// Alignment must be a power of two in `4..=2^32`; capacity must be nonzero.
    InvalidConfiguration,
    /// A page or packet must contain a positive multiple of four bytes.
    InvalidByteLength,
    /// A run needs a nonzero count and a slot size divisible by the alignment.
    InvalidRun,
    /// Adding the complete page batch would exceed the configured byte budget.
    ByteBudgetExceeded,
    /// Page indices must remain representable in the host's u32 ABI.
    PageIndexOverflow,
}

impl fmt::Display for UniformArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidConfiguration => "invalid uniform page alignment or byte budget",
            Self::InvalidByteLength => {
                "uniform pages and packets require positive four-byte lengths"
            }
            Self::InvalidRun => "uniform runs require a nonzero count and aligned slot size",
            Self::ByteBudgetExceeded => "uniform pages exceed the configured byte budget",
            Self::PageIndexOverflow => "uniform page index exceeds the host ABI",
        })
    }
}

/// A range borrowed from one stable host-owned uniform page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformPageSlice {
    /// Index in the host's append-only page array.
    pub page_index: u32,
    /// Aligned byte offset within the page.
    pub byte_offset: u32,
}

/// A compact plan for equal-sized, disjoint slots in one persistent host page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformPageRun {
    /// Index in the host's append-only page array.
    pub page_index: u32,
    /// Aligned byte offset of the first slot.
    pub byte_offset: u32,
    /// Aligned byte size of every slot, including its padding.
    pub byte_stride: u32,
    /// Number of slots reserved by this plan.
    pub count: u32,
}

#[derive(Clone, Copy, Debug)]
struct Page {
    capacity: u32,
    used: u32,
}

/// First-fit cursors for a bounded, growable set of persistent uniform pages.
pub struct UniformPageAllocator {
    alignment: u64,
    max_bytes: u64,
    allocated_bytes: u64,
    pages: Vec<Page>,
}

impl UniformPageAllocator {
    /// Creates an empty allocator. Page buffers are supplied later by the host.
    pub fn new(alignment: u64, max_bytes: u64) -> Result<Self, UniformArenaError> {
        if !(4..=0x1_0000_0000).contains(&alignment)
            || !alignment.is_power_of_two()
            || max_bytes < 4
        {
            return Err(UniformArenaError::InvalidConfiguration);
        }
        Ok(Self {
            alignment,
            max_bytes,
            allocated_bytes: 0,
            pages: Vec::new(),
        })
    }

    /// Appends a fully validated page batch without changing earlier cursors.
    /// Invalid lengths or an exceeded budget leave the entire batch unpublished.
    pub fn add_pages(&mut self, capacities: &[u32]) -> Result<(), UniformArenaError> {
        let total_pages = self
            .pages
            .len()
            .checked_add(capacities.len())
            .ok_or(UniformArenaError::PageIndexOverflow)?;
        if total_pages > u32::MAX as usize {
            return Err(UniformArenaError::PageIndexOverflow);
        }
        let mut total = self.allocated_bytes;
        for &capacity in capacities {
            if capacity == 0 || capacity % 4 != 0 {
                return Err(UniformArenaError::InvalidByteLength);
            }
            total = total
                .checked_add(u64::from(capacity))
                .ok_or(UniformArenaError::ByteBudgetExceeded)?;
            if total > self.max_bytes {
                return Err(UniformArenaError::ByteBudgetExceeded);
            }
        }
        self.pages.extend(
            capacities
                .iter()
                .map(|&capacity| Page { capacity, used: 0 }),
        );
        self.allocated_bytes = total;
        Ok(())
    }

    /// Reserves the first fitting aligned range. Exhaustion returns `None` and
    /// does not consume any capacity; the host retains its existing error policy.
    pub fn allocate(
        &mut self,
        byte_length: u32,
    ) -> Result<Option<UniformPageSlice>, UniformArenaError> {
        if byte_length == 0 || byte_length % 4 != 0 {
            return Err(UniformArenaError::InvalidByteLength);
        }
        for (index, page) in self.pages.iter_mut().enumerate() {
            // u32 page sizes plus at most 2^32 alignment fit in these u64 sums.
            let offset = (u64::from(page.used) + self.alignment - 1) & !(self.alignment - 1);
            let end = offset + u64::from(byte_length);
            if end <= u64::from(page.capacity) {
                page.used = end as u32;
                return Ok(Some(UniformPageSlice {
                    page_index: index as u32,
                    byte_offset: offset as u32,
                }));
            }
        }
        Ok(None)
    }

    /// Reserves a complete run of fixed-size slots in one page. The host can
    /// reuse this immutable plan after submitting or discarding the preceding
    /// uses, without resetting cursors or calling Rust for each draw. Keep that
    /// allocator dedicated to the plan while its slots are reused.
    ///
    /// Invalid or exhausted requests leave every page cursor unchanged. The
    /// result has constant size even for a large count; no offset array is built.
    pub fn allocate_run(
        &mut self,
        byte_stride: u32,
        count: u32,
    ) -> Result<Option<UniformPageRun>, UniformArenaError> {
        if byte_stride == 0 || byte_stride % 4 != 0 {
            return Err(UniformArenaError::InvalidByteLength);
        }
        if count == 0 || u64::from(byte_stride) % self.alignment != 0 {
            return Err(UniformArenaError::InvalidRun);
        }
        let byte_length = u64::from(byte_stride) * u64::from(count);
        let Ok(byte_length) = u32::try_from(byte_length) else {
            return Ok(None);
        };
        self.allocate(byte_length).map(|slice| {
            slice.map(|slice| UniformPageRun {
                page_index: slice.page_index,
                byte_offset: slice.byte_offset,
                byte_stride,
                count,
            })
        })
    }

    /// Starts a fresh submission window while preserving every page identity.
    /// The host must first submit, or discard, the preceding window's commands.
    pub fn begin(&mut self) {
        for page in &mut self.pages {
            page.used = 0;
        }
    }

    /// Total byte capacity of the currently published pages.
    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Number of published host pages.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(page_index: u32, byte_offset: u32) -> Option<UniformPageSlice> {
        Some(UniformPageSlice {
            page_index,
            byte_offset,
        })
    }

    #[test]
    fn mixed_packets_keep_stable_first_fit_pages_and_offsets() {
        let mut arena = UniformPageAllocator::new(256, 4096).unwrap();
        arena.add_pages(&[1024, 2048]).unwrap();
        let sizes = [20, 768, 16, 1024];
        let expected = [slice(0, 0), slice(0, 256), slice(1, 0), slice(1, 256)];
        for _ in 0..3 {
            arena.begin();
            for (bytes, wanted) in sizes.into_iter().zip(expected) {
                assert_eq!(arena.allocate(bytes).unwrap(), wanted);
            }
        }
    }

    #[test]
    fn page_growth_preserves_all_earlier_reservations() {
        let mut arena = UniformPageAllocator::new(64, 4096).unwrap();
        arena.add_pages(&[256]).unwrap();
        assert_eq!(arena.allocate(20).unwrap(), slice(0, 0));
        arena.add_pages(&[512, 1024]).unwrap();
        assert_eq!(arena.allocate(192).unwrap(), slice(0, 64));
        assert_eq!(arena.allocate(300).unwrap(), slice(1, 0));
        assert_eq!(arena.allocated_bytes(), 1792);
        assert_eq!(arena.page_count(), 3);
    }

    #[test]
    fn rejected_growth_is_atomic_and_does_not_consume_cursors() {
        let mut arena = UniformPageAllocator::new(16, 1024).unwrap();
        arena.add_pages(&[256]).unwrap();
        assert_eq!(arena.allocate(16).unwrap(), slice(0, 0));
        assert_eq!(
            arena.add_pages(&[256, 3]),
            Err(UniformArenaError::InvalidByteLength)
        );
        assert_eq!(
            arena.add_pages(&[512, 512]),
            Err(UniformArenaError::ByteBudgetExceeded)
        );
        assert_eq!((arena.page_count(), arena.allocated_bytes()), (1, 256));
        assert_eq!(arena.allocate(16).unwrap(), slice(0, 16));
        arena.add_pages(&[768]).unwrap();
        assert_eq!(arena.allocate(768).unwrap(), slice(1, 0));
    }

    #[test]
    fn exhaustion_and_bad_packets_do_not_consume_the_remaining_tail() {
        let mut arena = UniformPageAllocator::new(16, 64).unwrap();
        arena.add_pages(&[64]).unwrap();
        assert_eq!(arena.allocate(20).unwrap(), slice(0, 0));
        assert_eq!(arena.allocate(36).unwrap(), None);
        assert_eq!(arena.allocate(3), Err(UniformArenaError::InvalidByteLength));
        assert_eq!(arena.allocate(32).unwrap(), slice(0, 32));
        assert_eq!(arena.allocate(4).unwrap(), None);
    }

    #[test]
    fn four_byte_pages_and_alignment_larger_than_a_page_remain_valid() {
        let mut arena = UniformPageAllocator::new(0x1_0000_0000, 8).unwrap();
        arena.add_pages(&[4, 4]).unwrap();
        assert_eq!(arena.allocate(4).unwrap(), slice(0, 0));
        assert_eq!(arena.allocate(4).unwrap(), slice(1, 0));
        assert_eq!(arena.allocate(4).unwrap(), None);
    }

    #[test]
    fn u32_page_edge_never_wraps_a_byte_offset() {
        let mut arena = UniformPageAllocator::new(256, u64::from(u32::MAX)).unwrap();
        arena.add_pages(&[u32::MAX - 3]).unwrap();
        assert_eq!(arena.allocate(u32::MAX - 3).unwrap(), slice(0, 0));
        assert_eq!(arena.allocate(4).unwrap(), None);
    }

    #[test]
    fn configuration_and_empty_allocator_are_checked() {
        for alignment in [0, 2, 6, 0x2_0000_0000] {
            assert!(matches!(
                UniformPageAllocator::new(alignment, 4096),
                Err(UniformArenaError::InvalidConfiguration)
            ));
        }
        assert!(UniformPageAllocator::new(4, 3).is_err());
        let mut arena = UniformPageAllocator::new(4, 4).unwrap();
        assert_eq!(arena.allocate(4).unwrap(), None);
        arena.add_pages(&[]).unwrap();
        assert_eq!(arena.page_count(), 0);
    }

    #[test]
    fn fixed_run_reserves_aligned_slots_without_overlapping_other_packets() {
        let mut arena = UniformPageAllocator::new(256, 4096).unwrap();
        arena.add_pages(&[512, 2048]).unwrap();
        assert_eq!(arena.allocate(4).unwrap(), slice(0, 0));
        assert_eq!(
            arena.allocate_run(512, 3).unwrap(),
            Some(UniformPageRun {
                page_index: 1,
                byte_offset: 0,
                byte_stride: 512,
                count: 3,
            })
        );
        assert_eq!(arena.allocate(256).unwrap(), slice(0, 256));
        assert_eq!(arena.allocate(512).unwrap(), slice(1, 1536));
        assert_eq!(arena.allocate(4).unwrap(), None);
    }

    #[test]
    fn rejected_runs_preserve_capacity_and_never_wrap_total_bytes() {
        let mut arena = UniformPageAllocator::new(256, 1024).unwrap();
        arena.add_pages(&[1024]).unwrap();
        assert_eq!(arena.allocate(16).unwrap(), slice(0, 0));
        assert_eq!(
            arena.allocate_run(3, 1),
            Err(UniformArenaError::InvalidByteLength)
        );
        assert_eq!(
            arena.allocate_run(16, 1),
            Err(UniformArenaError::InvalidRun)
        );
        assert_eq!(
            arena.allocate_run(256, 0),
            Err(UniformArenaError::InvalidRun)
        );
        assert_eq!(arena.allocate_run(256, 4).unwrap(), None);
        assert_eq!(arena.allocate_run(256, u32::MAX).unwrap(), None);
        assert_eq!(
            arena.allocate_run(256, 3).unwrap(),
            Some(UniformPageRun {
                page_index: 0,
                byte_offset: 256,
                byte_stride: 256,
                count: 3,
            })
        );
    }

    #[test]
    fn large_run_is_a_constant_size_plan_with_checked_page_bounds() {
        let mut arena = UniformPageAllocator::new(4, u64::from(u32::MAX)).unwrap();
        arena.add_pages(&[u32::MAX - 3]).unwrap();
        assert_eq!(arena.allocate_run(4, u32::MAX).unwrap(), None);
        let run = arena.allocate_run(4, u32::MAX / 4).unwrap().unwrap();
        assert_eq!(run.count, u32::MAX / 4);
        assert_eq!(run.byte_offset, 0);
        assert_eq!(arena.allocate(4).unwrap(), None);
        arena.begin();
        assert_eq!(arena.allocate_run(4, u32::MAX / 4).unwrap(), Some(run));
    }
}
