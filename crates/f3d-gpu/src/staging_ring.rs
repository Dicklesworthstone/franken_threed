//! Bounded N-frame persistent staging ring for zero-allocation GPU uploads.
//!
//! Enforces the Queue-Ordering Invariant (`AGENTS.md`): every upload before a
//! `submit()` receives its own disjoint byte range in the active frame slot so
//! consecutive mutations to shared materials/uniforms can never clobber earlier
//! draws in the same submission (Red-A / Blue-B proof).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::layout::{DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT, WRITE_BUFFER_ALIGNMENT};
use f3d_core::ownership::{DataVersion, Epoch};

/// Errors produced by [`StagingRing`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StagingRingError {
    /// Ring slot count must be in `2..=4`.
    InvalidSlotCount {
        /// Requested ring slot count.
        slots: usize,
    },
    /// Byte length or alignment is invalid.
    InvalidRequest {
        /// Requested bytes.
        bytes: u64,
        /// Requested alignment.
        alignment: u64,
    },
    /// No frame slot has been begun yet; call `begin_frame` first.
    NoActiveFrame,
    /// An unsubmitted frame still owns a slot; finish or cancel it first.
    FrameAlreadyActive {
        /// Active ring slot index.
        active_slot: usize,
    },
    /// Submission identities must increase, including after cancellation.
    InvalidEpoch {
        /// Requested submission identity.
        requested: Epoch,
        /// Most recently acquired submission identity.
        last_started: Epoch,
    },
    /// Completion may only acknowledge work that has actually been submitted.
    UnsubmittedCompletion {
        /// Requested completion watermark.
        completed: Epoch,
        /// Most recent submitted frame.
        last_submitted: Epoch,
    },
    /// All ring slots are still in flight on the GPU (backpressure).
    RingFull {
        /// Total slots in ring.
        slots: usize,
        /// Oldest unretired submission epoch.
        oldest_in_flight: Epoch,
    },
    /// Current frame slot does not have enough remaining byte capacity.
    FrameArenaExhausted {
        /// Requested aligned bytes.
        requested: u64,
        /// Remaining bytes in active frame slot.
        remaining: u64,
    },
}

impl fmt::Display for StagingRingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSlotCount { slots } => {
                write!(f, "staging ring requires 2..=4 frame slots, got {slots}")
            }
            Self::InvalidRequest { bytes, alignment } => {
                write!(
                    f,
                    "invalid staging allocation: bytes={bytes}, alignment={alignment}"
                )
            }
            Self::NoActiveFrame => write!(f, "no active staging frame; call begin_frame() first"),
            Self::FrameAlreadyActive { active_slot } => {
                write!(
                    f,
                    "staging frame slot {active_slot} is already active; call finish_frame() first"
                )
            }
            Self::InvalidEpoch {
                requested,
                last_started,
            } => write!(
                f,
                "staging epoch {} must exceed last acquired epoch {}",
                requested.get(),
                last_started.get()
            ),
            Self::UnsubmittedCompletion {
                completed,
                last_submitted,
            } => write!(
                f,
                "completion epoch {} exceeds last submitted epoch {}",
                completed.get(),
                last_submitted.get()
            ),
            Self::RingFull {
                slots,
                oldest_in_flight,
            } => write!(
                f,
                "all {slots} staging ring slots are in flight (oldest epoch {})",
                oldest_in_flight.get()
            ),
            Self::FrameArenaExhausted {
                requested,
                remaining,
            } => write!(
                f,
                "staging frame arena exhausted: requested {requested} bytes, {remaining} remaining"
            ),
        }
    }
}

/// An immutable, disjoint upload range inside one frame slot of a [`StagingRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StagingSlice {
    /// Physical ring buffer index (`0..slot_count`).
    pub frame_slot: usize,
    /// Aligned byte offset inside the ring slot's `GPUBuffer`.
    pub byte_offset: u64,
    /// Usable byte length (rounded up to 4-byte `writeBuffer` alignment).
    pub byte_len: u64,
    /// Submission epoch that owns this slice.
    pub submission_epoch: Epoch,
    /// Content version tag recorded for queue-ordering verification.
    pub data_version: DataVersion,
}

#[derive(Clone, Copy, Debug)]
struct FrameSlotState {
    cursor: u64,
    in_flight_epoch: Option<Epoch>,
}

/// Bounded 2..=4 frame persistent staging ring with explicit GPU-completion retirement.
pub struct StagingRing {
    slot_capacity: u64,
    slots: Vec<FrameSlotState>,
    active_slot: Option<usize>,
    active_epoch: Epoch,
    last_started_epoch: Epoch,
    last_submitted_epoch: Epoch,
    next_slot_cursor: usize,
}

impl StagingRing {
    /// Creates a persistent staging ring with `slot_count` buffers (`2..=4`, typically 3)
    /// each of `slot_capacity_bytes` bytes.
    pub fn new(slot_count: usize, slot_capacity_bytes: u64) -> Result<Self, StagingRingError> {
        if !(2..=4).contains(&slot_count) {
            return Err(StagingRingError::InvalidSlotCount { slots: slot_count });
        }
        if slot_capacity_bytes < DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT as u64 {
            return Err(StagingRingError::InvalidRequest {
                bytes: slot_capacity_bytes,
                alignment: DEFAULT_MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT as u64,
            });
        }
        Ok(Self {
            slot_capacity: slot_capacity_bytes,
            slots: vec![
                FrameSlotState {
                    cursor: 0,
                    in_flight_epoch: None,
                };
                slot_count
            ],
            active_slot: None,
            active_epoch: Epoch::ZERO,
            last_started_epoch: Epoch::ZERO,
            last_submitted_epoch: Epoch::ZERO,
            next_slot_cursor: 0,
        })
    }

    /// Number of persistent frame slots in the ring.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Byte capacity per frame slot.
    #[must_use]
    pub const fn slot_capacity_bytes(&self) -> u64 {
        self.slot_capacity
    }

    /// Begins a new frame submission epoch, acquiring the next retired ring slot.
    ///
    /// Fails with [`StagingRingError::RingFull`] if all slots are still awaiting GPU completion.
    pub fn begin_frame(&mut self, submission_epoch: Epoch) -> Result<usize, StagingRingError> {
        if let Some(active_slot) = self.active_slot {
            return Err(StagingRingError::FrameAlreadyActive { active_slot });
        }
        if submission_epoch <= self.last_started_epoch {
            return Err(StagingRingError::InvalidEpoch {
                requested: submission_epoch,
                last_started: self.last_started_epoch,
            });
        }
        let n = self.slots.len();
        for probe in 0..n {
            let idx = (self.next_slot_cursor + probe) % n;
            if self.slots[idx].in_flight_epoch.is_none() {
                self.slots[idx].cursor = 0;
                self.active_slot = Some(idx);
                self.active_epoch = submission_epoch;
                self.last_started_epoch = submission_epoch;
                self.next_slot_cursor = (idx + 1) % n;
                return Ok(idx);
            }
        }
        let oldest = self
            .slots
            .iter()
            .filter_map(|s| s.in_flight_epoch)
            .min()
            .unwrap_or(Epoch::ZERO);
        Err(StagingRingError::RingFull {
            slots: n,
            oldest_in_flight: oldest,
        })
    }

    /// Allocates an immutable, aligned, disjoint byte slice in the active frame slot.
    ///
    /// Guarantees two writes before one submission NEVER alias the same byte range.
    pub fn allocate_write(
        &mut self,
        bytes: u64,
        alignment: u64,
        data_version: DataVersion,
    ) -> Result<StagingSlice, StagingRingError> {
        let slot_idx = self.active_slot.ok_or(StagingRingError::NoActiveFrame)?;
        let min_align = WRITE_BUFFER_ALIGNMENT as u64;
        if bytes == 0 || alignment < min_align || !alignment.is_power_of_two() {
            return Err(StagingRingError::InvalidRequest { bytes, alignment });
        }

        let slot = &mut self.slots[slot_idx];
        let remaining = self.slot_capacity.saturating_sub(slot.cursor);
        let aligned_len =
            checked_align_up(bytes, min_align).ok_or(StagingRingError::FrameArenaExhausted {
                requested: bytes,
                remaining,
            })?;
        let offset = checked_align_up(slot.cursor, alignment).ok_or(
            StagingRingError::FrameArenaExhausted {
                requested: aligned_len,
                remaining,
            },
        )?;
        let end = offset
            .checked_add(aligned_len)
            .ok_or(StagingRingError::FrameArenaExhausted {
                requested: aligned_len,
                remaining,
            })?;
        if end > self.slot_capacity {
            return Err(StagingRingError::FrameArenaExhausted {
                requested: aligned_len,
                remaining,
            });
        }
        slot.cursor = end;
        Ok(StagingSlice {
            frame_slot: slot_idx,
            byte_offset: offset,
            byte_len: aligned_len,
            submission_epoch: self.active_epoch,
            data_version,
        })
    }

    /// Marks the active frame slot as submitted and in flight on the GPU queue.
    pub fn finish_frame(&mut self) -> Result<(usize, u64), StagingRingError> {
        let slot_idx = self
            .active_slot
            .take()
            .ok_or(StagingRingError::NoActiveFrame)?;
        self.slots[slot_idx].in_flight_epoch = Some(self.active_epoch);
        self.last_submitted_epoch = self.active_epoch;
        Ok((slot_idx, self.slots[slot_idx].cursor))
    }

    /// Releases an unsubmitted frame. Callers must discard every encoded use of
    /// its slices before cancellation; submitted slots are never released here.
    pub fn cancel_frame(&mut self) -> Result<(usize, u64), StagingRingError> {
        let slot_idx = self
            .active_slot
            .take()
            .ok_or(StagingRingError::NoActiveFrame)?;
        let used = self.slots[slot_idx].cursor;
        self.slots[slot_idx].cursor = 0;
        Ok((slot_idx, used))
    }

    /// Retires all ring slots whose `in_flight_epoch <= completed_epoch` after
    /// `queue.onSubmittedWorkDone()` acknowledges GPU completion.
    pub fn retire_completed_epoch(
        &mut self,
        completed_epoch: Epoch,
    ) -> Result<usize, StagingRingError> {
        if completed_epoch > self.last_submitted_epoch {
            return Err(StagingRingError::UnsubmittedCompletion {
                completed: completed_epoch,
                last_submitted: self.last_submitted_epoch,
            });
        }
        let mut retired = 0;
        for slot in &mut self.slots {
            if let Some(ep) = slot.in_flight_epoch {
                if ep <= completed_epoch {
                    slot.in_flight_epoch = None;
                    slot.cursor = 0;
                    retired += 1;
                }
            }
        }
        Ok(retired)
    }

    /// Number of slots currently awaiting GPU completion.
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.in_flight_epoch.is_some())
            .count()
    }
}

#[inline]
fn checked_align_up(v: u64, align: u64) -> Option<u64> {
    let m = align - 1;
    v.checked_add(m).map(|x| x & !m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_a_blue_b_writes_before_one_submit_are_strictly_disjoint() {
        let mut ring = StagingRing::new(3, 4096).unwrap();
        let slot = ring.begin_frame(Epoch::new(1)).unwrap();
        assert_eq!(slot, 0);

        let red = ring.allocate_write(64, 256, DataVersion::new(1)).unwrap();
        let blue = ring.allocate_write(64, 256, DataVersion::new(2)).unwrap();

        assert_eq!(red.frame_slot, blue.frame_slot);
        assert_eq!(red.byte_offset, 0);
        assert_eq!(blue.byte_offset, 256);
        assert!(red.byte_offset + red.byte_len <= blue.byte_offset);
        assert_ne!(red.data_version, blue.data_version);

        let (finished_slot, bytes_used) = ring.finish_frame().unwrap();
        assert_eq!(finished_slot, 0);
        assert_eq!(bytes_used, 320);
    }

    #[test]
    fn three_frame_ring_enforces_backpressure_and_retires_cleanly() {
        let mut ring = StagingRing::new(3, 1024).unwrap();
        for ep in 1..=3 {
            ring.begin_frame(Epoch::new(ep)).unwrap();
            ring.allocate_write(16, 16, DataVersion::new(ep)).unwrap();
            ring.finish_frame().unwrap();
        }
        assert_eq!(ring.in_flight_count(), 3);

        // 4th frame before any retirement MUST fail with backpressure.
        assert_eq!(
            ring.begin_frame(Epoch::new(4)),
            Err(StagingRingError::RingFull {
                slots: 3,
                oldest_in_flight: Epoch::new(1),
            })
        );

        // Retire epoch 1 -> slot 0 becomes reusable immediately.
        assert_eq!(ring.retire_completed_epoch(Epoch::new(1)).unwrap(), 1);
        assert_eq!(ring.in_flight_count(), 2);
        let reused_slot = ring.begin_frame(Epoch::new(4)).unwrap();
        assert_eq!(reused_slot, 0);
    }

    #[test]
    fn active_frames_survive_nested_begin_and_can_be_cancelled() {
        let mut ring = StagingRing::new(2, 1024).unwrap();
        ring.begin_frame(Epoch::new(1)).unwrap();
        let first = ring.allocate_write(64, 256, DataVersion::INITIAL).unwrap();
        assert_eq!(
            ring.begin_frame(Epoch::new(2)),
            Err(StagingRingError::FrameAlreadyActive { active_slot: 0 })
        );
        let second = ring.allocate_write(64, 256, DataVersion::INITIAL).unwrap();
        assert_eq!(first.frame_slot, second.frame_slot);
        assert_eq!(second.byte_offset, 256);
        ring.finish_frame().unwrap();

        ring.begin_frame(Epoch::new(2)).unwrap();
        ring.allocate_write(16, 256, DataVersion::INITIAL).unwrap();
        assert_eq!(ring.cancel_frame().unwrap(), (1, 16));
        assert_eq!(ring.in_flight_count(), 1);
        assert_eq!(ring.begin_frame(Epoch::new(3)).unwrap(), 1);
        assert_eq!(
            ring.allocate_write(16, 256, DataVersion::INITIAL)
                .unwrap()
                .byte_offset,
            0
        );
    }

    #[test]
    fn retired_or_cancelled_epochs_cannot_be_reissued() {
        let mut ring = StagingRing::new(2, 1024).unwrap();
        assert!(matches!(
            ring.begin_frame(Epoch::ZERO),
            Err(StagingRingError::InvalidEpoch { .. })
        ));
        ring.begin_frame(Epoch::new(5)).unwrap();
        ring.finish_frame().unwrap();
        assert!(matches!(
            ring.retire_completed_epoch(Epoch::new(6)),
            Err(StagingRingError::UnsubmittedCompletion { .. })
        ));
        assert_eq!(ring.in_flight_count(), 1);
        ring.retire_completed_epoch(Epoch::new(5)).unwrap();
        assert!(matches!(
            ring.begin_frame(Epoch::new(5)),
            Err(StagingRingError::InvalidEpoch { .. })
        ));
        ring.begin_frame(Epoch::new(6)).unwrap();
        ring.cancel_frame().unwrap();
        assert!(matches!(
            ring.begin_frame(Epoch::new(6)),
            Err(StagingRingError::InvalidEpoch { .. })
        ));
        ring.begin_frame(Epoch::new(7)).unwrap();
        ring.finish_frame().unwrap();
        assert_eq!(ring.retire_completed_epoch(Epoch::new(5)).unwrap(), 0);
        assert_eq!(ring.in_flight_count(), 1);
    }

    #[test]
    fn overflowing_lengths_and_offsets_leave_the_arena_unchanged() {
        let mut ring = StagingRing::new(2, u64::MAX).unwrap();
        ring.begin_frame(Epoch::new(1)).unwrap();
        assert!(matches!(
            ring.allocate_write(u64::MAX, 4, DataVersion::INITIAL),
            Err(StagingRingError::FrameArenaExhausted { .. })
        ));
        let huge = ring
            .allocate_write(u64::MAX - 3, 4, DataVersion::INITIAL)
            .unwrap();
        assert_eq!(huge.byte_offset, 0);
        assert!(matches!(
            ring.allocate_write(4, 256, DataVersion::INITIAL),
            Err(StagingRingError::FrameArenaExhausted { .. })
        ));
        assert_eq!(ring.finish_frame().unwrap(), (0, u64::MAX - 3));
    }
}
