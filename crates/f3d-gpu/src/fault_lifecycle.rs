//! First-backend fault-injection lifecycle contracts:
//! - Queued-effect commit boundaries (`GpuJob` — cancellation is NEVER rollback; `F3D-22a.1`)
//! - Error-scope serialization & generation-tagged delayed `uncapturederror` routing (`F3D-22a.2`)
//! - Device-loss state-class table & fresh-device transition (`F3D-22a.3`)
//! - Submission-epoch retirement & bounded credit window via `onSubmittedWorkDone` (`F3D-22a.5`)

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::handle::DeviceGeneration;
use f3d_core::ownership::Epoch;

use crate::resources::{GpuResourceRegistry, ResourceId};

// ============================================================================
// F3D-22a.1: Queued-effect commit boundaries (cancellation is NEVER rollback)
// ============================================================================

/// Five explicit commit boundaries for GPU upload/render jobs (Plan §11.4; Bead `22a.1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GpuJobState {
    /// CPU-side preparation only; zero WebGPU queue effects issued yet.
    Preparing,
    /// One or more queue transfers (`writeBuffer`, `writeTexture`, `copyExternalImageToTexture`)
    /// have ALREADY been issued onto the queue prior to `queue.submit()`.
    TransferIssued,
    /// `queue.submit()` has been called; GPU work is not retractable.
    Submitted {
        /// Submission epoch assigned at `queue.submit()`.
        epoch: Epoch,
    },
    /// `queue.onSubmittedWorkDone()` acknowledged this submission epoch.
    Completed {
        /// Acknowledged submission epoch.
        epoch: Epoch,
    },
    /// Logical result published at the epoch boundary.
    Published {
        /// Publication epoch.
        epoch: Epoch,
    },
    /// Cancelled at a specific boundary — NEVER claims rollback of already-issued effects!
    Cancelled {
        /// Boundary reached before cancellation arrived.
        at_boundary: CancelBoundary,
        /// True iff any `writeBuffer`/`writeTexture`/`submit` effect was already issued.
        effects_issued: bool,
        /// Always `false` when `effects_issued == true` (Plan §11.4 / AGENTS.md).
        rollback_claimed: bool,
    },
    /// Failed due to validation error, OOM, or device loss.
    Failed,
}

/// Boundary at which a [`GpuJob`] observed cancellation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CancelBoundary {
    /// Cancelled during `Preparing` (nothing issued; staging reclaimable).
    BeforeIssue,
    /// Cancelled after `writeBuffer`/`writeTexture`/`copyExternalImageToTexture` before `submit()`.
    AfterTransferBeforeSubmit,
    /// Cancelled after `queue.submit()` (not retractable; completion still tracked for retirement).
    AfterSubmit,
}

/// Destination visibility class for a queued GPU upload transfer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TransferDestinationKind {
    /// Private versioned staging/slice buffer (preferred: cancelled publication stays invisible).
    PrivateVersioned,
    /// Source-contract shared buffer (partial issued effect preserved as upstream would observe).
    SharedSourceVisible,
}

/// Terminal telemetry outcome for a [`GpuJob`] (guarantees no false rollback claims).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpuJobOutcome {
    /// Job identifier.
    pub job_id: u64,
    /// Terminal or current state.
    pub state: GpuJobState,
    /// True iff any queue transfer or submit effect was issued.
    pub effects_issued: bool,
    /// True iff logical publication occurred (MUST be `false` on cancellation!).
    pub published: bool,
    /// Human-readable audit description (`"effect issued, publication cancelled"`, etc.).
    pub summary: String,
}

/// Tracked GPU upload/render job enforcing explicit queued-effect commit boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpuJob {
    /// Unique job identifier.
    pub job_id: u64,
    /// Owning device generation.
    pub device_generation: DeviceGeneration,
    /// Destination visibility class.
    pub destination: TransferDestinationKind,
    /// Current commit-boundary state.
    pub state: GpuJobState,
    /// Count of issued queue transfers (`writeBuffer`/`writeTexture`/`copyExternalImageToTexture`).
    pub transfers_issued: u32,
    /// Submission still awaiting retirement after cancellation, or the
    /// submission that preceded a terminal failure (even with no transfers).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub terminal_submission: Option<Epoch>,
}

impl GpuJob {
    /// Starts a new GPU job in `Preparing` (zero effects issued).
    pub const fn new(
        job_id: u64,
        device_generation: DeviceGeneration,
        destination: TransferDestinationKind,
    ) -> Self {
        Self {
            job_id,
            device_generation,
            destination,
            state: GpuJobState::Preparing,
            transfers_issued: 0,
            terminal_submission: None,
        }
    }

    /// Records a queue-effect transfer (`writeBuffer`/`writeTexture`/`copyExternalImageToTexture`).
    /// Immediately advances `Preparing` → `TransferIssued` because these calls are ALREADY queue
    /// effects before `queue.submit()`.
    pub fn record_queue_transfer(&mut self) -> Result<(), &'static str> {
        match self.state {
            GpuJobState::Preparing | GpuJobState::TransferIssued => {
                self.transfers_issued = self.transfers_issued.saturating_add(1);
                self.state = GpuJobState::TransferIssued;
                Ok(())
            }
            _ => Err("cannot issue queue transfer after submit, cancel, fail, or publish"),
        }
    }

    /// Records `queue.submit()` at `epoch`.
    pub fn record_submit(&mut self, epoch: Epoch) -> Result<(), &'static str> {
        match self.state {
            GpuJobState::Preparing | GpuJobState::TransferIssued => {
                self.state = GpuJobState::Submitted { epoch };
                Ok(())
            }
            _ => Err("cannot submit job in current state"),
        }
    }

    /// Records `queue.onSubmittedWorkDone()` completion acknowledgement.
    pub fn record_completion(&mut self, acked_epoch: Epoch) -> Result<(), &'static str> {
        match self.state {
            GpuJobState::Submitted { epoch } if acked_epoch.get() >= epoch.get() => {
                self.state = GpuJobState::Completed { epoch };
                Ok(())
            }
            GpuJobState::Cancelled {
                at_boundary: CancelBoundary::AfterSubmit,
                ..
            } if self
                .terminal_submission
                .is_some_and(|epoch| epoch <= acked_epoch) =>
            {
                // Retire exactly once without restoring publication rights.
                self.terminal_submission = None;
                Ok(())
            }
            _ => Err("cannot complete unsubmitted or unacknowledged job"),
        }
    }

    /// Publishes logical visibility at the epoch boundary (refused if cancelled or failed!).
    pub fn record_publish(&mut self) -> Result<(), &'static str> {
        match self.state {
            GpuJobState::Completed { epoch } => {
                self.state = GpuJobState::Published { epoch };
                Ok(())
            }
            _ => Err(
                "cannot publish job that is not Completed (stale/cancelled publication refused)",
            ),
        }
    }

    /// Cancels the job at its exact current commit boundary without ever claiming rollback of
    /// already-issued queue effects.
    pub fn cancel(&mut self) -> GpuJobOutcome {
        let (next_state, summary) = match self.state {
            GpuJobState::Preparing => (
                GpuJobState::Cancelled {
                    at_boundary: CancelBoundary::BeforeIssue,
                    effects_issued: false,
                    rollback_claimed: false,
                },
                String::from(
                    "cancelled before issue: zero queue effects issued; staging reclaimed",
                ),
            ),
            GpuJobState::TransferIssued => {
                let vis = match self.destination {
                    TransferDestinationKind::PrivateVersioned => {
                        "private versioned destination kept invisible"
                    }
                    TransferDestinationKind::SharedSourceVisible => {
                        "shared buffer state preserved per source contract"
                    }
                };
                (
                    GpuJobState::Cancelled {
                        at_boundary: CancelBoundary::AfterTransferBeforeSubmit,
                        effects_issued: true,
                        rollback_claimed: false,
                    },
                    format!("effect issued, publication cancelled ({vis}; no rollback claimed)"),
                )
            }
            GpuJobState::Submitted { .. } | GpuJobState::Completed { .. } => {
                let summary = if let GpuJobState::Submitted { epoch } = self.state {
                    self.terminal_submission = Some(epoch);
                    "publication cancelled, completion tracked for retirement"
                } else {
                    "publication cancelled after completion"
                };
                (
                    GpuJobState::Cancelled {
                        at_boundary: CancelBoundary::AfterSubmit,
                        effects_issued: true,
                        rollback_claimed: false,
                    },
                    String::from(summary),
                )
            }
            GpuJobState::Published { epoch } => {
                return GpuJobOutcome {
                    job_id: self.job_id,
                    state: GpuJobState::Published { epoch },
                    effects_issued: true,
                    published: true,
                    summary: String::from("already published before cancellation arrived"),
                };
            }
            existing @ (GpuJobState::Cancelled { .. } | GpuJobState::Failed) => {
                let effects = matches!(
                    existing,
                    GpuJobState::Cancelled {
                        effects_issued: true,
                        ..
                    }
                ) || self.transfers_issued > 0
                    || self.terminal_submission.is_some();
                return GpuJobOutcome {
                    job_id: self.job_id,
                    state: existing,
                    effects_issued: effects,
                    published: false,
                    summary: String::from("already terminal"),
                };
            }
        };
        self.state = next_state;
        let effects_issued = matches!(
            next_state,
            GpuJobState::Cancelled {
                effects_issued: true,
                ..
            }
        );
        GpuJobOutcome {
            job_id: self.job_id,
            state: next_state,
            effects_issued,
            published: false,
            summary,
        }
    }

    /// Marks the job failed (e.g. device loss or validation error).
    pub fn mark_failed(&mut self) {
        match self.state {
            GpuJobState::Published { .. } | GpuJobState::Cancelled { .. } | GpuJobState::Failed => {
                return;
            }
            GpuJobState::Submitted { epoch } | GpuJobState::Completed { epoch } => {
                self.terminal_submission = Some(epoch);
            }
            GpuJobState::Preparing | GpuJobState::TransferIssued => {}
        }
        self.state = GpuJobState::Failed;
    }
}

// ============================================================================
// F3D-22a.2: Error-scope serialization & generation-tagged delayed errors
// ============================================================================

/// WebGPU `GPUErrorFilter` categories.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ErrorScopeFilter {
    /// `"validation"`
    Validation,
    /// `"out-of-memory"`
    OutOfMemory,
    /// `"internal"`
    Internal,
}

/// Structured error captured either inside a LIFO error scope or via delayed `uncapturederror`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeviceErrorEvent {
    /// Device generation on which the error occurred.
    pub device_generation: DeviceGeneration,
    /// Error filter category.
    pub filter: ErrorScopeFilter,
    /// Error message.
    pub message: String,
    /// True if captured asynchronously via `uncapturederror` outside any open scope.
    pub is_delayed_uncaptured: bool,
    /// Optional scope label if caught inside a serialized error scope.
    pub scope_label: Option<String>,
}

/// Strict LIFO WebGPU error-scope serializer preventing interleaved async scopes and
/// routing delayed `uncapturederror` events with device-generation tags (`F3D-22a.2`).
pub struct ErrorScopeSerializer {
    active_generation: DeviceGeneration,
    stack: Vec<(ErrorScopeFilter, String, Vec<DeviceErrorEvent>)>,
    uncaptured_events: Vec<DeviceErrorEvent>,
}

impl ErrorScopeSerializer {
    /// Creates an error-scope serializer bound to `device_generation`.
    pub fn new(device_generation: DeviceGeneration) -> Self {
        Self {
            active_generation: device_generation,
            stack: Vec::new(),
            uncaptured_events: Vec::new(),
        }
    }

    /// Current open error-scope depth.
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    /// Delayed `uncapturederror` events recorded outside open scopes.
    pub fn uncaptured_events(&self) -> &[DeviceErrorEvent] {
        &self.uncaptured_events
    }

    /// Pushes a serialized error scope (`device.pushErrorScope(filter)`).
    pub fn push_scope(&mut self, filter: ErrorScopeFilter, label: impl Into<String>) {
        self.stack.push((filter, label.into(), Vec::new()));
    }

    /// Routes an error either to the innermost matching error scope or to `uncaptured_events`.
    pub fn record_gpu_error(
        &mut self,
        device_generation: DeviceGeneration,
        filter: ErrorScopeFilter,
        message: impl Into<String>,
    ) {
        let msg = message.into();
        if device_generation == self.active_generation {
            for (scope_filter, label, captured) in self.stack.iter_mut().rev() {
                if *scope_filter == filter {
                    captured.push(DeviceErrorEvent {
                        device_generation,
                        filter,
                        message: msg,
                        is_delayed_uncaptured: false,
                        scope_label: Some(label.clone()),
                    });
                    return;
                }
            }
        }
        self.uncaptured_events.push(DeviceErrorEvent {
            device_generation,
            filter,
            message: msg,
            is_delayed_uncaptured: true,
            scope_label: None,
        });
    }

    /// Pops the innermost error scope (`device.popErrorScope()`), enforcing strict LIFO order.
    /// Leaves the stack unchanged if `expected_filter` does not match the top scope.
    pub fn pop_scope(
        &mut self,
        expected_filter: ErrorScopeFilter,
    ) -> Result<Vec<DeviceErrorEvent>, &'static str> {
        let Some((top_filter, _, _)) = self.stack.last() else {
            return Err("popErrorScope called with empty error-scope stack");
        };
        if *top_filter != expected_filter {
            return Err("popErrorScope filter mismatch (interleaved non-LIFO scope violation)");
        }
        let (_, _label, captured) = self.stack.pop().expect("checked non-empty");
        Ok(captured)
    }

    /// Resets open scopes when advancing to a fresh device generation after loss.
    pub fn reset_for_generation(&mut self, next_gen: DeviceGeneration) {
        self.active_generation = next_gen;
        self.stack.clear();
    }
}

// ============================================================================
// F3D-22a.3: Device-loss state-class table & fresh-device recovery policy
// ============================================================================

/// Classification of GPU state upon WebGPU `device.lost` (Plan §11.5; Bead `22a.3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LossRecoveryClass {
    /// Immutable CPU-backed resources (static vertex/index buffers, static textures, compiled
    /// pipelines) may be transparently recreated on the fresh device generation.
    AutomaticRecreatable,
    /// Stateful GPU-resident targets (offscreen render targets, ping-pong compute sim state,
    /// temporal history textures) CANNOT be transparently guessed — must surface loss cleanly
    /// to application lifecycle hooks and invalidate prior handles.
    NonRecoverableAppNotified,
}

/// Entry in the device-loss state-class table.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StateClassEntry {
    /// Resource or state description (e.g. `"static_geometry_megabuffer"`, `"ping_pong_render_target"`).
    pub state_name: String,
    /// Recovery class.
    pub recovery_class: LossRecoveryClass,
    /// Policy action taken on `device.lost`.
    pub action_on_loss: String,
}

/// Returns the canonical FrankenThreeD device-loss state-class table (`F3D-22a.3`).
pub fn canonical_device_loss_state_table() -> Vec<StateClassEntry> {
    alloc::vec![
        StateClassEntry {
            state_name: String::from("static_geometry_and_attribute_buffers"),
            recovery_class: LossRecoveryClass::AutomaticRecreatable,
            action_on_loss: String::from("re-upload from immutable CPU shadow on fresh generation"),
        },
        StateClassEntry {
            state_name: String::from("immutable_textures_and_samplers"),
            recovery_class: LossRecoveryClass::AutomaticRecreatable,
            action_on_loss: String::from(
                "recreate from retained source image/bitmap on fresh generation"
            ),
        },
        StateClassEntry {
            state_name: String::from("shader_modules_and_pipeline_variants"),
            recovery_class: LossRecoveryClass::AutomaticRecreatable,
            action_on_loss: String::from("invalidate old generation cache and recompile lazily"),
        },
        StateClassEntry {
            state_name: String::from("render_bundles"),
            recovery_class: LossRecoveryClass::AutomaticRecreatable,
            action_on_loss: String::from(
                "invalidate old generation bundles and re-record on next frame"
            ),
        },
        StateClassEntry {
            state_name: String::from("gpu_render_targets_and_temporal_history"),
            recovery_class: LossRecoveryClass::NonRecoverableAppNotified,
            action_on_loss: String::from(
                "discard history, reset TAA/SSGI accumulation, notify app loss hook"
            ),
        },
        StateClassEntry {
            state_name: String::from("stateful_compute_simulation_buffers"),
            recovery_class: LossRecoveryClass::NonRecoverableAppNotified,
            action_on_loss: String::from(
                "surface device-loss event to application; never fabricate state"
            ),
        },
    ]
}

// ============================================================================
// F3D-22a.5: Submission-epoch retirement & bounded credit window
// ============================================================================

/// Reason a submission cannot acquire a credit.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CreditWindowError {
    /// All `max_in_flight` credits are currently occupied; caller must await an ack before submitting.
    WindowFull {
        /// Configured max in-flight credits (e.g. 2 in scored bench protocol).
        max_in_flight: usize,
        /// Oldest unacknowledged submission epoch.
        oldest_pending_epoch: Epoch,
    },
    /// Monotonic epoch violation.
    NonMonotonicEpoch,
    /// The queue failed or its device was lost. Create a tracker for the fresh generation.
    TerminalFailure,
}

impl fmt::Display for CreditWindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WindowFull {
                max_in_flight,
                oldest_pending_epoch,
            } => write!(
                f,
                "submission credit window full (max_in_flight={max_in_flight}, oldest_epoch={})",
                oldest_pending_epoch.get()
            ),
            Self::NonMonotonicEpoch => write!(f, "submission epoch must increase monotonically"),
            Self::TerminalFailure => write!(f, "submission tracker belongs to a failed queue"),
        }
    }
}

/// Summary of one `onSubmittedWorkDone` acknowledgement or terminal-cleanup pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EpochAckSummary {
    /// High-water-mark epoch acknowledged (or failed).
    pub high_water_epoch: Epoch,
    /// Number of submission credits released.
    pub credits_released: usize,
    /// Number of queued GPU resources retired.
    pub resources_retired: usize,
    /// Number of logical frames newly counted as completed (`0` on terminal failure!).
    pub completed_frames_added: u64,
    /// True iff this came from a terminal failure/device-loss path.
    pub was_terminal_failure: bool,
}

/// Coarse submission-epoch tracker & bounded credit window (`F3D-22a.5`).
///
/// - Enforces a configurable `max_in_flight` window (2 for scored bench lane; never drops
///   on-screen draws).
/// - Treats `onSubmittedWorkDone` as a **high-water-mark acknowledgement** retiring all
///   epochs `<= acked_epoch` together (never a serial per-frame self-await).
/// - On device loss or rejected `onSubmittedWorkDone`, executes terminal cleanup releasing
///   credits and retiring resources **without counting failed frames as completed**.
pub struct SubmissionEpochTracker {
    max_in_flight: usize,
    enforce_window: bool,
    generation: DeviceGeneration,
    terminal: bool,
    last_submitted_epoch: u64,
    last_acked_epoch: u64,
    in_flight_epochs: Vec<Epoch>,
    completed_frames: u64,
    failed_frames: u64,
    queued_retirements: Vec<(Epoch, ResourceId)>,
}

impl SubmissionEpochTracker {
    /// Creates a tracker for the initial device. Enable the window in the bench lane.
    pub fn new(max_in_flight: usize, enforce_window: bool) -> Self {
        Self::for_device(DeviceGeneration::INITIAL, max_in_flight, enforce_window)
    }

    /// Bind callbacks to the device that issued the submissions, including after recovery.
    pub fn for_device(
        generation: DeviceGeneration,
        max_in_flight: usize,
        enforce_window: bool,
    ) -> Self {
        Self {
            max_in_flight: max_in_flight.max(1),
            enforce_window,
            generation,
            terminal: false,
            last_submitted_epoch: 0,
            last_acked_epoch: 0,
            in_flight_epochs: Vec::new(),
            completed_frames: 0,
            failed_frames: 0,
            queued_retirements: Vec::new(),
        }
    }

    /// Number of currently unacknowledged submissions in flight.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight_epochs.len()
    }

    /// Available credit count in the window.
    pub fn available_credits(&self) -> usize {
        self.max_in_flight
            .saturating_sub(self.in_flight_epochs.len())
    }

    /// Total frames acknowledged via successful `onSubmittedWorkDone`.
    pub const fn completed_frames(&self) -> u64 {
        self.completed_frames
    }

    /// Total frames retired via terminal failure/loss cleanup (NEVER added to `completed_frames`!).
    pub const fn failed_frames(&self) -> u64 {
        self.failed_frames
    }

    /// Records a `queue.submit()` and acquires one credit, returning its monotonic [`Epoch`].
    pub fn record_submit(&mut self) -> Result<Epoch, CreditWindowError> {
        if self.terminal {
            return Err(CreditWindowError::TerminalFailure);
        }
        if self.enforce_window && self.in_flight_epochs.len() >= self.max_in_flight {
            return Err(CreditWindowError::WindowFull {
                max_in_flight: self.max_in_flight,
                oldest_pending_epoch: self.in_flight_epochs[0],
            });
        }
        self.last_submitted_epoch = self
            .last_submitted_epoch
            .checked_add(1)
            .ok_or(CreditWindowError::NonMonotonicEpoch)?;
        let epoch = Epoch::new(self.last_submitted_epoch);
        self.in_flight_epochs.push(epoch);
        Ok(epoch)
    }

    /// Queues a resource for deferred retirement once `epoch` is acknowledged.
    pub fn queue_resource_retirement(&mut self, epoch: Epoch, id: ResourceId) {
        if !self.terminal
            && id.device_generation == self.generation
            && epoch.get() > self.last_acked_epoch
            && epoch.get() <= self.last_submitted_epoch
        {
            self.queued_retirements.push((epoch, id));
        }
    }

    /// Processes a successful `queue.onSubmittedWorkDone()` high-water-mark acknowledgement:
    /// retires all epochs `<= acked_epoch`, releases credits, updates `registry`, and increments
    /// `completed_frames`.
    pub fn on_submitted_work_done(
        &mut self,
        acked_epoch: Epoch,
        registry: &mut GpuResourceRegistry,
    ) -> EpochAckSummary {
        if self.terminal
            || registry.is_device_lost()
            || registry.active_generation() != self.generation
        {
            return self.on_terminal_failure(registry);
        }
        // Epochs are contiguous. A duplicate or an unissued value cannot
        // acknowledge work, including work submitted after this callback.
        if acked_epoch.get() <= self.last_acked_epoch
            || acked_epoch.get() > self.last_submitted_epoch
        {
            return EpochAckSummary {
                high_water_epoch: Epoch::new(self.last_acked_epoch),
                credits_released: 0,
                resources_retired: 0,
                completed_frames_added: 0,
                was_terminal_failure: false,
            };
        }
        self.last_acked_epoch = acked_epoch.get();
        let before = self.in_flight_epochs.len();
        self.in_flight_epochs
            .retain(|ep| ep.get() > self.last_acked_epoch);
        let credits_released = before.saturating_sub(self.in_flight_epochs.len());
        self.completed_frames = self
            .completed_frames
            .saturating_add(credits_released as u64);

        self.queued_retirements
            .retain(|(ep, _)| ep.get() > self.last_acked_epoch);
        let resources_retired = registry.acknowledge_epoch(Epoch::new(self.last_acked_epoch));

        EpochAckSummary {
            high_water_epoch: Epoch::new(self.last_acked_epoch),
            credits_released,
            resources_retired,
            completed_frames_added: credits_released as u64,
            was_terminal_failure: false,
        }
    }

    /// Terminal cleanup path on device loss or rejected `onSubmittedWorkDone` promise:
    /// forces retirement of all outstanding epochs and releases all credits **WITHOUT** counting
    /// any failed/lost submission as a completed frame (Plan §11.4 / §16.3; Bead `22a.5`).
    pub fn on_terminal_failure(&mut self, registry: &mut GpuResourceRegistry) -> EpochAckSummary {
        let credits_released = self.in_flight_epochs.len();
        let high_water = Epoch::new(self.last_submitted_epoch);
        self.in_flight_epochs.clear();
        self.queued_retirements.clear();
        self.failed_frames = self.failed_frames.saturating_add(credits_released as u64);
        let resources_retired = if !self.terminal
            && !registry.is_device_lost()
            && registry.active_generation() == self.generation
        {
            registry.mark_device_lost()
        } else {
            0
        };
        self.terminal = true;

        EpochAckSummary {
            high_water_epoch: high_water,
            credits_released,
            resources_retired,
            completed_frames_added: 0, // NEVER count lost/failed frames as completed!
            was_terminal_failure: true,
        }
    }
}

// ============================================================================
// F3D-22a.4: Lifecycle cancellation matrix (boundary x fault action)
// ============================================================================

/// Supported await/commit boundaries from the `22a.1` job model and `02.5` region model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LifecycleBoundary {
    /// Before any GPU transfer or command has been issued.
    Preparing,
    /// After `writeBuffer`/`writeTexture`/`copyExternalImageToTexture` (queue effect committed).
    TransferIssued,
    /// After `queue.submit()` (GPU work in flight; not retractable).
    Submitted,
    /// After `onSubmittedWorkDone` resolved, prior to logical publication.
    Completed,
    /// At logical epoch publication boundary.
    Publication,
    /// During asynchronous adapter/device negotiation.
    DeviceAcquire,
    /// During asynchronous `createRenderPipelineAsync` / `createComputePipelineAsync`.
    PipelineCompile,
    /// During asynchronous asset/texture decode.
    AssetDecode,
    /// During asynchronous `GPUBuffer.mapAsync` readback mapping.
    ReadbackMap,
}

/// All 9 supported lifecycle boundaries in canonical order.
pub const ALL_LIFECYCLE_BOUNDARIES: [LifecycleBoundary; 9] = [
    LifecycleBoundary::Preparing,
    LifecycleBoundary::TransferIssued,
    LifecycleBoundary::Submitted,
    LifecycleBoundary::Completed,
    LifecycleBoundary::Publication,
    LifecycleBoundary::DeviceAcquire,
    LifecycleBoundary::PipelineCompile,
    LifecycleBoundary::AssetDecode,
    LifecycleBoundary::ReadbackMap,
];

/// Fault/interruption actions exercised across every lifecycle boundary (`F3D-22a.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LifecycleFaultAction {
    /// Cancel the owning Asupersync region at this boundary.
    CancelRegion,
    /// Dispose the target GPU resource while asynchronous work is still pending.
    DisposeWhilePending,
    /// Force Wasm linear `memory.grow` mid-operation (`F3D-05.4`).
    WasmMemoryGrow,
    /// Deliver a delayed async worker/decode result after slot ID reuse (ABA generation check).
    DelayedResultAfterIdReuse,
}

/// All 4 lifecycle fault actions in canonical order.
pub const ALL_LIFECYCLE_ACTIONS: [LifecycleFaultAction; 4] = [
    LifecycleFaultAction::CancelRegion,
    LifecycleFaultAction::DisposeWhilePending,
    LifecycleFaultAction::WasmMemoryGrow,
    LifecycleFaultAction::DelayedResultAfterIdReuse,
];

/// Generated scenario cell in the `(boundary x action)` lifecycle cancellation matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LifecycleScenario {
    /// Deterministic scenario identifier.
    pub id: String,
    /// Targeted await/commit boundary.
    pub boundary: LifecycleBoundary,
    /// Fault action injected at `boundary`.
    pub action: LifecycleFaultAction,
    /// Expected documented terminal outcome class (never claiming rollback of issued effects).
    pub expected_terminal_state: &'static str,
}

/// Recorded execution result for one lifecycle matrix cell (archived under `evidence/22a.4/`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LifecycleScenarioOutcome {
    /// Scenario ID matching [`LifecycleScenario::id`].
    pub id: String,
    /// Executed boundary.
    pub boundary: LifecycleBoundary,
    /// Executed action.
    pub action: LifecycleFaultAction,
    /// Observed terminal state.
    pub terminal_state: String,
    /// Count of leaked GPU/CPU resources after drain (must be `0`).
    pub leaked_resources: usize,
    /// Count of stale/late publications observed (must be `0`).
    pub stale_publications: usize,
    /// `true` iff any false rollback of issued GPU effects was claimed (must be `false`).
    pub claimed_false_rollback: bool,
    /// `true` iff owning region drained cleanly before teardown.
    pub region_drained: bool,
}

/// Generates the full bounded `(boundary x action)` lifecycle cancellation matrix (`9 x 4 = 36`
/// cells, ensuring every boundary appears at least once for every fault action).
#[must_use]
pub fn generate_lifecycle_matrix() -> Vec<LifecycleScenario> {
    let mut out = Vec::with_capacity(ALL_LIFECYCLE_BOUNDARIES.len() * ALL_LIFECYCLE_ACTIONS.len());
    for &boundary in &ALL_LIFECYCLE_BOUNDARIES {
        for &action in &ALL_LIFECYCLE_ACTIONS {
            let expected_terminal_state = match (boundary, action) {
                (LifecycleBoundary::Preparing, LifecycleFaultAction::CancelRegion) => {
                    "cancelled_before_issue_nothing_issued"
                }
                (LifecycleBoundary::TransferIssued, LifecycleFaultAction::CancelRegion) => {
                    "effect_issued_publication_cancelled_no_rollback"
                }
                (LifecycleBoundary::Submitted, LifecycleFaultAction::CancelRegion) => {
                    "submitted_not_retractable_retired_on_completion"
                }
                (_, LifecycleFaultAction::CancelRegion) => "cancelled_drained_no_stale_publication",
                (_, LifecycleFaultAction::DisposeWhilePending) => {
                    "disposed_pending_cleaned_balanced_accounting"
                }
                (_, LifecycleFaultAction::WasmMemoryGrow) => {
                    "borrow_guarded_growth_reacquired_safely"
                }
                (_, LifecycleFaultAction::DelayedResultAfterIdReuse) => {
                    "stale_generation_rejected_no_aba_publication"
                }
            };
            out.push(LifecycleScenario {
                id: alloc::format!("{boundary:?}::{action:?}"),
                boundary,
                action,
                expected_terminal_state,
            });
        }
    }
    out
}

/// Verifies every executed lifecycle scenario reached a documented terminal state with zero
/// leaked resources, zero stale publications, clean region drain, and no false rollback claims.
pub fn verify_lifecycle_matrix_outcomes(
    outcomes: &[LifecycleScenarioOutcome],
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    if outcomes.is_empty() {
        errors.push(String::from("lifecycle matrix outcomes cannot be empty"));
        return Err(errors);
    }
    for o in outcomes {
        if o.terminal_state.trim().is_empty() {
            errors.push(alloc::format!("{}: empty terminal_state", o.id));
        }
        if o.leaked_resources > 0 {
            errors.push(alloc::format!(
                "{}: leaked {} resource(s) after drain",
                o.id,
                o.leaked_resources
            ));
        }
        if o.stale_publications > 0 {
            errors.push(alloc::format!(
                "{}: observed {} stale publication(s)",
                o.id,
                o.stale_publications
            ));
        }
        if o.claimed_false_rollback {
            errors.push(alloc::format!(
                "{}: falsely claimed rollback of issued GPU effect",
                o.id
            ));
        }
        if !o.region_drained {
            errors.push(alloc::format!("{}: owning region failed to drain", o.id));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
