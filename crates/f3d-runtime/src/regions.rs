//! Region granularity and priority policy for FrankenThreeD (Plan §11.3, Bead `58j.5`).
//!
//! # Invariant: Never One Task Per Object, Triangle, Uniform, or Draw
//!
//! Async regions belong strictly at coarse lifecycle boundaries:
//! - [`SessionRegion`]: owns device/session lifetime.
//! - [`SceneRegion`]: owns pending preparation for one scene/view generation.
//! - [`AssetPrepRegion`]: bounded asset decode/transcode/preprocess chunks.
//! - [`ShaderPrepRegion`]: async shader/pipeline preparation.
//! - [`WorkerJobRegion`]: generation-tagged background worker jobs.
//!
//! Per-frame transform propagation, culling, uniform packing, and command
//! submission execute synchronously as batched work inside a host-turn callback
//! outside async task machinery (Plan §4.9). Asynchronous preparation publishes
//! results only through generation-checked [`PublicationToken`]s at explicit
//! frame/source boundaries.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::publication::PublishedState;
use std::collections::VecDeque;
use std::fmt;

/// Admitted coarse async region kinds (Plan §11.3).
///
/// Fine-grained per-object, per-triangle, per-uniform, or per-draw tasks are
/// intentionally absent from this vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionKind {
    /// Application / GPU device session root lifetime.
    Session,
    /// Per-scene or per-view lifetime; monotonically versioned on replacement.
    Scene,
    /// Bounded asset decoding, transcoding, and geometry preprocessing.
    AssetPrep,
    /// Asynchronous shader translation and WebGPU pipeline compilation.
    ShaderPrep,
    /// Bounded generation-tagged background worker job.
    WorkerJob,
}

/// Priority classes for cooperative browser work scheduling (Plan §11.3).
///
/// Preserves UI responsiveness and cancellation progress without starving
/// ordinary background asset work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PriorityLevel {
    /// Highest: UI callbacks, teardown, and cancellation checkpoints.
    UiCancel = 0,
    /// Middle: scene-critical shader/resource preparation needed to present.
    SceneCritical = 1,
    /// Lowest: background asset streaming, decoding, and preprocessing chunks.
    BackgroundAsset = 2,
}

/// Errors returned by region lifecycle or publication-boundary checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// The owning [`SessionRegion`] has already been closed.
    SessionClosed,
    /// The target [`SceneRegion`] is closed or has been replaced by a newer generation.
    StaleSceneGeneration {
        /// Generation stamped on the child handle or token.
        token_generation: u64,
        /// Current live generation of the owning scene region.
        active_generation: u64,
    },
    /// Monotonic generation counter exhausted (`u64::MAX`).
    GenerationExhausted,
    /// The session identifier on a child token did not match this session.
    SessionMismatch,
}

impl fmt::Display for RegionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SessionClosed => write!(f, "session region is closed"),
            Self::StaleSceneGeneration {
                token_generation,
                active_generation,
            } => write!(
                f,
                "stale scene generation: token={token_generation}, active={active_generation}"
            ),
            Self::GenerationExhausted => write!(f, "region generation counter exhausted"),
            Self::SessionMismatch => write!(f, "publication token belongs to another session"),
        }
    }
}

/// Generation-tagged capability token required to publish any async preparation
/// outcome back into live scene/session state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PublicationToken {
    /// Kind of region that produced the asynchronous result.
    pub kind: RegionKind,
    /// Owning session generation.
    pub session_generation: u64,
    /// Owning scene generation at spawn time.
    pub scene_generation: u64,
    /// Monotonic child region identifier within the owning scene.
    pub child_id: u64,
}

/// Child region handle for bounded asset preparation chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AssetPrepRegion {
    token: PublicationToken,
}

impl AssetPrepRegion {
    /// Returns the generation-checked publication token for this asset region.
    #[must_use]
    pub const fn token(&self) -> PublicationToken {
        self.token
    }
}

/// Child region handle for shader and WebGPU pipeline preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderPrepRegion {
    token: PublicationToken,
}

impl ShaderPrepRegion {
    /// Returns the generation-checked publication token for this shader region.
    #[must_use]
    pub const fn token(&self) -> PublicationToken {
        self.token
    }
}

/// Child region handle for generation-tagged background worker jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkerJobRegion {
    token: PublicationToken,
}

impl WorkerJobRegion {
    /// Returns the generation-checked publication token for this worker region.
    #[must_use]
    pub const fn token(&self) -> PublicationToken {
        self.token
    }
}

/// Per-scene or per-view lifetime region owned by a [`SessionRegion`].
#[derive(Clone, Debug)]
pub struct SceneRegion {
    session_generation: u64,
    scene_generation: u64,
    next_child_id: u64,
    closed: bool,
    published: PublishedState,
}

impl SceneRegion {
    fn new(session_generation: u64, scene_generation: u64) -> Self {
        Self {
            session_generation,
            scene_generation,
            next_child_id: 1,
            closed: false,
            published: PublishedState::new(scene_generation as u32),
        }
    }

    /// Returns this scene region's monotonic generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.scene_generation
    }

    /// Returns whether this scene region is still open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        !self.closed
    }

    /// Returns the latest value published through the generation gate, if any.
    #[must_use]
    pub fn last_published_value(&self) -> Option<u32> {
        self.published.value()
    }

    fn alloc_token(&mut self, kind: RegionKind) -> Result<PublicationToken, RegionError> {
        if self.closed {
            return Err(RegionError::StaleSceneGeneration {
                token_generation: self.scene_generation,
                active_generation: self.scene_generation.saturating_add(1),
            });
        }
        let child_id = self.next_child_id;
        self.next_child_id = self
            .next_child_id
            .checked_add(1)
            .ok_or(RegionError::GenerationExhausted)?;
        Ok(PublicationToken {
            kind,
            session_generation: self.session_generation,
            scene_generation: self.scene_generation,
            child_id,
        })
    }

    /// Spawns an [`AssetPrepRegion`] bound to this scene generation.
    pub fn open_asset_prep(&mut self) -> Result<AssetPrepRegion, RegionError> {
        Ok(AssetPrepRegion {
            token: self.alloc_token(RegionKind::AssetPrep)?,
        })
    }

    /// Spawns a [`ShaderPrepRegion`] bound to this scene generation.
    pub fn open_shader_prep(&mut self) -> Result<ShaderPrepRegion, RegionError> {
        Ok(ShaderPrepRegion {
            token: self.alloc_token(RegionKind::ShaderPrep)?,
        })
    }

    /// Spawns a [`WorkerJobRegion`] bound to this scene generation.
    pub fn open_worker_job(&mut self) -> Result<WorkerJobRegion, RegionError> {
        Ok(WorkerJobRegion {
            token: self.alloc_token(RegionKind::WorkerJob)?,
        })
    }
}

/// Root session lifetime region enforcing that child regions can never outlive
/// their owning session or publish across scene replacement boundaries.
#[derive(Clone, Debug)]
pub struct SessionRegion {
    session_generation: u64,
    closed: bool,
    active_scene: Option<SceneRegion>,
    next_scene_generation: u64,
}

impl SessionRegion {
    /// Opens a fresh root session region with the given monotonic session generation.
    #[must_use]
    pub fn new(session_generation: u64) -> Self {
        Self {
            session_generation,
            closed: false,
            active_scene: None,
            next_scene_generation: 1,
        }
    }

    /// Returns this session's generation identifier.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.session_generation
    }

    /// Returns whether this session region is open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        !self.closed
    }

    /// Returns a shared reference to the currently active [`SceneRegion`], if any.
    #[must_use]
    pub fn active_scene(&self) -> Option<&SceneRegion> {
        self.active_scene.as_ref().filter(|s| s.is_open())
    }

    /// Returns a mutable reference to the currently active [`SceneRegion`], if any.
    pub fn active_scene_mut(&mut self) -> Option<&mut SceneRegion> {
        if self.closed {
            return None;
        }
        self.active_scene.as_mut().filter(|s| s.is_open())
    }

    /// Opens or replaces the active [`SceneRegion`], monotonically incrementing
    /// the scene generation and invalidating every child handle from prior scenes.
    pub fn replace_scene(&mut self) -> Result<&mut SceneRegion, RegionError> {
        if self.closed {
            return Err(RegionError::SessionClosed);
        }
        if let Some(prev) = &mut self.active_scene {
            prev.closed = true;
            prev.published.replace();
        }
        let scene_gen = self.next_scene_generation;
        self.next_scene_generation = scene_gen
            .checked_add(1)
            .ok_or(RegionError::GenerationExhausted)?;
        self.active_scene = Some(SceneRegion::new(self.session_generation, scene_gen));
        Ok(self.active_scene.as_mut().expect("scene just inserted"))
    }

    /// Closes the session and immediately invalidates the active scene and all
    /// child regions so no child can outlive this parent session.
    pub fn close(&mut self) {
        self.closed = true;
        if let Some(scene) = &mut self.active_scene {
            scene.closed = true;
            scene.published.replace();
        }
    }

    /// Validates a child [`PublicationToken`] and publishes `value` only if both
    /// the session and the token's exact scene generation remain live.
    pub fn try_publish(&mut self, token: PublicationToken, value: u32) -> Result<(), RegionError> {
        if self.closed {
            return Err(RegionError::SessionClosed);
        }
        if token.session_generation != self.session_generation {
            return Err(RegionError::SessionMismatch);
        }
        let Some(scene) = self.active_scene.as_mut().filter(|s| s.is_open()) else {
            return Err(RegionError::StaleSceneGeneration {
                token_generation: token.scene_generation,
                active_generation: self.next_scene_generation,
            });
        };
        if token.scene_generation != scene.scene_generation {
            return Err(RegionError::StaleSceneGeneration {
                token_generation: token.scene_generation,
                active_generation: scene.scene_generation,
            });
        }
        let _ = scene
            .published
            .try_publish(token.scene_generation as u32, value);
        Ok(())
    }
}

/// Measured engineering bounds for the cooperative browser priority policy.
///
/// These are testable host-turn bounds — never a claim of hard real-time OS
/// scheduling guarantees from a browser.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriorityPolicy {
    /// Maximum cooperative pump duration allowed per host turn (ms).
    pub max_pump_ms_per_turn: f64,
    /// Maximum consecutive background asset chunks executed before yielding to
    /// higher-priority work or the browser event loop.
    pub max_consecutive_background_chunks: u32,
    /// Maximum tolerable cancellation acknowledgement latency (ms).
    pub max_cancel_latency_ms: f64,
    /// Anti-starvation floor: after this many high-priority items in a turn,
    /// admit at least one ready background asset chunk if time budget allows.
    pub max_high_priority_before_bg_slot: u32,
}

impl Default for PriorityPolicy {
    fn default() -> Self {
        Self {
            max_pump_ms_per_turn: 4.0,
            max_consecutive_background_chunks: 4,
            max_cancel_latency_ms: 8.0,
            max_high_priority_before_bg_slot: 6,
        }
    }
}

/// Validation or runtime violation of [`PriorityPolicy`] bounds.
#[derive(Clone, Debug, PartialEq)]
pub enum PolicyViolation {
    /// Policy configuration contained non-finite or non-positive bounds.
    InvalidConfiguration(&'static str),
    /// A host turn exceeded `max_pump_ms_per_turn`.
    PumpTimeExceeded {
        /// Observed pump duration in milliseconds.
        observed_ms: f64,
        /// Configured ceiling in milliseconds.
        limit_ms: f64,
    },
    /// A cancellation took longer than `max_cancel_latency_ms` to observe.
    CancelLatencyExceeded {
        /// Observed latency in milliseconds.
        observed_ms: f64,
        /// Configured ceiling in milliseconds.
        limit_ms: f64,
    },
    /// Background asset work starved (zero completed despite queued work).
    BackgroundStarvation {
        /// Completed background chunks.
        completed: u32,
        /// Required floor.
        required_floor: u32,
    },
}

impl fmt::Display for PolicyViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(msg) => write!(f, "invalid priority policy: {msg}"),
            Self::PumpTimeExceeded {
                observed_ms,
                limit_ms,
            } => write!(
                f,
                "host turn pump time {observed_ms:.3}ms exceeded bound {limit_ms:.3}ms"
            ),
            Self::CancelLatencyExceeded {
                observed_ms,
                limit_ms,
            } => write!(
                f,
                "cancellation latency {observed_ms:.3}ms exceeded bound {limit_ms:.3}ms"
            ),
            Self::BackgroundStarvation {
                completed,
                required_floor,
            } => write!(
                f,
                "background asset work starved: completed {completed} < floor {required_floor}"
            ),
        }
    }
}

impl PriorityPolicy {
    /// Validates all numeric bounds before admitting the policy.
    pub fn validate(&self) -> Result<(), PolicyViolation> {
        if !self.max_pump_ms_per_turn.is_finite() || self.max_pump_ms_per_turn <= 0.0 {
            return Err(PolicyViolation::InvalidConfiguration(
                "max_pump_ms_per_turn must be finite and > 0",
            ));
        }
        if self.max_consecutive_background_chunks == 0 {
            return Err(PolicyViolation::InvalidConfiguration(
                "max_consecutive_background_chunks must be >= 1",
            ));
        }
        if !self.max_cancel_latency_ms.is_finite() || self.max_cancel_latency_ms <= 0.0 {
            return Err(PolicyViolation::InvalidConfiguration(
                "max_cancel_latency_ms must be finite and > 0",
            ));
        }
        if self.max_high_priority_before_bg_slot == 0 {
            return Err(PolicyViolation::InvalidConfiguration(
                "max_high_priority_before_bg_slot must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Queued cooperative work item scheduled by [`BoundedTurnScheduler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkChunk {
    /// Priority class of this chunk.
    pub priority: PriorityLevel,
    /// Host timestamp (ms) when this item was enqueued.
    pub enqueued_at_ms: f64,
    /// Measured or deterministic simulated execution cost (ms).
    pub cost_ms: f64,
    /// Caller-chosen identifier for tracing.
    pub id: u32,
}

/// Measured per-turn scheduling metrics emitted for evidence logging.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnMetric {
    /// Total cooperative pump time consumed in this turn (ms).
    pub pump_ms: f64,
    /// Number of background asset chunks completed in this turn.
    pub background_chunks: u32,
    /// Number of scene-critical chunks completed in this turn.
    pub scene_critical_chunks: u32,
    /// Number of UI/cancellation items processed in this turn.
    pub cancellations: u32,
    /// Maximum cancellation acknowledgement latency observed in this turn (ms).
    pub max_cancel_latency_ms: f64,
}

/// Deterministic bounded host-turn scheduler implementing [`PriorityPolicy`].
///
/// Guarantees:
/// - `UiCancel` runs ahead of `SceneCritical` and `BackgroundAsset` to bound
///   cancellation latency.
/// - `BackgroundAsset` never executes more than `max_consecutive_background_chunks`
///   chunks per burst without yielding.
/// - `BackgroundAsset` is guaranteed an anti-starvation slot after
///   `max_high_priority_before_bg_slot` high-priority items so heavy UI/cancel
///   load cannot indefinitely starve asset progress.
#[derive(Clone, Debug)]
pub struct BoundedTurnScheduler {
    policy: PriorityPolicy,
    ui_cancel: VecDeque<WorkChunk>,
    scene_critical: VecDeque<WorkChunk>,
    background_asset: VecDeque<WorkChunk>,
    high_priority_streak: u32,
}

impl BoundedTurnScheduler {
    /// Constructs a scheduler enforcing `policy`.
    pub fn new(policy: PriorityPolicy) -> Result<Self, PolicyViolation> {
        policy.validate()?;
        Ok(Self {
            policy,
            ui_cancel: VecDeque::new(),
            scene_critical: VecDeque::new(),
            background_asset: VecDeque::new(),
            high_priority_streak: 0,
        })
    }

    /// Enqueues a cooperative chunk into its priority lane.
    pub fn enqueue(&mut self, chunk: WorkChunk) {
        match chunk.priority {
            PriorityLevel::UiCancel => self.ui_cancel.push_back(chunk),
            PriorityLevel::SceneCritical => self.scene_critical.push_back(chunk),
            PriorityLevel::BackgroundAsset => self.background_asset.push_back(chunk),
        }
    }

    /// Returns total pending items across all priority queues.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.ui_cancel.len() + self.scene_critical.len() + self.background_asset.len()
    }

    /// Runs one bounded host turn starting at `turn_start_ms`, advancing a
    /// simulated or measured clock by each executed chunk's `cost_ms`.
    pub fn run_turn(&mut self, turn_start_ms: f64) -> Result<TurnMetric, PolicyViolation> {
        if !turn_start_ms.is_finite() {
            return Err(PolicyViolation::InvalidConfiguration(
                "turn_start_ms must be finite",
            ));
        }
        let mut pump_ms = 0.0f64;
        let mut bg_streak = 0u32;
        let mut background_chunks = 0u32;
        let mut scene_critical_chunks = 0u32;
        let mut cancellations = 0u32;
        let mut max_cancel_latency_ms = 0.0f64;

        loop {
            let need_bg_slot = !self.background_asset.is_empty()
                && self.high_priority_streak >= self.policy.max_high_priority_before_bg_slot;

            let next_lane =
                if need_bg_slot && bg_streak < self.policy.max_consecutive_background_chunks {
                    Some(PriorityLevel::BackgroundAsset)
                } else if !self.ui_cancel.is_empty() {
                    Some(PriorityLevel::UiCancel)
                } else if !self.scene_critical.is_empty() {
                    Some(PriorityLevel::SceneCritical)
                } else if !self.background_asset.is_empty()
                    && bg_streak < self.policy.max_consecutive_background_chunks
                {
                    Some(PriorityLevel::BackgroundAsset)
                } else {
                    None
                };

            let Some(lane) = next_lane else {
                break;
            };

            let peek_chunk = match lane {
                PriorityLevel::UiCancel => self.ui_cancel.front(),
                PriorityLevel::SceneCritical => self.scene_critical.front(),
                PriorityLevel::BackgroundAsset => self.background_asset.front(),
            };
            let Some(front) = peek_chunk else {
                break;
            };
            if !front.enqueued_at_ms.is_finite()
                || !front.cost_ms.is_finite()
                || front.cost_ms < 0.0
            {
                return Err(PolicyViolation::InvalidConfiguration(
                    "chunk enqueued_at_ms must be finite and cost_ms must be finite and >= 0",
                ));
            }
            let clamped_cost = front.cost_ms;

            // Yield before exceeding the host-turn pump budget (always admit at
            // least one item per turn so forward progress is guaranteed; if that
            // single item itself exceeds the bound, report PumpTimeExceeded).
            if pump_ms > 0.0 && pump_ms + clamped_cost > self.policy.max_pump_ms_per_turn {
                break;
            }

            let chunk = match lane {
                PriorityLevel::UiCancel => self.ui_cancel.pop_front().expect("checked non-empty"),
                PriorityLevel::SceneCritical => {
                    self.scene_critical.pop_front().expect("checked non-empty")
                }
                PriorityLevel::BackgroundAsset => self
                    .background_asset
                    .pop_front()
                    .expect("checked non-empty"),
            };

            pump_ms += clamped_cost;
            let now_ms = turn_start_ms + pump_ms;

            match lane {
                PriorityLevel::UiCancel => {
                    cancellations += 1;
                    bg_streak = 0;
                    self.high_priority_streak = self.high_priority_streak.saturating_add(1);
                    let latency = (now_ms - chunk.enqueued_at_ms).max(0.0);
                    if latency > max_cancel_latency_ms {
                        max_cancel_latency_ms = latency;
                    }
                    if latency > self.policy.max_cancel_latency_ms {
                        return Err(PolicyViolation::CancelLatencyExceeded {
                            observed_ms: latency,
                            limit_ms: self.policy.max_cancel_latency_ms,
                        });
                    }
                }
                PriorityLevel::SceneCritical => {
                    scene_critical_chunks += 1;
                    bg_streak = 0;
                    self.high_priority_streak = self.high_priority_streak.saturating_add(1);
                }
                PriorityLevel::BackgroundAsset => {
                    background_chunks += 1;
                    bg_streak += 1;
                    self.high_priority_streak = 0;
                }
            }

            if pump_ms > self.policy.max_pump_ms_per_turn {
                return Err(PolicyViolation::PumpTimeExceeded {
                    observed_ms: pump_ms,
                    limit_ms: self.policy.max_pump_ms_per_turn,
                });
            }
        }

        Ok(TurnMetric {
            pump_ms,
            background_chunks,
            scene_critical_chunks,
            cancellations,
            max_cancel_latency_ms,
        })
    }
}

/// Summary of an end-to-end starvation & cancellation-latency benchmark run.
#[derive(Clone, Debug, PartialEq)]
pub struct StarvationProbeSummary {
    /// Number of host turns executed.
    pub turns: u32,
    /// Total background asset chunks completed.
    pub background_completed: u32,
    /// Total scene-region cancellations processed.
    pub cancellations_completed: u32,
    /// Total stale child publications rejected across scene replacements.
    pub stale_publications_rejected: u32,
    /// Maximum observed cooperative pump duration per turn (ms).
    pub max_pump_ms: f64,
    /// Maximum observed cancellation acknowledgement latency (ms).
    pub max_cancel_latency_ms: f64,
}

/// Runs a deterministic multi-turn stress test combining heavy background
/// [`AssetPrepRegion`] chunk streams with repeated [`SceneRegion`] cancellations,
/// asserting that cancellation latency stays within `policy.max_cancel_latency_ms`,
/// background work exceeds `min_background_floor`, and zero stale publications succeed.
pub fn run_starvation_stress(
    policy: PriorityPolicy,
    turns: u32,
    bg_chunks_per_turn: u32,
    min_background_floor: u32,
) -> Result<StarvationProbeSummary, PolicyViolation> {
    let mut scheduler = BoundedTurnScheduler::new(policy)?;
    let mut session = SessionRegion::new(1);
    let mut bg_id = 1u32;
    let mut cancel_id = 1u32;
    let mut background_completed = 0u32;
    let mut cancellations_completed = 0u32;
    let mut stale_publications_rejected = 0u32;
    let mut max_pump_ms = 0.0f64;
    let mut max_cancel_latency_ms = 0.0f64;

    let mut active_asset_token = session
        .replace_scene()
        .expect("fresh session")
        .open_asset_prep()
        .expect("fresh scene")
        .token();

    for turn in 0..turns {
        let turn_ms = f64::from(turn) * 16.0;
        for _ in 0..bg_chunks_per_turn {
            scheduler.enqueue(WorkChunk {
                priority: PriorityLevel::BackgroundAsset,
                enqueued_at_ms: turn_ms,
                cost_ms: 0.45,
                id: bg_id,
            });
            bg_id = bg_id.wrapping_add(1);
        }
        // Repeatedly cancel/replace the scene region every turn while heavy asset work runs.
        let prev_token = active_asset_token;
        active_asset_token = session
            .replace_scene()
            .expect("open session")
            .open_asset_prep()
            .expect("open scene")
            .token();
        if session.try_publish(prev_token, turn).is_err() {
            stale_publications_rejected += 1;
        }
        scheduler.enqueue(WorkChunk {
            priority: PriorityLevel::UiCancel,
            enqueued_at_ms: turn_ms,
            cost_ms: 0.35,
            id: cancel_id,
        });
        cancel_id = cancel_id.wrapping_add(1);

        let metric = scheduler.run_turn(turn_ms)?;
        background_completed += metric.background_chunks;
        cancellations_completed += metric.cancellations;
        if metric.pump_ms > max_pump_ms {
            max_pump_ms = metric.pump_ms;
        }
        if metric.max_cancel_latency_ms > max_cancel_latency_ms {
            max_cancel_latency_ms = metric.max_cancel_latency_ms;
        }
    }

    if background_completed < min_background_floor {
        return Err(PolicyViolation::BackgroundStarvation {
            completed: background_completed,
            required_floor: min_background_floor,
        });
    }

    Ok(StarvationProbeSummary {
        turns,
        background_completed,
        cancellations_completed,
        stale_publications_rejected,
        max_pump_ms,
        max_cancel_latency_ms,
    })
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
/// Browser-callable starvation & region-policy probe returning a deterministic JSON summary.
pub fn f3d_run_region_starvation_probe(turns: u32, bg_chunks_per_turn: u32) -> String {
    let policy = PriorityPolicy::default();
    let floor = turns.min(bg_chunks_per_turn.saturating_mul(turns));
    match run_starvation_stress(policy, turns, bg_chunks_per_turn, floor) {
        Ok(s) => format!(
            "{{\"passed\":true,\"turns\":{},\"background_completed\":{},\"cancellations_completed\":{},\"stale_publications_rejected\":{},\"max_pump_ms\":{:.3},\"max_cancel_latency_ms\":{:.3},\"bound_pump_ms\":{:.3},\"bound_cancel_ms\":{:.3}}}",
            s.turns,
            s.background_completed,
            s.cancellations_completed,
            s.stale_publications_rejected,
            s.max_pump_ms,
            s.max_cancel_latency_ms,
            policy.max_pump_ms_per_turn,
            policy.max_cancel_latency_ms
        ),
        Err(err) => format!("{{\"passed\":false,\"error\":\"{err}\"}}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_regions_cannot_outlive_parents_and_generations_increment_monotonically() {
        let mut session = SessionRegion::new(7);
        let scene1_gen = session.replace_scene().expect("scene 1").generation();
        assert_eq!(scene1_gen, 1);

        let asset1 = session
            .active_scene_mut()
            .unwrap()
            .open_asset_prep()
            .unwrap();
        let shader1 = session
            .active_scene_mut()
            .unwrap()
            .open_shader_prep()
            .unwrap();
        let worker1 = session
            .active_scene_mut()
            .unwrap()
            .open_worker_job()
            .unwrap();
        assert_eq!(asset1.token().kind, RegionKind::AssetPrep);
        assert_eq!(shader1.token().kind, RegionKind::ShaderPrep);
        assert_eq!(worker1.token().kind, RegionKind::WorkerJob);

        // Live generation publication succeeds.
        assert_eq!(session.try_publish(asset1.token(), 42), Ok(()));
        assert_eq!(
            session.active_scene().unwrap().last_published_value(),
            Some(42)
        );

        // Replacing the scene increments generation monotonically and invalidates prior children.
        let scene2_gen = session.replace_scene().expect("scene 2").generation();
        assert_eq!(scene2_gen, 2);
        assert_eq!(
            session.try_publish(shader1.token(), 99),
            Err(RegionError::StaleSceneGeneration {
                token_generation: 1,
                active_generation: 2,
            })
        );
        assert_eq!(
            session.try_publish(worker1.token(), 100),
            Err(RegionError::StaleSceneGeneration {
                token_generation: 1,
                active_generation: 2,
            })
        );

        // New scene's child can publish until the parent session closes.
        let asset2 = session
            .active_scene_mut()
            .unwrap()
            .open_asset_prep()
            .unwrap();
        assert_eq!(session.try_publish(asset2.token(), 77), Ok(()));

        // Closing parent session invalidates active scene and all children immediately.
        session.close();
        assert!(!session.is_open());
        assert!(session.active_scene().is_none());
        assert_eq!(
            session.try_publish(asset2.token(), 88),
            Err(RegionError::SessionClosed)
        );
        assert_eq!(
            session.replace_scene().unwrap_err(),
            RegionError::SessionClosed
        );

        // Cross-session token is rejected cleanly.
        let mut other = SessionRegion::new(99);
        other.replace_scene().unwrap();
        assert_eq!(
            other.try_publish(asset2.token(), 1),
            Err(RegionError::SessionMismatch)
        );
    }

    #[test]
    fn priority_policy_enforces_bounds_and_fails_loudly_on_violation() {
        assert!(matches!(
            PriorityPolicy {
                max_pump_ms_per_turn: 0.0,
                ..PriorityPolicy::default()
            }
            .validate(),
            Err(PolicyViolation::InvalidConfiguration(_))
        ));
        assert!(matches!(
            PriorityPolicy {
                max_consecutive_background_chunks: 0,
                ..PriorityPolicy::default()
            }
            .validate(),
            Err(PolicyViolation::InvalidConfiguration(_))
        ));

        // Oversized single chunk breaches max_pump_ms_per_turn loudly.
        let policy = PriorityPolicy {
            max_pump_ms_per_turn: 2.0,
            max_consecutive_background_chunks: 2,
            max_cancel_latency_ms: 4.0,
            max_high_priority_before_bg_slot: 3,
        };
        let mut sched = BoundedTurnScheduler::new(policy).unwrap();
        sched.enqueue(WorkChunk {
            priority: PriorityLevel::BackgroundAsset,
            enqueued_at_ms: 0.0,
            cost_ms: 3.5,
            id: 1,
        });
        assert!(matches!(
            sched.run_turn(0.0),
            Err(PolicyViolation::PumpTimeExceeded { .. })
        ));

        // Late cancellation breaches max_cancel_latency_ms loudly.
        let mut sched2 = BoundedTurnScheduler::new(policy).unwrap();
        sched2.enqueue(WorkChunk {
            priority: PriorityLevel::UiCancel,
            enqueued_at_ms: 0.0,
            cost_ms: 0.5,
            id: 2,
        });
        assert!(matches!(
            sched2.run_turn(10.0),
            Err(PolicyViolation::CancelLatencyExceeded { .. })
        ));

        // Non-finite timestamps or negative/NaN chunk costs must fail loudly (never coerce to 0).
        let mut sched3 = BoundedTurnScheduler::new(policy).unwrap();
        sched3.enqueue(WorkChunk {
            priority: PriorityLevel::UiCancel,
            enqueued_at_ms: f64::NAN,
            cost_ms: 0.2,
            id: 3,
        });
        assert!(matches!(
            sched3.run_turn(0.0),
            Err(PolicyViolation::InvalidConfiguration(_))
        ));

        let mut sched4 = BoundedTurnScheduler::new(policy).unwrap();
        sched4.enqueue(WorkChunk {
            priority: PriorityLevel::BackgroundAsset,
            enqueued_at_ms: 0.0,
            cost_ms: -1.0,
            id: 4,
        });
        assert!(matches!(
            sched4.run_turn(0.0),
            Err(PolicyViolation::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn starvation_stress_maintains_cancel_latency_bound_and_background_progress() {
        let policy = PriorityPolicy::default();
        let summary = run_starvation_stress(policy, 30, 8, 90)
            .expect("stress run must satisfy both cancel latency and background progress floor");

        assert_eq!(summary.turns, 30);
        assert_eq!(summary.cancellations_completed, 30);
        assert_eq!(summary.stale_publications_rejected, 30);
        assert!(summary.background_completed >= 90);
        assert!(summary.max_pump_ms <= policy.max_pump_ms_per_turn);
        assert!(summary.max_cancel_latency_ms <= policy.max_cancel_latency_ms);

        // High-priority storm still grants periodic background slots (anti-starvation).
        let mut sched = BoundedTurnScheduler::new(PriorityPolicy {
            max_pump_ms_per_turn: 10.0,
            max_consecutive_background_chunks: 2,
            max_cancel_latency_ms: 10.0,
            max_high_priority_before_bg_slot: 3,
        })
        .unwrap();
        for i in 0..9 {
            sched.enqueue(WorkChunk {
                priority: PriorityLevel::UiCancel,
                enqueued_at_ms: 0.0,
                cost_ms: 0.2,
                id: i,
            });
        }
        for i in 0..4 {
            sched.enqueue(WorkChunk {
                priority: PriorityLevel::BackgroundAsset,
                enqueued_at_ms: 0.0,
                cost_ms: 0.2,
                id: 100 + i,
            });
        }
        let m = sched.run_turn(0.0).unwrap();
        assert_eq!(m.cancellations, 9);
        assert!(
            m.background_chunks >= 3,
            "background work must not starve under sustained high-priority bursts, got {}",
            m.background_chunks
        );
    }
}
