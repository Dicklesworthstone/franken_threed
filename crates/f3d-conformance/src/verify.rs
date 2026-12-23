//! Original-vs-candidate equivalence verification engine (`f3d verify`, Bead `F3D-18a.7` / `zj1.7`).
//!
//! Compares visual frames (with narrowly identified excluded diagnostic HUD regions
//! and edge/silhouette checks), causal-order event/state traces, lifecycle steps
//! (`resize`, `dispose`, `reload`), and execution-route lane assertions against
//! preregistered Protocol v1 tolerances.
//!
//! ## Honesty Invariants (Plan §14.6, §16.6; `AGENTS.md`)
//! - Goldens / expected frames come strictly from the reference.
//! - Protocol v1 tolerances cannot be loosened without an explicit `--unscored`
//!   opt-in, which stamps `unscored = true` onto every emitted summary and JSONL event.
//! - Route lane enforcement (`ForcedNewBackend` / `Exact`) refuses silent fallback
//!   to retained JS or exact upstream backends when new-backend execution is asserted.
//! - Strictly `#![forbid(unsafe_code)]`.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::manifest::FeatureRoute;

/// Implementation owner tag recorded on every verification checkpoint (`AGENTS.md` Four Promises).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ImplementationOwner {
    /// New first-party Rust/Wasm/WebGPU implementation.
    NewRust,
    /// First-party JavaScript, including the general WebGPU renderer.
    NewJs,
    /// Retained upstream JavaScript component (legitimate compatibility, never claimed as Rust).
    RetainedJs,
    /// Thin browser/host adapter boundary.
    BrowserAdapter,
}

/// Protocol v1 frozen visual equivalence defaults (Plan §16.6 / `03.6`).
pub const PROTOCOL_V1_MAX_CHANNEL_DIFF: u8 = 4;
/// Maximum fraction of compared pixels permitted to exceed `PROTOCOL_V1_MAX_CHANNEL_DIFF` (0.10%).
pub const PROTOCOL_V1_MAX_EXCEEDING_FRACTION: f64 = 0.0010;
/// Maximum mean absolute per-channel difference across compared pixels.
pub const PROTOCOL_V1_MAX_MEAN_ABS_DIFF: f64 = 1.0;
/// Maximum fraction of interior compared pixels permitted to diverge in edge/silhouette luma gradient (0.25%).
pub const PROTOCOL_V1_MAX_EDGE_MISMATCH_FRACTION: f64 = 0.0025;
/// Edge gradient threshold on 8-bit luma (`0..=255`) used for silhouette comparison.
const EDGE_LUMA_DELTA_THRESHOLD: i32 = 24;

/// Verification execution lane (Bead `F3D-18a.4` / `F3D-18a.7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum VerifyLane {
    /// Any valid production route is permitted; equivalence is scored on output/state/lifecycle.
    #[default]
    Functional,
    /// Asserts that every checkpoint rendered through the new WebGPU backend
    /// (`SpecializedWebGpu` or `GeneralWebGpu`), never silently falling back to retained JS/WebGL.
    ForcedNewBackend,
    /// Asserts that every checkpoint executed on the pinned upstream exact backend component.
    Exact,
}

impl VerifyLane {
    /// Parses a CLI lane string (`functional`, `forced-new-backend`, `exact`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "functional" => Some(Self::Functional),
            "forced-new-backend" => Some(Self::ForcedNewBackend),
            "exact" => Some(Self::Exact),
            _ => None,
        }
    }

    /// Returns whether an observed execution route satisfies this lane.
    #[must_use]
    pub const fn accepts_route(self, route: FeatureRoute) -> bool {
        match self {
            Self::Functional => !matches!(route, FeatureRoute::Unresolved),
            Self::ForcedNewBackend => matches!(
                route,
                FeatureRoute::SpecializedWebGpu | FeatureRoute::GeneralWebGpu
            ),
            Self::Exact => matches!(route, FeatureRoute::ExactBackend),
        }
    }
}

/// Visual equivalence tolerances for checkpoint comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VerifyTolerances {
    /// Maximum allowed per-channel absolute delta (`0..=255`) before a pixel counts as exceeding.
    pub max_channel_diff: u8,
    /// Maximum allowed fraction of non-excluded pixels exceeding `max_channel_diff` (`0.0..=1.0`).
    pub max_exceeding_pixel_fraction: f64,
    /// Maximum allowed mean absolute per-channel difference across non-excluded pixels.
    pub max_mean_abs_diff: f64,
    /// Maximum allowed fraction of interior non-excluded pixels diverging in edge/silhouette detection.
    pub max_edge_mismatch_fraction: f64,
}

impl Default for VerifyTolerances {
    fn default() -> Self {
        Self::protocol_v1()
    }
}

impl VerifyTolerances {
    /// Returns the frozen Protocol v1 visual tolerances.
    #[must_use]
    pub const fn protocol_v1() -> Self {
        Self {
            max_channel_diff: PROTOCOL_V1_MAX_CHANNEL_DIFF,
            max_exceeding_pixel_fraction: PROTOCOL_V1_MAX_EXCEEDING_FRACTION,
            max_mean_abs_diff: PROTOCOL_V1_MAX_MEAN_ABS_DIFF,
            max_edge_mismatch_fraction: PROTOCOL_V1_MAX_EDGE_MISMATCH_FRACTION,
        }
    }

    /// Validates that finite, non-negative bounds were supplied and checks whether
    /// any threshold loosens the frozen Protocol v1 baseline.
    ///
    /// Returns `Ok(true)` if any tolerance is looser than Protocol v1 (requires `unscored = true`),
    /// `Ok(false)` if equal to or tighter than Protocol v1, or `Err` if invalid or if loosened
    /// without `unscored = true`.
    pub fn validate_against_protocol_v1(&self, unscored: bool) -> Result<bool, VerifyError> {
        if !self.max_exceeding_pixel_fraction.is_finite()
            || self.max_exceeding_pixel_fraction < 0.0
            || self.max_exceeding_pixel_fraction > 1.0
        {
            return Err(VerifyError::InvalidTolerance(format!(
                "max_exceeding_pixel_fraction must be in [0.0, 1.0], got {}",
                self.max_exceeding_pixel_fraction
            )));
        }
        if !self.max_mean_abs_diff.is_finite() || self.max_mean_abs_diff < 0.0 {
            return Err(VerifyError::InvalidTolerance(format!(
                "max_mean_abs_diff must be finite and >= 0.0, got {}",
                self.max_mean_abs_diff
            )));
        }
        if !self.max_edge_mismatch_fraction.is_finite()
            || self.max_edge_mismatch_fraction < 0.0
            || self.max_edge_mismatch_fraction > 1.0
        {
            return Err(VerifyError::InvalidTolerance(format!(
                "max_edge_mismatch_fraction must be in [0.0, 1.0], got {}",
                self.max_edge_mismatch_fraction
            )));
        }

        let base = Self::protocol_v1();
        let mut loosened_fields: Vec<&'static str> = Vec::new();
        if self.max_channel_diff > base.max_channel_diff {
            loosened_fields.push("max_channel_diff");
        }
        if self.max_exceeding_pixel_fraction > base.max_exceeding_pixel_fraction {
            loosened_fields.push("max_exceeding_pixel_fraction");
        }
        if self.max_mean_abs_diff > base.max_mean_abs_diff {
            loosened_fields.push("max_mean_abs_diff");
        }
        if self.max_edge_mismatch_fraction > base.max_edge_mismatch_fraction {
            loosened_fields.push("max_edge_mismatch_fraction");
        }

        if !loosened_fields.is_empty() && !unscored {
            return Err(VerifyError::UnlabeledToleranceWeakening {
                fields: loosened_fields.join(", "),
            });
        }

        Ok(!loosened_fields.is_empty())
    }
}

/// Runtime options controlling `run_equivalence_verification`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyOptions {
    /// Required execution lane.
    pub lane: VerifyLane,
    /// Visual comparison tolerances (defaults to Protocol v1).
    pub tolerances: VerifyTolerances,
    /// Explicit `--unscored` opt-in required whenever tolerances are looser than Protocol v1.
    pub unscored: bool,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            lane: VerifyLane::Functional,
            tolerances: VerifyTolerances::protocol_v1(),
            unscored: false,
        }
    }
}

/// Errors that prevent scoring or running equivalence verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// Attempted to loosen Protocol v1 tolerances without `--unscored`.
    UnlabeledToleranceWeakening {
        /// Comma-separated list of loosened tolerance fields.
        fields: String,
    },
    /// Invalid tolerance value (NaN, negative, > 1.0).
    InvalidTolerance(String),
    /// Frame dimensions mismatch or RGBA buffer byte count does not match `width * height * 4`.
    MalformedFrame(String),
    /// Excluded region lacks an identifying reason or leaves zero comparable pixels.
    InvalidExcludedRegion(String),
    /// Dataset contains no checkpoints.
    EmptyDataset,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnlabeledToleranceWeakening { fields } => write!(
                f,
                "refused to loosen Protocol v1 tolerances ({fields}) without explicit --unscored flag"
            ),
            Self::InvalidTolerance(msg) => write!(f, "invalid tolerance: {msg}"),
            Self::MalformedFrame(msg) => write!(f, "malformed RGBA frame: {msg}"),
            Self::InvalidExcludedRegion(msg) => write!(f, "invalid excluded region: {msg}"),
            Self::EmptyDataset => write!(f, "verification dataset contains zero checkpoints"),
        }
    }
}

/// Narrowly identified rectangular diagnostic region excluded from visual diffing
/// (e.g., an FPS HUD counter overlay).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExcludedRegion {
    /// Left pixel coordinate (inclusive).
    pub x: u32,
    /// Top pixel coordinate (inclusive).
    pub y: u32,
    /// Region width in pixels.
    pub width: u32,
    /// Region height in pixels.
    pub height: u32,
    /// Explicit justification identifying the excluded diagnostic element.
    pub reason: String,
}

impl ExcludedRegion {
    /// Returns true if pixel `(px, py)` falls inside this rectangular region.
    #[must_use]
    pub const fn contains(&self, px: u32, py: u32) -> bool {
        px >= self.x
            && px < self.x.saturating_add(self.width)
            && py >= self.y
            && py < self.y.saturating_add(self.height)
    }
}

/// Raw 8-bit RGBA framebuffer snapshot at a logical checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RgbaFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Row-major `RGBA8` bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
}

impl RgbaFrame {
    /// Validates non-zero dimensions and exact byte length (`width * height * 4`).
    pub fn validate(&self, label: &str) -> Result<(), VerifyError> {
        if self.width == 0 || self.height == 0 {
            return Err(VerifyError::MalformedFrame(format!(
                "{label}: dimensions must be non-zero (got {}x{})",
                self.width, self.height
            )));
        }
        let expected_len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| {
                VerifyError::MalformedFrame(format!("{label}: pixel dimensions overflow"))
            })?;
        if self.rgba.len() != expected_len {
            return Err(VerifyError::MalformedFrame(format!(
                "{label}: expected {expected_len} RGBA bytes for {}x{}, got {}",
                self.width,
                self.height,
                self.rgba.len()
            )));
        }
        Ok(())
    }

    #[inline]
    fn pixel_rgba(&self, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        ]
    }

    #[inline]
    fn pixel_luma(&self, x: u32, y: u32) -> i32 {
        let [r, g, b, _] = self.pixel_rgba(x, y);
        // Integer BT.709-like luminance approximation (0..=255)
        (54 * i32::from(r) + 183 * i32::from(g) + 19 * i32::from(b)) >> 8
    }
}

/// First pixel divergence locator recorded for failure artifacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PixelMismatch {
    /// Horizontal pixel coordinate.
    pub x: u32,
    /// Vertical pixel coordinate.
    pub y: u32,
    /// Reference RGBA pixel value.
    pub expected_rgba: [u8; 4],
    /// Candidate RGBA pixel value.
    pub observed_rgba: [u8; 4],
    /// Maximum per-channel absolute difference at `(x, y)`.
    pub max_delta: u8,
}

/// Bounding box `[min_x, min_y, max_x, max_y]` of all exceeding pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiffBounds {
    /// Minimum X coordinate of an exceeding pixel.
    pub min_x: u32,
    /// Minimum Y coordinate of an exceeding pixel.
    pub min_y: u32,
    /// Maximum X coordinate of an exceeding pixel.
    pub max_x: u32,
    /// Maximum Y coordinate of an exceeding pixel.
    pub max_y: u32,
}

/// Quantitative visual comparison metrics between a reference and candidate frame.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VisualDiffMetrics {
    /// Total pixels in the frame (`width * height`).
    pub total_pixels: u64,
    /// Number of pixels masked by narrowly identified excluded diagnostic regions.
    pub excluded_pixels: u64,
    /// Number of non-excluded compared pixels.
    pub compared_pixels: u64,
    /// Maximum per-channel absolute difference across compared pixels.
    pub max_channel_diff: u8,
    /// Number of compared pixels exceeding `tolerances.max_channel_diff`.
    pub exceeding_pixels: u64,
    /// Fraction of compared pixels exceeding `tolerances.max_channel_diff`.
    pub exceeding_fraction: f64,
    /// Mean absolute per-channel difference across compared pixels.
    pub mean_abs_diff: f64,
    /// Fraction of interior compared pixels whose edge/silhouette classification diverged.
    pub edge_mismatch_fraction: f64,
    /// Exact coordinates and RGBA values of the first exceeding pixel, if any.
    pub first_mismatch: Option<PixelMismatch>,
    /// Bounding box covering all exceeding pixels, if any.
    pub diff_bounds: Option<DiffBounds>,
    /// True iff all visual metrics are within the configured tolerances.
    pub passed: bool,
}

/// Compares a reference RGBA frame against a candidate RGBA frame under `tolerances`
/// while masking narrowly identified `excluded_regions`.
pub fn compare_rgba_frames(
    expected: &RgbaFrame,
    observed: &RgbaFrame,
    excluded_regions: &[ExcludedRegion],
    tolerances: &VerifyTolerances,
) -> Result<VisualDiffMetrics, VerifyError> {
    expected.validate("expected")?;
    observed.validate("observed")?;
    if expected.width != observed.width || expected.height != observed.height {
        return Err(VerifyError::MalformedFrame(format!(
            "dimension mismatch: expected {}x{}, observed {}x{}",
            expected.width, expected.height, observed.width, observed.height
        )));
    }
    for (idx, reg) in excluded_regions.iter().enumerate() {
        if reg.reason.trim().is_empty() {
            return Err(VerifyError::InvalidExcludedRegion(format!(
                "excluded region #{idx} must provide a non-empty diagnostic reason"
            )));
        }
    }

    let w = expected.width;
    let h = expected.height;
    let total_pixels = u64::from(w) * u64::from(h);
    let mut excluded_pixels: u64 = 0;
    let mut compared_pixels: u64 = 0;
    let mut exceeding_pixels: u64 = 0;
    let mut max_channel_diff: u8 = 0;
    let mut sum_abs_channel_diff: u64 = 0;
    let mut first_mismatch: Option<PixelMismatch> = None;
    let mut diff_bounds: Option<DiffBounds> = None;

    let mut edge_compared: u64 = 0;
    let mut edge_mismatched: u64 = 0;

    for y in 0..h {
        for x in 0..w {
            if excluded_regions.iter().any(|r| r.contains(x, y)) {
                excluded_pixels += 1;
                continue;
            }
            compared_pixels += 1;
            let exp_px = expected.pixel_rgba(x, y);
            let obs_px = observed.pixel_rgba(x, y);

            let dr = exp_px[0].abs_diff(obs_px[0]);
            let dg = exp_px[1].abs_diff(obs_px[1]);
            let db = exp_px[2].abs_diff(obs_px[2]);
            let da = exp_px[3].abs_diff(obs_px[3]);

            sum_abs_channel_diff += u64::from(dr) + u64::from(dg) + u64::from(db) + u64::from(da);
            let px_max = dr.max(dg).max(db).max(da);
            if px_max > max_channel_diff {
                max_channel_diff = px_max;
            }
            if px_max > tolerances.max_channel_diff {
                exceeding_pixels += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(PixelMismatch {
                        x,
                        y,
                        expected_rgba: exp_px,
                        observed_rgba: obs_px,
                        max_delta: px_max,
                    });
                }
                diff_bounds = Some(match diff_bounds {
                    None => DiffBounds {
                        min_x: x,
                        min_y: y,
                        max_x: x,
                        max_y: y,
                    },
                    Some(b) => DiffBounds {
                        min_x: b.min_x.min(x),
                        min_y: b.min_y.min(y),
                        max_x: b.max_x.max(x),
                        max_y: b.max_y.max(y),
                    },
                });
            }

            // Interior edge/silhouette check: compare discrete horizontal/vertical luma gradient,
            // only when all four stencil neighbors are also outside excluded diagnostic regions
            // so excluded HUD overlays cannot bleed across the 1-pixel border.
            if x > 0
                && x + 1 < w
                && y > 0
                && y + 1 < h
                && !excluded_regions.iter().any(|r| {
                    r.contains(x - 1, y)
                        || r.contains(x + 1, y)
                        || r.contains(x, y - 1)
                        || r.contains(x, y + 1)
                })
            {
                edge_compared += 1;
                let exp_gx = (expected.pixel_luma(x + 1, y) - expected.pixel_luma(x - 1, y)).abs();
                let exp_gy = (expected.pixel_luma(x, y + 1) - expected.pixel_luma(x, y - 1)).abs();
                let obs_gx = (observed.pixel_luma(x + 1, y) - observed.pixel_luma(x - 1, y)).abs();
                let obs_gy = (observed.pixel_luma(x, y + 1) - observed.pixel_luma(x, y - 1)).abs();
                let exp_edge = exp_gx.max(exp_gy) >= EDGE_LUMA_DELTA_THRESHOLD;
                let obs_edge = obs_gx.max(obs_gy) >= EDGE_LUMA_DELTA_THRESHOLD;
                if exp_edge != obs_edge {
                    edge_mismatched += 1;
                }
            }
        }
    }

    if compared_pixels == 0 {
        return Err(VerifyError::InvalidExcludedRegion(String::from(
            "excluded regions cover 100% of the frame, leaving zero comparable pixels",
        )));
    }

    let exceeding_fraction = (exceeding_pixels as f64) / (compared_pixels as f64);
    let mean_abs_diff = (sum_abs_channel_diff as f64) / ((compared_pixels * 4) as f64);
    let edge_mismatch_fraction = if edge_compared == 0 {
        0.0
    } else {
        (edge_mismatched as f64) / (edge_compared as f64)
    };

    let passed = exceeding_fraction <= tolerances.max_exceeding_pixel_fraction
        && mean_abs_diff <= tolerances.max_mean_abs_diff
        && edge_mismatch_fraction <= tolerances.max_edge_mismatch_fraction;

    Ok(VisualDiffMetrics {
        total_pixels,
        excluded_pixels,
        compared_pixels,
        max_channel_diff,
        exceeding_pixels,
        exceeding_fraction,
        mean_abs_diff,
        edge_mismatch_fraction,
        first_mismatch,
        diff_bounds,
        passed,
    })
}

/// An observable application/control event or state transition with explicit causal parents.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CausalEvent {
    /// Stable event identifier (unique within the checkpoint trace).
    pub id: String,
    /// Event kind (e.g., `"control.change"`, `"render.commit"`, `"dispose"`).
    pub kind: String,
    /// IDs of causal predecessor events that MUST occur strictly before this event.
    #[cfg_attr(feature = "serde", serde(default))]
    pub causal_parents: Vec<String>,
    /// Observable state key read or written at this event.
    pub state_key: String,
    /// Canonical string representation of the observed state value.
    pub state_value: String,
}

/// Structured divergence in a causal event/state trace comparison.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TraceDivergence {
    /// Divergence category (`missing_event`, `unexpected_event`, `duplicate_event`,
    /// `state_mismatch`, `causal_order_violation`).
    pub kind: String,
    /// Event identifier involved in the divergence.
    pub event_id: String,
    /// Human-readable explanation of expected vs observed behavior.
    pub detail: String,
}

/// Outcome of comparing expected and observed causal event/state traces.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TraceDiffReport {
    /// Number of events in the reference trace.
    pub expected_count: usize,
    /// Number of events in the candidate trace.
    pub observed_count: usize,
    /// All detected divergences (empty when equivalent).
    pub divergences: Vec<TraceDivergence>,
    /// True iff `divergences.is_empty()`.
    pub passed: bool,
}

/// Compares expected vs observed event/state traces under causal-order rules
/// rather than raw wall-clock arrival timestamps (Plan §16.6).
///
/// Independent events without a causal parent/child edge may reorder safely,
/// while any missing/extra/duplicate event, state-value mismatch, or violated
/// causal dependency edge (`parent` observed after `child`) fails immediately.
#[must_use]
pub fn compare_causal_traces(
    expected: &[CausalEvent],
    observed: &[CausalEvent],
) -> TraceDiffReport {
    let mut divergences = Vec::new();

    let mut exp_map: BTreeMap<&str, &CausalEvent> = BTreeMap::new();
    for ev in expected {
        if ev.id.trim().is_empty() {
            divergences.push(TraceDivergence {
                kind: String::from("invalid_event_id"),
                event_id: ev.id.clone(),
                detail: String::from("expected trace contains an event with an empty id"),
            });
            continue;
        }
        if exp_map.insert(ev.id.as_str(), ev).is_some() {
            divergences.push(TraceDivergence {
                kind: String::from("duplicate_event"),
                event_id: ev.id.clone(),
                detail: format!("duplicate event id '{}' in expected trace", ev.id),
            });
        }
    }

    let mut obs_pos: BTreeMap<&str, usize> = BTreeMap::new();
    let mut obs_map: BTreeMap<&str, &CausalEvent> = BTreeMap::new();
    for (idx, ev) in observed.iter().enumerate() {
        if ev.id.trim().is_empty() {
            divergences.push(TraceDivergence {
                kind: String::from("invalid_event_id"),
                event_id: ev.id.clone(),
                detail: String::from("observed trace contains an event with an empty id"),
            });
            continue;
        }
        if obs_map.insert(ev.id.as_str(), ev).is_some() {
            divergences.push(TraceDivergence {
                kind: String::from("duplicate_event"),
                event_id: ev.id.clone(),
                detail: format!("duplicate event id '{}' in observed trace", ev.id),
            });
        } else {
            obs_pos.insert(ev.id.as_str(), idx);
        }
    }

    // Missing events, state mismatches, and causal-order edges from expected trace.
    for ev in expected {
        if ev.id.trim().is_empty() {
            continue;
        }
        match obs_map.get(ev.id.as_str()) {
            None => {
                divergences.push(TraceDivergence {
                    kind: String::from("missing_event"),
                    event_id: ev.id.clone(),
                    detail: format!(
                        "expected event '{}' (kind='{}', {}={}) missing from candidate trace",
                        ev.id, ev.kind, ev.state_key, ev.state_value
                    ),
                });
            }
            Some(obs_ev) => {
                if obs_ev.kind != ev.kind
                    || obs_ev.state_key != ev.state_key
                    || obs_ev.state_value != ev.state_value
                {
                    divergences.push(TraceDivergence {
                        kind: String::from("state_mismatch"),
                        event_id: ev.id.clone(),
                        detail: format!(
                            "event '{}' state mismatch: expected ({}: {}={}), observed ({}: {}={})",
                            ev.id,
                            ev.kind,
                            ev.state_key,
                            ev.state_value,
                            obs_ev.kind,
                            obs_ev.state_key,
                            obs_ev.state_value
                        ),
                    });
                }

                // Every causal parent declared in the reference must appear strictly before `ev` in observed.
                let child_idx = obs_pos[ev.id.as_str()];
                for parent_id in &ev.causal_parents {
                    match obs_pos.get(parent_id.as_str()) {
                        None => {
                            divergences.push(TraceDivergence {
                                kind: String::from("causal_order_violation"),
                                event_id: ev.id.clone(),
                                detail: format!(
                                    "causal parent '{parent_id}' of '{}' missing in candidate trace",
                                    ev.id
                                ),
                            });
                        }
                        Some(&parent_idx) if parent_idx >= child_idx => {
                            divergences.push(TraceDivergence {
                                kind: String::from("causal_order_violation"),
                                event_id: ev.id.clone(),
                                detail: format!(
                                    "causal order violated: parent '{parent_id}' (obs index {parent_idx}) occurred after child '{}' (obs index {child_idx})",
                                    ev.id
                                ),
                            });
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }

    // Unexpected extra events in candidate trace.
    let exp_ids: BTreeSet<&str> = exp_map.keys().copied().collect();
    for ev in observed {
        if ev.id.trim().is_empty() {
            continue;
        }
        if !exp_ids.contains(ev.id.as_str()) {
            divergences.push(TraceDivergence {
                kind: String::from("unexpected_event"),
                event_id: ev.id.clone(),
                detail: format!(
                    "unexpected candidate event '{}' (kind='{}', {}={})",
                    ev.id, ev.kind, ev.state_key, ev.state_value
                ),
            });
        }
    }

    let passed = divergences.is_empty();
    TraceDiffReport {
        expected_count: expected.len(),
        observed_count: observed.len(),
        divergences,
        passed,
    }
}

/// Required lifecycle transition (e.g., `resize`, `dispose`, `reload`) checked during verification.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LifecycleStep {
    /// Step name (`resize`, `dispose`, `reload`, etc.).
    pub step_name: String,
    /// Whether this step was executed on the candidate.
    pub executed: bool,
    /// Whether the lifecycle invariant held (e.g., zero leaked buffers/listeners after dispose).
    pub passed: bool,
    /// Diagnostic detail or error reason.
    #[cfg_attr(feature = "serde", serde(default))]
    pub detail: String,
}

/// One logical verification checkpoint comparing reference vs candidate outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VerifyCheckpointInput {
    /// Logical checkpoint identifier (e.g., `"frame-60-default"`, `"after-resize-1280x720"`).
    pub checkpoint_id: String,
    /// Logical application clock time in milliseconds.
    pub logical_time_ms: u64,
    /// Execution route actually taken by the candidate for this checkpoint.
    pub execution_route: FeatureRoute,
    /// Implementation owner tag (`NewRust`, `RetainedJs`, `BrowserAdapter`).
    pub implementation_owner: ImplementationOwner,
    /// Reference RGBA frame (golden from original application).
    pub expected_frame: RgbaFrame,
    /// Candidate RGBA frame.
    pub observed_frame: RgbaFrame,
    /// Narrowly identified diagnostic regions excluded from pixel comparison.
    #[cfg_attr(feature = "serde", serde(default))]
    pub excluded_regions: Vec<ExcludedRegion>,
    /// Expected causal event/state trace up to this checkpoint.
    #[cfg_attr(feature = "serde", serde(default))]
    pub expected_trace: Vec<CausalEvent>,
    /// Observed causal event/state trace up to this checkpoint.
    #[cfg_attr(feature = "serde", serde(default))]
    pub observed_trace: Vec<CausalEvent>,
    /// Lifecycle steps required by this checkpoint (`resize`, `dispose`, `reload`, etc.).
    #[cfg_attr(feature = "serde", serde(default))]
    pub lifecycle_steps: Vec<LifecycleStep>,
}

/// Complete original-vs-candidate equivalence dataset consumed by `f3d verify`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VerifyDataset {
    /// Case identifier (e.g., `"h1-toon-inspector"`, `"h2-marching-cubes"`).
    pub case_id: String,
    /// Original application reference path or URI.
    pub original_ref: String,
    /// Candidate artifact path or URI.
    pub candidate_ref: String,
    /// Deterministic harness seed used on both runs.
    pub harness_seed: u64,
    /// Browser/device capability descriptor string.
    pub host_capability: String,
    /// Ordered logical checkpoints captured by the deterministic harness.
    pub checkpoints: Vec<VerifyCheckpointInput>,
}

/// Structured JSON-lines event emitted per checkpoint (`evidence/verify/<case>/events.jsonl`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VerifyCheckpointEvent {
    /// Case identifier.
    pub case_id: String,
    /// Logical checkpoint identifier.
    pub checkpoint_id: String,
    /// Logical time in milliseconds.
    pub logical_time_ms: u64,
    /// Verification lane requested.
    pub lane: VerifyLane,
    /// Candidate execution route.
    pub execution_route: FeatureRoute,
    /// Candidate implementation owner.
    pub implementation_owner: ImplementationOwner,
    /// Whether the supplied route label matches the requested lane.
    #[cfg_attr(feature = "serde", serde(rename = "declared_route_matches_lane"))]
    pub route_ok: bool,
    /// Visual comparison metrics.
    pub visual: VisualDiffMetrics,
    /// Causal trace comparison report.
    pub trace: TraceDiffReport,
    /// Any skipped or failing lifecycle step names.
    pub failed_lifecycle_steps: Vec<String>,
    /// True if all checks at this checkpoint passed.
    pub passed: bool,
    /// Imported checkpoint comparisons are always unscored.
    pub unscored: bool,
    /// A supplied checkpoint cannot prove how either renderer ran.
    pub production_verified: bool,
}

/// Summary pinpointing the very first divergence discovered in a verification run.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FirstDivergence {
    /// Checkpoint where the first divergence occurred.
    pub checkpoint_id: String,
    /// Category (`route`, `visual`, `trace`, `lifecycle`).
    pub category: String,
    /// Detailed explanation of expected vs observed divergence.
    pub detail: String,
}

/// Aggregate result emitted by `run_equivalence_verification` (`summary.json`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VerifySummary {
    /// Case identifier.
    pub case_id: String,
    /// Original reference identifier.
    pub original_ref: String,
    /// Candidate artifact identifier.
    pub candidate_ref: String,
    /// Deterministic harness seed.
    pub harness_seed: u64,
    /// Host capability record.
    pub host_capability: String,
    /// Requested verification lane.
    pub lane: VerifyLane,
    /// Active visual tolerances used during comparison.
    pub tolerances: VerifyTolerances,
    /// True if any tolerance was looser than Protocol v1 (requires `--unscored`).
    pub tolerances_loosened: bool,
    /// Imported checkpoint comparisons are always unscored.
    pub unscored: bool,
    /// Requires executed reference and candidate observations, absent from a dataset.
    pub production_verified: bool,
    /// What the caller still needs to establish beyond the comparison.
    pub verification_limit: String,
    /// Total checkpoints evaluated.
    pub total_checkpoints: usize,
    /// Checkpoints that passed all visual/trace/lifecycle/route assertions.
    pub passed_checkpoints: usize,
    /// Checkpoints with at least one divergence.
    pub failed_checkpoints: usize,
    /// First divergence encountered, if any.
    pub first_divergence: Option<FirstDivergence>,
    /// Per-checkpoint structured events (also rendered as JSONL).
    pub events: Vec<VerifyCheckpointEvent>,
    /// True iff every supplied checkpoint matched.
    pub all_checkpoints_matched: bool,
}

/// Compares supplied checkpoints. No reference or candidate artifact is executed.
pub fn run_equivalence_verification(
    dataset: &VerifyDataset,
    options: &VerifyOptions,
) -> Result<VerifySummary, VerifyError> {
    if dataset.checkpoints.is_empty() {
        return Err(VerifyError::EmptyDataset);
    }
    let tolerances_loosened = options
        .tolerances
        .validate_against_protocol_v1(options.unscored)?;

    let mut events = Vec::with_capacity(dataset.checkpoints.len());
    let mut passed_checkpoints = 0usize;
    let mut failed_checkpoints = 0usize;
    let mut first_divergence: Option<FirstDivergence> = None;

    for cp in &dataset.checkpoints {
        let route_ok = options.lane.accepts_route(cp.execution_route);
        let visual = compare_rgba_frames(
            &cp.expected_frame,
            &cp.observed_frame,
            &cp.excluded_regions,
            &options.tolerances,
        )?;
        let trace = compare_causal_traces(&cp.expected_trace, &cp.observed_trace);

        let mut failed_lifecycle_steps = Vec::new();
        for step in &cp.lifecycle_steps {
            if !step.executed {
                failed_lifecycle_steps.push(format!("{}:skipped", step.step_name));
            } else if !step.passed {
                failed_lifecycle_steps.push(format!(
                    "{}:failed({})",
                    step.step_name,
                    if step.detail.is_empty() {
                        "invariant violated"
                    } else {
                        step.detail.as_str()
                    }
                ));
            }
        }

        let passed = route_ok && visual.passed && trace.passed && failed_lifecycle_steps.is_empty();
        if passed {
            passed_checkpoints += 1;
        } else {
            failed_checkpoints += 1;
            if first_divergence.is_none() {
                if !route_ok {
                    first_divergence = Some(FirstDivergence {
                        checkpoint_id: cp.checkpoint_id.clone(),
                        category: String::from("route"),
                        detail: format!(
                            "lane {:?} rejected candidate execution_route {:?} (owner {:?})",
                            options.lane, cp.execution_route, cp.implementation_owner
                        ),
                    });
                } else if !visual.passed {
                    let loc = visual.first_mismatch.map_or_else(
                        || String::from("aggregate diff exceeded threshold"),
                        |m| {
                            format!(
                                "first pixel mismatch at ({}, {}): expected {:?}, observed {:?} (delta={})",
                                m.x, m.y, m.expected_rgba, m.observed_rgba, m.max_delta
                            )
                        },
                    );
                    first_divergence = Some(FirstDivergence {
                        checkpoint_id: cp.checkpoint_id.clone(),
                        category: String::from("visual"),
                        detail: format!(
                            "{loc}; exceeding_fraction={:.6} (tol {:.6}), mean_abs_diff={:.4} (tol {:.4}), edge_mismatch={:.6} (tol {:.6})",
                            visual.exceeding_fraction,
                            options.tolerances.max_exceeding_pixel_fraction,
                            visual.mean_abs_diff,
                            options.tolerances.max_mean_abs_diff,
                            visual.edge_mismatch_fraction,
                            options.tolerances.max_edge_mismatch_fraction
                        ),
                    });
                } else if !trace.passed {
                    let d = &trace.divergences[0];
                    first_divergence = Some(FirstDivergence {
                        checkpoint_id: cp.checkpoint_id.clone(),
                        category: String::from("trace"),
                        detail: format!("[{}] {}", d.kind, d.detail),
                    });
                } else {
                    first_divergence = Some(FirstDivergence {
                        checkpoint_id: cp.checkpoint_id.clone(),
                        category: String::from("lifecycle"),
                        detail: format!(
                            "lifecycle step failure(s): {}",
                            failed_lifecycle_steps.join(", ")
                        ),
                    });
                }
            }
        }

        events.push(VerifyCheckpointEvent {
            case_id: dataset.case_id.clone(),
            checkpoint_id: cp.checkpoint_id.clone(),
            logical_time_ms: cp.logical_time_ms,
            lane: options.lane,
            execution_route: cp.execution_route,
            implementation_owner: cp.implementation_owner,
            route_ok,
            visual,
            trace,
            failed_lifecycle_steps,
            passed,
            unscored: true,
            production_verified: false,
        });
    }

    Ok(VerifySummary {
        case_id: dataset.case_id.clone(),
        original_ref: dataset.original_ref.clone(),
        candidate_ref: dataset.candidate_ref.clone(),
        harness_seed: dataset.harness_seed,
        host_capability: dataset.host_capability.clone(),
        lane: options.lane,
        tolerances: options.tolerances,
        tolerances_loosened,
        unscored: true,
        production_verified: false,
        verification_limit: String::from(
            "Imported checkpoints only. Neither artifact ran. Use --unscored to compare data. Production verification requires observed execution on the requested lane.",
        ),
        total_checkpoints: dataset.checkpoints.len(),
        passed_checkpoints,
        failed_checkpoints,
        first_divergence,
        events,
        all_checkpoints_matched: failed_checkpoints == 0,
    })
}

/// Renders a deterministic human-readable text report for `f3d verify --format text`.
#[must_use]
pub fn render_verify_text(summary: &VerifySummary) -> String {
    let mut lines = Vec::new();
    let status = if summary.all_checkpoints_matched {
        "MATCH"
    } else {
        "MISMATCH"
    };
    lines.push(format!(
        "f3d verify [{status}] [UNSCORED]: case={} ({}/{} checkpoints matched, lane={:?})",
        summary.case_id, summary.passed_checkpoints, summary.total_checkpoints, summary.lane
    ));
    lines.push(summary.verification_limit.clone());
    lines.push(format!(
        "  original={} candidate={} seed={} host={}",
        summary.original_ref, summary.candidate_ref, summary.harness_seed, summary.host_capability
    ));
    lines.push(format!(
        "  tolerances: max_channel_diff={}, max_exceeding={:.6}, max_mean_abs={:.4}, max_edge={:.6} (loosened={})",
        summary.tolerances.max_channel_diff,
        summary.tolerances.max_exceeding_pixel_fraction,
        summary.tolerances.max_mean_abs_diff,
        summary.tolerances.max_edge_mismatch_fraction,
        summary.tolerances_loosened
    ));
    for ev in &summary.events {
        lines.push(format!(
            "  - checkpoint={} t={}ms status={} route={:?} owner={:?} visual_exceed={:.6} mean_diff={:.4} trace_divs={} lifecycle_fails={}",
            ev.checkpoint_id,
            ev.logical_time_ms,
            if ev.passed { "MATCH" } else { "DIVERGED" },
            ev.execution_route,
            ev.implementation_owner,
            ev.visual.exceeding_fraction,
            ev.visual.mean_abs_diff,
            ev.trace.divergences.len(),
            ev.failed_lifecycle_steps.len()
        ));
    }
    if let Some(ref div) = summary.first_divergence {
        lines.push(format!(
            "  FIRST DIVERGENCE [{}] at {}: {}",
            div.category, div.checkpoint_id, div.detail
        ));
    }
    lines.join("\n")
}
