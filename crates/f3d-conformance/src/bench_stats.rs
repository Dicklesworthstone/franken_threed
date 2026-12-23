//! Statistical analysis pipeline for paired benchmark runs (Plan §15.6, §16.4, §16.6;
//! Bead `f3d-03-reference-profiles-and-bridge-tmt.8`).
//!
//! Computes block-level paired candidate/reference ratios (never frame-level pseudo-replicates),
//! deterministic percentile bootstrap 95% confidence intervals, equal-weight log-space stratum
//! geometric means, control-case regression checks, and companion tail/startup/memory summaries.
//!
//! Honesty invariants enforced by construction:
//! - Refuses mismatched batch labels (keeps tuning and scored batches separate).
//! - Refuses mismatched reference vs candidate configurations, non-`parity` presets, or
//!   software/fallback adapters.
//! - **No flag can drop a failed or missing required cell**: every failure remains in the
//!   stratum denominator as `FAILED_CELL` and blocks the stratum verdict.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// Default block-bootstrap resample count when not explicitly overridden.
pub const DEFAULT_BOOTSTRAP_SAMPLES: usize = 4000;
/// Maximum permitted block-bootstrap resample count (guards against unbounded allocation).
pub const MAX_BOOTSTRAP_SAMPLES: usize = 200_000;
/// Default deterministic PRNG seed for reproducible bootstrap confidence intervals.
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 0x4633_445f_5354_4154;

/// Validation or statistical configuration errors that prevent aggregation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenchStatsError {
    /// Expected `--batch` label did not match dataset's declared `batch_label`.
    BatchMismatch {
        /// Batch label required by caller.
        expected: String,
        /// Batch label inside input dataset.
        actual: String,
    },
    /// Reference and candidate configurations disagreed or violated parity/hardware gates.
    ConfigMismatch {
        /// Identifier of the offending cell.
        cell_id: String,
        /// Human-readable reason for refusal.
        reason: String,
    },
    /// Invalid dataset parameters (e.g., empty required set, non-positive thresholds).
    InvalidInput(String),
}

impl fmt::Display for BenchStatsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchMismatch { expected, actual } => {
                write!(
                    f,
                    "batch label mismatch: expected '{expected}', dataset declares '{actual}' (never mix tuning and scored batches)"
                )
            }
            Self::ConfigMismatch { cell_id, reason } => {
                write!(f, "configuration mismatch in cell '{cell_id}': {reason}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid benchmark dataset: {msg}"),
        }
    }
}

impl std::error::Error for BenchStatsError {}

/// Immutable configuration record attached to either reference or candidate runs in a cell.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunConfig {
    /// Target viewport width in physical pixels.
    pub width: u32,
    /// Target viewport height in physical pixels.
    pub height: u32,
    /// Device scale factor (integer percent or rounded DPR tag, e.g. `100` for 1.0, `200` for 2.0).
    #[cfg_attr(feature = "serde", serde(default = "default_dpr_x100"))]
    pub dpr_x100: u32,
    /// Bounded in-flight logical frame credits (e.g. `2`).
    #[cfg_attr(feature = "serde", serde(default = "default_max_in_flight"))]
    pub max_in_flight: u32,
    /// Pinned upstream Three.js source commit hash.
    pub upstream_commit: String,
    /// Pinned workload HTML blob SHA-1.
    pub example_blob: String,
    /// Browser product/build identifier.
    pub browser: String,
    /// Visual preset name (must be `"parity"` for scored runs).
    pub visual_preset: String,
    /// Whether the WebGPU adapter reported `isFallbackAdapter == true`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub is_fallback_adapter: bool,
    /// Optional explicit label for reference/candidate route (e.g. `"webgl2"`, `"general-webgpu"`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub route: String,
}

#[cfg(feature = "serde")]
const fn default_dpr_x100() -> u32 {
    100
}

#[cfg(feature = "serde")]
const fn default_max_in_flight() -> u32 {
    2
}

/// One paired alternating trial block comparing reference and candidate under identical inputs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PairedBlockInput {
    /// Zero- or one-based paired block index.
    pub block_index: u32,
    /// Execution order inside the block (`"ref-first"` or `"cand-first"`).
    pub order: String,
    /// Warmup frames discarded prior to timing.
    #[cfg_attr(feature = "serde", serde(default))]
    pub warmup_frames: u32,
    /// Completed logical frames for the reference run.
    pub ref_completed_frames: u64,
    /// Measured wall elapsed milliseconds for the reference run.
    pub ref_elapsed_ms: f64,
    /// Completed logical frames for the candidate run.
    pub cand_completed_frames: u64,
    /// Measured wall elapsed milliseconds for the candidate run.
    pub cand_elapsed_ms: f64,
    /// Explicit candidate failure flag (crash, timeout, fidelity failure, device loss, unsupported).
    #[cfg_attr(feature = "serde", serde(default))]
    pub cand_failed: bool,
    /// Reason recorded when `cand_failed` is true.
    #[cfg_attr(feature = "serde", serde(default))]
    pub cand_failure_reason: Option<String>,
}

/// Optional on-screen pacing, input-response, startup, and memory companion metrics (Plan §16.3).
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompanionMetrics {
    /// Reference p95 frame time (ms).
    pub ref_p95_frame_ms: Option<f64>,
    /// Candidate p95 frame time (ms).
    pub cand_p95_frame_ms: Option<f64>,
    /// Reference p99 frame time (ms).
    pub ref_p99_frame_ms: Option<f64>,
    /// Candidate p99 frame time (ms).
    pub cand_p99_frame_ms: Option<f64>,
    /// Count of missed display deadlines on candidate companion run.
    pub cand_missed_deadlines: Option<u64>,
    /// Count of missed display deadlines on reference companion run.
    pub ref_missed_deadlines: Option<u64>,
    /// Candidate p95 input-response latency (ms).
    pub cand_input_response_p95_ms: Option<f64>,
    /// Candidate cold startup time (ms).
    pub cand_startup_cold_ms: Option<f64>,
    /// Candidate warm startup time (ms).
    pub cand_startup_warm_ms: Option<f64>,
    /// Candidate peak memory footprint (bytes).
    pub cand_peak_memory_bytes: Option<u64>,
}

/// Raw paired run input for a single workload cell (headline or control).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CellRunInput {
    /// Preregistered case identifier (e.g. `"H2"`, `"C1"`).
    pub cell_id: String,
    /// Whether this cell is a negative/startup control (published separately from headline geomean).
    #[cfg_attr(feature = "serde", serde(default))]
    pub is_control: bool,
    /// Reference configuration metadata.
    pub reference_config: RunConfig,
    /// Candidate configuration metadata.
    pub candidate_config: RunConfig,
    /// Paired trial blocks for this cell.
    pub blocks: Vec<PairedBlockInput>,
    /// Optional companion on-screen pacing / startup / memory metrics.
    #[cfg_attr(feature = "serde", serde(default))]
    pub companion: Option<CompanionMetrics>,
}

/// Top-level input JSON document consumed by [`analyze_paired_dataset`] and `f3d bench analyze`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PairedBenchDataset {
    /// Explicit batch label (e.g. `"tuning-2026-12-08"`, `"scored-v1"`).
    pub batch_label: String,
    /// Device/browser stratum identifier (e.g. `"m5-macbook-chrome"`).
    pub stratum: String,
    /// Complete list of required headline cell IDs forming the fixed denominator.
    pub required_cells: Vec<String>,
    /// Minimum per-cell speedup floor (default `2.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_cell_floor"))]
    pub cell_floor_multiplier: f64,
    /// Stratum geometric-mean speedup target (default `3.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_stratum_target"))]
    pub stratum_geomean_target: f64,
    /// Maximum allowed regression fraction for control cases (default `0.05` = 5%).
    #[cfg_attr(feature = "serde", serde(default = "default_max_control_regression"))]
    pub max_control_regression_fraction: f64,
    /// Caller-declared diagnostic intent. False cannot certify the evidence.
    #[cfg_attr(feature = "serde", serde(default))]
    pub diagnostic: bool,
    /// Per-cell paired run bundles.
    pub cells: Vec<CellRunInput>,
}

#[cfg(feature = "serde")]
const fn default_cell_floor() -> f64 {
    2.0
}

#[cfg(feature = "serde")]
const fn default_stratum_target() -> f64 {
    3.0
}

#[cfg(feature = "serde")]
const fn default_max_control_regression() -> f64 {
    0.05
}

/// Structured per-cell verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "SCREAMING_SNAKE_CASE"))]
pub enum CellVerdict {
    /// Headline cell 95% lower bound meets or exceeds `cell_floor_multiplier`.
    Pass,
    /// Headline cell point estimate meets floor, but 95% lower bound is below floor.
    Inconclusive,
    /// Headline cell point estimate is below `cell_floor_multiplier`.
    BelowFloor,
    /// Missing or failed candidate cell (kept in denominator; blocks stratum).
    FailedCell,
    /// Control case within allowed regression threshold (`>= 1 - max_control_regression`).
    ControlPass,
    /// Control case regressed beyond allowed threshold (or its CI dropped below threshold).
    ControlRegressed,
}

impl CellVerdict {
    /// Canonical `SCREAMING_SNAKE_CASE` label matching JSON serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Inconclusive => "INCONCLUSIVE",
            Self::BelowFloor => "BELOW_FLOOR",
            Self::FailedCell => "FAILED_CELL",
            Self::ControlPass => "CONTROL_PASS",
            Self::ControlRegressed => "CONTROL_REGRESSED",
        }
    }
}

/// Structured stratum-level verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "SCREAMING_SNAKE_CASE"))]
pub enum StratumVerdict {
    /// All required cells passed and the stratum mean meets target with CI low strictly above floor.
    Pass,
    /// No failed cells, point estimate >= floor, but uncertainty keeps CI below gate.
    Inconclusive,
    /// No failed cells, but at least one cell or stratum geometric mean is below target/floor.
    BelowTarget,
    /// One or more required cells failed or are missing, or a control case regressed.
    Blocked,
}

impl StratumVerdict {
    /// Canonical `SCREAMING_SNAKE_CASE` label matching JSON serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Inconclusive => "INCONCLUSIVE",
            Self::BelowTarget => "BELOW_TARGET",
            Self::Blocked => "BLOCKED",
        }
    }
}

/// Machine-readable metric log event emitted per cell (`{cell, stratum, median_ratio, ci_low, ci_high, verdict}`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CellMetricEvent {
    /// Cell identifier.
    pub cell: String,
    /// Stratum identifier.
    pub stratum: String,
    /// Median paired candidate/reference throughput ratio (`None` for failed cells).
    pub median_ratio: Option<f64>,
    /// Lower bound of paired 95% block-bootstrap CI on the median.
    pub ci_low: Option<f64>,
    /// Upper bound of paired 95% block-bootstrap CI on the median.
    pub ci_high: Option<f64>,
    /// Per-cell verdict.
    pub verdict: CellVerdict,
}

/// Full statistical report for a single headline or control cell.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CellAnalysis {
    /// Case identifier.
    pub cell_id: String,
    /// True when this cell is a control case.
    pub is_control: bool,
    /// Number of paired blocks present.
    pub block_count: usize,
    /// Number of blocks containing a candidate failure.
    pub failed_blocks: usize,
    /// Number of `ref-first` blocks.
    pub ref_first_blocks: usize,
    /// Number of `cand-first` blocks.
    pub cand_first_blocks: usize,
    /// True if both execution orders are present and differ by at most 1 block (when `block_count >= 2`).
    pub order_balanced: bool,
    /// Raw per-block candidate/reference throughput ratios retained for auditability.
    pub block_ratios: Vec<f64>,
    /// Median reference throughput (completed frames / sec).
    pub ref_median_fps: Option<f64>,
    /// Median candidate throughput (completed frames / sec).
    pub cand_median_fps: Option<f64>,
    /// Median paired candidate/reference throughput ratio.
    pub median_ratio: Option<f64>,
    /// Lower endpoint of the paired block-bootstrap 95% interval on the median.
    pub median_ci_low: Option<f64>,
    /// Upper endpoint of the paired block-bootstrap 95% interval on the median.
    pub median_ci_high: Option<f64>,
    /// Geometric mean of paired candidate/reference throughput ratios.
    pub geomean_ratio: Option<f64>,
    /// 95% block-bootstrap lower bound on the cell's geometric-mean ratio (log-space).
    pub ci_low: Option<f64>,
    /// 95% block-bootstrap upper bound on the cell's geometric-mean ratio (log-space).
    pub ci_high: Option<f64>,
    /// Cell verdict.
    pub verdict: CellVerdict,
    /// Failure explanations when `FAILED_CELL` or `CONTROL_REGRESSED`.
    pub failure_reasons: Vec<String>,
    /// Optional companion on-screen pacing, startup, and memory metrics.
    pub companion: Option<CompanionMetrics>,
    /// Compact metric event matching Bead `F3D-03.8` logging schema.
    pub metric_event: CellMetricEvent,
}

/// Equal-weight log-space geometric mean across all required cells in a stratum.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StratumAggregate {
    /// Fixed denominator count (always equals `required_cells.len()`).
    pub denominator_cells: usize,
    /// Equal weight assigned to each required cell (`1.0 / denominator_cells`).
    pub weight_per_cell: f64,
    /// Point estimate geometric mean `exp(mean_i(mean_b(ln(ratio_{i,b}))))`.
    pub geomean_ratio: f64,
    /// Stratified block-bootstrap 95% lower bound (`None` when any required cell has `< 2` blocks).
    pub ci_low: Option<f64>,
    /// Stratified block-bootstrap 95% upper bound (`None` when any required cell has `< 2` blocks).
    pub ci_high: Option<f64>,
    /// Whether `ci_low > cell_floor_multiplier` (`false` when CI cannot be estimated).
    pub floor_met: bool,
    /// Whether `geomean_ratio >= stratum_geomean_target`.
    pub target_met: bool,
}

/// Complete statistical analysis report for one paired benchmark batch.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BenchAnalysisReport {
    /// Schema tag for persisted evidence records.
    pub schema_version: String,
    /// Verified batch label.
    pub batch_label: String,
    /// Stratum identifier.
    pub stratum: String,
    /// Standalone timing data is always diagnostic.
    pub diagnostic: bool,
    /// Raw paired statistics cannot establish a production score.
    #[cfg_attr(feature = "serde", serde(default))]
    pub scored_eligible: bool,
    /// Reasons the statistical verdict cannot be used for a product gate.
    #[cfg_attr(feature = "serde", serde(default))]
    pub score_blockers: Vec<String>,
    /// Number of bootstrap resamples performed.
    pub bootstrap_samples: usize,
    /// Deterministic PRNG seed used for bootstrap resampling.
    pub seed: u64,
    /// Nominal confidence level (`0.95`).
    pub confidence_level: f64,
    /// Per-cell speedup floor applied.
    pub cell_floor_multiplier: f64,
    /// Stratum geometric-mean speedup target applied.
    pub stratum_geomean_target: f64,
    /// Max allowed control regression fraction applied.
    pub max_control_regression_fraction: f64,
    /// Fixed required headline cell count.
    pub required_cell_count: usize,
    /// Required cells passing the median and median CI floor.
    pub passed_cell_count: usize,
    /// Required cells that failed or were missing (never excluded from denominator).
    pub failed_cell_count: usize,
    /// Required cells with point estimate `>= floor` but `ci_low < floor`.
    pub inconclusive_cell_count: usize,
    /// Statistical verdict for this input denominator only.
    #[cfg_attr(
        feature = "serde",
        serde(rename = "statistical_verdict", alias = "verdict")
    )]
    pub verdict: StratumVerdict,
    /// Stratum log-space aggregate (`None` whenever any required cell is `FAILED_CELL`).
    pub stratum_geomean: Option<StratumAggregate>,
    /// Required headline cell analyses (in `required_cells` order).
    pub cells: Vec<CellAnalysis>,
    /// Control-case analyses published separately from the headline geometric mean.
    pub controls: Vec<CellAnalysis>,
}

/// Deterministic SplitMix64 generator (`no_std`, zero dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_index(&mut self, len: usize) -> usize {
        debug_assert!(len > 0);
        let bound = len as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let v = self.next_u64();
            if v >= threshold {
                return (v % bound) as usize;
            }
        }
    }
}

fn sorted_copy(vals: &[f64]) -> Vec<f64> {
    let mut out = vals.to_vec();
    out.sort_by(f64::total_cmp);
    out
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = (sorted.len() - 1) as f64 * p.clamp(0.0, 1.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo as f64)
    }
}

fn validate_cell_config(cell: &CellRunInput) -> Result<(), BenchStatsError> {
    let r = &cell.reference_config;
    let c = &cell.candidate_config;
    let err = |reason: String| BenchStatsError::ConfigMismatch {
        cell_id: cell.cell_id.clone(),
        reason,
    };
    if r.width == 0 || r.height == 0 || r.width != c.width || r.height != c.height {
        return Err(err(format!(
            "viewport size differs or zero (ref {}x{}, cand {}x{})",
            r.width, r.height, c.width, c.height
        )));
    }
    if r.dpr_x100 == 0 || r.dpr_x100 != c.dpr_x100 {
        return Err(err(format!(
            "dpr_x100 differs or zero (ref {}, cand {})",
            r.dpr_x100, c.dpr_x100
        )));
    }
    if r.max_in_flight == 0 || r.max_in_flight != c.max_in_flight {
        return Err(err(format!(
            "max_in_flight differs or zero (ref {}, cand {})",
            r.max_in_flight, c.max_in_flight
        )));
    }
    if r.upstream_commit != c.upstream_commit || r.upstream_commit.is_empty() {
        return Err(err(format!(
            "upstream_commit differs or empty (ref '{}', cand '{}')",
            r.upstream_commit, c.upstream_commit
        )));
    }
    if r.example_blob != c.example_blob || r.example_blob.is_empty() {
        return Err(err(format!(
            "example_blob differs or empty (ref '{}', cand '{}')",
            r.example_blob, c.example_blob
        )));
    }
    if r.browser != c.browser || r.browser.is_empty() {
        return Err(err(format!(
            "browser build differs or empty (ref '{}', cand '{}')",
            r.browser, c.browser
        )));
    }
    if r.visual_preset != "parity" || c.visual_preset != "parity" {
        return Err(err(format!(
            "visual_preset must be 'parity' on both sides (ref '{}', cand '{}')",
            r.visual_preset, c.visual_preset
        )));
    }
    if r.is_fallback_adapter || c.is_fallback_adapter {
        return Err(err(String::from(
            "software/fallback WebGPU adapter cannot enter scored aggregation",
        )));
    }
    if let Some(ref comp) = cell.companion {
        let checks = [
            ("ref_p95_frame_ms", comp.ref_p95_frame_ms),
            ("cand_p95_frame_ms", comp.cand_p95_frame_ms),
            ("ref_p99_frame_ms", comp.ref_p99_frame_ms),
            ("cand_p99_frame_ms", comp.cand_p99_frame_ms),
            (
                "cand_input_response_p95_ms",
                comp.cand_input_response_p95_ms,
            ),
            ("cand_startup_cold_ms", comp.cand_startup_cold_ms),
            ("cand_startup_warm_ms", comp.cand_startup_warm_ms),
        ];
        for (name, val) in checks {
            if let Some(x) = val
                && !(x.is_finite() && x >= 0.0)
            {
                return Err(BenchStatsError::InvalidInput(format!(
                    "cell '{}' companion metric '{name}' must be finite and >= 0",
                    cell.cell_id
                )));
            }
        }
    }
    Ok(())
}

fn failed_cell_analysis(
    cell_id: &str,
    stratum: &str,
    is_control: bool,
    block_count: usize,
    failed_blocks: usize,
    ref_first_blocks: usize,
    cand_first_blocks: usize,
    reasons: Vec<String>,
    companion: Option<CompanionMetrics>,
) -> CellAnalysis {
    let verdict = if is_control {
        CellVerdict::ControlRegressed
    } else {
        CellVerdict::FailedCell
    };
    CellAnalysis {
        cell_id: cell_id.to_string(),
        is_control,
        block_count,
        failed_blocks,
        ref_first_blocks,
        cand_first_blocks,
        order_balanced: false,
        block_ratios: Vec::new(),
        ref_median_fps: None,
        cand_median_fps: None,
        median_ratio: None,
        median_ci_low: None,
        median_ci_high: None,
        geomean_ratio: None,
        ci_low: None,
        ci_high: None,
        verdict,
        failure_reasons: reasons,
        companion,
        metric_event: CellMetricEvent {
            cell: cell_id.to_string(),
            stratum: stratum.to_string(),
            median_ratio: None,
            ci_low: None,
            ci_high: None,
            verdict,
        },
    }
}

fn analyze_single_cell(
    cell: &CellRunInput,
    stratum: &str,
    floor: f64,
    max_control_regression: f64,
    bootstrap_samples: usize,
    rng: &mut SplitMix64,
) -> (CellAnalysis, Option<Vec<f64>>) {
    let mut ref_first = 0usize;
    let mut cand_first = 0usize;
    let mut failed_blocks = 0usize;
    let mut reasons = Vec::new();
    let mut ref_fps = Vec::with_capacity(cell.blocks.len());
    let mut cand_fps = Vec::with_capacity(cell.blocks.len());
    let mut ratios = Vec::with_capacity(cell.blocks.len());
    let mut log_ratios = Vec::with_capacity(cell.blocks.len());

    if cell.blocks.is_empty() {
        reasons.push(String::from("no paired blocks recorded"));
        return (
            failed_cell_analysis(
                &cell.cell_id,
                stratum,
                cell.is_control,
                0,
                0,
                0,
                0,
                reasons,
                cell.companion.clone(),
            ),
            None,
        );
    }

    let mut seen_blocks = alloc::collections::BTreeSet::new();
    for b in &cell.blocks {
        if !seen_blocks.insert(b.block_index) {
            failed_blocks += 1;
            reasons.push(format!("block {}: duplicate block_index", b.block_index));
            continue;
        }
        match b.order.as_str() {
            "ref-first" => ref_first += 1,
            "cand-first" => cand_first += 1,
            _ => {}
        }
        if b.cand_failed {
            failed_blocks += 1;
            let note = b
                .cand_failure_reason
                .as_deref()
                .unwrap_or("unspecified candidate failure");
            reasons.push(format!(
                "block {}: candidate failed ({note})",
                b.block_index
            ));
            continue;
        }
        if b.ref_completed_frames == 0 || !(b.ref_elapsed_ms > 0.0 && b.ref_elapsed_ms.is_finite())
        {
            failed_blocks += 1;
            reasons.push(format!(
                "block {}: invalid reference timing/frame count",
                b.block_index
            ));
            continue;
        }
        if b.cand_completed_frames == 0
            || !(b.cand_elapsed_ms > 0.0 && b.cand_elapsed_ms.is_finite())
        {
            failed_blocks += 1;
            reasons.push(format!(
                "block {}: invalid candidate timing/frame count",
                b.block_index
            ));
            continue;
        }
        if b.ref_completed_frames != b.cand_completed_frames {
            failed_blocks += 1;
            reasons.push(format!(
                "block {}: completed frame count mismatch (ref {}, cand {})",
                b.block_index, b.ref_completed_frames, b.cand_completed_frames
            ));
            continue;
        }
        let r_fps = (b.ref_completed_frames as f64) * 1000.0 / b.ref_elapsed_ms;
        let c_fps = (b.cand_completed_frames as f64) * 1000.0 / b.cand_elapsed_ms;
        // Since ref_completed_frames == cand_completed_frames, use elapsed ratio directly to
        // avoid spurious Inf/Inf on extreme frame counts / subnormal elapsed times.
        let ratio = b.ref_elapsed_ms / b.cand_elapsed_ms;
        let ln_ratio = ratio.ln();
        if !(r_fps.is_finite()
            && c_fps.is_finite()
            && ratio.is_finite()
            && ratio > 0.0
            && ln_ratio.is_finite())
        {
            failed_blocks += 1;
            reasons.push(format!(
                "block {}: non-finite throughput or ratio",
                b.block_index
            ));
            continue;
        }
        ref_fps.push(r_fps);
        cand_fps.push(c_fps);
        ratios.push(ratio);
        log_ratios.push(ln_ratio);
    }

    // Honesty Rule #6: any failed block makes this cell FAILED_CELL; never shrink denominator.
    if failed_blocks > 0 {
        return (
            failed_cell_analysis(
                &cell.cell_id,
                stratum,
                cell.is_control,
                cell.blocks.len(),
                failed_blocks,
                ref_first,
                cand_first,
                reasons,
                cell.companion.clone(),
            ),
            None,
        );
    }

    let n = log_ratios.len();
    let mean_ln = log_ratios.iter().sum::<f64>() / (n as f64);
    let geomean = mean_ln.exp();
    let sorted_ratios = sorted_copy(&ratios);
    let median_ratio = quantile(&sorted_ratios, 0.5);
    let ref_med = quantile(&sorted_copy(&ref_fps), 0.5);
    let cand_med = quantile(&sorted_copy(&cand_fps), 0.5);

    // A single block has zero degrees of freedom: never emit a fake zero-width 95% CI or Pass.
    let (ci_low, ci_high, median_ci_low, median_ci_high) = if n < 2 {
        (None, None, None, None)
    } else {
        let mut boot = Vec::with_capacity(bootstrap_samples);
        let mut medians = Vec::with_capacity(bootstrap_samples);
        let mut sample = Vec::with_capacity(n);
        for _ in 0..bootstrap_samples {
            let mut sum = 0.0;
            sample.clear();
            for _ in 0..n {
                // Both statistics use the same whole pairs and PRNG stream.
                let index = rng.next_index(n);
                sum += log_ratios[index];
                sample.push(ratios[index]);
            }
            boot.push((sum / (n as f64)).exp());
            sample.sort_unstable_by(f64::total_cmp);
            medians.push(quantile(&sample, 0.5));
        }
        boot.sort_by(f64::total_cmp);
        medians.sort_unstable_by(f64::total_cmp);
        (
            Some(quantile(&boot, 0.025)),
            Some(quantile(&boot, 0.975)),
            Some(quantile(&medians, 0.025)),
            Some(quantile(&medians, 0.975)),
        )
    };

    let order_balanced = cell.blocks.len() >= 2
        && ref_first + cand_first == cell.blocks.len()
        && ref_first > 0
        && cand_first > 0
        && ref_first.abs_diff(cand_first) <= 1;

    let verdict = if cell.is_control {
        let control_floor = 1.0 - max_control_regression;
        if geomean < control_floor || ci_low.is_some_and(|lo| lo < control_floor) {
            let ci_text = match (ci_low, ci_high) {
                (Some(lo), Some(hi)) => format!("95% CI [{lo:.4}x, {hi:.4}x]"),
                _ => String::from("no CI: n=1 block"),
            };
            reasons.push(format!(
                "control ratio {geomean:.4}x ({ci_text}) fell below floor {control_floor:.4}x"
            ));
            CellVerdict::ControlRegressed
        } else {
            if n < 2 {
                reasons.push(String::from(
                    "only 1 paired block; >=2 blocks required for bootstrap 95% CI",
                ));
            }
            CellVerdict::ControlPass
        }
    } else if median_ci_low.is_some_and(|lo| lo >= floor) && median_ratio >= floor {
        CellVerdict::Pass
    } else if median_ratio >= floor || geomean >= floor {
        if n < 2 {
            reasons.push(String::from(
                "only 1 paired block; >=2 blocks required for bootstrap 95% CI",
            ));
        }
        CellVerdict::Inconclusive
    } else {
        CellVerdict::BelowFloor
    };

    let analysis = CellAnalysis {
        cell_id: cell.cell_id.clone(),
        is_control: cell.is_control,
        block_count: cell.blocks.len(),
        failed_blocks: 0,
        ref_first_blocks: ref_first,
        cand_first_blocks: cand_first,
        order_balanced,
        block_ratios: ratios,
        ref_median_fps: Some(ref_med),
        cand_median_fps: Some(cand_med),
        median_ratio: Some(median_ratio),
        median_ci_low,
        median_ci_high,
        geomean_ratio: Some(geomean),
        ci_low,
        ci_high,
        verdict,
        failure_reasons: reasons,
        companion: cell.companion.clone(),
        metric_event: CellMetricEvent {
            cell: cell.cell_id.clone(),
            stratum: stratum.to_string(),
            median_ratio: Some(median_ratio),
            ci_low: median_ci_low,
            ci_high: median_ci_high,
            verdict,
        },
    };
    (analysis, Some(log_ratios))
}

// The timing input has no verified application, device or campaign records.
// Describe useful discrepancies without promoting a matching shape to proof.
fn diagnostic_reasons(ds: &PairedBenchDataset, samples: usize, seed: u64) -> Vec<String> {
    let mut reasons = alloc::vec![
        String::from("Application equivalence, submission and completion are unverified"),
        String::from("Reservation, reference selection and held-out campaign are unverified"),
        String::from("Tail, thermal, startup and memory gates require separate measurements"),
    ];
    let has_cell = |id: &str, control| {
        ds.cells
            .iter()
            .any(|c| c.cell_id == id && c.is_control == control)
    };
    if !has_cell("H1", false) || !has_cell("H2", false) {
        reasons
            .push("First product requires dynamic H1 and H2 on phone and both Mac browsers".into());
    }
    if !(1..=8).all(|i| has_cell(&format!("H{i}"), false)) || ds.required_cells.len() != 8 {
        reasons.push("Launch requires H1 through H8 per primary stratum".into());
    }
    if !has_cell("C1", true) || !has_cell("C2", true) {
        reasons.push("Missing C1 or C2 control".into());
    }
    if samples != DEFAULT_BOOTSTRAP_SAMPLES || seed != DEFAULT_BOOTSTRAP_SEED {
        reasons.push("Bootstrap differs from frozen sample count or seed".into());
    }
    if ds.cell_floor_multiplier != 2.0
        || ds.stratum_geomean_target != 3.0
        || ds.max_control_regression_fraction != 0.05
    {
        reasons.push("User thresholds differ from frozen gates".into());
    }
    for c in &ds.cells {
        if c.reference_config.upstream_commit != f3d_core::PINNED_UPSTREAM_COMMIT {
            reasons.push(format!("{} uses a different upstream commit", c.cell_id));
        }
        if c.reference_config.max_in_flight > 2
            || c.blocks.len() != 8
            || c.blocks.iter().enumerate().any(|(i, b)| {
                b.block_index.checked_sub(c.blocks[0].block_index) != Some(i as u32)
                    || c.blocks[0].block_index > 1
                    || b.order != ["ref-first", "cand-first"][i % 2]
                    || b.warmup_frames != 60
                    || b.ref_completed_frames != 240
                    || b.cand_completed_frames != 240
                    || b.cand_failed
            })
        {
            reasons.push(format!("{} requires eight alternating completed pairs, 60 warmup, 240 measured and at most two in flight", c.cell_id));
        }
    }
    reasons
}

/// Analyzes a raw paired benchmark dataset with strict batch, configuration, and denominator rules.
pub fn analyze_paired_dataset(
    dataset: &PairedBenchDataset,
    expected_batch: &str,
    bootstrap_samples: usize,
    seed: u64,
) -> Result<BenchAnalysisReport, BenchStatsError> {
    if expected_batch.trim().is_empty() {
        return Err(BenchStatsError::InvalidInput(String::from(
            "--batch label must be non-empty",
        )));
    }
    if dataset.batch_label != expected_batch {
        return Err(BenchStatsError::BatchMismatch {
            expected: expected_batch.to_string(),
            actual: dataset.batch_label.clone(),
        });
    }
    if dataset.stratum.trim().is_empty() {
        return Err(BenchStatsError::InvalidInput(String::from(
            "stratum must be non-empty",
        )));
    }
    if dataset.required_cells.is_empty() {
        return Err(BenchStatsError::InvalidInput(String::from(
            "required_cells must declare at least one cell",
        )));
    }
    if !(dataset.cell_floor_multiplier > 0.0 && dataset.cell_floor_multiplier.is_finite())
        || !(dataset.stratum_geomean_target > 0.0 && dataset.stratum_geomean_target.is_finite())
        || dataset.stratum_geomean_target < dataset.cell_floor_multiplier
        || !(0.0..1.0).contains(&dataset.max_control_regression_fraction)
    {
        return Err(BenchStatsError::InvalidInput(String::from(
            "invalid floor/target/control regression thresholds",
        )));
    }
    if !(100..=MAX_BOOTSTRAP_SAMPLES).contains(&bootstrap_samples) {
        return Err(BenchStatsError::InvalidInput(format!(
            "bootstrap_samples must be within 100..={MAX_BOOTSTRAP_SAMPLES}"
        )));
    }

    let mut seen_required = alloc::collections::BTreeSet::new();
    for req_id in &dataset.required_cells {
        if req_id.trim().is_empty() {
            return Err(BenchStatsError::InvalidInput(String::from(
                "required_cells entries must be non-empty",
            )));
        }
        if !seen_required.insert(req_id.as_str()) {
            return Err(BenchStatsError::InvalidInput(format!(
                "duplicate required cell '{req_id}'"
            )));
        }
    }

    let mut by_id: BTreeMap<&str, &CellRunInput> = BTreeMap::new();
    for cell in &dataset.cells {
        if cell.cell_id.trim().is_empty() {
            return Err(BenchStatsError::InvalidInput(String::from(
                "cell_id must be non-empty",
            )));
        }
        validate_cell_config(cell)?;
        if !cell.is_control && !seen_required.contains(cell.cell_id.as_str()) {
            return Err(BenchStatsError::InvalidInput(format!(
                "unexpected non-control cell '{}' is not listed in required_cells",
                cell.cell_id
            )));
        }
        if by_id.insert(cell.cell_id.as_str(), cell).is_some() {
            return Err(BenchStatsError::InvalidInput(format!(
                "duplicate cell_id '{}'",
                cell.cell_id
            )));
        }
    }

    let mut rng = SplitMix64(seed);
    let mut cell_reports = Vec::with_capacity(dataset.required_cells.len());
    let mut cell_log_blocks: Vec<Vec<f64>> = Vec::with_capacity(dataset.required_cells.len());
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut inconclusive = 0usize;

    for req_id in &dataset.required_cells {
        match by_id.get(req_id.as_str()) {
            None => {
                failed += 1;
                cell_reports.push(failed_cell_analysis(
                    req_id,
                    &dataset.stratum,
                    false,
                    0,
                    0,
                    0,
                    0,
                    alloc::vec![String::from(
                        "required cell missing from raw run batch (kept in denominator)"
                    )],
                    None,
                ));
            }
            Some(cell) if cell.is_control => {
                return Err(BenchStatsError::InvalidInput(format!(
                    "required headline cell '{req_id}' cannot be marked is_control=true"
                )));
            }
            Some(cell) => {
                let (report, logs) = analyze_single_cell(
                    cell,
                    &dataset.stratum,
                    dataset.cell_floor_multiplier,
                    dataset.max_control_regression_fraction,
                    bootstrap_samples,
                    &mut rng,
                );
                match report.verdict {
                    CellVerdict::Pass => passed += 1,
                    CellVerdict::FailedCell => failed += 1,
                    CellVerdict::Inconclusive => inconclusive += 1,
                    _ => {}
                }
                cell_reports.push(report);
                if let Some(l) = logs {
                    cell_log_blocks.push(l);
                }
            }
        }
    }

    let mut control_reports = Vec::new();
    let mut control_regressed = false;
    for cell in &dataset.cells {
        if !cell.is_control {
            continue;
        }
        let (report, _) = analyze_single_cell(
            cell,
            &dataset.stratum,
            dataset.cell_floor_multiplier,
            dataset.max_control_regression_fraction,
            bootstrap_samples,
            &mut rng,
        );
        if report.verdict == CellVerdict::ControlRegressed {
            control_regressed = true;
        }
        control_reports.push(report);
    }

    let denom = dataset.required_cells.len();
    let stratum_geomean = if failed == 0 && cell_log_blocks.len() == denom {
        let weight = 1.0 / (denom as f64);
        let point_ln: f64 = cell_log_blocks
            .iter()
            .map(|b| (b.iter().sum::<f64>() / (b.len() as f64)) * weight)
            .sum();
        let geomean_ratio = point_ln.exp();
        let any_single = cell_log_blocks.iter().any(|b| b.len() < 2);
        let (ci_low, ci_high) = if any_single {
            (None, None)
        } else {
            // Stratified block bootstrap: resample each required cell's paired blocks independently.
            let mut boot = Vec::with_capacity(bootstrap_samples);
            for _ in 0..bootstrap_samples {
                let mut total_ln = 0.0;
                for logs in &cell_log_blocks {
                    let nb = logs.len();
                    let mut s = 0.0;
                    for _ in 0..nb {
                        s += logs[rng.next_index(nb)];
                    }
                    total_ln += (s / (nb as f64)) * weight;
                }
                boot.push(total_ln.exp());
            }
            boot.sort_by(f64::total_cmp);
            (Some(quantile(&boot, 0.025)), Some(quantile(&boot, 0.975)))
        };
        Some(StratumAggregate {
            denominator_cells: denom,
            weight_per_cell: weight,
            geomean_ratio,
            ci_low,
            ci_high,
            floor_met: ci_low.is_some_and(|lo| lo > dataset.cell_floor_multiplier),
            target_met: geomean_ratio >= dataset.stratum_geomean_target,
        })
    } else {
        None
    };

    let verdict = if failed > 0 || control_regressed {
        StratumVerdict::Blocked
    } else if let Some(ref agg) = stratum_geomean {
        if passed == denom && agg.floor_met && agg.target_met {
            StratumVerdict::Pass
        } else if (passed + inconclusive == denom)
            && (inconclusive > 0
                || !agg.floor_met
                || agg
                    .ci_high
                    .is_none_or(|hi| hi >= dataset.stratum_geomean_target))
            && agg.geomean_ratio >= dataset.cell_floor_multiplier
        {
            StratumVerdict::Inconclusive
        } else {
            StratumVerdict::BelowTarget
        }
    } else {
        StratumVerdict::Blocked
    };

    Ok(BenchAnalysisReport {
        schema_version: String::from("1.1.0"),
        batch_label: dataset.batch_label.clone(),
        stratum: dataset.stratum.clone(),
        diagnostic: true,
        scored_eligible: false,
        score_blockers: diagnostic_reasons(dataset, bootstrap_samples, seed),
        bootstrap_samples,
        seed,
        confidence_level: 0.95,
        cell_floor_multiplier: dataset.cell_floor_multiplier,
        stratum_geomean_target: dataset.stratum_geomean_target,
        max_control_regression_fraction: dataset.max_control_regression_fraction,
        required_cell_count: denom,
        passed_cell_count: passed,
        failed_cell_count: failed,
        inconclusive_cell_count: inconclusive,
        verdict,
        stratum_geomean,
        cells: cell_reports,
        controls: control_reports,
    })
}

fn sanitize_md_code(s: &str) -> String {
    s.replace(['`', '|', '\r', '\n'], " ")
}

/// Renders a human-readable Markdown summary report alongside the JSON evidence output.
#[must_use]
pub fn render_markdown_report(report: &BenchAnalysisReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Paired Benchmark Analysis — `{}` (`{}`)\n\n",
        sanitize_md_code(&report.stratum),
        sanitize_md_code(&report.batch_label)
    ));
    if !report.scored_eligible || report.diagnostic {
        out.push_str("**Diagnostic only. No product score.**\n\n");
        for reason in &report.score_blockers {
            out.push_str(&format!("- {}\n", sanitize_md_code(reason)));
        }
    }
    out.push_str(&format!(
        "- **Statistical verdict** `{}`\n",
        report.verdict.as_str()
    ));
    out.push_str(&format!(
        "- **Denominator:** {}/{} required cells passed ({} inconclusive, {} failed)\n",
        report.passed_cell_count,
        report.required_cell_count,
        report.inconclusive_cell_count,
        report.failed_cell_count
    ));
    out.push_str(&format!(
        "- **Bootstrap:** {} block resamples, seed `0x{:016x}`, 95% CI, floor `{:.2}x`, target `{:.2}x`\n",
        report.bootstrap_samples,
        report.seed,
        report.cell_floor_multiplier,
        report.stratum_geomean_target
    ));
    if let Some(ref agg) = report.stratum_geomean {
        let ci_text = match (agg.ci_low, agg.ci_high) {
            (Some(lo), Some(hi)) => format!("95% CI `[{lo:.4}x, {hi:.4}x]`"),
            _ => String::from("95% CI `n/a (cell with n<2 blocks)`"),
        };
        out.push_str(&format!(
            "- **Stratum equal-weight geometric mean:** `{:.4}x` ({ci_text}, weight `{:.4}` × {} cells)\n",
            agg.geomean_ratio, agg.weight_per_cell, agg.denominator_cells
        ));
    } else {
        out.push_str(
            "- **Stratum geometric mean:** `BLOCKED` (failed or missing required cell kept in denominator)\n",
        );
    }
    out.push_str(
        "\n## Required Cells\n\n| Cell | Blocks | Ref Med FPS | Cand Med FPS | Med Ratio | Median 95% CI | Geomean | Geomean 95% CI | Balanced Order | Verdict |\n| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | --- |\n",
    );
    let fmt_opt = |v: Option<f64>, suffix: &str| match v {
        Some(x) => format!("{x:.4}{suffix}"),
        None => String::from("FAILED"),
    };
    let interval = |lo: Option<f64>, hi: Option<f64>| match (lo, hi) {
        (Some(lo), Some(hi)) => format!("[{lo:.4}x, {hi:.4}x]"),
        _ => String::from("n/a"),
    };
    for c in &report.cells {
        out.push_str(&format!(
            "| `{}` | {} ({} fail) | {} | {} | {} | {} | {} | {} | {} | `{}` |\n",
            sanitize_md_code(&c.cell_id),
            c.block_count,
            c.failed_blocks,
            fmt_opt(c.ref_median_fps, ""),
            fmt_opt(c.cand_median_fps, ""),
            fmt_opt(c.median_ratio, "x"),
            interval(c.median_ci_low, c.median_ci_high),
            fmt_opt(c.geomean_ratio, "x"),
            interval(c.ci_low, c.ci_high),
            if c.order_balanced { "yes" } else { "no" },
            c.verdict.as_str()
        ));
    }
    if !report.controls.is_empty() {
        out.push_str(
            "\n## Control Cases (Separate From Headline Geomean)\n\n| Control | Blocks | Geomean | 95% CI | Verdict |\n| --- | ---: | ---: | --- | --- |\n",
        );
        for c in &report.controls {
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | `{}` |\n",
                sanitize_md_code(&c.cell_id),
                c.block_count,
                fmt_opt(c.geomean_ratio, "x"),
                interval(c.ci_low, c.ci_high),
                c.verdict.as_str()
            ));
        }
    }
    let with_companion: Vec<&CellAnalysis> = report
        .cells
        .iter()
        .chain(report.controls.iter())
        .filter(|c| c.companion.is_some())
        .collect();
    if !with_companion.is_empty() {
        let fmt_ms = |v: Option<f64>| match v {
            Some(x) => format!("{x:.2} ms"),
            None => String::from("n/a"),
        };
        let fmt_u64 = |v: Option<u64>| match v {
            Some(x) => format!("{x}"),
            None => String::from("n/a"),
        };
        out.push_str(
            "\n## Companion Metrics (Pacing, Startup, Memory)\n\n| Cell | Ref p95 | Cand p95 | Ref p99 | Cand p99 | Missed (ref/cand) | Input p95 | Cold Start | Warm Start | Peak Mem (B) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        );
        for c in with_companion {
            let m = c.companion.as_ref().expect("filtered is_some");
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {}/{} | {} | {} | {} | {} |\n",
                sanitize_md_code(&c.cell_id),
                fmt_ms(m.ref_p95_frame_ms),
                fmt_ms(m.cand_p95_frame_ms),
                fmt_ms(m.ref_p99_frame_ms),
                fmt_ms(m.cand_p99_frame_ms),
                fmt_u64(m.ref_missed_deadlines),
                fmt_u64(m.cand_missed_deadlines),
                fmt_ms(m.cand_input_response_p95_ms),
                fmt_ms(m.cand_startup_cold_ms),
                fmt_ms(m.cand_startup_warm_ms),
                fmt_u64(m.cand_peak_memory_bytes),
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(route: &str) -> RunConfig {
        RunConfig {
            width: 192,
            height: 144,
            dpr_x100: 100,
            max_in_flight: 2,
            upstream_commit: String::from("148ef33ecb6d2502ff796d4554abd1549c95d519"),
            example_blob: String::from("c969d0b5ca1e0aa57eed7f0a5fee7b1d01378a1c"),
            browser: String::from("Chrome/158.0.8127.108"),
            visual_preset: String::from("parity"),
            is_fallback_adapter: false,
            route: String::from(route),
        }
    }

    fn block(i: u32, ref_ms: f64, cand_ms: f64) -> PairedBlockInput {
        PairedBlockInput {
            block_index: i,
            order: String::from(if i % 2 == 0 {
                "ref-first"
            } else {
                "cand-first"
            }),
            warmup_frames: 10,
            ref_completed_frames: 60,
            ref_elapsed_ms: ref_ms,
            cand_completed_frames: 60,
            cand_elapsed_ms: cand_ms,
            cand_failed: false,
            cand_failure_reason: None,
        }
    }

    #[test]
    fn reference_vs_reference_dry_run_brackets_one() {
        let ds = PairedBenchDataset {
            batch_label: String::from("dry-run"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H2")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: true,
            cells: alloc::vec![CellRunInput {
                cell_id: String::from("H2"),
                is_control: false,
                reference_config: cfg("webgl2"),
                candidate_config: cfg("webgl2"),
                blocks: alloc::vec![
                    block(0, 200.0, 201.0),
                    block(1, 202.0, 200.0),
                    block(2, 198.0, 199.5),
                    block(3, 201.0, 200.0),
                    block(4, 199.0, 199.0),
                    block(5, 200.5, 201.0),
                ],
                companion: None,
            }],
        };
        let rep = analyze_paired_dataset(&ds, "dry-run", 2000, DEFAULT_BOOTSTRAP_SEED).unwrap();
        let c = &rep.cells[0];
        assert!(c.order_balanced);
        assert!(c.ci_low.unwrap() <= 1.0 && c.ci_high.unwrap() >= 1.0);
        assert!((c.geomean_ratio.unwrap() - 1.0).abs() < 0.02);
        assert_eq!(c.verdict, CellVerdict::BelowFloor);
        assert_eq!(rep.verdict, StratumVerdict::BelowTarget);
    }

    #[test]
    fn synthetic_effect_reproduced_within_ci_and_inconclusive_flagged() {
        let ds = PairedBenchDataset {
            batch_label: String::from("synth-v1"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1"), String::from("H2")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![
                CellRunInput {
                    cell_id: String::from("H1"),
                    is_control: false,
                    reference_config: cfg("webgpu"),
                    candidate_config: cfg("specialized-webgpu"),
                    blocks: alloc::vec![
                        block(0, 250.0, 99.0),
                        block(1, 250.0, 101.0),
                        block(2, 250.0, 100.0),
                        block(3, 250.0, 102.0),
                        block(4, 250.0, 98.0),
                        block(5, 250.0, 100.0),
                    ],
                    companion: None,
                },
                CellRunInput {
                    cell_id: String::from("H2"),
                    is_control: false,
                    reference_config: cfg("webgl2"),
                    candidate_config: cfg("general-webgpu"),
                    // High variance: median >= 2.0x but CI lower bound < 2.0x -> Inconclusive.
                    blocks: alloc::vec![
                        block(0, 200.0, 140.0), // 1.43x
                        block(1, 200.0, 95.0),  // 2.11x
                        block(2, 200.0, 90.0),  // 2.22x
                        block(3, 200.0, 130.0), // 1.54x
                        block(4, 200.0, 88.0),  // 2.27x
                        block(5, 200.0, 92.0),  // 2.17x
                    ],
                    companion: None,
                },
            ],
        };
        let rep = analyze_paired_dataset(&ds, "synth-v1", 2000, DEFAULT_BOOTSTRAP_SEED).unwrap();
        let h1 = &rep.cells[0];
        assert!(h1.ci_low.unwrap() <= 2.5 && h1.ci_high.unwrap() >= 2.5);
        assert_eq!(h1.verdict, CellVerdict::Pass);
        assert_eq!(rep.cells[1].verdict, CellVerdict::Inconclusive);
        assert_eq!(rep.verdict, StratumVerdict::Inconclusive);
        let md = render_markdown_report(&rep);
        assert!(md.contains("`H1`") && md.contains("`INCONCLUSIVE`"));
    }

    #[test]
    fn cell_median_and_stratum_geomean_have_distinct_intervals_and_floors() {
        let mut ds = PairedBenchDataset {
            batch_label: "fixture".into(),
            stratum: "invented".into(),
            required_cells: alloc::vec!["H2".into()],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![CellRunInput {
                cell_id: "H2".into(),
                is_control: false,
                reference_config: cfg("webgl2"),
                candidate_config: cfg("general-webgpu"),
                blocks: Vec::new(),
                companion: None,
            }],
        };
        for low in [199, 200, 201, 190] {
            ds.cells[0].blocks = (0..8)
                .map(|i| {
                    let r = match (low, i) {
                        (190, 3..) => 450,
                        (_, 6..) => 1600,
                        _ => low,
                    };
                    PairedBlockInput {
                        warmup_frames: 60,
                        ref_completed_frames: 240,
                        cand_completed_frames: 240,
                        ..block(i, f64::from(r), 100.0)
                    }
                })
                .collect();
            let report = analyze_paired_dataset(
                &ds,
                "fixture",
                DEFAULT_BOOTSTRAP_SAMPLES,
                DEFAULT_BOOTSTRAP_SEED,
            )
            .unwrap();
            assert!(report.diagnostic && !report.scored_eligible);
            let cell = &report.cells[0];
            let agg = report.stratum_geomean.unwrap();
            assert_eq!(cell.median_ci_low, Some(f64::from(low) / 100.0));
            assert_eq!(cell.verdict == CellVerdict::Pass, low >= 200);
            if low == 190 {
                assert_eq!(cell.median_ratio, Some(4.5));
                assert!(cell.ci_low.unwrap() > 2.35);
                assert_eq!(cell.verdict, CellVerdict::Inconclusive);
            } else {
                assert_eq!(agg.floor_met, low > 200);
                if low == 200 {
                    assert_eq!(agg.ci_low, Some(2.0));
                }
            }
        }
    }

    #[test]
    fn single_block_never_passes_and_tight_subtarget_is_below_target() {
        let single = PairedBenchDataset {
            batch_label: String::from("s1"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![CellRunInput {
                cell_id: String::from("H1"),
                is_control: false,
                reference_config: cfg("webgpu"),
                candidate_config: cfg("specialized-webgpu"),
                blocks: alloc::vec![block(0, 400.0, 100.0)], // 4.0x on 1 block -> no CI -> Inconclusive
                companion: None,
            }],
        };
        let s_rep = analyze_paired_dataset(&single, "s1", 500, 1).unwrap();
        assert_eq!(s_rep.cells[0].ci_low, None);
        assert_eq!(s_rep.cells[0].verdict, CellVerdict::Inconclusive);
        assert!(!s_rep.stratum_geomean.as_ref().unwrap().floor_met);
        assert_eq!(s_rep.verdict, StratumVerdict::Inconclusive);

        let tight = PairedBenchDataset {
            batch_label: String::from("s2"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![CellRunInput {
                cell_id: String::from("H1"),
                is_control: false,
                reference_config: cfg("webgpu"),
                candidate_config: cfg("specialized-webgpu"),
                blocks: alloc::vec![
                    block(0, 250.0, 100.0),
                    block(1, 252.0, 100.0),
                    block(2, 248.0, 100.0),
                    block(3, 250.0, 100.0),
                ],
                companion: Some(CompanionMetrics {
                    ref_p95_frame_ms: Some(12.5),
                    cand_p95_frame_ms: Some(5.0),
                    cand_startup_cold_ms: Some(320.0),
                    cand_peak_memory_bytes: Some(64_000_000),
                    ..CompanionMetrics::default()
                }),
            }],
        };
        let t_rep = analyze_paired_dataset(&tight, "s2", 500, 1).unwrap();
        assert_eq!(t_rep.cells[0].verdict, CellVerdict::Pass);
        assert_eq!(t_rep.verdict, StratumVerdict::BelowTarget);
        let md = render_markdown_report(&t_rep);
        assert!(
            md.contains("## Companion Metrics")
                && md.contains("320.00 ms")
                && md.contains("`BELOW_TARGET`")
        );
    }

    #[test]
    fn rejects_unexpected_cells_unknown_orders_duplicate_blocks_and_bad_companion() {
        let mut extra = PairedBenchDataset {
            batch_label: String::from("s3"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![CellRunInput {
                cell_id: String::from("H9"),
                is_control: false,
                reference_config: cfg("webgpu"),
                candidate_config: cfg("general-webgpu"),
                blocks: alloc::vec![block(0, 200.0, 80.0), block(1, 200.0, 80.0)],
                companion: None,
            }],
        };
        assert!(matches!(
            analyze_paired_dataset(&extra, "s3", 500, 1),
            Err(BenchStatsError::InvalidInput(_))
        ));
        assert!(matches!(
            analyze_paired_dataset(&extra, "s3", MAX_BOOTSTRAP_SAMPLES + 1, 1),
            Err(BenchStatsError::InvalidInput(_))
        ));

        extra.cells[0].cell_id = String::from("H1");
        let mut garbage = block(2, 200.0, 80.0);
        garbage.order = String::from("bogus");
        extra.cells[0].blocks.push(garbage);
        let r_unbal = analyze_paired_dataset(&extra, "s3", 500, 1).unwrap();
        assert!(!r_unbal.cells[0].order_balanced);

        extra.cells[0].blocks[2].block_index = 1; // duplicate index
        let r_dup = analyze_paired_dataset(&extra, "s3", 500, 1).unwrap();
        assert_eq!(r_dup.cells[0].verdict, CellVerdict::FailedCell);
        assert_eq!(r_dup.verdict, StratumVerdict::Blocked);

        extra.cells[0].blocks[2].block_index = 2;
        extra.cells[0].companion = Some(CompanionMetrics {
            cand_p95_frame_ms: Some(-1.0),
            ..CompanionMetrics::default()
        });
        assert!(matches!(
            analyze_paired_dataset(&extra, "s3", 500, 1),
            Err(BenchStatsError::InvalidInput(_))
        ));

        // Blank cell_id / required_cells entries rejected.
        let mut blank = extra.clone();
        blank.cells[0].companion = None;
        blank.required_cells = alloc::vec![String::from("  ")];
        assert!(matches!(
            analyze_paired_dataset(&blank, "s3", 500, 1),
            Err(BenchStatsError::InvalidInput(_))
        ));

        // Mixed n=1 + n=2 stratum omits CI instead of treating n=1 cell as zero-variance.
        let mixed = PairedBenchDataset {
            batch_label: String::from("s4"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1"), String::from("H2")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![
                CellRunInput {
                    cell_id: String::from("H1"),
                    is_control: false,
                    reference_config: cfg("webgpu"),
                    candidate_config: cfg("specialized-webgpu"),
                    blocks: alloc::vec![block(0, 400.0, 100.0)],
                    companion: None,
                },
                CellRunInput {
                    cell_id: String::from("H2"),
                    is_control: false,
                    reference_config: cfg("webgl2"),
                    candidate_config: cfg("general-webgpu"),
                    blocks: alloc::vec![block(0, 400.0, 100.0), block(1, 402.0, 100.0)],
                    companion: None,
                },
            ],
        };
        let m_rep = analyze_paired_dataset(&mixed, "s4", 500, 1).unwrap();
        let agg = m_rep.stratum_geomean.as_ref().unwrap();
        assert_eq!(agg.ci_low, None);
        assert_eq!(agg.ci_high, None);
        assert!(!agg.floor_met);
        assert_eq!(m_rep.verdict, StratumVerdict::Inconclusive);
    }

    #[test]
    fn failed_or_missing_cells_never_drop_from_denominator() {
        let mut bad = block(1, 200.0, 80.0);
        bad.cand_failed = true;
        bad.cand_failure_reason = Some(String::from("WebGPU device lost"));
        let ds = PairedBenchDataset {
            batch_label: String::from("scored"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1"), String::from("H2")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![CellRunInput {
                cell_id: String::from("H1"),
                is_control: false,
                reference_config: cfg("webgpu"),
                candidate_config: cfg("general-webgpu"),
                blocks: alloc::vec![block(0, 200.0, 50.0), bad],
                companion: None,
            }],
        };
        let rep = analyze_paired_dataset(&ds, "scored", 1000, DEFAULT_BOOTSTRAP_SEED).unwrap();
        assert_eq!(rep.required_cell_count, 2);
        assert_eq!(rep.failed_cell_count, 2);
        assert_eq!(rep.cells.len(), 2);
        assert!(rep.stratum_geomean.is_none());
        assert_eq!(rep.verdict, StratumVerdict::Blocked);
    }

    #[test]
    fn rejects_mismatched_batch_config_preset_and_fallback_adapter() {
        let mut cand = cfg("general-webgpu");
        cand.visual_preset = String::from("studio");
        let ds = PairedBenchDataset {
            batch_label: String::from("tuning"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H2")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![CellRunInput {
                cell_id: String::from("H2"),
                is_control: false,
                reference_config: cfg("webgl2"),
                candidate_config: cand,
                blocks: alloc::vec![block(0, 200.0, 60.0)],
                companion: None,
            }],
        };
        assert!(matches!(
            analyze_paired_dataset(&ds, "scored", 500, 1),
            Err(BenchStatsError::BatchMismatch { .. })
        ));
        assert!(matches!(
            analyze_paired_dataset(&ds, "tuning", 500, 1),
            Err(BenchStatsError::ConfigMismatch { .. })
        ));

        let mut ds_fb = ds.clone();
        ds_fb.cells[0].candidate_config = cfg("general-webgpu");
        ds_fb.cells[0].candidate_config.is_fallback_adapter = true;
        assert!(matches!(
            analyze_paired_dataset(&ds_fb, "tuning", 500, 1),
            Err(BenchStatsError::ConfigMismatch { .. })
        ));
    }

    #[test]
    fn control_regression_is_separate_from_headline_geomean_and_blocks_stratum() {
        let ds = PairedBenchDataset {
            batch_label: String::from("scored"),
            stratum: String::from("m5-macbook-chrome"),
            required_cells: alloc::vec![String::from("H1")],
            cell_floor_multiplier: 2.0,
            stratum_geomean_target: 3.0,
            max_control_regression_fraction: 0.05,
            diagnostic: false,
            cells: alloc::vec![
                CellRunInput {
                    cell_id: String::from("H1"),
                    is_control: false,
                    reference_config: cfg("webgpu"),
                    candidate_config: cfg("specialized-webgpu"),
                    blocks: alloc::vec![block(0, 300.0, 90.0), block(1, 300.0, 88.0)],
                    companion: None,
                },
                CellRunInput {
                    cell_id: String::from("C1"),
                    is_control: true,
                    reference_config: cfg("webgpu"),
                    candidate_config: cfg("general-webgpu"),
                    // 12% slower control -> exceeds 5% regression limit
                    blocks: alloc::vec![block(0, 100.0, 112.0), block(1, 100.0, 113.0)],
                    companion: None,
                },
            ],
        };
        let rep = analyze_paired_dataset(&ds, "scored", 1000, DEFAULT_BOOTSTRAP_SEED).unwrap();
        assert_eq!(rep.controls.len(), 1);
        assert_eq!(rep.controls[0].verdict, CellVerdict::ControlRegressed);
        assert!(rep.stratum_geomean.as_ref().unwrap().geomean_ratio > 3.2);
        assert_eq!(rep.verdict, StratumVerdict::Blocked);
    }
}
