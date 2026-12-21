//! Four-Promises manifest auditor and performance-honesty gate validator
//! enforcing AGENTS.md ("The Four Promises", "The No-Cut Rule", "Honesty Rules").

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_compiler::VisualPresetMode;
use f3d_core::manifest::{
    FeatureManifest, FeatureRoute, FeatureStatus, PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE,
};

/// Disaggregated count of blocking manifest states (never collapsed or hidden).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlockingBreakdown {
    /// Symbols not yet classified into a route.
    pub unclassified: usize,
    /// Known features with no working implementation.
    pub unimplemented: usize,
    /// Features lacking passing conformance tests.
    pub untested: usize,
    /// Features with an active known regression.
    pub known_regression: usize,
    /// Hollow stub implementations.
    pub stub: usize,
    /// Silent no-op substitutes.
    pub no_op_substitute: usize,
    /// Candidate refusals on valid upstream source.
    pub candidate_refusal_on_valid_source: usize,
}

impl BlockingBreakdown {
    /// Total count of blocking entries across all 7 blocking states.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.unclassified
            + self.unimplemented
            + self.untested
            + self.known_regression
            + self.stub
            + self.no_op_substitute
            + self.candidate_refusal_on_valid_source
    }
}

/// Strictly disaggregated Four-Promises audit report for a [`FeatureManifest`].
///
/// Intentionally exposes separate counters per implementation owner and never
/// averages them into a single flattering "100%" percentage.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ManifestAuditReport {
    /// Upstream release string declared in the manifest.
    pub upstream_release: String,
    /// Upstream commit hash declared in the manifest.
    pub upstream_commit: String,
    /// Whether the manifest matches the pinned Three.js r186 source commit.
    pub upstream_pin_matches: bool,
    /// Total registered feature entries.
    pub total_entries: usize,
    /// Verified entries running on the new `SpecializedWebGpu` backend.
    pub verified_specialized_webgpu: usize,
    /// Verified entries running on `GeneralWebGpu`.
    pub verified_general_webgpu: usize,
    /// Verified entries executing via `RetainedJs` (legitimate compatibility, NOT Rust).
    pub verified_retained_js: usize,
    /// Verified entries isolated onto `ExactBackend` (never counted as new-renderer acceleration).
    pub verified_exact_backend: usize,
    /// Entries blocked identically to upstream due to missing host prerequisites.
    pub host_blocked: usize,
    /// Breakdown of all blocking states under the No-Cut Rule.
    pub blocking: BlockingBreakdown,
    /// Symbols currently in blocking states.
    pub blocking_symbols: Vec<String>,
    /// Duplicate feature symbols detected in the manifest (must be empty for release).
    pub duplicate_symbols: Vec<String>,
    /// Release gate outcome (`total_entries > 0 && blocking == 0 && duplicate_symbols.is_empty() && upstream_pin_matches`).
    pub release_ready: bool,
}

/// Audits a [`FeatureManifest`] under the Four Promises and No-Cut Rule.
#[must_use]
pub fn audit_feature_manifest(manifest: &FeatureManifest) -> ManifestAuditReport {
    let mut verified_specialized_webgpu = 0usize;
    let mut verified_general_webgpu = 0usize;
    let mut verified_retained_js = 0usize;
    let mut verified_exact_backend = 0usize;
    let mut host_blocked = 0usize;
    let mut blocking = BlockingBreakdown::default();
    let mut blocking_symbols = Vec::new();
    let mut seen_symbols: BTreeSet<&str> = BTreeSet::new();
    let mut duplicate_symbols = Vec::new();

    for entry in &manifest.features {
        if !seen_symbols.insert(entry.symbol.as_str()) {
            duplicate_symbols.push(entry.symbol.clone());
        }
        match entry.status {
            FeatureStatus::Verified => match entry.route {
                FeatureRoute::Unresolved => {
                    blocking.unclassified += 1;
                    blocking_symbols.push(entry.symbol.clone());
                }
                FeatureRoute::SpecializedWebGpu => verified_specialized_webgpu += 1,
                FeatureRoute::GeneralWebGpu => verified_general_webgpu += 1,
                FeatureRoute::RetainedJs => verified_retained_js += 1,
                FeatureRoute::ExactBackend => verified_exact_backend += 1,
            },
            FeatureStatus::HostBlocked => host_blocked += 1,
            FeatureStatus::Unclassified => {
                blocking.unclassified += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
            FeatureStatus::Unimplemented => {
                blocking.unimplemented += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
            FeatureStatus::Untested => {
                blocking.untested += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
            FeatureStatus::KnownRegression => {
                blocking.known_regression += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
            FeatureStatus::Stub => {
                blocking.stub += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
            FeatureStatus::NoOpSubstitute => {
                blocking.no_op_substitute += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
            FeatureStatus::CandidateRefusalOnValidSource => {
                blocking.candidate_refusal_on_valid_source += 1;
                blocking_symbols.push(entry.symbol.clone());
            }
        }
    }

    let upstream_pin_matches = manifest.upstream_release == PINNED_UPSTREAM_RELEASE
        && manifest.upstream_commit == PINNED_UPSTREAM_COMMIT;
    let total_entries = manifest.features.len();
    let release_ready = total_entries > 0
        && blocking.total() == 0
        && duplicate_symbols.is_empty()
        && upstream_pin_matches;

    ManifestAuditReport {
        upstream_release: manifest.upstream_release.clone(),
        upstream_commit: manifest.upstream_commit.clone(),
        upstream_pin_matches,
        total_entries,
        verified_specialized_webgpu,
        verified_general_webgpu,
        verified_retained_js,
        verified_exact_backend,
        host_blocked,
        blocking,
        blocking_symbols,
        duplicate_symbols,
        release_ready,
    }
}

/// Metadata required before any speedup claim is allowed (AGENTS.md Honesty Rules).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BenchmarkClaim {
    /// Workload identifier.
    pub workload: String,
    /// Visual preset used during the benchmark run.
    pub visual_preset: VisualPresetMode,
    /// Route that executed the candidate workload.
    pub route: FeatureRoute,
    /// True when verified on a real hardware GPU adapter (`!isFallbackAdapter`).
    pub hardware_verified: bool,
    /// Total benchmark cells attempted (denominator).
    pub total_cells: usize,
    /// Failed candidate cells (NEVER excluded from denominator).
    pub failed_cells: usize,
    /// Paired speedup ratio (`median_ref / median_cand`).
    pub speedup_ratio_median: f64,
    /// Lower bound of 95% bootstrap confidence interval.
    pub ci95_low: f64,
    /// Upper bound of 95% bootstrap confidence interval.
    pub ci95_high: f64,
}

/// Specific honesty rule violation blocking a speedup claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HonestyViolation {
    /// Benchmark did not run in strict `parity` visual preset.
    NonParityVisualPreset(VisualPresetMode),
    /// ExactBackend or RetainedJs cannot claim new-renderer acceleration.
    RouteCannotClaimAcceleration(FeatureRoute),
    /// Fallback software adapter cannot substantiate hardware acceleration claims.
    NotHardwareVerified,
    /// Benchmark suite had zero cells.
    EmptyCellDenominator,
    /// One or more candidate cells failed (cannot be dropped from denominator).
    FailedCellsPresent {
        /// Number of failed cells.
        failed: usize,
        /// Total cell denominator.
        total: usize,
    },
    /// Benchmark workload label was empty or whitespace-only.
    EmptyWorkloadName,
    /// Speedup ratio or confidence interval was non-finite or malformed (`ci95_low > ci95_high`).
    MalformedConfidenceInterval,
}

impl fmt::Display for HonestyViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonParityVisualPreset(p) => {
                write!(
                    f,
                    "non-parity visual preset '{}' cannot claim parity speedup",
                    p.as_str()
                )
            }
            Self::RouteCannotClaimAcceleration(r) => {
                write!(
                    f,
                    "route '{}' cannot claim new-renderer acceleration",
                    r.name()
                )
            }
            Self::NotHardwareVerified => {
                write!(
                    f,
                    "hardware GPU verification required (fallback adapter rejected)"
                )
            }
            Self::EmptyCellDenominator => write!(f, "benchmark cell denominator is zero"),
            Self::FailedCellsPresent { failed, total } => {
                write!(
                    f,
                    "{failed}/{total} benchmark cells failed; speedup claim blocked"
                )
            }
            Self::EmptyWorkloadName => write!(f, "benchmark workload name cannot be empty"),
            Self::MalformedConfidenceInterval => {
                write!(f, "bootstrap 95% CI is non-finite or inverted")
            }
        }
    }
}

/// Validates a [`BenchmarkClaim`] against all AGENTS.md honesty gates.
pub fn validate_benchmark_claim(claim: &BenchmarkClaim) -> Result<(), HonestyViolation> {
    if claim.workload.trim().is_empty() {
        return Err(HonestyViolation::EmptyWorkloadName);
    }
    if !claim.visual_preset.is_parity() {
        return Err(HonestyViolation::NonParityVisualPreset(claim.visual_preset));
    }
    if matches!(
        claim.route,
        FeatureRoute::ExactBackend | FeatureRoute::RetainedJs | FeatureRoute::Unresolved
    ) {
        return Err(HonestyViolation::RouteCannotClaimAcceleration(claim.route));
    }
    if !claim.hardware_verified {
        return Err(HonestyViolation::NotHardwareVerified);
    }
    if claim.total_cells == 0 {
        return Err(HonestyViolation::EmptyCellDenominator);
    }
    if claim.failed_cells > 0 {
        return Err(HonestyViolation::FailedCellsPresent {
            failed: claim.failed_cells,
            total: claim.total_cells,
        });
    }
    if !claim.speedup_ratio_median.is_finite()
        || !claim.ci95_low.is_finite()
        || !claim.ci95_high.is_finite()
        || claim.speedup_ratio_median <= 0.0
        || claim.ci95_low <= 0.0
        || claim.ci95_low > claim.ci95_high
    {
        return Err(HonestyViolation::MalformedConfidenceInterval);
    }
    Ok(())
}
