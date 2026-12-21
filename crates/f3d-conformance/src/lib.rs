//! `f3d-conformance`: Four-Promises manifest auditor, performance-honesty gate,
//! and cross-crate executable conformance suite spanning all workspace crates.
//!
//! Position in dependency direction: `public crate APIs <- f3d-conformance`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(feature = "std")]
pub mod bench_stats;
pub mod honesty;
pub mod lanes;
pub mod suite;
pub mod upstream_verifier;
pub mod verify;

#[cfg(feature = "std")]
pub use bench_stats::{
    BenchAnalysisReport, BenchStatsError, CellAnalysis, CellMetricEvent, CellRunInput, CellVerdict,
    CompanionMetrics, DEFAULT_BOOTSTRAP_SAMPLES, DEFAULT_BOOTSTRAP_SEED, MAX_BOOTSTRAP_SAMPLES,
    PairedBenchDataset, PairedBlockInput, RunConfig, StratumAggregate, StratumVerdict,
    analyze_paired_dataset, render_markdown_report,
};
pub use honesty::{
    BenchmarkClaim, BlockingBreakdown, HonestyViolation, ManifestAuditReport,
    audit_feature_manifest, validate_benchmark_claim,
};
pub use lanes::{
    FamilyCoverageMatrix, FamilyCoverageRow, LaneCaseRecord, LaneContractViolation, LaneDefinition,
    LaneRunSummary, build_family_coverage_matrix, canonical_lane_definitions, evaluate_lane_run,
    render_family_matrix_text,
};
pub use suite::{ConformanceCheckResult, ConformanceSuiteReport, run_workspace_conformance_suite};
pub use upstream_verifier::{
    BLOCKING_STATUSES, CoverageFraction, DisaggregatedCoverageCounts, LaneEvidenceEntry,
    StatusTransition, UpstreamManifestFile, UpstreamManifestRecord, UpstreamPinMetadata,
    UpstreamRuleViolation, UpstreamVerifyInputs, UpstreamVerifyReport, apply_lane_evidence,
    is_blocking_status, render_upstream_verifier_text, verify_upstream_manifest,
};
pub use verify::{
    CausalEvent, DiffBounds, ExcludedRegion, FirstDivergence, ImplementationOwner, LifecycleStep,
    PROTOCOL_V1_MAX_CHANNEL_DIFF, PROTOCOL_V1_MAX_EDGE_MISMATCH_FRACTION,
    PROTOCOL_V1_MAX_EXCEEDING_FRACTION, PROTOCOL_V1_MAX_MEAN_ABS_DIFF, PixelMismatch, RgbaFrame,
    TraceDiffReport, TraceDivergence, VerifyCheckpointEvent, VerifyCheckpointInput, VerifyDataset,
    VerifyError, VerifyLane, VerifyOptions, VerifySummary, VerifyTolerances, VisualDiffMetrics,
    compare_causal_traces, compare_rgba_frames, render_verify_text, run_equivalence_verification,
};
