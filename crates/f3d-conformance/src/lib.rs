//! `f3d-conformance`: Four-Promises manifest auditor, performance-honesty gate,
//! and cross-crate executable conformance suite spanning all workspace crates.
//!
//! Position in dependency direction: `public crate APIs <- f3d-conformance`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod honesty;
pub mod suite;

pub use honesty::{
    BenchmarkClaim, BlockingBreakdown, HonestyViolation, ManifestAuditReport,
    audit_feature_manifest, validate_benchmark_claim,
};
pub use suite::{ConformanceCheckResult, ConformanceSuiteReport, run_workspace_conformance_suite};
