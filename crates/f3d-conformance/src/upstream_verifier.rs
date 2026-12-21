//! Manifest status updater & Plan §14.10 upstream release-verifier rules (`F3D-18a.5` / `zj1.5`).
//!
//! Operates directly over the generated `compatibility/three-r186.json` manifest
//! (one JSON data file inside existing tooling — never a service or dashboard).
//!
//! ## Core Honesty Guarantees (Plan §5.1, §5.15, §14.10; `AGENTS.md`)
//! - **Four Promises separation:** Passing a test via `retained_js` or `exact_backend`
//!   may update `functional_status`, NEVER `new_webgpu_status`.
//! - **Blocking states enforced:** `unclassified`, `unimplemented`, `untested`,
//!   `known_regression`, `stub`, `no_op_substitute`, and `candidate_refusal_on_valid_source`
//!   always fail release verification.
//! - **Five strictly separate coverage numbers:** Never averaged or collapsed into a single percentage.
//! - Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Blocking manifest status literals from Plan §5.15 / `AGENTS.md` No-Cut Rule.
pub const BLOCKING_STATUSES: [&str; 7] = [
    "unclassified",
    "unimplemented",
    "untested",
    "known_regression",
    "stub",
    "no_op_substitute",
    "candidate_refusal_on_valid_source",
];

/// Upstream pin metadata embedded in `compatibility/three-r186.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpstreamPinMetadata {
    /// Upstream npm package name (`three`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub package_name: String,
    /// Upstream package version (`0.186.0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub package_version: String,
    /// Human release label (`Three.js r186`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub release_name: String,
    /// Pinned source commit SHA-1 (`148ef33ecb6d2502ff796d4554abd1549c95d519`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub source_commit: String,
}

/// One symbol/feature record in `compatibility/three-r186.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpstreamManifestRecord {
    /// Canonical record ID (`<source_path>#<symbol>`).
    pub id: String,
    /// Exported symbol name.
    #[cfg_attr(feature = "serde", serde(default))]
    pub symbol: String,
    /// Symbol kind (`class`, `function`, `const`, etc.).
    #[cfg_attr(feature = "serde", serde(default))]
    pub kind: String,
    /// Plan §5.12 feature family hint.
    #[cfg_attr(feature = "serde", serde(default))]
    pub family_hint: String,
    /// Source file path inside pinned upstream Three.js.
    #[cfg_attr(feature = "serde", serde(default))]
    pub source_path: String,
    /// Package export aliases pointing to this symbol.
    #[cfg_attr(feature = "serde", serde(default))]
    pub export_aliases: Vec<String>,
    /// Implementation owner route (`unresolved`, `specialized_webgpu`, `general_webgpu`, `retained_js`, `exact_backend`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub owner_route: String,
    /// Functional compatibility status (`verified`, `host_blocked`, or one of `BLOCKING_STATUSES`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub functional_status: String,
    /// New WebGPU backend status (`verified`, `host_blocked`, `not_applicable`, or one of `BLOCKING_STATUSES`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub new_webgpu_status: String,
    /// Whether the symbol is intrinsically tied to an exact native backend (e.g. `WebGLRenderer`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub intrinsic_native_backend: bool,
    /// Host prerequisites required by both reference and candidate.
    #[cfg_attr(feature = "serde", serde(default))]
    pub host_prerequisites: Vec<String>,
    /// Implementation references.
    #[cfg_attr(feature = "serde", serde(default))]
    pub implementation_refs: Vec<String>,
    /// Behavioral/unit test references & evidence pointers.
    #[cfg_attr(feature = "serde", serde(default))]
    pub test_refs: Vec<String>,
}

/// Top-level manifest document matching `compatibility/three-r186.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpstreamManifestFile {
    /// Manifest schema version (`1.0.0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub schema_version: String,
    /// Upstream pin metadata.
    #[cfg_attr(feature = "serde", serde(default))]
    pub upstream: UpstreamPinMetadata,
    /// All tracked symbol/feature records (`3,647` in r186).
    #[cfg_attr(feature = "serde", serde(default))]
    pub records: Vec<UpstreamManifestRecord>,
}

/// One lane execution result joined into manifest records by [`apply_lane_evidence`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaneEvidenceEntry {
    /// Target manifest record ID (`<source_path>#<symbol>`).
    pub record_id: String,
    /// Execution lane (`functional`, `forced-new-backend`, `exact`).
    pub lane: String,
    /// Observed owner route (`specialized_webgpu`, `general_webgpu`, `retained_js`, `exact_backend`, `stub`, `no_op_substitute`).
    pub owner_route: String,
    /// True if the candidate passed on this lane.
    pub passed: bool,
    /// True if the candidate skipped this test.
    #[cfg_attr(feature = "serde", serde(default))]
    pub candidate_skipped: bool,
    /// True if pinned upstream also skipped this test for the same reason.
    #[cfg_attr(feature = "serde", serde(default))]
    pub upstream_skipped: bool,
    /// True if both reference and candidate lacked the same host prerequisite (`host_blocked`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub host_blocked_on_both: bool,
    /// True if the candidate refused a valid upstream source that reference accepted.
    #[cfg_attr(feature = "serde", serde(default))]
    pub candidate_refused_valid_source: bool,
    /// Evidence pointer (`<run_id>:<test_name>`).
    pub evidence_ref: String,
}

/// Recorded transition emitted when [`apply_lane_evidence`] updates a record (`evidence/18a.5/`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StatusTransition {
    /// Record ID updated.
    pub record_id: String,
    /// Field updated (`functional_status` or `new_webgpu_status`).
    pub field: String,
    /// Prior status.
    pub from: String,
    /// New status.
    pub to: String,
    /// Evidence pointer backing the transition.
    pub evidence_ref: String,
}

/// Rule violation detected by the updater or §14.10 release verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpstreamRuleViolation {
    /// Exact §14.10 rule name (`unmatched_source_or_export_path`, `blocking_status`,
    /// `candidate_refusal_on_valid_source`, `placeholder_or_noop_substitution`,
    /// `unexplained_extra_skip`, `incomplete_runtime_closure`, `known_functional_regression`,
    /// `retained_claimed_as_new_backend`).
    pub rule: String,
    /// Offending manifest record ID (or runtime closure item ID).
    pub record_id: String,
    /// Actionable human explanation.
    pub detail: String,
}

/// Optional auxiliary inputs for full §14.10 release verification.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpstreamVerifyInputs {
    /// Expected upstream source paths from the pinned census (checks for census drift when non-empty).
    #[cfg_attr(feature = "serde", serde(default))]
    pub expected_source_paths: Vec<String>,
    /// Lane evidence entries (checks for unexplained extra skips and regressions).
    #[cfg_attr(feature = "serde", serde(default))]
    pub lane_evidence: Vec<LaneEvidenceEntry>,
    /// Required runtime codecs/variants declared by reachable features.
    #[cfg_attr(feature = "serde", serde(default))]
    pub required_runtime_items: Vec<String>,
    /// Runtime codecs/variants actually included in the build closure report (`F3D-10.7`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub included_runtime_items: Vec<String>,
    /// Prior verified record IDs from the previous run (detects regressions if any ceased passing).
    #[cfg_attr(feature = "serde", serde(default))]
    pub previously_verified_ids: Vec<String>,
}

/// Single disaggregated numerator/denominator pair (never averaged across categories).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoverageFraction {
    /// Passing / covered count.
    pub covered: usize,
    /// Denominator count.
    pub total: usize,
}

/// Five strictly separate coverage metrics required by Plan §5.15 / `AGENTS.md` No-Cut Rule.
///
/// Never collapsed or averaged into a single percentage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DisaggregatedCoverageCounts {
    /// 1. Import / symbol closure (records with resolved non-blocking functional route).
    pub import_symbol_closure: CoverageFraction,
    /// 2. Validated behavior families (families where every member record is functionally verified).
    pub validated_behavior_families: CoverageFraction,
    /// 3. New-backend rendering coverage (non-intrinsic records verified on the new WebGPU backend).
    pub new_backend_rendering_coverage: CoverageFraction,
    /// 4. Exact-component integration (intrinsic native-backend records verified on exact backend).
    pub exact_component_integration: CoverageFraction,
    /// 5. Capable-host validation (records with host prerequisites verified on capable hosts, excluding `host_blocked`).
    pub capable_host_validation: CoverageFraction,
}

/// Complete report emitted by [`verify_upstream_manifest`] (`f3d verify-upstream`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpstreamVerifyReport {
    /// Upstream release label & commit checked.
    pub upstream_release: String,
    /// Upstream commit SHA-1 checked.
    pub upstream_commit: String,
    /// Total records inspected.
    pub total_records: usize,
    /// Five strictly separate coverage counts (never merged).
    pub coverage: DisaggregatedCoverageCounts,
    /// Count of violations per rule name.
    pub violations_by_rule: BTreeMap<String, usize>,
    /// Total rule violations across all §14.10 checks (`0` required to pass release gate).
    pub total_violations: usize,
    /// Bounded sample of concrete rule violations (full list when small; capped only in text preview).
    pub violations: Vec<UpstreamRuleViolation>,
    /// True strictly iff `total_violations == 0`.
    pub passed: bool,
}

/// Returns true if `status` is one of the 7 blocking Plan §5.15 statuses.
#[must_use]
pub fn is_blocking_status(status: &str) -> bool {
    BLOCKING_STATUSES.contains(&status) || status.is_empty()
}

/// Joins lane evidence onto `manifest.records`, recording exact transitions and enforcing
/// that `retained_js` / `exact_backend` passes can NEVER promote `new_webgpu_status` to `verified`.
pub fn apply_lane_evidence(
    manifest: &mut UpstreamManifestFile,
    evidence: &[LaneEvidenceEntry],
) -> (Vec<StatusTransition>, Vec<UpstreamRuleViolation>) {
    let mut index_by_id: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, rec) in manifest.records.iter().enumerate() {
        index_by_id.insert(rec.id.clone(), idx);
    }

    let mut transitions = Vec::new();
    let mut violations = Vec::new();

    for ev in evidence {
        let Some(&idx) = index_by_id.get(&ev.record_id) else {
            violations.push(UpstreamRuleViolation {
                rule: String::from("unmatched_source_or_export_path"),
                record_id: ev.record_id.clone(),
                detail: format!(
                    "lane evidence references unknown manifest record '{}'",
                    ev.record_id
                ),
            });
            continue;
        };
        let rec = &mut manifest.records[idx];
        if !ev.evidence_ref.is_empty() && !rec.test_refs.contains(&ev.evidence_ref) {
            rec.test_refs.push(ev.evidence_ref.clone());
        }

        // Stub / no-op owners are always blocking substitutions, never a pass.
        if ev.owner_route == "stub" || ev.owner_route == "no_op_substitute" {
            let prev = rec.functional_status.clone();
            rec.functional_status = ev.owner_route.clone();
            rec.owner_route = ev.owner_route.clone();
            transitions.push(StatusTransition {
                record_id: rec.id.clone(),
                field: String::from("functional_status"),
                from: prev,
                to: rec.functional_status.clone(),
                evidence_ref: ev.evidence_ref.clone(),
            });
            continue;
        }

        if ev.candidate_refused_valid_source {
            let (field, prev) = if ev.lane == "forced-new-backend" {
                let prev = rec.new_webgpu_status.clone();
                rec.new_webgpu_status = String::from("candidate_refusal_on_valid_source");
                ("new_webgpu_status", prev)
            } else {
                let prev = rec.functional_status.clone();
                rec.functional_status = String::from("candidate_refusal_on_valid_source");
                ("functional_status", prev)
            };
            transitions.push(StatusTransition {
                record_id: rec.id.clone(),
                field: String::from(field),
                from: prev,
                to: String::from("candidate_refusal_on_valid_source"),
                evidence_ref: ev.evidence_ref.clone(),
            });
            continue;
        }

        // Shared upstream+candidate skip neither proves pass nor proves regression; leave status intact.
        if ev.candidate_skipped && ev.upstream_skipped {
            continue;
        }

        let is_new_backend_owner =
            ev.owner_route == "specialized_webgpu" || ev.owner_route == "general_webgpu";

        if ev.lane == "forced-new-backend" {
            if ev.passed && !is_new_backend_owner {
                violations.push(UpstreamRuleViolation {
                    rule: String::from("retained_claimed_as_new_backend"),
                    record_id: rec.id.clone(),
                    detail: format!(
                        "refused to promote new_webgpu_status to 'verified' from non-new-backend owner '{}'",
                        ev.owner_route
                    ),
                });
                continue;
            }
            let next = if ev.host_blocked_on_both {
                "host_blocked"
            } else if ev.passed {
                "verified"
            } else if rec.new_webgpu_status == "verified" {
                "known_regression"
            } else {
                "unimplemented"
            };
            let prev = rec.new_webgpu_status.clone();
            if prev != next {
                rec.new_webgpu_status = String::from(next);
                transitions.push(StatusTransition {
                    record_id: rec.id.clone(),
                    field: String::from("new_webgpu_status"),
                    from: prev,
                    to: String::from(next),
                    evidence_ref: ev.evidence_ref.clone(),
                });
            }
            if ev.passed {
                rec.owner_route = ev.owner_route.clone();
            }
        } else {
            let next = if ev.host_blocked_on_both {
                "host_blocked"
            } else if ev.passed {
                "verified"
            } else if rec.functional_status == "verified" {
                "known_regression"
            } else {
                "untested"
            };
            let prev = rec.functional_status.clone();
            if prev != next {
                rec.functional_status = String::from(next);
                transitions.push(StatusTransition {
                    record_id: rec.id.clone(),
                    field: String::from("functional_status"),
                    from: prev,
                    to: String::from(next),
                    evidence_ref: ev.evidence_ref.clone(),
                });
            }
            if ev.passed && !ev.owner_route.is_empty() {
                rec.owner_route = ev.owner_route.clone();
            }
        }
    }

    (transitions, violations)
}

/// Evaluates all 7 Plan §14.10 release-verifier rules and computes the 5 disaggregated
/// coverage numbers over `manifest`.
#[must_use]
pub fn verify_upstream_manifest(
    manifest: &UpstreamManifestFile,
    inputs: &UpstreamVerifyInputs,
) -> UpstreamVerifyReport {
    let mut violations = Vec::new();
    let mut violations_by_rule: BTreeMap<String, usize> = BTreeMap::new();
    let mut push_v = |rule: &str, record_id: String, detail: String| {
        *violations_by_rule.entry(String::from(rule)).or_insert(0) += 1;
        violations.push(UpstreamRuleViolation {
            rule: String::from(rule),
            record_id,
            detail,
        });
    };

    // Rule 1: unmatched source/export paths against pinned census
    if !inputs.expected_source_paths.is_empty() {
        let present_paths: BTreeSet<&str> = manifest
            .records
            .iter()
            .map(|r| r.source_path.as_str())
            .collect();
        let expected_set: BTreeSet<&str> = inputs
            .expected_source_paths
            .iter()
            .map(String::as_str)
            .collect();
        for exp in &expected_set {
            if !present_paths.contains(exp) {
                push_v(
                    "unmatched_source_or_export_path",
                    String::from(*exp),
                    format!("pinned upstream source path '{exp}' is missing from manifest"),
                );
            }
        }
        for rec in &manifest.records {
            if !expected_set.contains(rec.source_path.as_str()) {
                push_v(
                    "unmatched_source_or_export_path",
                    rec.id.clone(),
                    format!(
                        "manifest record '{}' points to unknown source path '{}'",
                        rec.id, rec.source_path
                    ),
                );
            }
        }
    }

    let prev_verified: BTreeSet<&str> = inputs
        .previously_verified_ids
        .iter()
        .map(String::as_str)
        .collect();

    // Duplicate record ID guard
    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    for rec in &manifest.records {
        if !seen_ids.insert(rec.id.as_str()) {
            push_v(
                "unmatched_source_or_export_path",
                rec.id.clone(),
                format!("duplicate manifest record id '{}'", rec.id),
            );
        }
    }

    // Disaggregated tracking accumulators (5 strictly separate denominators)
    let mut import_covered = 0usize;
    let mut family_all_verified: BTreeMap<&str, bool> = BTreeMap::new();
    let mut new_backend_covered = 0usize;
    let mut new_backend_total = 0usize;
    let mut exact_covered = 0usize;
    let mut exact_total = 0usize;
    let mut host_covered = 0usize;
    let mut host_total = 0usize;

    for rec in &manifest.records {
        let fam = if rec.family_hint.is_empty() {
            "other"
        } else {
            rec.family_hint.as_str()
        };
        let fam_entry = family_all_verified.entry(fam).or_insert(true);

        // Rule 4: placeholder or no-op substitution
        if rec.functional_status == "stub"
            || rec.functional_status == "no_op_substitute"
            || rec.owner_route == "stub"
            || rec.owner_route == "no_op_substitute"
        {
            push_v(
                "placeholder_or_noop_substitution",
                rec.id.clone(),
                format!(
                    "record '{}' uses blocking placeholder/no-op substitution (status='{}', owner='{}')",
                    rec.id, rec.functional_status, rec.owner_route
                ),
            );
            *fam_entry = false;
        } else if rec.functional_status == "candidate_refusal_on_valid_source" {
            // Rule 3: candidate-specific refusal on valid upstream source
            push_v(
                "candidate_refusal_on_valid_source",
                rec.id.clone(),
                format!(
                    "record '{}' refused valid upstream source accepted by reference",
                    rec.id
                ),
            );
            *fam_entry = false;
        } else if rec.functional_status == "known_regression"
            || (prev_verified.contains(rec.id.as_str()) && rec.functional_status != "verified")
        {
            // Rule 7: known functional regression
            push_v(
                "known_functional_regression",
                rec.id.clone(),
                format!(
                    "previously verified record '{}' regressed to '{}'",
                    rec.id, rec.functional_status
                ),
            );
            *fam_entry = false;
        } else if is_blocking_status(&rec.functional_status) {
            // Rule 2: feature without implementation or behavioral test
            push_v(
                "blocking_status",
                rec.id.clone(),
                format!(
                    "record '{}' has blocking functional_status '{}'",
                    rec.id, rec.functional_status
                ),
            );
            *fam_entry = false;
        } else if rec.functional_status == "verified" && rec.test_refs.is_empty() {
            push_v(
                "blocking_status",
                rec.id.clone(),
                format!(
                    "record '{}' claims 'verified' with zero test_refs evidence pointers",
                    rec.id
                ),
            );
            *fam_entry = false;
        } else if rec.functional_status == "verified" {
            import_covered += 1;
        } else {
            // host_blocked is non-verified until validated on a capable host
            *fam_entry = false;
        }

        // Disaggregated #3 (new WebGPU backend) vs #4 (exact native backend)
        let has_evidence = !rec.test_refs.is_empty();
        if rec.intrinsic_native_backend {
            exact_total += 1;
            if rec.functional_status == "verified"
                && has_evidence
                && rec.owner_route == "exact_backend"
            {
                exact_covered += 1;
            }
        } else {
            new_backend_total += 1;
            if rec.new_webgpu_status == "stub" || rec.new_webgpu_status == "no_op_substitute" {
                push_v(
                    "placeholder_or_noop_substitution",
                    rec.id.clone(),
                    format!(
                        "record '{}' has blocking new_webgpu_status '{}'",
                        rec.id, rec.new_webgpu_status
                    ),
                );
                *fam_entry = false;
            } else if rec.new_webgpu_status == "candidate_refusal_on_valid_source" {
                push_v(
                    "candidate_refusal_on_valid_source",
                    rec.id.clone(),
                    format!(
                        "record '{}' refused valid upstream source on new WebGPU backend",
                        rec.id
                    ),
                );
                *fam_entry = false;
            } else if rec.new_webgpu_status == "known_regression" {
                push_v(
                    "known_functional_regression",
                    rec.id.clone(),
                    format!(
                        "record '{}' regressed on new WebGPU backend ('known_regression')",
                        rec.id
                    ),
                );
                *fam_entry = false;
            } else if rec.new_webgpu_status == "verified" {
                if !has_evidence {
                    push_v(
                        "blocking_status",
                        rec.id.clone(),
                        format!(
                            "record '{}' claims new_webgpu_status='verified' with zero test_refs",
                            rec.id
                        ),
                    );
                    *fam_entry = false;
                } else if rec.owner_route == "specialized_webgpu"
                    || rec.owner_route == "general_webgpu"
                {
                    new_backend_covered += 1;
                } else {
                    push_v(
                        "retained_claimed_as_new_backend",
                        rec.id.clone(),
                        format!(
                            "manifest claims new_webgpu_status='verified' while owner_route='{}'",
                            rec.owner_route
                        ),
                    );
                    *fam_entry = false;
                }
            }
        }

        // Disaggregated #5 (capable-host validation)
        if !rec.host_prerequisites.is_empty() {
            host_total += 1;
            if rec.functional_status == "verified" && has_evidence {
                host_covered += 1;
            }
        }
    }

    // Rule 5: unexplained extra candidate skips
    for ev in &inputs.lane_evidence {
        if ev.candidate_skipped && !ev.upstream_skipped {
            push_v(
                "unexplained_extra_skip",
                ev.record_id.clone(),
                format!(
                    "candidate skipped '{}' on lane '{}' without a matching upstream skip (evidence='{}')",
                    ev.record_id, ev.lane, ev.evidence_ref
                ),
            );
        }
    }

    // Rule 6: incomplete runtime codec/variant closure
    if !inputs.required_runtime_items.is_empty() {
        let included: BTreeSet<&str> = inputs
            .included_runtime_items
            .iter()
            .map(String::as_str)
            .collect();
        for req in &inputs.required_runtime_items {
            if !included.contains(req.as_str()) {
                push_v(
                    "incomplete_runtime_closure",
                    req.clone(),
                    format!(
                        "required runtime codec/variant '{req}' is missing from included runtime closure"
                    ),
                );
            }
        }
    }

    let validated_families = family_all_verified.values().filter(|&&v| v).count();
    let coverage = DisaggregatedCoverageCounts {
        import_symbol_closure: CoverageFraction {
            covered: import_covered,
            total: manifest.records.len(),
        },
        validated_behavior_families: CoverageFraction {
            covered: validated_families,
            total: family_all_verified.len(),
        },
        new_backend_rendering_coverage: CoverageFraction {
            covered: new_backend_covered,
            total: new_backend_total,
        },
        exact_component_integration: CoverageFraction {
            covered: exact_covered,
            total: exact_total,
        },
        capable_host_validation: CoverageFraction {
            covered: host_covered,
            total: host_total,
        },
    };

    let total_violations = violations.len();
    UpstreamVerifyReport {
        upstream_release: manifest.upstream.release_name.clone(),
        upstream_commit: manifest.upstream.source_commit.clone(),
        total_records: manifest.records.len(),
        coverage,
        violations_by_rule,
        total_violations,
        violations,
        passed: total_violations == 0,
    }
}

/// Renders the upstream verification report as deterministic human-readable text.
///
/// Prints all five disaggregated coverage counts strictly separately and NEVER emits
/// a merged overall percentage (Plan §5.15 / `AGENTS.md`).
#[must_use]
pub fn render_upstream_verifier_text(
    report: &UpstreamVerifyReport,
    max_listed_violations: usize,
) -> String {
    let c = &report.coverage;
    let mut out = format!(
        "f3d verify-upstream: {} ({})\nverdict={} total_records={} total_violations={}\n",
        report.upstream_release,
        report.upstream_commit,
        if report.passed { "PASS" } else { "BLOCKED" },
        report.total_records,
        report.total_violations
    );
    out.push_str("disaggregated_coverage (never averaged):\n");
    out.push_str(&format!(
        "  import_symbol_closure: {}/{}\n",
        c.import_symbol_closure.covered, c.import_symbol_closure.total
    ));
    out.push_str(&format!(
        "  validated_behavior_families: {}/{}\n",
        c.validated_behavior_families.covered, c.validated_behavior_families.total
    ));
    out.push_str(&format!(
        "  new_backend_rendering_coverage: {}/{}\n",
        c.new_backend_rendering_coverage.covered, c.new_backend_rendering_coverage.total
    ));
    out.push_str(&format!(
        "  exact_component_integration: {}/{}\n",
        c.exact_component_integration.covered, c.exact_component_integration.total
    ));
    out.push_str(&format!(
        "  capable_host_validation: {}/{}\n",
        c.capable_host_validation.covered, c.capable_host_validation.total
    ));
    if !report.violations_by_rule.is_empty() {
        out.push_str("violations_by_rule:\n");
        for (rule, count) in &report.violations_by_rule {
            out.push_str(&format!("  - {rule}: {count}\n"));
        }
    }
    let show = report.violations.len().min(max_listed_violations);
    for v in &report.violations[..show] {
        out.push_str(&format!("  * [{}] {}: {}\n", v.rule, v.record_id, v.detail));
    }
    if report.violations.len() > show {
        out.push_str(&format!(
            "  ... {} additional violation(s) omitted from text preview\n",
            report.violations.len() - show
        ));
    }
    out
}
