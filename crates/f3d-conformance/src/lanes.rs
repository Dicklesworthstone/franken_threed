//! Three production-route conformance lanes & 5-column non-substitutable family
//! coverage matrix (`F3D-18a.4`, Plan §14.1 / AGENTS.md "Three production-route lanes").
//!
//! Enforces strict lane separation:
//! - **Lane 1 (`Functional`)**: full compositional compatibility (new backend + retained + exact).
//! - **Lane 2 (`ForcedNewBackend`)**: retained renderer submission disabled via build-time
//!   flag or browser-global `__F3D_ROUTE_LANE`; exact-GL contract cases are excluded ONLY by
//!   explicit manifest declaration (never silent skipping); any retained draw fails immediately.
//! - **Lane 3 (`Exact`)**: exact native WebGL/WebGL2 backend integration requiring authentic
//!   native host GL verification (`expectNativeGL`) on every case.
//!
//! Per-family coverage matrix maintains FIVE strictly separate columns (`import_symbol`,
//! `behavior`, `new_backend_rendering`, `exact_integration`, `capable_host`) and refuses
//! cross-lane credit substitution or merged flattering percentages.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::manifest::FeatureRoute;
use f3d_gpu::ExecutionLane;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Static metadata defining one of the three production-route conformance lanes.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LaneDefinition {
    /// Lane enum identifier.
    pub lane: ExecutionLane,
    /// Canonical lane name (`functional`, `forced-new-backend`, `exact`).
    pub name: String,
    /// Browser-global value injected into `__F3D_ROUTE_LANE` before module evaluation.
    pub browser_global_value: String,
    /// Whether retained upstream renderer submissions are permitted in this lane.
    pub permits_retained_submission: bool,
    /// Whether authentic native GL context verification (`expectNativeGL`) is mandatory.
    pub requires_native_gl_verification: bool,
    /// Portable families covered by this lane (for Lane 2 disclosure).
    pub declared_portable_families: Vec<String>,
}

/// Returns the canonical three production-route lane definitions.
#[must_use]
pub fn canonical_lane_definitions(portable_families: Vec<String>) -> [LaneDefinition; 3] {
    [
        LaneDefinition {
            lane: ExecutionLane::Functional,
            name: String::from(ExecutionLane::Functional.as_str()),
            browser_global_value: String::from("functional"),
            permits_retained_submission: true,
            requires_native_gl_verification: false,
            declared_portable_families: portable_families.clone(),
        },
        LaneDefinition {
            lane: ExecutionLane::ForcedNewBackend,
            name: String::from(ExecutionLane::ForcedNewBackend.as_str()),
            browser_global_value: String::from("forced-new-backend"),
            permits_retained_submission: false,
            requires_native_gl_verification: false,
            declared_portable_families: portable_families,
        },
        LaneDefinition {
            lane: ExecutionLane::Exact,
            name: String::from(ExecutionLane::Exact.as_str()),
            browser_global_value: String::from("exact"),
            permits_retained_submission: false,
            requires_native_gl_verification: true,
            declared_portable_families: Vec::new(),
        },
    ]
}

/// Single test-case execution outcome produced inside one specific lane.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LaneCaseRecord {
    /// Stable test or manifest record ID.
    pub case_id: String,
    /// Upstream family (Plan §5.12 family matrix key, e.g. `materials`, `loaders`, `exact_gl`).
    pub family: String,
    /// Lane in which this case actually executed.
    pub lane: ExecutionLane,
    /// Observed implementation owner (`specialized_webgpu`, `general_webgpu`, `retained_js`, `exact_backend`).
    pub owner_route: String,
    /// Whether the underlying functional/pixel check passed.
    pub passed: bool,
    /// Number of retained renderer GPU submissions observed during this case (`F3D-07.6`).
    pub retained_submissions: u64,
    /// The runner installed the retained-submission refusal before executing Lane 2.
    #[cfg_attr(feature = "serde", serde(default))]
    pub retained_submission_disabled: bool,
    /// Number of new WebGPU backend GPU submissions observed during this case (`F3D-07.6`).
    pub new_backend_submissions: u64,
    /// Number of exact native backend submissions observed during this case.
    pub exact_backend_submissions: u64,
    /// `true` iff this case is explicitly declared in the manifest as an intrinsic exact-GL contract.
    pub declared_exact_gl_contract: bool,
    /// `true` iff `expectNativeGL(ctx)` passed against authentic realm intrinsics.
    pub native_gl_verified: bool,
    /// The native handle and synchronous observations were checked in the original realm.
    #[cfg_attr(feature = "serde", serde(default))]
    pub native_effects_verified: bool,
    /// `true` iff this case requires special host prerequisites and ran on a capable host.
    pub capable_host_verified: bool,
    /// `true` iff the case proved import/symbol availability.
    pub import_verified: bool,
    /// Optional stack trace captured if a forbidden submission occurred.
    pub offending_stack: Option<String>,
}

pub(crate) fn resolved_owner(owner: &str) -> bool {
    !matches!(
        FeatureRoute::from_census_str(owner),
        None | Some(FeatureRoute::Unresolved)
    )
}

/// Per-lane violation raised when a test violates its lane contract (no substitution allowed).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LaneContractViolation {
    /// Lane where the violation occurred.
    pub lane: ExecutionLane,
    /// Case ID that failed the lane rule.
    pub case_id: String,
    /// Deterministic rule code.
    pub rule: String,
    /// Human-readable detail (including offending call stack when available).
    pub detail: String,
}

/// Per-lane execution summary archived under `evidence/18a.4/` (never merged across lanes).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LaneRunSummary {
    /// Executed lane.
    pub lane: ExecutionLane,
    /// Total cases executed in this lane (excluding explicitly declared exact-GL exclusions in Lane 2).
    pub executed: usize,
    /// Cases passing BOTH functional checks and all lane contract assertions.
    pub passed: usize,
    /// Cases failing functional checks OR lane contract assertions.
    pub failed: usize,
    /// Exact-GL contract cases excluded from Lane 2 strictly by explicit manifest declaration.
    pub declared_exact_exclusions: usize,
    /// Count of observed owners across executed cases (`owner_route -> count`).
    pub owners: BTreeMap<String, usize>,
    /// All lane contract violations recorded.
    pub violations: Vec<LaneContractViolation>,
}

/// Evaluates all cases recorded for a single lane, enforcing Lane 2 (no retained submission)
/// and Lane 3 (authentic `expectNativeGL`) contracts.
#[must_use]
pub fn evaluate_lane_run(lane: ExecutionLane, cases: &[LaneCaseRecord]) -> LaneRunSummary {
    let mut executed = 0usize;
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut declared_exact_exclusions = 0usize;
    let mut owners: BTreeMap<String, usize> = BTreeMap::new();
    let mut violations = Vec::new();

    for c in cases {
        if c.lane != lane {
            violations.push(LaneContractViolation {
                lane,
                case_id: c.case_id.clone(),
                rule: String::from("cross_lane_substitution"),
                detail: format!(
                    "case '{}' executed in lane '{}' cannot be submitted to lane '{}'",
                    c.case_id,
                    c.lane.as_str(),
                    lane.as_str()
                ),
            });
            failed += 1;
            continue;
        }

        // Lane 2 excludes exact-GL contract cases ONLY by explicit manifest declaration.
        if lane == ExecutionLane::ForcedNewBackend && c.declared_exact_gl_contract {
            declared_exact_exclusions += 1;
            continue;
        }

        executed += 1;
        *owners.entry(c.owner_route.clone()).or_insert(0) += 1;

        let mut case_ok = c.passed;

        match lane {
            ExecutionLane::Functional => {
                if !resolved_owner(&c.owner_route) {
                    case_ok = false;
                    violations.push(LaneContractViolation {
                        lane,
                        case_id: c.case_id.clone(),
                        rule: String::from("missing_owner_route"),
                        detail: format!("case '{}' needs a resolved owner_route", c.case_id),
                    });
                }
            }
            ExecutionLane::ForcedNewBackend => {
                let is_new_owner =
                    c.owner_route == "specialized_webgpu" || c.owner_route == "general_webgpu";
                if !c.retained_submission_disabled
                    || c.retained_submissions > 0
                    || c.exact_backend_submissions > 0
                    || !is_new_owner
                {
                    case_ok = false;
                    let stack = c
                        .offending_stack
                        .as_deref()
                        .unwrap_or("<no stack recorded>");
                    violations.push(LaneContractViolation {
                        lane,
                        case_id: c.case_id.clone(),
                        rule: String::from("forced_lane_retained_submission"),
                        detail: format!(
                            "Lane 2 refused '{}': owner='{}', disabled={}, retained={}, exact={} (stack={stack})",
                            c.case_id, c.owner_route, c.retained_submission_disabled,
                            c.retained_submissions, c.exact_backend_submissions
                        ),
                    });
                } else if c.new_backend_submissions == 0 {
                    case_ok = false;
                    violations.push(LaneContractViolation {
                        lane,
                        case_id: c.case_id.clone(),
                        rule: String::from("forced_lane_zero_new_backend_submits"),
                        detail: format!(
                            "Lane 2 case '{}' recorded zero new-backend GPU submissions",
                            c.case_id
                        ),
                    });
                }
            }
            ExecutionLane::Exact => {
                if c.owner_route != "exact_backend"
                    || c.retained_submissions > 0
                    || c.new_backend_submissions > 0
                    || !c.declared_exact_gl_contract
                {
                    case_ok = false;
                    violations.push(LaneContractViolation {
                        lane,
                        case_id: c.case_id.clone(),
                        rule: String::from("exact_lane_wrong_owner"),
                        detail: format!(
                            "Lane 3 case '{}' expected owner='exact_backend', got '{}' (retained={})",
                            c.case_id, c.owner_route, c.retained_submissions
                        ),
                    });
                } else if !c.native_gl_verified
                    || !c.native_effects_verified
                    || c.exact_backend_submissions == 0
                {
                    case_ok = false;
                    violations.push(LaneContractViolation {
                        lane,
                        case_id: c.case_id.clone(),
                        rule: String::from("exact_lane_missing_native_gl_proof"),
                        detail: format!(
                            "Lane 3 case '{}' lacks a native GL context, exact submission, handle or synchronous effect",
                            c.case_id
                        ),
                    });
                }
            }
        }

        if case_ok {
            passed += 1;
        } else {
            failed += 1;
        }
    }

    LaneRunSummary {
        lane,
        executed,
        passed,
        failed,
        declared_exact_exclusions,
        owners,
        violations,
    }
}

/// Five strictly separated coverage columns for one Plan §5.12 family.
/// Columns are NEVER merged into a single average or percentage.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FamilyCoverageRow {
    /// Family name.
    pub family: String,
    /// Column 1: verified import/symbol availability (from Functional lane).
    pub import_symbol_passed: usize,
    /// Column 2: verified functional behavior (from Functional lane, incl. retained/exact).
    pub behavior_passed: usize,
    /// Column 3: verified new-WebGPU rendering (STRICTLY from ForcedNewBackend lane with new-backend owner).
    pub new_backend_rendering_passed: usize,
    /// Column 4: verified exact native integration (STRICTLY from Exact lane with `native_gl_verified`).
    pub exact_integration_passed: usize,
    /// Column 5: verified capable-host validation (explicit capable-host runs only).
    pub capable_host_passed: usize,
    /// Lanes that actually contributed verified coverage to this family.
    pub contributing_lanes: Vec<ExecutionLane>,
}

/// Aggregated 5-column per-family coverage matrix with explicit no-merge policy.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FamilyCoverageMatrix {
    /// Per-lane summaries kept separate.
    pub lane_summaries: Vec<LaneRunSummary>,
    /// Five-column rows keyed by family name.
    pub families: BTreeMap<String, FamilyCoverageRow>,
    /// Always `false`: enforces Plan §14.1 / No-Cut Rule forbidding merged coverage totals.
    pub merged_total_allowed: bool,
}

/// Builds the 5-column per-family coverage matrix from three separate lane runs.
///
/// Guarantees a family column can NEVER be credited by a lane that did not execute it:
/// - `import_symbol_passed` & `behavior_passed`: credited ONLY by passing `Functional` lane cases.
/// - `new_backend_rendering_passed`: credited ONLY by passing `ForcedNewBackend` lane cases
///   with `retained_submissions == 0`, `new_backend_submissions > 0`, and new-backend owner.
/// - `exact_integration_passed`: credited ONLY by passing `Exact` lane cases with
///   `owner_route == "exact_backend"` and `native_gl_verified == true`.
/// - `capable_host_passed`: credited ONLY by passing cases with `capable_host_verified == true`.
#[must_use]
pub fn build_family_coverage_matrix(
    functional_cases: &[LaneCaseRecord],
    forced_new_backend_cases: &[LaneCaseRecord],
    exact_cases: &[LaneCaseRecord],
) -> FamilyCoverageMatrix {
    let s_func = evaluate_lane_run(ExecutionLane::Functional, functional_cases);
    let s_forced = evaluate_lane_run(ExecutionLane::ForcedNewBackend, forced_new_backend_cases);
    let s_exact = evaluate_lane_run(ExecutionLane::Exact, exact_cases);

    let mut families: BTreeMap<String, FamilyCoverageRow> = BTreeMap::new();
    let mut lanes_by_family: BTreeMap<String, BTreeSet<ExecutionLane>> = BTreeMap::new();

    fn touch_family<'a>(
        families: &'a mut BTreeMap<String, FamilyCoverageRow>,
        lanes_by_family: &mut BTreeMap<String, BTreeSet<ExecutionLane>>,
        family: &str,
        lane: ExecutionLane,
    ) -> &'a mut FamilyCoverageRow {
        lanes_by_family
            .entry(String::from(family))
            .or_default()
            .insert(lane);
        families
            .entry(String::from(family))
            .or_insert_with(|| FamilyCoverageRow {
                family: String::from(family),
                ..Default::default()
            })
    }

    for c in functional_cases {
        if c.lane != ExecutionLane::Functional || !c.passed || !resolved_owner(&c.owner_route) {
            continue;
        }
        let row = touch_family(
            &mut families,
            &mut lanes_by_family,
            &c.family,
            ExecutionLane::Functional,
        );
        if c.import_verified {
            row.import_symbol_passed += 1;
        }
        row.behavior_passed += 1;
        if c.capable_host_verified {
            row.capable_host_passed += 1;
        }
    }

    for c in forced_new_backend_cases {
        if c.lane != ExecutionLane::ForcedNewBackend
            || c.declared_exact_gl_contract
            || !c.passed
            || !c.retained_submission_disabled
            || c.exact_backend_submissions > 0
            || c.retained_submissions > 0
            || c.new_backend_submissions == 0
            || !(c.owner_route == "specialized_webgpu" || c.owner_route == "general_webgpu")
        {
            continue;
        }
        let row = touch_family(
            &mut families,
            &mut lanes_by_family,
            &c.family,
            ExecutionLane::ForcedNewBackend,
        );
        row.new_backend_rendering_passed += 1;
        if c.capable_host_verified {
            row.capable_host_passed += 1;
        }
    }

    for c in exact_cases {
        if c.lane != ExecutionLane::Exact
            || !c.passed
            || c.owner_route != "exact_backend"
            || c.retained_submissions > 0
            || c.new_backend_submissions > 0
            || c.exact_backend_submissions == 0
            || !c.declared_exact_gl_contract
            || !c.native_gl_verified
            || !c.native_effects_verified
        {
            continue;
        }
        let row = touch_family(
            &mut families,
            &mut lanes_by_family,
            &c.family,
            ExecutionLane::Exact,
        );
        row.exact_integration_passed += 1;
        if c.capable_host_verified {
            row.capable_host_passed += 1;
        }
    }

    for (fam, row) in &mut families {
        if let Some(set) = lanes_by_family.get(fam) {
            // Deterministic canonical lane ordering: Functional, ForcedNewBackend, Exact
            for l in [
                ExecutionLane::Functional,
                ExecutionLane::ForcedNewBackend,
                ExecutionLane::Exact,
            ] {
                if set.contains(&l) {
                    row.contributing_lanes.push(l);
                }
            }
        }
    }

    FamilyCoverageMatrix {
        lane_summaries: alloc::vec![s_func, s_forced, s_exact],
        families,
        merged_total_allowed: false,
    }
}

/// Renders the 5-column per-family coverage matrix as deterministic plain text with
/// zero merged percentages.
#[must_use]
pub fn render_family_matrix_text(matrix: &FamilyCoverageMatrix) -> String {
    let mut lines = Vec::new();
    lines.push(String::from(
        "f3d-conformance 3-lane matrix (5 separate columns; no merged totals):",
    ));
    for s in &matrix.lane_summaries {
        lines.push(format!(
            "  lane={} executed={} passed={} failed={} declared_exact_exclusions={} violations={}",
            s.lane.as_str(),
            s.executed,
            s.passed,
            s.failed,
            s.declared_exact_exclusions,
            s.violations.len()
        ));
    }
    for (fam, row) in &matrix.families {
        lines.push(format!(
            "  family={fam} import={} behavior={} new_backend={} exact={} capable_host={}",
            row.import_symbol_passed,
            row.behavior_passed,
            row.new_backend_rendering_passed,
            row.exact_integration_passed,
            row.capable_host_passed
        ));
    }
    lines.join("\n")
}
