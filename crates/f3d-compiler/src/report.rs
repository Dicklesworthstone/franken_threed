//! Versioned Build Report (`demo.f3d-report.json` + deterministic human text renderer)
//! supporting `f3d explain` and `f3d inspect` (Plan §3.5, §5.7, §13.5, §16.9; Bead `63y.9`).
//!
//! Enforces every honesty rule structurally:
//! - Separates SpecializedWebGpu, GeneralWebGpu, RetainedJs, and ExactBackend ownership.
//! - Separates functional gaps, host/source limitations, and optimization-only barriers
//!   with zero cross-category status conversion.
//! - Labels every cost-model figure as a **structural estimate** (`structural_estimate_only: true`).
//! - Keeps `measurements: None` until `f3d bench` attaches a real benchmark result; never
//!   emits a speedup claim before a benchmark runs.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;
use f3d_core::manifest::{FeatureRoute, PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE};

use crate::guards::{CostModelConstants, DualEmissionPlan, synthesize_guard_plan};
use crate::ir::IrSummary;
use crate::island_analysis::{IslandKind, IslandRefusalReason, ObjectOwnershipDecision};
use crate::kernel_emit::{GeneratedCodeSummary, emit_indexed_kernels};
use crate::partial_eval::PartialEvalReport;
use crate::route::{RendererSiteDecision, SiteRouteClass, SiteRouteReason, VisualPresetMode};
use crate::sync_contract::{SyncContractReport, verify_synchronous_island};
use crate::worklist::{FixpointStatus, PassTraceEntry, WorklistOutcome};

/// Stable schema version for emitted `.f3d-report.json` files.
pub const BUILD_REPORT_SCHEMA_VERSION: &str = "1.0.0";

/// Distinct barrier category (NEVER converted from one category into another).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BarrierCategory {
    /// Missing or failing functional implementation (blocking).
    FunctionalGap,
    /// Host capability or source-contract prerequisite (e.g. exact native GL context required).
    HostOrSourceLimitation,
    /// Optimization-only barrier: full functional compatibility works via conservative JS/GeneralWebGpu.
    OptimizationBarrier,
}

/// Structured barrier report record carrying exact span, reason, copy cost, and unlock hint.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BarrierReportEntry {
    /// Strict non-convertible category.
    pub category: BarrierCategory,
    /// Symbol, island, or site affected.
    pub target: String,
    /// Concrete static reason.
    pub reason: String,
    /// Exact source location.
    pub span: SourceSpan,
    /// Conservative scan/copy byte cost per frame when an escape forces copying (Plan §3.5).
    pub conservative_copy_bytes: Option<usize>,
    /// Actionable change that unlocks a fast path without weakening behavior.
    pub unlock_suggestion: String,
}

/// Report header capturing upstream pin, IR hash, module content hashes, and preset honesty.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReportHeader {
    /// Report schema version (`"1.0.0"`).
    pub schema_version: String,
    /// Pinned upstream Three.js release (`"r186"`).
    pub upstream_release: String,
    /// Pinned upstream Three.js source commit hash.
    pub upstream_commit: String,
    /// Application entry path.
    pub entry_path: String,
    /// Deterministic Semantic IR summary.
    pub ir_summary: IrSummary,
    /// Module `(id, content_hash)` table in deterministic sorted order.
    pub module_hashes: Vec<(String, String)>,
    /// Selected device profile for structural estimates.
    pub device_profile: String,
    /// Visual preset mode (`parity`, `studio`, `cinematic`).
    pub visual_preset: VisualPresetMode,
    /// Source inspection and code generation alone never qualify a benchmark.
    pub allow_parity_benchmark_claim: bool,
    /// False when the graph includes a code generation preview.
    pub analysis_only: bool,
}

/// Four-Promises ownership rollup keeping routes strictly separate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OwnershipSummary {
    /// Count of admitted islands targeting `SpecializedWebGpu`.
    pub specialized_webgpu_islands: usize,
    /// Count of renderer sites eligible for `GeneralWebGpu`.
    pub general_webgpu_sites: usize,
    /// Count of objects/control-flow islands retained in JS.
    pub retained_js_items: usize,
    /// Count of renderer sites irreversibly requiring `ExactBackend`.
    pub exact_backend_sites: usize,
    /// Per-object ownership decision table.
    pub object_table: Vec<ObjectOwnershipDecision>,
    /// Per-construction-site irreversible route decisions.
    pub renderer_sites: Vec<RendererSiteDecision>,
}

/// Strictly separated barrier lists (functional gaps vs host limitations vs optimization barriers).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BarriersSection {
    /// Always `true` — barriers are never reclassified across categories.
    pub status_conversion_forbidden: bool,
    /// Blocking functional gaps.
    pub functional_gaps: Vec<BarrierReportEntry>,
    /// Host or source-contract limitations (e.g. native GL context / `forceWebGL`).
    pub host_or_source_limitations: Vec<BarrierReportEntry>,
    /// Optimization-only barriers (app remains 100% functional via conservative JS/general route).
    pub optimization_barriers: Vec<BarrierReportEntry>,
}

/// Structural cost estimates section (explicitly NOT measured timings).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StructuralEstimatesSection {
    /// Always `true` — these are analytical structural estimates only.
    pub structural_estimate_only: bool,
    /// Device profile used.
    pub device_profile: String,
    /// Calibration provenance.
    pub calibration_source: String,
    /// Per-island dual-emission cost decisions.
    pub island_plans: Vec<DualEmissionPlan>,
    /// Per-island synchronous run-to-completion & cancellation latency bounds.
    pub sync_contracts: Vec<SyncContractReport>,
}

/// Placeholder for attached `f3d bench` measurements — `None` until an actual benchmark runs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AttachedMeasurementSummary {
    /// Batch label from `f3d bench analyze`.
    pub batch_label: String,
    /// Equal-weight stratum geomean ratio.
    pub geomean_ratio: f64,
    /// 95% CI lower bound.
    pub ci_low: f64,
    /// 95% CI upper bound.
    pub ci_high: f64,
}

/// Complete, versioned FrankenThreeD compiler build/inspect report (`demo.f3d-report.json`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BuildReport {
    /// Pin, hashes, preset, and profile header.
    pub header: ReportHeader,
    /// Worklist fixpoint termination status.
    pub fixpoint: FixpointStatus,
    /// Ordered worklist pass trace.
    pub pass_trace: Vec<PassTraceEntry>,
    /// Strictly separated Four-Promises ownership summary.
    pub ownership: OwnershipSummary,
    /// Strictly separated barrier diagnostics with spans, copy bytes, and unlock hints.
    pub barriers: BarriersSection,
    /// Partial-evaluation environment taint & counter-prologue summary.
    pub partial_eval: PartialEvalReport,
    /// Structural cost estimates (never mixed with measured timings).
    pub estimates: StructuralEstimatesSection,
    /// Generated kernel line counts & source map (`None` in analysis-only `f3d inspect` mode).
    pub generated_code: Option<GeneratedCodeSummary>,
    /// Attached benchmark measurements (`None` until `f3d bench` attaches real hardware results).
    pub measurements: Option<AttachedMeasurementSummary>,
    /// Explicit honesty notice when `measurements.is_none()`.
    pub measurement_status: String,
}

fn unlock_hint_for_refusal(reason: IslandRefusalReason) -> &'static str {
    match reason {
        IslandRefusalReason::CapturedAlias => {
            "Keep mutable properties and typed arrays inside the loop. The size of the aliased region is unknown."
        }
        IslandRefusalReason::EscapedObject => {
            "Keep the object private from unknown external plugins. The size of the escaped region is unknown."
        }
        IslandRefusalReason::ReplacedMethod => {
            "Avoid monkey-patching core Three.js methods like `updateMatrixWorld` on hot-loop objects."
        }
        IslandRefusalReason::ProxyWrappedObject => {
            "Pass ordinary Three.js objects instead of Proxy wrappers into the hot update loop."
        }
        IslandRefusalReason::DynamicEval => {
            "Remove `eval` / `new Function` from the animation loop module."
        }
        IslandRefusalReason::PrototypeMutation => {
            "Avoid mutating Three.js built-in prototypes (`Object3D.prototype.*`)."
        }
        IslandRefusalReason::ReflectiveAccess => {
            "Replace dynamic `Reflect.*` / computed property writes inside the loop with direct property updates."
        }
        IslandRefusalReason::UnknownCallback => {
            "Move unknown user callbacks outside the counted numeric loop so pure transform math can batch."
        }
        IslandRefusalReason::OpaqueOperation => {
            "Restrict hot-loop arithmetic to direct numeric updates on Three.js transform/attribute fields."
        }
        IslandRefusalReason::UnrecognizedAddonModification => {
            "Import the unmodified pinned r186 `three/addons/objects/MarchingCubes.js` to unlock the specialized addon kernel."
        }
        IslandRefusalReason::NonOrdinaryProperty => {
            "Use ordinary data properties instead of custom getter/setter accessors on hot-loop objects."
        }
        IslandRefusalReason::NoAdmissibleKernel => {
            "The function remains in JavaScript because no numeric or transform kernel was admitted."
        }
    }
}

fn unlock_hint_for_site_reason(reason: SiteRouteReason) -> (BarrierCategory, &'static str) {
    match reason {
        SiteRouteReason::ExplicitForceWebGL | SiteRouteReason::UnresolvedForceWebGL => (
            BarrierCategory::HostOrSourceLimitation,
            "Source selects WebGL via `forceWebGL` (or a runtime toggle); exact WebGL backend preserved from construction.",
        ),
        SiteRouteReason::NativeContextAccess
        | SiteRouteReason::UnresolvedContextAccess
        | SiteRouteReason::SyncReadbackContract
        | SiteRouteReason::NativeStateOrContextLossContract
        | SiteRouteReason::WebGlXrFallbackContract => (
            BarrierCategory::HostOrSourceLimitation,
            "Remove native WebGL handle / synchronous readback / XR-fallback contract if you want new-WebGPU backend eligibility.",
        ),
        SiteRouteReason::OpaqueGlEscape | SiteRouteReason::UnknownPluginEscape => (
            BarrierCategory::OptimizationBarrier,
            "Avoid passing the renderer or its canvas to opaque plugins that may read native GL state.",
        ),
        SiteRouteReason::UnknownRendererSubclass | SiteRouteReason::PrototypeMutationOnRenderer => {
            (
                BarrierCategory::HostOrSourceLimitation,
                "Use standard `WebGPURenderer` / `WebGLRenderer` without prototype mutation to unlock new-backend routing.",
            )
        }
        SiteRouteReason::ClosedNewBackendEligible => (
            BarrierCategory::OptimizationBarrier,
            "Site is already eligible for the new WebGPU backend.",
        ),
    }
}

/// Builds a complete, honest [`BuildReport`] from a converged [`WorklistOutcome`].
///
/// When `include_codegen == false` (the `f3d inspect` analysis-only path), `generated_code`
/// is `None`; when `true`, runs [`emit_application_kernels`] and includes line counts and
/// source-map entries. `measurements` is ALWAYS `None` until `f3d bench` attaches real data.
pub fn build_compiler_report(
    outcome: &WorklistOutcome,
    visual_preset: VisualPresetMode,
    constants: &CostModelConstants,
    include_codegen: bool,
    workspace_root_path: &str,
) -> BuildReport {
    let mut island_plans = Vec::with_capacity(outcome.islands.candidates.len());
    let mut sync_contracts = Vec::with_capacity(outcome.islands.candidates.len());
    let mut optimization_barriers = Vec::new();
    let mut host_or_source_limitations = Vec::new();

    for cand in &outcome.islands.candidates {
        let plan = synthesize_guard_plan(&outcome.ir, cand, constants);
        let sync_rep = verify_synchronous_island(
            &outcome.ir,
            cand,
            plan.cost.estimated_total_specialized_us,
            None,
        );
        if cand.admitted && cand.kind == IslandKind::KnownAddonKernel {
            optimization_barriers.push(BarrierReportEntry {
                category: BarrierCategory::OptimizationBarrier,
                target: cand.name.clone(),
                reason: String::from("Pinned addon recognized. The graph lacks live field buffers and publication bindings."),
                span: cand.span.clone(),
                conservative_copy_bytes: None,
                unlock_suggestion: String::from("Build the application with --specialize-numeric and check application.library_kernels.marchingCubes."),
            });
        } else if cand.admitted && !plan.cost.admitted_by_cost {
            optimization_barriers.push(BarrierReportEntry {
                category: BarrierCategory::OptimizationBarrier,
                target: cand.name.clone(),
                reason: plan.cost.rationale.clone(),
                span: cand.span.clone(),
                conservative_copy_bytes: None,
                unlock_suggestion: String::from(
                    "Small or frequently materialized island is cheaper in JS; batch more objects per call to amortize crossing cost.",
                ),
            });
        } else if cand.admitted && cand.kind == IslandKind::UpdateLoop && !plan.emit_specialized {
            optimization_barriers.push(BarrierReportEntry {
                category: BarrierCategory::OptimizationBarrier,
                target: cand.name.clone(),
                reason: String::from("The packed kernel cannot represent the complete loop. The original JavaScript retains all writes."),
                span: cand.span.clone(),
                conservative_copy_bytes: None,
                unlock_suggestion: String::from("Check the loop for operations outside the single-object position and rotation update."),
            });
        }
        for r in &cand.refusals {
            // A refusal alone says nothing about the byte extent of the storage.
            optimization_barriers.push(BarrierReportEntry {
                category: BarrierCategory::OptimizationBarrier,
                target: cand.name.clone(),
                reason: format!("{:?}: {}", r.reason, r.detail),
                span: r.span.clone(),
                conservative_copy_bytes: None,
                unlock_suggestion: String::from(unlock_hint_for_refusal(r.reason)),
            });
        }
        island_plans.push(plan);
        sync_contracts.push(sync_rep);
    }

    for site in &outcome.site_routes {
        if site.classification == SiteRouteClass::ExactRequired {
            for &r in &site.reasons {
                let (cat, hint) = unlock_hint_for_site_reason(r);
                let entry = BarrierReportEntry {
                    category: cat,
                    target: format!("{}@site[{}]", site.constructor_name, site.site.0),
                    reason: format!("{r:?}: {}", site.reasoning),
                    span: site.spans[0].clone(),
                    conservative_copy_bytes: None,
                    unlock_suggestion: String::from(hint),
                };
                match cat {
                    BarrierCategory::HostOrSourceLimitation => {
                        host_or_source_limitations.push(entry);
                    }
                    BarrierCategory::OptimizationBarrier => optimization_barriers.push(entry),
                    BarrierCategory::FunctionalGap => {}
                }
            }
        }
    }

    let generated_code = if include_codegen {
        let (emitted, checked) = emit_indexed_kernels(
            &outcome.ir,
            &outcome.islands.candidates,
            &island_plans,
            workspace_root_path,
        );
        let mut checks = checked.into_iter().zip(emitted.sync_reports).peekable();
        for (i, plan) in island_plans.iter_mut().enumerate() {
            if !plan.emit_specialized {
                continue;
            }
            let reason = if let Some((_, check)) = checks.next_if(|(index, _)| *index == i) {
                sync_contracts[i] = check;
                if sync_contracts[i].is_synchronous_valid {
                    continue;
                }
                String::from(
                    "Generated code failed the synchronous check. The original loop retains all writes.",
                )
            } else {
                String::from(
                    "No distinct packed kernel was emitted for this loop. The original JavaScript retains all writes.",
                )
            };
            plan.emit_specialized = false;
            plan.optimized_kernel_symbol = None;
            optimization_barriers.push(BarrierReportEntry {
                category: BarrierCategory::OptimizationBarrier,
                target: plan.island_name.clone(),
                reason,
                span: plan.span.clone(),
                conservative_copy_bytes: None,
                unlock_suggestion: String::from(
                    "Check synchronous diagnostics and generated kernel names.",
                ),
            });
        }
        Some(emitted.summary)
    } else {
        None
    };

    let general_webgpu_sites = outcome
        .site_routes
        .iter()
        .filter(|s| s.route == FeatureRoute::GeneralWebGpu)
        .count();
    let exact_backend_sites = outcome
        .site_routes
        .iter()
        .filter(|s| s.route == FeatureRoute::ExactBackend)
        .count();
    let retained_js_items = outcome
        .islands
        .ownership_table
        .iter()
        .filter(|o| o.mode == f3d_core::ownership::OwnerMode::Js)
        .count();

    let module_hashes: Vec<(String, String)> = outcome
        .ir
        .modules
        .as_slice()
        .iter()
        .map(|m| (m.id.clone(), m.content_hash.clone()))
        .collect();

    BuildReport {
        header: ReportHeader {
            schema_version: String::from(BUILD_REPORT_SCHEMA_VERSION),
            upstream_release: String::from(PINNED_UPSTREAM_RELEASE),
            upstream_commit: String::from(PINNED_UPSTREAM_COMMIT),
            entry_path: outcome.ir.entry_path.clone(),
            ir_summary: outcome.ir.summary(),
            module_hashes,
            device_profile: constants.device_profile.clone(),
            visual_preset,
            allow_parity_benchmark_claim: false,
            analysis_only: !include_codegen,
        },
        fixpoint: outcome.status,
        pass_trace: outcome.trace.clone(),
        ownership: OwnershipSummary {
            // These IR kernels update CPU state. No pass here emits a
            // specialized rendering workload for the WebGPU backend.
            specialized_webgpu_islands: 0,
            general_webgpu_sites,
            retained_js_items,
            exact_backend_sites,
            object_table: outcome.islands.ownership_table.clone(),
            renderer_sites: outcome.site_routes.clone(),
        },
        barriers: BarriersSection {
            status_conversion_forbidden: true,
            functional_gaps: Vec::new(),
            host_or_source_limitations,
            optimization_barriers,
        },
        partial_eval: outcome.partial_eval.clone(),
        estimates: StructuralEstimatesSection {
            structural_estimate_only: true,
            device_profile: constants.device_profile.clone(),
            calibration_source: constants.calibration_source.clone(),
            island_plans,
            sync_contracts,
        },
        generated_code,
        measurements: None,
        measurement_status: String::from(
            "NO MEASURED BENCHMARK ATTACHED (run `f3d bench analyze` on a reserved device; structural estimates above are NOT measured speedups)",
        ),
    }
}

impl BuildReport {
    /// Renders a deterministic, human-readable explanation suitable for `f3d explain` / `f3d inspect --format text`.
    pub fn render_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "FrankenThreeD Build Report v{} ({})\n",
            self.header.schema_version,
            if self.header.analysis_only {
                "analysis-only / f3d inspect"
            } else {
                "code generation preview"
            }
        ));
        out.push_str(&format!(
            "  Upstream pin : Three.js {} ({})\n",
            self.header.upstream_release, self.header.upstream_commit
        ));
        out.push_str(&format!("  Entry        : {}\n", self.header.entry_path));
        out.push_str(&format!("  IR summary   : {}\n", self.header.ir_summary));
        out.push_str(&format!(
            "  Preset       : {} (allow_parity_benchmark_claim={})\n",
            self.header.visual_preset.as_str(),
            self.header.allow_parity_benchmark_claim
        ));
        out.push_str(&format!("  Worklist     : {:?}\n", self.fixpoint));
        out.push_str("\nSource analysis and eligible routes (execution unobserved)\n");
        out.push_str(&format!(
            "  SpecializedWebGpu islands : {}\n\
             \x20 GeneralWebGpu sites       : {}\n\
             \x20 RetainedJs objects        : {}\n\
             \x20 ExactBackend sites        : {}\n",
            self.ownership.specialized_webgpu_islands,
            self.ownership.general_webgpu_sites,
            self.ownership.retained_js_items,
            self.ownership.exact_backend_sites
        ));
        for site in &self.ownership.renderer_sites {
            out.push_str(&format!(
                "  - site[{}] {} -> {:?} ({:?}) at {} reasons={:?}\n",
                site.site.0,
                site.constructor_name,
                site.classification,
                site.route,
                site.spans[0],
                site.reasons
            ));
        }

        out.push_str("\nBarriers (strictly separated; zero status conversion):\n");
        out.push_str(&format!(
            "  Functional gaps            : {}\n\
             \x20 Host/source limitations    : {}\n\
             \x20 Optimization-only barriers : {}\n",
            self.barriers.functional_gaps.len(),
            self.barriers.host_or_source_limitations.len(),
            self.barriers.optimization_barriers.len()
        ));
        for b in self
            .barriers
            .functional_gaps
            .iter()
            .chain(self.barriers.host_or_source_limitations.iter())
            .chain(self.barriers.optimization_barriers.iter())
        {
            let copy_note = match b.conservative_copy_bytes {
                Some(bytes) => format!(" [conservative_copy_bytes={bytes}]"),
                None => String::new(),
            };
            out.push_str(&format!(
                "  - [{:?}] {} at {}: {}{}\n      unlock: {}\n",
                b.category, b.target, b.span, b.reason, copy_note, b.unlock_suggestion
            ));
        }

        out.push_str(&format!(
            "\nStructural Cost Estimates (structural_estimate_only={}, profile={}):\n",
            self.estimates.structural_estimate_only, self.estimates.device_profile
        ));
        for (i, p) in self.estimates.island_plans.iter().enumerate() {
            out.push_str(&format!(
                "  - island '{}' emit_specialized={} guards={} materialized_bytes={} | {}\n",
                p.island_name,
                p.emit_specialized,
                p.guards.len(),
                p.materialization.total_materialized_bytes_per_frame,
                p.cost.rationale
            ));
            if let Some(sync) = self.estimates.sync_contracts.get(i) {
                for violation in &sync.violations {
                    out.push_str(&format!(
                        "      {} at {}\n",
                        violation.detail, violation.span
                    ));
                }
                if p.emit_specialized && sync.cancellation_bound.requires_long_kernel_disclosure {
                    out.push_str(&format!("      {}\n", sync.cancellation_bound.disclosure));
                }
            }
        }
        if let Some(ref generated) = self.generated_code {
            out.push_str(&format!(
                "\nGenerated Code Summary: islands={} rust_lines={} js_lines={} unsafe={} eval_or_fn={} source_map_entries={}\n",
                generated.islands.len(),
                generated.generated_rust_lines,
                generated.generated_js_lines,
                generated.contains_unsafe,
                generated.contains_eval_or_new_function,
                generated.source_map.len()
            ));
        }
        out.push_str(&format!("\nMeasurements: {}\n", self.measurement_status));
        out
    }
}
