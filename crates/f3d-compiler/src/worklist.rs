//! Bounded, deterministic worklist optimizer skeleton for `f3d-compiler`
//! (Plan §6.1, §4.1; Bead `63y.1`).
//!
//! Runs a fixed, ordered list of compiler passes to a fixpoint with a strict
//! iteration cap so pathological inputs report `FixpointStatus::CapReached`
//! deterministically rather than looping indefinitely. Uses a closed `CompilerPass`
//! enum — zero heap-allocated trait-object graphs in the hot path.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::ownership::OwnerMode;

use crate::ir::{EffectKind, ObjectShape, SemanticIr};
use crate::island_analysis::{IslandAnalysisReport, analyze_islands};
use crate::partial_eval::{PartialEvalReport, RuntimeEnvironment, analyze_partial_eval};
use crate::route::{RendererSiteDecision, classify_renderer_sites};

/// Ordered compiler passes supported by [`WorklistOptimizer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CompilerPass {
    /// Recognizes known Three.js object shapes and pinned addon fingerprints.
    ShapeRecognition,
    /// Propagates alias/escape flags conservatively across values and objects.
    AliasAnalysis,
    /// Classifies statement/function effects and updates conservative ownership.
    EffectAnalysis,
    /// Evaluates partial-evaluation environment taint and constant-folding legality.
    PartialEvalTaint,
    /// Answers Plan §4.3's five island admission questions for candidate loops/kernels.
    IslandAdmission,
    /// Classifies renderer construction sites irreversibly into new-backend vs exact-required.
    RouteClassification,
    /// Synthesizes minimal runtime invalidation guard descriptors for admitted islands.
    GuardSynthesis,
    /// Collects final codegen-ready island IDs after fixpoint convergence.
    CodegenPrep,
    /// Test-only pathological pass that always reports a change to verify the fixpoint cap.
    SyntheticNonConverging,
}

impl CompilerPass {
    /// Canonical lowercase pass name for structured logs `{pass, iteration, changed}`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::ShapeRecognition => "shape_recognition",
            Self::AliasAnalysis => "alias_analysis",
            Self::EffectAnalysis => "effect_analysis",
            Self::PartialEvalTaint => "partial_eval_taint",
            Self::IslandAdmission => "island_admission",
            Self::RouteClassification => "route_classification",
            Self::GuardSynthesis => "guard_synthesis",
            Self::CodegenPrep => "codegen_prep",
            Self::SyntheticNonConverging => "synthetic_non_converging",
        }
    }
}

/// Per-pass change log entry (`{pass, iteration, changed}`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassTraceEntry {
    /// Executed pass.
    pub pass: CompilerPass,
    /// 1-based worklist iteration index.
    pub iteration: u32,
    /// True if this pass mutated IR state or refined analysis outputs.
    pub changed: bool,
    /// Concise summary of work performed.
    pub detail: String,
}

/// Termination reason for [`WorklistOptimizer::run`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FixpointStatus {
    /// Full pass iteration produced zero changes.
    Converged {
        /// Total iterations executed before reaching fixpoint.
        iterations: u32,
    },
    /// Hit the configured `max_iterations` safety cap before full convergence.
    CapReached {
        /// Configured cap that halted execution cleanly.
        max_iterations: u32,
    },
}

/// Configuration for [`WorklistOptimizer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorklistConfig {
    /// Maximum number of full pass iterations before halting with [`FixpointStatus::CapReached`].
    pub max_iterations: u32,
    /// Deterministic ordered pass pipeline.
    pub passes: Vec<CompilerPass>,
    /// Runtime environment model for partial-evaluation taint checks.
    pub environment: RuntimeEnvironment,
}

impl Default for WorklistConfig {
    fn default() -> Self {
        Self {
            max_iterations: 8,
            passes: vec![
                CompilerPass::ShapeRecognition,
                CompilerPass::AliasAnalysis,
                CompilerPass::EffectAnalysis,
                CompilerPass::PartialEvalTaint,
                CompilerPass::IslandAdmission,
                CompilerPass::RouteClassification,
                CompilerPass::GuardSynthesis,
                CompilerPass::CodegenPrep,
            ],
            environment: RuntimeEnvironment::default(),
        }
    }
}

/// Complete deterministic output of a [`WorklistOptimizer`] run.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorklistOutcome {
    /// Updated Semantic IR.
    pub ir: SemanticIr,
    /// Convergence vs iteration-cap status.
    pub status: FixpointStatus,
    /// Ordered trace of `{pass, iteration, changed}` records.
    pub trace: Vec<PassTraceEntry>,
    /// Latest island admission analysis report.
    pub islands: IslandAnalysisReport,
    /// Latest partial-evaluation environment report.
    pub partial_eval: PartialEvalReport,
    /// Latest irreversible renderer construction-site route decisions.
    pub site_routes: Vec<RendererSiteDecision>,
    /// Synthesized guard descriptors for admitted islands.
    pub synthesized_guards: Vec<String>,
    /// Names of codegen-ready admitted islands.
    pub codegen_ready_islands: Vec<String>,
}

/// Deterministic bounded worklist optimizer over [`SemanticIr`].
#[derive(Clone, Debug)]
pub struct WorklistOptimizer {
    config: WorklistConfig,
}

impl Default for WorklistOptimizer {
    fn default() -> Self {
        Self::new(WorklistConfig::default())
    }
}

impl WorklistOptimizer {
    /// Constructs a worklist optimizer with the given bounded configuration.
    pub fn new(config: WorklistConfig) -> Self {
        Self { config }
    }

    /// Runs the configured ordered passes until fixpoint or `max_iterations`.
    pub fn run(&self, mut ir: SemanticIr) -> WorklistOutcome {
        let mut trace = Vec::new();
        let mut islands = IslandAnalysisReport::default();
        let mut partial_eval = PartialEvalReport::default();
        let mut site_routes: Vec<RendererSiteDecision> = Vec::new();
        let mut synthesized_guards: Vec<String> = Vec::new();
        let mut codegen_ready_islands: Vec<String> = Vec::new();

        let cap = self.config.max_iterations.max(1);
        let mut final_status = FixpointStatus::CapReached {
            max_iterations: cap,
        };

        for iteration in 1..=cap {
            let mut any_changed = false;

            for &pass in &self.config.passes {
                let (changed, detail) = match pass {
                    CompilerPass::ShapeRecognition => run_shape_recognition(&mut ir),
                    CompilerPass::AliasAnalysis => run_alias_analysis(&mut ir),
                    CompilerPass::EffectAnalysis => run_effect_analysis(&mut ir),
                    CompilerPass::PartialEvalTaint => {
                        let next = analyze_partial_eval(&ir, &self.config.environment);
                        let changed = next != partial_eval;
                        let detail = format!(
                            "folded={} kept_runtime={} branches_kept={}",
                            next.folded_count,
                            next.kept_runtime_count,
                            next.branch_decisions.len()
                        );
                        partial_eval = next;
                        (changed, detail)
                    }
                    CompilerPass::IslandAdmission => {
                        let next = analyze_islands(&mut ir);
                        let changed = next != islands;
                        let detail = format!(
                            "candidates={} admitted={} refused={}",
                            next.candidates.len(),
                            next.admitted_count,
                            next.refused_count
                        );
                        islands = next;
                        (changed, detail)
                    }
                    CompilerPass::RouteClassification => {
                        let next = classify_renderer_sites(&ir);
                        let changed = next != site_routes;
                        let detail = format!("sites_classified={}", next.len());
                        site_routes = next;
                        (changed, detail)
                    }
                    CompilerPass::GuardSynthesis => {
                        let mut next_guards = Vec::new();
                        for cand in &islands.candidates {
                            if cand.admitted {
                                for g in &cand.answers.invalidation_guards {
                                    if !next_guards.contains(g) {
                                        next_guards.push(g.clone());
                                    }
                                }
                            }
                        }
                        let changed = next_guards != synthesized_guards;
                        let detail = format!("guards={}", next_guards.len());
                        synthesized_guards = next_guards;
                        (changed, detail)
                    }
                    CompilerPass::CodegenPrep => {
                        let mut next_ready = Vec::new();
                        for cand in &islands.candidates {
                            if cand.admitted {
                                next_ready.push(cand.name.clone());
                            }
                        }
                        let changed = next_ready != codegen_ready_islands;
                        let detail = format!("codegen_ready={}", next_ready.len());
                        codegen_ready_islands = next_ready;
                        (changed, detail)
                    }
                    CompilerPass::SyntheticNonConverging => {
                        (true, String::from("synthetic oscillation for cap test"))
                    }
                };

                if changed {
                    any_changed = true;
                }
                trace.push(PassTraceEntry {
                    pass,
                    iteration,
                    changed,
                    detail,
                });
            }

            if !any_changed {
                final_status = FixpointStatus::Converged {
                    iterations: iteration,
                };
                break;
            }
        }

        WorklistOutcome {
            ir,
            status: final_status,
            trace,
            islands,
            partial_eval,
            site_routes,
            synthesized_guards,
            codegen_ready_islands,
        }
    }
}

fn run_shape_recognition(ir: &mut SemanticIr) -> (bool, String) {
    let mut updated = 0usize;
    for idx in 0..ir.objects.len() {
        let oid = crate::ir::ObjectId(idx as u32);
        if let Some(obj) = ir.objects.get_mut(oid) {
            if matches!(
                obj.shape,
                ObjectShape::Inspector | ObjectShape::UnknownRendererSubclass(_)
            ) && !obj.escaped
            {
                obj.escaped = true;
                obj.owner_mode = OwnerMode::Js;
                updated += 1;
            }
        }
    }
    (updated > 0, format!("shapes_normalized={updated}"))
}

fn run_alias_analysis(ir: &mut SemanticIr) -> (bool, String) {
    // Any object with a captured alias, replaced method, proxy wrapper, or escape
    // must conservatively revert to OwnerMode::Js.
    let mut forced_js = 0usize;
    for idx in 0..ir.objects.len() {
        let oid = crate::ir::ObjectId(idx as u32);
        if let Some(obj) = ir.objects.get_mut(oid) {
            let unsafe_for_wasm = obj.escaped
                || obj.has_captured_alias
                || obj.has_replaced_method
                || obj.is_proxy_wrapped
                || matches!(
                    obj.shape,
                    ObjectShape::Opaque | ObjectShape::UnknownRendererSubclass(_)
                );
            if unsafe_for_wasm && obj.owner_mode != OwnerMode::Js {
                obj.owner_mode = OwnerMode::Js;
                forced_js += 1;
            }
        }
    }
    (forced_js > 0, format!("forced_js_by_alias={forced_js}"))
}

fn run_effect_analysis(ir: &mut SemanticIr) -> (bool, String) {
    // Propagate prototype mutations / uncovered escape writes / proxy trap risks into object flags.
    let mut marked = 0usize;
    let mut has_global_proto_mutation = false;
    let mut escape_objs = Vec::new();
    let mut proxy_objs = Vec::new();

    for (_, eff) in ir.effects.iter() {
        match &eff.kind {
            EffectKind::PrototypeMutation { .. } => has_global_proto_mutation = true,
            EffectKind::UncoveredEscapeWrite { object, .. } => escape_objs.push(*object),
            EffectKind::ProxyTrapRisk { object } => proxy_objs.push(*object),
            _ => {}
        }
    }

    for oid in escape_objs {
        if let Some(obj) = ir.objects.get_mut(oid) {
            if !obj.escaped {
                obj.escaped = true;
                obj.owner_mode = OwnerMode::Js;
                marked += 1;
            }
        }
    }
    for oid in proxy_objs {
        if let Some(obj) = ir.objects.get_mut(oid) {
            if !obj.is_proxy_wrapped {
                obj.is_proxy_wrapped = true;
                obj.owner_mode = OwnerMode::Js;
                marked += 1;
            }
        }
    }
    if has_global_proto_mutation {
        for idx in 0..ir.objects.len() {
            let oid = crate::ir::ObjectId(idx as u32);
            if let Some(obj) = ir.objects.get_mut(oid) {
                if !obj.has_replaced_method
                    && matches!(
                        obj.shape,
                        ObjectShape::Object3D
                            | ObjectShape::Mesh
                            | ObjectShape::InstancedMesh
                            | ObjectShape::Light { .. }
                            | ObjectShape::WebGPURenderer
                            | ObjectShape::WebGLRenderer
                    )
                {
                    obj.has_replaced_method = true;
                    obj.owner_mode = OwnerMode::Js;
                    marked += 1;
                }
            }
        }
    }
    (marked > 0, format!("effects_propagated={marked}"))
}
