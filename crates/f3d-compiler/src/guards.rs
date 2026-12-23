//! Guard synthesis, safe deoptimization without double-execution, materialization
//! boundaries, dual emission, and calibrated cost model for `f3d-compiler`
//! (Plan §4.5, §4.8, §14.8; Bead `63y.4`).
//!
//! Every admitted island emits BOTH the specialized kernel and its conservative
//! JavaScript production path. Guards execute BEFORE the specialized kernel using
//! non-trapping identity checks (never invoking getters or Proxy traps). A guard
//! failure invalidates the plan segment, executes the conservative path for the
//! remaining operation without re-running already-performed side effects, and
//! schedules re-specialization off the hot path.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;

use crate::ir::{ExprKind, ObjectId, ObservationId, ObservationKind, SemanticIr, StmtKind};
use crate::island_analysis::{IslandCandidate, IslandKind};

/// Non-trapping runtime assumption check executed before a specialized kernel.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GuardKind {
    /// Checks `Object.getPrototypeOf(obj) === expectedProto` (no getter/Proxy trap).
    PrototypeIdentity,
    /// Checks own/prototype method identity (`Object.getOwnPropertyDescriptor` / prototype slot).
    MethodIdentity,
    /// Checks material identity and render-state key match.
    MaterialIdentityAndKey,
    /// Checks object-array reference identity and `.length` match.
    ArrayIdentityAndLength,
    /// Checks callback function identity (`onBeforeRender` / `onAfterRender`).
    CallbackIdentity,
    /// Checks pinned r186 addon fingerprint (`MarchingCubes`).
    PinnedAddonFingerprint,
}

/// Concrete synthesized guard check for an admitted island.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GuardCheck {
    /// Guard category.
    pub kind: GuardKind,
    /// Stable symbolic check identifier (e.g. `"guard:method-identity-updateMatrixWorld"`).
    pub id: String,
    /// Target object/symbol checked.
    pub target: String,
    /// True iff this guard uses descriptor/reference checks that never invoke getters or Proxy traps.
    pub non_trapping: bool,
    /// Source span associated with the guarded assumption.
    pub span: SourceSpan,
}

/// One boundary at which Wasm-packed state must be materialized back to public JS objects.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaterializationBoundary {
    /// Observation ID (if linked to an `IrObservation`).
    pub observation: Option<ObservationId>,
    /// Boundary kind.
    pub kind: ObservationKind,
    /// Human-readable boundary description.
    pub label: String,
    /// Estimated bytes published across the boundary per frame.
    pub estimated_bytes: usize,
    /// Source span.
    pub span: SourceSpan,
}

/// Complete materialization schedule preserving source object identities (`06.4` contract).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaterializationPlan {
    /// Ordered boundaries where public JS properties/arrays are synchronized.
    pub boundaries: Vec<MaterializationBoundary>,
    /// Objects whose source identity must remain preserved in place (no wrapper replacement).
    pub preserved_object_ids: Vec<ObjectId>,
    /// Total estimated bytes materialized per frame across all boundaries.
    pub total_materialized_bytes_per_frame: usize,
}

/// Safe deoptimization protocol attached to every dual-emitted island.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeoptPlan {
    /// Plan segment identifier invalidated on guard failure.
    pub plan_segment_id: String,
    /// True: guards always run BEFORE kernel commit and AFTER any prior side effects,
    /// so a guard failure NEVER re-executes prior side effects.
    pub no_double_execution_guaranteed: bool,
    /// True: re-specialization is queued on a background/idle Asupersync region, never
    /// blocking a synchronous frame operation (Plan §4.9).
    pub respecialize_off_hot_path: bool,
    /// Conservative production fallback identifier invoked on guard failure.
    pub conservative_path_label: String,
}

/// Device-calibrated cost-model constants derived from archived bridge/profile evidence.
///
/// Always produces **structural cost estimates**, never measured benchmark claims
/// (AGENTS.md Honesty Rule 8).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CostModelConstants {
    /// Named device/browser profile label.
    pub device_profile: String,
    /// Evidence artifact path calibrating these constants.
    pub calibration_source: String,
    /// Fixed Wasm transaction entry/exit overhead in microseconds.
    pub boundary_crossing_us: f64,
    /// Per-guard non-trapping identity check cost in microseconds.
    pub guard_check_us: f64,
    /// Host-to-Wasm packing throughput in bytes/microsecond.
    pub pack_bytes_per_us: f64,
    /// Wasm-to-JS materialization throughput in bytes/microsecond.
    pub unpack_bytes_per_us: f64,
    /// Estimated baseline JS loop cost per element in microseconds (from H1 `03.4` profile).
    pub js_loop_per_item_us: f64,
    /// Estimated specialized Wasm kernel cost per element in microseconds (from `03.5` bulk packet).
    pub wasm_kernel_per_item_us: f64,
    /// Minimum estimated JS/Wasm ratio required to admit an island above guard+facade overhead.
    pub min_savings_margin: f64,
}

impl CostModelConstants {
    /// Diagnostic constants calibrated from archived Apple M5 Ultra Chrome runs:
    /// - `evidence/03.4/H1_decomposition.md` (`H1-dynamic` `scene_prep` `11.875 ms / 4000 = 2.97 µs/item`)
    /// - `evidence/03.5/m5_bridge_summary.json` (`workload_b_bulk_packet` `0.305 ms / 4000 = 0.076 µs/item`,
    ///   `576,076 B / 305 µs ≈ 1,888 B/µs`).
    pub fn m5_diagnostic_calibrated() -> Self {
        Self {
            device_profile: String::from("macos-apple-m5-ultra-chrome-diagnostic"),
            calibration_source: String::from(
                "evidence/03.4/H1_decomposition.md + evidence/03.5/m5_bridge_summary.json",
            ),
            boundary_crossing_us: 12.0,
            guard_check_us: 0.15,
            pack_bytes_per_us: 1880.0,
            unpack_bytes_per_us: 1880.0,
            js_loop_per_item_us: 2.97,
            wasm_kernel_per_item_us: 0.076,
            min_savings_margin: 1.25,
        }
    }
}

impl Default for CostModelConstants {
    fn default() -> Self {
        Self::m5_diagnostic_calibrated()
    }
}

/// Structural inputs fed to the island cost model.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CostModelInputs {
    /// Estimated iteration/object count per invocation.
    pub estimated_item_count: usize,
    /// Number of runtime guard checks executed prior to kernel entry.
    pub guard_count: usize,
    /// Number of host-to-Wasm boundary crossings per invocation.
    pub crossing_count: usize,
    /// Bytes packed from JS into Wasm linear memory per invocation.
    pub pack_bytes: usize,
    /// Bytes unpacked/materialized from Wasm back to JS per invocation.
    pub unpack_bytes: usize,
    /// Number of materialization flushes per invocation.
    pub materialization_boundaries: usize,
}

/// Explicit structural cost decision (strictly distinguished from measured timings).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CostModelDecision {
    /// Always `true` — structural estimates must never be presented as measured benchmarks.
    pub structural_estimate_only: bool,
    /// Device profile used for constants.
    pub device_profile: String,
    /// Calibration artifact provenance.
    pub calibration_source: String,
    /// Input workload parameters.
    pub inputs: CostModelInputs,
    /// Estimated baseline JS execution cost (µs).
    pub estimated_js_us: f64,
    /// Estimated guard scan cost (µs).
    pub estimated_guard_us: f64,
    /// Estimated boundary crossing cost (µs).
    pub estimated_crossing_us: f64,
    /// Estimated pack + unpack/materialization facade cost (µs).
    pub estimated_facade_transfer_us: f64,
    /// Estimated inner Wasm kernel cost (µs).
    pub estimated_kernel_us: f64,
    /// Total estimated specialized path cost (`guard + crossing + transfer + kernel`) in µs.
    pub estimated_total_specialized_us: f64,
    /// Estimated structural ratio (`estimated_js_us / estimated_total_specialized_us`).
    pub estimated_structural_ratio: f64,
    /// True iff estimated savings exceed guard + facade overhead by `min_savings_margin`.
    pub admitted_by_cost: bool,
    /// Human-readable cost-model explanation.
    pub rationale: String,
}

/// Evaluates whether an island's structural benefit outweighs guard, crossing, and facade costs.
pub fn evaluate_island_cost(
    inputs: CostModelInputs,
    constants: &CostModelConstants,
) -> CostModelDecision {
    let items = inputs.estimated_item_count as f64;
    let estimated_js_us = items * constants.js_loop_per_item_us;
    let estimated_guard_us = (inputs.guard_count as f64) * constants.guard_check_us;
    let estimated_crossing_us =
        (inputs.crossing_count.max(1) as f64) * constants.boundary_crossing_us;
    let pack_us = (inputs.pack_bytes as f64) / constants.pack_bytes_per_us.max(1.0);
    let unpack_us = (inputs.unpack_bytes as f64) / constants.unpack_bytes_per_us.max(1.0);
    let estimated_facade_transfer_us = pack_us + unpack_us;
    let estimated_kernel_us = items * constants.wasm_kernel_per_item_us;
    let estimated_total_specialized_us = estimated_guard_us
        + estimated_crossing_us
        + estimated_facade_transfer_us
        + estimated_kernel_us;

    let ratio = if estimated_total_specialized_us > 0.0 {
        estimated_js_us / estimated_total_specialized_us
    } else {
        0.0
    };
    let admitted_by_cost = inputs.estimated_item_count > 0 && ratio >= constants.min_savings_margin;
    let rationale = if admitted_by_cost {
        format!(
            "structural estimate: JS {:.2} us vs specialized {:.2} us (guards {:.2} + crossing {:.2} + facade {:.2} + kernel {:.2}, est ratio {:.2}x >= {:.2}x margin; NOT a measured benchmark)",
            estimated_js_us,
            estimated_total_specialized_us,
            estimated_guard_us,
            estimated_crossing_us,
            estimated_facade_transfer_us,
            estimated_kernel_us,
            ratio,
            constants.min_savings_margin
        )
    } else {
        format!(
            "kept in JS by cost model: structural estimate JS {:.2} us vs specialized {:.2} us (guards {:.2} + crossing {:.2} + facade {:.2} + kernel {:.2}, est ratio {:.2}x < {:.2}x margin)",
            estimated_js_us,
            estimated_total_specialized_us,
            estimated_guard_us,
            estimated_crossing_us,
            estimated_facade_transfer_us,
            estimated_kernel_us,
            ratio,
            constants.min_savings_margin
        )
    };

    CostModelDecision {
        structural_estimate_only: true,
        device_profile: constants.device_profile.clone(),
        calibration_source: constants.calibration_source.clone(),
        inputs,
        estimated_js_us,
        estimated_guard_us,
        estimated_crossing_us,
        estimated_facade_transfer_us,
        estimated_kernel_us,
        estimated_total_specialized_us,
        estimated_structural_ratio: ratio,
        admitted_by_cost,
        rationale,
    }
}

/// Complete dual-emission guard, deopt, materialization, and cost plan for one island candidate.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DualEmissionPlan {
    /// Candidate island name.
    pub island_name: String,
    /// Kind of island.
    pub kind: IslandKind,
    /// Symbol name of the specialized Wasm kernel (if admitted by both semantics and cost).
    pub optimized_kernel_symbol: Option<String>,
    /// Conservative JavaScript fallback label (ALWAYS emitted for safe deopt).
    pub conservative_path_label: String,
    /// True for a lowerable update candidate admitted by both semantics and cost.
    pub emit_specialized: bool,
    /// Synthesized non-trapping runtime guards.
    pub guards: Vec<GuardCheck>,
    /// Materialization boundary schedule.
    pub materialization: MaterializationPlan,
    /// Safe deoptimization protocol.
    pub deopt: DeoptPlan,
    /// Calibrated structural cost-model decision.
    pub cost: CostModelDecision,
    /// Source span of the island.
    pub span: SourceSpan,
}

fn infer_loop_item_count(ir: &SemanticIr, candidate: &IslandCandidate) -> usize {
    if candidate.kind == IslandKind::KnownAddonKernel {
        // MarchingCubes default grid work equivalent (resolution 28 -> ~21,952 cells).
        return 4096;
    }
    let Some(fid) = candidate.function else {
        return 0;
    };
    let Some(func) = ir.functions.get(fid) else {
        return 0;
    };
    for &sid in &func.body {
        if let Some(stmt) = ir.stmts.get(sid) {
            if let StmtKind::ForRangeLoop { count_expr, .. } = &stmt.kind {
                if let Some(expr) = ir.exprs.get(*count_expr) {
                    if let ExprKind::ConstNumber(n) = expr.kind {
                        if n.is_finite() && n >= 0.0 {
                            return n as usize;
                        }
                    }
                }
                // Unknown dynamic upper bound defaults conservatively to small count unless proven large.
                return 64;
            }
        }
    }
    0
}

/// Synthesizes guards, materialization boundaries, deoptimization protocol, and calibrated
/// cost-model decision for one [`IslandCandidate`].
pub fn synthesize_guard_plan(
    ir: &SemanticIr,
    candidate: &IslandCandidate,
    constants: &CostModelConstants,
) -> DualEmissionPlan {
    let mut guards = Vec::new();
    for g in &candidate.answers.invalidation_guards {
        let (kind, target) = if g.contains("prototype") || g.contains("shape") {
            (
                GuardKind::PrototypeIdentity,
                String::from("Object3D.prototype"),
            )
        } else if g.contains("method") {
            (GuardKind::MethodIdentity, String::from("updateMatrixWorld"))
        } else if g.contains("array") || g.contains("membership") {
            (
                GuardKind::ArrayIdentityAndLength,
                String::from("islandObjects[]"),
            )
        } else if g.contains("callback") || g.contains("inspector") {
            (
                GuardKind::CallbackIdentity,
                String::from("onBeforeRender/Inspector"),
            )
        } else if g.contains("MarchingCubes") || g.contains("addon") {
            (
                GuardKind::PinnedAddonFingerprint,
                String::from("MarchingCubes.js@r186"),
            )
        } else {
            (
                GuardKind::MaterialIdentityAndKey,
                String::from("material.key"),
            )
        };
        guards.push(GuardCheck {
            kind,
            id: g.clone(),
            target,
            non_trapping: true,
            span: candidate.span.clone(),
        });
    }

    let item_count = infer_loop_item_count(ir, candidate);
    // Packed AffineRows = 48 bytes per object (12 f32s); MarchingCubes field/pos = 48 bytes/item estimate.
    let bytes_per_item = 48usize;
    let pack_bytes = item_count.saturating_mul(bytes_per_item);

    let mut boundaries = Vec::new();
    let mut total_materialized = 0usize;
    for obs in &candidate.answers.intermediate_readers {
        let est = match obs.kind {
            ObservationKind::RenderBoundary => 0, // GPU-consumed packed AffineRows directly
            ObservationKind::InspectorRead
            | ObservationKind::UserCallback
            | ObservationKind::DomOrExportRead
            | ObservationKind::CpuAttributeRead
            | ObservationKind::AudioListenerUpdate => pack_bytes,
        };
        total_materialized = total_materialized.saturating_add(est);
        boundaries.push(MaterializationBoundary {
            observation: Some(obs.observation),
            kind: obs.kind,
            label: obs.label.clone(),
            estimated_bytes: est,
            span: obs.span.clone(),
        });
    }

    let mut preserved_object_ids = Vec::new();
    for w in &candidate.answers.covered_writes {
        if !preserved_object_ids.contains(&w.object) {
            preserved_object_ids.push(w.object);
        }
    }

    let materialization = MaterializationPlan {
        boundaries,
        preserved_object_ids,
        total_materialized_bytes_per_frame: total_materialized,
    };

    let crossing_count = 1usize.saturating_add(
        materialization
            .boundaries
            .iter()
            .filter(|b| b.estimated_bytes > 0)
            .count(),
    );
    let cost = evaluate_island_cost(
        CostModelInputs {
            estimated_item_count: item_count,
            guard_count: guards.len(),
            crossing_count,
            pack_bytes,
            unpack_bytes: total_materialized,
            materialization_boundaries: materialization.boundaries.len(),
        },
        constants,
    );

    // An addon match carries neither its input buffers nor a publication
    // contract. Only the application's source-aware emitter can dispatch it.
    let emit_specialized = candidate.kind == IslandKind::UpdateLoop
        && candidate.admitted
        && cost.admitted_by_cost
        && crate::kernel_emit::lower_packed_loop(ir, candidate).is_some();
    let sanitized_name: String = candidate
        .name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let conservative_path_label = format!("f3d_conservative_{sanitized_name}");
    let optimized_kernel_symbol = if emit_specialized {
        Some(format!("f3d_kernel_{sanitized_name}"))
    } else {
        None
    };

    let deopt = DeoptPlan {
        plan_segment_id: format!("segment:{sanitized_name}"),
        no_double_execution_guaranteed: true,
        respecialize_off_hot_path: true,
        conservative_path_label: conservative_path_label.clone(),
    };

    DualEmissionPlan {
        island_name: candidate.name.clone(),
        kind: candidate.kind,
        optimized_kernel_symbol,
        conservative_path_label,
        emit_specialized,
        guards,
        materialization,
        deopt,
        cost,
        span: candidate.span.clone(),
    }
}

/// Deterministic runtime state model verifying Plan §4.5 guard-failure-without-double-execution,
/// runtime method-replacement deoptimization, and zero getter/Proxy trap probing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardRuntimeState {
    /// True while the specialized plan segment remains valid.
    pub plan_valid: bool,
    /// True once a guard failure scheduled off-hot-path re-specialization.
    pub respecialize_queued: bool,
    /// Count of pre-guard side effects executed (MUST equal total invocations — never doubled!).
    pub pre_side_effect_runs: u64,
    /// Count of specialized Wasm kernel invocations.
    pub specialized_kernel_runs: u64,
    /// Count of conservative JS path invocations.
    pub conservative_path_runs: u64,
    /// Count of guard check passes.
    pub guards_checked: u64,
    /// Count of guard failures / deopts triggered.
    pub deopt_count: u64,
    /// Count of getter or Proxy trap invocations during guards (MUST remain 0!).
    pub trap_invocations: u64,
}

impl Default for GuardRuntimeState {
    fn default() -> Self {
        Self {
            plan_valid: true,
            respecialize_queued: false,
            pre_side_effect_runs: 0,
            specialized_kernel_runs: 0,
            conservative_path_runs: 0,
            guards_checked: 0,
            deopt_count: 0,
            trap_invocations: 0,
        }
    }
}

/// Per-frame runtime assumption snapshot checked by non-trapping identity tokens.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RuntimeAssumptionSnapshot {
    /// Prototype identity token.
    pub prototype_token: u64,
    /// Method identity token (e.g. `Object3D.prototype.updateMatrixWorld`).
    pub method_token: u64,
    /// Material key token.
    pub material_token: u64,
    /// Object array identity & length token.
    pub array_token: u64,
    /// True if any target is wrapped in a Proxy/getter (must be caught via non-trapping metadata, 0 traps).
    pub non_trapping_proxy_detected: bool,
}

impl GuardRuntimeState {
    /// Executes one source operation consisting of:
    /// 1. `pre_side_effect` (runs unconditionally BEFORE the guard — NEVER re-run on guard failure!),
    /// 2. Non-trapping identity guards against `expected`,
    /// 3. Either the specialized kernel (if plan valid and all guards pass) OR the conservative JS path.
    ///
    /// Returns `true` if the specialized kernel ran, `false` if the conservative path ran.
    pub fn execute_operation(
        &mut self,
        expected: RuntimeAssumptionSnapshot,
        observed: RuntimeAssumptionSnapshot,
    ) -> bool {
        // Step 1: Prior side effect runs ONCE before the guarded region.
        self.pre_side_effect_runs += 1;

        if !self.plan_valid {
            // Already deoptimized: execute conservative path directly without re-running Step 1.
            self.conservative_path_runs += 1;
            return false;
        }

        // Step 2: Non-trapping guard evaluation (pure token comparisons; zero getter/Proxy calls).
        self.guards_checked += 1;
        let passed = !observed.non_trapping_proxy_detected
            && observed.prototype_token == expected.prototype_token
            && observed.method_token == expected.method_token
            && observed.material_token == expected.material_token
            && observed.array_token == expected.array_token;

        if passed {
            self.specialized_kernel_runs += 1;
            true
        } else {
            // Safe deoptimization: invalidate segment, queue off-hot-path respecialization,
            // run conservative path ONLY for the guarded region (Step 1 is NOT repeated!).
            self.plan_valid = false;
            self.respecialize_queued = true;
            self.deopt_count += 1;
            self.conservative_path_runs += 1;
            false
        }
    }
}
