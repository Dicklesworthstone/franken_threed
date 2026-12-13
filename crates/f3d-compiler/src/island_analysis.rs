//! Semantic and effect analysis answering Plan §4.3's five island admission questions
//! (Bead `63y.2`).
//!
//! Pure islands obey a strict domain contract: ordinary guarded data properties,
//! admitted numeric/array types, statically known call targets, and covered
//! observation boundaries. Prototype changes, replaced methods, Proxy-wrapped objects,
//! `eval`, reflective access, unknown callbacks, and escaped aliases force JavaScript
//! ownership with structured refusal diagnostics carrying exact `SourceSpan`s.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;
use f3d_core::ownership::{Author, OwnerMode};

use crate::ir::{
    EffectKind, ExprId, ExprKind, FunctionId, LightKind, NumericOp, ObjectId, ObjectShape,
    ObservationId, ObservationKind, PropertyId, SemanticIr, StmtId, StmtKind,
};

const MAX_AST_WALK_DEPTH: usize = 64;

/// Classification of an analyzed island candidate.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IslandKind {
    /// Counted per-object transform/numeric update loop (e.g. H1's `animate()` loop).
    UpdateLoop,
    /// Pinned, unmodified Three.js addon kernel (e.g. H2's `MarchingCubes`).
    KnownAddonKernel,
    /// Control flow that remains JavaScript-owned (e.g. H2's material selector).
    JsOwnedControlFlow,
}

/// Record of an entity capable of mutating an IR object/property (Plan §4.3 Q1).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MutatorRecord {
    /// Target object handle.
    pub object: ObjectId,
    /// Target property handle, if property-scoped.
    pub property: Option<PropertyId>,
    /// Mutator description (`"island:update_loop"`, `"captured_alias"`, etc.).
    pub source: String,
    /// Exact source span of the mutation or alias.
    pub span: SourceSpan,
}

/// Record of a covered property write inside a candidate island.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PropertyWriteRecord {
    /// Target object.
    pub object: ObjectId,
    /// Target property.
    pub property: PropertyId,
    /// Property path string (e.g. `"rotation.x"`).
    pub property_path: String,
    /// True if this write crosses an `f32` GPU/attribute storage boundary.
    pub is_f32_boundary: bool,
    /// Exact source span of the write.
    pub span: SourceSpan,
}

/// Record of a covered property read inside a candidate island.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PropertyReadRecord {
    /// Source object.
    pub object: ObjectId,
    /// Source property.
    pub property: PropertyId,
    /// Property path string.
    pub property_path: String,
    /// Exact source span of the read.
    pub span: SourceSpan,
}

/// Summary of an intermediate observation boundary (Plan §4.3 Q2).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ObservationBoundarySummary {
    /// Arena ID of the observation record.
    pub observation: ObservationId,
    /// Boundary classification (render, callback, Inspector, etc.).
    pub kind: ObservationKind,
    /// Human-readable boundary label.
    pub label: String,
    /// Exact source span.
    pub span: SourceSpan,
}

/// Summary of numeric semantics required by an island (Plan §4.3 Q4, §5.4).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NumericSemanticsSummary {
    /// True if any operation requires `f3d-math::jsnum` lowering (`%`, bitwise, `Math.min/max/round`).
    pub needs_jsnum_lowering: bool,
    /// Distinct operators requiring `jsnum` lowering.
    pub jsnum_ops: Vec<NumericOp>,
    /// Count of writes crossing an `f32` attribute/uniform boundary.
    pub f32_storage_boundaries: usize,
    /// Distinct transcendental `Math.*` operators requiring browser differential verification.
    pub transcendental_ops: Vec<NumericOp>,
}

/// Explicit answers to all five island admission questions from Plan §4.3.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdmissionAnswers {
    /// Q1: Who can mutate each value, including aliases?
    pub mutators: Vec<MutatorRecord>,
    /// Q2: Who can read intermediate state, and when?
    pub intermediate_readers: Vec<ObservationBoundarySummary>,
    /// Q3a: Count of pure numeric operations inside the candidate.
    pub pure_ops_count: usize,
    /// Q3b: Covered property writes inside the candidate.
    pub covered_writes: Vec<PropertyWriteRecord>,
    /// Q3c: Covered property reads inside the candidate.
    pub covered_reads: Vec<PropertyReadRecord>,
    /// Q3d: Ordered effect/host barriers encountered.
    pub effect_barriers: Vec<String>,
    /// Q4: Required numeric semantics (`jsnum`, `f32` boundaries, transcendentals).
    pub numeric_semantics: NumericSemanticsSummary,
    /// Q5: Runtime invalidation guards required to preserve soundness.
    pub invalidation_guards: Vec<String>,
}

/// Structured reason why a candidate island was refused admission and kept JS-owned.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IslandRefusalReason {
    /// Mutable sub-object alias (e.g. `const p = obj.position`) captured outside island.
    CapturedAlias,
    /// Core Three.js method (e.g. `updateMatrixWorld`) replaced on object or prototype.
    ReplacedMethod,
    /// Target object is wrapped in a `Proxy` or accessor trap.
    ProxyWrappedObject,
    /// Function/module invokes `eval` or `new Function`.
    DynamicEval,
    /// Prototype mutation invalidates Three.js shape assumptions.
    PrototypeMutation,
    /// Reflective access (`Reflect.*`, `with`, dynamic computed property).
    ReflectiveAccess,
    /// Unknown user callback invoked inside the candidate region.
    UnknownCallback,
    /// Opaque JavaScript expression or statement outside the admitted subset.
    OpaqueOperation,
    /// Addon source does not match the pinned, unmodified r186 fingerprint.
    UnrecognizedAddonModification,
    /// Accessed property is not a proven ordinary data property.
    NonOrdinaryProperty,
    /// Target object escaped to unknown external code.
    EscapedObject,
    /// No covered numeric writes or known addon kernel found in the function.
    NoAdmissibleKernel,
}

/// Refusal diagnostic entry with exact source location.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IslandRefusal {
    /// Owning function, if any.
    pub function: Option<FunctionId>,
    /// Candidate name.
    pub name: String,
    /// Machine-readable refusal reason.
    pub reason: IslandRefusalReason,
    /// Human-readable explanation.
    pub detail: String,
    /// Exact source span of the disqualifying construct.
    pub span: SourceSpan,
}

/// Per-object ownership table entry (`{object, region, mode, reason, span}`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ObjectOwnershipDecision {
    /// Object arena handle.
    pub object: ObjectId,
    /// Object label.
    pub name: String,
    /// Affected object region (`"transforms"`, `"marching_cubes_field"`, `"whole_object"`).
    pub region: String,
    /// Selected conservative or accelerated ownership mode.
    pub mode: OwnerMode,
    /// Machine/human rationale for this ownership decision.
    pub reason: String,
    /// Source span of the object.
    pub span: SourceSpan,
}

/// Result of evaluating one island candidate against Plan §4.3's admission contract.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IslandCandidate {
    /// Function handle (`None` for module-level pinned addon imports).
    pub function: Option<FunctionId>,
    /// Candidate name (function name or `"addon:MarchingCubes"`).
    pub name: String,
    /// Island kind classification.
    pub kind: IslandKind,
    /// True iff all five admission questions succeeded with zero refusals.
    pub admitted: bool,
    /// Resulting ownership mode (`Wasm`/`Mirrored` if admitted, `Js` if refused or control flow).
    pub owner_mode: OwnerMode,
    /// Explicit answers to Plan §4.3's five questions.
    pub answers: AdmissionAnswers,
    /// Observation boundary handles covering this candidate.
    pub observation_boundaries: Vec<ObservationId>,
    /// Refusal diagnostics (empty iff `admitted == true`).
    pub refusals: Vec<IslandRefusal>,
    /// Source span of the candidate.
    pub span: SourceSpan,
}

/// Complete output of semantic/effect island admission analysis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IslandAnalysisReport {
    /// All evaluated island candidates in deterministic arena order.
    pub candidates: Vec<IslandCandidate>,
    /// Number of admitted candidates.
    pub admitted_count: usize,
    /// Number of refused / JS-owned candidates.
    pub refused_count: usize,
    /// Per-object ownership decision table (`{object, region, mode, reason, span}`).
    pub ownership_table: Vec<ObjectOwnershipDecision>,
}

fn is_known_three_call(target: &str) -> bool {
    matches!(
        target,
        "Object3D.updateMatrixWorld"
            | "Object3D.updateMatrix"
            | "Matrix4.compose"
            | "Matrix4.makeRotationFromEuler"
            | "Matrix4.multiply"
            | "Vector3.set"
            | "Euler.set"
            | "Quaternion.setFromEuler"
            | "InstancedMesh.setMatrixAt"
            | "renderer.render"
            | "MarchingCubes.reset"
            | "MarchingCubes.addBall"
            | "MarchingCubes.addPlaneX"
            | "MarchingCubes.addPlaneY"
            | "MarchingCubes.addPlaneZ"
            | "MarchingCubes.update"
    )
}

fn is_marching_cubes_call(target: &str) -> bool {
    target.starts_with("MarchingCubes.")
}

fn is_admissible_loop_shape(shape: &ObjectShape) -> bool {
    matches!(
        shape,
        ObjectShape::Object3D
            | ObjectShape::Group
            | ObjectShape::Mesh
            | ObjectShape::InstancedMesh
            | ObjectShape::Light { .. }
            | ObjectShape::BufferAttribute
            | ObjectShape::MarchingCubes {
                pinned_unmodified: true
            }
    )
}

fn push_unique<T: PartialEq>(list: &mut Vec<T>, item: T) {
    if !list.contains(&item) {
        list.push(item);
    }
}

struct WalkContext<'a> {
    ir: &'a SemanticIr,
    func_id: FunctionId,
    func_name: &'a str,
    in_loop: bool,
    has_loop: bool,
    has_branch: bool,
    has_addon_call: bool,
    touched_objects: Vec<ObjectId>,
    addon_objects: Vec<ObjectId>,
    answers: AdmissionAnswers,
    observation_boundaries: Vec<ObservationId>,
    refusals: Vec<IslandRefusal>,
}

impl<'a> WalkContext<'a> {
    fn record_refusal(&mut self, reason: IslandRefusalReason, detail: String, span: SourceSpan) {
        let already = self
            .refusals
            .iter()
            .any(|r| r.reason == reason && r.span == span && r.detail == detail);
        if !already {
            self.refusals.push(IslandRefusal {
                function: Some(self.func_id),
                name: String::from(self.func_name),
                reason,
                detail,
                span,
            });
        }
    }

    fn inspect_object_safety(&mut self, oid: ObjectId, span: &SourceSpan) {
        push_unique(&mut self.touched_objects, oid);
        let Some(obj) = self.ir.objects.get(oid) else {
            self.record_refusal(
                IslandRefusalReason::OpaqueOperation,
                format!("unresolved object handle obj[{}]", oid.0),
                span.clone(),
            );
            return;
        };
        if obj.has_captured_alias {
            self.answers.mutators.push(MutatorRecord {
                object: oid,
                property: None,
                source: String::from("captured_alias"),
                span: obj.span.clone(),
            });
            self.record_refusal(
                IslandRefusalReason::CapturedAlias,
                format!("object '{}' has a captured mutable alias", obj.name),
                obj.span.clone(),
            );
        }
        if obj.has_replaced_method {
            self.record_refusal(
                IslandRefusalReason::ReplacedMethod,
                format!("object '{}' has a replaced Three.js method", obj.name),
                obj.span.clone(),
            );
        }
        if obj.is_proxy_wrapped {
            self.record_refusal(
                IslandRefusalReason::ProxyWrappedObject,
                format!("object '{}' is Proxy-wrapped or accessor-trapped", obj.name),
                obj.span.clone(),
            );
        }
        if obj.escaped {
            self.record_refusal(
                IslandRefusalReason::EscapedObject,
                format!("object '{}' escaped to unknown code", obj.name),
                obj.span.clone(),
            );
        }
        match &obj.shape {
            ObjectShape::MarchingCubes {
                pinned_unmodified: false,
            } => {
                self.record_refusal(
                    IslandRefusalReason::UnrecognizedAddonModification,
                    format!(
                        "addon '{}' does not match pinned unmodified r186 MarchingCubes",
                        obj.name
                    ),
                    obj.span.clone(),
                );
            }
            ObjectShape::Opaque | ObjectShape::UnknownRendererSubclass(_) => {
                self.record_refusal(
                    IslandRefusalReason::OpaqueOperation,
                    format!("object '{}' has non-admissible shape '{}'", obj.name, obj.shape.label()),
                    span.clone(),
                );
            }
            _ => {}
        }
    }

    fn record_numeric_op(&mut self, op: NumericOp) {
        self.answers.pure_ops_count += 1;
        if op.requires_jsnum_lowering() {
            self.answers.numeric_semantics.needs_jsnum_lowering = true;
            push_unique(&mut self.answers.numeric_semantics.jsnum_ops, op);
        }
        if op.is_transcendental() {
            push_unique(&mut self.answers.numeric_semantics.transcendental_ops, op);
        }
    }

    fn walk_expr(&mut self, eid: ExprId, depth: usize) {
        if depth >= MAX_AST_WALK_DEPTH {
            return;
        }
        let Some(expr) = self.ir.exprs.get(eid) else {
            return;
        };
        let span = expr.span.clone();
        match &expr.kind {
            ExprKind::ConstNumber(_) | ExprKind::ConstBool(_) | ExprKind::ConstString(_) => {}
            ExprKind::LocalRef(vid) => {
                if let Some(val) = self.ir.values.get(*vid) {
                    if let Some(oid) = val.aliases_object {
                        if self.in_loop {
                            self.inspect_object_safety(oid, &span);
                        }
                    }
                }
            }
            ExprKind::PropertyRead { object, property } => {
                self.inspect_object_safety(*object, &span);
                if let Some(prop) = self.ir.properties.get(*property) {
                    if !prop.is_ordinary_data_property {
                        self.record_refusal(
                            IslandRefusalReason::NonOrdinaryProperty,
                            format!("property '{}' is not an ordinary data property", prop.path),
                            prop.span.clone(),
                        );
                    } else {
                        self.answers.covered_reads.push(PropertyReadRecord {
                            object: *object,
                            property: *property,
                            property_path: prop.path.clone(),
                            span: span.clone(),
                        });
                    }
                }
            }
            ExprKind::UnaryNeg(inner) => {
                self.answers.pure_ops_count += 1;
                self.walk_expr(*inner, depth + 1);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                self.record_numeric_op(*op);
                self.walk_expr(*lhs, depth + 1);
                self.walk_expr(*rhs, depth + 1);
            }
            ExprKind::UnaryMath { op, arg } => {
                self.record_numeric_op(*op);
                self.walk_expr(*arg, depth + 1);
            }
            ExprKind::UnboundRead { .. } | ExprKind::ConstructThree { .. } => {}
            ExprKind::CallKnown { target, args } => {
                if self.in_loop && !is_known_three_call(target) {
                    self.record_refusal(
                        IslandRefusalReason::UnknownCallback,
                        format!("unknown call '{target}' inside candidate loop"),
                        span,
                    );
                }
                for &a in args {
                    self.walk_expr(a, depth + 1);
                }
            }
            ExprKind::Opaque { description } => {
                if self.in_loop {
                    self.record_refusal(
                        IslandRefusalReason::OpaqueOperation,
                        format!("opaque expression '{description}' inside candidate loop"),
                        span,
                    );
                }
            }
        }
    }

    fn walk_stmt(&mut self, sid: StmtId, depth: usize) {
        if depth >= MAX_AST_WALK_DEPTH {
            return;
        }
        let Some(stmt) = self.ir.stmts.get(sid) else {
            return;
        };
        let span = stmt.span.clone();
        match &stmt.kind {
            StmtKind::AssignLocal { expr, .. } => {
                self.walk_expr(*expr, depth + 1);
            }
            StmtKind::PropertyWrite {
                object,
                property,
                expr,
            } => {
                self.inspect_object_safety(*object, &span);
                self.walk_expr(*expr, depth + 1);
                if let Some(prop) = self.ir.properties.get(*property) {
                    if !prop.is_ordinary_data_property {
                        self.record_refusal(
                            IslandRefusalReason::NonOrdinaryProperty,
                            format!("property '{}' is not an ordinary data property", prop.path),
                            prop.span.clone(),
                        );
                    } else {
                        if prop.is_f32_boundary {
                            self.answers.numeric_semantics.f32_storage_boundaries += 1;
                        }
                        self.answers.mutators.push(MutatorRecord {
                            object: *object,
                            property: Some(*property),
                            source: format!("island:{}", self.func_name),
                            span: span.clone(),
                        });
                        self.answers.covered_writes.push(PropertyWriteRecord {
                            object: *object,
                            property: *property,
                            property_path: prop.path.clone(),
                            is_f32_boundary: prop.is_f32_boundary,
                            span,
                        });
                    }
                }
            }
            StmtKind::ForRangeLoop {
                count_expr, body, ..
            } => {
                self.has_loop = true;
                self.walk_expr(*count_expr, depth + 1);
                let prev = self.in_loop;
                self.in_loop = true;
                for &child in body {
                    self.walk_stmt(child, depth + 1);
                }
                self.in_loop = prev;
            }
            StmtKind::Branch {
                condition,
                then_body,
                else_body,
            } => {
                self.has_branch = true;
                self.walk_expr(*condition, depth + 1);
                for &child in then_body {
                    self.walk_stmt(child, depth + 1);
                }
                for &child in else_body {
                    self.walk_stmt(child, depth + 1);
                }
            }
            StmtKind::CallKnown {
                target,
                receiver,
                args,
            } => {
                if is_marching_cubes_call(target) {
                    self.has_addon_call = true;
                    if let Some(oid) = receiver {
                        push_unique(&mut self.addon_objects, *oid);
                        self.inspect_object_safety(*oid, &span);
                    }
                } else if !is_known_three_call(target) {
                    if self.in_loop {
                        self.record_refusal(
                            IslandRefusalReason::UnknownCallback,
                            format!("unknown callback '{target}' inside update loop"),
                            span.clone(),
                        );
                    } else {
                        push_unique(
                            &mut self.answers.effect_barriers,
                            format!("call:{target}"),
                        );
                    }
                } else {
                    if let Some(oid) = receiver {
                        self.inspect_object_safety(*oid, &span);
                    }
                    push_unique(
                        &mut self.answers.effect_barriers,
                        format!("known_call:{target}"),
                    );
                }
                for &a in args {
                    self.walk_expr(a, depth + 1);
                }
            }
            StmtKind::Observe { observation } => {
                push_unique(&mut self.observation_boundaries, *observation);
                if let Some(obs) = self.ir.observations.get(*observation) {
                    self.answers
                        .intermediate_readers
                        .push(ObservationBoundarySummary {
                            observation: *observation,
                            kind: obs.kind,
                            label: obs.label.clone(),
                            span: obs.span.clone(),
                        });
                }
            }
            StmtKind::Opaque { description } => {
                if self.in_loop {
                    self.record_refusal(
                        IslandRefusalReason::OpaqueOperation,
                        format!("opaque statement '{description}' inside update loop"),
                        span,
                    );
                } else {
                    push_unique(
                        &mut self.answers.effect_barriers,
                        format!("opaque:{description}"),
                    );
                }
            }
        }
    }
}

/// Runs Plan §4.3 semantic and effect analysis across all functions and pinned addon
/// objects in `ir`, updating conservative vs accelerated object ownership modes.
///
/// Idempotent across repeated calls inside [`crate::worklist::WorklistOptimizer`].
pub fn analyze_islands(ir: &mut SemanticIr) -> IslandAnalysisReport {
    let mut candidates = Vec::new();
    let mut admitted_objects: Vec<(ObjectId, OwnerMode, String)> = Vec::new();
    let mut covered_addon_objects: Vec<ObjectId> = Vec::new();

    // Global prototype mutations detected at module scope invalidate shape assumptions everywhere.
    let global_proto_mutations: Vec<(String, SourceSpan)> = ir
        .effects
        .iter()
        .filter_map(|(_, eff)| match &eff.kind {
            EffectKind::PrototypeMutation { target } => Some((target.clone(), eff.span.clone())),
            _ => None,
        })
        .collect();

    let func_count = ir.functions.len();
    for idx in 0..func_count {
        let fid = FunctionId(idx as u32);
        let Some(func) = ir.functions.get(fid) else {
            continue;
        };
        let func_name = func.name.clone();
        let func_span = func.span.clone();
        let body_stmts = func.body.clone();
        let func_effects = func.effects.clone();
        let func_observations = func.observations.clone();

        let mut ctx = WalkContext {
            ir,
            func_id: fid,
            func_name: &func_name,
            in_loop: false,
            has_loop: false,
            has_branch: false,
            has_addon_call: false,
            touched_objects: Vec::new(),
            addon_objects: Vec::new(),
            answers: AdmissionAnswers::default(),
            observation_boundaries: Vec::new(),
            refusals: Vec::new(),
        };

        for &sid in &body_stmts {
            ctx.walk_stmt(sid, 0);
        }

        // Attach function-level observation boundaries (render, callbacks, Inspector reads).
        for &obs_id in &func_observations {
            if !ctx.observation_boundaries.contains(&obs_id) {
                ctx.observation_boundaries.push(obs_id);
                if let Some(obs) = ir.observations.get(obs_id) {
                    ctx.answers
                        .intermediate_readers
                        .push(ObservationBoundarySummary {
                            observation: obs_id,
                            kind: obs.kind,
                            label: obs.label.clone(),
                            span: obs.span.clone(),
                        });
                }
            }
        }

        // Inspect function-level effects (both `func.effects` and any `ir.effects` entries
        // referencing this function directly so spans are never dropped).
        let mut all_func_effects = func_effects;
        for (eid, eff) in ir.effects.iter() {
            if eff.function == Some(fid) && !all_func_effects.contains(&eid) {
                all_func_effects.push(eid);
            }
        }
        for &eff_id in &all_func_effects {
            if let Some(eff) = ir.effects.get(eff_id) {
                match &eff.kind {
                    EffectKind::PureNumeric => {
                        ctx.answers.pure_ops_count += 1;
                    }
                    EffectKind::CoveredPropertyWrite { .. } => {}
                    EffectKind::UncoveredEscapeWrite { object, reason } => {
                        ctx.record_refusal(
                            IslandRefusalReason::EscapedObject,
                            format!("uncovered escape write on obj[{}]: {reason}", object.0),
                            eff.span.clone(),
                        );
                    }
                    EffectKind::CallbackBarrier { target } => {
                        ctx.record_refusal(
                            IslandRefusalReason::UnknownCallback,
                            format!("unknown callback barrier '{target}'"),
                            eff.span.clone(),
                        );
                    }
                    EffectKind::HostCall { target } => {
                        push_unique(&mut ctx.answers.effect_barriers, format!("host:{target}"));
                    }
                    EffectKind::PrototypeMutation { target } => {
                        ctx.record_refusal(
                            IslandRefusalReason::PrototypeMutation,
                            format!("prototype mutation on '{target}'"),
                            eff.span.clone(),
                        );
                    }
                    EffectKind::DynamicEval => {
                        ctx.record_refusal(
                            IslandRefusalReason::DynamicEval,
                            String::from("dynamic eval / new Function forces JS ownership"),
                            eff.span.clone(),
                        );
                    }
                    EffectKind::ReflectiveAccess { target } => {
                        ctx.record_refusal(
                            IslandRefusalReason::ReflectiveAccess,
                            format!("reflective access '{target}' forces JS ownership"),
                            eff.span.clone(),
                        );
                    }
                    EffectKind::ProxyTrapRisk { object } => {
                        ctx.record_refusal(
                            IslandRefusalReason::ProxyWrappedObject,
                            format!("Proxy trap risk on obj[{}]", object.0),
                            eff.span.clone(),
                        );
                    }
                }
            }
        }

        // Propagate global prototype mutations to any candidate attempting admission.
        if ctx.has_loop || ctx.has_addon_call {
            for (target, span) in &global_proto_mutations {
                ctx.record_refusal(
                    IslandRefusalReason::PrototypeMutation,
                    format!("module-scope prototype mutation on '{target}' invalidates island"),
                    span.clone(),
                );
            }
        }

        // Determine candidate kind and admission outcome.
        let kind = if ctx.has_addon_call {
            IslandKind::KnownAddonKernel
        } else if ctx.has_loop {
            IslandKind::UpdateLoop
        } else {
            IslandKind::JsOwnedControlFlow
        };

        let has_covered_target = match kind {
            IslandKind::UpdateLoop => {
                !ctx.answers.covered_writes.is_empty()
                    && ctx.answers.covered_writes.iter().all(|w| {
                        ir.objects
                            .get(w.object)
                            .is_some_and(|o| is_admissible_loop_shape(&o.shape))
                    })
            }
            IslandKind::KnownAddonKernel => {
                !ctx.addon_objects.is_empty()
                    && ctx.addon_objects.iter().all(|oid| {
                        ir.objects.get(*oid).is_some_and(|o| {
                            matches!(
                                o.shape,
                                ObjectShape::MarchingCubes {
                                    pinned_unmodified: true
                                }
                            )
                        })
                    })
            }
            IslandKind::JsOwnedControlFlow => false,
        };

        if kind == IslandKind::UpdateLoop && !has_covered_target && ctx.refusals.is_empty() {
            ctx.record_refusal(
                IslandRefusalReason::NoAdmissibleKernel,
                String::from("loop contains no covered Three.js transform writes"),
                func_span.clone(),
            );
        }

        let admitted = kind != IslandKind::JsOwnedControlFlow
            && has_covered_target
            && ctx.refusals.is_empty();

        // Determine whether JS-visible observers (Inspector, UserCallback, DomOrExport, CpuAttribute)
        // require OwnerMode::Mirrored vs pure Wasm ownership.
        let has_js_observer = ctx.answers.intermediate_readers.iter().any(|obs| {
            matches!(
                obs.kind,
                ObservationKind::InspectorRead
                    | ObservationKind::UserCallback
                    | ObservationKind::DomOrExportRead
                    | ObservationKind::CpuAttributeRead
            )
        });
        let owner_mode = if !admitted {
            OwnerMode::Js
        } else if has_js_observer {
            OwnerMode::Mirrored {
                author: Author::Wasm,
            }
        } else {
            OwnerMode::Wasm
        };

        // Populate Q5 invalidation guards for admitted islands.
        if admitted {
            match kind {
                IslandKind::UpdateLoop => {
                    push_unique(
                        &mut ctx.answers.invalidation_guards,
                        String::from("guard:object-shape-and-prototype-identity"),
                    );
                    push_unique(
                        &mut ctx.answers.invalidation_guards,
                        String::from("guard:method-identity-updateMatrixWorld"),
                    );
                    push_unique(
                        &mut ctx.answers.invalidation_guards,
                        String::from("guard:object-array-membership"),
                    );
                    if has_js_observer {
                        push_unique(
                            &mut ctx.answers.invalidation_guards,
                            String::from("guard:callback-and-inspector-materialization-boundary"),
                        );
                    }
                    for w in &ctx.answers.covered_writes {
                        admitted_objects.push((
                            w.object,
                            owner_mode,
                            format!("admitted update loop '{}'", func_name),
                        ));
                    }
                }
                IslandKind::KnownAddonKernel => {
                    push_unique(
                        &mut ctx.answers.invalidation_guards,
                        String::from("guard:pinned-addon-fingerprint-MarchingCubes"),
                    );
                    push_unique(
                        &mut ctx.answers.invalidation_guards,
                        String::from("guard:geometry-attribute-and-material-identity"),
                    );
                    for &oid in &ctx.addon_objects {
                        push_unique(&mut covered_addon_objects, oid);
                        admitted_objects.push((
                            oid,
                            OwnerMode::Mirrored {
                                author: Author::Wasm,
                            },
                            format!("admitted pinned MarchingCubes kernel in '{}'", func_name),
                        ));
                    }
                }
                IslandKind::JsOwnedControlFlow => {}
            }
        }

        let WalkContext {
            answers,
            observation_boundaries,
            refusals,
            ..
        } = ctx;

        candidates.push(IslandCandidate {
            function: Some(fid),
            name: func_name,
            kind,
            admitted,
            owner_mode,
            answers,
            observation_boundaries,
            refusals,
            span: func_span,
        });
    }

    // Module-level pinned addon imports (e.g. ingested H2 `MarchingCubes.js` before AST function lowering).
    for idx in 0..ir.objects.len() {
        let oid = ObjectId(idx as u32);
        if covered_addon_objects.contains(&oid) {
            continue;
        }
        let Some(obj) = ir.objects.get(oid) else {
            continue;
        };
        if let ObjectShape::MarchingCubes { pinned_unmodified } = obj.shape {
            let mut refusals = Vec::new();
            let cand_name = format!("addon:{}", obj.name);
            if !pinned_unmodified {
                refusals.push(IslandRefusal {
                    function: None,
                    name: cand_name.clone(),
                    reason: IslandRefusalReason::UnrecognizedAddonModification,
                    detail: String::from(
                        "MarchingCubes import path/hash does not match pinned r186 addon",
                    ),
                    span: obj.span.clone(),
                });
            }
            if obj.escaped {
                refusals.push(IslandRefusal {
                    function: None,
                    name: cand_name.clone(),
                    reason: IslandRefusalReason::EscapedObject,
                    detail: String::from("MarchingCubes instance escaped to unknown code"),
                    span: obj.span.clone(),
                });
            }
            if obj.is_proxy_wrapped {
                refusals.push(IslandRefusal {
                    function: None,
                    name: cand_name.clone(),
                    reason: IslandRefusalReason::ProxyWrappedObject,
                    detail: String::from("MarchingCubes instance is Proxy-wrapped"),
                    span: obj.span.clone(),
                });
            }
            if obj.has_replaced_method {
                refusals.push(IslandRefusal {
                    function: None,
                    name: cand_name.clone(),
                    reason: IslandRefusalReason::ReplacedMethod,
                    detail: String::from("MarchingCubes method was replaced"),
                    span: obj.span.clone(),
                });
            }
            for (target, span) in &global_proto_mutations {
                refusals.push(IslandRefusal {
                    function: None,
                    name: cand_name.clone(),
                    reason: IslandRefusalReason::PrototypeMutation,
                    detail: format!("module-scope prototype mutation on '{target}'"),
                    span: span.clone(),
                });
            }

            let admitted = refusals.is_empty();
            let mut answers = AdmissionAnswers::default();
            if admitted {
                answers.mutators.push(MutatorRecord {
                    object: oid,
                    property: None,
                    source: String::from("addon:MarchingCubes"),
                    span: obj.span.clone(),
                });
                answers
                    .invalidation_guards
                    .push(String::from("guard:pinned-addon-fingerprint-MarchingCubes"));
                answers
                    .invalidation_guards
                    .push(String::from("guard:material-selector-remains-js-owned"));
                admitted_objects.push((
                    oid,
                    OwnerMode::Mirrored {
                        author: Author::Wasm,
                    },
                    String::from("pinned r186 MarchingCubes addon kernel admitted"),
                ));
            }
            candidates.push(IslandCandidate {
                function: None,
                name: cand_name,
                kind: IslandKind::KnownAddonKernel,
                admitted,
                owner_mode: if admitted {
                    OwnerMode::Mirrored {
                        author: Author::Wasm,
                    }
                } else {
                    OwnerMode::Js
                },
                answers,
                observation_boundaries: Vec::new(),
                refusals,
                span: obj.span.clone(),
            });
        }
    }

    // Apply upgraded ownership modes deterministically to admitted objects (never overwriting unsafe Js objects).
    for (oid, mode, _reason) in &admitted_objects {
        if let Some(obj) = ir.objects.get_mut(*oid) {
            let safe = !obj.escaped
                && !obj.has_captured_alias
                && !obj.has_replaced_method
                && !obj.is_proxy_wrapped;
            if safe {
                // Mirrored takes precedence over Wasm if any observer requires mirroring.
                if mode.is_mirrored() || obj.owner_mode == OwnerMode::Js {
                    obj.owner_mode = *mode;
                }
            }
        }
    }

    // Build complete per-object ownership table `{object, region, mode, reason, span}`.
    let mut ownership_table = Vec::with_capacity(ir.objects.len());
    for (oid, obj) in ir.objects.iter() {
        let region = match obj.shape {
            ObjectShape::MarchingCubes { .. } => String::from("marching_cubes_field"),
            ObjectShape::Light { .. } => String::from("light_state"),
            ObjectShape::Object3D
            | ObjectShape::Group
            | ObjectShape::Mesh
            | ObjectShape::InstancedMesh => String::from("transforms"),
            _ => String::from("whole_object"),
        };
        let reason = if let Some((_, _, r)) = admitted_objects.iter().find(|(id, _, _)| *id == oid)
        {
            if obj.owner_mode == OwnerMode::Js {
                String::from("conservatively kept JS-owned due to escape/alias/method/proxy risk")
            } else {
                r.clone()
            }
        } else if obj.has_captured_alias {
            String::from("captured alias forces JS ownership")
        } else if obj.has_replaced_method {
            String::from("replaced method or prototype mutation forces JS ownership")
        } else if obj.is_proxy_wrapped {
            String::from("Proxy wrapper forces JS ownership")
        } else if obj.escaped {
            String::from("escaped object forces JS ownership")
        } else {
            String::from("default conservative JS ownership")
        };
        ownership_table.push(ObjectOwnershipDecision {
            object: oid,
            name: obj.name.clone(),
            region,
            mode: obj.owner_mode,
            reason,
            span: obj.span.clone(),
        });
    }

    let admitted_count = candidates.iter().filter(|c| c.admitted).count();
    let refused_count = candidates.len().saturating_sub(admitted_count);

    IslandAnalysisReport {
        candidates,
        admitted_count,
        refused_count,
        ownership_table,
    }
}

/// Static vs. dynamically mutated classification of a scene [`ObjectShape::Light`]
/// for build-time shadow/receiver pipeline precompilation (`F3D-VQ2.26`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LightClassification {
    /// IR object handle of the light.
    pub object: ObjectId,
    /// Source binding or diagnostic name of the light.
    pub name: String,
    /// Recognized Three.js light kind.
    pub kind: LightKind,
    /// True when static setup or observed property writes mark this light as shadow-casting.
    pub casts_shadow: bool,
    /// True when no mutator, property write, alias, proxy, or escape modifies the light at runtime.
    pub is_static: bool,
    /// Sorted unique list of mutated property names observed across analyzed functions.
    pub mutated_properties: Vec<String>,
}

/// Classifies every [`ObjectShape::Light`] in `ir` as static vs. dynamically mutated
/// using the mutator and property-write records gathered by [`analyze_islands`].
#[must_use]
pub fn classify_scene_lights(
    ir: &SemanticIr,
    report: &IslandAnalysisReport,
) -> Vec<LightClassification> {
    let mut out = Vec::new();
    for (oid, obj) in ir.objects.iter() {
        let ObjectShape::Light { kind, casts_shadow } = obj.shape else {
            continue;
        };
        let mut mutated_properties: Vec<String> = Vec::new();
        let mut has_mutator = false;
        let mut writes_cast_shadow = false;
        for cand in &report.candidates {
            for w in &cand.answers.covered_writes {
                if w.object == oid {
                    has_mutator = true;
                    if w.property_path == "castShadow" {
                        writes_cast_shadow = true;
                    }
                    push_unique(&mut mutated_properties, w.property_path.clone());
                }
            }
            for m in &cand.answers.mutators {
                if m.object == oid {
                    has_mutator = true;
                    if let Some(pid) = m.property {
                        if let Some(prop) = ir.properties.get(pid) {
                            if prop.path == "castShadow" {
                                writes_cast_shadow = true;
                            }
                            push_unique(&mut mutated_properties, prop.path.clone());
                        }
                    }
                }
            }
        }
        mutated_properties.sort();
        let is_static = !has_mutator
            && !obj.escaped
            && !obj.has_captured_alias
            && !obj.has_replaced_method
            && !obj.is_proxy_wrapped;
        out.push(LightClassification {
            object: oid,
            name: obj.name.clone(),
            kind,
            casts_shadow: (casts_shadow || writes_cast_shadow) && kind.supports_shadows(),
            is_static,
            mutated_properties,
        });
    }
    out
}
