//! Partial-evaluation environment rules forbidding offline baking of unbound runtime
//! state (Plan §4.8, §3.1; Bead `63y.7`).
//!
//! Specialization is partial evaluation with an explicit environment, not snapshotting.
//! DOM, viewport, adapter, query string, locale, clock, random values, and network
//! responses are marked unbound by default so constant folding stops at any expression
//! transitively tainted by them. Counter-assigned Three.js constructors (`Object3D.id`,
//! `Material.id`, etc.) and `Math.random` consumption counts are tracked via an explicit
//! [`CounterAdvancePrologue`] so baked setup never perturbs observable IDs or RNG draws.
//! Capture data is strictly advisory and NEVER marks a branch dead.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;

use crate::ir::{
    ExprId, ExprKind, NumericOp, ObjectShape, SemanticIr, StmtId, StmtKind, UnboundSource, ValueId,
};

const MAX_EVAL_DEPTH: usize = 64;

/// Canonical complete list of all 8 unbound runtime state sources from Plan §4.8.
pub const ALL_UNBOUND_SOURCES: [UnboundSource; 8] = [
    UnboundSource::Dom,
    UnboundSource::Viewport,
    UnboundSource::Adapter,
    UnboundSource::QueryString,
    UnboundSource::Locale,
    UnboundSource::Clock,
    UnboundSource::Random,
    UnboundSource::NetworkResponse,
];

/// Strictly advisory capture hints (used only for variant precompilation priority —
/// NEVER permitted to eliminate branches or bake runtime values).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptureAdvisory {
    /// Branches observed during a sandboxed capture run `(stmt, taken_then)`.
    pub observed_branches: Vec<(StmtId, bool)>,
    /// Advisory precompilation hints (e.g. shader/material variants seen in capture).
    pub precompile_hints: Vec<String>,
}

/// Explicit partial-evaluation environment specifying which runtime sources are unbound.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeEnvironment {
    /// Sources considered unbound at compile time (all 8 sources by default).
    pub unbound_sources: Vec<UnboundSource>,
    /// Optional advisory capture record (never consulted for dead-code elimination).
    pub capture_advisory: Option<CaptureAdvisory>,
}

impl Default for RuntimeEnvironment {
    fn default() -> Self {
        Self {
            unbound_sources: ALL_UNBOUND_SOURCES.to_vec(),
            capture_advisory: None,
        }
    }
}

impl RuntimeEnvironment {
    /// Returns `true` if `source` is unbound and therefore forbidden from constant folding.
    pub fn is_unbound(&self, source: UnboundSource) -> bool {
        self.unbound_sources.contains(&source)
    }

    /// Attaches an advisory capture trace (never used for branch elimination).
    pub fn with_capture_advisory(mut self, advisory: CaptureAdvisory) -> Self {
        self.capture_advisory = Some(advisory);
        self
    }
}

/// Global counter classes in Three.js r186 + `Math.random` draw count (Plan §4.8).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CounterClass {
    /// `Object3D` family (`Object3D`, `Group`, `Scene`, `Mesh`, `InstancedMesh`, `Camera`, `MarchingCubes`).
    Object3D,
    /// `Material` family.
    Material,
    /// `BufferGeometry` family.
    BufferGeometry,
    /// `Texture` family.
    Texture,
    /// `Source` image/data source counter.
    Source,
    /// `Skeleton` counter.
    Skeleton,
    /// `Math.random()` draw consumption counter.
    MathRandomDraw,
}

impl CounterClass {
    /// Maps a Three.js [`ObjectShape`] to its global counter class, if any.
    pub const fn from_shape(shape: &ObjectShape) -> Option<Self> {
        match shape {
            ObjectShape::Object3D
            | ObjectShape::Group
            | ObjectShape::Scene
            | ObjectShape::Mesh
            | ObjectShape::InstancedMesh
            | ObjectShape::Camera
            | ObjectShape::Light { .. }
            | ObjectShape::MarchingCubes { .. } => Some(Self::Object3D),
            ObjectShape::Material => Some(Self::Material),
            ObjectShape::BufferGeometry => Some(Self::BufferGeometry),
            ObjectShape::Texture => Some(Self::Texture),
            ObjectShape::Source => Some(Self::Source),
            ObjectShape::Skeleton => Some(Self::Skeleton),
            _ => None,
        }
    }
}

/// Deterministic counter-advance prologue emitted whenever offline work would otherwise
/// skip Three.js constructor `.id` allocations or `Math.random()` draws.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CounterAdvancePrologue {
    /// Ordered `(counter_class, count)` entries to replay before subsequent runtime code.
    pub entries: Vec<(CounterClass, u64)>,
}

impl CounterAdvancePrologue {
    /// Returns the recorded advance count for a specific counter class.
    pub fn count_for(&self, class: CounterClass) -> u64 {
        self.entries
            .iter()
            .find(|(c, _)| *c == class)
            .map_or(0, |(_, n)| *n)
    }

    /// Replays this prologue into a simulated runtime counter map, proving counter-sequence parity.
    pub fn apply_to(&self, counters: &mut BTreeMap<CounterClass, u64>) {
        for &(class, delta) in &self.entries {
            let entry = counters.entry(class).or_insert(0);
            *entry = entry.saturating_add(delta);
        }
    }
}

/// Constant-folding decision for a single IR expression.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FoldDecision {
    /// Proven pure IEEE-754 numeric constant independent of all unbound runtime sources.
    FoldedNumber {
        /// Expression handle.
        expr: ExprId,
        /// Folded numeric value.
        value: f64,
        /// Proof chain explaining why folding is legal.
        proof_source: String,
        /// Exact source span.
        span: SourceSpan,
    },
    /// Proven pure boolean constant independent of all unbound runtime sources.
    FoldedBool {
        /// Expression handle.
        expr: ExprId,
        /// Folded boolean value.
        value: bool,
        /// Proof chain explaining why folding is legal.
        proof_source: String,
        /// Exact source span.
        span: SourceSpan,
    },
    /// Expression cannot be folded offline and must remain executable at runtime.
    KeptRuntime {
        /// Expression handle.
        expr: ExprId,
        /// Transitive taint path of unbound runtime sources stopping folding.
        taint_path: Vec<UnboundSource>,
        /// Diagnostic reason.
        reason: String,
        /// Exact source span.
        span: SourceSpan,
    },
}

/// Branch reachability decision proving capture traces never eliminate unobserved paths.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BranchDecision {
    /// Branch statement handle.
    pub stmt: StmtId,
    /// True if `then_body` is statically reachable.
    pub statically_reachable_then: bool,
    /// True if `else_body` is statically reachable.
    pub statically_reachable_else: bool,
    /// True when capture data mentioned this branch and was explicitly ignored for DCE.
    pub capture_advisory_ignored_for_dce: bool,
    /// True when both branches (or the dynamic dispatch) remain executable in the artifact.
    pub kept_executable: bool,
    /// Unbound taint sources preventing static branch collapse.
    pub condition_taint: Vec<UnboundSource>,
    /// Exact source span of the branch statement.
    pub span: SourceSpan,
}

/// Complete partial-evaluation analysis report.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PartialEvalReport {
    /// Per-expression folding decisions in deterministic `ExprId` order.
    pub decisions: Vec<FoldDecision>,
    /// Count of expressions proven safe to fold offline.
    pub folded_count: usize,
    /// Count of expressions preserved for runtime evaluation.
    pub kept_runtime_count: usize,
    /// Counter-advance prologue preserving `.id` and `Math.random` sequences.
    pub counter_prologue: CounterAdvancePrologue,
    /// Per-branch reachability decisions.
    pub branch_decisions: Vec<BranchDecision>,
}

#[derive(Clone, Debug)]
enum EvalVal {
    Num(f64, String),
    Bool(bool, String),
    Runtime {
        taint: Vec<UnboundSource>,
        reason: String,
    },
}

fn merge_taint(a: &[UnboundSource], b: &[UnboundSource]) -> Vec<UnboundSource> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    for &s in a.iter().chain(b.iter()) {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out.sort();
    out
}

fn eval_expr(
    ir: &SemanticIr,
    env: &RuntimeEnvironment,
    single_assigns: &BTreeMap<ValueId, Option<ExprId>>,
    memo: &mut BTreeMap<ExprId, EvalVal>,
    visiting: &mut Vec<ExprId>,
    eid: ExprId,
    depth: usize,
) -> EvalVal {
    if let Some(cached) = memo.get(&eid) {
        return cached.clone();
    }
    if depth >= MAX_EVAL_DEPTH || visiting.contains(&eid) {
        return EvalVal::Runtime {
            taint: Vec::new(),
            reason: String::from("cyclic or deep expression kept runtime"),
        };
    }
    let Some(expr) = ir.exprs.get(eid) else {
        return EvalVal::Runtime {
            taint: Vec::new(),
            reason: String::from("missing expression handle"),
        };
    };

    visiting.push(eid);
    let result = match &expr.kind {
        ExprKind::ConstNumber(n) => {
            if n.is_finite() {
                EvalVal::Num(*n, String::from("literal:number"))
            } else {
                EvalVal::Runtime {
                    taint: Vec::new(),
                    reason: String::from("non-finite numeric literal kept runtime"),
                }
            }
        }
        ExprKind::ConstBool(b) => EvalVal::Bool(*b, String::from("literal:bool")),
        ExprKind::ConstString(_) => EvalVal::Runtime {
            taint: Vec::new(),
            reason: String::from("string literal kept as runtime value"),
        },
        ExprKind::UnboundRead { source, symbol } => {
            if env.is_unbound(*source) {
                EvalVal::Runtime {
                    taint: vec![*source],
                    reason: format!(
                        "unbound runtime source '{}' ({symbol}) cannot be folded offline",
                        source.as_str()
                    ),
                }
            } else {
                EvalVal::Runtime {
                    taint: Vec::new(),
                    reason: format!("environment read ({symbol}) has no static constant value"),
                }
            }
        }
        ExprKind::LocalRef(vid) => match single_assigns.get(vid) {
            Some(Some(rhs_eid)) => {
                match eval_expr(ir, env, single_assigns, memo, visiting, *rhs_eid, depth + 1) {
                    EvalVal::Num(n, proof) => {
                        let name = ir.values.get(*vid).map_or("local", |v| v.name.as_str());
                        EvalVal::Num(n, format!("local:{name}<-{proof}"))
                    }
                    EvalVal::Bool(b, proof) => {
                        let name = ir.values.get(*vid).map_or("local", |v| v.name.as_str());
                        EvalVal::Bool(b, format!("local:{name}<-{proof}"))
                    }
                    EvalVal::Runtime { taint, reason } => EvalVal::Runtime { taint, reason },
                }
            }
            _ => EvalVal::Runtime {
                taint: Vec::new(),
                reason: String::from("parameter, induction variable, or multi-assigned local"),
            },
        },
        ExprKind::UnaryNeg(inner) => {
            match eval_expr(ir, env, single_assigns, memo, visiting, *inner, depth + 1) {
                EvalVal::Num(v, proof) => EvalVal::Num(-v, format!("unary_neg({proof})")),
                EvalVal::Bool(_, _) => EvalVal::Runtime {
                    taint: Vec::new(),
                    reason: String::from("unary negation of boolean kept runtime"),
                },
                EvalVal::Runtime { taint, reason } => EvalVal::Runtime { taint, reason },
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let lval = eval_expr(ir, env, single_assigns, memo, visiting, *lhs, depth + 1);
            let rval = eval_expr(ir, env, single_assigns, memo, visiting, *rhs, depth + 1);
            match (&lval, &rval) {
                (EvalVal::Num(a, pa), EvalVal::Num(b, pb)) => {
                    let folded = match op {
                        NumericOp::Add => Some(a + b),
                        NumericOp::Sub => Some(a - b),
                        NumericOp::Mul => Some(a * b),
                        NumericOp::Div if *b != 0.0 => Some(a / b),
                        _ => None,
                    };
                    match folded {
                        Some(v) if v.is_finite() => {
                            EvalVal::Num(v, format!("pure_binary({op:?},{pa},{pb})"))
                        }
                        _ => EvalVal::Runtime {
                            taint: Vec::new(),
                            reason: format!(
                                "operator {op:?} kept runtime for IEEE-754/jsnum fidelity"
                            ),
                        },
                    }
                }
                _ => {
                    let lt = match &lval {
                        EvalVal::Runtime { taint, .. } => taint.as_slice(),
                        _ => &[],
                    };
                    let rt = match &rval {
                        EvalVal::Runtime { taint, .. } => taint.as_slice(),
                        _ => &[],
                    };
                    let taint = merge_taint(lt, rt);
                    let reason = if taint.is_empty() {
                        format!("binary {op:?} depends on runtime operand")
                    } else {
                        let names: Vec<&str> = taint.iter().map(|s| s.as_str()).collect();
                        format!(
                            "folding stopped by unbound runtime taint [{}]",
                            names.join(",")
                        )
                    };
                    EvalVal::Runtime { taint, reason }
                }
            }
        }
        ExprKind::UnaryMath { op, arg } => {
            let aval = eval_expr(ir, env, single_assigns, memo, visiting, *arg, depth + 1);
            let taint = match aval {
                EvalVal::Runtime { taint, .. } => taint,
                _ => Vec::new(),
            };
            let reason = if !taint.is_empty() {
                let names: Vec<&str> = taint.iter().map(|s| s.as_str()).collect();
                format!(
                    "Math.{op:?} tainted by unbound runtime source [{}]",
                    names.join(",")
                )
            } else {
                format!("Math.{op:?} kept runtime for browser transcendental/jsnum fidelity")
            };
            EvalVal::Runtime { taint, reason }
        }
        ExprKind::ConstructThree { shape } => EvalVal::Runtime {
            taint: Vec::new(),
            reason: format!(
                "Three.js construction '{}' preserves observable identity/ID ordering",
                shape.label()
            ),
        },
        ExprKind::PropertyRead { .. } => EvalVal::Runtime {
            taint: Vec::new(),
            reason: String::from("mutable object property read cannot be folded offline"),
        },
        ExprKind::CallKnown { target, args } => {
            let mut taint = Vec::new();
            for &a in args {
                if let EvalVal::Runtime { taint: at, .. } =
                    eval_expr(ir, env, single_assigns, memo, visiting, a, depth + 1)
                {
                    taint = merge_taint(&taint, &at);
                }
            }
            EvalVal::Runtime {
                taint,
                reason: format!("call '{target}' kept runtime"),
            }
        }
        ExprKind::Opaque { description } => EvalVal::Runtime {
            taint: Vec::new(),
            reason: format!("opaque expression '{description}' kept runtime"),
        },
    };
    visiting.pop();
    memo.insert(eid, result.clone());
    result
}

/// Evaluates partial-evaluation legality, taint propagation, counter preservation, and
/// static branch executability over `ir` using explicit runtime environment `env`.
pub fn analyze_partial_eval(ir: &SemanticIr, env: &RuntimeEnvironment) -> PartialEvalReport {
    // Identify single-assignment locals (excluding function parameters and loop induction vars).
    let mut non_foldable_locals: Vec<ValueId> = Vec::new();
    for (_, func) in ir.functions.iter() {
        for &p in &func.params {
            if !non_foldable_locals.contains(&p) {
                non_foldable_locals.push(p);
            }
        }
    }
    let mut single_assigns: BTreeMap<ValueId, Option<ExprId>> = BTreeMap::new();
    for (_, stmt) in ir.stmts.iter() {
        match &stmt.kind {
            StmtKind::ForRangeLoop { iter_var, .. } => {
                if !non_foldable_locals.contains(iter_var) {
                    non_foldable_locals.push(*iter_var);
                }
                single_assigns.insert(*iter_var, None);
            }
            StmtKind::AssignLocal { target, expr } => {
                if non_foldable_locals.contains(target) {
                    single_assigns.insert(*target, None);
                } else {
                    single_assigns
                        .entry(*target)
                        .and_modify(|slot| *slot = None)
                        .or_insert(Some(*expr));
                }
            }
            _ => {}
        }
    }

    let mut memo: BTreeMap<ExprId, EvalVal> = BTreeMap::new();
    let mut visiting: Vec<ExprId> = Vec::new();
    let mut decisions = Vec::with_capacity(ir.exprs.len());
    let mut folded_count = 0usize;
    let mut kept_runtime_count = 0usize;
    let mut counter_map: BTreeMap<CounterClass, u64> = BTreeMap::new();

    for (eid, expr) in ir.exprs.iter() {
        // Record counter advances for Three.js constructions and Math.random() draws.
        match &expr.kind {
            ExprKind::ConstructThree { shape } => {
                if let Some(cls) = CounterClass::from_shape(shape) {
                    *counter_map.entry(cls).or_insert(0) += 1;
                }
            }
            ExprKind::UnboundRead {
                source: UnboundSource::Random,
                ..
            } => {
                *counter_map.entry(CounterClass::MathRandomDraw).or_insert(0) += 1;
            }
            _ => {}
        }

        let eval = eval_expr(ir, env, &single_assigns, &mut memo, &mut visiting, eid, 0);
        match eval {
            EvalVal::Num(value, proof_source) => {
                folded_count += 1;
                decisions.push(FoldDecision::FoldedNumber {
                    expr: eid,
                    value,
                    proof_source,
                    span: expr.span.clone(),
                });
            }
            EvalVal::Bool(value, proof_source) => {
                folded_count += 1;
                decisions.push(FoldDecision::FoldedBool {
                    expr: eid,
                    value,
                    proof_source,
                    span: expr.span.clone(),
                });
            }
            EvalVal::Runtime { taint, reason } => {
                kept_runtime_count += 1;
                decisions.push(FoldDecision::KeptRuntime {
                    expr: eid,
                    taint_path: taint,
                    reason,
                    span: expr.span.clone(),
                });
            }
        }
    }

    // Evaluate every conditional branch using STATIC reachability only; capture traces
    // are strictly advisory and can NEVER mark a branch dead.
    let mut branch_decisions = Vec::new();
    for (sid, stmt) in ir.stmts.iter() {
        if let StmtKind::Branch { condition, .. } = &stmt.kind {
            let cond_eval = eval_expr(
                ir,
                env,
                &single_assigns,
                &mut memo,
                &mut visiting,
                *condition,
                0,
            );
            let capture_mentioned = env
                .capture_advisory
                .as_ref()
                .is_some_and(|cap| cap.observed_branches.iter().any(|(b, _)| *b == sid));

            let (then_reach, else_reach, taint) = match cond_eval {
                EvalVal::Bool(true, _) => (true, false, Vec::new()),
                EvalVal::Bool(false, _) => (false, true, Vec::new()),
                EvalVal::Num(_, _) => (true, true, Vec::new()),
                EvalVal::Runtime { taint, .. } => (true, true, taint),
            };
            branch_decisions.push(BranchDecision {
                stmt: sid,
                statically_reachable_then: then_reach,
                statically_reachable_else: else_reach,
                capture_advisory_ignored_for_dce: capture_mentioned,
                kept_executable: then_reach && else_reach,
                condition_taint: taint,
                span: stmt.span.clone(),
            });
        }
    }

    let counter_prologue = CounterAdvancePrologue {
        entries: counter_map.into_iter().collect(),
    };

    PartialEvalReport {
        decisions,
        folded_count,
        kept_runtime_count,
        counter_prologue,
        branch_decisions,
    }
}
