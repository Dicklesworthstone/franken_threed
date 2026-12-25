//! Synchronous run-to-completion enforcement, exception partial-effect preservation,
//! and honest cancellation-latency reporting (Plan §4.9, §11.3, §6.3; Bead `63y.8`).
//!
//! A cooperative runtime does not get to change JavaScript's run-to-completion
//! semantics. Admitted synchronous kernels never acquire invisible host yield points
//! (`await`, `Promise`, timers, or microtask chunking). Partial effects before a
//! thrown exception must match upstream exactly.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;

use crate::ir::{ExprId, ExprKind, SemanticIr, StmtId, StmtKind};
use crate::island_analysis::IslandCandidate;

const MAX_SYNC_WALK_DEPTH: usize = 64;

/// Threshold above which a synchronous kernel's report explicitly discloses its
/// non-preemptible cancellation latency bound (500 µs).
pub const LONG_KERNEL_DISCLOSURE_THRESHOLD_US: f64 = 500.0;

/// Kind of run-to-completion contract violation rejected by the compiler lint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SyncViolationKind {
    /// Candidate function is declared `async` in source.
    AsyncFunctionEntry,
    /// `await` / Promise suspension found inside a synchronous island or emitted glue.
    AwaitOrPromiseSuspension,
    /// Timer or host-yield primitive (`setTimeout`, `setInterval`, `requestAnimationFrame`, `queueMicrotask`) inside a synchronous island.
    TimerOrHostYield,
    /// Generator `yield` found inside a synchronous island.
    GeneratorYield,
}

/// Concrete synchronous run-to-completion lint diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SyncViolation {
    /// Violation classification.
    pub kind: SyncViolationKind,
    /// Concrete explanation.
    pub detail: String,
    /// Exact source location.
    pub span: SourceSpan,
}

/// Commit strategy guaranteeing exact upstream partial-effect semantics on exceptions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CommitStrategy {
    /// Intermediate writes are proven unobservable and exception-free; kernel may compute
    /// into scratch storage and bulk-commit synchronously at loop exit.
    ScratchThenBulkCommit,
    /// Observable callbacks or potentially-throwing coercions exist; writes must commit
    /// per-element in exact source order so any thrown exception leaves upstream's partial state.
    PerElementSourceOrderCommit,
}

/// Honest cancellation-latency bound disclosure for a synchronous kernel (Plan §4.9).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CancellationLatencyBound {
    /// Estimated synchronous kernel duration in microseconds (structural estimate).
    pub estimated_sync_us: f64,
    /// Always `true` for synchronous kernels: cancellation cannot be observed mid-kernel.
    pub cannot_cancel_before_return: bool,
    /// True if estimated duration exceeds [`LONG_KERNEL_DISCLOSURE_THRESHOLD_US`].
    pub requires_long_kernel_disclosure: bool,
    /// Human-readable report disclosure statement.
    pub disclosure: String,
}

/// Complete run-to-completion verification report for one island.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SyncContractReport {
    /// Island name.
    pub island_name: String,
    /// True iff zero synchronous run-to-completion violations were found.
    pub is_synchronous_valid: bool,
    /// Proven legal commit strategy preserving exception partial effects.
    pub commit_strategy: CommitStrategy,
    /// Any detected yield/async violations (empty iff `is_synchronous_valid`).
    pub violations: Vec<SyncViolation>,
    /// Honest cancellation latency disclosure.
    pub cancellation_bound: CancellationLatencyBound,
}

fn check_forbidden_symbol(sym: &str, span: &SourceSpan, violations: &mut Vec<SyncViolation>) {
    let lower = sym.to_ascii_lowercase();
    if lower.contains("await") || lower.contains("promise") {
        violations.push(SyncViolation {
            kind: SyncViolationKind::AwaitOrPromiseSuspension,
            detail: format!("synchronous island cannot contain async/Promise operation '{sym}'"),
            span: span.clone(),
        });
    } else if lower.contains("settimeout")
        || lower.contains("setinterval")
        || lower.contains("requestanimationframe")
        || lower.contains("queuemicrotask")
        || lower.contains("chunk_yield")
    {
        violations.push(SyncViolation {
            kind: SyncViolationKind::TimerOrHostYield,
            detail: format!("synchronous island cannot insert host yield '{sym}'"),
            span: span.clone(),
        });
    } else if lower.contains("yield") {
        violations.push(SyncViolation {
            kind: SyncViolationKind::GeneratorYield,
            detail: format!("synchronous island cannot contain generator yield '{sym}'"),
            span: span.clone(),
        });
    }
}

fn lint_emitted_js_text(js_src: &str, span: &SourceSpan, violations: &mut Vec<SyncViolation>) {
    for (line_idx, line) in js_src.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        // The template only inserts sanitized ASCII identifiers. Match whole
        // tokens so a source name such as setTimeoutCounter stays eligible.
        let Some(kind) = trimmed
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '$')
            .find_map(|token| match token {
                "async" | "await" | "Promise" => Some(SyncViolationKind::AwaitOrPromiseSuspension),
                "setTimeout" | "setInterval" | "requestAnimationFrame" | "queueMicrotask" => {
                    Some(SyncViolationKind::TimerOrHostYield)
                }
                "yield" => Some(SyncViolationKind::GeneratorYield),
                _ => None,
            })
        else {
            continue;
        };
        let line_span = SourceSpan {
            file: span.file.clone(),
            start_line: (line_idx as u32) + 1,
            start_col: 1,
            end_line: (line_idx as u32) + 1,
            end_col: (line.len() as u32).max(1),
        };
        violations.push(SyncViolation {
            kind,
            detail: format!("emitted synchronous glue contains {kind:?} in '{trimmed}'"),
            span: line_span,
        });
    }
}

fn walk_expr_sync(ir: &SemanticIr, eid: ExprId, depth: usize, violations: &mut Vec<SyncViolation>) {
    if depth >= MAX_SYNC_WALK_DEPTH {
        return;
    }
    let Some(expr) = ir.exprs.get(eid) else {
        return;
    };
    match &expr.kind {
        ExprKind::UnaryNeg(inner) | ExprKind::UnaryMath { arg: inner, .. } => {
            walk_expr_sync(ir, *inner, depth + 1, violations);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            walk_expr_sync(ir, *lhs, depth + 1, violations);
            walk_expr_sync(ir, *rhs, depth + 1, violations);
        }
        ExprKind::CallKnown { target, args } => {
            check_forbidden_symbol(target, &expr.span, violations);
            for &a in args {
                walk_expr_sync(ir, a, depth + 1, violations);
            }
        }
        ExprKind::Opaque { description } => {
            check_forbidden_symbol(description, &expr.span, violations);
        }
        _ => {}
    }
}

fn walk_stmt_sync(ir: &SemanticIr, sid: StmtId, depth: usize, violations: &mut Vec<SyncViolation>) {
    if depth >= MAX_SYNC_WALK_DEPTH {
        return;
    }
    let Some(stmt) = ir.stmts.get(sid) else {
        return;
    };
    match &stmt.kind {
        StmtKind::AssignLocal { expr, .. } | StmtKind::PropertyWrite { expr, .. } => {
            walk_expr_sync(ir, *expr, depth + 1, violations);
        }
        StmtKind::ForRangeLoop {
            count_expr, body, ..
        } => {
            walk_expr_sync(ir, *count_expr, depth + 1, violations);
            for &s in body {
                walk_stmt_sync(ir, s, depth + 1, violations);
            }
        }
        StmtKind::Branch {
            condition,
            then_body,
            else_body,
        } => {
            walk_expr_sync(ir, *condition, depth + 1, violations);
            for &s in then_body {
                walk_stmt_sync(ir, s, depth + 1, violations);
            }
            for &s in else_body {
                walk_stmt_sync(ir, s, depth + 1, violations);
            }
        }
        StmtKind::CallKnown { target, args, .. } => {
            check_forbidden_symbol(target, &stmt.span, violations);
            for &a in args {
                walk_expr_sync(ir, a, depth + 1, violations);
            }
        }
        StmtKind::Opaque { description } => {
            check_forbidden_symbol(description, &stmt.span, violations);
        }
        StmtKind::Observe { .. } => {}
    }
}

/// Runs the compiler's synchronous run-to-completion lint on an island candidate and optional
/// emitted JS glue text, determining the legal [`CommitStrategy`] and honest
/// [`CancellationLatencyBound`].
pub fn verify_synchronous_island(
    ir: &SemanticIr,
    candidate: &IslandCandidate,
    estimated_sync_us: f64,
    emitted_js: Option<&str>,
) -> SyncContractReport {
    let mut violations = Vec::new();

    if let Some(fid) = candidate.function {
        if let Some(func) = ir.functions.get(fid) {
            if func.is_async {
                violations.push(SyncViolation {
                    kind: SyncViolationKind::AsyncFunctionEntry,
                    detail: format!(
                        "function '{}' is async and cannot be lowered as a synchronous run-to-completion kernel",
                        func.name
                    ),
                    span: func.span.clone(),
                });
            }
            for &sid in &func.body {
                walk_stmt_sync(ir, sid, 0, &mut violations);
            }
        }
    }

    if let Some(js) = emitted_js {
        lint_emitted_js_text(js, &candidate.span, &mut violations);
    }

    // Scratch-then-bulk commit is legal ONLY when no unknown callbacks, no mid-loop
    // observable readers, and zero refusals exist.
    let has_mid_loop_observable_barrier = !candidate.refusals.is_empty()
        || candidate
            .answers
            .effect_barriers
            .iter()
            .any(|b| b.starts_with("call:") || b.starts_with("opaque:"));
    let commit_strategy = if has_mid_loop_observable_barrier {
        CommitStrategy::PerElementSourceOrderCommit
    } else {
        CommitStrategy::ScratchThenBulkCommit
    };

    let requires_long_kernel_disclosure = estimated_sync_us >= LONG_KERNEL_DISCLOSURE_THRESHOLD_US;
    let disclosure = if requires_long_kernel_disclosure {
        format!(
            "synchronous kernel '{}' (est. {:.1} us >= {:.1} us threshold) runs to completion; cancellation cannot be observed before the kernel returns",
            candidate.name, estimated_sync_us, LONG_KERNEL_DISCLOSURE_THRESHOLD_US
        )
    } else {
        format!(
            "synchronous kernel '{}' (est. {:.1} us) runs to completion with zero inserted host yields",
            candidate.name, estimated_sync_us
        )
    };

    SyncContractReport {
        island_name: candidate.name.clone(),
        is_synchronous_valid: violations.is_empty(),
        commit_strategy,
        violations,
        cancellation_bound: CancellationLatencyBound {
            estimated_sync_us,
            cannot_cancel_before_return: true,
            requires_long_kernel_disclosure,
            disclosure,
        },
    }
}

/// Executes an update loop with an optional throw at element `throw_at_index` under the
/// selected [`CommitStrategy`], verifying exact partial-effect preservation vs upstream.
///
/// - Under `PerElementSourceOrderCommit`: elements `0..throw_at_index` are mutated in place
///   before returning `Err(throw_at_index)`, matching JS source semantics exactly.
/// - Under `ScratchThenBulkCommit` (used ONLY when proven exception-free): computes into a
///   scratch buffer and commits all elements atomically upon completion.
pub fn execute_with_commit_strategy(
    values: &mut [f64],
    delta: f64,
    throw_at_index: Option<usize>,
    strategy: CommitStrategy,
) -> Result<(), usize> {
    match strategy {
        CommitStrategy::PerElementSourceOrderCommit => {
            for (idx, slot) in values.iter_mut().enumerate() {
                if throw_at_index == Some(idx) {
                    return Err(idx);
                }
                *slot += delta;
            }
            Ok(())
        }
        CommitStrategy::ScratchThenBulkCommit => {
            let mut scratch = Vec::with_capacity(values.len());
            for (idx, &v) in values.iter().enumerate() {
                if throw_at_index == Some(idx) {
                    return Err(idx);
                }
                scratch.push(v + delta);
            }
            values.copy_from_slice(&scratch);
            Ok(())
        }
    }
}
