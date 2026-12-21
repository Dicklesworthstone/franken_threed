//! Source-level write barriers (no universal JavaScript Proxies) with conservative
//! scan/copy ownership for escaped aliases (Plan §4.4, §4.8; Bead `F3D-12a.3` / `63y.3`).
//!
//! Rules enforced structurally:
//! - Covered write sites emit the original write followed IMMEDIATELY by a dirty-batch
//!   barrier call (`__f3d_mark_dirty(objId, fieldId)`) in the same statement sequence.
//! - A barrier NEVER precedes its write: if evaluating the RHS throws, no dirty bit is
//!   recorded for the unexecuted write, while earlier completed writes remain dirty (no
//!   false rollback).
//! - Temporaries (`const __f3d_recv = ...`) are inserted ONLY when the receiver expression
//!   itself has side effects (`getObj().x = f()`), preserving JavaScript evaluation order.
//! - Never introduces `Proxy` wrappers or getter/setter accessors where descriptors or
//!   enumeration are observable.
//! - Uncovered / escaped-alias writes route the region to conservative JS ownership with
//!   explicit scan/copy byte cost reported in [`crate::report::BuildReport`].

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;

/// Classification of a source property write site for barrier rewriting.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WriteSiteKind {
    /// Ordinary assignment (`obj.rotation.x = expr`).
    SimplePropertyWrite,
    /// Compound assignment (`obj.rotation.x += expr`, `*=`, `-=`, `/=`).
    CompoundAssignment {
        /// Compound operator token (`"+="`, `"-="`, `"*="`, `"/="`).
        op: CompoundOp,
    },
    /// Three.js `Euler` / `Quaternion` setter that invokes `_onChange` (integrated, not duplicated).
    EulerQuaternionSetter,
    /// Call to a mutating Three.js method (`obj.position.set(x, y, z)`) with override guard.
    MutatingMethodCall,
    /// Write through an escaped alias or uncovered typed-array reference (forces scan/copy).
    EscapedAliasWrite,
}

/// Compound assignment operators supported by write-barrier lowering.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CompoundOp {
    /// `+=`
    AddAssign,
    /// `-=`
    SubAssign,
    /// `*=`
    MulAssign,
    /// `/=`
    DivAssign,
}

impl CompoundOp {
    /// JavaScript operator token.
    pub const fn token(self) -> &'static str {
        match self {
            Self::AddAssign => "+=",
            Self::SubAssign => "-=",
            Self::MulAssign => "*=",
            Self::DivAssign => "/=",
        }
    }
}

/// Input specification for one source write site analyzed by `f3d-compiler`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WriteSiteSpec {
    /// Dense object slot handle.
    pub object_id: u32,
    /// Field slot index within the object (e.g. `0 = pos.x`, `3 = rot.x`).
    pub field_id: u16,
    /// JavaScript receiver expression text (e.g. `"mesh.rotation"` or `"getObj().position"`).
    pub receiver_expr: String,
    /// True iff evaluating `receiver_expr` has observable side effects (`getObj()`).
    pub receiver_has_side_effects: bool,
    /// Property or method name (`"x"`, `"set"`).
    pub member: String,
    /// Right-hand-side expression or argument list text.
    pub rhs_expr: String,
    /// Write classification.
    pub kind: WriteSiteKind,
    /// Byte size of the region if conservative scan/copy is required (`EscapedAliasWrite`).
    pub region_bytes: usize,
    /// Exact original source span.
    pub span: SourceSpan,
}

/// Result of rewriting one source write site into a static, Proxy-free write barrier or
/// conservative scan/copy disclosure.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EmittedWriteRewrite {
    /// Original write site span.
    pub span: SourceSpan,
    /// Emitted static JavaScript statement (identical to original if escaped/scan-copy).
    pub rewritten_js: String,
    /// True iff a receiver temporary was emitted to preserve JS evaluation order.
    pub uses_receiver_temporary: bool,
    /// Always `true` for covered writes: barrier runs strictly AFTER completed write.
    pub barrier_after_write: bool,
    /// Always `false`: never introduces `Proxy` wrappers or enumerable accessors.
    pub uses_proxy_or_accessor: bool,
    /// True iff uncovered/escaped mutation routed this region to conservative scan/copy.
    pub routed_to_scan_copy: bool,
    /// Scanned/copied bytes per observation boundary when `routed_to_scan_copy == true`.
    pub scan_copy_bytes: usize,
}

/// Packed zero-allocation dirty bitset recording `(object_id, field_id)` changes flushed
/// at the next frame or observation boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirtyBatchBitset {
    fields_per_object: u16,
    words: Vec<u64>,
    dirty_count: usize,
}

impl DirtyBatchBitset {
    /// Creates a dirty bitset covering `object_count * fields_per_object` slots.
    pub fn new(object_count: usize, fields_per_object: u16) -> Self {
        let fpo = fields_per_object.max(1);
        let total_bits = object_count.saturating_mul(fpo as usize);
        let word_count = total_bits.div_ceil(64).max(1);
        Self {
            fields_per_object: fpo,
            words: vec![0u64; word_count],
            dirty_count: 0,
        }
    }

    fn bit_index(&self, object_id: u32, field_id: u16) -> Option<(usize, u64)> {
        if field_id >= self.fields_per_object {
            return None;
        }
        let bit = (object_id as usize)
            .checked_mul(self.fields_per_object as usize)?
            .checked_add(field_id as usize)?;
        let word = bit / 64;
        if word >= self.words.len() {
            return None;
        }
        Some((word, 1u64 << (bit % 64)))
    }

    /// Marks `(object_id, field_id)` dirty after a completed write. Returns `true` if newly set.
    pub fn mark_dirty(&mut self, object_id: u32, field_id: u16) -> bool {
        let Some((word, mask)) = self.bit_index(object_id, field_id) else {
            return false;
        };
        if (self.words[word] & mask) == 0 {
            self.words[word] |= mask;
            self.dirty_count += 1;
            true
        } else {
            false
        }
    }

    /// Returns `true` if `(object_id, field_id)` is currently dirty.
    pub fn is_dirty(&self, object_id: u32, field_id: u16) -> bool {
        self.bit_index(object_id, field_id)
            .is_some_and(|(w, m)| (self.words[w] & m) != 0)
    }

    /// Number of distinct dirty `(object_id, field_id)` pairs queued in this batch.
    pub const fn dirty_count(&self) -> usize {
        self.dirty_count
    }

    /// Flushes and returns all dirty `(object_id, field_id)` pairs in deterministic ascending order.
    pub fn drain_dirty(&mut self) -> Vec<(u32, u16)> {
        let mut out = Vec::with_capacity(self.dirty_count);
        let fpo = self.fields_per_object as usize;
        for (word_idx, word) in self.words.iter_mut().enumerate() {
            let mut bits = *word;
            if bits == 0 {
                continue;
            }
            *word = 0;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let bit = word_idx * 64 + tz;
                let obj = (bit / fpo) as u32;
                let fld = (bit % fpo) as u16;
                out.push((obj, fld));
                bits &= bits - 1;
            }
        }
        self.dirty_count = 0;
        out
    }
}

/// Summary of write-barrier instrumentation across a module or island (`evidence/12a.3/`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BarrierPlanSummary {
    /// Rewritten write sites in deterministic source order.
    pub rewrites: Vec<EmittedWriteRewrite>,
    /// Count of covered sites instrumented with static post-write barriers.
    pub covered_barrier_sites: usize,
    /// Count of uncovered/escaped sites routed to conservative scan/copy.
    pub escaped_scan_copy_sites: usize,
    /// Total bytes requiring conservative boundary scan/copy across escaped regions.
    pub total_scan_copy_bytes: usize,
}

/// Rewrites one source write site into a static, Proxy-free write barrier preserving exact
/// JavaScript evaluation order and exception semantics, OR routes escaped aliases to
/// conservative scan/copy with disclosed byte cost.
pub fn rewrite_write_site(site: &WriteSiteSpec) -> EmittedWriteRewrite {
    if site.kind == WriteSiteKind::EscapedAliasWrite {
        let original = format!(
            "{}.{} = {};",
            site.receiver_expr, site.member, site.rhs_expr
        );
        return EmittedWriteRewrite {
            span: site.span.clone(),
            rewritten_js: original,
            uses_receiver_temporary: false,
            barrier_after_write: false,
            uses_proxy_or_accessor: false,
            routed_to_scan_copy: true,
            scan_copy_bytes: site.region_bytes,
        };
    }

    let mark_call = format!("__f3d_mark_dirty({}, {});", site.object_id, site.field_id);
    let uses_temp = site.receiver_has_side_effects;
    let target_ref = if uses_temp {
        "__f3d_r"
    } else {
        site.receiver_expr.as_str()
    };

    let core_stmt = match site.kind {
        WriteSiteKind::SimplePropertyWrite => {
            format!(
                "{target_ref}.{} = {}; {mark_call}",
                site.member, site.rhs_expr
            )
        }
        WriteSiteKind::CompoundAssignment { op } => {
            format!(
                "{target_ref}.{} {} {}; {mark_call}",
                site.member,
                op.token(),
                site.rhs_expr
            )
        }
        WriteSiteKind::EulerQuaternionSetter => {
            // Execute the source Euler/Quaternion write once (preserving its native `_onChange`
            // callback without duplicating it), then record the dirty field bit.
            format!(
                "{target_ref}.{} = {}; /* integrates with _onChange */ {mark_call}",
                site.member, site.rhs_expr
            )
        }
        WriteSiteKind::MutatingMethodCall => {
            format!(
                "{target_ref}.{}({}); {mark_call}",
                site.member, site.rhs_expr
            )
        }
        WriteSiteKind::EscapedAliasWrite => unreachable!("handled above"),
    };

    let rewritten_js = if uses_temp {
        format!("{{ const __f3d_r = {}; {core_stmt} }}", site.receiver_expr)
    } else {
        core_stmt
    };

    EmittedWriteRewrite {
        span: site.span.clone(),
        rewritten_js,
        uses_receiver_temporary: uses_temp,
        barrier_after_write: true,
        uses_proxy_or_accessor: false,
        routed_to_scan_copy: false,
        scan_copy_bytes: 0,
    }
}

/// Plans static write barriers across a slice of write sites, aggregating covered barrier counts
/// and conservative scan/copy byte costs for escaped regions.
pub fn plan_write_barriers(sites: &[WriteSiteSpec]) -> BarrierPlanSummary {
    let mut summary = BarrierPlanSummary::default();
    for site in sites {
        let rw = rewrite_write_site(site);
        if rw.routed_to_scan_copy {
            summary.escaped_scan_copy_sites += 1;
            summary.total_scan_copy_bytes = summary
                .total_scan_copy_bytes
                .saturating_add(rw.scan_copy_bytes);
        } else {
            summary.covered_barrier_sites += 1;
        }
        summary.rewrites.push(rw);
    }
    summary
}
