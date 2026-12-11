//! Forced new-backend call-path attribution & per-test ownership assertions
//! (`F3D-07.6`, Plan §3.3 / §5.16 / §14.1 / §14.2 / §16.6).
//!
//! Prevents a compatibility wrapper from masquerading as FrankenThreeD's new WebGPU
//! backend:
//! - Records every `queue.submit` / renderer submission tagged with its exact route
//!   (`NewBackend`, `ExactBackend`, or `RetainedRenderer`).
//! - Enforces the `ForcedNewBackend` lane switch (injected at build time or via a
//!   browser-global before module evaluation), immediately rejecting any retained
//!   renderer submission with the offending call stack.
//! - Provides `expect_route_new_backend` and `expect_native_gl` assertion helpers
//!   whose per-test ownership results map directly into `F3D-18a.5` manifest evidence.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Browser-global name injected before module evaluation to enforce the execution lane.
/// Environment variables cannot reach browser code; the harness sets this global instead.
pub const F3D_ROUTE_LANE_GLOBAL: &str = "__F3D_ROUTE_LANE";

/// Execution route that actually submitted GPU work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SubmissionRoute {
    /// FrankenThreeD's new WebGPU backend (`specialized_webgpu` / `general_webgpu`).
    NewBackend,
    /// Pinned upstream exact native WebGL/backend for intrinsic exact-GL contracts.
    ExactBackend,
    /// Retained upstream renderer submission (permitted in functional lane only,
    /// never counted as new-backend acceleration and forbidden in forced-new-backend lane).
    RetainedRenderer,
}

impl SubmissionRoute {
    /// Canonical `owner_route` tag consumed by `f3d-conformance` (`F3D-18a.5`).
    #[must_use]
    pub const fn canonical_owner_tag(self) -> &'static str {
        match self {
            Self::NewBackend => "specialized_webgpu",
            Self::ExactBackend => "exact_backend",
            Self::RetainedRenderer => "retained_js",
        }
    }
}

/// Production-route verification lane (Plan §14.1 / AGENTS.md "Three production-route lanes").
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ExecutionLane {
    /// Lane 1: Full compositional compatibility (new backend + retained + exact allowed).
    Functional,
    /// Lane 2: Forced new-backend lane; any retained renderer submission fails immediately.
    ForcedNewBackend,
    /// Lane 3: Exact-backend contract lane; asserts authentic native GL/WebGL handles.
    Exact,
}

impl ExecutionLane {
    /// Canonical lane string matching `f3d verify --lane` and `F3D-18a.5`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Functional => "functional",
            Self::ForcedNewBackend => "forced-new-backend",
            Self::Exact => "exact",
        }
    }
}

/// Bounded per-frame or per-test submission counts partitioned strictly by route.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RouteCounts {
    /// Submissions executed by FrankenThreeD's new WebGPU backend.
    pub new_backend: u64,
    /// Submissions executed by pinned exact native backend (exact-GL contract).
    pub exact_backend: u64,
    /// Submissions executed by retained upstream renderer.
    pub retained: u64,
}

/// Recorded single GPU submission event with offending call-stack capture.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SubmissionAttribution {
    /// Frame index in which the submission occurred.
    pub frame_index: u64,
    /// Actual submission route.
    pub route: SubmissionRoute,
    /// Logical render context / test case identifier.
    pub logical_context: String,
    /// Captured call stack of the submission entry point.
    pub call_stack: String,
    /// Whether the caller declared an intrinsic exact-GL contract exclusion.
    pub declared_exact_gl_contract: bool,
}

/// Structured failure emitted when a forbidden route submits GPU work or fails an ownership check.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AttributionViolation {
    /// Active execution lane.
    pub lane: ExecutionLane,
    /// Offending route (or `RetainedRenderer` when none recorded).
    pub offending_route: SubmissionRoute,
    /// Logical render context.
    pub logical_context: String,
    /// Captured call stack pinpointing the offending submission.
    pub call_stack: String,
    /// Human-readable error message.
    pub detail: String,
}

/// Evidence snapshot proving whether a native WebGL/WebGL2 context is authentic (not a fake/stub).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct NativeGlContextProof {
    /// Logical context name.
    pub logical_context: String,
    /// Concrete host context constructor name (`WebGL2RenderingContext` or `WebGLRenderingContext`).
    pub context_constructor_name: String,
    /// `true` iff `ctx instanceof WebGL2RenderingContext || ctx instanceof WebGLRenderingContext`
    /// held against the unpatched realm intrinsic.
    pub authentic_host_instance: bool,
    /// `true` iff `gl.getParameter(gl.VERSION)` returned a non-empty native WebGL version string.
    pub version_string: String,
    /// `true` if a fabricated/mock/proxy handle was detected (always fails!).
    pub is_fabricated_handle: bool,
}

/// Per-frame / per-test route attribution tracker with bounded history ring.
#[derive(Debug, Clone)]
pub struct RouteAttributionTracker {
    lane: ExecutionLane,
    counts: RouteCounts,
    max_history: usize,
    history: Vec<SubmissionAttribution>,
    first_violation: Option<AttributionViolation>,
}

impl RouteAttributionTracker {
    /// Creates a new tracker enforcing `lane` with a bounded submission history ring.
    #[must_use]
    pub fn new(lane: ExecutionLane, max_history: usize) -> Self {
        Self {
            lane,
            counts: RouteCounts::default(),
            max_history: max_history.max(1),
            history: Vec::new(),
            first_violation: None,
        }
    }

    /// Returns the active execution lane.
    #[must_use]
    pub const fn lane(&self) -> ExecutionLane {
        self.lane
    }

    /// Returns accumulated route counts.
    #[must_use]
    pub const fn counts(&self) -> RouteCounts {
        self.counts
    }

    /// Returns the bounded recent submission log.
    #[must_use]
    pub fn recent_submissions(&self) -> &[SubmissionAttribution] {
        &self.history
    }

    /// Records a GPU submission and enforces lane route rules immediately.
    ///
    /// Note: Retained cold helpers (construction/baking) do not submit command buffers
    /// and are not passed here; this strictly governs *GPU submission* attribution.
    pub fn record_submission(
        &mut self,
        entry: SubmissionAttribution,
    ) -> Result<(), AttributionViolation> {
        match entry.route {
            SubmissionRoute::NewBackend => self.counts.new_backend += 1,
            SubmissionRoute::ExactBackend => self.counts.exact_backend += 1,
            SubmissionRoute::RetainedRenderer => self.counts.retained += 1,
        }

        if self.history.len() == self.max_history {
            self.history.remove(0);
        }
        self.history.push(entry.clone());

        if self.lane == ExecutionLane::ForcedNewBackend {
            if entry.route == SubmissionRoute::RetainedRenderer {
                let v = AttributionViolation {
                    lane: self.lane,
                    offending_route: entry.route,
                    logical_context: entry.logical_context,
                    call_stack: entry.call_stack,
                    detail: String::from(
                        "forced-new-backend lane refused retained renderer GPU submission",
                    ),
                };
                if self.first_violation.is_none() {
                    self.first_violation = Some(v.clone());
                }
                return Err(v);
            }
            if entry.route == SubmissionRoute::ExactBackend && !entry.declared_exact_gl_contract {
                let v = AttributionViolation {
                    lane: self.lane,
                    offending_route: entry.route,
                    logical_context: entry.logical_context,
                    call_stack: entry.call_stack,
                    detail: String::from(
                        "forced-new-backend lane refused undeclared exact-backend submission",
                    ),
                };
                if self.first_violation.is_none() {
                    self.first_violation = Some(v.clone());
                }
                return Err(v);
            }
        }

        if self.lane == ExecutionLane::Exact && entry.route != SubmissionRoute::ExactBackend {
            let v = AttributionViolation {
                lane: self.lane,
                offending_route: entry.route,
                logical_context: entry.logical_context,
                call_stack: entry.call_stack,
                detail: format!(
                    "exact lane refused non-exact submission route {:?}",
                    entry.route
                ),
            };
            if self.first_violation.is_none() {
                self.first_violation = Some(v.clone());
            }
            return Err(v);
        }

        Ok(())
    }

    /// Assertion helper `expectRoute('new-backend')` for accelerated & forced-lane tests.
    ///
    /// Succeeds iff at least one `NewBackend` submission occurred, ZERO `RetainedRenderer`
    /// submissions occurred, and no earlier lane violation was recorded.
    pub fn expect_route_new_backend(
        &self,
        logical_context: &str,
    ) -> Result<RouteCounts, AttributionViolation> {
        if let Some(ref v) = self.first_violation {
            return Err(v.clone());
        }
        if self.counts.retained > 0 {
            let stack = self
                .history
                .iter()
                .find(|h| h.route == SubmissionRoute::RetainedRenderer)
                .map(|h| h.call_stack.clone())
                .unwrap_or_else(|| String::from("<stack evicted from ring>"));
            return Err(AttributionViolation {
                lane: self.lane,
                offending_route: SubmissionRoute::RetainedRenderer,
                logical_context: String::from(logical_context),
                call_stack: stack,
                detail: format!(
                    "expectRoute('new-backend') failed: {} retained renderer submission(s) observed",
                    self.counts.retained
                ),
            });
        }
        if self.lane == ExecutionLane::Exact {
            return Err(AttributionViolation {
                lane: self.lane,
                offending_route: SubmissionRoute::ExactBackend,
                logical_context: String::from(logical_context),
                call_stack: String::from("<expectRoute('new-backend') called inside exact lane>"),
                detail: String::from(
                    "expectRoute('new-backend') cannot pass in exact-backend lane",
                ),
            });
        }
        if self.counts.exact_backend > 0 {
            let stack = self
                .history
                .iter()
                .find(|h| h.route == SubmissionRoute::ExactBackend)
                .map(|h| h.call_stack.clone())
                .unwrap_or_else(|| String::from("<stack evicted from ring>"));
            return Err(AttributionViolation {
                lane: self.lane,
                offending_route: SubmissionRoute::ExactBackend,
                logical_context: String::from(logical_context),
                call_stack: stack,
                detail: format!(
                    "expectRoute('new-backend') failed: {} exact-backend submission(s) observed",
                    self.counts.exact_backend
                ),
            });
        }
        if self.counts.new_backend == 0 {
            return Err(AttributionViolation {
                lane: self.lane,
                offending_route: SubmissionRoute::RetainedRenderer,
                logical_context: String::from(logical_context),
                call_stack: String::from("<no new-backend submissions recorded>"),
                detail: String::from(
                    "expectRoute('new-backend') failed: zero new-backend GPU submissions occurred",
                ),
            });
        }
        Ok(self.counts)
    }

    /// Emits the per-test owner route tag for manifest status updating (`F3D-18a.5`).
    #[must_use]
    pub fn observed_owner_route(&self) -> &'static str {
        if self.counts.retained > 0 {
            SubmissionRoute::RetainedRenderer.canonical_owner_tag()
        } else if self.counts.new_backend > 0 {
            SubmissionRoute::NewBackend.canonical_owner_tag()
        } else if self.counts.exact_backend > 0 {
            SubmissionRoute::ExactBackend.canonical_owner_tag()
        } else {
            "untested"
        }
    }
}

/// Assertion helper `expectNativeGL(ctx)` for exact-backend tests (Plan §5.1 / AGENTS.md Rule 3).
///
/// Rejects fabricated/proxy handles and verifies an authentic native WebGL/WebGL2 context.
pub fn expect_native_gl(proof: &NativeGlContextProof) -> Result<(), String> {
    if proof.is_fabricated_handle {
        return Err(format!(
            "expectNativeGL('{}') failed: fabricated/proxy GL handle detected",
            proof.logical_context
        ));
    }
    if !proof.authentic_host_instance {
        return Err(format!(
            "expectNativeGL('{}') failed: context '{}' is not an authentic host WebGL/WebGL2 instance",
            proof.logical_context, proof.context_constructor_name
        ));
    }
    if proof.context_constructor_name != "WebGL2RenderingContext"
        && proof.context_constructor_name != "WebGLRenderingContext"
    {
        return Err(format!(
            "expectNativeGL('{}') failed: unexpected constructor '{}'",
            proof.logical_context, proof.context_constructor_name
        ));
    }
    if proof.version_string.trim().is_empty()
        || !proof.version_string.to_ascii_lowercase().contains("webgl")
    {
        return Err(format!(
            "expectNativeGL('{}') failed: invalid native GL VERSION string '{}'",
            proof.logical_context, proof.version_string
        ));
    }
    Ok(())
}
