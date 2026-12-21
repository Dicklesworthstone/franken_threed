//! Application import-closure route classification enforcing the Four Promises
//! and the No-Cut Rule (AGENTS.md / Plan §5.1).

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;
use f3d_core::manifest::{FeatureRoute, PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE};

use crate::ir::{
    EffectKind, ExprKind, ForceWebGlState, ModuleId, ObjectShape, SemanticIr, SiteId, StmtKind,
};

/// Visual preset selection matching `tools/ingest/visual_preset.mjs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VisualPresetMode {
    /// Strict Three.js r186 parity default (required for parity benchmarks).
    Parity,
    /// Opt-in studio polish (Thin-MRT v1.5, Auto-CSM3 PCSS, EON diffuse, multi-scattering GGX,
    /// Kaplanyan-Hill specular AA, horizon specular occlusion, XeGTAO+SSGI, Probe GI, SSR, TSR/RCAS,
    /// Dual-Kawase Karis bloom, center-weighted + bilateral local exposure, AgX medium-high look,
    /// blue-noise dither, Display-P3).
    Studio,
    /// Opt-in cinematic showcase (Studio stack + AgX punchy look, Hillaire multi-scatter sky &
    /// 32^3 aerial perspective, and shadow-coupled temporally-reprojected volumetric froxel fog).
    Cinematic,
}

impl VisualPresetMode {
    /// Canonical lowercase CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parity => "parity",
            Self::Studio => "studio",
            Self::Cinematic => "cinematic",
        }
    }

    /// True strictly for `VisualPresetMode::Parity`.
    pub const fn is_parity(self) -> bool {
        matches!(self, Self::Parity)
    }

    /// Parses a preset string (`parity`, `studio`, `cinematic`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "parity" => Some(Self::Parity),
            "studio" => Some(Self::Studio),
            "cinematic" => Some(Self::Cinematic),
            _ => None,
        }
    }
}

/// Static analysis summary of one imported Three.js symbol/component in an application.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImportRequirement {
    /// Exported symbol or path (e.g., `"MeshStandardMaterial"`, `"WebGLRenderer"`).
    pub symbol: String,
    /// Feature family (e.g., `"material"`, `"renderer"`, `"controls"`, `"loader"`).
    pub category: String,
    /// True when the application accesses native WebGL handles (`getContext()`, GL extensions).
    pub requires_native_webgl_handle: bool,
    /// True when the component is host/JS UI or loader logic rather than GPU rendering.
    pub is_host_or_tool_component: bool,
    /// True when dynamic runtime shader injection (`onBeforeCompile` / raw GLSL) disables specialization.
    pub uses_dynamic_shader_hook: bool,
    /// True when a verified specialized Rust/WebGPU path exists for this symbol.
    pub supports_static_specialization: bool,
}

/// Classification outcome for a single imported application requirement.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RouteDecision {
    /// Symbol name.
    pub symbol: String,
    /// Assigned honest execution route.
    pub route: FeatureRoute,
    /// Machine-readable reason explaining why this route was selected.
    pub reason: String,
    /// Optional runtime invalidation guard required to stay on a specialized island.
    pub invalidation_guard: Option<String>,
}

/// Complete route analysis output for an application package.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RoutePlan {
    /// Pinned upstream Three.js release target.
    pub upstream_release: String,
    /// Pinned upstream Three.js source commit hash.
    pub upstream_commit: String,
    /// Selected visual preset mode.
    pub visual_preset: VisualPresetMode,
    /// Whether parity benchmark speedup claims are permitted for this configuration.
    pub allow_parity_benchmark_claim: bool,
    /// Per-symbol routing decisions.
    pub decisions: Vec<RouteDecision>,
    /// Count of symbols assigned to `SpecializedWebGpu`.
    pub specialized_count: usize,
    /// Count of symbols assigned to `GeneralWebGpu`.
    pub general_webgpu_count: usize,
    /// Count of symbols assigned to `RetainedJs`.
    pub retained_js_count: usize,
    /// Count of symbols isolated onto `ExactBackend`.
    pub exact_backend_count: usize,
}

/// Classifies every application import into one of the four explicit FrankenThreeD routes.
///
/// Never refuses a valid upstream feature: dynamic hooks fall back cleanly from
/// `SpecializedWebGpu` to `GeneralWebGpu`, host/tool utilities stay on `RetainedJs`,
/// and native WebGL handle requirements isolate onto `ExactBackend`.
pub fn analyze_application_routes(
    requirements: &[ImportRequirement],
    visual_preset: VisualPresetMode,
) -> RoutePlan {
    let mut decisions = Vec::with_capacity(requirements.len());
    let mut specialized_count = 0usize;
    let mut general_webgpu_count = 0usize;
    let mut retained_js_count = 0usize;
    let mut exact_backend_count = 0usize;

    for req in requirements {
        let (route, reason, guard) = if req.requires_native_webgl_handle {
            exact_backend_count += 1;
            (
                FeatureRoute::ExactBackend,
                String::from(
                    "requires native WebGL context/handle; isolated to pinned upstream backend",
                ),
                None,
            )
        } else if req.is_host_or_tool_component {
            retained_js_count += 1;
            (
                FeatureRoute::RetainedJs,
                String::from(
                    "host/tool/control component executes via retained JS compatibility path",
                ),
                None,
            )
        } else if req.uses_dynamic_shader_hook || !req.supports_static_specialization {
            general_webgpu_count += 1;
            let why = if req.uses_dynamic_shader_hook {
                "dynamic shader hook disables static specialization; routed to GeneralWebGpu"
            } else {
                "unspecialized symbol routed cleanly to GeneralWebGpu without feature refusal"
            };
            (FeatureRoute::GeneralWebGpu, String::from(why), None)
        } else {
            specialized_count += 1;
            (
                FeatureRoute::SpecializedWebGpu,
                String::from("static closure admitted to SpecializedWebGpu Rust/Wasm core"),
                Some(String::from("guard:material-key-and-device-generation")),
            )
        };

        decisions.push(RouteDecision {
            symbol: req.symbol.clone(),
            route,
            reason,
            invalidation_guard: guard,
        });
    }

    // ExactBackend and RetainedJs-only apps never count as new-renderer acceleration;
    // non-parity visual presets can never claim parity speedups.
    // Both SpecializedWebGpu and GeneralWebGpu may be benchmarked independently in Parity mode.
    let allow_parity_benchmark_claim = visual_preset.is_parity()
        && exact_backend_count == 0
        && (specialized_count > 0 || general_webgpu_count > 0);

    RoutePlan {
        upstream_release: String::from(PINNED_UPSTREAM_RELEASE),
        upstream_commit: String::from(PINNED_UPSTREAM_COMMIT),
        visual_preset,
        allow_parity_benchmark_claim,
        decisions,
        specialized_count,
        general_webgpu_count,
        retained_js_count,
        exact_backend_count,
    }
}

/// Irreversible construction-time route classification for a renderer site (Plan §5.6, §6.9; Bead `63y.6`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SiteRouteClass {
    /// Source closes all native-handle/GL observations; site is eligible for the new WebGPU backend.
    NewBackendEligible,
    /// Escape or native contract requires preserving the exact pinned upstream component from construction.
    ExactRequired,
}

/// Concrete static reason contributing to a [`RendererSiteDecision`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SiteRouteReason {
    /// All observations are closed with no native WebGL contract; eligible for new WebGPU backend.
    ClosedNewBackendEligible,
    /// Explicit `forceWebGL: true` option requires the exact WebGL backend.
    ExplicitForceWebGL,
    /// Unresolved/dynamic `forceWebGL` expression conservatively requires the exact component.
    UnresolvedForceWebGL,
    /// Opaque GL state or native-renderer escape detected in the module graph.
    OpaqueGlEscape,
    /// Direct native context access (`getContext()` / raw GL handle) detected.
    NativeContextAccess,
    /// Unresolved dynamic context access conservatively requires the exact component.
    UnresolvedContextAccess,
    /// Synchronous readback contract (`readRenderTargetPixels`) detected.
    SyncReadbackContract,
    /// Native WebGL state/context contract (`resetState`, `forceContextLoss`, `GLBufferAttribute`) detected.
    NativeStateOrContextLossContract,
    /// `WebGLXRFallback` contract detected.
    WebGlXrFallbackContract,
    /// Renderer or canvas reference escapes to an unknown plugin or opaque external callee.
    UnknownPluginEscape,
    /// Unrecognized `Renderer` / `Backend` subclass (`§5.6`: exact by default).
    UnknownRendererSubclass,
    /// Prototype mutation targeting a renderer or backend class invalidates backend substitution.
    PrototypeMutationOnRenderer,
}

/// Irreversible route decision for one renderer construction site (`{site, span, route, reasons}`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RendererSiteDecision {
    /// Construction site arena handle.
    pub site: SiteId,
    /// Owning module handle.
    pub module: ModuleId,
    /// Constructor identifier (`"WebGPURenderer"`, `"WebGLRenderer"`, or subclass name).
    pub constructor_name: String,
    /// Irreversible classification (`NewBackendEligible` vs `ExactRequired`).
    pub classification: SiteRouteClass,
    /// Mapped honest Four-Promises route (`GeneralWebGpu` vs `ExactBackend`).
    pub route: FeatureRoute,
    /// All static reasons contributing to this classification.
    pub reasons: Vec<SiteRouteReason>,
    /// Exact construction span followed by any contributing escape/native-contract spans.
    pub spans: Vec<SourceSpan>,
    /// Human-readable audit explanation preserved in build/inspect reports.
    pub reasoning: String,
}

fn push_reason(reasons: &mut Vec<SiteRouteReason>, reason: SiteRouteReason) {
    if !reasons.contains(&reason) {
        reasons.push(reason);
    }
}

fn push_span(spans: &mut Vec<SourceSpan>, span: SourceSpan) {
    if !spans.contains(&span) {
        spans.push(span);
    }
}

fn classify_native_symbol(symbol: &str) -> Option<SiteRouteReason> {
    if symbol.contains("readRenderTargetPixels") {
        Some(SiteRouteReason::SyncReadbackContract)
    } else if symbol.contains("getContext") {
        Some(SiteRouteReason::NativeContextAccess)
    } else if symbol.contains("WebGLXRFallback") {
        Some(SiteRouteReason::WebGlXrFallbackContract)
    } else if symbol.contains("resetState")
        || symbol.contains("forceContextLoss")
        || symbol.contains("GLBufferAttribute")
    {
        Some(SiteRouteReason::NativeStateOrContextLossContract)
    } else {
        None
    }
}

/// Classifies every renderer construction site in `ir` irreversibly before binding
/// (Plan §5.6, §5.12, §6.9; Bead `63y.6`).
///
/// Conservative by construction: any explicit/unresolved `forceWebGL`, native contract
/// (`readRenderTargetPixels`, `getContext`, `resetState`, `forceContextLoss`,
/// `GLBufferAttribute`, `WebGLXRFallback`), renderer/canvas escape to opaque code,
/// unknown `Renderer`/`Backend` subclass, or renderer prototype mutation forces
/// [`SiteRouteClass::ExactRequired`]. A plain `new WebGLRenderer()` or `new WebGPURenderer()`
/// whose observations are completely closed classifies as [`SiteRouteClass::NewBackendEligible`].
pub fn classify_renderer_sites(ir: &SemanticIr) -> Vec<RendererSiteDecision> {
    // Pre-collect global native-contract hits from statements, expressions, effects, and imports.
    let mut native_hits: Vec<(Option<ModuleId>, SiteRouteReason, SourceSpan)> = Vec::new();

    for (mid, module) in ir.modules.iter() {
        for imp in &module.imports {
            if let Some(reason) = classify_native_symbol(&imp.specifier)
                .or_else(|| classify_native_symbol(&imp.resolved_id))
            {
                native_hits.push((Some(mid), reason, imp.span.clone()));
            }
            for (_, imported) in &imp.bindings {
                if let Some(reason) = classify_native_symbol(imported) {
                    native_hits.push((Some(mid), reason, imp.span.clone()));
                }
            }
        }
    }

    for (_, stmt) in ir.stmts.iter() {
        if let StmtKind::CallKnown { target, .. } = &stmt.kind {
            if let Some(reason) = classify_native_symbol(target) {
                native_hits.push((None, reason, stmt.span.clone()));
            }
        }
    }

    for (_, expr) in ir.exprs.iter() {
        if let ExprKind::CallKnown { target, .. } = &expr.kind {
            if let Some(reason) = classify_native_symbol(target) {
                native_hits.push((None, reason, expr.span.clone()));
            }
        }
    }

    for (_, eff) in ir.effects.iter() {
        let eff_module = eff
            .function
            .and_then(|fid| ir.functions.get(fid).map(|f| f.module));
        match &eff.kind {
            EffectKind::HostCall { target } => {
                if let Some(reason) = classify_native_symbol(target) {
                    native_hits.push((eff_module, reason, eff.span.clone()));
                }
            }
            EffectKind::PrototypeMutation { target } => {
                if target.contains("Renderer")
                    || target.contains("Backend")
                    || target.contains("WebGL")
                    || target.contains("WebGPU")
                {
                    native_hits.push((
                        eff_module,
                        SiteRouteReason::PrototypeMutationOnRenderer,
                        eff.span.clone(),
                    ));
                }
            }
            EffectKind::UncoveredEscapeWrite { object, .. } => {
                if let Some(obj) = ir.objects.get(*object) {
                    if matches!(
                        obj.shape,
                        ObjectShape::WebGPURenderer
                            | ObjectShape::WebGLRenderer
                            | ObjectShape::UnknownRendererSubclass(_)
                    ) {
                        native_hits.push((
                            Some(obj.module),
                            SiteRouteReason::UnknownPluginEscape,
                            eff.span.clone(),
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    // Also inspect IR renderer objects marked escaped directly.
    for (_, obj) in ir.objects.iter() {
        if obj.escaped
            && matches!(
                obj.shape,
                ObjectShape::WebGPURenderer | ObjectShape::WebGLRenderer
            )
        {
            native_hits.push((
                Some(obj.module),
                SiteRouteReason::UnknownPluginEscape,
                obj.span.clone(),
            ));
        }
    }

    let mut decisions = Vec::with_capacity(ir.renderer_sites.len());

    for (sid, site) in ir.renderer_sites.iter() {
        let mut reasons = Vec::new();
        let mut spans = vec![site.span.clone()];

        match site.force_webgl {
            ForceWebGlState::False => {}
            ForceWebGlState::True => push_reason(&mut reasons, SiteRouteReason::ExplicitForceWebGL),
            ForceWebGlState::Unresolved => {
                push_reason(&mut reasons, SiteRouteReason::UnresolvedForceWebGL);
            }
        }
        if site.has_opaque_gl_escapes {
            push_reason(&mut reasons, SiteRouteReason::OpaqueGlEscape);
        }
        if site.has_native_context_access {
            push_reason(&mut reasons, SiteRouteReason::NativeContextAccess);
        }
        if site.has_unresolved_context_access {
            push_reason(&mut reasons, SiteRouteReason::UnresolvedContextAccess);
        }
        if site.escaped_to_unknown_plugin {
            push_reason(&mut reasons, SiteRouteReason::UnknownPluginEscape);
        }
        if site.is_unknown_subclass {
            push_reason(&mut reasons, SiteRouteReason::UnknownRendererSubclass);
        }

        for (label, esc_span) in &site.escape_spans {
            push_span(&mut spans, esc_span.clone());
            if let Some(r) = classify_native_symbol(label) {
                push_reason(&mut reasons, r);
            }
        }

        for (hit_mod, reason, hit_span) in &native_hits {
            if hit_mod.is_none() || *hit_mod == Some(site.module) {
                push_reason(&mut reasons, *reason);
                push_span(&mut spans, hit_span.clone());
            }
        }

        let (classification, route, reasoning) = if reasons.is_empty() {
            reasons.push(SiteRouteReason::ClosedNewBackendEligible);
            let msg = if site.constructor_name == "WebGLRenderer" {
                String::from(
                    "plain WebGLRenderer with closed observations and no native GL contract is new-backend-eligible per Plan §5.12; exact component retained only if source contract requires native WebGL",
                )
            } else {
                format!(
                    "{} with closed observations and forceWebGL=false is new-backend-eligible",
                    site.constructor_name
                )
            };
            (
                SiteRouteClass::NewBackendEligible,
                FeatureRoute::GeneralWebGpu,
                msg,
            )
        } else {
            let reason_list: Vec<String> = reasons.iter().map(|r| format!("{r:?}")).collect();
            let msg = format!(
                "{} irreversibly classified exact-required due to [{}]",
                site.constructor_name,
                reason_list.join(", ")
            );
            (
                SiteRouteClass::ExactRequired,
                FeatureRoute::ExactBackend,
                msg,
            )
        };

        decisions.push(RendererSiteDecision {
            site: sid,
            module: site.module,
            constructor_name: site.constructor_name.clone(),
            classification,
            route,
            reasons,
            spans,
            reasoning,
        });
    }

    decisions
}
