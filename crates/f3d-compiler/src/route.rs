//! Application import-closure route classification enforcing the Four Promises
//! and the No-Cut Rule (AGENTS.md / Plan §5.1).

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::manifest::{FeatureRoute, PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE};

/// Visual preset selection matching `tools/ingest/visual_preset.mjs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VisualPresetMode {
    /// Strict Three.js r186 parity default (required for parity benchmarks).
    Parity,
    /// Opt-in neutral studio polish (AgX, blue-noise dither, Karis bloom, XeGTAO, TAA).
    Studio,
    /// Opt-in cinematic showcase (adds Hi-Z SSR and Hillaire sky/froxel atmosphere).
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
                String::from("requires native WebGL context/handle; isolated to pinned upstream backend"),
                None,
            )
        } else if req.is_host_or_tool_component {
            retained_js_count += 1;
            (
                FeatureRoute::RetainedJs,
                String::from("host/tool/control component executes via retained JS compatibility path"),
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
