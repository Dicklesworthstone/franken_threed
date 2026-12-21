//! Asset preprocessing legality & automatic runtime codec inclusion policy (`F3D-10.7`, Plan §10.1/§10.2/§5.13).
//!
//! Enforces four hard contracts:
//! 1. Static predecoding/reorganization is permitted only when public observations
//!    (response shapes, loader results, metadata, independent instance construction,
//!    and texture mipmap/orientation/premultiplication/color/sampler invariants)
//!    remain provably unchanged, with a recorded `proof_ref`. Vertex/index reordering
//!    on loader-visible geometry and lossy substitution are forbidden.
//! 2. Originally asynchronous loader callbacks must remain asynchronous (at least one
//!    turn/microtask boundary) and preserve `onProgress -> onLoad | onError` causal order.
//! 3. Byte-level deduplication shares only immutable backing bytes and never shares
//!    mutable scene objects, materials, animation state, or callback identities.
//! 4. Whenever any reachable application path can accept previously unseen external
//!    inputs (`<input type="file">`, drag/drop, URL query parameters, dynamic fetch,
//!    or data URLs), the closure automatically includes the runtime decoders/transcoders
//!    for every reachable loader and accounts for their bytes separately.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Category of build-time asset preprocessing pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum AssetPreprocessPass {
    /// Consolidate multi-part glTF JSON + external buffers into a single GLB container
    /// without altering parsed loader results or public metadata.
    GlbContainerConsolidation,
    /// Emit capability-selected texture container variants while retaining the original
    /// fallback when the target profile is unknown and preserving all sampling/color traits.
    TextureCapabilityVariant,
    /// Reorder vertices or indices inside geometry buffers. Observable whenever geometry
    /// attribute arrays are loader-visible (always forbidden on loader-visible geometry).
    VertexIndexReorder,
    /// Replace a texture or geometry with a lower-fidelity / lossier approximation.
    /// Always forbidden by Plan §10.2.
    LossySubstitution,
    /// Opt-in build-time visual-preset conditioning (`F3D-VQ2.19`: Toksvig roughness mips,
    /// coverage-preserving alpha mips, Kaiser sRGB mips, and hidden GPU-only MikkTSpace tangents).
    /// Strictly disabled under `parity`; requires retaining untouched source bytes for CPU/export.
    VisualPresetConditioning,
}

/// Texture invariants required to survive any capability-matched texture variant (Plan §10.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TextureVariantPreservation {
    /// Mipmap pyramid levels and dimensions preserved.
    pub mipmaps: bool,
    /// Block-compression edges and NPOT padding preserved without artifacts.
    pub block_edges: bool,
    /// Texture Y-orientation (`flipY`) preserved.
    pub orientation: bool,
    /// Premultiplied alpha semantics preserved.
    pub premultiplication: bool,
    /// Color-space / transfer conversion (`SRGBColorSpace` vs linear) preserved.
    pub color_conversion: bool,
    /// Filter/wrap/anisotropy sampler defaults preserved.
    pub samplers: bool,
}

impl TextureVariantPreservation {
    /// Returns `true` iff every Plan §10.2 texture invariant is preserved.
    #[must_use]
    pub const fn all_preserved(&self) -> bool {
        self.mipmaps
            && self.block_edges
            && self.orientation
            && self.premultiplication
            && self.color_conversion
            && self.samplers
    }
}

/// Input specification for evaluating whether a build-time preprocessing pass is legal.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AssetPreprocessRequest {
    /// Logical asset URI (e.g. `models/hero.gltf`).
    pub asset_uri: String,
    /// Requested build-time pass.
    pub pass: AssetPreprocessPass,
    /// Recorded verification proof reference (e.g. `evidence/10.7/gltf_semantic_eq.json`).
    pub proof_ref: Option<String>,
    /// Whether loader callers can inspect vertex/index attribute arrays directly.
    pub loader_visible_attributes: bool,
    /// Whether source metadata (headers, MIME, glTF extras/extensions) is preserved.
    pub preserves_public_metadata: bool,
    /// Whether response shapes (`ArrayBuffer`/text/loader result structure) are preserved.
    pub preserves_response_shape: bool,
    /// Whether the original representation is retained when target GPU capability is unknown.
    pub original_retained_for_unknown_profile: bool,
    /// Required for `TextureCapabilityVariant`.
    pub texture_preservation: Option<TextureVariantPreservation>,
}

/// Recorded decision for an asset preprocessing candidate (logged to `evidence/10.7/`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AssetPreprocessDecision {
    /// Logical asset URI.
    pub asset_uri: String,
    /// Evaluated pass.
    pub pass: AssetPreprocessPass,
    /// `true` iff the pass is legal under Plan §10.1/§10.2.
    pub allowed: bool,
    /// Recorded proof reference when allowed.
    pub proof_ref: Option<String>,
    /// Human-readable rationale for allowing or refusing the pass.
    pub reason: String,
}

/// Evaluates whether a build-time preprocessing pass is legal for `req`.
#[must_use]
pub fn decide_asset_preprocessing(req: &AssetPreprocessRequest) -> AssetPreprocessDecision {
    let valid_proof = req
        .proof_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let refuse = |reason: String| AssetPreprocessDecision {
        asset_uri: req.asset_uri.clone(),
        pass: req.pass,
        allowed: false,
        proof_ref: None,
        reason,
    };

    match req.pass {
        AssetPreprocessPass::LossySubstitution => refuse(String::from(
            "forbidden by Plan §10.2: never substitute lossier textures or geometry",
        )),
        AssetPreprocessPass::VisualPresetConditioning => {
            if valid_proof.is_none() {
                return refuse(String::from(
                    "missing proof_ref recording visual-preset conditioning provenance and untouched source bytes",
                ));
            }
            if !req.original_retained_for_unknown_profile
                || !req.preserves_public_metadata
                || !req.preserves_response_shape
            {
                return refuse(String::from(
                    "visual-preset conditioning must retain untouched source bytes for parity/CPU/export and preserve metadata",
                ));
            }
            AssetPreprocessDecision {
                asset_uri: req.asset_uri.clone(),
                pass: req.pass,
                allowed: true,
                proof_ref: valid_proof,
                reason: String::from(
                    "allowed for non-parity visual preset GPU stream with untouched source bytes retained for parity, CPU reads, and export",
                ),
            }
        }
        AssetPreprocessPass::VertexIndexReorder => {
            if req.loader_visible_attributes {
                return refuse(String::from(
                    "forbidden: loader-visible geometry attribute/index arrays are public, so reordering is observable",
                ));
            }
            if valid_proof.is_none() {
                return refuse(String::from(
                    "missing proof_ref demonstrating non-observability of vertex/index reordering",
                ));
            }
            if !req.preserves_public_metadata || !req.preserves_response_shape {
                return refuse(String::from(
                    "preprocessing must preserve public metadata and response shape",
                ));
            }
            AssetPreprocessDecision {
                asset_uri: req.asset_uri.clone(),
                pass: req.pass,
                allowed: true,
                proof_ref: valid_proof,
                reason: String::from(
                    "allowed on internal non-loader-visible mesh representation with recorded proof",
                ),
            }
        }
        AssetPreprocessPass::GlbContainerConsolidation => {
            if valid_proof.is_none() {
                return refuse(String::from(
                    "missing proof_ref proving deep semantic equality with runtime glTF parsing",
                ));
            }
            if !req.preserves_public_metadata || !req.preserves_response_shape {
                return refuse(String::from(
                    "GLB consolidation must preserve public metadata and loader response shapes",
                ));
            }
            AssetPreprocessDecision {
                asset_uri: req.asset_uri.clone(),
                pass: req.pass,
                allowed: true,
                proof_ref: valid_proof,
                reason: String::from(
                    "allowed: container-only GLB consolidation preserves loader semantics and metadata",
                ),
            }
        }
        AssetPreprocessPass::TextureCapabilityVariant => {
            if valid_proof.is_none() {
                return refuse(String::from(
                    "missing proof_ref proving texture variant equivalence",
                ));
            }
            if !req.original_retained_for_unknown_profile {
                return refuse(String::from(
                    "Plan §10.2 requires retaining the original texture fallback when capability profile is unknown",
                ));
            }
            if !req.preserves_public_metadata || !req.preserves_response_shape {
                return refuse(String::from(
                    "texture variant must preserve public metadata and response shape",
                ));
            }
            match req.texture_preservation {
                Some(pres) if pres.all_preserved() => AssetPreprocessDecision {
                    asset_uri: req.asset_uri.clone(),
                    pass: req.pass,
                    allowed: true,
                    proof_ref: valid_proof,
                    reason: String::from(
                        "allowed: capability-selected variant preserves mipmaps, block edges, orientation, premultiplication, color conversion, and samplers with original fallback retained",
                    ),
                },
                Some(pres) => {
                    let mut missing = Vec::new();
                    if !pres.mipmaps {
                        missing.push("mipmaps");
                    }
                    if !pres.block_edges {
                        missing.push("block_edges");
                    }
                    if !pres.orientation {
                        missing.push("orientation");
                    }
                    if !pres.premultiplication {
                        missing.push("premultiplication");
                    }
                    if !pres.color_conversion {
                        missing.push("color_conversion");
                    }
                    if !pres.samplers {
                        missing.push("samplers");
                    }
                    refuse(format!(
                        "texture variant fails Plan §10.2 invariants: {}",
                        missing.join(", ")
                    ))
                }
                None => refuse(String::from(
                    "missing TextureVariantPreservation checklist for texture variant pass",
                )),
            }
        }
    }
}

/// Callback phase emitted by an upstream Three.js loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum LoaderEventKind {
    /// Progress notification (`onProgress`).
    OnProgress,
    /// Successful completion (`onLoad`).
    OnLoad,
    /// Failure notification (`onError`).
    OnError,
}

/// Single callback invocation recorded during a loader execution trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LoaderCallbackEvent {
    /// Callback kind.
    pub kind: LoaderEventKind,
    /// Host turn / microtask depth (`0` = synchronous inside `load()` call; `>= 1` = asynchronous).
    pub turn_index: u32,
}

/// Recorded execution trace of a loader invocation for async-contract verification.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AsyncLoaderTrace {
    /// Logical asset URI loaded.
    pub asset_uri: String,
    /// Whether the upstream loader delivers callbacks asynchronously.
    pub originally_async: bool,
    /// Ordered sequence of callback events observed.
    pub events: Vec<LoaderCallbackEvent>,
}

/// Verification result for asynchronous loader callback preservation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AsyncLoaderVerdict {
    /// `true` iff asynchrony and causal callback order were preserved.
    pub valid: bool,
    /// Human-readable contract violations (empty when valid).
    pub violations: Vec<String>,
}

/// Verifies that preprocessing/virtual resolution did not synchronous-ify an originally
/// asynchronous loader and preserved `onProgress -> onLoad | onError` causal order.
#[must_use]
pub fn verify_async_loader_contract(trace: &AsyncLoaderTrace) -> AsyncLoaderVerdict {
    let mut violations = Vec::new();
    let mut prev_turn = 0u32;
    let mut terminal_seen = false;

    for (idx, ev) in trace.events.iter().enumerate() {
        if trace.originally_async && ev.turn_index == 0 {
            violations.push(format!(
                "event #{idx} ({:?}) for '{}' fired synchronously on turn 0 (synchronous-ification forbidden)",
                ev.kind, trace.asset_uri
            ));
        }
        if idx > 0 && ev.turn_index < prev_turn {
            violations.push(format!(
                "event #{idx} ({:?}) turn_index {} regressed below previous turn {}",
                ev.kind, ev.turn_index, prev_turn
            ));
        }
        prev_turn = ev.turn_index;

        if terminal_seen {
            violations.push(format!(
                "event #{idx} ({:?}) fired after terminal onLoad/onError callback for '{}'",
                ev.kind, trace.asset_uri
            ));
        }
        if matches!(ev.kind, LoaderEventKind::OnLoad | LoaderEventKind::OnError) {
            terminal_seen = true;
        }
    }

    if !terminal_seen {
        violations.push(format!(
            "loader trace for '{}' emitted neither onLoad nor onError terminal callback",
            trace.asset_uri
        ));
    }

    AsyncLoaderVerdict {
        valid: violations.is_empty(),
        violations,
    }
}

/// Identity record produced when loading an asset whose raw bytes are deduplicated.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DeduplicatedLoadInstance {
    /// Logical URI requested by the caller.
    pub logical_uri: String,
    /// Content digest of the shared immutable backing bytes.
    pub backing_digest_hex: String,
    /// Distinct runtime identity of the constructed scene/geometry/texture root object.
    pub scene_object_id: u64,
    /// Distinct runtime identity of constructed material(s).
    pub material_id: u64,
    /// Distinct runtime identity of constructed animation/mixer state.
    pub animation_state_id: u64,
    /// Distinct runtime identity of callback/listener registration.
    pub callback_identity_id: u64,
}

/// Verifies that deduplicating identical asset bytes never shares mutable scene objects,
/// materials, animation state, or callback identities across independent loads.
///
/// Returns the number of deduplicated backing-byte groups on success.
pub fn verify_dedupe_isolation(loads: &[DeduplicatedLoadInstance]) -> Result<usize, Vec<String>> {
    let mut violations = Vec::new();
    let mut seen_objects = BTreeSet::new();
    let mut seen_materials = BTreeSet::new();
    let mut seen_animations = BTreeSet::new();
    let mut seen_callbacks = BTreeSet::new();
    let mut backing_groups: BTreeMap<&str, usize> = BTreeMap::new();

    for (idx, inst) in loads.iter().enumerate() {
        if inst.backing_digest_hex.trim().is_empty() {
            violations.push(format!(
                "load #{idx} ('{}') has empty backing_digest_hex",
                inst.logical_uri
            ));
            continue;
        }
        *backing_groups
            .entry(inst.backing_digest_hex.as_str())
            .or_insert(0) += 1;
        if !seen_objects.insert(inst.scene_object_id) {
            violations.push(format!(
                "load #{idx} ('{}') shares mutable scene_object_id={} across deduplicated loads",
                inst.logical_uri, inst.scene_object_id
            ));
        }
        if !seen_materials.insert(inst.material_id) {
            violations.push(format!(
                "load #{idx} ('{}') shares mutable material_id={} across deduplicated loads",
                inst.logical_uri, inst.material_id
            ));
        }
        if !seen_animations.insert(inst.animation_state_id) {
            violations.push(format!(
                "load #{idx} ('{}') shares mutable animation_state_id={} across deduplicated loads",
                inst.logical_uri, inst.animation_state_id
            ));
        }
        if !seen_callbacks.insert(inst.callback_identity_id) {
            violations.push(format!(
                "load #{idx} ('{}') shares callback_identity_id={} across deduplicated loads",
                inst.logical_uri, inst.callback_identity_id
            ));
        }
    }

    if violations.is_empty() {
        Ok(backing_groups.len())
    } else {
        Err(violations)
    }
}

/// Source through which a deployed application can receive previously unseen external assets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ExternalInputSource {
    /// `<input type="file">` or File System Access API.
    FileInput,
    /// Drag-and-drop (`DataTransfer.files`).
    DragDrop,
    /// Query/hash URL parameter pointing to a caller-supplied asset URL.
    UrlParameter,
    /// Open `fetch()` / `XHR` to non-closed URLs.
    DynamicFetch,
    /// Runtime-constructed `data:` or `blob:` URL from external bytes.
    DataUrl,
}

/// Upstream Three.js loader/codec family that may require a runtime decoder or transcoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ReachableLoaderKind {
    /// `GLTFLoader` (JSON/GLB container parser).
    Gltf,
    /// `DRACOLoader` (Draco mesh compression WASM decoder).
    Draco,
    /// `KTX2Loader` (Basis Universal / KTX2 GPU texture transcoder WASM).
    Ktx2,
    /// Legacy `BasisTextureLoader` transcoder.
    Basis,
    /// `MeshoptDecoder` (meshoptimizer geometry/animation WASM decoder).
    Meshopt,
    /// `EXRLoader` (OpenEXR HDR decoder + inflate).
    Exr,
    /// `RGBELoader` / `HDRLoader` (Radiance HDR decoder).
    Rgbe,
    /// `SVGLoader` (SVG path parser).
    Svg,
    /// `OBJLoader` / `MTLLoader`.
    Obj,
    /// `FBXLoader` (binary/ASCII FBX + inflate).
    Fbx,
    /// `TTFLoader` (TrueType/OpenType font parser).
    TtfFont,
}

impl ReachableLoaderKind {
    /// Canonical runtime item identifier consumed by `f3d-conformance` Rule 6 (`incomplete_runtime_closure`).
    #[must_use]
    pub const fn runtime_item_id(self) -> &'static str {
        match self {
            Self::Gltf => "codec:gltf",
            Self::Draco => "codec:draco",
            Self::Ktx2 => "codec:ktx2",
            Self::Basis => "codec:basis",
            Self::Meshopt => "codec:meshopt",
            Self::Exr => "codec:exr",
            Self::Rgbe => "codec:rgbe",
            Self::Svg => "codec:svg",
            Self::Obj => "codec:obj",
            Self::Fbx => "codec:fbx",
            Self::TtfFont => "codec:ttf",
        }
    }

    /// Reference byte footprint `(wasm_bytes, js_bytes)` for separate codec accounting (Plan §13.5).
    #[must_use]
    pub const fn reference_footprint_bytes(self) -> (u64, u64) {
        match self {
            Self::Gltf => (0, 92_000),
            Self::Draco => (275_000, 38_000),
            Self::Ktx2 => (510_000, 44_000),
            Self::Basis => (480_000, 36_000),
            Self::Meshopt => (36_000, 14_000),
            Self::Exr => (0, 68_000),
            Self::Rgbe => (0, 18_000),
            Self::Svg => (0, 52_000),
            Self::Obj => (0, 29_000),
            Self::Fbx => (0, 124_000),
            Self::TtfFont => (0, 64_000),
        }
    }
}

/// Included runtime decoder/transcoder entry with separate byte accounting (Plan §13.5).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RuntimeCodecArtifact {
    /// Canonical runtime item ID (e.g. `codec:draco`).
    pub id: String,
    /// Loader/codec kind.
    pub loader: ReachableLoaderKind,
    /// Estimated Wasm binary bytes attributable strictly to this runtime codec.
    pub estimated_wasm_bytes: u64,
    /// Estimated JS glue/parser bytes attributable strictly to this runtime codec.
    pub estimated_js_bytes: u64,
    /// Reason this codec was included in the runtime closure.
    pub reason: String,
}

/// Inputs to automatic runtime codec inclusion analysis.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CodecClosureInput {
    /// External input surfaces reachable in the application (e.g., file input, drag/drop).
    pub external_input_sources: Vec<ExternalInputSource>,
    /// All loader/codec families reachable in the application's module graph.
    pub reachable_loaders: Vec<ReachableLoaderKind>,
    /// Codecs used strictly by closed build-time static assets.
    pub static_asset_codecs: Vec<ReachableLoaderKind>,
    /// Static assets whose build-time predecode proof succeeded and whose target profile is closed.
    pub predecoded_static_codecs: Vec<ReachableLoaderKind>,
    /// Whether the target GPU capability profile is known and closed at build time.
    pub known_closed_capability_profile: bool,
}

/// Deterministic runtime codec inclusion decision and separate byte accounting report.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CodecClosureReport {
    /// `true` iff any external input surface can supply previously unseen assets at runtime.
    pub accepts_unseen_inputs: bool,
    /// Runtime decoders/transcoders that MUST be shipped in the artifact.
    pub included_codecs: Vec<RuntimeCodecArtifact>,
    /// Canonical runtime item IDs ready to feed into `UpstreamVerifyInputs::included_runtime_items`.
    pub included_runtime_items: Vec<String>,
    /// Total Wasm bytes across included runtime codecs (reported separately from core engine).
    pub total_codec_wasm_bytes: u64,
    /// Total JS bytes across included runtime codecs (reported separately from core engine).
    pub total_codec_js_bytes: u64,
    /// Codecs safely omitted because the app is closed, has no unseen inputs, and all static
    /// assets using them were legally predecoded for a known closed target profile.
    pub omitted_static_only_codecs: Vec<String>,
}

/// Request to gate build-time visual-preset conditioning (`F3D-VQ2.19`) under the
/// FrankenThreeD Honesty & Parity Contract.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VisualConditioningPolicyRequest {
    /// Logical asset URI (e.g. `textures/brick_roughness.png`).
    pub asset_uri: String,
    /// Selected preset name (`"parity"`, `"studio"`, or `"cinematic"`).
    pub visual_preset: String,
    /// True when the source asset bytes remain untouched for `parity`, CPU reads, and glTF export.
    pub retains_source_bytes: bool,
    /// True when conditioned mips/tangents live strictly in a hidden GPU-only bundle stream.
    pub hidden_gpu_only_stream: bool,
    /// 128-bit hex digest of untouched source bytes.
    pub source_digest_hex: String,
    /// 128-bit hex digest of the conditioned GPU-only stream (when computed).
    pub conditioned_digest_hex: Option<String>,
}

/// Recorded policy & provenance verdict for `F3D-VQ2.19` build-time conditioning.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VisualConditioningPolicyDecision {
    /// Logical asset URI.
    pub asset_uri: String,
    /// `true` iff conditioning is admitted for the GPU-only bundle stream.
    pub apply_conditioning: bool,
    /// `true` iff this preset is parity (conditioning MUST stay off).
    pub is_parity: bool,
    /// `false` whenever conditioning is applied (Honesty Rule #7).
    pub allow_parity_benchmark_claim: bool,
    /// Source asset digest logged to build provenance.
    pub source_digest_hex: String,
    /// Conditioned stream digest logged to build provenance (`None` when untouched/parity).
    pub conditioned_digest_hex: Option<String>,
    /// Deterministic rationale.
    pub reason: String,
}

/// Evaluates whether build-time texture/geometry conditioning (`F3D-VQ2.19`) is permitted,
/// guaranteeing zero bytes modified under `parity` and full provenance logging under `studio`/`cinematic`.
#[must_use]
pub fn decide_visual_conditioning(
    req: &VisualConditioningPolicyRequest,
) -> VisualConditioningPolicyDecision {
    let is_parity = req.visual_preset.eq_ignore_ascii_case("parity");
    if is_parity {
        return VisualConditioningPolicyDecision {
            asset_uri: req.asset_uri.clone(),
            apply_conditioning: false,
            is_parity: true,
            allow_parity_benchmark_claim: true,
            source_digest_hex: req.source_digest_hex.clone(),
            conditioned_digest_hex: None,
            reason: String::from(
                "strictly inactive under parity preset: untouched source bytes retained bit-for-bit",
            ),
        };
    }
    let is_known_enhanced = req.visual_preset.eq_ignore_ascii_case("studio")
        || req.visual_preset.eq_ignore_ascii_case("cinematic");
    if !is_known_enhanced {
        return VisualConditioningPolicyDecision {
            asset_uri: req.asset_uri.clone(),
            apply_conditioning: false,
            is_parity: false,
            allow_parity_benchmark_claim: false,
            source_digest_hex: req.source_digest_hex.clone(),
            conditioned_digest_hex: None,
            reason: format!(
                "refused: unrecognized visual preset '{}' (only opt-in 'studio' or 'cinematic' admit conditioning)",
                req.visual_preset
            ),
        };
    }
    if !req.retains_source_bytes || !req.hidden_gpu_only_stream {
        return VisualConditioningPolicyDecision {
            asset_uri: req.asset_uri.clone(),
            apply_conditioning: false,
            is_parity: false,
            allow_parity_benchmark_claim: false,
            source_digest_hex: req.source_digest_hex.clone(),
            conditioned_digest_hex: None,
            reason: String::from(
                "refused: build-time conditioning requires untouched source bytes for CPU/export and a hidden GPU-only stream",
            ),
        };
    }
    VisualConditioningPolicyDecision {
        asset_uri: req.asset_uri.clone(),
        apply_conditioning: true,
        is_parity: false,
        allow_parity_benchmark_claim: false,
        source_digest_hex: req.source_digest_hex.clone(),
        conditioned_digest_hex: req.conditioned_digest_hex.clone(),
        reason: format!(
            "admitted for opt-in '{}' GPU-only stream with untouched source retained",
            req.visual_preset
        ),
    }
}

/// Computes the mandatory runtime codec/transcoder closure for an application.
///
/// Never ships a "please preconvert your model" failure: whenever `external_input_sources`
/// is non-empty, every reachable loader's runtime decoder/transcoder is automatically included.
#[must_use]
pub fn compute_runtime_codec_closure(input: &CodecClosureInput) -> CodecClosureReport {
    let accepts_unseen_inputs = !input.external_input_sources.is_empty();
    let predecoded_set: BTreeSet<ReachableLoaderKind> =
        input.predecoded_static_codecs.iter().copied().collect();

    let mut all_candidates: BTreeSet<ReachableLoaderKind> = BTreeSet::new();
    for &l in &input.reachable_loaders {
        all_candidates.insert(l);
    }
    for &l in &input.static_asset_codecs {
        all_candidates.insert(l);
    }

    let reachable_set: BTreeSet<ReachableLoaderKind> =
        input.reachable_loaders.iter().copied().collect();

    let static_set: BTreeSet<ReachableLoaderKind> =
        input.static_asset_codecs.iter().copied().collect();

    let mut included_codecs = Vec::new();
    let mut included_runtime_items = Vec::new();
    let mut omitted_static_only_codecs = Vec::new();
    let mut total_codec_wasm_bytes = 0u64;
    let mut total_codec_js_bytes = 0u64;

    for loader in all_candidates {
        let id = String::from(loader.runtime_item_id());
        let is_reachable = reachable_set.contains(&loader);
        let is_static_used = static_set.contains(&loader);
        let is_transcoded_texture = matches!(
            loader,
            ReachableLoaderKind::Ktx2 | ReachableLoaderKind::Basis
        );

        let include_reason = if accepts_unseen_inputs && is_reachable {
            Some(format!(
                "mandatory runtime decoder: reachable loader {:?} can receive unseen inputs via {:?}",
                loader, input.external_input_sources
            ))
        } else if is_transcoded_texture
            && (is_static_used || is_reachable)
            && !input.known_closed_capability_profile
        {
            Some(format!(
                "mandatory runtime transcoder: target GPU capability profile is open/unknown for {:?}",
                loader
            ))
        } else if is_static_used && !predecoded_set.contains(&loader) {
            Some(format!(
                "mandatory runtime decoder: static assets using {:?} were not legally predecoded",
                loader
            ))
        } else if is_reachable && !is_static_used && !predecoded_set.contains(&loader) {
            Some(format!(
                "mandatory runtime decoder: reachable loader {:?} has no static predecode proof",
                loader
            ))
        } else {
            None
        };

        if let Some(reason) = include_reason {
            let (wasm_bytes, js_bytes) = loader.reference_footprint_bytes();
            total_codec_wasm_bytes = total_codec_wasm_bytes.saturating_add(wasm_bytes);
            total_codec_js_bytes = total_codec_js_bytes.saturating_add(js_bytes);
            included_runtime_items.push(id.clone());
            included_codecs.push(RuntimeCodecArtifact {
                id,
                loader,
                estimated_wasm_bytes: wasm_bytes,
                estimated_js_bytes: js_bytes,
                reason,
            });
        } else {
            omitted_static_only_codecs.push(id);
        }
    }

    CodecClosureReport {
        accepts_unseen_inputs,
        included_codecs,
        included_runtime_items,
        total_codec_wasm_bytes,
        total_codec_js_bytes,
        omitted_static_only_codecs,
    }
}
