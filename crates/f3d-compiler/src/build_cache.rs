//! Content-addressed semantic build cache and deterministic rebuild verification
//! (`F3D-10.6`, Plan §10.6 / §16.9).
//!
//! Keeps caching strictly inside the compiler/CLI (no daemon or build service):
//! - Keys every build unit on its complete semantic inputs using length-prefixed
//!   domain-separated 128-bit hashing so field-boundary collisions are impossible.
//! - Separates content-addressed units (`IslandKernel`, `MaterialVariantWgsl`,
//!   `PreprocessedAsset`, `ApplicationEnvelope`) so a material color-only edit
//!   rebuilds only the affected material variant while hitting 100% of island kernels
//!   and preprocessed assets.
//! - Guarantees zero stale cache hits across ABI/layout bumps, compiler/upstream
//!   updates, toolchain/feature changes, shader-option changes, or admission changes.
//! - Verifies deterministic rebuilds by comparing two independent artifact manifests.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::route::VisualPresetMode;

/// Complete semantic inputs shared across a compilation invocation (Plan §10.6).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticBuildInputs {
    /// Compiler crate revision / git hash.
    pub compiler_revision: String,
    /// Pinned upstream Three.js source commit (r186: `148ef33ecb6d2502ff796d4554abd1549c95d519`).
    pub upstream_commit: String,
    /// Pinned Rust toolchain identifier (e.g. `nightly-2026-08-31`).
    pub toolchain: String,
    /// Target features (e.g. `["simd128"]`); canonicalized before hashing.
    pub target_features: Vec<String>,
    /// ABI and linear-memory layout schema version (Plan §5.2/§5.3).
    pub abi_layout_version: String,
    /// Selected visual preset (`parity`, `studio`, `cinematic`) so preset builds never collide in cache.
    pub visual_preset: VisualPresetMode,
    /// Shader compilation/lowering options (canonicalized via `BTreeMap`).
    pub shader_options: BTreeMap<String, String>,
    /// Compiler admission/route profile (e.g. `forced-new-backend`, `functional`).
    pub admission_profile: String,
    /// Content digest of the ingested module graph bundle (`F3D-04.1`).
    pub module_graph_hash: String,
    /// Content digest of the closed asset manifest (`F3D-10.1`).
    pub asset_manifest_hash: String,
}

/// Content-addressed build unit granularity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum BuildUnitKind {
    /// Per-island specialized Rust/Wasm kernel.
    IslandKernel,
    /// Per-material-variant lowered WGSL shader artifact.
    MaterialVariantWgsl,
    /// Per-asset preprocessed binary/container blob.
    PreprocessedAsset,
    /// Final application envelope binding module graph, manifest, kernels, and shaders.
    ApplicationEnvelope,
}

/// Descriptor for one content-addressed build unit.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BuildUnitSpec {
    /// Granular unit kind.
    pub kind: BuildUnitKind,
    /// Stable logical unit name (e.g. `island:marching_cubes`, `material:toon_dotted`).
    pub unit_id: String,
    /// Content digest of this unit's own semantic inputs (IR, material params, or asset bytes).
    pub unit_content_hash: String,
}

/// Cache lookup status for a build unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CacheHitStatus {
    /// Unit satisfied directly from content-addressed cache.
    Hit,
    /// Unit missed cache and had to be rebuilt.
    Miss,
}

/// Structured cache event emitted per evaluated unit (archived under `evidence/10.6/`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CacheEvent {
    /// Logical unit identifier.
    pub unit_id: String,
    /// Unit kind.
    pub kind: BuildUnitKind,
    /// Derived 128-bit hex content-addressed key.
    pub key: String,
    /// Hit or miss.
    pub status: CacheHitStatus,
    /// Deterministic explanation of why the unit hit or missed.
    pub reason: String,
}

/// Cached output metadata + payload digest stored for one content-addressed unit.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CachedBuildUnit {
    /// Logical unit identifier.
    pub unit_id: String,
    /// Unit kind.
    pub kind: BuildUnitKind,
    /// Derived 128-bit hex key.
    pub key: String,
    /// Deterministic 128-bit hex digest of the emitted artifact bytes.
    pub output_digest: String,
    /// Emitted artifact size in bytes.
    pub output_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
struct UnitKeyFingerprint {
    key: String,
    unit_content_hash: String,
    abi_layout_version: String,
    visual_preset: VisualPresetMode,
    compiler_revision: String,
    upstream_commit: String,
    toolchain: String,
    target_features: Vec<String>,
    shader_options: BTreeMap<String, String>,
    admission_profile: String,
    module_graph_hash: String,
    asset_manifest_hash: String,
}

/// Default maximum cached unit entries retained in `BuildUnitCache`.
pub const DEFAULT_BUILD_CACHE_MAX_ENTRIES: usize = 4096;

/// Bounded in-process content-addressed build cache (`F3D-10.6`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BuildUnitCache {
    max_entries: usize,
    entries: BTreeMap<String, CachedBuildUnit>,
    insertion_order: VecDeque<String>,
    last_by_unit: BTreeMap<(BuildUnitKind, String), UnitKeyFingerprint>,
}

impl Default for BuildUnitCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_BUILD_CACHE_MAX_ENTRIES)
    }
}

impl BuildUnitCache {
    /// Creates an empty content-addressed build cache with `DEFAULT_BUILD_CACHE_MAX_ENTRIES`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty bounded content-addressed build cache retaining at most `max_entries`.
    #[must_use]
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: BTreeMap::new(),
            insertion_order: VecDeque::new(),
            last_by_unit: BTreeMap::new(),
        }
    }

    /// Returns the configured maximum entry capacity.
    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Returns the total number of distinct cached unit entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up `unit` under `inputs`; on cache miss invokes `build_bytes` to produce
    /// the deterministic artifact bytes, inserts the result (evicting oldest if full),
    /// and logs the exact miss reason.
    pub fn get_or_build<F>(
        &mut self,
        inputs: &SemanticBuildInputs,
        unit: &BuildUnitSpec,
        build_bytes: F,
    ) -> (CachedBuildUnit, CacheEvent)
    where
        F: FnOnce() -> Vec<u8>,
    {
        let key = derive_unit_cache_key(inputs, unit);
        let fp = snapshot_fingerprint(inputs, unit, &key);
        let unit_key = (unit.kind, unit.unit_id.clone());

        if let Some(existing) = self.entries.get(&key).cloned() {
            self.last_by_unit.insert(unit_key, fp);
            let ev = CacheEvent {
                unit_id: unit.unit_id.clone(),
                kind: unit.kind,
                key,
                status: CacheHitStatus::Hit,
                reason: String::from("exact_semantic_key_match"),
            };
            return (existing, ev);
        }

        let reason = match self.last_by_unit.get(&unit_key) {
            None => String::from("cold_miss"),
            Some(prev) if prev.key == key => String::from("evicted_capacity_miss"),
            Some(prev) => classify_miss_reason(unit.kind, prev, &fp),
        };

        let bytes = build_bytes();
        let output_digest = hash_bytes_hex128(b"f3d.artifact.v1", &bytes);
        let built = CachedBuildUnit {
            unit_id: unit.unit_id.clone(),
            kind: unit.kind,
            key: key.clone(),
            output_digest,
            output_bytes: bytes.len(),
        };
        let cap = self.max_entries.max(1);
        while self.entries.len() >= cap {
            if let Some(oldest_key) = self.insertion_order.pop_front() {
                self.entries.remove(&oldest_key);
            } else {
                break;
            }
        }
        self.entries.insert(key.clone(), built.clone());
        self.insertion_order.push_back(key.clone());
        self.last_by_unit.insert(unit_key, fp);

        let ev = CacheEvent {
            unit_id: unit.unit_id.clone(),
            kind: unit.kind,
            key,
            status: CacheHitStatus::Miss,
            reason,
        };
        (built, ev)
    }
}

/// Computes the deterministic 128-bit hex cache key for `unit` from its complete relevant
/// semantic inputs (Plan §10.6).
///
/// Key scoping guarantees:
/// - `IslandKernel`: keyed on compiler/upstream/toolchain/target_features/ABI/admission +
///   `unit_content_hash` (isolated from unrelated material color edits or asset swaps).
/// - `MaterialVariantWgsl`: keyed on compiler/upstream/ABI/shader_options +
///   `unit_content_hash` (rebuilt on color/shader/ABI changes without touching kernels).
/// - `PreprocessedAsset`: keyed on compiler/upstream/ABI + `unit_content_hash`.
/// - `ApplicationEnvelope`: keyed on EVERY field of `SemanticBuildInputs` + `unit_content_hash`.
#[must_use]
pub fn derive_unit_cache_key(inputs: &SemanticBuildInputs, unit: &BuildUnitSpec) -> String {
    let mut h = DualFnv128::new(b"f3d.build_cache_key.v1");
    h.field(b"kind", unit_kind_tag(unit.kind).as_bytes());
    h.field(b"unit_id", unit.unit_id.as_bytes());
    h.field(b"unit_content_hash", unit.unit_content_hash.as_bytes());
    h.field(b"compiler_revision", inputs.compiler_revision.as_bytes());
    h.field(b"upstream_commit", inputs.upstream_commit.as_bytes());
    // Every unit binds ABI/layout version and visual preset so layout bumps or
    // parity/studio/cinematic switches can never produce a stale cache hit:
    h.field(b"abi_layout_version", inputs.abi_layout_version.as_bytes());
    h.field(b"visual_preset", inputs.visual_preset.as_str().as_bytes());

    let canonical_features = canonicalize_features(&inputs.target_features);

    match unit.kind {
        BuildUnitKind::IslandKernel => {
            h.field(b"toolchain", inputs.toolchain.as_bytes());
            for feat in &canonical_features {
                h.field(b"target_feature", feat.as_bytes());
            }
            h.field(b"admission_profile", inputs.admission_profile.as_bytes());
        }
        BuildUnitKind::MaterialVariantWgsl => {
            for (k, v) in &inputs.shader_options {
                h.field(b"shader_opt_k", k.as_bytes());
                h.field(b"shader_opt_v", v.as_bytes());
            }
            h.field(b"admission_profile", inputs.admission_profile.as_bytes());
        }
        BuildUnitKind::PreprocessedAsset => {
            // Asset preprocessing binds compiler/upstream/ABI/admission_profile + asset content hash.
            h.field(b"admission_profile", inputs.admission_profile.as_bytes());
        }
        BuildUnitKind::ApplicationEnvelope => {
            h.field(b"toolchain", inputs.toolchain.as_bytes());
            for feat in &canonical_features {
                h.field(b"target_feature", feat.as_bytes());
            }
            for (k, v) in &inputs.shader_options {
                h.field(b"shader_opt_k", k.as_bytes());
                h.field(b"shader_opt_v", v.as_bytes());
            }
            h.field(b"admission_profile", inputs.admission_profile.as_bytes());
            h.field(b"module_graph_hash", inputs.module_graph_hash.as_bytes());
            h.field(
                b"asset_manifest_hash",
                inputs.asset_manifest_hash.as_bytes(),
            );
        }
    }

    h.finish_hex()
}

/// Canonical manifest of deterministic build artifacts emitted by one build run.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BuildArtifactManifest {
    /// Logical label of the build (e.g. `h1-run-1`).
    pub build_label: String,
    /// Map of `artifact_path -> 128-bit hex digest`.
    pub artifact_digests: BTreeMap<String, String>,
    /// Nondeterministic fields explicitly stripped/omitted (e.g. `build_timestamp`).
    pub stripped_nondeterministic_inputs: Vec<String>,
}

/// Mismatch record when two builds from identical semantic inputs diverge.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArtifactDigestMismatch {
    /// Logical artifact path that differed.
    pub artifact_path: String,
    /// Digest in build A (if present).
    pub digest_a: Option<String>,
    /// Digest in build B (if present).
    pub digest_b: Option<String>,
}

/// Result of comparing two independent builds for determinism (Plan §10.6).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DeterminismCheckReport {
    /// `true` iff every emitted artifact digest matched identically across both runs.
    pub deterministic: bool,
    /// Total distinct artifacts compared.
    pub total_artifacts: usize,
    /// Any mismatched or missing/extra artifacts (empty when deterministic).
    pub mismatches: Vec<ArtifactDigestMismatch>,
    /// Full manifest A retained as failure artifact when nondeterministic.
    pub manifest_a: BuildArtifactManifest,
    /// Full manifest B retained as failure artifact when nondeterministic.
    pub manifest_b: BuildArtifactManifest,
}

/// Compares two build artifact manifests produced from identical semantic inputs.
#[must_use]
pub fn verify_deterministic_rebuild(
    run_a: &BuildArtifactManifest,
    run_b: &BuildArtifactManifest,
) -> DeterminismCheckReport {
    let mut all_paths = alloc::collections::BTreeSet::new();
    for k in run_a.artifact_digests.keys() {
        all_paths.insert(k.as_str());
    }
    for k in run_b.artifact_digests.keys() {
        all_paths.insert(k.as_str());
    }

    let mut mismatches = Vec::new();
    for path in &all_paths {
        let da = run_a.artifact_digests.get(*path);
        let db = run_b.artifact_digests.get(*path);
        if da != db {
            mismatches.push(ArtifactDigestMismatch {
                artifact_path: String::from(*path),
                digest_a: da.cloned(),
                digest_b: db.cloned(),
            });
        }
    }

    DeterminismCheckReport {
        deterministic: !all_paths.is_empty() && mismatches.is_empty(),
        total_artifacts: all_paths.len(),
        mismatches,
        manifest_a: run_a.clone(),
        manifest_b: run_b.clone(),
    }
}

/// Computes a deterministic 128-bit domain-separated hex digest over arbitrary bytes.
#[must_use]
pub fn hash_bytes_hex128(domain: &[u8], bytes: &[u8]) -> String {
    let mut h = DualFnv128::new(domain);
    h.field(b"payload", bytes);
    h.finish_hex()
}

fn canonicalize_features(features: &[String]) -> Vec<String> {
    let mut out = features.to_vec();
    out.sort();
    out.dedup();
    out
}

fn unit_kind_tag(kind: BuildUnitKind) -> &'static str {
    match kind {
        BuildUnitKind::IslandKernel => "island_kernel",
        BuildUnitKind::MaterialVariantWgsl => "material_variant_wgsl",
        BuildUnitKind::PreprocessedAsset => "preprocessed_asset",
        BuildUnitKind::ApplicationEnvelope => "application_envelope",
    }
}

fn snapshot_fingerprint(
    inputs: &SemanticBuildInputs,
    unit: &BuildUnitSpec,
    key: &str,
) -> UnitKeyFingerprint {
    UnitKeyFingerprint {
        key: String::from(key),
        unit_content_hash: unit.unit_content_hash.clone(),
        abi_layout_version: inputs.abi_layout_version.clone(),
        visual_preset: inputs.visual_preset,
        compiler_revision: inputs.compiler_revision.clone(),
        upstream_commit: inputs.upstream_commit.clone(),
        toolchain: inputs.toolchain.clone(),
        target_features: canonicalize_features(&inputs.target_features),
        shader_options: inputs.shader_options.clone(),
        admission_profile: inputs.admission_profile.clone(),
        module_graph_hash: inputs.module_graph_hash.clone(),
        asset_manifest_hash: inputs.asset_manifest_hash.clone(),
    }
}

fn classify_miss_reason(
    kind: BuildUnitKind,
    prev: &UnitKeyFingerprint,
    curr: &UnitKeyFingerprint,
) -> String {
    let mut reasons = Vec::new();
    if prev.abi_layout_version != curr.abi_layout_version {
        reasons.push("abi_layout_version_changed");
    }
    if prev.visual_preset != curr.visual_preset {
        reasons.push("visual_preset_changed");
    }
    if prev.compiler_revision != curr.compiler_revision {
        reasons.push("compiler_revision_changed");
    }
    if prev.upstream_commit != curr.upstream_commit {
        reasons.push("upstream_commit_changed");
    }
    if prev.unit_content_hash != curr.unit_content_hash {
        reasons.push("unit_content_changed");
    }
    if matches!(
        kind,
        BuildUnitKind::IslandKernel | BuildUnitKind::ApplicationEnvelope
    ) {
        if prev.toolchain != curr.toolchain {
            reasons.push("toolchain_changed");
        }
        if prev.target_features != curr.target_features {
            reasons.push("target_features_changed");
        }
    }
    if matches!(
        kind,
        BuildUnitKind::MaterialVariantWgsl | BuildUnitKind::ApplicationEnvelope
    ) && prev.shader_options != curr.shader_options
    {
        reasons.push("shader_options_changed");
    }
    if prev.admission_profile != curr.admission_profile {
        reasons.push("admission_profile_changed");
    }
    if matches!(kind, BuildUnitKind::ApplicationEnvelope) {
        if prev.module_graph_hash != curr.module_graph_hash {
            reasons.push("module_graph_changed");
        }
        if prev.asset_manifest_hash != curr.asset_manifest_hash {
            reasons.push("asset_manifest_changed");
        }
    }
    if reasons.is_empty() {
        String::from("semantic_key_changed")
    } else {
        reasons.join("+")
    }
}

/// Dual-lane 128-bit FNV-1a hasher with length-prefixed tagged fields.
struct DualFnv128 {
    h0: u64,
    h1: u64,
}

impl DualFnv128 {
    fn new(domain: &[u8]) -> Self {
        let mut s = Self {
            h0: 0xcbf2_9ce4_8422_2325,
            h1: 0x8422_2325_cbf2_9ce4,
        };
        s.field(b"domain", domain);
        s
    }

    fn write_raw(&mut self, bytes: &[u8]) {
        const PRIME0: u64 = 0x0000_0100_0000_01b3;
        const PRIME1: u64 = 0x0000_0100_0000_01d5;
        for &b in bytes {
            self.h0 ^= u64::from(b);
            self.h0 = self.h0.wrapping_mul(PRIME0);
            self.h1 ^= u64::from(b).wrapping_add(0x9e);
            self.h1 = self.h1.wrapping_mul(PRIME1).rotate_left(7);
        }
    }

    fn field(&mut self, tag: &[u8], value: &[u8]) {
        self.write_raw(&(tag.len() as u64).to_le_bytes());
        self.write_raw(tag);
        self.write_raw(&(value.len() as u64).to_le_bytes());
        self.write_raw(value);
    }

    fn finish_hex(self) -> String {
        format!("{:016x}{:016x}", self.h0, self.h1)
    }
}
