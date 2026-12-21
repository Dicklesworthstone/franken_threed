//! Feature and route manifest types.
//!
//! Enforces the "Four Promises, Never Conflated" discipline and the "No-Cut Rule" (AGENTS.md).
//! Scope is all features and functionality of Three.js r186 (commit 148ef33ecb6d2502ff796d4554abd1549c95d519).

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

/// Pinned Three.js release string.
pub const PINNED_UPSTREAM_RELEASE: &str = "r186";

/// Pinned Three.js source commit hash.
pub const PINNED_UPSTREAM_COMMIT: &str = "148ef33ecb6d2502ff796d4554abd1549c95d519";

/// Schema version for exported [`FeatureManifest`] JSON Schema documents.
pub const FEATURE_MANIFEST_SCHEMA_VERSION: &str = "1.0.0";

/// Exported JSON Schema (Draft 2020-12) for [`FeatureManifest`].
///
/// `f3d-core` owns this schema so the compatibility census generator (01.3), compiler,
/// and conformance crates share one typed contract.
pub const FEATURE_MANIFEST_JSON_SCHEMA: &str = r#"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://frankenthreed.dev/schemas/feature-manifest-1.0.0.json",
  "title": "FeatureManifest",
  "description": "Single Three.js r186 compatibility and execution-route manifest enforcing the Four Promises and No-Cut Rule.",
  "type": "object",
  "additionalProperties": false,
  "required": ["upstream_release", "upstream_commit", "features"],
  "properties": {
    "upstream_release": { "type": "string", "minLength": 1 },
    "upstream_commit": { "type": "string", "pattern": "^[0-9a-f]{40}$" },
    "features": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["symbol", "category", "route", "status", "notes"],
        "properties": {
          "symbol": { "type": "string", "minLength": 1 },
          "category": { "type": "string", "minLength": 1 },
          "route": {
            "type": "string",
            "enum": [
              "Unresolved",
              "SpecializedWebGpu",
              "GeneralWebGpu",
              "RetainedJs",
              "ExactBackend"
            ]
          },
          "status": {
            "type": "string",
            "enum": [
              "Unclassified",
              "Unimplemented",
              "Untested",
              "KnownRegression",
              "Stub",
              "NoOpSubstitute",
              "CandidateRefusalOnValidSource",
              "Verified",
              "HostBlocked"
            ]
          },
          "notes": { "type": ["string", "null"] }
        }
      }
    }
  }
}"#;

/// Returns the canonical JSON Schema document for [`FeatureManifest`].
pub const fn feature_manifest_json_schema() -> &'static str {
    FEATURE_MANIFEST_JSON_SCHEMA
}

/// Execution routes defining implementation ownership (AGENTS.md / Plan §5.1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FeatureRoute {
    /// Symbol has not yet been assigned an execution route (e.g. raw census intake).
    Unresolved,
    /// Verified accelerated Rust/Wasm/WebGPU execution.
    SpecializedWebGpu,
    /// Working WebGPU execution when specialization is unavailable; speed measured independently.
    GeneralWebGpu,
    /// Full component functionality — not a Rust rewrite.
    RetainedJs,
    /// Exact backend behavior and functional compatibility; never counted as new renderer acceleration.
    ExactBackend,
}

impl FeatureRoute {
    /// Human-readable route name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unresolved => "Unresolved",
            Self::SpecializedWebGpu => "Specialized WebGPU",
            Self::GeneralWebGpu => "General WebGPU",
            Self::RetainedJs => "Retained JS / Host Component",
            Self::ExactBackend => "Exact Backend Component",
        }
    }

    /// Parse snake_case route identifier used in `compatibility/three-r186.json`.
    pub fn from_census_str(s: &str) -> Option<Self> {
        match s {
            "unresolved" => Some(Self::Unresolved),
            "specialized_webgpu" => Some(Self::SpecializedWebGpu),
            "general_webgpu" => Some(Self::GeneralWebGpu),
            "retained_js" => Some(Self::RetainedJs),
            "exact_backend" => Some(Self::ExactBackend),
            _ => None,
        }
    }
}

/// Feature compatibility status. Blocking states prevent release closure.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FeatureStatus {
    // === Blocking States (AGENTS.md "The No-Cut Rule") ===
    /// Symbol has not yet been classified into a route.
    Unclassified,
    /// Feature is known but has no working implementation yet.
    Unimplemented,
    /// Implementation exists but has no passing conformance test.
    Untested,
    /// Feature previously passed but has a known regression.
    KnownRegression,
    /// Function or object returns a hollow stub rather than real implementation.
    Stub,
    /// Operation is silently dropped or replaced by a no-op.
    NoOpSubstitute,
    /// The candidate refuses an operation that is valid in the source.
    CandidateRefusalOnValidSource,

    // === Non-Blocking States ===
    /// Implementation passes all acceptance and conformance criteria under its route.
    Verified,
    /// Prerequisite is missing on host, identical to the reference environment.
    HostBlocked,
}

impl FeatureStatus {
    /// True if this status blocks release closure per the No-Cut Rule.
    pub const fn is_blocking(self) -> bool {
        match self {
            Self::Unclassified
            | Self::Unimplemented
            | Self::Untested
            | Self::KnownRegression
            | Self::Stub
            | Self::NoOpSubstitute
            | Self::CandidateRefusalOnValidSource => true,
            Self::Verified | Self::HostBlocked => false,
        }
    }

    /// Parse snake_case status identifier used in `compatibility/three-r186.json`.
    pub fn from_census_str(s: &str) -> Option<Self> {
        match s {
            "unclassified" => Some(Self::Unclassified),
            "unimplemented" => Some(Self::Unimplemented),
            "untested" => Some(Self::Untested),
            "known_regression" => Some(Self::KnownRegression),
            "stub" => Some(Self::Stub),
            "no_op_substitute" => Some(Self::NoOpSubstitute),
            "candidate_refusal_on_valid_source" => Some(Self::CandidateRefusalOnValidSource),
            "verified" => Some(Self::Verified),
            "host_blocked" => Some(Self::HostBlocked),
            _ => None,
        }
    }
}

/// A single feature or symbol record in the compatibility manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FeatureEntry {
    /// Public symbol name or export path (e.g. "three/src/materials/MeshStandardMaterial.js").
    pub symbol: String,
    /// Category family (e.g. "material", "geometry", "loader", "math", "renderer").
    pub category: String,
    /// Assigned execution route.
    pub route: FeatureRoute,
    /// Current verification status.
    pub status: FeatureStatus,
    /// Optional documentation or barrier rationale.
    pub notes: Option<String>,
}

/// Complete compatibility manifest tracking Three.js r186 feature coverage.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FeatureManifest {
    /// Target upstream release.
    pub upstream_release: String,
    /// Target upstream commit hash.
    pub upstream_commit: String,
    /// Pinned inventory of features.
    pub features: Vec<FeatureEntry>,
}

impl Default for FeatureManifest {
    fn default() -> Self {
        Self::new_pinned()
    }
}

impl FeatureManifest {
    /// Create a new empty manifest pinned to the canonical r186 anchor commit.
    pub fn new_pinned() -> Self {
        Self {
            upstream_release: String::from(PINNED_UPSTREAM_RELEASE),
            upstream_commit: String::from(PINNED_UPSTREAM_COMMIT),
            features: Vec::new(),
        }
    }

    /// Add an entry to the manifest.
    pub fn add_feature(&mut self, entry: FeatureEntry) {
        self.features.push(entry);
    }

    /// True if any registered feature is in a blocking state.
    pub fn has_blocking_features(&self) -> bool {
        self.features.iter().any(|f| f.status.is_blocking())
    }

    /// Count features currently in blocking states.
    pub fn count_blocking_features(&self) -> usize {
        self.features
            .iter()
            .filter(|f| f.status.is_blocking())
            .count()
    }

    /// Count features by assigned route.
    pub fn count_by_route(&self, route: FeatureRoute) -> usize {
        self.features.iter().filter(|f| f.route == route).count()
    }

    /// Ingest the generated Three.js r186 census manifest (`compatibility/three-r186.json`) into a typed [`FeatureManifest`].
    #[cfg(feature = "serde")]
    pub fn from_census_json(value: &serde_json::Value) -> Result<Self, crate::error::F3dError> {
        let obj = value
            .as_object()
            .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                message: String::from("census manifest JSON must be an object"),
            })?;
        let upstream = obj
            .get("upstream")
            .and_then(|u| u.as_object())
            .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                message: String::from("census manifest missing 'upstream' object"),
            })?;
        let release_raw = upstream
            .get("release_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                message: String::from("census manifest missing 'upstream.release_name'"),
            })?;
        let upstream_release = release_raw.strip_prefix("Three.js ").unwrap_or(release_raw);
        let upstream_commit = upstream
            .get("source_commit")
            .and_then(|v| v.as_str())
            .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                message: String::from("census manifest missing 'upstream.source_commit'"),
            })?;
        let records = obj
            .get("records")
            .and_then(|r| r.as_array())
            .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                message: String::from("census manifest missing 'records' array"),
            })?;

        let mut features = Vec::with_capacity(records.len());
        for (idx, rec) in records.iter().enumerate() {
            let r = rec
                .as_object()
                .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                    message: alloc::format!("census record[{idx}] must be an object"),
                })?;
            let symbol = r
                .get("id")
                .or_else(|| r.get("symbol"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                    message: alloc::format!("census record[{idx}] missing 'id'/'symbol'"),
                })?;
            let category = r
                .get("family_hint")
                .and_then(|v| v.as_str())
                .unwrap_or("other");
            let route_str = r
                .get("owner_route")
                .and_then(|v| v.as_str())
                .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                    message: alloc::format!("census record[{idx}] missing 'owner_route'"),
                })?;
            let route = FeatureRoute::from_census_str(route_str).ok_or_else(|| {
                crate::error::F3dError::ManifestValidation {
                    message: alloc::format!(
                        "census record[{idx}] has unknown owner_route '{route_str}'"
                    ),
                }
            })?;
            let status_str = r
                .get("functional_status")
                .and_then(|v| v.as_str())
                .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                    message: alloc::format!("census record[{idx}] missing 'functional_status'"),
                })?;
            let status = FeatureStatus::from_census_str(status_str).ok_or_else(|| {
                crate::error::F3dError::ManifestValidation {
                    message: alloc::format!(
                        "census record[{idx}] has unknown functional_status '{status_str}'"
                    ),
                }
            })?;
            let source_path = r.get("source_path").and_then(|v| v.as_str());
            let notes = source_path.map(String::from);

            features.push(FeatureEntry {
                symbol: String::from(symbol),
                category: String::from(category),
                route,
                status,
                notes,
            });
        }

        Ok(Self {
            upstream_release: String::from(upstream_release),
            upstream_commit: String::from(upstream_commit),
            features,
        })
    }
}
