//! Strict standalone closure diagnostics, external model index locking,
//! resource/expansion limits, path-traversal rejection, and sandboxed capture
//! network allowlist enforcement (`F3D-10.4` / `jlu.4`, Plan §10.5, §10.6, §3.5).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::manifest::{AssetManifest, AssetSourceSpan, normalize_logical_path};

/// Classification of a URL or dynamic-import expression discovered during analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UrlExprClass {
    /// Static string literal resolved at compile time.
    Literal(String),
    /// Bounded finite set of candidate URLs (e.g. switch/table/template over finite literals).
    FiniteSet(Vec<String>),
    /// Unresolvable dynamic expression (e.g. arbitrary user variable or runtime fetch URL).
    Unresolvable {
        /// Source text excerpt of the unresolvable expression.
        expr: String,
    },
}

/// One discovered URL / dynamic-import site audited during strict closure analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UrlReferenceSite {
    /// Exact source location of the expression.
    pub span: AssetSourceSpan,
    /// Classification of the expression.
    pub class: UrlExprClass,
    /// True if this is an ESM `import(...)` rather than a resource/fetch URL.
    pub is_dynamic_import: bool,
}

/// Configurable safety bounds preventing unbounded asset/memory/shader expansion (`F3D-10.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClosureLimits {
    /// Maximum number of assets permitted in one package.
    pub max_asset_count: usize,
    /// Maximum cumulative encoded bytes across the asset pack.
    pub max_total_bytes: u64,
    /// Maximum decompressed payload bytes allowed for compressed assets (e.g. gzip/USDZ/KTX2).
    pub max_decompressed_bytes: u64,
    /// Maximum vertex count allowed in a single geometry asset.
    pub max_vertex_count: u64,
    /// Maximum index count allowed in a single geometry asset.
    pub max_index_count: u64,
    /// Maximum shader source byte length allowed in one program.
    pub max_shader_bytes: u64,
}

impl Default for ClosureLimits {
    fn default() -> Self {
        Self {
            max_asset_count: 2_048,
            max_total_bytes: 256 * 1024 * 1024,
            max_decompressed_bytes: 512 * 1024 * 1024,
            max_vertex_count: 50_000_000,
            max_index_count: 150_000_000,
            max_shader_bytes: 2 * 1024 * 1024,
        }
    }
}

/// Resource sizing telemetry fed into [`validate_strict_closure`] for limit enforcement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClosureUsageStats {
    /// Largest single asset decompressed byte size observed.
    pub peak_decompressed_bytes: u64,
    /// Largest single geometry vertex count observed.
    pub peak_vertex_count: u64,
    /// Largest single geometry index count observed.
    pub peak_index_count: u64,
    /// Largest single shader source byte length observed.
    pub peak_shader_bytes: u64,
}

/// Content-pinned lock record for an external model index (e.g. Sponza Khronos model index).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExternalIndexLock {
    /// Original external index URL referenced by the source application.
    pub index_url: String,
    /// Content hash pinning the exact index JSON bytes embedded into the build.
    pub pinned_index_hash: String,
    /// Selected model logical URIs resolved from this index and embedded in the manifest.
    pub locked_entries: Vec<String>,
    /// True if a mutable branch ref (`main`/`master`/`HEAD`) remains unlocked in output.
    pub leaves_mutable_branch_url: bool,
}

/// Sandboxed capture network allowlist & credential isolation policy (`F3D-10.4`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptureNetworkPolicy {
    /// Explicitly allowed origins (`scheme://host[:port]`), e.g. project dev server + pinned asset CDN.
    pub allowed_origins: BTreeSet<String>,
    /// Whether private-network / loopback / link-local / cloud-metadata hosts are blocked (MUST be true by default).
    pub block_private_networks: bool,
    /// Whether cookies/credentials/Authorization headers are stripped/refused (MUST be true).
    pub forbid_credentials: bool,
}

impl Default for CaptureNetworkPolicy {
    fn default() -> Self {
        Self {
            allowed_origins: BTreeSet::new(),
            block_private_networks: true,
            forbid_credentials: true,
        }
    }
}

/// Disposition returned by [`CaptureNetworkPolicy::evaluate_request`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CaptureRequestDisposition {
    /// Permitted because origin is explicitly allowlisted, non-private, and credential-free.
    Allowed,
    /// Blocked with an explicit security/policy reason.
    Blocked(String),
}

impl CaptureNetworkPolicy {
    /// Evaluates a single network request captured during sandboxed build-time discovery.
    #[must_use]
    pub fn evaluate_request(
        &self,
        url: &str,
        has_credentials: bool,
    ) -> CaptureRequestDisposition {
        if self.forbid_credentials && has_credentials {
            return CaptureRequestDisposition::Blocked(format!(
                "credentials/cookies forbidden during sandboxed capture for '{url}'"
            ));
        }

        let Some((scheme, rest)) = url.split_once("://") else {
            return CaptureRequestDisposition::Blocked(format!(
                "missing or non-network scheme in '{url}'"
            ));
        };
        if scheme != "http" && scheme != "https" {
            return CaptureRequestDisposition::Blocked(format!(
                "disallowed scheme '{scheme}' in '{url}'"
            ));
        }

        let authority = rest.split('/').next().unwrap_or("");
        if authority.contains('@') {
            return CaptureRequestDisposition::Blocked(format!(
                "embedded userinfo credentials forbidden in '{url}'"
            ));
        }
        let host = strip_port(authority);
        let origin = format!("{scheme}://{authority}");

        if self.block_private_networks && is_private_or_metadata_host(host) {
            return CaptureRequestDisposition::Blocked(format!(
                "private-network/loopback/metadata host '{host}' blocked during sandboxed capture"
            ));
        }

        if !self.allowed_origins.contains(&origin) {
            return CaptureRequestDisposition::Blocked(format!(
                "origin '{origin}' is outside declared project/asset allowlist"
            ));
        }

        CaptureRequestDisposition::Allowed
    }
}

/// Project root confinement policy rejecting path traversal and out-of-root file references.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PathPolicy {
    /// Allowed canonical project root prefixes (POSIX style, e.g. `"/dp/app"`).
    pub allowed_roots: Vec<String>,
}

impl PathPolicy {
    /// Verifies that `candidate_path` contains no traversal escapes and lies strictly
    /// inside one of `allowed_roots`.
    pub fn validate_path(&self, candidate_path: &str) -> Result<String, String> {
        if candidate_path.contains('\0') || candidate_path.contains('\\') {
            return Err(format!(
                "rejected path containing null byte or backslash: '{candidate_path}'"
            ));
        }
        let leading_slash = candidate_path.starts_with('/');
        let norm = normalize_logical_path(candidate_path)
            .map_err(|_| format!("path traversal rejected: '{candidate_path}'"))?;
        let canonical = if leading_slash {
            format!("/{norm}")
        } else {
            norm
        };

        for root in &self.allowed_roots {
            let root_norm = normalize_logical_path(root)
                .map_err(|_| format!("invalid allowed root '{root}'"))?;
            let root_canon = if root.starts_with('/') {
                format!("/{root_norm}")
            } else {
                root_norm
            };
            if canonical == root_canon
                || (canonical.starts_with(&root_canon)
                    && canonical.as_bytes().get(root_canon.len()) == Some(&b'/'))
            {
                return Ok(canonical);
            }
        }

        Err(format!(
            "path '{candidate_path}' (canonical '{canonical}') lies outside declared project roots"
        ))
    }
}

/// Structured strict-closure failure item.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClosureViolation {
    /// Category (`unresolvable_url`, `unresolvable_dynamic_import`, `missing_manifest_asset`,
    /// `mutable_external_index`, `limit_exceeded`, `path_traversal`).
    pub kind: String,
    /// Optional source span where the violation originated.
    pub span: Option<AssetSourceSpan>,
    /// Detailed explanation.
    pub detail: String,
    /// Actionable remediation hint (e.g. networked/module mode or index locking).
    pub hint: String,
}

/// Complete report emitted by [`validate_strict_closure`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrictClosureReport {
    /// True iff zero violations were found and strict standalone packaging may proceed.
    pub closed: bool,
    /// Total URL/dynamic-import reference sites audited.
    pub audited_references: usize,
    /// Total external index locks audited.
    pub audited_external_indexes: usize,
    /// Violations blocking strict standalone closure.
    pub violations: Vec<ClosureViolation>,
}

/// Validates that an application's resource graph, external model indexes, resource limits,
/// and embedded paths satisfy strict standalone closure (`F3D-10.4`).
#[must_use]
pub fn validate_strict_closure(
    manifest: &AssetManifest,
    references: &[UrlReferenceSite],
    external_indexes: &[ExternalIndexLock],
    limits: &ClosureLimits,
    usage: &ClosureUsageStats,
    path_policy: &PathPolicy,
    embedded_source_paths: &[String],
) -> StrictClosureReport {
    let mut violations = Vec::new();

    // 1. URL & dynamic import classification
    for site in references {
        match &site.class {
            UrlExprClass::Unresolvable { expr } => {
                let kind = if site.is_dynamic_import {
                    "unresolvable_dynamic_import"
                } else {
                    "unresolvable_url"
                };
                violations.push(ClosureViolation {
                    kind: String::from(kind),
                    span: Some(site.span.clone()),
                    detail: format!(
                        "strict standalone closure cannot resolve dynamic expression '{expr}' at {}:{}:{}",
                        site.span.file, site.span.line, site.span.column
                    ),
                    hint: String::from(
                        "replace with a static/finite URL table, provide an explicit closure manifest, or build in networked/module mode",
                    ),
                });
            }
            UrlExprClass::Literal(uri) => {
                check_manifest_contains(manifest, uri, &site.span, &mut violations);
            }
            UrlExprClass::FiniteSet(uris) => {
                for uri in uris {
                    check_manifest_contains(manifest, uri, &site.span, &mut violations);
                }
            }
        }
    }

    // 2. External model index locking (Sponza rule: no unlocked mutable branch URLs!)
    for lock in external_indexes {
        if lock.leaves_mutable_branch_url || contains_mutable_branch_ref(&lock.index_url) && lock.pinned_index_hash.trim().is_empty() {
            violations.push(ClosureViolation {
                kind: String::from("mutable_external_index"),
                span: None,
                detail: format!(
                    "external model index '{}' leaves a mutable branch URL unlocked in standalone output",
                    lock.index_url
                ),
                hint: String::from(
                    "pin the external index content hash and embed all selected model entries",
                ),
            });
        } else if lock.pinned_index_hash.trim().is_empty() {
            violations.push(ClosureViolation {
                kind: String::from("mutable_external_index"),
                span: None,
                detail: format!("external model index '{}' has an empty pinned_index_hash", lock.index_url),
                hint: String::from("record the content digest of the fetched index JSON"),
            });
        }
        for entry in &lock.locked_entries {
            if manifest.get(entry).is_none() {
                violations.push(ClosureViolation {
                    kind: String::from("missing_manifest_asset"),
                    span: None,
                    detail: format!(
                        "locked external index '{}' references entry '{}' missing from AssetManifest",
                        lock.index_url, entry
                    ),
                    hint: String::from("embed all locked external index entries into AssetManifest"),
                });
            }
        }
    }

    // 3. Resource & expansion limits
    if manifest.len() > limits.max_asset_count {
        violations.push(limit_violation(
            "max_asset_count",
            manifest.len() as u64,
            limits.max_asset_count as u64,
        ));
    }
    let total_bytes = manifest.total_deduplicated_bytes();
    if total_bytes > limits.max_total_bytes {
        violations.push(limit_violation(
            "max_total_bytes",
            total_bytes,
            limits.max_total_bytes,
        ));
    }
    if usage.peak_decompressed_bytes > limits.max_decompressed_bytes {
        violations.push(limit_violation(
            "max_decompressed_bytes",
            usage.peak_decompressed_bytes,
            limits.max_decompressed_bytes,
        ));
    }
    if usage.peak_vertex_count > limits.max_vertex_count {
        violations.push(limit_violation(
            "max_vertex_count",
            usage.peak_vertex_count,
            limits.max_vertex_count,
        ));
    }
    if usage.peak_index_count > limits.max_index_count {
        violations.push(limit_violation(
            "max_index_count",
            usage.peak_index_count,
            limits.max_index_count,
        ));
    }
    if usage.peak_shader_bytes > limits.max_shader_bytes {
        violations.push(limit_violation(
            "max_shader_bytes",
            usage.peak_shader_bytes,
            limits.max_shader_bytes,
        ));
    }

    // 4. Path-traversal & project-root confinement
    for p in embedded_source_paths {
        if let Err(err) = path_policy.validate_path(p) {
            violations.push(ClosureViolation {
                kind: String::from("path_traversal"),
                span: None,
                detail: err,
                hint: String::from(
                    "restrict embedded files to declared project roots and reject '..' escapes",
                ),
            });
        }
    }

    StrictClosureReport {
        closed: violations.is_empty(),
        audited_references: references.len(),
        audited_external_indexes: external_indexes.len(),
        violations,
    }
}

fn check_manifest_contains(
    manifest: &AssetManifest,
    raw_uri: &str,
    span: &AssetSourceSpan,
    violations: &mut Vec<ClosureViolation>,
) {
    match normalize_logical_path(raw_uri) {
        Ok(norm) => {
            if manifest.get(&norm).is_none() {
                violations.push(ClosureViolation {
                    kind: String::from("missing_manifest_asset"),
                    span: Some(span.clone()),
                    detail: format!(
                        "referenced asset '{raw_uri}' (normalized '{norm}') at {}:{}:{} is missing from AssetManifest",
                        span.file, span.line, span.column
                    ),
                    hint: String::from("add the resolved asset to AssetManifest or use networked mode"),
                });
            }
        }
        Err(_) => {
            violations.push(ClosureViolation {
                kind: String::from("path_traversal"),
                span: Some(span.clone()),
                detail: format!(
                    "referenced asset '{raw_uri}' at {}:{}:{} escapes logical root",
                    span.file, span.line, span.column
                ),
                hint: String::from("keep resource paths inside the project root"),
            });
        }
    }
}

fn limit_violation(name: &str, observed: u64, limit: u64) -> ClosureViolation {
    ClosureViolation {
        kind: String::from("limit_exceeded"),
        span: None,
        detail: format!("closure limit '{name}' exceeded: observed={observed}, max={limit}"),
        hint: String::from("reduce asset/geometry size or explicitly raise ClosureLimits"),
    }
}

fn contains_mutable_branch_ref(url: &str) -> bool {
    url.contains("/main/")
        || url.contains("/master/")
        || url.contains("/HEAD/")
        || url.contains("@main")
        || url.contains("@master")
}

fn strip_port(authority: &str) -> &str {
    if let Some(bracket_end) = authority.find(']') {
        &authority[..=bracket_end]
    } else {
        authority.split(':').next().unwrap_or(authority)
    }
}

fn is_private_or_metadata_host(host: &str) -> bool {
    let lower = host.to_ascii_lowercase();
    if lower == "localhost"
        || lower.ends_with(".localhost")
        || lower.ends_with(".local")
        || lower == "[::1]"
        || lower == "::1"
        || lower == "0.0.0.0"
        || lower.starts_with("[fe80:")
        || lower.starts_with("[fc")
        || lower.starts_with("[fd")
    {
        return true;
    }

    // Parse dotted-quad IPv4 strictly without std::net (no_std compatible).
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in lower.split('.') {
        if count >= 4 {
            return false;
        }
        let Ok(v) = part.parse::<u8>() else {
            return false;
        };
        octets[count] = v;
        count += 1;
    }
    if count != 4 {
        return false;
    }

    // 127.0.0.0/8 loopback, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16,
    // 169.254.0.0/16 link-local / cloud metadata (169.254.169.254), 100.64.0.0/10 CGNAT/Tailscale, 0.0.0.0/8
    matches!(
        octets,
        [0, ..]
            | [10, ..]
            | [127, ..]
            | [169, 254, ..]
            | [192, 168, ..]
            | [172, 16..=31, ..]
            | [100, 64..=127, ..]
    )
}
