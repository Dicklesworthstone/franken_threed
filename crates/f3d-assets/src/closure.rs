//! Strict standalone closure diagnostics, external model index locking,
//! resource/expansion limits, path-traversal rejection, and sandboxed capture
//! network allowlist enforcement (`F3D-10.4` / `jlu.4`, Plan §10.5, §10.6, §3.5).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::manifest::{AssetManifest, AssetSourceSpan, normalize_logical_path, split_uri_parts};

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
    pub fn evaluate_request(&self, url: &str, has_credentials: bool) -> CaptureRequestDisposition {
        if self.forbid_credentials && has_credentials {
            return CaptureRequestDisposition::Blocked(format!(
                "credentials/cookies forbidden during sandboxed capture for '{url}'"
            ));
        }
        if url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
            return CaptureRequestDisposition::Blocked(format!(
                "whitespace or control characters forbidden in capture URL '{url}'"
            ));
        }

        let Some((raw_scheme, rest)) = url.split_once("://") else {
            return CaptureRequestDisposition::Blocked(format!(
                "missing or non-network scheme in '{url}'"
            ));
        };
        let scheme = raw_scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return CaptureRequestDisposition::Blocked(format!(
                "disallowed scheme '{raw_scheme}' in '{url}'"
            ));
        }

        // Authority terminates at '/', '?', or '#' per RFC 3986 (prevents `http://127.0.0.1?x=` bypass).
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
            return CaptureRequestDisposition::Blocked(format!(
                "empty, backslash-smuggled, or userinfo-bearing authority forbidden in '{url}'"
            ));
        }
        let Some(host) = parse_host_from_authority(authority) else {
            return CaptureRequestDisposition::Blocked(format!(
                "malformed authority/port in capture URL '{url}'"
            ));
        };
        let origin = format!("{scheme}://{}", authority.to_ascii_lowercase());

        if self.block_private_networks && is_private_or_metadata_host(host) {
            return CaptureRequestDisposition::Blocked(format!(
                "private-network/loopback/metadata host '{host}' blocked during sandboxed capture"
            ));
        }

        let allowed = self
            .allowed_origins
            .iter()
            .any(|o| o.to_ascii_lowercase() == origin);
        if !allowed {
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
            if root.trim().is_empty() {
                continue;
            }
            let root_norm = normalize_logical_path(root)
                .map_err(|_| format!("invalid allowed root '{root}'"))?;
            let root_canon = if root.starts_with('/') {
                format!("/{root_norm}")
            } else {
                root_norm
            };
            if root_canon == "/" {
                if canonical.starts_with('/') {
                    return Ok(canonical);
                }
            } else if canonical == root_canon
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
        if lock.leaves_mutable_branch_url
            || contains_mutable_branch_ref(&lock.index_url)
                && lock.pinned_index_hash.trim().is_empty()
        {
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
                detail: format!(
                    "external model index '{}' has an empty pinned_index_hash",
                    lock.index_url
                ),
                hint: String::from("record the content digest of the fetched index JSON"),
            });
        }
        for entry in &lock.locked_entries {
            let (entry_path, _, _) = split_uri_parts(entry);
            match normalize_logical_path(entry_path) {
                Ok(norm) if manifest.get(&norm).is_some() => {}
                Ok(norm) => {
                    violations.push(ClosureViolation {
                        kind: String::from("missing_manifest_asset"),
                        span: None,
                        detail: format!(
                            "locked external index '{}' references entry '{}' (normalized '{norm}') missing from AssetManifest",
                            lock.index_url, entry
                        ),
                        hint: String::from("embed all locked external index entries into AssetManifest"),
                    });
                }
                Err(_) => {
                    violations.push(ClosureViolation {
                        kind: String::from("path_traversal"),
                        span: None,
                        detail: format!(
                            "locked external index '{}' contains path-escaping entry '{}'",
                            lock.index_url, entry
                        ),
                        hint: String::from(
                            "keep locked index entry paths inside logical project root",
                        ),
                    });
                }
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
    let (path_only, _, _) = split_uri_parts(raw_uri);
    match normalize_logical_path(path_only) {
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

fn parse_host_from_authority(authority: &str) -> Option<&str> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let close_rel = after_open.find(']')?;
        let close_idx = 1 + close_rel;
        let host = &authority[..=close_idx];
        let rest = &authority[close_idx + 1..];
        if rest.is_empty() {
            return Some(host);
        }
        let port = rest.strip_prefix(':')?;
        if port.is_empty()
            || !port.bytes().all(|b| b.is_ascii_digit())
            || port.parse::<u16>().is_err()
        {
            return None;
        }
        return Some(host);
    }
    if authority.contains(']') {
        return None;
    }
    if let Some((host, port)) = authority.split_once(':') {
        if host.is_empty()
            || port.is_empty()
            || !port.bytes().all(|b| b.is_ascii_digit())
            || port.parse::<u16>().is_err()
        {
            return None;
        }
        return Some(host);
    }
    Some(authority)
}

fn is_private_or_metadata_host(host: &str) -> bool {
    let trimmed = host.trim_end_matches('.');
    let lower = trimmed.to_ascii_lowercase();
    if lower.is_empty()
        || lower == "localhost"
        || lower.ends_with(".localhost")
        || lower.ends_with(".local")
        || lower == "0.0.0.0"
    {
        return true;
    }

    if lower.starts_with('[') || lower.contains(':') {
        return is_private_ipv6(&lower);
    }

    // Reject single-integer decimal/hex/octal IPv4 obfuscations (e.g. 2130706433, 0x7f000001).
    if let Some(ip_u32) = parse_single_u32_ipv4(&lower) {
        let octets = ip_u32.to_be_bytes();
        return is_private_ipv4_octets(octets);
    }

    // Parse dotted IPv4 (including 2/3-part shorthand and 0x/0-octal forms) conservatively.
    let parts: Vec<&str> = lower.split('.').collect();
    if (2..=4).contains(&parts.len()) && parts.iter().all(|p| parse_ipv4_part(p).is_some()) {
        if parts.len() == 4 {
            let mut octets = [0u8; 4];
            for (i, p) in parts.iter().enumerate() {
                let Some(v) = parse_ipv4_part(p) else {
                    return false;
                };
                if v > 255 {
                    return true;
                }
                octets[i] = v as u8;
            }
            return is_private_ipv4_octets(octets);
        }
        // Short-form numeric IPv4 (e.g. `127.1`, `10.0.1`) is non-standard and routinely
        // used to bypass allowlists; resolve its first octet and block private/all ambiguous forms.
        if let Some(first) = parse_ipv4_part(parts[0])
            && (first <= 255 && is_private_ipv4_octets([first as u8, 0, 0, 0])
                || first == 169
                || first == 172
                || first == 192
                || first == 100)
        {
            return true;
        }
    }

    false
}

fn parse_ipv4_part(part: &str) -> Option<u32> {
    if part.is_empty() || part.starts_with('+') {
        return None;
    }
    if let Some(hex) = part.strip_prefix("0x") {
        if hex.is_empty() || hex.starts_with('+') {
            return None;
        }
        u32::from_str_radix(hex, 16).ok()
    } else if part.len() > 1 && part.starts_with('0') {
        u32::from_str_radix(part, 8).ok()
    } else {
        part.parse::<u32>().ok()
    }
}

fn parse_single_u32_ipv4(host: &str) -> Option<u32> {
    if host.contains('.') || host.contains(':') {
        return None;
    }
    parse_ipv4_part(host)
}

fn is_private_ipv6(host_lower: &str) -> bool {
    let inner = host_lower
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_lower);
    // Strip optional zone ID (e.g. `fe80::1%en0`) before parsing; zone IDs only exist on link-local/private scopes.
    let (addr, has_zone) = match inner.split_once('%') {
        Some((a, _)) => (a, true),
        None => (inner, false),
    };
    if has_zone {
        return true;
    }
    let Some(h) = parse_ipv6_hextets(addr) else {
        // Conservatively block malformed IPv6 / colon-bearing host literals.
        return true;
    };
    // Unspecified `::` and loopback `::1`
    if h[0..7] == [0; 7] && (h[7] == 0 || h[7] == 1) {
        return true;
    }
    // Unique Local Address `fc00::/7`
    if (h[0] & 0xfe00) == 0xfc00 {
        return true;
    }
    // Link-Local `fe80::/10` and Multicast `ff00::/8`
    if (h[0] & 0xffc0) == 0xfe80 || (h[0] & 0xff00) == 0xff00 {
        return true;
    }
    // IPv4-mapped `::ffff:0:0/96`, IPv4-compatible `::/96`, or NAT64 `64:ff9b::/96`
    let embedded_v4 = (h[0..5] == [0; 5] && h[5] == 0xffff)
        || h[0..6] == [0; 6]
        || (h[0] == 0x0064 && h[1] == 0xff9b && h[2..6] == [0; 4]);
    if embedded_v4 {
        let octets = [
            (h[6] >> 8) as u8,
            (h[6] & 0xff) as u8,
            (h[7] >> 8) as u8,
            (h[7] & 0xff) as u8,
        ];
        return is_private_ipv4_octets(octets);
    }
    false
}

fn parse_ipv6_hextets(addr: &str) -> Option<[u16; 8]> {
    if addr.is_empty() {
        return None;
    }
    let mut halves = addr.split("::");
    let left_str = halves.next()?;
    let right_str = halves.next();
    if halves.next().is_some() {
        return None;
    }

    let parse_side = |s: &str, allow_v4_tail: bool| -> Option<Vec<u16>> {
        if s.is_empty() {
            return Some(Vec::new());
        }
        let mut out = Vec::new();
        let parts: Vec<&str> = s.split(':').collect();
        for (idx, p) in parts.iter().enumerate() {
            if p.is_empty() {
                return None;
            }
            if allow_v4_tail && idx + 1 == parts.len() && p.contains('.') {
                let v4: Vec<&str> = p.split('.').collect();
                if v4.len() != 4 {
                    return None;
                }
                let mut o = [0u8; 4];
                for (i, seg) in v4.iter().enumerate() {
                    let v = seg.parse::<u8>().ok()?;
                    o[i] = v;
                }
                out.push(u16::from_be_bytes([o[0], o[1]]));
                out.push(u16::from_be_bytes([o[2], o[3]]));
            } else {
                if p.len() > 4 {
                    return None;
                }
                out.push(u16::from_str_radix(p, 16).ok()?);
            }
        }
        Some(out)
    };

    let mut out = [0u16; 8];
    match right_str {
        None => {
            let parts = parse_side(left_str, true)?;
            if parts.len() != 8 {
                return None;
            }
            out.copy_from_slice(&parts);
        }
        Some(right) => {
            let left_parts = parse_side(left_str, false)?;
            let right_parts = parse_side(right, true)?;
            if left_parts.len() + right_parts.len() >= 8 {
                return None;
            }
            out[..left_parts.len()].copy_from_slice(&left_parts);
            let right_start = 8 - right_parts.len();
            out[right_start..].copy_from_slice(&right_parts);
        }
    }
    Some(out)
}

fn is_private_ipv4_octets(octets: [u8; 4]) -> bool {
    // 127.0.0.0/8 loopback, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16,
    // 169.254.0.0/16 link-local / cloud metadata (169.254.169.254),
    // 100.64.0.0/10 CGNAT/Tailscale, 0.0.0.0/8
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
