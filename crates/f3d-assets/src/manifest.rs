//! Content-addressed asset manifest and virtual resource resolver (`F3D-10.1` / `jlu.1`,
//! Plan §10.1, §5.7, §10.5).
//!
//! Preserves logical resource identities (`logical_uri`), relative base paths,
//! loader `setPath` / `setResourcePath`, `LoadingManager.setURLModifier`,
//! `?query#fragment` suffixes, and `new URL(..., import.meta.url)` resolutions
//! across both standalone embedded and networked/module deployment modes.
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// Source span locating a discovered asset reference in application code.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssetSourceSpan {
    /// Module or HTML file path.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number.
    pub column: u32,
}

/// One asset entry tracked in [`AssetManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssetRecord {
    /// Canonical logical URI (no query/fragment; e.g. `"assets/models/flamingo.glb"`).
    pub logical_uri: String,
    /// Hex content hash (SHA-256 or FNV-1a/content digest recorded by the packer).
    pub content_hash: String,
    /// MIME media type (e.g. `"model/gltf-binary"`, `"image/jpeg"`, `"application/javascript"`).
    pub media_type: String,
    /// Byte length of the encoded asset payload.
    pub bytes_len: u64,
    /// Optional license identifier (e.g. `"MIT"`, `"CC-BY-4.0"`).
    pub license: Option<String>,
    /// Origin provenance string (e.g. local project path or pinned upstream URL).
    pub provenance: String,
    /// Logical URIs of sub-resources referenced by this asset (e.g. glTF textures, CSS `url()`).
    pub deps: Vec<String>,
    /// Source spans proving reachability of this asset.
    pub reachable_via: Vec<AssetSourceSpan>,
}

/// Deployment resolution mode for [`VirtualResourceResolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResolverMode {
    /// Standalone self-contained HTML mode: maps logical URIs to content-addressed embedded slots.
    EmbeddedStandalone,
    /// Networked/module deployment: maps logical URIs to deterministic hashed relative URLs.
    NetworkedRelocated,
}

/// Output of resolving a logical request through [`VirtualResourceResolver`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResolvedAsset {
    /// Canonical logical URI preserved in the identity map (never an orphan blob URL).
    pub logical_uri: String,
    /// Physical URI emitted for runtime loading (embedded handle or relocated asset URL,
    /// preserving original `?query#fragment` suffix).
    pub physical_uri: String,
    /// Original `?query` suffix, if present.
    pub query: Option<String>,
    /// Original `#fragment` suffix, if present.
    pub fragment: Option<String>,
    /// Recorded MIME media type.
    pub media_type: String,
    /// Recorded content hash.
    pub content_hash: String,
    /// Encoded payload length in bytes.
    pub bytes_len: u64,
    /// Deployment mode that produced this resolution.
    pub mode: ResolverMode,
}

/// Errors returned by [`AssetManifest`] and [`VirtualResourceResolver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ManifestError {
    /// Asset record has an empty logical URI, content hash, or media type.
    InvalidRecord(String),
    /// Conflicting content hash registered for the same logical URI.
    ConflictingLogicalUri {
        /// Conflicting logical URI.
        logical_uri: String,
        /// Existing hash.
        existing_hash: String,
        /// Incoming conflicting hash.
        incoming_hash: String,
    },
    /// Requested logical URI is not present in the closed manifest.
    UnresolvedLogicalUri {
        /// Normalized logical URI that failed lookup.
        logical_uri: String,
        /// Original raw specifier before base/path normalization.
        raw_request: String,
    },
    /// Attempted path traversal escaping the logical root (`..` above root or null byte).
    PathEscape(String),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRecord(msg) => write!(f, "invalid asset record: {msg}"),
            Self::ConflictingLogicalUri {
                logical_uri,
                existing_hash,
                incoming_hash,
            } => write!(
                f,
                "conflicting content hash for '{logical_uri}': existing={existing_hash}, incoming={incoming_hash}"
            ),
            Self::UnresolvedLogicalUri {
                logical_uri,
                raw_request,
            } => write!(
                f,
                "unresolved asset '{raw_request}' (normalized logical URI '{logical_uri}')"
            ),
            Self::PathEscape(raw) => write!(
                f,
                "asset path escapes root or contains illegal bytes: '{raw}'"
            ),
        }
    }
}

/// Deterministic, content-addressed asset manifest (`F3D-10.1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssetManifest {
    /// Records indexed deterministically by canonical `logical_uri`.
    pub records: BTreeMap<String, AssetRecord>,
    /// Deduplication table mapping `content_hash -> canonical physical slot name`.
    pub content_slots: BTreeMap<String, String>,
}

impl AssetManifest {
    /// Creates an empty asset manifest.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts an [`AssetRecord`], deduplicating identical content hashes onto the same
    /// physical slot while rejecting conflicting hashes for the same logical URI.
    pub fn insert(&mut self, mut record: AssetRecord) -> Result<(), ManifestError> {
        if record.logical_uri.trim().is_empty()
            || record.content_hash.trim().is_empty()
            || record.media_type.trim().is_empty()
        {
            return Err(ManifestError::InvalidRecord(String::from(
                "logical_uri, content_hash, and media_type must all be non-empty",
            )));
        }
        let (clean_path, _, _) = split_uri_parts(&record.logical_uri);
        let normalized = normalize_logical_path(clean_path)?;
        if normalized.is_empty() {
            return Err(ManifestError::InvalidRecord(String::from(
                "logical_uri normalizes to an empty path",
            )));
        }
        record.logical_uri = normalized.clone();

        if let Some(existing) = self.records.get(&normalized) {
            if existing.content_hash != record.content_hash {
                return Err(ManifestError::ConflictingLogicalUri {
                    logical_uri: normalized,
                    existing_hash: existing.content_hash.clone(),
                    incoming_hash: record.content_hash,
                });
            }
            return Ok(());
        }

        let short_hash: String = record.content_hash.chars().take(16).collect();
        let ext = file_extension(&normalized);
        self.content_slots
            .entry(record.content_hash.clone())
            .or_insert_with(|| {
                if ext.is_empty() {
                    format!("assets/{short_hash}")
                } else {
                    format!("assets/{short_hash}.{ext}")
                }
            });
        self.records.insert(normalized, record);
        Ok(())
    }

    /// Looks up a canonical logical URI.
    #[must_use]
    pub fn get(&self, logical_uri: &str) -> Option<&AssetRecord> {
        self.records.get(logical_uri)
    }

    /// Number of unique logical assets in the manifest.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// True if the manifest contains zero records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Number of deduplicated physical content blobs.
    #[must_use]
    pub fn unique_content_count(&self) -> usize {
        self.content_slots.len()
    }

    /// Total logical bytes summed across all records (before deduplication).
    #[must_use]
    pub fn total_logical_bytes(&self) -> u64 {
        self.records
            .values()
            .fold(0u64, |acc, r| acc.saturating_add(r.bytes_len))
    }

    /// Total deduplicated physical bytes summed once per unique `content_hash`.
    #[must_use]
    pub fn total_deduplicated_bytes(&self) -> u64 {
        let mut seen = BTreeMap::<&str, u64>::new();
        for rec in self.records.values() {
            seen.entry(rec.content_hash.as_str())
                .or_insert(rec.bytes_len);
        }
        seen.values().copied().fold(0u64, u64::saturating_add)
    }

    /// Returns the deterministic logical -> physical identity map for build reports and `f3d explain`.
    #[must_use]
    pub fn identity_map(&self, mode: ResolverMode) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        for (logical, rec) in &self.records {
            let physical = self.physical_for_record(rec, mode);
            map.insert(logical.clone(), physical);
        }
        map
    }

    fn physical_for_record(&self, rec: &AssetRecord, mode: ResolverMode) -> String {
        match mode {
            ResolverMode::EmbeddedStandalone => {
                let short_hash: String = rec.content_hash.chars().take(16).collect();
                format!("f3d-embedded://{short_hash}/{}", rec.logical_uri)
            }
            ResolverMode::NetworkedRelocated => self
                .content_slots
                .get(&rec.content_hash)
                .cloned()
                .unwrap_or_else(|| rec.logical_uri.clone()),
        }
    }
}

/// Loader-aware virtual resource resolver preserving Three.js `setPath`,
/// `setResourcePath`, `LoadingManager.setURLModifier`, `new URL(..., import.meta.url)`,
/// and `?query#fragment` semantics without global `fetch`/`XHR` monkey-patching.
#[derive(Clone, Debug)]
pub struct VirtualResourceResolver<'a> {
    manifest: &'a AssetManifest,
    mode: ResolverMode,
    document_base: String,
    loader_path: String,
    resource_path: Option<String>,
}

impl<'a> VirtualResourceResolver<'a> {
    /// Creates a resolver bound to `manifest`, deployment `mode`, and logical `document_base`.
    #[must_use]
    pub fn new(manifest: &'a AssetManifest, mode: ResolverMode, document_base: &str) -> Self {
        Self {
            manifest,
            mode,
            document_base: directory_of(document_base),
            loader_path: String::new(),
            resource_path: None,
        }
    }

    /// Mirrors Three.js `Loader.setPath(path)`.
    pub fn set_path(&mut self, path: &str) {
        self.loader_path = path.to_string();
    }

    /// Mirrors Three.js `Loader.setResourcePath(path)` (takes precedence for sub-resources).
    pub fn set_resource_path(&mut self, path: Option<&str>) {
        self.resource_path = path.map(ToString::to_string);
    }

    /// Resolves a primary loader request (`setPath` + optional `LoadingManager.setURLModifier`).
    pub fn resolve_loader_url<F>(
        &self,
        raw_url: &str,
        url_modifier: Option<F>,
    ) -> Result<ResolvedAsset, ManifestError>
    where
        F: FnOnce(&str) -> String,
    {
        let combined = join_loader_prefix(&self.loader_path, raw_url);
        let modified = match url_modifier {
            Some(f) => f(&combined),
            None => combined,
        };
        self.resolve_against_base(&self.document_base, &modified, raw_url)
    }

    /// Resolves a sub-resource (e.g. texture referenced inside a `.gltf` or `.mtl`),
    /// honoring `setResourcePath` when set, otherwise falling back to `parent_logical_uri`'s directory,
    /// then passing the resolved logical path through `LoadingManager.setURLModifier` (matching r186).
    pub fn resolve_subresource<F>(
        &self,
        parent_logical_uri: &str,
        raw_sub_url: &str,
        url_modifier: Option<F>,
    ) -> Result<ResolvedAsset, ManifestError>
    where
        F: FnOnce(&str) -> String,
    {
        let base = match self.resource_path.as_deref() {
            Some(rp) if !rp.is_empty() => join_base_dir(&self.document_base, rp),
            _ => directory_of(parent_logical_uri),
        };
        let combined = join_loader_prefix(&base, raw_sub_url);
        let modified = match url_modifier {
            Some(f) => f(&combined),
            None => combined,
        };
        self.resolve_against_base("", &modified, raw_sub_url)
    }

    /// Mirrors `new URL(specifier, import.meta.url)` relative to `importing_module_uri`.
    pub fn resolve_import_meta_url(
        &self,
        importing_module_uri: &str,
        specifier: &str,
    ) -> Result<ResolvedAsset, ManifestError> {
        let mod_dir = directory_of(importing_module_uri);
        self.resolve_against_base(&mod_dir, specifier, specifier)
    }

    fn resolve_against_base(
        &self,
        base_dir: &str,
        effective_url: &str,
        raw_request: &str,
    ) -> Result<ResolvedAsset, ManifestError> {
        let (path_part, query, fragment) = split_uri_parts(effective_url);
        let joined = if let Some(stripped) = path_part.strip_prefix('/') {
            stripped.to_string()
        } else if base_dir.is_empty() {
            path_part.to_string()
        } else {
            format!("{base_dir}{path_part}")
        };

        let logical_uri = normalize_logical_path(&joined)?;
        let Some(rec) = self.manifest.get(&logical_uri) else {
            return Err(ManifestError::UnresolvedLogicalUri {
                logical_uri,
                raw_request: raw_request.to_string(),
            });
        };

        let mut physical_uri = self.manifest.physical_for_record(rec, self.mode);
        if let Some(ref q) = query {
            physical_uri.push('?');
            physical_uri.push_str(q);
        }
        if let Some(ref frag) = fragment {
            physical_uri.push('#');
            physical_uri.push_str(frag);
        }

        Ok(ResolvedAsset {
            logical_uri,
            physical_uri,
            query,
            fragment,
            media_type: rec.media_type.clone(),
            content_hash: rec.content_hash.clone(),
            bytes_len: rec.bytes_len,
            mode: self.mode,
        })
    }
}

/// Splits a URI into `(path_without_query_or_frag, Option<query>, Option<fragment>)`.
pub(crate) fn split_uri_parts(uri: &str) -> (&str, Option<String>, Option<String>) {
    let (before_frag, frag) = match uri.split_once('#') {
        Some((l, r)) => (l, Some(r.to_string())),
        None => (uri, None),
    };
    let (path, query) = match before_frag.split_once('?') {
        Some((l, r)) => (l, Some(r.to_string())),
        None => (before_frag, None),
    };
    (path, query, frag)
}

/// Normalizes a logical POSIX path, rejecting null bytes, backslashes, and `..` escapes above root.
pub fn normalize_logical_path(raw: &str) -> Result<String, ManifestError> {
    if raw.contains('\0') || raw.contains('\\') {
        return Err(ManifestError::PathEscape(raw.to_string()));
    }
    let mut stack: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if stack.pop().is_none() {
                return Err(ManifestError::PathEscape(raw.to_string()));
            }
        } else {
            stack.push(seg);
        }
    }
    Ok(stack.join("/"))
}

fn directory_of(path: &str) -> String {
    let (p, _, _) = split_uri_parts(path);
    match p.rfind('/') {
        Some(idx) => p[..=idx].to_string(),
        None => String::new(),
    }
}

fn join_loader_prefix(prefix: &str, url: &str) -> String {
    if prefix.is_empty() || url.starts_with('/') || url.contains("://") {
        url.to_string()
    } else if prefix.ends_with('/') {
        format!("{prefix}{url}")
    } else {
        format!("{prefix}/{url}")
    }
}

fn join_base_dir(doc_base: &str, rel: &str) -> String {
    let joined = if let Some(stripped) = rel.strip_prefix('/') {
        stripped.to_string()
    } else if doc_base.is_empty() {
        rel.to_string()
    } else {
        format!("{doc_base}{rel}")
    };
    if joined.is_empty() || joined.ends_with('/') {
        joined
    } else {
        format!("{joined}/")
    }
}

fn file_extension(path: &str) -> &str {
    let fname = path.rsplit('/').next().unwrap_or(path);
    match fname.rsplit_once('.') {
        Some((_, ext)) if !ext.is_empty() && ext.len() <= 8 => ext,
        _ => "",
    }
}
