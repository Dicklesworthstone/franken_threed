//! `f3d-assets`: Safe binary asset container parsing (glTF 2.0 `.glb`) and
//! geometry preprocessing (Forsyth vertex-cache optimization, vertex-fetch
//! remapping, and octahedral `snorm16` normal packing).
//!
//! Position in dependency direction: `f3d-core <- f3d-assets`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod closure;
pub mod glb;
pub mod manifest;
pub mod mesh_opt;

pub use closure::{
    CaptureNetworkPolicy, CaptureRequestDisposition, ClosureLimits, ClosureUsageStats,
    ClosureViolation, ExternalIndexLock, PathPolicy, StrictClosureReport, UrlExprClass,
    UrlReferenceSite, validate_strict_closure,
};
pub use glb::{
    AssetError, GLB_CHUNK_TYPE_BIN, GLB_CHUNK_TYPE_JSON, GLB_HEADER_BYTES, GLB_MAGIC,
    GLB_VERSION_2, GlbView, build_glb, parse_glb, try_build_glb, validate_accessor_range,
};
pub use manifest::{
    AssetManifest, AssetRecord, AssetSourceSpan, ManifestError, ResolvedAsset, ResolverMode,
    VirtualResourceResolver, normalize_logical_path,
};
pub use mesh_opt::{
    compute_acmr, decode_octahedral_normal_snorm16, encode_octahedral_normal_snorm16,
    optimize_vertex_cache_forsyth, pack_octahedral_normals, remap_vertex_fetch,
};
