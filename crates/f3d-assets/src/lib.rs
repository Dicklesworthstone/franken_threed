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
pub mod codec_policy;
pub mod gi_pack;
pub mod glb;
pub mod manifest;
pub mod mesh_opt;
pub mod packer;
pub mod texture_conditioning;

pub use closure::{
    CaptureNetworkPolicy, CaptureRequestDisposition, ClosureLimits, ClosureUsageStats,
    ClosureViolation, ExternalIndexLock, PathPolicy, StrictClosureReport, UrlExprClass,
    UrlReferenceSite, validate_strict_closure,
};
pub use codec_policy::{
    AssetPreprocessDecision, AssetPreprocessPass, AssetPreprocessRequest, AsyncLoaderTrace,
    AsyncLoaderVerdict, CodecClosureInput, CodecClosureReport, DeduplicatedLoadInstance,
    ExternalInputSource, LoaderCallbackEvent, LoaderEventKind, ReachableLoaderKind,
    RuntimeCodecArtifact, TextureVariantPreservation, VisualConditioningPolicyDecision,
    VisualConditioningPolicyRequest, compute_runtime_codec_closure, decide_asset_preprocessing,
    decide_visual_conditioning, verify_async_loader_contract, verify_dedupe_isolation,
};
pub use gi_pack::{
    F3GI_ALL_KNOWN_FLAGS, F3GI_FLAG_BENT_NORMALS, F3GI_FLAG_MULTI_BOUNCE_AO,
    F3GI_FLAG_SKY_EXPOSURE, F3GI_HEADER_BYTES, F3GI_MAGIC, F3GI_SCHEMA_VERSION,
    F3giContainer, F3giError, F3giHeader, F3giStorageMode, F3giView, MAX_F3GI_ATLAS_DIM,
    MAX_F3GI_ELEMENTS, decode_f3gi_v1, derive_channel_a_cache_unit, encode_f3gi_for_preset,
    encode_f3gi_v1, format_f3gi_hash_hex128, hash_geometry_for_f3gi,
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
    MikkTSpaceTangents, compute_acmr, compute_mikktspace_tangents,
    decode_octahedral_normal_snorm16, encode_octahedral_normal_snorm16,
    optimize_vertex_cache_forsyth, pack_octahedral_normals, remap_vertex_fetch,
};
pub use texture_conditioning::{
    KaiserMipConfig, MaterialTextureBinding, MipChain, RgbaImage, ToksvigBindingVerdict,
    UvTransformKey, bessel_i0, decode_tangent_normal_u8, downsample_kaiser_once,
    fold_toksvig_normal_variance_mips, fold_toksvig_roughness_scalar,
    generate_coverage_preserving_alpha_mips, generate_kaiser_srgb_mips, hash_mip_chain_hex128,
    kaiser_sinc_weight, linear_f32_to_srgb_u8, linear_to_srgb_f32, measure_alpha_coverage,
    next_mip_dim, srgb_to_linear_f32, srgb_u8_to_linear_f32, validate_toksvig_material_bindings,
};
pub use packer::{
    ArtifactCategoryBytes, CspPolicy, DEFAULT_BASE64_CHUNK_BYTES, DeploymentDecision,
    DeploymentMode, EmbeddedBinaryAsset, IsolationHeaderManifest, PackError, PackagingRequest,
    PackagingRequestDisposition, REQUIRED_COEP_HEADER, REQUIRED_COOP_HEADER, StandalonePackInput,
    StandalonePackOutput, StartupMemoryAccounting, compute_standalone_csp, decode_base64,
    decode_base64_chunked, emit_standalone_html, encode_base64, encode_base64_chunked,
    encode_script_safe_json_string, escape_html_attr, escape_html_text, evaluate_packaging_request,
    select_deployment_mode, validate_emitted_html_scripts, validate_inline_script_source,
    verify_isolation_headers, verify_standalone_notices,
};
