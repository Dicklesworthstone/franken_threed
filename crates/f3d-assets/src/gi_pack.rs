//! Checked `F3GI` v1 binary container for build-time Asset-Local Channel A GI transfer
//! (`multi_bounce_ao`, `sky_exposure`, and object-space Cigolle octahedral `bent_normal`,
//! 4 bytes/sample `rgba8unorm`) (`F3D-VQ2.18`).
//!
//! ## Wire Layout (`F3GI` v1 — 40-byte little-endian header + `element_count * 4` payload)
//! - `0..4`:   magic `"F3GI"` (`[0x46, 0x33, 0x47, 0x49]`)
//! - `4..6`:   `schema_version: u16` (`1`)
//! - `6`:      `storage_mode: u8` (`0 = VertexStream`, `1 = AtlasUv1`)
//! - `7`:      `flags: u8` (bit 0 = multi-bounce AO, bit 1 = sky exposure, bit 2 = bent normals; bits 3..7 reserved `0`)
//! - `8..10`:  `sample_count_per_point: u16` (`64` studio, `128` cinematic)
//! - `10..12`: `atlas_width: u16` (`0` for `VertexStream`, `1..=4096` for `AtlasUv1`)
//! - `12..14`: `atlas_height: u16` (`0` for `VertexStream`, `1..=4096` for `AtlasUv1`)
//! - `14..16`: `reserved: u16` (must be `0`)
//! - `16..20`: `element_count: u32` (`<= MAX_F3GI_ELEMENTS`; equals `atlas_width * atlas_height` for `AtlasUv1`)
//! - `20..28`: `geometry_hash_lo: u64`
//! - `28..36`: `geometry_hash_hi: u64`
//! - `36..40`: `payload_checksum: u32` (FNV-1a 32-bit over `header[0..36]` + `payload`)
//! - `40..`:   `rgba8unorm` payload (`element_count * 4` bytes)
//!
//! Strictly `#![forbid(unsafe_code)]`, `no_std + alloc` compatible, and emits 0 bytes under `parity`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// 4-byte container magic `"F3GI"`.
pub const F3GI_MAGIC: [u8; 4] = *b"F3GI";
/// Supported `F3GI` schema version.
pub const F3GI_SCHEMA_VERSION: u16 = 1;
/// Exact fixed header byte length of an `F3GI` v1 container.
pub const F3GI_HEADER_BYTES: usize = 40;
/// Maximum allowed sample count (`16,777,216` elements = 64 MiB payload) to defend against OOM fuzz inputs.
pub const MAX_F3GI_ELEMENTS: u32 = 16_777_216;
/// Maximum UV1 atlas dimension per axis.
pub const MAX_F3GI_ATLAS_DIM: u16 = 4096;

/// Channel presence flags in `F3GI` header byte 7.
pub const F3GI_FLAG_MULTI_BOUNCE_AO: u8 = 1 << 0;
/// Upper-hemisphere unobstructed sky visibility channel present.
pub const F3GI_FLAG_SKY_EXPOSURE: u8 = 1 << 1;
/// Object-space Cigolle octahedral bent normal channels present.
pub const F3GI_FLAG_BENT_NORMALS: u8 = 1 << 2;
/// Bitmask of all defined v1 channel flags.
pub const F3GI_ALL_KNOWN_FLAGS: u8 =
    F3GI_FLAG_MULTI_BOUNCE_AO | F3GI_FLAG_SKY_EXPOSURE | F3GI_FLAG_BENT_NORMALS;

/// How the `F3GI` Channel A samples map onto mesh geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(u8)]
pub enum F3giStorageMode {
    /// One 4-byte `rgba8unorm` sample per source mesh vertex (hidden GPU-only vertex stream).
    VertexStream = 0,
    /// Packed `atlas_width x atlas_height` `rgba8unorm` texture indexed by non-overlapping `TEXCOORD_1`.
    AtlasUv1 = 1,
}

impl F3giStorageMode {
    /// Decodes wire discriminant byte.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::VertexStream),
            1 => Some(Self::AtlasUv1),
            _ => None,
        }
    }
}

/// Errors produced when encoding or decoding an `F3GI` v1 container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum F3giError {
    /// Input buffer is shorter than the 40-byte `F3GI` header.
    TruncatedHeader {
        /// Actual input byte count.
        got: usize,
    },
    /// First 4 bytes do not equal `"F3GI"`.
    BadMagic {
        /// Observed first 4 bytes.
        got: [u8; 4],
    },
    /// Schema version is unsupported.
    UnsupportedVersion {
        /// Observed schema version.
        version: u16,
    },
    /// Storage mode byte is neither `VertexStream` nor `AtlasUv1`.
    InvalidStorageMode {
        /// Observed byte.
        raw: u8,
    },
    /// Reserved flag or header bits were non-zero.
    ReservedFieldNonZero,
    /// Zero sample count or invalid `atlas_width`/`atlas_height` vs `element_count`.
    InvalidDimensions {
        /// Human-readable reason.
        reason: &'static str,
    },
    /// `element_count` exceeds `MAX_F3GI_ELEMENTS`.
    ElementLimitExceeded {
        /// Requested element count.
        count: u32,
    },
    /// Container total byte length does not equal `40 + element_count * 4`.
    LengthMismatch {
        /// Actual length.
        got: usize,
        /// Expected exact length.
        expected: usize,
    },
    /// FNV-1a 32-bit integrity checksum did not match header + payload.
    ChecksumMismatch {
        /// Stored header checksum.
        stored: u32,
        /// Recomputed checksum.
        computed: u32,
    },
}

impl fmt::Display for F3giError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { got } => {
                write!(
                    f,
                    "F3GI header truncated: got {got} bytes, need {F3GI_HEADER_BYTES}"
                )
            }
            Self::BadMagic { got } => write!(f, "F3GI bad magic: {got:?}"),
            Self::UnsupportedVersion { version } => {
                write!(f, "F3GI unsupported schema version {version}")
            }
            Self::InvalidStorageMode { raw } => write!(f, "F3GI invalid storage mode {raw}"),
            Self::ReservedFieldNonZero => write!(f, "F3GI reserved flags or header bytes non-zero"),
            Self::InvalidDimensions { reason } => write!(f, "F3GI invalid dimensions: {reason}"),
            Self::ElementLimitExceeded { count } => {
                write!(
                    f,
                    "F3GI element count {count} exceeds limit {MAX_F3GI_ELEMENTS}"
                )
            }
            Self::LengthMismatch { got, expected } => {
                write!(
                    f,
                    "F3GI byte length mismatch: got {got}, expected {expected}"
                )
            }
            Self::ChecksumMismatch { stored, computed } => {
                write!(
                    f,
                    "F3GI checksum mismatch: stored=0x{stored:08x}, computed=0x{computed:08x}"
                )
            }
        }
    }
}

/// Decoded header metadata for an `F3GI` v1 container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct F3giHeader {
    /// Schema version (`1`).
    pub schema_version: u16,
    /// Mapping mode (`VertexStream` or `AtlasUv1`).
    pub storage_mode: F3giStorageMode,
    /// Bitfield of populated channels (`F3GI_FLAG_*`).
    pub flags: u8,
    /// Hemisphere rays baked per point (`64` studio, `128` cinematic).
    pub sample_count_per_point: u16,
    /// Atlas width (`0` for `VertexStream`).
    pub atlas_width: u16,
    /// Atlas height (`0` for `VertexStream`).
    pub atlas_height: u16,
    /// Total number of 4-byte `rgba8unorm` samples in payload.
    pub element_count: u32,
    /// Low 64 bits of the canonical 128-bit asset geometry hash.
    pub geometry_hash_lo: u64,
    /// High 64 bits of the canonical 128-bit asset geometry hash.
    pub geometry_hash_hi: u64,
    /// FNV-1a 32-bit integrity checksum over header[0..36] + payload.
    pub payload_checksum: u32,
}

/// Borrowed zero-copy view of a validated `F3GI` v1 container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F3giView<'a> {
    /// Validated container header.
    pub header: F3giHeader,
    /// Validated `rgba8unorm` sample bytes (`len == header.element_count * 4`).
    pub rgba8_payload: &'a [u8],
}

/// Owned `F3GI` v1 container payload ready for serialization or inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct F3giContainer {
    /// Container header metadata.
    pub header: F3giHeader,
    /// Packed `rgba8unorm` payload bytes (`len == header.element_count * 4`).
    pub rgba8_payload: Vec<u8>,
}

#[inline]
fn fnv1a_32_update(mut hash: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// Computes the deterministic 128-bit geometry content hash (`(lo, hi)`) from raw mesh
/// vertex positions, normals, optional UV1s, and triangle indices for `F3GI` cache keying.
#[must_use]
pub fn hash_geometry_for_f3gi(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uv1: Option<&[[f32; 2]]>,
    indices: &[u32],
) -> (u64, u64) {
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
    const P0: u64 = 0x0000_0100_0000_01b3;
    const P1: u64 = 0x0000_0100_0000_01d5;
    let mut absorb = |bytes: &[u8]| {
        for &b in bytes {
            h0 ^= u64::from(b);
            h0 = h0.wrapping_mul(P0);
            h1 ^= u64::from(b).wrapping_add(0x9e);
            h1 = h1.wrapping_mul(P1).rotate_left(7);
        }
    };
    absorb(b"f3d.f3gi.geom.v1");
    absorb(&(positions.len() as u64).to_le_bytes());
    for p in positions {
        for &c in p {
            // Canonicalize -0.0 -> +0.0 so identical geometry hashes identically across platforms.
            let bits = if c == 0.0 { 0u32 } else { c.to_bits() };
            absorb(&bits.to_le_bytes());
        }
    }
    absorb(&(normals.len() as u64).to_le_bytes());
    for n in normals {
        for &c in n {
            let bits = if c == 0.0 { 0u32 } else { c.to_bits() };
            absorb(&bits.to_le_bytes());
        }
    }
    match uv1 {
        Some(coords) => {
            absorb(&[1u8]);
            absorb(&(coords.len() as u64).to_le_bytes());
            for uv in coords {
                for &c in uv {
                    let bits = if c == 0.0 { 0u32 } else { c.to_bits() };
                    absorb(&bits.to_le_bytes());
                }
            }
        }
        None => absorb(&[0u8]),
    }
    absorb(&(indices.len() as u64).to_le_bytes());
    for &idx in indices {
        absorb(&idx.to_le_bytes());
    }
    (h0, h1)
}

/// Formats `(geometry_hash_lo, geometry_hash_hi)` as a canonical 32-character lowercase hex string.
#[must_use]
pub fn format_f3gi_hash_hex128(lo: u64, hi: u64) -> String {
    format!("{lo:016x}{hi:016x}")
}

/// Derives the canonical `(unit_id, unit_content_hash)` for `f3d-compiler::BuildUnitCache`
/// (`BuildUnitKind::PreprocessedAsset`) keyed strictly on `(asset_geometry_hash, bake_samples, storage_mode)`.
///
/// Because `BuildUnitCache` already binds `visual_preset`, `compiler_revision`, `upstream_commit`,
/// and `abi_layout_version`, script/camera/light edits produce a 100% cache hit!
#[must_use]
pub fn derive_channel_a_cache_unit(
    asset_uri: &str,
    geometry_hash: (u64, u64),
    storage_mode: F3giStorageMode,
    bake_samples: u16,
) -> (String, String) {
    let mode_tag = match storage_mode {
        F3giStorageMode::VertexStream => "vtx",
        F3giStorageMode::AtlasUv1 => "uv1",
    };
    let unit_id = format!("f3gi:{asset_uri}");
    let content_hash = format!(
        "f3gi.v1:{mode_tag}:spp={bake_samples}:geom={}",
        format_f3gi_hash_hex128(geometry_hash.0, geometry_hash.1)
    );
    (unit_id, content_hash)
}

/// Encodes a validated `F3GI` v1 binary container from `rgba8_payload` (`element_count * 4` bytes).
pub fn encode_f3gi_v1(
    storage_mode: F3giStorageMode,
    flags: u8,
    sample_count_per_point: u16,
    atlas_width: u16,
    atlas_height: u16,
    element_count: u32,
    geometry_hash: (u64, u64),
    rgba8_payload: &[u8],
) -> Result<Vec<u8>, F3giError> {
    if (flags & !F3GI_ALL_KNOWN_FLAGS) != 0 {
        return Err(F3giError::ReservedFieldNonZero);
    }
    if sample_count_per_point == 0 {
        return Err(F3giError::InvalidDimensions {
            reason: "sample_count_per_point must be >= 1",
        });
    }
    if element_count == 0 {
        return Err(F3giError::InvalidDimensions {
            reason: "element_count must be >= 1",
        });
    }
    if element_count > MAX_F3GI_ELEMENTS {
        return Err(F3giError::ElementLimitExceeded {
            count: element_count,
        });
    }
    match storage_mode {
        F3giStorageMode::VertexStream => {
            if atlas_width != 0 || atlas_height != 0 {
                return Err(F3giError::InvalidDimensions {
                    reason: "VertexStream mode requires atlas_width == 0 and atlas_height == 0",
                });
            }
        }
        F3giStorageMode::AtlasUv1 => {
            if atlas_width == 0
                || atlas_height == 0
                || atlas_width > MAX_F3GI_ATLAS_DIM
                || atlas_height > MAX_F3GI_ATLAS_DIM
            {
                return Err(F3giError::InvalidDimensions {
                    reason: "AtlasUv1 dimensions must be in 1..=4096",
                });
            }
            let expected = u32::from(atlas_width) * u32::from(atlas_height);
            if element_count != expected {
                return Err(F3giError::InvalidDimensions {
                    reason: "AtlasUv1 element_count must equal atlas_width * atlas_height",
                });
            }
        }
    }
    let expected_payload =
        (element_count as usize)
            .checked_mul(4)
            .ok_or(F3giError::ElementLimitExceeded {
                count: element_count,
            })?;
    if rgba8_payload.len() != expected_payload {
        return Err(F3giError::LengthMismatch {
            got: rgba8_payload.len(),
            expected: expected_payload,
        });
    }

    let mut out = Vec::with_capacity(F3GI_HEADER_BYTES + expected_payload);
    out.extend_from_slice(&F3GI_MAGIC);
    out.extend_from_slice(&F3GI_SCHEMA_VERSION.to_le_bytes());
    out.push(storage_mode as u8);
    out.push(flags);
    out.extend_from_slice(&sample_count_per_point.to_le_bytes());
    out.extend_from_slice(&atlas_width.to_le_bytes());
    out.extend_from_slice(&atlas_height.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&element_count.to_le_bytes());
    out.extend_from_slice(&geometry_hash.0.to_le_bytes());
    out.extend_from_slice(&geometry_hash.1.to_le_bytes());
    debug_assert_eq!(out.len(), 36);

    let mut csum = fnv1a_32_update(0x811c_9dc5, &out[..36]);
    csum = fnv1a_32_update(csum, rgba8_payload);
    out.extend_from_slice(&csum.to_le_bytes());
    debug_assert_eq!(out.len(), F3GI_HEADER_BYTES);
    out.extend_from_slice(rgba8_payload);
    Ok(out)
}

/// Preset-guarded `F3GI` v1 encoder: returns `Ok(None)` (zero bytes emitted!) under `"parity"`
/// or any unrecognized preset, and encodes validated bytes strictly for `"studio"` / `"cinematic"`.
pub fn encode_f3gi_for_preset(
    visual_preset: &str,
    storage_mode: F3giStorageMode,
    flags: u8,
    sample_count_per_point: u16,
    atlas_width: u16,
    atlas_height: u16,
    element_count: u32,
    geometry_hash: (u64, u64),
    rgba8_payload: &[u8],
) -> Result<Option<Vec<u8>>, F3giError> {
    if visual_preset.eq_ignore_ascii_case("parity") {
        return Ok(None);
    }
    if !(visual_preset.eq_ignore_ascii_case("studio")
        || visual_preset.eq_ignore_ascii_case("cinematic"))
    {
        return Ok(None);
    }
    encode_f3gi_v1(
        storage_mode,
        flags,
        sample_count_per_point,
        atlas_width,
        atlas_height,
        element_count,
        geometry_hash,
        rgba8_payload,
    )
    .map(Some)
}

/// Bounds-checked zero-copy decoder for an `F3GI` v1 container.
pub fn decode_f3gi_v1(bytes: &[u8]) -> Result<F3giView<'_>, F3giError> {
    if bytes.len() < F3GI_HEADER_BYTES {
        return Err(F3giError::TruncatedHeader { got: bytes.len() });
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != F3GI_MAGIC {
        return Err(F3giError::BadMagic { got: magic });
    }
    let schema_version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if schema_version != F3GI_SCHEMA_VERSION {
        return Err(F3giError::UnsupportedVersion {
            version: schema_version,
        });
    }
    let storage_mode = F3giStorageMode::from_u8(bytes[6])
        .ok_or(F3giError::InvalidStorageMode { raw: bytes[6] })?;
    let flags = bytes[7];
    if (flags & !F3GI_ALL_KNOWN_FLAGS) != 0 {
        return Err(F3giError::ReservedFieldNonZero);
    }
    let sample_count_per_point = u16::from_le_bytes([bytes[8], bytes[9]]);
    if sample_count_per_point == 0 {
        return Err(F3giError::InvalidDimensions {
            reason: "sample_count_per_point must be >= 1",
        });
    }
    let atlas_width = u16::from_le_bytes([bytes[10], bytes[11]]);
    let atlas_height = u16::from_le_bytes([bytes[12], bytes[13]]);
    let reserved = u16::from_le_bytes([bytes[14], bytes[15]]);
    if reserved != 0 {
        return Err(F3giError::ReservedFieldNonZero);
    }
    let element_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    if element_count == 0 {
        return Err(F3giError::InvalidDimensions {
            reason: "element_count must be >= 1",
        });
    }
    if element_count > MAX_F3GI_ELEMENTS {
        return Err(F3giError::ElementLimitExceeded {
            count: element_count,
        });
    }
    match storage_mode {
        F3giStorageMode::VertexStream => {
            if atlas_width != 0 || atlas_height != 0 {
                return Err(F3giError::InvalidDimensions {
                    reason: "VertexStream container must have 0x0 atlas dimensions",
                });
            }
        }
        F3giStorageMode::AtlasUv1 => {
            if atlas_width == 0
                || atlas_height == 0
                || atlas_width > MAX_F3GI_ATLAS_DIM
                || atlas_height > MAX_F3GI_ATLAS_DIM
            {
                return Err(F3giError::InvalidDimensions {
                    reason: "AtlasUv1 dimensions out of bounds",
                });
            }
            if element_count != u32::from(atlas_width) * u32::from(atlas_height) {
                return Err(F3giError::InvalidDimensions {
                    reason: "AtlasUv1 element_count != atlas_width * atlas_height",
                });
            }
        }
    }
    let expected_len = (element_count as usize)
        .checked_mul(4)
        .and_then(|p| p.checked_add(F3GI_HEADER_BYTES))
        .ok_or(F3giError::ElementLimitExceeded {
            count: element_count,
        })?;
    if bytes.len() != expected_len {
        return Err(F3giError::LengthMismatch {
            got: bytes.len(),
            expected: expected_len,
        });
    }

    let geometry_hash_lo = u64::from_le_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
    ]);
    let geometry_hash_hi = u64::from_le_bytes([
        bytes[28], bytes[29], bytes[30], bytes[31], bytes[32], bytes[33], bytes[34], bytes[35],
    ]);
    let stored_checksum = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
    let payload = &bytes[F3GI_HEADER_BYTES..];

    let mut computed = fnv1a_32_update(0x811c_9dc5, &bytes[..36]);
    computed = fnv1a_32_update(computed, payload);
    if computed != stored_checksum {
        return Err(F3giError::ChecksumMismatch {
            stored: stored_checksum,
            computed,
        });
    }

    Ok(F3giView {
        header: F3giHeader {
            schema_version,
            storage_mode,
            flags,
            sample_count_per_point,
            atlas_width,
            atlas_height,
            element_count,
            geometry_hash_lo,
            geometry_hash_hi,
            payload_checksum: stored_checksum,
        },
        rgba8_payload: payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn f3gi_v1_round_trip_vertex_and_atlas_and_parity_emits_zero_bytes() {
        let geom_hash = hash_geometry_for_f3gi(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[[0.0, 0.0, 1.0]; 3],
            None,
            &[0, 1, 2],
        );
        let payload = vec![200u8, 255, 128, 128, 120, 40, 140, 110, 64, 0, 128, 200];

        // Parity MUST emit zero bytes!
        assert_eq!(
            encode_f3gi_for_preset(
                "parity",
                F3giStorageMode::VertexStream,
                F3GI_ALL_KNOWN_FLAGS,
                64,
                0,
                0,
                3,
                geom_hash,
                &payload,
            )
            .unwrap(),
            None
        );

        let encoded = encode_f3gi_for_preset(
            "studio",
            F3giStorageMode::VertexStream,
            F3GI_ALL_KNOWN_FLAGS,
            64,
            0,
            0,
            3,
            geom_hash,
            &payload,
        )
        .unwrap()
        .expect("studio must emit F3GI bytes");
        assert_eq!(encoded.len(), F3GI_HEADER_BYTES + 12);

        let view = decode_f3gi_v1(&encoded).expect("valid F3GI v1 decodes cleanly");
        assert_eq!(view.header.storage_mode, F3giStorageMode::VertexStream);
        assert_eq!(view.header.sample_count_per_point, 64);
        assert_eq!(view.header.element_count, 3);
        assert_eq!(view.header.geometry_hash_lo, geom_hash.0);
        assert_eq!(view.header.geometry_hash_hi, geom_hash.1);
        assert_eq!(view.rgba8_payload, payload.as_slice());

        // AtlasUv1 round-trip
        let atlas_payload = vec![180u8; 4 * 4 * 4];
        let atlas_bytes = encode_f3gi_v1(
            F3giStorageMode::AtlasUv1,
            F3GI_ALL_KNOWN_FLAGS,
            128,
            4,
            4,
            16,
            geom_hash,
            &atlas_payload,
        )
        .unwrap();
        let atlas_view = decode_f3gi_v1(&atlas_bytes).unwrap();
        assert_eq!(atlas_view.header.storage_mode, F3giStorageMode::AtlasUv1);
        assert_eq!(atlas_view.header.atlas_width, 4);
        assert_eq!(atlas_view.header.atlas_height, 4);
        assert_eq!(atlas_view.rgba8_payload, atlas_payload.as_slice());
    }

    #[test]
    fn f3gi_v1_decoder_rejects_corrupt_truncated_and_fuzz_inputs_without_panic() {
        let valid = encode_f3gi_v1(
            F3giStorageMode::VertexStream,
            F3GI_ALL_KNOWN_FLAGS,
            64,
            0,
            0,
            4,
            (0x1234, 0x5678),
            &[99u8; 16],
        )
        .unwrap();

        // Truncated header / payload
        for trunc in [0, 3, 19, 39, 40, 55] {
            assert!(decode_f3gi_v1(&valid[..trunc]).is_err());
        }
        // Trailing garbage byte
        let mut extra = valid.clone();
        extra.push(0);
        assert!(matches!(
            decode_f3gi_v1(&extra),
            Err(F3giError::LengthMismatch { .. })
        ));
        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_f3gi_v1(&bad_magic),
            Err(F3giError::BadMagic { .. })
        ));
        // Unsupported version
        let mut bad_ver = valid.clone();
        bad_ver[4] = 99;
        assert!(matches!(
            decode_f3gi_v1(&bad_ver),
            Err(F3giError::UnsupportedVersion { version: 99 })
        ));
        // Invalid storage mode
        let mut bad_mode = valid.clone();
        bad_mode[6] = 7;
        assert!(matches!(
            decode_f3gi_v1(&bad_mode),
            Err(F3giError::InvalidStorageMode { raw: 7 })
        ));
        // Non-zero reserved flags & header bytes
        let mut bad_flags = valid.clone();
        bad_flags[7] = 0x80;
        assert_eq!(
            decode_f3gi_v1(&bad_flags),
            Err(F3giError::ReservedFieldNonZero)
        );
        let mut bad_res = valid.clone();
        bad_res[14] = 1;
        assert_eq!(
            decode_f3gi_v1(&bad_res),
            Err(F3giError::ReservedFieldNonZero)
        );
        // Element count overflow / OOM attack (0xFFFF_FFFF)
        let mut oom = valid.clone();
        oom[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_f3gi_v1(&oom),
            Err(F3giError::ElementLimitExceeded { .. })
        ));
        // Bit-flip in payload caught by checksum
        let mut flipped = valid.clone();
        flipped[44] ^= 0x01;
        assert!(matches!(
            decode_f3gi_v1(&flipped),
            Err(F3giError::ChecksumMismatch { .. })
        ));

        // Deterministic pseudo-random fuzz sweep across 128 corrupted mutations: never panics!
        let mut seed = 0xdead_beef_1234_5678u64;
        for _ in 0..128 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let mut mutated = valid.clone();
            let pos = (seed as usize) % mutated.len();
            mutated[pos] ^= ((seed >> 24) as u8).max(1);
            assert!(decode_f3gi_v1(&mutated).is_err());
        }
    }
}
