//! Safe, bounds-checked glTF 2.0 Binary (`.glb`) container parser, builder,
//! and accessor/bufferView range validator.

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;

/// glTF 2.0 binary magic (`"glTF"` in little-endian ASCII).
pub const GLB_MAGIC: u32 = 0x4654_6C67;

/// Supported glTF binary container version.
pub const GLB_VERSION_2: u32 = 2;

/// Fixed 12-byte GLB header size (`magic`, `version`, `length`).
pub const GLB_HEADER_BYTES: usize = 12;

/// Fixed 8-byte GLB chunk header size (`chunkLength`, `chunkType`).
pub const GLB_CHUNK_HEADER_BYTES: usize = 8;

/// JSON chunk type identifier (`"JSON"` in little-endian ASCII).
pub const GLB_CHUNK_TYPE_JSON: u32 = 0x4E4F_534A;

/// Binary buffer chunk type identifier (`"BIN\0"` in little-endian ASCII).
pub const GLB_CHUNK_TYPE_BIN: u32 = 0x004E_4942;

/// Structured errors returned by asset container and accessor validators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetError {
    /// Input buffer is shorter than the required header or chunk bytes.
    Truncated {
        /// Minimum bytes required.
        expected_min: usize,
        /// Actual bytes available.
        actual: usize,
    },
    /// GLB magic did not match `0x46546C67` (`"glTF"`).
    InvalidMagic {
        /// Observed little-endian u32 magic.
        found: u32,
    },
    /// Unsupported GLB container version.
    UnsupportedVersion {
        /// Observed version number.
        found: u32,
    },
    /// Declared total length in header did not match input buffer length.
    LengthMismatch {
        /// Length encoded in the 12-byte header.
        declared: usize,
        /// Actual slice length provided.
        actual: usize,
    },
    /// Chunk byte length was not 4-byte aligned per glTF 2.0 §4.4.
    UnalignedChunkLength {
        /// Chunk length in bytes.
        chunk_length: usize,
    },
    /// First GLB chunk was not `JSON`.
    FirstChunkNotJson {
        /// Observed chunk type identifier.
        found_type: u32,
    },
    /// First GLB JSON chunk had zero byte length.
    EmptyJsonChunk,
    /// BIN chunk appeared after a non-BIN chunk (violates glTF 2.0 §4.4.1).
    BinChunkNotSecond,
    /// Second GLB chunk had an unrecognized or duplicate type.
    DuplicateBinChunk,
    /// JSON chunk bytes were not valid UTF-8.
    InvalidJsonUtf8,
    /// Encoded GLB total byte length exceeded 32-bit GLB header limit (`u32::MAX`).
    ContainerTooLarge {
        /// Required total byte length.
        total_len: usize,
    },
    /// Accessor element byte width was zero.
    ZeroElementSize,
    /// Accessor component alignment was zero or not a power of two.
    InvalidAlignment {
        /// Observed alignment.
        alignment: usize,
    },
    /// Accessor or bufferView byte range exceeded backing buffer or overflowed.
    AccessorOutOfBounds {
        /// Required end offset in bytes.
        required_end: usize,
        /// Backing buffer length in bytes.
        buffer_len: usize,
    },
    /// Accessor stride was non-zero yet smaller than one element's byte width.
    InvalidStride {
        /// Configured byte stride.
        byte_stride: usize,
        /// Minimum bytes required per element.
        elem_bytes: usize,
    },
    /// Accessor byte offset or stride violated WebGPU/glTF alignment.
    UnalignedAccessor {
        /// Observed offset or stride.
        value: usize,
        /// Required alignment in bytes.
        alignment: usize,
    },
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated {
                expected_min,
                actual,
            } => {
                write!(
                    f,
                    "GLB truncated: need >= {expected_min} bytes, got {actual}"
                )
            }
            Self::InvalidMagic { found } => {
                write!(
                    f,
                    "invalid GLB magic: 0x{found:08X} (expected 0x{GLB_MAGIC:08X})"
                )
            }
            Self::UnsupportedVersion { found } => {
                write!(
                    f,
                    "unsupported GLB version {found} (expected {GLB_VERSION_2})"
                )
            }
            Self::LengthMismatch { declared, actual } => {
                write!(
                    f,
                    "GLB declared length {declared} != actual length {actual}"
                )
            }
            Self::UnalignedChunkLength { chunk_length } => {
                write!(f, "GLB chunk length {chunk_length} is not 4-byte aligned")
            }
            Self::FirstChunkNotJson { found_type } => {
                write!(
                    f,
                    "first GLB chunk must be JSON (0x{GLB_CHUNK_TYPE_JSON:08X}), found 0x{found_type:08X}"
                )
            }
            Self::EmptyJsonChunk => write!(f, "GLB JSON chunk cannot be empty"),
            Self::BinChunkNotSecond => {
                write!(f, "GLB BIN chunk must immediately follow JSON chunk")
            }
            Self::DuplicateBinChunk => write!(f, "GLB contains multiple BIN chunks"),
            Self::InvalidJsonUtf8 => write!(f, "GLB JSON chunk is not valid UTF-8"),
            Self::ContainerTooLarge { total_len } => {
                write!(f, "GLB container size {total_len} exceeds 32-bit GLB limit")
            }
            Self::ZeroElementSize => write!(f, "accessor element size must be > 0"),
            Self::InvalidAlignment { alignment } => {
                write!(
                    f,
                    "accessor alignment {alignment} must be a non-zero power of two"
                )
            }
            Self::AccessorOutOfBounds {
                required_end,
                buffer_len,
            } => {
                write!(
                    f,
                    "accessor requires {required_end} bytes, backing buffer has {buffer_len}"
                )
            }
            Self::InvalidStride {
                byte_stride,
                elem_bytes,
            } => {
                write!(
                    f,
                    "accessor byteStride {byte_stride} < element size {elem_bytes}"
                )
            }
            Self::UnalignedAccessor { value, alignment } => {
                write!(
                    f,
                    "accessor value {value} is not aligned to {alignment} bytes"
                )
            }
        }
    }
}

/// Zero-copy validated view into a glTF 2.0 `.glb` container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlbView<'a> {
    /// Container version (always `2`).
    pub version: u32,
    /// Borrowed UTF-8 JSON chunk payload (trimmed of trailing spec 0x20 padding).
    pub json: &'a str,
    /// Optional borrowed binary buffer chunk payload.
    pub bin: Option<&'a [u8]>,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, AssetError> {
    let end = offset.checked_add(4).ok_or(AssetError::Truncated {
        expected_min: usize::MAX,
        actual: bytes.len(),
    })?;
    let slice = bytes.get(offset..end).ok_or(AssetError::Truncated {
        expected_min: end,
        actual: bytes.len(),
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Parses and strictly validates a glTF 2.0 `.glb` binary container without copying payloads.
pub fn parse_glb(bytes: &[u8]) -> Result<GlbView<'_>, AssetError> {
    if bytes.len() < GLB_HEADER_BYTES {
        return Err(AssetError::Truncated {
            expected_min: GLB_HEADER_BYTES,
            actual: bytes.len(),
        });
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(AssetError::InvalidMagic { found: magic });
    }
    let version = read_u32_le(bytes, 4)?;
    if version != GLB_VERSION_2 {
        return Err(AssetError::UnsupportedVersion { found: version });
    }
    let declared_len = read_u32_le(bytes, 8)? as usize;
    if declared_len != bytes.len() {
        return Err(AssetError::LengthMismatch {
            declared: declared_len,
            actual: bytes.len(),
        });
    }

    let mut cursor = GLB_HEADER_BYTES;
    if bytes.len().saturating_sub(cursor) < GLB_CHUNK_HEADER_BYTES {
        return Err(AssetError::Truncated {
            expected_min: cursor.saturating_add(GLB_CHUNK_HEADER_BYTES),
            actual: bytes.len(),
        });
    }

    // Chunk 0 MUST be non-empty JSON.
    let json_len = read_u32_le(bytes, cursor)? as usize;
    let json_type = read_u32_le(bytes, cursor + 4)?;
    cursor += GLB_CHUNK_HEADER_BYTES;
    if json_type != GLB_CHUNK_TYPE_JSON {
        return Err(AssetError::FirstChunkNotJson {
            found_type: json_type,
        });
    }
    if json_len == 0 {
        return Err(AssetError::EmptyJsonChunk);
    }
    if json_len % 4 != 0 {
        return Err(AssetError::UnalignedChunkLength {
            chunk_length: json_len,
        });
    }
    let json_end = cursor.checked_add(json_len).ok_or(AssetError::Truncated {
        expected_min: usize::MAX,
        actual: bytes.len(),
    })?;
    let json_bytes = bytes.get(cursor..json_end).ok_or(AssetError::Truncated {
        expected_min: json_end,
        actual: bytes.len(),
    })?;
    let json_raw = core::str::from_utf8(json_bytes).map_err(|_| AssetError::InvalidJsonUtf8)?;
    let json = json_raw.trim_end_matches(' ');
    if json.is_empty() {
        return Err(AssetError::EmptyJsonChunk);
    }
    cursor = json_end;

    // Optional subsequent chunks: BIN (if present) MUST be chunk 1 per glTF 2.0 §4.4.1;
    // unknown extension chunks after BIN (or when no BIN exists) are skipped safely.
    let mut bin: Option<&[u8]> = None;
    let mut chunk_index: usize = 1;
    while cursor < bytes.len() {
        if bytes.len().saturating_sub(cursor) < GLB_CHUNK_HEADER_BYTES {
            return Err(AssetError::Truncated {
                expected_min: cursor.saturating_add(GLB_CHUNK_HEADER_BYTES),
                actual: bytes.len(),
            });
        }
        let chunk_len = read_u32_le(bytes, cursor)? as usize;
        let chunk_type = read_u32_le(bytes, cursor + 4)?;
        cursor += GLB_CHUNK_HEADER_BYTES;
        if chunk_len % 4 != 0 {
            return Err(AssetError::UnalignedChunkLength {
                chunk_length: chunk_len,
            });
        }
        let chunk_end = cursor.checked_add(chunk_len).ok_or(AssetError::Truncated {
            expected_min: usize::MAX,
            actual: bytes.len(),
        })?;
        let chunk_data = bytes.get(cursor..chunk_end).ok_or(AssetError::Truncated {
            expected_min: chunk_end,
            actual: bytes.len(),
        })?;
        if chunk_type == GLB_CHUNK_TYPE_BIN {
            if bin.is_some() {
                return Err(AssetError::DuplicateBinChunk);
            }
            if chunk_index != 1 {
                return Err(AssetError::BinChunkNotSecond);
            }
            bin = Some(chunk_data);
        }
        cursor = chunk_end;
        chunk_index = chunk_index.saturating_add(1);
    }

    Ok(GlbView { version, json, bin })
}

/// Checked glTF 2.0 `.glb` container encoder rejecting empty JSON or >4GiB overflow.
pub fn try_build_glb(json: &str, bin: Option<&[u8]>) -> Result<Vec<u8>, AssetError> {
    if json.trim().is_empty() {
        return Err(AssetError::EmptyJsonChunk);
    }
    let json_bytes = json.as_bytes();
    let json_pad = (4 - (json_bytes.len() % 4)) % 4;
    let json_chunk_len =
        json_bytes
            .len()
            .checked_add(json_pad)
            .ok_or(AssetError::ContainerTooLarge {
                total_len: usize::MAX,
            })?;
    let json_chunk_len_u32 =
        u32::try_from(json_chunk_len).map_err(|_| AssetError::ContainerTooLarge {
            total_len: json_chunk_len,
        })?;

    let (bin_total_bytes, bin_chunk_len_u32, bin_pad) = match bin {
        Some(b) => {
            let pad = (4 - (b.len() % 4)) % 4;
            let clen = b
                .len()
                .checked_add(pad)
                .ok_or(AssetError::ContainerTooLarge {
                    total_len: usize::MAX,
                })?;
            let clen_u32 = u32::try_from(clen)
                .map_err(|_| AssetError::ContainerTooLarge { total_len: clen })?;
            let total =
                GLB_CHUNK_HEADER_BYTES
                    .checked_add(clen)
                    .ok_or(AssetError::ContainerTooLarge {
                        total_len: usize::MAX,
                    })?;
            (total, clen_u32, pad)
        }
        None => (0, 0u32, 0),
    };

    let total_len = GLB_HEADER_BYTES
        .checked_add(GLB_CHUNK_HEADER_BYTES)
        .and_then(|v| v.checked_add(json_chunk_len))
        .and_then(|v| v.checked_add(bin_total_bytes))
        .ok_or(AssetError::ContainerTooLarge {
            total_len: usize::MAX,
        })?;
    let total_len_u32 =
        u32::try_from(total_len).map_err(|_| AssetError::ContainerTooLarge { total_len })?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
    out.extend_from_slice(&total_len_u32.to_le_bytes());

    out.extend_from_slice(&json_chunk_len_u32.to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_TYPE_JSON.to_le_bytes());
    out.extend_from_slice(json_bytes);
    for _ in 0..json_pad {
        out.push(b' ');
    }

    if let Some(b) = bin {
        out.extend_from_slice(&bin_chunk_len_u32.to_le_bytes());
        out.extend_from_slice(&GLB_CHUNK_TYPE_BIN.to_le_bytes());
        out.extend_from_slice(b);
        for _ in 0..bin_pad {
            out.push(0u8);
        }
    }

    Ok(out)
}

/// Encodes a spec-compliant glTF 2.0 `.glb` container with 4-byte aligned JSON (0x20)
/// and optional BIN (0x00) chunks.
///
/// Panics only if `json` is empty or total length exceeds `u32::MAX`; prefer
/// [`try_build_glb`] for untrusted inputs.
pub fn build_glb(json: &str, bin: Option<&[u8]>) -> Vec<u8> {
    try_build_glb(json, bin).expect("build_glb requires non-empty JSON and <= 4GiB container size")
}

/// Validates a glTF 2.0 accessor byte range against a backing bufferView / BIN chunk.
///
/// Enforces power-of-two `component_align`, `elem_bytes > 0`, stride >= element size when strided,
/// overflow-safe span calculation, and strict bounds against `buffer_len`.
pub fn validate_accessor_range(
    buffer_len: usize,
    byte_offset: usize,
    byte_stride: usize,
    count: usize,
    elem_bytes: usize,
    component_align: usize,
) -> Result<usize, AssetError> {
    if elem_bytes == 0 {
        return Err(AssetError::ZeroElementSize);
    }
    if component_align == 0 || !component_align.is_power_of_two() {
        return Err(AssetError::InvalidAlignment {
            alignment: component_align,
        });
    }
    if component_align > 1 && byte_offset % component_align != 0 {
        return Err(AssetError::UnalignedAccessor {
            value: byte_offset,
            alignment: component_align,
        });
    }
    let effective_stride = if byte_stride == 0 {
        elem_bytes
    } else {
        if byte_stride < elem_bytes {
            return Err(AssetError::InvalidStride {
                byte_stride,
                elem_bytes,
            });
        }
        if component_align > 1 && byte_stride % component_align != 0 {
            return Err(AssetError::UnalignedAccessor {
                value: byte_stride,
                alignment: component_align,
            });
        }
        byte_stride
    };

    if count == 0 {
        if byte_offset > buffer_len {
            return Err(AssetError::AccessorOutOfBounds {
                required_end: byte_offset,
                buffer_len,
            });
        }
        return Ok(byte_offset);
    }

    let span = (count - 1)
        .checked_mul(effective_stride)
        .and_then(|s| s.checked_add(elem_bytes))
        .and_then(|s| byte_offset.checked_add(s))
        .ok_or(AssetError::AccessorOutOfBounds {
            required_end: usize::MAX,
            buffer_len,
        })?;

    if span > buffer_len {
        return Err(AssetError::AccessorOutOfBounds {
            required_end: span,
            buffer_len,
        });
    }
    Ok(span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glb_build_and_parse_roundtrip_preserves_json_and_bin() {
        let json = r#"{"asset":{"version":"2.0"}}"#;
        let bin = [1u8, 2, 3, 4, 5];
        let encoded = build_glb(json, Some(&bin));
        assert_eq!(encoded.len() % 4, 0);

        let view = parse_glb(&encoded).expect("valid GLB must parse");
        assert_eq!(view.version, 2);
        assert_eq!(view.json, json);
        let parsed_bin = view.bin.expect("BIN chunk present");
        assert_eq!(&parsed_bin[..bin.len()], &bin);
        assert_eq!(parsed_bin.len(), 8); // padded to 4-byte multiple with 0x00
    }

    #[test]
    fn glb_rejects_bad_magic_version_truncation_and_duplicate_bin() {
        let mut bad = build_glb("{}", None);
        bad[0] = b'X';
        assert!(matches!(
            parse_glb(&bad),
            Err(AssetError::InvalidMagic { .. })
        ));

        let mut bad_ver = build_glb("{}", None);
        bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            parse_glb(&bad_ver),
            Err(AssetError::UnsupportedVersion { found: 1 })
        );

        let trunc = &bad_ver[..8];
        assert!(matches!(
            parse_glb(trunc),
            Err(AssetError::Truncated { .. })
        ));

        // Duplicate BIN chunk must fail.
        let mut dup = build_glb("{}", Some(&[1, 2, 3, 4]));
        let extra_len = 4u32;
        dup.extend_from_slice(&extra_len.to_le_bytes());
        dup.extend_from_slice(&GLB_CHUNK_TYPE_BIN.to_le_bytes());
        dup.extend_from_slice(&[5, 6, 7, 8]);
        let new_total = dup.len() as u32;
        dup[8..12].copy_from_slice(&new_total.to_le_bytes());
        assert_eq!(parse_glb(&dup), Err(AssetError::DuplicateBinChunk));
    }

    #[test]
    fn accessor_range_validator_catches_overflow_misalignment_and_short_stride() {
        // 100 vec3<f32> interleaved with stride 32 at offset 16
        let end = validate_accessor_range(4096, 16, 32, 100, 12, 4).expect("valid interleaved");
        assert_eq!(end, 16 + 99 * 32 + 12);

        assert_eq!(
            validate_accessor_range(4096, 14, 32, 10, 12, 4),
            Err(AssetError::UnalignedAccessor {
                value: 14,
                alignment: 4
            })
        );
        assert_eq!(
            validate_accessor_range(4096, 0, 8, 10, 12, 4),
            Err(AssetError::InvalidStride {
                byte_stride: 8,
                elem_bytes: 12
            })
        );
        assert!(matches!(
            validate_accessor_range(128, 0, 32, 100, 12, 4),
            Err(AssetError::AccessorOutOfBounds { .. })
        ));
        assert_eq!(
            validate_accessor_range(128, 0, 0, 1, 0, 4),
            Err(AssetError::ZeroElementSize)
        );
        assert_eq!(
            validate_accessor_range(128, 0, 0, 1, 4, 3),
            Err(AssetError::InvalidAlignment { alignment: 3 })
        );
        assert_eq!(try_build_glb("   ", None), Err(AssetError::EmptyJsonChunk));
    }
}
