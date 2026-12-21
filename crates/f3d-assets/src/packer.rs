//! Standalone HTML packer, context-aware HTML/script encoder, bounded-chunk
//! Base64 codec with startup memory accounting, minimal CSP publication, and
//! networked/isolated deployment selector (`F3D-10.2` / `jlu.2` & `F3D-10.3` / `jlu.3`).
//!
//! ## Core Guarantees (Plan §3.1, §10.3, §10.4)
//! - **Context-aware script/HTML encoding:** Source strings containing `</script>`,
//!   `<!--`, `-->`, `<script`, or U+2028/U+2029 NEVER terminate a generated `<script>`
//!   element; every emitted document is validated by reparsing script tag boundaries.
//! - **Bounded-chunk Base64 + honest memory accounting:** Embedded Wasm/assets decode
//!   in bounded chunks (`DEFAULT_BASE64_CHUNK_BYTES = 64 KiB`), releasing intermediate
//!   strings promptly, while honestly reporting `streaming_wasm_compilation_available = false`
//!   plus download bytes and peak startup memory.
//! - **Honest deployment selection:** Open or live-service applications are refused for
//!   standalone offline packing and routed to `NetworkedModule`, never labeled offline-equivalent.
//! - **Isolated accelerated profile:** Emits and verifies exact `COOP`/`COEP` response headers.
//! - Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::closure::StrictClosureReport;

/// Default raw byte chunk size (`64 KiB`) for bounded-chunk Base64 embedding.
pub const DEFAULT_BASE64_CHUNK_BYTES: usize = 65_536;

/// Required `Cross-Origin-Opener-Policy` value for the isolated accelerated profile (`F3D-10.3`).
pub const REQUIRED_COOP_HEADER: &str = "same-origin";

/// Required `Cross-Origin-Embedder-Policy` value for the isolated accelerated profile (`F3D-10.3`).
pub const REQUIRED_COEP_HEADER: &str = "require-corp";

/// Structured packing, encoding, and reparse validation errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    /// Strict standalone closure check failed; application must deploy in networked/module mode.
    OpenClosure(String),
    /// Malformed Base64 payload during decoding.
    InvalidBase64(String),
    /// Emitted HTML failed `<script>` reparse boundary verification.
    ReparseValidationFailed(String),
    /// Invalid configuration (e.g. zero chunk size).
    InvalidConfig(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenClosure(m) => write!(f, "standalone closure open: {m}"),
            Self::InvalidBase64(m) => write!(f, "invalid base64: {m}"),
            Self::ReparseValidationFailed(m) => write!(f, "HTML script reparse failed: {m}"),
            Self::InvalidConfig(m) => write!(f, "invalid pack configuration: {m}"),
        }
    }
}

/// Escapes untrusted text for safe placement in HTML text nodes.
#[must_use]
pub fn escape_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes untrusted text for safe placement inside double-quoted HTML attributes.
#[must_use]
pub fn escape_html_attr(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Encodes an arbitrary string as a JavaScript string literal safe for inline `<script>` bodies.
///
/// Escapes JSON special characters AND neutralizes every HTML5 script-data breakout sequence:
/// `<` (`\u003c`), `>` (`\u003e`), `&` (`\u0026`), U+2028 (`\u2028`), and U+2029 (`\u2029`).
/// This guarantees `</script>`, `<!--`, `-->`, and `<script>` can NEVER terminate or corrupt
/// an enclosing HTML `<script>` element.
#[must_use]
pub fn encode_script_safe_json_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Validates an arbitrary raw JavaScript/module source string for safe embedding inside
/// `<script>...</script>`, rejecting any raw `</script` or unclosed HTML comment breakout.
pub fn validate_inline_script_source(source: &str) -> Result<(), PackError> {
    let lower = source.to_ascii_lowercase();
    if lower.contains("</script") {
        return Err(PackError::ReparseValidationFailed(String::from(
            "inline script source contains raw '</script' breakout sequence",
        )));
    }
    if lower.contains("<!--") {
        return Err(PackError::ReparseValidationFailed(String::from(
            "inline script source contains raw '<!--' HTML comment breakout sequence",
        )));
    }
    Ok(())
}

/// Reparses `<script>` element boundaries in an emitted standalone HTML document
/// using HTML5 script-data rules, verifying exact element balance and expected script count.
pub fn validate_emitted_html_scripts(
    html: &str,
    expected_script_count: usize,
) -> Result<usize, PackError> {
    let bytes = html.as_bytes();
    let lower = html.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut script_count = 0usize;

    while i < len {
        if lb[i] == b'<' {
            // Check for unexpected stray </script outside a script element
            if lb[i..].starts_with(b"</script")
                && matches!(
                    lb.get(i + 8),
                    Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/') | None
                )
            {
                return Err(PackError::ReparseValidationFailed(format!(
                    "stray </script> closing tag outside script element at byte {i}"
                )));
            }
            // Check for <script start tag
            if lb[i..].starts_with(b"<script")
                && matches!(
                    lb.get(i + 7),
                    Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')
                )
            {
                // Find end of opening tag `>`
                let Some(rel_gt) = lower[i..].find('>') else {
                    return Err(PackError::ReparseValidationFailed(format!(
                        "unterminated <script opening tag at byte {i}"
                    )));
                };
                let body_start = i + rel_gt + 1;
                // Scan script body until matching </script>
                let mut j = body_start;
                let mut found_close = None;
                while j < len {
                    if lb[j] == b'<' && lb[j..].starts_with(b"</script") {
                        let after = j + 8;
                        if matches!(
                            lb.get(after),
                            Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')
                        ) {
                            let Some(close_gt) = lower[after..].find('>') else {
                                return Err(PackError::ReparseValidationFailed(format!(
                                    "unterminated </script closing tag at byte {j}"
                                )));
                            };
                            found_close = Some((j, after + close_gt + 1));
                            break;
                        }
                    }
                    j += 1;
                }
                let Some((body_end, next_pos)) = found_close else {
                    return Err(PackError::ReparseValidationFailed(format!(
                        "unclosed <script> element starting at byte {i}"
                    )));
                };
                let body = &lower[body_start..body_end];
                if body.contains("<!--") {
                    return Err(PackError::ReparseValidationFailed(format!(
                        "script body #{script_count} contains raw '<!--' sequence"
                    )));
                }
                script_count += 1;
                i = next_pos;
                continue;
            }
        }
        i += 1;
    }

    if script_count != expected_script_count {
        return Err(PackError::ReparseValidationFailed(format!(
            "expected {expected_script_count} <script> elements after reparse, found {script_count}"
        )));
    }
    Ok(script_count)
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 Base64 encoder (`#![forbid(unsafe_code)]`, `no_std + alloc`).
#[must_use]
pub fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Standard RFC 4648 Base64 decoder rejecting malformed characters and invalid padding.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, PackError> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(PackError::InvalidBase64(format!(
            "base64 length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (chunk_idx, q) in bytes.chunks_exact(4).enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let a = b64_val(q[0])
            .ok_or_else(|| PackError::InvalidBase64(format!("invalid byte {}", q[0])))?;
        let b = b64_val(q[1])
            .ok_or_else(|| PackError::InvalidBase64(format!("invalid byte {}", q[1])))?;
        if q[2] == b'=' {
            if !is_last || q[3] != b'=' || (b & 0x0f) != 0 {
                return Err(PackError::InvalidBase64(String::from("invalid padding")));
            }
            out.push((a << 2) | (b >> 4));
        } else if q[3] == b'=' {
            if !is_last {
                return Err(PackError::InvalidBase64(String::from("premature padding")));
            }
            let c = b64_val(q[2])
                .ok_or_else(|| PackError::InvalidBase64(format!("invalid byte {}", q[2])))?;
            if (c & 0x03) != 0 {
                return Err(PackError::InvalidBase64(String::from(
                    "non-canonical padding bits",
                )));
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = b64_val(q[2])
                .ok_or_else(|| PackError::InvalidBase64(format!("invalid byte {}", q[2])))?;
            let d = b64_val(q[3])
                .ok_or_else(|| PackError::InvalidBase64(format!("invalid byte {}", q[3])))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

/// Encodes `input` into bounded-size Base64 chunks (`chunk_raw_bytes` rounded down to multiple of 3).
pub fn encode_base64_chunked(
    input: &[u8],
    chunk_raw_bytes: usize,
) -> Result<Vec<String>, PackError> {
    if chunk_raw_bytes < 3 {
        return Err(PackError::InvalidConfig(String::from(
            "chunk_raw_bytes must be >= 3",
        )));
    }
    let aligned_chunk = (chunk_raw_bytes / 3) * 3;
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let mut chunks = Vec::with_capacity(input.len().div_ceil(aligned_chunk));
    for slice in input.chunks(aligned_chunk) {
        chunks.push(encode_base64(slice));
    }
    Ok(chunks)
}

/// Decodes bounded Base64 chunks sequentially into a single contiguous byte buffer.
pub fn decode_base64_chunked(chunks: &[String]) -> Result<Vec<u8>, PackError> {
    let mut out = Vec::new();
    for ch in chunks {
        let decoded = decode_base64(ch)?;
        out.extend_from_slice(&decoded);
    }
    Ok(out)
}

/// Minimal published Content-Security-Policy directive set for a standalone artifact (`F3D-10.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CspPolicy {
    /// Ordered `directive-name -> value` map.
    pub directives: BTreeMap<String, String>,
    /// Canonical single-line CSP header / `<meta>` value.
    pub header_value: String,
}

/// Computes the minimal CSP directive set required by the embedded capabilities.
#[must_use]
pub fn compute_standalone_csp(
    has_wasm: bool,
    has_data_url_modules: bool,
    has_blob_workers: bool,
    has_inline_styles: bool,
    has_embedded_assets: bool,
) -> CspPolicy {
    let mut directives = BTreeMap::new();
    directives.insert(String::from("default-src"), String::from("'none'"));
    directives.insert(String::from("connect-src"), String::from("'none'"));

    let mut script_tokens = vec!["'unsafe-inline'"];
    if has_wasm {
        script_tokens.push("'wasm-unsafe-eval'");
    }
    if has_data_url_modules {
        script_tokens.push("data:");
    }
    directives.insert(String::from("script-src"), script_tokens.join(" "));

    if has_inline_styles {
        directives.insert(String::from("style-src"), String::from("'unsafe-inline'"));
    }
    if has_blob_workers {
        directives.insert(String::from("worker-src"), String::from("blob:"));
    }
    if has_embedded_assets {
        directives.insert(String::from("img-src"), String::from("data: blob:"));
    }

    let header_value = directives
        .iter()
        .map(|(k, v)| format!("{k} {v}"))
        .collect::<Vec<_>>()
        .join("; ");

    CspPolicy {
        directives,
        header_value,
    }
}

/// One row of the artifact composition accounting table (`{category, raw_bytes, encoded_bytes}`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArtifactCategoryBytes {
    /// Category label (`html_shell`, `css`, `wgsl`, `wasm`, `assets`, `bootstrap_js`, `notices`).
    pub category: String,
    /// Unencoded source/binary byte count.
    pub raw_bytes: usize,
    /// Encoded byte count inside the emitted HTML artifact.
    pub encoded_bytes: usize,
}

/// Honest startup memory & download accounting for a packed artifact (`F3D-10.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StartupMemoryAccounting {
    /// Total emitted HTML download bytes (UTF-8).
    pub download_bytes: usize,
    /// Embedded Wasm decoded binary bytes.
    pub decoded_wasm_bytes: usize,
    /// Embedded binary assets decoded byte total.
    pub decoded_asset_bytes: usize,
    /// Bounded peak transient decode buffer size (1 chunk raw + encoded).
    pub max_chunk_transient_bytes: usize,
    /// Conservative estimated peak startup memory (HTML text retained + decoded payloads + 1 chunk transient).
    pub estimated_peak_startup_bytes: usize,
    /// Honestly false for standalone base64-embedded Wasm (no `WebAssembly.instantiateStreaming`).
    pub streaming_wasm_compilation_available: bool,
}

/// One embedded binary asset inside [`StandalonePackInput`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EmbeddedBinaryAsset {
    /// Canonical logical URI from `AssetManifest`.
    pub logical_uri: String,
    /// MIME type (`image/ktx2`, `model/gltf-binary`, etc.).
    pub media_type: String,
    /// Raw bytes to chunk-encode into Base64.
    pub bytes: Vec<u8>,
}

/// Complete input bundle for [`emit_standalone_html`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StandalonePackInput {
    /// Document `<title>`.
    pub title: String,
    /// Optional inline CSS.
    pub css: String,
    /// Map of `shader_id -> WGSL source` (may contain arbitrary hostile strings like `</script>`).
    pub wgsl_shaders: BTreeMap<String, String>,
    /// Optional embedded Wasm module bytes.
    pub wasm_bytes: Vec<u8>,
    /// Embedded binary assets.
    pub assets: Vec<EmbeddedBinaryAsset>,
    /// Bootstrap JS source executed after chunked decode completes (validated for script safety).
    pub bootstrap_js: String,
    /// Third-party notices / license attribution strings.
    pub notices: Vec<String>,
    /// Raw byte size per Base64 chunk (defaults to `DEFAULT_BASE64_CHUNK_BYTES`).
    pub chunk_raw_bytes: usize,
    /// Whether to emit a `<meta http-equiv="Content-Security-Policy">` tag in `<head>`.
    pub emit_csp_meta: bool,
    /// Whether data-URL module import maps are used.
    pub uses_data_url_modules: bool,
    /// Whether blob workers are spawned by the packed app.
    pub uses_blob_workers: bool,
}

/// Output of [`emit_standalone_html`] containing verified HTML, CSP, composition table, and memory report.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StandalonePackOutput {
    /// Self-contained, reparse-validated HTML5 document.
    pub html: String,
    /// Published minimal CSP policy.
    pub csp: CspPolicy,
    /// Category-by-category download composition table.
    pub composition: Vec<ArtifactCategoryBytes>,
    /// Honest download + peak startup memory accounting.
    pub memory: StartupMemoryAccounting,
    /// Number of `<script>` elements verified by HTML reparse.
    pub verified_script_elements: usize,
}

/// Emits a self-contained, reparse-validated standalone HTML document (`F3D-10.2`).
///
/// Refuses emission when `closure.closed == false`.
pub fn emit_standalone_html(
    input: &StandalonePackInput,
    closure: &StrictClosureReport,
) -> Result<StandalonePackOutput, PackError> {
    if !closure.closed {
        return Err(PackError::OpenClosure(format!(
            "cannot pack standalone HTML with {} closure violation(s); use networked/module deployment",
            closure.violations.len()
        )));
    }
    let chunk_size = if input.chunk_raw_bytes == 0 {
        DEFAULT_BASE64_CHUNK_BYTES
    } else {
        input.chunk_raw_bytes
    };
    if chunk_size < 3 {
        return Err(PackError::InvalidConfig(String::from(
            "chunk_raw_bytes must be >= 3",
        )));
    }
    validate_inline_script_source(&input.bootstrap_js)?;

    let has_wasm = !input.wasm_bytes.is_empty();
    let has_css = !input.css.is_empty();
    let has_assets = !input.assets.is_empty();

    let csp = compute_standalone_csp(
        has_wasm,
        input.uses_data_url_modules,
        input.uses_blob_workers,
        has_css,
        has_assets,
    );

    let wasm_chunks = encode_base64_chunked(&input.wasm_bytes, chunk_size)?;
    let wasm_encoded_bytes: usize = wasm_chunks.iter().map(String::len).sum();

    let mut asset_raw_total = 0usize;
    let mut asset_encoded_total = 0usize;
    let mut assets_js = String::from("{");
    for (idx, asset) in input.assets.iter().enumerate() {
        if idx > 0 {
            assets_js.push(',');
        }
        let chunks = encode_base64_chunked(&asset.bytes, chunk_size)?;
        asset_raw_total = asset_raw_total.saturating_add(asset.bytes.len());
        let enc_sum: usize = chunks.iter().map(String::len).sum();
        asset_encoded_total = asset_encoded_total.saturating_add(enc_sum);
        assets_js.push_str(&encode_script_safe_json_string(&asset.logical_uri));
        assets_js.push_str(":{\"mediaType\":");
        assets_js.push_str(&encode_script_safe_json_string(&asset.media_type));
        assets_js.push_str(",\"rawBytes\":");
        assets_js.push_str(&asset.bytes.len().to_string());
        assets_js.push_str(",\"chunks\":[");
        for (ci, c) in chunks.iter().enumerate() {
            if ci > 0 {
                assets_js.push(',');
            }
            assets_js.push_str(&encode_script_safe_json_string(c));
        }
        assets_js.push_str("]}");
    }
    assets_js.push('}');

    let mut wgsl_raw_total = 0usize;
    let mut wgsl_js = String::from("{");
    for (idx, (k, src)) in input.wgsl_shaders.iter().enumerate() {
        if idx > 0 {
            wgsl_js.push(',');
        }
        wgsl_raw_total = wgsl_raw_total.saturating_add(src.len());
        wgsl_js.push_str(&encode_script_safe_json_string(k));
        wgsl_js.push(':');
        wgsl_js.push_str(&encode_script_safe_json_string(src));
    }
    wgsl_js.push('}');

    let mut wasm_chunks_js = String::from("[");
    for (ci, c) in wasm_chunks.iter().enumerate() {
        if ci > 0 {
            wasm_chunks_js.push(',');
        }
        wasm_chunks_js.push_str(&encode_script_safe_json_string(c));
    }
    wasm_chunks_js.push(']');

    let mut notices_raw = 0usize;
    let mut notices_js = String::from("[");
    for (ni, n) in input.notices.iter().enumerate() {
        if ni > 0 {
            notices_js.push(',');
        }
        notices_raw = notices_raw.saturating_add(n.len());
        notices_js.push_str(&encode_script_safe_json_string(n));
    }
    notices_js.push(']');

    let mut html = String::new();
    html.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    if input.emit_csp_meta {
        html.push_str(&format!(
            "<meta http-equiv=\"Content-Security-Policy\" content=\"{}\">\n",
            escape_html_attr(&csp.header_value)
        ));
    }
    html.push_str(&format!(
        "<title>{}</title>\n",
        escape_html_text(&input.title)
    ));
    // Prevent browsers (notably Safari) from issuing an implicit `/favicon.ico` subresource
    // fetch that violates standalone `default-src 'none'; img-src data:` CSP policies:
    html.push_str("<link rel=\"icon\" href=\"data:,\">\n");
    let safe_css = if has_css {
        escape_style_close_tag(&input.css)
    } else {
        String::new()
    };
    if has_css {
        // Case-insensitively neutralize any `</style` breakout inside inline CSS:
        html.push_str("<style>");
        html.push_str(&safe_css);
        html.push_str("</style>\n");
    }
    html.push_str("</head>\n<body>\n<script type=\"module\">\n");
    html.push_str("const F3D_PACK_SHADERS = ");
    html.push_str(&wgsl_js);
    html.push_str(";\nconst F3D_PACK_NOTICES = ");
    html.push_str(&notices_js);
    html.push_str(";\nconst F3D_PACK_WASM_RAW_BYTES = ");
    html.push_str(&input.wasm_bytes.len().to_string());
    html.push_str(";\nconst F3D_PACK_WASM_CHUNKS = ");
    html.push_str(&wasm_chunks_js);
    html.push_str(";\nconst F3D_PACK_ASSETS = ");
    html.push_str(&assets_js);
    html.push_str(";\nlet f3dDecodedWasm = null;\n");
    html.push_str("function f3dDecodeChunkedBase64(chunks, totalRawBytes) {\n");
    html.push_str("  const out = new Uint8Array(totalRawBytes);\n");
    html.push_str("  let offset = 0;\n");
    html.push_str("  for (let i = 0; i < chunks.length; i++) {\n");
    html.push_str("    const bin = atob(chunks[i]);\n");
    html.push_str("    chunks[i] = null;\n");
    html.push_str("    for (let j = 0; j < bin.length; j++) out[offset++] = bin.charCodeAt(j);\n");
    html.push_str("  }\n");
    html.push_str("  return out;\n");
    html.push_str("}\n");
    html.push_str("globalThis.__f3dPack = {\n");
    html.push_str("  shaders: F3D_PACK_SHADERS,\n");
    html.push_str("  notices: F3D_PACK_NOTICES,\n");
    html.push_str("  decodeWasm: () => {\n");
    html.push_str("    if (!f3dDecodedWasm) f3dDecodedWasm = f3dDecodeChunkedBase64(F3D_PACK_WASM_CHUNKS, F3D_PACK_WASM_RAW_BYTES);\n");
    html.push_str("    return f3dDecodedWasm;\n");
    html.push_str("  },\n");
    html.push_str("  decodeAsset: (uri) => {\n");
    html.push_str("    const rec = Object.prototype.hasOwnProperty.call(F3D_PACK_ASSETS, uri) ? F3D_PACK_ASSETS[uri] : undefined;\n");
    html.push_str("    if (!rec) throw new Error('Missing embedded asset: ' + uri);\n");
    html.push_str(
        "    if (!rec._decoded) rec._decoded = f3dDecodeChunkedBase64(rec.chunks, rec.rawBytes);\n",
    );
    html.push_str("    return { mediaType: rec.mediaType, bytes: rec._decoded };\n");
    html.push_str("  },\n");
    html.push_str("  streamingWasmAvailable: false,\n");
    html.push_str("};\n");
    if !input.bootstrap_js.is_empty() {
        html.push_str(&input.bootstrap_js);
        html.push('\n');
    }
    html.push_str("</script>\n</body>\n</html>\n");

    // Mandatory HTML5 script & style boundary reparse validation!
    let verified_script_elements = validate_emitted_html_scripts(&html, 1)?;
    validate_emitted_html_style_count(&html, usize::from(has_css))?;

    let download_bytes = html.len();
    let aligned_chunk = (chunk_size / 3) * 3;
    let max_binary_len = input
        .assets
        .iter()
        .map(|a| a.bytes.len())
        .fold(input.wasm_bytes.len(), usize::max);
    let max_chunk_raw = max_binary_len.min(aligned_chunk);
    let max_chunk_transient_bytes = if max_chunk_raw == 0 {
        0
    } else {
        max_chunk_raw.saturating_add(max_chunk_raw.div_ceil(3) * 4)
    };
    let estimated_peak_startup_bytes = download_bytes
        .saturating_add(input.wasm_bytes.len())
        .saturating_add(asset_raw_total)
        .saturating_add(max_chunk_transient_bytes);

    let known_encoded = safe_css
        .len()
        .saturating_add(wgsl_js.len())
        .saturating_add(wasm_encoded_bytes)
        .saturating_add(asset_encoded_total)
        .saturating_add(input.bootstrap_js.len())
        .saturating_add(notices_js.len());
    let shell_bytes = download_bytes.saturating_sub(known_encoded);

    let composition = vec![
        ArtifactCategoryBytes {
            category: String::from("html_shell"),
            raw_bytes: shell_bytes,
            encoded_bytes: shell_bytes,
        },
        ArtifactCategoryBytes {
            category: String::from("css"),
            raw_bytes: input.css.len(),
            encoded_bytes: safe_css.len(),
        },
        ArtifactCategoryBytes {
            category: String::from("wgsl"),
            raw_bytes: wgsl_raw_total,
            encoded_bytes: wgsl_js.len(),
        },
        ArtifactCategoryBytes {
            category: String::from("wasm"),
            raw_bytes: input.wasm_bytes.len(),
            encoded_bytes: wasm_encoded_bytes,
        },
        ArtifactCategoryBytes {
            category: String::from("assets"),
            raw_bytes: asset_raw_total,
            encoded_bytes: asset_encoded_total,
        },
        ArtifactCategoryBytes {
            category: String::from("bootstrap_js"),
            raw_bytes: input.bootstrap_js.len(),
            encoded_bytes: input.bootstrap_js.len(),
        },
        ArtifactCategoryBytes {
            category: String::from("notices"),
            raw_bytes: notices_raw,
            encoded_bytes: notices_js.len(),
        },
    ];

    let memory = StartupMemoryAccounting {
        download_bytes,
        decoded_wasm_bytes: input.wasm_bytes.len(),
        decoded_asset_bytes: asset_raw_total,
        max_chunk_transient_bytes,
        estimated_peak_startup_bytes,
        streaming_wasm_compilation_available: false,
    };

    Ok(StandalonePackOutput {
        html,
        csp,
        composition,
        memory,
        verified_script_elements,
    })
}

fn validate_emitted_html_style_count(
    html: &str,
    expected_style_count: usize,
) -> Result<(), PackError> {
    let lower = html.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let mut i = 0usize;
    let mut in_script = false;
    let mut open_count = 0usize;
    let mut close_count = 0usize;
    while i < lb.len() {
        if lb[i] == b'<' {
            if !in_script
                && lb[i..].starts_with(b"<script")
                && matches!(lb.get(i + 7), Some(b'>' | b' ' | b'\t' | b'\n' | b'\r'))
            {
                if let Some(gt) = lb[i + 7..].iter().position(|&b| b == b'>') {
                    in_script = true;
                    i = i + 7 + gt + 1;
                    continue;
                }
            } else if in_script
                && lb[i..].starts_with(b"</script")
                && matches!(
                    lb.get(i + 8),
                    Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')
                )
            {
                if let Some(gt) = lb[i + 8..].iter().position(|&b| b == b'>') {
                    in_script = false;
                    i = i + 8 + gt + 1;
                    continue;
                }
            } else if !in_script
                && lb[i..].starts_with(b"<style")
                && matches!(lb.get(i + 6), Some(b'>' | b' ' | b'\t' | b'\n' | b'\r'))
            {
                open_count += 1;
                i += 6;
                continue;
            } else if !in_script
                && lb[i..].starts_with(b"</style")
                && matches!(
                    lb.get(i + 7),
                    Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')
                )
            {
                close_count += 1;
                i += 7;
                continue;
            }
        }
        i += 1;
    }
    if open_count != expected_style_count || close_count != expected_style_count {
        return Err(PackError::ReparseValidationFailed(format!(
            "expected {expected_style_count} balanced <style> elements, found open={open_count} close={close_count}"
        )));
    }
    Ok(())
}

fn escape_style_close_tag(css: &str) -> String {
    let lower = css.to_ascii_lowercase();
    let mut out = String::with_capacity(css.len());
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("</style") {
        let idx = pos + rel;
        out.push_str(&css[pos..idx]);
        out.push_str("<\\/");
        out.push_str(&css[idx + 2..idx + 7]);
        pos = idx + 7;
    }
    out.push_str(&css[pos..]);
    out
}

/// Product deployment mode selected for a Three.js application (`F3D-10.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DeploymentMode {
    /// Self-contained single HTML (strictly closed graph, no undeclared network fetch).
    StandaloneHtml,
    /// Full networked/module multi-file deployment preserving live fetch, dynamic imports, and streaming Wasm.
    NetworkedModule,
    /// Additive isolated accelerated deployment (`COOP` + `COEP` headers enabling `SharedArrayBuffer`/workers, measured separately).
    IsolatedAccelerated,
}

/// Required HTTP response headers for [`DeploymentMode::IsolatedAccelerated`] (`F3D-10.3`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IsolationHeaderManifest {
    /// Required `Cross-Origin-Opener-Policy` header value (`same-origin`).
    pub coop: String,
    /// Required `Cross-Origin-Embedder-Policy` header value (`require-corp`).
    pub coep: String,
    /// Note that isolation must come from HTTP response headers (meta tags cannot enable `crossOriginIsolated`).
    pub delivered_via_http_headers_only: bool,
}

impl Default for IsolationHeaderManifest {
    fn default() -> Self {
        Self {
            coop: String::from(REQUIRED_COOP_HEADER),
            coep: String::from(REQUIRED_COEP_HEADER),
            delivered_via_http_headers_only: true,
        }
    }
}

/// Structured deployment selection result enforcing Plan §3.1 honesty rules (`F3D-10.3`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeploymentDecision {
    /// Selected deployment mode.
    pub mode: DeploymentMode,
    /// Whether standalone offline equivalence may truthfully be claimed (`false` for live/open apps).
    pub offline_equivalent_claim_allowed: bool,
    /// Whether streaming Wasm compilation (`WebAssembly.instantiateStreaming`) is supported.
    pub streaming_wasm_available: bool,
    /// Whether this profile must be scored separately from portable accelerated runs.
    pub scored_separately: bool,
    /// Explicit reasons driving the deployment decision.
    pub reasons: Vec<String>,
    /// Required isolation headers when `mode == DeploymentMode::IsolatedAccelerated`.
    pub isolation_headers: Option<IsolationHeaderManifest>,
}

/// Selects the honest deployment mode given closure results, live-service requirements,
/// and whether the additive isolated accelerated profile was requested (`F3D-10.3`).
#[must_use]
pub fn select_deployment_mode(
    requested_standalone: bool,
    requested_isolated_profile: bool,
    has_live_network_service: bool,
    closure: &StrictClosureReport,
) -> DeploymentDecision {
    let mut reasons = Vec::new();
    if requested_isolated_profile {
        reasons.push(String::from(
            "isolated accelerated profile requested: requires HTTP COOP/COEP headers and is scored separately from portable runs",
        ));
        if has_live_network_service || !closure.closed {
            reasons.push(String::from(
                "live service or open resource closure preserved via networked module layout",
            ));
        }
        return DeploymentDecision {
            mode: DeploymentMode::IsolatedAccelerated,
            offline_equivalent_claim_allowed: false,
            streaming_wasm_available: true,
            scored_separately: true,
            reasons,
            isolation_headers: Some(IsolationHeaderManifest::default()),
        };
    }

    if has_live_network_service {
        reasons.push(String::from(
            "application uses live network/external services; cannot be labeled offline-equivalent — routed to NetworkedModule",
        ));
        return DeploymentDecision {
            mode: DeploymentMode::NetworkedModule,
            offline_equivalent_claim_allowed: false,
            streaming_wasm_available: true,
            scored_separately: false,
            reasons,
            isolation_headers: None,
        };
    }

    if !closure.closed {
        reasons.push(format!(
            "strict closure reported {} violation(s); routed to NetworkedModule",
            closure.violations.len()
        ));
        return DeploymentDecision {
            mode: DeploymentMode::NetworkedModule,
            offline_equivalent_claim_allowed: false,
            streaming_wasm_available: true,
            scored_separately: false,
            reasons,
            isolation_headers: None,
        };
    }

    if requested_standalone {
        reasons.push(String::from(
            "strict resource/code closure verified with no live external services: StandaloneHtml permitted",
        ));
        DeploymentDecision {
            mode: DeploymentMode::StandaloneHtml,
            offline_equivalent_claim_allowed: true,
            streaming_wasm_available: false,
            scored_separately: false,
            reasons,
            isolation_headers: None,
        }
    } else {
        reasons.push(String::from(
            "networked/module deployment requested with closed resource graph (streaming Wasm enabled)",
        ));
        DeploymentDecision {
            mode: DeploymentMode::NetworkedModule,
            offline_equivalent_claim_allowed: false,
            streaming_wasm_available: true,
            scored_separately: false,
            reasons,
            isolation_headers: None,
        }
    }
}

/// Verifies observed HTTP response headers against the isolated accelerated profile contract (`F3D-10.3`).
pub fn verify_isolation_headers(headers: &[(String, String)]) -> Result<(), Vec<String>> {
    let mut coop: Option<String> = None;
    let mut coep: Option<String> = None;
    for (k, v) in headers {
        let kl = k.trim().to_ascii_lowercase();
        let vl = v.trim().to_ascii_lowercase();
        if kl == "cross-origin-opener-policy" {
            coop = Some(vl);
        } else if kl == "cross-origin-embedder-policy" {
            coep = Some(vl);
        }
    }
    let mut errors = Vec::new();
    match coop.as_deref() {
        Some(REQUIRED_COOP_HEADER) => {}
        Some(other) => errors.push(format!(
            "Cross-Origin-Opener-Policy must be '{REQUIRED_COOP_HEADER}', got '{other}'"
        )),
        None => errors.push(format!(
            "missing required header Cross-Origin-Opener-Policy: {REQUIRED_COOP_HEADER}"
        )),
    }
    match coep.as_deref() {
        Some(REQUIRED_COEP_HEADER) => {}
        Some(other) => errors.push(format!(
            "Cross-Origin-Embedder-Policy must be '{REQUIRED_COEP_HEADER}', got '{other}'"
        )),
        None => errors.push(format!(
            "missing required header Cross-Origin-Embedder-Policy: {REQUIRED_COEP_HEADER}"
        )),
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Request metadata audited by the `F3D-10.5` standalone packaging verification harness.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PackagingRequest {
    /// Request URL path (excluding query string), e.g. `/` or `/artifact.html`.
    pub request_path: String,
    /// Optional query string (e.g. `backend=webgl&count=100&bundle=0`).
    pub query: String,
    /// `true` for a top-level document navigation request (`sec-fetch-mode: navigate`);
    /// `false` for any subresource, script, Wasm, image, font, or `fetch()` request.
    pub is_document_navigation: bool,
    /// Digest of the bytes about to be served (checked against frozen artifact hash on navigation).
    pub served_document_hash: Option<String>,
}

/// Recorded disposition for one intercepted request in the `F3D-10.5` harness.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PackagingRequestDisposition {
    /// Full path + optional query audited.
    pub url: String,
    /// `true` iff the request is allowed under the strict standalone deny-all rule.
    pub allowed: bool,
    /// Deterministic rationale.
    pub reason: String,
    /// `Some(true)` on hash-verified frozen document navigation, `Some(false)` on hash mismatch,
    /// `None` for non-document requests.
    pub hash_match: Option<bool>,
}

/// Evaluates an intercepted HTTP request under Plan §10.6 / `F3D-10.5` standalone verification rules:
/// - Denies ALL subresource, code, asset, worker, and `fetch()` requests unconditionally.
/// - Allows ONLY top-level document navigation to `frozen_document_path` (preserving arbitrary
///   query parameters like H1's `?backend=webgl&count=4000&bundle=0`) AND ONLY when
///   `served_document_hash` exactly matches `frozen_document_hash`.
#[must_use]
pub fn evaluate_packaging_request(
    req: &PackagingRequest,
    frozen_document_path: &str,
    frozen_document_hash: &str,
) -> PackagingRequestDisposition {
    let url = if req.query.is_empty() {
        req.request_path.clone()
    } else {
        format!("{}?{}", req.request_path, req.query)
    };

    if !req.is_document_navigation {
        return PackagingRequestDisposition {
            url,
            allowed: false,
            reason: String::from("denied_subresource_request_after_document_load"),
            hash_match: None,
        };
    }

    if req.request_path != frozen_document_path {
        return PackagingRequestDisposition {
            url,
            allowed: false,
            reason: format!(
                "denied_navigation_to_non_frozen_document (expected '{frozen_document_path}')"
            ),
            hash_match: Some(false),
        };
    }

    if frozen_document_hash.trim().is_empty() {
        return PackagingRequestDisposition {
            url,
            allowed: false,
            reason: String::from("denied_empty_frozen_document_hash"),
            hash_match: Some(false),
        };
    }

    let matched = req.served_document_hash.as_deref() == Some(frozen_document_hash);
    if !matched {
        return PackagingRequestDisposition {
            url,
            allowed: false,
            reason: String::from("denied_frozen_document_hash_mismatch"),
            hash_match: Some(false),
        };
    }

    PackagingRequestDisposition {
        url,
        allowed: true,
        reason: String::from("allowed_frozen_document_navigation_hash_verified"),
        hash_match: Some(true),
    }
}

/// Verifies that every required license/attribution notice (e.g. Three.js r186 MIT,
/// third-party codecs) is present inside the packed notices list (`F3D-10.5`).
pub fn verify_standalone_notices(
    packed_notices: &[String],
    required_substrings: &[&str],
) -> Result<(), Vec<String>> {
    let mut missing = Vec::new();
    for &req in required_substrings {
        let req_lc = req.trim().to_ascii_lowercase();
        if req_lc.is_empty() {
            missing.push(String::from(
                "empty required license notice pattern is invalid",
            ));
            continue;
        }
        let found = packed_notices
            .iter()
            .any(|n| n.to_ascii_lowercase().contains(&req_lc));
        if !found {
            missing.push(format!(
                "missing required embedded license notice matching '{req}'"
            ));
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}
