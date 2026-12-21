//! Unit & adversarial tests for `f3d_assets::packer` (`F3D-10.2` & `F3D-10.3`):
//! - Context-aware script/HTML encoding against `</script>`, `<!--`, `-->`, U+2028/U+2029, attribute injection
//! - HTML5 `<script>` reparse validation catching broken/stray tags
//! - Bounded-chunk Base64 round-trip & malformed input rejection
//! - Standalone HTML emission with honest startup memory accounting & minimal CSP publication
//! - Open-closure refusal, live-service networked routing, and COOP/COEP isolation header verification

use std::collections::BTreeMap;

use f3d_assets::{
    ClosureViolation, DeploymentMode, EmbeddedBinaryAsset, PackError, PackagingRequest,
    StandalonePackInput, StrictClosureReport, compute_standalone_csp, decode_base64,
    decode_base64_chunked, emit_standalone_html, encode_base64, encode_base64_chunked,
    encode_script_safe_json_string, escape_html_attr, escape_html_text, evaluate_packaging_request,
    select_deployment_mode, validate_emitted_html_scripts, verify_isolation_headers,
    verify_standalone_notices,
};

fn closed_report() -> StrictClosureReport {
    StrictClosureReport {
        closed: true,
        audited_references: 1,
        audited_external_indexes: 0,
        violations: vec![],
    }
}

#[test]
fn t10_2_context_aware_encoder_reparse_validator_and_chunked_base64() {
    let hostile = "fn main() {} // </script><img src=x onerror=alert(1)><!-- \u{2028}\u{2029} -->";
    let encoded = encode_script_safe_json_string(hostile);
    assert!(!encoded.to_ascii_lowercase().contains("</script"));
    assert!(!encoded.contains("<!--"));
    assert!(!encoded.contains('\u{2028}'));
    assert!(!encoded.contains('\u{2029}'));
    assert!(encoded.contains("\\u003c/script\\u003e"));
    assert!(encoded.contains("\\u2028"));

    assert_eq!(escape_html_text("a<b>&"), "a&lt;b&gt;&amp;");
    assert_eq!(escape_html_attr("\"x\"'y'"), "&quot;x&quot;&#39;y&#39;");

    // Bounded-chunk Base64 round-trips arbitrary byte lengths (0, 1, 2, 3, 257, 1000) cleanly:
    for len in [0usize, 1, 2, 3, 4, 17, 257, 1000] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let single = encode_base64(&data);
        assert_eq!(decode_base64(&single).unwrap(), data);
        let chunks = encode_base64_chunked(&data, 64).unwrap();
        assert_eq!(decode_base64_chunked(&chunks).unwrap(), data);
        for c in &chunks {
            // 64 rounded down to multiple of 3 is 63 bytes -> 84 Base64 chars max per chunk
            assert!(c.len() <= 84);
        }
    }
    assert!(matches!(
        decode_base64("abc"),
        Err(PackError::InvalidBase64(_))
    ));
    assert!(matches!(
        decode_base64("ab=c"),
        Err(PackError::InvalidBase64(_))
    ));
    // Non-canonical trailing padding bits MUST be rejected:
    assert!(matches!(
        decode_base64("AB=="),
        Err(PackError::InvalidBase64(_))
    ));

    // Reparse validator catches stray </script> or extra injected <script> elements:
    assert_eq!(
        validate_emitted_html_scripts("<html><script>const x=1;</script></html>", 1).unwrap(),
        1
    );
    assert!(matches!(
        validate_emitted_html_scripts(
            "<html><script>const x='</script><script>evil()';</script></html>",
            1
        ),
        Err(PackError::ReparseValidationFailed(_))
    ));
}

#[test]
fn t10_2_emit_standalone_html_survives_hostile_shader_publishes_csp_and_memory_accounting() {
    let mut shaders = BTreeMap::new();
    shaders.insert(
        "toon.wgsl".into(),
        "// hostile: </script><script>window.pwned=1</script><!--\u{2028}-->\n@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".into(),
    );
    let wasm_bytes = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]; // valid Wasm magic+v1 header
    let input = StandalonePackInput {
        title: "H1 <Demo> & \"Quotes\"".into(),
        css: "body { margin: 0; } /* </StYlE> */".into(),
        wgsl_shaders: shaders,
        wasm_bytes: wasm_bytes.clone(),
        assets: vec![EmbeddedBinaryAsset {
            logical_uri: "textures/env.bin".into(),
            media_type: "application/octet-stream".into(),
            bytes: vec![1, 2, 3, 4, 5, 6, 7],
        }],
        bootstrap_js: "const cssSnippet = '<style>body{}</style>'; globalThis.__booted = cssSnippet.length > 0;".into(),
        notices: vec!["Three.js r186 MIT License".into()],
        chunk_raw_bytes: 9,
        emit_csp_meta: true,
        uses_data_url_modules: false,
        uses_blob_workers: false,
    };

    let out = emit_standalone_html(&input, &closed_report()).expect("closed pack succeeds");
    assert_eq!(out.verified_script_elements, 1);
    assert!(!out.html.to_ascii_lowercase().contains("/* </style>"));
    // Repeated decodeWasm / decodeAsset calls MUST cache decoded bytes instead of re-decoding nulled chunks,
    // and decodeAsset MUST guard against Object.prototype lookups (e.g. 'toString'):
    assert!(out.html.contains("if (!f3dDecodedWasm)"));
    assert!(out.html.contains("if (!rec._decoded)"));
    assert!(
        out.html
            .contains("Object.prototype.hasOwnProperty.call(F3D_PACK_ASSETS, uri)")
    );
    // Escaped CSS encoded_bytes reflects the added escape backslash accurately:
    let css_cat = out
        .composition
        .iter()
        .find(|c| c.category == "css")
        .unwrap();
    assert_eq!(css_cat.encoded_bytes, css_cat.raw_bytes + 1);
    // Transient chunk memory is clamped to actual max payload (8 bytes raw + 12 Base64 = 20 B, not 153 KiB):
    assert_eq!(out.memory.max_chunk_transient_bytes, 8 + 12);
    assert!(out.html.contains("<link rel=\"icon\" href=\"data:,\">"));
    assert!(out.html.contains("Content-Security-Policy"));
    assert!(out.csp.header_value.contains("'wasm-unsafe-eval'"));
    assert!(out.csp.header_value.contains("connect-src 'none'"));
    assert!(!out.csp.directives.contains_key("worker-src"));
    assert!(!out.memory.streaming_wasm_compilation_available);
    assert_eq!(out.memory.decoded_wasm_bytes, wasm_bytes.len());
    assert_eq!(out.memory.decoded_asset_bytes, 7);
    assert_eq!(out.memory.download_bytes, out.html.len());
    assert!(out.memory.estimated_peak_startup_bytes > out.memory.download_bytes);
    assert!(
        out.composition
            .iter()
            .any(|c| c.category == "wasm" && c.raw_bytes == 8)
    );

    // Open closure MUST refuse standalone HTML emission:
    let open = StrictClosureReport {
        closed: false,
        audited_references: 1,
        audited_external_indexes: 0,
        violations: vec![ClosureViolation {
            kind: "unresolvable_dynamic_import".into(),
            span: None,
            detail: "import(userPlugin)".into(),
            hint: "use networked/module mode".into(),
        }],
    };
    assert!(matches!(
        emit_standalone_html(&input, &open),
        Err(PackError::OpenClosure(_))
    ));

    // CSP includes blob worker & data URL modules ONLY when declared:
    let full_csp = compute_standalone_csp(true, true, true, true, true);
    assert!(full_csp.header_value.contains("data:"));
    assert_eq!(
        full_csp.directives.get("worker-src").map(String::as_str),
        Some("blob:")
    );
}

#[test]
fn t10_3_deployment_selector_and_isolation_header_verifier() {
    let closed = closed_report();
    let open = StrictClosureReport {
        closed: false,
        audited_references: 2,
        audited_external_indexes: 1,
        violations: vec![ClosureViolation {
            kind: "mutable_external_index".into(),
            span: None,
            detail: "Sponza external index".into(),
            hint: "networked mode".into(),
        }],
    };

    // Live-service app can NEVER be labeled offline-equivalent even if standalone requested:
    let live = select_deployment_mode(true, false, true, &closed);
    assert_eq!(live.mode, DeploymentMode::NetworkedModule);
    assert!(!live.offline_equivalent_claim_allowed);
    assert!(live.streaming_wasm_available);

    // Open-closure Sponza routes to NetworkedModule:
    let sponza = select_deployment_mode(true, false, false, &open);
    assert_eq!(sponza.mode, DeploymentMode::NetworkedModule);
    assert!(!sponza.offline_equivalent_claim_allowed);

    // Closed app with standalone requested selects StandaloneHtml honestly noting streaming_wasm=false:
    let standalone = select_deployment_mode(true, false, false, &closed);
    assert_eq!(standalone.mode, DeploymentMode::StandaloneHtml);
    assert!(standalone.offline_equivalent_claim_allowed);
    assert!(!standalone.streaming_wasm_available);

    // Isolated accelerated profile is additive, scored separately, and requires HTTP COOP+COEP headers:
    let iso = select_deployment_mode(false, true, false, &closed);
    assert_eq!(iso.mode, DeploymentMode::IsolatedAccelerated);
    assert!(iso.scored_separately);
    let hdrs = iso.isolation_headers.expect("isolation headers emitted");
    assert!(hdrs.delivered_via_http_headers_only);
    assert_eq!(hdrs.coop, "same-origin");
    assert_eq!(hdrs.coep, "require-corp");

    assert!(
        verify_isolation_headers(&[
            ("Cross-Origin-Opener-Policy".into(), "same-origin".into()),
            ("Cross-Origin-Embedder-Policy".into(), "require-corp".into()),
        ])
        .is_ok()
    );
    let missing = verify_isolation_headers(&[("Content-Type".into(), "text/html".into())])
        .expect_err("missing COOP/COEP must fail");
    assert_eq!(missing.len(), 2);
}

#[test]
fn t10_5_packaging_interceptor_allows_only_hash_verified_frozen_document_and_checks_notices() {
    let frozen_hash = "sha256:0123456789abcdef";

    // Intentional H1 query-string navigation to the frozen HTML with matching hash is ALLOWED:
    let nav_ok = evaluate_packaging_request(
        &PackagingRequest {
            request_path: "/h1.standalone.html".into(),
            query: "backend=webgl&count=4000&bundle=0".into(),
            is_document_navigation: true,
            served_document_hash: Some(frozen_hash.into()),
        },
        "/h1.standalone.html",
        frozen_hash,
    );
    assert!(nav_ok.allowed);
    assert_eq!(nav_ok.hash_match, Some(true));
    assert_eq!(
        nav_ok.url,
        "/h1.standalone.html?backend=webgl&count=4000&bundle=0"
    );

    // Any subresource fetch/Wasm/asset request after load MUST BE DENIED:
    let sub_denied = evaluate_packaging_request(
        &PackagingRequest {
            request_path: "/textures/env.png".into(),
            query: String::new(),
            is_document_navigation: false,
            served_document_hash: None,
        },
        "/h1.standalone.html",
        frozen_hash,
    );
    assert!(!sub_denied.allowed);
    assert_eq!(sub_denied.hash_match, None);

    // Navigation to frozen document with tampered bytes MUST BE DENIED:
    let tampered = evaluate_packaging_request(
        &PackagingRequest {
            request_path: "/h1.standalone.html".into(),
            query: "backend=webgl".into(),
            is_document_navigation: true,
            served_document_hash: Some("sha256:tampered".into()),
        },
        "/h1.standalone.html",
        frozen_hash,
    );
    assert!(!tampered.allowed);
    assert_eq!(tampered.hash_match, Some(false));

    // Navigation to any other HTML path MUST BE DENIED:
    let other_doc = evaluate_packaging_request(
        &PackagingRequest {
            request_path: "/other.html".into(),
            query: String::new(),
            is_document_navigation: true,
            served_document_hash: Some(frozen_hash.into()),
        },
        "/h1.standalone.html",
        frozen_hash,
    );
    assert!(!other_doc.allowed);

    // Empty frozen hash MUST NEVER match even if served hash is also empty:
    let empty_hash = evaluate_packaging_request(
        &PackagingRequest {
            request_path: "/h1.standalone.html".into(),
            query: String::new(),
            is_document_navigation: true,
            served_document_hash: Some(String::new()),
        },
        "/h1.standalone.html",
        "",
    );
    assert!(!empty_hash.allowed);
    assert_eq!(empty_hash.hash_match, Some(false));

    // Embedded license notices check:
    let notices = vec![
        "Three.js r186 MIT License (148ef33e)".into(),
        "FrankenThreeD Runtime Notice".into(),
    ];
    assert!(verify_standalone_notices(&notices, &["Three.js r186", "MIT"]).is_ok());
    assert!(verify_standalone_notices(&notices, &["Draco Apache-2.0"]).is_err());
    assert!(verify_standalone_notices(&notices, &["   "]).is_err());
}
