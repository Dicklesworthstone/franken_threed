//! Unit & adversarial tests for `f3d_assets::manifest` (`F3D-10.1`) and
//! `f3d_assets::closure` (`F3D-10.4`).

use f3d_assets::{
    AssetManifest, AssetRecord, AssetSourceSpan, CaptureNetworkPolicy, CaptureRequestDisposition,
    ClosureLimits, ClosureUsageStats, ExternalIndexLock, ManifestError, PathPolicy, ResolverMode,
    UrlExprClass, UrlReferenceSite, VirtualResourceResolver, validate_strict_closure,
};

fn sample_record(logical_uri: &str, hash: &str, media_type: &str, bytes_len: u64) -> AssetRecord {
    AssetRecord {
        logical_uri: logical_uri.into(),
        content_hash: hash.into(),
        media_type: media_type.into(),
        bytes_len,
        license: Some("MIT".into()),
        provenance: format!("local://{logical_uri}"),
        deps: vec![],
        reachable_via: vec![AssetSourceSpan {
            file: "app/main.js".into(),
            line: 12,
            column: 5,
        }],
    }
}

#[test]
fn t10_1_manifest_deduplication_and_virtual_resolver_preserve_paths_modifiers_and_queries() {
    let mut manifest = AssetManifest::new();
    manifest
        .insert(sample_record(
            "models/sponza/Sponza.gltf",
            "aaaa1111bbbb2222cccc3333dddd4444",
            "model/gltf+json",
            4_096,
        ))
        .unwrap();
    manifest
        .insert(sample_record(
            "models/sponza/textures/brick.ktx2",
            "deadbeef00112233445566778899aabb",
            "image/ktx2",
            16_384,
        ))
        .unwrap();
    // Duplicate content under a second logical alias shares 1 physical slot:
    manifest
        .insert(sample_record(
            "shared/textures/brick_copy.ktx2",
            "deadbeef00112233445566778899aabb",
            "image/ktx2",
            16_384,
        ))
        .unwrap();
    manifest
        .insert(sample_record(
            "workers/decoder.js",
            "99887766554433221100ffeeddccbbaa",
            "application/javascript",
            2_048,
        ))
        .unwrap();

    assert_eq!(manifest.len(), 4);
    assert_eq!(manifest.unique_content_count(), 3);
    assert_eq!(
        manifest.total_logical_bytes(),
        4_096 + 16_384 + 16_384 + 2_048
    );
    assert_eq!(manifest.total_deduplicated_bytes(), 4_096 + 16_384 + 2_048);

    // Conflicting content hash for an existing logical URI is refused:
    assert!(matches!(
        manifest.insert(sample_record(
            "workers/decoder.js",
            "00000000000000000000000000000000",
            "application/javascript",
            100,
        )),
        Err(ManifestError::ConflictingLogicalUri { .. })
    ));

    // Embedded standalone mode: setPath + setURLModifier + ?query#fragment preserved!
    let mut resolver =
        VirtualResourceResolver::new(&manifest, ResolverMode::EmbeddedStandalone, "index.html");
    resolver.set_path("models/sponza/");
    let gltf = resolver
        .resolve_loader_url("Sponza.gltf?v=2#root", Some(|u: &str| u.to_string()))
        .unwrap();
    assert_eq!(gltf.logical_uri, "models/sponza/Sponza.gltf");
    assert_eq!(gltf.query.as_deref(), Some("v=2"));
    assert_eq!(gltf.fragment.as_deref(), Some("root"));
    assert!(
        gltf.physical_uri
            .starts_with("f3d-embedded://aaaa1111bbbb2222/")
    );
    assert!(gltf.physical_uri.ends_with("?v=2#root"));

    // Sub-resource resolution respects parent directory first, then setResourcePath override:
    let tex_default = resolver
        .resolve_subresource::<fn(&str) -> String>(
            "models/sponza/Sponza.gltf",
            "textures/brick.ktx2?mip=0",
            None,
        )
        .unwrap();
    assert_eq!(tex_default.logical_uri, "models/sponza/textures/brick.ktx2");
    assert_eq!(tex_default.media_type, "image/ktx2");

    resolver.set_resource_path(Some("shared/textures/"));
    let tex_override = resolver
        .resolve_subresource(
            "models/sponza/Sponza.gltf",
            "brick.ktx2",
            Some(|u: &str| u.replace("brick.ktx2", "brick_copy.ktx2")),
        )
        .unwrap();
    assert_eq!(tex_override.logical_uri, "shared/textures/brick_copy.ktx2");
    assert_eq!(tex_override.content_hash, tex_default.content_hash);

    // `new URL('../workers/decoder.js', import.meta.url)` relative to `app/main.js`:
    let net_resolver =
        VirtualResourceResolver::new(&manifest, ResolverMode::NetworkedRelocated, "index.html");
    let worker = net_resolver
        .resolve_import_meta_url("app/main.js", "../workers/decoder.js?worker=1")
        .unwrap();
    assert_eq!(worker.logical_uri, "workers/decoder.js");
    assert_eq!(worker.physical_uri, "assets/9988776655443322.js?worker=1");

    // Path traversal above logical root is rejected cleanly:
    assert!(matches!(
        net_resolver.resolve_import_meta_url("app/main.js", "../../../etc/passwd"),
        Err(ManifestError::PathEscape(_))
    ));

    // Identity map preserves logical -> physical (no orphan blob URLs):
    let id_map = manifest.identity_map(ResolverMode::NetworkedRelocated);
    assert_eq!(id_map.len(), 4);
    assert_eq!(
        id_map
            .get("models/sponza/textures/brick.ktx2")
            .map(String::as_str),
        Some("assets/deadbeef00112233.ktx2")
    );
}

#[test]
fn t10_4_strict_closure_catches_dynamic_imports_mutable_index_limits_traversal_and_private_nets() {
    let mut manifest = AssetManifest::new();
    manifest
        .insert(sample_record(
            "models/sponza/Sponza.gltf",
            "1111222233334444",
            "model/gltf+json",
            1_024,
        ))
        .unwrap();
    let policy = PathPolicy {
        allowed_roots: vec!["/dp/project".into()],
    };

    // Passing closed Sponza build with pinned external index lock:
    let good_refs = vec![UrlReferenceSite {
        span: AssetSourceSpan {
            file: "src/app.js".into(),
            line: 20,
            column: 9,
        },
        class: UrlExprClass::Literal("models/sponza/Sponza.gltf".into()),
        is_dynamic_import: false,
    }];
    let good_locks = vec![ExternalIndexLock {
        index_url: "https://cdn.example.org/glTF-Sample-Assets/main/model-index.json".into(),
        pinned_index_hash: "sha256:abcdef0123456789".into(),
        locked_entries: vec!["models/sponza/Sponza.gltf".into()],
        leaves_mutable_branch_url: false,
    }];
    let good_report = validate_strict_closure(
        &manifest,
        &good_refs,
        &good_locks,
        &ClosureLimits::default(),
        &ClosureUsageStats::default(),
        &policy,
        &["/dp/project/models/sponza/Sponza.gltf".into()],
    );
    assert!(
        good_report.closed,
        "expected closed report: {good_report:?}"
    );

    // Adversarial failure bundle: variable dynamic import, unlocked mutable branch URL,
    // decompressed byte limit breach, and `..` traversal escaping `/dp/project`:
    let bad_refs = vec![UrlReferenceSite {
        span: AssetSourceSpan {
            file: "src/loader.js".into(),
            line: 77,
            column: 14,
        },
        class: UrlExprClass::Unresolvable {
            expr: "import(userSelectedPluginUrl)".into(),
        },
        is_dynamic_import: true,
    }];
    let bad_locks = vec![ExternalIndexLock {
        index_url: "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/model-index.json".into(),
        pinned_index_hash: String::new(),
        locked_entries: vec!["models/sponza/Sponza.gltf".into()],
        leaves_mutable_branch_url: true,
    }];
    let tight_limits = ClosureLimits {
        max_decompressed_bytes: 500_000,
        ..ClosureLimits::default()
    };
    let bad_usage = ClosureUsageStats {
        peak_decompressed_bytes: 900_000,
        ..ClosureUsageStats::default()
    };
    let bad_report = validate_strict_closure(
        &manifest,
        &bad_refs,
        &bad_locks,
        &tight_limits,
        &bad_usage,
        &policy,
        &["/dp/project/../../etc/shadow".into()],
    );
    assert!(!bad_report.closed);
    let kinds: Vec<&str> = bad_report
        .violations
        .iter()
        .map(|v| v.kind.as_str())
        .collect();
    assert!(kinds.contains(&"unresolvable_dynamic_import"));
    assert!(kinds.contains(&"mutable_external_index"));
    assert!(kinds.contains(&"limit_exceeded"));
    assert!(kinds.contains(&"path_traversal"));
    let dyn_v = bad_report
        .violations
        .iter()
        .find(|v| v.kind == "unresolvable_dynamic_import")
        .unwrap();
    assert_eq!(dyn_v.span.as_ref().unwrap().line, 77);
    assert!(dyn_v.hint.contains("networked/module mode"));

    // Sandboxed capture network policy blocks private IPs, metadata IP, credentials, and unknown origins:
    let mut cap = CaptureNetworkPolicy::default();
    cap.allowed_origins.insert("https://cdn.example.org".into());
    assert_eq!(
        cap.evaluate_request("https://cdn.example.org/models/Sponza.gltf", false),
        CaptureRequestDisposition::Allowed
    );
    assert!(matches!(
        cap.evaluate_request("https://cdn.example.org/models/Sponza.gltf", true),
        CaptureRequestDisposition::Blocked(msg) if msg.contains("credentials")
    ));
    for private_url in [
        "http://127.0.0.1:8080/secret",
        "http://127.0.0.1?x=1",
        "http://169.254.169.254#meta",
        "HTTP://localhost./api",
        "http://localhost:3000/api",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/admin",
        "http://172.20.0.1/metrics",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.74.254.33/tailnet",
        "http://[::1]/loopback",
        "http://[::]/unspec",
        "http://[00:0:0:0:0:0:0:1]/expanded-loopback",
        "http://[fe90::1]/link-local-range",
        "http://[fd12::1]/ula",
        "http://[::ffff:127.0.0.1]/mapped-loopback",
        "http://[::ffff:7f00:1]/mapped-hex",
        "http://[64:ff9b::169.254.169.254]/nat64-meta",
        "http://[fe80::1%en0]/zone",
        "http://[ff02::1]/multicast",
        "https://[2001:4860:4860::8888]evil/path",
        "https://cdn.example.org:notaport/models/a.glb",
        "https://cdn.example.org:80:443/models/a.glb",
        "https://cdn.example.org:/models/a.glb",
        "http://2130706433/decimal-loopback",
        "http://0x7f000001/hex-loopback",
        "http://0177.0.0.1/octal-loopback",
        "http://127.1/short-loopback",
        "https://cdn.example.org\\evil",
        " https://cdn.example.org/leading-space",
        "https://cdn.example.org/a\r\nb",
        "https://evil.attacker.invalid/exfil",
    ] {
        assert!(
            matches!(
                cap.evaluate_request(private_url, false),
                CaptureRequestDisposition::Blocked(_)
            ),
            "expected '{private_url}' to be blocked during sandboxed capture"
        );
    }

    // Valid uppercase scheme/host matching allowlist MUST still be allowed:
    assert_eq!(
        cap.evaluate_request("HTTPS://CDN.EXAMPLE.ORG/models/Sponza.gltf", false),
        CaptureRequestDisposition::Allowed
    );
}

#[test]
fn t10_audit_regressions_empty_paths_modifier_order_queries_and_lock_normalization() {
    let mut manifest = AssetManifest::new();
    // Empty/degenerate normalized logical URIs MUST be refused:
    for bad in ["/", "./", "?v=1", "#frag"] {
        assert!(
            matches!(
                manifest.insert(sample_record(bad, "aaaa", "text/plain", 1)),
                Err(ManifestError::InvalidRecord(_))
            ),
            "expected '{bad}' to be rejected"
        );
    }

    manifest
        .insert(sample_record(
            "models/sponza/Sponza.gltf",
            "1111222233334444",
            "model/gltf+json",
            1024,
        ))
        .unwrap();
    manifest
        .insert(sample_record(
            "shared/textures/brick.ktx2",
            "deadbeef00112233",
            "image/ktx2",
            4096,
        ))
        .unwrap();

    // VirtualResourceResolver::resolve_subresource must pass base-joined path into url_modifier (r186 order):
    let resolver =
        VirtualResourceResolver::new(&manifest, ResolverMode::EmbeddedStandalone, "index.html");
    let mut observed_modifier_input = String::new();
    let rewritten = resolver
        .resolve_subresource(
            "models/sponza/Sponza.gltf",
            "textures/brick.ktx2?mip=0",
            Some(|combined: &str| {
                observed_modifier_input = combined.to_string();
                combined.replace("models/sponza/textures/", "shared/textures/")
            }),
        )
        .unwrap();
    assert_eq!(
        observed_modifier_input,
        "models/sponza/textures/brick.ktx2?mip=0"
    );
    assert_eq!(rewritten.logical_uri, "shared/textures/brick.ktx2");
    assert_eq!(rewritten.query.as_deref(), Some("mip=0"));

    // Closure validation strips ?query#fragment on literal refs and normalizes/validates locked_entries:
    let policy = PathPolicy {
        allowed_roots: vec!["   ".into(), "/dp/project".into()],
    };
    let refs_with_query = vec![UrlReferenceSite {
        span: AssetSourceSpan {
            file: "src/app.js".into(),
            line: 5,
            column: 1,
        },
        class: UrlExprClass::Literal("models/sponza/Sponza.gltf?v=2#root".into()),
        is_dynamic_import: false,
    }];
    let normalized_lock = vec![ExternalIndexLock {
        index_url: "https://cdn.example.org/index.json".into(),
        pinned_index_hash: "sha256:123456".into(),
        locked_entries: vec!["./models/sponza/Sponza.gltf?v=2".into()],
        leaves_mutable_branch_url: false,
    }];
    let ok = validate_strict_closure(
        &manifest,
        &refs_with_query,
        &normalized_lock,
        &ClosureLimits::default(),
        &ClosureUsageStats::default(),
        &policy,
        &["/dp/project/models/sponza/Sponza.gltf".into()],
    );
    assert!(
        ok.closed,
        "query-bearing literal & normalized lock must pass: {ok:?}"
    );

    // Path-escaping locked_entries entry MUST be caught as path_traversal:
    let escaping_lock = vec![ExternalIndexLock {
        index_url: "https://cdn.example.org/index.json".into(),
        pinned_index_hash: "sha256:123456".into(),
        locked_entries: vec!["../../etc/passwd".into()],
        leaves_mutable_branch_url: false,
    }];
    let bad = validate_strict_closure(
        &manifest,
        &refs_with_query,
        &escaping_lock,
        &ClosureLimits::default(),
        &ClosureUsageStats::default(),
        &policy,
        &[],
    );
    assert!(!bad.closed);
    assert!(bad.violations.iter().any(|v| v.kind == "path_traversal"));
}
