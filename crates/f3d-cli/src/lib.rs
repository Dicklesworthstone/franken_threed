//! `f3d-cli`: Native command-line orchestrator for FrankenThreeD.
//!
//! Supports `inspect`, `verify-shader`, and `conformance` subcommands emitting
//! deterministic JSON without external CLI parser bloat.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;
use std::fs;

use f3d_assets::parse_glb;
use f3d_compiler::VisualPresetMode;
use f3d_conformance::run_workspace_conformance_suite;
use f3d_core::capability::DeviceLimits;
use f3d_core::manifest::{PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE};
use f3d_shader::{MaterialFeatureFlags, emit_specialized_pbr_wgsl};
use serde::Serialize;

/// All eleven planned workspace crates (Plan §17.1).
pub const PLANNED_WORKSPACE_CRATES: [&str; 11] = [
    "f3d-core",
    "f3d-math",
    "f3d-scene",
    "f3d-assets",
    "f3d-shader",
    "f3d-graph",
    "f3d-gpu",
    "f3d-runtime",
    "f3d-compiler",
    "f3d-cli",
    "f3d-conformance",
];

/// Structured CLI execution errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    /// Unknown subcommand or invalid CLI flag.
    Usage(String),
    /// Requested shader specialization or validation failed.
    ShaderFailed(String),
    /// Reading or validating a `.glb` asset container failed.
    AssetFailed(String),
    /// Conformance suite reported one or more failing invariants.
    ConformanceFailed {
        /// Number of failed conformance checks.
        failed: usize,
        /// Full JSON diagnostic report.
        report_json: String,
    },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => write!(f, "usage error: {msg}"),
            Self::ShaderFailed(msg) => write!(f, "shader verification failed: {msg}"),
            Self::AssetFailed(msg) => write!(f, "asset inspection failed: {msg}"),
            Self::ConformanceFailed { failed, report_json } => {
                write!(f, "{failed} conformance check(s) failed:\n{report_json}")
            }
        }
    }
}

#[derive(Serialize)]
struct InspectOutput<'a> {
    upstream_release: &'a str,
    upstream_commit: &'a str,
    visual_preset: &'a str,
    is_parity: bool,
    allow_parity_benchmark_claim: bool,
    planned_crates: &'a [&'a str],
}

#[derive(Serialize)]
struct VerifyShaderOutput {
    feature_bits: u64,
    defines: Vec<&'static str>,
    content_hash_hex: String,
    varying_locations: u32,
    binding_count: usize,
    wgsl_bytes: usize,
}

#[derive(Serialize)]
struct InspectGlbOutput {
    path: String,
    file_bytes: usize,
    version: u32,
    json_bytes: usize,
    bin_bytes: usize,
    has_bin_chunk: bool,
}

fn parse_feature_list(raw: &str) -> Result<MaterialFeatureFlags, CliError> {
    let tokens: Vec<&str> = raw.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    if tokens.is_empty() {
        return Err(CliError::Usage(String::from(
            "--features cannot be empty (use 'none' for unlit baseline)",
        )));
    }
    let mut flags = MaterialFeatureFlags::NONE;
    for token in tokens {
        let bit = match token {
            "none" => MaterialFeatureFlags::NONE,
            "lit" => MaterialFeatureFlags::LIT,
            "pbr" | "pbr-standard" => MaterialFeatureFlags::PBR_STANDARD,
            "pbr-physical" => MaterialFeatureFlags::PBR_PHYSICAL,
            "clearcoat" => MaterialFeatureFlags::CLEARCOAT,
            "normal-map" => MaterialFeatureFlags::NORMAL_MAP,
            "tangent" => MaterialFeatureFlags::TANGENT_ATTR,
            "ao-map" => MaterialFeatureFlags::AO_MAP,
            "emissive" => MaterialFeatureFlags::EMISSIVE_MAP,
            "vertex-colors" => MaterialFeatureFlags::VERTEX_COLORS,
            "instancing" => MaterialFeatureFlags::INSTANCING,
            "skinning" => MaterialFeatureFlags::SKINNING,
            "morph-targets" => MaterialFeatureFlags::MORPH_TARGETS,
            "shadow-receiver" => MaterialFeatureFlags::SHADOW_RECEIVER,
            "shadow-pcss" => MaterialFeatureFlags::SHADOW_PCSS,
            "ibl" => MaterialFeatureFlags::IBL_ENV,
            "fog" => MaterialFeatureFlags::FOG,
            "alpha-test" => MaterialFeatureFlags::ALPHA_TEST,
            "specular-aa" => MaterialFeatureFlags::SPECULAR_AA_KAPLANYAN,
            "multi-scattering" => MaterialFeatureFlags::MULTI_SCATTERING_GGX,
            "clustered" => MaterialFeatureFlags::CLUSTERED_FORWARD_PLUS,
            "depth-only" => MaterialFeatureFlags::DEPTH_ONLY_PREPASS,
            "motion-vectors" => MaterialFeatureFlags::MOTION_VECTORS,
            "uv1" => MaterialFeatureFlags::UV1,
            other => {
                return Err(CliError::Usage(format!("unknown shader feature '{other}'")));
            }
        };
        flags = flags.union(bit);
    }
    Ok(flags)
}

/// Executes a FrankenThreeD CLI command from an argument iterator (excluding argv[0]).
pub fn run_cli<I, S>(args: I) -> Result<String, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let items: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    let Some(cmd) = items.first().map(String::as_str) else {
        return Ok(help_text());
    };

    match cmd {
        "--help" | "-h" | "help" => {
            if items.len() > 1 {
                return Err(CliError::Usage(format!("unexpected argument '{}'", items[1])));
            }
            Ok(help_text())
        }
        "--version" | "-V" => {
            if items.len() > 1 {
                return Err(CliError::Usage(format!("unexpected argument '{}'", items[1])));
            }
            Ok(format!("f3d {}", env!("CARGO_PKG_VERSION")))
        }
        "inspect" => {
            let mut preset = VisualPresetMode::Parity;
            let mut i = 1usize;
            while i < items.len() {
                if items[i] == "--preset" {
                    let Some(val) = items.get(i + 1) else {
                        return Err(CliError::Usage(String::from("--preset requires a value")));
                    };
                    preset = VisualPresetMode::parse(val).ok_or_else(|| {
                        CliError::Usage(format!(
                            "invalid preset '{val}' (expected parity|studio|cinematic)"
                        ))
                    })?;
                    i += 2;
                } else {
                    return Err(CliError::Usage(format!("unknown flag '{}'", items[i])));
                }
            }
            let out = InspectOutput {
                upstream_release: PINNED_UPSTREAM_RELEASE,
                upstream_commit: PINNED_UPSTREAM_COMMIT,
                visual_preset: preset.as_str(),
                is_parity: preset.is_parity(),
                allow_parity_benchmark_claim: preset.is_parity(),
                planned_crates: &PLANNED_WORKSPACE_CRATES,
            };
            serde_json::to_string_pretty(&out)
                .map_err(|e| CliError::Usage(format!("serialization error: {e}")))
        }
        "verify-shader" => {
            let mut flags = MaterialFeatureFlags::LIT.union(MaterialFeatureFlags::PBR_STANDARD);
            let mut i = 1usize;
            while i < items.len() {
                if items[i] == "--features" {
                    let Some(val) = items.get(i + 1) else {
                        return Err(CliError::Usage(String::from("--features requires a comma list")));
                    };
                    flags = parse_feature_list(val)?;
                    i += 2;
                } else {
                    return Err(CliError::Usage(format!("unknown flag '{}'", items[i])));
                }
            }
            let spec = emit_specialized_pbr_wgsl(flags, &DeviceLimits::default_webgpu_limits())
                .map_err(|e| CliError::ShaderFailed(format!("{e}")))?;
            let out = VerifyShaderOutput {
                feature_bits: flags.bits(),
                defines: flags.to_defines(),
                content_hash_hex: format!("{:016x}", spec.content_hash),
                varying_locations: spec.varying_layout.location_count,
                binding_count: spec.validation.bindings.len(),
                wgsl_bytes: spec.wgsl.len(),
            };
            serde_json::to_string_pretty(&out)
                .map_err(|e| CliError::Usage(format!("serialization error: {e}")))
        }
        "inspect-glb" => {
            if items.len() != 2 {
                return Err(CliError::Usage(String::from("usage: f3d inspect-glb <path.glb>")));
            }
            let path = &items[1];
            let data = fs::read(path)
                .map_err(|e| CliError::AssetFailed(format!("failed to read '{path}': {e}")))?;
            let view = parse_glb(&data)
                .map_err(|e| CliError::AssetFailed(format!("invalid GLB '{path}': {e}")))?;
            let out = InspectGlbOutput {
                path: path.clone(),
                file_bytes: data.len(),
                version: view.version,
                json_bytes: view.json.len(),
                bin_bytes: view.bin.map_or(0, <[u8]>::len),
                has_bin_chunk: view.bin.is_some(),
            };
            serde_json::to_string_pretty(&out)
                .map_err(|e| CliError::Usage(format!("serialization error: {e}")))
        }
        "conformance" => {
            if items.len() > 1 {
                return Err(CliError::Usage(format!("unknown flag '{}'", items[1])));
            }
            let report = run_workspace_conformance_suite();
            let json = serde_json::to_string_pretty(&report)
                .map_err(|e| CliError::Usage(format!("serialization error: {e}")))?;
            if !report.all_passed {
                return Err(CliError::ConformanceFailed {
                    failed: report.failed,
                    report_json: json,
                });
            }
            Ok(json)
        }
        other => Err(CliError::Usage(format!("unknown command '{other}'"))),
    }
}

fn help_text() -> String {
    String::from(
        "f3d - FrankenThreeD CLI\n\
         \n\
         USAGE:\n\
           f3d inspect [--preset parity|studio|cinematic]\n\
           f3d verify-shader [--features lit,pbr,normal-map,tangent,instancing,...]\n\
           f3d inspect-glb <path.glb>\n\
           f3d conformance\n",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_inspect_enforces_parity_honesty_policy() {
        let parity = run_cli(["inspect"]).expect("default inspect");
        assert!(parity.contains(PINNED_UPSTREAM_COMMIT));
        assert!(parity.contains("\"is_parity\": true"));
        assert!(parity.contains("\"allow_parity_benchmark_claim\": true"));

        let cinematic = run_cli(["inspect", "--preset", "cinematic"]).expect("cinematic inspect");
        assert!(cinematic.contains("\"is_parity\": false"));
        assert!(cinematic.contains("\"allow_parity_benchmark_claim\": false"));
    }

    #[test]
    fn cli_verify_shader_and_conformance_succeed() {
        let shader = run_cli([
            "verify-shader",
            "--features",
            "lit,pbr,normal-map,tangent,vertex-colors,instancing,shadow-pcss",
        ])
        .expect("shader verifies");
        assert!(shader.contains("F3D_INSTANCING"));
        assert!(shader.contains("F3D_SHADOW_PCSS"));

        let err = run_cli(["verify-shader", "--features", "nonexistent"])
            .expect_err("unknown feature rejected");
        assert!(matches!(err, CliError::Usage(_)));

        let conf = run_cli(["conformance"]).expect("workspace conformance passes");
        assert!(conf.contains("\"all_passed\": true"));
        assert!(conf.contains("\"failed\": 0"));

        assert!(matches!(
            run_cli(["conformance", "--bogus"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            run_cli(["verify-shader", "--features", ""]),
            Err(CliError::Usage(_))
        ));
        let unlit = run_cli(["verify-shader", "--features", "none"]).expect("explicit none ok");
        assert!(unlit.contains("\"feature_bits\": 0"));
    }

    #[test]
    fn cli_inspect_glb_validates_container_on_disk() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("f3d_cli_test_{}.glb", std::process::id()));
        let bytes = f3d_assets::build_glb(r#"{"asset":{"version":"2.0"}}"#, Some(&[1, 2, 3, 4]));
        fs::write(&path, &bytes).expect("write temp glb");

        let out = run_cli(["inspect-glb", path.to_str().unwrap()]).expect("inspect-glb ok");
        assert!(out.contains("\"version\": 2"));
        assert!(out.contains("\"has_bin_chunk\": true"));
        assert!(out.contains("\"bin_bytes\": 4"));
        let _ = fs::remove_file(&path);
    }
}
