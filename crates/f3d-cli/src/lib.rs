//! `f3d-cli`: Native command-line orchestrator for FrankenThreeD.
//!
//! Supports `inspect`, `verify-shader`, `compile-essl`, `lower-toon`,
//! `inspect-glb`, `conformance`, and `bench analyze` subcommands emitting
//! deterministic JSON without external CLI parser bloat.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod application;
pub use application::serve_command;

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::time::Instant;

use f3d_assets::{
    AssetManifest, AssetRecord, ClosureLimits, ClosureUsageStats, ExternalIndexLock, PathPolicy,
    StandalonePackInput, StrictClosureReport, UrlReferenceSite, emit_standalone_html, parse_glb,
    validate_strict_closure,
};
use f3d_compiler::{
    ArtifactDigestMismatch, BuildArtifactManifest, BuildUnitCache, BuildUnitKind, BuildUnitSpec,
    CacheEvent, CacheHitStatus, CostModelConstants, SemanticBuildInputs, VisualPresetMode,
    WorklistOptimizer, build_compiler_report, hash_bytes_hex128, read_ingested_bundle_json,
    verify_deterministic_rebuild,
};
use f3d_conformance::{
    DEFAULT_BOOTSTRAP_SAMPLES, DEFAULT_BOOTSTRAP_SEED, PairedBenchDataset, UpstreamManifestFile,
    UpstreamVerifyInputs, VerifyDataset, VerifyLane, VerifyOptions, analyze_paired_dataset,
    apply_lane_evidence, render_markdown_report, render_upstream_verifier_text, render_verify_text,
    run_equivalence_verification, run_workspace_conformance_suite, verify_upstream_manifest,
};
use f3d_core::capability::DeviceLimits;
use f3d_core::manifest::{PINNED_UPSTREAM_COMMIT, PINNED_UPSTREAM_RELEASE};
use f3d_shader::{
    ChunkTable, CompiledStage, CoordinateConventionOptions, CrossStageLinkReport, GlslVersion,
    MaterialFeatureFlags, NodeCoverageEntry, ProgramAssemblyOptions, StageInterface, ToonGraphSpec,
    ToonNodeKind, TransformEvent, compile_essl_program_with_conventions, emit_specialized_pbr_wgsl,
    extract_js_glsl_template, lower_mesh_toon_node_graph,
};
use serde::{Deserialize, Serialize};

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
    /// Benchmark analysis failed (I/O, parse, batch/config mismatch, or invalid thresholds).
    BenchFailed(String),
    /// Compiler module-graph ingestion or inspection failed.
    CompilerFailed(String),
    /// Application build, deployment, or host adapter error.
    ApplicationFailed(String),
    /// Equivalence verification failed (I/O, invalid dataset/tolerance, or checkpoint divergence).
    VerifyFailed {
        /// Number of failing checkpoints (0 for I/O or tolerance-policy refusal).
        failed: usize,
        /// Structured diagnostic or JSON/JSONL/text report.
        report: String,
    },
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
            Self::BenchFailed(msg) => write!(f, "benchmark analysis failed: {msg}"),
            Self::CompilerFailed(msg) => write!(f, "compiler graph inspection failed: {msg}"),
            Self::ApplicationFailed(msg) => write!(f, "application command failed: {msg}"),
            Self::VerifyFailed { failed, report } => {
                if *failed == 0 {
                    write!(f, "equivalence verification failed: {report}")
                } else {
                    write!(f, "{failed} verification checkpoint(s) diverged:\n{report}")
                }
            }
            Self::ConformanceFailed {
                failed,
                report_json,
            } => {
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

#[derive(Serialize)]
struct CompiledStageOutput {
    wgsl_bytes: usize,
    included_chunks: Vec<String>,
    interface: StageInterface,
    applied_transforms: Vec<TransformEvent>,
    warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wgsl: Option<String>,
}

impl CompiledStageOutput {
    fn from_stage(stage: CompiledStage, emit_wgsl: bool) -> Self {
        let wgsl_bytes = stage.wgsl.as_ref().map_or(0, String::len);
        let wgsl = if emit_wgsl { stage.wgsl } else { None };
        Self {
            wgsl_bytes,
            included_chunks: stage.preprocessed.included_chunks,
            interface: stage.normalized.interface,
            applied_transforms: stage.normalized.applied_transforms,
            warnings: stage.event.warnings,
            wgsl,
        }
    }
}

#[derive(Serialize)]
struct CompileEsslOutput {
    program: String,
    convention: String,
    vertex: CompiledStageOutput,
    fragment: CompiledStageOutput,
    link: CrossStageLinkReport,
}

#[derive(Serialize)]
struct LowerToonOutput {
    label: String,
    fully_translated: bool,
    translated_count: usize,
    fallback_count: usize,
    coverage: Vec<NodeCoverageEntry>,
    wgsl_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    wgsl: Option<String>,
}

fn run_inspect_graph(args: &[String]) -> Result<String, CliError> {
    let mut bundle_path: Option<String> = None;
    let mut format = String::from("json");
    let mut preset = VisualPresetMode::Parity;
    let mut include_codegen = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--format requires json|text")));
                };
                if val != "json" && val != "text" {
                    return Err(CliError::Usage(format!(
                        "invalid --format '{val}' (expected json|text)"
                    )));
                }
                format = val.clone();
                i += 2;
            }
            "--preset" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--preset requires parity|studio|cinematic",
                    )));
                };
                preset = VisualPresetMode::parse(val).ok_or_else(|| {
                    CliError::Usage(format!(
                        "invalid preset '{val}' (expected parity|studio|cinematic)"
                    ))
                })?;
                i += 2;
            }
            "--codegen" => {
                include_codegen = true;
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{other}'")));
            }
            path => {
                if bundle_path.is_some() {
                    return Err(CliError::Usage(String::from(
                        "usage: f3d inspect-graph <bundle.json> [--preset parity|studio|cinematic] [--codegen] [--format json|text]",
                    )));
                }
                bundle_path = Some(path.to_string());
                i += 1;
            }
        }
    }
    let Some(path) = bundle_path else {
        return Err(CliError::Usage(String::from(
            "usage: f3d inspect-graph <bundle.json> [--preset parity|studio|cinematic] [--codegen] [--format json|text]",
        )));
    };
    let raw = fs::read_to_string(&path)
        .map_err(|e| CliError::CompilerFailed(format!("failed to read '{path}': {e}")))?;
    let ir = read_ingested_bundle_json(&raw)
        .map_err(|e| CliError::CompilerFailed(format!("invalid bundle '{path}': {e}")))?;
    let outcome = WorklistOptimizer::default().run(ir);
    let constants = CostModelConstants::m5_diagnostic_calibrated();
    let report = build_compiler_report(&outcome, preset, &constants, include_codegen, ".");
    if format == "text" {
        return Ok(report.render_text());
    }
    serde_json::to_string_pretty(&report)
        .map_err(|e| CliError::CompilerFailed(format!("serialization error: {e}")))
}

#[derive(Deserialize)]
struct CheckClosureInput {
    #[serde(default)]
    manifest_records: Vec<AssetRecord>,
    #[serde(default)]
    url_references: Vec<UrlReferenceSite>,
    #[serde(default)]
    external_index_locks: Vec<ExternalIndexLock>,
    #[serde(default)]
    limits: ClosureLimits,
    #[serde(default)]
    usage: ClosureUsageStats,
    allowed_roots: Vec<String>,
    #[serde(default)]
    file_paths: Vec<String>,
}

fn run_check_closure(args: &[String]) -> Result<String, CliError> {
    const USAGE: &str = "usage: f3d check-closure <closure.json> [--format json|text]";
    let mut input_path: Option<String> = None;
    let mut format = String::from("json");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--format requires json|text")));
                };
                if val != "json" && val != "text" {
                    return Err(CliError::Usage(format!(
                        "invalid --format '{val}' (expected json|text)"
                    )));
                }
                format = val.clone();
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{other}'")));
            }
            path => {
                if input_path.is_some() {
                    return Err(CliError::Usage(String::from(USAGE)));
                }
                input_path = Some(path.to_string());
                i += 1;
            }
        }
    }
    let Some(path) = input_path else {
        return Err(CliError::Usage(String::from(USAGE)));
    };
    let raw = fs::read_to_string(&path)
        .map_err(|e| CliError::AssetFailed(format!("failed to read '{path}': {e}")))?;
    let spec: CheckClosureInput = serde_json::from_str(&raw)
        .map_err(|e| CliError::AssetFailed(format!("invalid closure JSON '{path}': {e}")))?;

    let mut manifest = AssetManifest::new();
    for rec in spec.manifest_records {
        manifest
            .insert(rec)
            .map_err(|e| CliError::AssetFailed(format!("invalid manifest record: {e}")))?;
    }
    let policy = PathPolicy {
        allowed_roots: spec.allowed_roots,
    };
    let report = validate_strict_closure(
        &manifest,
        &spec.url_references,
        &spec.external_index_locks,
        &spec.limits,
        &spec.usage,
        &policy,
        &spec.file_paths,
    );

    let rendered = if format == "text" {
        let mut out = format!(
            "closure={} audited_refs={} violations={}\n",
            if report.closed { "CLOSED" } else { "OPEN" },
            report.audited_references,
            report.violations.len()
        );
        for v in &report.violations {
            if let Some(ref sp) = v.span {
                out.push_str(&format!(
                    "  - [{}] {}:{}:{}: {} (hint: {})\n",
                    v.kind, sp.file, sp.line, sp.column, v.detail, v.hint
                ));
            } else {
                out.push_str(&format!(
                    "  - [{}] {} (hint: {})\n",
                    v.kind, v.detail, v.hint
                ));
            }
        }
        out
    } else {
        serde_json::to_string_pretty(&report)
            .map_err(|e| CliError::AssetFailed(format!("serialization error: {e}")))?
    };

    if !report.closed {
        return Err(CliError::AssetFailed(rendered));
    }
    Ok(rendered)
}

fn run_pack_standalone(args: &[String]) -> Result<String, CliError> {
    const USAGE: &str = "usage: f3d pack-standalone <pack.json> --out <out.html> [--closure <closure.json>] [--report <report.json>]";
    let mut input_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut closure_path: Option<String> = None;
    let mut report_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--out requires a file path")));
                };
                out_path = Some(val.clone());
                i += 2;
            }
            "--closure" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--closure requires a closure JSON path",
                    )));
                };
                closure_path = Some(val.clone());
                i += 2;
            }
            "--report" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--report requires a file path",
                    )));
                };
                report_path = Some(val.clone());
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{other}'")));
            }
            path => {
                if input_path.is_some() {
                    return Err(CliError::Usage(String::from(USAGE)));
                }
                input_path = Some(path.to_string());
                i += 1;
            }
        }
    }
    let (Some(in_p), Some(out_p)) = (input_path, out_path) else {
        return Err(CliError::Usage(String::from(USAGE)));
    };
    let raw = fs::read_to_string(&in_p)
        .map_err(|e| CliError::AssetFailed(format!("failed to read '{in_p}': {e}")))?;
    let spec: StandalonePackInput = serde_json::from_str(&raw).map_err(|e| {
        CliError::AssetFailed(format!("invalid standalone pack JSON '{in_p}': {e}"))
    })?;
    let (closure_checked, closed) = if let Some(ref cp) = closure_path {
        let craw = fs::read_to_string(cp)
            .map_err(|e| CliError::AssetFailed(format!("failed to read closure '{cp}': {e}")))?;
        let cspec: CheckClosureInput = serde_json::from_str(&craw)
            .map_err(|e| CliError::AssetFailed(format!("invalid closure JSON '{cp}': {e}")))?;
        let mut manifest = AssetManifest::new();
        for rec in cspec.manifest_records {
            manifest
                .insert(rec)
                .map_err(|e| CliError::AssetFailed(format!("invalid manifest record: {e}")))?;
        }
        let policy = PathPolicy {
            allowed_roots: cspec.allowed_roots,
        };
        let rep = validate_strict_closure(
            &manifest,
            &cspec.url_references,
            &cspec.external_index_locks,
            &cspec.limits,
            &cspec.usage,
            &policy,
            &cspec.file_paths,
        );
        (true, rep)
    } else {
        (
            false,
            StrictClosureReport {
                closed: true,
                audited_references: spec.assets.len() + spec.wgsl_shaders.len(),
                audited_external_indexes: 0,
                violations: Vec::new(),
            },
        )
    };
    let packed =
        emit_standalone_html(&spec, &closed).map_err(|e| CliError::AssetFailed(format!("{e}")))?;
    if let Some(parent) = Path::new(&out_p).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            CliError::AssetFailed(format!(
                "failed to create output dir '{}': {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(&out_p, &packed.html)
        .map_err(|e| CliError::AssetFailed(format!("failed to write '{out_p}': {e}")))?;

    #[derive(Serialize)]
    struct PackSummary<'a> {
        out_html: &'a str,
        closure_checked: bool,
        verified_script_elements: usize,
        csp: &'a f3d_assets::CspPolicy,
        composition: &'a [f3d_assets::ArtifactCategoryBytes],
        memory: &'a f3d_assets::StartupMemoryAccounting,
    }
    let summary = PackSummary {
        out_html: &out_p,
        closure_checked,
        verified_script_elements: packed.verified_script_elements,
        csp: &packed.csp,
        composition: &packed.composition,
        memory: &packed.memory,
    };
    let summary_json = serde_json::to_string_pretty(&summary)
        .map_err(|e| CliError::AssetFailed(format!("serialization error: {e}")))?;
    if let Some(rp) = report_path {
        fs::write(&rp, &summary_json)
            .map_err(|e| CliError::AssetFailed(format!("failed to write report '{rp}': {e}")))?;
    }
    Ok(summary_json)
}

fn run_verify_upstream(args: &[String]) -> Result<String, CliError> {
    const USAGE: &str = "usage: f3d verify-upstream --manifest <manifest.json> [--inputs <inputs.json>] [--format json|text] [--out <report.json>]";
    let mut manifest_path: Option<String> = None;
    let mut inputs_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut format = String::from("text");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--manifest requires a JSON path",
                    )));
                };
                manifest_path = Some(val.clone());
                i += 2;
            }
            "--inputs" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--inputs requires a JSON path",
                    )));
                };
                inputs_path = Some(val.clone());
                i += 2;
            }
            "--out" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--out requires a JSON path")));
                };
                out_path = Some(val.clone());
                i += 2;
            }
            "--format" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--format requires json|text")));
                };
                if val != "json" && val != "text" {
                    return Err(CliError::Usage(format!(
                        "invalid --format '{val}' (expected json|text)"
                    )));
                }
                format = val.clone();
                i += 2;
            }
            other => return Err(CliError::Usage(format!("unknown flag '{other}' ({USAGE})"))),
        }
    }
    let Some(mpath) = manifest_path else {
        return Err(CliError::Usage(String::from(USAGE)));
    };
    let raw = fs::read_to_string(&mpath).map_err(|e| CliError::VerifyFailed {
        failed: 0,
        report: format!("failed to read manifest '{mpath}': {e}"),
    })?;
    let mut manifest: UpstreamManifestFile =
        serde_json::from_str(&raw).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("invalid manifest JSON '{mpath}': {e}"),
        })?;
    let mut inputs: UpstreamVerifyInputs = if let Some(ipath) = inputs_path {
        let iraw = fs::read_to_string(&ipath).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("failed to read inputs '{ipath}': {e}"),
        })?;
        serde_json::from_str(&iraw).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("invalid inputs JSON '{ipath}': {e}"),
        })?
    } else {
        UpstreamVerifyInputs::default()
    };

    // Resolve the denominator from the tool installation, never the path supplied
    // to --manifest or --inputs. Untrusted declarations cannot shrink coverage.
    let census = std::env::var_os("F3D_INGEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ingest"))
        .join("../../compatibility/three-r186.json");
    if !census.is_absolute() {
        return Err(CliError::Usage(String::from(
            "F3D_INGEST_DIR must be absolute",
        )));
    }
    let inventory = fs::read(&census).map_err(|e| CliError::VerifyFailed {
        failed: 0,
        report: format!("cannot read pinned inventory '{}': {e}", census.display()),
    })?;
    let expected: UpstreamManifestFile =
        serde_json::from_slice(&inventory).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("invalid pinned inventory '{}': {e}", census.display()),
        })?;
    if expected.upstream.source_commit != PINNED_UPSTREAM_COMMIT {
        return Err(CliError::VerifyFailed {
            failed: 0,
            report: String::from("installed inventory is not pinned to r186"),
        });
    }
    inputs.expected_records = expected.records;

    let (_transitions, updater_violations) =
        apply_lane_evidence(&mut manifest, &inputs.lane_evidence);
    let mut report = verify_upstream_manifest(&manifest, &inputs);
    if !updater_violations.is_empty() {
        for v in updater_violations {
            *report.violations_by_rule.entry(v.rule.clone()).or_insert(0) += 1;
            report.violations.push(v);
        }
        report.total_violations = report.violations.len();
        report.passed = false;
    }

    let report_json =
        serde_json::to_string_pretty(&report).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("serialization error: {e}"),
        })?;
    if let Some(op) = out_path {
        if let Some(parent) = Path::new(&op).parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| CliError::VerifyFailed {
                failed: 0,
                report: format!("failed to create dir '{}': {e}", parent.display()),
            })?;
        }
        fs::write(&op, &report_json).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("failed to write report '{op}': {e}"),
        })?;
    }

    let rendered = if format == "json" {
        report_json
    } else {
        render_upstream_verifier_text(&report, 25)
    };
    if !report.passed {
        return Err(CliError::VerifyFailed {
            failed: report.total_violations,
            report: rendered,
        });
    }
    Ok(rendered)
}

#[derive(Serialize)]
struct CacheStageTiming {
    stage: &'static str,
    ms: f64,
    hits: usize,
    misses: usize,
    events: Vec<CacheEvent>,
}

#[derive(Serialize)]
struct VerifyCacheOutput {
    deterministic_rebuild_passed: bool,
    total_checked_artifacts: usize,
    determinism_mismatches: Vec<ArtifactDigestMismatch>,
    color_edit_islands_reused: bool,
    abi_bump_invalidated_all: bool,
    passed: bool,
    stages: Vec<CacheStageTiming>,
}

fn run_verify_cache(args: &[String]) -> Result<String, CliError> {
    const USAGE: &str = "usage: f3d verify-cache [--out <evidence.json>] [--format json|text]";
    let mut out_path: Option<String> = None;
    let mut format = String::from("json");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--out requires a file path")));
                };
                out_path = Some(val.clone());
                i += 2;
            }
            "--format" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--format requires json|text")));
                };
                if val != "json" && val != "text" {
                    return Err(CliError::Usage(format!(
                        "invalid --format '{val}' (expected json|text)"
                    )));
                }
                format = val.clone();
                i += 2;
            }
            other => return Err(CliError::Usage(format!("unknown flag '{other}' ({USAGE})"))),
        }
    }

    let closed = StrictClosureReport {
        closed: true,
        audited_references: 2,
        audited_external_indexes: 0,
        violations: Vec::new(),
    };
    let mut shaders = BTreeMap::new();
    shaders.insert(
        String::from("toon_dotted.wgsl"),
        String::from(
            "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.2,0.8,0.4,1.0); }",
        ),
    );
    let pack_spec = StandalonePackInput {
        title: String::from("H1 Cache & Determinism Probe"),
        css: String::from("body{margin:0}"),
        wgsl_shaders: shaders,
        wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
        assets: Vec::new(),
        bootstrap_js: String::from("globalThis.__f3dCacheProbe = true;"),
        notices: vec![String::from("Three.js r186 MIT")],
        chunk_raw_bytes: 64 * 1024,
        emit_csp_meta: true,
        uses_data_url_modules: false,
        uses_blob_workers: false,
    };

    // 1. Two independent standalone builds from identical semantic inputs -> bit-identical digests
    let build_a = emit_standalone_html(&pack_spec, &closed)
        .map_err(|e| CliError::CompilerFailed(format!("deterministic build A failed: {e}")))?;
    let build_b = emit_standalone_html(&pack_spec, &closed)
        .map_err(|e| CliError::CompilerFailed(format!("deterministic build B failed: {e}")))?;
    let mut dig_a = BTreeMap::new();
    dig_a.insert(
        String::from("dist/h1.standalone.html"),
        hash_bytes_hex128(b"f3d.standalone.v1", build_a.html.as_bytes()),
    );
    let mut dig_b = BTreeMap::new();
    dig_b.insert(
        String::from("dist/h1.standalone.html"),
        hash_bytes_hex128(b"f3d.standalone.v1", build_b.html.as_bytes()),
    );
    let det = verify_deterministic_rebuild(
        &BuildArtifactManifest {
            build_label: String::from("run-a"),
            artifact_digests: dig_a,
            stripped_nondeterministic_inputs: vec![String::from("wall_clock_timestamp")],
        },
        &BuildArtifactManifest {
            build_label: String::from("run-b"),
            artifact_digests: dig_b,
            stripped_nondeterministic_inputs: vec![String::from("wall_clock_timestamp")],
        },
    );

    // 2. Scripted incremental edit sequence: cold -> material color edit -> update-fn edit -> ABI bump
    let mut shader_options = BTreeMap::new();
    shader_options.insert(String::from("tone_mapping"), String::from("aces"));
    let base_inputs = SemanticBuildInputs {
        compiler_revision: format!("f3d-cli-{}", env!("CARGO_PKG_VERSION")),
        upstream_commit: String::from(PINNED_UPSTREAM_COMMIT),
        toolchain: String::from("nightly-2026-08-31"),
        target_features: vec![String::from("simd128")],
        abi_layout_version: String::from("abi-v1.0"),
        visual_preset: VisualPresetMode::Parity,
        shader_options,
        admission_profile: String::from("forced-new-backend"),
        module_graph_hash: hash_bytes_hex128(b"mg", b"h1-v1"),
        asset_manifest_hash: hash_bytes_hex128(b"am", b"h1-assets-v1"),
    };

    let island_mc = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: String::from("island:marching_cubes"),
        unit_content_hash: hash_bytes_hex128(b"ir", b"mc_v1"),
    };
    let island_orbit = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: String::from("island:camera_orbit"),
        unit_content_hash: hash_bytes_hex128(b"ir", b"orbit_v1"),
    };
    let mat_toon = BuildUnitSpec {
        kind: BuildUnitKind::MaterialVariantWgsl,
        unit_id: String::from("material:toon_dotted"),
        unit_content_hash: hash_bytes_hex128(b"mat", b"color=#ff2244"),
    };
    let asset_hdr = BuildUnitSpec {
        kind: BuildUnitKind::PreprocessedAsset,
        unit_id: String::from("asset:env/studio.exr"),
        unit_content_hash: hash_bytes_hex128(b"asset", b"exr-v1"),
    };

    let mut cache = BuildUnitCache::new();
    let run_stage = |cache: &mut BuildUnitCache,
                     stage: &'static str,
                     inp: &SemanticBuildInputs,
                     units: &[&BuildUnitSpec]|
     -> CacheStageTiming {
        let t0 = Instant::now();
        let mut events = Vec::with_capacity(units.len());
        let mut hits = 0usize;
        let mut misses = 0usize;
        for u in units {
            let (_, ev) = cache.get_or_build(inp, u, || u.unit_content_hash.as_bytes().to_vec());
            match ev.status {
                CacheHitStatus::Hit => hits += 1,
                CacheHitStatus::Miss => misses += 1,
            }
            events.push(ev);
        }
        CacheStageTiming {
            stage,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            hits,
            misses,
            events,
        }
    };

    let s_cold = run_stage(
        &mut cache,
        "cold_build",
        &base_inputs,
        &[&island_mc, &island_orbit, &mat_toon, &asset_hdr],
    );

    let mut color_inputs = base_inputs.clone();
    color_inputs.module_graph_hash = hash_bytes_hex128(b"mg", b"h1-color-edit");
    let mat_toon_blue = BuildUnitSpec {
        kind: BuildUnitKind::MaterialVariantWgsl,
        unit_id: String::from("material:toon_dotted"),
        unit_content_hash: hash_bytes_hex128(b"mat", b"color=#22aaff"),
    };
    let s_color = run_stage(
        &mut cache,
        "material_color_only_edit",
        &color_inputs,
        &[&island_mc, &island_orbit, &mat_toon_blue, &asset_hdr],
    );
    let color_edit_islands_reused = s_color.hits == 3 && s_color.misses == 1;

    let island_mc_v2 = BuildUnitSpec {
        kind: BuildUnitKind::IslandKernel,
        unit_id: String::from("island:marching_cubes"),
        unit_content_hash: hash_bytes_hex128(b"ir", b"mc_v2"),
    };
    let s_update = run_stage(
        &mut cache,
        "update_fn_edit",
        &color_inputs,
        &[&island_mc_v2, &island_orbit, &mat_toon_blue, &asset_hdr],
    );

    let mut abi_inputs = color_inputs;
    abi_inputs.abi_layout_version = String::from("abi-v2.0");
    let s_abi = run_stage(
        &mut cache,
        "abi_layout_version_bump",
        &abi_inputs,
        &[&island_mc_v2, &island_orbit, &mat_toon_blue, &asset_hdr],
    );
    let abi_bump_invalidated_all = s_abi.hits == 0 && s_abi.misses == 4;

    let passed = det.deterministic
        && s_cold.hits == 0
        && s_cold.misses == 4
        && color_edit_islands_reused
        && s_update.hits == 3
        && s_update.misses == 1
        && abi_bump_invalidated_all;
    let payload = VerifyCacheOutput {
        deterministic_rebuild_passed: det.deterministic,
        total_checked_artifacts: det.total_artifacts,
        determinism_mismatches: det.mismatches,
        color_edit_islands_reused,
        abi_bump_invalidated_all,
        passed,
        stages: vec![s_cold, s_color, s_update, s_abi],
    };

    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| CliError::CompilerFailed(format!("serialization error: {e}")))?;
    if let Some(op) = out_path {
        if let Some(parent) = Path::new(&op).parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                CliError::CompilerFailed(format!(
                    "failed to create dir '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        fs::write(&op, format!("{json}\n")).map_err(|e| {
            CliError::CompilerFailed(format!("failed to write cache evidence '{op}': {e}"))
        })?;
    }

    if !passed {
        return Err(CliError::CompilerFailed(json));
    }
    if format == "text" {
        let mut lines = vec![format!(
            "f3d verify-cache: verdict=PASS deterministic={} color_edit_islands_reused={} abi_bump_invalidated_all={}",
            payload.deterministic_rebuild_passed,
            payload.color_edit_islands_reused,
            payload.abi_bump_invalidated_all
        )];
        for s in &payload.stages {
            lines.push(format!(
                "  stage={} hits={} misses={} ms={:.3}",
                s.stage, s.hits, s.misses, s.ms
            ));
        }
        return Ok(lines.join("\n"));
    }
    Ok(json)
}

fn run_verify(args: &[String]) -> Result<String, CliError> {
    const USAGE: &str = "usage: f3d verify <dataset.json> --unscored [--lane functional|forced-new-backend|exact] [--format json|jsonl|text] [--out-dir <dir>] [--max-channel-diff N] [--max-exceeding-fraction F] [--max-mean-abs-diff F] [--max-edge-mismatch F]";

    let mut dataset_path: Option<String> = None;
    let mut format = String::from("json");
    let mut out_dir: Option<String> = None;
    let mut opts = VerifyOptions::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--lane" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--lane requires functional|forced-new-backend|exact",
                    )));
                };
                opts.lane = VerifyLane::parse(val).ok_or_else(|| {
                    CliError::Usage(format!(
                        "invalid --lane '{val}' (expected functional|forced-new-backend|exact)"
                    ))
                })?;
                i += 2;
            }
            "--format" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--format requires json|jsonl|text",
                    )));
                };
                if val != "json" && val != "jsonl" && val != "text" {
                    return Err(CliError::Usage(format!(
                        "invalid --format '{val}' (expected json|jsonl|text)"
                    )));
                }
                format = val.clone();
                i += 2;
            }
            "--out-dir" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--out-dir requires a directory path",
                    )));
                };
                out_dir = Some(val.clone());
                i += 2;
            }
            "--max-channel-diff" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--max-channel-diff requires an integer 0..=255",
                    )));
                };
                opts.tolerances.max_channel_diff = val
                    .parse::<u8>()
                    .map_err(|_| CliError::Usage(format!("invalid --max-channel-diff '{val}'")))?;
                i += 2;
            }
            "--max-exceeding-fraction" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--max-exceeding-fraction requires a float in [0.0, 1.0]",
                    )));
                };
                opts.tolerances.max_exceeding_pixel_fraction =
                    val.parse::<f64>().map_err(|_| {
                        CliError::Usage(format!("invalid --max-exceeding-fraction '{val}'"))
                    })?;
                i += 2;
            }
            "--max-mean-abs-diff" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--max-mean-abs-diff requires a non-negative float",
                    )));
                };
                opts.tolerances.max_mean_abs_diff = val
                    .parse::<f64>()
                    .map_err(|_| CliError::Usage(format!("invalid --max-mean-abs-diff '{val}'")))?;
                i += 2;
            }
            "--max-edge-mismatch" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--max-edge-mismatch requires a float in [0.0, 1.0]",
                    )));
                };
                opts.tolerances.max_edge_mismatch_fraction = val
                    .parse::<f64>()
                    .map_err(|_| CliError::Usage(format!("invalid --max-edge-mismatch '{val}'")))?;
                i += 2;
            }
            "--unscored" => {
                opts.unscored = true;
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{other}'")));
            }
            path => {
                if dataset_path.is_some() {
                    return Err(CliError::Usage(String::from(USAGE)));
                }
                dataset_path = Some(path.to_string());
                i += 1;
            }
        }
    }

    let Some(path) = dataset_path else {
        return Err(CliError::Usage(String::from(USAGE)));
    };
    let raw = fs::read_to_string(&path).map_err(|e| CliError::VerifyFailed {
        failed: 0,
        report: format!("failed to read '{path}': {e}"),
    })?;
    let dataset: VerifyDataset =
        serde_json::from_str(&raw).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("invalid VerifyDataset JSON '{path}': {e}"),
        })?;
    let summary =
        run_equivalence_verification(&dataset, &opts).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("{e}"),
        })?;

    let mut jsonl = String::new();
    for ev in &summary.events {
        let line = serde_json::to_string(ev).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("JSONL serialization error: {e}"),
        })?;
        jsonl.push_str(&line);
        jsonl.push('\n');
    }
    let summary_json =
        serde_json::to_string_pretty(&summary).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("summary serialization error: {e}"),
        })?;

    if let Some(dir) = out_dir {
        let dir_path = Path::new(&dir);
        fs::create_dir_all(dir_path).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("failed to create --out-dir '{dir}': {e}"),
        })?;
        fs::write(dir_path.join("events.jsonl"), &jsonl).map_err(|e| CliError::VerifyFailed {
            failed: 0,
            report: format!("failed to write events.jsonl in '{dir}': {e}"),
        })?;
        fs::write(dir_path.join("summary.json"), &summary_json).map_err(|e| {
            CliError::VerifyFailed {
                failed: 0,
                report: format!("failed to write summary.json in '{dir}': {e}"),
            }
        })?;
    }

    let rendered = match format.as_str() {
        "jsonl" => jsonl,
        "text" => render_verify_text(&summary),
        _ => summary_json,
    };

    // A label in a supplied dataset cannot establish a submission or native handle.
    if !summary.all_checkpoints_matched || !opts.unscored {
        return Err(CliError::VerifyFailed {
            failed: summary.failed_checkpoints,
            report: rendered,
        });
    }
    Ok(rendered)
}

fn load_shader_chunks_dir(dir: &Path) -> Result<ChunkTable, CliError> {
    let mut table = ChunkTable::new();
    let entries = fs::read_dir(dir).map_err(|e| {
        CliError::ShaderFailed(format!(
            "failed to read --chunks-dir '{}': {e}",
            dir.display()
        ))
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|e| CliError::ShaderFailed(format!("failed reading chunk dir entry: {e}")))?
            .path();
        if path.is_file() {
            paths.push(path);
        }
    }
    // Sort deterministically so cross-filesystem ordering is identical (`.glsl` then `.glsl.js`).
    paths.sort();
    for path in paths {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(chunk_name) = fname.strip_suffix(".glsl.js") {
            let raw = fs::read_to_string(&path).map_err(|e| {
                CliError::ShaderFailed(format!("failed to read chunk '{}': {e}", path.display()))
            })?;
            let glsl = extract_js_glsl_template(&raw, None).ok_or_else(|| {
                CliError::ShaderFailed(format!(
                    "failed to extract GLSL template literal from chunk '{}'",
                    path.display()
                ))
            })?;
            table.insert(chunk_name.to_string(), glsl);
        } else if let Some(chunk_name) = fname.strip_suffix(".glsl") {
            let raw = fs::read_to_string(&path).map_err(|e| {
                CliError::ShaderFailed(format!("failed to read chunk '{}': {e}", path.display()))
            })?;
            table.insert(chunk_name.to_string(), raw);
        }
    }
    Ok(table)
}

fn parse_u32_flag(args: &[String], i: usize, flag: &str) -> Result<u32, CliError> {
    let Some(val) = args.get(i + 1) else {
        return Err(CliError::Usage(format!(
            "{flag} requires a non-negative integer"
        )));
    };
    val.parse::<u32>()
        .map_err(|_| CliError::Usage(format!("invalid {flag} '{val}'")))
}

fn run_compile_essl(args: &[String]) -> Result<String, CliError> {
    const USAGE: &str = "usage: f3d compile-essl (<vert.glsl> <frag.glsl> | --shaderlib <lib.glsl.js>) [--name <label>] [--chunks-dir <dir>] [--convention webgl|webgpu|neutral] [--projection-adjusted] [--srgb] [--raw] [--glsl3] [--define K[=V]] [--sun-lights N] [--sun-light-shadows N] [--dir-lights N] [--dir-light-shadows N] [--point-lights N] [--point-light-shadows N] [--spot-lights N] [--spot-light-shadows N] [--rect-area-lights N] [--hemi-lights N] [--clipping-planes N] [--emit-wgsl]";

    let mut shaderlib_path: Option<String> = None;
    let mut positionals: Vec<String> = Vec::new();
    let mut program_name_override: Option<String> = None;
    let mut chunks_dir: Option<String> = None;
    let mut convention_name = String::from("webgl");
    let mut conventions = CoordinateConventionOptions::webgl_source();
    let mut projection_adjusted = false;
    let mut opts = ProgramAssemblyOptions::default();
    let mut emit_wgsl = false;

    let mut i = 0usize;
    let mut after_double_dash = false;
    while i < args.len() {
        if after_double_dash {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_double_dash = true;
                i += 1;
            }
            "--shaderlib" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--shaderlib requires a path to a Three.js ShaderLib/*.glsl.js file",
                    )));
                };
                if val.starts_with("--") {
                    return Err(CliError::Usage(format!(
                        "--shaderlib requires a file path, got flag '{val}'"
                    )));
                }
                if shaderlib_path.is_some() {
                    return Err(CliError::Usage(String::from(
                        "--shaderlib may only be specified once",
                    )));
                }
                shaderlib_path = Some(val.clone());
                i += 2;
            }
            "--name" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from("--name requires a label")));
                };
                program_name_override = Some(val.clone());
                i += 2;
            }
            "--chunks-dir" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--chunks-dir requires a directory path",
                    )));
                };
                chunks_dir = Some(val.clone());
                i += 2;
            }
            "--convention" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--convention requires webgl|webgpu|neutral",
                    )));
                };
                conventions = match val.as_str() {
                    "webgl" => CoordinateConventionOptions::webgl_source(),
                    "webgpu" => CoordinateConventionOptions::webgpu_source(),
                    "neutral" => CoordinateConventionOptions::neutral(),
                    other => {
                        return Err(CliError::Usage(format!(
                            "invalid --convention '{other}' (expected webgl|webgpu|neutral)"
                        )));
                    }
                };
                convention_name = val.clone();
                i += 2;
            }
            "--projection-adjusted" => {
                projection_adjusted = true;
                i += 1;
            }
            "--srgb" => {
                opts.output_srgb = true;
                i += 1;
            }
            "--raw" => {
                opts.is_raw_shader = true;
                i += 1;
            }
            "--glsl3" => {
                opts.glsl_version = GlslVersion::Glsl3;
                i += 1;
            }
            "--define" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--define requires KEY or KEY=VALUE",
                    )));
                };
                if let Some((k, v)) = val.split_once('=') {
                    if k.trim().is_empty() {
                        return Err(CliError::Usage(format!("invalid --define '{val}'")));
                    }
                    opts.defines.insert(k.trim().to_string(), v.to_string());
                } else {
                    if val.trim().is_empty() {
                        return Err(CliError::Usage(String::from(
                            "--define key cannot be empty",
                        )));
                    }
                    opts.defines.insert(val.trim().to_string(), String::new());
                }
                i += 2;
            }
            "--sun-lights" => {
                opts.light_nums.num_sun_lights = parse_u32_flag(args, i, "--sun-lights")?;
                i += 2;
            }
            "--sun-light-shadows" => {
                opts.light_nums.num_sun_light_shadows =
                    parse_u32_flag(args, i, "--sun-light-shadows")?;
                i += 2;
            }
            "--dir-lights" => {
                opts.light_nums.num_dir_lights = parse_u32_flag(args, i, "--dir-lights")?;
                i += 2;
            }
            "--dir-light-shadows" => {
                opts.light_nums.num_dir_light_shadows =
                    parse_u32_flag(args, i, "--dir-light-shadows")?;
                i += 2;
            }
            "--point-lights" => {
                opts.light_nums.num_point_lights = parse_u32_flag(args, i, "--point-lights")?;
                i += 2;
            }
            "--point-light-shadows" => {
                opts.light_nums.num_point_light_shadows =
                    parse_u32_flag(args, i, "--point-light-shadows")?;
                i += 2;
            }
            "--spot-lights" => {
                opts.light_nums.num_spot_lights = parse_u32_flag(args, i, "--spot-lights")?;
                i += 2;
            }
            "--spot-light-shadows" => {
                let n = parse_u32_flag(args, i, "--spot-light-shadows")?;
                opts.light_nums.num_spot_light_shadows = n;
                opts.light_nums.num_spot_light_coords =
                    opts.light_nums.num_spot_light_coords.max(n);
                i += 2;
            }
            "--rect-area-lights" => {
                opts.light_nums.num_rect_area_lights =
                    parse_u32_flag(args, i, "--rect-area-lights")?;
                i += 2;
            }
            "--hemi-lights" => {
                opts.light_nums.num_hemi_lights = parse_u32_flag(args, i, "--hemi-lights")?;
                i += 2;
            }
            "--clipping-planes" => {
                let n = parse_u32_flag(args, i, "--clipping-planes")?;
                opts.clipping_nums.num_clipping_planes = n;
                opts.clipping_nums.union_clipping_planes = n;
                i += 2;
            }
            "--emit-wgsl" => {
                emit_wgsl = true;
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::Usage(format!("unknown flag '{other}'")));
            }
            positional => {
                positionals.push(positional.to_string());
                i += 1;
            }
        }
    }
    let (source_pair, default_name) = match (shaderlib_path, positionals.as_slice()) {
        (Some(lib_path), []) => {
            let stem = Path::new(&lib_path)
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_suffix(".glsl.js"))
                .or_else(|| Path::new(&lib_path).file_stem().and_then(|s| s.to_str()))
                .unwrap_or("shaderlib")
                .to_string();
            (Err(lib_path), stem)
        }
        (Some(_), _) => {
            return Err(CliError::Usage(String::from(
                "--shaderlib cannot be combined with positional <vert.glsl> <frag.glsl> paths",
            )));
        }
        (None, [vert_path, frag_path]) => {
            let stem = Path::new(vert_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("essl_program")
                .to_string();
            (Ok((vert_path.clone(), frag_path.clone())), stem)
        }
        (None, _) => return Err(CliError::Usage(String::from(USAGE))),
    };
    let program_name = program_name_override.unwrap_or(default_name);
    if opts.is_raw_shader && opts.output_srgb {
        return Err(CliError::Usage(String::from(
            "--srgb cannot be combined with --raw (raw shaders omit Three.js linearToOutputTexel prefix)",
        )));
    }
    conventions.projection_already_adjusted = projection_adjusted;
    if !opts.is_raw_shader {
        opts.include_colorspace_helpers = true;
    }

    let (vert_src, frag_src) = match source_pair {
        Ok((ref vert_path, ref frag_path)) => {
            let v = fs::read_to_string(vert_path).map_err(|e| {
                CliError::ShaderFailed(format!("failed to read '{vert_path}': {e}"))
            })?;
            let f = fs::read_to_string(frag_path).map_err(|e| {
                CliError::ShaderFailed(format!("failed to read '{frag_path}': {e}"))
            })?;
            (v, f)
        }
        Err(ref lib_path) => {
            let raw = fs::read_to_string(lib_path)
                .map_err(|e| CliError::ShaderFailed(format!("failed to read '{lib_path}': {e}")))?;
            let v = extract_js_glsl_template(&raw, Some("vertex")).ok_or_else(|| {
                CliError::ShaderFailed(format!(
                    "failed to extract `export const vertex` from '{lib_path}'"
                ))
            })?;
            let f = extract_js_glsl_template(&raw, Some("fragment")).ok_or_else(|| {
                CliError::ShaderFailed(format!(
                    "failed to extract `export const fragment` from '{lib_path}'"
                ))
            })?;
            (v, f)
        }
    };
    let chunks = match chunks_dir {
        Some(ref dir) => load_shader_chunks_dir(Path::new(dir))?,
        None => ChunkTable::new(),
    };
    let compiled = compile_essl_program_with_conventions(
        &program_name,
        &vert_src,
        &frag_src,
        &chunks,
        &opts,
        &conventions,
        &DeviceLimits::default_webgpu_limits(),
    )
    .map_err(|err| CliError::ShaderFailed(format!("{err}")))?;

    let payload = CompileEsslOutput {
        program: program_name,
        convention: convention_name,
        vertex: CompiledStageOutput::from_stage(compiled.vertex, emit_wgsl),
        fragment: CompiledStageOutput::from_stage(compiled.fragment, emit_wgsl),
        link: compiled.link,
    };
    serde_json::to_string_pretty(&payload)
        .map_err(|e| CliError::ShaderFailed(format!("serialization error: {e}")))
}

fn run_lower_toon(args: &[String]) -> Result<String, CliError> {
    let mut variant = String::from("regular");
    let mut dir_lights: Option<u32> = None;
    let mut output_srgb = true;
    let mut double_sided = true;
    let mut custom_nodes: Vec<String> = Vec::new();
    let mut emit_wgsl = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--variant" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--variant requires regular|instanced|instanced-color|gradient-map",
                    )));
                };
                variant = val.clone();
                i += 2;
            }
            "--dir-lights" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--dir-lights requires an integer 0..=4",
                    )));
                };
                let n = val
                    .parse::<u32>()
                    .map_err(|_| CliError::Usage(format!("invalid --dir-lights '{val}'")))?;
                if n > 4 {
                    return Err(CliError::Usage(format!(
                        "--dir-lights must be in 0..=4 (got {n})"
                    )));
                }
                dir_lights = Some(n);
                i += 2;
            }
            "--linear" => {
                output_srgb = false;
                i += 1;
            }
            "--single-sided" => {
                double_sided = false;
                i += 1;
            }
            "--custom-node" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliError::Usage(String::from(
                        "--custom-node requires a node class name",
                    )));
                };
                if val.trim().is_empty() {
                    return Err(CliError::Usage(String::from(
                        "--custom-node cannot be empty",
                    )));
                }
                custom_nodes.push(val.trim().to_string());
                i += 2;
            }
            "--emit-wgsl" => {
                emit_wgsl = true;
                i += 1;
            }
            other => return Err(CliError::Usage(format!("unknown flag '{other}'"))),
        }
    }

    let mut spec = match variant.as_str() {
        "regular" => ToonGraphSpec::h1_regular(),
        "instanced" => ToonGraphSpec::h1_instanced(false),
        "instanced-color" => ToonGraphSpec::h1_instanced(true),
        "gradient-map" => ToonGraphSpec::h1_with_gradient_map(),
        other => {
            return Err(CliError::Usage(format!(
                "invalid --variant '{other}' (expected regular|instanced|instanced-color|gradient-map)"
            )));
        }
    };
    if let Some(n) = dir_lights {
        spec.num_dir_lights = n;
    }
    spec.output_srgb = output_srgb;
    spec.double_sided = double_sided;
    if !output_srgb {
        spec.nodes
            .retain(|n| !matches!(n, ToonNodeKind::LinearToSrgbOutput));
    }
    if !double_sided {
        spec.nodes
            .retain(|n| !matches!(n, ToonNodeKind::DoubleSideNormalFlip));
    }
    for cls in custom_nodes {
        spec.nodes.push(ToonNodeKind::CustomOrUnsupported {
            node_class: cls,
            reason: String::from(
                "outside H1 static toon slice (routed to retained upstream WGSLNodeBuilder)",
            ),
        });
    }

    let lowered = lower_mesh_toon_node_graph(&spec, &DeviceLimits::default_webgpu_limits())
        .map_err(|e| CliError::ShaderFailed(format!("{e:?}")))?;
    let wgsl_bytes = lowered.wgsl.as_ref().map_or(0, String::len);
    let payload = LowerToonOutput {
        label: lowered.label,
        fully_translated: lowered.fully_translated,
        translated_count: lowered.translated_count,
        fallback_count: lowered.fallback_count,
        coverage: lowered.coverage,
        wgsl_bytes,
        wgsl: if emit_wgsl { lowered.wgsl } else { None },
    };
    serde_json::to_string_pretty(&payload)
        .map_err(|e| CliError::ShaderFailed(format!("serialization error: {e}")))
}

fn parse_feature_list(raw: &str) -> Result<MaterialFeatureFlags, CliError> {
    let tokens: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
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
                return Err(CliError::Usage(format!(
                    "unexpected argument '{}'",
                    items[1]
                )));
            }
            Ok(help_text())
        }
        "--version" | "-V" => {
            if items.len() > 1 {
                return Err(CliError::Usage(format!(
                    "unexpected argument '{}'",
                    items[1]
                )));
            }
            Ok(format!("f3d {}", env!("CARGO_PKG_VERSION")))
        }
        "inspect" => {
            let mut preset = None;
            let mut source_args = Vec::new();
            let mut i = 1usize;
            while i < items.len() {
                if items[i] == "--preset" {
                    if preset.is_some() {
                        return Err(CliError::Usage(String::from("duplicate --preset")));
                    }
                    let Some(val) = items.get(i + 1) else {
                        return Err(CliError::Usage(String::from("--preset requires a value")));
                    };
                    preset = Some(VisualPresetMode::parse(val).ok_or_else(|| {
                        CliError::Usage(format!(
                            "invalid preset '{val}' (expected parity|studio|cinematic)"
                        ))
                    })?);
                    i += 2;
                } else {
                    source_args.push(items[i].clone());
                    i += 1;
                }
            }
            let preset = preset.unwrap_or(VisualPresetMode::Parity);
            if !source_args.is_empty() {
                return application::inspect(&source_args, preset);
            }
            let out = InspectOutput {
                upstream_release: PINNED_UPSTREAM_RELEASE,
                upstream_commit: PINNED_UPSTREAM_COMMIT,
                visual_preset: preset.as_str(),
                is_parity: preset.is_parity(),
                allow_parity_benchmark_claim: false,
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
                        return Err(CliError::Usage(String::from(
                            "--features requires a comma list",
                        )));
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
                return Err(CliError::Usage(String::from(
                    "usage: f3d inspect-glb <path.glb>",
                )));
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
        "compile-essl" => run_compile_essl(&items[1..]),
        "lower-toon" => run_lower_toon(&items[1..]),
        "inspect-graph" => run_inspect_graph(&items[1..]),
        "check-closure" => run_check_closure(&items[1..]),
        "pack-standalone" => run_pack_standalone(&items[1..]),
        "build" => application::build(&items[1..]),
        "explain" => application::explain(&items[1..]),
        "verify" => run_verify(&items[1..]),
        "verify-upstream" => run_verify_upstream(&items[1..]),
        "verify-cache" => run_verify_cache(&items[1..]),
        "bench" => {
            if items.get(1).map(String::as_str) != Some("analyze") {
                return Err(CliError::Usage(String::from(
                    "usage: f3d bench analyze <dataset.json> --batch <label> [--protocol <protocol.json>] [--format json|markdown] [--bootstrap N] [--seed U64]",
                )));
            }
            let Some(path) = items.get(2) else {
                return Err(CliError::Usage(String::from(
                    "f3d bench analyze requires a dataset JSON path",
                )));
            };
            let mut batch: Option<String> = None;
            let mut protocol_path: Option<String> = None;
            let mut format = String::from("json");
            let mut bootstrap = DEFAULT_BOOTSTRAP_SAMPLES;
            let mut seed = DEFAULT_BOOTSTRAP_SEED;
            let mut i = 3usize;
            while i < items.len() {
                match items[i].as_str() {
                    "--batch" => {
                        let Some(val) = items.get(i + 1) else {
                            return Err(CliError::Usage(String::from("--batch requires a label")));
                        };
                        batch = Some(val.clone());
                        i += 2;
                    }
                    "--protocol" => {
                        let Some(val) = items.get(i + 1) else {
                            return Err(CliError::Usage(String::from(
                                "--protocol requires a JSON path",
                            )));
                        };
                        protocol_path = Some(val.clone());
                        i += 2;
                    }
                    "--format" => {
                        let Some(val) = items.get(i + 1) else {
                            return Err(CliError::Usage(String::from(
                                "--format requires json|markdown",
                            )));
                        };
                        if val != "json" && val != "markdown" {
                            return Err(CliError::Usage(format!(
                                "invalid --format '{val}' (expected json|markdown)"
                            )));
                        }
                        format = val.clone();
                        i += 2;
                    }
                    "--bootstrap" => {
                        let Some(val) = items.get(i + 1) else {
                            return Err(CliError::Usage(String::from(
                                "--bootstrap requires an integer >= 100",
                            )));
                        };
                        bootstrap = val
                            .parse::<usize>()
                            .map_err(|_| CliError::Usage(format!("invalid --bootstrap '{val}'")))?;
                        i += 2;
                    }
                    "--seed" => {
                        let Some(val) = items.get(i + 1) else {
                            return Err(CliError::Usage(String::from(
                                "--seed requires a u64 integer",
                            )));
                        };
                        seed = val
                            .parse::<u64>()
                            .map_err(|_| CliError::Usage(format!("invalid --seed '{val}'")))?;
                        i += 2;
                    }
                    other => return Err(CliError::Usage(format!("unknown flag '{other}'"))),
                }
            }
            let Some(batch_label) = batch else {
                return Err(CliError::Usage(String::from(
                    "f3d bench analyze requires explicit --batch <label> (never mix tuning and scored batches)",
                )));
            };
            let raw = fs::read_to_string(path)
                .map_err(|e| CliError::BenchFailed(format!("failed to read '{path}': {e}")))?;
            let dataset: PairedBenchDataset = serde_json::from_str(&raw).map_err(|e| {
                CliError::BenchFailed(format!("invalid dataset JSON '{path}': {e}"))
            })?;
            let protocol_reason = if let Some(proto_path) = protocol_path {
                validate_protocol_for_batch(&proto_path, &dataset)?;
                "Frozen protocol v1 has nine unset artifact and memory budgets"
            } else {
                "No frozen protocol supplied"
            };
            let mut report = analyze_paired_dataset(&dataset, &batch_label, bootstrap, seed)
                .map_err(|e| CliError::BenchFailed(format!("{e}")))?;
            report.score_blockers.insert(0, protocol_reason.into());
            if format == "markdown" {
                Ok(render_markdown_report(&report))
            } else {
                serde_json::to_string_pretty(&report)
                    .map_err(|e| CliError::BenchFailed(format!("serialization error: {e}")))
            }
        }
        other => Err(CliError::Usage(format!("unknown command '{other}'"))),
    }
}

/// V1 permits diagnostics only. Pin the entire frozen value, including its
/// u64 seed, instead of accepting a schema string and caller-selected gates.
fn validate_protocol_for_batch(proto_path: &str, ds: &PairedBenchDataset) -> Result<(), CliError> {
    let raw = fs::read_to_string(proto_path).map_err(|e| {
        CliError::BenchFailed(format!("failed to read --protocol '{proto_path}': {e}"))
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        CliError::BenchFailed(format!("invalid --protocol JSON '{proto_path}': {e}"))
    })?;
    let frozen: serde_json::Value =
        serde_json::from_str(include_str!("../../../benchmarks/protocol-v1.json"))
            .map_err(|e| CliError::BenchFailed(format!("invalid embedded protocol v1: {e}")))?;
    if val != frozen {
        return Err(CliError::BenchFailed(format!(
            "protocol '{proto_path}' differs from frozen f3d-performance-protocol-v1"
        )));
    }
    // Historical reference-only fixtures predate the diagnostic flag.
    let legacy_reference = ds.batch_label == "dry-run-ref-vs-ref"
        && ds.cells.iter().all(|cell| {
            cell.reference_config.route == "reference-r0"
                && matches!(
                    cell.candidate_config.route.as_str(),
                    "reference-r0" | "reference-r0-dry-run"
                )
        });
    if !ds.diagnostic && !legacy_reference {
        return Err(CliError::BenchFailed(format!(
            "refusing scored batch '{}' against protocol '{proto_path}': unset artifact budgets in v1. Use diagnostic=true for statistics only",
            ds.batch_label
        )));
    }
    Ok(())
}

fn help_text() -> String {
    String::from(
        "f3d - FrankenThreeD CLI\n\
         \n\
         USAGE:\n\
           f3d build <entry> --out <destination> [--compat full] [--standalone | --deployment networked|networked-html] [--document-root <dir>] [--target browser|node] [--profile <run.json>] [--specialize-numeric [--max-memory-pages <n>]] [--route-webgpu-renderer] [--route-webgl-renderer] [--visual-preset parity|studio|cinematic] [--specialize-rust-core [--rust-wasm-pkg <dir>]] [--require-accelerated-webgpu] [--format text|json]\n\
             numeric options: [--specialize-library-all] [--marching-cubes-kernels <list>]\n\
             studio and cinematic options: [--render-scale 0.5..1] [--dof-focus <m> [--dof-fstop 0.7..32]] [--visual-staging none|shadows|full|ground] [--agx-look none|medium-high|punchy] [--visual-idle-refine auto|off] [--visual-shader-f16 auto|off] [--visual-hiz-cull auto|off] [--visual-motion-blur on|off|<scale>] [--visual-adaptive-governor] [--sky-backdrop (cinematic)]\n\
           f3d serve <directory-or-html> [--document-root <dir>] [--port 8080] [--isolate] [--csp] [--format text|json]\n\
           f3d inspect [--preset parity|studio|cinematic]\n\
           f3d inspect <entry> [--document-root <dir>] [--target browser|node] [--preset parity|studio|cinematic] [--format text|json]\n\
           f3d verify-shader [--features lit,pbr,normal-map,tangent,instancing,...]\n\
           f3d compile-essl (<vert.glsl> <frag.glsl> | --shaderlib <lib.glsl.js>) [--name <label>] [--chunks-dir <dir>] [--convention webgl|webgpu|neutral] [--projection-adjusted] [--srgb] [--raw] [--glsl3] [--define K[=V]] [--sun-lights N] [--sun-light-shadows N] [--dir-lights N] [--dir-light-shadows N] [--point-lights N] [--point-light-shadows N] [--spot-lights N] [--spot-light-shadows N] [--rect-area-lights N] [--hemi-lights N] [--clipping-planes N] [--emit-wgsl]\n\
           f3d lower-toon [--variant regular|instanced|instanced-color|gradient-map] [--dir-lights 0..=4] [--linear] [--single-sided] [--custom-node <Class>] [--emit-wgsl]\n\
           f3d inspect-glb <path.glb>\n\
           f3d check-closure <closure.json> [--format json|text]\n\
           f3d pack-standalone <pack.json> --out <out.html> [--closure <closure.json>] [--report <report.json>]\n\
           f3d inspect-graph <bundle.json> [--preset parity|studio|cinematic] [--codegen] [--format json|text]\n\
           f3d explain <report.f3d-report.json> [--format text|json]\n\
           f3d verify <dataset.json> --unscored [--lane functional|forced-new-backend|exact] [--format json|jsonl|text] [--out-dir <dir>] (checkpoint comparison only)\n\
           f3d verify-upstream --manifest <manifest.json> [--inputs <inputs.json>] [--format json|text] [--out <report.json>]\n\
           f3d verify-cache [--out <evidence.json>] [--format json|text]\n\
           f3d conformance\n\
           f3d bench analyze <dataset.json> --batch <label> [--protocol <protocol.json>] [--format json|markdown] [--bootstrap N] [--seed U64]\n",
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
        assert!(parity.contains("\"allow_parity_benchmark_claim\": false"));

        let cinematic = run_cli(["inspect", "--preset", "cinematic"]).expect("cinematic inspect");
        assert!(cinematic.contains("\"is_parity\": false"));
        assert!(cinematic.contains("\"allow_parity_benchmark_claim\": false"));
    }

    #[test]
    fn cli_verify_shader_and_conformance_succeed() {
        let shader = run_cli([
            "verify-shader",
            "--features",
            "lit,pbr,normal-map,tangent,vertex-colors,instancing,specular-aa,uv1",
        ])
        .expect("shader verifies");
        assert!(shader.contains("F3D_INSTANCING"));
        assert!(shader.contains("F3D_SPECULAR_AA_KAPLANYAN"));

        // Unimplemented template feature fails closed rather than silently dropping shading code.
        let unsupported = run_cli(["verify-shader", "--features", "lit,shadow-pcss"])
            .expect_err("unimplemented feature must fail closed");
        assert!(matches!(unsupported, CliError::ShaderFailed(_)));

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

    #[test]
    fn cli_bench_analyze_outputs_json_and_markdown_and_guards_batch() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("f3d_bench_test_{}.json", std::process::id()));
        let sample = r#"{
            "batch_label": "diag-v1",
            "stratum": "m5-macbook-chrome",
            "required_cells": ["H2"],
            "diagnostic": true,
            "cells": [{
                "cell_id": "H2",
                "reference_config": {
                    "width": 192, "height": 144, "dpr_x100": 100, "max_in_flight": 2,
                    "upstream_commit": "148ef33ecb6d2502ff796d4554abd1549c95d519",
                    "example_blob": "c969d0b5ca1e0aa57eed7f0a5fee7b1d01378a1c",
                    "browser": "Chrome/158.0.8127.108", "visual_preset": "parity",
                    "is_fallback_adapter": false, "route": "webgl2"
                },
                "candidate_config": {
                    "width": 192, "height": 144, "dpr_x100": 100, "max_in_flight": 2,
                    "upstream_commit": "148ef33ecb6d2502ff796d4554abd1549c95d519",
                    "example_blob": "c969d0b5ca1e0aa57eed7f0a5fee7b1d01378a1c",
                    "browser": "Chrome/158.0.8127.108", "visual_preset": "parity",
                    "is_fallback_adapter": false, "route": "general-webgpu"
                },
                "blocks": [
                    {"block_index": 0, "order": "ref-first", "warmup_frames": 2, "ref_completed_frames": 60, "ref_elapsed_ms": 200.0, "cand_completed_frames": 60, "cand_elapsed_ms": 80.0},
                    {"block_index": 1, "order": "cand-first", "warmup_frames": 2, "ref_completed_frames": 60, "ref_elapsed_ms": 202.0, "cand_completed_frames": 60, "cand_elapsed_ms": 81.0}
                ]
            }]
        }"#;
        fs::write(&path, sample).expect("write temp bench json");
        let p = path.to_str().unwrap();

        assert!(matches!(
            run_cli(["bench", "analyze", p]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            run_cli(["bench", "analyze", p, "--batch", "scored-v1"]),
            Err(CliError::BenchFailed(_))
        ));
        let json = run_cli([
            "bench",
            "analyze",
            p,
            "--batch",
            "diag-v1",
            "--bootstrap",
            "500",
            "--seed",
            "7",
        ])
        .expect("json analysis ok");
        let parsed: f3d_conformance::BenchAnalysisReport =
            serde_json::from_str(&json).expect("valid report JSON");
        assert_eq!(parsed.cells[0].verdict, f3d_conformance::CellVerdict::Pass);
        assert_eq!(
            parsed.verdict,
            f3d_conformance::StratumVerdict::BelowTarget,
            "tight ~2.5x batch below 3.0x target must report BELOW_TARGET"
        );
        assert!(json.contains("\"metric_event\""));
        assert!(parsed.diagnostic && !parsed.scored_eligible);
        assert!(json.contains("\"statistical_verdict\""));
        let md = run_cli([
            "bench",
            "analyze",
            p,
            "--batch",
            "diag-v1",
            "--format",
            "markdown",
            "--bootstrap",
            "500",
        ])
        .expect("markdown analysis ok");
        assert!(md.contains("# Paired Benchmark Analysis") && md.contains("`BELOW_TARGET`"));
        assert!(md.contains("Diagnostic only") && md.contains("Median 95% CI"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn cli_bench_analyze_real_h2_metal3_evidence() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence/03.8/h2_metal3_diagnostic_input.json");
        assert!(
            fixture.exists(),
            "missing H2 diagnostic fixture at {}",
            fixture.display()
        );
        let p = fixture.to_str().unwrap();
        let json = run_cli([
            "bench",
            "analyze",
            p,
            "--batch",
            "diagnostic-h2-metal3-2026-12-08",
            "--format",
            "json",
        ])
        .expect("real H2 Metal-3 JSON analysis");
        let parsed: f3d_conformance::BenchAnalysisReport =
            serde_json::from_str(&json).expect("valid report JSON");
        assert!(parsed.diagnostic);
        assert_eq!(parsed.required_cell_count, 1);
        assert_eq!(parsed.failed_cell_count, 0);
        assert_eq!(parsed.verdict, f3d_conformance::StratumVerdict::BelowTarget);
        let c = &parsed.cells[0];
        assert_eq!(c.block_count, 5);
        assert!(
            !c.order_balanced,
            "all-ref-first diagnostic blocks must report unbalanced order"
        );
        assert!(c.geomean_ratio.unwrap() > 0.9 && c.geomean_ratio.unwrap() < 1.1);
        let md = run_cli([
            "bench",
            "analyze",
            p,
            "--batch",
            "diagnostic-h2-metal3-2026-12-08",
            "--format",
            "markdown",
        ])
        .expect("real H2 Metal-3 markdown analysis");
        assert!(md.contains("`H2`"));
        println!("BEGIN_H2_JSON\n{json}\nEND_H2_JSON");
        println!("BEGIN_H2_MD\n{md}\nEND_H2_MD");
    }

    #[test]
    fn cli_compile_essl_translates_with_r186_chunks_and_maps_errors() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let vpath = dir.join(format!("f3d_essl_test_{pid}.vert.glsl"));
        let fpath = dir.join(format!("f3d_essl_test_{pid}.frag.glsl"));
        let chunks_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../upstream/three.js/src/renderers/shaders/ShaderChunk");
        assert!(chunks_dir.is_dir(), "missing pinned ShaderChunk directory");

        fs::write(
            &vpath,
            "#include <common>\nvarying vec2 vUv;\nvoid main() {\n  vUv = uv;\n  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);\n}\n",
        )
        .expect("write vert");
        fs::write(
            &fpath,
            "uniform vec3 diffuse;\nuniform float opacity;\nvarying vec2 vUv;\nvoid main() {\n  gl_FragColor = linearToOutputTexel(vec4(diffuse * vec3(vUv, 1.0), opacity));\n}\n",
        )
        .expect("write frag");

        let out = run_cli([
            "compile-essl",
            vpath.to_str().unwrap(),
            fpath.to_str().unwrap(),
            "--name",
            "cli_smoke",
            "--chunks-dir",
            chunks_dir.to_str().unwrap(),
            "--convention",
            "webgl",
            "--srgb",
            "--emit-wgsl",
        ])
        .expect("compile-essl should succeed");
        assert!(out.contains("\"program\": \"cli_smoke\""));
        assert!(out.contains("\"convention\": \"webgl\""));
        assert!(out.contains("\"common\""));
        assert!(out.contains("clip-depth-z-remap"));
        assert!(out.contains("@vertex"));
        assert!(out.contains("@fragment"));

        // Missing chunk fails with structured provenance error.
        fs::write(
            &fpath,
            "#include <no_such_chunk_xyz>\nvoid main(){ gl_FragColor = vec4(1.0); }\n",
        )
        .expect("write bad frag");
        let err = run_cli([
            "compile-essl",
            vpath.to_str().unwrap(),
            fpath.to_str().unwrap(),
            "--chunks-dir",
            chunks_dir.to_str().unwrap(),
        ])
        .expect_err("unknown chunk must fail");
        assert!(
            matches!(&err, CliError::ShaderFailed(msg) if msg.contains("no_such_chunk_xyz")),
            "unexpected error: {err}"
        );
        // Combining --raw and --srgb must fail closed rather than silently ignoring --srgb.
        let conflict = run_cli([
            "compile-essl",
            vpath.to_str().unwrap(),
            fpath.to_str().unwrap(),
            "--raw",
            "--srgb",
        ])
        .expect_err("--raw --srgb must be rejected");
        assert!(matches!(conflict, CliError::Usage(_)));

        // Direct --shaderlib mode works in any flag position (not only argv[0]).
        let phong_lib = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../upstream/three.js/src/renderers/shaders/ShaderLib/meshphong.glsl.js");
        let phong_out = run_cli([
            "compile-essl",
            "--chunks-dir",
            chunks_dir.to_str().unwrap(),
            "--shaderlib",
            phong_lib.to_str().unwrap(),
            "--dir-lights",
            "1",
            "--dir-light-shadows",
            "1",
            "--spot-lights",
            "1",
            "--spot-light-shadows",
            "1",
            "--define",
            "USE_SHADOWMAP",
            "--srgb",
        ])
        .expect("compile-essl --shaderlib meshphong + dir & spot shadowmaps");
        assert!(phong_out.contains("\"program\": \"meshphong\""));
        assert!(phong_out.contains("scalarize-sampler-array"));
        assert!(phong_out.contains("directionalShadowMap[0]"));
        assert!(phong_out.contains("spotShadowMap[0]"));
        // Reject mixing --shaderlib with positional paths and flag-like --shaderlib arg.
        assert!(matches!(
            run_cli([
                "compile-essl",
                vpath.to_str().unwrap(),
                fpath.to_str().unwrap(),
                "--shaderlib",
                phong_lib.to_str().unwrap(),
            ]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            run_cli(["compile-essl", "--shaderlib", "--srgb"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            run_cli(["compile-essl", "-z", vpath.to_str().unwrap()]),
            Err(CliError::Usage(_))
        ));
        let _ = fs::remove_file(&vpath);
        let _ = fs::remove_file(&fpath);
    }

    #[test]
    fn cli_lower_toon_emits_wgsl_and_discloses_custom_node_fallback() {
        let ok = run_cli([
            "lower-toon",
            "--variant",
            "instanced-color",
            "--dir-lights",
            "2",
            "--emit-wgsl",
        ])
        .expect("lower-toon instanced-color");
        assert!(ok.contains("\"fully_translated\": true"));
        assert!(ok.contains("\"fallback_count\": 0"));
        assert!(ok.contains("array<DirLight, 2>"));
        assert!(ok.contains("v_instance_color"));

        let fallback = run_cli([
            "lower-toon",
            "--variant",
            "regular",
            "--custom-node",
            "BumpMapNode",
            "--emit-wgsl",
        ])
        .expect("fallback record");
        assert!(fallback.contains("\"fully_translated\": false"));
        assert!(fallback.contains("\"fallback_count\": 1"));
        assert!(fallback.contains("\"wgsl_bytes\": 0"));
        assert!(fallback.contains("BumpMapNode"));
        assert!(!fallback.contains("\"wgsl\":"));

        let bad = run_cli(["lower-toon", "--dir-lights", "9"]).expect_err("out of range");
        assert!(matches!(bad, CliError::Usage(_)));
    }

    #[test]
    fn cli_bench_refuses_scored_batch_with_unset_protocol_budgets() {
        let proto = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/protocol-v1.json");
        let ds_path = std::env::temp_dir().join("f3d_cli_protocol_dry_run.json");
        let dataset = serde_json::json!({
            "schema_version": 1,
            "batch_label": "scored-2026",
            "stratum": "macos-apple-m5-ultra-chrome",
            "required_cells": ["H1"],
            "cells": [{
                "cell_id": "H1",
                "workload": "webgpu_performance_renderbundle",
                "is_control": false,
                "reference_config": {
                    "width": 640, "height": 480, "dpr_x100": 100, "max_in_flight": 2,
                    "upstream_commit": PINNED_UPSTREAM_COMMIT,
                    "example_blob": "b1257ed85305bc810e2b64f1a4390671b5fedc6a",
                    "browser": "chrome-159", "visual_preset": "parity",
                    "is_fallback_adapter": false, "route": "r0"
                },
                "candidate_config": {
                    "width": 640, "height": 480, "dpr_x100": 100, "max_in_flight": 2,
                    "upstream_commit": PINNED_UPSTREAM_COMMIT,
                    "example_blob": "b1257ed85305bc810e2b64f1a4390671b5fedc6a",
                    "browser": "chrome-159", "visual_preset": "parity",
                    "is_fallback_adapter": false, "route": "cand"
                },
                "blocks": [
                    {"block_index": 0, "order": "ref-first", "warmup_frames": 60, "ref_completed_frames": 240, "ref_elapsed_ms": 4000.0, "cand_completed_frames": 240, "cand_elapsed_ms": 4000.0, "cand_failed": false},
                    {"block_index": 1, "order": "cand-first", "warmup_frames": 60, "ref_completed_frames": 240, "ref_elapsed_ms": 4000.0, "cand_completed_frames": 240, "cand_elapsed_ms": 4000.0, "cand_failed": false}
                ]
            }]
        });
        fs::write(&ds_path, serde_json::to_string(&dataset).unwrap()).unwrap();
        let err = run_cli([
            "bench",
            "analyze",
            ds_path.to_str().unwrap(),
            "--batch",
            "scored-2026",
            "--protocol",
            proto.to_str().unwrap(),
        ])
        .expect_err("scored batch against unset v1.1 budgets must be refused");
        assert!(
            matches!(&err, CliError::BenchFailed(msg) if msg.contains("refusing scored batch") && msg.contains("unset artifact budgets")),
            "unexpected error: {err}"
        );
        let mut false_dry_run: PairedBenchDataset = serde_json::from_value(dataset).unwrap();
        false_dry_run.batch_label = "dry-run-not-a-reference".into();
        assert!(validate_protocol_for_batch(proto.to_str().unwrap(), &false_dry_run).is_err());
        false_dry_run.diagnostic = true;
        assert!(validate_protocol_for_batch(proto.to_str().unwrap(), &false_dry_run).is_ok());
        assert!(validate_protocol_for_batch(ds_path.to_str().unwrap(), &false_dry_run).is_err());
        let _ = fs::remove_file(&ds_path);
    }

    #[test]
    fn cli_bench_ref_vs_ref_dry_run_intervals_contain_one() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let proto = root.join("benchmarks/protocol-v1.json");
        let sel_path = root.join("benchmarks/references/selection-v1.json");
        let sel: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&sel_path).unwrap()).unwrap();
        let mut required_cells = Vec::new();
        let mut cells = Vec::new();
        for (id, entry) in sel["cases"].as_object().unwrap() {
            required_cells.push(id.clone());
            let r0 = entry["published_configurations"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["tier"] == "R0")
                .unwrap();
            let fps: Vec<f64> = r0["block_fps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let mut blocks = Vec::new();
            for i in 0..6usize {
                let f_ref = fps[i % fps.len()];
                let f_cand = fps[(i + 1) % fps.len()];
                blocks.push(serde_json::json!({
                    "block_index": i,
                    "order": if i % 2 == 0 { "ref-first" } else { "cand-first" },
                    "warmup_frames": 60,
                    "ref_completed_frames": 240,
                    "ref_elapsed_ms": 240_000.0 / f_ref,
                    "cand_completed_frames": 240,
                    "cand_elapsed_ms": 240_000.0 / f_cand,
                    "cand_failed": false
                }));
            }
            let cfg = serde_json::json!({
                "width": 640, "height": 480, "dpr_x100": 100, "max_in_flight": 2,
                "upstream_commit": PINNED_UPSTREAM_COMMIT,
                "example_blob": r0["sha1"].as_str().unwrap(),
                "browser": "chrome-159-m5-ultra", "visual_preset": "parity",
                "is_fallback_adapter": false, "route": "reference-r0"
            });
            cells.push(serde_json::json!({
                "cell_id": id,
                "workload": entry["name"].as_str().unwrap(),
                "is_control": false,
                "reference_config": cfg,
                "candidate_config": cfg,
                "blocks": blocks
            }));
        }
        let ds_path = std::env::temp_dir().join("f3d_cli_ref_vs_ref_dry_run.json");
        let ds = serde_json::json!({
            "schema_version": 1,
            "batch_label": "dry-run-ref-vs-ref",
            "stratum": "macos-apple-m5-ultra-chrome",
            "required_cells": required_cells,
            "cells": cells
        });
        fs::write(&ds_path, serde_json::to_string(&ds).unwrap()).unwrap();
        let out = run_cli([
            "bench",
            "analyze",
            ds_path.to_str().unwrap(),
            "--batch",
            "dry-run-ref-vs-ref",
            "--protocol",
            proto.to_str().unwrap(),
        ])
        .expect("dry-run ref-vs-ref must succeed");
        let _ = fs::remove_file(&ds_path);
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        let gm = &parsed["stratum_geomean"];
        assert_eq!(parsed["diagnostic"], true);
        assert_eq!(parsed["scored_eligible"], false);
        let gm_lo = gm["ci_low"].as_f64().unwrap();
        let gm_hi = gm["ci_high"].as_f64().unwrap();
        assert!(
            gm_lo <= 1.0 && gm_hi >= 1.0,
            "stratum geomean 95% CI [{gm_lo}, {gm_hi}] must contain 1.0"
        );
        for cell in parsed["cells"].as_array().unwrap() {
            let lo = cell["ci_low"].as_f64().unwrap();
            let hi = cell["ci_high"].as_f64().unwrap();
            assert!(
                lo <= 1.0 && hi >= 1.0,
                "cell {} 95% CI [{lo}, {hi}] must contain 1.0",
                cell["cell_id"]
            );
        }
        println!("F3D_DRY_RUN_JSON_BEGIN\n{out}\nF3D_DRY_RUN_JSON_END");
    }

    #[test]
    fn cli_inspect_graph_and_explain_analyze_real_h1_and_h2_04_1_bundles() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let h1 = root.join("tests/fixtures/compiler/h1_bundle_04_1.json");
        let h2 = root.join("tests/fixtures/compiler/h2_bundle_04_1.json");

        let h1_json =
            run_cli(["inspect-graph", h1.to_str().unwrap()]).expect("inspect-graph H1 JSON");
        let h1_val: serde_json::Value = serde_json::from_str(&h1_json).expect("valid H1 JSON");
        assert_eq!(h1_val["header"]["ir_summary"]["module_count"], 44);
        assert_eq!(h1_val["header"]["ir_summary"]["dynamic_import_count"], 1);
        assert_eq!(h1_val["header"]["analysis_only"], true);
        assert_eq!(
            h1_val["ownership"]["renderer_sites"][0]["classification"],
            "ExactRequired"
        );
        assert_eq!(
            h1_val["ownership"]["renderer_sites"][0]["route"],
            "ExactBackend"
        );
        assert!(
            h1_val["measurements"].is_null(),
            "measurements must stay null without bench"
        );
        assert_eq!(h1_val["estimates"]["structural_estimate_only"], true);

        let h2_json = run_cli(["inspect-graph", h2.to_str().unwrap(), "--codegen"])
            .expect("inspect-graph H2 JSON with codegen");
        let h2_val: serde_json::Value = serde_json::from_str(&h2_json).expect("valid H2 JSON");
        assert_eq!(h2_val["header"]["ir_summary"]["module_count"], 8);
        assert_eq!(h2_val["header"]["allow_parity_benchmark_claim"], false);
        assert_eq!(h2_val["ownership"]["specialized_webgpu_islands"], 0);
        assert_eq!(h2_val["generated_code"]["islands"], serde_json::json!([]));
        assert_eq!(
            h2_val["ownership"]["renderer_sites"][0]["classification"],
            "NewBackendEligible"
        );
        assert_eq!(
            h2_val["ownership"]["renderer_sites"][0]["route"],
            "GeneralWebGpu"
        );
        assert_eq!(h2_val["generated_code"]["contains_unsafe"], false);
        assert_eq!(
            h2_val["generated_code"]["contains_eval_or_new_function"],
            false
        );

        // Write report to temp file and render through `f3d explain`.
        let rep_path =
            std::env::temp_dir().join(format!("f3d_report_test_{}.json", std::process::id()));
        fs::write(&rep_path, &h2_json).expect("write temp report");
        let explained = run_cli(["explain", rep_path.to_str().unwrap()]).expect("f3d explain ok");
        let _ = fs::remove_file(&rep_path);
        assert!(explained.contains("FrankenThreeD Build Report v1.0.0"));
        assert!(explained.contains("NewBackendEligible"));
        assert!(explained.contains("application.library_kernels.marchingCubes"));
        assert!(explained.contains("NO MEASURED BENCHMARK ATTACHED"));

        let h2_text = run_cli(["inspect-graph", h2.to_str().unwrap(), "--format", "text"])
            .expect("inspect-graph H2 text");
        assert!(h2_text.contains("analysis-only / f3d inspect"));
        assert!(h2_text.contains("NewBackendEligible"));

        assert!(matches!(
            run_cli(["inspect-graph"]),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(run_cli(["explain"]), Err(CliError::Usage(_))));
        assert!(matches!(
            run_cli(["inspect-graph", h2.to_str().unwrap(), "--format", "xml"]),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn cli_verify_enforces_visual_causal_lifecycle_lane_and_unscored_rules() {
        let make_frame = |w: u32, h: u32, r: u8, g: u8, b: u8| -> serde_json::Value {
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for _ in 0..(w * h) {
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
            serde_json::json!({ "width": w, "height": h, "rgba": rgba })
        };

        // 16x16 frame with a 4x4 HUD region at (0,0) excluded; HUD differs completely,
        // non-HUD differs by 2 (within Protocol v1 max_channel_diff=4).
        let exp = make_frame(16, 16, 100, 120, 140);
        let mut obs_rgba = vec![0u8; 16 * 16 * 4];
        for y in 0..16u32 {
            for x in 0..16u32 {
                let idx = ((y * 16 + x) * 4) as usize;
                if x < 4 && y < 4 {
                    obs_rgba[idx..idx + 4].copy_from_slice(&[255, 0, 255, 255]);
                } else {
                    obs_rgba[idx..idx + 4].copy_from_slice(&[102, 120, 139, 255]);
                }
            }
        }
        let obs = serde_json::json!({ "width": 16, "height": 16, "rgba": obs_rgba });

        let ds = serde_json::json!({
            "case_id": "h2-marching-cubes-synthetic",
            "original_ref": "./examples/h2/index.html",
            "candidate_ref": "./dist/h2.html",
            "harness_seed": 42,
            "host_capability": "chrome-159-dawn-metal3",
            "checkpoints": [{
                "checkpoint_id": "cp-frame-60",
                "logical_time_ms": 1000,
                "execution_route": "SpecializedWebGpu",
                "implementation_owner": "NewRust",
                "expected_frame": exp,
                "observed_frame": obs,
                "excluded_regions": [{ "x": 0, "y": 0, "width": 4, "height": 4, "reason": "FPS diagnostic HUD" }],
                "expected_trace": [
                    { "id": "e1", "kind": "control.change", "causal_parents": [], "state_key": "resolution", "state_value": "28" },
                    { "id": "e2", "kind": "render.commit", "causal_parents": ["e1"], "state_key": "drawRange.count", "state_value": "13509" }
                ],
                "observed_trace": [
                    { "id": "e1", "kind": "control.change", "causal_parents": [], "state_key": "resolution", "state_value": "28" },
                    { "id": "e2", "kind": "render.commit", "causal_parents": ["e1"], "state_key": "drawRange.count", "state_value": "13509" }
                ],
                "lifecycle_steps": [
                    { "step_name": "resize", "executed": true, "passed": true, "detail": "ok" },
                    { "step_name": "dispose", "executed": true, "passed": true, "detail": "0 leaks" }
                ]
            }]
        });

        let tmp_dir =
            std::env::temp_dir().join(format!("f3d_verify_cli_test_{}", std::process::id()));
        let ds_path = tmp_dir.join("dataset_pass.json");
        let out_dir = tmp_dir.join("out");
        fs::create_dir_all(&tmp_dir).unwrap();
        fs::write(&ds_path, serde_json::to_string(&ds).unwrap()).unwrap();

        for (lane, route) in [
            ("functional", "RetainedJs"),
            ("forced-new-backend", "GeneralWebGpu"),
            ("exact", "ExactBackend"),
        ] {
            let mut labeled = ds.clone();
            labeled["checkpoints"][0]["execution_route"] = serde_json::json!(route);
            let path = tmp_dir.join(format!("{lane}.json"));
            fs::write(&path, labeled.to_string()).unwrap();
            let Err(CliError::VerifyFailed { failed: 0, report }) =
                run_cli(["verify", path.to_str().unwrap(), "--lane", lane])
            else {
                panic!("a route label cannot prove {lane} execution");
            };
            let diagnostic: serde_json::Value = serde_json::from_str(&report).unwrap();
            assert_eq!(diagnostic["all_checkpoints_matched"], true);
            assert_eq!(diagnostic["production_verified"], false);
        }

        let pass_out = run_cli([
            "verify",
            ds_path.to_str().unwrap(),
            "--unscored",
            "--lane",
            "forced-new-backend",
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .expect("matching supplied checkpoints can be compared");
        let parsed: serde_json::Value = serde_json::from_str(&pass_out).unwrap();
        assert_eq!(parsed["all_checkpoints_matched"], true);
        assert_eq!(parsed["unscored"], true);
        assert_eq!(parsed["production_verified"], false);
        assert_eq!(parsed["events"][0]["production_verified"], false);
        assert_eq!(parsed["events"][0]["visual"]["excluded_pixels"], 16);
        assert!(out_dir.join("events.jsonl").exists());
        assert!(out_dir.join("summary.json").exists());

        // Loosening tolerance without --unscored MUST be refused.
        let refused = run_cli([
            "verify",
            ds_path.to_str().unwrap(),
            "--max-channel-diff",
            "12",
        ]);
        assert!(
            matches!(refused, Err(CliError::VerifyFailed { failed: 0, ref report }) if report.contains("--unscored")),
            "expected unlabeled tolerance refusal, got {refused:?}"
        );

        // Loosening tolerance WITH --unscored succeeds and stamps unscored=true.
        let unscored_out = run_cli([
            "verify",
            ds_path.to_str().unwrap(),
            "--max-channel-diff",
            "12",
            "--unscored",
            "--format",
            "jsonl",
        ])
        .expect("explicit --unscored tolerance override must run");
        let first_line: serde_json::Value =
            serde_json::from_str(unscored_out.lines().next().unwrap()).unwrap();
        assert_eq!(first_line["unscored"], true);

        // Perturbed pixel region (delta=40 at (8,8)) MUST fail non-zero with coordinates.
        let mut ds_pix = ds.clone();
        let arr = ds_pix["checkpoints"][0]["observed_frame"]["rgba"]
            .as_array_mut()
            .unwrap();
        let p_idx = ((8 * 16 + 8) * 4) as usize;
        arr[p_idx] = serde_json::json!(180);
        let pix_path = tmp_dir.join("dataset_pixel_fail.json");
        fs::write(&pix_path, serde_json::to_string(&ds_pix).unwrap()).unwrap();
        let pix_err = run_cli(["verify", pix_path.to_str().unwrap(), "--format", "text"]);
        assert!(
            matches!(pix_err, Err(CliError::VerifyFailed { failed: 1, ref report }) if report.contains("(8, 8)") && report.contains("[visual]")),
            "expected visual failure at (8, 8), got {pix_err:?}"
        );

        // Reordered causal event (e2 before parent e1) MUST fail with causal_order_violation.
        let mut ds_trace = ds.clone();
        ds_trace["checkpoints"][0]["observed_trace"] = serde_json::json!([
            { "id": "e2", "kind": "render.commit", "causal_parents": ["e1"], "state_key": "drawRange.count", "state_value": "13509" },
            { "id": "e1", "kind": "control.change", "causal_parents": [], "state_key": "resolution", "state_value": "28" }
        ]);
        let trace_path = tmp_dir.join("dataset_trace_fail.json");
        fs::write(&trace_path, serde_json::to_string(&ds_trace).unwrap()).unwrap();
        let trace_err = run_cli(["verify", trace_path.to_str().unwrap(), "--format", "text"]);
        assert!(
            matches!(trace_err, Err(CliError::VerifyFailed { failed: 1, ref report }) if report.contains("causal_order_violation")),
            "expected causal order failure, got {trace_err:?}"
        );

        // Skipped lifecycle step MUST fail with dispose:skipped.
        let mut ds_life = ds.clone();
        ds_life["checkpoints"][0]["lifecycle_steps"][1]["executed"] = serde_json::json!(false);
        let life_path = tmp_dir.join("dataset_life_fail.json");
        fs::write(&life_path, serde_json::to_string(&ds_life).unwrap()).unwrap();
        let life_err = run_cli(["verify", life_path.to_str().unwrap(), "--format", "text"]);
        assert!(
            matches!(life_err, Err(CliError::VerifyFailed { failed: 1, ref report }) if report.contains("dispose:skipped")),
            "expected skipped lifecycle failure, got {life_err:?}"
        );

        // Clean up temp test files only inside std::env::temp_dir().
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cli_check_closure_validates_closed_and_refuses_open_packages() {
        let tmp_dir = std::env::temp_dir().join(format!("f3d_cli_closure_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);

        let closed_json = serde_json::json!({
            "manifest_records": [{
                "logical_uri": "models/sponza/Sponza.gltf",
                "content_hash": "1111222233334444",
                "media_type": "model/gltf+json",
                "bytes_len": 1024,
                "license": "MIT",
                "provenance": "local://models/sponza/Sponza.gltf",
                "deps": [],
                "reachable_via": [{ "file": "app/main.js", "line": 4, "column": 1 }]
            }],
            "url_references": [{
                "span": { "file": "app/main.js", "line": 4, "column": 1 },
                "class": { "Literal": "models/sponza/Sponza.gltf?v=1" },
                "is_dynamic_import": false
            }],
            "external_index_locks": [],
            "allowed_roots": ["/dp/app"],
            "file_paths": ["/dp/app/models/sponza/Sponza.gltf"]
        });
        let closed_path = tmp_dir.join("closed.json");
        fs::write(&closed_path, serde_json::to_string(&closed_json).unwrap()).unwrap();
        let ok = run_cli([
            "check-closure",
            closed_path.to_str().unwrap(),
            "--format",
            "text",
        ])
        .expect("closed package must pass");
        assert!(ok.contains("closure=CLOSED"));

        let mut open_json = closed_json;
        open_json["file_paths"] = serde_json::json!(["/dp/app/../../etc/passwd"]);
        open_json["url_references"] = serde_json::json!([{
            "span": { "file": "app/main.js", "line": 42, "column": 7 },
            "class": { "Unresolvable": { "expr": "import(dynUrl)" } },
            "is_dynamic_import": true
        }]);
        let open_path = tmp_dir.join("open.json");
        fs::write(&open_path, serde_json::to_string(&open_json).unwrap()).unwrap();
        let err = run_cli([
            "check-closure",
            open_path.to_str().unwrap(),
            "--format",
            "text",
        ]);
        assert!(
            matches!(err, Err(CliError::AssetFailed(ref msg)) if msg.contains("path_traversal") && msg.contains("app/main.js:42:7")),
            "expected path_traversal and source span failure, got {err:?}"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cli_pack_standalone_and_verify_upstream_work_end_to_end() {
        let tmp_dir = std::env::temp_dir().join(format!("f3d_cli_pack_up_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);

        // 1. f3d pack-standalone with hostile </script> shader payload
        let pack_spec = serde_json::json!({
            "title": "Standalone Test",
            "css": "body { background: #000; }",
            "wgsl_shaders": {
                "hostile.wgsl": "// </script><script>evil()</script><!--\u{2028}-->"
            },
            "wasm_bytes": [0, 97, 115, 109, 1, 0, 0, 0],
            "assets": [],
            "bootstrap_js": "globalThis.__ok = true;",
            "notices": ["MIT"],
            "chunk_raw_bytes": 65536,
            "emit_csp_meta": true,
            "uses_data_url_modules": false,
            "uses_blob_workers": false
        });
        let pack_in = tmp_dir.join("pack.json");
        let pack_out = tmp_dir.join("out.html");
        fs::write(&pack_in, serde_json::to_string(&pack_spec).unwrap()).unwrap();
        let pack_summary = run_cli([
            "pack-standalone",
            pack_in.to_str().unwrap(),
            "--out",
            pack_out.to_str().unwrap(),
        ])
        .expect("pack-standalone succeeds");
        assert!(pack_summary.contains("\"verified_script_elements\": 1"));
        assert!(pack_summary.contains("\"streaming_wasm_compilation_available\": false"));
        let emitted = fs::read_to_string(&pack_out).unwrap();
        assert!(emitted.contains("\\u003c/script\\u003e"));

        // Passing an open --closure MUST refuse standalone packing before writing output:
        let open_closure_path = tmp_dir.join("open_closure.json");
        fs::write(
            &open_closure_path,
            serde_json::to_string(&serde_json::json!({
                "manifest_records": [],
                "url_references": [{
                    "span": { "file": "main.js", "line": 1, "column": 1 },
                    "class": { "Unresolvable": { "expr": "import(dynUrl)" } },
                    "is_dynamic_import": true
                }],
                "external_index_locks": [],
                "allowed_roots": ["/dp/app"],
                "file_paths": []
            }))
            .unwrap(),
        )
        .unwrap();
        let refused_out = tmp_dir.join("should_not_exist.html");
        let open_pack_err = run_cli([
            "pack-standalone",
            pack_in.to_str().unwrap(),
            "--closure",
            open_closure_path.to_str().unwrap(),
            "--out",
            refused_out.to_str().unwrap(),
        ]);
        assert!(matches!(open_pack_err, Err(CliError::AssetFailed(_))));
        assert!(!refused_out.exists());

        // 2. A single declaration with plausible labels cannot attest to the pinned census.
        let clean_manifest = serde_json::json!({
            "schema_version": "1.0.0",
            "upstream": {
                "package_name": "three",
                "package_version": "0.186.0",
                "release_name": "Three.js r186",
                "source_commit": "148ef33ecb6d2502ff796d4554abd1549c95d519"
            },
            "records": [{
                "id": "src/math/Vector3.js#Vector3",
                "symbol": "Vector3",
                "kind": "class",
                "family_hint": "math",
                "source_path": "src/math/Vector3.js",
                "owner_route": "specialized_webgpu",
                "functional_status": "verified",
                "new_webgpu_status": "verified",
                "intrinsic_native_backend": false,
                "host_prerequisites": [],
                "implementation_refs": ["crates/f3d-math"],
                "test_refs": ["run-1:vec3"]
            }]
        });
        let m_ok = tmp_dir.join("m_ok.json");
        fs::write(&m_ok, serde_json::to_string(&clean_manifest).unwrap()).unwrap();
        let partial = run_cli(["verify-upstream", "--manifest", m_ok.to_str().unwrap()]);
        assert!(
            matches!(partial, Err(CliError::VerifyFailed { ref report, .. })
            if report.contains("missing pinned exports") && report.contains("verdict=BLOCKED"))
        );

        let empty = tmp_dir.join("empty.json");
        fs::write(&empty, "{}").unwrap();
        let rejected = run_cli(["verify-upstream", "--manifest", empty.to_str().unwrap()]);
        assert!(
            matches!(rejected, Err(CliError::VerifyFailed { ref report, .. })
            if report.contains("upstream_pin_mismatch") && report.contains("missing_inventory"))
        );

        let mut blocked = clean_manifest;
        blocked["records"][0]["functional_status"] = serde_json::json!("unclassified");
        let m_bad = tmp_dir.join("m_bad.json");
        fs::write(&m_bad, serde_json::to_string(&blocked).unwrap()).unwrap();
        let bad_err = run_cli(["verify-upstream", "--manifest", m_bad.to_str().unwrap()]);
        assert!(
            matches!(bad_err, Err(CliError::VerifyFailed { ref report, .. }) if report.contains("verdict=BLOCKED") && !report.contains('%')),
            "expected BLOCKED error without merged %, got {bad_err:?}"
        );

        // 3. Verify against the real pinned 3,647-record compatibility/three-r186.json when present:
        let real_manifest =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../compatibility/three-r186.json");
        if real_manifest.exists() {
            let real_out = tmp_dir.join("r186_report.json");
            let real_err = run_cli([
                "verify-upstream",
                "--manifest",
                real_manifest.to_str().unwrap(),
                "--out",
                real_out.to_str().unwrap(),
            ]);
            assert!(
                matches!(real_err, Err(CliError::VerifyFailed { failed: 3647, ref report }) if report.contains("import_symbol_closure: 0/3647") && !report.contains('%')),
                "expected 3647 honest unclassified violations on real r186 manifest, got {real_err:?}"
            );
            let written: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&real_out).unwrap()).unwrap();
            assert_eq!(written["total_records"], 3647);
            assert_eq!(written["total_violations"], 3647);
            assert_eq!(written["passed"], false);
        }

        // 4. f3d verify-cache proves deterministic standalone rebuilds + scripted incremental cache isolation:
        let cache_out = tmp_dir.join("incremental_cache.json");
        let cache_txt = run_cli([
            "verify-cache",
            "--format",
            "text",
            "--out",
            cache_out.to_str().unwrap(),
        ])
        .expect("verify-cache passes");
        assert!(cache_txt.contains("verdict=PASS"));
        assert!(cache_txt.contains("stage=material_color_only_edit hits=3 misses=1"));
        assert!(cache_txt.contains("stage=abi_layout_version_bump hits=0 misses=4"));
        let cache_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cache_out).unwrap()).unwrap();
        assert_eq!(cache_json["deterministic_rebuild_passed"], true);
        assert_eq!(cache_json["color_edit_islands_reused"], true);
        assert_eq!(cache_json["abi_bump_invalidated_all"], true);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cli_verify_cache_json_report() {
        let json = run_cli(["verify-cache", "--format", "json"]).expect("verify-cache json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(parsed["passed"], true);
        assert_eq!(parsed["deterministic_rebuild_passed"], true);
        assert_eq!(parsed["color_edit_islands_reused"], true);
        assert_eq!(parsed["abi_bump_invalidated_all"], true);
        println!("__F3D_VERIFY_CACHE_JSON_BEGIN__\n{json}\n__F3D_VERIFY_CACHE_JSON_END__");
    }
}
