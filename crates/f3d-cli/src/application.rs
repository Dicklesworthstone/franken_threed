//! Native application commands. The Node frontend owns module resolution and
//! emission. Analyze the same graph without treating eligibility as execution.

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

use f3d_compiler::{
    BuildReport, CostModelConstants, VisualPresetMode, WorklistOptimizer, build_compiler_report,
    read_ingested_bundle_value,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::CliError::{self, ApplicationFailed, Usage};

fn format_args(args: &[String]) -> Result<(&str, Vec<&str>), CliError> {
    let mut format = None;
    let mut rest = Vec::new();
    let mut iter = args.iter().map(String::as_str);
    while let Some(arg) = iter.next() {
        if arg == "--format" {
            match iter.next() {
                Some(value @ ("json" | "text")) if format.is_none() => format = Some(value),
                _ => return Err(Usage("expected one --format text|json".into())),
            }
        } else {
            rest.push(arg);
        }
    }
    Ok((format.unwrap_or("text"), rest))
}

fn frontend(command: &str, format: &str, args: &[&str]) -> Result<Command, CliError> {
    // Never search the application being compiled for executable tooling.
    let dir = std::env::var_os("F3D_INGEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/ingest"));
    let adapter = dir.join("application_command.mjs");
    if !adapter.is_absolute() || !adapter.is_file() {
        return Err(ApplicationFailed(
            "set F3D_INGEST_DIR to the absolute path of the installed tools/ingest directory"
                .into(),
        ));
    }
    let mut node = Command::new("node");
    node.arg(adapter).args([command, format]).args(args);
    Ok(node)
}

/// Prepare the foreground server separately from finite commands so the binary
/// can transfer its PID and signal handling to the loopback server on Unix.
pub fn serve_command(args: &[String]) -> Result<Command, CliError> {
    let (format, rest) = format_args(args)?;
    frontend("serve", format, &rest)
}

#[derive(Deserialize, Serialize)]
struct Application {
    output: String,
    report: String,
    deployment: String,
    compat: String,
    target: String,
    entries: Vec<String>,
    file_count: usize,
    single_html: Option<Value>,
    renderer_route: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    visual_preset: Option<String>,
    /// Renderer options as requested. They take effect only on a routed build.
    #[serde(skip_serializing_if = "Option::is_none")]
    visual_options: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rust_core_wasm_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rust_core: Option<Value>,
    numeric_kernels: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    library_kernels: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime_execution: Option<String>,
    profile: Option<Value>,
    require_accelerated_webgpu: bool,
}

impl Application {
    fn summary(&self) -> String {
        let renderer = match &self.renderer_route {
            Some(r) if r["routed"] == true => "Substituted the general WebGPU renderer".into(),
            Some(r) => format!(
                "Kept the source renderer ({})",
                r["reason"].as_str().unwrap_or("retained")
            ),
            None => "Kept the source renderer".into(),
        };
        let files = if self.file_count == 1 {
            "file"
        } else {
            "files"
        };
        let mut summary = format!(
            "{} ({}, {} {files})\nOutput {}\nReport {}\n{renderer}. Compiled {} generic numeric kernel{}. No acceleration verified.",
            self.deployment,
            self.target,
            self.file_count,
            self.output,
            self.report,
            self.numeric_kernels,
            if self.numeric_kernels == 1 { "" } else { "s" }
        );
        if let Some(route) = &self.renderer_route
            && let Some(pipeline) = route["visualPipeline"].as_str()
        {
            if route["visualRequest"] == "automatic" {
                summary.push_str("\nAutomatic visual selection.");
            } else if let Some(preset) = &self.visual_preset {
                summary.push_str(&format!("\nRequested visual preset {preset}."));
            }
            summary.push_str(&format!(" Selected pipeline {pipeline}."));
            if let Some(surface) = route["surfaceEnhancement"].as_str() {
                summary.push_str(&format!(" Material enhancement on {surface}."));
            }
        } else if let Some(preset) = &self.visual_preset {
            summary.push_str(&format!("\nRequested visual preset {preset}."));
        }
        if let Some(options) = &self.visual_options {
            summary.push_str(&format!("\nRequested visual options {options}."));
        }
        match self.rust_core_wasm_bytes {
            Some(0) => summary.push_str("\nRust core Wasm was unreachable from the packed entry."),
            Some(bytes) => {
                summary.push_str(&format!("\nPackaged {bytes} bytes of Rust core Wasm."))
            }
            None => {}
        }
        if let Some(core) = &self.rust_core
            && let Some(init) = core["initialization"].as_str()
        {
            if let Some(selection) = core["package_selection"].as_str() {
                summary.push_str(&format!(" Package selection {selection}."));
            }
            summary.push_str(&format!(" Rust loader policy {init}."));
            match core["new_device_preparation"].as_str() {
                Some("rust-wasm-asupersync") => {
                    summary.push_str(" New WebGPU device requests use Asupersync in Rust/Wasm.");
                }
                Some("javascript-host") => {
                    summary.push_str(" New WebGPU device requests use the JavaScript host.");
                }
                _ => {}
            }
        }
        if let Some(libraries) = self.library_kernels.as_ref().and_then(Value::as_object) {
            for (name, library) in libraries {
                if name == "marchingCubes"
                    && library["modules"].as_array().is_some_and(|m| !m.is_empty())
                {
                    summary.push_str(&format!(
                        "\nMarchingCubes compilation (polygonizers={}, field kernels={}, ball loops={}).",
                        library["compiledPolygonizers"], library["compiledFieldKernels"], library["compiledBallLoops"]
                    ));
                } else if let Some(n) = library["compiledModules"].as_u64().filter(|n| *n > 0) {
                    let unit = if n == 1 { "module" } else { "modules" };
                    summary.push_str(&format!("\n{name} compiled in {n} {unit}."));
                }
                let units = if name == "marchingCubes" {
                    "ballLoopModules"
                } else {
                    "modules"
                };
                for module in library[units].as_array().into_iter().flatten() {
                    for region in module["loops"].as_array().into_iter().flatten() {
                        let (span, location) = if let Some(doc) = region.get("documentSpan") {
                            (doc, doc["url"].as_str())
                        } else {
                            (&region["sourceSpan"], module["id"].as_str())
                        };
                        if let (Some(url), Some(line), Some(col)) =
                            (location, span["line"].as_u64(), span["column"].as_u64())
                        {
                            summary
                                .push_str(&format!("\n{name} guarded loop at {url}:{line}:{col}."));
                            if region["cancellationBoundary"]
                                == "after-source-operation-returns-or-throws"
                            {
                                summary.push_str(
                                    " Browser cancellation must wait for the synchronous update to return or throw, including any remaining source iterations.",
                                );
                            }
                        }
                    }
                }
            }
        }
        if self.runtime_execution.as_deref() == Some("unobserved") {
            summary.push_str("\nRuntime execution was not observed during the build.");
        }
        summary
    }
}

/// A source match precedes kernel selection and runtime ownership checks.
#[derive(Deserialize, Serialize)]
struct UpdateCandidate {
    kind: String,
    module: String,
    line: u32,
    column: u32,
    start: usize,
    end: usize,
    inputs: Vec<String>,
    writes: Vec<String>,
    fallback: String,
}

#[derive(Deserialize, Serialize)]
struct UpdateRefusal {
    kind: String,
    module: String,
    reason: String,
    line: u32,
    column: u32,
    start: usize,
    end: usize,
    loop_start: usize,
}

#[derive(Deserialize)]
struct Emission {
    graph: Value,
    #[serde(default)]
    update_candidates: Vec<UpdateCandidate>,
    #[serde(default)]
    update_refusals: Vec<UpdateRefusal>,
    application: Option<Application>,
}

#[derive(Serialize, Deserialize)]
struct Report {
    #[serde(flatten)]
    analysis: BuildReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    update_candidates: Vec<UpdateCandidate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    update_refusals: Vec<UpdateRefusal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    application: Option<Application>,
}

impl Report {
    fn source_summary(&self) -> String {
        let mut text = self.analysis.render_text();
        if !self.update_candidates.is_empty() {
            text.push_str("\nGuarded update candidates (source only, execution unobserved)\n");
            for site in &self.update_candidates {
                text.push_str(&format!(
                    "  {}:{}:{} {} ({}) writes {} · fallback {}\n",
                    site.module,
                    site.line,
                    site.column,
                    site.kind,
                    site.inputs.join(", "),
                    site.writes.join(", "),
                    site.fallback,
                ));
            }
        }
        for site in &self.update_refusals {
            text.push_str(&format!(
                "\n  {}:{}:{} {} loop at offset {} stays in JavaScript ({})\n",
                site.module, site.line, site.column, site.kind, site.loop_start, site.reason,
            ));
        }
        text
    }
}

fn json(report: &Report) -> Result<String, CliError> {
    serde_json::to_string_pretty(report).map_err(|e| ApplicationFailed(e.to_string()))
}

fn analyze(
    command: &str,
    format: &str,
    args: &[&str],
    preset: VisualPresetMode,
) -> Result<Report, CliError> {
    let result = frontend(command, format, args)?
        .output()
        .map_err(|e| ApplicationFailed(format!("could not start Node.js: {e}")))?;
    if !result.status.success() {
        return Err(ApplicationFailed(format!(
            "{}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr).trim()
        )));
    }
    if !result.stderr.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&result.stderr));
    }
    let emission: Emission = serde_json::from_slice(&result.stdout)
        .map_err(|e| ApplicationFailed(format!("invalid frontend result: {e}")))?;
    // Use the emitter's normalized selection. Inspect supplies its own preset.
    let preset = match emission
        .application
        .as_ref()
        .and_then(|app| app.visual_preset.as_deref())
    {
        Some(name) => VisualPresetMode::parse(name)
            .ok_or_else(|| ApplicationFailed(format!("invalid emitted visual preset '{name}'")))?,
        None => preset,
    };
    let ir = read_ingested_bundle_value(&emission.graph)
        .map_err(|e| ApplicationFailed(format!("invalid application graph: {e}")))?;
    let analysis = build_compiler_report(
        &WorklistOptimizer::default().run(ir),
        preset,
        &CostModelConstants::m5_diagnostic_calibrated(),
        false,
        ".",
    );
    Ok(Report {
        analysis,
        update_candidates: emission.update_candidates,
        update_refusals: emission.update_refusals,
        application: emission.application,
    })
}

pub(super) fn inspect(args: &[String], preset: VisualPresetMode) -> Result<String, CliError> {
    let (format, rest) = format_args(args)?;
    let report = analyze("inspect", format, &rest, preset)?;
    if format == "json" {
        return json(&report);
    }
    Ok(report.source_summary())
}

pub(super) fn build(args: &[String]) -> Result<String, CliError> {
    let (format, rest) = format_args(args)?;
    let report = analyze("build", format, &rest, VisualPresetMode::Parity)?;
    let body = json(&report)?;
    let Some(app) = &report.application else {
        return Err(ApplicationFailed("missing application output".into()));
    };
    File::create_new(&app.report)
        .and_then(|mut file| writeln!(file, "{body}"))
        .map_err(|e| ApplicationFailed(format!("cannot write report '{}': {e}", app.report)))?;
    // Neither a compiled numeric island nor a general renderer substitution
    // proves specialized GPU execution. Keep the full artifact for diagnosis.
    if app.require_accelerated_webgpu {
        return Err(ApplicationFailed(format!(
            "ACCELERATION_UNVERIFIED: no verified specialized WebGPU workload. Full build preserved at {}. See {}",
            app.output, app.report
        )));
    }
    Ok(if format == "json" {
        body
    } else {
        app.summary()
    })
}

pub(super) fn explain(args: &[String]) -> Result<String, CliError> {
    let (format, rest) = format_args(args)?;
    if rest.len() != 1 || rest[0].starts_with('-') {
        return Err(Usage(
            "expected <report.f3d-report.json> [--format json|text]".into(),
        ));
    }
    let path = rest[0];
    let raw = fs::read_to_string(path)
        .map_err(|e| CliError::CompilerFailed(format!("failed to read '{path}': {e}")))?;
    let report: Report = serde_json::from_str(&raw)
        .map_err(|e| CliError::CompilerFailed(format!("invalid BuildReport JSON '{path}': {e}")))?;
    if format == "json" {
        return json(&report);
    }
    let analysis = report.source_summary();
    Ok(match report.application {
        Some(app) => format!("{}\n\nSource analysis\n{analysis}", app.summary()),
        None => analysis,
    })
}

#[cfg(test)]
mod tests {
    use super::Application;

    fn application(extra: &str) -> Application {
        serde_json::from_str(&format!(
            r#"{{"output": "dist", "report": "dist.f3d-report.json", "deployment": "networked",
               "compat": "full", "target": "browser", "entries": ["index.html"], "file_count": 3,
               "single_html": null, "renderer_route": {{"routed": true}}, "numeric_kernels": 0,
               "profile": null, "require_accelerated_webgpu": false{extra}}}"#
        ))
        .expect("application section")
    }

    #[test]
    fn report_keeps_requested_visual_options() {
        let app = application(
            r#", "visual_preset": "cinematic", "visual_options": {"renderScale": 0.75, "hizCulling": true}"#,
        );
        let json = serde_json::to_value(&app).expect("serialize");
        assert_eq!(json["visual_options"]["renderScale"], 0.75);
        assert_eq!(json["visual_options"]["hizCulling"], true);
        assert!(
            app.summary()
                .contains(r#"Requested visual options {"hizCulling":true,"renderScale":0.75}."#),
            "{}",
            app.summary()
        );
    }

    #[test]
    fn compiled_library_work_is_separate_from_generic_kernels_and_execution() {
        let app = application(
            r#", "runtime_execution": "unobserved", "library_kernels": {
                "marchingCubes": {"modules":[{}], "compiledPolygonizers":1, "compiledFieldKernels":6, "compiledBallLoops":1},
                "transformBatches": {"compiledModules":1},
                "eulerUpdates": {"compiledModules":1,"modules":[{"id":"demo.html#inline-module-1","loops":[
                  {"sourceSpan":{"line":230,"column":5},"documentSpan":{"url":"demo.html","line":268,"column":5},
                   "cancellationBoundary":"after-source-operation-returns-or-throws"}]}]},
                "instancedMatrixUpdates":{"modules":[{"id":"demo.js","loops":[{"sourceSpan":{"line":5,"column":1}}]}]}
            }"#,
        );
        let text = app.summary();
        assert!(text.contains("0 generic numeric kernels"));
        assert!(text.contains("polygonizers=1, field kernels=6, ball loops=1"));
        assert!(text.contains("transformBatches compiled in 1 module."));
        assert!(text.contains("eulerUpdates guarded loop at demo.html:268:5."));
        assert_eq!(text.matches("Browser cancellation must wait").count(), 1);
        assert!(text.contains("instancedMatrixUpdates guarded loop at demo.js:5:1."));
        assert!(!text.contains("230:5"));
        assert!(text.contains("Runtime execution was not observed"));
    }

    #[test]
    fn report_omits_visual_options_that_were_not_requested() {
        let app = application("");
        let json = serde_json::to_value(&app).expect("serialize");
        assert!(json.get("visual_options").is_none());
        assert!(!app.summary().contains("visual options"));
    }
}
