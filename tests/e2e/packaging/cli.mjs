// F3D_BIN=/absolute/path/to/f3d node --test tests/e2e/packaging/cli.mjs
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
import * as nodeModule from "node:module";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import test from "node:test";
import { pathToFileURL } from "node:url";

const bin = process.env.F3D_BIN ? path.resolve(process.env.F3D_BIN) : "f3d";
const fixture = () => fs.mkdtempSync(path.join(os.tmpdir(), "f3d cli "));
function run(cwd, args, status = 0) {
  const result = spawnSync(bin, args, {cwd, encoding: "utf8", timeout: 30000});
  if (result.error) throw result.error;
  assert.equal(result.status, status, result.stderr || result.stdout);
  if (status) assert.equal(result.stdout, "");
  return status ? result.stderr : result.stdout;
}

test("build, explain and serve a nested application with a real module and query navigation", async t => {
  const cwd = fixture();
  fs.mkdirSync(path.join(cwd, "src/pages"), {recursive: true});
  fs.writeFileSync(path.join(cwd, "src/pages/demo.html"), '<head></head><script type="module" src="/main.mjs"></script>');
  fs.writeFileSync(path.join(cwd, "src/main.mjs"), 'document.title = "test";');
  const args = ["build", "src/pages/demo.html", "--document-root", "src", "--format", "json"];
  const inspection = run(cwd, ["inspect", ...args.slice(1)]);
  assert.deepEqual(fs.readdirSync(cwd), ["src"]);
  const json = run(cwd, [...args, "--standalone", "--out", "public/demo #1.html"]);
  const {application: app, ...analysis} = JSON.parse(json);
  assert.deepEqual(JSON.parse(inspection), analysis);
  const {header, measurements} = analysis;
  assert.equal(header.schema_version, "1.0.0");
  assert.equal(header.allow_parity_benchmark_claim, false);
  assert.equal(measurements, null);
  assert.equal(app.compat, "full");
  assert.equal(header.visual_preset, "Parity");
  assert.ok(!("visual_preset" in app) && !("rust_core_wasm_bytes" in app));
  assert.equal(app.renderer_route.visualRequest, "automatic");
  assert.equal(app.renderer_route.visualPipeline, "source");
  assert.equal(app.runtime_execution, "unobserved");
  assert.equal(app.deployment, "standalone");
  assert.equal(app.file_count, 1);
  assert.equal(app.single_html.moduleCount, 1);
  assert.ok(app.single_html.cspSources["script-src"].includes("data:"));
  assert.ok(app.single_html.cspSources["script-src"].some(source => source.startsWith("'sha256-")));
  assert.equal(app.single_html.outputBytes, fs.statSync(app.output).size);
  const startup = app.single_html.startupMemory;
  assert.equal(startup.payload.documentUtf16Bytes, fs.readFileSync(app.output, "utf8").length * 2);
  assert.equal(startup.payload.decodeScratchBytes, 0);
  assert.ok(startup.estimatedPeakPayloadBytes > startup.payload.documentUtf16Bytes);
  assert.equal(startup.measuredPeakBytes, null);
  assert.equal(fs.existsSync(path.join(cwd, "public/pages")), false);
  assert.equal(fs.readFileSync(app.report, "utf8"), json);
  assert.equal(run(cwd, ["explain", app.report, "--format", "json"]), json);
  assert.match(run(cwd, ["explain", app.report]), /standalone .*1 file\).*Source analysis/s);
  const built = JSON.parse(run(cwd, [...args, "--deployment", "networked", "--out", "multi"]));
  assert.deepEqual(built.application.entries, ["pages/demo.html"]);
  assert.ok(fs.existsSync(path.join(cwd, "multi/pages/demo.html")));

  const child = spawn(bin, ["serve", app.output, "--port", "0", "--isolate", "--csp", "--format", "json"],
    {cwd, stdio: ["ignore", "pipe", "inherit"]});
  const exited = once(child, "exit");
  t.after(async () => { if (child.exitCode === null) child.kill("SIGTERM"); await exited; });
  const [line] = await once(createInterface({input: child.stdout}), "line", {signal: AbortSignal.timeout(10000)});
  const {url, isolate, csp} = JSON.parse(line);
  assert.equal(isolate, true);
  assert.equal(csp, true);
  const response = await fetch(new URL("/?backend=webgl", url), {
    headers: {"User-Agent": "OpenAI File Downloader, XaiImageApiFetch/1.0"},
  });
  assert.equal(response.url, url + "?backend=webgl");
  assert.equal(response.headers.get("cross-origin-opener-policy"), "same-origin");
  assert.equal(response.headers.get("cross-origin-embedder-policy"), "require-corp");
  const policy = response.headers.get("content-security-policy");
  assert.ok(policy.includes("script-src " + app.single_html.cspSources["script-src"].join(" ")));
  assert.doesNotMatch(policy, /nonce-|unsafe-inline/);
  assert.deepEqual(Buffer.from(await response.arrayBuffer()), fs.readFileSync(app.output));
  child.kill("SIGTERM");
  assert.deepEqual(await exited, [0, null]);
});

test("build and inspect agree on the requested preset even on a retained route", () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "app.html"), '<script type="module">document.title="retained"</script>');
  const args = ["build", "app.html", "--standalone", "--format", "json"];
  for (const preset of ["parity", "studio", "cinematic"]) {
    const json = run(cwd, [...args, "--visual-preset", preset, "--out", preset + ".html"]);
    const {application, ...analysis} = JSON.parse(json);
    assert.deepEqual(analysis, JSON.parse(run(cwd, ["inspect", "app.html", "--preset", preset, "--format", "json"])));
    assert.equal(analysis.header.allow_parity_benchmark_claim, false);
    assert.equal(application.visual_preset, preset);
    const text = run(cwd, ["explain", application.report]);
    assert.match(text, new RegExp("Requested visual preset " + preset));
    if (preset === "parity") {
      assert.equal(application.renderer_route, null);
    } else {
      const route = application.renderer_route;
      assert.equal(route.routed, false);
      assert.deepEqual(route.reason.split(",").sort(),
        ["no-webgl-renderer-construction", "no-webgpu-renderer-construction"]);
      assert.deepEqual(route.decisions, []);
      assert.equal(route.visualRequest, preset);
      assert.equal(route.visualPipeline, "source");
      assert.match(text, /Selected pipeline source/);
    }
  }
  for (const [options, error] of [
    [["--visual-preset", "unknown"], /Unknown visual preset/],
    [["--visual-preset", "studio", "--visual-preset", "parity"], /Duplicate option/],
    [["--rust-wasm-pkg", "pkg"], /requires.*--specialize-rust-core/],
    [["--specialize-rust-core", "--rust-wasm-pkg", "missing"], /RUST_CORE_WASM_MISSING/],
  ]) assert.match(JSON.parse(run(cwd, [...args, ...options, "--out", "bad.html"], 1)).error, error);
  assert.ok(!fs.existsSync(path.join(cwd, "bad.html")));
  assert.ok(!fs.existsSync(path.join(cwd, "bad.f3d-report.json")));
});

test("the native Rust core count follows actual Wasm reachability in single-file builds", () => {
  const cwd = fixture();
  const three = new URL("../../../upstream/three.js/build/three.webgpu.js", import.meta.url);
  fs.writeFileSync(path.join(cwd, "app.html"), `<script type="module">
    import * as T from "${three.href}";
    await fetch("unrelated.wasm");
    const renderer = new T.WebGPURenderer();
    await renderer.init();
    renderer.render(new T.Scene(), new T.PerspectiveCamera());
    </script>`);
  // A minimal WebAssembly module tests packaging only. Real visual execution
  // needs the browser runtime built with the visual-telemetry feature.
  const bytes = Buffer.from("0061736d01000000", "hex");
  fs.writeFileSync(path.join(cwd, "unrelated.wasm"), bytes);
  fs.mkdirSync(path.join(cwd, "pkg"));
  fs.writeFileSync(path.join(cwd, "pkg/f3d_runtime_bg.wasm"), bytes);
  fs.writeFileSync(path.join(cwd, "pkg/f3d_runtime.js"),
    'export default () => WebAssembly.instantiateStreaming(fetch(new URL("f3d_runtime_bg.wasm", import.meta.url)));');
  const args = preset => ["build", "app.html", "--visual-preset", preset, "--specialize-rust-core", "--rust-wasm-pkg", "pkg", "--format", "json"];
  const directory = JSON.parse(run(cwd, [...args("studio"), "--out", "dist"])).application;
  assert.equal(directory.rust_core_wasm_bytes, bytes.length);
  assert.equal(directory.rust_core.new_device_preparation, "javascript-host");
  assert.deepEqual(fs.readFileSync(path.join(directory.output, "f3d_wasm/f3d_runtime_bg.wasm")), bytes);
  // Studio itself requests renderer routing. Select parity to retain the source.
  const retained = JSON.parse(run(cwd, [...args("parity"), "--standalone", "--out", "source.html"])).application;
  assert.equal(retained.renderer_route, null);
  assert.equal(retained.rust_core_wasm_bytes, 0);
  assert.equal(retained.rust_core.input_wasm_bytes, bytes.length);
  assert.equal(retained.rust_core.initialization, "not-injected");
  assert.equal(retained.rust_core.package_selection, "explicit");
  assert.equal(retained.rust_core.loader_injected, false);
  assert.equal(retained.rust_core.new_device_preparation, undefined);
  assert.equal(retained.rust_core.instance_scope, undefined);
  assert.equal(retained.single_html.startupMemory.payload.decodedWasmAssetBytes, bytes.length);
  const json = run(cwd, [...args("studio"), "--standalone", "--route-webgpu-renderer", "--out", "studio.html"]);
  const {application: app, header} = JSON.parse(json);
  assert.equal(header.visual_preset, "Studio");
  assert.equal(app.renderer_route.routed, true);
  assert.equal(app.rust_core_wasm_bytes, bytes.length);
  assert.equal(app.rust_core.initialization, "renderer-init");
  assert.equal(app.rust_core.loader_injected, true);
  assert.equal(app.rust_core.instance_scope, "routed-renderers");
  assert.equal(app.rust_core.new_device_preparation, "javascript-host");
  assert.match(run(cwd, ["explain", app.report]), /New WebGPU device requests use the JavaScript host/);
  assert.equal(app.rust_core.marching_cubes_fields, undefined);
  assert.equal(app.runtime_execution, "unobserved");
  assert.equal(app.single_html.startupMemory.payload.decodedWasmAssetBytes, 2 * bytes.length);
  assert.ok(app.single_html.cspSources["script-src"].includes("'wasm-unsafe-eval'"));
  assert.equal(run(cwd, ["explain", app.report, "--format", "json"]), json);
});

test("networked Node output runs from its own module scope and preserves builtins", async () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "main.mjs"), 'import {basename} from "node:path"; export const value = basename("/a/b");');
  const {application, ...analysis} = JSON.parse(run(cwd, ["build", "main.mjs", "--target", "node", "--out", "pkg", "--format", "json"]));
  assert.deepEqual(JSON.parse(run(cwd, ["inspect", "--target", "node", "main.mjs", "--format", "json"])), analysis);
  assert.equal(application.target, "node");
  const module = await import(pathToFileURL(path.join(cwd, "pkg", application.entries[0])));
  assert.equal(module.value, "b");
});

test("source inspection resolves dependencies without executing modules or writing output", () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "app.mjs"), 'import "./plugin.mjs"; throw new Error("must not execute");');
  fs.writeFileSync(path.join(cwd, "plugin.mjs"), 'export const load = name => import(name);');
  const args = ["inspect", "app.mjs", "--format", "json"];
  const json = run(cwd, args);
  assert.equal(run(cwd, args), json);
  const report = JSON.parse(json);
  assert.equal(report.header.analysis_only, true);
  assert.equal(report.header.allow_parity_benchmark_claim, false);
  assert.equal(report.header.module_hashes.length, 2);
  assert.equal(report.header.ir_summary.dynamic_import_count, 1);
  assert.equal(report.generated_code, null);
  assert.equal(report.measurements, null);
  assert.ok(!("application" in report));
  assert.match(run(cwd, ["inspect", "app.mjs"]), /analysis-only.*\n[\s\S]*app\.mjs/);
  assert.equal(JSON.parse(run(cwd, [...args, "--preset", "cinematic"])).header.visual_preset, "Cinematic");
  assert.equal(JSON.parse(run(cwd, ["inspect"])).is_parity, true);
  assert.deepEqual(fs.readdirSync(cwd).sort(), ["app.mjs", "plugin.mjs"]);
});

test("inspect locates guarded update candidates without claiming emission or execution", () => {
  const cwd = fixture(), args = ["app.html", "--format", "json"];
  const rotate = "for(let i=0;i<root.children.length;i++){const obj=root.children[i]; obj.rotation.y+=0.25;}";
  const matrices = "for(let j=0;j<mesh.count;j++){mesh.getMatrixAt(j,tmp);tmp.multiply(delta);mesh.setMatrixAt(j,tmp);}";
  const source = `<p>🏁</p><script type="module">export function step(root,mesh,tmp,delta){${rotate}
    ${matrices}
    label: ${rotate}
    ${rotate.replaceAll("root.", "globalList.")}
    ${rotate.replace("0.25;", "0.25;observe(obj);")}
  }</script><script type="module">function opaque(root){${rotate} eval("x");}</script>
  <script type="module">function intercepted(root){root.updateMatrixWorld=hook; ${rotate}}</script>`;
  fs.writeFileSync(path.join(cwd, "app.html"), source);
  const report = JSON.parse(run(cwd, ["inspect", ...args]));
  assert.equal(report.header.analysis_only, true);
  assert.equal(report.generated_code, null);
  assert.equal(report.ownership.specialized_webgpu_islands, 0);
  assert.deepEqual(report.update_candidates.map(s => source.slice(s.start, s.end)), [rotate, matrices]);
  const [a,b] = report.update_candidates;
  assert.equal(a.line, 1);
  assert.equal(a.column, source.indexOf(rotate));
  assert.deepEqual(a.inputs, ["root"]);
  assert.deepEqual(a.writes, ["rotation.y", "quaternion"]);
  assert.equal(a.fallback, "original-loop-from-first-unpublished-index");
  assert.deepEqual(b.inputs, ["mesh", "delta", "tmp"]);
  assert.deepEqual(b.writes, ["tmp.elements", "mesh.instanceMatrix.array"]);
  assert.equal(b.line, 2);
  assert.equal(b.column, 4);
  assert.equal(b.fallback, "original-loop-before-publication");
  assert.equal(report.update_refusals.length, 2);
  const opaque = report.update_refusals.find(site => site.reason === "opaque-eval");
  assert.equal(source.slice(opaque.start, opaque.end), 'eval("x")');
  assert.equal(opaque.loop_start, source.indexOf(rotate, source.indexOf("function opaque")));
  const hit = report.update_refusals.find(site => site.reason === "replaced-method");
  assert.equal(hit.reason, "replaced-method");
  assert.equal(source.slice(hit.start, hit.end), "root.updateMatrixWorld=hook");
  assert.equal(hit.loop_start, source.lastIndexOf(rotate));
  const summary = run(cwd, ["inspect", "app.html"]);
  assert.match(summary, /Guarded update candidates[\s\S]*euler[\s\S]*instanced-matrix/);
  assert.match(summary, /euler loop at offset \d+ stays in JavaScript \(replaced-method\)/);
  const {application, ...analysis} = JSON.parse(run(cwd, ["build", ...args, "--out", "dist"]));
  assert.deepEqual(analysis, report);
  assert.equal(application.runtime_execution, "unobserved");
  const explained = JSON.parse(run(cwd, ["explain", application.report, "--format", "json"]));
  assert.deepEqual(explained.update_candidates, report.update_candidates);
  assert.deepEqual(explained.update_refusals, report.update_refusals);
});

test("inspection and emission use the same erasable TypeScript sources", async () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "main.ts"), 'import {step} from "./step.ts"; export const value: number = step(20);');
  fs.writeFileSync(path.join(cwd, "step.ts"), "export function step(i: number): number { return i*2+2; }");
  const args = ["main.ts", "--format", "json"];
  if (!nodeModule.stripTypeScriptTypes) {
    assert.match(JSON.parse(run(cwd, ["inspect", ...args], 1)).error, /stripTypeScriptTypes/);
    return;
  }
  const inspection = JSON.parse(run(cwd, ["inspect", ...args]));
  assert.equal(inspection.header.module_hashes.length, 2);
  const {application, ...analysis} = JSON.parse(run(cwd, ["build", ...args, "--out", "out"]));
  assert.deepEqual(inspection, analysis);
  const module = await import(pathToFileURL(path.join(cwd, "out", application.entries[0])));
  assert.equal(module.value, 42);
  fs.writeFileSync(path.join(cwd, "enum.ts"), "export enum Mode { A, B }");
  assert.match(JSON.parse(run(cwd, ["inspect", "enum.ts", "--format", "json"], 1)).error, /enum\.ts/);
});

test("inspect rejects build flags and reports the failing dependency in JSON", () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "main.mjs"), 'import "./broken.mjs";');
  fs.writeFileSync(path.join(cwd, "broken.mjs"), "export const bad = ;");
  const reject = (...args) => {
    const result = JSON.parse(run(cwd, ["inspect", ...args, "--format", "json"], 1));
    assert.equal(result.command, "inspect");
    return result.error;
  };
  assert.match(reject("main.mjs"), /broken\.mjs.*\(1:\d+\)/);
  assert.match(reject("missing.mjs"), /missing\.mjs/);
  assert.match(reject("main.mjs", "--out", "out"), /--out/);
  assert.match(reject("main.mjs", "--preset", "studio", "--preset", "parity"), /duplicate --preset/);
  assert.match(reject("main.mjs", "broken.mjs"), /Usage/);
  assert.deepEqual(fs.readdirSync(cwd).sort(), ["broken.mjs", "main.mjs"]);
});

test("strict diagnostics keep the same full artifact, protect output paths and reject scope cuts", () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "app.html"), '<head></head><button>Toggle</button><script type="module">document.title = "app";</script>');
  fs.writeFileSync(path.join(cwd, "run.json"), '{"settings":{"input":"private-value"},"workloads":["dynamic"]}');
  fs.writeFileSync(path.join(cwd, "bad.json"), '{"excludeControls":["toggle"]}');
  const args = ["build", "app.html", "--standalone", "--format", "json"];
  const reject = extra => JSON.parse(run(cwd, [...args, ...extra], 1)).error;
  assert.match(reject(["--out", "bad.html", "--profile", "bad.json"]), /INVALID_PROFILE/);
  assert.match(reject(["--out", "bad.html", "--compat", "subset"]), /compat full/);
  assert.match(reject(["--out", "bad.html", "--deployment", "networked"]), /conflicting/);
  assert.ok(!fs.existsSync(path.join(cwd, "bad.html")));
  const full = JSON.parse(run(cwd, [...args, "--out", "ok.html", "--compat", "full"])).application;
  const before = fs.readFileSync(full.output, "utf8");
  assert.match(before, /<button>Toggle<\/button>/);
  assert.match(reject(["--out", "strict.html", "--require-accelerated-webgpu", "--profile", "run.json"]), /ACCELERATION_UNVERIFIED/);
  assert.equal(fs.readFileSync(path.join(cwd, "strict.html"), "utf8"), before);
  const report = fs.readFileSync(path.join(cwd, "strict.f3d-report.json"), "utf8");
  assert.ok(!report.includes("private-value"));
  assert.equal(JSON.parse(report).application.require_accelerated_webgpu, true);
  assert.match(reject(["--out", "ok.html"]), /OUTPUT_EXISTS/);
  assert.match(reject(["--out", "ok.htm"]), /OUTPUT_EXISTS/);
  assert.ok(!fs.existsSync(path.join(cwd, "ok.htm")));
  assert.equal(fs.readFileSync(full.output, "utf8"), before);
});
