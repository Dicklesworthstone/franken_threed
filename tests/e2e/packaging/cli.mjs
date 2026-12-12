// F3D_BIN=/absolute/path/to/f3d node --test tests/e2e/packaging/cli.mjs
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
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
  const json = run(cwd, [...args, "--standalone", "--out", "public/demo #1.html"]);
  const {header, measurements, application: app} = JSON.parse(json);
  assert.equal(header.schema_version, "1.0.0");
  assert.equal(header.allow_parity_benchmark_claim, false);
  assert.equal(measurements, null);
  assert.equal(app.compat, "full");
  assert.equal(app.deployment, "standalone");
  assert.equal(app.file_count, 1);
  assert.equal(app.single_html.moduleCount, 1);
  assert.ok(app.single_html.cspSources["script-src"].includes("data:"));
  assert.ok(app.single_html.cspSources["script-src"].some(source => source.startsWith("'sha256-")));
  assert.equal(app.single_html.outputBytes, fs.statSync(app.output).size);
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

test("networked Node output runs from its own module scope and preserves builtins", async () => {
  const cwd = fixture();
  fs.writeFileSync(path.join(cwd, "main.mjs"), 'import {basename} from "node:path"; export const value = basename("/a/b");');
  const {application} = JSON.parse(run(cwd, ["build", "main.mjs", "--target", "node", "--out", "pkg", "--format", "json"]));
  assert.equal(application.target, "node");
  const module = await import(pathToFileURL(path.join(cwd, "pkg", application.entries[0])));
  assert.equal(module.value, "b");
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
