import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const cli = fileURLToPath(new URL("./cli.mjs", import.meta.url));
const run = (args) => spawnSync(process.execPath, [cli, ...args], { encoding: "utf8" });

test("help exposes normal-build numeric specialization", () => {
  const result = run(["--help"]);
  assert.equal(result.status, 0);
  assert.match(result.stdout, /--specialize-numeric/);
  assert.match(result.stdout, /--specialize-rust-core/);
  assert.match(result.stdout, /--rust-wasm-pkg/);
});
test("a requested Rust package cannot silently turn into a host-only application", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-rust-cli-"));
  const input = path.join(root, "app.mjs"), output = path.join(root, "dist");
  fs.writeFileSync(input, "export const answer = 42;", {flag: "wx"});
  const pkg = ["--rust-wasm-pkg", root], build = ["--build-app", output];
  for (const [args, reason] of [
    [[...build, "--specialize-rust-core", ...pkg], /RUST_CORE_WASM_MISSING/],
    [[...build, ...pkg], /requires --specialize-rust-core/],
    [["--specialize-rust-core"], /requires --build-app/],
  ]) {
    const failed = run(["--entry", input, ...args]);
    assert.equal(failed.status, 1, failed.stdout);
    assert.match(failed.stderr, reason);
    assert.equal(fs.existsSync(output), false);
  }
  fs.writeFileSync(path.join(root, "f3d_runtime.js"), "export default function init() {}", {flag: "wx"});
  fs.writeFileSync(path.join(root, "f3d_runtime_bg.wasm"), Buffer.from("0061736d01000000", "hex"), {flag: "wx"});
  const report = path.join(root, "report.json");
  const ok = run(["--entry", input, ...build, "--specialize-rust-core", ...pkg, "--output", report]);
  assert.equal(ok.status, 0, ok.stderr);
  const {rustCore} = JSON.parse(fs.readFileSync(report));
  assert.equal(rustCore.packageSelection, "explicit");
  assert.equal(rustCore.wasmBytes, 8);
  assert.equal(rustCore.runtimeIntegrated, false);
});
test("the Rust core must be a valid module before publishing an application", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-invalid-wasm-"));
  const input = path.join(root, "app.mjs"), output = path.join(root, "dist");
  fs.writeFileSync(input, "export const answer = 42;", {flag: "wx"});
  fs.writeFileSync(path.join(root, "f3d_runtime.js"), "throw Error('must not evaluate');", {flag: "wx"});
  // Correct preamble, malformed type section. Header checks alone accept it.
  fs.writeFileSync(path.join(root, "f3d_runtime_bg.wasm"), Buffer.from("0061736d010000000101ff", "hex"), {flag: "wx"});
  const result = run(["--entry", input, "--build-app", output, "--specialize-rust-core", "--rust-wasm-pkg", root]);
  assert.equal(result.status, 1, result.stdout);
  assert.match(result.stderr, /RUST_CORE_WASM_INVALID.*f3d_runtime_bg\.wasm/);
  assert.equal(fs.existsSync(output), false);
});
test("numeric specialization needs an application build", () => {
  for (const args of [[], ["--build-kernel", "/not-created", "--parameter-types", "f64[]"]]) {
    const result = run(["--entry", cli, "--specialize-numeric", ...args]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /requires --build-app/);
  }
});
test("parameter ABI stays exclusive to standalone kernel packages", () => {
  const result = run([
    "--entry",
    cli,
    "--specialize-numeric",
    "--build-app",
    "/not-created",
    "--parameter-types",
    "f64[]",
  ]);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /--parameter-types requires --build-kernel/);
});
test("memory limits without numeric compilation are rejected", () => {
  const result = run(["--entry", cli, "--max-memory-pages", "4"]);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /--max-memory-pages requires/);
});

test("f3d build forwards the page limit to the emitted numeric kernels", async (t) => {
  const adapter = fileURLToPath(new URL("./application_command.mjs", import.meta.url));
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-numeric-cli-"));
  const input = path.join(root, "app.mjs"), output = path.join(root, "dist");
  fs.writeFileSync(input, `function scale(a, x) {
    for (let i = 0; i < a.length; i++) a[i] *= x;
  }
  export function tick(a, x) { return scale(a, x); }`, { flag: "wx" });
  const build = (...args) => spawnSync(process.execPath,
    [adapter, "build", "json", input, "--out", output, ...args], { encoding: "utf8" });
  const missing = build("--max-memory-pages", "9");
  assert.equal(missing.status, 1);
  assert.match(missing.stderr, /requires --specialize-numeric/);
  for (const value of ["0", "1.5", "16385", "NaN"]) {
    const invalid = build("--specialize-numeric", "--max-memory-pages", value);
    assert.equal(invalid.status, 1);
    assert.match(invalid.stderr, /--max-memory-pages expects/);
  }
  assert.equal(fs.existsSync(output), false);
  const result = build("--specialize-numeric", "--max-memory-pages", "9");
  assert.equal(result.status, 0, result.stderr);
  const { application } = JSON.parse(result.stdout);
  assert.equal(application.numeric_kernels, 1);
  const report = JSON.parse(fs.readFileSync(path.join(output, "f3d-numeric-specialization.json"), "utf8"));
  assert.equal(report.libraryKernels.marchingCubes.maxMemoryPages, 9);
  assert.equal(report.rewrittenCalls, 1);
  const NativeInstance = WebAssembly.Instance;
  let memory;
  t.after(() => { WebAssembly.Instance = NativeInstance; });
  WebAssembly.Instance = class extends NativeInstance {
    constructor(...args) {
      super(...args);
      memory = this.exports.memory;
    }
  };
  const app = await import(pathToFileURL(path.join(output, application.entries[0])));
  const values = new Float64Array([2, -3]);
  app.tick(values, 2);
  assert.deepEqual([...values], [4, -6]);
  assert.ok(memory instanceof WebAssembly.Memory);
  memory.grow(9 - memory.buffer.byteLength / 65536);
  assert.throws(() => memory.grow(1), RangeError);
});
