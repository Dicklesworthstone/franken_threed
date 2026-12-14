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
