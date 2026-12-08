// tests/e2e/foundation/starvation.mjs
// Real-browser E2E starvation & cancellation-latency probe for Bead 58j.5
// (Region granularity and priority policy: never per-object tasks).
// Serves a tiny static HTML page loading the single-instance f3d_runtime Wasm
// module in installed Chrome or Safari, drives f3d_run_region_starvation_probe
// across real browser MessageChannel host turns, verifies cancellation latency
// and anti-starvation bounds, and archives evidence under evidence/02.5/.

import { spawn } from "node:child_process";
import { closeSync, existsSync, mkdtempSync, openSync, readFileSync, statSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { openEvidence } from "../../../tools/evidence.mjs";

const PROBE_HTML = `<!doctype html>
<html><body>
<pre id="status">running...</pre>
<script type="module">
(async () => {
  try {
    const mod = await import('/pkg/f3d_runtime.js');
    await mod.default('/pkg/f3d_runtime_bg.wasm');
    const rounds = [];
    for (let r = 0; r < 3; r++) {
      await new Promise((resolve) => {
        const ch = new MessageChannel();
        ch.port1.onmessage = () => resolve();
        ch.port2.postMessage(null);
      });
      const t0 = performance.now();
      const raw = mod.f3d_run_region_starvation_probe(30, 8);
      const wallMs = performance.now() - t0;
      rounds.push({ ...JSON.parse(raw), wall_ms: wallMs });
    }
    const payload = { ok: true, userAgent: navigator.userAgent, rounds };
    document.getElementById('status').textContent = JSON.stringify(payload);
    await fetch('/result', { method: 'POST', body: JSON.stringify(payload) });
  } catch (err) {
    const payload = { ok: false, userAgent: navigator.userAgent, error: String(err && err.stack ? err.stack : err) };
    document.getElementById('status').textContent = JSON.stringify(payload);
    await fetch('/result', { method: 'POST', body: JSON.stringify(payload) });
  }
})();
</script>
</body></html>`;

export async function runStarvationSuite(packagePath, browser = "chrome") {
  if (!packagePath || !["chrome", "safari"].includes(browser)) {
    throw new Error('Usage: runStarvationSuite(packagePath, "chrome" | "safari")');
  }
  const root = resolve(packagePath);
  let resolveResult;
  const resultPromise = new Promise((r) => {
    resolveResult = r;
  });

  const server = http.createServer((req, res) => {
    const pathname = (req.url || "/").split("?")[0];
    if (req.method === "POST" && pathname === "/result") {
      let body = "";
      req.on("data", (chunk) => {
        body += chunk;
        if (body.length > 1_048_576) req.destroy();
      });
      req.on("end", () => {
        res.writeHead(200);
        res.end("ok");
        try {
          resolveResult(JSON.parse(body));
        } catch (err) {
          resolveResult({ ok: false, error: String(err) });
        }
      });
      return;
    }
    if (pathname === "/" || pathname === "/index.html") {
      res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
      res.end(PROBE_HTML);
      return;
    }
    if (pathname === "/pkg/f3d_runtime.js" || pathname === "/pkg/f3d_runtime_bg.wasm") {
      const file = join(root, pathname.slice("/pkg/".length));
      if (!existsSync(file) || !statSync(file).isFile()) {
        res.writeHead(404);
        res.end("not found");
        return;
      }
      res.writeHead(200, {
        "content-type": file.endsWith(".wasm") ? "application/wasm" : "text/javascript; charset=utf-8",
        "cache-control": "no-store",
      });
      res.end(readFileSync(file));
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });

  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const url = `http://127.0.0.1:${server.address().port}/`;
  console.log(`[f3d-58j.5] Running region starvation & cancel-latency probe on ${browser}: ${url}`);

  let browserProcess = null;
  if (browser === "chrome") {
    const profileDir = mkdtempSync(join(os.tmpdir(), "f3d-58j5-chrome-"));
    const logFd = openSync(join(profileDir, "chrome.log"), "w");
    browserProcess = spawn(
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      ["--headless=new", "--no-first-run", `--user-data-dir=${profileDir}`, url],
      { stdio: ["ignore", "ignore", logFd] },
    );
    closeSync(logFd);
  } else {
    browserProcess = spawn("open", ["-a", "Safari", url], { stdio: "ignore" });
  }
  browserProcess.on("error", (err) => resolveResult({ ok: false, error: String(err) }));

  const timeout = setTimeout(
    () => resolveResult({ ok: false, error: `Browser probe timed out after 45s (${browser})` }),
    45_000,
  );

  let result;
  try {
    result = await resultPromise;
  } finally {
    clearTimeout(timeout);
    if (browser === "chrome" && browserProcess) browserProcess.kill("SIGTERM");
    server.closeAllConnections?.();
    await new Promise((r) => server.close(r));
  }

  if (!result || !result.ok) {
    throw new Error(`[f3d-58j.5] ${browser} probe failed: ${result?.error || "unknown error"}`);
  }
  for (const [idx, round] of result.rounds.entries()) {
    if (!round.passed) {
      throw new Error(`[f3d-58j.5] Round ${idx} policy violation: ${round.error}`);
    }
    if (round.cancellations_completed !== 30 || round.stale_publications_rejected !== 30) {
      throw new Error(`[f3d-58j.5] Round ${idx} unexpected cancel/stale counts: ${JSON.stringify(round)}`);
    }
    if (round.background_completed < 90) {
      throw new Error(`[f3d-58j.5] Round ${idx} background starvation: ${round.background_completed} < 90`);
    }
    if (round.max_pump_ms > round.bound_pump_ms || round.max_cancel_latency_ms > round.bound_cancel_ms) {
      throw new Error(`[f3d-58j.5] Round ${idx} bound exceeded: ${JSON.stringify(round)}`);
    }
  }

  const archive = resolve(process.env.F3D_EVIDENCE_DIR || "evidence");
  const runId = new Date().toISOString().replaceAll(":", "-") + "-" + process.pid;
  const ev = openEvidence("02.5", runId, { baseDir: archive });
  for (const [idx, round] of result.rounds.entries()) {
    ev.log({
      lane: "integration",
      bead: "f3d-02-asupersync-browser-execution-58j.5",
      owner: "asupersync-rust-wasm",
      test: `region-starvation-round-${idx}`,
      level: "info",
      status: "pass",
      browser,
      msg: "Measured turn bounds and anti-starvation floor satisfied",
      data: {
        pump_ms: round.max_pump_ms,
        chunks: round.background_completed,
        cancellations: round.cancellations_completed,
        latency_ms: round.max_cancel_latency_ms,
        stale_rejected: round.stale_publications_rejected,
        wall_ms: round.wall_ms,
      },
    });
  }
  const summary = ev.finish();
  const outcome = {
    passed: true,
    browser,
    userAgent: result.userAgent,
    runId,
    evidenceDir: "02.5",
    rounds: result.rounds,
    summary,
  };
  console.log(`[f3d-58j.5] PASS on ${browser}: ${result.rounds.length} rounds, 0 starvation, 0 stale leaks.`);
  console.log(JSON.stringify(outcome));
  return outcome;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const [packagePath, browser = "chrome"] = process.argv.slice(2);
  if (!packagePath || !["chrome", "safari"].includes(browser)) {
    console.error("Usage: node tests/e2e/foundation/starvation.mjs <wasm-bindgen-pkg-dir> [chrome|safari]");
    process.exit(1);
  }
  try {
    const out = await runStarvationSuite(packagePath, browser);
    process.exitCode = out.passed ? 0 : 1;
  } catch (err) {
    console.error(err.message || String(err));
    process.exitCode = 1;
  }
}
