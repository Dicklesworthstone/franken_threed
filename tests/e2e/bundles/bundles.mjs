// Automated Chrome/Safari live WebGPU E2E runner for F3D-08.4 (ago.4):
// Verifies structural bundle keys, data-update bundle reuse, binding-change invalidation,
// non-empty and empty executeBundles([]) render-pass state reset, and 2-slot frame-ring
// bundle toggle pixel parity + per-device record/replay timing.
//
// Usage: node tests/e2e/bundles/bundles.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "08.4");
mkdirSync(evidenceDir, { recursive: true });

let browserProcess = null;
let server = null;

function shutdown(code) {
  if (browserProcess) {
    try {
      browserProcess.kill();
    } catch {}
  }
  if (server) server.close();
  process.exit(code);
}

server = createServer((req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  if (url.pathname === "/report" && req.method === "POST") {
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      try {
        const payload = JSON.parse(body);
        const outPath = join(evidenceDir, `bundles_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        const passedCount = (payload.cases || []).filter((c) => c.passed).length;
        const totalCount = (payload.cases || []).length;
        console.log(
          `[f3d-08.4] ${browser}: ${passedCount}/${totalCount} checks passed (uncapturedErrors=${payload.uncapturedErrors ?? "?"}) -> ${outPath}`
        );
        for (const c of payload.cases || []) {
          console.log(`  - [${c.passed ? "PASS" : "FAIL"}] ${c.case}`);
        }
        if (payload.error) console.error("[f3d-08.4] error:", payload.error);
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-08.4] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  if (url.pathname === "/") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(readFileSync(join(scriptDir, "index.html")));
    return;
  }
  res.writeHead(404);
  res.end("Not found");
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/`;
  console.log(`[f3d-08.4] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-08.4] Chrome binary not found");
      shutdown(1);
      return;
    }
    browserProcess = spawn(chromeBin, [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu-sandbox",
      targetUrl,
    ]);
  } else {
    browserProcess = spawn("/usr/bin/open", ["-a", "Safari", targetUrl]);
  }

  setTimeout(() => {
    console.error(`[f3d-08.4] Timeout waiting for ${browser} report`);
    shutdown(1);
  }, 45_000);
});
