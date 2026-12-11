// Automated Chrome/Safari live WebGPU E2E runner for F3D-08.6 (ago.6):
// Portable indirect draw/dispatch strategy with capability fallbacks
// (`bucket-base-fallback` vs `native-indirect-first-instance`), verifying
// pixel-identical output across both paths and explicit zero-instance slot accounting.
//
// Usage: node tests/e2e/indirect/paths.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "08.6");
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
    req.on("data", (c) => {
      body += c;
    });
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      try {
        const payload = JSON.parse(body);
        const outPath = join(evidenceDir, `indirect_paths_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        console.log(
          `[f3d-08.6] ${browser}: passed=${payload.passed} nativeFeature=${payload.nativeFeatureSupported} crossPathMaxPixelDiff=${payload.crossPathMaxPixelDiff} -> ${outPath}`
        );
        for (const b of payload.buckets || []) {
          console.log(
            `  - [${b.passed ? "PASS" : "FAIL"}] path=${b.path} slots=${b.slots} active=${b.active_slots} zero_instance=${b.zero_instance_slots} firstInstances=${JSON.stringify(b.first_instances)}`
          );
        }
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-08.6] Failed to parse report:", err);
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
  console.log(`[f3d-08.6] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-08.6] Chrome binary not found");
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
    console.error(`[f3d-08.6] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
