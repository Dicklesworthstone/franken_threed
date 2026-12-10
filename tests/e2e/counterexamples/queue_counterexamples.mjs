// Automated Chrome/Safari live WebGPU E2E runner for F3D-08.7 (ago.7):
// Extended Red-A/Blue-B counterexamples (compute uniforms, multi-camera single submit,
// nested onBeforeRender callback, two logical frames in flight), each dual-controlled
// with a --wrong-impl mutation proving detection.
//
// Usage: node tests/e2e/counterexamples/queue_counterexamples.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "08.7");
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
        const outPath = join(evidenceDir, `queue_counterexamples_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        const passedCount = (payload.checks || []).filter((c) => c.passed).length;
        const totalCount = (payload.checks || []).length;
        console.log(`[f3d-08.7] ${browser}: ${passedCount}/${totalCount} checks passed (uncapturedErrors=${payload.uncapturedErrors ?? "?"}) -> ${outPath}`);
        for (const c of payload.checks || []) {
          console.log(`  - [${c.passed ? "PASS" : "FAIL"}] ${c.name}: observed=${JSON.stringify(c.observed)}`);
        }
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-08.7] Failed to parse report:", err);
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
  console.log(`[f3d-08.7] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-08.7] Chrome binary not found");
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
    console.error(`[f3d-08.7] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
