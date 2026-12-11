// Automated Chrome/Safari live Wasm differential E2E runner for F3D-06.2 (roa.2):
// Drives the real compiled Rust `F3dTransformHierarchy` Wasm (`out/browser-probe/f3d_runtime_bg.wasm`)
// side-by-side against pinned Three.js r186 `Object3D.updateMatrixWorld` across:
//   - 1,024-node hierarchy with negative scales, hierarchical shear, and singular zero scales
//   - Incremental dirty-subtree solve verifying `nodes_visited == subtree_size << total_nodes`
//   - Quiet-frame zero-work verification (`visited == 0`)
//   - Manual `matrixWorldAutoUpdate = false` + external `matrixWorld` propagation
//   - 50-step randomized adversarial reparent + TRS stress sequence
//
// Usage: node tests/e2e/scene/hierarchy.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "06.2");
mkdirSync(evidenceDir, { recursive: true });

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json; charset=utf-8",
};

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
        const outPath = join(evidenceDir, `hierarchy_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        const passedCount = (payload.cases || []).filter((c) => c.passed).length;
        const totalCount = (payload.cases || []).length;
        console.log(
          `[f3d-06.2] ${browser}: ${passedCount}/${totalCount} checks passed -> ${outPath}`
        );
        for (const c of payload.cases || []) {
          const diffTag = c.maxAbsDiff !== undefined ? ` maxAbsDiff=${c.maxAbsDiff}` : "";
          const exactTag = c.allBitExact !== undefined ? ` bitExact=${c.allBitExact}` : "";
          console.log(`  - [${c.passed ? "PASS" : "FAIL"}] ${c.case}${diffTag}${exactTag}`);
        }
        if (payload.error) console.error("[f3d-06.2] error:", payload.error);
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-06.2] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  let filePath = null;
  if (url.pathname === "/") {
    filePath = join(scriptDir, "hierarchy.html");
  } else if (url.pathname.startsWith("/upstream/")) {
    const candidate = resolve(repoRoot, url.pathname.slice(1));
    if (candidate.startsWith(resolve(repoRoot, "upstream")) && existsSync(candidate)) {
      filePath = candidate;
    }
  } else if (url.pathname.startsWith("/out/browser-probe/")) {
    const candidate = resolve(repoRoot, url.pathname.slice(1));
    if (candidate.startsWith(resolve(repoRoot, "out/browser-probe")) && existsSync(candidate)) {
      filePath = candidate;
    }
  }

  if (filePath && existsSync(filePath)) {
    res.writeHead(200, { "Content-Type": MIME[extname(filePath)] || "application/octet-stream" });
    res.end(readFileSync(filePath));
    return;
  }
  res.writeHead(404);
  res.end("Not found");
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/`;
  console.log(`[f3d-06.2] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-06.2] Chrome binary not found");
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
    console.error(`[f3d-06.2] Timeout waiting for ${browser} report`);
    shutdown(1);
  }, 45_000);
});
