// Live Chrome/Safari WebAssembly E2E differential runner for F3D-09.1 (fb3.1):
// Executes compiled F3dMarchingCubes in real browser Wasm side-by-side against
// unmodified pinned Three.js r186 MarchingCubes.js and verifies 100% bit-exact
// FNV-1a64 parity, addBallBatch equivalence, and === Float32Array identity preservation.
//
// Usage: node tests/e2e/h2/marching_cubes_wasm.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "09.1");
mkdirSync(evidenceDir, { recursive: true });

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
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
    req.on("data", (c) => {
      body += c;
    });
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      try {
        const payload = JSON.parse(body);
        const outPath = join(evidenceDir, `wasm_marching_cubes_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        const okCount = (payload.checks || []).filter((c) => c.passed).length;
        console.log(
          `[f3d-09.1-wasm] ${browser}: ${okCount}/${(payload.checks || []).length} bit-exact scenarios passed -> ${outPath}`
        );
        for (const c of payload.checks || []) {
          console.log(`  - [${c.passed ? "PASS" : "FAIL"}] ${c.name}: count=${c.wasmCount}`);
        }
        if (payload.diagnostic) {
          const d = payload.diagnostic;
          console.log(
            `  - [DIAGNOSTIC ONLY] ${d.frames} frames @ res=${d.resolution}: ref_js=${d.ref_js_ms_total}ms, wasm+copy=${d.wasm_plus_copy_ms_total}ms (verts=${d.wasm_total_verts}, identical=${d.verts_identical})`
          );
        }
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-09.1-wasm] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  if (url.pathname === "/") {
    res.writeHead(200, { "Content-Type": MIME[".html"] });
    res.end(readFileSync(join(scriptDir, "marching_cubes_wasm.html")));
    return;
  }

  // Strictly serve only /upstream/three.js/... and /out/browser-probe/...
  if (
    url.pathname.startsWith("/upstream/three.js/") ||
    url.pathname.startsWith("/out/browser-probe/")
  ) {
    const filePath = resolve(repoRoot, "." + url.pathname);
    if (filePath.startsWith(repoRoot) && existsSync(filePath)) {
      res.writeHead(200, { "Content-Type": MIME[extname(filePath)] || "application/octet-stream" });
      res.end(readFileSync(filePath));
      return;
    }
  }

  res.writeHead(404);
  res.end("Not found");
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/`;
  console.log(`[f3d-09.1-wasm] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-09.1-wasm] Chrome binary not found");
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
    console.error(`[f3d-09.1-wasm] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
