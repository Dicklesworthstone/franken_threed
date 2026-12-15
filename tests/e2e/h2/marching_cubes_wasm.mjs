// Live Chrome/Safari WebAssembly E2E differential runner for F3D-09.1 (fb3.1):
// Executes compiled F3dMarchingCubes in real browser Wasm side-by-side against
// unmodified pinned Three.js r186 MarchingCubes.js. Check active attribute
// hashes, array identity, addBallBatch and WebGL material-group visibility.
//
// Usage: node tests/e2e/h2/marching_cubes_wasm.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { findChromeBinary } from "../webgpu_renderer/chrome_gpu_verify.mjs";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const probeRoot = resolve(process.env.F3D_BROWSER_PROBE_DIR || join(repoRoot, "out/browser-probe"));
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
          `[f3d-09.1-wasm] ${browser}: ${okCount}/${(payload.checks || []).length} scenarios passed -> ${outPath}`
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
        if (payload.error) console.error(payload.error);
        shutdown(payload.passed === true && payload.checks.length === 5 &&
          okCount === 5 && payload.diagnostic?.verts_identical === true ? 0 : 1);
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

  // An alternate bindgen output directory can contain unrelated build files.
  let filePath;
  if (url.pathname === "/out/browser-probe/f3d_runtime.js" ||
      url.pathname === "/out/browser-probe/f3d_runtime_bg.wasm") {
    filePath = join(probeRoot, url.pathname.slice("/out/browser-probe/".length));
  } else if (url.pathname.startsWith("/upstream/three.js/") && url.pathname.endsWith(".js")) {
    filePath = resolve(repoRoot, "." + url.pathname);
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
  console.log(`[f3d-09.1-wasm] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    browserProcess = spawn(findChromeBinary(), [
      "--headless=new",
      `--user-data-dir=${mkdtempSync(join(tmpdir(), "f3d-h2-chrome-"))}`,
      // Linux CI exercises source WebGL rendering, never hardware timings.
      ...(process.platform === "linux" && process.env.CI ? ["--use-angle=swiftshader"] : []),
      targetUrl,
    ], { stdio: ["ignore", "ignore", "inherit"] });
    browserProcess.once("error", (error) => {
      console.error(error);
      shutdown(1);
    });
  } else {
    browserProcess = spawn("/usr/bin/open", ["-a", "Safari", targetUrl]);
  }

  setTimeout(() => {
    console.error(`[f3d-09.1-wasm] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
