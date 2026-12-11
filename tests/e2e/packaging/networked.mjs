// Automated Chrome/Safari live browser E2E runner for F3D-10.3 (jlu.3):
// Networked/module deployment mode + additive isolated accelerated profile:
// 1. Visits /isolated (COOP: same-origin + COEP: require-corp):
//    - Asserts window.crossOriginIsolated === true
//    - Asserts typeof SharedArrayBuffer === "function" and 16-byte SAB allocation works
//    - Asserts live fetch("/api/model-index.json") preserves external index behavior
//    - Asserts streaming Wasm compile (`WebAssembly.compileStreaming`) succeeds on real f3d_runtime_bg.wasm
// 2. Navigates to /unisolated (NO COOP/COEP headers):
//    - Asserts window.crossOriginIsolated === false (missing-header verifier detects absence cleanly)
//    - Asserts live fetch("/api/model-index.json") still works cleanly
// 3. Archives structured evidence under evidence/10.3/networked_{chrome,safari}.json.
//
// Usage: node tests/e2e/packaging/networked.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const wasmPath = join(repoRoot, "out/browser-probe/f3d_runtime_bg.wasm");
if (!existsSync(wasmPath)) {
  console.error("[f3d-10.3] Missing out/browser-probe/f3d_runtime_bg.wasm");
  process.exit(1);
}

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "10.3");
mkdirSync(evidenceDir, { recursive: true });

const pageHtml = (mode) => `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>FrankenThreeD F3D-10.3 ${mode}</title></head>
<body>
<pre id="status">Running F3D-10.3 (${mode})...</pre>
<script type="module">
async function run() {
  const res = {
    mode: ${JSON.stringify(mode)},
    userAgent: navigator.userAgent,
    crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
    sharedArrayBufferAvailable: typeof SharedArrayBuffer === "function",
    sharedArrayBufferAllocOk: false,
    liveFetchOk: false,
    liveIndexModels: 0,
    streamingWasmCompileOk: false,
    streamingWasmMs: null,
  };
  try {
    if (res.sharedArrayBufferAvailable) {
      const sab = new SharedArrayBuffer(16);
      const i32 = new Int32Array(sab);
      Atomics.store(i32, 0, 42);
      res.sharedArrayBufferAllocOk = Atomics.load(i32, 0) === 42;
    }
    const idxResp = await fetch("/api/model-index.json");
    const idx = await idxResp.json();
    res.liveFetchOk = idxResp.ok && Array.isArray(idx.models) && idx.models.length === 2;
    res.liveIndexModels = Array.isArray(idx.models) ? idx.models.length : 0;

    const t0 = performance.now();
    const mod = await WebAssembly.compileStreaming(fetch("/f3d_runtime_bg.wasm"));
    res.streamingWasmMs = Number((performance.now() - t0).toFixed(3));
    res.streamingWasmCompileOk = mod instanceof WebAssembly.Module;
  } catch (err) {
    res.error = String(err && err.stack ? err.stack : err);
  }
  await fetch("/report", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(res),
  });
  if (${JSON.stringify(mode)} === "isolated") {
    window.location.href = "/unisolated";
  }
}
run();
</script>
</body>
</html>`;

const wasmBytes = readFileSync(wasmPath);
const results = {};
const requestLog = [];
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
  requestLog.push({ method: req.method, path: url.pathname });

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
        results[payload.mode] = payload;
        if (results.isolated && results.unisolated) {
          const iso = results.isolated;
          const uniso = results.unisolated;
          const passed =
            iso.crossOriginIsolated === true &&
            iso.sharedArrayBufferAllocOk === true &&
            iso.liveFetchOk === true &&
            iso.streamingWasmCompileOk === true &&
            uniso.crossOriginIsolated === false &&
            uniso.liveFetchOk === true &&
            uniso.streamingWasmCompileOk === true;
          const report = {
            suite: "f3d-10.3-networked-and-isolated-profile",
            userAgent: iso.userAgent,
            mode: "networked_plus_isolated_verification",
            headers_verified: iso.crossOriginIsolated && !uniso.crossOriginIsolated,
            isolated: iso,
            unisolated: uniso,
            requestLog,
            passed,
          };
          const outPath = join(evidenceDir, `networked_${browser}.json`);
          writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n", "utf-8");
          console.log(
            `[f3d-10.3] ${browser}: passed=${passed} isolated(coi=${iso.crossOriginIsolated},sab=${iso.sharedArrayBufferAllocOk},streamWasm=${iso.streamingWasmMs}ms) unisolated(coi=${uniso.crossOriginIsolated},liveFetch=${uniso.liveFetchOk}) -> ${outPath}`
          );
          shutdown(passed ? 0 : 1);
        }
      } catch (err) {
        console.error("[f3d-10.3] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  if (url.pathname === "/isolated") {
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    });
    res.end(pageHtml("isolated"));
    return;
  }

  if (url.pathname === "/unisolated") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(pageHtml("unisolated"));
    return;
  }

  if (url.pathname === "/api/model-index.json") {
    res.writeHead(200, {
      "Content-Type": "application/json; charset=utf-8",
      "Cross-Origin-Resource-Policy": "same-origin",
    });
    res.end(JSON.stringify({ models: ["Sponza", "DamagedHelmet"], live: true }));
    return;
  }

  if (url.pathname === "/f3d_runtime_bg.wasm") {
    res.writeHead(200, {
      "Content-Type": "application/wasm",
      "Cross-Origin-Resource-Policy": "same-origin",
    });
    res.end(wasmBytes);
    return;
  }

  res.writeHead(404);
  res.end("Not found");
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/isolated`;
  console.log(`[f3d-10.3] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-10.3] Chrome binary not found");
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
    console.error(`[f3d-10.3] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
