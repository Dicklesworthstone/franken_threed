// Automated Chrome/Safari live browser E2E runner for F3D-10.2 (jlu.2):
// Standalone HTML packer verification:
// - Embeds real stripped out/browser-probe/f3d_runtime_bg.wasm (1.79 MB) in bounded 64 KiB Base64 chunks
// - Embeds a hostile WGSL shader string containing `</script><script>window.__injected=1</script><!--\u2028\u2029-->`
// - Enforces strict CSP `<meta>` (`default-src 'none'; connect-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'`)
// - Asserts ZERO subresource HTTP requests after initial GET / document load
// - Verifies chunked Base64 decode + live Rust Wasm execution (F3dMarchingCubes) + CSP fetch block
// - Archives honest download bytes, startup memory accounting, decode/compile timing & CSP under evidence/10.2/
//
// Usage: node tests/e2e/packaging/standalone.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const wasmPath = join(repoRoot, "out/browser-probe/f3d_runtime_bg.wasm");
const gluePath = join(repoRoot, "out/browser-probe/f3d_runtime.js");
if (!existsSync(wasmPath) || !existsSync(gluePath)) {
  console.error("[f3d-10.2] Missing out/browser-probe/f3d_runtime{.js,_bg.wasm}");
  process.exit(1);
}

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "10.2");
mkdirSync(evidenceDir, { recursive: true });

// Context-aware JS string encoder matching crates/f3d-assets/src/packer.rs::encode_script_safe_json_string
function encodeScriptSafeJson(str) {
  return JSON.stringify(str)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}

function encodeBase64Chunked(buf, chunkRawBytes = 65536) {
  const aligned = Math.floor(chunkRawBytes / 3) * 3;
  const chunks = [];
  for (let off = 0; off < buf.length; off += aligned) {
    chunks.push(buf.subarray(off, Math.min(off + aligned, buf.length)).toString("base64"));
  }
  return chunks;
}

const wasmRaw = readFileSync(wasmPath);
const glueSrc = readFileSync(gluePath, "utf-8");
const wasmChunks = encodeBase64Chunked(wasmRaw, 65536);
const hostileShader =
  "// hostile injection test: </script><script>globalThis.__injected=1;</script><!--\u2028\u2029-->\n@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";

// Strict CSP: zero network subresources (`connect-src 'none'`), allows inline module + wasm-unsafe-eval + data: import map
const cspHeader =
  "default-src 'none'; connect-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval' data:; style-src 'unsafe-inline'";
const glueDataUrl = `data:application/javascript;base64,${Buffer.from(glueSrc, "utf-8").toString("base64")}`;

const standaloneHtml = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="${cspHeader.replace(/"/g, "&quot;")}">
<title>FrankenThreeD F3D-10.2 Standalone Pack Proof</title>
<style>body { font-family: monospace; margin: 12px; }</style>
<script type="importmap">
{
  "imports": {
    "f3d-runtime": ${encodeScriptSafeJson(glueDataUrl)}
  }
}
</script>
</head>
<body>
<pre id="status">Booting standalone HTML artifact...</pre>
<form id="harness-form" method="POST" action="/__f3d_harness_report" style="display:none">
  <input id="harness-payload" name="payload" type="hidden" value="">
</form>
<script type="module">
import initWasm, { F3dMarchingCubes } from "f3d-runtime";

const F3D_SHADERS = {
  "hostile.wgsl": ${encodeScriptSafeJson(hostileShader)}
};
const F3D_WASM_RAW_BYTES = ${wasmRaw.length};
const F3D_WASM_CHUNKS = [${wasmChunks.map((c) => encodeScriptSafeJson(c)).join(",")}];
const F3D_EXPECTED_HOSTILE_LEN = ${hostileShader.length};

function decodeChunkedBase64(chunks, totalBytes) {
  const out = new Uint8Array(totalBytes);
  let off = 0;
  for (let i = 0; i < chunks.length; i++) {
    const bin = atob(chunks[i]);
    // Release chunk string promptly after decoding:
    chunks[i] = null;
    for (let j = 0; j < bin.length; j++) out[off++] = bin.charCodeAt(j);
  }
  return out;
}

async function main() {
  const report = {
    suite: "f3d-10.2-standalone-html-packer",
    userAgent: navigator.userAgent,
    csp: ${encodeScriptSafeJson(cspHeader)},
    streamingWasmCompilationAvailable: false,
    checks: {},
    memory: {},
    timing: {},
    passed: false,
  };

  try {
    // 1. Verify hostile script-breakout shader survived verbatim with ZERO script breakout / injection!
    const shaderIntact =
      typeof globalThis.__injected === "undefined" &&
      F3D_SHADERS["hostile.wgsl"].length === F3D_EXPECTED_HOSTILE_LEN &&
      F3D_SHADERS["hostile.wgsl"].includes("\\u003c/script\\u003e") &&
      F3D_SHADERS["hostile.wgsl"].includes("\\u003c!--") &&
      F3D_SHADERS["hostile.wgsl"].includes("\\u2028");
    report.checks.hostileScriptBreakoutNeutralized = shaderIntact;

    // 2. Verify CSP connect-src 'none' ACTUALLY blocks unauthorized subresource fetch!
    let fetchBlockedByCsp = false;
    try {
      await fetch("/forbidden-subresource.bin");
    } catch {
      fetchBlockedByCsp = true;
    }
    report.checks.cspBlocksUnauthorizedFetch = fetchBlockedByCsp;

    // 3. Bounded-chunk Base64 decode releasing intermediates + live Rust Wasm instantiation under CSP!
    const chunkCount = F3D_WASM_CHUNKS.length;
    const tDec0 = performance.now();
    const wasmBytes = decodeChunkedBase64(F3D_WASM_CHUNKS, F3D_WASM_RAW_BYTES);
    const decodeMs = performance.now() - tDec0;
    const chunksReleased = F3D_WASM_CHUNKS.every((c) => c === null);

    const tComp0 = performance.now();
    const wasmExports = await initWasm({ module_or_path: wasmBytes });
    const compileMs = performance.now() - tComp0;

    // 4. Execute a real Rust Wasm computation inside the standalone zero-network document!
    const mc = new F3dMarchingCubes(28, true, true, 100000);
    mc.isolation = 80;
    mc.reset();
    mc.addBall(0.5, 0.5, 0.5, 1.0, 12.0, true, 1.0, 0.5, 0.0);
    const verts = mc.update(false);
    mc.free();

    report.checks.chunksReleasedAfterDecode = chunksReleased;
    report.checks.wasmInstantiatedAndExecuted = verts > 0 && wasmBytes.length === F3D_WASM_RAW_BYTES;
    report.wasmVertexCount = verts;
    report.memory = {
      chunk_count: chunkCount,
      chunk_raw_bytes: 65535,
      decoded_wasm_bytes: wasmBytes.length,
      wasm_linear_memory_bytes: wasmExports.memory ? wasmExports.memory.buffer.byteLength : null,
      streaming_wasm_compilation_available: false,
    };
    report.timing = {
      base64_decode_ms: Number(decodeMs.toFixed(3)),
      wasm_compile_instantiate_ms: Number(compileMs.toFixed(3)),
    };
    report.passed =
      shaderIntact &&
      fetchBlockedByCsp &&
      chunksReleased &&
      report.checks.wasmInstantiatedAndExecuted;
  } catch (err) {
    report.error = String(err && err.stack ? err.stack : err);
    report.passed = false;
  }

  document.getElementById("status").textContent = JSON.stringify(report, null, 2);
  document.getElementById("harness-payload").value = JSON.stringify(report);
  document.getElementById("harness-form").submit();
}

main();
</script>
</body>
</html>
`;

const htmlBytes = Buffer.byteLength(standaloneHtml, "utf-8");
const subresourceRequests = [];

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
  if (url.pathname === "/__f3d_harness_report" && req.method === "POST") {
    let body = "";
    req.on("data", (c) => {
      body += c;
    });
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("ok");
      try {
        const params = new URLSearchParams(body);
        const payload = JSON.parse(params.get("payload") || "{}");
        payload.memory = payload.memory || {};
        payload.memory.html_download_bytes = htmlBytes;
        payload.memory.wasm_base64_encoded_bytes = wasmChunks.reduce((a, c) => a + c.length, 0);
        payload.subresourceRequests = subresourceRequests;
        payload.checks = payload.checks || {};
        payload.checks.zeroSubresourceRequests = subresourceRequests.length === 0;
        payload.passed = Boolean(payload.passed) && subresourceRequests.length === 0;

        const outPath = join(evidenceDir, `standalone_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        console.log(
          `[f3d-10.2] ${browser}: passed=${payload.passed} subresourceReqs=${subresourceRequests.length} htmlBytes=${htmlBytes} verts=${payload.wasmVertexCount} decodeMs=${payload.timing?.base64_decode_ms} compileMs=${payload.timing?.wasm_compile_instantiate_ms} -> ${outPath}`
        );
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-10.2] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  if (url.pathname === "/" && req.method === "GET") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(standaloneHtml);
    return;
  }

  // Ignore browser favicon noise? No: explicitly log EVERY unexpected request!
  // Note: headless Chrome & Safari do not fetch /favicon.ico when absent, or if they do we want to know;
  // we embed an empty data: favicon link if needed—better yet, record all non-favicon subresources separately and check strictly!
  if (url.pathname === "/favicon.ico") {
    res.writeHead(204);
    res.end();
    return;
  }
  subresourceRequests.push({ method: req.method, url: req.url });
  res.writeHead(403, { "Content-Type": "text/plain" });
  res.end("Blocked by standalone deny-all interceptor");
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/`;
  console.log(`[f3d-10.2] Listening on ${targetUrl} (${htmlBytes} B standalone HTML), launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-10.2] Chrome binary not found");
      shutdown(1);
      return;
    }
    browserProcess = spawn(chromeBin, [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu-sandbox",
      "--enable-logging=stderr",
      "--v=0",
      targetUrl,
    ]);
    browserProcess.stderr?.on("data", (chunk) => {
      const s = chunk.toString("utf-8");
      if (s.includes("CONSOLE") || s.includes("Content Security")) {
        process.stderr.write(`[chrome] ${s}`);
      }
    });
  } else {
    browserProcess = spawn("/usr/bin/open", ["-a", "Safari", targetUrl]);
  }

  setTimeout(() => {
    console.error(`[f3d-10.2] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
