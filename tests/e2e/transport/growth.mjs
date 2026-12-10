// Automated Chrome/Safari E2E runner for F3D-05.4 safe host transport & Wasm linear memory growth.
// Usage: node tests/e2e/transport/growth.mjs [chrome|safari] [pkgDir]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");

const args = process.argv.slice(2);
let browser = "chrome";
let pkgArg = "out/browser-probe";
for (const arg of args) {
  if (arg === "chrome" || arg === "safari") {
    browser = arg;
  } else if (!arg.startsWith("-")) {
    pkgArg = arg;
  }
}

const pkgDir = resolve(repoRoot, pkgArg);
for (const reqFile of ["f3d_runtime.js", "f3d_runtime_bg.wasm"]) {
  if (!existsSync(join(pkgDir, reqFile))) {
    console.error(`[transport-growth] FATAL: missing ${join(pkgDir, reqFile)}`);
    process.exit(1);
  }
}

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "05.4");
mkdirSync(evidenceDir, { recursive: true });

const mime = {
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
  if (server) {
    server.close();
  }
  process.exit(code);
}

server = createServer((req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  if (url.pathname === "/report" && req.method === "POST") {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
    });
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      try {
        const payload = JSON.parse(body);
        const outPath = join(evidenceDir, `growth_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        console.log(`[transport-growth] Saved ${outPath}`);
        console.log(JSON.stringify(payload, null, 2));
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[transport-growth] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  let filePath = null;
  if (url.pathname === "/") {
    filePath = join(scriptDir, "index.html");
  } else if (url.pathname.startsWith("/pkg/")) {
    filePath = join(pkgDir, url.pathname.slice("/pkg/".length));
  } else {
    filePath = join(repoRoot, url.pathname.slice(1));
  }

  if (!filePath || !existsSync(filePath)) {
    res.writeHead(404);
    res.end(`Not found: ${url.pathname}`);
    return;
  }

  const ext = "." + filePath.split(".").pop();
  res.writeHead(200, {
    "Content-Type": mime[ext] || "application/octet-stream",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
  });
  res.end(readFileSync(filePath));
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/`;
  console.log(`[transport-growth] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[transport-growth] Chrome binary not found");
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
    console.error(`[transport-growth] Timed out waiting for ${browser} report (30s)`);
    shutdown(1);
  }, 30000);
});
