// Automated Chrome/Safari live E2E runner for F3D-10.7 (jlu.7):
// Verifies preprocessed GLB vs runtime-parsed glTF deep semantic equality,
// asynchronous loader callback order, byte-deduped independent object identity,
// and unseen File-input loading with runtime GLTF/Draco/KTX2 codecs included.
//
// Usage: node tests/e2e/assets/preprocessing.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "10.7");
mkdirSync(evidenceDir, { recursive: true });

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".gltf": "model/gltf+json; charset=utf-8",
  ".bin": "application/octet-stream",
};

// Build authentic multi-file HTTP external glTF + external hero.bin fixture served over HTTP
// so Case 1 compares a genuine external-URI multi-file glTF fetch against single-container GLB!
const HERO_POS = new Float32Array([0.0, 0.5, 0.0, -0.5, -0.5, 0.0, 0.5, -0.5, 0.0]);
const HERO_NORM = new Float32Array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
const HERO_IDX = new Uint16Array([0, 1, 2]);
const HERO_BIN = Buffer.alloc(80);
Buffer.from(HERO_POS.buffer).copy(HERO_BIN, 0);
Buffer.from(HERO_NORM.buffer).copy(HERO_BIN, 36);
Buffer.from(HERO_IDX.buffer).copy(HERO_BIN, 72);
const HERO_GLTF_HTTP = JSON.stringify({
  asset: { version: "2.0", generator: "FrankenThreeD-F3D-10.7-Test" },
  scene: 0,
  scenes: [{ name: "HeroScene", nodes: [0], extras: { author: "f3d", revision: 186 } }],
  nodes: [{ name: "HeroTriangle", mesh: 0, translation: [1.0, 2.0, -3.0] }],
  materials: [{
    name: "HeroPBR",
    pbrMetallicRoughness: {
      baseColorFactor: [0.25, 0.5, 0.75, 1.0],
      metallicFactor: 0.3,
      roughnessFactor: 0.6,
    },
    extras: { tag: "pbr-check" },
  }],
  meshes: [{
    name: "HeroMesh",
    primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }],
  }],
  buffers: [{ byteLength: HERO_BIN.byteLength, uri: "hero.bin" }],
  bufferViews: [
    { buffer: 0, byteOffset: 0, byteLength: 36, target: 34962 },
    { buffer: 0, byteOffset: 36, byteLength: 36, target: 34962 },
    { buffer: 0, byteOffset: 72, byteLength: 6, target: 34963 },
  ],
  accessors: [
    { bufferView: 0, componentType: 5126, count: 3, type: "VEC3", min: [-0.5, -0.5, 0], max: [0.5, 0.5, 0] },
    { bufferView: 1, componentType: 5126, count: 3, type: "VEC3" },
    { bufferView: 2, componentType: 5123, count: 3, type: "SCALAR" },
  ],
});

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
        const outPath = join(evidenceDir, `preprocessing_${browser}.json`);
        writeFileSync(outPath, JSON.stringify(payload, null, 2) + "\n", "utf-8");
        const passedCount = (payload.cases || []).filter((c) => c.passed).length;
        const totalCount = (payload.cases || []).length;
        console.log(
          `[f3d-10.7] ${browser}: ${passedCount}/${totalCount} checks passed -> ${outPath}`
        );
        for (const c of payload.cases || []) {
          console.log(`  - [${c.passed ? "PASS" : "FAIL"}] ${c.case}`);
        }
        if (payload.error) {
          console.error("[f3d-10.7] error:", payload.error);
        }
        shutdown(payload.passed ? 0 : 1);
      } catch (err) {
        console.error("[f3d-10.7] Failed to parse report:", err);
        shutdown(1);
      }
    });
    return;
  }

  if (url.pathname === "/fixtures/hero.gltf") {
    res.writeHead(200, { "Content-Type": MIME[".gltf"] });
    res.end(HERO_GLTF_HTTP);
    return;
  }
  if (url.pathname === "/fixtures/hero.bin") {
    res.writeHead(200, { "Content-Type": MIME[".bin"] });
    res.end(HERO_BIN);
    return;
  }

  let filePath = null;
  if (url.pathname === "/") {
    filePath = join(scriptDir, "index.html");
  } else if (url.pathname.startsWith("/upstream/")) {
    const candidate = resolve(repoRoot, url.pathname.slice(1));
    if (candidate.startsWith(resolve(repoRoot, "upstream")) && existsSync(candidate)) {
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
  console.log(`[f3d-10.7] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-10.7] Chrome binary not found");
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
    console.error(`[f3d-10.7] Timeout waiting for ${browser} report`);
    shutdown(1);
  }, 45_000);
});
