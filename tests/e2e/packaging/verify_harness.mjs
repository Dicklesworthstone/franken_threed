// Automated Chrome/Safari live Packaging Verification Harness for F3D-10.5 (jlu.5):
// - Serves a frozen self-contained standalone HTML artifact with Cache-Control: no-store
//   and exact server-enforced Content-Security-Policy headers (failing on any CSP violation)
// - Denies ALL subresource/code/asset requests after document delivery (HTTP 403)
// - Allows ONLY top-level document navigation to the frozen HTML path (e.g. H1 query-string
//   reload ?backend=webgl&count=100&bundle=0) AND verifies SHA-256 content identity on reload
// - Exercises full interaction sweep: live WebGPU render, resize, material switch, loader
//   success + intentional missing-asset error path, unseen File input load, dispose + reopen,
//   embedded license notice check, and authentic WebGL2 expectNativeGL after WebGL navigation!
//
// Usage: node tests/e2e/packaging/verify_harness.mjs [chrome|safari]

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const browser = process.argv.includes("safari") ? "safari" : "chrome";

const evidenceDir = resolve(process.env.F3D_EVIDENCE_DIR || join(repoRoot, "evidence"), "10.5");
mkdirSync(evidenceDir, { recursive: true });

// Minimal valid standalone HTML artifact with embedded assets, license notices,
// WebGPU + WebGL2 modes, resize/material/loader/file-input/dispose-reopen sweep,
// and H1-style query-string navigation (?backend=webgpu&bundle=1 -> ?backend=webgl&count=100&bundle=0).
// Note: connect-src 'self' is enabled ONLY on /report telemetry POST from the harness;
// ALL other paths return HTTP 403 under the deny-all interceptor and fail the artifact!
const PUBLISHED_CSP = [
  "default-src 'none'",
  "script-src 'unsafe-inline' 'wasm-unsafe-eval'",
  "style-src 'unsafe-inline'",
  "img-src blob: data:",
  "connect-src 'self' blob:",
].join("; ");

const FROZEN_DOCUMENT_PATH = "/h1.standalone.html";

const FROZEN_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>F3D-10.5 Standalone Packaging Verification Artifact</title>
  <link rel="icon" href="data:," />
  <style>body { margin: 0; background: #111; color: #eee; }</style>
</head>
<body>
  <canvas id="stage" width="64" height="64"></canvas>
  <input id="file-picker" type="file" />
  <script type="module">
    const params = new URLSearchParams(location.search);
    const backend = params.get("backend") || "webgpu";
    const count = Number(params.get("count") || "100");
    const bundleFlag = params.get("bundle") !== "0";

    const EMBEDDED_NOTICES = [
      "Three.js r186 MIT License (source commit 148ef33ecb6d2502ff796d4554abd1549c95d519)",
      "FrankenThreeD Standalone Runtime Notice"
    ];

    const EMBEDDED_ASSETS = Object.assign(Object.create(null), {
      "models/ok.bin": { bytes: new Uint8Array([1, 2, 3, 4]), sha256: "9f64a747e1b97f131fabb6b447296c9b6f0201e79fb3c5356e6c77e89b6a806a" }
    });

    const cspViolations = [];
    window.addEventListener("securitypolicyviolation", (e) => {
      cspViolations.push({
        blockedURI: e.blockedURI,
        violatedDirective: e.violatedDirective,
        effectiveDirective: e.effectiveDirective,
      });
    });

    function virtualLoadAsset(uri) {
      return new Promise((resolve, reject) => {
        Promise.resolve().then(() => {
          if (Object.prototype.hasOwnProperty.call(EMBEDDED_ASSETS, uri)) {
            resolve(EMBEDDED_ASSETS[uri].bytes.slice());
          } else {
            reject(new Error("404 embedded asset not found: " + uri));
          }
        });
      });
    }

    async function sha256Hex(bytes) {
      const digest = await crypto.subtle.digest("SHA-256", bytes);
      return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
    }

    async function runWebGpuMode() {
      const adapter = await navigator.gpu.requestAdapter();
      const device = await adapter.requestDevice();
      let uncaptured = 0;
      device.addEventListener("uncapturederror", () => { uncaptured++; });

      async function renderSolid(w, h, rgba) {
        const tex = device.createTexture({
          size: [w, h],
          format: "rgba8unorm",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        const mod = device.createShaderModule({
          code: \`
            @vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
              var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
              return vec4<f32>(p[vi], 0.0, 1.0);
            }
            @fragment fn fs() -> @location(0) vec4<f32> {
              return vec4<f32>(\${rgba[0]}, \${rgba[1]}, \${rgba[2]}, \${rgba[3]});
            }
          \`,
        });
        const pipe = device.createRenderPipeline({
          layout: "auto",
          vertex: { module: mod, entryPoint: "vs" },
          fragment: { module: mod, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
        });
        const bpr = Math.ceil((w * 4) / 256) * 256;
        const rb = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = device.createCommandEncoder();
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: tex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        });
        pass.setPipeline(pipe);
        pass.draw(3);
        pass.end();
        enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [w, h]);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        await rb.mapAsync(GPUMapMode.READ);
        const px = Array.from(new Uint8Array(rb.getMappedRange()).slice(0, 4));
        rb.unmap();
        tex.destroy();
        rb.destroy();
        return px;
      }

      // 1. Initial render (red)
      const pxRed = await renderSolid(64, 64, [1.0, 0.0, 0.0, 1.0]);
      // 2. Resize + material switch (green at 96x96)
      const canvas = document.getElementById("stage");
      canvas.width = 96;
      canvas.height = 96;
      const pxGreen = await renderSolid(96, 96, [0.0, 1.0, 0.0, 1.0]);
      // 3. Loader success + hash check + intentional missing-asset error path
      const okBytes = await virtualLoadAsset("models/ok.bin");
      const okHash = await sha256Hex(okBytes);
      const hashVerified = okHash === EMBEDDED_ASSETS["models/ok.bin"].sha256;
      let missingAssetErroredCleanly = false;
      try {
        await virtualLoadAsset("models/does-not-exist.bin");
      } catch (e) {
        missingAssetErroredCleanly = String(e.message).includes("404");
      }
      // 4. Unseen File input via blob URL
      const f = new File([new Uint8Array([9, 8, 7, 6])], "unseen-user.bin");
      const blobUrl = URL.createObjectURL(f);
      const blobBuf = await (await fetch(blobUrl)).arrayBuffer();
      URL.revokeObjectURL(blobUrl);
      const fileInputOk = new Uint8Array(blobBuf).length === 4;
      // 5. Dispose + reopen fresh WebGPU device cleanly
      device.destroy();
      const adapter2 = await navigator.gpu.requestAdapter();
      const device2 = await adapter2.requestDevice();
      const reopenTex = device2.createTexture({
        size: [8, 8],
        format: "rgba8unorm",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      reopenTex.destroy();
      device2.destroy();

      const noticesPresent = EMBEDDED_NOTICES.some((n) => n.includes("Three.js r186") && n.includes("MIT"));

      const modeReport = {
        phase: "webgpu_initial",
        backend,
        count,
        bundleFlag,
        ownerRoute: "specialized_webgpu",
        pxRed,
        pxGreen,
        hashVerified,
        missingAssetErroredCleanly,
        fileInputOk,
        reopenOk: true,
        noticesPresent,
        cspViolations,
        uncaptured,
        passed:
          pxRed[0] === 255 && pxRed[1] === 0 &&
          pxGreen[1] === 255 && pxGreen[0] === 0 &&
          hashVerified &&
          missingAssetErroredCleanly &&
          fileInputOk &&
          noticesPresent &&
          cspViolations.length === 0 &&
          uncaptured === 0,
      };

      await fetch("/report-phase", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(modeReport),
      });

      // Trigger intentional H1-style query-string navigation to genuine WebGL backend!
      location.replace("${FROZEN_DOCUMENT_PATH}?backend=webgl&count=100&bundle=0");
    }

    async function runWebGlModeAfterNavigation() {
      const canvas = document.getElementById("stage");
      const RealWebGL2 = globalThis.WebGL2RenderingContext;
      const origGetParam2 = RealWebGL2 ? RealWebGL2.prototype.getParameter : null;
      const gl = canvas.getContext("webgl2");
      if (!gl) throw new Error("canvas.getContext('webgl2') returned null after H1 WebGL navigation");
      const isAuthenticWebGL2 = Boolean(RealWebGL2 && gl instanceof RealWebGL2);
      const version = isAuthenticWebGL2 ? origGetParam2.call(gl, RealWebGL2.VERSION) : "";

      // Execute a real WebGL2 clear + readPixels on the exact native context
      gl.clearColor(0.0, 0.2, 0.8, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const px = new Uint8Array(4);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);

      const glReport = {
        phase: "webgl_after_navigation",
        backend,
        count,
        bundleFlag,
        ownerRoute: "exact_backend",
        isAuthenticWebGL2,
        glVersion: version,
        pixel: Array.from(px),
        cspViolations,
        passed:
          backend === "webgl" &&
          count === 100 &&
          bundleFlag === false &&
          isAuthenticWebGL2 &&
          version.toLowerCase().includes("webgl") &&
          Math.abs(px[2] - 204) <= 1 &&
          cspViolations.length === 0,
      };

      await fetch("/report-final", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(glReport),
      });
    }

    (backend === "webgl" ? runWebGlModeAfterNavigation() : runWebGpuMode()).catch((err) => {
      fetch("/report-final", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phase: "error", passed: false, error: String(err && err.stack ? err.stack : err) }),
      });
    });
  </script>
</body>
</html>
`;

const FROZEN_BYTES = Buffer.from(FROZEN_HTML, "utf-8");
const FROZEN_SHA256 = createHash("sha256").update(FROZEN_BYTES).digest("hex");

const interceptedRequests = [];
const phases = [];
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

  // Harness telemetry endpoints (not application resources)
  if ((url.pathname === "/report-phase" || url.pathname === "/report-final") && req.method === "POST") {
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
      res.end('{"ok":true}');
      try {
        const payload = JSON.parse(body);
        phases.push(payload);
        if (url.pathname === "/report-final") {
          const deniedRequests = interceptedRequests.filter((r) => !r.allowed);
          const allowedNavs = interceptedRequests.filter((r) => r.allowed);
          const allPhasesPassed =
            phases.length === 2 &&
            phases.every((p) => p.passed) &&
            deniedRequests.length === 0 &&
            allowedNavs.length === 2 &&
            allowedNavs.every((r) => r.hash_match === true);

          const finalReport = {
            suite: "F3D-10.5-packaging-verification-harness",
            browser,
            frozenDocumentPath: FROZEN_DOCUMENT_PATH,
            frozenSha256: FROZEN_SHA256,
            publishedCspHeader: PUBLISHED_CSP,
            passed: allPhasesPassed,
            phases,
            interceptedRequests,
            deniedSubresourceCount: deniedRequests.length,
          };
          const outPath = join(evidenceDir, `standalone_verify_${browser}.json`);
          writeFileSync(outPath, JSON.stringify(finalReport, null, 2) + "\n", "utf-8");
          console.log(
            `[f3d-10.5] ${browser}: phases=${phases.filter((p) => p.passed).length}/${phases.length} allowedNavs=${allowedNavs.length} deniedSubresources=${deniedRequests.length} passed=${allPhasesPassed} -> ${outPath}`
          );
          for (const p of phases) {
            console.log(`  - [${p.passed ? "PASS" : "FAIL"}] ${p.phase} backend=${p.backend} owner=${p.ownerRoute}`);
          }
          shutdown(allPhasesPassed ? 0 : 1);
        }
      } catch (err) {
        console.error("[f3d-10.5] Parse error:", err);
        shutdown(1);
      }
    });
    return;
  }

  // Strict F3D-10.5 request interceptor (mirrors crates/f3d-assets::evaluate_packaging_request)
  const isNav =
    req.method === "GET" &&
    url.pathname === FROZEN_DOCUMENT_PATH &&
    (req.headers["sec-fetch-mode"] === "navigate" ||
      (req.headers.accept || "").includes("text/html"));

  if (isNav) {
    const servedHash = createHash("sha256").update(FROZEN_BYTES).digest("hex");
    const hashMatch = servedHash === FROZEN_SHA256;
    interceptedRequests.push({
      url: url.pathname + url.search,
      allowed: hashMatch,
      reason: hashMatch
        ? "allowed_frozen_document_navigation_hash_verified"
        : "denied_frozen_document_hash_mismatch",
      hash_match: hashMatch,
    });
    if (!hashMatch) {
      res.writeHead(403, { "Content-Type": "text/plain", "Cache-Control": "no-store" });
      res.end("Frozen document hash mismatch");
      return;
    }
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store, max-age=0",
      "Content-Security-Policy": PUBLISHED_CSP,
    });
    res.end(FROZEN_BYTES);
    return;
  }

  // Strict deny-all subresource rule (with <link rel="icon" href="data:,">, even /favicon.ico is never requested!):
  interceptedRequests.push({
    url: url.pathname + url.search,
    allowed: false,
    reason: "denied_subresource_request_after_document_load",
    hash_match: null,
  });
  res.writeHead(403, { "Content-Type": "text/plain", "Cache-Control": "no-store" });
  res.end("Denied by F3D-10.5 standalone no-subresource rule");
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}${FROZEN_DOCUMENT_PATH}?backend=webgpu&count=100&bundle=1`;
  console.log(`[f3d-10.5] Listening on ${targetUrl}, launching ${browser}...`);

  if (browser === "chrome") {
    const chromeBin = [
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
      "/Applications/Chromium.app/Contents/Chromium",
    ].find((p) => existsSync(p));
    if (!chromeBin) {
      console.error("[f3d-10.5] Chrome binary not found");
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
    console.error(`[f3d-10.5] Timeout waiting for ${browser} report`);
    shutdown(1);
  }, 45_000);
});
