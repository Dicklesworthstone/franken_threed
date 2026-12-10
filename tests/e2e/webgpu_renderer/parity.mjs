// Differential pixel check: the routed general-webgpu WebGPURenderer build vs the
// pinned upstream r186 WebGPURenderer (the same page built without routing) on
// deterministic source scenes, in the same Chromium.
// Usage: node tests/e2e/webgpu_renderer/parity.mjs [--reference webgl] [--force-precompile] [scenario...]
//
// This is a correctness oracle for the new backend, not a performance lane. A
// scenario fails when its candidate errors or its pixels diverge beyond the
// stated budget. `--reference webgl` compares against upstream WebGLRenderer
// instead; that renderer blends in sRGB-encoded space, so translucent scenes
// legitimately differ from both WebGPU renderers.
//
// The installed Chromium predates r186's string form of the identity texture
// view `swizzle: 'rgba'`; an init script removes only that identity value from
// view descriptors in the reference page. The upstream oracle is not edited.
// Headless Chromium here uses SwiftShader (software Vulkan); MSAA is disabled
// in both pages because this SwiftShader build drops sRGB encoding on MSAA
// resolves into reinterpreted canvas views even for raw WebGPU code.
// Selected depth, MRT and clipping cases enable constructor antialias in both
// pages to verify retained4x scene passes through the output pipeline.
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildApplication } from "../../../tools/ingest/build_application.mjs";
import { findChromeBinary } from "./chrome_gpu_verify.mjs";
import { scenarios } from "./scenarios.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const strictIndex = argv.indexOf("--strict");
const strictMode = strictIndex >= 0;
if (strictIndex >= 0) argv.splice(strictIndex, 1);
const directFacadeIndex = argv.indexOf("--direct-facade");
const directFacade = directFacadeIndex >= 0;
if (directFacadeIndex >= 0) argv.splice(directFacadeIndex, 1);
const driverIndex = argv.indexOf("--driver");
const requestedDriver = driverIndex >= 0 ? argv.splice(driverIndex, 2)[1] : "auto";
if (!["auto", "playwright", "cdp"].includes(requestedDriver)) {
  throw new Error("--driver must be auto, playwright, or cdp");
}
const CHANNEL_TOLERANCE = strictMode ? 4 : 12; // 8-bit levels per channel
const PIXEL_BUDGET = strictMode ? 0.001 : 0.02; // --strict matches upstream 0.1% pixel limit

// Override explicit cold-render scenarios to reproduce source precompile gaps.
const forcePrecompileIndex = argv.indexOf("--force-precompile");
const forcePrecompile = forcePrecompileIndex >= 0;
if (forcePrecompile) argv.splice(forcePrecompileIndex, 1);
const refIndex = argv.indexOf("--reference");
const surfaceIndex = argv.indexOf("--surface");
// --surface webgl: routed WebGLRenderer page vs the unchanged upstream WebGLRenderer page.
const surface = surfaceIndex >= 0 ? argv.splice(surfaceIndex, 2)[1] : "webgpu";
if (!["webgpu", "webgl"].includes(surface)) throw new Error("--surface must be webgpu or webgl");
const referenceKind = refIndex >= 0 ? argv.splice(argv.indexOf("--reference"), 2)[1] : surface;
if (!["webgpu", "webgl"].includes(referenceKind)) throw new Error("--reference must be webgpu or webgl");
const out = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "f3d_webgpu_parity_"));
let ownershipMode = "auto-routed-general-webgpu";
if (directFacade) {
  // Explicit harness binding for dynamic scenarios[name] dispatch without
  // weakening production ast_analyzer escape guards. Still asserts isF3DRenderer.
  const harnessDir = path.join(out, "direct_src");
  fs.mkdirSync(harnessDir, { recursive: true });
  const repoRoot = path.resolve(here, "../../..");
  const upstreamUrl = pathToFileURL(path.join(repoRoot, "upstream/three.js")).href;
  const rendererFactoryUrl = pathToFileURL(path.join(repoRoot, "tools/ingest/three_renderer.mjs")).href;
  const runnerUrl = pathToFileURL(path.join(here, "runner.js")).href;
  const isGl = surface === "webgl";
  const importMap = isGl
    ? { "three": `${upstreamUrl}/build/three.module.js`, "three/webgpu": `${upstreamUrl}/build/three.webgpu.js`, "three/addons/": `${upstreamUrl}/examples/jsm/` }
    : { "three": `${upstreamUrl}/build/three.webgpu.js`, "three/webgpu": `${upstreamUrl}/build/three.webgpu.js`, "three/tsl": `${upstreamUrl}/build/three.tsl.js`, "three/addons/": `${upstreamUrl}/examples/jsm/` };
  const entryJs = isGl
    ? `import * as THREE from 'three';
import { SunLight } from 'three/addons/lights/SunLight.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { createWebGLRendererClass, createPMREMGeneratorClass } from ${JSON.stringify(rendererFactoryUrl)};
import { run } from ${JSON.stringify(runnerUrl)};
const F3DWebGLRenderer = createWebGLRendererClass(THREE, { exactBackend: THREE.WebGLRenderer });
const F3DPMREMGenerator = createPMREMGeneratorClass(THREE, { exactBackend: THREE.PMREMGenerator });
run({ ...THREE, WebGLRenderer: F3DWebGLRenderer, PMREMGenerator: F3DPMREMGenerator, SunLight, RectAreaLightUniformsLib }, (canvas) => {
  const r = new F3DWebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  if (r.isF3DRenderer !== true || r.info?.f3d?.route !== 'general-webgpu') throw new Error('Expected new backend general-webgpu');
  return r;
});\n`
    : `import * as THREE from 'three/webgpu';
import { SunLight } from 'three/addons/lights/SunLight.js';
import { SunLightNode } from 'three/addons/lights/SunLightNode.js';
import { createWebGPURendererClass, createPMREMGeneratorClass } from ${JSON.stringify(rendererFactoryUrl)};
import { run } from ${JSON.stringify(runnerUrl)};
const F3DWebGPURenderer = createWebGPURendererClass(THREE, { exactBackend: THREE.WebGPURenderer });
const F3DPMREMGenerator = createPMREMGeneratorClass(THREE, { exactBackend: THREE.PMREMGenerator });
const antialias = ['native_pipeline_msaa_depth', 'native_pipeline_mrt_updates', 'native_clipping_msaa',
  'native_clipping_extensions_msaa', 'native_pipeline_history_accumulation'].includes(location.hash.slice(1));
run({ ...THREE, WebGPURenderer: F3DWebGPURenderer, PMREMGenerator: F3DPMREMGenerator, SunLight, SunLightNode }, (canvas) => {
  const r = new F3DWebGPURenderer({ canvas, antialias });
  if (r.isF3DRenderer !== true || r.info?.f3d?.route !== 'general-webgpu') throw new Error('Expected new backend general-webgpu');
  return r;
});\n`;
  const entryHtml = path.join(harnessDir, `${surface}.html`);
  fs.writeFileSync(path.join(harnessDir, "main.js"), entryJs);
  fs.writeFileSync(entryHtml, `<!DOCTYPE html><html><body style="margin:0;background:#fff"><canvas width="320" height="240"></canvas><script type="importmap">${JSON.stringify({ imports: importMap })}</script><script type="module" src="./main.js"></script></body></html>`);
  await buildApplication(entryHtml, path.join(out, "candidate"));
  ownershipMode = "direct-new-backend-harness";
} else {
  const routed = await buildApplication(path.join(here, `${surface}.html`), path.join(out, "candidate"),
    surface === "webgl" ? { routeWebGLRenderer: true } : { routeWebGPURenderer: true });
  if (!routed.rendererRoute?.routed) throw new Error(`candidate was not routed: ${routed.rendererRoute?.reason} (use --direct-facade for dynamic scenarios[name] differential check)`);
}
await buildApplication(path.join(here, `${referenceKind}.html`), path.join(out, "reference"));

const types = { ".js": "text/javascript", ".mjs": "text/javascript", ".html": "text/html", ".wasm": "application/wasm", ".json": "application/json" };
const server = http.createServer((req, res) => {
  const file = path.resolve(out, "." + decodeURIComponent(new URL(req.url, "http://x").pathname));
  if ((file !== out && !file.startsWith(out + path.sep)) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "content-type": types[path.extname(file)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
}).listen(0, "127.0.0.1");
await new Promise((r) => server.once("listening", r));
const base = `http://127.0.0.1:${server.address().port}`;

async function createCdpDriver() {
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "f3d_parity_cdp_"));
  const proc = spawn(chromeBin, [
    "--headless=new",
    "--remote-debugging-port=0",
    `--user-data-dir=${profileDir}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--enable-unsafe-webgpu",
    "--disable-background-timer-throttling",
    "--window-size=320,240",
    "about:blank",
  ], { stdio: ["ignore", "pipe", "pipe"] });
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("CDP Chrome startup timeout")), 15000);
    timer.unref();
    let errBuf = "";
    proc.stderr.on("data", (c) => {
      errBuf += c.toString();
      const m = errBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    proc.on("exit", (code) => { clearTimeout(timer); reject(new Error(`CDP Chrome exited ${code}: ${errBuf.slice(-300)}`)); });
  });
  const cdpPort = new URL(wsUrl).port;
  const browserWs = new WebSocket(wsUrl);
  await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
  let bid = 1;
  const bpend = new Map();
  browserWs.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && bpend.has(msg.id)) {
      const { res, rej } = bpend.get(msg.id); bpend.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    }
  };
  const bsend = (method, params = {}) => new Promise((res, rej) => {
    const id = bid++; bpend.set(id, { res, rej }); browserWs.send(JSON.stringify({ id, method, params }));
  });
  return {
    name: "chrome-cdp-hardware",
    async capture(url, initScripts) {
      const { targetId } = await bsend("Target.createTarget", { url: "about:blank" });
      const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
      const info = targets.find((t) => t.id === targetId);
      if (!info?.webSocketDebuggerUrl) throw new Error(`CDP target ${targetId} not found`);
      const ws = new WebSocket(info.webSocketDebuggerUrl);
      await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
      let idSeq = 1;
      const pend = new Map();
      const errors = [];
      const failPending = (err) => { for (const { rej } of pend.values()) rej(err); pend.clear(); };
      ws.onclose = () => failPending(new Error("CDP page WebSocket closed unexpectedly"));
      ws.onerror = () => failPending(new Error("CDP page WebSocket error"));
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.id && pend.has(msg.id)) {
          const { res, rej } = pend.get(msg.id); pend.delete(msg.id);
          if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
        } else if (msg.method === "Runtime.exceptionThrown") {
          const d = msg.params.exceptionDetails;
          errors.push((d?.exception?.description ?? d?.text ?? "exception").split("\n")[0]);
        }
      };
      const send = (method, params = {}) => new Promise((res, rej) => {
        const id = idSeq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params }));
      });
      try {
        await send("Page.enable");
        await send("Runtime.enable");
        await send("Emulation.setDeviceMetricsOverride", { width: 320, height: 240, deviceScaleFactor: 1, mobile: false });
        await send("Network.enable");
        await send("Network.setUserAgentOverride", { userAgent: "OpenAI File Downloader, XaiImageApiFetch/1.0" });
        for (const src of initScripts) {
          await send("Page.addScriptToEvaluateOnNewDocument", { source: `(${src})();` });
        }
        await send("Page.navigate", { url });
        const deadline = Date.now() + 20000;
        let state = null;
        while (Date.now() < deadline) {
          const ev = await send("Runtime.evaluate", {
            expression: "window.__f3d && (window.__f3d.pixels || window.__f3d.error) ? { error: window.__f3d.error ?? null, pixels: window.__f3d.pixels ? Array.from(window.__f3d.pixels) : null } : null",
            returnByValue: true,
          });
          if (ev.result?.value) { state = ev.result.value; break; }
          if (errors.length) break;
          await new Promise((r) => setTimeout(r, 40));
        }
        return { pixels: state?.pixels ?? null, error: state?.error ?? errors[0] ?? (state?.pixels ? null : "timeout") };
      } finally {
        ws.close();
        await bsend("Target.closeTarget", { targetId }).catch(() => {});
      }
    },
    async close() {
      try { await Promise.race([bsend("Browser.close"), new Promise((r) => { const t = setTimeout(r, 1000); t.unref(); })]); } catch {}
      try { browserWs.close(); } catch {}
      try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
      if (proc.exitCode === null) {
        proc.kill("SIGTERM");
        const t = setTimeout(() => { if (proc.exitCode === null) proc.kill("SIGKILL"); }, 1000);
        t.unref();
      }
      proc.unref();
    },
  };
}

let driver;
if (requestedDriver === "playwright" || requestedDriver === "auto") {
  try {
    const require = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? "/opt/node-tools/node_modules/");
    const { chromium } = require("playwright");
    const browser = await chromium.launch({
      executablePath: process.env.CHROMIUM_PATH ?? "/opt/pw-browsers/chromium",
      args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    });
    driver = {
      name: "playwright-swiftshader",
      async capture(url, initScripts) {
        const page = await browser.newPage({ viewport: { width: 320, height: 240 },
          userAgent: "OpenAI File Downloader, XaiImageApiFetch/1.0" });
        const errors = [];
        page.on("pageerror", (e) => errors.push(e.message.split("\n")[0]));
        for (const fn of initScripts) await page.addInitScript(fn);
        await page.goto(url);
        const state = await page
          .waitForFunction(() => window.__f3d && (window.__f3d.pixels || window.__f3d.error) && window.__f3d, null, { timeout: 20000 })
          .then((h) => h.jsonValue())
          .catch(() => page.evaluate(() => window.__f3d));
        await page.close();
        return { pixels: state?.pixels ?? null, error: state?.error ?? errors[0] ?? (state?.pixels ? null : "timeout") };
      },
      close: () => browser.close(),
    };
  } catch (err) {
    if (requestedDriver === "playwright") throw err;
    driver = await createCdpDriver();
  }
} else {
  driver = await createCdpDriver();
}

const identitySwizzleShim = () => {
  const createView = GPUTexture.prototype.createView;
  GPUTexture.prototype.createView = function (descriptor) {
    if (descriptor && descriptor.swizzle === "rgba") { descriptor = { ...descriptor }; delete descriptor.swizzle; }
    return createView.call(this, descriptor);
  };
};
async function capture(kind, name) {
  const initScripts = [];
  if (kind === "reference" && referenceKind === "webgpu") initScripts.push(identitySwizzleShim);
  if (kind === "candidate" && WEBGL_ONLY.has(name)) initScripts.push(() => { globalThis.F3D_NO_FALLBACK = true; });
  const html = kind === "candidate" ? `${surface}.html` : `${referenceKind}.html`;
  const query = forcePrecompile ? "?forcePrecompile=1" : "";
  return driver.capture(`${base}/${kind}/${html}${query}#${name}`, initScripts);
}

// Scenarios using WebGPU-build-only classes (node materials, BundleGroup).
const WEBGPU_ONLY = new Set(["node_materials", "pbr_maps_independent", "pbr_maps_updates", "pbr_maps_layers",
  "native_material_lobes", "native_material_lobe_updates", "native_material_relief_maps",
  "native_sprites", "native_sprites_orthographic", "native_sprites_updates", "native_sprites_array_camera",
  "native_tsl_sprites", "native_tsl_sprites_orthographic", "native_tsl_sprites_updates", "native_tsl_sprite_storage",
  "native_render_mips", "native_render_mips_updates",
  "native_matcap_materials", "native_matcap_updates", "native_matcap_instanced",
  "native_tsl_uniforms", "native_tsl_fragment", "native_tsl_object_targets", "native_tsl_double_side_transparency",
  "native_tsl_double_side_normals", "native_tsl_double_side_normals_precompiled",
  "native_tsl_buffer_arrays",
  "native_tsl_cpu_instanced_mesh",
  "native_tsl_instanced_geometry_indexed", "native_tsl_instanced_geometry_interleaved", "native_tsl_instanced_geometry_targets",
  "native_batches_indexed", "native_batches_nonindexed_updates", "native_batches_targets", "native_batches_shadows",
  "native_batches_array_camera", "native_batches_array_camera_msaa",
  "native_wireframe_materials", "native_wireframe_targets", "native_wireframe_instances",
  "native_wireframe_mixed_shadows",
  "native_ordinary_shadow_transitions",
  "native_tsl_shadows", "native_tsl_shadows_basic",
  "native_tsl_shadows_sun", "native_tsl_shadows_spot",
  "native_tsl_shadows_point", "native_tsl_shadows_point_basic",
  "native_tsl_skinning", "native_tsl_skinning_updates", "native_tsl_skinning_shadows",
  "native_tsl_skinning_targets", "native_tsl_skinning_large_palette",
  "native_pipeline_output", "native_pipeline_passes",
  "native_pipeline_msaa_depth",
  "native_pipeline_mrt", "native_pipeline_mrt_updates", "native_pipeline_mrt_extensions",
  "native_clipping_groups", "native_clipping_msaa", "native_clipping_extensions", "native_clipping_extensions_msaa",
  "native_pipeline_history", "native_pipeline_history_resize", "native_pipeline_history_accumulation",
  "native_tsl_morph", "native_tsl_morph_targets", "native_tsl_morph_skinning",
  "native_tsl_morph_instances", "native_tsl_morph_instances_targets",
  "native_tsl_fog", "native_tsl_fog_pipeline", "native_tsl_fog_node", "native_tsl_fog_node_texture",
  "native_tsl_textures", "native_tsl_cube_textures", "native_tsl_texture_updates", "native_tsl_target_texture",
  "native_tsl_texture_loading", "native_tsl_texture_preload",
  "native_tsl_storage", "native_tsl_storage_compute", "native_tsl_storage_targets",
  "native_tsl_storage_instances", "native_tsl_storage_structs", "native_tsl_storage_fifo",
  "native_tsl_storage_instanced_mesh",
  "native_tsl_environment", "native_tsl_scene_environment", "native_tsl_background_blur", "native_tsl_background_nodes",
  "native_tsl_lit_materials", "native_tsl_lit_updates", "native_tsl_lit_textures",
  "native_tsl_pbr_materials", "native_tsl_pbr_updates", "native_tsl_pbr_textures", "native_tsl_source_materials",
  "array_camera_views", "array_camera_dpr", "array_camera_background", "array_camera_overlap",
  "physical_clearcoat_lights", "physical_clearcoat_maps", "physical_clearcoat_emission",
  "physical_specular_factors", "physical_specular_maps", "physical_specular_updates"]);
// WebGLRenderer-only features (r186 WebGPURenderer does not run ShaderMaterial).
const WEBGL_ONLY = new Set(["shader_material", "shader_points", "shaderlib_instanced_buffer_geometry", "shaderlib_batched_mesh", "shaderlib_instanced_morph", "shaderlib_wireframe_alphahash", "shader_uniform_blocks", "shader_integer_attributes", "shaderlib_maps", "shaderlib_physical", "shaderlib_transmission", "shaderlib_pmrem", "shaderlib_pmrem_mesh_root", "shaderlib_shadows", "shaderlib_line_shadows", "shaderlib_vsm_shadows", "shaderlib_clipping", "shaderlib_background_cube", "shaderlib_background_texture", "shaderlib_tone_mapping", "shaderlib_equirect_cube", "shaderlib_skinning", "shaderlib_morph", "shaderlib_area_lights", "shaderlib_before_compile", "shaderlib_sprites", "shader_volume_textures", "shaderlib_indexed_points"]);
const selected = argv.length ? argv : Object.keys(scenarios).filter((n) => surface === "webgpu" ? !WEBGL_ONLY.has(n) : !WEBGPU_ONLY.has(n));
const results = [];
for (const name of selected) {
  const [candidate, reference] = [await capture("candidate", name), await capture("reference", name)];
  const row = { scenario: name, status: "fail" };
  if (reference.error) Object.assign(row, { status: "reference-error", detail: reference.error });
  else if (candidate.error) Object.assign(row, { detail: candidate.error });
  else {
    let over = 0, sum = 0;
    for (let i = 0; i < candidate.pixels.length; i += 4) {
      let worst = 0;
      for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(candidate.pixels[i + c] - reference.pixels[i + c]));
      sum += worst; if (worst > CHANNEL_TOLERANCE) over++;
    }
    const n = candidate.pixels.length / 4;
    Object.assign(row, { mismatched: +(over / n).toFixed(4), meanDiff: +(sum / n).toFixed(2) });
    row.status = over / n <= PIXEL_BUDGET ? "pass" : "fail";
    if (process.env.F3D_PARITY_DUMP) fs.writeFileSync(path.join(process.env.F3D_PARITY_DUMP, `${name}.json`), JSON.stringify({ candidate: candidate.pixels, reference: reference.pixels }));
  }
  results.push(row);
  console.log(JSON.stringify(row));
}
await driver.close();
server.closeAllConnections?.();
server.close();
const failed = results.filter((r) => r.status !== "pass").length;
console.log(`${results.length - failed}/${results.length} scenarios within budget vs upstream ${referenceKind} [driver=${driver.name}, ownership=${ownershipMode}, channelTol=${CHANNEL_TOLERANCE}, pixelBudget=${(PIXEL_BUDGET * 100).toFixed(2)}%]`);
process.exitCode = failed ? 1 : 0;
