#!/usr/bin/env node
/**
 * Playwright-free Chrome DevTools Protocol (CDP) real-hardware WebGPU verifier.
 *
 * Uses only Node built-in modules (`node:child_process`, `node:http`, `node:fs`,
 * `node:os`, `node:path`) plus global `fetch` and `WebSocket` (Node >= 22).
 *
 * Purpose:
 * - Acquire a real browser `GPUAdapter` and `GPUDevice` via local headless Chrome.
 * - Validate WGSL shaders via `createShaderModule` + `getCompilationInfo()` +
 *   `pushErrorScope('validation')` on actual Dawn/Metal/Vulkan/D3D12 compilers.
 * - Execute real WebGPU compute and render passes with GPU buffer/pixel readback
 *   and strict uncaptured-error failure gating.
 * - Report hardware vs fallback adapter identity honestly (no fake green results).
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DEFAULT_CHROME_CANDIDATES = [
  process.env.F3D_CHROME_BIN,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
].filter(Boolean);

export function findChromeBinary() {
  for (const candidate of DEFAULT_CHROME_CANDIDATES) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `No Chrome/Chromium binary found. Set F3D_CHROME_BIN or install Chrome. Checked: ${DEFAULT_CHROME_CANDIDATES.join(', ')}`
  );
}

const VERIFY_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>FrankenThreeD Hardware WebGPU Verifier</title></head>
<body>
<canvas id="f3d-canvas" width="256" height="256"></canvas>
<script>
window.__f3dGpuVerify = {
  ready: true,
  deviceCache: null,
  async ensureDevice(options = {}) {
    if (this.deviceCache && !options.fresh) {
      return this.deviceCache;
    }
    if (!navigator.gpu) {
      throw new Error('navigator.gpu is unavailable in this browser context');
    }
    const powerPreference = options.powerPreference || 'high-performance';
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference,
      forceFallbackAdapter: Boolean(options.forceFallbackAdapter),
    });
    if (!adapter) {
      throw new Error('navigator.gpu.requestAdapter() returned null');
    }
    const rawInfo = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : {});
    const fallback = rawInfo?.isFallbackAdapter ?? adapter.isFallbackAdapter;
    const adapterInfo = {
      vendor: rawInfo?.vendor || '',
      architecture: rawInfo?.architecture || '',
      device: rawInfo?.device || '',
      description: rawInfo?.description || '',
      isFallbackAdapter: typeof fallback === 'boolean' ? fallback : null,
    };
    const features = Array.from(adapter.features || []).sort();
    const requiredFeatures = (options.requiredFeatures || []).filter((f) => adapter.features.has(f));
    const device = await adapter.requestDevice({ requiredFeatures });
    const uncapturedErrors = [];
    device.addEventListener('uncapturederror', (event) => {
      uncapturedErrors.push(String(event?.error?.message || event?.error || 'unknown uncaptured error'));
    });
    const limits = {};
    for (const k in device.limits) {
      if (typeof device.limits[k] === 'number') {
        limits[k] = device.limits[k];
      }
    }
    const entry = { adapter, device, adapterInfo, features, limits, uncapturedErrors };
    if (!options.fresh) {
      this.deviceCache = entry;
    }
    return entry;
  },
  async runScoped(fn, options = {}) {
    const ctx = await this.ensureDevice(options);
    const { device, uncapturedErrors } = ctx;
    const beforeUncaptured = uncapturedErrors.length;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('internal');
    let result = null;
    let thrown = null;
    try {
      result = await fn(ctx);
    } catch (err) {
      thrown = String(err?.stack || err?.message || err);
    }
    const internalErr = await device.popErrorScope();
    const oomErr = await device.popErrorScope();
    const validationErr = await device.popErrorScope();
    const newUncaptured = uncapturedErrors.slice(beforeUncaptured);
    const gpuErrors = [];
    if (validationErr) gpuErrors.push('validation: ' + validationErr.message);
    if (oomErr) gpuErrors.push('out-of-memory: ' + oomErr.message);
    if (internalErr) gpuErrors.push('internal: ' + internalErr.message);
    for (const u of newUncaptured) gpuErrors.push('uncaptured: ' + u);
    return {
      ok: !thrown && gpuErrors.length === 0,
      thrown,
      gpuErrors,
      adapterInfo: ctx.adapterInfo,
      result,
    };
  },
};
</script>
</body>
</html>`;

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.eventListeners = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.addEventListener('open', () => resolve());
      ws.addEventListener('error', (err) => reject(new Error(`CDP WebSocket error: ${err?.message || err}`)));
      ws.addEventListener('message', (event) => {
        const msg = JSON.parse(typeof event.data === 'string' ? event.data : Buffer.from(event.data).toString('utf8'));
        if (msg.id !== undefined) {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            if (msg.error) {
              entry.reject(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
            } else {
              entry.resolve(msg.result);
            }
          }
        } else if (msg.method) {
          const listeners = this.eventListeners.get(msg.method);
          if (listeners) {
            for (const cb of listeners) cb(msg.params);
          }
        }
      });
      ws.addEventListener('close', () => {
        for (const [, entry] of this.pending) {
          entry.reject(new Error('CDP WebSocket closed before response'));
        }
        this.pending.clear();
      });
    });
  }

  on(method, cb) {
    if (!this.eventListeners.has(method)) {
      this.eventListeners.set(method, new Set());
    }
    this.eventListeners.get(method).add(cb);
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  close() {
    if (this.ws && this.ws.readyState <= 1) {
      this.ws.close();
    }
  }
}

export async function launchChromeWebGpuSession(options = {}) {
  const chromePath = options.chromePath || findChromeBinary();
  const timeoutMs = options.timeoutMs || 30_000;
  const requireHardware = options.requireHardware ?? false;

  const server = http.createServer((req, res) => {
    if (req.url === '/verify.html' || req.url === '/') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(VERIFY_HTML);
      return;
    }
    res.writeHead(404);
    res.end('not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}/verify.html`;

  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-chrome-gpu-'));
  const chromeArgs = [
    '--headless=new',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
  ];
  if (process.platform === 'darwin') {
    chromeArgs.push('--use-angle=metal');
  } else if (process.platform === 'linux') {
    chromeArgs.push('--enable-features=Vulkan');
  }
  chromeArgs.push('about:blank');

  const child = spawn(chromePath, chromeArgs, { stdio: ['ignore', 'pipe', 'pipe'] });
  let stderrLog = '';

  const debugPort = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`Timed out waiting for Chrome DevTools port (${timeoutMs}ms). stderr:\n${stderrLog}`));
    }, timeoutMs);
    child.stderr.on('data', (chunk) => {
      stderrLog += chunk.toString('utf8');
      const match = stderrLog.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//);
      if (match) {
        clearTimeout(timer);
        resolve(Number(match[1]));
      }
    });
    child.on('exit', (code, signal) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited prematurely (code=${code}, signal=${signal}). stderr:\n${stderrLog}`));
    });
  });

  const targetsResp = await fetch(`http://127.0.0.1:${debugPort}/json/list`, {
    headers: { connection: 'close' },
  });
  const targets = await targetsResp.json();
  let pageTarget = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
  if (!pageTarget) {
    const newResp = await fetch(`http://127.0.0.1:${debugPort}/json/new?${encodeURIComponent(baseUrl)}`, {
      method: 'PUT',
      headers: { connection: 'close' },
    });
    pageTarget = await newResp.json();
  }

  const cdp = new CdpClient(pageTarget.webSocketDebuggerUrl);
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');

  const loadPromise = new Promise((resolve) => cdp.on('Page.loadEventFired', resolve));
  await cdp.send('Page.navigate', { url: baseUrl });
  let loadTimer = null;
  try {
    await Promise.race([
      loadPromise,
      new Promise((_, reject) => {
        loadTimer = setTimeout(() => reject(new Error('Page load timeout')), timeoutMs);
        loadTimer.unref?.();
      }),
    ]);
  } finally {
    if (loadTimer) clearTimeout(loadTimer);
  }

  async function evaluate(expression) {
    const res = await cdp.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      const text = res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'Runtime.evaluate exception';
      throw new Error(text);
    }
    return res.result?.value;
  }

  const probe = await evaluate(`(async () => {
    const ctx = await window.__f3dGpuVerify.ensureDevice(${JSON.stringify({
      requiredFeatures: options.requiredFeatures || [],
      powerPreference: options.powerPreference || 'high-performance',
    })});
    return {
      adapterInfo: ctx.adapterInfo,
      features: ctx.features,
      limits: ctx.limits,
      userAgent: navigator.userAgent,
    };
  })()`);

  if (requireHardware && probe.adapterInfo.isFallbackAdapter !== false) {
    cdp.close();
    child.kill('SIGTERM');
    server.close();
    throw new Error(`Hardware WebGPU could not be confirmed for ${JSON.stringify(probe.adapterInfo)}`);
  }

  async function runGpuScript(asyncFnSource, payload = null, runOptions = {}) {
    const expr = `(async () => {
      const payload = ${JSON.stringify(payload)};
      const userFn = (${asyncFnSource});
      return await window.__f3dGpuVerify.runScoped(async (ctx) => userFn(ctx, payload), ${JSON.stringify(runOptions)});
    })()`;
    return evaluate(expr);
  }

  async function verifyWgslModules(modules) {
    return runGpuScript(
      `async ({ device }, mods) => {
        const results = [];
        for (const mod of mods) {
          device.pushErrorScope('validation');
          const shaderModule = device.createShaderModule({ label: mod.name, code: mod.code });
          const info = await shaderModule.getCompilationInfo();
          const messages = Array.from(info.messages || []).map((m) => ({
            type: m.type,
            lineNum: m.lineNum,
            linePos: m.linePos,
            message: m.message,
          }));
          const errors = messages.filter((m) => m.type === 'error');
          const warnings = messages.filter((m) => m.type === 'warning');
          const pipelineErrors = [];
          if (errors.length === 0 && Array.isArray(mod.computeEntryPoints)) {
            for (const entryPoint of mod.computeEntryPoints) {
              try {
                await device.createComputePipelineAsync({
                  label: mod.name + ':' + entryPoint,
                  layout: 'auto',
                  compute: { module: shaderModule, entryPoint },
                });
              } catch (e) {
                pipelineErrors.push(entryPoint + ': ' + String(e?.message || e));
              }
            }
          }
          const validationErr = await device.popErrorScope();
          results.push({
            name: mod.name,
            ok: errors.length === 0 && pipelineErrors.length === 0 && !validationErr,
            errors,
            warnings,
            pipelineErrors,
            validationError: validationErr ? validationErr.message : null,
          });
        }
        return results;
      }`,
      modules
    );
  }

  async function close() {
    cdp.close();
    if (!child.killed && child.exitCode === null) {
      child.kill('SIGTERM');
      let killTimer = null;
      try {
        await Promise.race([
          new Promise((resolve) => child.once('exit', resolve)),
          new Promise((resolve) => {
            killTimer = setTimeout(() => {
              if (!child.killed && child.exitCode === null) child.kill('SIGKILL');
              resolve();
            }, 1500);
            killTimer.unref?.();
          }),
        ]);
      } finally {
        if (killTimer) clearTimeout(killTimer);
      }
    }
    child.stdout?.destroy();
    child.stderr?.destroy();
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(() => resolve()));
  }

  let documentScript;
  return {
    chromePath,
    adapterInfo: probe.adapterInfo,
    features: probe.features,
    limits: probe.limits,
    userAgent: probe.userAgent,
    async navigate(url, {offline = false, onNewDocument} = {}) {
      if (documentScript) {
        await cdp.send('Page.removeScriptToEvaluateOnNewDocument', {identifier: documentScript});
        documentScript = undefined;
      }
      if (onNewDocument) {
        const script = await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
          source: `(${onNewDocument})();`,
        });
        documentScript = script.identifier;
      }
      await cdp.send('Network.enable');
      await cdp.send('Network.emulateNetworkConditions', {
        offline, latency: 0, downloadThroughput: -1, uploadThroughput: -1,
      });
      const result = await cdp.send('Page.navigate', {url});
      if (result.errorText) throw new Error(`Navigation failed for ${url}: ${result.errorText}`);
    },
    evaluate,
    runGpuScript,
    verifyWgslModules,
    close,
  };
}

export async function runSelfTest() {
  const session = await launchChromeWebGpuSession();
  try {
    // 1. Real compute shader execution + readback
    const computeRes = await session.runGpuScript(`async ({ device }) => {
      const code = \`
        @group(0) @binding(0) var<storage, read_write> outBuf: array<u32>;
        @compute @workgroup_size(16)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          let i = gid.x;
          if (i < 16u) {
            outBuf[i] = i * i + 7u;
          }
        }
      \`;
      const mod = device.createShaderModule({ code });
      const pipe = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' },
      });
      const gpuBuf = device.createBuffer({
        size: 16 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const readBuf = device.createBuffer({
        size: 16 * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: gpuBuf } }],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1);
      pass.end();
      enc.copyBufferToBuffer(gpuBuf, 0, readBuf, 0, 16 * 4);
      device.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const values = Array.from(new Uint32Array(readBuf.getMappedRange()));
      readBuf.unmap();
      gpuBuf.destroy();
      readBuf.destroy();
      return values;
    }`);

    if (!computeRes.ok) {
      throw new Error(`Compute self-test failed: ${JSON.stringify(computeRes)}`);
    }
    const expectedCompute = Array.from({ length: 16 }, (_, i) => i * i + 7);
    if (JSON.stringify(computeRes.result) !== JSON.stringify(expectedCompute)) {
      throw new Error(`Compute mismatch: got ${JSON.stringify(computeRes.result)} expected ${JSON.stringify(expectedCompute)}`);
    }

    // 2. Real render pass pixel output + readback
    const renderRes = await session.runGpuScript(`async ({ device }) => {
      const code = \`
        @vertex fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
          var pos = array<vec2<f32>, 3>(
            vec2<f32>(-1.0, -1.0),
            vec2<f32>(3.0, -1.0),
            vec2<f32>(-1.0, 3.0)
          );
          return vec4<f32>(pos[idx], 0.0, 1.0);
        }
        @fragment fn fs() -> @location(0) vec4<f32> {
          return vec4<f32>(0.25, 0.5, 0.75, 1.0);
        }
      \`;
      const mod = device.createShaderModule({ code });
      const pipe = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: mod, entryPoint: 'vs' },
        fragment: { module: mod, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      });
      const tex = device.createTexture({
        size: [4, 4, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const readBuf = device.createBuffer({
        size: 256 * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: tex.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(pipe);
      pass.draw(3);
      pass.end();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: readBuf, bytesPerRow: 256 }, [4, 4, 1]);
      device.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const px = Array.from(new Uint8Array(readBuf.getMappedRange()).slice(0, 4));
      readBuf.unmap();
      tex.destroy();
      readBuf.destroy();
      return px;
    }`);

    if (!renderRes.ok) {
      throw new Error(`Render self-test failed: ${JSON.stringify(renderRes)}`);
    }
    const [r, g, b, a] = renderRes.result;
    if (Math.abs(r - 64) > 1 || Math.abs(g - 128) > 1 || Math.abs(b - 191) > 1 || a !== 255) {
      throw new Error(`Render pixel mismatch: got [${r},${g},${b},${a}] expected ~[64,128,191,255]`);
    }

    // 3. Negative non-vacuous test: deliberate invalid WGSL MUST fail validation
    const negRes = await session.verifyWgslModules([
      { name: 'deliberate_bad_wgsl', code: '@compute @workgroup_size(1) fn broken() { let x: f32 = 1u; }' },
    ]);
    if (!negRes.ok || negRes.result[0].ok !== false || negRes.result[0].errors.length === 0) {
      throw new Error(`Negative WGSL validation test failed to reject bad shader: ${JSON.stringify(negRes)}`);
    }

    return {
      chromePath: session.chromePath,
      userAgent: session.userAgent,
      adapterInfo: session.adapterInfo,
      featureCount: session.features.length,
      maxComputeWorkgroupStorageSize: session.limits.maxComputeWorkgroupStorageSize,
      maxStorageBuffersPerShaderStage: session.limits.maxStorageBuffersPerShaderStage,
      computeSelfTest: 'PASS (16/16 exact u32 values)',
      renderSelfTest: `PASS (RGBA=[${r},${g},${b},${a}])`,
      negativeValidationTest: `PASS (rejected with ${negRes.result[0].errors.length} WGSL error)`,
    };
  } finally {
    await session.close();
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  runSelfTest()
    .then((summary) => {
      console.log(JSON.stringify(summary, null, 2));
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}
