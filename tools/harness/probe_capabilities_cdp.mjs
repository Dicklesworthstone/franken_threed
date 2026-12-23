#!/usr/bin/env node
/**
 * Runtime hardware WebGPU & WebGL2 capability probe via zero-dependency Chrome CDP
 * (Plan §12.1, §12.2, §12.5, §16.4; Bead F3D-03.7).
 *
 * Records actual browser/OS build, adapter info, isFallbackAdapter, adapter features,
 * adapter limits, wgslLanguageFeatures, preferred canvas format, WebGL2 context
 * attributes/limits, host concurrency/load, and marks privacy-hidden fields as null
 * with explicit reasons. Never fabricates VRAM or infers driver paths.
 */
import { spawn, execSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

function safeExec(cmd) {
  try { return execSync(cmd, { encoding: 'utf8', timeout: 5000 }).trim(); }
  catch { return null; }
}

const PROBE_EXPR = `(async () => {
        const host = {
          userAgent: navigator.userAgent,
          hardwareConcurrency: navigator.hardwareConcurrency ?? null,
          devicePixelRatio: window.devicePixelRatio ?? null,
          isSecureContext: Boolean(window.isSecureContext),
          crossOriginIsolated: Boolean(window.crossOriginIsolated),
          hasSharedArrayBuffer: typeof SharedArrayBuffer === 'function',
          hasOffscreenCanvas: typeof OffscreenCanvas === 'function',
          hasWebAssembly: typeof WebAssembly === 'object',
          hasWebGPU: Boolean(navigator.gpu),
          hasWebXR: Boolean(navigator.xr),
          hasAudioContext: typeof (window.AudioContext || window.webkitAudioContext) === 'function',
          hasMessageChannel: typeof MessageChannel === 'function',
          hasAbortController: typeof AbortController === 'function',
        };
        let webgpu = { available: false, reason: 'navigator.gpu unavailable' };
        if (navigator.gpu) {
          const adapter = await navigator.gpu.requestAdapter();
          if (!adapter) {
            webgpu = { available: false, reason: 'requestAdapter() returned null' };
          } else {
            const rawInfo = adapter.info ?? {};
            const strOrNull = v => (typeof v === 'string' && v.length > 0) ? v : null;
            const limits = {};
            for (const k in adapter.limits) {
              if (typeof adapter.limits[k] === 'number') limits[k] = adapter.limits[k];
            }
            const features = [...adapter.features].sort();
            const wgslLanguageFeatures = navigator.gpu.wgslLanguageFeatures
              ? [...navigator.gpu.wgslLanguageFeatures].sort()
              : [];
            const reported = rawInfo.isFallbackAdapter ?? adapter.isFallbackAdapter;
            const isFallback = typeof reported === 'boolean' ? reported : null;
            webgpu = {
              available: true,
              is_fallback_adapter: isFallback,
              // The adapter alone cannot establish the device or its load.
              hardware_adapter_confirmed: isFallback === false,
              adapter_info: {
                vendor: strOrNull(rawInfo.vendor),
                type: strOrNull(rawInfo.type),
                architecture: strOrNull(rawInfo.architecture),
                device: strOrNull(rawInfo.device),
                description: strOrNull(rawInfo.description),
                privacy_hidden_reason: (!strOrNull(rawInfo.device) || !strOrNull(rawInfo.description))
                  ? 'Browser omits device/description strings for privacy by default; recorded as null rather than inferred.'
                  : null,
              },
              vram_bytes: null,
              vram_unknown_reason: 'WebGPU does not expose physical VRAM; never inferred from maxBufferSize.',
              preferred_canvas_format: navigator.gpu.getPreferredCanvasFormat?.() ?? null,
              canvas_color_space: (typeof window.matchMedia === 'function' && window.matchMedia('(color-gamut: p3)').matches)
                ? 'display-p3'
                : 'srgb',
              features_count: features.length,
              features,
              wgsl_language_features: wgslLanguageFeatures,
              limits,
            };
          }
        }
        const canvas = document.createElement('canvas');
        const gl = canvas.getContext('webgl2');
        let webgl2 = { available: false };
        if (gl) {
          const dbg = gl.getExtension('WEBGL_debug_renderer_info');
          webgl2 = {
            available: true,
            version: gl.getParameter(gl.VERSION),
            shading_language_version: gl.getParameter(gl.SHADING_LANGUAGE_VERSION),
            vendor: gl.getParameter(gl.VENDOR),
            renderer: gl.getParameter(gl.RENDERER),
            unmasked_vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : null,
            unmasked_renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null,
            context_attributes: gl.getContextAttributes(),
            max_texture_size: gl.getParameter(gl.MAX_TEXTURE_SIZE),
            max_cube_map_texture_size: gl.getParameter(gl.MAX_CUBE_MAP_TEXTURE_SIZE),
            max_3d_texture_size: gl.getParameter(gl.MAX_3D_TEXTURE_SIZE),
            max_array_texture_layers: gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS),
            max_samples: gl.getParameter(gl.MAX_SAMPLES),
            max_color_attachments: gl.getParameter(gl.MAX_COLOR_ATTACHMENTS),
            max_draw_buffers: gl.getParameter(gl.MAX_DRAW_BUFFERS),
            max_uniform_buffer_bindings: gl.getParameter(gl.MAX_UNIFORM_BUFFER_BINDINGS),
            extensions_count: (gl.getSupportedExtensions() ?? []).length,
          };
        }
        return { host, webgpu, webgl2 };
      })()`;

export function toF3dCoreCapabilityRecord(record) {
  const wg = record?.webgpu ?? {};
  const ai = wg.adapter_info ?? {};
  const lim = wg.limits ?? null;
  const osStr = record?.os?.product_version
    ? `${record.os.platform} ${record.os.product_version} (${record.os.build_version ?? 'unknown'})`
    : `${record?.os?.platform ?? 'unknown'} ${record?.os?.release ?? ''}`.trim();
  const browserStr = record?.browser?.product ?? 'unknown';
  return {
    host_environment: `${browserStr} / ${osStr}`,
    webgpu_supported: wg.available === true,
    adapter: {
      vendor: ai.vendor ?? 'unknown',
      architecture: ai.architecture ?? 'unknown',
      device: ai.device ?? 'unknown',
      description: ai.description ?? 'unknown',
      // Core requires a boolean. Keep unknown adapters off hardware-only paths.
      is_fallback_adapter: wg.is_fallback_adapter !== false,
    },
    limits: wg.available === true && lim
      ? {
          max_texture_dimension_2d: lim.maxTextureDimension2D ?? 8192,
          max_buffer_size: lim.maxBufferSize ?? 268435456,
          max_bind_groups: lim.maxBindGroups ?? 4,
          min_uniform_buffer_offset_alignment: lim.minUniformBufferOffsetAlignment ?? 256,
          min_storage_buffer_offset_alignment: lim.minStorageBufferOffsetAlignment ?? 256,
          max_compute_workgroup_storage_size: lim.maxComputeWorkgroupStorageSize ?? 16384,
        }
      : null,
    wgsl_features: Array.isArray(wg.wgsl_language_features) ? [...wg.wgsl_language_features] : [],
    preferred_canvas_format: wg.preferred_canvas_format ?? 'unknown',
    color_space: wg.canvas_color_space ?? 'srgb',
  };
}

function hostEnvelope(browserMeta, { host, webgpu, webgl2 }) {
  const env = {
    schema_version: '1.0.0',
    recorded_at: new Date().toISOString(),
    os: {
      platform: os.platform(),
      release: os.release(),
      arch: os.arch(),
      product_version: process.platform === 'darwin' ? safeExec('sw_vers -productVersion') : os.release(),
      build_version: process.platform === 'darwin' ? safeExec('sw_vers -buildVersion') : os.version(),
    },
    // The lab supplies a stable, non-secret physical asset label. A chip
    // name or a privacy-redacted GPU description cannot identify a machine.
    physical_device_id: process.env.F3D_DEVICE_ID?.trim() || null,
    hardware_model: process.platform === 'darwin'
      ? safeExec('system_profiler SPHardwareDataType -json | plutil -extract SPHardwareDataType.0.machine_name raw -o - -')
      : null,
    cpu_brand: os.cpus()[0]?.model ?? null,
    total_memory_bytes: os.totalmem(),
    uptime_seconds: Math.floor(os.uptime()),
    load_avg_1m_5m_15m: process.platform === 'win32' ? null : os.loadavg(),
    thermal_state: null,
    thermal_unknown_reason: 'Not queried without privileged powermetrics; recorded as null.',
    browser: browserMeta,
    host_capabilities: host,
    webgpu,
    webgl2,
  };
  env.f3d_core_capability_record = toF3dCoreCapabilityRecord(env);
  return env;
}

export async function probeSafariCapabilities() {
  let resolvePayload;
  const done = new Promise(r => { resolvePayload = r; });
  const server = http.createServer((req, res) => {
    const p = (req.url || '/').split('?')[0];
    if (req.method === 'POST' && p === '/result') {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => { res.writeHead(200); res.end('ok'); resolvePayload(JSON.parse(body)); });
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(`<!doctype html><html><body><script type="module">
try {
  const value = await ${PROBE_EXPR};
  await fetch('/result', { method: 'POST', body: JSON.stringify({ ok: true, value }) });
} catch (err) {
  await fetch('/result', { method: 'POST', body: JSON.stringify({ ok: false, error: String(err?.stack ?? err) }) });
}
</script></body></html>`);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/`;
  const proc = spawn('open', ['-a', 'Safari', url], { stdio: 'ignore' });
  proc.unref();
  try {
    const res = await Promise.race([
      done,
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error('Safari probe timeout (30s)')), 30000); t.unref(); }),
    ]);
    if (!res.ok) throw new Error(res.error);
    const ua = res.value.host.userAgent;
    const vm = ua.match(/Version\/([^\s]+)/);
    return hostEnvelope({
      binary_path: '/Applications/Safari.app',
      product: vm ? `Safari/${vm[1]}` : 'Safari',
      user_agent: ua,
    }, res.value);
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

export async function probeChromeCapabilities() {
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_cap_probe_'));
  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end('<!doctype html><html><body><canvas width="64" height="64"></canvas></body></html>');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const probeUrl = `http://127.0.0.1:${server.address().port}/`;
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu',
    '--window-size=640,480', probeUrl,
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  let browserWs;
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('Chrome CDP startup timeout')), 15000);
      t.unref();
      let buf = '';
      proc.stderr.on('data', c => {
        buf += c.toString();
        const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) { clearTimeout(t); resolve(m[1]); }
      });
      proc.on('exit', code => { clearTimeout(t); reject(new Error(`Chrome exited ${code}`)); });
    });
    const port = new URL(wsUrl).port;
    const ver = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = targets.find(t => t.type === 'page');
    if (!page?.webSocketDebuggerUrl) throw new Error('Chrome CDP page target not found');
    browserWs = new WebSocket(wsUrl);
    await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let seq = 1;
    const pend = new Map();
    const failPending = (err) => { for (const { rej } of pend.values()) rej(err); pend.clear(); };
    ws.onclose = () => failPending(new Error('CDP page WebSocket closed unexpectedly'));
    ws.onerror = () => failPending(new Error('CDP page WebSocket error'));
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.id && pend.has(m.id)) {
        const { res, rej } = pend.get(m.id); pend.delete(m.id);
        if (m.error) rej(new Error(m.error.message)); else res(m.result);
      }
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
      const id = seq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params }));
    });
    await send('Page.enable');
    await send('Runtime.enable');
    await new Promise(r => setTimeout(r, 150));
    const ev = await send('Runtime.evaluate', {
      expression: PROBE_EXPR,
      awaitPromise: true,
      returnByValue: true,
    });
    ws.close();
    if (ev.exceptionDetails) throw new Error(ev.exceptionDetails.exception?.description ?? ev.exceptionDetails.text);
    const { host, webgpu, webgl2 } = ev.result.value;
    return hostEnvelope({
      binary_path: chromeBin,
      product: ver.Browser ?? null,
      protocol_version: ver['Protocol-Version'] ?? null,
      v8_version: ver['V8-Version'] ?? null,
      webkit_version: ver['WebKit-Version'] ?? null,
      user_agent: ver['User-Agent'] ?? host.userAgent,
    }, { host, webgpu, webgl2 });
  } finally {
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    try { browserWs?.close(); } catch {}
    try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
    if (proc.exitCode === null) {
      proc.kill('SIGTERM');
      const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
      t.unref();
    }
    proc.unref();
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const outIdx = process.argv.indexOf('--out');
  if (outIdx >= 0 && (!process.argv[outIdx + 1] || process.argv[outIdx + 1].startsWith('--'))) {
    throw new Error('--out requires a file path');
  }
  const brIdx = process.argv.indexOf('--browser');
  const browser = brIdx >= 0 ? process.argv[brIdx + 1] : 'chrome';
  if (!['chrome', 'safari'].includes(browser)) throw new Error('--browser must be chrome or safari');
  const outFile = outIdx >= 0 ? process.argv[outIdx + 1] : null;
  const record = browser === 'safari' ? await probeSafariCapabilities() : await probeChromeCapabilities();
  const text = JSON.stringify(record, null, 2) + '\n';
  if (outFile) {
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, text);
    console.log(`Wrote capability record to ${outFile} (is_fallback_adapter=${record.webgpu.is_fallback_adapter}, features=${record.webgpu.features_count ?? 0})`);
  } else {
    console.log(text);
  }
  if (process.argv.includes('--require-hardware') && (record.webgpu.available !== true || record.webgpu.is_fallback_adapter !== false)) {
    console.error('ERROR: Scoring requires a confirmed hardware WebGPU adapter.');
    process.exit(2);
  }
}
