#!/usr/bin/env node
/**
 * Sustained thermal & cooldown protocol runner for unmodified upstream examples
 * (Plan §12.5, §16.4, §16.5; Bead F3D-03.7).
 *
 * Drives an unmodified upstream Three.js example page directly (no benchmark
 * harness injection — harness-driven sustained runs belong to F3D-23.3),
 * samples periodic throughput and OS thermal proxies, enforces cooldown between
 * paired runs, and reports initial-burst vs final-steady-state segments separately.
 */
import { execSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.hdr': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.svg': 'image/svg+xml',
};

export function sampleThermalState() {
  if (os.platform() === 'darwin') {
    try {
      const out = execSync('pmset -g therm', { encoding: 'utf8', timeout: 3000 }).trim();
      const speedMatch = out.match(/CPU_Speed_Limit\s*=\s*(\d+)/);
      const schedMatch = out.match(/CPU_Scheduler_Limit\s*=\s*(\d+)/);
      const availMatch = out.match(/CPU_Available_CPUs\s*=\s*(\d+)/);
      if (speedMatch || schedMatch) {
        return {
          available: true,
          source: 'pmset -g therm',
          cpu_speed_limit: speedMatch ? Number(speedMatch[1]) : null,
          cpu_scheduler_limit: schedMatch ? Number(schedMatch[1]) : null,
          cpu_available_cpus: availMatch ? Number(availMatch[1]) : null,
          reason: null,
        };
      }
      return {
        available: false,
        source: 'pmset -g therm',
        cpu_speed_limit: null,
        reason: out.includes('No thermal warning') ? 'No thermal throttling warning reported by pmset' : 'pmset did not expose numeric thermal throttle limits',
      };
    } catch {
      return { available: false, source: 'pmset -g therm', cpu_speed_limit: null, reason: 'pmset unavailable' };
    }
  }
  return { available: false, source: null, cpu_speed_limit: null, reason: 'OS thermal telemetry not exposed without privileged tooling' };
}

export function median(values) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function summarizeThermalSegments(samples) {
  const valid = samples.filter(s => Number.isFinite(s.fps) && s.fps > 0);
  if (valid.length === 0) {
    return { sample_count: 0, initial_segment_median_fps: null, final_steady_segment_median_fps: null, retention_ratio: null };
  }
  const segLen = Math.max(1, Math.floor(valid.length / 3));
  const initial = valid.slice(0, segLen).map(s => s.fps);
  const steady = valid.slice(valid.length - segLen).map(s => s.fps);
  const initMed = median(initial);
  const steadyMed = median(steady);
  return {
    sample_count: valid.length,
    initial_segment_samples: initial.length,
    final_steady_segment_samples: steady.length,
    initial_segment_median_fps: initMed !== null ? +initMed.toFixed(2) : null,
    final_steady_segment_median_fps: steadyMed !== null ? +steadyMed.toFixed(2) : null,
    retention_ratio: initMed && steadyMed ? +(steadyMed / initMed).toFixed(4) : null,
  };
}

export async function enforceCooldown({ cooldownSeconds, nowFn = Date.now, sleepFn = ms => new Promise(r => setTimeout(r, ms)) }) {
  if (!Number.isFinite(cooldownSeconds) || cooldownSeconds < 0) {
    throw new RangeError(`Invalid cooldownSeconds: ${cooldownSeconds}`);
  }
  const startMs = nowFn();
  const thermalBefore = sampleThermalState();
  if (cooldownSeconds > 0) await sleepFn(cooldownSeconds * 1000);
  const elapsedSeconds = +((nowFn() - startMs) / 1000).toFixed(3);
  const thermalAfter = sampleThermalState();
  return {
    required_seconds: cooldownSeconds,
    actual_seconds: elapsedSeconds,
    enforced: elapsedSeconds >= Math.max(0, cooldownSeconds - 0.05),
    thermal_before: thermalBefore,
    thermal_after: thermalAfter,
  };
}

export async function runThermalSustained({
  exampleRelPath = 'upstream/three.js/examples/webgl_marchingcubes.html',
  durationSeconds = 1200,
  sampleIntervalSeconds = 2,
  cooldownSeconds = 600,
  isDryRun = false,
} = {}) {
  const exampleAbs = path.resolve(REPO_ROOT, exampleRelPath);
  if (!fs.existsSync(exampleAbs)) {
    throw new Error(`Unmodified upstream example not found: ${exampleAbs}`);
  }
  const serveRoot = path.resolve(REPO_ROOT, 'upstream/three.js');
  const urlPath = '/' + path.relative(serveRoot, exampleAbs).split(path.sep).join('/');

  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]);
    const file = path.resolve(serveRoot, '.' + clean);
    if (!file.startsWith(serveRoot) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    const ext = path.extname(file).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const targetUrl = `http://127.0.0.1:${server.address().port}${urlPath}`;

  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_thermal_'));
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu',
    '--window-size=640,480', targetUrl,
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
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = targets.find(t => t.type === 'page');
    if (!page?.webSocketDebuggerUrl) throw new Error('Chrome page target missing');
    browserWs = new WebSocket(wsUrl);
    await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let seq = 1;
    const pend = new Map();
    const consoleErrors = [];
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.method === 'Runtime.exceptionThrown') {
        consoleErrors.push(m.params?.exceptionDetails?.text ?? 'exception');
      }
      if (m.id && pend.has(m.id)) {
        const { res, rej } = pend.get(m.id); pend.delete(m.id);
        if (m.error) rej(new Error(m.error.message)); else res(m.result);
      }
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
      const id = seq++; pend.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params }));
    });
    await send('Runtime.enable');
    // Allow unmodified upstream page to finish initial load & first frames
    await new Promise(r => setTimeout(r, 1200));

    const samples = [];
    const startWall = Date.now();
    const windowMs = Math.max(500, Math.round(sampleIntervalSeconds * 1000));
    while ((Date.now() - startWall) / 1000 < durationSeconds) {
      const ev = await send('Runtime.evaluate', {
        expression: `new Promise(resolve => {
          const t0 = performance.now();
          let frames = 0;
          function tick(now) {
            frames++;
            if (now - t0 >= ${windowMs}) {
              resolve({ frames, elapsedMs: now - t0, fps: +(frames * 1000 / Math.max(now - t0, 1)).toFixed(2) });
            } else {
              requestAnimationFrame(tick);
            }
          }
          requestAnimationFrame(tick);
        })`,
        awaitPromise: true,
        returnByValue: true,
      });
      const val = ev.result?.value ?? { frames: 0, elapsedMs: windowMs, fps: 0 };
      samples.push({
        elapsed_seconds: +((Date.now() - startWall) / 1000).toFixed(2),
        frames: val.frames,
        window_ms: +val.elapsedMs.toFixed(2),
        fps: val.fps,
        load_avg_1m: +os.loadavg()[0].toFixed(2),
        thermal: sampleThermalState(),
      });
    }
    ws.close();

    // Stop page before cooldown so device genuinely rests between paired runs
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    const cooldown = await enforceCooldown({ cooldownSeconds });

    return {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-03-reference-profiles-and-bridge-tmt.7',
      protocol_mode: isDryRun ? 'dry-run-verification' : 'full-sustained-20min',
      scored_eligible: false,
      unmodified_upstream_example: exampleRelPath,
      harness_injected: false,
      configured_duration_seconds: durationSeconds,
      configured_cooldown_seconds: cooldownSeconds,
      host: {
        platform: os.platform(),
        arch: os.arch(),
        load_avg_1m_5m_15m: os.loadavg().map(v => +v.toFixed(2)),
      },
      summary: summarizeThermalSegments(samples),
      cooldown,
      console_errors: consoleErrors,
      samples,
    };
  } finally {
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    try { browserWs?.close(); } catch {}
    try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
    if (proc.exitCode === null) proc.kill('SIGTERM');
    proc.unref();
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const argVal = (flag, def = null) => {
    const i = args.indexOf(flag);
    return i >= 0 && args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : def;
  };
  const dryRun = args.includes('--dry-run');
  const durationSeconds = Number(argVal('--duration-seconds', dryRun ? '6' : '1200'));
  const sampleIntervalSeconds = Number(argVal('--sample-interval-seconds', dryRun ? '1.5' : '10'));
  const cooldownSeconds = Number(argVal('--cooldown-seconds', dryRun ? '2' : '600'));
  const exampleRelPath = argVal('--example', 'upstream/three.js/examples/webgl_marchingcubes.html');
  const outFile = argVal('--out', null);

  const report = await runThermalSustained({
    exampleRelPath,
    durationSeconds,
    sampleIntervalSeconds,
    cooldownSeconds,
    isDryRun: dryRun || durationSeconds < 1200,
  });
  const text = JSON.stringify(report, null, 2) + '\n';
  if (outFile) {
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, text);
  }
  console.log(JSON.stringify({
    protocol_mode: report.protocol_mode,
    example: report.unmodified_upstream_example,
    summary: report.summary,
    cooldown_enforced: report.cooldown.enforced,
    cooldown_actual_seconds: report.cooldown.actual_seconds,
    console_errors: report.console_errors,
    out: outFile,
  }, null, 2));
}
