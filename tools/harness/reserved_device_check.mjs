#!/usr/bin/env node
/**
 * Reserved-device benchmark lock and pre-run hardware/contention check
 * (Plan §12.5, §14.4, §16.4, §16.5; Bead F3D-03.7).
 *
 * Acquires an exclusive lock file, records uptime/load and active GPU/build
 * processes, verifies a non-fallback WebGPU adapter, and blocks scored runs
 * when the host is contended or running a fallback/software adapter.
 */
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { probeChromeCapabilities, probeSafariCapabilities } from './probe_capabilities_cdp.mjs';

function safeExec(cmd) {
  try { return execSync(cmd, { encoding: 'utf8', timeout: 5000 }).trim(); }
  catch { return null; }
}

export function isProcessAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err?.code === 'EPERM';
  }
}

export function acquireReservedDeviceLock(lockPath, { holder = 'f3d-bench', command = process.argv.join(' ') } = {}) {
  const absPath = path.resolve(lockPath);
  const payload = {
    pid: process.pid,
    hostname: os.hostname(),
    holder,
    command,
    acquired_at: new Date().toISOString(),
  };
  try {
    const fd = fs.openSync(absPath, 'wx');
    try {
      fs.writeFileSync(fd, JSON.stringify(payload, null, 2) + '\n', 'utf8');
    } finally {
      fs.closeSync(fd);
    }
  } catch (err) {
    if (err?.code === 'EEXIST') {
      let existing = null;
      try { existing = JSON.parse(fs.readFileSync(absPath, 'utf8')); } catch {}
      const alive = existing ? isProcessAlive(existing.pid) : true;
      const e = new Error(
        `F3D_RESERVED_DEVICE_LOCKED: ${absPath} is already held` +
          (existing ? ` by pid=${existing.pid} (${existing.holder}, alive=${alive}, since=${existing.acquired_at})` : ''),
      );
      e.code = 'F3D_RESERVED_DEVICE_LOCKED';
      e.existing = existing;
      e.holderAlive = alive;
      throw e;
    }
    throw err;
  }
  let released = false;
  return {
    path: absPath,
    payload,
    release() {
      if (released) return;
      released = true;
      try {
        const cur = JSON.parse(fs.readFileSync(absPath, 'utf8'));
        if (cur?.pid === process.pid) fs.rmSync(absPath, { force: true });
      } catch {}
    },
  };
}

export function sampleActiveProcesses() {
  const raw = safeExec('ps -axo pid=,pcpu=,comm=');
  if (!raw) return { sampled: false, reason: 'ps unavailable', top_cpu: [], gpu_or_build: [] };
  const rows = [];
  for (const line of raw.split('\n')) {
    const m = line.trim().match(/^(\d+)\s+([\d.]+)\s+(.+)$/);
    if (!m) continue;
    rows.push({ pid: Number(m[1]), pcpu: Number(m[2]), comm: m[3].trim() });
  }
  rows.sort((a, b) => b.pcpu - a.pcpu);
  const gpuBuildRe = /(cargo|rustc|cc1|clang|lld|chrome|safari|webkit|windowserver|mtlcompiler|blender|node)/i;
  return {
    sampled: true,
    total_processes: rows.length,
    top_cpu: rows.slice(0, 10),
    gpu_or_build: rows.filter(r => gpuBuildRe.test(r.comm) && r.pcpu >= 1.0).slice(0, 20),
  };
}

export function evaluateReservedDevicePolicy({ loadAvg1m, cpuCount, maxLoad1m, capability }) {
  const effectiveMaxLoad = maxLoad1m === undefined && Number.isSafeInteger(cpuCount) && cpuCount > 0
    ? Math.max(4, cpuCount * 0.25) : maxLoad1m;
  const loadKnown = Number.isFinite(loadAvg1m) && loadAvg1m >= 0 &&
    Number.isFinite(effectiveMaxLoad) && effectiveMaxLoad >= 0;
  const contended = loadKnown && loadAvg1m > effectiveMaxLoad;
  const webgpu = capability?.webgpu ?? null;
  const fallbackAdapter = webgpu?.available !== true || webgpu.is_fallback_adapter !== false;
  const reasons = [];
  if (fallbackAdapter) reasons.push('Scoring requires a confirmed hardware WebGPU adapter');
  if (!loadKnown) reasons.push('Missing or invalid host load or threshold');
  if (contended) reasons.push(`Host 1m load (${loadAvg1m}) exceeds uncontended threshold (${effectiveMaxLoad})`);
  return {
    max_load_1m_threshold: effectiveMaxLoad,
    load_avg_1m: loadAvg1m,
    contended,
    fallback_adapter: fallbackAdapter,
    scored_eligible: reasons.length === 0,
    reasons,
  };
}

export async function runReservedDeviceCheck({
  browser = 'chrome',
  lockPath = path.resolve(process.cwd(), '.f3d-bench-device.lock'),
  maxLoad1m = undefined,
  skipProbe = false,
  capabilityOverride = null,
} = {}) {
  const lock = acquireReservedDeviceLock(lockPath, { holder: `reserved-device-check:${browser}` });
  try {
    const loadAvg = os.loadavg().map(v => +v.toFixed(2));
    const cpuCount = os.cpus().length || 1;
    const capability = capabilityOverride ?? (skipProbe
      ? null
      : browser === 'safari'
        ? await probeSafariCapabilities()
        : await probeChromeCapabilities());
    const policy = evaluateReservedDevicePolicy({
      loadAvg1m: loadAvg[0],
      cpuCount,
      maxLoad1m,
      capability,
    });
    return {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-03-reference-profiles-and-bridge-tmt.7',
      browser,
      lock_file: lock.path,
      lock_acquired: true,
      uptime: safeExec('uptime'),
      uptime_seconds: Math.floor(os.uptime()),
      cpu_count: cpuCount,
      load_avg_1m_5m_15m: loadAvg,
      processes: sampleActiveProcesses(),
      policy,
      capability_summary: capability
        ? {
            browser_product: capability.browser?.product ?? null,
            is_fallback_adapter: capability.webgpu?.is_fallback_adapter ?? null,
            adapter_info: capability.webgpu?.adapter_info ?? null,
            features_count: capability.webgpu?.features_count ?? 0,
            f3d_core_capability_record: capability.f3d_core_capability_record ?? null,
          }
        : null,
    };
  } finally {
    lock.release();
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const argVal = (flag, def = null) => {
    const i = args.indexOf(flag);
    return i >= 0 && args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : def;
  };
  const browser = argVal('--browser', 'chrome');
  const outFile = argVal('--out', null);
  const lockPath = argVal('--lock', path.resolve(process.cwd(), '.f3d-bench-device.lock'));
  const maxLoadRaw = argVal('--max-load', null);
  const requireUncontended = args.includes('--require-uncontended');
  const requireHardware = !args.includes('--allow-fallback');

  const report = await runReservedDeviceCheck({
    browser,
    lockPath,
    maxLoad1m: maxLoadRaw !== null ? Number(maxLoadRaw) : undefined,
  });
  const text = JSON.stringify(report, null, 2) + '\n';
  if (outFile) {
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, text);
  }
  console.log(JSON.stringify({
    browser: report.browser,
    load_avg_1m_5m_15m: report.load_avg_1m_5m_15m,
    scored_eligible: report.policy.scored_eligible,
    contended: report.policy.contended,
    fallback_adapter: report.policy.fallback_adapter,
    reasons: report.policy.reasons,
    out: outFile,
  }, null, 2));
  if (requireHardware && report.policy.fallback_adapter) {
    console.error('ERROR: Fallback or missing WebGPU adapter rejected.');
    process.exit(2);
  }
  if (requireUncontended && !report.policy.scored_eligible) {
    console.error(`ERROR: Host is not eligible for scored benchmarks: ${report.policy.reasons.join('; ')}`);
    process.exit(3);
  }
}
