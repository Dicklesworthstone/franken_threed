import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { toF3dCoreCapabilityRecord } from './probe_capabilities_cdp.mjs';
import { acquireReservedDeviceLock, evaluateReservedDevicePolicy, runReservedDeviceCheck } from './reserved_device_check.mjs';
import { enforceCooldown, summarizeThermalSegments } from './thermal_sustained.mjs';

const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');

test('benchmarks/devices-v1.json covers six hardware families and separates browser and OS lanes', () => {
  const manifest = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/devices-v1.json'), 'utf8'));
  const groups = new Set(manifest.strata.filter(s => s.required).map(s => s.stratum_group));
  for (const requiredGroup of ['m4-mac', 'm5-mac', 'iphone-17-pro-max', 'ipad-pro-m4', 'nvidia-discrete', 'amd-discrete']) {
    assert.ok(groups.has(requiredGroup), `missing required stratum group: ${requiredGroup}`);
  }
  const ids = new Set(manifest.strata.map(s => s.id));
  assert.equal(ids.size, manifest.strata.length);
  for (const browser of ['chrome', 'safari']) {
    assert.ok(ids.has(`macos-apple-m4-${browser}`));
    assert.ok(ids.has(`ipados-ipad-pro-m4-${browser}`));
  }
  assert.ok(ids.has('ios-iphone-17-pro-max-safari'));
  assert.ok(ids.has('ios-iphone-17-pro-max-chrome'));
  assert.ok(ids.has('macos-apple-m5-ultra-chrome'));
  assert.ok(ids.has('macos-apple-m5-ultra-safari'));
  assert.ok(ids.has('windows-nvidia-discrete-chrome'));
  assert.ok(ids.has('linux-nvidia-discrete-chrome'));
  assert.ok(ids.has('windows-amd-discrete-chrome'));
  assert.ok(ids.has('linux-amd-discrete-chrome'));
  for (const s of manifest.strata) {
    assert.ok(!(s.id.includes('windows') && s.id.includes('safari')), `forbidden Safari-on-Windows stratum: ${s.id}`);
    if (s.status.startsWith('missing-') && s.required) {
      assert.equal(s.capability_record, null);
      assert.equal(s.is_fallback_adapter, null);
      assert.ok(typeof s.outstanding_obligation === 'string' && s.outstanding_obligation.length > 10, `missing obligation note on ${s.id}`);
    }
  }
  assert.equal(manifest.mobile_thermal_protocol.sustained_duration_seconds, 1200);
  assert.equal(manifest.mobile_thermal_protocol.cooldown_between_paired_runs_seconds, 600);
});

test('primary targets follow the frozen corpus without relabeling earlier observations', () => {
  const read = name => fs.readFileSync(path.join(REPO_ROOT, 'benchmarks', name), 'utf8');
  const matrix = JSON.parse(read('devices-v2.json'));
  const targets = JSON.parse(read('headline.toml').match(/^primary_strata = (.+)$/m)[1]);
  assert.deepEqual(Object.keys(matrix.primary), targets);
  const prior = JSON.parse(read('devices-v1.json')).strata.map(row => row.id);
  const budgets = JSON.parse(read('protocol-v1.json')).tail_and_responsiveness_budgets_per_stratum;
  const carry = Object.values(matrix.primary).map(row => row.v1_budget).filter(Boolean);
  for (const id of carry) assert.ok(budgets[id]);
  assert.equal(matrix.primary['m5-macbook-chrome'].v1_budget, null);
  assert.equal(matrix.primary['m5-macbook-safari'].v1_budget, null);
  assert.deepEqual([...carry, ...matrix.supplemental, ...matrix.optional, ...matrix.historical_diagnostics].sort(), prior.sort());
});

test('primary hardware checks require both browsers on one M5 MacBook and separate discrete vendors', async () => {
  const gpu = {available: true, is_fallback_adapter: false, adapter_info: {vendor: 'apple'}};
  const mac = {physical_device_id: 'lab-a', hardware_model: 'MacBook Pro', cpu_brand: 'Apple M5',
    os: {platform: 'darwin', build_version: '26A434'}, browser: {product: 'Chrome/159.0'}, webgpu: gpu,
    load_avg_1m_5m_15m: [1, 2, 3]};
  const safari = {...mac, browser: {product: 'Safari/27.0'}};
  const check = (capability, companion, stratum = 'm5-macbook-chrome', loadAvg1m = 1) =>
    evaluateReservedDevicePolicy({loadAvg1m, cpuCount: 16, capability, companion, stratum}).scored_eligible;
  assert.equal(check(mac, safari), true);
  assert.equal(check(safari, mac, 'm5-macbook-safari'), true);
  assert.equal(check(mac, {...safari, load_avg_1m_5m_15m: [100]}), false);
  assert.equal(check(mac, {...safari, load_avg_1m_5m_15m: null}), false);
  const lockPath = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'f3d_lock_test_')), '.f3d-bench-device.lock');
  const simulated = await runReservedDeviceCheck({lockPath, capabilityOverride: mac, stratum: 'm5-macbook-chrome', companion: safari});
  assert.equal(simulated.policy.scored_eligible, false);
  assert.equal(simulated.capability_source, 'fixture');
  assert.equal(check(mac, safari, undefined, 50), false);
  const capture = path.join(REPO_ROOT, 'evidence/03.7/chrome_metal3_capabilities.json');
  if (fs.existsSync(capture)) assert.equal(check(JSON.parse(fs.readFileSync(capture)), safari), false);
  for (const other of [null, {...mac, hardware_model: 'Mac Studio'}, {...mac, cpu_brand: 'Apple M5 Ultra'},
    {...mac, physical_device_id: 'lab-b'}, {...mac, physical_device_id: ''}, safari,
    {...mac, physical_device_id: 123}, {...mac, browser: {product: 'Chrome/beta/150'}},
    {...mac, os: {...mac.os, build_version: '23'}}, {...mac, browser: {product: 3}},
    {...mac, webgpu: {...gpu, is_fallback_adapter: true}}]) {
    assert.equal(check(other, safari), false);
    assert.equal(check(safari, other, 'm5-macbook-safari'), false);
  }
  const phone = {...safari, hardware_model: 'iPhone 17 Pro Max', is_physical: true,
    os: {platform: 'ios', build_version: '24B1'}};
  assert.equal(check(phone, null, 'iphone-17-pro-max-safari'), true);
  for (const other of [{...phone, is_physical: false}, {...phone, hardware_model: 'iPad Pro'},
    {...phone, browser: mac.browser}]) assert.equal(check(other, null, 'iphone-17-pro-max-safari'), false);
  const pc = {...mac, hardware_model: null, cpu_brand: null, os: {platform: 'win32', build_version: '10.0.1'},
    webgpu: {...gpu, adapter_info: {vendor: 'nvidia', type: 'discrete-gpu'}}};
  assert.equal(check(pc, null, 'windows-nvidia-chrome'), true);
  assert.equal(check(pc, null, 'windows-amd-chrome'), false);
  pc.webgpu.adapter_info.vendor = 'amd';
  assert.equal(check(pc, null, 'windows-amd-chrome'), true);
  pc.webgpu.adapter_info.type = null;
  assert.equal(check(pc, null, 'windows-amd-chrome'), false);
  assert.equal(check(pc, null, 'linux-amd-discrete-chrome'), false);
});

test('missing adapter flags or invalid load samples cannot qualify a run', () => {
  const valid = {loadAvg1m: 1, cpuCount: 16, capability: {webgpu: {available: true, is_fallback_adapter: false}}};
  assert.equal(evaluateReservedDevicePolicy(valid).host_ready, true);
  assert.equal(evaluateReservedDevicePolicy(valid).scored_eligible, false);
  for (const flag of [undefined, null, 0, 'false', true]) {
    const capability = {webgpu: {available: true, is_fallback_adapter: flag}};
    assert.equal(evaluateReservedDevicePolicy({...valid, capability}).host_ready, false);
    assert.equal(toF3dCoreCapabilityRecord(capability).adapter.is_fallback_adapter, true);
  }
  for (const sample of [undefined, NaN, null, -1, Infinity]) {
    assert.equal(evaluateReservedDevicePolicy({...valid, loadAvg1m: sample}).host_ready, false);
  }
  assert.equal(evaluateReservedDevicePolicy({...valid, cpuCount: undefined}).host_ready, false);
  assert.equal(evaluateReservedDevicePolicy({...valid, maxLoad1m: NaN}).host_ready, false);
  assert.equal(evaluateReservedDevicePolicy({...valid, loadAvg1m: 10}).host_ready, false);
});

test('CapabilityRecord mapping preserves unknown fields without inventing VRAM and validates real Chrome/Safari captures', () => {
  for (const file of ['evidence/03.7/chrome_metal3_capabilities.json', 'evidence/03.7/safari_metal_capabilities.json']) {
    const abs = path.join(REPO_ROOT, file);
    if (!fs.existsSync(abs)) continue;
    const raw = JSON.parse(fs.readFileSync(abs, 'utf8'));
    assert.equal(raw.webgpu.vram_bytes, null, `${file} must not fabricate VRAM`);
    assert.ok(typeof raw.webgpu.vram_unknown_reason === 'string' && raw.webgpu.vram_unknown_reason.length > 0);
    assert.equal(raw.webgpu.is_fallback_adapter, false);

    const core = toF3dCoreCapabilityRecord(raw);
    assert.equal(core.webgpu_supported, true);
    assert.equal(core.adapter.is_fallback_adapter, false);
    assert.equal(typeof core.host_environment, 'string');
    assert.ok(core.limits && Number.isInteger(core.limits.max_texture_dimension_2d));
    assert.ok(core.limits.max_buffer_size >= 268435456);
    assert.ok(Array.isArray(core.wgsl_features));
    assert.ok(!('vram_bytes' in core), 'f3d-core CapabilityRecord must not include derived VRAM');
  }
});

test('reserved-device lock enforces mutual exclusion and policy rejects fallback adapters & contended loads', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d_lock_test_'));
  const lockPath = path.join(tmpDir, '.f3d-bench-device.lock');
  const lock1 = acquireReservedDeviceLock(lockPath, { holder: 'test-1' });
  try {
    assert.throws(
      () => acquireReservedDeviceLock(lockPath, { holder: 'test-2' }),
      err => err.code === 'F3D_RESERVED_DEVICE_LOCKED' && err.holderAlive === true,
    );
  } finally {
    lock1.release();
  }
  // Re-acquiring after release succeeds cleanly
  const lock2 = acquireReservedDeviceLock(lockPath, { holder: 'test-3' });
  lock2.release();
  fs.rmSync(tmpDir, { recursive: true, force: true });

  const fallbackPolicy = evaluateReservedDevicePolicy({
    loadAvg1m: 1.0,
    cpuCount: 16,
    capability: { webgpu: { available: true, is_fallback_adapter: true } },
  });
  assert.equal(fallbackPolicy.fallback_adapter, true);
  assert.equal(fallbackPolicy.scored_eligible, false);

  const contendedPolicy = evaluateReservedDevicePolicy({
    loadAvg1m: 45.0,
    cpuCount: 16,
    capability: { webgpu: { available: true, is_fallback_adapter: false } },
  });
  assert.equal(contendedPolicy.contended, true);
  assert.equal(contendedPolicy.scored_eligible, false);

  const cleanPolicy = evaluateReservedDevicePolicy({
    loadAvg1m: 1.5,
    cpuCount: 16,
    capability: { webgpu: { available: true, is_fallback_adapter: false } },
  });
  assert.equal(cleanPolicy.host_ready, true);
  assert.equal(cleanPolicy.scored_eligible, false);
});

test('thermal sustained runner reports initial vs final steady segments and enforces cooldown', async () => {
  const seg = summarizeThermalSegments([
    { fps: 120 }, { fps: 118 }, { fps: 115 },
    { fps: 105 }, { fps: 102 }, { fps: 100 },
    { fps: 92 }, { fps: 90 }, { fps: 91 },
  ]);
  assert.equal(seg.sample_count, 9);
  assert.equal(seg.initial_segment_median_fps, 118);
  assert.equal(seg.final_steady_segment_median_fps, 91);
  assert.ok(seg.retention_ratio > 0.76 && seg.retention_ratio < 0.78);

  let fakeNow = 1000;
  const cd = await enforceCooldown({
    cooldownSeconds: 10,
    nowFn: () => fakeNow,
    sleepFn: async ms => { fakeNow += ms; },
  });
  assert.equal(cd.enforced, true);
  assert.equal(cd.actual_seconds, 10);
});
