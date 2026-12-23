#!/usr/bin/env node
/**
 * Reference recipe validator and R0/R1/R2 equivalence + calibration runner
 * (Plan §15.3–§15.6, §16.6; Bead F3D-03.3).
 */
import { createHash } from 'node:crypto';
import { spawn, spawnSync } from 'node:child_process';
import { isDeepStrictEqual } from 'node:util';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { findChromeBinary } from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';
import { buildInstrumentedExample } from '../../tests/e2e/webgpu_renderer/offscreen_lane_validate.mjs';
import { validateH2State } from '../../tests/e2e/webgpu_renderer/h2_reference_probe.mjs';
import { findInspectorControl } from '../../tests/e2e/h1/h1_interaction_helper.mjs';
import { acquireReservedDeviceLock, evaluateReservedDevicePolicy } from './reserved_device_check.mjs';
import { probeChromeCapabilities } from './probe_capabilities_cdp.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const COMMIT = '148ef33ecb6d2502ff796d4554abd1549c95d519';

function headline(repoRoot) {
  const text = fs.readFileSync(path.join(repoRoot, 'benchmarks/headline.toml'), 'utf8');
  if (!text.includes(`upstream_source_commit = "${COMMIT}"`)) throw new Error('Wrong r186 source pin');
  const byId = new Map();
  for (const section of text.split(/^\[\[cases\]\]$/m).slice(1)) {
    const {id, entry, blob_sha1} = Object.fromEntries([...section.matchAll(/^(id|entry|blob_sha1) = "([^"]+)"$/gm)]
      .map(([, key, value]) => [key, value]));
    if (!/^H[1-8]$/.test(id) || byId.has(id) || !entry || !blob_sha1) throw new Error('Invalid headline case');
    byId.set(id, {entry, blob_sha1});
  }
  if (byId.size !== 8) throw new Error('Expected all eight frozen headline cases');
  return byId;
}

export const ALLOWED_R1_TRANSFORMS = Object.freeze([
  'compile-warmup',
  'bundle-group',
  'instanced-or-batched-mesh',
  'static-geometry-merge',
  'resource-sharing',
  'frustum-culled-tuning',
  'hoist-frame-allocations',
]);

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

export function gitBlobSha1(bytes) {
  const header = Buffer.from(`blob ${bytes.length}\0`, 'utf8');
  return createHash('sha1').update(header).update(bytes).digest('hex');
}

export function validateManifestObject(manifest, { repoRoot = REPO_ROOT } = {}) {
  const errors = [];
  if (!manifest || typeof manifest !== 'object') return ['manifest must be an object'];
  const expected = headline(repoRoot).get(manifest.case_id);
  if (!expected) {
    errors.push(`unexpected case_id: ${manifest.case_id}`);
  } else if (expected.entry !== manifest.r0_entry || expected.blob_sha1 !== manifest.r0_blob_sha1) {
    errors.push(`R0 entry or pin differs from the frozen corpus for ${manifest.case_id}`);
  }
  const r0Abs = manifest.r0_entry ? path.resolve(repoRoot, manifest.r0_entry) : null;
  if (!r0Abs || !fs.existsSync(r0Abs)) {
    errors.push(`missing r0_entry on disk: ${manifest.r0_entry}`);
  } else {
    const actualSha1 = gitBlobSha1(fs.readFileSync(r0Abs));
    if (manifest.r0_blob_sha1 && actualSha1 !== manifest.r0_blob_sha1) {
      errors.push(`r0_blob_sha1 mismatch for ${manifest.case_id}: expected ${manifest.r0_blob_sha1}, got ${actualSha1}`);
    }
  }
  if (!Array.isArray(manifest.applied_transforms)) {
    errors.push(`applied_transforms must be an array on ${manifest.case_id}`);
  } else {
    for (const t of manifest.applied_transforms) {
      if (!ALLOWED_R1_TRANSFORMS.includes(t.id)) {
        errors.push(`disallowed R1 transform "${t.id}" on ${manifest.case_id}`);
      }
      if (manifest.case_id === 'H1' && t.id === 'bundle-group') {
        errors.push('H1 must not double-apply bundle-group (already a source control)');
      }
      if (!t.rationale || typeof t.rationale !== 'string') {
        errors.push(`missing rationale for transform "${t.id}" on ${manifest.case_id}`);
      }
    }
  }
  if (manifest.r1_status === 'authored') {
    const r1Abs = manifest.r1_entry ? path.resolve(repoRoot, manifest.r1_entry) : null;
    if (!r1Abs || !fs.existsSync(r1Abs)) {
      errors.push(`missing authored r1_entry: ${manifest.r1_entry}`);
    } else if (r0Abs && fs.existsSync(r0Abs)) {
      const r0Text = fs.readFileSync(r0Abs, 'utf8');
      const r1Text = fs.readFileSync(r1Abs, 'utf8');
      if (r0Text === r1Text) errors.push(`authored r1_entry for ${manifest.case_id} is byte-identical to R0`);
    }
  } else if (manifest.r1_status !== 'identical-to-r0-already-optimized') {
    errors.push(`invalid r1_status: ${manifest.r1_status}`);
  }
  if (!['same-as-r0-already-webgpu', 'missing-reference', 'authored'].includes(manifest.r2_status)) {
    errors.push(`invalid r2_status: ${manifest.r2_status}`);
  }
  if (!manifest.r2_reason || typeof manifest.r2_reason !== 'string') {
    errors.push(`missing r2_reason on ${manifest.case_id}`);
  }
  if (!manifest.observation_contract_checklist || manifest.observation_contract_checklist.preserves_pixels !== true) {
    errors.push(`observation_contract_checklist must assert preserves_pixels=true on ${manifest.case_id}`);
  }
  return errors;
}

export function validateReferenceManifests({ repoRoot = REPO_ROOT, caseIds } = {}) {
  const corpus = headline(repoRoot);
  const cases = caseIds ?? [...corpus.keys()];
  if (!cases.length || new Set(cases).size !== cases.length || cases.some(id => !corpus.has(id)))
    throw new Error('Expected unique case IDs from benchmarks/headline.toml');
  const results = [];
  const allErrors = [];
  const missing = [];
  for (const id of cases) {
    const manifestPath = path.join(repoRoot, 'benchmarks/references', id, 'r1.manifest.json');
    if (!fs.existsSync(manifestPath)) {
      missing.push(id);
      continue;
    }
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    const errors = validateManifestObject(manifest, { repoRoot });
    if (manifest.case_id !== id) errors.push(`Expected ${id} in ${manifestPath}`);
    const r0Abs = path.resolve(repoRoot, manifest.r0_entry);
    const r1Abs = manifest.r1_entry ? path.resolve(repoRoot, manifest.r1_entry) : null;
    results.push({
      case_id: id,
      manifest_path: path.relative(repoRoot, manifestPath),
      r0_sha1: fs.existsSync(r0Abs) ? gitBlobSha1(fs.readFileSync(r0Abs)) : null,
      r1_sha1: r1Abs && fs.existsSync(r1Abs) ? gitBlobSha1(fs.readFileSync(r1Abs)) : null,
      manifest,
      errors,
    });
    allErrors.push(...errors);
  }
  return { valid: allErrors.length === 0, complete: !missing.length && !allErrors.length,
    missing, errors: allErrors, cases: results };
}

/**
 * Frozen selection rule from benchmarks/calibration-v1.md:
 * Select the eligible variant with highest median throughput whose 95% CI does
 * not overlap the runner-up's 95% CI; otherwise tie-break to the simpler tier
 * (R0 < R1 < R2).
 */
export function selectReferenceConfiguration(candidates) {
  const tierRank = { R0: 0, R1: 1, R2: 2 };
  const eligible = candidates.filter(c => Object.hasOwn(tierRank, c.tier) && c.eligible === true &&
    [c.median_fps, c.ci_low, c.ci_high].every(n => Number.isFinite(n) && n > 0) &&
    c.ci_low <= c.median_fps && c.median_fps <= c.ci_high);
  if (eligible.length === 0) {
    return { selected: null, reason: 'No eligible configuration passed equivalence & timing.' };
  }
  const byMedianDesc = [...eligible].sort((a, b) => b.median_fps - a.median_fps || (tierRank[a.tier] ?? 9) - (tierRank[b.tier] ?? 9));
  const best = byMedianDesc[0];
  if (byMedianDesc.length === 1) {
    return { selected: best.tier, reason: `Sole eligible configuration (${best.tier}, median ${best.median_fps} fps).` };
  }
  const runnerUp = byMedianDesc[1];
  const nonOverlapping = best.ci_low > runnerUp.ci_high;
  if (nonOverlapping) {
    return {
      selected: best.tier,
      reason: `${best.tier} (${best.median_fps} fps, 95% CI [${best.ci_low}, ${best.ci_high}]) strictly exceeds runner-up ${runnerUp.tier} (${runnerUp.median_fps} fps, 95% CI [${runnerUp.ci_low}, ${runnerUp.ci_high}]) with non-overlapping 95% CIs.`,
    };
  }
  const simplest = eligible.filter(c => c.ci_high >= best.ci_low)
    .sort((a, b) => tierRank[a.tier] - tierRank[b.tier])[0];
  return {
    selected: simplest.tier,
    reason: `95% CIs overlap (${best.tier} [${best.ci_low}, ${best.ci_high}] vs ${runnerUp.tier} [${runnerUp.ci_low}, ${runnerUp.ci_high}]); tie-breaking to simpler configuration ${simplest.tier} per calibration-v1.md.`,
  };
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function bootstrapMedianCI(values, resamples = 4000) {
  if (values.length === 0) return { median: null, ci_low: null, ci_high: null };
  let seed = 0x1337c0de;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 0x100000000; };
  const meds = [];
  for (let r = 0; r < resamples; r++) {
    const sample = [];
    for (let i = 0; i < values.length; i++) sample.push(values[Math.floor(rand() * values.length)]);
    meds.push(median(sample));
  }
  meds.sort((a, b) => a - b);
  return {
    median_fps: median(values),
    ci_low: meds[Math.floor(0.025 * resamples)],
    ci_high: meds[Math.floor(0.975 * resamples)],
  };
}

// Runs inside the pinned application. Its clock is deterministic. Elapsed
// time must come from the real clock captured by the offscreen lane.
async function runHalf(id, check, findControl, validateH2) {
  const {measureCompletedFrames, completeWebGPU, completeWebGL2} = await import('/__lane__/completion_lane.mjs');
  const app = window.__laneApp ?? window.h2Reference;
  const {renderer, THREE} = app;
  await (app.ready ?? app.assets);
  if (document.hidden) throw new Error('Hidden reference document');
  const {width, height} = renderer.domElement;
  if (width !== 640 || height !== 480) throw new Error('Unexpected reference dimensions');
  const gpu = id !== 'H2';
  if (gpu) await renderer.init();
  const device = renderer.backend?.device;
  const gl = gpu ? null : renderer.getContext();
  const errors = [];
  if (gpu) {
    if (!device || device.adapterInfo?.isFallbackAdapter !== false) throw new Error('Unconfirmed hardware WebGPU device');
    device.addEventListener('uncapturederror', e => errors.push(e.error.message));
  } else if (!(gl instanceof WebGL2RenderingContext)) throw new Error('Missing WebGL2');
  const debug = gl?.getExtension('WEBGL_debug_renderer_info');
  const adapter = gpu ? [device.adapterInfo.vendor, device.adapterInfo.architecture]
    : [debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL)];
  if (!adapter[0] || /swiftshader|llvmpipe|software/i.test(adapter[0])) throw new Error('Unconfirmed hardware adapter');
  const target = gpu ? new THREE.RenderTarget(width, height, {
    colorSpace: THREE.NoColorSpace, samples: renderer.samples || 0, depthBuffer: true, stencilBuffer: false,
  }) : app.offscreen();
  if (gpu) renderer.setOutputRenderTarget(target);
  const controls = id === 'H1' ? ['dynamic', 'render bundle', 'webgpu'].map(label => {
    const input = findControl(document, label).checkbox;
    if (!input) throw new Error('Missing Inspector control ' + label);
    if (label === 'dynamic' && !input.checked) input.click();
    if (!input.checked) throw new Error('Inactive Inspector control ' + label);
    return label;
  }) : Array.from(document.querySelectorAll('.lil-gui button, .lil-gui .name, .list-item-row'), e => e.textContent.trim());
  const initial = id === 'H1' ? app.state() : null;
  const complete = () => gpu ? completeWebGPU(device) : completeWebGL2(gl);
  let frames = 0;
  const update = () => { window.__f3dClock.advance(); app.step(); frames++; };
  const checkpoints = [];
  const lane = {update, complete, now: window.__f3dClock.realNow, api: gpu ? 'webgpu' : 'webgl2'};
  let measured, warmup;
  if (check) {
    for (let f = 1; f <= 4; f++) {
      update();
      await complete();
      if (f === 3) continue;
      const data = new Uint8Array(width * height * 4);
      if (gpu) data.set(new Uint8Array(await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height)));
      else await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height, data);
      let binary = '';
      for (let i = 0; i < data.length; i += 8192) binary += String.fromCharCode(...data.subarray(i, i + 8192));
      checkpoints.push({frame: f, pixels: btoa(binary), state: app.state()});
    }
  } else {
    warmup = await measureCompletedFrames({...lane, frames: 16, checkOnly: true});
    measured = await measureCompletedFrames({...lane, frames: 60, trace: true});
  }
  const state = app.state();
  if (id === 'H2') validateH2(state, frames);
  if (id === 'H1' && (!state.dynamic || !state.webgpu || !state.renderBundle || state.count !== 4000 ||
      state.rotations.length !== 4000 || state.rotations.some((r, i) => r[0] === initial.rotations[i][0]) ||
      !state.instances.some((v, i) => v !== initial.instances[i]))) throw new Error('H1 did not advance the dynamic workload');
  if (errors.length || gl?.isContextLost() || (gl && gl.getError() !== gl.NO_ERROR)) throw new Error('GPU failure ' + errors);
  return {frames, width, height, adapter, controls, dynamic: state.dynamic, warmup, measured, checkpoints};
}

export function compareReferenceChecks(a, b) {
  const n = a.width * a.height;
  const checkpoints = [1, 2, 4].map((frame, i) => {
    const x = a.checkpoints[i], y = b.checkpoints[i];
    if (x?.frame !== frame || y?.frame !== frame) return {frame, ok: false, reason: 'missing checkpoint'};
    const left = Buffer.from(x.pixels, 'base64'), right = Buffer.from(y.pixels, 'base64');
    if (left.length !== n * 4 || right.length !== n * 4) return {frame, ok: false, reason: 'size mismatch'};
    let over = 0, max = 0;
    const colors = new Set();
    for (let p = 0; p < left.length; p += 4) {
      if (colors.size < 8) colors.add(left.readUIntLE(p, 3));
      const diff = Math.max(...[0, 1, 2, 3].map(k => Math.abs(left[p + k] - right[p + k])));
      if (diff > 4) over++;
      max = Math.max(max, diff);
    }
    const state = isDeepStrictEqual(x.state, y.state);
    return {frame, state, pixels_over_4: over, max_channel_diff: max,
      ok: state && colors.size >= 8 && over / n <= 0.001};
  });
  const controls = isDeepStrictEqual(a.controls, b.controls);
  return {checkpoints, controls, ok: controls && a.width === b.width && a.height === b.height &&
    isDeepStrictEqual(a.adapter, b.adapter) && checkpoints.every(c => c.ok)};
}

async function withChrome(work) {
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_refcal_'));
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', '--window-size=640,480', 'about:blank',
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
    browserWs = new WebSocket(wsUrl);
    await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let seq = 1;
    const pend = new Map();
    const errors = [];
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.method === 'Runtime.exceptionThrown') {
        const d = m.params?.exceptionDetails;
        errors.push(d?.exception?.description ?? d?.text ?? 'exception');
      }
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
    await send('Emulation.setDeviceMetricsOverride', { width: 640, height: 480, deviceScaleFactor: 1, mobile: false });
    const run = async (id, url, check) => {
      errors.length = 0;
      const nav = await send('Page.navigate', {url});
      if (nav.errorText) throw new Error(nav.errorText);
      const deadline = Date.now() + 60_000;
      for (;;) {
        const ev = await send('Runtime.evaluate', {returnByValue: true,
          expression: `location.href === ${JSON.stringify(url)} && Boolean(window.__laneApp ?? window.h2Reference)`});
        if (errors.length) throw new Error(errors.join('\n'));
        if (ev.result?.value) break;
        if (Date.now() > deadline) throw new Error('Timed out waiting for ' + url);
        await new Promise(resolve => setTimeout(resolve, 40));
      }
      const ev = await send('Runtime.evaluate', {awaitPromise: true, returnByValue: true,
        expression: `(${runHalf})(${JSON.stringify(id)}, ${check}, ${findInspectorControl}, ${validateH2State})`});
      if (ev.exceptionDetails) throw new Error(ev.exceptionDetails.exception?.description ?? ev.exceptionDetails.text);
      if (errors.length) throw new Error(errors.join('\n'));
      return ev.result.value;
    };
    try {
      return await work(run, (await send('Browser.getVersion')).product);
    } finally {
      ws.close();
    }
  } finally {
    try { browserWs?.send(JSON.stringify({ id: 9999, method: 'Browser.close', params: {} })); } catch {}
    try { browserWs?.close(); } catch {}
    try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
    if (proc.exitCode === null) proc.kill('SIGTERM');
    proc.unref();
  }
}

function pairedInterval(c, browser, stratum, pairs) {
  const config = {width: 640, height: 480, dpr_x100: 100, max_in_flight: 2, browser,
    upstream_commit: COMMIT, example_blob: c.r0_sha1, visual_preset: 'parity', is_fallback_adapter: false};
  const blocks = pairs.map(({index, order, halves: [a, b]}) => {
    const [ref, alt] = order === 'ref-first' ? [a, b] : [b, a];
    return {block_index: index, order, warmup_frames: 16,
      ref_completed_frames: ref.measured.completedFrames, ref_elapsed_ms: ref.measured.elapsedMs,
      cand_completed_frames: alt.measured.completedFrames, cand_elapsed_ms: alt.measured.elapsedMs};
  });
  const batch_label = 'reference-only-calibration';
  const dataset = {diagnostic: true, batch_label, stratum, required_cells: [c.case_id],
    cells: [{cell_id: c.case_id, blocks, reference_config: {...config, route: 'R0'},
      candidate_config: {...config, route: pairs[0].halves[1].tier}}]};
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-ref-pairs-')), 'pairs.json');
  fs.writeFileSync(file, JSON.stringify(dataset), {flag: 'wx'});
  const proc = spawnSync(process.env.F3D_BIN || 'f3d', ['bench', 'analyze', file, '--batch', batch_label],
    {encoding: 'utf8', timeout: 30000});
  if (proc.error || proc.status !== 0) throw proc.error ?? new Error(proc.stderr);
  const result = JSON.parse(proc.stdout, (k, v, ctx) => k === 'seed' ? ctx.source : v);
  const {median_ratio, median_ci_low, median_ci_high} = result.cells[0];
  if (![median_ratio, median_ci_low, median_ci_high].every(n => Number.isFinite(n) && n > 0))
    throw new Error('Expected the paired median interval from the current f3d binary');
  return {median_ratio, median_ci_low, median_ci_high, seed: result.seed, resamples: result.bootstrap_samples};
}

export async function calibrateReference(c, run, browser, stratum, checkOnly = false) {
  const {case_id: id, manifest: m} = c;
  const configs = [{tier: 'R0', entry: m.r0_entry, sha1: c.r0_sha1, eligible: false, block_fps: []}];
  if (m.r1_status === 'authored') configs.push({tier: 'R1', entry: m.r1_entry, sha1: c.r1_sha1,
    applied_transforms: m.applied_transforms.map(t => t.id), eligible: false, block_fps: []});
  const result = {name: m.name, r1_status: m.r1_status, r2_status: m.r2_status, r2_reason: m.r2_reason,
    published_configurations: configs, pairs: [], selected_reference: null};
  try {
    const base = await run('R0', true);
    result.controls = base.controls;
    result.adapter = base.adapter;
    result.dynamic = base.dynamic;
    for (const config of configs) {
      const check = config.tier === 'R0' ? base : await run(config.tier, true);
      config.equivalence_vs_r0 = compareReferenceChecks(base, check);
      if (!config.equivalence_vs_r0.ok) throw new Error(config.tier + ' failed equivalence');
    }
    if (checkOnly) return result;
    const other = configs.at(-1);
    for (let i = 0; i < 5; i++) {
      const pair = {index: i, order: i % 2 ? 'cand-first' : 'ref-first', halves: []};
      result.pairs.push(pair);
      for (const variant of i % 2 ? [other, configs[0]] : [configs[0], other]) {
        const half = {tier: variant.tier};
        pair.halves.push(half);
        Object.assign(half, await run(variant.tier, false));
        const {measured, warmup} = half;
        if (!isDeepStrictEqual(half.adapter, base.adapter) || !isDeepStrictEqual(half.controls, base.controls) ||
            half.frames !== 76 || warmup.completedFrames !== 16 || measured.completedFrames !== 60 ||
            measured.maxObservedInFlight !== 2 || !(measured.elapsedMs > 0 && Number.isFinite(measured.elapsedMs)))
          throw new Error(`${id} incomplete or mismatched ${variant.tier} half`);
        variant.block_fps.push(60000 / measured.elapsedMs);
      }
    }
    result.paired = pairedInterval(c, browser, stratum, result.pairs);
    for (const v of configs) Object.assign(v, bootstrapMedianCI(v.block_fps), {eligible: true});
    const choice = selectReferenceConfiguration(configs);
    if (other.tier !== 'R0' && other.median_fps > configs[0].median_fps && result.paired.median_ci_low > 1) {
      choice.selected = other.tier;
      choice.reason = 'Higher median and paired median ratio lower bound above one';
    }
    result.provisional_reference = choice.selected;
    result.selection_reason = choice.reason;
  } catch (e) {
    result.error = String(e.message);
  }
  return result;
}

export async function runCalibrationChrome({caseIds, stratum = null, companion, checkOnly = false,
  lockPath = path.resolve('.f3d-bench-device.lock')} = {}) {
  const validation = validateReferenceManifests({caseIds});
  if (!validation.valid) {
    throw new Error(`Reference manifest validation failed:\n${validation.errors.join('\n')}`);
  }
  const serveRoot = path.resolve(REPO_ROOT, 'upstream/three.js');
  const pages = new Map();
  for (const c of validation.cases) {
    for (const tier of ['R0', 'R1']) {
      const entry = c.manifest[tier.toLowerCase() + '_entry'];
      if (!entry) continue;
      const source = fs.readFileSync(path.resolve(REPO_ROOT, entry), 'utf8');
      if (gitBlobSha1(Buffer.from(source)) !== c[tier.toLowerCase() + '_sha1']) throw new Error('Source changed: ' + entry);
      pages.set(`/examples/${c.case_id}-${tier}.html`, buildInstrumentedExample(c.case_id, source));
    }
  }
  const lane = fs.readFileSync(path.join(REPO_ROOT, 'tests/e2e/webgpu_renderer/completion_lane.mjs'));
  const server = http.createServer((req, res) => {
    const clean = new URL(req.url, 'http://127.0.0.1').pathname;
    if (pages.has(clean) || clean === '/__lane__/completion_lane.mjs') {
      res.writeHead(200, {'Content-Type': MIME[path.extname(clean)]});
      res.end(pages.get(clean) ?? lane);
      return;
    }
    const file = path.resolve(serveRoot, '.' + clean);
    if (!file.startsWith(serveRoot + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404); res.end('Not found'); return;
    }
    const ext = path.extname(file).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  try {
    const load1m = +os.loadavg()[0].toFixed(2);
    const contended = load1m > Math.max(4, os.cpus().length * 0.25);
    const perCase = {};
    for (const c of validation.cases) {
      const r0Url = '/' + path.relative(serveRoot, path.resolve(REPO_ROOT, c.manifest.r0_entry)).split(path.sep).join('/');
      const r0Run = await runExampleInChrome({ baseUrl, urlPath: r0Url, blocks, framesPerBlock });
      const candidates = [{
        tier: 'R0',
        entry: c.manifest.r0_entry,
        sha1: c.r0_sha1,
        eligible: r0Run.ok,
        median_fps: r0Run.median,
        ci_low: r0Run.ci_low,
        ci_high: r0Run.ci_high,
        block_fps: r0Run.block_fps,
        errors: r0Run.errors,
      }];
      if (c.manifest.r1_status === 'authored') {
        const r1Url = `/examples/__f3d_r1_${c.case_id}.html`;
        const r1Run = await runExampleInChrome({ baseUrl, urlPath: r1Url, blocks, framesPerBlock });
        const eq0 = await runExampleInChrome({ baseUrl, urlPath: r0Url, deterministicEquivFrame: 8 });
        const eq1 = await runExampleInChrome({ baseUrl, urlPath: r1Url, deterministicEquivFrame: 8 });
        const equiv = eq0.ok && eq1.ok
          ? await diffPngPair(eq0.pngBase64, eq1.pngBase64)
          : { ok: false, reason: 'deterministic capture failed', r0Errors: eq0.errors, r1Errors: eq1.errors };
        candidates.push({
          tier: 'R1',
          entry: c.manifest.r1_entry,
          sha1: c.r1_sha1,
          applied_transforms: c.manifest.applied_transforms.map(t => t.id),
          equivalence_vs_r0: equiv,
          eligible: r1Run.ok && equiv.ok === true,
          median_fps: r1Run.median,
          ci_low: r1Run.ci_low,
          ci_high: r1Run.ci_high,
          block_fps: r1Run.block_fps,
          errors: r1Run.errors,
        });
      }
      const selection = selectReferenceConfiguration(candidates);
      perCase[c.case_id] = {
        name: c.manifest.name,
        r1_status: c.manifest.r1_status,
        r2_status: c.manifest.r2_status,
        r2_reason: c.manifest.r2_reason,
        selected_reference: selection.selected,
        selection_reason: selection.reason,
        published_configurations: candidates,
      };
    }
    const variantEvents = [];
    for (const [caseId, entry] of Object.entries(perCase)) {
      for (const cfg of entry.published_configurations) {
        variantEvents.push({
          case: caseId,
          variant: cfg.tier,
          stratum: 'macos-apple-m5-ultra-chrome',
          throughput: cfg.median_fps,
          ci_low: cfg.ci_low,
          ci_high: cfg.ci_high,
          equivalence: cfg.tier === 'R0' ? 'pass' : (cfg.equivalence_vs_r0?.ok ? 'pass' : 'fail'),
        });
      }
    }
    return {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-03-reference-profiles-and-bridge-tmt.3',
      stratum: 'macos-apple-m5-ultra-chrome',
      provisional_contended: contended,
      scored_eligible: !contended,
      host_load_avg_1m: load1m,
      protocol: 'benchmarks/calibration-v1.md',
      recipe: 'benchmarks/r1-recipe-v1.md',
      note: contended
        ? 'Executed on contended multi-agent host (provisional selection); re-run under uncontended reserved-device lock on each physical stratum before Kill Gate 3.'
        : 'Executed on uncontended reserved device.',
      cases: perCase,
      variant_events: variantEvents,
    };
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args.includes('--calibrate')) {
    const report = await runCalibrationChrome();
    const outEvidence = path.join(REPO_ROOT, 'evidence/03.3/reference_calibration_chrome.json');
    const outSelection = path.join(REPO_ROOT, 'benchmarks/references/selection-v1.json');
    fs.mkdirSync(path.dirname(outEvidence), { recursive: true });
    fs.mkdirSync(path.dirname(outSelection), { recursive: true });
    const text = JSON.stringify(report, null, 2) + '\n';
    fs.writeFileSync(outEvidence, text);
    fs.writeFileSync(outSelection, text);
    console.log(JSON.stringify({
      provisional_contended: report.provisional_contended,
      host_load_avg_1m: report.host_load_avg_1m,
      selections: Object.fromEntries(Object.entries(report.cases).map(([k, v]) => [k, {
        selected: v.selected_reference,
        r2: v.r2_status,
        configs: v.published_configurations.map(c => ({ tier: c.tier, ok: c.eligible, med: c.median_fps, ci: [c.ci_low, c.ci_high] })),
      }])),
    }, null, 2));
  } else {
    const res = validateReferenceManifests();
    console.log(JSON.stringify({ valid: res.valid, errors: res.errors, count: res.cases.length }, null, 2));
    if (!res.valid) process.exit(1);
  }
}
