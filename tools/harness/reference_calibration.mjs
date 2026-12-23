#!/usr/bin/env node
/**
 * Reference recipe validator and R0/R1/R2 equivalence + calibration runner
 * (Plan §15.3–§15.6, §16.6; Bead F3D-03.3).
 */
import { createHash, randomUUID } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { isDeepStrictEqual } from 'node:util';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildInstrumentedExample, runBrowser } from '../../tests/e2e/webgpu_renderer/offscreen_lane_validate.mjs';
import { captureH2Geometry, validateH2State } from '../../tests/e2e/webgpu_renderer/h2_reference_probe.mjs';
import { findInspectorControl } from '../../tests/e2e/h1/h1_interaction_helper.mjs';
import { acquireReservedDeviceLock, evaluateReservedDevicePolicy } from './reserved_device_check.mjs';
import { probeChromeCapabilities, probeSafariCapabilities } from './probe_capabilities_cdp.mjs';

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
  } else if (manifest.r1_entry || manifest.applied_transforms?.length || !manifest.r1_reason?.trim()) {
    errors.push('An identical R1 requires a reason and cannot discard an authored variant or transforms');
  }
  if (!['same-as-r0-already-webgpu', 'missing-reference', 'authored'].includes(manifest.r2_status)) {
    errors.push(`invalid r2_status: ${manifest.r2_status}`);
  } else if (manifest.r2_status === 'authored' || manifest.r2_entry) {
    // No independent R2 in the current corpus. Never select over an unevaluated migration.
    errors.push(`independent R2 needs its matched driver before calibrating ${manifest.case_id}`);
  } else if (manifest.case_id === 'H2' && manifest.r2_status === 'same-as-r0-already-webgpu') {
    errors.push('H2 R0 is a WebGL renderer');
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
async function runHalf(id, check, findControl, validateH2, captureGeometry, staticGL) {
  const {measureCompletedFrames, completeWebGPU, completeWebGL2} = await import('/__lane__/completion_lane.mjs');
  const app = window.__laneApp ?? window.h2Reference;
  const {renderer, THREE} = app;
  await (app.ready ?? app.assets);
  if (document.hidden) throw new Error('Hidden reference document');
  const {width, height} = renderer.domElement;
  if (width !== 640 || height !== 480) throw new Error('Unexpected reference dimensions');
  const gpu = id !== 'H2' && !staticGL;
  if (id !== 'H2') await renderer.init();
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
  const target = id !== 'H2' ? new THREE.RenderTarget(width, height, {
    colorSpace: THREE.NoColorSpace, samples: renderer.samples || 0, depthBuffer: true, stencilBuffer: false,
  }) : app.offscreen();
  if (id !== 'H2') renderer.setOutputRenderTarget(target);
  const controls = id === 'H1' ? ['dynamic', 'render bundle', 'webgpu'].map(label => {
    const input = findControl(document, label).checkbox;
    if (!input) throw new Error('Missing Inspector control ' + label);
    if (label === 'dynamic' && !staticGL && !input.checked) input.click();
    if (input.checked !== (label === 'render bundle' || !staticGL)) throw new Error('Unexpected Inspector control ' + label);
    return label;
  }) : Array.from(document.querySelectorAll('.lil-gui .controller .name, .list-item-row:has(input)'), e => e.textContent.trim());
  const initial = id === 'H1' ? app.state() : null;
  const complete = () => gpu ? completeWebGPU(device) : completeWebGL2(gl);
  let frames = 0;
  const update = () => { window.__f3dClock.advance(); app.step(); frames++; };
  const checkpoints = [];
  const checkStep = async () => {
    update();
    const state = app.state();
    const [geometry] = await Promise.all([id === 'H2' ? captureGeometry(app.inspect()) : undefined, complete()]);
    return {state, geometry};
  };
  const lane = {update, complete, now: window.__f3dClock.realNow, api: gpu ? 'webgpu' : 'webgl2'};
  let measured, warmup;
  if (check) {
    for (let f = 1; f <= 4; f++) {
      if (f === 3) { update(); await complete(); continue; }
      const snapshot = await checkStep();
      const data = new Uint8Array(width * height * 4);
      if (id !== 'H2') data.set(new Uint8Array(await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height)));
      else await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height, data);
      let binary = '';
      for (let i = 0; i < data.length; i += 8192) binary += String.fromCharCode(...data.subarray(i, i + 8192));
      checkpoints.push({frame: f, pixels: btoa(binary), ...snapshot});
    }
  } else {
    warmup = await measureCompletedFrames({...lane, frames: 16, checkOnly: true});
    measured = await measureCompletedFrames({...lane, frames: 60, trace: true});
  }
  const state = app.state();
  if (id === 'H2') validateH2(state, frames);
  if (id === 'H1' && (state.dynamic !== !staticGL || state.webgpu !== !staticGL ||
      state.groupStatic !== staticGL || !state.renderBundle || state.count !== 4000 || state.children !== 4001 ||
      state.rotations.length !== 4000 || state.rotations.some((r, i) => (r[0] === initial.rotations[i][0]) !== staticGL) ||
      state.instanceVersion !== initial.instanceVersion + (staticGL ? 0 : frames) || state.instances.length !== 160 ||
      Array.from({length: 10}, (_, i) => state.instances.slice(i * 16, i * 16 + 16)
        .every((v, j) => v === initial.instances[i * 16 + j])).some(unchanged => unchanged !== staticGL)))
    throw new Error('Unexpected H1 dynamic, static or instance updates');
  const interactions = [];
  let exports;
  if (id === 'H2' && check) {
    // Export the live mesh, including the attribute tails visible to the
    // pinned exporters. Only equivalence runs load them or read their output.
    const {OBJExporter} = await import('three/addons/exporters/OBJExporter.js');
    const {GLTFExporter} = await import('three/addons/exporters/GLTFExporter.js');
    const digest = async bytes => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
      b => b.toString(16).padStart(2, '0')).join('');
    exports = [];
    const buttons = new Map(Array.from(document.querySelectorAll('.lil-gui button'), b => [b.textContent.trim(), b]));
    for (const label of ['shiny', 'chrome', 'liquid', 'matte', 'flat', 'textured', 'colors', 'multiColors',
      'plastic', 'toon1', 'toon2', 'hatching', 'dotted']) {
      buttons.get(label).click();
      const snapshot = await checkStep();
      if (snapshot.state[2] !== label) throw new Error('Inactive H2 material ' + label);
      interactions.push([label, snapshot.state, snapshot.geometry]);
      if (label === 'multiColors') {
        for (let i = 0; i < 2; i++) {
          if (i) { update(); await complete(); }
          const {effect} = app.inspect();
          const obj = await digest(new TextEncoder().encode(new OBJExporter().parse(effect)));
          const gltf = await digest(await new GLTFExporter().parseAsync(effect, {binary: true}));
          exports.push({frame: frames, obj, gltf});
        }
      }
    }
    for (const [label, value] of Object.entries({speed: 2, numBlobs: 16, resolution: 40, isolation: 110,
        floor: false, wallx: true, wallz: true})) {
      const input = Array.from(document.querySelectorAll('.lil-gui .controller'))
        .find(el => el.querySelector('.name')?.textContent.trim() === label).querySelector('input');
      if (typeof value === 'boolean') input.click();
      else {
        input.focus();
        input.value = String(value);
        input.dispatchEvent(new Event('input', {bubbles: true}));
        input.blur();
      }
      if (app.inspect().effectController[label] !== value) throw new Error('Inactive H2 control ' + label);
      const snapshot = await checkStep();
      interactions.push([label, value, snapshot.state, snapshot.geometry]);
    }
  }
  if (errors.length || gl?.isContextLost() || (gl && gl.getError() !== gl.NO_ERROR)) throw new Error('GPU failure ' + errors);
  return {frames, width, height, adapter, controls, interactions, exports, dynamic: state.dynamic, warmup, measured, checkpoints};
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
    const state = x.state != null && isDeepStrictEqual(x.state, y.state) && isDeepStrictEqual(x.geometry, y.geometry);
    return {frame, state, pixels_over_4: over, max_channel_diff: max,
      ok: state && colors.size >= 8 && over / n <= 0.001};
  });
  const controls = isDeepStrictEqual(a.controls, b.controls) && isDeepStrictEqual(a.interactions, b.interactions);
  const staticGL = a.staticGL && compareReferenceChecks(a.staticGL, b.staticGL);
  return {checkpoints, controls, staticGL, ok: (!staticGL || staticGL.ok) && controls &&
    a.width === b.width && a.height === b.height &&
    isDeepStrictEqual(a.adapter, b.adapter) && checkpoints.every(c => c.ok)};
}

// The browser owns one fixed-size frame. Control traffic runs strictly between
// halves. The parent keeps its real clock while the child sees deterministic time.
async function driveReferences(findControl) {
  const frame = document.querySelector('iframe');
  const version = await navigator.userAgentData?.getHighEntropyValues(['fullVersionList']);
  const chrome = version?.fullVersionList?.find(b => b.brand === 'Google Chrome') ??
    version?.fullVersionList?.find(b => b.brand === 'Chromium');
  const safari = navigator.userAgent.match(/Version\/([\d.]+).*Safari\//);
  const product = chrome ? 'Chrome/' + chrome.version : safari ? 'Safari/' + safari[1] : null;
  let reply = {seq: 0, product};
  for (;;) {
    const response = await fetch(location.pathname, {method: 'POST', body: JSON.stringify(reply)});
    if (response.status === 204) { frame.src = 'about:blank'; return; }
    if (!response.ok) throw new Error('Calibration exchange failed');
    const {seq, id, entry, check} = await response.json();
    const measure = async staticGL => {
      const url = entry + (staticGL ? '?backend=webgl&renderBundle=true&count=4000' : '?run=' + seq);
      if (staticGL) findControl(frame.contentDocument, 'webgpu').checkbox.click();
      else frame.src = url;
      let deadline = Date.now() + 60000, compiled = 0;
      for (;;) {
        const win = frame.contentWindow;
        if (win.location.href === url) {
          if (win.__referenceErrors?.length) throw Error(win.__referenceErrors.join('\n'));
          // r186 can yield to requestAnimationFrame once per mesh. At 60 Hz
          // even 4,000 uninterrupted yields outlast the navigation watchdog.
          // Require real progress, keeping the outer 180 s exchange limit.
          if (win.__referenceCompiled > compiled) {
            compiled = win.__referenceCompiled;
            deadline = Date.now() + 60000;
          }
          if (win.__laneApp ?? win.h2Reference) {
            const result = await win.__measureReference(id, check, staticGL);
            if (win.__referenceErrors.length) throw Error(win.__referenceErrors.join('\n'));
            if (compiled) result.precompiled = compiled;
            return result;
          }
        }
        if (Date.now() > deadline) throw Error('Timed out waiting for ' + url + ' after ' + compiled + ' compiled objects');
        await new Promise(resolve => setTimeout(resolve, 40));
      }
    };
    try {
      const result = await measure(false);
      if (id === 'H1' && check) result.staticGL = await measure(true);
      reply = {seq, result};
    } catch (error) {
      reply = {seq, error: String(error.message ?? error)};
    }
  }
}

// Chrome can suppress client hints. Safari has no separate launch endpoint.
export function verifyBrowserProduct(expected, reported, observed = reported) {
  if (!observed || observed !== expected)
    throw Error(`Probed ${expected} but the reference ran in ${observed ?? 'an unidentified browser'}`);
  if (reported && reported !== observed) throw Error(`Reference page reported ${reported} in ${observed}`);
  return observed;
}

// Each POST supplies exactly one result and waits for the next half. This
// keeps equivalence checks and the paired-block decision in the Node caller.
function referenceDriver() {
  let seq = 0, waiting;
  const next = () => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('Reference browser timed out')), 180000);
    timer.unref();
    waiting = (data, res) => { clearTimeout(timer); waiting = null; resolve({data, res}); };
  });
  return {
    path: '/__reference__/' + randomUUID(),
    async serve(req, res) {
      res.setHeader('Cache-Control', 'no-store');
      if (req.method === 'GET') {
        res.writeHead(200, {'Content-Type': MIME['.html']});
        return res.end(`<!doctype html><iframe width="640" height="480" style="border:none"></iframe>
          <script type="module">await (${driveReferences})(${findInspectorControl});</script>`);
      }
      try {
        if (req.method !== 'POST' || req.headers.origin !== 'http://' + req.headers.host) throw Error();
        let body = '';
        req.setEncoding('utf8');
        for await (const chunk of req) {
          body += chunk;
          if (body.length > 32000000) throw Error();
        }
        const data = JSON.parse(body);
        if (!waiting || data.seq !== seq) throw Error();
        waiting(data, res);
      } catch { res.writeHead(400).end(); }
    },
    async start(browser, baseUrl, work) {
      const session = async readProduct => {
        let cursor = await next();
        try {
          const run = async (id, entry, check) => {
            if (!cursor) throw Error('Browser disconnected');
            const result = next();
            cursor.res.writeHead(200, {'Content-Type': MIME['.json']}).end(JSON.stringify({seq: ++seq, id, entry, check}));
            cursor = null;
            cursor = await result;
            if (cursor.data.error) throw Error(cursor.data.error);
            return cursor.data.result;
          };
          return await work(run, cursor.data.product, await readProduct?.());
        } finally {
          cursor?.res.writeHead(204).end();
        }
      };
      return runBrowser(browser, baseUrl + this.path, session, 3600000);
    },
  };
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
    if (c.errors?.length || m.r2_status === 'authored' || m.r2_entry) throw new Error('Unvalidated reference recipe');
    const base = await run('R0', true);
    result.controls = base.controls;
    result.adapter = base.adapter;
    result.dynamic = base.dynamic;
    result.interactions = base.interactions?.map(([label]) => label);
    result.static_gl_adapter = base.staticGL?.adapter;
    for (const config of configs) {
      const check = config.tier === 'R0' ? base : await run(config.tier, true);
      if (check.staticGL?.precompiled) config.static_gl_precompiled = check.staticGL.precompiled;
      if (id === 'H1' && (check.dynamic !== true || check.staticGL?.dynamic !== false))
        throw new Error('H1 requires both dynamic WebGPU and the static WebGL reload');
      if (id === 'H2' && check.interactions?.length !== 20)
        throw new Error('H2 requires 13 materials and seven controls');
      config.equivalence_vs_r0 = compareReferenceChecks(base, check);
      if (id === 'H2') {
        config.exports = check.exports;
        const [first, next] = check.exports ?? [];
        const current = check.exports?.length === 2 && next.frame === first.frame + 1 &&
          first.obj && next.obj && first.obj !== next.obj && first.gltf && next.gltf && first.gltf !== next.gltf;
        config.equivalence_vs_r0.exports = Boolean(current && isDeepStrictEqual(check.exports, base.exports));
        config.equivalence_vs_r0.ok &&= config.equivalence_vs_r0.exports;
      }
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
            half.width !== base.width || half.height !== base.height || half.dynamic !== base.dynamic ||
            half.frames !== 76 || warmup?.completedFrames !== 16 || warmup.maxObservedInFlight !== 2 ||
            measured?.completedFrames !== 60 || measured.maxObservedInFlight !== 2 ||
            !(measured.elapsedMs > 0 && Number.isFinite(measured.elapsedMs)) ||
            measured.api !== (id === 'H2' ? 'webgl2' : 'webgpu') || measured.events?.length !== 60 ||
            measured.events.some(({frame, api, submit_ts, ack_ts, credits}, n) => frame !== n || api !== measured.api ||
              credits !== (n === 59 ? 2 : 1) || !Number.isFinite(submit_ts) || !Number.isFinite(ack_ts) ||
              submit_ts < 0 || ack_ts < submit_ts || ack_ts > measured.elapsedMs ||
              (n >= 2 && measured.events[n - 2].ack_ts > submit_ts)))
          throw new Error(`${id} incomplete or mismatched ${variant.tier} half`);
        if (configs.length > 1) variant.block_fps.push(60000 / measured.elapsedMs);
      }
      // An R0/R0 control contributes one independent block, even though
      // alternating the run order still exercises two fresh documents.
      if (configs.length === 1) {
        const elapsed = pair.halves.reduce((sum, h) => sum + h.measured.elapsedMs, 0);
        configs[0].block_fps.push(120000 / elapsed);
      }
    }
    result.paired = pairedInterval(c, browser, stratum, result.pairs);
    for (const v of configs) Object.assign(v, bootstrapMedianCI(v.block_fps));
    const choice = selectReferenceConfiguration(configs.map(v => ({...v, eligible: true})));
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

const DEVICE_LOCK = path.join(REPO_ROOT, '.f3d-bench-device.lock');

export function runCalibrationChrome(options) {
  return runCalibration({...options, browser: 'chrome'});
}

export async function runCalibration({browser = 'chrome', caseIds, stratum = null, companion, checkOnly = false,
  lockPath = DEVICE_LOCK} = {}) {
  if (!['chrome', 'safari'].includes(browser)) throw Error('--browser must be chrome or safari');
  if (stratum === 'iphone-17-pro-max-safari') throw Error('Desktop browsers cannot calibrate physical iPhone Safari');
  if (stratum && !stratum.endsWith('-' + browser)) throw Error('Browser does not match the requested stratum');
  const validation = validateReferenceManifests({caseIds});
  if (!validation.valid) {
    throw new Error(`Reference manifest validation failed:\n${validation.errors.join('\n')}`);
  }
  if (!validation.cases.length) throw new Error('Missing reference recipes for ' + validation.missing.join(', '));
  const lock = acquireReservedDeviceLock(lockPath, {holder: 'reference-calibration'});
  try {
    return await calibrateLocked({lock, validation, browser, stratum, companion, checkOnly});
  } finally {
    lock.release();
  }
}

async function calibrateLocked({lock, validation, browser, stratum, companion, checkOnly}) {
  const serveRoot = path.resolve(REPO_ROOT, 'upstream/three.js');
  const pages = new Map();
  const driver = referenceDriver();
  const observation = `<script>
    window.__referenceErrors = [];
    addEventListener('error', e => __referenceErrors.push(e.message || String(e.error)));
    addEventListener('unhandledrejection', e => __referenceErrors.push(String(e.reason)));
    window.__measureReference = (id, check, gl) => (${runHalf})(id, check, ${findInspectorControl}, ${validateH2State}, ${captureH2Geometry}, gl);
  </script>`;
  for (const c of validation.cases) {
    for (const tier of ['R0', 'R1']) {
      const entry = c.manifest[tier.toLowerCase() + '_entry'];
      if (!entry) continue;
      const source = fs.readFileSync(path.resolve(REPO_ROOT, entry), 'utf8');
      if (gitBlobSha1(Buffer.from(source)) !== c[tier.toLowerCase() + '_sha1']) throw new Error('Source changed: ' + entry);
      let html = buildInstrumentedExample(c.case_id, source);
      if (c.case_id === 'H1' && tier === 'R1') {
        const compile = 'await renderer.compileAsync( scene, camera );';
        if (html.split(compile).length !== 2) throw Error('Missing or duplicate H1 R1 warmup');
        html = html.replace(compile,
          'await renderer.compileAsync( scene, camera, null, event => { window.__referenceCompiled = event.loaded; } );');
      }
      if (!html.includes('<head>')) throw Error('Missing document head in ' + entry);
      pages.set(`/examples/${c.case_id}-${tier}.html`, html.replace('<head>', () => '<head>' + observation));
    }
  }
  const lane = fs.readFileSync(path.join(REPO_ROOT, 'tests/e2e/webgpu_renderer/completion_lane.mjs'));
  const server = http.createServer((req, res) => {
    if (req.url === driver.path) return driver.serve(req, res);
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
  try {
    await new Promise((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', resolve));
    const baseUrl = `http://127.0.0.1:${server.address().port}`;
    const capability = await (browser === 'safari' ? probeSafariCapabilities() : probeChromeCapabilities());
    const checkHost = () => evaluateReservedDevicePolicy({capability, stratum, companion,
      loadAvg1m: process.platform === 'win32' ? null : os.loadavg()[0], cpuCount: os.cpus().length});
    const before = checkHost();
    const perCase = {};
    const product = await driver.start(browser, baseUrl, async (run, reported, launched) => {
      const observed = verifyBrowserProduct(capability.browser.product, reported, launched);
      for (const c of validation.cases) {
        const id = c.case_id;
        perCase[id] = await calibrateReference(c,
          (tier, check) => run(id, `${baseUrl}/examples/${id}-${tier}.html`, check),
          observed, before.scored_eligible ? stratum : 'diagnostic-' + browser, checkOnly);
      }
      return observed;
    });
    const after = checkHost();
    let held = false;
    try { held = isDeepStrictEqual(JSON.parse(fs.readFileSync(lock.path, 'utf8')), lock.payload); } catch {}
    const adapter = capability.webgpu?.adapter_info;
    const gl = [capability.webgl2?.unmasked_renderer];
    const matched = product === capability.browser.product && Object.entries(perCase).every(([id, entry]) =>
      isDeepStrictEqual(entry.adapter, id === 'H2' ? gl : [adapter?.vendor, adapter?.architecture ?? '']) &&
      (id !== 'H1' || isDeepStrictEqual(entry.static_gl_adapter, gl)));
    const reserved = lock.path === DEVICE_LOCK && held && matched && before.scored_eligible && after.scored_eligible;
    const eligible = reserved && !checkOnly && validation.complete &&
      Object.values(perCase).every(entry => entry.provisional_reference && !entry.error);
    for (const entry of Object.values(perCase)) {
      if (eligible) entry.selected_reference = entry.provisional_reference;
      for (const cfg of entry.published_configurations) cfg.eligible = eligible;
    }
    return {
      schema_version: '2.0.0',
      recorded_at: new Date().toISOString(),
      upstream_commit: COMMIT, requested_stratum: stratum,
      stratum: reserved ? stratum : null,
      capability, browser: product, reservation: {before, after, held, matched, shared: lock.path === DEVICE_LOCK,
        acquired_at: lock.payload.acquired_at},
      provisional_contended: before.contended || after.contended,
      scored_eligible: false,
      calibration_eligible: eligible,
      check_only: checkOnly,
      missing_cases: validation.missing,
      protocol: 'benchmarks/calibration-v1.md',
      recipe: 'benchmarks/r1-recipe-v1.md',
      cases: perCase,
    };
  } finally {
    if (server.listening) {
      server.closeAllConnections?.();
      await new Promise(r => server.close(r));
    }
  }
}

if (process.argv[1] && fs.existsSync(process.argv[1]) && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  function option(name) {
    const i = args.indexOf(name);
    if (i < 0) return undefined;
    if (!args[i + 1] || args[i + 1].startsWith('--')) throw new Error(name + ' needs a value');
    return args[i + 1];
  }
  const caseIds = option('--cases')?.split(',');
  if (args.includes('--calibrate')) {
    const browser = option('--browser') ?? 'chrome';
    if (!['chrome', 'safari'].includes(browser)) throw Error('--browser must be chrome or safari');
    const out = option('--out') ?? path.join(REPO_ROOT, 'evidence/03.3', `reference-${browser}-${Date.now()}.json`);
    if (fs.existsSync(out)) throw new Error('Refusing to replace an existing calibration: ' + out);
    const peer = option('--companion');
    let report;
    try {
      report = await runCalibration({browser, caseIds, checkOnly: args.includes('--check-only'),
        stratum: option('--stratum'), companion: peer && JSON.parse(fs.readFileSync(peer, 'utf8'))});
    } catch (err) {
      report = {recorded_at: new Date().toISOString(), requested_cases: caseIds, cases: {}, error: err.message,
        scored_eligible: false, calibration_eligible: false};
    }
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.writeFileSync(out, JSON.stringify(report, null, 2) + '\n', {flag: 'wx'});
    console.log(JSON.stringify({
      out, error: report.error, missing: report.missing_cases, calibration_eligible: report.calibration_eligible,
      provisional_contended: report.provisional_contended,
      selections: Object.fromEntries(Object.entries(report.cases).map(([k, v]) => [k, {
        selected: v.selected_reference, provisional: v.provisional_reference, error: v.error,
        r2: v.r2_status,
        configs: v.published_configurations.map(c => ({ tier: c.tier, eligible: c.eligible,
          equivalent: c.equivalence_vs_r0?.ok, med: c.median_fps, ci: [c.ci_low, c.ci_high] })),
      }])),
    }, null, 2));
    if (report.error || report.missing_cases?.length || Object.values(report.cases).some(c => c.error)) process.exitCode = 1;
    else if (!report.check_only && !report.calibration_eligible) process.exitCode = 3;
  } else {
    const res = validateReferenceManifests({caseIds});
    console.log(JSON.stringify({ valid: res.valid, errors: res.errors, missing: res.missing, count: res.cases.length }, null, 2));
    if (!res.valid || (caseIds && !res.complete)) process.exitCode = 1;
  }
}
