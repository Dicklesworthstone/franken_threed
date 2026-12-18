// Diagnostic WebGL2 reference lane for F3D-03.2. Requires the r186 oracle.
// CHROMIUM_PATH=... PLAYWRIGHT_MODULE_DIR=... node tests/e2e/webgpu_renderer/h2_completed_frames.mjs
// Add --candidate-report /path/to/cli-build.json for a paired routed-WebGPU run.
// Use the normal --build-app --route-webgl-renderer --specialize-numeric --output build.
// --canvas-check runs one untimed 1280x720 pair. --canvas runs eight alternating
// diagnostic pairs on a reserved device. Both take --candidate-report FILE.
// Supply --baseline-report FILE to compare two Studio builds instead of original WebGL2.
// F3D_H2_FRAMES defaults to 12. Completed logical frames do not measure display cadence.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {readFile} from 'node:fs/promises';
import http from 'node:http';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {startApplicationServer} from '../../../tools/ingest/serve_application.mjs';
import {acquireReservedDeviceLock, evaluateReservedDevicePolicy} from '../../../tools/harness/reserved_device_check.mjs';
import {findChromeBinary} from './chrome_gpu_verify.mjs';
import {instrumentH2, validateH2State, compareH2Pixels} from './h2_reference_probe.mjs';

const frames = Number(process.env.F3D_H2_FRAMES ?? 12);
assert.ok(Number.isSafeInteger(frames) && frames >= 1 && frames <= 600, 'Expected 1–600 H2 frames');
const upstream = process.env.F3D_THREE_ROOT ?? fileURLToPath(new URL('../../../upstream/three.js/', import.meta.url));
const entry = path.join(upstream, 'examples/webgl_marchingcubes.html');
const bytes = await readFile(entry);
const exampleBlob = createHash('sha1').update('blob ' + bytes.length + '\0').update(bytes).digest('hex');
assert.equal(exampleBlob, 'c969d0b5ca1e0aa57eed7f0a5fee7b1d01378a1c', 'Expected pinned r186 H2 source');
const instrumented = instrumentH2(bytes.toString('utf8'));
const lane = await readFile(new URL('completion_lane.mjs', import.meta.url), 'utf8');
const userAgent = 'OpenAI File Downloader, XaiImageApiFetch/1.0';

const rawArgs = process.argv.slice(2);
let requestedDriver = 'auto';
let canvas = false, checkOnly = false, baselineReport;
const args = [];
for (let i = 0; i < rawArgs.length; i++) {
  if (rawArgs[i] === '--driver') { requestedDriver = rawArgs[++i]; continue; }
  if (rawArgs[i] === '--baseline-report') {
    assert.ok(!baselineReport && rawArgs[i + 1] && !rawArgs[i + 1].startsWith('--'), 'Expected one baseline report');
    baselineReport = rawArgs[++i];
    continue;
  }
  if (rawArgs[i] === '--canvas' || rawArgs[i] === '--canvas-check') {
    assert.ok(!canvas, 'Choose one canvas mode');
    canvas = true;
    checkOnly = rawArgs[i] === '--canvas-check';
    continue;
  }
  args.push(rawArgs[i]);
}
const [width, height] = canvas ? [1280, 720] : [192, 144];
assert.ok(!baselineReport || canvas, '--baseline-report requires a canvas mode');
if (canvas) {
  assert.ok(args.length, 'Canvas comparison requires --candidate-report FILE');
  if (requestedDriver === 'auto') requestedDriver = 'cdp';
}
assert.ok(['auto', 'playwright', 'cdp'].includes(requestedDriver), 'Expected --driver auto|playwright|cdp');
assert.ok(!args.length || (args.length === 2 && args[0] === '--candidate-report'), 'Expected --candidate-report FILE');
async function candidateBuild(reportFile) {
  const build = JSON.parse(await readFile(reportFile, 'utf8'));
  assert.ok(build.rendererRoute?.routed && build.rendererRoute.targets.some(t => t.exportName === 'WebGLRenderer'));
  assert.equal(build.entryFiles.length, 1);
  const appFile = build.entryFiles[0];
  const app = await readFile(path.join(build.outDir, appFile), 'utf8');
  // Find the actual owner of both application imports. The post-build observer
  // exports that chunk's existing class so its Texture and RenderTarget
  // prototypes remain the very ones the production renderer recognizes.
  const {parse} = createRequire(new URL('../../../tools/package.json', import.meta.url))('acorn');
  const ast = parse(app, {sourceType: 'module', ecmaVersion: 'latest'});
  const owners = ast.body.filter(n => n.type === 'ImportDeclaration' &&
    ['WebGLRenderer', 'CubeTextureLoader'].every(name => n.specifiers.some(s => s.local.name === name)));
  assert.equal(owners.length, 1, 'Unrecognized H2 renderer import owner');
  const specifier = owners[0].source.value;
  assert.ok(/^\.\/[\w.-]+\.js$/.test(specifier), 'Expected a local renderer chunk');
  const runtimeFile = path.posix.join(path.posix.dirname(appFile), specifier);
  const runtime = await readFile(path.join(build.outDir, runtimeFile), 'utf8');
  assert.equal(runtime.split('class WebGLRenderTarget extends RenderTarget {').length, 2, 'Missing emitted target class');
  assert.ok(!runtime.includes('__f3dH2Target') && !app.includes('__f3dH2Target'), 'Observer name collision');
  return {root: build.outDir, htmlFile: build.htmlFile, appFile, runtimeFile,
    app: 'import {__f3dH2Target} from ' + JSON.stringify(specifier) + ';\n' +
      instrumentH2(app, {compiled: true}),
    runtime: runtime + '\nexport {WebGLRenderTarget as __f3dH2Target};\n'};
}

async function launchDriver() {
  if (requestedDriver === 'playwright' || requestedDriver === 'auto') {
    try {
      const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
      const pwBrowser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH, args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader',
        '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader']});
      return {kind: 'playwright', backend: 'SwiftShader', version: () => pwBrowser.version(), pwBrowser, close: () => pwBrowser.close()};
    } catch (err) {
      if (requestedDriver === 'playwright') throw err;
    }
  }
  const chromeBin = findChromeBinary();
  const profileDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_h2_cdp_'));
  const proc = spawn(chromeBin, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`,
    '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu', '--user-agent=' + userAgent,
    '--disable-background-timer-throttling', `--window-size=${width},${height}`, 'about:blank',
  ], {stdio: ['ignore', 'pipe', 'pipe']});
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('CDP Chrome startup timeout')), 15000);
    timer.unref();
    let buf = '';
    proc.stderr.on('data', c => {
      buf += c.toString();
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    proc.on('exit', code => { clearTimeout(timer); reject(new Error(`CDP Chrome exited ${code}`)); });
  });
  const cdpPort = new URL(wsUrl).port;
  const headers = {'User-Agent': userAgent};
  const verInfo = await (await fetch(`http://127.0.0.1:${cdpPort}/json/version`, {headers})).json();
  const browserWs = new WebSocket(wsUrl);
  await new Promise((r, j) => { browserWs.onopen = r; browserWs.onerror = j; });
  let bid = 1;
  const bpend = new Map();
  browserWs.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.id && bpend.has(msg.id)) {
      const {res, rej} = bpend.get(msg.id); bpend.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
    }
  };
  const bsend = (method, params = {}) => new Promise((res, rej) => {
    const id = bid++; bpend.set(id, {res, rej}); browserWs.send(JSON.stringify({id, method, params}));
  });
  return {
    kind: 'cdp',
    backend: 'chrome-cdp-hardware',
    version: () => verInfo.Browser ?? 'chrome-cdp',
    async runProxyPage(upstreamUrl, overrides, evalFn, evalArg) {
      const targetBase = new URL(upstreamUrl);
      const proxy = http.createServer(async (req, res) => {
        const reqUrl = new URL(req.url, 'http://127.0.0.1');
        if (overrides.has(reqUrl.pathname)) {
          const hit = overrides.get(reqUrl.pathname);
          res.writeHead(200, {'Content-Type': hit.contentType});
          res.end(hit.body);
          return;
        }
        try {
          const up = await new Promise((resolve, reject) => {
            const r = http.get({
              hostname: targetBase.hostname,
              port: targetBase.port,
              path: reqUrl.pathname + reqUrl.search,
              agent: false,
              headers: {...headers, connection: 'close'},
            }, resolve);
            r.on('error', reject);
          });
          const ct = up.headers['content-type'];
          res.writeHead(up.statusCode ?? 500, ct ? {'Content-Type': ct} : {});
          up.pipe(res);
        } catch (err) {
          if (!res.headersSent) res.writeHead(502, {'Content-Type': 'text/plain'});
          res.end(`Upstream proxy error: ${err.message}`);
        }
      });
      await new Promise(r => proxy.listen(0, '127.0.0.1', r));
      const proxyOrigin = `http://127.0.0.1:${proxy.address().port}`;
      const pageUrl = new URL(targetBase.pathname + targetBase.search, proxyOrigin).href;
      const {targetId} = await bsend('Target.createTarget', {url: 'about:blank'});
      const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`, {headers})).json();
      const pageInfo = targets.find(t => t.id === targetId);
      const ws = new WebSocket(pageInfo.webSocketDebuggerUrl);
      await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
      let seq = 1;
      const pend = new Map();
      const errors = [];
      ws.onmessage = ev => {
        const msg = JSON.parse(ev.data);
        if (msg.id && pend.has(msg.id)) {
          const {res, rej} = pend.get(msg.id); pend.delete(msg.id);
          if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
        } else if (msg.method === 'Runtime.exceptionThrown') {
          const d = msg.params.exceptionDetails;
          errors.push(d?.exception?.description ?? d?.text ?? 'exception');
        } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
          errors.push((msg.params.args || []).map(a => a.value ?? a.description ?? '').join(' '));
        }
      };
      const send = (method, params = {}) => new Promise((res, rej) => {
        const id = seq++; pend.set(id, {res, rej}); ws.send(JSON.stringify({id, method, params}));
      });
      try {
        await send('Page.enable');
        await send('Runtime.enable');
        await send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
        await send('Page.navigate', {url: pageUrl});
        const readyDeadline = Date.now() + 30000;
        while (Date.now() < readyDeadline) {
          const r = await send('Runtime.evaluate', {expression: 'Boolean(window.h2Reference)', returnByValue: true});
          if (r.result?.value) break;
          if (errors.length) throw new Error('H2 browser errors before ready: ' + [...new Set(errors)].join(', '));
          await new Promise(r => setTimeout(r, 50));
        }
        const argWithLane = {...evalArg, laneUrl: `${proxyOrigin}/__f3d_completed_frames.mjs`};
        const ev = await Promise.race([
          send('Runtime.evaluate', {
            expression: `(${evalFn.toString()})(${JSON.stringify(argWithLane)})`,
            awaitPromise: true,
            returnByValue: true,
          }),
          new Promise((_, rej) => { const t = setTimeout(() => rej(new Error('H2 lane exceeded 120s')), 120000); t.unref(); }),
        ]);
        if (ev.exceptionDetails) {
          throw new Error(ev.exceptionDetails.exception?.description ?? ev.exceptionDetails.text ?? 'evaluate failed');
        }
        assert.deepEqual(errors, []);
        return ev.result?.value;
      } catch (error) {
        if (errors.length) throw new Error('H2 browser errors: ' + [...new Set(errors)].join(', '), {cause: error});
        throw error;
      } finally {
        ws.close();
        await bsend('Target.closeTarget', {targetId}).catch(() => {});
        proxy.closeAllConnections?.();
        await new Promise(r => proxy.close(r));
      }
    },
    async close() {
      try { await Promise.race([bsend('Browser.close'), new Promise(r => { const t = setTimeout(r, 1000); t.unref(); })]); } catch {}
      try { browserWs.close(); } catch {}
      try { proc.stdout?.destroy(); proc.stderr?.destroy(); } catch {}
      if (proc.exitCode === null) {
        proc.kill('SIGTERM');
        const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
        t.unref();
      }
      proc.unref();
    },
  };
}

async function h2PageEval({offscreen, frames, laneUrl, candidate, canvas, checkOnly}) {
  const {measureCompletedFrames, completeWebGL2} = await import(laneUrl);
  const app = window.h2Reference;
  await app.assets;
  if (candidate !== (app.renderer.info.f3d?.route === 'general-webgpu')) throw new Error('Unexpected H2 renderer route');
  if (candidate) await app.renderer.init();
  const gl = candidate ? null : app.renderer.getContext();
  const device = candidate ? app.renderer.backend.device : null;
  let adapterInfo = null;
  if (candidate) {
    const a = app.renderer.backend?.adapter;
    const info = device?.adapterInfo ?? a?.info ?? null;
    const fallback = info?.isFallbackAdapter ?? a?.info?.isFallbackAdapter ?? a?.isFallbackAdapter;
    if (info || typeof fallback === 'boolean') {
      adapterInfo = {
        vendor: info?.vendor || '',
        architecture: info?.architecture || '',
        device: info?.device || '',
        description: info?.description || '',
        isFallbackAdapter: typeof fallback === 'boolean' ? fallback : null,
      };
    }
  }
  let gpuFailure;
  if (candidate) {
    device.lost.then(info => { gpuFailure = new Error('WebGPU device lost: ' + info.message); });
    device.addEventListener('uncapturederror', event => { gpuFailure = event.error; });
  } else {
    const attributes = gl.getContextAttributes();
    if (!(gl instanceof WebGL2RenderingContext) || !attributes || attributes.antialias || !attributes.depth || attributes.stencil) {
      throw new Error('Unexpected H2 reference context or framebuffer profile');
    }
  }
  const target = offscreen ? app.offscreen() : null;
  const {width, height} = app.renderer.domElement;
  const complete = candidate ? async () => {
    if (canvas) {
      // Capture the canvas queue mark before the next step can issue its submission.
      await Promise.all([app.renderer.waitForGPU(), device.queue.onSubmittedWorkDone()]);
    } else {
      await app.renderer.waitForGPU();
      await device.queue.onSubmittedWorkDone();
    }
    if (gpuFailure) throw gpuFailure;
  } : () => completeWebGL2(gl);
  const checkpoints = [];
  function checkContext() {
    if (gpuFailure) throw gpuFailure;
    if (gl && (gl.isContextLost() || gl.getError() !== gl.NO_ERROR)) throw new Error('WebGL2 context or validation failure');
  }
  if (canvas) {
    if (offscreen || width !== 1280 || height !== 720) throw new Error('Expected a 1280x720 H2 canvas');
    if (!checkOnly && candidate && adapterInfo?.isFallbackAdapter !== false) {
      throw new Error('Canvas timing requires a verified non-fallback WebGPU adapter');
    }
    for (let i = 0; i < (checkOnly ? 2 : 24); i++) { app.step(); await complete(); }
    checkContext();
    const options = {frames, complete, checkOnly, trace: true, api: candidate ? 'webgpu' : 'webgl2'};
    const calibration = await measureCompletedFrames({...options, update() {}});
    const first = app.state();
    const before = app.renderer.info.f3d?.presentedRenders;
    const measured = await measureCompletedFrames({...options, update: app.step});
    checkContext();
    const presented = candidate ? app.renderer.info.f3d.presentedRenders - before : null;
    if (candidate && presented !== frames) throw new Error('Incomplete H2 canvas submissions: ' + presented);
    const preset = app.renderer.info.f3d?.visualPreset;
    const renderScale = preset?.renderScale ?? app.renderer.getRenderScale?.() ?? null;
    if (candidate && renderScale !== 1) throw new Error('H2 requires full render scale, got ' + renderScale);
    return {first, last: app.state(), calibration, measured, presented, adapterInfo,
      preset: candidate ? preset?.name ?? null : 'original', renderScale,
      hdr: preset?.webglVqAdmitted ?? null, shaderF16: preset?.shaderF16 ?? null};
  }
  function record(pixels) {
    let rgba = '';
    for (let at = 0; at < pixels.length; at += 8192) rgba += String.fromCharCode(...pixels.subarray(at, at + 8192));
    checkpoints.push({state: app.state(), rgba: btoa(rgba)});
  }
  function screenPixels() {
    const pixels = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    record(pixels);
  }
  async function targetPixels() {
    const pixels = new Uint8Array(width * height * 4);
    await app.renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height, pixels);
    record(pixels);
  }
  for (let i = 0; i < 2; i++) {
    app.step();
    if (!offscreen) screenPixels();
    await complete();
    if (offscreen) await targetPixels();
  }
  checkContext();
  if (!offscreen) {
    for (let i = 0; i < frames; i++) {
      app.step();
      if (i === frames - 1) screenPixels();
      await complete();
    }
    checkContext();
    return {checkpoints};
  }
  const calibration = await measureCompletedFrames({frames, update: () => {}, complete});
  const before = app.renderer.info.f3d?.offscreenRenders;
  const measured = await measureCompletedFrames({frames, update: app.step, complete});
  if (candidate && app.renderer.info.f3d.offscreenRenders - before !== frames) {
    throw new Error('Candidate did not complete every requested offscreen render');
  }
  checkContext();
  await targetPixels();
  checkContext();
  return {checkpoints, calibration, measured, adapterInfo};
}

async function runPage(browser, server, offscreen, candidate = null) {
  const options = {offscreen, frames, candidate: !!candidate, canvas, checkOnly};
  if (browser.kind === 'cdp') {
    const overrides = new Map([['/__f3d_completed_frames.mjs', {contentType: 'text/javascript', body: lane}]]);
    if (candidate) {
      overrides.set('/' + candidate.appFile, {contentType: 'text/javascript', body: candidate.app});
      overrides.set('/' + candidate.runtimeFile, {contentType: 'text/javascript', body: candidate.runtime});
    } else {
      overrides.set(new URL(server.url).pathname, {contentType: 'text/html; charset=utf-8', body: instrumented});
    }
    return browser.runProxyPage(server.url, overrides, h2PageEval, options);
  }
  const page = await browser.pwBrowser.newPage({viewport: {width, height}, deviceScaleFactor: 1, userAgent});
  const errors = [];
  let timeout;
  try {
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
    const laneUrl = new URL('/__f3d_completed_frames.mjs', server.url).href;
    await page.route(laneUrl, route => route.fulfill({contentType: 'text/javascript', body: lane}));
    if (candidate) {
      for (const [file, body] of [[candidate.appFile, candidate.app], [candidate.runtimeFile, candidate.runtime]]) {
        await page.route(new URL('/' + file, server.url).href, route => route.fulfill({contentType: 'text/javascript', body}));
      }
    } else await page.route(server.url, route => route.fulfill({contentType: 'text/html', body: instrumented}));
    await page.goto(server.url);
    await page.waitForFunction(() => !!window.h2Reference);
    const result = await Promise.race([
      page.evaluate(h2PageEval, {...options, laneUrl}),
      new Promise((_, reject) => { timeout = setTimeout(() => reject(new Error('H2 lane exceeded 120s')), 120000); }),
    ]);
    assert.deepEqual(errors, []);
    return result;
  } catch (error) {
    if (errors.length) throw new Error('H2 browser errors: ' + [...new Set(errors)].join(', '), {cause: error});
    throw error;
  } finally { clearTimeout(timeout); await page.close(); }
}

async function canvasPairs(build, baseline, pairs) {
  const warmup = checkOnly ? 2 : 24;
  const reference = baseline ? 'baseline' : 'original';
  for (let round = 0; round < (checkOnly ? 1 : 8); round++) {
    const order = round % 2 ? ['candidate', reference] : [reference, 'candidate'];
    const pair = {round, order};
    pairs.push(pair);
    for (const route of order) {
      pair[route] = route === reference ? await runPage(browser, server, false, baseline)
        : await runPage(browser, compiledServer, false, build);
      const run = pair[route];
      validateH2State(run.first, warmup);
      validateH2State(run.last, warmup + frames);
      assert.equal(run.measured.completedFrames, frames);
      assert.equal(run.measured.maxObservedInFlight, Math.min(2, frames));
    }
    assert.deepEqual(pair.candidate.first, pair[reference].first);
    assert.deepEqual(pair.candidate.last, pair[reference].last);
    if (baseline) {
      for (const run of [pair.baseline, pair.candidate]) {
        assert.equal(run.preset, 'studio', 'Expected Studio on both sides of the filter comparison');
        assert.equal(run.hdr, true, 'Expected active HDR canvas rendering');
        assert.equal(typeof run.shaderF16, 'boolean', 'Missing shader precision');
      }
      assert.equal(pair.candidate.shaderF16, pair.baseline.shaderF16, 'Mismatched shader precision');
      assert.deepEqual(pair.candidate.adapterInfo, pair.baseline.adapterInfo);
    }
    if (!checkOnly) checkCanvasHost();
  }
  return {diagnostic: true, workload: 'H2 shiny canvas', checkOnly, browser: browser.version(),
    exampleBlob, width, height, frames, warmup, maxInFlight: 2, pairs};
}

async function offscreenComparison() {
  const screen = await runPage(browser, server, false);
  const target = await runPage(browser, server, true);
  assert.equal(screen.checkpoints.length, 3);
  assert.equal(target.checkpoints.length, 3);
  const checkpoints = [1, 2, frames + 2].map((frame, i) => {
    const expected = screen.checkpoints[i], actual = target.checkpoints[i];
    validateH2State(expected.state, frame);
    assert.deepEqual(actual.state, expected.state);
    return {frame, ...compareH2Pixels(Buffer.from(expected.rgba, 'base64'), Buffer.from(actual.rgba, 'base64'), width, height)};
  });
  const result = {diagnostic: true, workload: 'H2 original WebGL2, default controls',
    browser: browser.version(), backend: browser.backend, exampleBlob, width, height, maxInFlight: 2, frames, checkpoints,
    calibration: target.calibration, measured: target.measured};
  if (args.length) {
    const build = await candidateBuild(args[1]);
    compiledServer = await startApplicationServer(path.join(build.root, build.htmlFile), {documentRoot: build.root, port: 0});
    const compiled = await runPage(browser, compiledServer, true, build);
    assert.equal(compiled.checkpoints.length, 3);
    result.candidate = {route: 'general-webgpu', adapterInfo: compiled.adapterInfo ?? null, calibration: compiled.calibration, measured: compiled.measured,
      checkpoints: compiled.checkpoints.map((actual, i) => {
        const ref = target.checkpoints[i];
        assert.deepEqual(actual.state, ref.state);
        return {frame: actual.state[0], ...compareH2Pixels(Buffer.from(ref.rgba, 'base64'), Buffer.from(actual.rgba, 'base64'), width, height)};
      })};
  }
  return result;
}

function checkCanvasHost() {
  const loadAvg1m = os.loadavg()[0];
  const policy = evaluateReservedDevicePolicy({loadAvg1m, cpuCount: os.cpus().length});
  assert.ok(Number.isFinite(loadAvg1m) && loadAvg1m >= 0 && !policy.contended,
    'Canvas timing requires an uncontended device. Use --canvas-check for correctness only.');
}

let browser, server, compiledServer, lock;
try {
  if (canvas && !checkOnly) {
    assert.equal(requestedDriver, 'cdp', 'Playwright uses SwiftShader in this runner');
    checkCanvasHost();
    lock = acquireReservedDeviceLock('.f3d-bench-device.lock');
  }
  browser = await launchDriver();
  const baseline = baselineReport ? await candidateBuild(baselineReport) : null;
  server = baseline
    ? await startApplicationServer(path.join(baseline.root, baseline.htmlFile), {documentRoot: baseline.root, port: 0})
    : await startApplicationServer(entry, {documentRoot: upstream, port: 0});
  let result;
  if (canvas) {
    const build = await candidateBuild(args[1]);
    compiledServer = await startApplicationServer(path.join(build.root, build.htmlFile), {documentRoot: build.root, port: 0});
    const pairs = [];
    try {
      result = await canvasPairs(build, baseline, pairs);
    } catch (error) {
      console.log(JSON.stringify({diagnostic: true, checkOnly, failed: true, error: error.message, pairs}));
      throw error;
    }
  } else result = await offscreenComparison();
  console.log(JSON.stringify(result, null, 2));
} finally {
  try {
    try { await compiledServer?.close(); } finally { try { await server?.close(); } finally { await browser?.close(); } }
  } finally { lock?.release(); }
}
