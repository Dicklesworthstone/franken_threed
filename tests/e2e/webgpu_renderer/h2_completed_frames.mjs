// Diagnostic WebGL2 reference lane for F3D-03.2. Requires the r186 oracle.
// CHROMIUM_PATH=... PLAYWRIGHT_MODULE_DIR=... node tests/e2e/webgpu_renderer/h2_completed_frames.mjs
// Add --candidate-report /path/to/cli-build.json for a paired routed-WebGPU run.
// Use the normal --build-app --route-webgl-renderer --specialize-numeric --output build.
// F3D_H2_FRAMES defaults to 12. Timings describe this software renderer only.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {startApplicationServer} from '../../../tools/ingest/serve_application.mjs';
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
const width = 192, height = 144;
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');

const args = process.argv.slice(2);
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

async function runPage(browser, server, offscreen, candidate = null) {
  const page = await browser.newPage({viewport: {width, height}, deviceScaleFactor: 1});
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
    const result = await Promise.race([page.evaluate(async ({offscreen, frames, laneUrl, candidate}) => {
      const {measureCompletedFrames, completeWebGL2} = await import(laneUrl);
      const app = window.h2Reference;
      await app.assets;
      if (candidate !== (app.renderer.info.f3d?.route === 'general-webgpu')) throw new Error('Unexpected H2 renderer route');
      if (candidate) await app.renderer.init();
      const gl = candidate ? null : app.renderer.getContext();
      const device = candidate ? app.renderer.backend.device : null;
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
        // The source facade may queue deferred preparation after render().
        // A queue fence by itself could resolve before that submission.
        await app.renderer.waitForGPU();
        await device.queue.onSubmittedWorkDone();
        if (gpuFailure) throw gpuFailure;
      } : () => completeWebGL2(gl);
      const checkpoints = [];
      function checkContext() {
        if (gpuFailure) throw gpuFailure;
        if (gl && (gl.isContextLost() || gl.getError() !== gl.NO_ERROR)) throw new Error('WebGL2 context or validation failure');
      }
      function record(pixels) {
        let rgba = '';
        for (let at = 0; at < pixels.length; at += 8192) rgba += String.fromCharCode(...pixels.subarray(at, at + 8192));
        checkpoints.push({state: app.state(), rgba: btoa(rgba)});
      }
      function screenPixels() {
        // Read the default framebuffer in the application turn, before discard.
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
      // Both windows include exactly the same fence and credit handling.
      // Pixel reads happen outside timing and never increase the frame count.
      const calibration = await measureCompletedFrames({frames, update: () => {}, complete});
      const before = app.renderer.info.f3d?.offscreenRenders;
      const measured = await measureCompletedFrames({frames, update: app.step, complete});
      if (candidate && app.renderer.info.f3d.offscreenRenders - before !== frames) {
        throw new Error('Candidate did not complete every requested offscreen render');
      }
      checkContext();
      await targetPixels();
      checkContext();
      return {checkpoints, calibration, measured};
    }, {offscreen, frames, laneUrl, candidate: !!candidate}), new Promise((_, reject) => {
      timeout = setTimeout(() => reject(new Error('H2 lane exceeded 120s')), 120000);
    })]);
    assert.deepEqual(errors, []);
    return result;
  } catch (error) {
    if (errors.length) throw new Error('H2 browser errors: ' + [...new Set(errors)].join(', '), {cause: error});
    throw error;
  } finally { clearTimeout(timeout); await page.close(); }
}

const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH, args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader',
  '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader']});
let server, compiledServer;
try {
  server = await startApplicationServer(entry, {documentRoot: upstream, port: 0});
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
    browser: browser.version(), backend: 'SwiftShader', exampleBlob, width, height, maxInFlight: 2, frames, checkpoints,
    calibration: target.calibration, measured: target.measured};
  if (args.length) {
    const build = await candidateBuild(args[1]);
    compiledServer = await startApplicationServer(path.join(build.root, build.htmlFile), {documentRoot: build.root, port: 0});
    const compiled = await runPage(browser, compiledServer, true, build);
    assert.equal(compiled.checkpoints.length, 3);
    result.candidate = {route: 'general-webgpu', calibration: compiled.calibration, measured: compiled.measured,
      checkpoints: compiled.checkpoints.map((actual, i) => {
        const ref = target.checkpoints[i];
        assert.deepEqual(actual.state, ref.state);
        return {frame: actual.state[0], ...compareH2Pixels(Buffer.from(ref.rgba, 'base64'), Buffer.from(actual.rgba, 'base64'), width, height)};
      })};
  }
  console.log(JSON.stringify(result, null, 2));
} finally {
  try { await compiledServer?.close(); } finally { try { await server?.close(); } finally { await browser.close(); } }
}
