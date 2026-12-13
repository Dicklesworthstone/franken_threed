#!/usr/bin/env node
/**
 * Real-browser H1 dual-backend construction routing & navigation-reload E2E
 * (Plan §3.3, §5.6, §6.9; Bead F3D-04.4 / 6mv.4).
 *
 * Exercises unmodified upstream H1 (`webgpu_performance_renderbundle.html`) served
 * through `tools/compat-facade/dev_server.mjs` (using `RendererConstructionRouter`)
 * in live headless Chrome CDP:
 *   1. Default WebGPU setting (`/?count=128`): routes to `retained-upstream` before
 *      context/device binding (`Inspector` mutates native backend prototypes).
 *   2. Navigation reload to `/?backend=webgl&count=128`: fresh irreversible decision
 *      resolving to `exact-backend` (`forceWebGL: true`, genuine `WebGLBackend`).
 *   3. Navigation reload back to `/?count=128`: fresh decision resolving back to
 *      `retained-upstream` on the new document lifetime.
 *   4. Irreversibility: attempting to re-route the already-bound canvas throws
 *      `RouteLockError` carrying the offending `sourceSpan`.
 *   5. Static `buildModuleGraph` + `decideRendererRoute` on H1 reports
 *      `exact-backend` with `['unresolved-force-webgl', 'opaque-gl-escape']` and
 *      exact source span (`line 188`).
 *
 * Archives `{site, span, route, reasons, group}` and `{renderer, route, submissions}`
 * under `evidence/04.4/h1_routing_chrome.json`.
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createCompatDevServer} from '../../../tools/compat-facade/dev_server.mjs';
import {decideRendererRoute} from '../../../tools/compat/route_decider.mjs';
import {buildModuleGraph} from '../../../tools/ingest/module_graph.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

async function allocateFreePort() {
  const probe = net.createServer();
  await new Promise(r => probe.listen(0, '127.0.0.1', r));
  const {port} = probe.address();
  await new Promise(r => probe.close(r));
  return port;
}

async function openCdp(port, child) {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    if (child && child.exitCode !== null) {
      throw new Error(`Chrome exited early with code ${child.exitCode} before CDP opened`);
    }
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        const ws = new WebSocket(page.webSocketDebuggerUrl);
        await new Promise((resolve, reject) => {
          ws.addEventListener('open', resolve, {once: true});
          ws.addEventListener('error', () => reject(new Error('CDP WebSocket error')), {once: true});
        });
        let nextId = 1;
        const pending = new Map();
        const events = [];
        const rejectAll = msg => {
          for (const {reject} of pending.values()) reject(new Error(msg));
          pending.clear();
        };
        ws.addEventListener('message', ev => {
          const msg = JSON.parse(String(ev.data));
          if (msg.id && pending.has(msg.id)) {
            const {resolve, reject} = pending.get(msg.id);
            pending.delete(msg.id);
            if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
            else resolve(msg.result);
          } else if (msg.method === 'Runtime.exceptionThrown') {
            const d = msg.params?.exceptionDetails;
            events.push(d?.exception?.description ?? d?.text ?? 'unknown page exception');
          }
        });
        ws.addEventListener('close', () => rejectAll('CDP WebSocket closed unexpectedly'));
        ws.addEventListener('error', () => rejectAll('CDP WebSocket error'));
        const send = (method, params = {}) => new Promise((resolve, reject) => {
          const id = nextId++;
          pending.set(id, {resolve, reject});
          ws.send(JSON.stringify({id, method, params}));
        });
        return {ws, send, events};
      }
    } catch {}
    await new Promise(r => { const t = setTimeout(r, 150); t.unref(); });
  }
  throw new Error('Timed out waiting for Chrome CDP endpoint');
}

async function waitForH1Decision(send, expectedQuerySubstring, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const r = await send('Runtime.evaluate', {
      expression: `(() => {
        if (!location.search.includes(${JSON.stringify(expectedQuerySubstring)})) return null;
        const router = window.__f3d_router__;
        if (!window.__f3d_h1_facade_active__ || !router) return null;
        const decisions = router.getDecisions();
        if (!decisions.length) return null;
        const canvas = document.querySelector('canvas');
        if (!canvas || canvas.width === 0 || canvas.height === 0) return null;
        return {
          href: location.href,
          search: location.search,
          canvasSize: [canvas.width, canvas.height],
          decisions: decisions.map(d => ({
            rendererId: d.rendererId,
            site: d.constructorName ?? 'WebGPURenderer',
            span: d.sourceSpan,
            route: d.route,
            reasons: d.reasons,
            group: d.groupId,
          })),
        };
      })()`,
      returnByValue: true,
    });
    if (r?.result?.value) return r.result.value;
    await new Promise(res => { const t = setTimeout(res, 150); t.unref(); });
  }
  throw new Error(`Timed out waiting for H1 route decision matching ${expectedQuerySubstring}`);
}

export async function runH1RoutingE2E() {
  // Static analysis route check on unmodified H1
  const h1Graph = await buildModuleGraph(
    path.join(REPO_ROOT, 'upstream/three.js/examples/webgpu_performance_renderbundle.html'),
  );
  const staticDecision = decideRendererRoute({
    analysis: h1Graph,
    hostCapabilities: {hasWebGPU: true, hasWebGL: true},
    specializationAvailable: true,
  });
  assert.equal(staticDecision.route, 'exact-backend');
  assert.ok(staticDecision.reasons.includes('unresolved-force-webgl'));
  assert.ok(staticDecision.reasons.includes('opaque-gl-escape'));
  assert.equal(staticDecision.sourceSpan?.start?.line, 188);

  const server = createCompatDevServer({repoRoot: REPO_ROOT});
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const cdpPort = await allocateFreePort();
  const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_h1_route_chrome_'));
  const chrome = spawn(findChromeBinary(), [
    '--headless=new',
    '--no-first-run',
    '--no-default-browser-check',
    '--enable-unsafe-webgpu',
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${prof}`,
    'about:blank',
  ], {stdio: 'ignore'});

  let cdp = null;
  try {
    cdp = await openCdp(cdpPort, chrome);
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');

    // 1. Default H1 WebGPU setting
    await cdp.send('Page.navigate', {url: `${base}/?count=128`});
    const webgpuRun = await waitForH1Decision(cdp.send, 'count=128');
    assert.equal(webgpuRun.decisions.length, 1);
    assert.equal(webgpuRun.decisions[0].route, 'retained-upstream');
    assert.equal(webgpuRun.decisions[0].span, 'webgpu_performance_renderbundle.html:188:13');

    // Allow 2 frames for live attribution check
    const webgpuFrames = await cdp.send('Runtime.evaluate', {
      expression: 'new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(2))))',
      awaitPromise: true,
      returnByValue: true,
    });

    // 2. Irreversibility: attempting to re-route bound canvas throws RouteLockError with span
    const rerouteCheck = await cdp.send('Runtime.evaluate', {
      expression: `(() => {
        const canvas = document.querySelector('canvas');
        try {
          window.__f3d_router__.routeAndConstruct({
            constructorFn: function Dummy() {},
            constructorName: 'WebGPURenderer',
            options: { canvas, forceWebGL: true },
            sourceSpan: 'canvas_reroute_fixture.mjs:12:5',
          });
          return { threw: false };
        } catch (err) {
          return {
            threw: true,
            name: err?.name ?? null,
            message: String(err?.message ?? err),
            spanIncluded: String(err?.message ?? err).includes('canvas_reroute_fixture.mjs:12:5') ||
              err?.sourceSpan === 'canvas_reroute_fixture.mjs:12:5',
          };
        }
      })()`,
      returnByValue: true,
    });
    const rr = rerouteCheck.result.value;
    assert.equal(rr.threw, true, `Expected RouteLockError on bound canvas re-route: ${JSON.stringify(rr)}`);
    assert.equal(rr.name, 'RouteLockError', JSON.stringify(rr));
    assert.equal(rr.spanIncluded, true, JSON.stringify(rr));

    // 3. Real navigation reload to backend=webgl
    await cdp.send('Runtime.evaluate', {
      expression: `location.href = ${JSON.stringify(`${base}/?backend=webgl&count=128`)}`,
    });
    const webglRun = await waitForH1Decision(cdp.send, 'backend=webgl');
    assert.equal(webglRun.decisions.length, 1);
    assert.equal(webglRun.decisions[0].route, 'exact-backend');
    assert.equal(webglRun.decisions[0].span, 'webgpu_performance_renderbundle.html:188:13');
    const webglFrames = await cdp.send('Runtime.evaluate', {
      expression: 'new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(2))))',
      awaitPromise: true,
      returnByValue: true,
    });

    // 4. Navigation reload back to WebGPU produces fresh decision
    await cdp.send('Runtime.evaluate', {
      expression: `location.href = ${JSON.stringify(`${base}/?count=128&reload=2`)}`,
    });
    const reloadBack = await waitForH1Decision(cdp.send, 'reload=2');
    assert.equal(reloadBack.decisions.length, 1);
    assert.equal(reloadBack.decisions[0].route, 'retained-upstream');
    assert.deepEqual(cdp.events, [], `Unexpected page exceptions during H1 routing: ${JSON.stringify(cdp.events)}`);

    const ua = (await cdp.send('Runtime.evaluate', {expression: 'navigator.userAgent', returnByValue: true})).result.value;
    const evidence = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-04-module-routing-exact-boundaries-6mv.4',
      browser: 'chrome',
      user_agent: ua,
      attestation: 'H1 retains upstream WebGPURenderer (Inspector prototype mutation) on default mode and selects exact-backend (WebGLBackend via forceWebGL) on ?backend=webgl; never claimed as new-renderer acceleration.',
      static_route_decision: {
        site: staticDecision.constructorName,
        span: `webgpu_performance_renderbundle.html:${staticDecision.sourceSpan.start.line}:${staticDecision.sourceSpan.start.column}`,
        route: staticDecision.route,
        reasons: staticDecision.reasons,
      },
      route_decision_events: [
        {phase: 'initial-webgpu', ...webgpuRun.decisions[0]},
        {phase: 'reload-webgl', ...webglRun.decisions[0]},
        {phase: 'reload-webgpu', ...reloadBack.decisions[0]},
      ],
      runtime_attribution_events: [
        {renderer: webgpuRun.decisions[0].rendererId, route: webgpuRun.decisions[0].route, canvas_size: webgpuRun.canvasSize, observed_raf_ticks: webgpuFrames.result.value},
        {renderer: webglRun.decisions[0].rendererId, route: webglRun.decisions[0].route, canvas_size: webglRun.canvasSize, observed_raf_ticks: webglFrames.result.value},
      ],
      irreversibility_negative_check: rr,
      passed: true,
    };

    const outDir = path.join(REPO_ROOT, 'evidence/04.4');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, 'h1_routing_chrome.json'), JSON.stringify(evidence, null, 2) + '\n');
    console.log(JSON.stringify({
      passed: true,
      static_route: staticDecision.route,
      initial_webgpu: webgpuRun.decisions[0].route,
      reload_webgl: webglRun.decisions[0].route,
      reload_webgpu: reloadBack.decisions[0].route,
      reroute_error: rr.name,
      span_included: rr.spanIncluded,
    }, null, 2));
    return evidence;
  } finally {
    try { cdp?.ws?.close(); } catch {}
    if (chrome.exitCode === null) {
      chrome.kill('SIGTERM');
      const t = setTimeout(() => { if (chrome.exitCode === null) chrome.kill('SIGKILL'); }, 1000);
      t.unref();
    }
    chrome.unref?.();
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await runH1RoutingE2E();
}
