#!/usr/bin/env node
/**
 * Candidate Upstream Three.js r186 Core & Addon QUnit Suite Runner (F3D-18a.1 + F3D-18a.2).
 *
 * Executes the UNMODIFIED upstream Three.js r186 unit test suites
 * (`test/unit/three.source.unit.js` and `test/unit/three.addons.unit.js`) through
 * FrankenThreeD's candidate module-resolution tree (`candidate_resolver.mjs`) in a
 * real browser (Chrome WebGPU/WebGL or Safari) without editing `upstream/three.js/`.
 *
 * Strict Honesty & Inventory Contract (Plan §14.2, §14.3, AGENTS.md):
 * - Logs every resolved import with its true production owner and detects any
 *   accidental oracle-renderer leak at `error` severity.
 * - Fails on any syntax/import/setup error, unhandled rejection, assertion shortfall,
 *   zero-assertion active test, candidate-only skip, or disappeared test file.
 * - Keeps upstream `QUnit.todo` / `QUnit.skip` visible as unproven (never inflated into passes).
 * - Reports pass/fail counts strictly SEPARATED by implementation owner
 *   (`new-backend`, `new-backend-with-exact-fallback`, `new-rust-wasm`, `retained-upstream-js`).
 *
 * Usage:
 *   node tools/upstream/run_upstream_unit_tests.mjs [--suite core|addons|all] [--browser chrome|safari] [--dry-run] [--filter <substr>] [--out-dir <dir>] [--json]
 */

import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_UPSTREAM_DIR,
  REPO_ROOT,
  detectOracleImports,
  generateCandidateFacadeSource,
  loadUpstreamPin,
  rewriteModuleImports,
} from './candidate_resolver.mjs';
import { analyzeUnitTestSource } from './test_inventory.mjs';

const require = createRequire(new URL('../package.json', import.meta.url));
const acorn = require('acorn');
const walk = require('acorn-walk');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.hdr': 'application/octet-stream',
  '.fbx': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.bin': 'application/octet-stream',
  '.usd': 'application/octet-stream',
  '.usda': 'text/plain; charset=utf-8',
  '.usdc': 'application/octet-stream',
  '.usdz': 'application/octet-stream',
  '.ply': 'application/octet-stream',
  '.splat': 'application/octet-stream',
  '.ksplat': 'application/octet-stream',
  '.spz': 'application/octet-stream',
};

const isInsideDir = (full, base) => full === base || full.startsWith(base + path.sep);

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Could not locate Chrome binary (set CHROME_BIN)');
}

/**
 * Extracts exact ordered test module paths from an upstream registry file
 * (`test/unit/three.source.unit.js` or `test/unit/three.addons.unit.js`).
 */
export function extractSuiteRegistry(suite, upstreamDir = DEFAULT_UPSTREAM_DIR) {
  if (suite !== 'core' && suite !== 'addons') {
    throw new Error(`Unknown upstream unit suite "${suite}" (expected "core" or "addons")`);
  }
  const registryRel = suite === 'addons'
    ? 'test/unit/three.addons.unit.js'
    : 'test/unit/three.source.unit.js';
  const full = path.join(upstreamDir, registryRel);
  const code = fs.readFileSync(full, 'utf8');
  const ast = acorn.parse(code, { ecmaVersion: 'latest', sourceType: 'module' });
  const baseDir = path.posix.dirname(registryRel);
  const helpers = [];
  const testFiles = [];
  for (const node of ast.body) {
    if (node.type === 'ImportDeclaration' && typeof node.source.value === 'string') {
      const normalized = path.posix.normalize(path.posix.join(baseDir, node.source.value));
      if (normalized.endsWith('.tests.js')) testFiles.push(normalized);
      else helpers.push(normalized);
    }
  }
  return { registryRel, helpers, testFiles };
}

/**
 * Scans unmodified upstream test files via `test_inventory.mjs::analyzeUnitTestSource`
 * to build the authoritative inventory of upstream-existing skips, todos, and expected tests.
 */
export function buildUpstreamExpectations(testFiles, upstreamDir = DEFAULT_UPSTREAM_DIR) {
  const upstreamSkipKeys = new Set();
  const upstreamTodoKeys = new Set();
  const perFile = new Map();
  let staticActiveTests = 0;
  let staticSkipTests = 0;
  let staticTodoTests = 0;

  for (const rel of testFiles) {
    const full = path.join(upstreamDir, rel);
    if (!fs.existsSync(full)) continue;
    const code = fs.readFileSync(full, 'utf8');
    const info = analyzeUnitTestSource(code, rel, upstreamDir, null);
    perFile.set(rel, info);
    staticActiveTests += info.tests_count ?? 0;
    staticSkipTests += info.skip_count ?? 0;
    staticTodoTests += info.todo_count ?? 0;
    for (const t of info.tests ?? []) {
      if (t.kind === 'skip' && t.name) {
        upstreamSkipKeys.add(`${rel}::${t.name}`);
      } else if (t.kind === 'todo' && t.name) {
        upstreamTodoKeys.add(`${rel}::${t.name}`);
      }
    }
  }

  return {
    upstreamSkipKeys,
    upstreamTodoKeys,
    perFile,
    staticActiveTests,
    staticSkipTests,
    staticTodoTests,
  };
}

/**
 * Determines the primary production implementation owner for a test file based on
 * the modules it (and its test helpers) actually resolved through the candidate tree.
 */
export function classifyFileOwner(fileRel, resolutionLog, helperImports = [], runtimeOwners = []) {
  // Runtime route attribution (Plan §14.3) is ground truth when a renderer actually executed!
  if (Array.isArray(runtimeOwners) && runtimeOwners.length > 0) {
    const rt = new Set(runtimeOwners);
    if (rt.has('exact-backend-component') && rt.has('new-backend')) return 'mixed-new-and-exact';
    if (rt.has('exact-backend-component')) return 'exact-backend-component';
    if (rt.has('new-backend')) return 'new-backend';
    if (rt.has('new-rust-wasm')) return 'new-rust-wasm';
    if (rt.has('new-backend-with-exact-fallback')) return 'new-backend-with-exact-fallback';
  }
  const helperSet = new Set(helperImports);
  const owners = new Set();
  for (const rec of resolutionLog) {
    if (rec.test_module === fileRel || helperSet.has(rec.importer)) {
      if (rec.owner && rec.owner !== 'upstream-test-harness') {
        owners.add(rec.owner);
      }
    }
  }
  if (owners.has('oracle-renderer-leak')) return 'oracle-renderer-leak';
  if (owners.has('new-rust-wasm')) return 'new-rust-wasm';
  // Static import of `three` / `three/webgpu` without instantiating a renderer exercises
  // retained core/math/loader/node classes, NOT our WebGPU backend!
  return 'retained-upstream-js';
}

// QUnit modules can register data-dependent tests with duplicate names.
// Compare multisets so a surviving sibling or extra assertion in a different
// case cannot hide a missing test or assertion.
function inventoryDifferences(source, candidate, executed) {
  const counts = new Map();
  for (const [tests, delta] of [[source, 1], [candidate, -1]]) for (const t of tests) {
    const key = JSON.stringify([t.file, t.module, t.name, t.kind,
      ...(executed ? [t.assertionsExecuted, t.expectedAssertions] : [])]);
    counts.set(key, (counts.get(key) ?? 0) + delta);
  }
  return [...counts].filter(([, delta]) => delta !== 0).map(([key, delta]) => ({
    test: JSON.parse(key), missing: Math.max(0, delta), extra: Math.max(0, -delta),
  }));
}

export function reconcileSuiteInventory({
  expectedFiles,
  loadedFiles,
  testResults,
  setupErrors,
  expectations = null,
  registrations = [],
  reference = null,
  dryRun = false,
  filtered = false,
}) {
  const loadedSet = new Set(loadedFiles);
  const setupErrFiles = new Set(setupErrors.map((e) => e.file).filter(Boolean));
  const missingFiles = expectedFiles.filter((f) => !loadedSet.has(f) && !setupErrFiles.has(f));
  const testsByFile = new Map();
  for (const r of testResults) {
    if (!r.file) continue;
    testsByFile.set(r.file, (testsByFile.get(r.file) ?? 0) + 1);
  }
  const emptyActiveFiles = [];
  if (!dryRun && !filtered && expectations?.perFile) {
    for (const f of expectedFiles) {
      const info = expectations.perFile.get(f);
      if (info && (info.tests_count ?? 0) > 0 && !setupErrFiles.has(f) && (testsByFile.get(f) ?? 0) === 0) {
        emptyActiveFiles.push(f);
      }
    }
  }
  const registrationDiff = reference ? inventoryDifferences(reference.registrations ?? [], registrations, false) : [];
  const executionDiff = reference ? inventoryDifferences(reference.results ?? [], testResults, true) : [];
  return {
    ok: !setupErrors.length && !missingFiles.length && !emptyActiveFiles.length &&
      (!reference || reference.ok === true && !registrationDiff.length && !executionDiff.length),
    registrationDiff,
    executionDiff,
    expectedFileCount: expectedFiles.length,
    loadedFileCount: loadedSet.size,
    missingFiles,
    emptyActiveFiles,
    filesWithExecutedTests: testsByFile.size,
    ...(expectations ? { staticDeclaredActiveTests: expectations.staticActiveTests } : {}),
  };
}

function buildRunnerHtml({ suite, helpers, testFiles, upstreamSkipKeys, dryRun, filter, timeoutMs }, reference) {
  const configJson = JSON.stringify({
    suite,
    helpers,
    testFiles,
    upstreamSkipKeys: [...upstreamSkipKeys],
    dryRun,
    filter: filter ?? null,
    timeoutMs,
    reference,
  }).replace(/</g, '\\u003c').replace(/>/g, '\\u003e');
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>FrankenThreeD Upstream Unit Suite (${suite})</title>
  <link rel="icon" href="data:,">
</head>
<body>
<div id="qunit"></div>
<div id="qunit-fixture"></div>
${reference ? '<script type="importmap">{"imports":{"three":"/src/Three.js","three/webgpu":"/src/Three.WebGPU.js","three/tsl":"/src/Three.TSL.js"}}</script>' : ''}
<script type="module">
import { createStrictQUnitHarness } from '/tools/upstream/qunit_strict_harness.mjs';

const CFG = ${configJson};
const base = CFG.reference ? '/' : '/@f3d-test/';
const harness = createStrictQUnitHarness({
  upstreamSkipKeys: CFG.upstreamSkipKeys,
  dryRun: CFG.dryRun,
  testTimeoutMs: CFG.timeoutMs,
});
window.QUnit = harness.QUnit;
globalThis.QUnit = harness.QUnit;

window.addEventListener('error', (ev) => {
  harness.recordUnhandledError('window.error', ev.error ?? ev.message ?? 'Unknown window error');
});
window.addEventListener('unhandledrejection', (ev) => {
  harness.recordUnhandledError('unhandledrejection', ev.reason ?? 'Unhandled rejection');
});

async function run() {
  const loadedFiles = [];
  // Load upstream test utilities (console-wrapper.js, qunit-utils.js) first
  for (const helper of CFG.helpers) {
    harness.setCurrentFile(helper);
    try {
      await import(base + helper);
    } catch (err) {
      harness.recordSetupError(helper, err);
    }
  }
  // Always ensure qunit-utils.js is loaded for core/addon shared helpers if not already in helpers
  if (!CFG.helpers.includes('test/unit/utils/qunit-utils.js')) {
    harness.setCurrentFile('test/unit/utils/qunit-utils.js');
    try {
      await import(base + 'test/unit/utils/qunit-utils.js');
    } catch (err) {
      harness.recordSetupError('test/unit/utils/qunit-utils.js', err);
    }
  }

  for (const rel of CFG.testFiles) {
    harness.setCurrentFile(rel);
    try {
      await import(base + rel);
      loadedFiles.push(rel);
    } catch (err) {
      harness.recordSetupError(rel, err);
    }
  }

  const report = await harness.runAll({ filter: CFG.filter });
  return {
    suite: CFG.suite,
    userAgent: navigator.userAgent,
    hasWebGPU: Boolean(navigator.gpu),
    loadedFiles,
    registrations: harness.getRegisteredTests(),
    ...report,
  };
}

run().catch(err => ({
  ok: false, suite: CFG.suite, loadedFiles: [], results: [],
  setupErrors: [{ file: '__runner__', message: String(err?.stack ?? err) }],
})).then(async payload => {
  await fetch(CFG.reference ? '/__f3d_reference' : '/__f3d_report', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  // A new document keeps source modules, state and hooks out of the candidate.
  if (CFG.reference) location.replace('/?candidate');
});
</script>
</body>
</html>`;
}

/**
 * Runs one unmodified upstream Three.js r186 unit suite (`core` or `addons`) against
 * FrankenThreeD's candidate module-resolution tree in a real browser.
 */
export async function runUpstreamUnitSuite({
  suite = 'core',
  browser = 'chrome',
  dryRun = false,
  filter = null,
  fileFilter = null,
  timeoutMs = 30000,
  suiteTimeoutMs = 180000,
  upstreamDir = DEFAULT_UPSTREAM_DIR,
} = {}) {
  const pin = loadUpstreamPin();
  const { registryRel, helpers, testFiles: allTestFiles } = extractSuiteRegistry(suite, upstreamDir);
  const testFiles = fileFilter
    ? allTestFiles.filter((f) => f.includes(fileFilter))
    : allTestFiles;
  const expectations = buildUpstreamExpectations(testFiles, upstreamDir);
  const resolutionLog = [];
  const rewriteCache = new Map();
  const testModuleHelpers = new Map();

  let resolveReport;
  const reportPromise = new Promise((res) => { resolveReport = res; });

  let reference;
  const runner = {
    suite,
    helpers,
    testFiles,
    upstreamSkipKeys: expectations.upstreamSkipKeys,
    dryRun,
    filter,
    timeoutMs,
  };

  const server = http.createServer((req, res) => {
    let urlPath;
    try {
      urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
    } catch {
      res.writeHead(400);
      res.end('Bad URI encoding');
      return;
    }

    if (req.method === 'POST' && (urlPath === '/__f3d_report' || urlPath === '/__f3d_reference')) {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        try {
          if (urlPath === '/__f3d_reference') reference = JSON.parse(body);
          else resolveReport(JSON.parse(body));
        } catch (e) { resolveReport({ ok: false, error: String(e) }); }
      });
      return;
    }

    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(buildRunnerHtml(runner, req.url !== '/?candidate'));
      return;
    }

    // 1. Production candidate facades (zero test-only aliases!)
    if (urlPath.startsWith('/@f3d-candidate/')) {
      const code = generateCandidateFacadeSource(urlPath, { upstreamDir });
      if (code === null) {
        res.writeHead(404);
        res.end(`Unknown candidate facade: ${urlPath}`);
        return;
      }
      res.writeHead(200, { 'content-type': 'text/javascript; charset=utf-8' });
      res.end(code);
      return;
    }

    // 2. Unchanged upstream test modules & helpers (ONLY import specifiers redirected via AST)
    if (urlPath.startsWith('/@f3d-test/')) {
      const rel = path.posix.normalize(urlPath.slice('/@f3d-test/'.length));
      const full = path.resolve(upstreamDir, rel);
      if (!isInsideDir(full, upstreamDir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404);
        res.end(`Missing test module: ${rel}`);
        return;
      }
      let outCode = rewriteCache.get(`test:${rel}`);
      if (outCode === undefined) {
        const raw = fs.readFileSync(full, 'utf8');
        const rewritten = rewriteModuleImports(raw, rel, {
          testModule: rel,
          upstreamDir,
          pin,
          resolutionLog,
        });
        // Track helper dependencies per test module so owner attribution covers transitive helpers (e.g. gpu-test-utils.js)
        const helperDeps = rewritten.imports
          .filter((imp) => imp.normalized_upstream?.startsWith('test/'))
          .map((imp) => imp.normalized_upstream);
        if (helperDeps.length > 0) testModuleHelpers.set(rel, helperDeps);
        outCode = rewritten.code;
        rewriteCache.set(`test:${rel}`, outCode);
      }
      res.writeHead(200, { 'content-type': 'text/javascript; charset=utf-8' });
      res.end(outCode);
      return;
    }

    // 3. Declared retained pinned upstream modules (served verbatim; relative imports stay inside /@f3d-retained/)
    if (urlPath.startsWith('/@f3d-retained/')) {
      const rel = path.posix.normalize(urlPath.slice('/@f3d-retained/'.length));
      const full = path.resolve(upstreamDir, rel);
      if (!isInsideDir(full, upstreamDir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404);
        res.end(`Missing retained module: ${rel}`);
        return;
      }
      const ext = path.extname(full);
      if (ext === '.js' || ext === '.mjs') {
        // Only rewrite bare `three` / `three/tsl` / `three/webgpu` / `three/addons/...` specifiers inside retained JSM addons!
        let outCode = rewriteCache.get(`retained:${rel}`);
        if (outCode === undefined) {
          const raw = fs.readFileSync(full, 'utf8');
          if (/\bfrom\s+['"]three(?:\/|['"])|\bimport\s*\(\s*['"]three(?:\/|['"])/.test(raw)) {
            // Rewrite bare package imports inside examples/jsm addons while leaving relative intra-tree imports untouched
            const ast = acorn.parse(raw, { ecmaVersion: 'latest', sourceType: 'module' });
            const chunks = [];
            let pos = 0;
            const bareTarget = (spec) => {
              if (spec === 'three') return '/@f3d-candidate/three.mjs';
              if (spec === 'three/webgpu') return '/@f3d-candidate/three-webgpu.mjs';
              if (spec === 'three/tsl') return '/@f3d-retained/src/Three.TSL.js';
              if (spec.startsWith('three/addons/')) {
                const sub = path.posix.normalize('examples/jsm/' + spec.slice('three/addons/'.length));
                return sub === 'examples/jsm/objects/MarchingCubes.js'
                  ? '/@f3d-candidate/marching-cubes.mjs'
                  : `/@f3d-retained/${sub}`;
              }
              if (spec.startsWith('three/examples/jsm/')) {
                const sub = path.posix.normalize('examples/jsm/' + spec.slice('three/examples/jsm/'.length));
                return sub === 'examples/jsm/objects/MarchingCubes.js'
                  ? '/@f3d-candidate/marching-cubes.mjs'
                  : `/@f3d-retained/${sub}`;
              }
              return null;
            };
            const edits = [];
            const visitSrc = (s) => {
              if (s && s.type === 'Literal' && typeof s.value === 'string') {
                const rep = bareTarget(s.value);
                if (rep) edits.push({ start: s.start, end: s.end, rep: JSON.stringify(rep) });
              }
            };
            walk.simple(ast, {
              ImportDeclaration(n) { visitSrc(n.source); },
              ExportNamedDeclaration(n) { if (n.source) visitSrc(n.source); },
              ExportAllDeclaration(n) { visitSrc(n.source); },
              ImportExpression(n) { visitSrc(n.source); },
            });
            edits.sort((a, b) => a.start - b.start);
            for (const ed of edits) {
              chunks.push(raw.slice(pos, ed.start), ed.rep);
              pos = ed.end;
            }
            chunks.push(raw.slice(pos));
            outCode = chunks.join('');
          } else {
            outCode = raw;
          }
          rewriteCache.set(`retained:${rel}`, outCode);
        }
        res.writeHead(200, { 'content-type': 'text/javascript; charset=utf-8' });
        res.end(outCode);
        return;
      }
      res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
      return;
    }

    // 4. FrankenThreeD production modules under /tools/...
    if (urlPath.startsWith('/tools/')) {
      const rel = path.posix.normalize(urlPath.slice(1));
      const full = path.resolve(REPO_ROOT, rel);
      if (!isInsideDir(full, path.join(REPO_ROOT, 'tools')) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404);
        res.end(`Missing tool module: ${rel}`);
        return;
      }
      const ext = path.extname(full);
      res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
      return;
    }

    // 5. Upstream static fixtures (e.g. /examples/models/fbx/morph_test.fbx, /files/..., /test/...)
    const cleanRel = path.posix.normalize(urlPath.replace(/^\/+/, ''));
    const upstreamStatic = path.resolve(upstreamDir, cleanRel);
    if (isInsideDir(upstreamStatic, upstreamDir) && fs.existsSync(upstreamStatic) && !fs.statSync(upstreamStatic).isDirectory()) {
      const ext = path.extname(upstreamStatic);
      res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
      fs.createReadStream(upstreamStatic).pipe(res);
      return;
    }

    res.writeHead(404);
    res.end(`Not found: ${urlPath}`);
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/`;

  let proc = null;
  let userDataDir = null;
  let timeoutHandle = null;
  try {
    if (browser === 'safari') {
      execFileSync('open', ['-a', 'Safari', url]);
    } else {
      const chromeBin = findChromeBinary();
      userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), `f3d-18a-${suite}-`));
      proc = spawn(chromeBin, [
        '--headless=new',
        '--no-sandbox',
        '--disable-gpu-sandbox',
        '--enable-unsafe-webgpu',
        '--use-gl=angle',
        '--use-angle=metal',
        '--enable-features=Vulkan,WebGPU',
        '--ignore-gpu-blocklist',
        `--user-data-dir=${userDataDir}`,
        url,
      ], { stdio: ['ignore', 'pipe', 'pipe'] });
    }

    const rawReport = await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timeoutHandle = setTimeout(() => rej(new Error(`Upstream suite "${suite}" timed out after ${suiteTimeoutMs}ms`)), suiteTimeoutMs);
        timeoutHandle.unref?.();
      }),
    ]);

    const oracleAudit = detectOracleImports(resolutionLog);
    const reconciliation = reconcileSuiteInventory({
      expectedFiles: testFiles,
      loadedFiles: rawReport.loadedFiles ?? [],
      testResults: rawReport.results ?? [],
      registrations: rawReport.registrations ?? [],
      reference: reference ?? {ok: false},
      setupErrors: rawReport.setupErrors ?? [],
      expectations,
      dryRun,
      filtered: Boolean(filter || fileFilter),
    });

    // Attach true implementation owner per test and aggregate counts SEPARATELY by owner
    // (Honesty Contract: never merge retained JS and new-backend passes into one flattering %).
    const collectTransitiveHelpers = (startFile) => {
      const seen = new Set();
      const stack = [...(testModuleHelpers.get(startFile) ?? [])];
      while (stack.length > 0) {
        const h = stack.pop();
        if (seen.has(h)) continue;
        seen.add(h);
        for (const sub of testModuleHelpers.get(h) ?? []) stack.push(sub);
      }
      return [...seen];
    };
    const byOwner = {};
    const enrichedResults = (rawReport.results ?? []).map((r) => {
      const helpersForFile = collectTransitiveHelpers(r.file);
      const owner = classifyFileOwner(r.file, resolutionLog, helpersForFile, r.runtimeOwners);
      const bucket = (byOwner[owner] ??= {
        pass: 0,
        fail: 0,
        upstreamTodo: 0,
        upstreamTodoUnexpectedPass: 0,
        upstreamSkip: 0,
        candidateSkipFail: 0,
        assertions: 0,
      });
      bucket.assertions += r.assertionsExecuted ?? 0;
      if (r.status === 'pass') bucket.pass += 1;
      else if (r.status === 'fail') bucket.fail += 1;
      else if (r.status === 'upstream-todo') bucket.upstreamTodo += 1;
      else if (r.status === 'upstream-todo-unexpected-pass') bucket.upstreamTodoUnexpectedPass += 1;
      else if (r.status === 'upstream-skip') bucket.upstreamSkip += 1;
      else if (r.status === 'candidate-skip-fail') bucket.candidateSkipFail += 1;
      return { ...r, owner };
    });

    const overallOk =
      Boolean(rawReport.ok) &&
      oracleAudit.ok &&
      reconciliation.ok &&
      (dryRun || (rawReport.counts?.executed ?? 0) > 0);

    return {
      ok: overallOk,
      suite,
      registry: registryRel,
      browser,
      dryRun,
      revision: pin.commit,
      userAgent: rawReport.userAgent ?? null,
      hasWebGPU: Boolean(rawReport.hasWebGPU),
      counts: rawReport.counts ?? {},
      reference: {ok: reference?.ok === true, counts: reference?.counts, setupErrors: reference?.setupErrors,
        unhandledErrors: reference?.unhandledErrors, failures: reference?.results?.filter(r => r.status === 'fail')},
      byOwner,
      oracleAudit: {
        ok: oracleAudit.ok,
        totalImportsLogged: resolutionLog.length,
        oracleViolations: oracleAudit.oracleViolations,
        unresolvedImports: oracleAudit.unresolvedImports,
      },
      reconciliation,
      setupErrors: rawReport.setupErrors ?? [],
      unhandledErrors: rawReport.unhandledErrors ?? [],
      failures: enrichedResults.filter((r) => r.status === 'fail' || r.status === 'candidate-skip-fail'),
      upstreamUnproven: enrichedResults.filter((r) => r.status === 'upstream-todo' || r.status === 'upstream-skip' || r.status === 'upstream-todo-unexpected-pass'),
      results: enrichedResults,
      resolutionLog,
    };
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    if (proc) proc.kill('SIGKILL');
    if (browser === 'safari') {
      try {
        execFileSync('osascript', [
          '-e',
          `tell application "Safari" to close (every tab of every window whose URL starts with "${url}")`,
        ], { stdio: 'ignore' });
      } catch {}
    }
    if (userDataDir) {
      try { fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
    }
    server.closeAllConnections?.();
    server.close();
  }
}

function writeEvidence(report, baseEvidenceDir) {
  const dir18a1 = path.join(baseEvidenceDir, '18a.1');
  const dir18a2 = path.join(baseEvidenceDir, '18a.2');
  fs.mkdirSync(dir18a1, { recursive: true });
  fs.mkdirSync(dir18a2, { recursive: true });

  const tag = `${report.suite}_${report.browser}${report.dryRun ? '_dryrun' : ''}`;
  // 18a.1: Per-import resolution log & oracle audit
  const resLogPath = path.join(dir18a1, `resolution_${tag}.json`);
  fs.writeFileSync(resLogPath, JSON.stringify({
    suite: report.suite,
    browser: report.browser,
    revision: report.revision,
    oracleAudit: report.oracleAudit,
    reconciliation: report.reconciliation,
    resolutionLog: report.resolutionLog,
  }, null, 2) + '\n', 'utf8');

  // 18a.2: Suite summary + per-test JSONL results
  const summaryPath = path.join(dir18a2, `summary_${tag}.json`);
  const jsonlPath = path.join(dir18a2, `results_${tag}.jsonl`);
  const { resolutionLog: _rl, results, ...summary } = report;
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  fs.writeFileSync(
    jsonlPath,
    results.map((r) => JSON.stringify(r)).join('\n') + (results.length ? '\n' : ''),
    'utf8',
  );
  return { resLogPath, summaryPath, jsonlPath };
}

// CLI entry point
const isMain = Boolean(process.argv[1]) && (() => {
  try {
    return fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
  }
})();
if (isMain) {
  const args = process.argv.slice(2);
  let suiteArg = 'core';
  let browser = 'chrome';
  let dryRun = false;
  let filter = null;
  let fileFilter = null;
  let jsonOut = false;
  let evidenceDir = path.join(REPO_ROOT, 'evidence');
  let noWrite = false;

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--suite' && i + 1 < args.length) suiteArg = args[++i];
    else if (a === '--browser' && i + 1 < args.length) browser = args[++i];
    else if (a === '--dry-run') dryRun = true;
    else if (a === '--filter' && i + 1 < args.length) filter = args[++i];
    else if (a === '--file-filter' && i + 1 < args.length) fileFilter = args[++i];
    else if (a === '--out-dir' && i + 1 < args.length) evidenceDir = path.resolve(args[++i]);
    else if (a === '--no-write') noWrite = true;
    else if (a === '--json') jsonOut = true;
  }

  const suites = suiteArg === 'all' ? ['core', 'addons'] : [suiteArg];
  let allOk = true;
  const summaries = [];

  for (const s of suites) {
    const report = await runUpstreamUnitSuite({
      suite: s,
      browser,
      dryRun,
      filter,
      fileFilter,
    });
    const written = noWrite ? null : writeEvidence(report, evidenceDir);
    const compact = {
      ok: report.ok,
      suite: report.suite,
      browser: report.browser,
      dryRun: report.dryRun,
      revision: report.revision,
      hasWebGPU: report.hasWebGPU,
      counts: report.counts,
      byOwner: report.byOwner,
      oracleAudit: {
        ok: report.oracleAudit.ok,
        totalImportsLogged: report.oracleAudit.totalImportsLogged,
        oracleViolations: report.oracleAudit.oracleViolations.length,
        unresolvedImports: report.oracleAudit.unresolvedImports.length,
      },
      reconciliation: report.reconciliation,
      setupErrorCount: report.setupErrors.length,
      unhandledErrorCount: report.unhandledErrors.length,
      failureCount: report.failures.length,
      sampleFailures: report.failures.slice(0, 10).map((f) => ({
        file: f.file,
        module: f.module,
        name: f.name,
        owner: f.owner,
        status: f.status,
        firstFailure: f.failures?.[0] ?? null,
      })),
      sampleSetupErrors: report.setupErrors.slice(0, 10),
      evidence: written,
    };
    summaries.push(compact);
    if (!report.ok) allOk = false;
    if (!jsonOut) {
      console.log(`[upstream-unit:${s}:${browser}${dryRun ? ':dry-run' : ''}]`, JSON.stringify(compact, null, 2));
    }
  }

  if (jsonOut) {
    console.log(JSON.stringify(suites.length === 1 ? summaries[0] : summaries, null, 2));
  }
  process.exit(allOk ? 0 : 1);
}
