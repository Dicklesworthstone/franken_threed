import test from 'node:test';
import assert from 'node:assert/strict';
import {
  auditTestModuleResolutions,
  detectOracleImports,
  generateCandidateFacadeSource,
  resolveCandidateImport,
  rewriteModuleImports,
} from './candidate_resolver.mjs';
import { createStrictQUnitHarness, qunitEquiv } from './qunit_strict_harness.mjs';
import {
  classifyFileOwner,
  extractSuiteRegistry,
  reconcileSuiteInventory,
} from './run_upstream_unit_tests.mjs';

test('F3D-18a.1: candidate resolver maps package, src-level, and addon paths to production targets without editing upstream', () => {
  const rWebgpuPkg = resolveCandidateImport({
    specifier: 'three/webgpu',
    importerRel: 'test/unit/addons/tsl/gpu-test-utils.js',
  });
  assert.equal(rWebgpuPkg.resolved, '/@f3d-candidate/three-webgpu.mjs');
  assert.equal(rWebgpuPkg.owner, 'new-backend');
  assert.equal(rWebgpuPkg.candidate_redirected, true);
  assert.equal(rWebgpuPkg.is_oracle_violation, false);

  const rWebgpuSrc = resolveCandidateImport({
    specifier: '../../../../../src/renderers/webgpu/WebGPURenderer.js',
    importerRel: 'test/unit/src/renderers/webgpu/WebGPURenderer.tests.js',
  });
  assert.equal(rWebgpuSrc.resolved, '/@f3d-candidate/webgpu-renderer.mjs');
  assert.equal(rWebgpuSrc.owner, 'new-backend');
  assert.equal(rWebgpuSrc.candidate_redirected, true);

  const rWebglSrc = resolveCandidateImport({
    specifier: '../../../../src/renderers/WebGLRenderer.js',
    importerRel: 'test/unit/src/renderers/WebGLRenderer.tests.js',
  });
  assert.equal(rWebglSrc.resolved, '/@f3d-candidate/webgl-renderer.mjs');
  assert.equal(rWebglSrc.owner, 'new-backend-with-exact-fallback');
  assert.equal(rWebglSrc.candidate_redirected, true);

  const rThreePkg = resolveCandidateImport({
    specifier: 'three',
    importerRel: 'test/unit/addons/utils/BufferGeometryUtils.tests.js',
  });
  assert.equal(rThreePkg.resolved, '/@f3d-candidate/three.mjs');
  assert.equal(rThreePkg.candidate_redirected, true);

  const rMcAddon = resolveCandidateImport({
    specifier: '../../../../examples/jsm/objects/MarchingCubes.js',
    importerRel: 'test/unit/addons/objects/MarchingCubes.tests.js',
  });
  assert.equal(rMcAddon.resolved, '/@f3d-candidate/marching-cubes.mjs');
  assert.equal(rMcAddon.owner, 'new-rust-wasm');
  assert.equal(rMcAddon.candidate_redirected, true);

  const rVector3 = resolveCandidateImport({
    specifier: '../../../../src/math/Vector3.js',
    importerRel: 'test/unit/src/math/Vector3.tests.js',
  });
  assert.equal(rVector3.resolved, '/@f3d-retained/src/math/Vector3.js');
  assert.equal(rVector3.owner, 'retained-upstream-js');
  assert.equal(rVector3.error, null);

  const rTraversal = resolveCandidateImport({
    specifier: '../../../../../../etc/passwd',
    importerRel: 'test/unit/src/math/Vector3.tests.js',
  });
  assert.equal(rTraversal.owner, 'unresolved');
  assert.ok(rTraversal.error);

  // Verify candidate facades point at real production modules (zero test-only shims)
  const webgpuFacade = generateCandidateFacadeSource('/@f3d-candidate/three-webgpu.mjs');
  assert.ok(webgpuFacade.includes('/tools/ingest/three_renderer.mjs'));
  assert.ok(webgpuFacade.includes('createWebGPURendererClass'));
  const mcFacade = generateCandidateFacadeSource('/@f3d-candidate/marching-cubes.mjs');
  assert.ok(mcFacade.includes('/tools/ingest/marching_cubes_adapter.mjs'));
});

test('F3D-18a.1: oracle-import detector flags injected untouched oracle renderer imports at error level', () => {
  const syntheticTestSource = `
    import { Vector3 } from '../../../../src/math/Vector3.js';
    import { WebGPURenderer } from 'three/webgpu';
    export const v = new Vector3();
  `;
  // Properly routed through candidate tree -> 0 violations
  const cleanLog = [];
  const cleanOut = rewriteModuleImports(syntheticTestSource, 'test/unit/src/math/Synthetic.tests.js', {
    resolutionLog: cleanLog,
  });
  assert.ok(cleanOut.code.includes('/@f3d-candidate/three-webgpu.mjs'));
  assert.ok(cleanOut.code.includes('export const v = new Vector3();'));
  const cleanAudit = detectOracleImports(cleanLog);
  assert.equal(cleanAudit.ok, true);
  assert.equal(cleanAudit.oracleViolations.length, 0);

  // Injected unrouted oracle renderer import -> MUST be caught at error severity!
  const leakedLog = [];
  rewriteModuleImports(syntheticTestSource, 'test/unit/src/math/Synthetic.tests.js', {
    resolutionLog: leakedLog,
    bypassCandidateRouting: true,
  });
  const leakAudit = detectOracleImports(leakedLog);
  assert.equal(leakAudit.ok, false);
  assert.equal(leakAudit.oracleViolations.length, 1);
  assert.equal(leakAudit.oracleViolations[0].level, 'error');
  assert.equal(leakAudit.oracleViolations[0].code, 'ORACLE_IMPORT_VIOLATION');
  assert.equal(leakAudit.oracleViolations[0].normalized_upstream, 'src/Three.WebGPU.js');
});

test('F3D-18a.1: static dry-run audit resolves every import across all 252 upstream core + addon unit test modules with 0 oracle leaks', () => {
  const core = extractSuiteRegistry('core');
  const addons = extractSuiteRegistry('addons');
  assert.ok(core.testFiles.length >= 200, `expected >=200 core test files, got ${core.testFiles.length}`);
  assert.ok(addons.testFiles.length >= 45, `expected >=45 addon test files, got ${addons.testFiles.length}`);

  const audit = auditTestModuleResolutions([...core.helpers, ...core.testFiles, ...addons.testFiles]);
  assert.equal(audit.ok, true, JSON.stringify({
    oracleViolations: audit.oracleViolations.slice(0, 5),
    unresolvedImports: audit.unresolvedImports.slice(0, 5),
  }));
  assert.equal(audit.oracleViolations.length, 0);
  assert.equal(audit.unresolvedImports.length, 0);
  assert.ok(audit.totalImportsResolved > 600);
  assert.ok((audit.ownerCounts['new-backend'] ?? 0) >= 1, 'TSL gpu-test-utils must resolve to new-backend');
  assert.ok((audit.ownerCounts['retained-upstream-js'] ?? 0) > 400);
});

test('F3D-18a.2: strict QUnit harness enforces assertion counts, setup/unhandled errors, candidate-skip failures, and visible upstream todos/skips', async () => {
  const h = createStrictQUnitHarness({
    upstreamSkipKeys: ['synthetic.tests.js::upstream existing skip'],
  });
  const { QUnit } = h;
  h.setCurrentFile('synthetic.tests.js');

  QUnit.module('Synthetic', (hooks) => {
    let beforeCount = 0;
    hooks.before(() => { beforeCount += 1; });

    QUnit.test('passing active test', (assertQ) => {
      assertQ.expect(3);
      assertQ.strictEqual(beforeCount, 1);
      assertQ.deepEqual({ a: new Float32Array([1, 2]), fn: function same() { return 1; } }, { a: new Float32Array([1, 2]), fn: function same() { return 1; } });
      assertQ.closeTo(1.001, 1.0, 0.01);
    });

    QUnit.test('assertion count shortfall fails', (assertQ) => {
      assertQ.expect(3);
      assertQ.ok(true);
    });

    QUnit.test('zero assertions fails without expect(0)', () => {
      // intentionally empty
    });

    QUnit.todo('upstream todo stays visible not passed', (assertQ) => {
      assertQ.ok(false, 'unimplemented upstream');
    });

    QUnit.skip('upstream existing skip', (assertQ) => {
      assertQ.ok(true);
    });

    QUnit.skip('illegal candidate-only skip', (assertQ) => {
      assertQ.ok(true);
    });
  });

  const report = await h.runAll();
  assert.equal(report.ok, false);
  const byName = new Map(report.results.map((r) => [r.name, r]));

  assert.equal(byName.get('passing active test').status, 'pass');
  assert.equal(byName.get('passing active test').assertionsExecuted, 3);
  assert.equal(byName.get('assertion count shortfall fails').status, 'fail');
  assert.equal(byName.get('zero assertions fails without expect(0)').status, 'fail');
  assert.equal(byName.get('upstream todo stays visible not passed').status, 'upstream-todo');
  assert.equal(byName.get('upstream existing skip').status, 'upstream-skip');
  assert.equal(byName.get('illegal candidate-only skip').status, 'candidate-skip-fail');

  // Verify setup errors and unhandled rejections fail an otherwise green suite
  const h2 = createStrictQUnitHarness();
  h2.setCurrentFile('broken.tests.js');
  h2.QUnit.test('passing test', (a) => a.ok(true));
  h2.recordSetupError('broken_import.tests.js', new SyntaxError('bad syntax'));
  h2.recordUnhandledError('unhandledrejection', new Error('late async failure'));
  const r2 = await h2.runAll();
  assert.equal(r2.ok, false);
  assert.equal(r2.counts.setupErrors, 1);
  assert.equal(r2.counts.unhandledErrors, 1);

  // Verify QUnit equiv rejects distinct functions, matches identical closures, and handles shared DAG refs
  assert.equal(qunitEquiv(function a() { return 1; }, function b() { return 2; }), false);
  assert.equal(qunitEquiv(function a() { return 1; }, function a() { return 1; }), true);
  const shared = { x: 1 };
  assert.equal(qunitEquiv([shared, shared], [{ x: 1 }, { x: 1 }]), true);
  // Set comparison must consume matched slots so duplicate-equivalent objects cannot match the same element twice
  assert.equal(qunitEquiv(new Set([shared, { x: 1 }]), new Set([shared, { x: 2 }])), false);
  assert.equal(qunitEquiv(new Set([shared, { x: 2 }]), new Set([{ x: 2 }, { x: 1 }])), true);

  // Verify default harness (no upstreamSkipKeys) rejects any candidate-only skip!
  const hDefault = createStrictQUnitHarness();
  hDefault.setCurrentFile('any.tests.js');
  hDefault.QUnit.skip('unapproved skip', (a) => a.ok(true));
  const rDefault = await hDefault.runAll();
  assert.equal(rDefault.ok, false);
  assert.equal(rDefault.results[0].status, 'candidate-skip-fail');
});

test('F3D-18a.2: reconcile dynamic tests, duplicate names and assertion counts against the source run', () => {
  const file = 'cases.tests.js';
  const results = [1, 2, 3].map(assertionsExecuted => ({
    file, module: 'nested', name: 'generated', kind: 'test', assertionsExecuted, expectedAssertions: null,
  }));
  const reference = {ok: true, results, registrations: results};
  const check = (testResults, registrations = testResults, changes = {}) => reconcileSuiteInventory({
    expectedFiles: [file], loadedFiles: [file], setupErrors: [], testResults, registrations, reference, ...changes,
  });
  assert.equal(check(results.toReversed()).ok, true);
  assert.equal(check(results.slice(1)).ok, false);
  assert.equal(check(results.slice(1), results).ok, false);
  assert.equal(check(results, results.slice(1)).ok, false);
  assert.equal(check([...results, results[0]]).ok, false);
  for (const change of [{assertionsExecuted: 1}, {kind: 'skip'}, {module: 'other'}, {expectedAssertions: 2}]) {
    assert.equal(check(results.with(1, {...results[1], ...change})).ok, false, JSON.stringify(change));
  }
  assert.equal(check(results, results, {setupErrors: [{file}]}).ok, false);
  assert.equal(check(results, results, {reference: {...reference, ok: false}}).ok, false);
});

test('F3D-18a.2: inventory reconciliation detects missing files, silent empty active files, and runtime owner attribution', () => {
  const recBad = reconcileSuiteInventory({
    expectedFiles: ['a.tests.js', 'b.tests.js'],
    loadedFiles: ['a.tests.js'],
    testResults: [{ file: 'a.tests.js' }],
    setupErrors: [],
  });
  assert.equal(recBad.ok, false);
  assert.deepEqual(recBad.missingFiles, ['b.tests.js']);

  const recEmpty = reconcileSuiteInventory({
    expectedFiles: ['a.tests.js'],
    loadedFiles: ['a.tests.js'],
    testResults: [],
    setupErrors: [],
    expectations: { staticActiveTests: 3, perFile: new Map([['a.tests.js', { tests_count: 3 }]]) },
  });
  assert.equal(recEmpty.ok, false);
  assert.deepEqual(recEmpty.emptyActiveFiles, ['a.tests.js']);

  // Runtime route attribution takes precedence so forceWebGL tests never inflate new-backend counts!
  assert.equal(classifyFileOwner('t.tests.js', [], [], ['exact-backend-component']), 'exact-backend-component');
  assert.equal(classifyFileOwner('t.tests.js', [], [], ['new-backend']), 'new-backend');
  assert.equal(classifyFileOwner('t.tests.js', [], [], ['new-backend', 'exact-backend-component']), 'mixed-new-and-exact');
  assert.equal(classifyFileOwner('t.tests.js', [], [], []), 'retained-upstream-js');
});
