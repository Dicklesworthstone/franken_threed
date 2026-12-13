/**
 * Candidate Module-Resolution Tree for Unchanged Upstream Three.js r186 Tests (F3D-18a.1).
 *
 * Redirects every upstream import path (package specifiers like `three`, `three/webgpu`,
 * `three/tsl`, `three/addons/...` AND src-level relative paths like `../../src/...` and
 * `../../../../examples/jsm/...`) to FrankenThreeD's production compatibility exports
 * WITHOUT modifying a single byte of `upstream/three.js/`.
 *
 * Honesty & Ownership Contract (Plan §14.2, AGENTS.md):
 * - Original test bodies, expected values, and assertions remain untouched.
 * - Every resolved import is recorded with its true production owner
 *   (`new-backend`, `new-rust-wasm`, `new-backend-with-exact-fallback`,
 *    `retained-upstream-js`, `upstream-test-harness`).
 * - Hidden or test-only delegation is forbidden; mapped targets are the production modules.
 * - An explicit oracle-import detector flags any unrouted import of an untouched oracle
 *   renderer at `error` severity.
 */

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const require = createRequire(new URL('../package.json', import.meta.url));
const acorn = require('acorn');
const walk = require('acorn-walk');
const MagicStringMod = require('magic-string');
const MagicString = MagicStringMod.default ?? MagicStringMod;

import { specializeMarchingCubesModule } from '../ingest/marching_cubes_specialization.mjs';

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(THIS_DIR, '../..');
export const DEFAULT_UPSTREAM_DIR = path.join(REPO_ROOT, 'upstream/three.js');

export function loadUpstreamPin(pinPath = path.join(THIS_DIR, 'pin.json')) {
  const raw = JSON.parse(fs.readFileSync(pinPath, 'utf8'));
  return Object.freeze({
    packageName: raw.package_name ?? raw.package ?? 'three',
    release: raw.release ?? 'r186',
    commit: raw.commit ?? raw.source_commit ?? '148ef33ecb6d2502ff796d4554abd1549c95d519',
  });
}

// Oracle renderer modules that MUST NEVER be imported directly by a test module
// bypassing the production candidate routing facade.
export const ORACLE_RENDERER_PATHS = Object.freeze(new Set([
  'src/Three.js',
  'src/Three.WebGPU.js',
  'src/renderers/webgpu/WebGPURenderer.js',
  'src/renderers/WebGLRenderer.js',
  'build/three.webgpu.js',
  'build/three.webgpu.min.js',
  'build/three.module.js',
  'build/three.module.min.js',
]));

// Production candidate route table derived from the compatibility/build routing contract.
// Every target maps to a genuine production FrankenThreeD module or facade (zero test-only shims).
export const CANDIDATE_ROUTE_TABLE = Object.freeze({
  'src/Three.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/three.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend-with-exact-fallback',
    submissionPath: 'new-webgpu-or-exact-webgl',
    instance: 'createWebGLRendererClass',
  }),
  'src/Three.WebGPU.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/three-webgpu.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend',
    submissionPath: 'new-webgpu-with-exact-webgl-fallback',
    instance: 'createWebGPURendererClass',
  }),
  'build/three.webgpu.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/three-webgpu.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend',
    submissionPath: 'new-webgpu-with-exact-webgl-fallback',
    instance: 'createWebGPURendererClass',
  }),
  'build/three.webgpu.min.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/three-webgpu.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend',
    submissionPath: 'new-webgpu-with-exact-webgl-fallback',
    instance: 'createWebGPURendererClass',
  }),
  'build/three.module.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/three.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend-with-exact-fallback',
    submissionPath: 'new-webgpu-or-exact-webgl',
    instance: 'createWebGLRendererClass',
  }),
  'build/three.module.min.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/three.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend-with-exact-fallback',
    submissionPath: 'new-webgpu-or-exact-webgl',
    instance: 'createWebGLRendererClass',
  }),
  'src/renderers/webgpu/WebGPURenderer.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/webgpu-renderer.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend',
    submissionPath: 'new-webgpu-with-exact-webgl-fallback',
    instance: 'createWebGPURendererClass',
  }),
  'src/renderers/WebGLRenderer.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/webgl-renderer.mjs',
    productionModule: 'tools/ingest/three_renderer.mjs',
    owner: 'new-backend-with-exact-fallback',
    submissionPath: 'new-webgpu-or-exact-webgl',
    instance: 'createWebGLRendererClass',
  }),
  'examples/jsm/objects/MarchingCubes.js': Object.freeze({
    candidateUrl: '/@f3d-candidate/marching-cubes.mjs',
    productionModule: 'tools/ingest/marching_cubes_adapter.mjs',
    owner: 'new-rust-wasm',
    submissionPath: 'rust-wasm-marching-cubes',
    instance: 'MarchingCubes',
  }),
});

/**
 * Resolves any bare or relative upstream specifier to its normalized upstream-relative
 * POSIX path (e.g. `src/math/Vector3.js`, `examples/jsm/loaders/GLTFLoader.js`).
 */
export function normalizeUpstreamSpecifier(specifier, importerRel = '') {
  if (typeof specifier !== 'string' || !specifier.trim()) return null;
  const spec = specifier.trim();

  if (spec === 'three') return 'src/Three.js';
  if (spec === 'three/webgpu') return 'src/Three.WebGPU.js';
  if (spec === 'three/tsl') return 'src/Three.TSL.js';
  if (spec.startsWith('three/addons/')) {
    return path.posix.normalize('examples/jsm/' + spec.slice('three/addons/'.length));
  }
  if (spec.startsWith('three/examples/jsm/')) {
    return path.posix.normalize('examples/jsm/' + spec.slice('three/examples/jsm/'.length));
  }
  if (spec.startsWith('three/src/')) {
    return path.posix.normalize('src/' + spec.slice('three/src/'.length));
  }
  if (spec.startsWith('three/')) {
    return path.posix.normalize(spec.slice('three/'.length));
  }

  if (spec.startsWith('./') || spec.startsWith('../')) {
    const baseDir = importerRel ? path.posix.dirname(importerRel) : '';
    return path.posix.normalize(path.posix.join(baseDir, spec));
  }

  if (spec.startsWith('/upstream/three.js/')) {
    return path.posix.normalize(spec.slice('/upstream/three.js/'.length));
  }
  if (spec.startsWith('/src/') || spec.startsWith('/examples/') || spec.startsWith('/test/') || spec.startsWith('/build/')) {
    return path.posix.normalize(spec.slice(1));
  }

  return null;
}

/**
 * Resolves an upstream import specifier through FrankenThreeD's production candidate
 * routing table without editing the oracle checkout.
 *
 * Returns a structured resolution record suitable for the per-import audit log (`evidence/18a.1/`).
 */
export function resolveCandidateImport({
  specifier,
  importerRel,
  testModule = importerRel,
  upstreamDir = DEFAULT_UPSTREAM_DIR,
  pin = loadUpstreamPin(),
  bypassCandidateRouting = false,
} = {}) {
  const normalized = normalizeUpstreamSpecifier(specifier, importerRel);
  if (!normalized) {
    return {
      test_module: testModule,
      importer: importerRel,
      specifier,
      normalized_upstream: null,
      resolved: null,
      resolved_fs_path: null,
      owner: 'unresolved',
      package: pin.packageName,
      revision: pin.commit,
      instance: null,
      submission_path: 'unresolved',
      candidate_redirected: false,
      is_oracle_renderer: false,
      is_oracle_violation: false,
      error: `Unrecognized non-relative specifier "${specifier}" from "${importerRel}"`,
    };
  }

  // Reject path traversal outside upstream checkout
  if (normalized.startsWith('..') || path.posix.isAbsolute(normalized)) {
    return {
      test_module: testModule,
      importer: importerRel,
      specifier,
      normalized_upstream: normalized,
      resolved: null,
      resolved_fs_path: null,
      owner: 'unresolved',
      package: pin.packageName,
      revision: pin.commit,
      instance: null,
      submission_path: 'unresolved',
      candidate_redirected: false,
      is_oracle_renderer: false,
      is_oracle_violation: false,
      error: `Escaping upstream specifier "${specifier}" -> "${normalized}"`,
    };
  }

  const isOracleRenderer = ORACLE_RENDERER_PATHS.has(normalized);
  const candidateRoute = !bypassCandidateRouting ? CANDIDATE_ROUTE_TABLE[normalized] : null;

  if (candidateRoute) {
    const prodFs = path.join(REPO_ROOT, candidateRoute.productionModule);
    return {
      test_module: testModule,
      importer: importerRel,
      specifier,
      normalized_upstream: normalized,
      resolved: candidateRoute.candidateUrl,
      resolved_fs_path: prodFs,
      owner: candidateRoute.owner,
      package: 'franken-threed',
      revision: pin.commit,
      instance: candidateRoute.instance,
      submission_path: candidateRoute.submissionPath,
      candidate_redirected: true,
      is_oracle_renderer: isOracleRenderer,
      is_oracle_violation: false,
      error: null,
    };
  }

  const diskPath = path.join(upstreamDir, normalized);
  const exists = fs.existsSync(diskPath) && fs.statSync(diskPath).isFile();

  if (normalized.startsWith('test/')) {
    return {
      test_module: testModule,
      importer: importerRel,
      specifier,
      normalized_upstream: normalized,
      resolved: `/@f3d-test/${normalized}`,
      resolved_fs_path: exists ? diskPath : null,
      owner: 'upstream-test-harness',
      package: pin.packageName,
      revision: pin.commit,
      instance: normalized,
      submission_path: 'test-harness',
      candidate_redirected: false,
      is_oracle_renderer: false,
      is_oracle_violation: false,
      error: exists ? null : `Missing upstream test helper on disk: ${normalized}`,
    };
  }

  // Direct resolution of an oracle renderer path outside an internal candidate facade is an
  // ORACLE VIOLATION (an accidental oracle import counts toward nothing, Plan §14.2).
  const isOracleViolation = isOracleRenderer;
  return {
    test_module: testModule,
    importer: importerRel,
    specifier,
    normalized_upstream: normalized,
    resolved: `/@f3d-retained/${normalized}`,
    resolved_fs_path: exists ? diskPath : null,
    owner: isOracleViolation ? 'oracle-renderer-leak' : 'retained-upstream-js',
    package: pin.packageName,
    revision: pin.commit,
    instance: normalized,
    submission_path: isOracleViolation ? 'oracle-leak' : 'retained-js',
    candidate_redirected: false,
    is_oracle_renderer: isOracleRenderer,
    is_oracle_violation: isOracleViolation,
    error: !exists
      ? `Missing upstream module on disk: ${normalized}`
      : isOracleViolation
        ? `ORACLE_IMPORT_VIOLATION: "${testModule}" resolved "${specifier}" directly to untouched oracle renderer "${normalized}"`
        : null,
  };
}

/**
 * Inspects a resolution log and flags every accidental/injected oracle renderer import
 * or unresolved module at `error` severity (Plan §14.2).
 */
export function detectOracleImports(resolutionLog) {
  const oracleViolations = [];
  const unresolvedImports = [];
  for (const entry of resolutionLog) {
    if (!entry) continue;
    const isDirectOracle =
      entry.is_oracle_violation === true ||
      (entry.owner === 'oracle-renderer-leak') ||
      (ORACLE_RENDERER_PATHS.has(entry.normalized_upstream) &&
        entry.candidate_redirected !== true &&
        !String(entry.importer ?? '').startsWith('/@f3d-candidate/'));
    if (isDirectOracle) {
      oracleViolations.push({
        level: 'error',
        code: 'ORACLE_IMPORT_VIOLATION',
        test_module: entry.test_module,
        importer: entry.importer,
        specifier: entry.specifier,
        normalized_upstream: entry.normalized_upstream,
        resolved: entry.resolved,
        owner: entry.owner,
      });
    } else if (entry.owner === 'unresolved' || entry.error) {
      unresolvedImports.push({
        level: 'error',
        code: 'UNRESOLVED_IMPORT',
        test_module: entry.test_module,
        importer: entry.importer,
        specifier: entry.specifier,
        normalized_upstream: entry.normalized_upstream,
        error: entry.error ?? 'Unresolved import',
      });
    }
  }
  return {
    ok: oracleViolations.length === 0 && unresolvedImports.length === 0,
    oracleViolations,
    unresolvedImports,
  };
}

/**
 * Rewrites ONLY import/export module specifiers inside an upstream ESM module using pinned
 * Acorn + MagicString so original test bodies, expected values, assertions, and line numbers
 * remain completely untouched.
 *
 * Also supports `bypassCandidateRouting` ONLY for negative oracle-detector tests!
 */
export function rewriteModuleImports(code, importerRel, {
  testModule = importerRel,
  upstreamDir = DEFAULT_UPSTREAM_DIR,
  pin = loadUpstreamPin(),
  resolutionLog = null,
  bypassCandidateRouting = false,
} = {}) {
  const ast = acorn.parse(code, {
    ecmaVersion: 'latest',
    sourceType: 'module',
    locations: true,
    allowHashBang: true,
  });
  const ms = new MagicString(code);
  const imports = [];

  const handleSourceNode = (sourceNode) => {
    if (!sourceNode || sourceNode.type !== 'Literal' || typeof sourceNode.value !== 'string') return;
    const spec = sourceNode.value;
    const rec = resolveCandidateImport({
      specifier: spec,
      importerRel,
      testModule,
      upstreamDir,
      pin,
      bypassCandidateRouting,
    });
    imports.push(rec);
    if (resolutionLog) resolutionLog.push(rec);
    if (rec.resolved) {
      ms.overwrite(sourceNode.start, sourceNode.end, JSON.stringify(rec.resolved));
    }
  };

  walk.simple(ast, {
    ImportDeclaration(node) {
      handleSourceNode(node.source);
    },
    ExportNamedDeclaration(node) {
      if (node.source) handleSourceNode(node.source);
    },
    ExportAllDeclaration(node) {
      handleSourceNode(node.source);
    },
    ImportExpression(node) {
      handleSourceNode(node.source);
    },
  });

  return {
    code: ms.toString(),
    imports,
  };
}

/**
 * Generates the virtual browser ESM facade for FrankenThreeD's production candidate modules.
 * Mirrors `tools/ingest/bundler.mjs::rendererRoutePlugin` without any test-only alias.
 */
export function generateCandidateFacadeSource(candidateUrl, { upstreamDir = DEFAULT_UPSTREAM_DIR } = {}) {
  const traceHelper = [
    'function __f3dWrapRendererOwner(Base, defaultOwner) {',
    '  const METHODS = ["render", "renderAsync", "compute", "computeAsync", "getArrayBufferAsync"];',
    '  const attachTrace = (inst) => {',
    '    if (!inst || typeof inst !== "object") return inst;',
    '    // Ground-truth check: real FrankenThreeD WebGPU renderer sets `inst.isF3DRenderer === true`.',
    '    // Any delegation to `exactBackend` lacks `isF3DRenderer` and MUST be reported as `exact-backend-component`!',
    '    const owner = inst.isF3DRenderer === true ? defaultOwner : "exact-backend-component";',
    '    try { Object.defineProperty(inst, "__f3dOwner", { value: owner, enumerable: false, configurable: true }); } catch {}',
    '    globalThis.__f3dActiveTestOwners?.add?.(owner);',
    '    for (const m of METHODS) {',
    '      const orig = inst[m];',
    '      if (typeof orig === "function") {',
    '        try {',
    '          Object.defineProperty(inst, m, {',
    '            value: function (...args) {',
    '              globalThis.__f3dActiveTestOwners?.add?.(owner);',
    '              return orig.apply(this, args);',
    '            },',
    '            enumerable: false,',
    '            writable: true,',
    '            configurable: true,',
    '          });',
    '        } catch {}',
    '      }',
    '    }',
    '    return inst;',
    '  };',
    '  const Traced = new Proxy(Base, {',
    '    construct(target, argList, newTarget) {',
    '      const inst = Reflect.construct(target, argList, newTarget === Traced ? target : newTarget);',
    '      return attachTrace(inst);',
    '    },',
    '  });',
    '  return Traced;',
    '}',
  ].join('\n');
  if (candidateUrl === '/@f3d-candidate/three.mjs') {
    return [
      "export * from '/@f3d-retained/src/Three.js';",
      "import * as F3D_THREE from '/@f3d-retained/src/Three.js';",
      "import { createWebGLRendererClass, createPMREMGeneratorClass } from '/tools/ingest/three_renderer.mjs';",
      traceHelper,
      'export const WebGLRenderer = __f3dWrapRendererOwner(createWebGLRendererClass(F3D_THREE, { exactBackend: F3D_THREE.WebGLRenderer }), "new-backend-with-exact-fallback");',
      'export const PMREMGenerator = createPMREMGeneratorClass(F3D_THREE, { exactBackend: F3D_THREE.PMREMGenerator });',
      'export const __F3D_CANDIDATE_OWNER__ = Object.freeze({ owner: "new-backend-with-exact-fallback", module: "tools/ingest/three_renderer.mjs" });',
      '',
    ].join('\n');
  }
  if (candidateUrl === '/@f3d-candidate/three-webgpu.mjs') {
    return [
      "export * from '/@f3d-retained/src/Three.WebGPU.js';",
      "import * as F3D_THREE from '/@f3d-retained/src/Three.WebGPU.js';",
      "import { createWebGPURendererClass, createPMREMGeneratorClass } from '/tools/ingest/three_renderer.mjs';",
      traceHelper,
      'export const WebGPURenderer = __f3dWrapRendererOwner(createWebGPURendererClass(F3D_THREE, { exactBackend: F3D_THREE.WebGPURenderer }), "new-backend");',
      'export const PMREMGenerator = createPMREMGeneratorClass(F3D_THREE, { exactBackend: F3D_THREE.PMREMGenerator });',
      'export const __F3D_CANDIDATE_OWNER__ = Object.freeze({ owner: "new-backend", module: "tools/ingest/three_renderer.mjs" });',
      '',
    ].join('\n');
  }
  if (candidateUrl === '/@f3d-candidate/webgpu-renderer.mjs') {
    return [
      "import * as F3D_THREE from '/@f3d-retained/src/Three.WebGPU.js';",
      "import { createWebGPURendererClass } from '/tools/ingest/three_renderer.mjs';",
      traceHelper,
      'const CandidateWebGPURenderer = __f3dWrapRendererOwner(createWebGPURendererClass(F3D_THREE, { exactBackend: F3D_THREE.WebGPURenderer }), "new-backend");',
      'export { CandidateWebGPURenderer as WebGPURenderer };',
      'export default CandidateWebGPURenderer;',
      '',
    ].join('\n');
  }
  if (candidateUrl === '/@f3d-candidate/webgl-renderer.mjs') {
    return [
      "import * as F3D_THREE from '/@f3d-retained/src/Three.js';",
      "import { createWebGLRendererClass } from '/tools/ingest/three_renderer.mjs';",
      traceHelper,
      'const CandidateWebGLRenderer = __f3dWrapRendererOwner(createWebGLRendererClass(F3D_THREE, { exactBackend: F3D_THREE.WebGLRenderer }), "new-backend-with-exact-fallback");',
      'export { CandidateWebGLRenderer as WebGLRenderer };',
      'export default CandidateWebGLRenderer;',
      '',
    ].join('\n');
  }
  if (candidateUrl === '/@f3d-candidate/marching-cubes.mjs') {
    const raw = fs.readFileSync(path.join(upstreamDir, 'examples/jsm/objects/MarchingCubes.js'), 'utf8');
    const specialized = specializeMarchingCubesModule(raw, {
      runtimeModule: '/tools/ingest/marching_cubes_adapter.mjs',
    });
    const { code } = rewriteModuleImports(specialized.code, 'examples/jsm/objects/MarchingCubes.js', {
      testModule: candidateUrl,
      upstreamDir,
    });
    return code;
  }
  return null;
}

/**
 * Generates a Node-side static resolution dry-run map for all imports of a given list
 * of upstream unit test modules without executing assertions (F3D-18a.1 dry-run proof).
 */
export function auditTestModuleResolutions(testRelPaths, {
  upstreamDir = DEFAULT_UPSTREAM_DIR,
  pin = loadUpstreamPin(),
} = {}) {
  const resolutionLog = [];
  const visitedModules = new Set();
  const queue = [];

  for (const rel of testRelPaths) {
    queue.push({ moduleRel: rel, rootTestModule: rel });
  }

  while (queue.length > 0) {
    const { moduleRel, rootTestModule } = queue.shift();
    if (visitedModules.has(moduleRel)) continue;
    visitedModules.add(moduleRel);
    const fullPath = path.join(upstreamDir, moduleRel);
    if (!fs.existsSync(fullPath)) {
      resolutionLog.push({
        test_module: rootTestModule,
        importer: moduleRel,
        specifier: moduleRel,
        normalized_upstream: moduleRel,
        resolved: null,
        resolved_fs_path: null,
        owner: 'unresolved',
        package: pin.packageName,
        revision: pin.commit,
        instance: null,
        submission_path: 'unresolved',
        candidate_redirected: false,
        is_oracle_renderer: false,
        is_oracle_violation: false,
        error: `Test module missing on disk: ${moduleRel}`,
      });
      continue;
    }
    const code = fs.readFileSync(fullPath, 'utf8');
    const { imports } = rewriteModuleImports(code, moduleRel, {
      testModule: rootTestModule,
      upstreamDir,
      pin,
      resolutionLog,
    });
    // Recursively follow test helpers (e.g. gpu-test-utils.js, qunit-utils.js) so their
    // imports are also audited for oracle leaks and owner attribution.
    for (const imp of imports) {
      if (imp.normalized_upstream && imp.normalized_upstream.startsWith('test/') && !visitedModules.has(imp.normalized_upstream)) {
        queue.push({ moduleRel: imp.normalized_upstream, rootTestModule });
      }
    }
  }

  const audit = detectOracleImports(resolutionLog);
  const ownerCounts = {};
  for (const entry of resolutionLog) {
    ownerCounts[entry.owner] = (ownerCounts[entry.owner] ?? 0) + 1;
  }

  return {
    ok: audit.ok,
    revision: pin.commit,
    testModuleCount: testRelPaths.length,
    visitedModuleCount: visitedModules.size,
    totalImportsResolved: resolutionLog.length,
    ownerCounts,
    oracleViolations: audit.oracleViolations,
    unresolvedImports: audit.unresolvedImports,
    resolutionLog,
  };
}

export function fileUrlForUpstreamPath(normalizedRel, upstreamDir = DEFAULT_UPSTREAM_DIR) {
  return pathToFileURL(path.join(upstreamDir, normalizedRel)).href;
}
