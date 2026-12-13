#!/usr/bin/env node
/**
 * Upstream Three.js r186 test inventory and test-to-symbol mapper (Bead F3D-01.4).
 *
 * Inventories every file under upstream/three.js/test/ into an exact lane without
 * executing the suites (execution is F3D-18a), parses QUnit modules/tests/todo/skip
 * and static assertion counts via pinned Acorn, records src-level imports proving why
 * package-name redirection alone is insufficient, extracts verbatim E2E exclusions,
 * launch flags, ICD path, and pixel thresholds from test/e2e/puppeteer.js, and maps
 * every test module to compatibility/three-r186.json records.
 *
 * Never emits an aggregate merged completion percentage.
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(new URL('../package.json', import.meta.url));
const acorn = require('acorn');
const walk = require('acorn-walk');

const ASSERT_METHODS = new Set([
  'ok', 'notOk', 'true', 'false', 'equal', 'notEqual', 'strictEqual', 'notStrictEqual',
  'deepEqual', 'notDeepEqual', 'propEqual', 'notPropEqual', 'propContains', 'notPropContains',
  'throws', 'rejects', 'step', 'verifySteps', 'expect', 'timeout', 'pushResult', 'closeTo',
  'numEqual', 'smartEqual',
]);

function walkFiles(dir, rootDir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name === '.DS_Store') continue;
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) walkFiles(full, rootDir, out);
    else if (ent.isFile()) out.push(path.relative(rootDir, full).split(path.sep).join('/'));
  }
  return out;
}

function parseModule(code, filename) {
  return acorn.parse(code, {
    ecmaVersion: 'latest',
    sourceType: 'module',
    locations: true,
    allowHashBang: true,
  });
}

function stringLiteral(node) {
  if (!node) return null;
  if (node.type === 'Literal' && typeof node.value === 'string') return node.value;
  if (node.type === 'TemplateLiteral' && node.expressions.length === 0) {
    return node.quasis[0]?.value?.cooked ?? null;
  }
  return null;
}

function extractRegistryImports(upstreamDir, registryRelPath) {
  const full = path.join(upstreamDir, registryRelPath);
  if (!fs.existsSync(full)) return [];
  const code = fs.readFileSync(full, 'utf8');
  const ast = parseModule(code, registryRelPath);
  const baseDir = path.posix.dirname(registryRelPath);
  const imported = [];
  for (const node of ast.body) {
    if (node.type === 'ImportDeclaration' && typeof node.source.value === 'string') {
      const spec = node.source.value;
      if (spec.startsWith('.')) {
        imported.push(path.posix.normalize(path.posix.join(baseDir, spec)));
      }
    }
  }
  return imported;
}

export function analyzeUnitTestSource(code, relPath, upstreamDir, knownSourceModules) {
  const ast = parseModule(code, relPath);
  const baseDir = path.posix.dirname(relPath);
  const imports = [];
  const unresolvedImports = [];
  const importedBindings = [];

  for (const node of ast.body) {
    if ((node.type === 'ImportDeclaration' || node.type === 'ExportAllDeclaration' ||
      (node.type === 'ExportNamedDeclaration' && node.source)) && typeof node.source.value === 'string') {
      const specifier = node.source.value;
      const line = node.loc?.start?.line ?? 1;
      let resolved = null;
      let kind = 'bare';
      if (specifier.startsWith('.')) {
        resolved = path.posix.normalize(path.posix.join(baseDir, specifier));
        if (resolved.startsWith('src/')) kind = 'src-level';
        else if (resolved.startsWith('examples/jsm/')) kind = 'addon-src-level';
        else if (resolved.startsWith('build/')) kind = 'build-bundle';
        else if (resolved.startsWith('test/')) kind = 'test-helper';
        else kind = 'relative-other';
        const diskPath = path.join(upstreamDir, resolved);
        if (!fs.existsSync(diskPath)) {
          unresolvedImports.push({ file: relPath, line, specifier, resolved, reason: 'missing-on-disk' });
        } else if ((kind === 'src-level' || kind === 'addon-src-level') &&
          knownSourceModules && !knownSourceModules.has(resolved) && /\.(?:m?js)$/.test(resolved)) {
          unresolvedImports.push({ file: relPath, line, specifier, resolved, reason: 'missing-from-manifest' });
        }
      } else if (specifier === 'three' || specifier.startsWith('three/')) {
        kind = 'package-specifier';
      }
      const names = [];
      if (node.specifiers) {
        for (const s of node.specifiers) {
          if (s.type === 'ImportSpecifier') names.push(s.imported.name ?? s.imported.value);
          else if (s.type === 'ImportDefaultSpecifier') names.push('default');
          else if (s.type === 'ImportNamespaceSpecifier') names.push('*');
        }
      }
      imports.push({ specifier, resolved, kind, line, names });
      if (resolved && (kind === 'src-level' || kind === 'addon-src-level')) {
        importedBindings.push({ resolved, names });
      }
    }
  }

  const qunitModules = [];
  const tests = [];
  let todoCount = 0;
  let skipCount = 0;
  let onlyCount = 0;
  let activeTestCount = 0;
  let estAssertions = 0;

  walk.simple(ast, {
    ImportExpression(node) {
      const spec = stringLiteral(node.source);
      if (!spec) return;
      const line = node.loc?.start?.line ?? 1;
      const resolved = spec.startsWith('.') ? path.posix.normalize(path.posix.join(baseDir, spec)) : null;
      const kind = !resolved ? (spec === 'three' || spec.startsWith('three/') ? 'package-specifier' : 'bare')
        : resolved.startsWith('src/') ? 'src-level'
        : resolved.startsWith('examples/jsm/') ? 'addon-src-level'
        : resolved.startsWith('test/') ? 'test-helper' : 'relative-other';
      imports.push({ specifier: spec, resolved, kind, line, dynamic: true, names: [] });
    },
    CallExpression(node) {
      const c = node.callee;
      if (c.type === 'MemberExpression' && !c.computed && c.object.type === 'Identifier' && c.property.type === 'Identifier') {
        const obj = c.object.name;
        const prop = c.property.name;
        if (obj === 'QUnit') {
          const title = stringLiteral(node.arguments[0]) ?? '<dynamic>';
          const line = node.loc?.start?.line ?? 1;
          if (prop === 'module') {
            qunitModules.push({ name: title, line });
          } else if (prop === 'test' || prop === 'todo' || prop === 'skip' || prop === 'only') {
            tests.push({ name: title, status: prop, line });
            if (prop === 'todo') todoCount++;
            else if (prop === 'skip') skipCount++;
            else if (prop === 'only') { onlyCount++; activeTestCount++; }
            else activeTestCount++;
          }
        } else if (obj === 'assert' && ASSERT_METHODS.has(prop)) {
          estAssertions++;
        }
      }
    },
  });

  return {
    module: relPath,
    imports,
    src_level_imports: imports.filter(i => i.kind === 'src-level' || i.kind === 'addon-src-level').map(i => i.resolved),
    qunit_modules: qunitModules,
    tests_count: activeTestCount,
    todo_count: todoCount,
    skip_count: skipCount,
    only_count: onlyCount,
    total_declared_tests: tests.length,
    est_assertions: estAssertions,
    tests,
    imported_bindings: importedBindings,
    unresolved_imports: unresolvedImports,
  };
}

export function extractPuppeteerE2eConfig(upstreamDir) {
  const relPath = 'test/e2e/puppeteer.js';
  const full = path.join(upstreamDir, relPath);
  if (!fs.existsSync(full)) return null;
  const code = fs.readFileSync(full, 'utf8');
  const lines = code.split(/\r?\n/);

  const exceptions = [];
  let inList = false;
  let sectionReason = 'unspecified';
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!inList && /const\s+exceptionList\s*=\s*\[/.test(line)) { inList = true; continue; }
    if (inList) {
      if (/^\s*\];/.test(line)) break;
      const commentOnly = line.match(/^\s*\/\/\s*(.+?)\s*$/);
      if (commentOnly) { sectionReason = commentOnly[1]; continue; }
      const item = line.match(/^\s*'([^']+)'\s*,?(?:\s*\/\/\s*(.+?)\s*)?$/);
      if (item) {
        exceptions.push({
          example: item[1],
          section_reason: sectionReason,
          inline_note: item[2] ?? null,
          line: i + 1,
        });
      }
    }
  }

  const numConst = (name) => {
    const m = code.match(new RegExp(`const\\s+${name}\\s*=\\s*([0-9.]+)\\s*;`));
    return m ? Number(m[1]) : null;
  };
  const flagsMatch = code.match(/const\s+flags\s*=\s*\[([\s\S]*?)\];/);
  const flags = flagsMatch ? [...flagsMatch[1].matchAll(/'([^']+)'/g)].map(m => m[1]) : [];
  const icdMatch = code.match(/VK_DRIVER_FILES:\s*'([^']+)'/);

  const examplesDir = path.join(upstreamDir, 'examples');
  const allExamples = fs.existsSync(examplesDir)
    ? fs.readdirSync(examplesDir).filter(f => f.endsWith('.html') && f !== 'index.html').map(f => f.slice(0, -5)).sort()
    : [];
  const excSet = new Set(exceptions.map(e => e.example));
  const includedAll = allExamples.filter(e => !excSet.has(e));
  const excludedPresent = allExamples.filter(e => excSet.has(e));
  const excludedMissingHtml = exceptions.map(e => e.example).filter(e => !allExamples.includes(e));
  const webgpuAll = allExamples.filter(e => e.includes('webgpu_'));
  const webgpuIncluded = includedAll.filter(e => e.includes('webgpu_'));
  const webgpuExcluded = webgpuAll.filter(e => excSet.has(e));

  const ssDir = path.join(examplesDir, 'screenshots');
  const screenshotAssets = fs.existsSync(ssDir)
    ? fs.readdirSync(ssDir).filter(f => /\.(?:jpg|jpeg|png)$/i.test(f)).sort()
    : [];

  return {
    runner_path: relPath,
    thresholds: {
      pixel_threshold: numConst('pixelThreshold'),
      max_different_pixels_percent: numConst('maxDifferentPixels'),
      width: numConst('width'),
      height: numConst('height'),
      view_scale: numConst('viewScale'),
      jpg_quality: numConst('jpgQuality'),
      idle_time_s: numConst('idleTime'),
      parse_time_s_per_mb: numConst('parseTime'),
      network_timeout_min: numConst('networkTimeout'),
      render_timeout_s: numConst('renderTimeout'),
      num_ci_jobs: numConst('numCIJobs'),
    },
    launch_flags: flags,
    vk_driver_files_icd: icdMatch ? icdMatch[1] : null,
    counts: {
      examples_html_total: allExamples.length,
      e2e_included_count: includedAll.length,
      e2e_excluded_present_count: excludedPresent.length,
      e2e_exception_list_entries: exceptions.length,
      e2e_exception_missing_html_count: excludedMissingHtml.length,
      webgpu_examples_total: webgpuAll.length,
      webgpu_e2e_included_count: webgpuIncluded.length,
      webgpu_e2e_excluded_count: webgpuExcluded.length,
      expected_screenshot_assets_count: screenshotAssets.length,
    },
    exceptions,
    excluded_missing_html: excludedMissingHtml,
    included_examples: includedAll,
    webgpu_included_examples: webgpuIncluded,
  };
}

export function extractTreeshakeInputs(upstreamDir) {
  const cfgRel = 'test/rollup.treeshake.config.js';
  const full = path.join(upstreamDir, cfgRel);
  if (!fs.existsSync(full)) return [];
  const code = fs.readFileSync(full, 'utf8');
  return [...new Set([...code.matchAll(/input:\s*'([^']+)'/g)].map(m => m[1]))].sort();
}

export function buildUpstreamTestInventory({ upstreamDir, manifest }) {
  const knownSourceModules = manifest ? new Set(manifest.modules.map(m => m.source_path)) : null;
  const allTestFiles = walkFiles(path.join(upstreamDir, 'test'), upstreamDir).sort();

  const coreRegistryImports = new Set(extractRegistryImports(upstreamDir, 'test/unit/three.source.unit.js'));
  const addonsRegistryImports = new Set(extractRegistryImports(upstreamDir, 'test/unit/three.addons.unit.js'));
  const treeshakeInputs = new Set(extractTreeshakeInputs(upstreamDir));

  const pkgPath = path.join(upstreamDir, 'package.json');
  const pkgScripts = fs.existsSync(pkgPath) ? (JSON.parse(fs.readFileSync(pkgPath, 'utf8')).scripts ?? {}) : {};
  const testScripts = Object.fromEntries(
    Object.entries(pkgScripts).filter(([k]) => k.startsWith('test') || k === 'make-screenshot').sort()
  );

  const fileLaneMap = {};
  const unitModules = [];
  const unresolvedImports = [];

  for (const rel of allTestFiles) {
    let lane;
    if (coreRegistryImports.has(rel) && rel.endsWith('.tests.js')) {
      lane = 'unit-core';
    } else if (addonsRegistryImports.has(rel) && rel.endsWith('.tests.js')) {
      lane = 'unit-addons';
    } else if (treeshakeInputs.has(rel)) {
      lane = 'treeshake-input';
    } else if (rel === 'test/rollup.treeshake.config.js') {
      lane = 'treeshake-config';
    } else if (rel.startsWith('test/e2e/') && rel.endsWith('.js')) {
      lane = 'e2e-runner';
    } else if (
      rel === 'test/unit/three.source.unit.js' ||
      rel === 'test/unit/three.addons.unit.js' ||
      rel === 'test/unit/puppeteer.unit.js' ||
      rel === 'test/unit/UnitTests.html' ||
      rel === 'test/unit/UnitTestsAddons.html' ||
      rel.startsWith('test/unit/utils/')
    ) {
      lane = 'unit-harness';
    } else if (rel.endsWith('.md')) {
      lane = 'docs';
    } else {
      lane = 'unused-by-scripts';
    }
    fileLaneMap[rel] = lane;

    if (lane === 'unit-core' || lane === 'unit-addons' || (lane === 'unused-by-scripts' && rel.endsWith('.tests.js'))) {
      const code = fs.readFileSync(path.join(upstreamDir, rel), 'utf8');
      const analysis = analyzeUnitTestSource(code, rel, upstreamDir, knownSourceModules);
      unitModules.push({
        lane,
        environment: 'browser-qunit-puppeteer',
        ...analysis,
      });
      for (const u of analysis.unresolved_imports) unresolvedImports.push(u);
    }
  }

  // Map unit test modules to manifest symbol records (by resolved source module + symbol name).
  const bySourcePath = new Map();
  if (manifest) {
    for (const rec of manifest.records) {
      let arr = bySourcePath.get(rec.source_path);
      if (!arr) bySourcePath.set(rec.source_path, arr = []);
      arr.push(rec.id);
    }
  }

  const symbolToTests = new Map();
  for (const mod of unitModules) {
    if (mod.lane !== 'unit-core' && mod.lane !== 'unit-addons') {
      mod.mapped_manifest_records = [];
      continue;
    }
    const matched = new Set();
    for (const { resolved, names } of mod.imported_bindings) {
      const recs = bySourcePath.get(resolved) ?? [];
      if (names.includes('*') || names.length === 0) {
        for (const id of recs) matched.add(id);
      } else {
        const nameSet = new Set(names);
        let anyExact = false;
        for (const id of recs) {
          const sym = id.slice(id.indexOf('#') + 1);
          if (nameSet.has(sym)) { matched.add(id); anyExact = true; }
        }
        if (!anyExact) for (const id of recs) matched.add(id);
      }
    }
    mod.mapped_manifest_records = [...matched].sort();
    for (const id of matched) {
      let set = symbolToTests.get(id);
      if (!set) symbolToTests.set(id, set = new Set());
      set.add(mod.module);
    }
  }

  const untestedSymbols = [];
  const testedSymbolCount = manifest ? manifest.records.filter(r => {
    const hit = symbolToTests.has(r.id);
    if (!hit) untestedSymbols.push({ id: r.id, symbol: r.symbol, kind: r.kind, source_path: r.source_path, family_hint: r.family_hint });
    return hit;
  }).length : 0;

  const laneFileCounts = {};
  for (const lane of Object.values(fileLaneMap)) laneFileCounts[lane] = (laneFileCounts[lane] ?? 0) + 1;

  const sumLane = (laneName) => {
    const mods = unitModules.filter(m => m.lane === laneName);
    return {
      modules: mods.length,
      active_tests: mods.reduce((a, m) => a + m.tests_count, 0),
      todo_tests: mods.reduce((a, m) => a + m.todo_count, 0),
      skip_tests: mods.reduce((a, m) => a + m.skip_count, 0),
      only_tests: mods.reduce((a, m) => a + m.only_count, 0),
      total_declared_tests: mods.reduce((a, m) => a + m.total_declared_tests, 0),
      est_assertions: mods.reduce((a, m) => a + m.est_assertions, 0),
      modules_with_src_level_imports: mods.filter(m => m.src_level_imports.length > 0).length,
      distinct_src_level_targets: new Set(mods.flatMap(m => m.src_level_imports)).size,
    };
  };

  const uniqueSrcLevelImports = [...new Set(
    unitModules.filter(m => m.lane === 'unit-core' || m.lane === 'unit-addons').flatMap(m => m.src_level_imports)
  )].sort();

  const e2e = extractPuppeteerE2eConfig(upstreamDir);

  const inventory = {
    schema_version: '1.0.0',
    notice: 'Static inventory of pinned Three.js r186 test suites (Bead F3D-01.4). Inventory only — suites were NOT executed here (execution is F3D-18a). Counts are disaggregated by category; no aggregate completion percentage is computed or claimed.',
    upstream: manifest?.upstream ?? { package_version: '0.186.0', source_commit: '148ef33ecb6d2502ff796d4554abd1549c95d519' },
    scripts: testScripts,
    counts: {
      total_files_under_test_dir: allTestFiles.length,
      files_by_lane: laneFileCounts,
      unit_core: sumLane('unit-core'),
      unit_addons: sumLane('unit-addons'),
      unused_test_modules: sumLane('unused-by-scripts'),
      treeshake_inputs: treeshakeInputs.size,
      distinct_src_level_imports_total: uniqueSrcLevelImports.length,
      unresolved_imports_count: unresolvedImports.length,
      manifest_symbols_total: manifest ? manifest.records.length : 0,
      manifest_symbols_with_upstream_unit_test_ref: testedSymbolCount,
      manifest_symbols_without_upstream_unit_test_ref: untestedSymbols.length,
      e2e: e2e?.counts ?? null,
    },
    why_package_redirection_is_insufficient: {
      distinct_src_level_import_count: uniqueSrcLevelImports.length,
      sample_internal_imports: uniqueSrcLevelImports.filter(p =>
        p.includes('WebGLRenderLists') || p.includes('WebGLBindingStates') ||
        p.includes('WebGLPrograms') || p.includes('WebGLUtils') ||
        p.includes('src/renderers/webgl/')
      ).slice(0, 25),
      all_src_level_imports: uniqueSrcLevelImports,
    },
    treeshake: {
      config_path: 'test/rollup.treeshake.config.js',
      inputs: [...treeshakeInputs].sort(),
    },
    e2e,
    files_by_path: fileLaneMap,
    unused_files: allTestFiles.filter(f => fileLaneMap[f] === 'unused-by-scripts'),
    unresolved_imports: unresolvedImports,
    unit_modules: unitModules.map(({ imported_bindings: _ib, ...rest }) => rest),
  };

  return { inventory, untestedSymbols };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const upstreamDir = path.join(repoRoot, 'upstream/three.js');
  const manifestPath = path.join(repoRoot, 'compatibility/three-r186.json');
  const outPath = path.join(repoRoot, 'compatibility/upstream-tests-r186.json');
  const untestedPath = path.join(repoRoot, 'evidence/01.4/untested-symbols.json');
  const checkDrift = process.argv.includes('--check-drift');

  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const { inventory, untestedSymbols } = buildUpstreamTestInventory({ upstreamDir, manifest });
  const serialized = JSON.stringify(inventory, null, 2) + '\n';
  const untestedSerialized = JSON.stringify({
    schema_version: '1.0.0',
    notice: 'Pinned Three.js r186 symbols with zero mapped upstream unit test module (seed for mandatory positive tests beyond upstream).',
    upstream: manifest.upstream,
    count: untestedSymbols.length,
    manifest_symbols_total: manifest.records.length,
    symbols: untestedSymbols,
  }, null, 2) + '\n';

  if (inventory.unresolved_imports.length > 0) {
    console.error(`Unresolved imports (${inventory.unresolved_imports.length}):`);
    for (const u of inventory.unresolved_imports.slice(0, 20)) {
      console.error(`  ${u.file}:${u.line} -> ${u.specifier} (${u.resolved}) [${u.reason}]`);
    }
    process.exit(2);
  }

  if (checkDrift) {
    const prev = fs.existsSync(outPath) ? fs.readFileSync(outPath, 'utf8') : '';
    if (prev !== serialized) {
      console.error('Drift detected in compatibility/upstream-tests-r186.json');
      process.exit(1);
    }
    console.log('OK: compatibility/upstream-tests-r186.json matches pinned r186 test tree.');
    process.exit(0);
  }

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.mkdirSync(path.dirname(untestedPath), { recursive: true });
  fs.writeFileSync(outPath, serialized);
  fs.writeFileSync(untestedPath, untestedSerialized);
  console.log(JSON.stringify(inventory.counts, null, 2));
}
