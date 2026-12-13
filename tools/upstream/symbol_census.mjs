#!/usr/bin/env node
/**
 * Exhaustive Three.js r186 symbol, export, class-surface, and registration
 * census generator producing `compatibility/three-r186.json` (Plan §5.15,
 * Bead f3d-01-upstream-pin-and-census-gl8.3).
 *
 * Uses the pinned Acorn parser from `tools/package.json`. Fails on parse
 * errors or missing targets; emits strictly deterministic JSON with no single
 * flattering coverage percentage. Every record starts honestly as
 * `owner_route: "unresolved"` and `functional_status: "unclassified"`.
 */
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import { reconcilePackage } from './reconcile_package.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../..');

function gitBlobSha1(buf) {
  return createHash('sha1').update(`blob ${buf.length}\0`).update(buf).digest('hex');
}

function walkJsFiles(rootDir, relBase) {
  const out = [];
  const start = path.join(rootDir, relBase);
  if (!fs.existsSync(start)) return out;
  const stack = [relBase];
  while (stack.length) {
    const rel = stack.pop();
    const abs = path.join(rootDir, rel);
    const entries = fs.readdirSync(abs, { withFileTypes: true });
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (const ent of entries) {
      const childRel = `${rel}/${ent.name}`;
      if (ent.isDirectory()) {
        if (ent.name === 'node_modules' || ent.name === '.git') continue;
        stack.push(childRel);
      } else if (ent.isFile() && /\.(m?js|cjs)$/.test(ent.name)) {
        out.push(childRel.replaceAll('\\', '/'));
      }
    }
  }
  out.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return out;
}

function keyName(node) {
  if (!node) return null;
  if (node.type === 'Identifier') return node.name;
  if (node.type === 'Literal') return String(node.value);
  if (node.type === 'PrivateIdentifier') return `#${node.name}`;
  return null;
}

function extractClassSurface(cls) {
  const methods = [];
  const getters = [];
  const setters = [];
  const staticMethods = [];
  const staticGetters = [];
  const staticFields = [];
  const instanceFields = [];
  let hasConstructor = false;
  let constructorArity = 0;
  let hasToJSON = false;
  let hasClone = false;
  let hasDispose = false;

  for (const el of cls.body?.body ?? []) {
    if (el.computed) continue;
    const name = keyName(el.key);
    if (!name || name.startsWith('#')) continue;
    if (el.type === 'MethodDefinition') {
      if (el.kind === 'constructor') {
        hasConstructor = true;
        constructorArity = el.value?.params?.length ?? 0;
        continue;
      }
      if (el.static) {
        if (el.kind === 'get') staticGetters.push(name);
        else if (el.kind === 'method') staticMethods.push(name);
      } else {
        if (el.kind === 'get') getters.push(name);
        else if (el.kind === 'set') setters.push(name);
        else if (el.kind === 'method') {
          methods.push(name);
          if (name === 'toJSON') hasToJSON = true;
          if (name === 'clone') hasClone = true;
          if (name === 'dispose') hasDispose = true;
        }
      }
    } else if (el.type === 'PropertyDefinition') {
      if (el.static) staticFields.push(name);
      else instanceFields.push(name);
    }
  }

  const uniqSort = (arr) => [...new Set(arr)].sort();
  return {
    super_class: cls.superClass?.type === 'Identifier' ? cls.superClass.name : null,
    has_constructor: hasConstructor,
    constructor_arity: constructorArity,
    methods: uniqSort(methods),
    getters: uniqSort(getters),
    setters: uniqSort(setters),
    static_methods: uniqSort(staticMethods),
    static_getters: uniqSort(staticGetters),
    static_fields: uniqSort(staticFields),
    instance_fields: uniqSort(instanceFields),
    has_to_json: hasToJSON,
    has_clone: hasClone,
    has_dispose: hasDispose,
  };
}

function collectPatternNames(pattern, out) {
  if (!pattern) return;
  if (pattern.type === 'Identifier') out.push(pattern.name);
  else if (pattern.type === 'AssignmentPattern') collectPatternNames(pattern.left, out);
  else if (pattern.type === 'RestElement') collectPatternNames(pattern.argument, out);
  else if (pattern.type === 'ArrayPattern') {
    for (const el of pattern.elements) collectPatternNames(el, out);
  } else if (pattern.type === 'ObjectPattern') {
    for (const prop of pattern.properties) {
      if (prop.type === 'RestElement') collectPatternNames(prop.argument, out);
      else collectPatternNames(prop.value, out);
    }
  }
}

const REGISTRATION_CALLEES = new Set([
  'register',
  'registerPlugin',
  'registerNode',
  'addMethodChaining',
  'addNodeClass',
  'addNodeElement',
  'registerType',
  'setDecoderPath',
  'registerExtension',
]);

export function parseModuleSurface(source, relPath) {
  const isCjs = relPath.endsWith('.cjs');
  const ast = acorn.parse(source, {
    ecmaVersion: 'latest',
    sourceType: isCjs ? 'script' : 'module',
    allowHashBang: true,
    locations: true,
  });

  const classes = new Map();
  const functions = new Map();
  const varKinds = new Map();

  for (const stmt of ast.body) {
    if (stmt.type === 'ClassDeclaration' && stmt.id) {
      classes.set(stmt.id.name, extractClassSurface(stmt));
    } else if (stmt.type === 'FunctionDeclaration' && stmt.id) {
      functions.set(stmt.id.name, {
        async: Boolean(stmt.async),
        generator: Boolean(stmt.generator),
        arity: stmt.params.length,
      });
    } else if (stmt.type === 'VariableDeclaration') {
      for (const decl of stmt.declarations) {
        if (decl.id.type === 'Identifier') {
          if (decl.init?.type === 'ClassExpression') {
            classes.set(decl.id.name, extractClassSurface(decl.init));
          } else if (decl.init?.type === 'FunctionExpression' || decl.init?.type === 'ArrowFunctionExpression') {
            functions.set(decl.id.name, {
              async: Boolean(decl.init.async),
              generator: Boolean(decl.init.generator),
              arity: decl.init.params.length,
            });
          } else {
            varKinds.set(decl.id.name, stmt.kind);
          }
        }
      }
    }
  }

  const exports = [];
  const reexports = [];
  const starReexports = [];
  const registrations = [];

  for (const stmt of ast.body) {
    if (stmt.type === 'ExportNamedDeclaration') {
      if (stmt.source) {
        for (const spec of stmt.specifiers) {
          reexports.push({
            export_name: keyName(spec.exported),
            imported_name: keyName(spec.local),
            from: stmt.source.value,
          });
        }
      } else if (stmt.declaration) {
        const d = stmt.declaration;
        if (d.type === 'ClassDeclaration' && d.id) {
          const surface = extractClassSurface(d);
          classes.set(d.id.name, surface);
          exports.push({ name: d.id.name, kind: 'class', class_surface: surface, return_contract: 'sync-constructor' });
        } else if (d.type === 'FunctionDeclaration' && d.id) {
          exports.push({
            name: d.id.name,
            kind: 'function',
            arity: d.params.length,
            return_contract: d.async ? 'async-promise' : d.generator ? 'generator' : 'sync',
          });
        } else if (d.type === 'VariableDeclaration') {
          for (const decl of d.declarations) {
            const names = [];
            collectPatternNames(decl.id, names);
            for (const name of names) {
              if (decl.id.type === 'Identifier' && decl.init?.type === 'ClassExpression') {
                exports.push({ name, kind: 'class', class_surface: extractClassSurface(decl.init), return_contract: 'sync-constructor' });
              } else if (decl.id.type === 'Identifier' && (decl.init?.type === 'FunctionExpression' || decl.init?.type === 'ArrowFunctionExpression')) {
                exports.push({
                  name,
                  kind: 'function',
                  arity: decl.init.params.length,
                  return_contract: decl.init.async ? 'async-promise' : decl.init.generator ? 'generator' : 'sync',
                });
              } else {
                exports.push({ name, kind: d.kind === 'const' ? 'const' : 'variable', return_contract: 'value' });
              }
            }
          }
        }
      } else {
        for (const spec of stmt.specifiers) {
          const local = keyName(spec.local);
          const exported = keyName(spec.exported);
          if (classes.has(local)) {
            exports.push({ name: exported, local_name: local !== exported ? local : undefined, kind: 'class', class_surface: classes.get(local), return_contract: 'sync-constructor' });
          } else if (functions.has(local)) {
            const fn = functions.get(local);
            exports.push({
              name: exported,
              local_name: local !== exported ? local : undefined,
              kind: 'function',
              arity: fn.arity,
              return_contract: fn.async ? 'async-promise' : fn.generator ? 'generator' : 'sync',
            });
          } else {
            exports.push({ name: exported, local_name: local !== exported ? local : undefined, kind: varKinds.get(local) === 'const' ? 'const' : 'binding', return_contract: 'value' });
          }
        }
      }
    } else if (stmt.type === 'ExportDefaultDeclaration') {
      const d = stmt.declaration;
      if (d.type === 'ClassDeclaration' || d.type === 'ClassExpression') {
        exports.push({ name: 'default', local_name: d.id?.name, kind: 'class', class_surface: extractClassSurface(d), return_contract: 'sync-constructor' });
      } else if (d.type === 'FunctionDeclaration' || d.type === 'FunctionExpression' || d.type === 'ArrowFunctionExpression') {
        exports.push({
          name: 'default',
          local_name: d.id?.name,
          kind: 'function',
          arity: d.params.length,
          return_contract: d.async ? 'async-promise' : d.generator ? 'generator' : 'sync',
        });
      } else if (d.type === 'Identifier' && classes.has(d.name)) {
        exports.push({ name: 'default', local_name: d.name, kind: 'class', class_surface: classes.get(d.name), return_contract: 'sync-constructor' });
      } else {
        exports.push({ name: 'default', local_name: d.type === 'Identifier' ? d.name : undefined, kind: 'default-value', return_contract: 'value' });
      }
    } else if (stmt.type === 'ExportAllDeclaration') {
      starReexports.push({
        from: stmt.source.value,
        exported_as: stmt.exported ? keyName(stmt.exported) : null,
      });
    }
  }

  // Collect plugin/node/extension registrations in source modules (skip huge bundled outputs for speed & dedup).
  if (!relPath.startsWith('build/')) {
    walk.simple(ast, {
      CallExpression(node) {
        let calleeName = null;
        if (node.callee.type === 'Identifier') calleeName = node.callee.name;
        else if (node.callee.type === 'MemberExpression' && !node.callee.computed && node.callee.property.type === 'Identifier') {
          calleeName = node.callee.property.name;
        }
        if (!calleeName || !REGISTRATION_CALLEES.has(calleeName)) return;
        const firstArg = node.arguments[0];
        let target = null;
        if (firstArg?.type === 'Literal') target = String(firstArg.value);
        else if (firstArg?.type === 'Identifier') target = firstArg.name;
        registrations.push({
          callee: calleeName,
          arg0: target,
          line: node.loc?.start?.line ?? null,
        });
      },
    });
  }

  exports.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  reexports.sort((a, b) => (a.export_name < b.export_name ? -1 : a.export_name > b.export_name ? 1 : 0));
  starReexports.sort((a, b) => (a.from < b.from ? -1 : a.from > b.from ? 1 : 0));
  registrations.sort((a, b) => (a.line ?? 0) - (b.line ?? 0) || (a.callee < b.callee ? -1 : a.callee > b.callee ? 1 : 0));

  return { exports, reexports, star_reexports: starReexports, registrations };
}

function classifyHint(relPath) {
  if (relPath.startsWith('src/materials/') || relPath.includes('/materials/')) return 'material';
  if (relPath.startsWith('src/nodes/') || relPath.includes('/nodes/') || relPath.includes('/tsl/')) return 'tsl-node';
  if (relPath.startsWith('src/renderers/webgpu/')) return 'webgpu-renderer';
  if (relPath.startsWith('src/renderers/webgl/')) return 'webgl-renderer';
  if (relPath.startsWith('src/renderers/shaders/')) return 'shader-chunk';
  if (relPath.startsWith('src/renderers/') || relPath.includes('/renderers/')) return 'renderer';
  if (relPath.startsWith('src/math/') || relPath.includes('/math/')) return 'math';
  if (relPath.startsWith('src/geometries/') || relPath.includes('/geometries/')) return 'geometry';
  if (relPath.startsWith('src/animation/') || relPath.includes('/animation/')) return 'animation';
  if (relPath.startsWith('src/audio/')) return 'audio';
  if (relPath.startsWith('src/cameras/') || relPath.includes('/cameras/')) return 'camera';
  if (relPath.startsWith('src/lights/') || relPath.includes('/lights/')) return 'light';
  if (relPath.startsWith('src/textures/') || relPath.includes('/textures/')) return 'texture';
  if (relPath.startsWith('src/loaders/') || relPath.includes('/loaders/')) return 'loader';
  if (relPath.includes('/exporters/')) return 'exporter';
  if (relPath.includes('/controls/')) return 'controls';
  if (relPath.includes('/postprocessing/')) return 'postprocessing';
  if (relPath.includes('/webxr/')) return 'webxr';
  if (relPath.includes('/physics/')) return 'physics';
  if (relPath.includes('/inspector/')) return 'inspector';
  if (relPath.includes('/environments/')) return 'environment';
  if (relPath.includes('/shaders/')) return 'addon-shader';
  if (relPath.includes('/misc/')) return 'misc-addon';
  if (relPath.includes('/utils/')) return 'utils';
  if (relPath.startsWith('src/core/')) return 'core';
  if (relPath.startsWith('src/objects/') || relPath.includes('/objects/')) return 'object';
  if (relPath.startsWith('src/scenes/')) return 'scene';
  if (relPath.startsWith('src/extras/')) return 'extras';
  if (relPath.startsWith('build/')) return 'package-bundle';
  return 'other';
}

async function collectExportAliases(packageDir) {
  const rec = await reconcilePackage({ packageDir });
  const byTarget = new Map();
  for (const row of rec.resolved_exports ?? []) {
    const target = String(row.targetPath ?? row.target ?? '').replace(/^\.\//, '');
    const exportKey = row.exportKey ?? row.export ?? '.';
    const key = exportKey === '.' ? 'three' : `three/${exportKey.replace(/^\.\//, '')}`;
    if (!byTarget.has(target)) byTarget.set(target, new Set());
    byTarget.get(target).add(key);
  }
  return { byTarget, reconciliationSummary: rec.summary };
}

function extractCjsExportInfo(packageDir, rootBundles) {
  const cjsPath = path.join(packageDir, 'build/three.cjs');
  if (!fs.existsSync(cjsPath)) return null;
  const buf = fs.readFileSync(cjsPath);
  const src = buf.toString('utf8');
  const names = new Set();
  const re = /^exports\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=/gm;
  let m;
  while ((m = re.exec(src)) !== null) names.add(m[1]);
  const defRe = /Object\.defineProperty\(\s*exports\s*,\s*['"]([A-Za-z_$][A-Za-z0-9_$]*)['"]/g;
  while ((m = defRe.exec(src)) !== null) {
    if (m[1] !== '__esModule') names.add(m[1]);
  }
  const reexportMatch = src.match(/module\.exports\s*=\s*require\(\s*['"]([^'"]+)['"]\s*\)/);
  const depMatch = src.match(/code\s*:\s*['"]([A-Z0-9_]+)['"]/);
  let reexportsFrom = null;
  if (reexportMatch) {
    reexportsFrom = path.posix.normalize(path.posix.join('build', reexportMatch[1]));
    for (const exp of rootBundles[reexportsFrom]?.exports ?? []) names.add(exp);
  }
  const sorted = [...names].sort();
  return {
    blob_sha1: gitBlobSha1(buf),
    direct_export_count: sorted.length,
    star_reexport_count: reexportsFrom ? 1 : 0,
    ...(reexportsFrom ? { reexports_from: reexportsFrom } : {}),
    ...(depMatch ? { deprecation_code: depMatch[1] } : {}),
    exports: sorted,
  };
}

export async function generateSymbolCensus({
  packageDir,
  pinPath = path.join(REPO_ROOT, 'tools/upstream/pin.json'),
} = {}) {
  const resolvedPkg = path.resolve(packageDir);
  if (!fs.existsSync(path.join(resolvedPkg, 'package.json'))) {
    throw new Error(`CENSUS_NO_PACKAGE: Missing package.json in ${resolvedPkg}`);
  }
  const pkgJson = JSON.parse(fs.readFileSync(path.join(resolvedPkg, 'package.json'), 'utf8'));
  let pin = {
    release_name: `three@${pkgJson.version}`,
    source_commit: 'unknown',
    tag_object_hash: 'unknown',
  };
  if (pinPath && fs.existsSync(pinPath)) {
    const rawPin = JSON.parse(fs.readFileSync(pinPath, 'utf8'));
    pin = rawPin.oracle ?? rawPin;
  }

  const { byTarget, reconciliationSummary } = await collectExportAliases(resolvedPkg);
  const srcFiles = walkJsFiles(resolvedPkg, 'src');
  const addonFiles = walkJsFiles(resolvedPkg, 'examples/jsm');
  const allSourceFiles = [...srcFiles, ...addonFiles].sort();

  const docsDir = path.join(resolvedPkg, 'docs');
  const hasDocsDir = fs.existsSync(docsDir);

  const records = [];
  const moduleSummaries = [];
  const registrationsAll = [];
  const parseErrors = [];
  const perFamily = Object.create(null);

  for (const relPath of allSourceFiles) {
    const absPath = path.join(resolvedPkg, relPath);
    const buf = fs.readFileSync(absPath);
    const blobSha1 = gitBlobSha1(buf);
    const source = buf.toString('utf8');
    // Skip third-party pre-minified UMD/Wasm glue scripts under examples/jsm/libs/ that use script syntax.
    let parsed;
    try {
      parsed = parseModuleSurface(source, relPath);
    } catch (err) {
      if (relPath.startsWith('examples/jsm/libs/')) {
        moduleSummaries.push({
          source_path: relPath,
          blob_sha1: blobSha1,
          module_kind: 'vendored-lib-script',
          export_aliases: [...(byTarget.get(relPath) ?? [])].sort(),
          export_count: 0,
          reexport_count: 0,
          star_reexport_count: 0,
          registration_count: 0,
        });
        continue;
      }
      parseErrors.push({ source_path: relPath, message: err.message });
      continue;
    }

    const aliases = [...(byTarget.get(relPath) ?? [])].sort();
    const family = classifyHint(relPath);
    moduleSummaries.push({
      source_path: relPath,
      blob_sha1: blobSha1,
      module_kind: 'esm',
      family_hint: family,
      export_aliases: aliases,
      export_count: parsed.exports.length,
      reexport_count: parsed.reexports.length,
      star_reexport_count: parsed.star_reexports.length,
      registration_count: parsed.registrations.length,
    });

    for (const reg of parsed.registrations) {
      registrationsAll.push({ source_path: relPath, ...reg });
    }

    for (const exp of parsed.exports) {
      const id = `${relPath}#${exp.name}`;
      perFamily[family] = (perFamily[family] ?? 0) + 1;
      const intrinsicNative =
        relPath.startsWith('src/renderers/webgl/') ||
        relPath === 'src/renderers/WebGLRenderer.js' ||
        relPath === 'src/renderers/WebGLCubeRenderTarget.js' ||
        relPath === 'src/core/GLBufferAttribute.js';

      records.push({
        id,
        symbol: exp.name,
        ...(exp.local_name ? { local_name: exp.local_name } : {}),
        kind: exp.kind,
        family_hint: family,
        source_path: relPath,
        blob_sha1: blobSha1,
        export_aliases: aliases,
        return_contract: exp.return_contract,
        ...(exp.arity !== undefined ? { arity: exp.arity } : {}),
        ...(exp.class_surface ? { class_surface: exp.class_surface } : {}),
        owner_route: 'unresolved',
        functional_status: 'unclassified',
        new_webgpu_status: 'unclassified',
        intrinsic_native_backend: intrinsicNative,
        host_prerequisites: [],
        implementation_refs: [],
        test_refs: [],
      });
    }
  }

  if (parseErrors.length > 0) {
    const first = parseErrors[0];
    throw new Error(
      `CENSUS_PARSE_ERROR: ${parseErrors.length} module(s) failed Acorn parse (first: ${first.source_path}: ${first.message})`,
    );
  }

  // Entry-point root export lists (built ESM + CJS roots).
  const rootBundles = {};
  for (const relBundle of [
    'build/three.module.js',
    'build/three.core.js',
    'build/three.webgpu.js',
    'build/three.tsl.js',
    'build/three.webgpu.nodes.js',
    'examples/jsm/Addons.js',
  ]) {
    const abs = path.join(resolvedPkg, relBundle);
    if (!fs.existsSync(abs)) continue;
    const buf = fs.readFileSync(abs);
    const p = parseModuleSurface(buf.toString('utf8'), relBundle);
    const names = [
      ...new Set([
        ...p.exports.map((e) => e.name),
        ...p.reexports.map((r) => r.export_name),
      ]),
    ].sort();
    rootBundles[relBundle] = {
      blob_sha1: gitBlobSha1(buf),
      direct_export_count: names.length,
      star_reexport_count: p.star_reexports.length,
      exports: names,
    };
  }
  const cjsInfo = extractCjsExportInfo(resolvedPkg, rootBundles);
  if (cjsInfo) {
    rootBundles['build/three.cjs'] = cjsInfo;
  }

  // Deterministic ordering across all arrays and maps.
  records.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const sortedPerFamily = Object.fromEntries(
    Object.keys(perFamily).sort().map((k) => [k, perFamily[k]]),
  );

  // Also count upstream tests, examples, and editor files for full-surface audit visibility.
  const exampleHtmlFiles = fs.existsSync(path.join(resolvedPkg, 'examples'))
    ? fs.readdirSync(path.join(resolvedPkg, 'examples')).filter((f) => f.endsWith('.html')).sort()
    : [];
  const testUnitFiles = walkJsFiles(resolvedPkg, 'test/unit');
  const editorJsFiles = walkJsFiles(resolvedPkg, 'editor/js');

  return {
    schema_version: '1.0.0',
    notice:
      'Generated symbol/export census (Plan §5.15). A census is NOT an implementation or compatibility pass. Blocking statuses (unclassified/unimplemented/untested/stub/etc.) block release. Never collapse disaggregated counts into a single percentage.',
    upstream: {
      package_name: pkgJson.name,
      package_version: pkgJson.version,
      release_name: pin.release_name,
      source_commit: pin.source_commit,
      tag_object_hash: pin.tag_object_hash,
      docs_dir_present: hasDocsDir,
    },
    counts: {
      source_modules_total: allSourceFiles.length,
      src_modules: srcFiles.length,
      addon_modules: addonFiles.length,
      symbol_records_total: records.length,
      registrations_detected: registrationsAll.length,
      package_resolved_exports: reconciliationSummary.resolved_exports_count,
      package_explained_aliases: reconciliationSummary.explained_discrepancies,
      package_unexplained_discrepancies: reconciliationSummary.unexplained_discrepancies,
      upstream_example_html_count: exampleHtmlFiles.length,
      upstream_unit_test_file_count: testUnitFiles.length,
      upstream_editor_js_file_count: editorJsFiles.length,
      status_breakdown: {
        unclassified: records.length,
        unimplemented: 0,
        untested: 0,
        known_regression: 0,
        stub: 0,
        no_op_substitute: 0,
        candidate_refusal_on_valid_source: 0,
        verified: 0,
        host_blocked: 0,
      },
      owner_route_breakdown: {
        unresolved: records.length,
        specialized_webgpu: 0,
        general_webgpu: 0,
        retained_js: 0,
        exact_backend: 0,
      },
      per_root_direct_exports: Object.fromEntries(
        Object.keys(rootBundles).sort().map((k) => [k, rootBundles[k].direct_export_count]),
      ),
      per_family_hint: sortedPerFamily,
    },
    root_bundles: rootBundles,
    registrations: registrationsAll,
    modules: moduleSummaries,
    records,
  };
}

export function diffCensusIds(baseline, current) {
  const prevMap = new Map(baseline.records.map((r) => [r.id, r.blob_sha1]));
  const nextMap = new Map(current.records.map((r) => [r.id, r.blob_sha1]));
  const added = [];
  const removed = [];
  const changed = [];
  for (const [id, sha] of nextMap) {
    if (!prevMap.has(id)) added.push(id);
    else if (prevMap.get(id) !== sha) changed.push(id);
  }
  for (const id of prevMap.keys()) {
    if (!nextMap.has(id)) removed.push(id);
  }
  return { added: added.sort(), removed: removed.sort(), changed: changed.sort() };
}

async function main() {
  const args = process.argv.slice(2);
  let packageDir = path.join(REPO_ROOT, 'upstream/three.js');
  let outPath = path.join(REPO_ROOT, 'compatibility/three-r186.json');
  let checkDriftPath = null;
  let pinPath = path.join(REPO_ROOT, 'tools/upstream/pin.json');

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--package-dir') packageDir = args[++i];
    else if (a === '--out') outPath = args[++i];
    else if (a === '--check-drift') checkDriftPath = args[++i];
    else if (a === '--pin') pinPath = args[++i];
    else if (a === '--help' || a === '-h') {
      console.log('Usage: node tools/upstream/symbol_census.mjs [--package-dir DIR] [--out FILE] [--check-drift FILE]');
      process.exit(0);
    } else {
      console.error(`Unknown argument: ${a}`);
      process.exit(2);
    }
  }

  const manifest = await generateSymbolCensus({ packageDir, pinPath });
  const serialized = JSON.stringify(manifest, null, 2) + '\n';

  if (checkDriftPath) {
    const baseline = JSON.parse(fs.readFileSync(checkDriftPath, 'utf8'));
    const diff = diffCensusIds(baseline, manifest);
    if (diff.added.length || diff.removed.length || diff.changed.length) {
      console.error(
        `DRIFT DETECTED vs ${checkDriftPath}: +${diff.added.length} added, -${diff.removed.length} removed, ~${diff.changed.length} changed`,
      );
      if (diff.added.length) console.error('  added (first 10):', diff.added.slice(0, 10));
      if (diff.removed.length) console.error('  removed (first 10):', diff.removed.slice(0, 10));
      if (diff.changed.length) console.error('  changed (first 10):', diff.changed.slice(0, 10));
      process.exit(1);
    }
    console.log(`DRIFT CHECK CLEAN: ${manifest.counts.symbol_records_total} symbol records match ${checkDriftPath}`);
    return;
  }

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, serialized, 'utf8');
  const c = manifest.counts;
  console.log(`Wrote ${outPath} (${serialized.length} bytes)`);
  console.log(`  Source modules: ${c.source_modules_total} (src=${c.src_modules}, addons=${c.addon_modules})`);
  console.log(`  Symbol records: ${c.symbol_records_total} (all ${c.status_breakdown.unclassified} honestly unclassified)`);
  console.log(`  Registrations detected: ${c.registrations_detected}`);
  console.log(`  Upstream examples=${c.upstream_example_html_count}, unit tests=${c.upstream_unit_test_file_count}, editor js=${c.upstream_editor_js_file_count}`);
  console.log(`  Per-root direct exports:`, JSON.stringify(c.per_root_direct_exports));
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main();
}
