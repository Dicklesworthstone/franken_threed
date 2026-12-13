/** Relocate classic/module Worker and SharedWorker graphs without crossing realms.
 * Worker modules remain native ESM: cycles, live bindings and top-level await
 * are left to the host linker. No application import map or renderer substitution.
 * Opt-in numeric specialization shares the document compiler and lazy Wasm host;
 * each worker realm owns its runtime and source state. Classic scripts stay classic:
 * importScripts retains synchronous ordering, repeated evaluation and globals.
 * Relative static GET fetches use the originating worker entry's URL, not an
 * importing module's directory. Realm-specific closures keep nested entry URLs
 * stable across discovering parents and bound expanded source/output bytes.
 * Rollup receives a content-addressed, bounded multi-file package as assets.
 */
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath, pathToFileURL} from 'node:url';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {audioWorkletImports, audioWorkletMethod, findAudioWorkletCalls, mayMutateAudioWorklet} from './audio_worklets.mjs';
import {moduleSourcesFor} from './module_sources.mjs';
import {resolveModuleSpecifier} from './resolver.mjs';
import {createImportedStringResolver} from './module_string_constants.mjs';
import {assertUnbundledModule, commonjsFormat} from './commonjs_modules.mjs';
import {createDynamicImportClassifier, isIdentifierShadowedAtAncestors} from './ast_analyzer.mjs';
import {analyzeDocumentFetch} from './document_fetch_assets.mjs';
import {isRootRelativeDocumentUrl, normalizeDocumentRoot, resolveDocumentUrl} from './document_urls.mjs';
import {numericApplicationSettings, specializeNumericModule} from './numeric_specialization.mjs';
import {createThreeLoaderDiscovery, collectThreeLoaderAssets} from './three_loader_assets.mjs';
import {LOADER_RESOURCES_IMPORT, threeLoaderResourceEdits, isThreeLoaderWorkerSource,
  createThreeWorkerLoaderResourceModule} from './three_loader_resources.mjs';

const numericDispatchUrl = new URL('./numeric_dispatch.mjs', import.meta.url).href;
const numericRuntimeUrls = new Set([
  numericDispatchUrl, new URL('./numeric_kernel_runtime.mjs', import.meta.url).href,
]);
const workerLoaders = new Set(['FileLoader', 'ImageBitmapLoader', 'DRACOLoader', 'KTX2Loader']);

export class ModuleWorkerBuildError extends Error {
  constructor(code, message, url = null) {
    super(`F3D_WORKER_${code}: ${message}${url ? ` (${url})` : ''}`);
    this.name = 'ModuleWorkerBuildError'; this.code = `F3D_WORKER_${code}`; this.url = url;
  }
}
const fail = (code, message, url) => { throw new ModuleWorkerBuildError(code, message, url); };
const parse = (source, url, sourceType = 'module') => {
  try { return acorn.parse(source, {ecmaVersion: 'latest', sourceType}); }
  catch (cause) { throw new ModuleWorkerBuildError('PARSE', cause.message, url); }
};
const text = node => node?.type === 'Literal' && typeof node.value === 'string' ? node.value
  : node?.type === 'TemplateLiteral' && node.expressions.length === 0 ? node.quasis[0].value.cooked : null;
const metaUrl = node => node?.type === 'MemberExpression' && !node.computed && node.property.name === 'url' &&
  node.object.type === 'MetaProperty' && node.object.meta.name === 'import' && node.object.property.name === 'meta';
const urlOperand = node => node?.type === 'NewExpression' && node.callee.type === 'Identifier' &&
  node.callee.name === 'URL' && node.arguments.length === 2 &&
  metaUrl(node.arguments[1]) ? node.arguments[0] : null;
const remote = url => ['https:', 'http:', 'data:'].includes(new URL(url).protocol);
const suffix = url => { const value = new URL(url); return value.search + value.hash; };
const hostRootUrl = (value, documentRoot) => value.trim().startsWith('/') &&
  !(documentRoot && isRootRelativeDocumentUrl(value));
const localFileExists = url => {
  try { return fs.statSync(fileURLToPath(url)).isFile(); }
  catch (error) {
    if (error.code === 'ENOENT' || error.code === 'ENOTDIR') return false;
    throw error;
  }
};

// Select only result positions. Conditions and discarded sequence operands stay
// in place and execute exactly once; a partial set of alternatives is never used.
function literalChoices(node, result = [], depth = 0) {
  if (!node || depth > 64) return null;
  if (text(node) !== null) {
    if (result.length >= 128) return null;
    result.push(node); return result;
  }
  if (node.type === 'SequenceExpression') return literalChoices(node.expressions.at(-1), result, depth + 1);
  if (node.type !== 'ConditionalExpression') return null;
  return literalChoices(node.consequent, result, depth + 1) && literalChoices(node.alternate, result, depth + 1);
}

// Immutable strings can have several runtime values. Map the actual operand,
// never its declaration: other reads and initialization/TDZ effects are source-owned.
function workerStringChoices(node, classify, result = [], depth = 0) {
  if (!node || depth > 64) return null;
  if (text(node) !== null) {
    if (result.length >= 128) return null;
    result.push({argument: node, specifier: text(node)}); return result;
  }
  if (node.type === 'SequenceExpression')
    return workerStringChoices(node.expressions.at(-1), classify, result, depth + 1);
  if (node.type === 'ConditionalExpression')
    return workerStringChoices(node.consequent, classify, result, depth + 1) &&
      workerStringChoices(node.alternate, classify, result, depth + 1);
  const classified = classify(node);
  if (classified.classification !== 'finite_set' || result.length + classified.candidates.length > 128) return null;
  for (const specifier of classified.candidates)
    result.push({argument: node, specifier, selector: specifier});
  return result;
}

function urlChoices(node, changed, relative = true, result = [], depth = 0, classify = null) {
  if (!node || depth > 64) return null;
  const operand = !changed.has('URL') && urlOperand(node);
  if (operand) {
    const choices = classify ? workerStringChoices(operand, classify)
      : literalChoices(operand)?.map(argument => ({argument}));
    if (!choices || result.length + choices.length > 128) return null;
    for (const choice of choices) result.push({urlNode: node, ...choice, base: 'module'});
    return result;
  }
  if (relative && text(node) !== null) {
    if (result.length >= 128) return null;
    result.push({urlNode: node, argument: node, base: 'realm'}); return result;
  }
  if (node.type === 'SequenceExpression') return urlChoices(node.expressions.at(-1), changed, relative, result, depth + 1, classify);
  if (node.type === 'ConditionalExpression')
    return urlChoices(node.consequent, changed, relative, result, depth + 1, classify) &&
      urlChoices(node.alternate, changed, relative, result, depth + 1, classify);
  if (!relative || !classify) return null;
  const choices = workerStringChoices(node, classify);
  if (!choices || result.length + choices.length > 128) return null;
  for (const choice of choices) result.push({urlNode: node, ...choice, base: 'realm'});
  return result;
}

// Conservative admission: a binding or write anywhere in the module prevents
// treating that spelling as a host constructor. False negatives are preferable
// to bundling a user-defined constructor's URL as executable worker code.
function changedGlobals(ast) {
  const changed = new Set();
  function binding(node) {
    if (!node) return;
    if (node.type === 'Identifier') changed.add(node.name);
    else if (node.type === 'RestElement') binding(node.argument);
    else if (node.type === 'AssignmentPattern') binding(node.left);
    else if (node.type === 'ArrayPattern') node.elements.forEach(binding);
    else if (node.type === 'ObjectPattern') node.properties.forEach(p => binding(p.type === 'RestElement' ? p.argument : p.value));
    else if (node.type === 'MemberExpression' && node.object.type === 'Identifier' &&
      ['globalThis', 'self', 'window'].includes(node.object.name)) {
      const name = node.computed ? text(node.property) : node.property.name;
      if (name !== null) changed.add(name);
      else ['URL', 'Worker', 'SharedWorker', 'fetch', 'importScripts'].forEach(n => changed.add(n));
    }
  }
  walk.simple(ast, {
    VariableDeclarator: node => binding(node.id),
    Function: node => { binding(node.id); node.params.forEach(binding); },
    Class: node => binding(node.id),
    ImportDeclaration: node => node.specifiers.forEach(s => binding(s.local)),
    CatchClause: node => binding(node.param),
    AssignmentExpression: node => binding(node.left),
    UpdateExpression: node => binding(node.argument),
  });
  return changed;
}
// Document modules have lexical scopes. A local URL/Worker binding in one
// factory must not hide the native constructor used by another factory: doing
// so can split equivalent SharedWorker URLs across different output assets.
function scopedGlobals(ast, nativeImports = new Set()) {
  const ancestorsByNode = new WeakMap(), scopes = new Map(), writes = new Set();
  const functions = new Set(['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression']);
  const lexical = new Set(['Program', 'BlockStatement', 'StaticBlock', 'CatchClause',
    'ForStatement', 'ForInStatement', 'ForOfStatement', 'SwitchStatement', ...functions]);
  const strictScope = node => ['ClassDeclaration', 'ClassExpression', 'StaticBlock'].includes(node.type) ||
    (node.type === 'Program' ? node.body : functions.has(node.type) ? node.body.body : [])?.some(statement => statement.directive === 'use strict');
  function names(node, result = []) {
    if (!node) return result;
    if (node.type === 'Identifier') result.push(node.name);
    else if (node.type === 'RestElement') names(node.argument, result);
    else if (node.type === 'AssignmentPattern') names(node.left, result);
    else if (node.type === 'ArrayPattern') node.elements.forEach(value => names(value, result));
    else if (node.type === 'ObjectPattern') node.properties.forEach(value => names(value.type === 'RestElement' ? value.argument : value.value, result));
    return result;
  }
  const put = (scope, values) => {
    if (!scopes.has(scope)) scopes.set(scope, new Set());
    for (const name of values) scopes.get(scope).add(name);
  };
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    ancestorsByNode.set(node, ancestors.slice());
    const parents = ancestors.slice(0, -1), containing = predicate => parents.findLast(predicate);
    if (node.type === 'VariableDeclaration') {
      const scope = containing(parent => node.kind === 'var'
        ? functions.has(parent.type) || ['Program', 'StaticBlock'].includes(parent.type) : lexical.has(parent.type));
      for (const declaration of node.declarations) put(scope, names(declaration.id));
    } else if (node.type === 'ImportDeclaration') put(ast,
      node.specifiers.map(value => value.local.name).filter(name => !nativeImports.has(name)));
    else if (functions.has(node.type)) {
      put(node, node.params.flatMap(value => names(value)));
      if (node.id) {
        put(node, [node.id.name]);
        if (node.type === 'FunctionDeclaration') {
          put(containing(parent => lexical.has(parent.type)), [node.id.name]);
          // Sloppy classic block functions can also create Annex B var bindings.
          if (ast.sourceType === 'script' && !parents.some(strictScope))
            put(containing(parent => functions.has(parent.type) || parent.type === 'Program'), [node.id.name]);
        }
      }
    } else if (node.type === 'CatchClause') put(node, names(node.param));
    else if (['ClassDeclaration', 'ClassExpression'].includes(node.type) && node.id) {
      put(node, [node.id.name]);
      if (node.type === 'ClassDeclaration') put(containing(parent => lexical.has(parent.type)), [node.id.name]);
    }
  });
  const bound = (name, node) => (ancestorsByNode.get(node) ?? []).some(parent => scopes.get(parent)?.has(name));
  function mutation(node) {
    if (node?.type === 'RestElement') return mutation(node.argument);
    if (node?.type === 'AssignmentPattern') return mutation(node.left);
    if (node?.type === 'ArrayPattern') { node.elements.forEach(mutation); return; }
    if (node?.type === 'ObjectPattern') {
      node.properties.forEach(value => mutation(value.type === 'RestElement' ? value.argument : value.value)); return;
    }
    for (const name of names(node)) if (!bound(name, node)) writes.add(name);
    if (node?.type !== 'MemberExpression' || node.object.type !== 'Identifier' ||
        !['globalThis', 'self', 'window'].includes(node.object.name) || bound(node.object.name, node)) return;
    const name = node.computed ? text(node.property) : node.property.name;
    if (name !== null) writes.add(name);
    else ['URL', 'Worker', 'SharedWorker', 'AudioContext', 'OfflineAudioContext'].forEach(value => writes.add(value));
  }
  walk.simple(ast, {
    AssignmentExpression: node => mutation(node.left), UpdateExpression: node => mutation(node.argument),
    ForInStatement: node => mutation(node.left), ForOfStatement: node => mutation(node.left),
  });
  return node => {
    const ancestors = ancestorsByNode.get(node) ?? [];
    return new Set([...writes, ...ancestors.flatMap(parent => [...(scopes.get(parent) ?? [])]),
      ...(ancestors.some(parent => parent.type === 'WithStatement') ? ['Worker', 'SharedWorker', 'URL', 'AudioContext', 'OfflineAudioContext'] : [])]);
  };
}
function sitesIn(ast, changed, {classic = false, relative = false, withConstructors = false,
  classify = createDynamicImportClassifier(ast)} = {}) {
  const sites = [];
  walk.simple(ast, {NewExpression(node) {
    const unavailable = typeof changed === 'function' ? changed(node) : changed;
    const kind = node.callee.type === 'Identifier' ? node.callee.name : null;
    if (!['Worker', 'SharedWorker'].includes(kind) || unavailable.has(kind) ||
        node.arguments.length < 1 || node.arguments.length > 2) return;
    const urlNode = node.arguments[0], options = node.arguments[1];
    const choices = urlChoices(urlNode, unavailable, relative, [], 0, classify);
    if (!choices) return;
    let workerType = 'classic';
    if (options && !(options.type === 'Literal' && options.value === null)) {
      if (kind === 'SharedWorker' && text(options) !== null) {
        // The legacy string overload is a name, not a module-worker type.
      } else {
        if (options.type !== 'ObjectExpression' || options.properties.some(p => p.type !== 'Property' ||
            p.computed || p.kind !== 'init' || p.method || (p.key.name ?? p.key.value) === '__proto__')) return;
        const types = options.properties.filter(p => (p.key.name ?? p.key.value) === 'type');
        if (types.length > 1) return;
        if (types.length) workerType = text(types[0].value);
      }
    }
    if (!['classic', 'module'].includes(workerType) || (!classic && workerType !== 'module')) return;
    for (const choice of choices)
      sites.push({kind, workerType, ...(withConstructors ? {constructorNode: node} : {}), ...choice, specifier: choice.specifier ?? text(choice.argument)});
  }});
  return sites;
}

/** Backwards-compatible explicit module-URL analysis. */
export function findModuleWorkerSites(source) {
  const ast = typeof source === 'string' ? parse(source) : source;
  return sitesIn(ast, changedGlobals(ast));
}

/** URL-form workers; literal URLs when their document or worker realm is known. */
export function findWorkerSites(source, {sourceType = 'module', relative = false, unavailableGlobals = [],
  resolveImportedString = null} = {}) {
  const ast = typeof source === 'string' ? parse(source, null, sourceType) : source;
  const globals = scopedGlobals(ast);
  const unavailable = node => new Set([...globals(node), ...unavailableGlobals]);
  const classify = createDynamicImportClassifier(ast, resolveImportedString);
  const sites = sitesIn(ast, unavailable, {classic: true, relative, classify});
  for (const {node} of findAudioWorkletCalls(ast, (node, name) => unavailable(node).has(name))) {
    for (const choice of urlChoices(node.arguments[0], unavailable(node), relative, [], 0, classify) ?? []) {
      sites.push({kind: 'AudioWorklet', workerType: 'audio-worklet', ...choice,
        specifier: choice.specifier ?? text(choice.argument)});
    }
  }
  return sites;
}

/** Native worker URL operands belong to the worker transform, including host
 * routes and conditional arms left after other arms have already been emitted. */
export function findWorkerUrlOperands(source, {sourceType = 'module', unavailableGlobals = []} = {}) {
  const ast = typeof source === 'string' ? parse(source, null, sourceType) : source;
  const globals = scopedGlobals(ast), urls = [];
  walk.simple(ast, {NewExpression(node) {
    const kind = node.callee.type === 'Identifier' ? node.callee.name : null;
    const unavailable = new Set([...globals(node), ...unavailableGlobals]);
    if (!['Worker', 'SharedWorker'].includes(kind) || unavailable.has(kind) || unavailable.has('URL')) return;
    function visit(value) {
      if (!value) return;
      if (urlOperand(value)) urls.push(value);
      else if (value.type === 'SequenceExpression') visit(value.expressions.at(-1));
      else if (value.type === 'ConditionalExpression') { visit(value.consequent); visit(value.alternate); }
    }
    visit(node.arguments[0]);
  }});
  return urls;
}

// Node workers are imported host constructors, not browser globals. Exclude
// only those actual import bindings from scope lookup; nested parameters and
// local declarations still shadow them. Never infer a Worker from its spelling.
function nodeWorkerAnalysis(source, {resolveModule, moduleUrl, resolveImportedString = null} = {}) {
  const ast = typeof source === 'string' ? parse(source, moduleUrl) : source;
  const named = new Set(), namespaces = new Set(), defaults = new Set();
  for (const node of ast.body) {
    if (node.type !== 'ImportDeclaration' || !['node:worker_threads', 'worker_threads'].includes(node.source.value)) continue;
    if (resolveModule && resolveModule(node.source.value, moduleUrl) !== 'node:worker_threads') continue;
    for (const specifier of node.specifiers) {
      if (specifier.type === 'ImportSpecifier' && (specifier.imported.name ?? specifier.imported.value) === 'Worker')
        named.add(specifier.local.name);
      else if (specifier.type === 'ImportNamespaceSpecifier') namespaces.add(specifier.local.name);
      else if (specifier.type === 'ImportDefaultSpecifier') defaults.add(specifier.local.name);
    }
  }
  const globals = scopedGlobals(ast, new Set([...named, ...namespaces, ...defaults]));
  const classify = createDynamicImportClassifier(ast, resolveImportedString), sites = [], urls = [], unresolved = [];
  walk.simple(ast, {NewExpression(node) {
    const unavailable = globals(node), callee = node.callee;
    const native = callee.type === 'Identifier' ? named.has(callee.name) && !unavailable.has(callee.name)
      : callee.type === 'MemberExpression' && callee.object.type === 'Identifier' &&
        (namespaces.has(callee.object.name) || defaults.has(callee.object.name)) && !unavailable.has(callee.object.name) &&
        (callee.computed ? text(callee.property) : callee.property.name) === 'Worker';
    if (!native || unavailable.has('URL')) return;
    const operands = [];
    function visit(value) {
      if (!value) return;
      if (urlOperand(value)) operands.push(value);
      else if (value.type === 'SequenceExpression') visit(value.expressions.at(-1));
      else if (value.type === 'ConditionalExpression') { visit(value.consequent); visit(value.alternate); }
    }
    visit(node.arguments[0]); urls.push(...operands);
    if (operands.length && callee.type === 'MemberExpression' && defaults.has(callee.object.name))
      fail('NODE_BINDING', 'A mutable default Worker export needs a named/namespace import or project frontend before relocation', moduleUrl);
    const choices = urlChoices(node.arguments[0], unavailable, false, [], 0, classify);
    if (!choices) { if (operands.length) unresolved.push(node); return; }
    nodeWorkerResolutionOptions(node.arguments[1], moduleUrl);
    // Node owns options, including getters, workerData, transferList, execArgv
    // and eval errors. Only the filename operand changes, at its original site.
    for (const choice of choices) sites.push({kind: 'Worker', workerType: 'module',
      constructorNode: node, ...choice, specifier: choice.specifier ?? text(choice.argument)});
  }});
  return {sites, urls, unresolved};
}

export const findNodeWorkerSites = (source, options) => nodeWorkerAnalysis(source, options).sites;
export const findNodeWorkerUrlOperands = (source, options) => nodeWorkerAnalysis(source, options).urls;

function nodeWorkerResolutionOptions(options, url) {
  // Resolve against the declared Node target, never evaluate runtime options.
  // Explicit child loader changes cannot safely use this already-selected graph.
  if (options?.type !== 'ObjectExpression') return;
  for (const property of options.properties) {
    if (property.type !== 'Property' || (property.computed ? text(property.key) : property.key.name ?? property.key.value) !== 'execArgv') continue;
    let value = property.value;
    while (value?.type === 'SequenceExpression') value = value.expressions.at(-1);
    if (property.kind !== 'init' || !(value?.type === 'ArrayExpression' || value?.type === 'Literal' ||
        value?.type === 'UnaryExpression' && value.operator === 'void'))
      fail('NODE_OPTIONS', 'Runtime execArgv needs a project frontend with the selected Node worker resolution profile', url);
    if (value.type !== 'ArrayExpression') continue; // Native invalid-option errors stay native.
    for (const argument of value.elements) {
      if (argument?.type === 'Literal' && typeof argument.value !== 'string') continue;
      const flag = text(argument);
      if (flag === null || /^(?:--(?:conditions|experimental-loader|loader|import|require|preserve-symlinks(?:-main)?|experimental-default-type|no-addons|no-experimental-require-module)(?:=|$)|-[Cr])/.test(flag))
        fail('NODE_OPTIONS', 'Custom Node worker loader, condition or symlink flags need a matching project frontend', url);
    }
  }
}

function nodeWorkerEntry(url) {
  // Worker(fileURL) uses a filesystem path: query/fragment are not module
  // instance keys, and Node resolves the entry's symlink before loading it.
  return pathToFileURL(fs.realpathSync(fileURLToPath(url))).href;
}

/** Direct global bindings/writes shared by document scripts. Module locals do
 * not become document globals; top-level classic bindings do. */
export function workerGlobalBindings(source, {sourceType = 'script'} = {}) {
  const ast = typeof source === 'string' ? parse(source, null, sourceType) : source;
  const globals = scopedGlobals(ast)(sourceType === 'script' ? ast : null);
  if (mayMutateAudioWorklet(ast)) globals.add(audioWorkletMethod);
  return globals;
}

const realmKey = (url, workerType) => JSON.stringify([workerType, url]);

// All alternatives for one expression share one dispatch. Insertion edits keep
// nested URL/import/worker transformations inside its original evaluation.
function workerEdit(edits, site, value) {
  const {start, end} = site.argument;
  if (site.selector === undefined) { edits.push({start, end, ...value}); return; }
  let group = edits.find(edit => edit.start === start && edit.end === end && edit.choices);
  if (!group) { group = {start, end, choices: []}; edits.push(group); }
  group.choices.push({selector: site.selector, ...value});
}
function workerReplacements(edits, render) {
  const result = [];
  for (const edit of edits) {
    if (!edit.choices) { result.push({...edit, value: render(edit)}); continue; }
    const chain = edit.choices.map(choice =>
      `v === ${JSON.stringify(choice.selector)} ? ${render(choice)} : `).join('');
    const span = edit.end - edit.start;
    result.push({start: edit.start, end: edit.start, side: 1, span, value: `((v) => ${chain}v)(`});
    result.push({start: edit.end, end: edit.end, side: -1, span, value: ')'});
  }
  return result;
}
function applyWorkerEdits(source, replacements, url) {
  replacements.sort((a, b) => a.start - b.start || a.end - b.end ||
    (a.side ?? 0) - (b.side ?? 0) || (a.side === -1 ? a.span - b.span : b.span - a.span));
  const parts = []; let offset = 0;
  for (const edit of replacements) {
    if (edit.start < offset) fail('TRANSFORM', 'Overlapping worker source rewrites', url);
    parts.push(source.slice(offset, edit.start), edit.value); offset = edit.end;
  }
  parts.push(source.slice(offset)); return parts.join('');
}

// Import attributes choose the host's module goal, not the file's spelling.
// Inspect only plain dictionaries; keep their original expressions so option
// getters/side effects are never executed by the build or moved before import().
function importSourceType(node, url) {
  const tail = value => {
    while (value?.type === 'SequenceExpression') value = value.expressions.at(-1);
    return value;
  };
  function property(value, name) {
    value = tail(value);
    if (!value || (value.type === 'UnaryExpression' && value.operator === 'void')) return null;
    if (value.type !== 'ObjectExpression' || value.properties.some(p => p.type !== 'Property' ||
        p.computed || p.kind !== 'init' || p.method || (p.key.name ?? p.key.value) === '__proto__'))
      fail('IMPORT_ATTRIBUTES', 'Local imports require statically known plain import-attribute dictionaries', url);
    const found = value.properties.filter(p => (p.key.name ?? p.key.value) === name);
    if (found.length > 1) fail('IMPORT_ATTRIBUTES', `Duplicate ${name} in import options`, url);
    return found[0]?.value ?? null;
  }
  const type = node.type === 'ImportExpression'
    ? property(property(node.options, 'with'), 'type')
    : node.attributes?.find(a => (a.key.name ?? a.key.value) === 'type')?.value;
  if (!type) return 'module';
  if (text(tail(type)) === 'json') return 'json';
  fail('IMPORT_ATTRIBUTES', 'Only a statically known type: "json" is supported for typed local worker imports', url);
}

// Browser-native resolution is the standalone default. The application builder
// supplies its installed-package resolver, with an EMPTY worker import map.
function resolveLocal(specifier, referrer, documentRoot) {
  if (!specifier.startsWith('./') && !specifier.startsWith('../') && !specifier.startsWith('/') && !URL.canParse(specifier))
    fail('RESOLUTION', `Bare worker import needs installed-package resolution: ${specifier}`, referrer);
  return resolveDocumentUrl(specifier, referrer, documentRoot);
}

/** Plan everything before emitFile: no partial graph is emitted on rejection. */
export function buildModuleWorkerGraph(entryUrl, options = {}) {
  return buildWorkerGraph(entryUrl, {...options, workerType: 'module'});
}

/** Classic scripts and ESM are separate source kinds even at the same URL. */
export function buildWorkerGraph(entryUrl, {
  workerType = 'module',
  resolveModule, maxModules = 4096, maxAssets = 4096, maxBytes = 64 * 1024 * 1024,
  requireClosedRuntimeUrls = false,
  documentRoot, transformModule, _moduleSources, specializeNumeric, target = 'browser',
  packageRootUrl, documentUrl = null, _disableWorkerLoaders = false,
} = {}) {
  documentRoot = normalizeDocumentRoot(documentRoot);
  const moduleSources = moduleSourcesFor({transformModule, _moduleSources, target});
  if (target === 'node' && (workerType !== 'module' || documentRoot))
    fail('OPTIONS', 'Node workers require an ESM graph without a browser document root');
  if (resolveModule === undefined)
    resolveModule = target === 'node'
      ? (specifier, referrer) => resolveModuleSpecifier(specifier, referrer, {}, {target, _moduleSources: moduleSources, allowCommonJS: true})
      : (specifier, referrer) => resolveLocal(specifier, referrer, documentRoot);
  const nativeExternal = url => target === 'node' && url.startsWith('node:');
  const worklet = workerType === 'audio-worklet';
  if (worklet) resolveModule = (value, from) => resolveLocal(value, from, documentRoot);
  const numericSettings = worklet || specializeNumeric === undefined || specializeNumeric === false ? null
    : numericApplicationSettings(specializeNumeric === true ? {} : specializeNumeric);
  if (!['classic', 'module', 'audio-worklet'].includes(workerType)) fail('OPTIONS', 'Expected classic or module workerType');
  if (typeof resolveModule !== 'function' || ![maxModules, maxAssets, maxBytes].every(n => Number.isSafeInteger(n) && n > 0))
    fail('OPTIONS', 'Expected a synchronous resolver and positive graph limits');
  const modules = new Map(), assets = new Map(), queue = [], inputs = new Map(), roots = new Map();
  const uninspectedRealms = new Set();
  const loaderRealms = new Map();
  const loaderSupport = target === 'browser' && !worklet && !_disableWorkerLoaders;
  function loaderRealm(root) {
    if (!loaderRealms.has(root.realm)) loaderRealms.set(root.realm, {root, discovery: createThreeLoaderDiscovery(),
      issues: new Set(), helper: null, native: false});
    return loaderRealms.get(root.realm);
  }
  function loaderHelper(state) {
    if (state.helper) return state.helper;
    if (modules.size >= maxModules) fail('BUDGET', 'Worker module count exceeds maxModules', state.root.url);
    const key = JSON.stringify([state.root.realm, 'loader-resources']);
    const record = {key, url: state.root.url, realm: state.root.realm, sourceType: 'module',
      name: 'f3d-loader-resources.mjs', edges: new Set(), staticImports: new Set(), dynamicImports: new Set(), hostUses: new Set()};
    modules.set(key, record); state.helper = record; return record;
  }
  const digest = value => createHash('sha256').update(value).digest('hex');
  let inputBytes = 0, analyzedBytes = 0;
  const normalize = url => {
    try { return new URL(url).href; }
    catch { fail('RESOLUTION', 'Expected an absolute module URL', String(url)); }
  };
  function module(url, realm, sourceType = 'module') {
    url = normalize(url);
    if (nativeExternal(url)) return {external: url};
    if (remote(url)) {
      if (requireClosedRuntimeUrls)
        fail('DYNAMIC_RESOURCE', 'Uninspected remote worker code needs the original host route', url);
      uninspectedRealms.add(realm);
      return {external: url};
    }
    if (new URL(url).protocol !== 'file:') fail('RESOLUTION', 'Only local files and explicit http/https/data imports are supported', url);
    const key = JSON.stringify([realm, sourceType, url]);
    let record = modules.get(key);
    if (!record) {
      if (modules.size >= maxModules) fail('BUDGET', 'Worker module count exceeds maxModules', url);
      const extension = path.extname(fileURLToPath(url));
      if (worklet && !['.js', '.mjs'].includes(extension.toLowerCase()))
        fail('WORKLET_MIME', 'Relocated audio worklets require JavaScript module files', url);
      const nativeResource = sourceType === 'json' ||
        (sourceType === 'module' && extension.toLowerCase() === '.json');
      // Preserve MIME independently of the requested import type. Missing or
      // incompatible attributes must remain native errors in the worker.
      const name = sourceType === 'script' ? `c-${digest(url)}.js`
        : nativeResource ? `${sourceType === 'json' ? 'j' : 'm'}-${digest(url)}${extension}`
        : `m-${digest(url)}.mjs`;
      record = {key, url, realm, sourceType, nativeResource, name, edges: new Set(),
        staticImports: new Set(), dynamicImports: new Set(), hostUses: new Set()};
      modules.set(key, record); queue.push(record);
    }
    return record;
  }
  function worker(url, type) {
    url = target === 'node' ? nodeWorkerEntry(url) : normalize(url);
    const realm = realmKey(url, type);
    const record = module(url, realm, type === 'classic' ? 'script' : 'module');
    if (!record.external && !roots.has(realm)) {
      record.workerType = type;
      roots.set(realm, record);
    }
    return record;
  }
  function read(url) {
    let filename, stat, bytes;
    try {
      filename = fileURLToPath(url);
      if (inputs.has(filename)) return inputs.get(filename);
      stat = fs.statSync(filename);
      if (!stat.isFile()) fail('RESOURCE', 'Worker resources must be regular files', url);
      if (stat.size > maxBytes - inputBytes) fail('BUDGET', 'Worker inputs exceed maxBytes', url);
      bytes = fs.readFileSync(filename);
    } catch (cause) {
      if (cause instanceof ModuleWorkerBuildError) throw cause;
      fail('RESOURCE', cause.message, url);
    }
    inputBytes += bytes.length;
    if (inputBytes > maxBytes) fail('BUDGET', 'Worker inputs exceed maxBytes', url);
    inputs.set(filename, bytes);
    return bytes;
  }
  let selectorFailure = null;
  const importedStrings = createImportedStringResolver({
    readModule(url) {
      if (!url.startsWith('file:') || path.extname(fileURLToPath(url)).toLowerCase() === '.json') return null;
      try {
        const bytes = read(url);
        if (numericSettings !== null && numericRuntimeUrls.has(url)) return bytes.toString('utf8');
        const source = moduleSources.read(url, {sourceType: 'module', source: bytes}).code;
        assertUnbundledModule(url, moduleSources);
        return source;
      } catch (cause) {
        // A failed proof may retain source execution; exhausted worker budgets,
        // bad syntax and frontend failures must retain their original errors.
        selectorFailure ??= cause instanceof SyntaxError
          ? new ModuleWorkerBuildError('PARSE', cause.message, url) : cause;
        return null;
      }
    },
    resolveModule(specifier, referrer) {
      try { return resolveModule(specifier, referrer); }
      catch (cause) {
        selectorFailure ??= cause.code?.startsWith('F3D_DOCUMENT_') ? cause
          : new ModuleWorkerBuildError('RESOLUTION', cause.message, referrer);
        return null;
      }
    },
  });
  function asset(url) {
    url = normalize(url);
    if (remote(url)) return {external: url};
    if (new URL(url).protocol !== 'file:') fail('RESOURCE', 'Unsupported worker asset URL', url);
    const plain = new URL(url); plain.search = ''; plain.hash = '';
    let record = assets.get(plain.href);
    if (!record) {
      if (assets.size >= maxAssets) fail('BUDGET', 'Worker asset count exceeds maxAssets', url);
      const extension = path.extname(fileURLToPath(plain)).replace(/[^.a-zA-Z0-9_-]/g, '_').slice(0, 32);
      const source = read(plain.href), key = JSON.stringify(['asset', plain.href]);
      const signature = digest(JSON.stringify([key, digest(source)]));
      record = {key, url: plain.href, source, signature, edges: new Set(),
        fileName: `f3d-workers/assets/${signature}/resource${extension}`};
      assets.set(plain.href, record);
    }
    // References retain their suffix without cloning the mutable target record.
    return {asset: record, url};
  }
  function staticGet(options) {
    if (!options || (options.type === 'Literal' && options.value === null)) return true;
    if (options.type !== 'ObjectExpression' || options.properties.some(p => p.type !== 'Property' ||
        p.computed || p.kind !== 'init' || p.method || (p.key.name ?? p.key.value) === '__proto__')) return false;
    const methods = options.properties.filter(p => (p.key.name ?? p.key.value) === 'method');
    return methods.length === 0 || (methods.length === 1 && text(methods[0].value)?.toUpperCase() === 'GET');
  }
  function finishModule(record, source, edits) {
    record.original = source; record.edits = edits.sort((a, b) => b.start - a.start);
    // Hash symbolic links, not final output URLs, so mutually spawning workers
    // have a finite content address and SharedWorker URLs don't depend on who
    // happened to discover their graph first.
    const link = e => [e.target.external ?? e.target.key, e.suffix, e.fetch];
    record.signature = digest(JSON.stringify([record.key, source, record.edits.map(e =>
      [e.start, e.end, ...(e.choices ? [e.choices.map(choice => [choice.selector, ...link(choice)])] : link(e))])]));
  }
  const entry = worker(entryUrl, workerType);
  if (entry.external) fail('ENTRY', 'Worker graph entry must be a local file', entryUrl);
  for (let index = 0; index < queue.length; index++) {
    const record = queue[index], bytes = read(record.url);
    // Runtime modules are compiler inputs, not application frontend inputs. The
    // normal closure copies/hashes their exact bytes, sharing one instance per
    // realm and charging their complete size to the worker's existing budgets.
    const compilerOwned = numericSettings !== null && numericRuntimeUrls.has(record.url);
    let source = record.nativeResource ? null : compilerOwned ? bytes.toString('utf8')
      : moduleSources.read(record.url, {sourceType: record.sourceType, source: bytes}).code;
    if (!record.nativeResource && record.sourceType === 'module' && !compilerOwned) {
      try {
        assertUnbundledModule(record.url, moduleSources);
        if (numericSettings) {
          const result = specializeNumericModule(source, {...numericSettings,
            sourceName: record.url, runtimeModule: numericDispatchUrl});
          record.numericReport = {...result.report, inputSha256: digest(source)};
          source = result.code;
        }
      } catch (cause) {
        // These source checks parse before the relocation parser below. Keep
        // their syntax failures on the same attributed worker error contract.
        if (cause instanceof SyntaxError) fail('PARSE', cause.message, record.url);
        throw cause;
      }
    }
    analyzedBytes += source === null ? bytes.length : Buffer.byteLength(source);
    if (analyzedBytes > maxBytes) fail('BUDGET', 'Realm-expanded worker sources exceed maxBytes', record.url);
    if (record.nativeResource) {
      // JSON is a native module, not a JavaScript object-literal wrapper. Keep
      // bytes (including BOM, duplicate keys and invalid lazy input) untouched;
      // parsing, default-export identity and rejection timing belong to the host.
      record.source = bytes;
      record.signature = digest(JSON.stringify([record.key, digest(bytes)]));
      continue;
    }
    let ast = parse(source, record.url, record.sourceType);
    const root = roots.get(record.realm), state = loaderSupport ? loaderRealm(root) : null;
    const trustedLoader = state && isThreeLoaderWorkerSource(source, record.url, packageRootUrl);
    const resolveImported = importedStrings(record.url);
    const resolveImportedString = (...args) => {
      selectorFailure = null;
      const candidates = resolveImported(...args);
      if (selectorFailure) throw selectorFailure;
      return candidates;
    };
    if (state) {
      state.discovery.add(ast, {source, sourceType: record.sourceType, moduleUrl: record.url, packageRootUrl,
        resolveModule: specifier => resolveModule(specifier, record.url), resolveImportedString,
        ownsInstalledLoaders: id => id.endsWith('/build/three.core.js') && isThreeLoaderWorkerSource(read(id).toString('utf8'), id, packageRootUrl),
        workerLoaders: trustedLoader ? null : workerLoaders,
        onUnresolvedWorkerLoader: reason => state.issues.add(reason),
        onDefaultManagerExposure: () => state.issues.add('A worker default loading manager escapes'),
        onManagerConstructorExposure: () => state.issues.add('A worker loading manager constructor escapes')});
      if (!trustedLoader && ['Request', 'fetch', 'URL', 'Worker', 'globalThis', 'self'].some(name => changedGlobals(ast).has(name)))
        state.issues.add('A worker rebinds loader host functions');
      const hostEdits = threeLoaderResourceEdits(source, ast, record.url, packageRootUrl, {worker: true});
      if (hostEdits.length) {
        state.native = true;
        source = applyWorkerEdits(source, hostEdits.map(edit => ({start: edit.pos, end: edit.end ?? edit.pos, value: edit.text})), record.url);
        ast = parse(source, record.url, record.sourceType);
      }
    }
    const changed = changedGlobals(ast), edits = [];
    // Resource operands and executable dependencies share the same source
    // snapshot and bounded primitive-string proof. The importer's URL still
    // determines module-relative values; fetch/worker strings keep the realm.
    const classify = createDynamicImportClassifier(ast, resolveImportedString);
    record.changed = changed;
    function replace(choice, target, fetch = false) {
      const actual = target.asset ?? target;
      if (!actual.external) record.edges.add(actual);
      workerEdit(edits, choice, {target: actual, suffix: target.external ? '' : suffix(target.url), fetch});
    }
    function dependency(choice, declaration) {
      const value = choice.specifier ?? text(choice.argument), asUrl = choice.base === 'module';
      if (trustedLoader && value === LOADER_RESOURCES_IMPORT) {
        const helper = loaderHelper(state);
        record.staticImports.add(helper);
        record.edges.add(helper); workerEdit(edits, choice, {target: helper, suffix: '', fetch: false}); return;
      }
      let resolved;
      try {
        // Generated imports cannot be redirected by an application's package
        // resolver. The only private dependencies are this exact runtime pair.
        const runtimeUrl = numericSettings && (value === numericDispatchUrl ? value
          : compilerOwned ? new URL(value, record.url).href : null);
        resolved = runtimeUrl && numericRuntimeUrls.has(runtimeUrl) ? runtimeUrl
          : asUrl ? resolveDocumentUrl(value, record.url, documentRoot) : resolveModule(value, record.url);
      }
      catch (cause) {
        if (cause.code?.startsWith('F3D_DOCUMENT_')) throw cause;
        fail('RESOLUTION', cause.message, record.url);
      }
      if (typeof resolved !== 'string') fail('RESOLUTION', 'Worker resolver must return a URL synchronously', record.url);
      resolved = normalize(resolved);
      // Remote modules keep host-owned attribute handling and require no local
      // format decision, including runtime-computed options.
      const sourceType = remote(resolved) || nativeExternal(resolved) ? 'module' : importSourceType(declaration, record.url);
      const dependency = module(resolved, record.realm, sourceType);
      if (!dependency.external)
        (declaration.type === 'ImportExpression' ? record.dynamicImports : record.staticImports).add(dependency);
      replace(choice, dependency);
    }
    if (worklet) {
      // addModule() entries share a module map in the same audio global. Only
      // relocate static ESM; import() is a host error on a worklet. Preserve it.
      const reject = (code, message) => fail(code, message, record.url);
      for (const node of audioWorkletImports(ast, reject)) dependency({argument: node.source}, node);
      finishModule(record, source, edits);
      continue;
    }
    // A native Request may be consumed more than once. Its URL belongs to the
    // original construction, while the RequestInit and fetch overrides remain
    // host-owned. URL-object operands still use the module-relative path below.
    const requestAnalysis = target === 'browser'
      ? analyzeDocumentFetch(ast, {resolveImportedString, readWorkerModel: value => read(new URL(value, root.url).href)})
      : {requestSites: []};
    function classifyFetch(node) {
      const sidecar = requestAnalysis.workerUri?.(node);
      if (sidecar) uses('Response');
      return sidecar ?? classify(node);
    }
    const requestSites = new Map(requestAnalysis.requestSites.map(site => [site.node, site]));
    const requestConstructors = new Set([...requestSites.values()].filter(site => site.admitted).map(site => site.request));
    const rewrittenRequests = new Set();
    record.fetchMutations = new Set();
    if (requestAnalysis.hostMutated) record.fetchMutations.add('fetch');
    if (requestAnalysis.requestMutated) record.fetchMutations.add('Request');
    if (requestAnalysis.responseMutated) record.fetchMutations.add('Response');
    function uses(name, callee = null) {
      record.hostUses.add(name);
      if (callee?.type === 'MemberExpression') record.hostUses.add(callee.object.name);
    }
    function hostCall(callee, name) {
      // Relative fetch strings and importScripts have browser realm semantics.
      // Node owns their original behavior; file assets use explicit URL objects.
      if (target === 'node') return false;
      if (changed.has(name)) return false;
      return (callee.type === 'Identifier' && callee.name === name) ||
        (callee.type === 'MemberExpression' && !callee.computed && callee.property.name === name &&
          callee.object.type === 'Identifier' && ['globalThis', 'self'].includes(callee.object.name) && !changed.has(callee.object.name));
    }
    const nodeWorkers = target === 'node' ? nodeWorkerAnalysis(ast, {resolveModule, moduleUrl: record.url,
      resolveImportedString}) : null;
    if (nodeWorkers?.unresolved.length)
      fail('DYNAMIC_RESOURCE', 'A Node worker needs a bounded module-relative entry URL', record.url);
    const workers = nodeWorkers?.sites ?? sitesIn(ast, changed, {classic: true, relative: true,
      withConstructors: true, classify});
    const workerConstructors = new Set(workers.map(site => site.constructorNode));
    const workerURLs = new Set((nodeWorkers?.urls ?? workers.map(site => site.urlNode)).map(node => node.start));
    if ((requireClosedRuntimeUrls || state) && !compilerOwned && !trustedLoader) {
      // Unrecognized native URL consumers and escaped host functions can still
      // use relative URLs. Keep those workers at their original document route
      // rather than relocate only the calls this bounded transform recognizes.
      const consumers = new Set(['fetch', 'importScripts', 'Worker', 'SharedWorker', 'URL',
        'XMLHttpRequest', 'Request', 'WebSocket', 'EventSource', 'eval', 'Function']);
      const unclosed = message => {
        if (requireClosedRuntimeUrls) fail('DYNAMIC_RESOURCE', message, record.url);
        state.issues.add(message);
      };
      if ([...consumers, 'globalThis', 'self'].some(name => changed.has(name)))
        unclosed('Rebound worker URL consumers need the original host route');
      walk.fullAncestor(ast, (node, _state, ancestors) => {
        const parent = ancestors.at(-2);
        if (node.type === 'Identifier' && ['globalThis', 'self'].includes(node.name)) {
          if (parent?.type === 'UnaryExpression' && parent.operator === 'typeof') return;
          if (parent?.type !== 'MemberExpression' || parent.object !== node ||
              (parent.computed && text(parent.property) === null))
            unclosed('An escaped worker global needs the original host route');
        }
        const name = node.type === 'Identifier' ? node.name
          : node.type === 'MemberExpression' && node.object.type === 'Identifier' &&
            ['globalThis', 'self'].includes(node.object.name) ? node.computed ? text(node.property) : node.property.name : null;
        if (!consumers.has(name)) return;
        const direct = parent?.callee === node;
        if (['fetch', 'importScripts'].includes(name) && direct && parent.type === 'CallExpression' && hostCall(node, name)) return;
        if (name === 'Request' && direct && parent.type === 'NewExpression' && requestConstructors.has(parent) && hostCall(node, name)) return;
        if (['Worker', 'SharedWorker'].includes(name) && direct && parent.type === 'NewExpression' && workerConstructors.has(parent)) return;
        if (name === 'URL' && direct && parent.type === 'NewExpression' && urlOperand(parent)) return;
        unclosed(`The worker ${name} consumer needs the original host route`);
      });
    }
    const imports = new Map(), scriptImports = new Map(), fetchUrlArguments = new Map(), requestModuleArguments = new Set();
    // acorn-walk visits new URL before its enclosing import/call. Claim those
    // operands first so executable dependencies cannot also become raw assets.
    walk.simple(ast, {
      ImportExpression(node) {
        const choices = urlChoices(node.source, changed, true, [], 0, classify);
        if (!choices) fail('DYNAMIC_IMPORT', 'Use bounded string/URL import choices in a relocated worker', record.url);
        imports.set(node, choices);
        for (const choice of choices) if (choice.base === 'module') workerURLs.add(choice.urlNode.start);
      },
      CallExpression(node) {
        if (hostCall(node.callee, 'fetch')) {
          const request = requestSites.get(node);
          for (const choice of urlChoices(request?.argument ?? node.arguments[0], changed, true, [], 0, classify) ?? []) {
            if (choice.base !== 'module') continue;
            fetchUrlArguments.set(choice.argument, request ? request.admitted : staticGet(node.arguments[1]));
            if (request?.admitted) requestModuleArguments.add(choice.argument);
          }
        }
        if (!hostCall(node.callee, 'importScripts')) return;
        const choices = node.arguments.map(argument => urlChoices(argument, changed, true, [], 0, classify));
        if (root.workerType === 'classic' && choices.some(choice => !choice))
          fail('IMPORT_SCRIPTS', 'Classic worker imports require bounded string/URL script choices', record.url);
        scriptImports.set(node, choices);
        for (const choice of choices.flat()) if (choice?.base === 'module') workerURLs.add(choice.urlNode.start);
      },
    });
    for (const site of workers) {
      if (hostRootUrl(site.specifier, documentRoot)) continue;
      const url = resolveDocumentUrl(site.specifier, site.base === 'realm' ? root.url : record.url, documentRoot);
      if (new URL(url).protocol !== 'file:') continue;
      // Missing Node entries retain native asynchronous worker errors instead
      // of becoming raw assets or synchronous application-build failures.
      if (target === 'node' && !localFileExists(url)) continue;
      if (documentRoot && isRootRelativeDocumentUrl(site.specifier) && !localFileExists(url)) continue;
      const child = worker(url, site.workerType);
      record.edges.add(child);
      workerEdit(edits, site, {target: child, suffix: suffix(url), fetch: site.base === 'realm'});
      uses(site.kind); if (site.base === 'module') uses('URL');
    }
    walk.simple(ast, {
      ImportDeclaration: node => dependency({argument: node.source}, node),
      ExportNamedDeclaration: node => { if (node.source) dependency({argument: node.source}, node); },
      ExportAllDeclaration: node => dependency({argument: node.source}, node),
      ImportExpression(node) {
        for (const choice of imports.get(node)) {
          if (choice.base === 'module' && hostRootUrl(choice.specifier ?? text(choice.argument), documentRoot)) continue;
          dependency(choice, node);
          if (choice.base === 'module') uses('URL');
        }
      },
      CallExpression(node) {
        if (hostCall(node.callee, 'importScripts')) {
          // The native method throws in a module worker, including zero args.
          // Do not fetch a missing file or turn this into a successful import.
          if (root.workerType !== 'classic') return;
          for (const choices of scriptImports.get(node)) {
            for (const choice of choices) {
              const value = choice.specifier ?? text(choice.argument);
              if (hostRootUrl(value, documentRoot)) continue;
              const url = resolveDocumentUrl(value, choice.base === 'module' ? record.url : root.url, documentRoot);
              if (new URL(url).protocol !== 'file:') continue;
              replace(choice, module(url, record.realm, 'script'), choice.base === 'realm');
              uses('importScripts', node.callee);
              if (choice.base === 'module') uses('URL');
            }
          }
          return;
        }
        if (!hostCall(node.callee, 'fetch')) return;
        const request = requestSites.get(node);
        if (request && (!request.admitted || !hostCall(request.request.callee, 'Request')))
          fail('FETCH', `Worker Request ${request.reason} needs its original host route`, record.url);
        if (request && rewrittenRequests.has(request.argument)) return;
        const choices = urlChoices(request?.argument ?? node.arguments[0], changed, true, [], 0, classifyFetch);
        if (!choices) {
          // A document Worker string must retain its host route:
          // relocating an unknown relative request would change its base.
          if (requireClosedRuntimeUrls)
            fail('DYNAMIC_RESOURCE', 'A dynamic fetch URL needs the original worker host route', record.url);
          state?.issues.add('A dynamic fetch URL needs the original worker host route');
          return;
        }
        if (request) {
          rewrittenRequests.add(request.argument);
          uses('Request', request.request.callee); uses('fetch', node.callee);
        }
        const get = request ? request.admitted : staticGet(node.arguments[1]);
        for (const choice of choices) {
          // Module-relative URL operands are closed by the URL-asset visit.
          if (choice.base === 'module') continue;
          const value = choice.specifier ?? text(choice.argument);
          if (hostRootUrl(value, documentRoot) || URL.canParse(value)) continue;
          const rooted = documentRoot && isRootRelativeDocumentUrl(value);
          if (!rooted && !get)
            fail('FETCH', 'Relative worker resource fetches require a statically known GET request', record.url);
          const url = resolveDocumentUrl(value, root.url, documentRoot);
          // Root paths keep the same origin when a worker moves. A live API
          // request or absent static file can therefore retain its native URL.
          if (rooted &&
              (!get || !localFileExists(url))) continue;
          // fetch()/importScripts() use the worker entry, NOT an imported script.
          replace(choice, asset(url), true);
          if (request) record.requestRelocated = true;
          uses('fetch', node.callee);
        }
      },
      NewExpression(node) {
        if (requireClosedRuntimeUrls && !workerConstructors.has(node) &&
            ['Worker', 'SharedWorker'].some(kind => hostCall(node.callee, kind)))
          fail('DYNAMIC_RESOURCE', 'A dynamic worker URL/options needs the original worker host route', record.url);
        if (changed.has('URL') || workerURLs.has(node.start)) return;
        const operand = urlOperand(node), candidates = workerStringChoices(operand, classify);
        if (operand && !candidates && requireClosedRuntimeUrls)
          fail('DYNAMIC_RESOURCE', 'A dynamic module asset URL needs the original worker host route', record.url);
        if (!candidates) return;
        for (const choice of candidates) {
          const value = choice.specifier;
          if (hostRootUrl(value, documentRoot)) continue;
          const url = resolveDocumentUrl(value, record.url, documentRoot);
          if (new URL(url).protocol !== 'file:') continue;
          if (documentRoot && isRootRelativeDocumentUrl(value) && fetchUrlArguments.has(choice.argument) &&
              (!fetchUrlArguments.get(choice.argument) || !localFileExists(url))) continue;
          replace(choice, asset(url)); uses('URL');
          if (requestModuleArguments.has(choice.argument)) record.requestRelocated = true;
        }
      },
    });
    finishModule(record, source, edits);
  }
  for (const state of loaderRealms.values()) {
    if (!state.native) continue;
    const entries = new Map(), rootDirectory = documentRoot ?? path.dirname(fileURLToPath(documentUrl ?? state.root.url));
    const logicalRoot = pathToFileURL(rootDirectory + path.sep).href;
    const virtualRoot = 'https://f3d-worker.invalid/';
    const virtualBase = new URL(state.root.url.slice(logicalRoot.length), virtualRoot).href;
    if (!state.root.url.startsWith(logicalRoot)) state.issues.add('A worker entry is outside its declared resource root');
    for (const {requests} of state.discovery.entries()) {
      for (const request of requests) if ((!documentRoot && request.url.startsWith('/')) ||
          /^[a-z][a-z0-9+.-]*:/i.test(request.url) && !/^(?:data|blob):/i.test(request.url))
        state.issues.add(`Worker loader resource needs its original host route: ${request.url}`);
      collectThreeLoaderAssets(requests, {
      documentUrl: state.root.url, documentRoot: rootDirectory,
      readResource: (_filename, url) => read(url),
      onUnresolvedResource: url => state.issues.add(`Unclosed worker loader resource ${JSON.stringify(url)}`),
      onResource(_name, url) {
        const reference = asset(url), logical = new URL(url.slice(logicalRoot.length), virtualRoot).href;
        entries.set(logical, reference);
      },
      fail: (code, message) => fail(code, message, state.root.url),
      });
    }
    if (state.issues.size) {
      if (requireClosedRuntimeUrls) fail('DYNAMIC_RESOURCE', [...state.issues][0], state.root.url);
      // Open module-worker profiles retain their existing host route. Do not
      // partially install a finite map in a realm whose loader aliases escape.
      return buildWorkerGraph(entryUrl, {workerType, resolveModule, maxModules, maxAssets, maxBytes,
        requireClosedRuntimeUrls, documentRoot, _moduleSources: moduleSources, specializeNumeric,
        target, packageRootUrl, documentUrl, _disableWorkerLoaders: true});
    }
    const helper = loaderHelper(state), source = createThreeWorkerLoaderResourceModule(
      [...entries].map(([logical, reference]) => [logical, reference.url]), virtualBase);
    const ast = parse(source, helper.url), edits = [];
    walk.simple(ast, {NewExpression(node) {
      const operand = urlOperand(node);
      if (!operand) return;
      const reference = asset(text(operand)); helper.edges.add(reference.asset);
      workerEdit(edits, {argument: operand}, {target: reference.asset, suffix: suffix(reference.url), fetch: false});
    }});
    finishModule(helper, source, edits);
  }
  // Classic scripts share a global lexical/var environment. Conservatively reject
  // cross-script host-name rebinding rather than relocate a custom loader's args.
  // Module-local bindings do not enter this shared environment.
  const classicChanges = new Map();
  for (const record of modules.values()) {
    if (record.sourceType !== 'script') continue;
    if (!classicChanges.has(record.realm)) classicChanges.set(record.realm, new Set());
    for (const name of record.changed) classicChanges.get(record.realm).add(name);
  }
  for (const record of modules.values()) {
    const changes = classicChanges.get(record.realm);
    for (const name of record.hostUses) if (changes?.has(name))
      fail('BINDING', `Classic worker scripts rebind the host name ${name}`, record.url);
  }
  // ESM declarations are local, but writes to the worker's native fetch,
  // Request or RequestInit dictionary prototype affect every module in that
  // realm, including a request constructed before an imported helper runs.
  const fetchChanges = new Map();
  for (const record of modules.values()) {
    if (!fetchChanges.has(record.realm)) fetchChanges.set(record.realm, new Set());
    for (const name of record.fetchMutations ?? []) fetchChanges.get(record.realm).add(name);
  }
  for (const record of modules.values()) for (const name of record.hostUses)
    if (fetchChanges.get(record.realm)?.has(name))
      fail('BINDING', `Worker modules replace native ${name}; keep the original host route`, record.url);
  for (const record of modules.values()) if (uninspectedRealms.has(record.realm)) {
    if (record.requestRelocated)
      fail('DYNAMIC_RESOURCE', 'Uninspected worker modules can replace Request/fetch; keep the original host route', record.url);
    if (record.hostUses.has('Response'))
      fail('DYNAMIC_RESOURCE', 'Uninspected worker modules can replace Response.json', record.url);
  }
  let visits = 0;
  const maxVisits = Math.min(Number.MAX_SAFE_INTEGER, 16 * (maxModules + maxAssets));
  const directories = new Map();
  for (const [url, root] of roots) {
    const reached = new Set(), pending = [root];
    for (let i = 0; i < pending.length; i++) {
      const record = pending[i];
      if (reached.has(record)) continue;
      if (++visits > maxVisits) fail('BUDGET', 'Nested worker closure analysis exceeds its work budget', url);
      reached.add(record);
      for (const next of record.edges) if (!reached.has(next)) pending.push(next);
    }
    const hash = createHash('sha256').update('f3d-worker-realms-v2\0').update(url);
    for (const record of [...reached].sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0))
      hash.update(record.signature);
    // A shared DSP dependency must have the same module URL across all
    // addModule calls in a context, even when the entry graphs differ.
    directories.set(url, worklet ? 'f3d-audio-worklets' : `f3d-workers/${hash.digest('hex')}`);
  }
  for (const record of modules.values()) record.fileName = `${directories.get(record.realm)}/${record.name}`;
  let outputBytes = [...assets.values()].reduce((n, record) => n + record.source.length, 0);
  for (const record of modules.values()) {
    if (record.nativeResource) {
      outputBytes += record.source.length;
      if (outputBytes > maxBytes) fail('BUDGET', 'Relocated worker output exceeds maxBytes', entryUrl);
      continue;
    }
    const replacements = workerReplacements(record.edits, edit => {
      let value = edit.target.external;
      if (value === undefined) {
        const from = edit.fetch ? roots.get(record.realm).fileName : record.fileName;
        const relative = path.posix.relative(path.posix.dirname(from), edit.target.fileName);
        value = (relative.startsWith('.') ? relative : './' + relative) + edit.suffix;
      }
      return JSON.stringify(value);
    });
    const bytes = replacements.reduce((total, edit) => total + Buffer.byteLength(edit.value) -
      Buffer.byteLength(record.original.slice(edit.start, edit.end)), Buffer.byteLength(record.original));
    outputBytes += bytes;
    if (outputBytes > maxBytes) fail('BUDGET', 'Relocated worker output exceeds maxBytes', entryUrl);
    record.source = applyWorkerEdits(record.original, replacements, record.url);
  }
  const files = [...modules.values(), ...assets.values()].map(record => ({
    type: 'asset', fileName: record.fileName, source: record.source,
  }));
  return {entryFile: entry.fileName, files, moduleCount: modules.size, assetCount: assets.size, outputBytes,
    moduleFiles: [...modules.values()].map(record => ({fileName: record.fileName, realm: record.realm,
      sourceType: record.sourceType, nativeResource: Boolean(record.nativeResource),
      staticImports: [...record.staticImports].map(dependency => dependency.fileName),
      dynamicImports: [...record.dynamicImports].map(dependency => dependency.fileName)})),
    ...(numericSettings ? {numericUnits: [...modules.values()].filter(record => record.numericReport).map(record => ({
      key: record.key, realm: record.realm, fileName: record.fileName,
      ...record.numericReport, coordinateSpace: 'normalized-worker-module-before-specialization-and-relocation',
    }))} : {}),
    watchFiles: [...inputs.keys()], entries: [...roots.values()].map(root => ({url: root.url, workerType: root.workerType, fileName: root.fileName}))};
}

/** Coalesce only fixed-entry synchronous worker cycles. Rollup owns lexical
 * binding rewrites; native module facades still own lazy namespaces and linking.
 * This runs after resource relocation, so every module in a realm already uses
 * one output directory and its original module/worker URL bases are resolved.
 */
export async function prepareStandaloneWorkerGraph(graph, {maxBytes = 64 * 1024 * 1024, maxModules = 4096} = {}) {
  const files = new Map(graph.files.map(file => [file.fileName, file]));
  let moduleCount = graph.moduleCount;
  for (const entry of graph.entries) {
    if (entry.workerType !== 'module') continue;
    const realm = graph.moduleFiles.filter(record => record.realm === realmKey(entry.url, 'module'));
    const modules = new Map(realm.filter(record => !record.nativeResource).map(record => [record.fileName, record]));
    const reject = message => fail('STANDALONE_CYCLE', message, entry.url);
    const indexes = new Map(), lows = new Map(), active = new Set(), stack = [], cycles = [];
    let serial = 0;
    function visit(id, depth = 0) {
      if (depth > 512) reject('Worker cycle analysis exceeds its depth bound');
      indexes.set(id, serial); lows.set(id, serial++); stack.push(id); active.add(id);
      for (const child of modules.get(id).staticImports) {
        if (!modules.has(child)) continue;
        if (!indexes.has(child)) { visit(child, depth + 1); lows.set(id, Math.min(lows.get(id), lows.get(child))); }
        else if (active.has(child)) lows.set(id, Math.min(lows.get(id), indexes.get(child)));
      }
      if (lows.get(id) !== indexes.get(id)) return;
      const component = [];
      for (;;) { const child = stack.pop(); active.delete(child); component.push(child); if (child === id) break; }
      if (component.length > 1 || modules.get(id).staticImports.includes(id)) cycles.push(component);
    }
    for (const id of modules.keys()) if (!indexes.has(id)) visit(id);
    if (!cycles.length) continue;
    const order = [], visited = new Set();
    function evaluate(id, depth = 0) {
      if (!modules.has(id) || visited.has(id)) return;
      if (depth > 512) reject('Worker evaluation order exceeds its depth bound');
      visited.add(id);
      for (const child of modules.get(id).staticImports) evaluate(child, depth + 1);
      order.push(id);
    }
    evaluate(entry.fileName);
    const positions = new Map(order.map((id, index) => [id, index])), chunks = new Map();
    for (const component of cycles) {
      if (component.some(id => !visited.has(id))) reject('Lazy-only cycles need their original native module graph');
      const offsets = component.map(id => positions.get(id));
      if (Math.max(...offsets) - Math.min(...offsets) + 1 !== component.length)
        reject('Interleaved cycle initialization needs its original native module graph');
      const name = `cycle-${createHash('sha256').update(component.slice().sort().join('\0')).digest('hex').slice(0, 16)}`;
      for (const id of component) chunks.set(id, name);
    }
    for (const record of modules.values())
      if (record.dynamicImports.some(id => chunks.has(id))) reject('Dynamic imports into a coalesced cycle require native module namespaces');
    const callableNames = new Map(), declarations = new Map(), imports = [];
    const names = (node, result = []) => {
      if (!node) return result;
      if (node.type === 'Identifier') result.push(node.name);
      else if (node.type === 'RestElement') names(node.argument, result);
      else if (node.type === 'AssignmentPattern') names(node.left, result);
      else if (node.type === 'ArrayPattern') node.elements.forEach(value => names(value, result));
      else if (node.type === 'ObjectPattern') node.properties.forEach(value => names(value.argument ?? value.value, result));
      return result;
    };
    const asts = new Map(), exported = new Map(), importedBindings = new Map();
    const localModule = (from, specifier) => path.posix.normalize(path.posix.join(path.posix.dirname(from), specifier.split(/[?#]/)[0]));
    for (const record of modules.values()) {
      const source = String(files.get(record.fileName).source), ast = parse(source, record.fileName);
      asts.set(record.fileName, ast);
      const chunk = chunks.get(record.fileName), exports = new Map(); exported.set(record.fileName, exports);
      const moduleImports = new Map(); importedBindings.set(record.fileName, moduleImports);
      walk.recursive(ast, null, {
        FunctionDeclaration() {}, FunctionExpression() {}, ArrowFunctionExpression() {},
        AwaitExpression() { reject('Top-level await must keep its native asynchronous module graph'); },
        ForOfStatement(node, state, next) {
          if (node.await) reject('Top-level for-await must keep its native asynchronous module graph');
          walk.base.ForOfStatement(node, state, next);
        },
      });
      walk.fullAncestor(ast, (node, _state, parents) => {
        if (node.type === 'ImportNamespaceSpecifier' || node.type === 'ExportAllDeclaration' && node.exported)
          reject('Module namespace reflection needs its original native module graph');
        if (node.type === 'CallExpression' && node.callee.type === 'Identifier' && node.callee.name === 'eval')
          reject('Direct eval needs its original module lexical environment');
        if (node.type !== 'MetaProperty') return;
        const member = parents.at(-2), constructor = parents.at(-3);
        if (!metaUrl(member) || !urlOperand(constructor) || constructor.arguments[1] !== member)
          reject('Observable import.meta must keep its original module URL');
      });
      for (const statement of ast.body) {
        const declaration = statement.declaration ?? statement;
        if (statement.type === 'ImportDeclaration') for (const specifier of statement.specifiers) {
          const value = {record, chunk, name: specifier.local.name, target: localModule(record.fileName, statement.source.value),
            imported: specifier.type === 'ImportDefaultSpecifier' ? 'default' : specifier.imported?.name ?? specifier.imported?.value};
          moduleImports.set(value.name, value);
          if (chunk) imports.push(value);
        }
        if (statement.type === 'ExportNamedDeclaration' && statement.source)
          for (const specifier of statement.specifiers) exports.set(specifier.exported.name ?? specifier.exported.value,
            {target: localModule(record.fileName, statement.source.value), imported: specifier.local.name ?? specifier.local.value});
        if (statement.type === 'ExportNamedDeclaration' && !statement.source) {
          for (const specifier of statement.specifiers) exports.set(specifier.exported.name ?? specifier.exported.value, specifier.local.name);
          if (statement.declaration) for (const name of declaration.type === 'VariableDeclaration'
            ? declaration.declarations.flatMap(value => names(value.id)) : names(declaration.id)) exports.set(name, name);
        }
        if (statement.type === 'ExportDefaultDeclaration') {
          if (declaration.type === 'Identifier') exports.set('default', declaration.name);
          else if (declaration.id) exports.set('default', declaration.id.name);
          else if (/Function|Class/.test(declaration.type)) reject('Anonymous default callable exports require native name inference');
        }
        if (!chunk) continue;
        const values = declaration.type === 'VariableDeclaration' ? declaration.declarations
          : /^(Function|Class)Declaration$/.test(declaration.type) ? [declaration] : [];
        for (const value of values) for (const name of names(value.id)) {
          const key = `${chunk}\0${name}`, owner = `${record.fileName}\0${name}`;
          if (!declarations.has(key)) declarations.set(key, new Set());
          declarations.get(key).add(owner);
          if (/^(Function|Class)Declaration$/.test(value.type) || /Function|Class/.test(value.init?.type ?? ''))
            callableNames.set(key, owner);
        }
      }
    }
    // Import aliases of a cycle's own live binding are not independent local
    // declarations. Distinct callable names, however, cannot be deconflicted
    // without changing the observable Function.name/Class.name.
    function exportOwner(target, name) {
      const seen = new Set();
      for (let depth = 0; depth < 64; depth++) {
        const key = `${target}\0${name}`;
        if (seen.has(key)) return null;
        seen.add(key);
        const value = exported.get(target)?.get(name);
        if (typeof value === 'string') {
          const imported = importedBindings.get(target)?.get(value);
          if (!imported) return `${target}\0${value}`;
          target = imported.target; name = imported.imported;
        } else if (value) { target = value.target; name = value.imported; }
        else return null;
      }
      return null;
    }
    for (const value of imports) {
      const key = `${value.chunk}\0${value.name}`;
      if (!callableNames.has(key)) continue;
      const owner = exportOwner(value.target, value.imported);
      if (owner !== callableNames.get(key)) reject('Callable import-name collisions need their original module scope');
    }
    for (const [key] of callableNames) if (declarations.get(key).size !== 1)
      reject('Callable declaration-name collisions need their original module scope');
    const scopeCache = new WeakMap();
    for (const [id, ast] of asts) if (chunks.has(id)) walk.fullAncestor(ast, (node, _state, parents) => {
      if (node.type === 'Identifier' && callableNames.has(`${chunks.get(id)}\0${node.name}`) &&
          !isIdentifierShadowedAtAncestors(node.name, parents, scopeCache))
        reject('Callable names colliding with free globals need their original module scope');
    });
    const directory = path.posix.dirname(entry.fileName), native = new Set(realm.filter(record => record.nativeResource).map(record => record.fileName));
    // Rollup sorts multiple entry IDs lexically before choosing cycle execution
    // order. The real worker must be first regardless of content-addressed file
    // names; facade names remain the original emitted module filenames.
    const rootId = '\0f3d-worker-entry', originalId = id => id === rootId ? entry.fileName : id;
    const rollupId = id => id === entry.fileName ? rootId : id;
    const {rollup} = await import('rollup');
    let bundle;
    try {
      bundle = await rollup({input: Object.fromEntries([...modules.keys()].map(id => [id, rollupId(id)])),
        treeshake: false, preserveEntrySignatures: 'strict',
        plugins: [{name: 'f3d-standalone-worker-cycle',
          resolveId(specifier, importer) {
            if (!importer && (specifier === rootId || modules.has(specifier))) return specifier;
            const id = path.posix.normalize(path.posix.join(path.posix.dirname(originalId(importer)), specifier.split(/[?#]/)[0]));
            if (modules.has(id)) return rollupId(id);
            if (native.has(id)) return {id: specifier, external: true};
            reject(`Unclosed worker module ${JSON.stringify(specifier)}`);
          },
          // Keep import() native, including repeated namespace identity and
          // options. Strict entry facades exist even for otherwise unused lazies.
          resolveDynamicImport(specifier) { return typeof specifier === 'string' ? {id: specifier, external: true} : null; },
          load(id) { return String(files.get(originalId(id)).source); },
        }],
        onwarn(warning) { if (warning.code !== 'CIRCULAR_DEPENDENCY') reject(warning.message); },
      });
      const {output} = await bundle.generate({format: 'es', entryFileNames: '[name]',
        chunkFileNames: `${directory}/[name]-[hash].mjs`, manualChunks: id => chunks.get(originalId(id)),
        onlyExplicitManualChunks: true, hoistTransitiveImports: false, minifyInternalExports: false,
        generatedCode: {constBindings: true}, importAttributesKey: 'with'});
      for (const item of output) {
        if (item.type !== 'chunk') reject('Unexpected worker bundle resource');
        if (!files.has(item.fileName) && ++moduleCount > maxModules) fail('BUDGET', 'Prepared worker modules exceed maxModules', entry.url);
        files.set(item.fileName, {type: 'asset', fileName: item.fileName, source: item.code});
      }
    } finally { await bundle?.close(); }
  }
  const outputBytes = [...files.values()].reduce((size, file) => size + Buffer.byteLength(file.source), 0);
  if (outputBytes > maxBytes) fail('BUDGET', 'Prepared worker output exceeds maxBytes', graph.entryFile);
  return {...graph, files: [...files.values()], moduleCount, outputBytes};
}

/** Build-time counts, never a claim about executed native calls or speedup. */
export function workerNumericReport(units) {
  const records = [...units.values()].sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  return {scope: 'native-worker-esm-with-guarded-numeric-wasm', accelerated: false,
    compiledKernels: records.reduce((sum, record) => sum + record.compiledKernels, 0),
    rewrittenCalls: records.reduce((sum, record) => sum + record.rewrittenCalls, 0),
    registeredKernels: records.reduce((sum, record) => sum + (record.registeredKernels ?? 0), 0),
    compiledLoopIslands: records.reduce((sum, record) => sum + (record.loopIslands?.compiledKernels ?? 0), 0),
    units: records};
}

/** Run before the ordinary URL-asset transform in bundleWithRollup. */
export function moduleWorkerRollupPlugin(options = {}) {
  const ownsModuleSources = options._moduleSources == null;
  options = {...options, documentRoot: normalizeDocumentRoot(options.documentRoot), _moduleSources: moduleSourcesFor(options)};
  const emitted = new Map(), references = new Map(), filesByName = new Map();
  const closedRealmEntries = new Set();
  const standaloneGraphs = [];
  let standaloneFiles = null;
  let totalBytes = 0, totalModules = 0, totalAssets = 0;
  const maxBytes = options.maxBytes ?? 64 * 1024 * 1024;
  const maxModules = options.maxModules ?? 4096, maxAssets = options.maxAssets ?? 4096;
  const numericUnits = options._workerNumericUnits ?? new Map();
  const ownedNumericUnits = new Map();
  const selectorInputs = new Set();
  let importedStrings = null, selectorFailure = null;
  async function prepareStandalone() {
    if (!options.prepareStandaloneWorkers) return [];
    return standaloneFiles ??= (async () => {
      const files = new Map();
      let bytes = totalBytes, count = totalModules;
      for (const graph of standaloneGraphs) {
        const prepared = await prepareStandaloneWorkerGraph(graph, {maxBytes, maxModules});
        bytes += prepared.outputBytes - graph.outputBytes; count += prepared.moduleCount - graph.moduleCount;
        if (bytes > maxBytes || count > maxModules) fail('BUDGET', 'Prepared workers exceed the shared build budget');
        for (const file of prepared.files) {
          const previous = files.get(file.fileName);
          if (previous && !Buffer.from(previous.source).equals(Buffer.from(file.source)))
            fail('STANDALONE_CYCLE', 'Prepared worker realms disagree on shared output');
          files.set(file.fileName, file);
        }
      }
      return [...files.values()];
    })();
  }
  function sourceStrings() {
    return importedStrings ??= createImportedStringResolver({
      readModule(url) {
        if (!url.startsWith('file:') || path.extname(fileURLToPath(url)).toLowerCase() === '.json') return null;
        selectorInputs.add(fileURLToPath(url));
        try {
          return commonjsFormat(url, options._moduleSources) === 'module'
            ? options._moduleSources.read(url).code : null;
        } catch (error) { selectorFailure ??= error; return null; }
      },
      resolveModule(specifier, from) {
        try {
          // A constructor is analyzed in its source realm. Document import
          // maps can select configuration modules, but never worker imports.
          const resolve = options.resolveSourceModule;
          return resolve ? resolve(specifier, from) : resolveModuleSpecifier(specifier, from, {}, {
            target: options.target, documentRoot: options.documentRoot, _moduleSources: options._moduleSources,
          });
        } catch (error) { selectorFailure ??= error; return null; }
      },
    });
  }
  return {
    name: 'f3d-module-workers',
    api: {getNumericReport: () => workerNumericReport(numericUnits), prepareStandalone},
    buildStart() {
      emitted.clear(); references.clear(); filesByName.clear(); closedRealmEntries.clear();
      standaloneGraphs.length = 0; standaloneFiles = null;
      totalBytes = totalModules = totalAssets = 0;
      importedStrings = null; selectorFailure = null; selectorInputs.clear();
      // Watch rebuilds must re-read edited inputs, while every realm within a
      // build shares one frontend result. An externally supplied snapshot is
      // owned by the application build and may already contain another pass.
      if (ownsModuleSources)
        options._moduleSources = moduleSourcesFor({transformModule: options.transformModule, target: options.target});
      // A build may share the collector with its classic-document pass. Clear
      // only this plugin's previous records, never another pass's fresh units.
      for (const [key, unit] of ownedNumericUnits)
        if (numericUnits.get(key) === unit) numericUnits.delete(key);
      ownedNumericUnits.clear();
    },
    resolveFileUrl({referenceId, relativePath}) {
      if (!references.has(referenceId)) return null;
      const relative = relativePath.startsWith('.') ? relativePath : './' + relativePath;
      return JSON.stringify(relative + references.get(referenceId).suffix);
    },
    async generateBundle(_outputOptions, output) {
      for (const file of await prepareStandalone()) {
        if (output[file.fileName]?.type === 'asset') output[file.fileName].source = file.source;
        else this.emitFile(file);
      }
    },
    transform(code, id) {
      const nodeTarget = options.target === 'node';
      if (nodeTarget ? !code.includes('worker_threads') : !code.includes('Worker') && !code.includes('audioWorklet')) return null;
      const base = id.startsWith('file:') ? id : path.isAbsolute(id) ? pathToFileURL(id).href : null;
      const resolveImported = base ? sourceStrings()(base) : null;
      const resolveImportedString = resolveImported && ((...args) => {
        selectorFailure = null;
        const candidates = resolveImported(...args);
        if (selectorFailure) throw selectorFailure;
        return candidates;
      });
      const nodeWorkers = nodeTarget ? nodeWorkerAnalysis(code, {resolveModule: options.resolveModule, moduleUrl: base,
        resolveImportedString}) : null;
      if (nodeWorkers?.unresolved.length)
        fail('DYNAMIC_RESOURCE', 'A Node worker needs a bounded module-relative entry URL', id);
      const sites = nodeWorkers?.sites ?? findWorkerSites(code, {sourceType: options.sourceType ?? 'module',
        relative: Boolean(options.documentUrl), unavailableGlobals: options.unavailableGlobals, resolveImportedString});
      for (const filename of selectorInputs) this.addWatchFile?.(filename);
      if (!sites.length) return null;
      if (!base) fail('ENTRY', 'A module worker URL needs a local source module', id);
      const edits = [];
      for (const site of sites) {
        // Origin-root workers need an explicit local root. Protocol-relative
        // workers always retain their original host route.
        if (hostRootUrl(site.specifier, options.documentRoot)) continue;
        const sourceBase = site.base === 'realm' ? options.documentBaseUrl ?? options.documentUrl : base;
        let url = resolveDocumentUrl(site.specifier, sourceBase, options.documentRoot);
        if (new URL(url).protocol !== 'file:') continue;
        if (nodeTarget) {
          if (!localFileExists(url)) continue;
          url = nodeWorkerEntry(url);
        }
        const rooted = options.documentRoot && isRootRelativeDocumentUrl(site.specifier);
        if (rooted && !localFileExists(url)) continue;
        const optionalHostRoute = site.base === 'realm' || rooted;
        const key = realmKey(url, site.workerType);
        let referenceId = emitted.get(key);
        if (referenceId && optionalHostRoute && !closedRealmEntries.has(key)) {
          // An earlier import.meta URL site may have used the existing open
          // network profile. That is not proof for relocating a document string.
          try {
            const graph = buildWorkerGraph(url, {...options, workerType: site.workerType, requireClosedRuntimeUrls: true});
            for (const entry of graph.entries) closedRealmEntries.add(realmKey(entry.url, entry.workerType));
          } catch (error) {
            if (error instanceof ModuleWorkerBuildError) continue;
            throw error;
          }
        }
        if (!referenceId) {
          let graph;
          try {
            graph = buildWorkerGraph(url, {...options, workerType: site.workerType,
              requireClosedRuntimeUrls: optionalHostRoute});
          } catch (error) {
            // A document-relative or origin-root URL may name a server-provided worker or
            // an open runtime graph. Preserve its native request/error behavior
            // when local closure cannot be established, without partial output.
            if (optionalHostRoute && error instanceof ModuleWorkerBuildError) continue;
            throw error;
          }
          if (graph.outputBytes > maxBytes - totalBytes || graph.moduleCount > maxModules - totalModules || graph.assetCount > maxAssets - totalAssets) {
            if (optionalHostRoute) continue;
            fail('BUDGET', 'Module worker graphs exceed the shared build budget', url);
          }
          for (const filename of graph.watchFiles) this.addWatchFile?.(filename);
          if (options.prepareStandaloneWorkers) { standaloneGraphs.push(graph); standaloneFiles = null; }
          for (const file of graph.files) {
            let ref = filesByName.get(file.fileName);
            if (!ref) { ref = this.emitFile(file); filesByName.set(file.fileName, ref); }
          }
          for (const unit of graph.numericUnits ?? []) {
            numericUnits.set(unit.key, unit); ownedNumericUnits.set(unit.key, unit);
          }
          for (const entry of graph.entries) {
            const ref = filesByName.get(entry.fileName);
            emitted.set(realmKey(entry.url, entry.workerType), ref);
            if (optionalHostRoute) closedRealmEntries.add(realmKey(entry.url, entry.workerType));
            references.set(ref, {suffix: suffix(entry.url), fileName: entry.fileName});
          }
          referenceId = emitted.get(key);
          totalBytes += graph.outputBytes; totalModules += graph.moduleCount; totalAssets += graph.assetCount;
        }
        let replacement = `import.meta.ROLLUP_FILE_URL_${referenceId}`;
        if (site.base === 'realm') {
          const target = references.get(referenceId);
          // A direct Worker string uses document.baseURI, even when its call is
          // in a nested module or a lazy chunk. Keep it a string so a shadowed
          // URL constructor cannot change previously valid source behavior.
          const documentDir = options.documentRoot ?? path.dirname(fileURLToPath(options.documentUrl));
          const baseDir = fileURLToPath(new URL('.', sourceBase));
          const relative = path.relative(baseDir, path.join(documentDir, target.fileName)).split(path.sep).join('/');
          replacement = JSON.stringify((relative.startsWith('.') ? relative : './' + relative) + target.suffix);
        }
        workerEdit(edits, site, {text: replacement});
      }
      if (!edits.length) return null;
      return {code: applyWorkerEdits(code, workerReplacements(edits, edit => edit.text), id), map: null};
    },
  };
}
