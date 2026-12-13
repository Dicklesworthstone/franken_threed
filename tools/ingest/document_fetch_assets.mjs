/** Finite document GET resources. Native fetch, RequestInit and response bodies
 * remain host-owned; discovery never executes selectors or fetches the network.
 */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {createDynamicImportClassifier, isIdentifierShadowedAtAncestors} from './ast_analyzer.mjs';
import {isRootRelativeDocumentUrl, normalizeDocumentRoot, resolveDocumentUrl} from './document_urls.mjs';

const hosts = new Set(['globalThis', 'self', 'window']);
const tail = node => {
  for (let depth = 0; node?.type === 'SequenceExpression'; depth++) {
    if (depth >= 64) return node;
    node = node.expressions.at(-1);
  }
  return node;
};
const literal = node => node?.type === 'Literal' && typeof node.value === 'string' ? node.value : null;
const property = node => node.computed ? literal(node.property) : node.property.name;
export const isRelativeDocumentFetchUrl = value => Boolean(value.trim()) &&
  !/^(?:[a-z][\w+.-]*:|[\/\\#])/i.test(value.trim());
export const isLocalDocumentFetchUrl = (value, {documentRoot = null} = {}) =>
  isRelativeDocumentFetchUrl(value) || Boolean(documentRoot && isRootRelativeDocumentUrl(value));

export function analyzeDocumentFetch(source, {sourceType = 'module', resolveImportedString = null, readWorkerModel = null} = {}) {
  const ast = typeof source === 'string' ? acorn.parse(source, {ecmaVersion: 'latest', sourceType}) : source;
  const ancestors = new WeakMap(), cache = new WeakMap(), classify = createDynamicImportClassifier(ast, resolveImportedString);
  walk.fullAncestor(ast, (node, _state, parents) => ancestors.set(node, parents.slice()));
  const bound = (node, name) => isIdentifierShadowedAtAncestors(name, ancestors.get(node) ?? [ast, node], cache);
  const host = node => node?.type === 'Identifier' && hosts.has(node.name) && !bound(node, node.name);
  const native = (node, name) => node?.type === 'Identifier' && node.name === name && !bound(node, name) ||
    node?.type === 'MemberExpression' && host(node.object) && property(node) === name;
  // Const Request/URL ownership and conservative native-mutator aliases share the
  // same lexical lookup. Mutable bindings are followed only to find possible
  // host writes; they never establish private ownership.
  const scopes = new WeakMap(), bindings = [], origins = new Map(), owners = new Map();
  const lexical = new Set(['Program', 'BlockStatement', 'StaticBlock', 'SwitchStatement',
    'ForStatement', 'ForInStatement', 'ForOfStatement']);
  let directEval = false;
  walk.simple(ast, {
    VariableDeclaration(node) {
      const parents = ancestors.get(node), scope = parents.slice(0, -1).findLast(parent => lexical.has(parent.type));
      if (!scope) return;
      if (!scopes.has(scope)) scopes.set(scope, new Map());
      for (const declaration of node.declarations) if (declaration.id.type === 'Identifier') {
        const binding = {declaration, kind: node.kind, scope, exported: parents.at(-2)?.type === 'ExportNamedDeclaration'};
        scopes.get(scope).set(declaration.id.name, binding);
        if (node.kind === 'const') bindings.push(binding);
      }
    },
    CallExpression(node) { if (node.callee.type === 'Identifier' && node.callee.name === 'eval') directEval = true; },
  });
  function bindingOf(node) {
    if (node?.type !== 'Identifier') return null;
    const parents = ancestors.get(node) ?? [];
    for (let index = parents.length - 2; index >= 0; index--) {
      const scope = parents[index], binding = scopes.get(scope)?.get(node.name);
      if (!binding || scope.type === 'SwitchStatement' && parents[index + 1] === scope.discriminant) continue;
      return isIdentifierShadowedAtAncestors(node.name, parents.slice(index + 1), cache) ? null : binding;
    }
    return null;
  }
  function alias(node) {
    const seen = new Set();
    for (let depth = 0; depth < 64; depth++) {
      node = tail(node);
      const binding = bindingOf(node);
      if (!binding?.declaration.init || seen.has(binding)) return node;
      seen.add(binding); node = binding.declaration.init;
    }
    return node;
  }
  const nativeAlias = (node, name) => {
    node = alias(node);
    return native(node, name) || node?.type === 'MemberExpression' && host(alias(node.object)) && property(node) === name;
  };
  let hostMutated = false, requestMutated = false, responseMutated = false;
  if (ast.sourceType === 'script') {
    // Query the existing Program scope, including vars hoisted out of blocks,
    // without confusing a function-local or block-lexical binding with a global.
    const declared = name => isIdentifierShadowedAtAncestors(name, [ast, null], cache);
    const hostDeclared = [...hosts].some(declared);
    hostMutated = hostDeclared || declared('fetch'); requestMutated = hostDeclared || declared('Request');
    if (!ast.body.some(statement => statement.directive === 'use strict')) walk.simple(ast, {
      FunctionDeclaration(node) {
        // Sloppy classic block functions can also create Annex B global vars.
        if (ancestors.get(node).slice(0, -1).some(parent =>
          /^(?:Function|ArrowFunction|Class)/.test(parent.type) || parent.type === 'StaticBlock')) return;
        if (node.id.name === 'fetch' || hosts.has(node.id.name)) hostMutated = true;
        if (node.id.name === 'Request' || hosts.has(node.id.name)) requestMutated = true;
      },
    });
  }
  function mutation(node) {
    if (!node) return;
    if (node.type === 'RestElement' || node.type === 'AssignmentPattern') return mutation(node.argument ?? node.left);
    if (node.type === 'ArrayPattern') return node.elements.forEach(mutation);
    if (node.type === 'ObjectPattern') return node.properties.forEach(p => mutation(p.argument ?? p.value));
    node = alias(node);
    if (host(node) || node?.type === 'MemberExpression' && host(alias(node.object)) && property(node) === null)
      hostMutated = requestMutated = true;
    if (nativeAlias(node, 'fetch')) hostMutated = true;
    if (nativeAlias(node, 'Request')) requestMutated = true;
    for (let object = node, depth = 0; object?.type === 'MemberExpression' && depth < 64; depth++, object = alias(object.object)) {
      if (property(object) !== 'prototype') continue;
      // RequestInit reads inherited dictionary fields too (method, headers,
      // etc.). A changed Object.prototype is not a proved default GET.
      if (nativeAlias(object.object, 'Object')) hostMutated = requestMutated = true;
      if (nativeAlias(object.object, 'Request')) requestMutated = true;
      if (nativeAlias(object.object, 'Response')) responseMutated = true;
      if (nativeAlias(object.object, 'fetch')) hostMutated = true;
    }
  }
  walk.simple(ast, {
    AssignmentExpression: node => mutation(node.left), UpdateExpression: node => mutation(node.argument),
    UnaryExpression: node => { if (node.operator === 'delete') mutation(node.argument); },
    ForInStatement: node => mutation(node.left), ForOfStatement: node => mutation(node.left),
    CallExpression(node) {
      const callee = alias(node.callee);
      if (callee?.type === 'MemberExpression' && ['Object', 'Reflect'].some(name => nativeAlias(callee.object, name)) &&
          ['assign', 'defineProperty', 'defineProperties', 'setPrototypeOf', 'set', 'deleteProperty'].includes(property(callee)))
        mutation(node.arguments[0]);
    },
  });
  function plainGet(value) {
    const options = tail(value);
    if (!options || options.type === 'Literal' && options.value === null) return true;
    const plain = options.type === 'ObjectExpression' && options.properties.every(p =>
      p.type === 'Property' && !p.computed && !p.method && p.kind === 'init' &&
      (p.key.name ?? p.key.value) !== '__proto__');
    const methods = plain ? options.properties.filter(p => (p.key.name ?? p.key.value) === 'method') : [];
    return plain && (!methods.length || literal(tail(methods.at(-1).value))?.toUpperCase() === 'GET');
  }
  // A Request URL can be embedded at its original construction boundary only
  // while the object stays private to native GET consumers.
  for (const node of ast.body) if (node.type === 'ExportNamedDeclaration' && !node.source) {
    for (const specifier of node.specifiers) {
      const binding = scopes.get(ast)?.get(specifier.local.name);
      if (binding) binding.exported = true;
    }
  }
  function resourceOrigin(node) {
    const seen = new Set();
    for (let count = 0; count < 64; count++) {
      node = tail(node);
      if (node?.type === 'NewExpression' && (native(node.callee, 'Request') || native(node.callee, 'URL'))) return node;
      if (node?.type !== 'Identifier') return null;
      const binding = bindingOf(node);
      if (binding?.kind !== 'const' || seen.has(binding)) return null;
      seen.add(binding); node = binding.declaration.init;
    }
    return null;
  }
  // A page or worker may read a glTF sidecar from a native JSON response. Keep the
  // response opaque. Prove only the URI operand, with the same lexical lookup
  // and host checks as other fetches. Never follow aliases of the parsed tree.
  const models = new Map(), modelReads = new Map();
  function fetchedModel(binding) {
    if (hostMutated || directEval || binding.exported ||
        ast.sourceType === 'script' && binding.scope === ast) return;
    const init = binding.declaration.init;
    const json = init?.type === 'AwaitExpression' && init.argument;
    if (json?.type !== 'CallExpression' || json.optional || json.arguments.length ||
        json.callee.type !== 'MemberExpression' || property(json.callee) !== 'json' ||
        json.callee.object.type !== 'AwaitExpression') return;
    const fetch = json.callee.object.argument;
    if (fetch.type !== 'CallExpression' || fetch.optional || !native(fetch.callee, 'fetch') ||
        fetch.arguments.length > 2 || !plainGet(fetch.arguments[1])) return;
    const url = literal(fetch.arguments[0]);
    if (url && isRelativeDocumentFetchUrl(url) && /\.gltf$/i.test(url.split(/[?#]/, 1)[0]))
      models.set(binding, {url, confined: true});
  }
  for (const binding of bindings) {
    fetchedModel(binding);
    const resource = resourceOrigin(binding.declaration.init);
    if (!resource) continue;
    origins.set(binding, resource);
    // Classic top-level lexical names can be observed by later scripts, and
    // sloppy scripts can introduce additional bindings. Keep that host route.
    if (!owners.has(resource)) owners.set(resource, {confined: ast.sourceType === 'module' && !directEval});
    if (binding.exported) owners.get(resource).confined = false;
  }
  walk.full(ast, node => {
    // Assignment targets use Acorn's VariablePattern visitor, not Identifier.
    if (node.type !== 'Identifier') return;
    const binding = bindingOf(node), resource = origins.get(binding);
    const model = models.get(binding);
    if (model && node !== binding.declaration.id) {
      const [call, uri, item, list] = ancestors.get(node).slice(-5, -1);
      const field = list?.type === 'MemberExpression' && property(list);
      const index = item?.computed && item.property?.type === 'Literal' ? item.property.value : null;
      // Permit only passing a primitive URI by value. This also covers the
      // single-evaluation selector emitted by worker relocation.
      if ((field === 'buffers' || field === 'images') && list.object === node &&
          !ancestors.get(node).some(p => p.type === 'WithStatement') &&
          item.type === 'MemberExpression' && item.computed && item.object === list &&
          uri.type === 'MemberExpression' && uri.object === item && property(uri) === 'uri' &&
          (call.type === 'CallExpression' || call.type === 'NewExpression' && native(call.callee, 'Request')) &&
          call.arguments[0] === uri)
        modelReads.set(uri, {model, field, index});
      else model.confined = false;
    }
    if (!resource || node === binding.declaration.id) return;
    const parents = ancestors.get(node);
    let index = parents.length - 1, value = node;
    while (parents[index - 1]?.type === 'SequenceExpression' && parents[index - 1].expressions.at(-1) === value)
      value = parents[--index];
    const parent = parents[index - 1];
    if (parent?.type === 'VariableDeclarator' && parent.init === value && parent.id.type === 'Identifier' &&
        origins.get(bindingOf(parent.id)) === resource) return;
    if (native(resource.callee, 'URL')) {
      // Account for URL uses after the enclosing Request's consumers are
      // known. A const binding alone does not make a URL immutable.
      (owners.get(resource).uses ??= new Set()).add(node);
      return;
    }
    if (parent?.type === 'CallExpression' && native(parent.callee, 'fetch') && !parent.optional &&
        parent.arguments[0] === value && parent.arguments.length <= 2 && plainGet(parent.arguments[1])) return;
    owners.get(resource).confined = false;
  });
  const sites = [], requestSites = [], moduleUrlSites = [];
  walk.simple(ast, {CallExpression(node) {
    if (!native(node.callee, 'fetch')) return;
    const input = tail(node.arguments[0]);
    const origin = resourceOrigin(input);
    const request = origin && native(origin.callee, 'Request') ? origin : null;
    // Rewrite the constructor's URL only: Request creation, its options and
    // outer fetch overrides remain native, in their original evaluation order.
    const argument = request ? request.arguments[0] : node.arguments[0], classified = classify(argument);
    const candidates = classified.classification === 'literal' ? [classified.specifier] : classified.candidates ?? [];
    const mutated = hostMutated || request && requestMutated;
    const escaped = request && input !== request && !owners.get(request)?.confined;
    const admitted = !mutated && !escaped && !node.optional && node.arguments.length <= 2 && plainGet(node.arguments[1]) &&
      (!request || request.arguments.length <= 2 && plainGet(request.arguments[1]));
    const site = {node, argument, request, candidates, admitted,
      reason: mutated ? 'host-mutation' : escaped ? 'request-escape' : 'request-options'};
    // Worker URL closure also accepts new URL(..., import.meta.url). Expose
    // ownership/options proofs independently of primitive-string discovery;
    // admitted requestSites still require a caller's separate URL proof.
    if (request) requestSites.push(site);
    // The document base and root are known by the collector, not the module
    // parser. Keep this lookup deferred and out of the bundler's string folds.
    const ref = modelReads.get(argument);
    if (!readWorkerModel && ref) {
      site.modelRead = ref;
      if (responseMutated || !ref.model.confined || !Number.isSafeInteger(ref.index) || ref.index < 0) {
        site.admitted = false;
        site.reason = 'unproved-model-uri';
      }
    }
    if (site.modelRead || candidates.length) sites.push(site);
    // Keep module-relative operands out of document-base string resolution.
    // The packer owns the URL rewrite, including any conditional selector.
    const value = tail(argument);
    const operand = value?.type === 'MemberExpression' && property(value) === 'href' ? tail(value.object) : value;
    const url = operand === input ? origin : resourceOrigin(operand);
    if (!url || !native(url.callee, 'URL')) return;
    const base = url.arguments[1];
    if (base?.type !== 'MemberExpression' || base.object.type !== 'MetaProperty' || property(base) !== 'url') return;
    const integrity = [node, request].some(call => tail(call?.arguments[1])?.properties?.some(
      p => (p.key?.name ?? p.key?.value) === 'integrity'));
    owners.get(url)?.uses?.delete(operand);
    moduleUrlSites.push({...site, url, integrity});
  }});
  for (const site of moduleUrlSites) {
    const owner = owners.get(site.url);
    // Never switch a shared loader URL to raw bytes behind another consumer.
    if (site.integrity && owner && (!owner.confined || owner.uses?.size)) {
      site.admitted = false;
      site.reason = 'url-escape';
    }
  }
  function workerUri(node) {
    const value = modelFetchUri(modelReads.get(node), readWorkerModel);
    return value && (isRelativeDocumentFetchUrl(value) || value.startsWith('data:'))
      ? {classification: 'finite_set', candidates: [value]} : null;
  }
  return {sites, requestSites, moduleUrlSites, hostMutated, requestMutated, responseMutated,
    ...(readWorkerModel ? {workerUri} : {})};
}

// Parse only the exact response snapshot already admitted by the caller's
// resource reader. A later build can use the same sites with different bytes.
export function modelFetchUri(ref, read) {
  if (!ref?.model.confined || !Number.isSafeInteger(ref.index) || ref.index < 0) return null;
  const {model, field, index} = ref;
  const bytes = read(model.url);
  if (!bytes) return null;
  if (model.bytes !== bytes) {
    model.bytes = bytes;
    try { model.json = JSON.parse(new TextDecoder().decode(bytes)); }
    catch { model.json = null; }
  }
  const list = model.json?.[field], value = Array.isArray(list) && list[index]?.uri;
  return typeof value === 'string' && value.length ? value : null;
}

/** Copy responses at the document's original paths, never their importing
 * module's directory. Missing/live requests stay network-owned; origin-root
 * requests can be copied when an explicit local documentRoot identifies them.
 * Raw .js/.css/model bodies are data, not executable or recursive dependencies.
 */
export function collectDocumentFetchAssets(sites, {documentUrl, documentBaseUrl = documentUrl, documentRoot}) {
  documentRoot = normalizeDocumentRoot(documentRoot);
  const result = new Map(), root = documentRoot ?? path.dirname(fileURLToPath(documentUrl));
  let bytes = 0;
  function collect(value) {
    if (!isLocalDocumentFetchUrl(value, {documentRoot})) return;
    // Validate explicit origin-root mappings outside the optional-resource
    // catch: an escaping symlink must not become a silently retained request.
    const resolved = documentRoot ? resolveDocumentUrl(value, documentBaseUrl, documentRoot) : value;
    let filename;
    try {
      const url = new URL(resolved, documentBaseUrl);
      if (url.protocol !== 'file:') return;
      filename = fileURLToPath(url);
    } catch { return; }
    const rel = path.relative(root, filename);
    const fileName = rel.split(path.sep).join('/');
    if (rel === '..' || rel.startsWith('..' + path.sep) || path.isAbsolute(rel)) return;
    if (result.has(fileName)) return result.get(fileName).source;
    if (!fs.existsSync(filename) || !fs.statSync(filename).isFile()) return;
    const real = path.relative(fs.realpathSync(root), fs.realpathSync(filename));
    if (real === '..' || real.startsWith('..' + path.sep) || path.isAbsolute(real)) return;
    if (result.size >= 4096 || (bytes += fs.statSync(filename).size) > 256 * 1024 * 1024)
      throw new Error('F3D_FETCH_LIMIT: document resource closure exceeds its file/byte bound');
    const source = fs.readFileSync(filename);
    result.set(fileName, {source, originalFileName: filename});
    return source;
  }
  for (const site of sites) {
    if (!site.admitted && !site.copyOnly) continue;
    for (const value of site.resources ?? site.candidates) collect(value);
    const uri = modelFetchUri(site.modelRead, collect);
    if (uri) collect(uri);
  }
  return result;
}
