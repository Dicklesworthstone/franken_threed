/** Finite native DOM media URLs. The browser still creates every element and
 * owns setters, decoding, events and playback; only proved URL operands move.
 */
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {createDynamicImportClassifier, isIdentifierShadowedAtAncestors, moduleUrlAsset} from './ast_analyzer.mjs';
import {parseSrcsetUrls} from './html_parser.mjs';

const globals = new Set(['globalThis', 'self', 'window']);
const kinds = new Set(['img', 'audio', 'video', 'source']);
const tail = node => {
  for (let depth = 0; node?.type === 'SequenceExpression' && depth < 64; depth++) node = node.expressions.at(-1);
  return node;
};
const literal = node => node?.type === 'Literal' && typeof node.value === 'string' ? node.value : null;
const property = node => node.computed ? literal(node.property) : node.property.name;
const fields = new Set(['src', 'poster', 'srcset', 'crossOrigin', 'referrerPolicy', 'decoding', 'loading',
  'fetchPriority', 'alt', 'width', 'height', 'sizes', 'preload', 'autoplay', 'controls', 'loop', 'muted',
  'defaultMuted', 'volume', 'currentTime', 'playbackRate', 'defaultPlaybackRate', 'playsInline', 'type', 'media',
  'naturalWidth', 'naturalHeight', 'complete', 'readyState', 'networkState', 'duration', 'videoWidth',
  'videoHeight', 'error', 'currentSrc', 'tagName', 'nodeName']);
const methods = new Set(['addEventListener', 'removeEventListener', 'decode', 'play', 'pause', 'load',
  'getAttribute', 'hasAttribute']);

export function analyzeDocumentMedia(source, {sourceType = 'module', resolveImportedString = null} = {}) {
  const ast = typeof source === 'string' ? acorn.parse(source, {ecmaVersion: 'latest', sourceType}) : source;
  const ancestors = new WeakMap(), cache = new WeakMap();
  const classify = createDynamicImportClassifier(ast, resolveImportedString);
  walk.fullAncestor(ast, (node, _state, parents) => ancestors.set(node, parents.slice()));
  const bound = (node, name) => isIdentifierShadowedAtAncestors(name, ancestors.get(node) ?? [ast, node], cache);
  const host = node => node?.type === 'Identifier' && globals.has(node.name) && !bound(node, node.name);
  const native = (node, name) => node?.type === 'Identifier' && node.name === name && !bound(node, name) ||
    node?.type === 'MemberExpression' && host(node.object) && property(node) === name;
  const mutations = new Set(), all = () => ['Image', 'Audio', 'document'].forEach(name => mutations.add(name));
  const prototypeOwners = new Map([
    ['Image', ['Image', 'document']], ['HTMLImageElement', ['Image', 'document']],
    ['Audio', ['Audio', 'document']], ['HTMLAudioElement', ['Audio', 'document']],
    ['HTMLMediaElement', ['Audio', 'document']], ['HTMLVideoElement', ['document']],
    ['HTMLSourceElement', ['document']], ['Document', ['document']], ['HTMLDocument', ['document']],
    ...['Object', 'Node', 'Element', 'HTMLElement', 'EventTarget'].map(name => [name, ['Image', 'Audio', 'document']]),
  ]);
  function alias(node) {
    const seen = new Set();
    for (let depth = 0; depth < 64; depth++) {
      node = tail(node);
      const binding = bindingOf(node);
      if (!binding || !binding.declaration.init || seen.has(binding)) return node;
      seen.add(binding); node = binding.declaration.init;
    }
    return node;
  }
  const mutatedHost = node => host(alias(node));
  const mutatedNative = (node, name) => {
    node = alias(node);
    return native(node, name) || node?.type === 'MemberExpression' && mutatedHost(node.object) && property(node) === name;
  };
  function mutation(node) {
    if (!node) return;
    if (node.type === 'RestElement' || node.type === 'AssignmentPattern') return mutation(node.argument ?? node.left);
    if (node.type === 'ArrayPattern') return node.elements.forEach(mutation);
    if (node.type === 'ObjectPattern') return node.properties.forEach(p => mutation(p.argument ?? p.value));
    node = alias(node);
    if (host(node)) return all();
    if (node.type === 'MemberExpression' && mutatedHost(node.object) && property(node) === null) return all();
    for (const name of ['Image', 'Audio', 'document']) if (mutatedNative(node, name)) mutations.add(name);
    if (node.type !== 'MemberExpression') return;
    if (mutatedNative(node.object, 'document') && [null, 'createElement'].includes(property(node))) mutations.add('document');
    // Native prototypes can be modified through either constructor spelling.
    let object = node;
    for (let depth = 0; object?.type === 'MemberExpression' && depth < 64; depth++, object = alias(object.object)) {
      if (property(object) !== 'prototype') continue;
      for (const [name, owners] of prototypeOwners) if (mutatedNative(object.object, name))
        owners.forEach(owner => mutations.add(owner));
    }
  }
  let directEval = false;

  // Const element aliases stay private to native property and method uses.
  // An opaque consumer or prototype/instance redefinition ends that proof.
  const scopes = new WeakMap(), bindings = [], origins = new Map(), owners = new Map();
  const lexical = new Set(['Program', 'BlockStatement', 'StaticBlock', 'SwitchStatement',
    'ForStatement', 'ForInStatement', 'ForOfStatement']);
  walk.simple(ast, {VariableDeclaration(node) {
    const parents = ancestors.get(node), scope = parents.slice(0, -1).findLast(parent => lexical.has(parent.type));
    if (!scope) return;
    if (!scopes.has(scope)) scopes.set(scope, new Map());
    for (const declaration of node.declarations) if (declaration.id.type === 'Identifier') {
      const binding = {declaration, scope, kind: node.kind, exported: parents.at(-2)?.type === 'ExportNamedDeclaration'};
      scopes.get(scope).set(declaration.id.name, binding); bindings.push(binding);
    }
  }});
  for (const node of ast.body) if (node.type === 'ExportNamedDeclaration' && !node.source)
    for (const specifier of node.specifiers) {
      const binding = scopes.get(ast)?.get(specifier.local.name);
      if (binding) binding.exported = true;
    }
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
  walk.simple(ast, {
    AssignmentExpression: node => mutation(node.left), UpdateExpression: node => mutation(node.argument),
    UnaryExpression: node => { if (node.operator === 'delete') mutation(node.argument); },
    ForInStatement: node => mutation(node.left), ForOfStatement: node => mutation(node.left),
    CallExpression(node) {
      if (node.callee.type === 'Identifier' && node.callee.name === 'eval') directEval = true;
      const callee = alias(node.callee);
      if (callee?.type === 'MemberExpression' && ['Object', 'Reflect'].some(name => mutatedNative(callee.object, name)) &&
          ['assign', 'defineProperty', 'defineProperties', 'setPrototypeOf', 'set', 'deleteProperty'].includes(property(callee)))
        mutation(node.arguments[0]);
    },
  });
  if (ast.sourceType === 'script') {
    const declared = name => isIdentifierShadowedAtAncestors(name, [ast, null], cache);
    if ([...globals].some(declared)) all();
    for (const name of ['Image', 'Audio', 'document']) if (declared(name)) mutations.add(name);
    if (!ast.body.some(node => node.directive === 'use strict')) walk.simple(ast, {FunctionDeclaration(node) {
      if (ancestors.get(node).slice(0, -1).some(parent =>
        /^(?:Function|ArrowFunction|Class)/.test(parent.type) || parent.type === 'StaticBlock')) return;
      if (globals.has(node.id.name)) all();
      if (['Image', 'Audio', 'document'].includes(node.id.name)) mutations.add(node.id.name);
    }});
  }
  function construction(node) {
    if (!node || !['NewExpression', 'CallExpression'].includes(node.type) || node.optional) return null;
    if (native(node.callee, 'Image')) return {node, kind: 'img', host: 'Image'};
    if (native(node.callee, 'Audio')) return {node, kind: 'audio', host: 'Audio'};
    if (node.type === 'CallExpression' && node.callee.type === 'MemberExpression' &&
        native(node.callee.object, 'document') && property(node.callee) === 'createElement' &&
        node.arguments.length === 1 && kinds.has(literal(tail(node.arguments[0]))?.toLowerCase()))
      return {node, kind: literal(tail(node.arguments[0])).toLowerCase(), host: 'document'};
    return null;
  }
  function origin(node) {
    const seen = new Set();
    for (let count = 0; count < 64; count++) {
      node = tail(node);
      const created = construction(node);
      if (created) return created;
      const binding = bindingOf(node);
      if (!binding || seen.has(binding)) return null;
      seen.add(binding); node = binding.declaration.init;
    }
    return null;
  }
  for (const binding of bindings) {
    const created = origin(binding.declaration.init);
    if (!created) continue;
    origins.set(binding, created.node);
    if (!owners.has(created.node)) owners.set(created.node, {confined: ast.sourceType === 'module' && !directEval});
    if (binding.kind !== 'const' || binding.exported) owners.get(created.node).confined = false;
  }
  function closedCallback(node) {
    node = tail(node);
    if (node?.type === 'Literal' && node.value === null) return true;
    if (!['ArrowFunctionExpression', 'FunctionExpression'].includes(node?.type) || node.params.length) return false;
    let closed = true;
    walk.full(node.body, value => {
      if (value.type === 'ThisExpression' || value.type === 'Identifier' && value.name === 'arguments') closed = false;
    });
    return closed;
  }
  walk.full(ast, node => {
    const binding = bindingOf(node), fresh = construction(node);
    const created = fresh?.node ?? origins.get(binding);
    if (!created || node === binding?.declaration.id) return;
    if (!owners.has(created)) owners.set(created, {confined: !directEval});
    const parents = ancestors.get(node);
    let index = parents.length - 1, value = node;
    while (parents[index - 1]?.type === 'SequenceExpression' && parents[index - 1].expressions.at(-1) === value)
      value = parents[--index];
    const parent = parents[index - 1], outer = parents[index - 2];
    if (parent?.type === 'VariableDeclarator' && parent.init === value && origins.get(bindingOf(parent.id)) === created) return;
    if (parent?.type === 'ExpressionStatement' || parent?.type === 'UnaryExpression' && parent.operator === 'void' ||
        parent?.type === 'SequenceExpression' && parent.expressions.at(-1) !== value) return;
    if (parent?.type === 'MemberExpression' && parent.object === value) {
      const name = property(parent);
      if (['src', 'poster', 'srcset', 'currentSrc'].includes(name)) {
        if (name !== 'currentSrc' && outer?.type === 'AssignmentExpression' && outer.left === parent && outer.operator === '=') return;
        owners.get(created).confined = false; return;
      }
      if (fields.has(name)) return;
      // Native events expose their target/this. An opaque listener can replace
      // an instance setter before a later URL assignment, ending confinement.
      if (/^on[a-z]+$/.test(name ?? '') && outer?.type === 'AssignmentExpression' &&
          outer.left === parent && outer.operator === '=' && closedCallback(outer.right)) return;
      if (methods.has(name) && outer?.type === 'CallExpression' && outer.callee === parent && !outer.optional &&
          (name !== 'addEventListener' || closedCallback(outer.arguments[1])) &&
          (name !== 'getAttribute' || literal(tail(outer.arguments[0])) !== null &&
            !['src', 'poster', 'srcset'].includes(literal(tail(outer.arguments[0])).toLowerCase()))) return;
    }
    owners.get(created).confined = false;
  });
  function moduleRelative(node, seen = new Set()) {
    node = tail(node);
    if (node?.type === 'CallExpression' && !node.optional && node.arguments.length === 0 &&
        node.callee.type === 'MemberExpression' && property(node.callee) === 'toString') node = node.callee.object;
    else if (node?.type === 'MemberExpression' && property(node) === 'href') node = node.object;
    if (node?.type === 'NewExpression') return Boolean(moduleUrlAsset(node, ancestors.get(node), classify));
    const binding = bindingOf(node);
    if (!binding || binding.kind !== 'const' || seen.has(binding) || seen.size >= 64) return false;
    seen.add(binding); return moduleRelative(binding.declaration.init, seen);
  }
  const thisImgFields = new WeakMap();
  const thisOwnerFn = node => (ancestors.get(node) ?? []).slice(0, -1)
    .findLast(p => p.type === 'FunctionDeclaration' || p.type === 'FunctionExpression') ?? null;
  const invalidateThisField = (member, node) => {
    if (member?.type !== 'MemberExpression' || member.object.type !== 'ThisExpression') return;
    const prop = property(member), owner = thisOwnerFn(node);
    if (!owner || !prop || prop === '__proto__') return;
    let fieldsMap = thisImgFields.get(owner);
    if (!fieldsMap) thisImgFields.set(owner, fieldsMap = new Map());
    fieldsMap.set(prop, null);
  };
  walk.simple(ast, {
    AssignmentExpression(node) {
      if (node.left.type !== 'MemberExpression' || node.left.object.type !== 'ThisExpression') return;
      const prop = property(node.left), owner = thisOwnerFn(node);
      if (!owner || !prop || prop === '__proto__') return;
      let fieldsMap = thisImgFields.get(owner);
      if (!fieldsMap) thisImgFields.set(owner, fieldsMap = new Map());
      const created = node.operator === '=' && !node.left.optional ? construction(node.right) : null;
      if (created?.kind === 'img' && !fieldsMap.has(prop)) fieldsMap.set(prop, created);
      else fieldsMap.set(prop, null);
    },
    UnaryExpression(node) { if (node.operator === 'delete') invalidateThisField(node.argument, node); },
    UpdateExpression(node) { invalidateThisField(node.argument, node); },
  });
  const sites = [];
  function site(node, argument, created, receiver = null, field = 'src', {thisCopyOnly = false} = {}) {
    if (!argument || moduleRelative(argument)) return; // The existing import.meta URL closure owns these.
    const classified = classify(argument);
    const candidates = classified.classification === 'literal' ? [classified.specifier] : classified.candidates ?? [];
    const escaped = thisCopyOnly || owners.get(created.node)?.confined === false ||
      receiver && tail(receiver) !== created.node && !owners.has(created.node);
    const mutated = mutations.has(created.host);
    const resources = field === 'srcset' ? [...new Set(candidates.flatMap(parseSrcsetUrls))] : candidates;
    const admitted = !thisCopyOnly && !mutated && !escaped && !directEval && candidates.length > 0;
    // A consumer such as a canvas helper can observe image.src. Keep that
    // URL unchanged, but carry its authored file when relocating a site.
    // This does not authorize rewriting a setter in standalone HTML.
    const binding = bindingOf(receiver);
    const copyOnly = escaped && !mutated && !directEval && ast.sourceType === 'module' &&
      created.kind === 'img' && field === 'src' && literal(argument) !== null &&
      (thisCopyOnly || binding?.kind === 'const' && !binding.exported && binding.declaration.init === created.node);
    sites.push({node, argument, candidates, resources, host: created.host, field, admitted, copyOnly,
      reason: mutated ? 'host-mutation' : escaped ? 'media-escape' : directEval ? 'dynamic-code' : 'media-url'});
  }
  walk.simple(ast, {
    NewExpression(node) { const created = construction(node); if (created?.kind === 'audio') site(node, node.arguments[0], created); },
    CallExpression(node) { const created = construction(node); if (created?.host === 'Audio') site(node, node.arguments[0], created); },
    AssignmentExpression(node) {
      if (node.operator !== '=' || node.left.type !== 'MemberExpression') return;
      const field = property(node.left);
      const created = origin(node.left.object);
      if (created && (field === 'src' || field === 'poster' && created.kind === 'video' ||
          field === 'srcset' && ['img', 'source'].includes(created.kind))) {
        site(node, node.right, created, node.left.object, field);
        return;
      }
      if (!created && field === 'src' && !node.left.optional && node.left.object.type === 'MemberExpression' &&
          !node.left.object.optional && node.left.object.object.type === 'ThisExpression') {
        const prop = property(node.left.object), owner = thisOwnerFn(node);
        const imgCreated = owner && prop ? thisImgFields.get(owner)?.get(prop) : null;
        if (imgCreated && imgCreated.node.end <= node.start)
          site(node, node.right, imgCreated, node.left.object, field, {thisCopyOnly: true});
      }
    },
  });
  return {sites, mutations};
}
