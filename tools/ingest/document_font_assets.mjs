/** Native document FontFace sources. The browser retains construction, font
 * validation, loading promises and font-set ownership; only URL operands move.
 */
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {createDynamicImportClassifier, isIdentifierShadowedAtAncestors, moduleUrlAsset} from './ast_analyzer.mjs';
import {cssResources} from './css_resources.mjs';

const hosts = new Set(['globalThis', 'self', 'window']);
const buffers = new Set(['ArrayBuffer', 'DataView', 'Int8Array', 'Uint8Array',
  'Uint8ClampedArray', 'Int16Array', 'Uint16Array', 'Int32Array', 'Uint32Array', 'Float32Array',
  'Float64Array', 'BigInt64Array', 'BigUint64Array']);
const nativeHosts = ['FontFace', 'URL', ...buffers];
const tail = node => {
  for (let depth = 0; node?.type === 'SequenceExpression' && depth < 64; depth++) node = node.expressions.at(-1);
  return node;
};
const property = node => !node.computed ? node.property.name :
  node.property.type === 'Literal' && typeof node.property.value === 'string' ? node.property.value : null;

/** A bounded src-descriptor shape, with the existing CSS tokenizer owning URL
 * escapes and spans. Unknown syntax stays host-owned instead of hiding a URL
 * inside a function the packer does not understand. Local names and format/tech
 * options are kept verbatim, including options the browser itself rejects.
 */
export function fontSourceResources(source) {
  const resources = cssResources(source), byStart = new Map(resources.map(resource => [resource.start, resource]));
  const used = [];
  let offset = 0;
  const skip = () => {
    for (;;) {
      const whitespace = /^[\t\n\f\r ]+/.exec(source.slice(offset));
      if (whitespace) { offset += whitespace[0].length; continue; }
      if (source.startsWith('/*', offset)) {
        const end = source.indexOf('*/', offset + 2);
        if (end < 0) return false;
        offset = end + 2; continue;
      }
      return true;
    }
  };
  const functionEnd = () => {
    let depth = 1;
    while (offset < source.length) {
      const char = source[offset++];
      if (char === '\\') { offset++; continue; }
      if (char === '/' && source[offset] === '*') {
        const end = source.indexOf('*/', offset + 1);
        if (end < 0) return false;
        offset = end + 2;
      } else if (char === '"' || char === "'") {
        let closed = false;
        while (offset < source.length) {
          const next = source[offset++];
          if (next === '\\') offset++;
          else if (next === char) { closed = true; break; }
        }
        if (!closed) return false;
      } else if (char === '(') depth++;
      else if (char === ')' && !--depth) return true;
    }
    return false;
  };
  if (!skip()) return null;
  if (offset === source.length) return []; // Empty source retains its native syntax error.
  while (offset < source.length) {
    const resource = byStart.get(offset);
    if (resource?.kind === 'url') {
      used.push(resource); offset = resource.end;
      for (;;) {
        if (!skip()) return null;
        const option = /^(?:format|tech)\(/i.exec(source.slice(offset));
        if (!option) break;
        offset += option[0].length;
        if (!functionEnd()) return null;
      }
    } else {
      const local = /^local\(/i.exec(source.slice(offset));
      if (!local) return null;
      offset += local[0].length;
      if (!functionEnd() || !skip()) return null;
    }
    if (offset === source.length) return used.length === resources.length ? used : null;
    if (source[offset++] !== ',' || !skip() || offset === source.length) return null;
  }
  return null;
}

export function rewriteFontSource(source, resolve) {
  const resources = fontSourceResources(source);
  if (resources === null) throw new Error('FontFace source is outside the finite URL grammar');
  let result = '', offset = 0;
  for (const resource of resources) {
    const target = resolve(resource.url);
    result += source.slice(offset, resource.start) + (target === resource.url
      ? source.slice(resource.start, resource.end) : `url(${JSON.stringify(target)})`);
    offset = resource.end;
  }
  return result + source.slice(offset);
}

export function analyzeDocumentFonts(source, {sourceType = 'module', resolveImportedString = null} = {}) {
  const ast = typeof source === 'string' ? acorn.parse(source, {ecmaVersion: 'latest', sourceType}) : source;
  const ancestors = new WeakMap(), cache = new WeakMap(), scopes = new WeakMap();
  const classify = createDynamicImportClassifier(ast, resolveImportedString);
  walk.fullAncestor(ast, (node, _state, parents) => ancestors.set(node, parents.slice()));
  const bound = (node, name) => isIdentifierShadowedAtAncestors(name, ancestors.get(node) ?? [ast, node], cache);
  const host = node => node?.type === 'Identifier' && hosts.has(node.name) && !bound(node, node.name);
  const native = (node, name) => node?.type === 'Identifier' && node.name === name && !bound(node, name) ||
    node?.type === 'MemberExpression' && host(node.object) && property(node) === name;
  const lexical = new Set(['Program', 'BlockStatement', 'StaticBlock', 'SwitchStatement',
    'ForStatement', 'ForInStatement', 'ForOfStatement']);
  walk.simple(ast, {VariableDeclaration(node) {
    const scope = ancestors.get(node).slice(0, -1).findLast(parent => lexical.has(parent.type));
    if (!scope) return;
    if (!scopes.has(scope)) scopes.set(scope, new Map());
    for (const declaration of node.declarations) if (declaration.id.type === 'Identifier')
      scopes.get(scope).set(declaration.id.name, {declaration, kind: node.kind});
  }});
  function binding(node) {
    if (node?.type !== 'Identifier') return null;
    const parents = ancestors.get(node) ?? [];
    for (let i = parents.length - 2; i >= 0; i--) {
      const scope = parents[i], value = scopes.get(scope)?.get(node.name);
      if (!value || scope.type === 'SwitchStatement' && parents[i + 1] === scope.discriminant) continue;
      return isIdentifierShadowedAtAncestors(node.name, parents.slice(i + 1), cache) ? null : value;
    }
    return null;
  }
  function alias(node, immutable = false) {
    const seen = new Set();
    for (let depth = 0; depth < 64; depth++) {
      node = tail(node);
      const value = binding(node);
      if (!value?.declaration.init || immutable && value.kind !== 'const' || seen.has(value)) return node;
      seen.add(value); node = value.declaration.init;
    }
    return node;
  }
  const changed = new Set();
  const all = () => nativeHosts.forEach(name => changed.add(name));
  const nativeAlias = (node, name) => {
    node = alias(node);
    return native(node, name) || node?.type === 'MemberExpression' && host(alias(node.object)) && property(node) === name;
  };
  function mutation(node) {
    if (!node) return;
    if (node.type === 'RestElement' || node.type === 'AssignmentPattern') return mutation(node.argument ?? node.left);
    if (node.type === 'ArrayPattern') return node.elements.forEach(mutation);
    if (node.type === 'ObjectPattern') return node.properties.forEach(p => mutation(p.argument ?? p.value));
    node = alias(node);
    if (host(node)) return all();
    if (node.type === 'MemberExpression' && host(alias(node.object)) && property(node) === null) return all();
    for (const name of nativeHosts) if (nativeAlias(node, name)) changed.add(name);
    for (let object = node, depth = 0; object?.type === 'MemberExpression' && depth < 64; depth++, object = alias(object.object))
      if (property(object) === 'prototype') for (const name of ['FontFace', 'URL'])
        if (nativeAlias(object.object, name)) changed.add(name);
  }
  let dynamicCode = false;
  walk.simple(ast, {
    AssignmentExpression: node => mutation(node.left), UpdateExpression: node => mutation(node.argument),
    UnaryExpression: node => { if (node.operator === 'delete') mutation(node.argument); },
    ForInStatement: node => mutation(node.left), ForOfStatement: node => mutation(node.left),
    CallExpression(node) {
      if (node.callee.type === 'Identifier' && node.callee.name === 'eval') dynamicCode = true;
      const callee = alias(node.callee);
      if (callee?.type === 'MemberExpression' && ['Object', 'Reflect'].some(name => nativeAlias(callee.object, name)) &&
          ['assign', 'defineProperty', 'defineProperties', 'setPrototypeOf', 'set', 'deleteProperty'].includes(property(callee)))
        mutation(node.arguments[0]);
    },
  });
  if (ast.sourceType === 'script') {
    const declared = name => isIdentifierShadowedAtAncestors(name, [ast, null], cache);
    if ([...hosts].some(declared)) all();
    for (const name of nativeHosts) if (declared(name)) changed.add(name);
    if (!ast.body.some(node => node.directive === 'use strict')) walk.simple(ast, {FunctionDeclaration(node) {
      if (ancestors.get(node).slice(0, -1).some(parent =>
        /^(?:Function|ArrowFunction|Class)/.test(parent.type) || parent.type === 'StaticBlock')) return;
      if (hosts.has(node.id.name)) all();
      if (nativeHosts.includes(node.id.name)) changed.add(node.id.name);
    }});
  }
  // Keep CSS strings assembled around already-admitted import.meta URL assets
  // with that existing closure. Marker spans carry provenance: an authored
  // string resembling a marker must never hide an unrelated resource URL.
  function moduleSource(node) {
    let serial = 0;
    const plain = text => ({text, markers: []});
    function combine(left, right) {
      if (!left || !right || left.length * right.length > 128) return null;
      const values = [];
      for (const a of left) for (const b of right) {
        if (a.text.length + b.text.length > 65536 || a.markers.length + b.markers.length > 64) return null;
        values.push({text: a.text + b.text, markers: [...a.markers,
          ...b.markers.map(marker => ({start: marker.start + a.text.length, end: marker.end + a.text.length}))]});
      }
      return values;
    }
    function strings(value, depth = 0, seen = new Set()) {
      if (!value || depth > 64) return null;
      value = tail(value);
      const classified = classify(value), finite = classified.classification === 'literal' ? [classified.specifier] : classified.candidates;
      if (finite?.length) return finite.map(plain);
      if (value.type === 'Identifier') {
        const variable = binding(value);
        if (!variable || variable.kind !== 'const' || seen.has(variable) ||
            tail(variable.declaration.init)?.type === 'NewExpression') return null;
        return strings(variable.declaration.init, depth + 1, new Set([...seen, variable]));
      }
      let url = value;
      if (value.type === 'MemberExpression' && property(value) === 'href') url = tail(value.object);
      else if (value.type === 'CallExpression' && !value.optional && !value.arguments.length &&
          value.callee.type === 'MemberExpression' && property(value.callee) === 'toString') url = tail(value.callee.object);
      if (!changed.has('URL') && url?.type === 'NewExpression' && moduleUrlAsset(url, ancestors.get(url), classify)) {
        const text = `f3d-font-module:${serial++}`;
        return [{text, markers: [{start: 0, end: text.length}]}];
      }
      if (value.type === 'BinaryExpression' && value.operator === '+')
        return combine(strings(value.left, depth + 1, seen), strings(value.right, depth + 1, seen));
      if (value.type === 'ConditionalExpression') {
        const yes = strings(value.consequent, depth + 1, seen), no = strings(value.alternate, depth + 1, seen);
        return yes && no && yes.length + no.length <= 128 ? [...yes, ...no] : null;
      }
      if (value.type === 'TemplateLiteral') {
        let result = [plain(value.quasis[0].value.cooked)];
        for (let i = 0; i < value.expressions.length; i++)
          result = combine(combine(result, strings(value.expressions[i], depth + 1, seen)), [plain(value.quasis[i + 1].value.cooked)]);
        return result;
      }
      return null;
    }
    const variants = strings(node);
    return Boolean(serial && variants?.length && variants.every(value => {
      const resources = fontSourceResources(value.text);
      const matches = (resource, marker) =>
        marker.start >= resource.start && marker.end <= resource.end &&
        resource.url === value.text.slice(marker.start, marker.end);
      return resources !== null && resources.every(resource => /^data:/i.test(resource.url) ||
        value.markers.some(marker => matches(resource, marker))) &&
        value.markers.every(marker => resources.some(resource => matches(resource, marker)));
    }));
  }
  const sites = [];
  walk.simple(ast, {NewExpression(node) {
    if (!native(node.callee, 'FontFace') || node.arguments.length < 2) return;
    const argument = node.arguments[1], classified = classify(argument);
    const candidates = classified.classification === 'literal' ? [classified.specifier] : classified.candidates ?? [];
    const parsed = candidates.map(fontSourceResources);
    const value = alias(argument, true);
    const binaryHost = value?.type === 'NewExpression' ? [...buffers].find(name =>
      native(value.callee, name) && !changed.has(name)) : undefined;
    const binary = binaryHost !== undefined;
    const moduleRelative = !binary && !candidates.length && moduleSource(argument);
    const known = binary || moduleRelative || candidates.length > 0 && parsed.every(resources => resources !== null);
    const admitted = known && !changed.has('FontFace') && !dynamicCode &&
      !node.arguments.slice(0, 2).some(value => value.type === 'SpreadElement');
    sites.push({node, argument, candidates, resources: parsed.flatMap(resources => resources?.map(resource => resource.url) ?? []),
      binary, binaryHost, moduleRelative, admitted, reason: changed.has('FontFace') ? 'host-mutation' : dynamicCode ? 'dynamic-code' : 'font-source'});
  }});
  if (dynamicCode) all();
  return {sites, hostMutated: changed.has('FontFace'), mutations: changed};
}
