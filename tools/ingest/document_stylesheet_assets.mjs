/** Constructed stylesheets keep their native owner, methods and promises. Only
 * a fresh sheet's initial finite CSS replacement contributes resource URLs.
 */
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {createDynamicImportClassifier, isIdentifierShadowedAtAncestors} from './ast_analyzer.mjs';
import {cssResources} from './css_resources.mjs';

const globals = new Set(['globalThis', 'self', 'window']);
const tail = node => {
  for (let depth = 0; node?.type === 'SequenceExpression' && depth < 64; depth++) node = node.expressions.at(-1);
  return node;
};
const property = node => !node.computed ? node.property.name :
  node.property.type === 'Literal' && typeof node.property.value === 'string' ? node.property.value : null;
const inertUrl = url => !url || url.startsWith('#') || /^data:/i.test(url);

export function rewriteStylesheetSource(source, resolve) {
  let result = '', offset = 0;
  for (const resource of cssResources(source, {ignoreImports: true})) {
    const target = inertUrl(resource.url) ? resource.url : resolve(resource.url);
    result += source.slice(offset, resource.start) + (target === resource.url
      ? source.slice(resource.start, resource.end)
      : resource.kind === 'image-set' ? JSON.stringify(target) : `url(${JSON.stringify(target)})`);
    offset = resource.end;
  }
  return result + source.slice(offset);
}

export function analyzeDocumentStylesheets(source, {
  sourceType = 'module', resolveImportedString = null, documentBaseUrl = null,
} = {}) {
  const ast = typeof source === 'string' ? acorn.parse(source, {ecmaVersion: 'latest', sourceType}) : source;
  const ancestors = new WeakMap(), cache = new WeakMap(), scopes = new WeakMap();
  const classify = createDynamicImportClassifier(ast, resolveImportedString);
  walk.fullAncestor(ast, (node, _state, parents) => ancestors.set(node, parents.slice()));
  const bound = (node, name) => isIdentifierShadowedAtAncestors(name, ancestors.get(node) ?? [ast, node], cache);
  const host = node => node?.type === 'Identifier' && globals.has(node.name) && !bound(node, node.name);
  const native = (node, name) => node?.type === 'Identifier' && node.name === name && !bound(node, name) ||
    node?.type === 'MemberExpression' && host(node.object) && property(node) === name;
  const lexical = new Set(['Program', 'BlockStatement', 'StaticBlock', 'SwitchStatement',
    'ForStatement', 'ForInStatement', 'ForOfStatement']);
  walk.simple(ast, {VariableDeclaration(node) {
    const parents = ancestors.get(node), scope = parents.slice(0, -1).findLast(parent => lexical.has(parent.type));
    if (!scope) return;
    if (!scopes.has(scope)) scopes.set(scope, new Map());
    for (const declaration of node.declarations) if (declaration.id.type === 'Identifier')
      scopes.get(scope).set(declaration.id.name, {declaration, statement: node, kind: node.kind,
        exported: parents.at(-2)?.type === 'ExportNamedDeclaration'});
  }});
  for (const node of ast.body) if (node.type === 'ExportNamedDeclaration' && !node.source)
    for (const specifier of node.specifiers) {
      const value = scopes.get(ast)?.get(specifier.local.name);
      if (value) value.exported = true;
    }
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
  const nativeAlias = (node, name) => {
    node = alias(node);
    return native(node, name) || node?.type === 'MemberExpression' && host(alias(node.object)) && property(node) === name;
  };
  const mutations = new Set(), all = () => ['CSSStyleSheet', 'document-base'].forEach(name => mutations.add(name));
  const baseElement = node => {
    node = alias(node);
    if (node?.type === 'MemberExpression' && node.computed && node.property.type === 'Literal' &&
        Number.isInteger(node.property.value) && node.property.value >= 0) node = alias(node.object);
    return node?.type === 'CallExpression' && node.callee.type === 'MemberExpression' &&
      nativeAlias(node.callee.object, 'document') &&
      ['createElement', 'querySelector', 'querySelectorAll', 'getElementsByTagName'].includes(property(node.callee)) &&
      node.arguments[0]?.type === 'Literal' && /^(?:head(?:\s*>\s*|\s+))?base(?:\[href\])?$/i.test(node.arguments[0].value);
  };
  function mutation(node) {
    if (!node) return;
    if (node.type === 'RestElement' || node.type === 'AssignmentPattern') return mutation(node.argument ?? node.left);
    if (node.type === 'ArrayPattern') return node.elements.forEach(mutation);
    if (node.type === 'ObjectPattern') return node.properties.forEach(p => mutation(p.argument ?? p.value));
    node = alias(node);
    if (host(node) || node.type === 'MemberExpression' && host(alias(node.object)) && property(node) === null) return all();
    if (nativeAlias(node, 'CSSStyleSheet')) mutations.add('CSSStyleSheet');
    if (nativeAlias(node, 'document') || baseElement(node)) mutations.add('document-base');
    if (node.type === 'MemberExpression') {
      if (baseElement(node.object) || nativeAlias(node.object, 'document') &&
          [null, 'baseURI', 'URL', 'documentURI', 'head', 'documentElement'].includes(property(node))) mutations.add('document-base');
      const object = alias(node.object);
      if (object?.type === 'MemberExpression' && property(object) === 'head' && nativeAlias(object.object, 'document'))
        mutations.add('document-base');
    }
    for (let object = node, depth = 0; object?.type === 'MemberExpression' && depth < 64; depth++, object = alias(object.object))
      if (property(object) === 'prototype' || property(object) === null) {
        if (nativeAlias(object.object, 'CSSStyleSheet')) mutations.add('CSSStyleSheet');
        if (nativeAlias(object.object, 'Object')) all();
      }
  }
  function nativePattern(pattern, value) {
    if (pattern?.type !== 'ObjectPattern') return;
    value = alias(value);
    if (nativeAlias(value, 'CSSStyleSheet') || value?.type === 'MemberExpression' && nativeAlias(value.object, 'CSSStyleSheet') ||
        host(value) && pattern.properties.some(item => item.type !== 'Property' || item.computed ||
          (item.key.name ?? item.key.value) === 'CSSStyleSheet')) mutations.add('CSSStyleSheet');
  }
  let dynamicCode = false;
  walk.simple(ast, {
    VariableDeclarator: node => nativePattern(node.id, node.init),
    AssignmentExpression: node => { mutation(node.left); nativePattern(node.left, node.right); },
    UpdateExpression: node => mutation(node.argument),
    UnaryExpression: node => { if (node.operator === 'delete') mutation(node.argument); },
    ForInStatement: node => mutation(node.left), ForOfStatement: node => mutation(node.left),
    CallExpression(node) {
      if (node.callee.type === 'Identifier' && node.callee.name === 'eval') dynamicCode = true;
      const callee = alias(node.callee);
      if (callee?.type !== 'MemberExpression') return;
      if (['Object', 'Reflect'].some(name => nativeAlias(callee.object, name)) &&
          ['assign', 'defineProperty', 'defineProperties', 'setPrototypeOf', 'set', 'deleteProperty'].includes(property(callee)))
        mutation(node.arguments[0]);
      // Recognized base changes end this document-base profile. Arbitrary DOM
      // mutation is not interpreted or moved into a runtime wrapper.
      if (baseElement(node) && property(callee) === 'createElement' ||
          baseElement(callee.object) && ['setAttribute', 'removeAttribute', 'remove', 'replaceWith'].includes(property(callee)) ||
          nativeAlias(callee.object, 'document') && ['write', 'writeln'].includes(property(callee)))
        mutations.add('document-base');
      const receiver = alias(callee.object);
      if (receiver?.type === 'MemberExpression' && property(receiver) === 'head' && nativeAlias(receiver.object, 'document') &&
          ['replaceChildren', 'removeChild', 'replaceChild', 'insertAdjacentHTML'].includes(property(callee)))
        mutations.add('document-base');
    },
  });
  if (ast.sourceType === 'script') {
    const declared = name => isIdentifierShadowedAtAncestors(name, [ast, null], cache);
    if ([...globals].some(declared)) all();
    if (declared('CSSStyleSheet')) mutations.add('CSSStyleSheet');
    if (declared('document')) mutations.add('document-base');
    if (!ast.body.some(node => node.directive === 'use strict')) walk.simple(ast, {FunctionDeclaration(node) {
      if (ancestors.get(node).slice(0, -1).some(parent =>
        /^(?:Function|ArrowFunction|Class)/.test(parent.type) || parent.type === 'StaticBlock')) return;
      if (globals.has(node.id.name)) all();
      if (node.id.name === 'CSSStyleSheet') mutations.add('CSSStyleSheet');
      if (node.id.name === 'document') mutations.add('document-base');
    }});
  }
  if (dynamicCode) all();
  const finite = node => {
    const result = classify(node);
    return result.classification === 'literal' ? [result.specifier] : result.candidates ?? [];
  };
  function capturedBase(created) {
    if (!created.arguments.length || created.arguments[0]?.type === 'Literal' && created.arguments[0].value === null) return true;
    if (created.arguments.length !== 1 || created.arguments[0].type !== 'ObjectExpression') return false;
    const properties = created.arguments[0].properties, seen = new Set();
    for (const item of properties) {
      const name = item.key?.name ?? item.key?.value;
      if (item.type !== 'Property' || item.computed || item.method || item.kind !== 'init' ||
          name === '__proto__' || seen.has(name)) return false;
      seen.add(name);
      if (name !== 'baseURL') {
        if (item.value.type !== 'Literal') return false;
      } else if (!(item.value.type === 'Literal' && item.value.value === null)) {
        const values = finite(item.value);
        // Hosts differ in support for baseURL. A proven identical base works
        // on both; a distinct or coercing base remains a native deployment.
        if (!documentBaseUrl || !values.length || !values.every(value => {
          try { return new URL(value, documentBaseUrl).href === new URL(documentBaseUrl).href; } catch { return false; }
        })) return false;
      }
    }
    return true;
  }
  const construction = node => node?.type === 'NewExpression' && nativeAlias(node.callee, 'CSSStyleSheet') ? node : null;
  function freshCall(receiver, call, created) {
    if (receiver === created) return true;
    // No call, property access, export, control-flow edge or other effect may
    // intervene before this first method lookup. After it, adoption is native.
    const owner = binding(receiver);
    if (!owner || owner.kind !== 'const' || owner.exported) return false;
    const creationParents = ancestors.get(created), declaration = creationParents.at(-2);
    if (declaration?.type !== 'VariableDeclarator' || declaration.init !== created) return false;
    const original = binding(declaration.id);
    if (!original || original.kind !== 'const' || original.exported) return false;
    const block = creationParents.findLast(parent => ['Program', 'BlockStatement', 'StaticBlock'].includes(parent.type));
    const parents = ancestors.get(call), index = parents.indexOf(block);
    if (index < 0) return false;
    const statement = parents[index + 1];
    let expression = call, position = parents.length - 2;
    if (parents[position]?.type === 'AwaitExpression') expression = parents[position--];
    const outer = parents[position];
    if (!(outer?.type === 'ExpressionStatement' && outer.expression === expression ||
        outer?.type === 'ReturnStatement' && outer.argument === expression ||
        outer?.type === 'VariableDeclarator' && outer.init === expression)) return false;
    if (statement !== (outer.type === 'VariableDeclarator' ? parents[position - 1] : outer)) return false;
    const start = block.body.indexOf(original.statement), end = block.body.indexOf(statement);
    if (start < 0 || end < start) return false;
    for (let i = start; i <= end; i++) {
      const item = block.body[i];
      if (i === end && item.type !== 'VariableDeclaration') continue;
      if (item.type !== 'VariableDeclaration' || item.kind !== 'const') return false;
      for (const value of item.declarations) {
        if (i === start && value.end <= declaration.end) continue;
        if (i === end && value === outer) break;
        if (value.id.type !== 'Identifier' || value.init?.type !== 'Identifier' ||
            alias(value.init, true) !== created || binding(value.id)?.exported) return false;
      }
    }
    return true;
  }
  const sites = [];
  walk.simple(ast, {CallExpression(node) {
    const callee = node.callee;
    if (callee.type !== 'MemberExpression' || !['replace', 'replaceSync'].includes(property(callee))) return;
    const receiver = callee.object, created = construction(alias(receiver, true));
    if (!created) return;
    const argument = node.arguments[0], candidates = argument ? finite(argument) : [];
    const resources = candidates.flatMap(value => cssResources(value, {ignoreImports: true})
      .map(resource => resource.url).filter(url => !inertUrl(url)));
    const reason = mutations.has('CSSStyleSheet') ? 'host-mutation' : mutations.has('document-base') ? 'document-base' :
      !capturedBase(created) ? 'stylesheet-base' : !freshCall(receiver, node, created) ? 'stylesheet-escape' :
      !candidates.length || node.optional || callee.optional || node.arguments.some(value => value.type === 'SpreadElement')
        ? 'stylesheet-source' : null;
    sites.push({node, argument, candidates, resources, admitted: reason === null, reason});
  }});
  return {sites, mutations};
}
