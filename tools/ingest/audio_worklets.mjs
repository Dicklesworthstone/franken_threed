/** Source-owned Web Audio worklet calls. Direct constructions and immutable
 * lexical context bindings preserve the original host receiver. */
import * as walk from 'acorn-walk';
import {isIdentifierShadowedAtAncestors} from './ast_analyzer.mjs';

export const audioWorkletMethod = 'AudioWorklet.addModule';

export function mayMutateAudioWorklet(ast) {
  let changed = false, worklet = false;
  const hostField = key => key === 'audioWorklet' || key === 'addModule';
  const reflection = new Set(['assign', 'defineProperty', 'defineProperties', 'setPrototypeOf',
    '__defineGetter__', '__defineSetter__']);
  const keyOf = member => member.computed ? member.property.value : member.property.name;
  function write(target) {
    if (!target) return;
    if (target.type === 'MemberExpression') {
      const key = keyOf(target);
      if (hostField(key) || key === '__proto__' || key === undefined) changed = true;
    } else if (target.type === 'ObjectPattern') {
      for (const prop of target.properties) write(prop.type === 'RestElement' ? prop.argument : prop.value);
    } else if (target.type === 'ArrayPattern') target.elements.forEach(write);
    else if (target.type === 'RestElement') write(target.argument);
    else if (target.type === 'AssignmentPattern') write(target.left);
  }
  walk.simple(ast, {
    Literal(node) { if (hostField(node.value)) worklet = true; },
    AssignmentExpression: node => write(node.left), UpdateExpression: node => write(node.argument),
    UnaryExpression: node => {if (node.operator === 'delete') write(node.argument);},
    ForInStatement: node => write(node.left), ForOfStatement: node => write(node.left),
    MemberExpression(node) {
      const key = keyOf(node);
      if (hostField(key)) worklet = true;
      if (reflection.has(key) || node.object.type === 'Identifier' && node.object.name === 'Reflect' &&
          (key === 'set' || key === 'deleteProperty' || key === undefined)) changed = true;
    },
    ObjectPattern(node) {
      if (node.properties.some(prop => prop.type === 'Property' &&
          (prop.computed || reflection.has(prop.key.name ?? prop.key.value) || prop.key.name === 'set'))) changed = true;
    },
  });
  return worklet && changed;
}

export function findAudioWorkletCalls(ast, boundAt, onUnknown) {
  const bindings = new Map(), calls = [];
  const contexts = new Set(['AudioContext', 'OfflineAudioContext']);
  const constructor = node => node?.type === 'NewExpression' && node.callee.type === 'Identifier' &&
    contexts.has(node.callee.name) && !boundAt(node, node.callee.name) ? node.callee.name : null;
  const member = (node, key) => node?.type === 'MemberExpression' && !node.optional &&
    !node.computed && node.property.name === key;
  walk.ancestor(ast, {
    VariableDeclaration(node, parents) {
      if (node.kind !== 'const') return;
      const scope = parents.at(-2);
      if (!['BlockStatement', 'Program'].includes(scope?.type)) return;
      for (const {id, init} of node.declarations) {
        const host = constructor(init);
        if (id.type !== 'Identifier' || !host) continue;
        if (!bindings.has(scope)) bindings.set(scope, new Map());
        bindings.get(scope).set(id.name, host);
      }
    },
    CallExpression(node, parents) {
      if (node.optional || !member(node.callee, 'addModule') || !member(node.callee.object, 'audioWorklet') ||
          node.arguments.length < 1 || node.arguments.length > 2) return;
      const receiver = node.callee.object.object;
      const scope = parents.findLast(item => ['BlockStatement', 'Program', 'SwitchStatement', 'CatchClause',
        'ForStatement', 'ForInStatement', 'ForOfStatement', 'StaticBlock', 'FunctionExpression',
        'FunctionDeclaration', 'ArrowFunctionExpression', 'ClassExpression', 'ClassDeclaration'].includes(item.type));
      calls.push({node, receiver, scope, parents: parents.slice()});
    },
  });
  const mutated = calls.length > 0 && mayMutateAudioWorklet(ast);
  return calls.flatMap(({node, receiver, scope, parents}) => {
    let host = constructor(receiver);
    if (!host && receiver.type === 'Identifier') {
      // ES module closures retain their original lexical context. Resolve the
      // nearest proven construction, then reject any intervening parameter,
      // local/hoisted declaration, catch binding, class name or loop binding.
      // Classic scripts retain their conservative same-block route: sloppy
      // eval and Annex B declarations can introduce additional bindings.
      if (ast.sourceType !== 'module') host = bindings.get(scope)?.get(receiver.name);
      else for (let index = parents.length - 1; index >= 0; index--) {
        const candidate = bindings.get(parents[index])?.get(receiver.name);
        if (!candidate) continue;
        if (!isIdentifierShadowedAtAncestors(receiver.name, parents.slice(index + 1))) host = candidate;
        break;
      }
    }
    if (host && !mutated && !boundAt(node, audioWorkletMethod)) return [{node, host}];
    onUnknown?.(node);
    return [];
  });
}

/** Worklets use their own module map. Retain host rejection of import(). */
export function audioWorkletImports(ast, reject) {
  walk.simple(ast, {MetaProperty(node) {
    if (node.meta.name === 'import') reject('WORKLET_URL', 'Observable worklet module URLs require the original host route');
  }});
  const dependencies = [];
  for (const node of ast.body) {
    if (!['ImportDeclaration', 'ExportAllDeclaration', 'ExportNamedDeclaration'].includes(node.type) || !node.source) continue;
    if (node.attributes?.length) reject('WORKLET_IMPORT', 'Typed worklet imports require the original host route');
    dependencies.push(node);
  }
  return dependencies;
}
