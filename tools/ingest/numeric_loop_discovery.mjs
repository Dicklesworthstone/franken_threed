/**
 * Candidate discovery only, not a closure or termination proof. Follow source
 * statement containers without entering another function's execution scope.
 * When immutableHelpers is supplied, follow direct calls into those declaration
 * bodies as well. This is still NOT a binding/closure proof: shadowed, mutable,
 * captured, recursive and non-scalar calls must pass the actual compiler.
 * Every discovered function still passes whole-function numeric compilation.
 */
import {isNumericForEachCall, isNumericReductionCall, isNumericSearchCall,
  numericForEachCallbackBody, numericReductionCallbackBody, isNumericBooleanExpression} from './numeric_typed_array_ops.mjs';

// A method spelling only proposes a candidate. Actual receiver types, method
// identities, lexical scope and effects must still pass compiler/host guards.
export function isNumericBulkCall(node) {
  return node?.type === 'CallExpression' && !node.optional &&
    node.callee.type === 'MemberExpression' && !node.callee.optional &&
    !node.callee.computed && ['set', 'fill', 'copyWithin', 'reduce', 'reduceRight', 'forEach',
      'some', 'every', 'find', 'findIndex', 'findLast', 'findLastIndex'].includes(node.callee.property.name);
}

// includeBulk is explicit so legacy single-entry package selection is stable.
export function hasNumericLoop(body, immutableHelpers = null, includeBulk = false) {
  const pending = [body], visited = new Set();
  while (pending.length) {
    const node = pending.pop();
    if (!node || visited.has(node)) continue;
    visited.add(node);
    if (['ForStatement', 'ForOfStatement', 'WhileStatement', 'DoWhileStatement'].includes(node.type)) return true;
    if (includeBulk && isNumericBulkCall(node.type === 'ExpressionStatement' ? node.expression : node)) return true;
    if (immutableHelpers) {
      // Never treat a nested declaration/callback/class as source execution.
      // Follow only explicitly supplied immutable module helper declarations;
      // visited makes mutual/self recursion finite without admitting recursion.
      if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression',
        'ClassDeclaration', 'ClassExpression'].includes(node.type)) continue;
      if (node.type === 'CallExpression' && !node.optional && node.callee.type === 'Identifier') {
        const helper = immutableHelpers.get(node.callee.name);
        if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'].includes(helper?.type)) pending.push(helper.body);
      }
      for (const value of Object.values(node)) {
        if (Array.isArray(value)) {
          for (const child of value) if (child && typeof child.type === 'string') pending.push(child);
        } else if (value && typeof value.type === 'string') pending.push(value);
      }
    } else if (node.type === 'BlockStatement') {
      for (const statement of node.body) pending.push(statement);
    } else if (node.type === 'IfStatement') {
      pending.push(node.consequent, node.alternate);
    }
  }
  return false;
}

/** Infer speculative array slots through local references and helper arguments.
 * This is a name-based overapproximation, NOT a lexical/type/alias proof. The
 * compiler independently resolves every binding and rejects invalid reference
 * flow. Dependencies include every source of a mutable local, including swaps,
 * conditional selection and assignments syntactically after the first access.
 * The bounded helper graph and finite local worklists converge even on cycles;
 * recursive helper execution itself remains a compiler refusal.
 */
export function discoverNumericArrayParameters(fn, immutableHelpers = new Map()) {
  const graph = new Map(), pending = [fn];
  // Only branch VALUES propose references. A selector is numeric control, not
  // another possible array source. Unsupported expression shapes propose none.
  function references(node) {
    const names = [], pending = [node];
    while (pending.length) {
      const value = pending.pop();
      if (value?.type === 'Identifier') names.push(value.name);
      else if (value?.type === 'ConditionalExpression') pending.push(value.consequent, value.alternate);
      else if (value?.type === 'CallExpression' && !value.optional &&
          value.callee.type === 'MemberExpression' && !value.callee.optional &&
          !value.callee.computed && ['subarray', 'keys', 'values', 'entries'].includes(value.callee.property.name))
        pending.push(value.callee.object);
    }
    return names;
  }
  while (pending.length && graph.size < 65) {
    const current = pending.pop();
    if (graph.has(current)) continue;
    const positions = new Map(current.params.flatMap((param, index) =>
      param.type === 'Identifier' ? [[param.name, index]] : []));
    const record = {positions, arrays:new Set(), calls:[], dependencies:new Map(), required:new Set()};
    graph.set(current, record);
    const bindingKey = (name, scope) => scope?.get(name) ?? name;
    const scopedReferences = (value, scope) => references(value).map(name => bindingKey(name, scope));
    function depend(binding, value, scope) {
      if (binding?.type !== 'Identifier') return;
      const key = bindingKey(binding.name, scope);
      if (!record.dependencies.has(key)) record.dependencies.set(key, new Set());
      for (const name of scopedReferences(value, scope)) record.dependencies.get(key).add(name);
    }
    // Callback declarations belong to another execution scope. Unique keys
    // preserve aliases inside it without confusing a shadowed outer parameter
    // with the callback's scalar value/index or lexical local of the same name.
    function lexicalScope(scope, statements) {
      const result = new Map(scope);
      for (const statement of statements) if (statement?.type === 'VariableDeclaration')
        for (const declaration of statement.declarations) if (declaration.id.type === 'Identifier')
          result.set(declaration.id.name, Symbol(declaration.id.name));
      return result;
    }
    const nodes = [{node:current.body, scope:null}];
    while (nodes.length) {
      let {node, scope} = nodes.pop();
      if (!node || ['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression',
        'ClassDeclaration', 'ClassExpression'].includes(node.type)) continue;
      if (scope) {
        if (node.type === 'BlockStatement') scope = lexicalScope(scope, node.body);
        else if (node.type === 'ForStatement') scope = lexicalScope(scope, [node.init]);
        else if (node.type === 'ForOfStatement') scope = lexicalScope(scope, [node.left]);
        else if (node.type === 'SwitchStatement') {
          nodes.push({node:node.discriminant, scope});
          const cases = lexicalScope(scope, node.cases.flatMap(item => item.consequent));
          for (const item of node.cases) nodes.push({node:item, scope:cases});
          continue;
        }
      }
      const visibleReferences = value => scopedReferences(value, scope);
      if (node.type === 'VariableDeclarator') depend(node.id, node.init, scope);
      if (node.type === 'AssignmentExpression' && node.operator === '=') depend(node.left, node.right, scope);
      if (node.type === 'MemberExpression' && node.object.type === 'Identifier')
        record.required.add(bindingKey(node.object.name, scope));
      if (node.type === 'ForOfStatement')
        for (const name of visibleReferences(node.right)) record.required.add(name);
      // Receivers may be borrowed/conditional expressions without a direct
      // subscript elsewhere. Trace each possible base through the same graph.
      if (isNumericBulkCall(node))
        for (const name of visibleReferences(node.callee.object)) record.required.add(name);
      // set's source may never be subscripted elsewhere, including through
      // aliases and reordered helper parameters. Treat it as a required view.
      if (isNumericBulkCall(node) && node.callee.property.name === 'set')
        for (const name of visibleReferences(node.arguments[0])) record.required.add(name);
      if (node.type === 'CallExpression' && node.callee.type === 'MemberExpression' &&
          !node.callee.computed && node.callee.property.name === 'subarray')
        for (const name of visibleReferences(node.callee.object)) record.required.add(name);
      if (isNumericReductionCall(node) || isNumericForEachCall(node) || isNumericSearchCall(node)) {
        const callback = node.arguments[0], iteration = !isNumericReductionCall(node);
        const body = iteration ? numericForEachCallbackBody(callback) : numericReductionCallbackBody(callback);
        if (body) {
          const callbackScope = new Map(scope);
          callback.params.forEach(param => callbackScope.set(param.name, Symbol(param.name)));
          const receiver = callback.params[iteration ? 2 : 3];
          if (receiver) record.dependencies.set(callbackScope.get(receiver.name), new Set(visibleReferences(node.callee.object)));
          nodes.push({node:body, scope:callbackScope});
        }
      }
      if (node.type === 'CallExpression' && !node.optional && node.callee.type === 'Identifier' && !scope?.has(node.callee.name)) {
        const callee = immutableHelpers.get(node.callee.name);
        if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'].includes(callee?.type)) {
          record.calls.push({callee, arguments:node.arguments.map(visibleReferences)});
          if (!graph.has(callee)) pending.push(callee);
        }
      }
      for (const value of Object.values(node)) {
        if (Array.isArray(value)) {
          for (const child of value) if (child && typeof child.type === 'string') nodes.push({node:child, scope});
        } else if (value && typeof value.type === 'string') nodes.push({node:value, scope});
      }
    }
  }
  function require(record, names) {
    const pending = [...names];
    let changed = false;
    while (pending.length) {
      const name = pending.pop();
      if (record.required.has(name)) continue;
      record.required.add(name);
      const position = record.positions.get(name);
      if (position !== undefined && !record.arrays.has(position)) {
        record.arrays.add(position); changed = true;
      }
      pending.push(...(record.dependencies.get(name) ?? []));
    }
    return changed;
  }
  for (const record of graph.values()) {
    const names = record.required; record.required = new Set();
    require(record, names);
  }
  let changed;
  do {
    changed = false;
    for (const record of graph.values()) for (const call of record.calls) {
      for (const index of graph.get(call.callee)?.arrays ?? [])
        changed = require(record, call.arguments[index] ?? []) || changed;
    }
  } while (changed);
  const {positions, arrays} = graph.get(fn);
  return new Set([...positions].filter(([, index]) => arrays.has(index)).map(([name]) => name));
}

/** Propose flag slots through control tests, local aliases and closed helpers.
 * These bounded, name-based hints are not a type proof: each proposed complete
 * signature still compiles independently and receives strict runtime guards.
 * Numeric uses prune candidates; aliases and helper forwarding propagate both
 * requirements. No combinations of all scalar types are enumerated here.
 */
export function discoverNumericBooleanParameters(fn, immutableHelpers = new Map()) {
  const graph = new Map(), pending = [fn];
  let visited = 0, edges = 0;
  // Only source values forward a scalar type. Comparisons produce a new Boolean
  // and member reads a new Number; neither forwards its operand/receiver type.
  function references(node) {
    const names = [], nodes = [node];
    while (nodes.length) {
      if (++visited > 32768) return [];
      const value = nodes.pop();
      if (value?.type === 'Identifier') names.push(value.name);
      else if (value?.type === 'ConditionalExpression') nodes.push(value.consequent, value.alternate);
      else if (value?.type === 'LogicalExpression') nodes.push(value.left, value.right);
      else if (value?.type === 'UnaryExpression') nodes.push(value.argument);
    }
    return names;
  }
  while (pending.length) {
    const current = pending.pop();
    if (graph.has(current)) continue;
    if (graph.size === 65 || visited > 32768 || edges > 32768) return new Set();
    const record = {fn:current, boolean:new Set(), number:new Set(), dependencies:new Map(), calls:[]};
    graph.set(current, record);
    const mark = (kind, value) => { for (const name of references(value)) record[kind].add(name); };
    const bind = (target, value) => {
      if (target?.type !== 'Identifier') return;
      if (!record.dependencies.has(target.name)) record.dependencies.set(target.name, new Set());
      for (const name of references(value)) {
        if (++edges > 32768) return;
        record.dependencies.get(target.name).add(name);
      }
      if (isNumericBooleanExpression(value)) record.boolean.add(target.name);
    };
    const nodes = [current.body];
    while (nodes.length) {
      if (++visited > 32768 || edges > 32768) return new Set();
      const node = nodes.pop();
      if (!node || ['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression',
        'ClassDeclaration', 'ClassExpression'].includes(node.type)) continue;
      if (['IfStatement', 'WhileStatement', 'DoWhileStatement', 'ForStatement', 'ConditionalExpression'].includes(node.type))
        mark('boolean', node.test);
      if (node.type === 'UnaryExpression') mark(node.operator === '!' ? 'boolean' : 'number', node.argument);
      if (node.type === 'VariableDeclarator') bind(node.id, node.init);
      if (node.type === 'AssignmentExpression') {
        if (node.operator === '=') bind(node.left, node.right);
        else { mark('number', node.left); mark('number', node.right); }
        if (node.left.type === 'MemberExpression') mark('number', node.right);
      }
      if (node.type === 'UpdateExpression') mark('number', node.argument);
      if (node.type === 'MemberExpression' && node.computed) mark('number', node.property);
      if (node.type === 'BinaryExpression') {
        if (['===', '!=='].includes(node.operator)) {
          if (isNumericBooleanExpression(node.left)) mark('boolean', node.right);
          if (isNumericBooleanExpression(node.right)) mark('boolean', node.left);
        } else { mark('number', node.left); mark('number', node.right); }
      }
      if (node.type === 'CallExpression' && !node.optional) {
        const callee = node.callee.type === 'Identifier' ? immutableHelpers.get(node.callee.name) : null;
        if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'].includes(callee?.type)) {
          record.calls.push({callee, arguments:node.arguments.map(references)});
          if (!graph.has(callee)) pending.push(callee);
        } else if (node.callee.type === 'MemberExpression' && node.callee.object.name === 'Math') {
          for (const arg of node.arguments) mark('number', arg);
        }
        // Callback-local shadows may overpropose a signature, but cannot admit
        // it. The compiler restores exact lexical scopes and scalar types.
        if (isNumericReductionCall(node) || isNumericForEachCall(node) || isNumericSearchCall(node)) {
          const callback = node.arguments[0];
          const body = isNumericReductionCall(node) ? numericReductionCallbackBody(callback) : numericForEachCallbackBody(callback);
          if (body) nodes.push(body);
        }
      }
      for (const value of Object.values(node)) {
        if (Array.isArray(value)) {
          for (const child of value) if (child && typeof child.type === 'string') nodes.push(child);
        } else if (value && typeof value.type === 'string') nodes.push(value);
      }
    }
  }
  function require(record, kind, names) {
    let changed = false;
    const pending = [...names];
    while (pending.length) {
      const name = pending.pop();
      if (record[kind].has(name)) continue;
      record[kind].add(name); changed = true;
      pending.push(...(record.dependencies.get(name) ?? []));
    }
    return changed;
  }
  for (const record of graph.values()) for (const kind of ['boolean', 'number']) {
    const names = record[kind]; record[kind] = new Set(); require(record, kind, names);
  }
  let changed;
  do {
    changed = false;
    for (const record of graph.values()) for (const call of record.calls) {
      const callee = graph.get(call.callee);
      for (const kind of ['boolean', 'number']) callee.fn.params.forEach((param, index) => {
        if (callee[kind].has(param.name)) changed = require(record, kind, call.arguments[index] ?? []) || changed;
      });
    }
  } while (changed);
  const record = graph.get(fn);
  return new Set(fn.params.filter(param => record.boolean.has(param.name) && !record.number.has(param.name)).map(param => param.name));
}

// Shared bounded proposals for public arguments and read-only captures. Always
// keep the unchanged Number signature first at the caller. An aggregate hint
// and individual slots avoid enumerating the power set of scalar signatures.
export function numericBooleanParameterProfiles(names, parameterTypes, booleans) {
  const positions = names.flatMap((name, index) => booleans.has(name) && parameterTypes[index] === 'f64' ? [index] : []);
  return positions.length ? [positions, ...positions.map(index => [index])].slice(0, 16)
    .map(group => parameterTypes.map((type, index) => group.includes(index) ? 'boolean' : type)) : [];
}
