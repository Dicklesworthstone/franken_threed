/**
 * Close a bounded, acyclic graph of numeric JavaScript helpers into private Wasm
 * functions. No arbitrary host calls, source evaluation, captures or implicit
 * conversions are admitted. Named native Math imports share the root's guarded
 * binding. Checked callers may pass typed-array views by private pointer and
 * intrinsic length; each storage signature gets a bounded native specialization.
 * Each call evaluates arguments once, left to right;
 * a helper owns its scalar parameters and lexical locals, just as in JavaScript.
 * Number bitwise operations share the kernel's exact modulo-2^32 lowering.
 * With the caller's general-control contract, helper for/while/do-while bodies
 * spend the SAME private invocation budget as the entry point. Helpers neither
 * reset that budget nor invoke application code. Abrupt completion and lexical scopes
 * remain source ordered. Numeric calls return a Number on every path; void
 * helpers are admitted only where the caller discards the result.
 */
import * as acorn from 'acorn';
import { compileTypedArrayOperation, compileTypedArrayReduction, compileTypedArrayForEach,
  compileTypedArraySearch, isNumericBooleanSearchCall, isNumericBooleanExpression } from './numeric_typed_array_ops.mjs';
import { createArrayReferenceCompiler, createArrayValueIteration, arrayIterationShape, arrayPointer, arrayLength, reboundArrayParameters } from './numeric_array_references.mjs';
import { compileNumericSwitch, numericSwitchBindings } from './numeric_switch.mjs';
import { BITWISE_OPS, INTEGER_ARRAY_LAYOUTS, emitBitwiseBinary, emitBitwiseNot,
  emitToUint32, emitToUint8Clamp } from './numeric_integer.mjs';

const F64 = 0x7c;
const I32 = 0x7f;
const OPS = Object.freeze({ '+': 0xa0, '-': 0xa1, '*': 0xa2, '/': 0xa3 });
const COMPARE = Object.freeze({ '===': 0x61, '!==': 0x62, '<': 0x63, '>': 0x64, '<=': 0x65, '>=': 0x66 });
function u32(value) {
  const bytes = [];
  do { const byte = value & 0x7f; value >>>= 7; bytes.push(byte | (value ? 0x80 : 0)); } while (value);
  return bytes;
}
const get = local => [0x20, ...u32(local)];
const set = local => [0x21, ...u32(local)];
function number(value) {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setFloat64(0, value, true);
  return [0x44, ...bytes];
}

/**
 * helperSources maps immutable lexical function names to their declarations.
 * The caller is responsible for proving that these are the actual bindings at
 * the call site. The module specializer does this after linking, rejecting eval
 * and every statically mutable binding. Only reachable helpers are inspected.
 * Defined function/type ordinal zero belongs to the caller's array-loop entry;
 * the Math linker accounts for imported function indices before serialization.
 */
export function createScalarHelperCompiler(helperSources, fail, intrinsics = null, control = null, checkedArrays = false) {
  if (!(helperSources instanceof Map)) fail('helperSources must be a Map of immutable function declarations', null, 'INVALID_KERNEL_SOURCE');
  const entries = [];
  const compiled = new Map();
  const active = new Set();
  let sourceBytes = 0;
  let statementCount = 0;

  function returnExpressions(fn) {
    const pending = [fn.body], results = [];
    while (pending.length) {
      const node = pending.pop();
      if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression',
        'ClassDeclaration', 'ClassExpression'].includes(node.type)) continue;
      if (node.type === 'ReturnStatement' && node.argument) results.push(node.argument);
      for (const value of Object.values(node)) {
        if (Array.isArray(value)) {
          for (const child of value) if (child && typeof child.type === 'string') pending.push(child);
        } else if (value && typeof value.type === 'string') pending.push(value);
      }
    }
    return results;
  }

  function requireHelper(name, callNode, parameterTypes) {
    if (!control && parameterTypes.includes('boolean')) fail('Boolean helper parameters require generalControl', callNode);
    const key = JSON.stringify([name, parameterTypes]);
    if (active.has(name)) fail(`Recursive scalar helper ${name} is not closed`, callNode);
    if (compiled.has(key)) return compiled.get(key);
    if (!helperSources.has(name)) fail(`Unresolved scalar helper ${name}`, callNode);
    if (entries.length >= 64 || active.size >= 32) fail('Scalar helper graph exceeds the function/depth limit', callNode);
    const source = helperSources.get(name);
    if (typeof source !== 'string' || source.length > 65536 || (sourceBytes += source.length) > 262144) {
      fail('Reachable scalar helper sources exceed the source limit', callNode);
    }
    let ast;
    try { ast = acorn.parse(source, { ecmaVersion: 'latest', sourceType: 'module', locations: true }); }
    catch (error) { fail(`Invalid scalar helper ${name}: ${error.message}`, callNode); }
    const declaration = ast.body[0];
    const fn = declaration?.type === 'ExportNamedDeclaration' ? declaration.declaration : declaration;
    if (ast.body.length !== 1 || fn?.type !== 'FunctionDeclaration' || fn.id?.name !== name ||
        fn.async || fn.generator || fn.params.length > 64 || fn.params.some(param => param.type !== 'Identifier')) {
      fail(`Helper ${name} must be one named synchronous scalar function without defaults/destructuring`, callNode);
    }
    if (parameterTypes.length !== fn.params.length) fail(`Scalar helper ${name} argument count differs from its declaration`, callNode);
    // Number and Boolean results remain separate at every use site; no Boolean
    // may enter numeric arithmetic or storage merely because the ABI uses f64.
    const results = returnExpressions(fn);
    // Classify returns in their real lexical scopes while compiling the body.
    // A Boolean local cannot be classified from the return's syntax alone.
    const resultType = !results.length ? 'void' : null;
    const wasmTypes = parameterTypes.flatMap(type => ['f64', 'boolean'].includes(type) ? [F64] : [I32, I32]);
    const entry = { name, arity: fn.params.length, index: entries.length + 1, body: null,
      parameterTypes, wasmTypes, resultType,
      effects: parameterTypes.map(() => ({ read: false, write: false })) };
    entries.push(entry);
    compiled.set(key, entry);
    active.add(name);
    try { entry.body = compileFunction(fn, entry); }
    finally { active.delete(name); }
    return entry;
  }

  function callResult(node, shadowed, parameterTypes) {
    if (node.optional || node.callee.type !== 'Identifier' || shadowed ||
        node.arguments.some(arg => arg.type === 'SpreadElement'))
      fail('Scalar calls require an unshadowed direct immutable helper binding and positional numbers', node);
    if (!checkedArrays && parameterTypes.some(type => !['f64', 'boolean'].includes(type)))
      fail('Typed-array helpers require checkedIndexing', node);
    const entry = requireHelper(node.callee.name, node, parameterTypes);
    return {resultType:entry.resultType, resultParameter:entry.resultParameter};
  }
  const callResultType = (node, shadowed, parameterTypes) => callResult(node, shadowed, parameterTypes).resultType;

  function call(node, emitArgument, shadowed = false, owner = null, loopDepth = 0, resolveArray = null, resultUsed = true, booleanArgument = () => false) {
    if (node.optional || node.callee.type !== 'Identifier' || shadowed ||
        node.arguments.some(arg => arg.type === 'SpreadElement')) {
      fail('Scalar calls require an unshadowed direct immutable helper binding and positional numbers', node);
    }
    const arrays = node.arguments.map(arg => resolveArray?.(arg) ?? null);
    if (!checkedArrays && arrays.some(Boolean)) fail('Typed-array helpers require checkedIndexing', node);
    const parameterTypes = arrays.map((array, index) => array?.type ?? (booleanArgument(node.arguments[index]) ? 'boolean' : 'f64'));
    const entry = requireHelper(node.callee.name, node, parameterTypes);
    if (resultUsed && (entry.resultType === 'void' || entry.resultType === 'array' ||
        (entry.resultType === 'boolean' && resultUsed !== 'predicate')))
      fail('A void, Boolean or borrowed-array helper call cannot be used as a Number', node);
    // Count lexical loop nesting THROUGH calls, not just within each function.
    // Acyclic helpers compile once, but every call site's nesting is checked.
    if (control) control.checkDepth(loopDepth + entry.loopDepth, node);
    if (owner) {
      owner.loopDepth = Math.max(owner.loopDepth, loopDepth + entry.loopDepth);
      owner.work += entry.work;
      owner.depth = Math.max(owner.depth, entry.depth + 1);
      if (owner.work > 4096 || owner.depth > 32) fail('Scalar helper expanded call graph exceeds the work/depth limit', node);
    }
    if (node.arguments.length !== entry.arity) fail(`Scalar helper ${entry.name} argument count differs from its declaration`, node);
    // Pointer/length pairs refer to the caller's SAME transaction storage.
    // Never repack a view or publish from a helper. Propagate effects through
    // every call site, including repeated use of a cached specialization.
    const argumentsCode = node.arguments.flatMap((arg, index) => {
      const array = arrays[index];
      if (!array) return emitArgument(arg);
      array.mark(entry.effects[index]);
      return [...(array.setup ?? []), ...arrayPointer(array), ...arrayLength(array)];
    });
    return [...argumentsCode, ...(intrinsics ? intrinsics.localCall(entry.index) : [0x10, ...u32(entry.index)]),
      ...(!resultUsed && entry.resultType !== 'void' ? [0x1a] : [])];
  }

  function compileFunction(fn, owner) {
    owner.work = 1;
    owner.depth = 1;
    owner.loopDepth = 0;
    let environment = new Map();
    let nextParameter = 0;
    fn.params.forEach((param, position) => {
      if (environment.has(param.name)) fail('Scalar helper parameters must be distinct', param);
      const type = owner.parameterTypes[position], index = nextParameter++;
      if (type === 'f64' || type === 'boolean') environment.set(param.name, { index, mutable: true, boolean: type === 'boolean' });
      else {
        if (!['f32[]', 'f64[]', ...Object.keys(INTEGER_ARRAY_LAYOUTS)].includes(type))
          fail('Unsupported helper array storage', param);
        const effect = owner.effects[position];
        environment.set(param.name, { type, index, lengthIndex: nextParameter++, parameterIndex:position, mutable: false,
          mark({ read, write }) { effect.read ||= read || write; effect.write ||= write; } });
      }
    });
    let localCount = 0, loopDepth = 0, controlDepth = 0, callbackReturnDepth = null, callbackPredicate = null, callbackResult = null;
    const loopControls = [];
    function lookup(node, writing = false, allowBoolean = false) {
      if (node?.type !== 'Identifier' || !environment.has(node.name)) fail('Scalar helpers cannot access captured or non-scalar bindings', node);
      const binding = environment.get(node.name);
      if (binding === null) fail(`Helper binding ${node.name} is used before initialization`, node);
      if (binding.type) fail('Typed-array references cannot be reassigned, escaped or coerced to Numbers', node);
      if (binding.boolean && !allowBoolean) fail('Boolean helper bindings cannot be used as Numbers', node);
      if (writing && !binding.mutable) fail(`Cannot assign to constant helper binding ${node.name}`, node);
      return binding.index;
    }
    const allocateLocal = () => owner.wasmTypes.length + localCount++;
    function resolveArray(node) {
      const binding = node?.type === 'Identifier' ? environment.get(node.name) : null;
      return binding?.type ? binding : null;
    }
    const arrayReferences = createArrayReferenceCompiler({resolveArray, allocateLocal, condition, expression, control, fail, enabled:checkedArrays});
    const arrayArgument = node => arrayReferences.argument(node);
    function booleanExpression(node, depth = 0) {
      if (depth > 128) fail('Boolean helper argument nesting exceeds the admitted bound', node);
      return !!control && isNumericBooleanExpression(node, (name, callNode) =>
        callResultType(callNode, environment.has(name), callNode.arguments.map(arg => arrayReferences.type(arg) ??
          (booleanExpression(arg, depth + 1) ? 'boolean' : 'f64'))) === 'boolean',
      depth, name => environment.get(name)?.boolean === true);
    }
    function helperCall(node, depth = 0, resultUsed = true) {
      return call(node, arg => booleanExpression(arg) ? [...condition(arg, depth + 1), 0xb8] : expression(arg, depth + 1),
        environment.has(node.callee.name), owner, loopDepth, arrayArgument, resultUsed, booleanExpression);
    }
    const reboundParameters = reboundArrayParameters(fn, owner.parameterTypes), referenceInitializers = [];
    for (const param of fn.params) if (reboundParameters.has(param.name)) {
      const reference = arrayReferences.declare(param, true);
      environment.set(param.name, reference.binding);
      referenceInitializers.push(...reference.bytes);
    }
    function resultExpression(node) {
      let value = node, forwarded = false;
      if (control && node.type === 'CallExpression' && node.callee.type === 'Identifier') {
        const result = callResult(node, environment.has(node.callee.name),
          node.arguments.map(arg => arrayReferences.type(arg) ?? (booleanExpression(arg) ? 'boolean' : 'f64')));
        if (result.resultType === 'array') { value = node.arguments[result.resultParameter]; forwarded = true; }
      }
      const array = control ? resolveArray(value) : null;
      // A helper's result tag is its formal argument position, never a pointer.
      // Forwarding translates that tag to THIS function's unchanged parameter;
      // execute the actual call once before producing the caller's result tag.
      if (array && !array.reference && Number.isInteger(array.parameterIndex)) {
        if (owner.resultType === null) { owner.resultType = 'array'; owner.resultParameter = array.parameterIndex; }
        if (owner.resultType !== 'array' || owner.resultParameter !== array.parameterIndex)
          fail('Borrowed helper returns must name one unchanged parameter', node);
        return [...(forwarded ? helperCall(node, 0, false) : []), ...number(array.parameterIndex)];
      }
      if (forwarded) fail('Borrowed helper results must forward one unchanged parameter', node);
      const type = booleanExpression(node) ? 'boolean' : 'f64';
      if (owner.resultType === null) owner.resultType = type;
      if (owner.resultType !== type) fail('Helper returns cannot mix Number, Boolean or borrowed-array results', node);
      return type === 'boolean' ? [...condition(node), 0xb8] : expression(node);
    }
    function target(node, depth = 0) {
      const array = node?.type === 'MemberExpression' && !node.optional && node.computed
        ? resolveArray(node.object) : null;
      if (!array) fail('Helper array access requires a typed-array parameter', node);
      const value = expression(node.property, depth + 1), local = allocateLocal();
      // The check precedes RHS effects, uses THIS view's length, and does not
      // truncate a fractional/NaN/infinite subscript into a different property.
      const setup = [...value, ...set(local), ...get(local), ...number(0), 0x66,
        ...get(local), ...arrayLength(array), 0xb8, 0x63, 0x71,
        ...get(local), ...get(local), 0x9d, 0x61, 0x71,
        0x45, 0x04, 0x40, 0x00, 0x0b];
      const integer = INTEGER_ARRAY_LAYOUTS[array.type];
      const alignment = integer?.alignment ?? (array.type === 'f64[]' ? 3 : 2);
      return { array, integer, alignment, setup, address: [...arrayPointer(array),
        ...get(local), 0xab, 0x41, alignment, 0x74, 0x6a] };
    }
    function load(access, prepared = false) {
      const { array, integer, alignment } = access;
      array.mark({ read: true });
      return [...(prepared ? [] : access.setup), ...access.address,
        ...(integer ? [integer.load, alignment, 0, integer.signed ? 0xb7 : 0xb8]
          : array.type === 'f32[]' ? [0x2a, 2, 0, 0xbb] : [0x2b, 3, 0])];
    }
    function store(access, value) {
      const { array, integer, alignment } = access;
      array.mark({ read: true, write: true });
      const payload = integer ? (array.type === 'u8c[]' ? emitToUint8Clamp : emitToUint32)(value, allocateLocal) : value;
      return [...access.setup, ...access.address, ...payload,
        ...(integer ? [integer.store, alignment, 0]
          : array.type === 'f32[]' ? [0xb6, 0x38, 2, 0] : [0x39, 3, 0])];
    }
    function binary(operator, left, right) {
      if (['%', '**'].includes(operator) && !intrinsics)
        fail('Number remainder and exponentiation require the numeric host contract', fn);
      return intrinsics?.operator(operator, left, right)
        ?? emitBitwiseBinary(operator, left, right, () => owner.wasmTypes.length + localCount++)
        ?? [...left, ...right, OPS[operator]];
    }
    function reduction(node, depth) {
      return compileTypedArrayReduction(node, {resolveArray,
        expression:arg => expression(arg, depth + 1), allocateLocal, control, fail, loopDepth, owner,
        compileCallback(callback, body, values) {
          const parent = environment, parentDepth = controlDepth, parentReturn = callbackReturnDepth,
            parentPredicate = callbackPredicate, parentResult = callbackResult;
          environment = new Map(parent); loopDepth++;
          callback.params.forEach((param, index) => environment.set(param.name,
            index === 3 ? values[index] : {index:values[index], mutable:true}));
          try {
            if (body.type !== 'BlockStatement') return expression(body, depth + 1);
            controlDepth += 3; callbackReturnDepth = controlDepth - 1;
            callbackPredicate = null; callbackResult = values[0];
            return [0x02, 0x40, ...block(body.body, depth + 1).bytes, 0x0b, ...get(callbackResult)];
          } finally {
            environment = parent; loopDepth--; controlDepth = parentDepth; callbackReturnDepth = parentReturn;
            callbackPredicate = parentPredicate; callbackResult = parentResult;
          }
        },
      });
    }
    function forEach(node, depth) {
      return compileTypedArrayForEach(node, {resolveArray, allocateLocal, control, fail, loopDepth, owner,
        compileCallback(callback, body, values) {
          const parent = environment, parentDepth = controlDepth, parentReturn = callbackReturnDepth,
            parentPredicate = callbackPredicate, parentResult = callbackResult;
          environment = new Map(parent); loopDepth++;
          controlDepth += 3; callbackReturnDepth = controlDepth - 1; callbackPredicate = null; callbackResult = null;
          callback.params.forEach((param, index) => environment.set(param.name,
            index === 2 ? values[index] : {index:values[index], mutable:true}));
          try { return block(body.type === 'BlockStatement' ? body.body
            : [{type:'ExpressionStatement', expression:body}], depth + 1).bytes; }
          finally {
            environment = parent; loopDepth--; controlDepth = parentDepth; callbackReturnDepth = parentReturn;
            callbackPredicate = parentPredicate; callbackResult = parentResult;
          }
        },
      });
    }
    function search(node, depth) {
      return compileTypedArraySearch(node, {resolveArray, allocateLocal, control, fail, loopDepth, owner,
        compileCallback(callback, body, values, predicate) {
          const parent = environment, parentDepth = controlDepth, parentReturn = callbackReturnDepth,
            parentPredicate = callbackPredicate, parentResult = callbackResult;
          environment = new Map(parent); loopDepth++;
          controlDepth += 3; callbackReturnDepth = controlDepth - 1; callbackPredicate = predicate; callbackResult = null;
          callback.params.forEach((param, index) => environment.set(param.name,
            index === 2 ? values[index] : {index:values[index], mutable:true}));
          try { return block(body.type === 'BlockStatement' ? body.body
            : [{type:'ReturnStatement', argument:body}], depth + 1).bytes; }
          finally {
            environment = parent; loopDepth--; controlDepth = parentDepth; callbackReturnDepth = parentReturn;
            callbackPredicate = parentPredicate; callbackResult = parentResult;
          }
        },
      });
    }
    function mutationExpression(node, depth) {
      const update = node.type === 'UpdateExpression' && ['++', '--'].includes(node.operator);
      const assignment = node.type === 'AssignmentExpression' &&
        ['=', '+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>=', '>>>='].includes(node.operator);
      if (!update && !assignment) return null;
      const destination = update ? node.argument : node.left;
      if (destination.type === 'Identifier') {
        const local = lookup(destination, true);
        if (update) {
          const previous = allocateLocal();
          return [...get(local), ...set(previous), ...get(previous), ...number(1), OPS[node.operator[0]],
            ...set(local), ...get(node.prefix ? local : previous)];
        }
        const value = expression(node.right, depth + 1);
        return [...(node.operator === '=' ? value : binary(node.operator.slice(0, -1), get(local), value)),
          ...set(local), ...get(local)];
      }
      const access = target(destination, depth), value = allocateLocal();
      const remember = [0x22, ...u32(value)]; // retain the Number before store conversion
      const payload = update
        ? [...load(access, true), ...(node.prefix ? [] : remember), ...number(1), OPS[node.operator[0]],
          ...(node.prefix ? remember : [])]
        : [...(node.operator === '=' ? expression(node.right, depth + 1)
          : binary(node.operator.slice(0, -1), load(access, true), expression(node.right, depth + 1))), ...remember];
      return [...store(access, payload), ...get(value)];
    }
    function expression(node, depth = 0) {
      if (!node || depth > 128) fail('Scalar helper expression exceeds the nesting limit', node);
      if (node.type === 'Literal' && typeof node.value === 'number') return number(node.value);
      if (node.type === 'Identifier') return get(lookup(node));
      if (node.type === 'MemberExpression') {
        const constant = intrinsics?.constant(node, environment.has('Math') || helperSources.has('Math'));
        if (constant) return constant;
        const array = resolveArray(node.object);
        if (array && !node.optional && !node.computed && node.property.name === 'length')
          return [...arrayLength(array), 0xb8];
        return load(target(node, depth));
      }
      const mutation = mutationExpression(node, depth);
      if (mutation) return mutation;
      if (node.type === 'SequenceExpression') {
        return [...node.expressions.slice(0, -1).flatMap(value => [...expression(value, depth + 1), 0x1a]),
          ...expression(node.expressions.at(-1), depth + 1)];
      }
      if (node.type === 'UnaryExpression' && ['+', '-', '~'].includes(node.operator)) {
        const operand = expression(node.argument, depth + 1);
        if (node.operator === '~') return emitBitwiseNot(operand, () => owner.wasmTypes.length + localCount++);
        return [...operand, ...(node.operator === '-' ? [0x9a] : [])];
      }
      if (node.type === 'BinaryExpression' &&
          (Object.hasOwn(OPS, node.operator) || Object.hasOwn(BITWISE_OPS, node.operator) ||
            intrinsics && ['%', '**'].includes(node.operator))) {
        return binary(node.operator, expression(node.left, depth + 1), expression(node.right, depth + 1));
      }
      if (node.type === 'LogicalExpression' && ['&&', '||'].includes(node.operator)) {
        const value = allocateLocal();
        const left = expression(node.left, depth + 1), right = expression(node.right, depth + 1);
        // The result is an operand Number; only the branch test uses truthiness.
        // A skipped right operand must neither mutate staged arrays nor trap.
        return [...left, ...set(value), ...number(0), ...get(value), 0x99, 0x63,
          0x04, F64, ...(node.operator === '||' ? get(value) : right), 0x05,
          ...(node.operator === '||' ? right : get(value)), 0x0b];
      }
      if (node.type === 'ConditionalExpression') {
        return [...condition(node.test, depth + 1), 0x04, F64,
          ...expression(node.consequent, depth + 1), 0x05, ...expression(node.alternate, depth + 1), 0x0b];
      }
      if (node.type === 'CallExpression') {
        if (isNumericBooleanSearchCall(node)) fail('Boolean search results cannot be used as Numbers', node);
        const searched = search(node, depth);
        if (searched) return searched;
        const reduced = reduction(node, depth);
        if (reduced) return reduced;
        const intrinsic = intrinsics?.call(node, arg => expression(arg, depth + 1),
          environment.has('Math') || helperSources.has('Math'), () => owner.wasmTypes.length + localCount++);
        if (intrinsic) return intrinsic;
        return helperCall(node, depth);
      }
      fail(`Scalar helper expression ${node.type} is not closed`, node);
    }
    function condition(node, depth = 0) {
      if (!node || depth > 128) fail('Scalar helper predicate exceeds the nesting limit', node);
      if (node.type === 'Literal' && typeof node.value === 'boolean') return [0x41, Number(node.value)];
      if (node.type === 'Identifier' && environment.get(node.name)?.boolean)
        return [...get(lookup(node, false, true)), 0xab];
      if (isNumericBooleanSearchCall(node)) return [...search(node, depth), 0xab];
      if (node.type === 'CallExpression' && node.callee.type === 'Identifier')
        return [...number(0), ...helperCall(node, depth, 'predicate'), 0x99, 0x63];
      if (node.type === 'BinaryExpression' && Object.hasOwn(COMPARE, node.operator)) {
        if (['===', '!=='].includes(node.operator)) {
          const left = booleanExpression(node.left), right = booleanExpression(node.right);
          if (left && right) return [...condition(node.left, depth + 1), ...condition(node.right, depth + 1), node.operator === '===' ? 0x46 : 0x47];
          if (left || right) return [...(left ? condition(node.left, depth + 1) : expression(node.left, depth + 1)), 0x1a,
            ...(right ? condition(node.right, depth + 1) : expression(node.right, depth + 1)), 0x1a, 0x41, Number(node.operator === '!==')];
        }
        return [...expression(node.left, depth + 1), ...expression(node.right, depth + 1), COMPARE[node.operator]];
      }
      if (node.type === 'UnaryExpression' && node.operator === '!') return [...condition(node.argument, depth + 1), 0x45];
      if (node.type === 'LogicalExpression' && node.operator === '&&') {
        return [...condition(node.left, depth + 1), 0x04, I32, ...condition(node.right, depth + 1), 0x05, 0x41, 0, 0x0b];
      }
      if (node.type === 'LogicalExpression' && node.operator === '||') {
        return [...condition(node.left, depth + 1), 0x04, I32, 0x41, 1, 0x05, ...condition(node.right, depth + 1), 0x0b];
      }
      if (node.type === 'ConditionalExpression') {
        return [...condition(node.test, depth + 1), 0x04, I32,
          ...condition(node.consequent, depth + 1), 0x05, ...condition(node.alternate, depth + 1), 0x0b];
      }
      return [...number(0), ...expression(node, depth + 1), 0x99, 0x63];
    }
    function effects(node, depth) {
      if (!node) return [];
      if (depth > 128) fail('Scalar helper effects exceed the nesting limit', node);
      if (node.type === 'SequenceExpression') {
        return node.expressions.flatMap(item => effects(item, depth + 1));
      }
      return block([{ type: 'ExpressionStatement', expression: node }], depth + 1).bytes;
    }
    function compileLoop(node, depth) {
      if (!control) fail('Scalar helper loops require generalControl', node);
      const parent = environment;
      environment = new Map(parent);
      loopDepth++;
      owner.loopDepth = Math.max(owner.loopDepth, loopDepth);
      try {
        control.recordLoop(node, loopDepth, fn.id.name);
        // The initializer's TDZ covers ALL its declarations. Its bindings live
        // through test/body/update, but a body's shadow cannot leak into update.
        let initial, predicate, beforeBody = [], update;
        if (node.type === 'ForOfStatement') {
          const shape = arrayIterationShape(node, fail);
          for (const {id} of shape.bindings) environment.set(id.name, null);
          const reference = arrayReferences.declare(shape.source, false);
          if (!reference) fail('Helper value iteration requires a closed typed-array view', node.right);
          const iterator = createArrayValueIteration(reference.binding, allocateLocal, shape.kind);
          for (const {id, value} of shape.bindings) {
            const local = allocateLocal();
            environment.set(id.name, {index:local, mutable:shape.mutable});
            beforeBody.push(...iterator[value], ...set(local));
          }
          control.methods.add(shape.method);
          initial = [...reference.bytes, ...iterator.initial];
          predicate = iterator.predicate;
          update = iterator.update;
        } else {
          initial = node.init?.type === 'VariableDeclaration'
            ? block([node.init], depth + 1, true).bytes : effects(node.init, depth + 1);
          predicate = node.test ? condition(node.test) : [0x41, 1];
        }
        const parentDepth = controlDepth;
        loopControls.push({ breakDepth: parentDepth, continueDepth: parentDepth + 2 });
        controlDepth += 3;
        let body;
        try { body = block(node.body.type === 'BlockStatement' ? node.body.body : [node.body], depth + 1); }
        finally { controlDepth = parentDepth; loopControls.pop(); }
        update ??= effects(node.update, depth + 1);
        const postTest = node.type === 'DoWhileStatement';
        const test = [...predicate, 0x45, 0x0d, 1];
        return {
          bytes: [...initial, 0x02, 0x40, 0x03, 0x40,
            ...(postTest ? [] : test), ...control.enterLoop(), ...beforeBody,
            0x02, 0x40, ...body.bytes, 0x0b, ...update,
            ...(postTest ? test : []), 0x0c, 0, 0x0b, 0x0b],
          // Conservatively allow a loop to exit. A numeric return after the
          // loop is required unless the surrounding branches already return.
          // Break/continue are consumed HERE, never treated as function returns.
          completions: new Set(['normal', ...(body.completions.has('return') ? ['return'] : [])]),
        };
      } finally { loopDepth--; environment = parent; }
    }
    function block(statements, depth = 0, retainScope = false) {
      if (depth > 128) fail('Scalar helper statements exceed the nesting limit', fn);
      const parent = environment;
      environment = new Map(parent);
      const declared = new Set();
      const bytes = [];
      // Track abrupt completion through branches. A return syntactically AFTER
      // an unconditional break/continue does not establish a numeric result.
      const completions = new Set(['normal']);
      const advance = next => {
        if (completions.delete('normal')) for (const kind of next) completions.add(kind);
      };
      try {
        // Install the whole block's TDZ before compiling any initializer or call.
        for (const statement of statements) {
          if (statement.type !== 'VariableDeclaration') continue;
          if (!['const', 'let'].includes(statement.kind)) fail('Scalar helpers require lexical locals', statement);
          for (const variable of statement.declarations) {
            if (variable.id.type !== 'Identifier' || !variable.init || declared.has(variable.id.name)) {
              fail('Scalar helper locals must be distinct initialized identifiers', variable);
            }
            declared.add(variable.id.name);
            environment.set(variable.id.name, null);
          }
        }
        const child = node => block(node.type === 'BlockStatement' ? node.body : [node], depth + 1);
        for (const statement of statements) {
          if (++statementCount > 4096) fail('Reachable scalar helpers exceed the statement limit', statement);
          if (statement.type === 'VariableDeclaration') {
            for (const variable of statement.declarations) {
              const reference = arrayReferences.declare(variable.init, statement.kind === 'let');
              if (reference) {
                environment.set(variable.id.name, reference.binding);
                bytes.push(...reference.bytes);
                continue;
              }
              const boolean = booleanExpression(variable.init);
              const value = boolean ? [...condition(variable.init), 0xb8] : expression(variable.init);
              const index = owner.wasmTypes.length + localCount++;
              environment.set(variable.id.name, { index, mutable: statement.kind === 'let', boolean });
              bytes.push(...value, ...set(index));
            }
          } else if (statement.type === 'ReturnStatement') {
            if (callbackReturnDepth !== null) {
              if (callbackResult !== null && !statement.argument) fail('Reduction callbacks require numeric returns', statement);
              bytes.push(...(callbackResult !== null ? [...expression(statement.argument), ...set(callbackResult)]
                : callbackPredicate === null ? effects(statement.argument, depth + 1)
                : [...(statement.argument ? condition(statement.argument) : [0x41, 0]), 0xb8, ...set(callbackPredicate)]),
                0x0c, ...u32(controlDepth - 1 - callbackReturnDepth));
            }
            else {
              if (owner.resultType !== 'void' && !statement.argument) fail('Numeric helper returns cannot mix with void returns', statement);
              bytes.push(...(statement.argument ? resultExpression(statement.argument) : []), 0x0f);
            }
            advance(['return']);
          } else if (statement.type === 'BlockStatement') {
            const nested = child(statement);
            bytes.push(...nested.bytes);
            advance(nested.completions);
          } else if (statement.type === 'IfStatement') {
            const predicate = condition(statement.test);
            controlDepth++;
            let consequent, alternate;
            try {
              consequent = child(statement.consequent);
              alternate = statement.alternate ? child(statement.alternate) : null;
            } finally { controlDepth--; }
            bytes.push(...predicate, 0x04, 0x40, ...consequent.bytes);
            if (alternate) bytes.push(0x05, ...alternate.bytes);
            bytes.push(0x0b);
            advance([...consequent.completions, ...(alternate?.completions ?? ['normal'])]);
          } else if (control && ['ForStatement', 'ForOfStatement', 'WhileStatement', 'DoWhileStatement'].includes(statement.type)) {
            const nested = compileLoop(statement, depth);
            bytes.push(...nested.bytes);
            advance(nested.completions);
          } else if (control && statement.type === 'SwitchStatement') {
            const discriminant = expression(statement.discriminant);
            const parent = environment, parentDepth = controlDepth;
            environment = new Map(parent);
            loopControls.push({breakDepth:parentDepth});
            controlDepth += 2;
            try {
              for (const name of numericSwitchBindings(statement, fail)) environment.set(name, null);
              const nested = compileNumericSwitch(statement, {discriminant, expression, allocateLocal,
                compileCase:branch => block(branch.consequent, depth + 1),
              });
              bytes.push(...nested.bytes);
              advance(nested.completions);
            } finally { environment = parent; controlDepth = parentDepth; loopControls.pop(); }
          } else if (control && ['BreakStatement', 'ContinueStatement'].includes(statement.type)) {
            const target = statement.type === 'BreakStatement' ? loopControls.at(-1)
              : loopControls.findLast(target => target.continueDepth !== undefined);
            if (statement.label || !target) fail('Helper loop control requires an enclosing loop and no label', statement);
            const label = statement.type === 'BreakStatement' ? target.breakDepth : target.continueDepth;
            bytes.push(0x0c, ...u32(controlDepth - 1 - label));
            advance([statement.type === 'BreakStatement' ? 'break' : 'continue']);
          } else if (control && statement.type === 'EmptyStatement') {
            // Empty bodies/for clauses still spend credit at the body boundary.
          } else {
            const update = statement.type === 'ExpressionStatement' ? statement.expression : null;
            const iteration = forEach(update, depth);
            if (iteration) { bytes.push(...iteration); continue; }
            const searched = search(update, depth);
            if (searched) { bytes.push(...searched, 0x1a); continue; }
            const bulk = compileTypedArrayOperation(update, {resolveArray:arrayArgument, expression, allocateLocal,
              control, fail, loopDepth, owner});
            const reduced = bulk ? null : reduction(update, depth);
            if (bulk) { bytes.push(...bulk); }
            else if (reduced) { bytes.push(...reduced, 0x1a); }
            else if (update?.type === 'CallExpression' && update.callee.type === 'Identifier') {
              bytes.push(...helperCall(update, depth, false));
            } else if (control && update?.type === 'SequenceExpression') {
              bytes.push(...effects(update, depth + 1));
            } else if (update?.type === 'UpdateExpression' && ['++', '--'].includes(update.operator)) {
              if (update.argument.type === 'MemberExpression') {
                const access = target(update.argument);
                bytes.push(...store(access, binary(update.operator[0], load(access, true), number(1))));
                continue;
              }
              const local = lookup(update.argument, true);
              bytes.push(...get(local), ...number(1), OPS[update.operator[0]], ...set(local));
            } else if (update?.type === 'AssignmentExpression' &&
                ['=', '+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>=', '>>>='].includes(update.operator)) {
              if (update.left.type === 'MemberExpression') {
                const access = target(update.left), value = expression(update.right);
                bytes.push(...store(access, update.operator === '=' ? value
                  : binary(update.operator.slice(0, -1), load(access, true), value)));
                continue;
              }
              const reference = resolveArray(update.left);
              if (reference) {
                bytes.push(...arrayReferences.rebind(reference, update));
                continue;
              }
              const local = lookup(update.left, true, true), boolean = environment.get(update.left.name).boolean;
              if (boolean && (update.operator !== '=' || !booleanExpression(update.right)))
                fail('Boolean helper bindings require Boolean simple assignments', update);
              const value = boolean ? [...condition(update.right), 0xb8] : expression(update.right);
              bytes.push(...(update.operator === '=' ? value
                : binary(update.operator.slice(0, -1), get(local), value)), ...set(local));
            } else if (callbackReturnDepth !== null && update) {
              bytes.push(...expression(update), 0x1a);
            } else {
              fail(`Scalar helper statement ${statement.type} is not closed`, statement);
            }
          }
        }
        return { bytes, completions, returns: completions.size === 1 && completions.has('return') };
      } finally { if (!retainScope) environment = parent; }
    }
    const body = block(fn.body.body);
    arrayReferences.finish();
    if (owner.resultType !== 'void' && !body.returns) fail(`Scalar helper ${fn.id.name} must return a value on every path`, fn);
    // Every reachable path returns. unreachable makes the result type explicit
    // to the Wasm validator even when all returns occur in nested if branches.
    return [...(localCount ? [1, ...u32(localCount), F64] : [0]), ...referenceInitializers, ...body.bytes, ...(owner.resultType !== 'void' ? [0x00] : []), 0x0b];
  }

  return {
    call,
    callResult,
    callResultType,
    finish() {
      return {
        types: entries.map(entry => [0x60, ...u32(entry.wasmTypes.length), ...entry.wasmTypes,
          ...(entry.resultType !== 'void' ? [1, F64] : [0])]),
        functions: entries.map(entry => u32(entry.index)),
        bodies: entries.map(entry => {
          const body = intrinsics ? intrinsics.link(entry.body) : entry.body;
          return [...u32(body.length), ...body];
        }),
        // Build-time provenance only: internal calls do not change the host ABI.
        helpers: Object.freeze(entries.map(({ name, arity, parameterTypes, resultType, resultParameter }) => Object.freeze({
          name, arity, ...(parameterTypes.some(type => type !== 'f64') || resultType !== 'f64'
            ? { parameterTypes: Object.freeze([...parameterTypes]), resultType } : {}),
          ...(resultType === 'array' ? {resultParameter} : {}),
        }))),
      };
    },
  };
}
