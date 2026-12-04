/**
 * Closed f64 update-island compiler. This emits executable Wasm, not a route label.
 *
 * Admitted shape: scalar setup/state, one or more ordered counted loops, arithmetic
 * and fixed-stride Float32Array/Float64Array updates, including conditionals.
 * Scalar accumulators and a final numeric return execute in source iteration order.
 * Closed numeric helpers execute as private Wasm functions. Checked helpers may
 * take typed arrays, preserving their own view bounds and shared transaction. No arbitrary host calls,
 * escapes, implicit numeric conversions or arithmetic reassociation.
 * Number bitwise operators use explicit modulo-2^32 lowering, returning f64.
 * Runtime shape/ownership guards live in numeric_kernel_runtime.mjs. This narrow
 * opt-in ABI is not proof of whole-application closure or a speedup claim.
 */
import * as acorn from 'acorn';
import { compileTypedArrayOperation, compileTypedArrayReduction, compileTypedArrayForEach,
  compileTypedArraySearch, isNumericBooleanSearchCall, isNumericBooleanExpression } from './numeric_typed_array_ops.mjs';
import { createArrayReferenceCompiler, createArrayValueIteration, arrayIterationShape, arrayPointer, arrayLength, reboundArrayParameters } from './numeric_array_references.mjs';
import { compileNumericSwitch, numericSwitchBindings } from './numeric_switch.mjs';
import { createScalarHelperCompiler } from './numeric_helpers.mjs';
import { createMathIntrinsicCompiler } from './numeric_intrinsics.mjs';
import { BITWISE_OPS, INTEGER_ARRAY_LAYOUTS, emitBitwiseBinary, emitBitwiseNot,
  emitToUint32, emitToUint8Clamp } from './numeric_integer.mjs';

export const NUMERIC_KERNEL_SECTION = 'f3d.numeric-kernel';
const F64 = 0x7c;
const I32 = 0x7f;
const OPS = Object.freeze({ '+': 0xa0, '-': 0xa1, '*': 0xa2, '/': 0xa3 });
const COMPARE = Object.freeze({ '===': 0x61, '!==': 0x62, '<': 0x63, '>': 0x64, '<=': 0x65, '>=': 0x66 });
const DEFAULT_MAX_PAGES = 1024;

export class NumericKernelCompileError extends Error {
  constructor(code, message, node = null) {
    super(`${code}: ${message}`);
    this.name = 'NumericKernelCompileError';
    this.code = code;
    this.span = node ? {
      start: node.start, end: node.end,
      line: node.loc?.start.line, column: node.loc?.start.column,
    } : null;
  }
}

function fail(message, node, code = 'KERNEL_NOT_CLOSED') {
  throw new NumericKernelCompileError(code, message, node);
}

function u32(value) {
  const bytes = [];
  do {
    const byte = value & 0x7f;
    value >>>= 7;
    bytes.push(byte | (value ? 0x80 : 0));
  } while (value);
  return bytes;
}

function vector(items) { return [...u32(items.length), ...items.flat()]; }
function text(value) {
  const bytes = new TextEncoder().encode(value);
  return [...u32(bytes.length), ...bytes];
}
function section(id, bytes) { return [id, ...u32(bytes.length), ...bytes]; }
function get(local) { return [0x20, ...u32(local)]; }
function set(local) { return [0x21, ...u32(local)]; }
function number(value) {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setFloat64(0, value, true);
  return [0x44, ...bytes];
}
function member(node, object, property, computed) {
  return node?.type === 'MemberExpression' && !node.optional &&
    node.computed === computed && node.object.type === 'Identifier' &&
    node.object.name === object && node.property.type === 'Identifier' &&
    node.property.name === property;
}

/**
 * Compile a single source function into a standalone Wasm module. Admitted
 * native Math operations use fixed-signature, guarded host imports. Number
 * remainder/exponentiation use private operator imports without a Math binding.
 * parameterTypes is positional: 'f32[]', 'f64[]' or scalar 'f64'. A matching
 * manifest is embedded in the module, so runtime ABI metadata cannot drift from
 * a separately loaded JSON sidecar. The returned bytes are deterministic.
 * helperSources optionally maps proven immutable lexical bindings to scalar
 * function declarations. Only reachable, acyclic, capture-free helpers compile.
 * checkedIndexing permits typed-array parameters with the same element layouts
 * as the root, numeric returns and discarded-value void helper calls. Views share
 * staging/alias order across all calls, and only the root may publish results.
 * These sources must match the original function's actual lexical environment;
 * specializeNumericModule establishes that proof for linked application code.
 * allowMath additionally requires a runtime resolveMath closure for the actual
 * shared lexical Math binding. Missing/changed bindings retain JavaScript.
 * checkedIndexing admits arbitrary numeric subscripts and source-ordered
 * gathers/scatters. ABI v9 adds i8/u8/u8c/i16/i32 arrays and integer outputs;
 * u8c[] denotes Uint8ClampedArray. Integer stores use ECMAScript conversion,
 * not trapping or saturating Wasm truncation. Existing v7 artifacts retain
 * their bytecode when only floats and read-only u16/u32 are used. Each executed
 * access checks its own view before conversion. The host packs full accessed
 * views and publishes no writes if any check traps. No check-elision or SIMD
 * independence is inferred; colliding scatters must remain ordered.
 * structuredLoops additionally admits nested counted loops with Number indices,
 * runtime bounds and constant positive steps (ascending or descending). Their
 * combined body entries are capped by maxNestedIterations per invocation.
 * Exhaustion traps before publication, so the existing host retains original
 * JavaScript exactly once. This is a native loop, not source unrolling, and
 * neither the array ABI nor the synchronous execution boundary changes.
 * This mode also supports unlabeled break/continue and early returns. A
 * numeric-returning kernel needs a final numeric return; a void kernel may
 * return only without a value. Skipped stores retain their original contents.
 * In generalControl, reachable scalar helpers may contain the same native
 * for/while/do-while control, including early returns and break/continue. Root
 * and helper bodies share ONE maxIterations counter per run; helper calls do
 * not reset it. The counter is private Wasm state, reset by the entry prologue.
 * Calls from predicates, initializers and final returns share the same budget.
 * generalControl opts into ABI v8 and implies both checkedIndexing and
 * structuredLoops. It admits straight-line numeric bodies and for/while/do-while
 * anywhere in closed numeric control flow, including scalar-only functions, dynamic ranges/steps and
 * loop-variable assignments. ALL loop bodies share maxIterations credits.
 * Tests, updates, lexical scopes and abrupt completion keep source ordering.
 * No synthetic array bound, index truncation, source unrolling or partial result
 * is substituted for the original program. An exhausted call retains the whole
 * original function (which may itself be nonterminating); this is not a sandbox.
 */
export function compileNumericKernel(source, {
  parameterTypes,
  helperSources = new Map(),
  allowMath = false,
  generalControl = false,
  checkedIndexing = generalControl,
  structuredLoops = generalControl,
  maxIterations = 1000000,
  maxNestedIterations = 1000000,
  sourceName = '<numeric-kernel>',
  maxMemoryPages = DEFAULT_MAX_PAGES,
} = {}) {
  if (typeof source !== 'string' || source.length > 65536) {
    fail('Source must be a string of at most 65536 characters', null, 'INVALID_KERNEL_SOURCE');
  }
  if (!Number.isInteger(maxMemoryPages) || maxMemoryPages < 1 || maxMemoryPages > 16384) {
    fail('maxMemoryPages must be between 1 and 16384', null, 'INVALID_KERNEL_ABI');
  }
  if (typeof allowMath !== 'boolean') fail('allowMath must be a boolean', null, 'INVALID_KERNEL_ABI');
  if (typeof checkedIndexing !== 'boolean') fail('checkedIndexing must be a boolean', null, 'INVALID_KERNEL_ABI');
  if (typeof structuredLoops !== 'boolean' || (structuredLoops && !checkedIndexing)) {
    fail('structuredLoops must be a boolean and requires checkedIndexing', null, 'INVALID_KERNEL_ABI');
  }
  if (!Number.isInteger(maxNestedIterations) || maxNestedIterations < 1 || maxNestedIterations > 1000000000) {
    fail('maxNestedIterations must be between 1 and 1000000000', null, 'INVALID_KERNEL_ABI');
  }
  if (typeof generalControl !== 'boolean' || (generalControl && (!checkedIndexing || !structuredLoops))) {
    fail('generalControl must be a boolean and requires checkedIndexing and structuredLoops', null, 'INVALID_KERNEL_ABI');
  }
  if (!Number.isInteger(maxIterations) || maxIterations < 1 || maxIterations > 1000000000) {
    fail('maxIterations must be between 1 and 1000000000', null, 'INVALID_KERNEL_ABI');
  }
  const arrayTypes = checkedIndexing ? ['f32[]', 'f64[]', ...Object.keys(INTEGER_ARRAY_LAYOUTS)] : ['f32[]', 'f64[]'];
  let ast;
  try {
    ast = acorn.parse(source, { ecmaVersion: 'latest', sourceType: 'module', locations: true });
  } catch (error) {
    fail(error.message, null, 'INVALID_KERNEL_SOURCE');
  }
  if (ast.body.length !== 1) fail('Expected exactly one function declaration', ast);
  const declaration = ast.body[0];
  const fn = declaration.type === 'ExportNamedDeclaration' ? declaration.declaration : declaration;
  if (fn?.type !== 'FunctionDeclaration' || !fn.id || fn.async || fn.generator) {
    fail('Only named synchronous non-generator functions are admitted', declaration);
  }
  if (!Array.isArray(parameterTypes) || parameterTypes.length !== fn.params.length ||
      parameterTypes.length > 64 ||
      parameterTypes.some(type => type !== 'f64' && !(generalControl && type === 'boolean') && !arrayTypes.includes(type))) {
    fail('Supply one numeric ABI type per parameter (at most 64); integer arrays require checkedIndexing', fn, 'INVALID_KERNEL_ABI');
  }
  const params = new Map();
  fn.params.forEach((param, index) => {
    if (param.type !== 'Identifier' || params.has(param.name)) {
      fail('Parameters must be distinct identifiers without defaults or destructuring', param);
    }
    params.set(param.name, { name: param.name, type: parameterTypes[index], index });
  });
  const tailReturn = fn.body.body.at(-1)?.type === 'ReturnStatement' ? fn.body.body.at(-1) : null;
  const resultNode = generalControl && !tailReturn?.argument ? null : tailReturn;
  const loops = generalControl ? [] : fn.body.body.filter(node => node.type === 'ForStatement');
  if (loops.length > 16) fail('Numeric pipeline exceeds the 16-pass limit', fn.body);
  const pipeline = loops.length > 1;
  const loopPosition = fn.body.body.length - (resultNode ? 2 : 1);
  const prelude = generalControl ? [] : fn.body.body.slice(0, loopPosition);
  const loop = generalControl ? { body: fn.body } : pipeline ? loops[0] : fn.body.body[loopPosition];
  if (!generalControl && !pipeline && (loop?.type !== 'ForStatement' || prelude.some(node => node.type !== 'VariableDeclaration'))) {
    fail('Function body must contain scalar declarations followed by one counted for loop', fn.body);
  }
  if (resultNode && !resultNode.argument) fail('Final return must be a numeric expression', resultNode);
  const bounds = new Map();
  // v7 appends every array's intrinsic length in parameter order. Unlike the
  // prefix ABI, an indirect access is checked against its OWN view, not the
  // loop bound or the shared Wasm allocation. Legacy signatures are unchanged.
  if (checkedIndexing) for (const param of params.values()) {
    if (arrayTypes.includes(param.type)) bounds.set(param.name, params.size + bounds.size);
  }
  const passes = new Map(loops.map(node => {
    const init = node.init;
    if (init?.type !== 'VariableDeclaration' || init.kind !== 'let' || init.declarations.length !== 1) {
      fail('Loop must initialize a fresh let index to zero', init || node);
    }
    const binding = init.declarations[0];
    if (binding.id.type !== 'Identifier' || binding.init?.type !== 'Literal' || binding.init.value !== 0) {
      fail('Loop index must be an identifier initialized to zero', binding);
    }
    const indexName = binding.id.name;
    if (params.has(indexName)) fail('Loop index must not shadow a parameter', binding);
    const bound = node.test?.right;
    const boundParam = params.get(bound?.object?.name);
    if (node.test?.type !== 'BinaryExpression' || node.test.operator !== '<' ||
        node.test.left.type !== 'Identifier' || node.test.left.name !== indexName ||
        !arrayTypes.includes(boundParam?.type) || !member(bound, boundParam.name, 'length', false)) {
      fail('Loop condition must be index < arrayParameter.length', node.test || node);
    }
    const update = node.update;
    let loopStride;
    if (update?.type === 'UpdateExpression' && update.operator === '++' &&
        update.argument.type === 'Identifier' && update.argument.name === indexName) {
      loopStride = 1;
    } else if (update?.type === 'AssignmentExpression' && update.operator === '+=' &&
        update.left.type === 'Identifier' && update.left.name === indexName &&
        update.right.type === 'Literal' && Number.isInteger(update.right.value) &&
        update.right.value >= 1 && update.right.value <= 16) {
      loopStride = update.right.value;
    } else {
      fail('Loop must increment the index by a constant stride between 1 and 16', update || node);
    }
    if (!bounds.has(boundParam.name)) bounds.set(boundParam.name, params.size + bounds.size);
    return [node, { indexName, boundParam, loopStride, countLocal: bounds.get(boundParam.name) }];
  }));
  // Lengths are separate guarded arguments; each pass owns a fresh zero-initialized
  // index local even when the source reuses the same lexical index name.
  let nextIndex = params.size + bounds.size;
  for (const pass of passes.values()) pass.indexLocal = nextIndex++;
  const temporaryBase = nextIndex;
  let { indexName, boundParam, loopStride, countLocal, indexLocal } = passes.get(loop) ?? { indexName: null };
  if (pipeline) indexName = null;

  const intrinsics = createMathIntrinsicCompiler(allowMath, fail);
  // A direct scalar call can reach a loop-bearing helper. In that case all
  // functions share private global 0, reset on EACH entry (also after a trap).
  // This scan only chooses storage, never proves closure or inspects unused
  // helper sources. Helper-free programs retain their original local counter,
  // bytecode and deterministic package hashes; Math member calls need no global.
  const sharedLoopBudget = generalControl && (() => {
    const pending = [fn.body];
    while (pending.length) {
      const node = pending.pop();
      if (node.type === 'CallExpression' && node.callee.type === 'Identifier') return true;
      for (const value of Object.values(node)) {
        if (Array.isArray(value)) {
          for (const child of value) if (child && typeof child.type === 'string') pending.push(child);
        } else if (value && typeof value.type === 'string') pending.push(value);
      }
    }
    return false;
  })();
  const control = generalControl ? {
    methods: new Set(),
    charge(count) {
      if (!sharedLoopBudget && generalFuel === null) generalFuel = temporaryBase + temporaryCount++;
      const read = sharedLoopBudget ? [0x23, 0] : get(generalFuel);
      const write = sharedLoopBudget ? [0x24, 0] : set(generalFuel);
      return [...read, ...count, 0xa0, ...number(maxIterations), 0x64, 0x04, 0x40, 0x00, 0x0b,
        ...read, ...count, 0xa0, ...write];
    },
    enterLoop() {
      const read = sharedLoopBudget ? [0x23, 0] : get(generalFuel);
      const write = sharedLoopBudget ? [0x24, 0] : set(generalFuel);
      return [...read, ...number(maxIterations), 0x66, 0x04, 0x40, 0x00, 0x0b,
        ...read, ...number(1), 0xa0, ...write];
    },
    checkDepth(depth, node) {
      if (depth > 8) fail('General control exceeds the 8-level loop/call nesting limit', node);
      maxGeneralDepth = Math.max(maxGeneralDepth, depth);
    },
    recordLoop(node, depth, functionName = null) {
      if (controlLoops.length >= 64) fail('General control exceeds the 64-loop limit', node);
      this.checkDepth(depth, node);
      controlLoops.push(Object.freeze({
        kind: node.type === 'CallExpression' ? `typed-array-${node.callee.property.name}` : node.type === 'ForOfStatement' ? 'for-of' : node.type === 'DoWhileStatement' ? 'do-while' : node.type === 'WhileStatement' ? 'while' : 'for',
        depth, ...(functionName ? { functionName } : {}),
        sourceSpan: Object.freeze({ start: node.start, end: node.end,
          line: node.loc?.start.line, column: node.loc?.start.column }),
      }));
    },
  } : null;
  const helperCompiler = createScalarHelperCompiler(helperSources, fail, intrinsics, control, checkedIndexing);
  let resultType = !resultNode ? 'void' : null, resultParameter = null;
  let temporaries = new Map();
  let temporaryCount = 0;
  let statementCount = 0;
  let nestedCount = 0, nestedDepth = 0, maxNestedDepth = 0, nestedFuel = null;
  const nestedIndices = new Set();
  const loopControls = [];
  const controlLoops = [];
  let generalDepth = 0, maxGeneralDepth = 0, generalFuel = null;
  let controlDepth = 0, callbackReturnDepth = null, callbackPredicate = null, callbackResult = null;
  const mutableLocals = new Set();
  // Local types are lexical compiler facts, not Number coercions. Boolean
  // cells use f64 slots but cannot enter arithmetic or array stores. Public
  // Boolean parameters have a distinct strict runtime guard before packing.
  const booleanLocals = new Set([...params.values()].filter(param => param.type === 'boolean').map(param => param.index));
  const scalarWrites = new Set();
  const reads = new Set();
  const writes = new Set();
  const indexed = new Set();
  const indexedBounds = new Map();
  const minimumLengths = new Map();
  let inLoop = false;
  const arrayReferences = createArrayReferenceCompiler({resolveArray:helperArray,
    allocateLocal:() => temporaryBase + temporaryCount++, condition, expression, control, fail, enabled:checkedIndexing});
  function booleanExpression(node, depth = 0) {
    if (depth > 128) fail('Boolean argument nesting exceeds the admitted bound', node);
    return generalControl && isNumericBooleanExpression(node, (name, callNode) =>
      helperCompiler.callResultType(callNode, params.has(name) || temporaries.has(name) ||
        name === indexName || name === fn.id.name,
      callNode.arguments.map(arg => arrayReferences.type(arg) ?? (booleanExpression(arg, depth + 1) ? 'boolean' : 'f64'))) === 'boolean',
    depth, name => temporaries.has(name) ? booleanLocals.has(temporaries.get(name)) : params.get(name)?.type === 'boolean');
  }
  const reboundParameters = reboundArrayParameters(fn, parameterTypes), referenceInitializers = [];
  // Counted-prefix loops cache their bound. Rebinding that parameter can change
  // the next source test, so only general control may use mutable parameters.
  if (reboundParameters.size && !generalControl)
    fail('Array parameter rebinding requires generalControl', fn);
  for (const param of fn.params) if (reboundParameters.has(param.name)) {
    const reference = arrayReferences.declare(param, true);
    temporaries.set(param.name, reference.binding);
    referenceInitializers.push(...reference.bytes);
  }
  const arrayParameter = (node, writing = false, depth = 0) => {
    const param = helperArray(node?.object);
    if (!arrayTypes.includes(param?.type) || node?.type !== 'MemberExpression' ||
        node.optional || !node.computed || node.object.type !== 'Identifier') {
      fail('Array access must use a numeric array parameter', node);
    }
    if (checkedIndexing) {
      const value = expression(node.property, depth + 1);
      const local = temporaryBase + temporaryCount++;
      // Numeric -0 becomes the property key "0" in JS. Non-integers, NaN,
      // infinities and out-of-view indices must take the original JS path, not
      // be truncated/wrapped or read another parameter's packed memory.
      const setup = [...value, ...set(local),
        ...get(local), ...number(0), 0x66,
        ...get(local), ...arrayLength(param), 0xb8, 0x63, 0x71,
        ...get(local), ...get(local), 0x9d, 0x61, 0x71,
        0x45, 0x04, 0x40, 0x00, 0x0b]; // if !valid: unreachable (transaction abort)
      return { ...param, elementOffset: 0, checkedLocal: local, setup };
    }
    if (node.property.type === 'Literal' && Number.isInteger(node.property.value) &&
        node.property.value >= 0 && node.property.value < 65536) {
      if (writing) fail('Fixed-index uniform arrays are read-only', node);
      const minimum = node.property.value + 1;
      minimumLengths.set(param.name, Math.max(minimumLengths.get(param.name) ?? 0, minimum));
      return { ...param, elementOffset: node.property.value, fixed: true };
    }
    if (!inLoop) fail('Loop-indexed access is unavailable before the loop', node);
    let elementOffset;
    if (node.property.type === 'Identifier' && node.property.name === indexName) {
      elementOffset = 0;
    } else if (node.property.type === 'BinaryExpression' && node.property.operator === '+' &&
        node.property.left.type === 'Identifier' && node.property.left.name === indexName &&
        node.property.right.type === 'Literal' && Number.isInteger(node.property.right.value) &&
        node.property.right.value >= 0 && node.property.right.value < loopStride) {
      elementOffset = node.property.right.value;
    } else {
      fail('Array offset must be a constant within the current loop stride', node);
    }
    indexed.add(param.name);
    if (!indexedBounds.has(param.name)) indexedBounds.set(param.name, new Set());
    indexedBounds.get(param.name).add(boundParam.index);
    return { ...param, elementOffset, fixed: false };
  };
  const alignment = param => INTEGER_ARRAY_LAYOUTS[param.type]?.alignment ?? (param.type === 'f64[]' ? 3 : 2);
  const memoryOffset = param => u32(param.elementOffset * (2 ** alignment(param)));
  const address = param => param.checkedLocal !== undefined
    ? [...arrayPointer(param), ...get(param.checkedLocal), 0xab, 0x41, alignment(param), 0x74, 0x6a]
    : param.fixed ? get(param.index)
    : [...get(param.index), ...get(indexLocal), 0x41, alignment(param), 0x74, 0x6a];
  const load = (param, prepared = false) => {
    if (param.reference) param.mark({read:true});
    else reads.add(param.name);
    // JavaScript reads float32 storage as a Number. Promote before arithmetic;
    // using f32 operators here would introduce extra rounding at every operator.
    const prefix = [...(prepared ? [] : param.setup ?? []), ...address(param)];
    const integer = INTEGER_ARRAY_LAYOUTS[param.type];
    if (integer) {
      return [...prefix, integer.load, integer.alignment, ...memoryOffset(param),
        integer.signed ? 0xb7 : 0xb8]; // Sign/zero extend before Number arithmetic.
    }
    return param.type === 'f32[]'
      ? [...prefix, 0x2a, 2, ...memoryOffset(param), 0xbb] // f32.load; f64.promote_f32
      : [...prefix, 0x2b, 3, ...memoryOffset(param)]; // f64.load
  };
  function store(target, value, conditional) {
    const integer = INTEGER_ARRAY_LAYOUTS[target.type];
    const convert = target.type === 'u8c[]' ? emitToUint8Clamp : emitToUint32;
    const payload = integer ? convert(value, () => temporaryBase + temporaryCount++) : value;
    if (target.reference) target.mark({read:true, write:true});
    else writes.add(target.name);
    // Checked stores, branches and strided records leave untouched bytes that
    // must come from this invocation, not a previous private-memory contents.
    if (!target.reference && (checkedIndexing || pipeline || conditional || loopStride > 1)) reads.add(target.name);
    return [...(target.setup ?? []), ...address(target), ...payload,
      ...(integer ? [integer.store, integer.alignment]
        : target.type === 'f32[]' ? [0xb6, 0x38, 2] : [0x39, 3]), ...memoryOffset(target)];
  }
  function helperArray(node) {
    if (node?.type !== 'Identifier') return null;
    const param = temporaries.has(node.name) ? temporaries.get(node.name) : params.get(node.name);
    if (!arrayTypes.includes(param?.type)) return null;
    if (param.reference) return param;
    return { ...param, lengthIndex: bounds.get(param.name), mark(effect) {
      if (effect.read || effect.write) reads.add(param.name);
      if (effect.write) writes.add(param.name);
    } };
  }
  function helperCall(node, depth = 0, resultUsed = true) {
    return helperCompiler.call(node, arg => booleanExpression(arg)
      ? [...condition(arg, depth + 1), 0xb8] : expression(arg, depth + 1),
      params.has(node.callee.name) || temporaries.has(node.callee.name) ||
      node.callee.name === indexName || node.callee.name === fn.id.name,
      null, generalDepth, arg => arrayReferences.argument(arg), resultUsed, booleanExpression);
  }
  function binary(operator, left, right) {
    return intrinsics.operator(operator, left, right)
      ?? emitBitwiseBinary(operator, left, right, () => temporaryBase + temporaryCount++)
      ?? [...left, ...right, OPS[operator]];
  }
  function reduction(node, depth) {
    return compileTypedArrayReduction(node, {resolveArray:helperArray,
      expression:arg => expression(arg, depth + 1),
      allocateLocal:() => temporaryBase + temporaryCount++, control, fail, loopDepth:generalDepth,
      compileCallback(callback, body, values) {
        const parent = temporaries, parentDepth = controlDepth, parentReturn = callbackReturnDepth,
          parentPredicate = callbackPredicate, parentResult = callbackResult;
        temporaries = new Map(parent); generalDepth++;
        callback.params.forEach((param, index) => {
          temporaries.set(param.name, values[index]);
          if (index < 3) mutableLocals.add(values[index]);
        });
        try {
          if (body.type !== 'BlockStatement') return expression(body, depth + 1);
          controlDepth += 3; callbackReturnDepth = controlDepth - 1;
          callbackPredicate = null; callbackResult = values[0];
          return [0x02, 0x40, ...compileBlock(body.body, true, depth + 1), 0x0b, ...get(callbackResult)];
        } finally {
          temporaries = parent; generalDepth--; controlDepth = parentDepth; callbackReturnDepth = parentReturn;
          callbackPredicate = parentPredicate; callbackResult = parentResult;
        }
      },
    });
  }
  function forEach(node, depth) {
    return compileTypedArrayForEach(node, {resolveArray:helperArray,
      allocateLocal:() => temporaryBase + temporaryCount++, control, fail, loopDepth:generalDepth,
      compileCallback(callback, body, values) {
        const parent = temporaries, parentDepth = controlDepth, parentReturn = callbackReturnDepth,
          parentPredicate = callbackPredicate, parentResult = callbackResult;
        temporaries = new Map(parent); generalDepth++;
        // The emitter adds a loop-exit block, loop and callback-return block.
        controlDepth += 3; callbackReturnDepth = controlDepth - 1; callbackPredicate = null; callbackResult = null;
        callback.params.forEach((param, index) => {
          temporaries.set(param.name, values[index]);
          if (index < 2) mutableLocals.add(values[index]);
        });
        try { return compileBlock(body.type === 'BlockStatement' ? body.body
          : [{type:'ExpressionStatement', expression:body}], true, depth + 1); }
        finally {
          temporaries = parent; generalDepth--; controlDepth = parentDepth; callbackReturnDepth = parentReturn;
          callbackPredicate = parentPredicate; callbackResult = parentResult;
        }
      },
    });
  }
  function search(node, depth) {
    return compileTypedArraySearch(node, {resolveArray:helperArray,
      allocateLocal:() => temporaryBase + temporaryCount++, control, fail, loopDepth:generalDepth,
      compileCallback(callback, body, values, predicate) {
        const parent = temporaries, parentDepth = controlDepth, parentReturn = callbackReturnDepth,
          parentPredicate = callbackPredicate, parentResult = callbackResult;
        temporaries = new Map(parent); generalDepth++;
        controlDepth += 3; callbackReturnDepth = controlDepth - 1; callbackPredicate = predicate; callbackResult = null;
        callback.params.forEach((param, index) => {
          temporaries.set(param.name, values[index]);
          if (index < 2) mutableLocals.add(values[index]);
        });
        try { return compileBlock(body.type === 'BlockStatement' ? body.body
          : [{type:'ReturnStatement', argument:body}], true, depth + 1); }
        finally {
          temporaries = parent; generalDepth--; controlDepth = parentDepth; callbackReturnDepth = parentReturn;
          callbackPredicate = parentPredicate; callbackResult = parentResult;
        }
      },
    });
  }
  function resultExpression(node) {
    let value = node, forwarded = false;
    if (generalControl && node.type === 'CallExpression' && node.callee.type === 'Identifier') {
      const result = helperCompiler.callResult(node,
        params.has(node.callee.name) || temporaries.has(node.callee.name) ||
        node.callee.name === indexName || node.callee.name === fn.id.name,
        node.arguments.map(arg => arrayReferences.type(arg) ?? (booleanExpression(arg) ? 'boolean' : 'f64')));
      if (result.resultType === 'array') { value = node.arguments[result.resultParameter]; forwarded = true; }
    }
    // A borrowed result names the original argument, not its packed pointer:
    // distinct JS views may have identical buffer, offset and length. Keep
    // mutable parameters, local aliases and newly created views on the source
    // path until their reference identities have an explicit result ABI.
    const parameter = generalControl && value.type === 'Identifier' &&
      !temporaries.has(value.name) && !reboundParameters.has(value.name) ? params.get(value.name) : null;
    if (arrayTypes.includes(parameter?.type)) {
      if (resultType === null) { resultType = 'array'; resultParameter = parameter.index; }
      if (resultType !== 'array' || resultParameter !== parameter.index)
        fail('Borrowed array returns must name one unchanged parameter', node);
      return [...(forwarded ? helperCall(node, 0, false) : []), ...number(parameter.index)];
    }
    if (forwarded) fail('Borrowed helper results must return one unchanged kernel parameter', node);
    const type = booleanExpression(node) ? 'boolean' : 'f64';
    if (resultType === null) resultType = type;
    if (resultType !== type) fail('Kernel returns cannot mix Number, Boolean or borrowed-array results', node);
    return type === 'boolean' ? [...condition(node), 0xb8] : expression(node);
  }
  function mutationExpression(node, depth) {
    const update = node.type === 'UpdateExpression' && ['++', '--'].includes(node.operator);
    const assignment = node.type === 'AssignmentExpression' &&
      ['=', '+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>=', '>>>='].includes(node.operator);
    if (!update && !assignment) return null;
    const destination = update ? node.argument : node.left;
    if (destination.type === 'Identifier') {
      const local = mutableScalar(destination);
      if (booleanLocals.has(local)) fail('Numeric mutation expressions require a Number binding', node);
      scalarWrites.add(local);
      if (update) {
        const previous = temporaryBase + temporaryCount++;
        return [...get(local), ...set(previous), ...get(previous), ...number(1), OPS[node.operator[0]],
          ...set(local), ...get(node.prefix ? local : previous)];
      }
      const value = expression(node.right, depth + 1);
      return [...(node.operator === '=' ? value : binary(node.operator.slice(0, -1), get(local), value)),
        ...set(local), ...get(local)];
    }
    const target = arrayParameter(destination, true, depth);
    const value = temporaryBase + temporaryCount++;
    // Capture the expression result before storage converts it. Prefix ++ on
    // a Float32/Uint8 cell returns the Number sum, not the rounded/wrapped cell.
    // store() evaluates/checks the destination once before reading it or the RHS.
    const remember = [0x22, ...u32(value)]; // local.tee f64
    const payload = update
      ? [...load(target, true), ...(node.prefix ? [] : remember), ...number(1), OPS[node.operator[0]],
        ...(node.prefix ? remember : [])]
      : [...(node.operator === '=' ? expression(node.right, depth + 1)
        : binary(node.operator.slice(0, -1), load(target, true), expression(node.right, depth + 1))), ...remember];
    // An expression can be behind a short circuit even in a counted loop.
    // Preserve skipped destination bytes rather than treating it as dense output.
    return [...store(target, payload, true), ...get(value)];
  }
  function expression(node, depth = 0) {
    if (!node || depth > 128) fail('Expression nesting exceeds the admitted bound', node);
    if (node.type === 'Literal' && typeof node.value === 'number') return number(node.value);
    if (node.type === 'Identifier') {
      if (node.name === indexName) {
        if (!inLoop) fail('Loop index is not in scope outside the loop', node);
        return [...get(indexLocal), 0xb8]; // f64.convert_i32_u
      }
      if (temporaries.has(node.name)) {
        const local = temporaries.get(node.name);
        if (local === null) fail(`Binding ${node.name} is used before initialization`, node);
        if (local.reference) fail('Array references cannot escape or be coerced to Numbers', node);
        if (booleanLocals.has(local)) fail('Boolean bindings cannot be used as Numbers', node);
        return get(local);
      }
      const param = params.get(node.name);
      if (param?.type === 'f64') return get(param.index);
      fail(`Unresolved or non-scalar binding ${node.name}`, node);
    }
    // The bound view's intrinsic length is already guarded and cannot change
    // during a closed call over fixed, unshared buffers. Retained native Math
    // imports accept only Numbers and cannot invoke application code.
    if (pipeline || checkedIndexing) {
      const name = node.object?.name;
      const array = helperArray(node.object);
      if (array && (checkedIndexing || bounds.has(name)) && member(node, name, 'length', false))
        return [...arrayLength(array), 0xb8];
    } else if (member(node, boundParam.name, 'length', false)) return [...get(countLocal), 0xb8];
    if (node.type === 'MemberExpression') {
      const constant = intrinsics.constant(node,
        params.has('Math') || temporaries.has('Math') || indexName === 'Math' ||
        fn.id.name === 'Math' || helperSources.has('Math'));
      return constant ?? load(arrayParameter(node, false, depth));
    }
    const mutation = mutationExpression(node, depth);
    if (mutation) return mutation;
    if (node.type === 'SequenceExpression') {
      return [...node.expressions.slice(0, -1).flatMap(value => [...expression(value, depth + 1), 0x1a]),
        ...expression(node.expressions.at(-1), depth + 1)];
    }
    if (node.type === 'UnaryExpression' && ['+', '-', '~'].includes(node.operator)) {
      const operand = expression(node.argument, depth + 1);
      if (node.operator === '~') return emitBitwiseNot(operand, () => temporaryBase + temporaryCount++);
      return node.operator === '-' ? [...operand, 0x9a] : operand;
    }
    if (node.type === 'BinaryExpression' &&
        (Object.hasOwn(OPS, node.operator) || Object.hasOwn(BITWISE_OPS, node.operator) ||
          ['%', '**'].includes(node.operator))) {
      return binary(node.operator, expression(node.left, depth + 1), expression(node.right, depth + 1));
    }
    if (node.type === 'LogicalExpression' && ['&&', '||'].includes(node.operator)) {
      const value = temporaryBase + temporaryCount++;
      const left = expression(node.left, depth + 1), right = expression(node.right, depth + 1);
      // Preserve the selected Number, including -0/NaN, rather than its truth
      // value. Save the left once; Wasm's typed branch keeps right effects lazy.
      return [...left, ...set(value), ...number(0), ...get(value), 0x99, 0x63,
        0x04, F64, ...(node.operator === '||' ? get(value) : right), 0x05,
        ...(node.operator === '||' ? right : get(value)), 0x0b];
    }
    if (node.type === 'ConditionalExpression') {
      return [...condition(node.test, depth + 1), 0x04, F64,
        ...expression(node.consequent, depth + 1), 0x05,
        ...expression(node.alternate, depth + 1), 0x0b];
    }
    if (node.type === 'CallExpression') {
      if (isNumericBooleanSearchCall(node)) fail('Boolean search results cannot be used as Numbers', node);
      const searched = search(node, depth);
      if (searched) return searched;
      const reduced = reduction(node, depth);
      if (reduced) return reduced;
      const intrinsic = intrinsics.call(node, arg => expression(arg, depth + 1),
        params.has('Math') || temporaries.has('Math') || indexName === 'Math' ||
        fn.id.name === 'Math' || helperSources.has('Math'), () => temporaryBase + temporaryCount++);
      if (intrinsic) return intrinsic;
      return helperCall(node, depth);
    }
    fail(`Unsupported expression ${node.type}; calls and implicit conversions are not closed`, node);
  }

  // Predicates produce i32, while all numeric expressions stay f64. Keeping
  // these contexts separate avoids confusing JavaScript booleans with numbers
  // in strict equality, temporary bindings, and conditional result types.
  function condition(node, depth = 0) {
    if (!node || depth > 128) fail('Predicate nesting exceeds the admitted bound', node);
    if (node.type === 'Literal' && typeof node.value === 'boolean') return [0x41, Number(node.value)];
    if (node.type === 'Identifier' && temporaries.has(node.name) && booleanLocals.has(temporaries.get(node.name)))
      return [...get(temporaries.get(node.name)), 0xab];
    if (node.type === 'Identifier' && !temporaries.has(node.name) && params.get(node.name)?.type === 'boolean')
      return [...get(params.get(node.name).index), 0xab];
    if (isNumericBooleanSearchCall(node)) return [...search(node, depth), 0xab];
    if (node.type === 'CallExpression' && node.callee.type === 'Identifier')
      return [...number(0), ...helperCall(node, depth, 'predicate'), 0x99, 0x63];
    if (node.type === 'BinaryExpression' && Object.hasOwn(COMPARE, node.operator)) {
      if (['===', '!=='].includes(node.operator)) {
        const left = booleanExpression(node.left), right = booleanExpression(node.right);
        if (left && right) return [...condition(node.left, depth + 1), ...condition(node.right, depth + 1), node.operator === '===' ? 0x46 : 0x47];
        // Strict comparisons across source types have a fixed result, but both
        // operands (including helper writes) must still run in source order.
        if (left || right) return [...(left ? condition(node.left, depth + 1) : expression(node.left, depth + 1)), 0x1a,
          ...(right ? condition(node.right, depth + 1) : expression(node.right, depth + 1)), 0x1a, 0x41, Number(node.operator === '!==')];
      }
      return [...expression(node.left, depth + 1), ...expression(node.right, depth + 1), COMPARE[node.operator]];
    }
    if (node.type === 'UnaryExpression' && node.operator === '!') {
      return [...condition(node.argument, depth + 1), 0x45]; // i32.eqz
    }
    if (node.type === 'LogicalExpression' && node.operator === '&&') {
      return [...condition(node.left, depth + 1), 0x04, I32,
        ...condition(node.right, depth + 1), 0x05, 0x41, 0, 0x0b];
    }
    if (node.type === 'LogicalExpression' && node.operator === '||') {
      return [...condition(node.left, depth + 1), 0x04, I32, 0x41, 1, 0x05,
        ...condition(node.right, depth + 1), 0x0b];
    }
    if (node.type === 'ConditionalExpression') {
      return [...condition(node.test, depth + 1), 0x04, I32,
        ...condition(node.consequent, depth + 1), 0x05,
        ...condition(node.alternate, depth + 1), 0x0b];
    }
    // Numeric truthiness: 0 < abs(value) is false for both zero signs and NaN,
    // true for every other Number, and evaluates the source expression once.
    return [...number(0), ...expression(node, depth + 1), 0x99, 0x63];
  }

  function mutableScalar(node) {
    if (node?.type !== 'Identifier' || node.name === indexName || nestedIndices.has(node.name)) {
      fail('Scalar updates require a mutable local or scalar parameter, not the loop index', node);
    }
    if (temporaries.has(node.name)) {
      const local = temporaries.get(node.name);
      if (local === null) fail(`Binding ${node.name} is used before initialization`, node);
      if (!mutableLocals.has(local)) fail(`Cannot assign to constant binding ${node.name}`, node);
      return local;
    }
    const param = params.get(node.name);
    if (param?.type === 'f64' || param?.type === 'boolean') return param.index;
    fail(`Unresolved or non-scalar assignment ${node.name}`, node);
  }

  // Compile effects with discarded values in for initializers/updates and
  // comma expressions. Never reorder the arms or evaluate an update on break.
  function compileEffects(node, depth) {
    if (!node) return [];
    if (depth > 128) fail('Effect nesting exceeds the admitted bound', node);
    if (node.type === 'SequenceExpression') {
      return node.expressions.flatMap(item => compileEffects(item, depth + 1));
    }
    return compileBlock([{ type: 'ExpressionStatement', expression: node }], true, depth + 1);
  }

  function compileGeneralLoop(node, depth) {
    const parentScope = temporaries;
    temporaries = new Map(parentScope);
    generalDepth++;
    const postTest = node.type === 'DoWhileStatement';
    control.recordLoop(node, generalDepth);
    try {
      // The entire for initializer has a lexical TDZ; these bindings remain
      // visible in the test, body and update, but never leak after the loop.
      // Per-iteration environments need no heap identity: captures are refused.
      let initial, predicate, beforeBody = [], update;
      if (node.type === 'ForOfStatement') {
        const shape = arrayIterationShape(node, fail);
        if (callbackReturnDepth === null && shape.bindings.some(({id}) => params.has(id.name)))
          fail('Typed-array iteration bindings must not shadow a parameter', node);
        // for-of's binding is in TDZ even while its iterable is evaluated.
        for (const {id} of shape.bindings) temporaries.set(id.name, null);
        const reference = arrayReferences.declare(shape.source, false);
        if (!reference) fail('Value iteration requires a closed typed-array view', node.right);
        const iterator = createArrayValueIteration(reference.binding, () => temporaryBase + temporaryCount++, shape.kind);
        for (const {id, value} of shape.bindings) {
          const local = temporaryBase + temporaryCount++;
          temporaries.set(id.name, local);
          if (shape.mutable) mutableLocals.add(local);
          beforeBody.push(...iterator[value], ...set(local));
        }
        control.methods.add(shape.method);
        initial = [...reference.bytes, ...iterator.initial];
        predicate = iterator.predicate;
        update = iterator.update;
      } else {
        initial = node.init?.type === 'VariableDeclaration'
          ? compileBlock([node.init], false, depth + 1, true)
          : compileEffects(node.init, depth + 1);
        predicate = node.test ? condition(node.test) : [0x41, 1];
      }
      if (!sharedLoopBudget && generalFuel === null) generalFuel = temporaryBase + temporaryCount++;
      const body = compileLoopBody(node.body.type === 'BlockStatement' ? node.body.body : [node.body], depth + 1);
      update ??= compileEffects(node.update, depth + 1);
      const test = [...predicate, 0x45, 0x0d, 1];
      // Every loop, including outer loops and skipped-body continues, shares
      // one exact f64 body-entry counter. A false pre-test spends no credit.
      // Do/while enters once before testing; continue reaches its post-test.
      // Budget exhaustion aborts the transaction, never truncates the program.
      return [...initial, 0x02, 0x40, 0x03, 0x40,
        ...(postTest ? [] : test),
        ...control.enterLoop(), ...beforeBody,
        ...body, ...update, ...(postTest ? test : []),
        0x0c, 0, 0x0b, 0x0b];
    } finally { generalDepth--; temporaries = parentScope; }
  }

  function compileNestedLoop(node, depth) {
    if (!structuredLoops || !inLoop) fail('Nested loops require structuredLoops inside an array-bounded pass', node);
    if (++nestedCount > 64 || nestedDepth >= 8) fail('Nested loops exceed the 64-loop/8-level limit', node);
    const init = node.init;
    if (init?.type !== 'VariableDeclaration' || init.kind !== 'let' || init.declarations.length !== 1) {
      fail('Nested loops require one fresh let index', init || node);
    }
    const binding = init.declarations[0], name = binding.id.name;
    if (binding.id.type !== 'Identifier' || !binding.init || name === indexName ||
        params.has(name) || temporaries.has(name)) {
      fail('Nested loop index must not shadow an enclosing binding', binding);
    }
    if (node.test?.type !== 'BinaryExpression' || !['<', '<=', '>', '>='].includes(node.test.operator) ||
        node.test.left.type !== 'Identifier' || node.test.left.name !== name) {
      fail('Nested loop test must compare its index with a numeric bound', node.test || node);
    }
    const update = node.update;
    let step, operator;
    if (update?.type === 'UpdateExpression' && ['++', '--'].includes(update.operator) &&
        update.argument.type === 'Identifier' && update.argument.name === name) {
      step = 1; operator = update.operator[0];
    } else if (update?.type === 'AssignmentExpression' && ['+=', '-='].includes(update.operator) &&
        update.left.type === 'Identifier' && update.left.name === name &&
        update.right.type === 'Literal' && typeof update.right.value === 'number' &&
        Number.isFinite(update.right.value) && update.right.value > 0) {
      step = update.right.value; operator = update.operator[0];
    } else {
      fail('Nested loop update must add or subtract a positive numeric constant', update || node);
    }
    const parentScope = temporaries;
    temporaries = new Map(parentScope);
    temporaries.set(name, null); // The initializer is inside this binding's TDZ.
    nestedDepth++;
    maxNestedDepth = Math.max(maxNestedDepth, nestedDepth);
    nestedIndices.add(name);
    try {
      const initial = expression(binding.init), local = temporaryBase + temporaryCount++;
      temporaries.set(name, local);
      if (nestedFuel === null) nestedFuel = temporaryBase + temporaryCount++;
      const predicate = condition(node.test);
      const body = compileLoopBody(node.body.type === 'BlockStatement' ? node.body.body : [node.body], depth + 1);
      // All nested loops share one zero-initialized f64 counter per call. It
      // stays an exact integer through the configured bound. Check only after
      // a true source predicate: an empty loop spends no body-entry credit.
      // Reevaluate the source bound on every iteration; never hoist a mutable
      // local/array read. Number indices also preserve fractional starts and
      // f64 stagnation, which the budget catches instead of silently wrapping.
      return [...initial, ...set(local), 0x02, 0x40, 0x03, 0x40,
        ...predicate, 0x45, 0x0d, 1,
        ...get(nestedFuel), ...number(maxNestedIterations), 0x66, 0x04, 0x40, 0x00, 0x0b,
        ...get(nestedFuel), ...number(1), 0xa0, ...set(nestedFuel),
        ...body, ...get(local), ...number(step), OPS[operator], ...set(local),
        0x0c, 0, 0x0b, 0x0b];
    } finally {
      nestedDepth--; nestedIndices.delete(name); temporaries = parentScope;
    }
  }

  function compileLoopBody(statements, depth) {
    if (!structuredLoops) return compileBlock(statements, false, depth);
    // Both loop emitters put this body inside block/loop. A third block makes
    // continue jump to the update, not directly to the next condition. Source
    // lexical blocks do not add Wasm labels; source if-statements do.
    const parentDepth = controlDepth;
    loopControls.push({breakDepth: parentDepth, continueDepth: parentDepth + 2});
    controlDepth += 3;
    try { return [0x02, 0x40, ...compileBlock(statements, true, depth), 0x0b]; }
    finally { controlDepth = parentDepth; loopControls.pop(); }
  }

  function compileBlock(statements, conditional = false, depth = 0, retainScope = false) {
    if (depth > 128) fail('Statement nesting exceeds the admitted bound', loop.body);
    const parentScope = temporaries;
    temporaries = new Map(parentScope);
    const declared = new Set();
    try {
      // Install lexical TDZ markers before compiling any statement. A nested
      // block's later declaration shadows its outer binding even before init.
      for (const statement of statements) {
        if (statement.type !== 'VariableDeclaration') continue;
        if (!['const', 'let'].includes(statement.kind)) fail('Only lexical scalar temporaries are admitted', statement);
        for (const variable of statement.declarations) {
          const name = variable.id.name;
          if (variable.id.type !== 'Identifier' || !variable.init || name === indexName || nestedIndices.has(name) ||
              (callbackReturnDepth === null && params.has(name)) || declared.has(name)) {
            fail('Temporaries must be initialized scalar bindings without parameter/index shadowing', variable);
          }
          declared.add(name);
          temporaries.set(name, null);
        }
      }
      const bytes = [];
      const child = statement => compileBlock(
        statement.type === 'BlockStatement' ? statement.body : [statement], true, depth + 1);
      for (const statement of statements) {
        if (++statementCount > 2048) fail('Loop body exceeds the statement limit', statement);
        if (statement.type === 'VariableDeclaration') {
          for (const variable of statement.declarations) {
            const reference = arrayReferences.declare(variable.init, statement.kind === 'let');
            if (reference) {
              temporaries.set(variable.id.name, reference.binding);
              bytes.push(...reference.bytes);
              continue;
            }
            const boolean = booleanExpression(variable.init);
            const initializer = boolean ? [...condition(variable.init), 0xb8] : expression(variable.init);
            const local = temporaryBase + temporaryCount++;
            temporaries.set(variable.id.name, local);
            if (boolean) booleanLocals.add(local);
            if (statement.kind === 'let') mutableLocals.add(local);
            bytes.push(...initializer, ...set(local));
          }
          continue;
        }
        if (generalControl && statement.type === 'EmptyStatement') continue;
        if (generalControl && ['ForStatement', 'ForOfStatement', 'WhileStatement', 'DoWhileStatement'].includes(statement.type)) {
          bytes.push(...compileGeneralLoop(statement, depth));
          continue;
        }
        if (pipeline && statement.type === 'ForStatement' && depth === 0) {
          ({ indexName, boundParam, loopStride, countLocal, indexLocal } = passes.get(statement));
          if (temporaries.has(indexName)) fail('Pipeline indices must not shadow function-scope locals', statement.init);
          inLoop = true;
          const body = statement.body.type === 'BlockStatement' ? statement.body.body : [statement.body];
          bytes.push(...emitLoop(compileLoopBody(body, depth + 1)));
          inLoop = false;
          indexName = null;
          continue;
        }
        if (statement.type === 'ForStatement') {
          bytes.push(...compileNestedLoop(statement, depth));
          continue;
        }
        if (statement.type === 'BlockStatement') {
          bytes.push(...compileBlock(statement.body, conditional, depth + 1));
          continue;
        }
        if (statement.type === 'IfStatement') {
          bytes.push(...condition(statement.test), 0x04, 0x40);
          controlDepth++;
          try {
            bytes.push(...child(statement.consequent));
            if (statement.alternate) bytes.push(0x05, ...child(statement.alternate));
          } finally { controlDepth--; }
          bytes.push(0x0b);
          continue;
        }
        if (generalControl && statement.type === 'SwitchStatement') {
          // Case declarations shadow case tests/bodies, but not the head.
          const discriminant = expression(statement.discriminant);
          const parent = temporaries, parentDepth = controlDepth;
          temporaries = new Map(parent);
          loopControls.push({breakDepth: parentDepth});
          controlDepth += 2; // enclosing switch block and selected-case if
          try {
            for (const name of numericSwitchBindings(statement, fail)) {
              if ((callbackReturnDepth === null && params.has(name)) || name === indexName || nestedIndices.has(name))
                fail('Switch locals must not shadow parameters or loop indices', statement);
              temporaries.set(name, null);
            }
            const compiled = compileNumericSwitch(statement, {discriminant, expression,
              allocateLocal:() => temporaryBase + temporaryCount++,
              // Each case starts from the shared TDZ. Cross-case locals that
              // would require proving a particular entry path retain JS.
              compileCase:branch => ({bytes:compileBlock(branch.consequent, true, depth + 1)}),
            });
            bytes.push(...compiled.bytes);
          } finally { temporaries = parent; controlDepth = parentDepth; loopControls.pop(); }
          continue;
        }
        if (structuredLoops && ['BreakStatement', 'ContinueStatement'].includes(statement.type)) {
          const target = statement.type === 'BreakStatement' ? loopControls.at(-1)
            : loopControls.findLast(target => target.continueDepth !== undefined);
          if (statement.label || !target) fail('Loop control requires an enclosing loop and no label', statement);
          const label = statement.type === 'BreakStatement' ? target.breakDepth : target.continueDepth;
          bytes.push(0x0c, ...u32(controlDepth - 1 - label));
          continue;
        }
        if (structuredLoops && statement.type === 'ReturnStatement') {
          if (callbackReturnDepth !== null) {
            if (callbackResult !== null && !statement.argument) fail('Reduction callbacks require numeric returns', statement);
            bytes.push(...(callbackResult !== null ? [...expression(statement.argument), ...set(callbackResult)]
              : callbackPredicate === null ? compileEffects(statement.argument, depth + 1)
              : [...(statement.argument ? condition(statement.argument) : [0x41, 0]), 0xb8, ...set(callbackPredicate)]), 0x0c,
              ...u32(controlDepth - 1 - callbackReturnDepth));
            continue;
          }
          if (!!statement.argument !== !!resultNode) fail('Early return must match the kernel result type', statement);
          bytes.push(...(statement.argument ? resultExpression(statement.argument) : []), 0x0f);
          continue;
        }
        const assignment = statement.type === 'ExpressionStatement' ? statement.expression : null;
        const iteration = forEach(assignment, depth);
        if (iteration) { bytes.push(...iteration); continue; }
        const searched = search(assignment, depth);
        if (searched) { bytes.push(...searched, 0x1a); continue; }
        const bulk = compileTypedArrayOperation(assignment, {resolveArray:arg => arrayReferences.argument(arg), expression,
          allocateLocal:() => temporaryBase + temporaryCount++, control, fail, loopDepth:generalDepth});
        if (bulk) { bytes.push(...bulk); continue; }
        const reduced = reduction(assignment, depth);
        if (reduced) { bytes.push(...reduced, 0x1a); continue; }
        if (assignment?.type === 'CallExpression' && assignment.callee.type === 'Identifier') {
          bytes.push(...helperCall(assignment, depth, false));
          continue;
        }
        if (generalControl && assignment?.type === 'SequenceExpression') {
          bytes.push(...compileEffects(assignment, depth + 1));
          continue;
        }
        if (assignment?.type === 'UpdateExpression' && ['++', '--'].includes(assignment.operator)) {
          if (assignment.argument.type === 'MemberExpression') {
            const target = arrayParameter(assignment.argument, true);
            bytes.push(...store(target, binary(assignment.operator[0], load(target, true), number(1)), conditional));
          } else {
            const local = mutableScalar(assignment.argument);
            if (booleanLocals.has(local)) fail('Boolean bindings cannot be incremented or decremented', assignment);
            bytes.push(...get(local), ...number(1), OPS[assignment.operator[0]], ...set(local));
            scalarWrites.add(local);
          }
          continue;
        }
        if (callbackReturnDepth !== null && assignment && assignment.type !== 'AssignmentExpression') {
          bytes.push(...expression(assignment), 0x1a);
          continue;
        }
        if (assignment?.type !== 'AssignmentExpression' ||
            !['=', '+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>=', '>>>='].includes(assignment.operator)) {
          fail('Loop statements must initialize scalars, branch, or assign scalars/array[index]', statement);
        }
        if (assignment.left.type === 'Identifier') {
          const reference = helperArray(assignment.left);
          if (reference) {
            bytes.push(...arrayReferences.rebind(reference, assignment));
            continue;
          }
          const local = mutableScalar(assignment.left);
          const boolean = booleanLocals.has(local);
          if (boolean && (assignment.operator !== '=' || !booleanExpression(assignment.right)))
            fail('Boolean bindings require Boolean simple assignments', assignment);
          const value = boolean ? [...condition(assignment.right), 0xb8] : expression(assignment.right);
          bytes.push(...(assignment.operator === '=' ? value
            : binary(assignment.operator.slice(0, -1), get(local), value)), ...set(local));
          scalarWrites.add(local);
          continue;
        }
        const target = arrayParameter(assignment.left, true);
        const value = expression(assignment.right);
        const compound = assignment.operator !== '=';
        // Evaluate a scatter destination once before its RHS, then convert at
        // EACH store. Later colliding reads see the rounded/wrapped/clamped value.
        bytes.push(...store(target, compound
          ? binary(assignment.operator.slice(0, -1), load(target, true), value) : value, conditional));
      }
      return bytes;
    } finally {
      if (!retainScope) temporaries = parentScope;
    }
  }

  function emitLoop(instructions) {
    return [
      0x02, 0x40, 0x03, 0x40, // block; loop
      ...get(indexLocal), ...get(countLocal), 0x4f, 0x0d, 1, // break if i >= count
      ...instructions,
      ...get(indexLocal), 0x41, loopStride, 0x6a, ...set(indexLocal), 0x0c, 0,
      0x0b, 0x0b,
    ];
  }
  let execution;
  if (pipeline || generalControl) {
    // Scan the entire function scope once, including declarations between passes:
    // a later lexical declaration shadows a helper even in earlier loop bodies.
    execution = compileBlock(resultNode ? fn.body.body.slice(0, -1) : fn.body.body, false, 0, true);
  } else {
    const setup = compileBlock(prelude, false, 0, true);
    inLoop = true;
    const statements = loop.body.type === 'BlockStatement' ? loop.body.body : [loop.body];
    const instructions = compileLoopBody(statements, 0);
    inLoop = false;
    execution = [...setup, ...emitLoop(instructions)];
  }
  const result = resultNode ? resultExpression(resultNode.argument) : [];
  arrayReferences.finish();
  // Straight-line bodies use the same checked reads, ordered writes and numeric
  // output rules. Their manifest has zero loops and zero nesting depth; no
  // synthetic iteration or relaxed object/property admission is introduced.
  if (writes.size === 0 && !resultNode) fail('Kernel must produce an array output or numeric return', loop.body);
  for (const name of minimumLengths.keys()) {
    if (writes.has(name)) fail('Uniform reads must not depend on an array written by the loop', loop.body);
  }
  // v4 separates uniform extents from streamed record extents. Older kernels
  // keep their original ABI and deterministic bytes when this is not needed.
  // v5 records ordered scalar state and optional results. Array access extents
  // do not authorize parallelizing or reassociating loop-carried accumulators.
  // v6 is a single transaction over ordered passes, not loop fusion/reassociation.
  const orderedAbi = checkedIndexing || pipeline || scalarWrites.size > 0 || resultNode !== null;
  const extentAbi = orderedAbi || prelude.length > 0 || minimumLengths.size > 0;

  const mathIntrinsics = intrinsics.requirements();
  const mathImports = intrinsics.imports();
  const operatorImports = intrinsics.operatorImports();
  const nativeImports = [
    ...mathImports.map(name => ({module:'f3d.math', name, arity:intrinsics.importArity(name)})),
    ...operatorImports.map(name => ({module:'f3d.numeric', name, arity:2})),
  ];
  const integerAbi = checkedIndexing && [...params.values()].some(param =>
    Object.hasOwn(INTEGER_ARRAY_LAYOUTS, param.type) &&
    (writes.has(param.name) || !['u16[]', 'u32[]'].includes(param.type)));
  const manifest = {
    version: integerAbi ? 9 : generalControl ? 8 : checkedIndexing ? 7 : pipeline ? 6 : orderedAbi ? 5 : extentAbi ? 4 : loopStride > 1 ? 3 : parameterTypes.includes('f32[]') ? 2 : 1,
    kind: generalControl ? 'closed-numeric-control' : checkedIndexing ? 'closed-indexed-numeric' : pipeline ? 'closed-numeric-pipeline' : extentAbi || loopStride > 1 || parameterTypes.includes('f32[]') ? 'closed-numeric-loop' : 'closed-f64-loop',
    ...(!checkedIndexing && !pipeline && (extentAbi || loopStride > 1) ? { loopStride } : {}),
    ...(orderedAbi ? { resultType, iterationSemantics: 'ordered' } : {}),
    ...(resultType === 'array' ? { resultParameter } : {}),
    functionName: fn.id.name,
    sourceName: String(sourceName),
    sourceSpan: { start: fn.start, end: fn.end },
    parameters: [...params.values()].map(param => ({
      name: param.name, type: param.type,
      read: reads.has(param.name), write: writes.has(param.name),
      ...(!checkedIndexing && extentAbi && param.type !== 'f64' ? { access: {
        indexed: indexed.has(param.name), minimumLength: minimumLengths.get(param.name) ?? 0,
        ...(pipeline ? { loopBounds: [...(indexedBounds.get(param.name) ?? [])] } : {}),
      } } : {}),
    })),
    ...(generalControl ? {
      controlSemantics: 'budgeted-source-order-v1',
      maxIterations,
      loopCount: controlLoops.length,
      maxLoopDepth: maxGeneralDepth,
      indexSemantics: 'checked-integer-full-view-v1',
      lengthParameters: [...bounds.keys()].map(name => params.get(name).index),
    } : checkedIndexing ? {
      indexSemantics: 'checked-integer-full-view-v1',
      lengthParameters: [...bounds.keys()].map(name => params.get(name).index),
      loops: [...passes.values()].map(pass => ({ boundParameter: pass.boundParam.index, loopStride: pass.loopStride })),
    } : pipeline ? {
      boundParameters: [...bounds.keys()].map(name => params.get(name).index),
      loops: [...passes.values()].map(pass => ({ boundParameter: pass.boundParam.index, loopStride: pass.loopStride })),
    } : { boundParameter: boundParam.index }),
    maxMemoryPages,
    // Older hosts reject this semantic contract, rather than skipping guards.
    numericSemantics: control?.methods.size ? 'f64-operator-order+guarded-array-methods-v1' : mathIntrinsics.length ? 'f64-operator-order+guarded-math-v1' : 'f64-operator-order',
    ...(mathIntrinsics.length ? { mathIntrinsics } : {}),
    ...(mathImports.length ? { mathImports } : {}),
    ...(operatorImports.length ? { operatorImports, operatorSemantics:'ecmascript-number-operators-v1' } : {}),
    ...(control?.methods.size ? { typedArrayMethods: [...control.methods].sort() } : {}),
    ...(integerAbi ? { integerSemantics: 'ecmascript-integer-elements-v1' } : {}),
    automaticRouteAdmission: false,
  };
  const types = [...parameterTypes.map(type => ['f64', 'boolean'].includes(type) ? F64 : I32), ...Array(bounds.size).fill(I32)];
  const locals = generalControl ? [] : [[...u32(loops.length), I32]];
  if (temporaryCount) locals.push([...u32(temporaryCount), F64]);
  const body = intrinsics.link([
    ...vector(locals),
    ...(sharedLoopBudget ? [...number(0), 0x24, 0] : []),
    ...referenceInitializers, ...execution, ...result, 0x0b,
  ]);
  const helperCode = helperCompiler.finish();
  const wasm = new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, vector([[0x60, ...vector(types.map(type => [type])), ...(resultNode ? [1, F64] : [0])],
      ...helperCode.types, ...nativeImports.map(({arity}) => [0x60, ...u32(arity),
        ...Array(arity).fill(F64), 1, F64])])),
    ...(nativeImports.length ? section(2, vector(nativeImports.map(({module, name}, index) =>
      [...text(module), ...text(name), 0, ...u32(1 + helperCode.types.length + index)]))) : []),
    ...section(3, vector([[0], ...helperCode.functions])),
    ...section(5, vector([[1, ...u32(1), ...u32(maxMemoryPages)]])),
    ...(sharedLoopBudget ? section(6, vector([[F64, 1, ...number(0), 0x0b]])) : []),
    ...section(7, vector([[...text('run'), 0, ...u32(nativeImports.length)], [...text('memory'), 2, 0]])),
    ...section(10, vector([[...u32(body.length), ...body], ...helperCode.bodies])),
    ...section(0, [...text(NUMERIC_KERNEL_SECTION), ...new TextEncoder().encode(JSON.stringify(manifest))]),
  ]);
  for (const parameter of manifest.parameters) {
    if (parameter.access?.loopBounds) Object.freeze(parameter.access.loopBounds);
    if (parameter.access) Object.freeze(parameter.access);
    Object.freeze(parameter);
  }
  if (checkedIndexing) Object.freeze(manifest.lengthParameters);
  if (pipeline || (checkedIndexing && !generalControl)) {
    if (manifest.boundParameters) Object.freeze(manifest.boundParameters);
    manifest.loops.forEach(Object.freeze);
    Object.freeze(manifest.loops);
  }
  Object.freeze(manifest.parameters);
  Object.freeze(manifest.sourceSpan);
  return Object.freeze({ wasm, manifest: Object.freeze(manifest), helpers: helperCode.helpers,
    ...(generalControl ? { controlLoops: Object.freeze(controlLoops) } : {}),
    // Build-time description only: the executable enforces the cap itself,
    // including on existing v7 hosts. No extra host argument or guard is needed.
    ...(nestedCount ? { nestedLoops: Object.freeze({ count: nestedCount,
      maxDepth: maxNestedDepth, maxIterations: maxNestedIterations }) } : {}),
  });
}
