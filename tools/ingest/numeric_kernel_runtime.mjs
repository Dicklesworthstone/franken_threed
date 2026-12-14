/**
 * Browser/Node host for compileNumericKernel's explicit, closed numeric-array ABI.
 * No parser, DOM, GPU, eval, scheduler, or eager WebAssembly instantiation.
 *
 * Validate all arguments before effects; pack accessed storage into private
 * memory, execute one Wasm call, then publish only declared outputs. Aliases
 * require the explicit ordered-storage option; independent packing is default.
 * Guard failure invokes the caller's original function exactly once (or throws).
 * This is a copying baseline, not a zero-copy or measured-speedup claim.
 */
const SECTION = 'f3d.numeric-kernel';
const PAGE_BYTES = 65536;
const MAX_BYTES = 1024 * 1024 * 1024;
const isSafeInteger = Number.isSafeInteger;
const F64Array = Float64Array;
const F32Array = Float32Array;
const U8Array = Uint8Array;
const U16Array = Uint16Array;
const U32Array = Uint32Array;
// Capture constructors once. The runtime is also emitted as a standalone file,
// so its native-slot storage table deliberately has no compiler dependency.
const ARRAY_TYPES = Object.freeze(Object.fromEntries([
  ['f64[]', F64Array, 'Float64Array', 8],
  ['f32[]', F32Array, 'Float32Array', 4],
  ['i8[]', Int8Array, 'Int8Array', 1],
  ['u8[]', U8Array, 'Uint8Array', 1],
  ['u8c[]', Uint8ClampedArray, 'Uint8ClampedArray', 1],
  ['i16[]', Int16Array, 'Int16Array', 2],
  ['u16[]', U16Array, 'Uint16Array', 2],
  ['i32[]', Int32Array, 'Int32Array', 4],
  ['u32[]', U32Array, 'Uint32Array', 4],
].map(([type, ArrayType, tag, elementBytes]) =>
  [type, Object.freeze({ ArrayType, tag, elementBytes })])));
const apply = Reflect.apply;
const isArray = Array.isArray;
const charCode = String.prototype.charCodeAt;
const descriptor = Object.getOwnPropertyDescriptor;
const prototype = Object.getPrototypeOf;
const hasOwn = Object.hasOwn;
const functionSource = Function.prototype.toString;
const mathHost = globalThis;
const MATH_SEMANTICS = 'f64-operator-order+guarded-math-v1';
const ARRAY_METHOD_SEMANTICS = 'f64-operator-order+guarded-array-methods-v1';
const ARRAY_METHOD_NAMES = Object.freeze(['Symbol.iterator', 'keys', 'values', 'entries', 'copyWithin', 'fill', 'set', 'subarray',
  'reduce', 'reduceRight', 'forEach', 'some', 'every', 'find', 'findIndex', 'findLast', 'findLastIndex']);
// Transcendentals use the host's exact Number implementation; generated operands
// are f64. The two language operators below likewise take only Number operands.
// They read no application/global binding and cannot invoke coercion callbacks.
const NUMBER_OPERATORS = Object.freeze({__proto__:null,
  power: (left, right) => left ** right,
  remainder: (left, right) => left % right,
});
const OPERATOR_SEMANTICS = 'ecmascript-number-operators-v1';
const NATIVE_MATH_NAMES = Object.freeze(['acos', 'acosh', 'asin', 'asinh', 'atan', 'atan2', 'atanh',
  'cbrt', 'cos', 'cosh', 'exp', 'expm1', 'f16round', 'hypot', 'log', 'log1p', 'log2', 'log10', 'pow', 'sin', 'sinh', 'tan', 'tanh']);
// Kept local because this host is also emitted without compiler dependencies.
// Constants are guarded data values; they are never installed as host imports.
const MATH_CONSTANTS = Object.freeze({
  E: 2.718281828459045, LN10: 2.302585092994046, LN2: 0.6931471805599453,
  LOG10E: 0.4342944819032518, LOG2E: 1.4426950408889634, PI: 3.141592653589793,
  SQRT1_2: 0.7071067811865476, SQRT2: 1.4142135623730951,
});
const MATH_NAMES = Object.freeze(['abs', 'ceil', 'clz32', 'floor', 'fround', 'imul', 'max', 'min', 'round', 'sign', 'sqrt', 'trunc',
  ...NATIVE_MATH_NAMES, ...Object.keys(MATH_CONSTANTS)]);
function nativeMathImportMethod(name) {
  if (typeof name !== 'string') return null;
  // Arity is part of the private import name, never a property read on Math.
  // Canonical names bound the contract and reject unknown/ambiguous spellings.
  if (/^hypot:(?:[0-9]|[1-5][0-9]|6[0-4])$/.test(name)) return 'hypot';
  return name !== 'hypot' && NATIVE_MATH_NAMES.includes(name) ? name : null;
}
function dataValue(object, key) {
  const entry = descriptor(object, key);
  return entry && hasOwn(entry, 'value') ? entry.value : undefined;
}

// Only accept observed engine spellings. WebKit prints a bound function
// like its target, but its own name has a "bound " prefix. Check the source
// first so a callable proxy never receives a descriptor trap.
export function isNumericIntrinsic(value, name) {
  if (typeof value !== 'function') return false;
  const text = apply(functionSource, value, []);
  return (text === `function ${name}() { [native code] }` ||
          text === `function ${name}() {\n    [native code]\n}`) &&
    dataValue(value, 'name') === name;
}

// Like the typed-array primordials below, these are captured at trusted module
// bootstrap, before application code runs. This is not a sandbox for a realm
// whose platform objects were replaced with proxies before runtime loading.
// Data descriptors avoid invoking getters, even when Math was already patched.
const mathObject = dataValue(mathHost, 'Math');
const mathMethods = new Map(MATH_NAMES.map(name => {
  const value = mathObject && typeof mathObject === 'object' ? dataValue(mathObject, name) : undefined;
  // Fail closed for pre-bootstrap ordinary replacements, bound functions and
  // callable proxies. An unfamiliar native source format merely retains JS.
  return [name, isNumericIntrinsic(value, name) ? value : null];
}));
// Memory sizing must not call application-overridable Math methods, including
// while deciding whether an intrinsic-using function needs its original path.
const maximum = (a, b) => a > b ? a : b;
const align = (value, unit) => value + (unit - value % unit) % unit;
const typedPrototype = prototype(F64Array.prototype);
const typedLength = descriptor(typedPrototype, 'length').get;
const typedBuffer = descriptor(typedPrototype, 'buffer').get;
const typedOffset = descriptor(typedPrototype, 'byteOffset').get;
const typedTag = descriptor(typedPrototype, Symbol.toStringTag).get;
const typedSet = typedPrototype.set;
const typedConstructor = prototype(F64Array);
const speciesKey = Symbol.species;
const typedSpecies = descriptor(typedConstructor, speciesKey)?.get;
const nativeSpecies = isNumericIntrinsic(typedSpecies, 'get [Symbol.species]');
const iteratorKey = Symbol.iterator;
const arrayMethods = new Map(ARRAY_METHOD_NAMES.map(name => {
  const value = dataValue(typedPrototype, name === 'Symbol.iterator' ? iteratorKey : name);
  const nativeName = name === 'Symbol.iterator' ? 'values' : name;
  return [name, isNumericIntrinsic(value, nativeName) ? value : null];
}));
const zeroFill = arrayMethods.get('fill') && Function.prototype.call.bind(arrayMethods.get('fill'));
const iteratorMethod = arrayMethods.get('Symbol.iterator');
const iteratorPrototype = iteratorMethod && prototype(apply(iteratorMethod, new F64Array(0), []));
const iteratorNext = iteratorPrototype && dataValue(iteratorPrototype, 'next');
const nativeIteratorNext = isNumericIntrinsic(iteratorNext, 'next');
const arrayIterator = dataValue(Array.prototype, iteratorKey);
const nativeArrayIterator = isNumericIntrinsic(arrayIterator, 'values');
const iteratorParents = [];
for (let current = iteratorPrototype; current; current = prototype(current))
  iteratorParents.push({object:current, parent:prototype(current), iterator:descriptor(current, iteratorKey)});
const iteratorSelf = iteratorParents.find(entry => entry.iterator)?.iterator?.value;
const nativeIteratorSelf = isNumericIntrinsic(iteratorSelf, '[Symbol.iterator]');

/** Descriptor-only preflight, including IteratorClose's inherited return hook.
 * Typed-array and ordinary array iterators share their next prototype. Check
 * before lazy initialization/argument packing so bookkeeping never invokes a
 * changed next/return hook before falling back to the source loop.
 */
export function numericArrayIterationIntact() {
  if (!nativeIteratorNext || !nativeArrayIterator || !nativeIteratorSelf ||
      dataValue(Array.prototype, iteratorKey) !== arrayIterator ||
      dataValue(iteratorPrototype, 'next') !== iteratorNext) return false;
  for (let i = 0; i < iteratorParents.length; i++) {
    const entry = iteratorParents[i];
    if (prototype(entry.object) !== entry.parent || descriptor(entry.object, 'return')) return false;
    // Explicit keys/values/entries calls return an iterator which for-of must
    // itself iterate. Never skip a replacement or a shadowing accessor here.
    const current = descriptor(entry.object, iteratorKey);
    if (entry.iterator ? !current || !hasOwn(current, 'value') || current.value !== entry.iterator.value : current)
      return false;
  }
  return true;
}
const bufferLength = descriptor(ArrayBuffer.prototype, 'byteLength').get;
const resizable = descriptor(ArrayBuffer.prototype, 'resizable')?.get;
const immutable = descriptor(ArrayBuffer.prototype, 'immutable')?.get;
const littleEndian = new U8Array(new Uint16Array([1]).buffer)[0] === 1;

export class NumericKernelGuardError extends Error {
  constructor(code, message, options) {
    super(`${code}: ${message}`, options);
    this.name = 'NumericKernelGuardError';
    this.code = code;
  }
}

// Keep the encoded table shared until each selected kernel is instantiated.
// The adapter drops its base64 field after the first attempt, even on refusal.
export function geometryKernelVariants(table) {
  const plain = isArray(table);
  return (plain ? table : table.rows).map(row => ({
    ...row, attempted: false, kernel: null,
    base64: plain ? row.base64 : {parts: table.parts, indexes: row.base64},
  }));
}

export function geometryKernelBytes(encoded, decode) {
  let binary = '';
  if (typeof encoded === 'string') {
    binary = apply(decode, globalThis, [encoded]);
  } else {
    const {parts, indexes} = encoded;
    for (let i = 0; i < indexes.length; i++) binary += apply(decode, globalThis, [parts[indexes[i]]]);
  }
  const bytes = new U8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = apply(charCode, binary, [i]);
  return bytes;
}

function refuse(code, message) { throw new NumericKernelGuardError(code, message); }


// v7 has one length argument for each array, in declaration order. Full-view
// packing plus checked element addresses supports indirect geometry without
// pretending that the iteration domain proves the destination's bounds.
// v8 uses the same checked views but no array-derived trip counts: all source
// loops are budgeted inside the executable, including scalar-only invocations.
function indexedManifest(manifest) {
  const generalControl = manifest.version === 8 ||
    (manifest.version === 9 && manifest.kind === 'closed-numeric-control');
  const arrays = [], names = new Set();
  const integerAbi = manifest.version === 9;
  if (manifest.kind !== (generalControl ? 'closed-numeric-control' : 'closed-indexed-numeric') ||
      !['f64-operator-order', MATH_SEMANTICS, ARRAY_METHOD_SEMANTICS].includes(manifest.numericSemantics) ||
      manifest.indexSemantics !== 'checked-integer-full-view-v1' ||
      (integerAbi ? manifest.integerSemantics !== 'ecmascript-integer-elements-v1'
        : manifest.integerSemantics !== undefined) ||
      manifest.automaticRouteAdmission !== false || manifest.iterationSemantics !== 'ordered' ||
      !(generalControl ? ['f64', 'void', 'boolean', 'array'] : ['f64', 'void']).includes(manifest.resultType) ||
      !Number.isInteger(manifest.maxMemoryPages) || manifest.maxMemoryPages < 1 ||
      manifest.maxMemoryPages > 16384 ||
      !Array.isArray(manifest.parameters) || (!generalControl && !manifest.parameters.length) || manifest.parameters.length > 64 ||
      manifest.boundParameter !== undefined || manifest.boundParameters !== undefined || manifest.loopStride !== undefined) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid checked-index numeric contract');
  }
  let writes = false;
  manifest.parameters.forEach((param, index) => {
    if (!param || typeof param.name !== 'string' || names.has(param.name) ||
        !(generalControl && param.type === 'boolean') && !(integerAbi ? param.type === 'f64' || hasOwn(ARRAY_TYPES, param.type)
          : ['f64', 'f32[]', 'f64[]', 'u16[]', 'u32[]'].includes(param.type)) ||
        typeof param.read !== 'boolean' || typeof param.write !== 'boolean' || param.access !== undefined ||
        (['f64', 'boolean'].includes(param.type) && (param.read || param.write)) ||
        (param.write && (!param.read || (!integerAbi && !['f32[]', 'f64[]'].includes(param.type))))) {
      refuse('KERNEL_ABI_MISMATCH', 'Invalid checked-index parameter');
    }
    names.add(param.name);
    if (hasOwn(ARRAY_TYPES, param.type)) arrays.push(index);
    writes ||= param.write;
    Object.freeze(param);
  });
  if (manifest.resultType === 'array' ?
      !Number.isInteger(manifest.resultParameter) || !arrays.includes(manifest.resultParameter)
      : manifest.resultParameter !== undefined) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid borrowed-array result parameter');
  }
  const lengths = manifest.lengthParameters;
  if ((!generalControl && !arrays.length) || !Array.isArray(lengths) || lengths.length !== arrays.length ||
      arrays.some((index, i) => lengths[i] !== index) ||
      (generalControl ?
        manifest.controlSemantics !== 'budgeted-source-order-v1' || manifest.loops !== undefined ||
        !Number.isInteger(manifest.maxIterations) || manifest.maxIterations < 1 || manifest.maxIterations > 1000000000 ||
        !Number.isInteger(manifest.loopCount) || manifest.loopCount < 0 || manifest.loopCount > 64 ||
        !Number.isInteger(manifest.maxLoopDepth) || manifest.maxLoopDepth < 0 ||
        manifest.maxLoopDepth > 8 || manifest.maxLoopDepth > manifest.loopCount ||
        ((manifest.loopCount === 0) !== (manifest.maxLoopDepth === 0))
      : !Array.isArray(manifest.loops) || !manifest.loops.length || manifest.loops.length > 16 ||
        manifest.loops.some(pass => !pass || !arrays.includes(pass.boundParameter) ||
          !Number.isInteger(pass.loopStride) || pass.loopStride < 1 || pass.loopStride > 16)) ||
      (!writes && manifest.resultType === 'void')) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid checked-index lengths, loops or output');
  }
  Object.freeze(lengths);
  if (!generalControl) {
    manifest.loops.forEach(Object.freeze);
    Object.freeze(manifest.loops);
  }
  Object.freeze(manifest.parameters);
  if (manifest.sourceSpan) Object.freeze(manifest.sourceSpan);
  return Object.freeze(manifest);
}

function readManifest(module, wasm) {
  const sections = wasm.Module.customSections(module, SECTION);
  if (sections.length !== 1 || sections[0].byteLength > 65536) {
    refuse('KERNEL_ABI_MISMATCH', 'Expected exactly one bounded numeric-kernel ABI section');
  }
  let manifest;
  try { manifest = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(sections[0])); }
  catch (cause) { throw new NumericKernelGuardError('KERNEL_ABI_MISMATCH', 'Invalid ABI metadata', { cause }); }
  // A host Wasm constructor/custom-section policy hook may have changed the
  // shared iterator since entry. Manifest Set validation must not invoke it.
  if (!numericArrayIterationIntact())
    refuse('KERNEL_ARRAY_ITERATOR', 'The native array iterator protocol has changed');
  const guardedArrays = manifest?.numericSemantics === ARRAY_METHOD_SEMANTICS;
  if (guardedArrays ? ![8, 9].includes(manifest.version) || manifest.kind !== 'closed-numeric-control' ||
      !Array.isArray(manifest.typedArrayMethods) || !manifest.typedArrayMethods.length ||
      manifest.typedArrayMethods.length > ARRAY_METHOD_NAMES.length ||
      new Set(manifest.typedArrayMethods).size !== manifest.typedArrayMethods.length ||
      manifest.typedArrayMethods.some(name => !ARRAY_METHOD_NAMES.includes(name))
    : manifest?.typedArrayMethods !== undefined) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid guarded typed-array method requirements');
  }
  if (guardedArrays) Object.freeze(manifest.typedArrayMethods);
  const guardedMath = manifest?.numericSemantics === MATH_SEMANTICS ||
    (guardedArrays && manifest.mathIntrinsics !== undefined);
  if (guardedMath ? !Array.isArray(manifest.mathIntrinsics) ||
      !manifest.mathIntrinsics.length || manifest.mathIntrinsics.length > MATH_NAMES.length ||
      new Set(manifest.mathIntrinsics).size !== manifest.mathIntrinsics.length ||
      manifest.mathIntrinsics.some(name => !MATH_NAMES.includes(name)) : manifest?.mathIntrinsics !== undefined) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid guarded Math requirements');
  }
  if (guardedMath) Object.freeze(manifest.mathIntrinsics);
  const nativeMath = guardedMath
    ? manifest.mathIntrinsics.filter(name => NATIVE_MATH_NAMES.includes(name)).sort() : [];
  if (nativeMath.length) {
    if (!Array.isArray(manifest.mathImports) || !manifest.mathImports.length ||
        manifest.mathImports.length > NATIVE_MATH_NAMES.length + 64 ||
        manifest.mathImports.some((name, index) => !nativeMathImportMethod(name) ||
          (index > 0 && name <= manifest.mathImports[index - 1])))
      refuse('KERNEL_ABI_MISMATCH', 'Native Math imports must be sorted, unique, known signatures');
    const methods = [...new Set(manifest.mathImports.map(nativeMathImportMethod))].sort();
    if (methods.length !== nativeMath.length || methods.some((name, index) => name !== nativeMath[index]))
      refuse('KERNEL_ABI_MISMATCH', 'Native Math imports must match the guarded methods');
    Object.freeze(manifest.mathImports);
  } else if (manifest?.mathImports !== undefined) {
    refuse('KERNEL_ABI_MISMATCH', 'Native Math imports require guarded methods');
  }
  if (manifest?.operatorImports !== undefined) {
    if (manifest.operatorSemantics !== OPERATOR_SEMANTICS ||
        !Array.isArray(manifest.operatorImports) || !manifest.operatorImports.length ||
        manifest.operatorImports.length > 2 || manifest.operatorImports.some((name, index) =>
          typeof name !== 'string' || !hasOwn(NUMBER_OPERATORS, name) ||
          index > 0 && name <= manifest.operatorImports[index - 1]))
      refuse('KERNEL_ABI_MISMATCH', 'Number operator imports must be sorted, unique, known signatures');
    Object.freeze(manifest.operatorImports);
  } else if (manifest?.operatorSemantics !== undefined) {
    refuse('KERNEL_ABI_MISMATCH', 'Number operator semantics require declared imports');
  }
  if ([7, 8, 9].includes(manifest?.version)) return indexedManifest(manifest);
  const pipeline = manifest?.version === 6 && manifest.kind === 'closed-numeric-pipeline';
  const float32Abi = pipeline || ([2, 3, 4, 5].includes(manifest?.version) && manifest.kind === 'closed-numeric-loop');
  if (!manifest || (!float32Abi && (manifest.version !== 1 || manifest.kind !== 'closed-f64-loop')) ||
      (!guardedMath && manifest.numericSemantics !== 'f64-operator-order') || manifest.automaticRouteAdmission !== false ||
      !Number.isInteger(manifest.maxMemoryPages) || manifest.maxMemoryPages < 1 ||
      manifest.maxMemoryPages > MAX_BYTES / PAGE_BYTES || !Array.isArray(manifest.parameters) ||
      manifest.parameters.length === 0 || manifest.parameters.length > 64 ||
      (!pipeline && (!Number.isInteger(manifest.boundParameter) || manifest.boundParameter < 0 ||
      manifest.boundParameter >= manifest.parameters.length))) {
    refuse('KERNEL_ABI_MISMATCH', 'Unsupported numeric-kernel ABI');
  }
  if (!pipeline && manifest.version >= 3 && (!Number.isInteger(manifest.loopStride) ||
      manifest.loopStride < (manifest.version === 3 ? 2 : 1) || manifest.loopStride > 16)) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid fixed-stride loop ABI');
  }
  if (manifest.version >= 5 && (!['f64', 'void'].includes(manifest.resultType) ||
      manifest.iterationSemantics !== 'ordered')) {
    refuse('KERNEL_ABI_MISMATCH', 'Invalid ordered-loop result ABI');
  }
  if (pipeline) {
    const bounds = manifest.boundParameters;
    if (!Array.isArray(bounds) || bounds.length < 1 || bounds.length > 16 ||
        new Set(bounds).size !== bounds.length || bounds.some(index => !Number.isInteger(index) ||
          index < 0 || index >= manifest.parameters.length ||
          !['f32[]', 'f64[]'].includes(manifest.parameters[index]?.type)) ||
        !Array.isArray(manifest.loops) || manifest.loops.length < 2 || manifest.loops.length > 16 ||
        manifest.loops.some(pass => !pass || !bounds.includes(pass.boundParameter) ||
          !Number.isInteger(pass.loopStride) || pass.loopStride < 1 || pass.loopStride > 16) ||
        manifest.boundParameter !== undefined || manifest.loopStride !== undefined) {
      refuse('KERNEL_ABI_MISMATCH', 'Invalid ordered-pipeline loop descriptors');
    }
    // Counts are appended to the entry signature in first-use order. Refuse
    // reordered/unused descriptors rather than silently changing the call ABI.
    const used = [...new Set(manifest.loops.map(pass => pass.boundParameter))];
    if (used.length !== bounds.length || used.some((index, i) => index !== bounds[i])) {
      refuse('KERNEL_ABI_MISMATCH', 'Pipeline count arguments are not in first-use order');
    }
    Object.freeze(bounds);
    manifest.loops.forEach(Object.freeze);
    Object.freeze(manifest.loops);
  }
  const names = new Set();
  let writes = 0;
  for (const param of manifest.parameters) {
    if (!param || typeof param.name !== 'string' || names.has(param.name) ||
        !(float32Abi ? ['f32[]', 'f64[]', 'f64'] : ['f64[]', 'f64']).includes(param.type) || typeof param.read !== 'boolean' ||
        typeof param.write !== 'boolean' || (param.type === 'f64' && (param.write || param.read))) {
      refuse('KERNEL_ABI_MISMATCH', 'Invalid parameter descriptor');
    }
    names.add(param.name);
    if (manifest.version >= 4) {
      const access = param.access;
      if (param.type === 'f64' ? access !== undefined :
          !access || typeof access.indexed !== 'boolean' || !Number.isInteger(access.minimumLength) ||
          access.minimumLength < 0 || access.minimumLength > 65536 ||
          (param.write && (!access.indexed || access.minimumLength !== 0)) ||
          (access.minimumLength > 0 && !param.read) ||
          (access.indexed && !param.read && !param.write)) {
        refuse('KERNEL_ABI_MISMATCH', 'Invalid streamed/uniform access extent');
      }
      if (pipeline && access) {
        if (!Array.isArray(access.loopBounds) || access.loopBounds.length > 16 ||
            new Set(access.loopBounds).size !== access.loopBounds.length ||
            access.loopBounds.some(index => !manifest.boundParameters.includes(index)) ||
            access.indexed !== (access.loopBounds.length > 0) || (param.write && !param.read)) {
          refuse('KERNEL_ABI_MISMATCH', 'Invalid pipeline array access union');
        }
        Object.freeze(access.loopBounds);
      }
      if (access) Object.freeze(access);
    }
    if (param.write) writes++;
    Object.freeze(param);
  }
  if ((!writes && !(manifest.version >= 5 && manifest.resultType === 'f64')) ||
      (!pipeline && manifest.parameters[manifest.boundParameter].type === 'f64')) {
    refuse('KERNEL_ABI_MISMATCH', 'Missing output or invalid array loop bound');
  }
  Object.freeze(manifest.parameters);
  if (manifest.sourceSpan) Object.freeze(manifest.sourceSpan);
  return Object.freeze(manifest);
}

function arrayInfo(value, param, checkLength, methods = []) {
  const { name } = param;
  const { ArrayType, tag, elementBytes } = ARRAY_TYPES[param.type];
  // Native slot access rejects proxies without running their traps or user getters.
  if (apply(typedTag, value, []) !== tag || prototype(value) !== ArrayType.prototype) {
    refuse('KERNEL_ARRAY_TYPE', `${name} must be a genuine, non-subclass ${tag}`);
  }
  if (checkLength && (descriptor(value, 'length') || descriptor(ArrayType.prototype, 'length') ||
      prototype(ArrayType.prototype) !== typedPrototype || descriptor(typedPrototype, 'length')?.get !== typedLength)) {
    refuse('KERNEL_MUTABLE_LENGTH', `${name}.length no longer has intrinsic semantics`);
  }
  for (const name of methods) {
    const key = name === 'Symbol.iterator' ? iteratorKey : name;
    if (!arrayMethods.get(name) || descriptor(value, key) || descriptor(ArrayType.prototype, key) ||
        prototype(ArrayType.prototype) !== typedPrototype || dataValue(typedPrototype, key) !== arrayMethods.get(name)) {
      refuse('KERNEL_ARRAY_METHOD', `${name} no longer has intrinsic typed-array semantics`);
    }
    if (name === 'subarray' && (!nativeSpecies || descriptor(value, 'constructor') ||
        dataValue(ArrayType.prototype, 'constructor') !== ArrayType ||
        prototype(ArrayType) !== typedConstructor || descriptor(ArrayType, speciesKey) ||
        descriptor(typedConstructor, speciesKey)?.get !== typedSpecies)) {
      // Inspect descriptors only: invoking a constructor/species getter in a
      // speculative guard would duplicate source effects or exceptions. Derived
      // views share these same guarded intrinsic prototypes during the call.
      refuse('KERNEL_ARRAY_SPECIES', `${param.name}.subarray requires the intrinsic constructor and species`);
    }
  }
  const buffer = apply(typedBuffer, value, []);
  try {
    // ArrayBuffer's own getter rejects SharedArrayBuffer without property access.
    apply(bufferLength, buffer, []);
    if ((resizable && apply(resizable, buffer, [])) || (immutable && apply(immutable, buffer, []))) {
      refuse('KERNEL_ARRAY_OWNERSHIP', `${name} requires a mutable fixed-length unshared buffer`);
    }
    new U8Array(buffer, 0, 0); // Detached zero-length buffers must not pass as empty arrays.
  } catch (cause) {
    if (cause instanceof NumericKernelGuardError) throw cause;
    throw new NumericKernelGuardError('KERNEL_ARRAY_OWNERSHIP', `${name} has shared or detached storage`, { cause });
  }
  return { buffer, offset: apply(typedOffset, value, []), length: apply(typedLength, value, []),
    ArrayType, elementBytes };
}

/** A source-derived operation can keep a float view on the host if none
 * of its bytes can be changed by its pending Wasm transaction. Use native
 * slots throughout so checking an unknown view never invokes a getter. */
export function isolatedNumericF32View(view, minimumLength, otherViews) {
  try {
    const {buffer, length} = arrayInfo(view, {name:'host float view', type:'f32[]'}, false);
    if (length < minimumLength) return false;
    for (let i = 0; i < otherViews.length; i++) {
      if (apply(typedBuffer, otherViews[i], []) === buffer) return false;
    }
    return true;
  } catch { return false; }
}

/** Construct a checked subview from native slots without public getters or species. */
export function numericArrayWindow(view, type, start, end) {
  const {buffer, offset, length, ArrayType, elementBytes} = arrayInfo(view, {name:'array window', type}, false);
  if (!isSafeInteger(start) || !isSafeInteger(end) || start < 0 || end < start || end > length)
    refuse('KERNEL_ARRAY_LENGTH', 'Array window exceeds its public view');
  return new ArrayType(buffer, offset + start * elementBytes, end - start);
}

export function numericF32Window(view, start, end) {
  return numericArrayWindow(view, 'f32[]', start, end);
}

/**
 * Execute a source-proven set of zero stores directly on public Float32 views.
 * The caller supplies private range records. Overlap is safe because every
 * store writes the same bits and no source load depends on a previous store.
 */
export function tryZeroNumericF32Ranges(ranges) {
  if (!zeroFill || !numericArrayIterationIntact()) return false;
  try {
    for (let i = 0; i < ranges.length; i++) {
      const {view, count, stride} = ranges[i];
      if (!isSafeInteger(count) || count < 0 || !isSafeInteger(stride) || stride < 1) return false;
      const {length} = arrayInfo(view, {name:'zero destination', type:'f32[]'}, false);
      const last = (count - 1) * stride;
      if (count && (!isSafeInteger(last) || last >= length)) return false;
    }
  } catch { return false; }
  // All destinations are genuine, mutable, fixed, unshared views. No callback,
  // coercion, allocation, or guard follows the first public store.
  for (let i = 0; i < ranges.length; i++) {
    const {view, count, stride} = ranges[i];
    if (stride === 1) zeroFill(view, 0, 0, count);
    else if (stride === 3) {
      const limit = count * 3;
      let p = 0;
      const unrolled = limit - 21;
      for (; p < unrolled; p += 24) {
        view[p] = 0; view[p + 3] = 0; view[p + 6] = 0; view[p + 9] = 0;
        view[p + 12] = 0; view[p + 15] = 0; view[p + 18] = 0; view[p + 21] = 0;
      }
      for (; p < limit; p += 3) view[p] = 0;
    } else for (let k = 0; k < count; k++) view[k * stride] = 0;
  }
  return true;
}

/**
 * Plan already native-slot-guarded intervals, not whole backing buffers. At most
 * 64 views, no per-element scan. Keep this helper inside the self-contained
 * runtime: generated applications also load this source as an emitted asset.
 * The producer must establish ordered loads/stores without no-alias rewrites.
 */
/** Set each record's ptr and return disjoint byte-copy spans. */
function planNumericStorage(records, refuse) {
  const buffers = new Map();
  for (const record of records) {
    record.ptr = 0;
    if (!record.byteLength || (!record.param.read && !record.param.write)) continue;
    if (!buffers.has(record.buffer)) buffers.set(record.buffer, []);
    buffers.get(record.buffer).push(record);
  }
  const inputs = [], outputs = [];
  let requiredBytes = 0;
  for (const [buffer, views] of buffers) {
    views.sort((a, b) => a.offset - b.offset || a.index - b.index);
    const regions = [];
    for (const view of views) {
      let region = regions.at(-1);
      // Adjacent views need not share an allocation; separate components also
      // avoid copying enormous unused gaps in application-owned buffers.
      if (!region || view.offset >= region.end) {
        region = { start: view.offset, end: view.offset + view.byteLength, views: [] };
        regions.push(region);
      } else region.end = maximum(region.end, view.offset + view.byteLength);
      region.views.push(view);
    }
    for (const region of regions) {
      const writing = region.views.some(view => view.param.write);
      // Cross-type writes expose floating-point bit representations to another
      // numeric type. That requires a stronger proof than Number/store ordering
      // (notably for NaN payloads); keep the original function for those cases.
      if (writing && region.views.some(view => view.param.type !== region.views[0].param.type)) {
        refuse('KERNEL_ARRAY_ALIAS', 'Overlapping mixed-type writes require original JavaScript');
      }
      // Retain offset modulo this component's largest element alignment. Mixed
      // read-only views may start at a 2-byte/4-byte offset before a Float64 view.
      const alignment = region.views.reduce((unit, view) => maximum(unit, view.elementBytes), 1);
      const ptr = align(requiredBytes, alignment) + region.start % alignment;
      requiredBytes = ptr + region.end - region.start;
      for (const view of region.views) view.ptr = ptr + view.offset - region.start;
      // Include write-only bytes: another alias may read them, and copying raw
      // storage retains untouched NaN payloads, signed zeros and record channels.
      inputs.push({ buffer, offset: region.start, ptr, byteLength: region.end - region.start });
      let output = null;
      for (const view of region.views) {
        if (!view.param.write) continue;
        const end = view.offset + view.byteLength;
        if (output && view.offset <= output.offset + output.byteLength) {
          output.byteLength = maximum(output.offset + output.byteLength, end) - output.offset;
        } else {
          output = { buffer, offset: view.offset, ptr: view.ptr, byteLength: view.byteLength };
          outputs.push(output);
        }
      }
    }
  }
  return { requiredBytes, inputs, outputs };
}

/**
 * Instantiate a trusted compiler-produced artifact once and reuse it across
 * updates. A custom section is ABI metadata, NOT authentication of arbitrary
 * Wasm supplied by another party. The only permitted host imports are captured
 * native Math methods and the private Number remainder/exponent operators
 * declared by the compiler. Every operand is already a Number; no application
 * callback, property access or coercion can run while staging memory is live.
 *
 * fallback must be the original function for conservative execution. It is
 * called with the same arguments and receiver; return values and exceptions
 * propagate unchanged. run() itself remains synchronous.
 * For guarded Math artifacts, resolveMath must be a compiler-produced, effect-
 * free closure `() => Math` in the original function/helper lexical environment.
 * It is not a user callback. Omission conservatively refuses native execution.
 * Global/property descriptors are checked without calling application getters.
 * captureGuard is a compiler-produced, effect-free check of live declarative
 * helper bindings against the invocation's snapshot. It must not call user code.
 * preserveAliasing opts into shared scratch intervals for same-type aliases.
 * Enable it only for compiler products that preserve ordered memory operations
 * without assuming disjoint parameters. Mixed-type writable overlaps still
 * retain JavaScript. The default keeps the existing independent-prefix ABI.
 * A library kernel can supply resultPrefixWidths when its body never reads
 * the named outputs and overwrites each nonempty view densely from zero to
 * result * width. Empty optional views must be unused. fitResultPrefixes is
 * an additional producer guarantee: these kernels never inspect output lengths
 * except in generated bounds checks. Their private destinations may be smaller
 * than the source views; exceeding one traps before publication.
 */
export function instantiateNumericKernel(bytes, {
  fallback = null, maxMemoryBytes = null, resolveMath = null, preserveAliasing = false, captureGuard = null,
  resultPrefixWidths = null, fitResultPrefixes = false, residentF64 = false,
} = {}) {
  if (typeof preserveAliasing !== 'boolean') throw new TypeError('preserveAliasing must be a boolean');
  if (typeof fitResultPrefixes !== 'boolean') throw new TypeError('fitResultPrefixes must be a boolean');
  if (fallback !== null && typeof fallback !== 'function') throw new TypeError('fallback must be a function or null');
  if (resolveMath !== null && typeof resolveMath !== 'function') throw new TypeError('resolveMath must be a function or null');
  if (captureGuard !== null && typeof captureGuard !== 'function') throw new TypeError('captureGuard must be a function or null');
  if (maxMemoryBytes !== null && (!Number.isSafeInteger(maxMemoryBytes) ||
      maxMemoryBytes < PAGE_BYTES || maxMemoryBytes > MAX_BYTES)) {
    throw new RangeError('maxMemoryBytes must be between 65536 and 1073741824');
  }
  // Initialization itself uses native Array iteration. Automatic dispatch
  // performs this same preflight before constructing its byte array.
  if (!numericArrayIterationIntact())
    refuse('KERNEL_ARRAY_ITERATOR', 'The native array iterator protocol has changed');
  const wasm = globalThis.WebAssembly;
  if (!wasm) refuse('KERNEL_WASM_UNAVAILABLE', 'WebAssembly is unavailable in this host');
  const module = new wasm.Module(bytes);
  const manifest = readManifest(module, wasm);
  const pipeline = manifest.version === 6;
  const generalControl = manifest.version === 8 ||
    (manifest.version === 9 && manifest.kind === 'closed-numeric-control');
  const checkedIndexing = manifest.version === 7 || manifest.version === 9 || generalControl;
  const prefixWidths = resultPrefixWidths === null ? null : new Map();
  if (prefixWidths) {
    if (!generalControl || preserveAliasing || manifest.resultType !== 'f64')
      throw new TypeError('Result-sized outputs require disjoint checked storage and a numeric count');
    for (const [name, width] of Object.entries(resultPrefixWidths)) {
      const index = manifest.parameters.findIndex(param => param.name === name && param.write);
      if (index < 0 || !isSafeInteger(width) || width <= 0)
        throw new TypeError('Expected a writable output parameter and a positive record width');
      prefixWidths.set(index, width);
    }
  }
  if (fitResultPrefixes && !prefixWidths?.size)
    throw new TypeError('Fitting output storage requires a result-sized output contract');
  const boundParameters = checkedIndexing ? manifest.lengthParameters
    : pipeline ? manifest.boundParameters : [manifest.boundParameter];
  const boundSet = new Set(boundParameters);
  const passes = generalControl ? [] : pipeline || checkedIndexing ? manifest.loops : [{ boundParameter: manifest.boundParameter, loopStride: manifest.loopStride ?? 1 }];
  const exports = wasm.Module.exports(module);
  const imports = wasm.Module.imports(module);
  const mathImports = manifest.mathImports ?? [];
  const operatorImports = manifest.operatorImports ?? [];
  const declaredImports = [
    ...mathImports.map(name => ({module:'f3d.math', name})),
    ...operatorImports.map(name => ({module:'f3d.numeric', name})),
  ];
  if (imports.length !== declaredImports.length || imports.some((item, index) =>
      item.module !== declaredImports[index].module || item.kind !== 'function' ||
      item.name !== declaredImports[index].name) ||
      exports.length !== 2 ||
      !exports.some(item => item.name === 'run' && item.kind === 'function') ||
      !exports.some(item => item.name === 'memory' && item.kind === 'memory')) {
    refuse('KERNEL_ABI_MISMATCH', 'Kernel must export only run and memory and import only its declared Number operators and native Math methods');
  }
  const nativeMath = { __proto__: null };
  for (const name of mathImports) {
    const sourceName = nativeMathImportMethod(name), method = mathMethods.get(sourceName);
    if (!method) refuse('KERNEL_MATH_BINDING', `The native Math.${sourceName} implementation is unavailable`);
    nativeMath[name] = method;
  }
  const nativeOperators = {__proto__:null};
  for (const name of operatorImports) nativeOperators[name] = NUMBER_OPERATORS[name];
  const requestedLimit = maxMemoryBytes ?? MAX_BYTES;
  const declaredLimit = manifest.maxMemoryPages * PAGE_BYTES;
  const limit = requestedLimit < declaredLimit ? requestedLimit : declaredLimit;
  const instance = declaredImports.length
    ? new wasm.Instance(module, { 'f3d.math': nativeMath, 'f3d.numeric': nativeOperators }) : new wasm.Instance(module);
  let { memory, run: execute } = instance.exports;
  if (memory.buffer.byteLength > limit) refuse('KERNEL_MEMORY_LIMIT', 'Initial Wasm memory exceeds the configured limit');
  let disposed = false;
  const stats = { wasmCalls: 0, fallbackCalls: 0, copiedBytes: 0, lastGuardFailure: null };

  const requiresArrayIteration = manifest.typedArrayMethods?.some(name =>
    name === 'Symbol.iterator' || name === 'keys' || name === 'values' || name === 'entries') === true;
  function checkArrayIteration() {
    if (requiresArrayIteration && !numericArrayIterationIntact())
      refuse('KERNEL_ARRAY_ITERATOR', 'The native array iterator protocol has changed');
  }

  function checkMath() {
    if (!manifest.mathIntrinsics) return;
    if (!resolveMath || !mathObject || dataValue(mathHost, 'Math') !== mathObject) {
      refuse('KERNEL_MATH_BINDING', 'The original Math binding is not available');
    }
    // Compare identity BEFORE inspecting the resolved object: replacement
    // proxies must never receive extra traps during guards.
    let binding;
    try { binding = resolveMath(); }
    catch { refuse('KERNEL_MATH_BINDING', 'The lexical Math binding is uninitialized or unavailable'); }
    if (binding !== mathObject || manifest.mathIntrinsics.some(name => hasOwn(MATH_CONSTANTS, name)
        ? dataValue(mathObject, name) !== MATH_CONSTANTS[name]
        : !mathMethods.get(name) || dataValue(mathObject, name) !== mathMethods.get(name))) {
      refuse('KERNEL_MATH_BINDING', 'A required Math binding, method or constant has changed');
    }
  }

  function ensurePages(requiredBytes) {
    const pages = maximum(1, align(requiredBytes, PAGE_BYTES) / PAGE_BYTES);
    if (!isSafeInteger(requiredBytes) || pages * PAGE_BYTES > limit)
      refuse('KERNEL_MEMORY_LIMIT', 'Page-rounded Wasm allocation exceeds the configured limit');
    const currentPages = memory.buffer.byteLength / PAGE_BYTES;
    if (pages > currentPages) memory.grow(pages - currentPages);
    return memory.buffer;
  }

  // Source adapters that own all packing and publication can borrow the
  // executable's private rows. A trap may leave these rows partially written.
  // No public Three.js object may refer to them. The adapter establishes each
  // live input anew and only publishes after run() returns successfully.
  if (residentF64 && (!generalControl || !littleEndian || preserveAliasing || fallback || captureGuard ||
      prefixWidths || manifest.typedArrayMethods || manifest.resultType !== 'void' ||
      manifest.parameters.some(param => param.type !== 'f64[]' && param.type !== 'f64')))
    refuse('KERNEL_ABI_MISMATCH', 'Resident rows require a checked, disjoint f64 workspace');
  let workspace;
  function reserveF64(...lengths) {
    if (disposed) refuse('KERNEL_DISPOSED', 'The numeric kernel has been disposed');
    if (lengths.length !== boundParameters.length)
      refuse('KERNEL_ARGUMENT_COUNT', 'Expected one length per resident array');
    if (workspace && workspace.buffer === memory.buffer &&
        lengths.every((length, i) => length === workspace.lengths[i])) return workspace;
    let requiredBytes = 0;
    for (const length of lengths) {
      if (!isSafeInteger(length) || length < 0 || length > 0xfffffff0)
        refuse('KERNEL_LOOP_EXTENT', 'Invalid resident array length');
      requiredBytes += length * 8;
    }
    const buffer = ensurePages(requiredBytes);
    const views = [], args = [], scalarSlots = [];
    let offset = 0;
    for (const param of manifest.parameters) {
      if (param.type === 'f64') {
        scalarSlots.push(args.length);
        args.push(0);
      } else {
        const length = lengths[views.length];
        views.push(new F64Array(buffer, offset, length));
        args.push(offset);
        offset += length * 8;
      }
    }
    args.push(...lengths);
    const next = Object.freeze({buffer, lengths:Object.freeze(lengths), views:Object.freeze(views),
      run(...scalars) {
        if (disposed || workspace !== next || memory.buffer !== buffer)
          refuse('KERNEL_STALE_WORKSPACE', 'The resident storage layout has changed');
        if (scalars.length !== scalarSlots.length)
          refuse('KERNEL_ARGUMENT_COUNT', 'Expected one value per resident scalar');
        for (let i = 0; i < scalars.length; i++) {
          if (typeof scalars[i] !== 'number') refuse('KERNEL_SCALAR_TYPE', 'Expected a numeric resident scalar');
          args[scalarSlots[i]] = scalars[i];
        }
        try {
          checkMath();
          execute(...args);
        } catch (cause) {
          const error = cause instanceof NumericKernelGuardError ? cause :
            new NumericKernelGuardError('KERNEL_EXECUTION_FAILED', 'Wasm execution failed before publication', { cause });
          stats.lastGuardFailure = error.code;
          throw error;
        }
        stats.wasmCalls++;
        stats.lastGuardFailure = null;
      },
    });
    workspace = next;
    return next;
  }

  function prepare(args) {
    if (args.length !== manifest.parameters.length) refuse('KERNEL_ARGUMENT_COUNT', 'Argument count differs from the ABI');
    if (!littleEndian) refuse('KERNEL_ENDIANNESS', 'This packing ABI requires a little-endian host');
    const records = [];
    const values = [...args];
    for (let i = 0; i < manifest.parameters.length; i++) {
      const param = manifest.parameters[i];
      if (param.type === 'f64') {
        if (typeof args[i] !== 'number') refuse('KERNEL_SCALAR_TYPE', `${param.name} must be a number without coercion`);
      } else if (param.type === 'boolean') {
        if (typeof args[i] !== 'boolean') refuse('KERNEL_SCALAR_TYPE', `${param.name} must be a boolean without coercion`);
        values[i] = args[i] ? 1 : 0;
      } else {
        records.push({ ...arrayInfo(args[i], param, boundSet.has(i), manifest.typedArrayMethods), param, index: i });
      }
    }
    const lengths = new Map(records.map(record => [record.index, record.length]));
    const counts = boundParameters.map(index => lengths.get(index));
    if (counts.some(count => count > 0xfffffff0)) refuse('KERNEL_LOOP_EXTENT', 'Loop extent exceeds the non-wrapping i32 range');
    for (const pass of passes) {
      if (lengths.get(pass.boundParameter) % pass.loopStride !== 0) {
        refuse('KERNEL_LOOP_EXTENT', 'Incomplete final record requires original JavaScript bounds semantics');
      }
    }
    let requiredBytes = 0;
    for (const record of records) {
      const access = record.param.access;
      // Pack each parameter once, covering the union of every pass's accessed
      // prefix. Later passes see earlier writes in the same private memory.
      // An indirect view's accessed extent is unknown before execution. Preserve
      // the full view, including untouched scatter destinations and tails.
      record.count = checkedIndexing ? (record.param.read || record.param.write ? record.length : 0)
        : pipeline ? access.minimumLength
        : manifest.version >= 4 ? maximum(access.indexed ? counts[0] : 0, access.minimumLength) : counts[0];
      if (pipeline) for (const index of access.loopBounds) record.count = maximum(record.count, lengths.get(index));
      record.byteLength = record.count * record.elementBytes;
      record.ptr = align(requiredBytes, record.elementBytes);
      requiredBytes = record.ptr + record.byteLength;
    }
    if (!isSafeInteger(requiredBytes) || (!preserveAliasing && !fitResultPrefixes && requiredBytes > limit)) {
      refuse('KERNEL_MEMORY_LIMIT', `Packed update requires ${requiredBytes} bytes; limit is ${limit}`);
    }
    for (const record of records) {
      if (record.length < record.count) refuse('KERNEL_ARRAY_LENGTH', `${record.param.name} is shorter than its accessed extent`);
    }
    // At most 64 parameter views: no per-element guard scan or scene traversal.
    // Only accessed prefixes matter; overlapping unused tails are harmless.
    for (let i = 0; !preserveAliasing && i < records.length; i++) {
      for (let j = 0; j < i; j++) {
        const a = records[i], b = records[j];
        // Ordered reductions can read the same input twice (e.g. dot(a, a)).
        // Unshared fixed buffers cannot change between the two private copies.
        if ((manifest.version < 5 || a.param.write || b.param.write) &&
            a.byteLength && b.byteLength && a.buffer === b.buffer &&
            a.offset < b.offset + b.byteLength && b.offset < a.offset + a.byteLength) {
          refuse('KERNEL_ARRAY_ALIAS', `${a.param.name} and ${b.param.name} have overlapping accessed storage`);
        }
      }
    }
    const storage = preserveAliasing ? planNumericStorage(records, refuse) : null;
    if (storage) requiredBytes = storage.requiredBytes;
    // MarchingCubes reserves its maximum polygon capacity once, even for a
    // nearly empty surface. Keep the full alias checks above. Under memory
    // pressure, fit as many complete output records as the private pages allow.
    // Inputs, caches, lookup tables and ordinary writable arrays stay whole.
    const pageLimit = limit - limit % PAGE_BYTES;
    if (fitResultPrefixes && requiredBytes > pageLimit) {
      const layout = (capacity, install) => {
        let end = 0;
        for (const record of records) {
          const width = prefixWidths.get(record.index);
          const count = width === undefined || capacity * width >= record.length
            ? record.count : capacity * width;
          const ptr = align(end, record.elementBytes);
          end = ptr + count * record.elementBytes;
          if (install) { record.ptr = ptr; record.count = count; }
        }
        return end;
      };
      let low = 0, high = pageLimit;
      while (low < high) {
        const middle = low + ((high - low + 1) >>> 1);
        if (layout(middle, false) <= pageLimit) low = middle;
        else high = middle - 1;
      }
      requiredBytes = layout(low, true);
      // The checked ABI takes one length per array, in declaration order.
      // A store outside a private output window must never reach the next array.
      for (let i = 0; i < records.length; i++) {
        if (prefixWidths.has(records[i].index)) counts[i] = records[i].count;
      }
    }
    if (!Number.isSafeInteger(requiredBytes) || requiredBytes > limit) {
      refuse('KERNEL_MEMORY_LIMIT', `Packed update requires ${requiredBytes} bytes; limit is ${limit}`);
    }
    // Acquire every view AFTER possible memory.grow; never retain detached views.
    const scratchBuffer = ensurePages(requiredBytes);
    checkArrayIteration();
    for (const record of records) values[record.index] = record.ptr;
    const inputs = [], outputs = [], prefixes = prefixWidths ? [] : null;
    let copiedBytes = 0;
    if (storage) {
      for (const [spans, destination, reverse] of [
        [storage.inputs, inputs, false], [storage.outputs, outputs, true],
      ]) for (const span of spans) {
        const source = new U8Array(span.buffer, span.offset, span.byteLength);
        const scratch = new U8Array(scratchBuffer, span.ptr, span.byteLength);
        destination.push({ target: reverse ? source : scratch, args: [reverse ? scratch : source] });
        copiedBytes += span.byteLength;
      }
    } else {
      for (const record of records) {
        const width = prefixWidths?.get(record.index);
        if (width !== undefined) {
          if (record.length) prefixes.push({ record, width });
          continue;
        }
        const source = new record.ArrayType(record.buffer, record.offset, record.count);
        const scratch = new record.ArrayType(scratchBuffer, record.ptr, record.count);
        if (record.param.read) { inputs.push({ target: scratch, args: [source] }); copiedBytes += record.byteLength; }
        if (record.param.write) { outputs.push({ target: source, args: [scratch] }); copiedBytes += record.byteLength; }
      }
    }
    return { inputs, outputs, prefixes, scratchBuffer, copiedBytes, values, counts };
  }

  function run(...args) {
    if (disposed) refuse('KERNEL_DISPOSED', 'The numeric kernel has been disposed');
    let prepared;
    let result;
    try {
      checkArrayIteration();
      checkMath();
      if (captureGuard && !captureGuard()) refuse('KERNEL_CAPTURE_BINDING', 'A live numeric helper capture changed');
      prepared = prepare(args);
      for (const copy of prepared.inputs) apply(typedSet, copy.target, copy.args);
      // Revalidate after preparation (including a possible host memory.grow).
      // Only captured native Math functions can be called by Wasm. Their f64
      // arguments require no user coercion and cannot rebind Math mid-call.
      checkMath();
      checkArrayIteration();
      if (captureGuard && !captureGuard()) refuse('KERNEL_CAPTURE_BINDING', 'A live numeric helper capture changed');
      if (manifest.typedArrayMethods) for (let i = 0; i < manifest.parameters.length; i++) {
        const param = manifest.parameters[i];
        if (hasOwn(ARRAY_TYPES, param.type)) arrayInfo(args[i], param, boundSet.has(i), manifest.typedArrayMethods);
      }
      result = execute(...prepared.values, ...prepared.counts);
      if (manifest.version >= 5 && manifest.resultType === 'f64' && typeof result !== 'number') {
        refuse('KERNEL_ABI_MISMATCH', 'Numeric return was not produced before publication');
      }
      // Size every copy before publishing anything, including writes to the
      // normal cache. A bad result or allocation failure retains source execution.
      if (prepared.prefixes) {
        if (!isSafeInteger(result) || result < 0)
          refuse('KERNEL_RESULT_EXTENT', 'Expected a nonnegative integer output count');
        for (const { record, width } of prepared.prefixes) {
          const count = result * width;
          if (count > record.count)
            refuse('KERNEL_RESULT_EXTENT', 'Produced prefix exceeds its destination');
          const bytes = count * record.elementBytes;
          if (bytes) {
            const target = new U8Array(record.buffer, record.offset, bytes);
            const source = new U8Array(prepared.scratchBuffer, record.ptr, bytes);
            prepared.outputs.push({ target, args: [source] });
            prepared.copiedBytes += bytes;
          }
        }
      }
      // The Boolean result tag is mandatory: older readers reject it instead
      // of silently exposing an internal f64 0/1 as a JavaScript Number.
      if (manifest.resultType === 'boolean' && result !== 0 && result !== 1) {
        refuse('KERNEL_ABI_MISMATCH', 'Boolean return was not produced before publication');
      }
      if (manifest.resultType === 'array' && result !== manifest.resultParameter) {
        refuse('KERNEL_ABI_MISMATCH', 'Borrowed-array return was not produced before publication');
      }
    } catch (cause) {
      const error = cause instanceof NumericKernelGuardError ? cause :
        new NumericKernelGuardError('KERNEL_EXECUTION_FAILED', 'Wasm preparation/execution failed before publication', { cause });
      stats.lastGuardFailure = error.code;
      if (!fallback) throw error;
      stats.fallbackCalls++;
      return apply(fallback, this, args);
    }
    // No user code, memory growth, coercion, or allocation between validated
    // execution and publication. Never rerun fallback after publishing outputs.
    for (const copy of prepared.outputs) apply(typedSet, copy.target, copy.args);
    stats.wasmCalls++;
    stats.lastGuardFailure = null;
    stats.copiedBytes += prepared.copiedBytes;
    if (manifest.version >= 5 && manifest.resultType === 'f64') return result;
    if (manifest.resultType === 'boolean') return result === 1;
    if (manifest.resultType === 'array') return args[manifest.resultParameter];
  }

  return Object.freeze({
    manifest,
    run,
    ...(residentF64 ? {reserveF64} : {}),
    get diagnostics() { return Object.freeze({ ...stats, memoryBytes: memory?.buffer.byteLength ?? 0, disposed }); },
    dispose() { disposed = true; memory = null; execute = null; workspace = null; },
  });
}
