/**
 * Static host for application call-site specialization. This module is kept in
 * its own ESM scope so application bindings cannot shadow the runtime's native
 * globals. No Wasm is instantiated until an admitted target is actually called.
 */
import { instantiateNumericKernel, numericArrayIterationIntact } from "./numeric_kernel_runtime.mjs";

const apply = Reflect.apply;
const hasOwn = Object.hasOwn;
const define = Object.defineProperty;
const sameValue = Object.is;
const isArray = Array.isArray;
const U8Array = Uint8Array;
const ARRAY_TAGS = Object.freeze({
  "f32[]": "Float32Array", "f64[]": "Float64Array",
  "i8[]": "Int8Array", "u8[]": "Uint8Array", "u8c[]": "Uint8ClampedArray",
  "i16[]": "Int16Array", "u16[]": "Uint16Array",
  "i32[]": "Int32Array", "u32[]": "Uint32Array",
});
const CAPTURE_ARRAY_TAGS = Object.freeze(Object.fromEntries(
  Object.values(ARRAY_TAGS).map(tag => [tag, true]),
));
const typedTag = Object.getOwnPropertyDescriptor(
  Object.getPrototypeOf(Float64Array.prototype),
  Symbol.toStringTag,
).get;
const records = new WeakMap();

// Native slot reads reject proxies and ordinary objects without consulting their
// properties. The kernel separately enforces prototypes, ownership and lengths.
function captureValueMatches(kind, value) {
  return kind === 'number' ? typeof value === 'number'
    : kind === 'scalar' ? typeof value === 'number' || typeof value === 'boolean'
    : hasOwn(CAPTURE_ARRAY_TAGS, apply(typedTag, value, []));
}

function captureTypeMatches(kind, type) {
  return kind === 'number' ? type === 'f64'
    : kind === 'scalar' ? type === 'f64' || type === 'boolean' : hasOwn(ARRAY_TAGS, type);
}

// A guard miss must not expose compiler-added arguments to the source function,
// or invoke a changed Array iterator/species while reconstructing its arguments.
function sourceArguments(values, count) {
  const args = [];
  for (let i = 0; i < count; i++) define(args, i, {
    value: values[i], writable: true, enumerable: true, configurable: true,
  });
  return args;
}

function state(target, bytes, parameterTypes = null, resolveMath = null, preserveAliasing = false,
  captures = null, captureGuard = null) {
  return {
    target,
    fallback: captures === null ? target : function (...values) {
      return apply(target, this, sourceArguments(values, captures.parameterCount));
    },
    bytes,
    parameterTypes,
    resolveMath,
    preserveAliasing,
    captureGuard,
    captures,
    attempted: false,
    kernel: null,
    initializationFailure: null,
    retainedCalls: 0,
  };
}

/**
 * Create a private dispatch token without changing the original function.
 * Alternatives are trusted ahead-of-time compiler products, never JIT source.
 * Their native slot checks select an ABI; the kernel still performs every
 * ownership, shape, alias, length and scalar guard before executing.
 * resolveMath is an optional compiler-produced `() => Math` in the target's
 * lexical environment; creating a token must not evaluate that live binding.
 * preserveAliasing is a producer assertion for ALL variants: their loads/stores
 * preserve source order without optimizations assuming disjoint parameters.
 * Storage identity and mixed-type overlap guards still run on each invocation.
 * captureOptions describes compiler-added read-only bindings. Array contents
 * participate in the same ordered storage transaction as ordinary arguments.
 * captureKinds defaults to scalar Numbers for existing generated applications.
 * The resolver may only read proven declarative bindings in the helper environment;
 * it is not an application callback. Capture values never become source args.
 */
export function createNumericDispatch(
  target, bytes, alternatives = [], resolveMath = null, preserveAliasing = false, captureOptions = null, inputGuard = null,
) {
  if (typeof preserveAliasing !== "boolean")
    throw new TypeError("preserveAliasing must be a boolean");
  if (typeof target !== "function")
    throw new TypeError("Numeric dispatch target must be a function");
  if (resolveMath !== null && typeof resolveMath !== "function")
    throw new TypeError("resolveMath must be a function or null");
  if (inputGuard !== null && typeof inputGuard !== 'function')
    throw new TypeError('inputGuard must be a function or null');
  if (!Array.isArray(alternatives) || alternatives.length > 16)
    throw new TypeError("Expected at most 16 numeric dispatch alternatives");
  let captures = null, root;
  if (captureOptions !== null) {
    const {parameterCount, captureCount, resolve} = captureOptions;
    if (!Number.isInteger(parameterCount) || parameterCount < 0 ||
        !Number.isInteger(captureCount) || captureCount < 1 || parameterCount + captureCount > 64 ||
        typeof resolve !== 'function') throw new TypeError('Invalid numeric helper capture contract');
    const captureKinds = captureOptions.captureKinds === undefined
      ? Array(captureCount).fill('number') : captureOptions.captureKinds;
    if (!isArray(captureKinds) || captureKinds.length !== captureCount)
      throw new TypeError('Invalid numeric helper capture kinds');
    for (let i = 0; i < captureCount; i++)
      if (captureKinds[i] !== 'number' && captureKinds[i] !== 'array' && captureKinds[i] !== 'scalar')
        throw new TypeError('Invalid numeric helper capture kinds');
    captures = Object.freeze({parameterCount, captureCount, resolve,
      captureKinds: Object.freeze(captureKinds.slice())});
  }
  const captureGuard = captures === null && inputGuard === null ? null : () => {
    try {
      if (inputGuard && !inputGuard()) return false;
      if (captures === null) return true;
      const values = captures.resolve();
      if (!root.captureValues || !isArray(values) || values.length !== captures.captureCount) return false;
      for (let i = 0; i < values.length; i++)
        if (!captureValueMatches(captures.captureKinds[i], values[i]) ||
            !sameValue(values[i], root.captureValues[i])) return false;
      return true;
    } catch { return false; }
  };
  const variants = alternatives.map((variant) => {
    if (
      !variant ||
      !Array.isArray(variant.parameterTypes) ||
      variant.parameterTypes.length > 64 ||
      variant.parameterTypes.some(
        (type) => !["f64", "boolean"].includes(type) && !hasOwn(ARRAY_TAGS, type),
      )
    ) {
      throw new TypeError("Invalid numeric dispatch alternative ABI");
    }
    if (captures && (variant.parameterTypes.length !== captures.parameterCount + captures.captureCount ||
        variant.parameterTypes.slice(captures.parameterCount).some((type, index) =>
          !captureTypeMatches(captures.captureKinds[index], type))))
      throw new TypeError('Numeric helper capture kinds must match the parameter tail');
    return state(target, variant.bytes, variant.parameterTypes.slice(), resolveMath, preserveAliasing, captures, captureGuard);
  });
  const token = Object.freeze({});
  const primary = state(target, bytes, null, resolveMath, preserveAliasing, captures, captureGuard);
  root = { primary, variants, selected: primary, identityMisses: 0,
    captures, active: false, captureValues: null, captureMisses: 0, reentrantMisses: 0 };
  records.set(token, root);
  return token;
}

function matches(types, args) {
  if (types.length !== args.length) return false;
  try {
    return types.every((type, index) =>
      type === "f64"
        ? typeof args[index] === "number"
        : type === "boolean" ? typeof args[index] === "boolean"
        : apply(typedTag, args[index], []) === ARRAY_TAGS[type],
    );
  } catch {
    return false;
  }
}

/**
 * callee, receiver and args have already been evaluated in source order. Identity misses
 * (including shadowed bindings) and pre-initialization calls in ESM cycles must
 * invoke that actual callee, never the statically analyzed function by name.
 * Namespace calls preserve their module receiver on every retained source path.
 * Admitted native bodies cannot observe this, so the receiver is not a Wasm input.
 */
export function dispatchNumericCall(token, callee, args, receiver = undefined) {
  const root = records.get(token);
  if (!root || root.primary.target !== callee) {
    if (root) root.identityMisses++;
    return apply(callee, receiver, args);
  }
  if (!root.captures) return executeNumericCall(root, callee, args, receiver);
  if (root.active) {
    root.reentrantMisses++;
    root.primary.retainedCalls++;
    return apply(callee, receiver, args);
  }
  root.active = true;
  try {
    let captures;
    try {
      if (args.length !== root.captures.parameterCount || !numericArrayIterationIntact()) throw null;
      captures = root.captures.resolve();
      if (!isArray(captures) || captures.length !== root.captures.captureCount) throw null;
      for (let i = 0; i < captures.length; i++)
        if (!captureValueMatches(root.captures.captureKinds[i], captures[i])) throw null;
    } catch {
      root.captureMisses++;
      root.primary.retainedCalls++;
      return apply(callee, receiver, args);
    }
    root.captureValues = captures;
    return executeNumericCall(root, callee, [...args, ...captures], receiver);
  } finally {
    root.captureValues = null;
    root.active = false;
  }
}

function executeNumericCall(root, callee, args, receiver) {
  const record =
    root.variants.find((variant) => matches(variant.parameterTypes, args)) ?? root.primary;
  root.selected = record;
  if (!record.attempted) {
    // A patched shared iterator must not run while constructing the byte array
    // or reading the manifest. Leave registration retryable after restoration.
    if (!numericArrayIterationIntact()) {
      record.retainedCalls++;
      return apply(record.fallback, receiver, args);
    }
    // Set before initialization: host policy hooks may reenter the application.
    record.attempted = true;
    try {
      const kernel = instantiateNumericKernel(new U8Array(record.bytes), {
        fallback: record.fallback,
        resolveMath: record.resolveMath,
        preserveAliasing: record.preserveAliasing,
        captureGuard: record.captureGuard,
      });
      if (
        (record.parameterTypes &&
        (kernel.manifest.parameters.length !== record.parameterTypes.length ||
          kernel.manifest.parameters.some((param, i) => param.type !== record.parameterTypes[i]))) ||
        (record.captures && (kernel.manifest.parameters.length !==
          record.captures.parameterCount + record.captures.captureCount ||
          kernel.manifest.parameters.slice(record.captures.parameterCount).some((param, index) =>
            !captureTypeMatches(record.captures.captureKinds[index], param.type))))
      ) {
        kernel.dispose();
        throw new TypeError("Dispatch alternative does not match its embedded Wasm ABI");
      }
      record.kernel = kernel;
    } catch {
      // A policy hook can throw any value, including objects with hostile getters.
      record.initializationFailure = "KERNEL_INITIALIZATION_FAILED";
    }
    record.bytes = null;
  }
  if (record.kernel) return apply(record.kernel.run, receiver, args);
  record.retainedCalls++;
  return apply(record.fallback, receiver, args);
}

/** Diagnostics are opt-in; generated applications do not gain new exports. */
export function numericDispatchDiagnostics(token) {
  const root = records.get(token);
  if (!root) throw new TypeError("Unknown numeric dispatch token");
  const all = [root.primary, ...root.variants];
  return Object.freeze({
    initialized: all.some((record) => record.attempted),
    initializationFailure: root.selected.initializationFailure,
    retainedCalls: all.reduce((count, record) => count + record.retainedCalls, 0),
    identityMisses: root.identityMisses,
    ...(root.captures ? {captureMisses: root.captureMisses, reentrantMisses: root.reentrantMisses} : {}),
    kernel: root.selected.kernel?.diagnostics ?? null,
    variants: Object.freeze(
      all.map((record) =>
        Object.freeze({
          initialized: record.attempted,
          kernel: record.kernel?.diagnostics ?? null,
        }),
      ),
    ),
  });
}

// One registry per emitted dispatcher ESM instance, shared by all linked chunks.
// Keys are the actual original functions, not export names, URLs or properties.
// Neither registration nor lookup reads application object properties or keeps
// otherwise unreachable functions alive. Private dispatch tokens stay private.
const sharedTargets = new WeakMap();

/**
 * Compiler-only producer entry point. The target/bytecode pairing must satisfy
 * the same closure proof as createNumericDispatch; the registry is not a trust
 * boundary or a way to authenticate third-party Wasm. Registration is lazy and
 * preserves the target's exports, descriptors, name, length and identity.
 *
 * The first registration owns cross-module calls. Re-exporting a target never
 * needs another registration, and accidentally registering it twice must not
 * reset an already initialized kernel or switch budgets with evaluation order.
 */
export function registerNumericDispatch(...args) {
  const token = apply(createNumericDispatch, undefined, args);
  const target = args[0];
  if (!sharedTargets.has(target)) sharedTargets.set(target, token);
  return token;
}

/**
 * Direct imports use the default undefined receiver; namespace calls supply the
 * module object. Evaluate the callee and arguments BEFORE entering here, just
 * as for local dispatch. Live rebindings,
 * early ESM-cycle calls, uncompiled dependencies and shadowed names use the
 * actual callee. A WeakMap miss does not invoke getters or proxy traps.
 */
export function dispatchImportedNumericCall(callee, args, receiver = undefined) {
  return dispatchNumericCall(sharedTargets.get(callee), callee, args, receiver);
}

/** Opt-in diagnostics without exposing registrations or changing app exports. */
export function importedNumericDispatchDiagnostics(target) {
  const token = sharedTargets.get(target);
  return token ? numericDispatchDiagnostics(token) : null;
}

// Loop islands retain their ORIGINAL statement in the original lexical scope.
// A private fallback marker means "execute that statement", not replay its
// enclosing callback. Never catch a failure after kernel output publication.
const retainedLoop = Object.freeze({});
const loopRecords = new WeakMap();

/**
 * Compiler-only token for a void, closed loop with source-ordered array writes.
 * resolveCaptures passed to dispatchNumericLoop may only read declarative
 * bindings; no property/global-object access, coercion or application call.
 * The producer must exclude returns, escaping control and outer scalar writes.
 * Registration starts no Wasm/GPU work. Each token owns one bounded AOT family.
 * resolveHelperMath, when supplied, closes over the immutable helper graph's
 * module environment. The per-invocation resolver remains in the loop's own
 * lexical environment; neither binding is read until a guarded native attempt.
 */
export function createNumericLoopDispatch(bytes, alternatives = [], resolveHelperMath = null, captureOptions = null, guardInputs = false) {
  if (resolveHelperMath !== null && typeof resolveHelperMath !== "function")
    throw new TypeError("resolveHelperMath must be a function or null");
  if (typeof guardInputs !== 'boolean') throw new TypeError('guardInputs must be a boolean');
  const record = { active: false, resolveMath: null, captureMisses: 0, reentrantMisses: 0,
    guardInputs, resolveCaptures:null, captureValues:null };
  const inputGuard = guardInputs ? () => {
    const values = record.resolveCaptures?.();
    if (!isArray(values) || !record.captureValues || values.length !== record.captureValues.length) return false;
    for (let i=0; i<values.length; i++) if (!sameValue(values[i], record.captureValues[i])) return false;
    return true;
  } : null;
  record.fallback = () => retainedLoop;
  record.dispatch = createNumericDispatch(record.fallback, bytes, alternatives,
    () => {
      // The runtime checks the global Math descriptor BEFORE invoking this
      // resolver. These compiler-produced closures only read lexical bindings.
      // A helper's module binding and a callback's local binding must BOTH be
      // the guarded intrinsic object when both are used. Never evaluate a
      // callback's unrelated/shadowed Math for a helper-only intrinsic call.
      const local = record.resolveMath === null ? undefined : record.resolveMath();
      if (resolveHelperMath === null) return local;
      const helper = resolveHelperMath();
      return record.resolveMath === null || local === helper ? helper : undefined;
    }, true, captureOptions, inputGuard);
  const token = Object.freeze({});
  loopRecords.set(token, record);
  return token;
}

/**
 * Synchronous predicate at the source loop boundary. False means no outputs
 * were published: execute the original loop there exactly once. This includes
 * early ESM-cycle calls, unresolved/TDZ captures, no-Wasm hosts, shape/ownership
 * guard misses, bounds traps and exhausted native iteration budgets.
 * Captures and the Math resolver are refreshed for EVERY invocation, including
 * different instances of one closure. No first-call captured state is retained.
 */
export function dispatchNumericLoop(token, resolveCaptures, resolveMath = null) {
  const record = loopRecords.get(token);
  if (!record) return false;
  if (record.active) { record.reentrantMisses++; return false; }
  record.active = true;
  try {
    let args;
    try { args = resolveCaptures(); }
    catch { record.captureMisses++; return false; }
    if (record.guardInputs) { record.resolveCaptures = resolveCaptures; record.captureValues = args; }
    record.resolveMath = resolveMath;
    // dispatchNumericCall only falls back before publication. In particular,
    // do not wrap this in a catch that could replay a partially published loop.
    return dispatchNumericCall(record.dispatch, record.fallback, args) !== retainedLoop;
  } finally {
    record.resolveMath = null;
    record.resolveCaptures = null;
    record.captureValues = null;
    record.active = false;
  }
}

/** Opt-in inspection; generated applications do not add diagnostic exports. */
export function numericLoopDispatchDiagnostics(token) {
  const record = loopRecords.get(token);
  if (!record) throw new TypeError("Unknown numeric loop dispatch token");
  const diagnostics = numericDispatchDiagnostics(record.dispatch);
  return Object.freeze({ ...diagnostics,
    captureMisses: record.captureMisses + (diagnostics.captureMisses ?? 0),
    reentrantMisses: record.reentrantMisses + (diagnostics.reentrantMisses ?? 0) });
}

// Scalar outputs travel through an owned f64 channel. The compiler publishes
// these to proven-mutable lexical bindings only AFTER native array publication.
const LoopStateArray = Float64Array;

/**
 * Compiler-only variant for loops updating outer counters, reductions or flags.
 * Captures end with stateCount current primitive Numbers or explicitly tagged
 * Booleans. Older callers omit stateKinds and retain Number-only behavior. No coercion, global
 * property access or state publication is allowed while evaluating captures.
 * Null means run the original statements; a non-null private f64 result means
 * the generated caller must assign its scalar outputs without yielding.
 */
export function dispatchNumericStateLoop(token, resolveCaptures, stateCount, resolveMath = null, stateKinds = null) {
  if (typeof stateCount !== "number" || !(stateCount > 0 && stateCount <= 64 && stateCount % 1 === 0))
    return null;
  if (stateKinds !== null) {
    if (!isArray(stateKinds) || stateKinds.length !== stateCount) return null;
    for (let i = 0; i < stateCount; i++)
      if (stateKinds[i] !== 'number' && stateKinds[i] !== 'boolean') return null;
  }
  let state = null;
  const completed = dispatchNumericLoop(token, () => {
    const args = resolveCaptures(), start = args.length - stateCount;
    if (start < 0) throw retainedLoop;
    for (let i = start; i < args.length; i++)
      if (typeof args[i] !== (stateKinds?.[i - start] ?? 'number')) throw retainedLoop;
    if (state === null) {
      state = new LoopStateArray(stateCount);
      for (let i = 0; i < stateCount; i++) state[i] = stateKinds?.[i] === 'boolean'
        ? args[start + i] ? 1 : 0 : args[start + i];
    } else {
      // Guard reads compare public scalar inputs against the original private
      // snapshot. They neither repack nor replace the output channel.
      for (let i=0; i<stateCount; i++) {
        const value = stateKinds?.[i] === 'boolean' ? args[start+i] ? 1 : 0 : args[start+i];
        if (!sameValue(value, state[i])) throw retainedLoop;
      }
    }
    // args is a fresh compiler-created literal, never an application array.
    args.length = start;
    args[start] = state;
    return args;
  }, resolveMath);
  return completed ? state : null;
}
