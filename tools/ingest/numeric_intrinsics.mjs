/**
 * Wasm lowering for a deliberately bounded set of Math operations.
 * The caller proves lexical resolution; the host guards the actual Math object
 * and method identities before each execution. Never use this as a name-only
 * rewrite of arbitrary property calls. All operands must already be Numbers.
 * Transcendentals call the captured native Math implementation through a fixed
 * import contract, preserving browser Number results without approximations.
 *
 * Reference semantics: ECMA-262, Math object; Wasm core, floating-point numerics.
 * https://tc39.es/ecma262/multipage/numbers-and-dates.html#sec-math-object
 * https://webassembly.github.io/spec/core/exec/numerics.html
 */
import { emitToUint32 } from './numeric_integer.mjs';

const UNARY = Object.freeze({
  abs: [0x99], ceil: [0x9b], floor: [0x9c], trunc: [0x9d], sqrt: [0x9f],
  fround: [0xb6, 0xbb], // round to f32 here, then promote back to a JS Number
});
// Specified binary64 values, independent of the build host's mutable Math
// binding. Execution still requires the source binding and data descriptors.
const MATH_CONSTANTS = Object.freeze({
  E: 2.718281828459045, LN10: 2.302585092994046, LN2: 0.6931471805599453,
  LOG10E: 0.4342944819032518, LOG2E: 1.4426950408889634, PI: 3.141592653589793,
  SQRT1_2: 0.7071067811865476, SQRT2: 1.4142135623730951,
});
export const MATH_IMPORT_ARITIES = Object.freeze({
  sin: 1, cos: 1, tan: 1, asin: 1, acos: 1, atan: 1, atan2: 2,
  exp: 1, log: 1, pow: 2, acosh: 1, asinh: 1, atanh: 1, cbrt: 1,
  cosh: 1, expm1: 1, f16round: 1, log1p: 1, log2: 1, log10: 1, sinh: 1, tanh: 1,
});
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

export function createMathIntrinsicCompiler(enabled, fail) {
  const used = new Set(), imported = new Map(), operators = new Set();
  return {
    operator(operator, left, right) {
      const name = operator === '%' ? 'remainder' : operator === '**' ? 'power' : null;
      if (!name) return null;
      // Wasm has neither f64 remainder nor exponentiation. Keep the host's
      // Number operators, without reading the source's mutable Math binding.
      // Both operands have already passed numeric closure and run left to right.
      operators.add(name);
      return [...left, ...right, 0x10, {operatorImport: name}];
    },
    constant(node, shadowed) {
      if (node.type !== 'MemberExpression' || node.object.type !== 'Identifier' ||
          node.object.name !== 'Math' || shadowed) return null;
      if (!enabled || node.optional || node.computed || node.property.type !== 'Identifier' ||
          !Object.hasOwn(MATH_CONSTANTS, node.property.name))
        fail('Math constants require an admitted unshadowed binding and a standard direct property', node);
      used.add(node.property.name);
      return number(MATH_CONSTANTS[node.property.name]);
    },
    call(node, emitArgument, shadowed, allocateLocal) {
      const callee = node.callee;
      if (callee.type !== 'MemberExpression' || callee.object.type !== 'Identifier' ||
          callee.object.name !== 'Math') return null;
      if (!enabled || shadowed || node.optional || callee.optional || callee.computed ||
          callee.property.type !== 'Identifier' || node.arguments.some(arg => arg.type === 'SpreadElement')) {
        fail('Math calls require an explicitly admitted, unshadowed binding and positional numbers', node);
      }
      const name = callee.property.name;
      const variadic = name === 'min' || name === 'max';
      const hypot = name === 'hypot';
      const nativeArity = hypot ? node.arguments.length
        : Object.hasOwn(MATH_IMPORT_ARITIES, name) ? MATH_IMPORT_ARITIES[name] : null;
      if (!variadic && !Object.hasOwn(UNARY, name) &&
          !['round', 'sign', 'imul', 'clz32'].includes(name) && nativeArity === null) {
        fail(`Math.${name} has no closed numeric lowering`, node);
      }
      if (nativeArity !== null && node.arguments.length !== nativeArity)
        fail(`Math.${name} requires exactly ${nativeArity} numeric arguments`, node);
      if (variadic || hypot ? node.arguments.length > 64 : node.arguments.length !== (nativeArity ?? (name === 'imul' ? 2 : 1))) {
        fail('Unary Math calls require one argument, imul two; min/max/hypot admit at most 64', node);
      }
      used.add(name);
      if (nativeArity !== null) {
        // A kernel can use several hypot arities. Give each an exact Wasm
        // signature while retaining ONE guarded source Math.hypot identity.
        // Never fold hypot: source scaling/rounding and Infinity-before-NaN
        // behavior belong to the host, including zero and one arguments.
        const importName = hypot ? `hypot:${nativeArity}` : name;
        imported.set(importName, nativeArity);
        return [...node.arguments.flatMap(emitArgument), 0x10, {mathImport: importName}];
      }
      if (variadic) {
        if (!node.arguments.length) return number(name === 'min' ? Infinity : -Infinity);
        // Every argument is pure, numeric, evaluated once in source order. The
        // non-trapping fold preserves NaN propagation and both signs of zero.
        const bytes = emitArgument(node.arguments[0]);
        for (const arg of node.arguments.slice(1)) bytes.push(...emitArgument(arg), name === 'min' ? 0xa4 : 0xa5);
        return bytes;
      }
      const value = emitArgument(node.arguments[0]);
      if (name === 'imul') {
        return [...emitToUint32(value, allocateLocal),
          ...emitToUint32(emitArgument(node.arguments[1]), allocateLocal), 0x6c, 0xb7];
      }
      if (name === 'clz32') return [...emitToUint32(value, allocateLocal), 0x67, 0xb8];
      if (Object.hasOwn(UNARY, name)) return [...value, ...UNARY[name]];
      const x = allocateLocal();
      if (name === 'sign') {
        return [...value, ...set(x), ...get(x), ...number(0), 0x61,
          ...get(x), ...get(x), 0x62, 0x72, // x == 0 || x != x
          0x04, 0x7c, ...get(x), 0x05, ...number(1), ...get(x), 0xa6, 0x0b];
      }
      const floor = allocateLocal();
      // JS rounds half ties toward +infinity, not Wasm nearest's ties-to-even.
      // Do not use floor(x + .5): that incorrectly rounds values just below .5.
      // copysign preserves -0 for [-.5, 0), including negative subnormals.
      return [...value, ...set(x), ...get(x), 0x9c, ...set(floor),
        ...get(x), ...get(floor), 0xa1, ...number(0.5), 0x66,
        0x04, 0x7c, ...get(floor), ...number(1), 0xa0, 0x05, ...get(floor), 0x0b,
        ...get(x), 0xa6];
    },
    requirements() { return Object.freeze([...used].sort()); },
    imports() { return Object.freeze([...imported.keys()].sort()); },
    operatorImports() { return Object.freeze([...operators].sort()); },
    importArity(name) { return imported.get(name); },
    // Imports occupy the first Wasm function indices, but a later reachable
    // helper may discover one. Link symbolic calls only after closure is known;
    // instruction bytes and old import-free artifacts otherwise stay identical.
    localCall(index) { return [0x10, {definedFunction: index}]; },
    link(bytes) {
      const names = [...imported.keys()].sort();
      const operatorNames = [...operators].sort();
      return bytes.flatMap(value => {
        if (typeof value === 'number') return [value];
        const index = value.mathImport !== undefined ? names.indexOf(value.mathImport)
          : value.operatorImport !== undefined ? names.length + operatorNames.indexOf(value.operatorImport)
          : names.length + operatorNames.length + value.definedFunction;
        if (!Number.isInteger(index) || index < 0 ||
            value.operatorImport !== undefined && !operators.has(value.operatorImport))
          fail('Unresolved numeric function call', null, 'INVALID_KERNEL_ABI');
        return u32(index);
      });
    },
  };
}
