# Budgeted general numeric control (ABI v8)

The numeric compiler can now lower `for`, `while`, `do…while`, and typed-array
`for…of` loops in closed numeric functions to Wasm. This includes
nonzero and reverse ranges, dynamic steps, mutable induction variables, loops
inside branches, mixed nested loops, scalar-only functions, and zero-argument
numeric functions.
These are native loops, not source unrolling or a fixed library of kernels.

## Application and package entry points

`specializeNumericModule` discovers these loops in top-level function
declarations, including loops under lexical blocks and `if` statements. Direct
calls in the source unit use the existing lazy dispatch and retain the original
function identity, exports, argument evaluation order, and fallback. Loops in a
nested callback do not make its enclosing function a candidate. Discovery is
not admission: the entire function and every reachable helper must compile.

`compileNumericCandidate` tries general control after the existing prefix,
checked-index, fixed-unrolling, and structured-loop routes. Successful older
routes retain their bytecode and priority. `generalControl: false`,
`checkedIndexing: false`, or `structuredLoops: false` prevents automatic general
control admission. `generalControl: true` forces compilation of the original
source using v8; explicitly disabling either prerequisite is an error.

A standalone package can be built without manually extracting a kernel:

```javascript
// updates.mjs
export function updateRange(out, input, start, end, step) {
  for (let i = start; i < end; i += step) out[i] += input[i] / 3;
}
```

```javascript
import { buildNumericKernel } from './tools/ingest/numeric_kernel_build.mjs';

buildNumericKernel('updates.mjs', 'generated/range-kernel', {
  parameterTypes: ['f32[]', 'f32[]', 'f64', 'f64', 'f64'],
  maxIterations: 100000,
});
```

Import `createKernel` from the generated `kernel.mjs`, create an instance once,
and call its synchronous `run(out, input, start, end, step)`. Function-only source
files can also contain immutable scalar helper declarations; specify
`functionName` when multiple loop entries make selection ambiguous. The emitted
package retains the original source and supports relocation and no-Wasm hosts.

## Execution contract

Number arithmetic, comparisons, tests, initializers, and updates preserve source
order. Induction variables remain f64 Numbers, rather than wrapping/truncating
at 32 bits. Each Float32 store rounds at that source store, not at an arbitrary
batch boundary. `continue` reaches the correct `for` update or `do…while` test;
`break` and early `return` skip them. Unlabeled loop exits are supported.

All v8 loop bodies in one invocation share `maxIterations` body-entry credits
(default 1,000,000; accepted range 1–1,000,000,000). Outer loops consume credits
as well as nested loops. A false pre-test spends none, and a `do…while` body
executes once before its first test. The counter resets for each invocation.
The executable enforces the cap; it is not merely a host metadata declaration.
Compilation admits at most 64 loops and eight nested levels.

`maxIterations` applies to v8, not successful legacy routes. Force
`generalControl: true` on an explicit compiler/package call to use v8 budgeting
for an otherwise legacy-compatible function. The older v7 nested-loop cap
remains `maxNestedIterations`.

Every executed array access checks its own view before address conversion.
Arguments are guarded and accessed views packed before execution. Only after a
successful whole call are declared output ranges published. A late bounds trap
or exhausted budget publishes nothing and invokes the original function once
when fallback is configured; without fallback, the runtime throws. This does
not impose a termination bound on the original JavaScript fallback, which can
itself be nonterminating. This mechanism is not a sandbox.

Automatic application dispatch uses the existing same-type alias-preserving
storage contract. Explicit runtime/package callers keep their existing strict
alias default. Mixed-type writable overlaps retain JavaScript. Shared,
resizable, detached, proxy, and unsupported typed-array inputs remain subject
to the existing guards; no new coercions or user getters are introduced.

## Returning an original typed-array argument

General-control kernels can return one unchanged typed-array parameter. This
admits fluent buffer writers such as `function update(out, input) { ...; return
out; }`, including early returns and calls to closed helpers. Every valued
return must name or forward the same original parameter. After all private writes have
been validated and published, the runtime returns that exact JavaScript object.
Two distinct views over identical bytes retain their distinct identities.

The manifest declares `resultType: "array"` and its fixed `resultParameter`.
The executable returns that parameter's index; the runtime validates both the
metadata and returned tag before publishing any writes. Older runtimes reject
the result type instead of exposing an internal Number. Existing artifacts
retain their bytecode and ABI. Guard misses, late traps and unavailable Wasm
retain the original function and its return value through the existing fallback.

Closed immutable helpers can also return one unchanged formal array parameter.
A caller may discard that result or forward it directly through an acyclic
helper chain, including reordered arguments and early returns. Each call runs
once with left-to-right argument evaluation inside the existing shared
transaction; forwarding maps the helper's formal parameter back to the caller's
original argument identity. Discarded results can use local subarray inputs
without exposing those private references. Whole application helper graphs use
the same lowering, including after production-build relocation.

Rebound parameters, shadowed bindings, local aliases, newly created views,
different array choices across branches, and mixed scalar/array returns remain
in JavaScript when returned. Using an array-returning call as a Number, as a
new local reference, or as another helper's argument also retains source
execution. This result form does not add an allocation or arbitrary
reference-return ABI. The checks exercise all nine supported numeric array
layouts, overlapping views, transactional failure, and relocated production
builds with and without Wasm; they establish behavior, not a measured speedup.

## Number-valued short-circuit expressions

Numeric expressions can use `left || right` and `left && right` in kernels,
helpers and captured callback loops. The selected operand remains a Number;
the compiler does not replace it with a Boolean. The left operand executes
once, and the right executes only when source truthiness selects it. Both zero
signs and NaN are false; every other Number is true. Selected zero signs and NaN
values are preserved through the existing store boundaries.

This admits normalization formulas such as `Math.sqrt(x*x+y*y+z*z) || 1`.
Skipped right operands perform no array accesses or helper effects. A trap in
an executed operand uses the existing transaction rollback and original-source
fallback. Boolean-only logical expressions keep their distinct Boolean result
proof; mixed Boolean/Number results, nullish coalescing and logical assignment
remain outside this numeric lowering. This adds no host imports or ABI changes.

## Number remainder and exponentiation

Closed kernels, helpers and captured loops admit `%`, `**`, `%=` and `**=`.
These preserve Number semantics, source operand order, computed destination
evaluation and each typed-array store conversion. Remainder keeps the dividend's
zero sign, and zero divisors, infinities, NaNs, negative bases and nonintegral
exponents follow the host's original language operators.

Wasm has no native floating-point remainder or exponentiation instruction.
The compiled loop therefore imports only the required private `f3d.numeric`
`remainder` and `power` functions, each with two f64 inputs and one f64 result.
These functions use JavaScript's operators on already guarded Numbers; they
cannot invoke application coercions or consult the source's `Math` binding.
They are retained host arithmetic inside a Wasm loop, with no measured speedup
claim. In particular, remainder is never approximated by
`x - Math.trunc(x / y) * y`, which loses correctness at extreme magnitudes.

The embedded manifest declares sorted `operatorImports` and
`operatorSemantics: "ecmascript-number-operators-v1"`; the runtime checks these
against the executable import namespace/names before instantiation. Older hosts
reject the newly declared imports. Artifacts without these operators retain
their existing ABI and emitted bytes. Reports expose the same import names.
Input guard misses and late bounds failures retain the ordinary transactional
fallback. Unsupported Number coercions still execute the original JavaScript.

## Mutations used as Number values

Closed expressions can use prefix/postfix `++` and `--`, numeric assignments
and compound assignments, and comma expressions. This includes geometry
writers such as `out[cursor++] = value`, loop-carried accumulation such as
`out[i] = (total += input[i])`, and convergence predicates such as
`while ((error = error * 0.5) > epsilon)`.

Operands retain source order. A computed destination is evaluated once before
its right-hand side; compound assignments read the destination's old value
before later operand effects. Postfix updates return the original Number.
Prefix updates and assignments return the computed Number before the
typed-array store converts it: `++float32[index]` can return a value that the
Float32 cell cannot represent, and `++uint8[index]` can return 256 while storing
zero. Comma expressions execute their Number operands left to right and return
the last value.

These forms emit native Wasm instructions under the existing ABI and private
transaction. Short-circuited writes preserve untouched bytes. Bounds or budget
failures publish neither partial arrays nor captured scalar state before the
original source resumes once. Const, Boolean, unowned object/property and
array-reference mutations remain outside this Number-valued lowering; their
source behavior stays in JavaScript. No speedup is claimed.

## Boolean local control state

Initialized `let` and `const` Boolean locals now stay inside a closed numeric
kernel, including helper functions and inline typed-array callbacks. This
admits iterative algorithms that use a convergence, activity or search flag:

```js
let changed = true;
let pass = 0;
while (changed && pass < limit) {
  changed = false;
  for (let i = 1; i < positions.length; i++) {
    const next = (positions[i - 1] + positions[i]) / 2;
    const differs = next !== positions[i];
    if (differs) { positions[i] = next; changed = true; }
  }
  pass++;
}
```

Boolean bindings keep their lexical scope, initialization and mutability.
Comparisons, negation, Boolean `&&`/`||`, conditionals and Boolean-returning
helpers can initialize or update a flag. Short circuits keep source evaluation
order. Strict equality distinguishes Booleans from Numbers even though the
private Wasm local representation shares the existing f64 allocator. Both
operands still execute when their different source types fix the result.
Boolean local returns use the existing Boolean result contract.

All flags and array effects remain in the same invocation transaction and work
budget. A bounds or fuel failure publishes nothing before original-source
fallback. Arithmetic on flags and mixed Boolean/Number local assignments or
returns remain on the JavaScript path. This adds no runtime coercion or
scheduler. The focused
`numeric_boolean_locals.test.mjs` suite checks actual Wasm execution and a
relocated lazy application with matching native and no-Wasm behavior; it is
implementation evidence, without a measured speedup claim.

## Boolean public and helper parameters

Closed general-control kernels accept an explicit `boolean` parameter type:

```javascript
compileNumericCandidate(update.toString(), {
  parameterTypes: ['f32[]', 'boolean'],
});

function update(values, enabled) {
  let active = enabled;
  for (let i = 0; i < values.length; i++) {
    if (active) values[i] += 1;
    active = false;
  }
  return active;
}
```

The host requires a primitive Boolean before any array data is copied. Its
private Wasm slot carries exactly zero or one as f64; the manifest records
`boolean`, distinct from Number `f64`. Array length slots exclude both scalar
types. Number, boxed Boolean, object, string and other arguments retain their
original JavaScript values on fallback. Existing Number guards and executable
bytes are unchanged. Boolean parameters require general control in ABI v8 or
the integer-array v9 extension; older readers reject the unfamiliar type.

Closed helpers receive exact Boolean argument types, including local flags,
Boolean-returning calls and inline callback flags. Helpers may mutate their own
Boolean formals and return Booleans. Source ordering, short circuits, lexical
scope, helper work limits and the single publication transaction still apply.
Boolean arithmetic, implicit coercion and assignments that change source type
remain unsupported in the native route.

Ordinary application specialization first tries the unchanged Number signature.
Bounded source hints follow flag tests, local assignments and immutable helper
arguments, while numeric uses exclude unsuitable flag slots. Even when the
Number signature refuses, one aggregate Boolean profile and bounded individual
profiles can admit the function. Each complete proposal must pass the compiler;
hints never replace lexical/type proofs or runtime guards. Common Float32 and
Float64 layouts receive flag variants, with at most 16 dispatch alternatives
and 64 alternative compilation attempts. No power set of scalar signatures is
enumerated. Hidden helper captures retain their independently guarded Number
or array types. The focused `numeric_boolean_parameters.test.mjs` suite covers
actual native calls, Number fallback, helper propagation, rollback, captured
Number guards and relocated lazy application behavior on native/no-Wasm hosts.

## Native Math inside numeric loops

Closed loops and their helpers can use `Math.sin`, `cos`, `tan`, `asin`, `acos`,
`atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `expm1`,
`log`, `log1p`, `log2`, `log10`, `pow`, `cbrt`, `f16round`, and `hypot`. These
operations call the host's captured native Math functions from Wasm, preserving
that host's Number results, including NaN, infinities and signed zero. Unary
methods take exactly one numeric argument; `atan2` and `pow` take exactly two.
`hypot` accepts zero through 64 positional numeric arguments. Arguments retain
source evaluation order, including helper calls that mutate staged arrays.
Existing directly lowered operations such as `sqrt`, `abs`, `round` and `min`
continue to execute inside Wasm without a host call.

Direct reads of all eight standard Math constants are also admitted: `E`,
`LN10`, `LN2`, `LOG10E`, `LOG2E`, `PI`, `SQRT1_2` and `SQRT2`. They lower to
their specified binary64 values without a host import, including in helper
functions and captured callback loops. For example, `degrees * Math.PI / 180`
can stay in the same Wasm transaction as an application's vertex update.
The constants remain declared in `mathIntrinsics`, with the same live lexical
Math binding and own-data-property guards as methods. Replaced Math objects,
getters and unavailable bindings use the retained source; arbitrary build-time
property values are never baked into a kernel. Computed property reads such
as `Math["PI"]` remain on the JavaScript path.

`hypot` retains the host's scaling and rounding for very large or small vectors,
its Infinity/NaN precedence and positive-zero result for an empty call. It is not
replaced with a sum of squares or a pairwise fold. A kernel may use several
arities; private import names such as `hypot:2` and `hypot:3` carry distinct Wasm
signatures while the runtime guards the one source `Math.hypot` method. Both the
declared import names and their guarded source methods must agree with the
executable imports. Existing import names and older artifact bytes are unchanged.

For example, automatic numeric specialization can compile the entire loop and
its numeric state in this ordinary application function:

```javascript
export function updateWave(out, time) {
  for (let i = 0; i < out.length; i++) {
    out[i] = Math.sin(i * 0.01 + time) * Math.cos(time * 0.5);
  }
}
```

The existing application build option `--specialize-numeric` enables discovery;
explicit `compileNumericKernel` calls use `allowMath: true`. Direct runtime users
provide the existing `resolveMath: () => Math` lexical-binding proof. Application
and generated package dispatch supply that proof and retain the original source
when guards fail.

Artifacts with native calls declare a sorted `mathImports` list, also included
in specialization reports. The runtime admits only matching `f3d.math` function
imports and binds them to native methods captured at runtime bootstrap. It checks
the original Math binding and method data descriptors before execution and again
after packing or memory growth. Replaced methods, getters and shadowed bindings
retain the original JavaScript behavior without speculative getter reads. Older
artifacts without native calls retain their import-free format and bytes.

The host Math boundary is intentional: these functions use the host's exact
implementation rather than a new approximation. Loop control, array accesses,
helper bodies and arithmetic run in Wasm; each listed Math operation still calls
the native JavaScript Math function. This has no measured-speedup claim. Automatic
application and package dispatch retain original JavaScript behavior when host
methods are missing, including `f16round` on older hosts. Arbitrary host calls,
`Math.random`, iterable-consuming Math operations, computed method access,
optional calls, spread arguments and coercing operands remain outside this profile.

`numeric_intrinsics.test.mjs`, `numeric_math_imports.test.mjs` and the existing
application/package suites exercise all finite `hypot` signatures, Number edge
cases, source-ordered argument effects, transactional rollback, method-identity
guards and relocated native/no-Wasm execution.

## Typed-array value iteration

Direct native `values()`, `keys()` and `entries()` loops use this same execution
path, including closed helpers and captured-state callback islands:

```js
for (const [index, value] of positions.subarray(start, end).entries()) {
  positions[index + start] = value * scale;
}
for (const index of positions.keys()) total += index;
for (const value of positions.values()) total += value;
```

An `entries()` pair must be destructured into fresh `const`/`let` numeric locals;
either field can be omitted. The pair cannot escape, and the compiler preserves
each local's mutability independently of the private iteration counter. Keys
observe only the captured view length and do not copy unused array elements.
Conditional and borrowed subarray receivers are evaluated once at loop entry;
their range effects precede iteration, and later overlapping writes remain
visible in source order. Explicit calls take no arguments and use direct method
names. Other iterator expressions retain JavaScript.

Native execution also guards the returned iterator's `Symbol.iterator`, its
`next`/`return` protocol, and the ordinary Array iterator used by entry-pair
destructuring. Descriptor-only checks preserve changed methods, getters and
early-close effects through the original source fallback. Guards run before
initialization/packing and again after host memory growth. These additional
method requirements remain explicit in each kernel's manifest; older runtimes
reject unfamiliar requirements instead of skipping their guards.

`for (const value of values)` and `for (let value of values)` run natively in
closed functions, numeric helpers and extracted callback loops. Automatic
discovery recognizes a parameter used only as an iterable; no indexed access or
manual ABI annotation is required. All admitted Number-valued typed-array
layouts retain their existing storage and alias guards.

The iterable is evaluated once at loop entry, including a conditional or borrowed
`subarray` view. Rebinding its source variable does not retarget the loop, while
writes through an overlapping view remain visible to subsequent element reads.
The loop binding keeps its lexical scope and TDZ. Its scalar value can be
reassigned only for `let`; each yielded element consumes one shared work credit.
Nested helpers, `continue`, `break` and early returns use the same source-ordered
control and transactional publication as indexed loops.

Implicit loops record `Symbol.iterator` in `typedArrayMethods`. Descriptor checks
preserve the native iterator method, shared iterator `next` and prototype chain,
and the absence of inherited `return` hooks. Checks run before lazy initialization
and packing, including after memory growth. A changed protocol invokes the
original JavaScript without reading a getter or calling a close hook speculatively.
Initialization checks apply to every artifact because host ABI validation also
uses native array iteration; repeated per-call checks apply to artifacts that
require native iteration. Custom iterables, ordinary arrays, async iteration,
nested/default/rest destructuring and assignment into an existing loop binding remain on the original
path.

## Numeric switch dispatch

Numeric `switch` statements run inside closed kernels, helpers and callback
islands. The discriminant is evaluated once outside the case lexical scope.
Case expressions use strict Number equality and run in source order until the
first match; later tests are skipped. A default anywhere in the statement is
selected only if every case misses. Empty labels and body fallthrough keep the
same behavior, including duplicate values, signed zero and nonmatching NaN.

`break` exits the nearest switch or loop. `continue` passes through switches to
the enclosing loop's update/test, and returns preserve the function boundary.
Helper completion analysis follows fallthrough, so a switch whose cases and
default all return can establish the helper's numeric result. Switches do not
spend loop credits; any loops or helper work they execute share the existing
invocation budget and transactional publication.

Case declarations keep their TDZ across the whole switch while its discriminant
still sees outer bindings. Cases may use their own initialized lexical locals or
explicit blocks. Reading a local declared in another case remains conservative
because its initialization depends on the selected entry. Nonnumeric case
values, labeled exits and unsupported source operations retain JavaScript. A
switch admits at most 256 cases within the existing statement/depth limits.

The focused suite includes packed RGB-to-HSL conversion compared with pinned
`Color.getHSL`, source-ordered effectful cases, nested exits, scopes, rollback,
and automatic whole-function and callback dispatch. This is native numeric
control lowering, without a measured-speedup claim.

## Boolean state in enclosing scopes

Extracted loop islands can preserve Boolean state declared in their enclosing
JavaScript scope alongside Number counters and typed arrays. The existing
Number-state profile stays first. If it refuses, one bounded Boolean proposal
uses actual outer assignments as hints and still requires whole-kernel
compilation. A primitive-Boolean guard protects each input state slot.

The private output channel stores Booleans as f64 zero/one and decodes them only
after the complete native transaction succeeds. A bounds or work-budget failure
publishes neither the array writes nor the updated flags before original-source
fallback. Output-only flags start at private `false` without reading the outer
binding, preserving its temporal dead zone. Number and Boolean state can share
the same island; implicit coercions and mixed-type assignments retain JavaScript.
The Boolean-state suite and existing Number-state regressions cover native
Float32/Float64 calls, strict guards, rollback, TDZ and relocated/no-Wasm builds.

## Scope and evidence

v8 has one appended intrinsic length per array parameter, in declaration order,
and no synthetic array trip-count/stride descriptors. Scalar-only functions
append no lengths. Manifests report the control contract, executable budget,
loop count, depth, and checked-view semantics. Specialization reports nested
loop spans in the original source unit's coordinates.

The admitted expressions and helpers remain deliberately bounded. Object
properties, arbitrary host calls, capturing closures, `var`, labeled control,
and unsupported expressions retain the original application. Value-returning
entries still require a final return with one consistent Number or Boolean type. Integer topology arrays remain
read-only. This is not arbitrary-JavaScript compilation, zero-copy execution,
or a measured-speedup claim.

Run the direct compiler/runtime and application/package integration tests:

```sh
node --test tools/ingest/numeric_general_control.test.mjs \
  tools/ingest/numeric_general_control_integration.test.mjs \
  tools/ingest/numeric_for_of.test.mjs \
  tools/ingest/numeric_switch.test.mjs
```

The tests execute native Wasm, compare results to original JavaScript, exercise
rollback and fallback, verify standalone relocation/no-Wasm behavior, and retain
seven byte-for-byte v1–v7 compiler fixtures. Browser/GPU, full Rollup packaging,
and Rust workspace validation are separate gates.
