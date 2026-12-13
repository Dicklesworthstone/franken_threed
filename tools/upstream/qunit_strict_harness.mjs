/**
 * Strict, Zero-Dependency QUnit 2.25-Compatible Harness for Unchanged Upstream
 * Three.js r186 Core & Addon Unit Suites (F3D-18a.2).
 *
 * Works identically in headless Chrome/Safari browsers and Node.js (100% offline,
 * zero external CDN dependency). Enforces Plan §14.3 / AGENTS.md strict rules:
 *   - Syntax/import/setup errors fail the run (never produce an empty green suite).
 *   - Active tests with 0 assertions (without explicit `assert.expect(0)`) fail.
 *   - `assert.expect(n)` mismatches fail.
 *   - Unhandled promise rejections and uncaught errors fail the run.
 *   - Upstream `QUnit.todo` and upstream-existing `QUnit.skip` stay visible as
 *     unproven (`upstream-todo`, `upstream-skip`) — NEVER inflated into passes.
 *   - Any candidate-only skip is classified as `candidate-skip-fail` (FAILURE).
 */

function isTypedArray(v) {
  return ArrayBuffer.isView(v) && !(v instanceof DataView);
}

/**
 * QUnit-compatible structural equality (`checkProto = true` for deepEqual,
 * `checkProto = false` for propEqual). Handles TypedArrays, NaN, Date, RegExp,
 * Map, Set, ArrayBuffer, and cyclic references.
 */
export function qunitEquiv(a, b, { checkProto = true } = {}, seenA = new Map()) {
  if (a === b) {
    // QUnit treats +0 and -0 as equal in deepEqual
    return true;
  }
  if (typeof a === 'number' && typeof b === 'number' && Number.isNaN(a) && Number.isNaN(b)) {
    return true;
  }
  if (typeof a === 'function' && typeof b === 'function') {
    return a === b || (a.name === b.name && a.toString() === b.toString());
  }
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') {
    return false;
  }

  if (seenA.has(a)) {
    return seenA.get(a) === b;
  }
  seenA.set(a, b);
  try {
    if (a instanceof Date || b instanceof Date) {
      return a instanceof Date && b instanceof Date && (a.getTime() === b.getTime() || (Number.isNaN(a.getTime()) && Number.isNaN(b.getTime())));
    }
    if (a instanceof RegExp || b instanceof RegExp) {
      return a instanceof RegExp && b instanceof RegExp && a.source === b.source && a.flags === b.flags;
    }
    if (a instanceof ArrayBuffer || b instanceof ArrayBuffer) {
      if (!(a instanceof ArrayBuffer && b instanceof ArrayBuffer) || a.byteLength !== b.byteLength) return false;
      const ua = new Uint8Array(a), ub = new Uint8Array(b);
      for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
      return true;
    }
    if (isTypedArray(a) || isTypedArray(b)) {
      if (!isTypedArray(a) || !isTypedArray(b)) return false;
      if (checkProto && a.constructor !== b.constructor) return false;
      if (a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i] && !(Number.isNaN(a[i]) && Number.isNaN(b[i]))) return false;
      }
      return true;
    }
    if (Array.isArray(a) || Array.isArray(b)) {
      if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (!qunitEquiv(a[i], b[i], { checkProto }, seenA)) return false;
      }
      return true;
    }
    if (a instanceof Set || b instanceof Set) {
      if (!(a instanceof Set && b instanceof Set) || a.size !== b.size) return false;
      const bVals = [...b];
      const used = new Uint8Array(bVals.length);
      for (const v of a) {
        let matched = false;
        // Prefer an unused exact SameValueZero match first so duplicate-equivalent
        // objects cannot match the same slot twice.
        for (let j = 0; j < bVals.length; j++) {
          if (!used[j] && (bVals[j] === v || (Number.isNaN(bVals[j]) && Number.isNaN(v)))) {
            used[j] = 1;
            matched = true;
            break;
          }
        }
        if (matched) continue;
        for (let j = 0; j < bVals.length; j++) {
          if (!used[j] && qunitEquiv(v, bVals[j], { checkProto }, seenA)) {
            used[j] = 1;
            matched = true;
            break;
          }
        }
        if (!matched) return false;
      }
      return true;
    }
    if (a instanceof Map || b instanceof Map) {
      if (!(a instanceof Map && b instanceof Map) || a.size !== b.size) return false;
      for (const [k, v] of a) {
        if (!b.has(k) || !qunitEquiv(v, b.get(k), { checkProto }, seenA)) return false;
      }
      return true;
    }

    if (checkProto) {
      const pa = Object.getPrototypeOf(a);
      const pb = Object.getPrototypeOf(b);
      if (pa !== pb && !(pa === null && pb === Object.prototype) && !(pb === null && pa === Object.prototype)) {
        return false;
      }
    }

    const keysA = Object.keys(a);
    const keysB = Object.keys(b);
    if (keysA.length !== keysB.length) return false;
    for (let i = 0; i < keysA.length; i++) {
      const k = keysA[i];
      if (!Object.prototype.hasOwnProperty.call(b, k)) return false;
      if (!qunitEquiv(a[k], b[k], { checkProto }, seenA)) return false;
    }
    return true;
  } finally {
    seenA.delete(a);
  }
}

function matchesExpectedError(err, expected) {
  if (expected === undefined || expected === null) return true;
  if (typeof expected === 'string') {
    return String(err?.message ?? err) === expected || String(err?.message ?? err).includes(expected);
  }
  if (expected instanceof RegExp) {
    return expected.test(String(err?.message ?? err)) || expected.test(String(err));
  }
  if (typeof expected === 'function') {
    if (err instanceof expected) return true;
    try {
      if (expected.prototype === undefined || !Error.prototype.isPrototypeOf(expected.prototype)) {
        return Boolean(expected(err));
      }
    } catch {
      return false;
    }
    return false;
  }
  if (typeof expected === 'object') {
    return Object.keys(expected).every((k) => err && err[k] === expected[k]);
  }
  return false;
}

/**
 * Creates a self-contained strict QUnit 2.25-compatible harness instance.
 */
export function createStrictQUnitHarness({
  upstreamSkipKeys = null,
  testTimeoutMs = 30000,
  dryRun = false,
} = {}) {
  const skipAllowSet = upstreamSkipKeys instanceof Set
    ? upstreamSkipKeys
    : Array.isArray(upstreamSkipKeys)
      ? new Set(upstreamSkipKeys)
      : new Set();

  const tests = [];
  const setupErrors = [];
  const unhandledErrors = [];
  const listeners = new Map();
  const testDoneCallbacks = [];

  let currentFile = null;
  let currentTestRun = null;

  // Nested module stack + flat current module (QUnit supports both styles!)
  const makeModuleNode = (name, parent = null) => ({
    name,
    fullName: parent && parent.fullName ? `${parent.fullName} > ${name}` : name,
    parent,
    hooks: { before: [], beforeEach: [], afterEach: [], after: [] },
    beforeRan: false,
    remainingTests: 0,
  });

  const rootModule = makeModuleNode('', null);
  let activeModule = rootModule;
  let flatModule = null;

  function attachHooks(mod, hooksObj) {
    if (!hooksObj || typeof hooksObj !== 'object') return;
    for (const k of ['before', 'beforeEach', 'afterEach', 'after']) {
      if (typeof hooksObj[k] === 'function') mod.hooks[k].push(hooksObj[k]);
    }
  }

  function currentTargetModule() {
    return flatModule ?? activeModule;
  }

  function emit(eventName, payload) {
    const list = listeners.get(eventName);
    if (!list) return;
    for (const fn of list) {
      try { fn(payload); } catch (e) { unhandledErrors.push({ phase: `event:${eventName}`, message: String(e?.stack ?? e) }); }
    }
  }

  // Shared assertion prototype (`QUnit.assert`) — upstream `qunit-utils.js` both extends
  // `QUnit.assert` (success, fail, numEqual, equalKey, smartEqual) AND invokes
  // `QUnit.assert.equal(...)` directly inside helpers during a running test!
  const assertProto = {
    pushResult(res) {
      const target = this && this._isTestAssert ? this : currentTestRun?.assertInstance;
      if (!target) {
        setupErrors.push({
          file: currentFile,
          message: `Assertion pushed outside active test: ${res?.message ?? ''}`,
        });
        return;
      }
      target._recordAssertion(res);
    },
    ok(value, message) {
      this.pushResult({ result: Boolean(value), actual: value, expected: true, message: message ?? 'ok' });
    },
    notOk(value, message) {
      this.pushResult({ result: !value, actual: value, expected: false, message: message ?? 'notOk' });
    },
    true(value, message) {
      this.pushResult({ result: value === true, actual: value, expected: true, message: message ?? 'true' });
    },
    false(value, message) {
      this.pushResult({ result: value === false, actual: value, expected: false, message: message ?? 'false' });
    },
    equal(actual, expected, message) {
      // eslint-disable-next-line eqeqeq
      this.pushResult({ result: actual == expected, actual, expected, message: message ?? 'equal' });
    },
    notEqual(actual, expected, message) {
      // eslint-disable-next-line eqeqeq
      this.pushResult({ result: actual != expected, actual, expected, message: message ?? 'notEqual' });
    },
    strictEqual(actual, expected, message) {
      this.pushResult({ result: actual === expected, actual, expected, message: message ?? 'strictEqual' });
    },
    notStrictEqual(actual, expected, message) {
      this.pushResult({ result: actual !== expected, actual, expected, message: message ?? 'notStrictEqual' });
    },
    deepEqual(actual, expected, message) {
      this.pushResult({ result: qunitEquiv(actual, expected, { checkProto: true }), actual, expected, message: message ?? 'deepEqual' });
    },
    notDeepEqual(actual, expected, message) {
      this.pushResult({ result: !qunitEquiv(actual, expected, { checkProto: true }), actual, expected, message: message ?? 'notDeepEqual' });
    },
    propEqual(actual, expected, message) {
      this.pushResult({ result: qunitEquiv(actual, expected, { checkProto: false }), actual, expected, message: message ?? 'propEqual' });
    },
    notPropEqual(actual, expected, message) {
      this.pushResult({ result: !qunitEquiv(actual, expected, { checkProto: false }), actual, expected, message: message ?? 'notPropEqual' });
    },
    closeTo(actual, expected, maxDifference, message) {
      const ok = Number.isFinite(actual) && Number.isFinite(expected) && Math.abs(actual - expected) <= maxDifference;
      this.pushResult({ result: ok, actual, expected: `${expected} ± ${maxDifference}`, message: message ?? 'closeTo' });
    },
    throws(block, expected, message) {
      let exp = expected;
      let msg = message;
      if (typeof expected === 'string' && message === undefined) {
        msg = expected;
        exp = undefined;
      }
      let threw = false;
      let caught = null;
      try {
        block();
      } catch (e) {
        threw = true;
        caught = e;
      }
      const ok = threw && matchesExpectedError(caught, exp);
      this.pushResult({
        result: ok,
        actual: threw ? String(caught?.message ?? caught) : 'no error thrown',
        expected: exp ? String(exp) : 'an error',
        message: msg ?? 'throws',
      });
    },
    async rejects(promise, expected, message) {
      let exp = expected;
      let msg = message;
      if (typeof expected === 'string' && message === undefined) {
        msg = expected;
        exp = undefined;
      }
      let rejected = false;
      let caught = null;
      try {
        await promise;
      } catch (e) {
        rejected = true;
        caught = e;
      }
      const ok = rejected && matchesExpectedError(caught, exp);
      this.pushResult({
        result: ok,
        actual: rejected ? String(caught?.message ?? caught) : 'promise resolved',
        expected: exp ? String(exp) : 'promise rejection',
        message: msg ?? 'rejects',
      });
    },
    expect(count) {
      const target = this && this._isTestAssert ? this : currentTestRun?.assertInstance;
      if (target) target._expectedCount = count;
    },
    timeout(ms) {
      const target = this && this._isTestAssert ? this : currentTestRun?.assertInstance;
      if (target && Number.isFinite(ms) && ms > 0) target._timeoutMs = ms;
    },
    step(value) {
      const target = this && this._isTestAssert ? this : currentTestRun?.assertInstance;
      if (!target) return;
      target._steps.push(value);
      target._recordAssertion({ result: true, actual: value, expected: value, message: `step: ${value}` });
    },
    verifySteps(steps, message) {
      const target = this && this._isTestAssert ? this : currentTestRun?.assertInstance;
      if (!target) return;
      const actual = target._steps.slice();
      target._steps.length = 0;
      target._recordAssertion({
        result: qunitEquiv(actual, steps, { checkProto: false }),
        actual,
        expected: steps,
        message: message ?? 'verifySteps',
      });
    },
    async(count = 1) {
      const target = this && this._isTestAssert ? this : currentTestRun?.assertInstance;
      if (!target) return () => {};
      const needed = Math.max(1, count | 0);
      target._pendingAsync += needed;
      let callsLeft = needed;
      return () => {
        if (callsLeft <= 0) {
          target._recordAssertion({
            result: false,
            actual: 'extra done() call',
            expected: `${needed} done() calls`,
            message: 'assert.async() done callback called too many times',
          });
          return;
        }
        callsLeft -= 1;
        target._pendingAsync -= 1;
        if (target._pendingAsync === 0 && target._resolveAsync) {
          const fn = target._resolveAsync;
          target._resolveAsync = null;
          fn();
        }
      };
    },
  };

  function createTestAssert() {
    const inst = Object.create(assertProto);
    inst._isTestAssert = true;
    inst._assertions = [];
    inst._passed = 0;
    inst._failed = 0;
    inst._expectedCount = null;
    inst._timeoutMs = testTimeoutMs;
    inst._steps = [];
    inst._pendingAsync = 0;
    inst._resolveAsync = null;
    inst._recordAssertion = (res) => {
      const passed = Boolean(res?.result);
      if (passed) inst._passed += 1;
      else inst._failed += 1;
      inst._assertions.push({
        passed,
        message: res?.message !== undefined ? String(res.message) : '',
        ...(passed ? {} : {
          actual: safeSummary(res?.actual),
          expected: safeSummary(res?.expected),
        }),
      });
    };
    return inst;
  }

  function safeSummary(val) {
    if (val === undefined) return 'undefined';
    if (val === null || typeof val === 'boolean' || typeof val === 'number' || typeof val === 'string') return val;
    try {
      const s = JSON.stringify(val);
      return s && s.length > 200 ? s.slice(0, 200) + '...' : s;
    } catch {
      return String(val);
    }
  }

  const QUnit = {
    assert: assertProto,
    config: { autostart: false, reorder: false, testTimeout: testTimeoutMs },
    testing: true,
    on(eventName, fn) {
      if (!listeners.has(eventName)) listeners.set(eventName, []);
      listeners.get(eventName).push(fn);
    },
    testDone(fn) {
      testDoneCallbacks.push(fn);
    },
    module(name, hooksOrFn, nestedFn) {
      let hooksObj = null;
      let callback = null;
      if (typeof hooksOrFn === 'function') {
        callback = hooksOrFn;
      } else {
        hooksObj = hooksOrFn ?? null;
        if (typeof nestedFn === 'function') callback = nestedFn;
      }
      if (callback) {
        const prevActive = activeModule;
        const prevFlat = flatModule;
        const mod = makeModuleNode(String(name), activeModule);
        attachHooks(mod, hooksObj);
        activeModule = mod;
        flatModule = null;
        const hooksApi = {
          before: (fn) => mod.hooks.before.push(fn),
          beforeEach: (fn) => mod.hooks.beforeEach.push(fn),
          afterEach: (fn) => mod.hooks.afterEach.push(fn),
          after: (fn) => mod.hooks.after.push(fn),
        };
        try {
          callback(hooksApi);
        } catch (err) {
          setupErrors.push({
            file: currentFile,
            module: mod.fullName,
            message: String(err?.stack ?? err),
          });
        } finally {
          activeModule = prevActive;
          flatModule = prevFlat;
        }
      } else {
        const mod = makeModuleNode(String(name), activeModule);
        attachHooks(mod, hooksObj);
        flatModule = mod;
      }
    },
    test(name, fn) {
      const mod = currentTargetModule();
      tests.push({
        kind: 'test',
        name: String(name),
        module: mod,
        moduleName: mod.fullName,
        file: currentFile,
        fn,
      });
    },
    todo(name, fn) {
      const mod = currentTargetModule();
      tests.push({
        kind: 'todo',
        name: String(name),
        module: mod,
        moduleName: mod.fullName,
        file: currentFile,
        fn,
      });
    },
    skip(name, fn) {
      const mod = currentTargetModule();
      tests.push({
        kind: 'skip',
        name: String(name),
        module: mod,
        moduleName: mod.fullName,
        file: currentFile,
        fn,
      });
    },
  };

  function getAncestorChain(mod) {
    const chain = [];
    let cur = mod;
    while (cur) {
      chain.push(cur);
      cur = cur.parent;
    }
    return chain.reverse();
  }

  async function runSingleTest(entry, index) {
    const t0 = performance.now();
    const skipKey = `${entry.file ?? ''}::${entry.moduleName}::${entry.name}`;
    const shortSkipKey = `${entry.file ?? ''}::${entry.name}`;
    const nameOnlyKey = entry.name;

    if (entry.kind === 'skip') {
      const isUpstreamSkip =
        skipAllowSet.has(skipKey) ||
        skipAllowSet.has(shortSkipKey) ||
        (entry.file === null && skipAllowSet.has(nameOnlyKey));
      const status = isUpstreamSkip ? 'upstream-skip' : 'candidate-skip-fail';
      return {
        index,
        file: entry.file,
        module: entry.moduleName,
        name: entry.name,
        kind: 'skip',
        status,
        assertionsExecuted: 0,
        assertionsPassed: 0,
        assertionsFailed: status === 'candidate-skip-fail' ? 1 : 0,
        expectedAssertions: null,
        durationMs: 0,
        failures: status === 'candidate-skip-fail'
          ? [{ message: `CANDIDATE_ONLY_SKIP: "${entry.name}" is not an upstream-existing skip` }]
          : [],
      };
    }

    const assertInst = createTestAssert();
    const context = {};
    const runtimeOwners = new Set();
    globalThis.__f3dActiveTestOwners = runtimeOwners;
    currentTestRun = { entry, assertInstance: assertInst };
    const chain = getAncestorChain(entry.module);
    let uncaughtErr = null;

    const runWithTimeout = async (promiseFactory) => {
      let timer = null;
      try {
        await Promise.race([
          Promise.resolve().then(promiseFactory),
          new Promise((_, rej) => {
            timer = setTimeout(() => rej(new Error(`Test timed out after ${assertInst._timeoutMs}ms`)), assertInst._timeoutMs);
            timer.unref?.();
          }),
        ]);
      } finally {
        if (timer) clearTimeout(timer);
      }
    };

    try {
      await runWithTimeout(async () => {
        for (const m of chain) {
          if (!m.beforeRan && m.hooks.before.length > 0) {
            m.beforeRan = true;
            for (const h of m.hooks.before) await h.call(context, assertInst);
          }
        }
        for (const m of chain) {
          for (const h of m.hooks.beforeEach) await h.call(context, assertInst);
        }
        if (typeof entry.fn !== 'function') {
          throw new TypeError(`QUnit.${entry.kind}("${entry.name}") callback is not a function`);
        }
        await entry.fn.call(context, assertInst);
        if (assertInst._pendingAsync > 0) {
          await new Promise((resolve) => {
            assertInst._resolveAsync = resolve;
          });
        }
      });
    } catch (err) {
      uncaughtErr = err;
      assertInst._recordAssertion({
        result: false,
        actual: String(err?.stack ?? err),
        expected: 'no uncaught exception',
        message: `Uncaught error: ${err?.message ?? String(err)}`,
      });
    } finally {
      // Always execute afterEach hooks cleanly even if the test failed
      for (let i = chain.length - 1; i >= 0; i--) {
        for (const h of chain[i].hooks.afterEach) {
          try {
            await h.call(context, assertInst);
          } catch (err) {
            assertInst._recordAssertion({
              result: false,
              actual: String(err?.stack ?? err),
              expected: 'clean afterEach',
              message: `afterEach error: ${err?.message ?? String(err)}`,
            });
          }
        }
      }
      for (let i = chain.length - 1; i >= 0; i--) {
        const m = chain[i];
        m.remainingTests -= 1;
        if (m.remainingTests === 0 && m.hooks.after.length > 0) {
          for (const h of m.hooks.after) {
            try {
              await h.call(context, assertInst);
            } catch (err) {
              assertInst._recordAssertion({
                result: false,
                actual: String(err?.stack ?? err),
                expected: 'clean after',
                message: `after error: ${err?.message ?? String(err)}`,
              });
            }
          }
        }
      }
      currentTestRun = null;
      globalThis.__f3dActiveTestOwners = null;
    }

    // Strict assertion-count and unverified-steps checks (Plan §14.3)
    const executed = assertInst._assertions.length;
    if (assertInst._steps.length > 0) {
      assertInst._recordAssertion({
        result: false,
        actual: assertInst._steps.slice(),
        expected: [],
        message: `Unverified assert.step() calls remaining: ${JSON.stringify(assertInst._steps)}`,
      });
    }
    if (assertInst._expectedCount !== null && executed !== assertInst._expectedCount) {
      assertInst._recordAssertion({
        result: false,
        actual: executed,
        expected: assertInst._expectedCount,
        message: `Expected ${assertInst._expectedCount} assertions, but ${executed} were run`,
      });
    } else if (entry.kind === 'test' && executed === 0 && assertInst._expectedCount !== 0) {
      assertInst._recordAssertion({
        result: false,
        actual: 0,
        expected: '>= 1',
        message: 'ZERO_ASSERTIONS: active test executed 0 assertions without assert.expect(0)',
      });
    }

    const totalExecuted = assertInst._assertions.length;
    const failedCount = assertInst._failed;
    const passedCount = assertInst._passed;
    const failures = assertInst._assertions.filter((a) => !a.passed);
    let status;
    if (entry.kind === 'todo') {
      // Upstream todo stays visibly unproven (NEVER counted as a pass!)
      status = failedCount > 0 || uncaughtErr ? 'upstream-todo' : 'upstream-todo-unexpected-pass';
    } else {
      status = failedCount === 0 ? 'pass' : 'fail';
    }

    const durationMs = +(performance.now() - t0).toFixed(2);
    const details = {
      name: entry.name,
      module: entry.moduleName,
      failed: failedCount,
      passed: passedCount,
      total: totalExecuted,
      runtime: durationMs,
    };
    for (const cb of testDoneCallbacks) {
      try { cb(details); } catch {}
    }

    return {
      index,
      file: entry.file,
      module: entry.moduleName,
      name: entry.name,
      kind: entry.kind,
      status,
      assertionsExecuted: totalExecuted,
      assertionsPassed: passedCount,
      assertionsFailed: failedCount,
      expectedAssertions: assertInst._expectedCount,
      durationMs,
      runtimeOwners: [...runtimeOwners],
      failures,
    };
  }

  return {
    QUnit,
    setCurrentFile(fileRel) {
      currentFile = fileRel;
      flatModule = null;
      activeModule = rootModule;
    },
    recordSetupError(fileRel, error) {
      setupErrors.push({
        file: fileRel,
        message: String(error?.stack ?? error),
      });
    },
    recordUnhandledError(phase, error) {
      unhandledErrors.push({
        phase,
        message: String(error?.stack ?? error),
      });
    },
    getRegisteredTests() {
      return tests.map((t) => ({
        file: t.file,
        module: t.moduleName,
        name: t.name,
        kind: t.kind,
      }));
    },
    async runAll({ filter = null } = {}) {
      const selected = filter
        ? tests.filter((t) => {
            const hay = `${t.file ?? ''} ${t.moduleName} ${t.name}`;
            return filter instanceof RegExp ? filter.test(hay) : hay.includes(String(filter));
          })
        : tests;

      // Count remaining tests per module ancestor so `after` hooks fire at exact module end
      for (const t of selected) {
        for (const m of getAncestorChain(t.module)) {
          m.remainingTests = 0;
          m.beforeRan = false;
        }
      }
      for (const t of selected) {
        if (t.kind === 'skip') continue;
        for (const m of getAncestorChain(t.module)) {
          m.remainingTests += 1;
        }
      }

      const results = [];
      if (!dryRun) {
        for (let i = 0; i < selected.length; i++) {
          results.push(await runSingleTest(selected[i], i));
        }
      }

      const counts = {
        totalRegistered: tests.length,
        executed: results.length,
        passed: 0,
        failed: 0,
        upstreamTodo: 0,
        upstreamTodoUnexpectedPass: 0,
        upstreamSkip: 0,
        candidateSkipFail: 0,
        setupErrors: setupErrors.length,
        unhandledErrors: unhandledErrors.length,
        totalAssertions: 0,
      };
      for (const r of results) {
        counts.totalAssertions += r.assertionsExecuted;
        if (r.status === 'pass') counts.passed += 1;
        else if (r.status === 'fail') counts.failed += 1;
        else if (r.status === 'upstream-todo') counts.upstreamTodo += 1;
        else if (r.status === 'upstream-todo-unexpected-pass') counts.upstreamTodoUnexpectedPass += 1;
        else if (r.status === 'upstream-skip') counts.upstreamSkip += 1;
        else if (r.status === 'candidate-skip-fail') counts.candidateSkipFail += 1;
      }

      const runEndPayload = {
        status:
          counts.failed === 0 &&
          counts.candidateSkipFail === 0 &&
          counts.setupErrors === 0 &&
          counts.unhandledErrors === 0
            ? 'passed'
            : 'failed',
        testCounts: {
          passed: counts.passed,
          failed: counts.failed + counts.candidateSkipFail + counts.setupErrors + counts.unhandledErrors,
          skipped: counts.upstreamSkip,
          todo: counts.upstreamTodo + counts.upstreamTodoUnexpectedPass,
          total: counts.executed,
        },
      };
      emit('runEnd', runEndPayload);

      return {
        ok: runEndPayload.status === 'passed',
        dryRun,
        counts,
        results,
        setupErrors: setupErrors.slice(),
        unhandledErrors: unhandledErrors.slice(),
      };
    },
  };
}
