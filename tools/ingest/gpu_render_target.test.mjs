import assert from 'node:assert/strict';
import test from 'node:test';
import {createGpuRenderTarget} from './gpu_render_target.mjs';
import {gpuPostprocessFixture, deferred} from './fixtures/animation/gpu_postprocess_fixture.mjs';

function fixture() {
  const f = gpuPostprocessFixture(), descriptors = [], create = f.device.createTexture;
  // The existing postprocess recorder assumes single-sample textures. Record
  // and retain the native descriptor here to exercise this owner's MSAA path.
  f.device.createTexture = d => {
    descriptors.push(d);
    const t = create(d); t.sampleCount = d.sampleCount; return t;
  };
  let fences = 0;
  const complete = f.device.queue.onSubmittedWorkDone;
  f.device.queue.onSubmittedWorkDone = () => { fences++; return complete(); };
  return {...f, descriptors, get fences() { return fences; }};
}
const make = (f, options = {}) => createGpuRenderTarget(f.device, {width: 16, height: 8, ...options});
const gone = textures => textures.forEach(t => assert.equal(t.destroyed, 1));

for (const fault of ['push', 'pop', 'operation and pop']) test(`native target preserves the caller scope on failed ${fault}`, () => {
  const f = fixture(), {device, calls} = f, marker = Error(fault);
  const {pushErrorScope, popErrorScope} = device;
  device.pushErrorScope('internal');
  if (fault === 'push') device.pushErrorScope = filter => {
    if (filter === 'validation') throw marker;
    pushErrorScope.call(device, filter);
  };
  if (fault === 'operation and pop') device.createTexture = () => { throw marker; };
  device.popErrorScope = () => {
    const filter = calls.scopes.at(-1);
    popErrorScope.call(device);
    if (filter === 'validation') throw fault === 'pop' ? marker : Error('secondary failure');
    return Promise.reject(Error('late report'));
  };
  assert.throws(() => make(f), error => error === marker);
  assert.deepEqual(calls.scopes, ['internal']);
  gone(calls.textures);
});

for (const sampleCount of [1, 4]) for (const format of ['rgba16float', 'rgba8unorm-srgb'])
  test(`${format}, ${sampleCount} samples: resolved sampling/readback and matching attachments`, async () => {
    const f = fixture(), t = make(f, {format, sampleCount});
    assert.deepEqual(t.rendererOptions, {format, sampleCount, depthFormat: 'depth24plus'});
    let color;
    assert.equal(t.withFrame((frame, texture) => {
      color = texture;
      assert.equal(texture.sampleCount, 1);
      assert.equal(texture.usage, 1 | 4 | 16);
      assert.equal(frame.colorView.texture.sampleCount, sampleCount);
      assert.equal(frame.depthView.texture.sampleCount, sampleCount);
      assert.equal(frame.colorView.texture.format, format);
      if (sampleCount === 4) assert.equal(frame.resolveTarget.texture, color);
      else assert.equal(frame.colorView.texture, color);
      assert.equal(Object.isFrozen(frame), true);
    }), true);
    t.withTexture(texture => { assert.equal(texture, color); });
    assert.equal(f.fences, 0);
    const bpp = format === 'rgba16float' ? 8 : 4;
    assert.equal(t.allocatedBytes, 16 * 8 * (bpp * (sampleCount === 4 ? 5 : 1) + 4 * sampleCount));
    await t.whenIdle();
    assert.equal(f.calls.scopes.length, 0);
    t.dispose(); gone(f.calls.textures);
    assert.equal(f.calls.deviceDestroyed, 0);
  });

test('depthless target allocates only its color; stable-size resizing changes nothing', () => {
  const f = fixture(), t = make(f, {depthFormat: null});
  assert.equal(f.calls.textures.length, 1);
  t.withFrame(frame => { assert.deepEqual(Object.keys(frame), ['colorView']); });
  assert.equal(t.resize(16, 8), t);
  assert.equal(f.calls.textures.length, 1);
  assert.equal(t.version, 0);
  t.dispose();
});

test('shared depth retains the exact native allocation through a borrowing frame', () => {
  const f = fixture(), a = make(f, {sampleDepth: true}), b = make(f, {sampleDepth: true, depthSource: a});
  let depth;
  a.withDepthTexture(texture => { depth = texture; });
  b.withFrame(frame => assert.equal(frame.depthView.texture, depth));
  assert.equal(f.calls.textures.length, 3);
  assert.equal(b.allocatedBytes, 16 * 8 * 8, 'only borrower color is charged again');
  assert.throws(() => b.withFrame(() => {
    a.dispose(); assert.equal(depth.destroyed, 0, 'an active borrower retains its native handle');
  }), {code: 'GPU_TARGET_DISPOSED'});
  b.dispose(); gone(f.calls.textures);
});

test('shared depth admission authenticates device and layout before allocating borrower color', () => {
  const f = fixture(), a = make(f, {sampleDepth: true}), count = f.calls.textures.length;
  for (const options of [{width: 8}, {sampleCount: 4}, {depthFormat: 'depth32float'}, {depthSource: {}}, {sampleDepth: false}])
    assert.throws(() => make(f, {sampleDepth: true, depthSource: a, ...options}), {code: 'GPU_TARGET_DEPTH'});
  assert.equal(f.calls.textures.length, count); a.dispose();
});

test('shared depth completion waits for source validation and propagates its failure', async () => {
  const f = fixture(), pending = deferred(), pop = f.device.popErrorScope;
  let first = true;
  f.device.popErrorScope = function () {
    const result = pop.call(this);
    if (first) { first = false; return pending.promise; }
    return result;
  };
  const a = make(f, {sampleDepth: true}), b = make(f, {sampleDepth: true, depthSource: a});
  let completed = false;
  const validation = b.validation, idle = b.whenIdle().then(() => { completed = true; });
  const invalid = assert.rejects(validation, /shared source allocation failed/);
  const stopped = assert.rejects(idle, /shared source allocation failed/);
  await new Promise(resolve => setImmediate(resolve)); assert.equal(completed, false);
  pending.resolve({message: 'shared source allocation failed'});
  await invalid; await stopped; a.dispose(); b.dispose(); gone(f.calls.textures);
});

test('used targets survive replacement until the fence covering their last use', async () => {
  const f = fixture(), t = make(f, {sampleCount: 4}), first = f.calls.textures.slice();
  t.withTexture(() => {});
  const fence = deferred(); f.controls.completion = fence;
  t.resize(32, 16);
  assert.equal(t.version, 1);
  assert.equal(t.diagnostics.retiredTargets, 1);
  assert.equal(f.fences, 1);
  first.forEach(v => assert.equal(v.destroyed, 0));
  t.withFrame((frame, texture) => { assert.equal(texture.width, 32); });
  const before = t.allocatedBytes;
  fence.resolve(); await t.whenIdle();
  gone(first);
  assert.ok(t.allocatedBytes < before);
  assert.equal(t.diagnostics.retiredTargets, 0);
  t.dispose(); gone(f.calls.textures);
});

test('never-used storage can be retired immediately without a queue fence', () => {
  const f = fixture(), t = make(f), first = f.calls.textures.slice();
  t.resize(8, 8); gone(first);
  assert.equal(f.fences, 0);
  assert.equal(t.diagnostics.retiredTargets, 0);
  t.dispose();
});

test('peak budget rejection is allocation-free and retryable after retirement', async () => {
  const f = fixture(), t = make(f, {depthFormat: null, maxBytes: 2048});
  const fence = deferred(); f.controls.completion = fence;
  t.withFrame(() => {}); t.resize(8, 8);
  assert.equal(t.allocatedBytes, 1536);
  const count = f.calls.textures.length;
  assert.throws(() => t.resize(16, 8), {code: 'GPU_TARGET_BUDGET'});
  assert.equal(t.failed, false); assert.equal(t.width, 8);
  assert.equal(f.calls.textures.length, count);
  fence.resolve(); await t.whenIdle(); t.resize(16, 8);
  assert.equal(t.width, 16); t.dispose();
});

test('zero extents suspend allocation and all callbacks; resume creates fresh storage', async () => {
  const f = fixture(), t = make(f, {width: 0});
  assert.equal(f.calls.textures.length, 0);
  assert.equal(t.suspended, true);
  const bad = () => assert.fail('suspended callback');
  assert.equal(t.withFrame(bad), false); assert.equal(t.withTexture(bad), false);
  t.resize(16, 8); t.withFrame(() => {});
  t.resize(16, 0); await t.whenIdle();
  assert.equal(t.allocatedBytes, 0);
  t.resize(16, 8); assert.equal(t.suspended, false);
  t.dispose(); gone(f.calls.textures);
});

for (const failure of [1, 2, 3]) test(`partial MSAA allocation failure ${failure} releases all ownership`, () => {
  const f = fixture(); f.controls.textureFailure = failure;
  assert.throws(() => make(f, {sampleCount: 4}), /injected texture/);
  gone(f.calls.textures); assert.equal(f.calls.scopes.length, 0);
});

test('replacement allocation failure retires current storage and is terminal', async () => {
  const f = fixture(), t = make(f);
  f.controls.textureFailure = 4;
  assert.throws(() => t.resize(8, 8), /injected texture/);
  assert.equal(t.failed, true); gone(f.calls.textures);
  await assert.rejects(t.whenIdle(), /injected texture/);
});

test('native validation errors are not reported as successful targets', async () => {
  const f = fixture(); f.controls.scopeError = {message: 'unsupported attachment'};
  const t = make(f);
  await assert.rejects(t.whenIdle(), {code: 'GPU_TARGET_GPU'});
  assert.equal(t.failed, true); assert.equal(t.allocatedBytes, 0);
  gone(f.calls.textures);
});

test('device loss ends stalled waits and destroys current plus retired textures', async () => {
  const f = fixture(), t = make(f);
  f.controls.completion = deferred(); t.withFrame(() => {}); t.resize(8, 8);
  const idle = t.whenIdle(); f.lost.resolve({message: 'lost'});
  await assert.rejects(idle, {code: 'GPU_TARGET_DEVICE_LOST'});
  gone(f.calls.textures);
  f.controls.completion.resolve(); await Promise.resolve();
  gone(f.calls.textures);
});

test('disposal interrupts idle and is idempotent without destroying a borrowed device', async () => {
  const f = fixture(), t = make(f); f.controls.completion = deferred();
  const idle = t.whenIdle(); t.dispose(); t.dispose();
  await assert.rejects(idle, {code: 'GPU_TARGET_DISPOSED'});
  assert.throws(() => t.resize(1, 1), {code: 'GPU_TARGET_DISPOSED'});
  assert.throws(() => t.withTexture(() => {}), {code: 'GPU_TARGET_DISPOSED'});
  gone(f.calls.textures); assert.equal(f.calls.deviceDestroyed, 0);
});

test('callback failures cannot discard already-submitted dependencies', async () => {
  const f = fixture(), t = make(f), textures = f.calls.textures.slice();
  assert.throws(() => t.withFrame(() => { throw Error('caller'); }), /caller/);
  assert.equal(t.failed, false);
  const fence = deferred(); f.controls.completion = fence;
  t.resize(8, 8); assert.equal(t.diagnostics.retiredTargets, 1);
  textures.forEach(v => assert.equal(v.destroyed, 0));
  fence.resolve(); await t.whenIdle(); gone(textures); t.dispose();
});

test('borrowed frame/texture operations reject reentry and asynchronous escape', async () => {
  const f = fixture(), t = make(f);
  for (const borrow of ['withFrame', 'withTexture']) {
    for (const op of [() => t.dispose(), () => t.resize(8, 8), () => t.withTexture(() => {})])
      assert.throws(() => t[borrow](op), {code: 'GPU_TARGET_REENTRANT'});
    assert.throws(() => t[borrow](() => Promise.resolve()), {code: 'GPU_TARGET_ASYNC_USE'});
    assert.throws(() => t[borrow](() => Promise.reject(Error('invalid async callback'))), {code: 'GPU_TARGET_ASYNC_USE'});
    assert.throws(() => t[borrow](null), {code: 'GPU_TARGET_CALLBACK'});
  }
  await t.whenIdle(); t.dispose();
});

test('dimensions, format, capacity and options are checked before any native allocation', () => {
  const f = fixture();
  for (const options of [{width: -1}, {height: 8193}, {width: 1.5}, {width: NaN}, {width: Infinity},
    {format: 'bad'}, {depthFormat: 'stencil8'}, {sampleCount: 2}, {maxBytes: 1},
    {maxBytes: Infinity}, {label: 4}, {unknown: true}]) assert.throws(() => make(f, options));
  assert.equal(f.calls.textures.length, 0);
});

test('a rejected retirement fence is terminal and does not leak either generation', async () => {
  const f = fixture(), t = make(f), fence = deferred();
  f.controls.completion = fence; t.withFrame(() => {}); t.resize(8, 8);
  const idle = t.whenIdle(); fence.reject(Error('queue failure'));
  await assert.rejects(idle, /queue failure/); gone(f.calls.textures);
});

for (const stalled of ['sibling', 'earlier', 'both']) for (const failedScope of [0, 1])
test('known target scope ' + failedScope + ' errors stop waits blocked by ' + stalled + ' validation', async () => {
  const f = fixture(), earlier = deferred(), sibling = deferred(), failure = deferred(), scopeResults = [];
  const pop = f.device.popErrorScope;
  f.device.popErrorScope = function () { const result = pop.call(this); return scopeResults.shift() ?? result; };
  if (stalled === 'sibling') earlier.resolve(null);
  if (stalled === 'earlier') sibling.resolve(null);
  scopeResults.push(earlier.promise, Promise.resolve(null));
  const target = make(f, {sampleCount: 4}); target.withFrame(() => {});
  const fence = deferred(); f.controls.completion = fence;
  scopeResults.push(...(failedScope === 0 ? [failure.promise, sibling.promise] : [sibling.promise, failure.promise]));
  target.resize(32, 16);
  const owned = f.calls.textures.slice(); let idleOutcome, validationOutcome, replacement;
  const observe = (promise, publish) => promise.then(() => publish({status: 'fulfilled'}),
    error => publish({status: 'rejected', error}));
  const idle = observe(target.whenIdle(), result => { idleOutcome = result; });
  const validation = observe(target.validation, result => { validationOutcome = result; });
  try {
    failure.resolve({message: 'known target scope failure'});
    await new Promise(resolve => setImmediate(resolve));
    for (const outcome of [idleOutcome, validationOutcome]) {
      assert.ok(outcome, 'known native errors must settle idle and dependency validation before unrelated work');
      assert.equal(outcome.status, 'rejected'); assert.equal(outcome.error.code, 'GPU_TARGET_GPU');
      assert.match(outcome.error.message, /known target scope failure/);
    }
    assert.equal(target.failed, true); assert.equal(target.allocatedBytes, 0);
    assert.equal(target.diagnostics.retiredTargets, 0); gone(owned);
    assert.equal(f.calls.scopes.length, 0); assert.equal(f.calls.deviceDestroyed, 0);

    replacement = make(f);
    const fresh = f.calls.textures.slice(owned.length);
    earlier.resolve({message: 'late earlier failure'}); sibling.resolve({message: 'late sibling failure'});
    fence.resolve(); await new Promise(resolve => setImmediate(resolve));
    gone(owned); assert.ok(fresh.every(texture => texture.destroyed === 0));
    assert.equal(replacement.failed, false); await replacement.whenIdle();
  } finally {
    earlier.resolve(null); sibling.resolve(null); failure.resolve(null); fence.resolve();
    target.dispose(); replacement?.dispose(); await idle; await validation;
  }
});

test('successful target validation still waits for both scopes and earlier operations', async () => {
  const f = fixture(), earlier = deferred(), invalid = deferred(), oom = deferred(), scopeResults = [earlier.promise, Promise.resolve(null)];
  const pop = f.device.popErrorScope;
  f.device.popErrorScope = function () { const result = pop.call(this); return scopeResults.shift() ?? result; };
  const target = make(f); scopeResults.push(invalid.promise, oom.promise); target.resize(32, 16);
  let completed = false;
  const idle = target.whenIdle().then(() => { completed = true; });
  try {
    invalid.resolve(null); await new Promise(resolve => setImmediate(resolve)); assert.equal(completed, false);
    oom.resolve(null); await new Promise(resolve => setImmediate(resolve)); assert.equal(completed, false);
    earlier.resolve(null); await idle;
    assert.equal(completed, true); assert.equal(target.failed, false);
    assert.ok(f.calls.textures.slice(-2).every(texture => texture.destroyed === 0));
  } finally {
    earlier.resolve(null); invalid.resolve(null); oom.resolve(null); await idle; target.dispose();
  }
});

test('known shared-depth validation failure stops borrowers while its sibling scope remains pending', async () => {
  const f = fixture(), failure = deferred(), sibling = deferred(), scopeResults = [failure.promise, sibling.promise];
  const pop = f.device.popErrorScope;
  f.device.popErrorScope = function () { const result = pop.call(this); return scopeResults.shift() ?? result; };
  const source = make(f, {sampleDepth: true}), borrower = make(f, {sampleDepth: true, depthSource: source});
  let outcome;
  const idle = borrower.whenIdle().then(() => { outcome = {status: 'fulfilled'}; },
    error => { outcome = {status: 'rejected', error}; });
  try {
    failure.resolve({message: 'shared depth validation failed'});
    await new Promise(resolve => setImmediate(resolve));
    assert.ok(outcome, 'borrower must fail when its shared depth allocation is known invalid');
    assert.equal(outcome.status, 'rejected'); assert.equal(outcome.error.code, 'GPU_TARGET_GPU');
    assert.equal(source.failed, true); assert.equal(borrower.failed, true); gone(f.calls.textures);
    sibling.resolve({message: 'late shared depth failure'});
    await new Promise(resolve => setImmediate(resolve)); gone(f.calls.textures);
  } finally {
    failure.resolve(null); sibling.resolve(null); source.dispose(); borrower.dispose(); await idle;
  }
});
