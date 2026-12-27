import assert from 'node:assert/strict';
import test from 'node:test';
import {createThreeRenderTargets, inspectThreeRenderTarget} from './three_render_targets.mjs';
import {targetDevice, targetThree as T} from './fixtures/target_residency_fixture.mjs';
const fixture = (options = {}) => {
  const f = targetDevice(), owner = createThreeRenderTargets(T, {getDevice: () => f.device, ...options});
  return {...f, owner, target: new T.RenderTarget()};
};

test('selecting source targets is GPU-free; one persistent storage per target', async () => {
  const {owner, target, calls} = fixture();
  const e = owner.capture(target); assert.equal(calls.textures.length, 0);
  assert.equal(owner.capture(target), e);
  owner.ensure(e); owner.ensure(e); assert.equal(calls.textures.length, 2);
  assert.equal(owner.allocatedBytes, 4 * 2 * 8);
  await owner.whenIdle(); owner.dispose();
  assert.equal(calls.destroyed, 0); assert.ok(calls.textures.every(t => t.destroyed === 1));
});

for (const throws of [false, true]) test(`target release disposes shader program ownership after dispatcher teardown: throws=${throws}`, () => {
  const {owner, target, calls} = fixture(), entry = owner.capture(target), events = [];
  const marker = new Error('dispatcher disposal failed');
  owner.ensure(entry);
  entry._dispatcher = {dispose() { events.push('dispatcher'); if (throws) throw marker; }};
  entry._programSupport = {dispose() { events.push('program'); }};
  if (throws) assert.throws(() => target.dispose(), error => error === marker);
  else target.dispose();
  assert.deepEqual(events, ['dispatcher', 'program']);
  assert.equal(entry._programSupport, null);
  assert.ok(calls.textures.every(texture => texture.destroyed === 1));
  owner.dispose();
  assert.deepEqual(events, ['dispatcher', 'program'], 'retired support is not disposed twice');
});

for (const samples of [0, 4]) for (const type of [T.UnsignedByteType, T.HalfFloatType])
  test(`resolved texture sampling: samples=${samples}, type=${type}`, async () => {
    const {owner, target, calls} = fixture(); target.samples = samples; target.texture.type = type;
    const e = owner.capture(target), bindings = owner.bindingsFor();
    owner.render(e, frame => {
      assert.equal(frame.colorView.texture.sampleCount, samples || 1);
      assert.equal(!!frame.resolveTarget, samples === 4);
    });
    const a = bindings.get(target.texture), count = calls.submissions.length;
    const b = bindings.get(target.texture);
    assert.equal(a.view, b.view); assert.equal(a.sampler, b.sampler);
    assert.equal(calls.submissions.length, count, 'unchanged target does not need another UV pass');
    const pass = calls.submissions.at(-1).passes[0];
    assert.equal(pass.group.entries[0].resource.texture.sampleCount, 1, 'sample resolved color, never MSAA');
    assert.notEqual(pass.descriptor.colorAttachments[0].view.texture, pass.group.entries[0].resource.texture);
    assert.equal(pass.vertices, 3); assert.equal(pass.ended, true);
    assert.match(calls.modules[0].code, /i32\(size.y\) - 1 - i32\(p.y\)/);
    owner.render(e, () => {}); bindings.get(target.texture);
    assert.equal(calls.submissions.length, count + 1); assert.equal(e.copies, 2);
    assert.equal(a.view, bindings.get(target.texture).view, 'new content does not invalidate material bindings');
    await owner.whenIdle(); owner.dispose();
  });

test('GL-row composer colors copy resolved bits once per written version without orientation draws', async t => {
  const {owner, target, calls, device} = fixture({glRows: true});
  t.after(() => owner.dispose());
  const encode = device.createCommandEncoder, copies = [];
  device.createCommandEncoder = () => ({...encode(), copyTextureToTexture(from, to, size) {
    copies.push({from, to, size});
  }});
  target.samples = 4; target.texture.type = T.HalfFloatType;
  const e = owner.capture(target), bindings = owner.bindingsFor();
  let resolved;
  owner.render(e, frame => { resolved = frame.resolveTarget.texture; });
  const {view} = bindings.get(target.texture);
  assert.equal(bindings.get(target.texture).view, view);
  assert.equal(copies.length, 1);
  assert.equal(copies[0].from.texture, resolved);
  assert.equal(copies[0].to.texture, view.texture);
  assert.notEqual(resolved, view.texture);
  assert.equal(resolved.format, 'rgba16float');
  assert.equal(view.texture.format, resolved.format);
  assert.ok((resolved.usage & 1) && (view.texture.usage & 2));
  assert.deepEqual(copies[0].size, [4, 2, 1]);
  owner.render(e, () => {});
  assert.equal(bindings.get(target.texture).view, view);
  assert.equal(copies.length, 2);
  assert.equal(calls.pipelines.length, 0);
  assert.equal(calls.submissions.length, 2);
  const npot = new T.RenderTarget(7, 3, {depthBuffer: false});
  npot.texture.mipmaps = [{}, {}, {}];
  bindings.get(npot.texture);
  assert.deepEqual(copies.slice(2).map(({from, to, size}) => [from.mipLevel, to.mipLevel, ...size]),
    [[0, 0, 7, 3, 1], [1, 1, 3, 1, 1], [2, 2, 1, 1, 1]]);
  assert.equal(calls.submissions.length, 3);
  await owner.whenIdle();
});

test('independent ping-pong targets share pipelines, not attachments or content', () => {
  const {owner, target, calls} = fixture(), other = new T.RenderTarget();
  const readA = owner.bindingsFor(other), readB = owner.bindingsFor(target);
  const a = readA.get(target.texture), b = readB.get(other.texture);
  assert.notEqual(a.view, b.view); assert.equal(calls.pipelines.length, 1);
  assert.throws(() => readA.get(other.texture), {code: 'THREE_TARGET_FEEDBACK'});
  assert.throws(() => readB.get(target.texture), {code: 'THREE_TARGET_FEEDBACK'});
  owner.dispose();
});

test('sampler changes replace only the sampler; source versions stay acknowledged', () => {
  const {owner, target, calls} = fixture(), bindings = owner.bindingsFor();
  const a = bindings.get(target.texture); target.texture.wrapS = T.RepeatWrapping; target.texture.version++;
  target.texture.source.version++; const b = bindings.get(target.texture);
  assert.notEqual(a.sampler, b.sampler); assert.equal(a.view, b.view);
  assert.equal(b.sampler.addressModeU, 'repeat'); assert.equal(b.version, 1); assert.equal(b.sourceVersion, 1);
  assert.equal(calls.submissions.length, 1); owner.dispose();
});

test('resize/dispose invalidates queued tokens and all existing sampling views', () => {
  const {owner, target, calls} = fixture(), map = owner.bindingsFor(), e = owner.capture(target);
  const a = map.get(target.texture); const old = calls.textures.slice();
  target.setSize(8, 4);
  assert.throws(() => owner.ensure(e), {code: 'THREE_TARGET_STALE'});
  assert.ok(old.every(t => t.destroyed === 1));
  const b = map.get(target.texture); assert.notEqual(a.view, b.view);
  assert.equal(b.view.texture.width, 8); assert.equal(owner.size, 1);
  target.dispose(); assert.equal(owner.size, 0); assert.equal(owner.allocatedBytes, 0); owner.dispose();
});

test('direct configuration edits also invalidate already queued work', () => {
  const {owner, target} = fixture(), e = owner.capture(target); target.width++;
  assert.throws(() => owner.assertCurrent(e), {code: 'THREE_TARGET_STALE'});
  const next = owner.capture(target); assert.notEqual(next, e);
  owner.ensure(next); owner.dispose();
});

test('warm native attachment reads still observe raw size, identity, depth and invalid color changes', t => {
  const {owner, target} = fixture({flipY: false});
  t.after(() => owner.dispose());
  const entry = owner.capture(target, {initialize:true}), original = target.texture;
  assert.equal(owner.assertCurrent(entry), entry);
  assert.equal(owner.capture(target), entry);
  assert.notEqual(inspectThreeRenderTarget(target, T), entry.shape);
  // The same backing width is still a different logical extent.
  target.width += .25;
  assert.throws(() => owner.assertCurrent(entry), {code:'THREE_TARGET_STALE'});
  target.width -= .25;
  target.depthBuffer = false;
  assert.throws(() => owner.assertCurrent(entry), {code:'THREE_TARGET_STALE'});
  target.depthBuffer = true;
  target.textures[0] = Object.assign(new T.Texture(), {isRenderTargetTexture:true, renderTarget:target});
  assert.throws(() => owner.assertCurrent(entry), {code:'THREE_TARGET_STALE'});
  target.textures[0] = original;
  original.internalFormat = 'R32F';
  assert.throws(() => owner.assertCurrent(entry), {code:'THREE_TARGET_UNSUPPORTED'});
  original.internalFormat = null;
  assert.equal(owner.assertCurrent(entry), entry);
});

test('asynchronous program bindings keep disposed native storage alive until their lease ends', () => {
  const {owner, target, calls} = fixture(), binding = owner.bindingsFor().get(target.texture);
  const finish = binding.retain(), resources = calls.textures.slice();
  target.dispose();
  assert.throws(() => binding.validate(), {code: 'THREE_TARGET_STALE'});
  assert.ok(resources.every(texture => texture.destroyed === 0));
  assert.ok(owner.allocatedBytes > 0, 'borrowed storage remains charged');
  finish(); finish();
  assert.ok(resources.every(texture => texture.destroyed === 1));
  assert.equal(owner.allocatedBytes, 0); owner.dispose();
});

test('source disposal inside a submission does not destroy a borrowed attachment early', () => {
  const {owner, target, calls} = fixture(), e = owner.capture(target);
  assert.throws(() => owner.render(e, () => {
    target.dispose(); assert.ok(calls.textures.every(t => t.destroyed === 0));
  }), {code: 'THREE_TARGET_STALE'});
  assert.ok(calls.textures.every(t => t.destroyed === 1)); owner.dispose();
});

test('native display storage counts retained generations and leaves application limits intact', async t => {
  const {owner, target} = fixture({flipY: false});
  t.after(() => owner.dispose());
  owner.registerCanvasTarget(target);
  target.samples = 4; target.texture.type = T.HalfFloatType;
  const resize = width => {
    owner.withNativePassResize(target, width, 3456, () => target.setSize(width, 3456));
    return owner.capture(target);
  };
  const first = resize(6144), release = owner.retainGeneration(first);
  owner.ensure(first);
  owner.ensure(resize(6143));
  const other = new T.RenderTarget(6142, 3456, {samples: 4, type: T.HalfFloatType});
  owner.registerCanvasTarget(other);
  const third = owner.capture(other), read = owner.captureNativeTexture(other.texture);
  assert.equal(owner.allocatedBytes, (6144 + 6143) * 3456 * 56);
  assert.throws(() => owner.validateNativeTextures([read]), {code: 'THREE_TARGET_BUDGET'});
  assert.throws(() => owner.ensure(third), {code: 'THREE_TARGET_BUDGET'});
  const app = new T.RenderTarget(8192, 8192);
  owner.ensure(owner.capture(app));
  assert.throws(() => owner.ensure(owner.capture(new T.RenderTarget())), {code: 'THREE_TARGET_BUDGET'});
  release(); await owner.whenIdle();
  owner.validateNativeTextures([read, read]);
  owner.ensure(third);
  target.dispose();
  assert.equal(owner.allocatedBytes, 6142 * 3456 * 56 + 512 * 1024 * 1024);
  other.dispose(); app.dispose(); assert.equal(owner.allocatedBytes, 0);
  assert.throws(() => owner.ensure(resize(6145)), {code: 'THREE_TARGET_BUDGET'});
  target.setSize(6144, 3456);
  const tight = fixture({flipY: false, maxBytes: 80}).owner;
  t.after(() => tight.dispose());
  tight.registerCanvasTarget(target);
  assert.throws(() => tight.ensure(tight.capture(target)), {code: 'THREE_TARGET_BUDGET'});
});

test('native low-cost canvas images still fit the original byte limit beyond two display areas', t => {
  const {owner} = fixture({flipY: false});
  t.after(() => owner.dispose());
  for (let i = 0; i < 3; i++) {
    const target = new T.RenderTarget(6144, 3456);
    owner.registerCanvasTarget(target);
    owner.ensure(owner.capture(target));
  }
  assert.equal(owner.allocatedBytes, 3 * 6144 * 3456 * 8);
});

test('global allocation budget includes sampling replicas and remains retryable', () => {
  const {owner, target, calls} = fixture({maxBytes: 80});
  const e = owner.capture(target); owner.ensure(e); assert.equal(owner.allocatedBytes, 64);
  assert.throws(() => owner.bindingsFor().get(target.texture), {code: 'THREE_TARGET_BUDGET'});
  assert.equal(calls.textures.length, 2); assert.equal(e.alive, true);
  target.setSize(2, 2); owner.bindingsFor().get(target.texture); assert.equal(owner.allocatedBytes, 48);
  owner.dispose();
});

test('native target sample edits reset storage even when hardware counts match', async t => {
  const {owner, target} = fixture({flipY: false});
  t.after(() => owner.dispose());
  let prior = owner.capture(target);
  target.samples = 1;
  assert.equal(owner.capture(target), prior, 'zero and one share the initial source allocation');
  for (const samples of [2, 3, 4, 8, 2]) {
    target.samples = samples;
    assert.throws(() => owner.assertCurrent(prior), {code: 'THREE_TARGET_STALE'});
    const entry = owner.capture(target), actual = samples >= 4 ? 4 : 1;
    assert.notEqual(entry, prior);
    assert.equal(entry.shape.sampleCount, actual);
    assert.equal(entry.shape.bytes, 4 * 2 * 4 * (actual === 4 ? 9 : 2));
    owner.render(entry, frame => {
      assert.equal(frame.colorView.texture.sampleCount, actual);
      assert.equal(!!frame.resolveTarget, actual === 4);
    });
    assert.equal(owner.capture(target), entry);
    await owner.whenIdle();
    assert.equal(owner.allocatedBytes, entry.shape.bytes);
    prior = entry;
  }
});

test('WebGL targets keep their own sample admission before allocation', t => {
  const {owner, target, calls} = fixture();
  t.after(() => owner.dispose());
  for (const samples of [2, 3, 8]) {
    target.samples = samples;
    assert.throws(() => owner.capture(target), {code: 'THREE_TARGET_UNSUPPORTED'});
  }
  assert.equal(calls.textures.length, 0);
});

test('allocation-free feedback/format refusals and bounded target count', () => {
  const {owner, target, calls} = fixture({maxTargets: 1});
  assert.throws(() => owner.bindingsFor(target).get(target.texture), {code: 'THREE_TARGET_FEEDBACK'});
  assert.equal(calls.textures.length, 0);
  owner.capture(target); assert.throws(() => owner.capture(new T.RenderTarget()), {code: 'THREE_TARGET_BUDGET'});
  for (const mutate of [t => { t.stencilBuffer = true; t.depthBuffer = false; }, t => t.depthTexture = {}, t => t.samples = 2.5,
    t => t.texture.generateMipmaps = 1, t => t.texture.type = 999, t => t.textures.push(t.texture), t => t.depth = 6]) {
    const t = new T.RenderTarget(); mutate(t); assert.throws(() => inspectThreeRenderTarget(t, T), /THREE_TARGET_/);
  }
  owner.dispose();
});

test('asynchronous GPU rejection fails the owner rather than publishing success', async () => {
  const {owner, target, controls, calls} = fixture(); owner.ensure(owner.capture(target));
  controls.error = {message: 'invalid UV pipeline'}; owner.bindingsFor().get(target.texture);
  await assert.rejects(owner.whenIdle(), /invalid UV pipeline/);
  await Promise.resolve(); await assert.rejects(owner.whenIdle(), /invalid UV pipeline/);
  owner.dispose(); assert.ok(calls.textures.every(t => t.destroyed === 1));
});

test('source sampling preserves the caller scope and retires its textures when pop throws', async t => {
  const {owner, target, calls, device} = fixture(), marker = Error('sampler pop failed');
  t.after(() => owner.dispose());
  owner.ensure(owner.capture(target)); await owner.whenIdle();
  const pop = device.popErrorScope;
  device.pushErrorScope('internal');
  device.popErrorScope = () => {
    const first = calls.scopes.at(-1) === 'validation', report = pop();
    if (first) throw marker;
    return report;
  };
  assert.throws(() => owner.bindingsFor().get(target.texture), error => error === marker);
  assert.deepEqual(calls.scopes, ['internal']);
  await assert.rejects(owner.whenIdle(), error => error === marker);
  assert.equal(owner.allocatedBytes, 0);
  assert.ok(calls.textures.every(t => t.destroyed === 1));
});

for (const blocked of ['sibling', 'earlier operation']) for (const failedScope of ['validation', 'out-of-memory'])
  test(`target sampling failure escapes a pending ${blocked}: ${failedScope}`, async t => {
    const {owner, target, device, calls} = fixture(), bindings = owner.bindingsFor();
    bindings.get(target.texture); await owner.whenIdle();
    const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return {promise, resolve}; };
    const earlier = deferred(), validation = deferred(), memory = deferred();
    const pop = device.popErrorScope; let reports = [];
    device.popErrorScope = () => { const result = pop(); return reports.shift() ?? result; };
    t.after(() => { earlier.resolve(null); validation.resolve(null); memory.resolve(null); owner.dispose(); });
    if (blocked === 'earlier operation') {
      reports = [earlier.promise]; target.texture.wrapS = T.RepeatWrapping;
      bindings.get(target.texture);
    }
    reports = [validation.promise, memory.promise]; target.texture.wrapT = T.RepeatWrapping;
    bindings.get(target.texture);
    assert.equal(reports.length, 0); assert.deepEqual(calls.scopes, [], 'all scopes pop before waiting');
    let failure;
    const waiting = owner.whenIdle().catch(error => { failure = error; });
    const failed = failedScope === 'validation' ? validation : memory;
    const sibling = failedScope === 'validation' ? memory : validation;
    if (blocked === 'earlier operation') sibling.resolve(null);
    failed.resolve({message: 'target sampling rejected'});
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(failure?.code, 'THREE_TARGET_GPU'); assert.match(failure.message, /target sampling rejected/);
    await waiting;
    assert.equal(owner.size, 0); assert.equal(owner.allocatedBytes, 0);
    assert.ok(calls.textures.every(texture => texture.destroyed === 1));
    assert.throws(() => bindings.get(target.texture), error => error === failure);
    earlier.resolve(null); sibling.resolve({message: 'late sibling failure'});
    await new Promise(resolve => setImmediate(resolve));
    await assert.rejects(owner.whenIdle(), error => error === failure);
    assert.ok(calls.textures.every(texture => texture.destroyed === 1), 'late reports cannot retire storage twice');
  });

test('successful target sampling still waits for both validation scopes', async t => {
  const {owner, target, device, calls} = fixture(), bindings = owner.bindingsFor();
  bindings.get(target.texture); await owner.whenIdle();
  const releases = [], reports = Array.from({length: 2}, () => new Promise(resolve => releases.push(resolve)));
  const pop = device.popErrorScope;
  device.popErrorScope = () => { const result = pop(); return reports.shift() ?? result; };
  t.after(() => { for (const release of releases) release(null); owner.dispose(); });
  target.texture.wrapS = T.RepeatWrapping; bindings.get(target.texture);
  let ready = false; const waiting = owner.whenIdle().then(() => { ready = true; });
  releases[0](null); await new Promise(resolve => setImmediate(resolve));
  assert.equal(ready, false); assert.ok(calls.textures.every(texture => texture.destroyed === 0));
  releases[1](null); await waiting; assert.equal(ready, true);
  assert.equal(owner.size, 1); assert.ok(owner.allocatedBytes > 0);
});

test('readback session uses native attachment, not the flipped sampling image', () => {
  const {owner, target} = fixture(), e = owner.ensure(owner.capture(target));
  const sample = owner.bindingsFor().get(target.texture);
  e.session.withTexture(texture => assert.notEqual(texture, sample.view.texture));
  target.dispose(); assert.equal(e.session.disposed, true);
  assert.throws(() => e.session.withTexture(() => {}), {code: 'THREE_TARGET_STALE'}); owner.dispose();
});

test('device loss cannot turn dead native textures into usable sampling bindings', async () => {
  const {owner, target, lose} = fixture(); owner.bindingsFor().get(target.texture);
  lose({message: 'lost device'}); await Promise.resolve();
  assert.throws(() => owner.bindingsFor().get(target.texture), {code: 'THREE_TARGET_GPU'});
  await assert.rejects(owner.whenIdle(), /lost device/); owner.dispose();
});

for (const action of ['loss', 'dispose']) for (const pendingQueue of [false, true])
  test(`target ${action} stops pending sampler validation with queue pending=${pendingQueue}`, async t => {
    const {owner, target, device, calls, lose} = fixture(), bindings = owner.bindingsFor();
    bindings.get(target.texture); await owner.whenIdle();
    const entry = owner.capture(target), pop = device.popErrorScope;
    let resolveReport, resolveQueue;
    const report = new Promise(resolve => { resolveReport = resolve; });
    const queue = new Promise(resolve => { resolveQueue = resolve; });
    t.after(() => { resolveReport(null); resolveQueue(); owner.dispose(); });
    device.popErrorScope = () => { pop(); return report; };
    if (pendingQueue) device.queue.onSubmittedWorkDone = () => queue;
    target.texture.wrapT = T.RepeatWrapping;
    bindings.get(target.texture);
    const failures = [], observe = promise => promise.then(() => failures.push(null), e => failures.push(e));
    const waits = [observe(owner.whenIdle()), observe(entry.validation)];
    await new Promise(resolve => setImmediate(resolve)); // Storage can finish before sampler validation.
    assert.deepEqual(failures, []);
    if (action === 'loss') lose({message: 'lost after sampling'});
    else owner.dispose();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(failures.length, 2, 'neither wait depends on stalled native reports');
    const expected = action === 'loss' ? 'THREE_TARGET_GPU' : 'THREE_TARGET_DISPOSED';
    assert.ok(failures.every(error => error?.code === expected));
    assert.throws(() => bindings.get(target.texture), {code: expected});
    assert.equal(owner.size, 0); assert.equal(owner.allocatedBytes, 0);
    assert.ok(calls.textures.every(texture => texture.destroyed === 1));
    resolveQueue(); resolveReport({message: 'late sampler error'});
    await Promise.all(waits); await new Promise(resolve => setImmediate(resolve));
    await assert.rejects(owner.whenIdle(), action === 'loss' ? /lost after sampling/ : /disposed/);
    assert.ok(calls.textures.every(texture => texture.destroyed === 1));
    assert.equal(calls.destroyed, 0, 'target ownership does not include the device');
  });

test('target bindings retain externally owned ordinary texture bindings', () => {
  const {owner, target} = fixture(), texture = new T.Texture(), borrowed = {view: {}, sampler: {}};
  const external = new Map([[texture, borrowed]]), bindings = owner.bindingsFor(null, external);
  assert.equal(bindings.has(texture), true); assert.equal(bindings.get(texture), borrowed);
  assert.equal(bindings.has(target.texture), true); assert.ok(bindings.get(target.texture).view);
  assert.equal(external.size, 1); external.delete(texture); assert.equal(bindings.has(texture), false);
  owner.dispose();
});

for (const resolveColorBuffer of [false, true, undefined, 0]) test(`native multisample color resolve uses the source strict flag: ${String(resolveColorBuffer)}`, async () => {
  const {owner, target, calls} = fixture({flipY: false}); target.samples = 4; target.resolveColorBuffer = resolveColorBuffer;
  const entry = owner.capture(target), bytes = owner.allocatedBytes;
  assert.equal(bytes, 0, 'selection does not allocate or establish a pass');
  owner.render(entry, frame => {
    assert.equal(frame.colorView.texture.sampleCount, 4);
    assert.equal(!!frame.resolveTarget, resolveColorBuffer === true);
    assert.ok(frame.depthView, 'depth stays attached when color is unresolved');
  });
  assert.equal(calls.textures.length, 3, 'resolved, multisample and depth storage remain independently owned');
  await owner.whenIdle(); owner.dispose();
});

test('native resolve decisions belong to initialized views and reset with target residency', () => {
  const {owner, target, calls} = fixture({flipY: false}); target.samples = 4;
  const entry = owner.capture(target); owner.ensure(entry);
  target.resolveColorBuffer = false;
  assert.equal(owner.captureResolvePolicy(entry), false, 'allocation alone does not freeze the flag');
  target.resolveColorBuffer = true;
  assert.equal(owner.capture(target), entry, 'the flag does not replace or invalidate color storage');
  owner.render(entry, frame => assert.equal(frame.resolveTarget, undefined));
  const old = calls.textures.slice(); target.dispose();
  assert.ok(old.every(texture => texture.destroyed === 1));
  const next = owner.capture(target);
  owner.render(next, frame => assert.ok(frame.resolveTarget));
  target.resolveColorBuffer = false;
  owner.render(next, frame => assert.ok(frame.resolveTarget, 'a warm true descriptor remains resolved'));
  target.setSize(8, 4);
  owner.render(owner.capture(target), frame => assert.equal(frame.resolveTarget, undefined));
  owner.dispose();
});

test('native array layers retain independent first-use resolve policies without replacing attachments', () => {
  const {owner, target, calls, device} = fixture({flipY: false});
  device.limits.maxTextureArrayLayers = 16;
  target.samples = 4; target.depth = 3;
  target.texture.image = {width: target.width, height: target.height, depth: 3};
  const entry = owner.capture(target);
  target.resolveColorBuffer = false;
  owner.render(entry, frame => assert.equal(frame.resolveTarget, undefined), {face: 0});
  target.resolveColorBuffer = true;
  owner.render(entry, frame => assert.ok(frame.resolveTarget), {face: 1});
  const count = calls.textures.length;
  owner.render(entry, frame => assert.equal(frame.resolveTarget, undefined), {face: 0});
  owner.render(entry, frame => assert.ok(frame.resolveTarget), {face: 1});
  assert.equal(calls.textures.length, count, 'revisiting a layer preserves native storage');
  owner.dispose();
});

test('unresolved native MRT renders omit every color resolve and retain all MSAA attachments', () => {
  const {owner, target, device} = fixture({flipY: false}); target.samples = 4; target.resolveColorBuffer = false;
  Object.assign(device.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  const second = new T.Texture(); second.isRenderTargetTexture = true; second.renderTarget = target;
  target.textures.push(second);
  const entry = owner.capture(target);
  owner.render(entry, frame => {
    assert.equal(frame.colorViews.length, 2);
    assert.ok(frame.colorViews.every(view => view.texture.sampleCount === 4));
    assert.equal(frame.resolveTarget, undefined); assert.equal(frame.resolveTargets, undefined);
    assert.ok(frame.depthView);
  });
  owner.dispose();
});

test('WebGL ignores resolveColorBuffer while explicit clear-only suppression preserves sampled color', () => {
  const {owner, target, calls} = fixture(); target.samples = 4; target.resolveColorBuffer = false;
  const entry = owner.capture(target), bindings = owner.bindingsFor();
  owner.render(entry, frame => assert.ok(frame.resolveTarget));
  bindings.get(target.texture); const copies = entry.copies, submissions = calls.submissions.length;
  owner.render(entry, frame => assert.equal(frame.resolveTarget, undefined), {resolveColor: false});
  bindings.get(target.texture);
  assert.equal(entry.copies, copies, 'an unresolved multisample clear leaves the resolved sampling image current');
  assert.equal(calls.submissions.length, submissions);
  owner.render(entry, frame => assert.ok(frame.resolveTarget));
  bindings.get(target.texture); assert.equal(entry.copies, copies + 1);
  owner.dispose();
});
