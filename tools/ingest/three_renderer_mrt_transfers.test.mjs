import test from 'node:test';
import assert from 'node:assert/strict';
import {readGpuTargetPixels} from './gpu_target_readback.mjs';
import {captureTargetColorCopy} from './three_target_texture_copy.mjs';
import {submitTextureCopy} from './three_texture_copy_lifetime.mjs';
import {targetDevice} from './fixtures/target_residency_fixture.mjs';
import {withThreeNativeCapture} from './three_node_shadows.mjs';
import {fixture, target, payload, formats, T, deferred, flush, bytes} from './fixtures/mrt_renderer_transfer_fixture.mjs';

for (const format of formats) for (const gl of [false, true])
  test(`${format}/${gl ? 'bottom-left' : 'top-left'}: explicit MRT write, cross-index copy and read use the selected precision`, async () => {
    const f = fixture({gl}), r = f.renderer;
    const source = target(['r32float', format]), destination = target(['rgba8unorm', 'r32float', format]);
    const input = payload(format), expected = bytes(input).slice();
    const writing = {colorIndex: 1}, copying = {sourceColorIndex: 1, colorIndex: 2}, reading = {colorIndex: 2};
    const write = r.writeRenderTargetPixelsAsync(source, input, writing);
    const copy = r.copyRenderTargetPixelsAsync(source, destination, copying);
    const read = r.readRenderTargetMipPixelsAsync(destination, 0, reading);
    writing.colorIndex = copying.colorIndex = reading.colorIndex = copying.sourceColorIndex = 0;
    input.fill(0);
    // The upload snapshot and the packed read result both stay charged.
    assert.equal(f.controller.allocatedBytes, 2 * expected.length); assert.equal(f.controller.pendingRequests, 3);
    assert.equal(f.calls.textures.length, 0); f.ready();
    assert.deepEqual(bytes(await read), expected); await Promise.all([write, copy]);
    assert.deepEqual(f.events, ['upload', 'copy', 'read']);
    assert.equal(f.copies[0].source.texture.format, format); assert.equal(f.copies[0].destination.texture.format, format);
    assert.ok((await r.readRenderTargetMipPixelsAsync(destination)).every(value => value === 0));
    assert.ok((await r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 1})).every(value => value === 0));
    assert.equal(f.owner.size, 2); f.close();
  });

for (const gl of [false, true]) test(`texture-shaped secondary copies capture object identities and cropped regions (${gl})`, async () => {
  const f = fixture({gl}), r = f.renderer, source = target(['r32float', 'rgba8unorm']), destination = target(['rgba16float', 'rgba8unorm']);
  const input = payload('rgba8unorm'), upload = r.writeRenderTargetPixelsAsync(source, input, {colorIndex: 1});
  const region = {min: {x: 1, y: 0}, max: {x: 3, y: 2}}, position = {x: 0, y: 1};
  const copy = r.copyTextureToTextureAsync(source.textures[1], destination.textures[1], region, position);
  region.min.x = 100; region.max.y = 100; position.y = 100;
  f.ready(); await Promise.all([upload, copy]);
  const expected = await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1, x: 1, y: 0, width: 2, height: 2});
  const actual = await r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 1, x: 0, y: 1, width: 2, height: 2});
  assert.deepEqual(actual, expected); assert.equal(f.copies[0].source.texture.format, 'rgba8unorm');
  assert.equal(f.copies[0].source.origin.y, gl ? 1 : 0); assert.equal(f.copies[0].destination.origin.y, gl ? 0 : 1);
  const entry = f.owner.capture(destination), captured = f.owner.captureNativeTexture(destination.textures[1]);
  f.owner.withNativeTexture(captured, native => assert.equal(native, f.copies[0].destination.texture));
  assert.equal(entry.sample, null, 'native texture consumers reuse the transferred attachment');
  f.close();
});

test('void and delegated texture copies share the owner, and incompatible secondary formats reject synchronously', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(), destination = target(['rgba8unorm', 'r32float', 'rgba16float']);
  const data = payload('rgba16float'); await r.writeRenderTargetPixelsAsync(source, data, {colorIndex: 1});
  assert.equal(r.copyTextureToTexture(source.textures[1], destination.textures[2]), undefined);
  await f.controller.whenIdle();
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 2})), bytes(data));
  await f.controller.copyTexture(source.textures[1], destination.textures[2]);
  assert.equal(f.copies.length, 2);
  assert.throws(() => r.copyTextureToTexture(source.textures[1], destination.textures[1]), {code: 'GPU_TRANSFER_FORMAT'});
  assert.throws(() => r.copyTextureToTexture(source.textures[1], source.textures[2]), {code: 'GPU_TRANSFER_FORMAT'});
  assert.throws(() => r.copyTextureToTexture(source.textures[1], destination.textures[2], null, null, 0, 1), {code: 'GPU_TRANSFER_REGION'});
  const impostor = Object.assign(new T.Texture(), {isRenderTargetTexture: true, renderTarget: source});
  assert.throws(() => r.copyTextureToTexture(impostor, destination.textures[2]), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(f.controller.pendingRequests, 0); f.close();
});

test('source owner readback sessions forward selected attachment metadata and native borrows', async () => {
  const f = fixture({initialized: true}), source = target(), entry = f.owner.capture(source), data = payload('rgba16float');
  f.owner.writePixels(entry, data, {colorIndex: 1});
  const result = await readGpuTargetPixels(entry.session, {colorIndex: 1});
  assert.deepEqual(bytes(result), bytes(data)); assert.ok(result instanceof Uint16Array);
  assert.deepEqual(entry.session.diagnostics.target.colorFormats, ['rgba8unorm', 'rgba16float', 'r32float']);
  await assert.rejects(readGpuTargetPixels(entry.session, {colorIndex: 3}), {code: 'GPU_READBACK_ATTACHMENT'}); f.close();
});

test('queued public MRT transfers retain both physical color histories across a source pass swap', async () => {
  const f = fixture(), r = f.renderer;
  const source = target(['rgba8unorm', 'rgba16float']), destination = target(['rgba8unorm', 'r32float', 'rgba16float']);
  const current = source.textures[1], previous = Object.assign(new T.Texture(), {
    isRenderTargetTexture: true, renderTarget: source, type: current.type, format: current.format,
    colorSpace: current.colorSpace, minFilter: current.minFilter, magFilter: current.magFilter,
  });
  // The fixture controls source descriptors, as in the other controller tests.
  // These are the exact identity changes made by the pinned PassNode toggle;
  // actual PassNode construction and shader updates have separate integration.
  const pass = {renderTarget: source, _textures: {output: source.texture, history: current},
    _previousTextures: {history: previous}};
  f.owner.registerNativePass(pass);
  const a = payload('rgba16float', 12, 17), b = payload('rgba16float', 12, 43);
  const expectedA = bytes(a).slice(), expectedB = bytes(b).slice();
  const writeA = r.writeRenderTargetPixelsAsync(source, a, {colorIndex: 1});
  const readA = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  source.textures[1] = previous; pass._textures.history = previous; pass._previousTextures.history = current;
  f.owner.registerNativePass(pass);
  const writeB = r.writeRenderTargetPixelsAsync(source, b, {colorIndex: 1});
  const readB = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  const copyB = r.copyRenderTargetPixelsAsync(source, destination, {sourceColorIndex: 1, colorIndex: 2});
  const copied = r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 2});
  a.fill(0); b.fill(0);
  assert.equal(f.calls.textures.length, 0, 'acceptance does not allocate or overwrite either history');
  f.ready();
  await Promise.all([writeA, writeB, copyB]);
  assert.deepEqual(bytes(await readA), expectedA); assert.deepEqual(bytes(await readB), expectedB);
  assert.deepEqual(bytes(await copied), expectedB);
  assert.notEqual(f.uploads[0].destination.texture, f.uploads[1].destination.texture);
  assert.equal(f.copies[0].source.texture, f.uploads[1].destination.texture);
  assert.equal(f.copies[0].destination.texture.format, 'rgba16float');
  const producer = deferred(), output = new Uint16Array(48).fill(65535);
  f.owner.capture(source).storage.withColorDestination(texture => {
    assert.equal(texture, f.uploads[1].destination.texture, 'external producers use the captured secondary history');
    const encoder = f.device.createCommandEncoder(), origin = {x: 0, y: 0, z: 0};
    encoder.copyTextureToTexture({texture: f.copies[0].destination.texture, origin, mipLevel: 0},
      {texture, origin, mipLevel: 0}, {width: 4, height: 3, depthOrArrayLayers: 1});
    f.device.queue.submit([encoder.finish()]);
  }, {colorIndex: 1, validation: producer.promise});
  let settled = false;
  const validatedRead = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1, output});
  validatedRead.then(() => { settled = true; }, () => { settled = true; });
  await flush();
  assert.equal(settled, false); assert.ok(output.every(value => value === 65535));
  producer.resolve(); assert.equal(await validatedRead, output); assert.deepEqual(bytes(output), expectedB);
  assert.ok((await r.readRenderTargetMipPixelsAsync(source)).every(value => value === 0), 'primary attachment stays independent');
  assert.deepEqual(f.events.slice(0, 6), ['upload', 'read', 'upload', 'read', 'copy', 'read']);
  f.close();
});

test('queued upload, MRT draw, selected copy/read and later overwrite keep distinct submission histories', async () => {
  const f = fixture(), r = f.renderer, source = target(), destination = target();
  const original = payload('rgba16float', 12, 19), rendered = payload('rgba16float', 12, 37), later = payload('rgba16float', 12, 57);
  const write = r.writeRenderTargetPixelsAsync(source, original, {colorIndex: 1});
  const draw = f.draw(source, frame => {
    assert.deepEqual(frame.colorViews[1].texture.planes[0][0], bytes(original));
    frame.colorViews[1].texture.planes[0][0].set(bytes(rendered));
  });
  const copy = r.copyRenderTargetPixelsAsync(source, destination, {sourceColorIndex: 1, colorIndex: 1});
  f.controls.mapping = deferred();
  const read = r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 1});
  const after = r.writeRenderTargetPixelsAsync(destination, later, {colorIndex: 1});
  f.ready(); await Promise.all([write, draw, copy, after]);
  assert.deepEqual(f.events, ['upload', 'draw', 'copy', 'read', 'upload']);
  let mapped = false; read.then(() => { mapped = true; }); await flush(); assert.equal(mapped, false);
  f.controls.mapping.resolve(); assert.deepEqual(bytes(await read), bytes(rendered));
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 1})), bytes(later)); f.close();
});

test('deferred preparation snapshots padded float bytes, selection and orientation before caller storage is detached', async () => {
  const f = fixture({initialized: true}), r = f.renderer, destination = target(); r._preparing = true;
  const raw = new Uint8Array(128).fill(211), values = new Uint32Array(raw.buffer);
  values[4] = 0x7fc00042; values[5] = 0x80000000; values[8] = 0x7f800000; values[9] = 1;
  const expected = new Uint8Array([...raw.subarray(16, 24), ...raw.subarray(32, 40)]);
  const input = new Float32Array(raw.buffer, 8), options = {colorIndex: 2, x: 1, y: 0, width: 2, height: 2, offset: 8, bytesPerRow: 16, flipY: true};
  const write = r.writeRenderTargetPixelsAsync(destination, input, options);
  options.colorIndex = 1; options.width = 99; r._bottomLeftOrigin = true;
  structuredClone(raw.buffer, {transfer: [raw.buffer]});
  assert.equal(f.controller.allocatedBytes, 16); assert.equal(f.calls.textures.length, 0);
  r._preparing = null; f.drain(); await write;
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(destination, 0,
    {colorIndex: 2, x: 1, y: 0, width: 2, height: 2, flipY: true})), expected);
  assert.equal(f.uploads[0].layout.bytesPerRow, 8); f.close();
});

test('initialized selected transfers submit synchronously while fences and mapping remain pending', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(), data = payload('rgba16float');
  f.controls.completion = deferred(); f.controls.mapping = deferred();
  const write = r.writeRenderTargetPixelsAsync(source, data, {colorIndex: 1});
  assert.equal(f.uploads.length, 1);
  const read = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1}); assert.equal(f.reads.length, 1);
  const next = r.writeRenderTargetPixelsAsync(source, new Uint16Array(48), {colorIndex: 1}); assert.equal(f.uploads.length, 2);
  let complete = false; write.then(() => { complete = true; }); await flush(); assert.equal(complete, false);
  f.controls.completion.resolve(); await Promise.all([write, next]);
  f.controls.mapping.resolve(); assert.deepEqual(bytes(await read), bytes(data)); f.close();
});

for (const colorIndex of [0, 1, 2]) test(`nested writes protect exactly sampled attachment ${colorIndex}`, async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(), destination = target(), denied = [];
  const format = ['rgba8unorm', 'rgba16float', 'r32float'][colorIndex], sibling = (colorIndex + 1) % 3;
  let independent;
  withThreeNativeCapture(r, record => {
    record(destination.textures[colorIndex]);
    denied.push(assert.rejects(r.writeRenderTargetPixelsAsync(destination, payload(format), {colorIndex}), {code: 'THREE_NODE_PROGRAM_SHADOW'}));
    denied.push(assert.rejects(r.copyRenderTargetPixelsAsync(source, destination, {sourceColorIndex: colorIndex, colorIndex}), {code: 'THREE_NODE_PROGRAM_SHADOW'}));
    assert.throws(() => r.copyTextureToTexture(source.textures[colorIndex], destination.textures[colorIndex]), {code: 'THREE_NODE_PROGRAM_SHADOW'});
    assert.equal(f.calls.textures.length, 0); assert.equal(f.controller.pendingRequests, 0);
    independent = r.writeRenderTargetPixelsAsync(destination, payload(['rgba8unorm', 'rgba16float', 'r32float'][sibling]), {colorIndex: sibling});
  });
  await Promise.all([...denied, independent]);
  assert.equal(f.uploads.length, 1); assert.equal(f.copies.length, 0); f.close();
});

test('invalid attachment selectors and accessor options fail before queueing or native storage', async () => {
  const f = fixture(), r = f.renderer, source = target(), destination = target();
  for (const colorIndex of [-1, 3, 1.5, NaN, Infinity, null, '1', true]) {
    await assert.rejects(r.writeRenderTargetPixelsAsync(source, new Uint8Array(0), {colorIndex, width: 0}), {code: 'GPU_TRANSFER_ATTACHMENT'});
    await assert.rejects(r.copyRenderTargetPixelsAsync(source, destination, {colorIndex, width: 0}), {code: 'GPU_TRANSFER_ATTACHMENT'});
    await assert.rejects(r.copyRenderTargetPixelsAsync(source, destination, {sourceColorIndex: colorIndex, width: 0}), {code: 'GPU_TRANSFER_ATTACHMENT'});
    await assert.rejects(r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex, width: 0}), {code: 'F3D_RENDERER_ATTACHMENT'});
  }
  const invalid = Object.defineProperty({}, 'colorIndex', {get() { assert.fail('accessor must not execute'); }});
  await assert.rejects(r.writeRenderTargetPixelsAsync(source, payload('rgba16float'), invalid), {code: 'F3D_RENDERER_OPTIONS'});
  await assert.rejects(r.readRenderTargetMipPixelsAsync(source, 0, invalid), {code: 'F3D_RENDERER_OPTIONS'});
  await assert.rejects(r.readRenderTargetDepthPixelsAsync(source, {colorIndex: 1}), {code: 'F3D_RENDERER_OPTIONS'});
  assert.equal(f.controller.pendingRequests, 0); assert.equal(r._pending.length, 0); assert.equal(f.calls.textures.length, 0); f.close();
});

for (const edit of ['replace', 'reorder', 'format', 'dispose-secondary', 'resize'])
  test(`${edit}: captured secondary requests reject instead of retargeting later source state`, async () => {
    const f = fixture(), r = f.renderer, source = target(['rgba8unorm', 'rgba16float', 'rgba16float']);
    const pending = r.writeRenderTargetPixelsAsync(source, payload('rgba16float'), {colorIndex: 1});
    const read = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
    const refused = [assert.rejects(pending, {code: 'THREE_TARGET_STALE'}), assert.rejects(read, {code: 'THREE_TARGET_STALE'})];
    if (edit === 'replace') source.textures[1] = target(['rgba16float']).texture, source.textures[1].renderTarget = source;
    if (edit === 'reorder') [source.textures[1], source.textures[2]] = [source.textures[2], source.textures[1]];
    if (edit === 'format') source.textures[1].type = T.UnsignedByteType;
    if (edit === 'dispose-secondary') source.textures[1].dispose();
    if (edit === 'resize') source.setSize(8, 6);
    f.ready(); await Promise.all(refused); assert.equal(f.uploads.length, 0); assert.equal(f.reads.length, 0); f.close();
  });

test('automatic source resize retains a queued transfer generation through readback publication', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(), entry = f.owner.capture(source);
  const input = payload('rgba16float');
  await r.writeRenderTargetPixelsAsync(source, input, {colorIndex: 1});
  r._preparing = true; const pending = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  f.owner.withNativePassResize(source, 8, 6, () => source.setSize(8, 6));
  await flush(); assert.equal(entry.alive, true, 'the queued read owns its generation without an external lease');
  const next = f.owner.capture(source); assert.notEqual(entry, next); f.owner.ensure(next);
  assert.equal(next.storage.width, 8); assert.equal(entry.storage.width, 4);
  r._preparing = null; f.drain(); assert.deepEqual(bytes(await pending), bytes(input));
  await f.owner.whenIdle(); assert.equal(entry.alive, false); assert.equal(entry.references, 0); f.close();
});

test('request and upload-byte budgets remain shared across primary and secondary attachments', async () => {
  const f = fixture({maxBytes: 144, maxRequests: 2}), r = f.renderer, source = target();
  const first = r.writeRenderTargetPixelsAsync(source, payload('rgba16float'), {colorIndex: 1});
  await assert.rejects(r.writeRenderTargetPixelsAsync(source, payload('rgba16float'), {colorIndex: 1}), {code: 'F3D_RENDERER_LIMIT'});
  const second = r.writeRenderTargetPixelsAsync(source, payload('r32float'), {colorIndex: 2});
  await assert.rejects(r.readRenderTargetMipPixelsAsync(source), {code: 'F3D_RENDERER_LIMIT'});
  assert.equal(f.controller.allocatedBytes, 144); assert.equal(f.calls.textures.length, 0);
  f.ready(); await Promise.all([first, second]); assert.equal(f.controller.allocatedBytes, 0);
  await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2}); f.close();
});

test('source owner storage budget jointly preflights both MRT endpoints and remains retryable', async () => {
  // Each target uses (4 + 8 + 4 + private-depth4)*12 = 240 bytes.
  const f = fixture({initialized: true, ownerBytes: 479}), r = f.renderer, a = target(), b = target();
  await assert.rejects(r.copyRenderTargetPixelsAsync(a, b, {sourceColorIndex: 1, colorIndex: 1}), {code: 'THREE_TARGET_BUDGET'});
  assert.equal(f.calls.textures.length, 0); assert.equal(f.owner.allocatedBytes, 0);
  await r.writeRenderTargetPixelsAsync(b, payload('rgba16float'), {colorIndex: 1});
  assert.equal(f.owner.allocatedBytes, 240); f.close();
});

test('shared staging budget covers mixed-format attachment reads; cancellation leaves caller output untouched', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(), abort = new AbortController(), output = new Uint16Array(48).fill(91);
  f.controls.mapping = deferred();
  // Three padded rows plus the private result retained until publication.
  const budget = 3 * 256 + output.byteLength;
  await assert.rejects(r.readRenderTargetMipPixelsAsync(source, 0,
    {colorIndex: 1, output, maxInFlightBytes: budget - 1}), {code: 'GPU_READBACK_BUDGET'});
  const pending = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1, output, signal: abort.signal, maxInFlightBytes: budget});
  const cancelled = assert.rejects(pending, /cancel MRT/);
  await assert.rejects(r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2}), {code: 'GPU_READBACK_BUDGET'});
  abort.abort(Error('cancel MRT')); await cancelled; await flush();
  assert.ok(output.every(value => value === 91)); assert.equal(f.calls.buffers[0].destroyed, 1);
  f.controls.mapping.resolve(); await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2}); f.close();
});

for (const stage of ['queued', 'mapping']) for (const reason of ['caller', 'renderer', 'texture'])
  test(`${reason} cancellation during ${stage} rejects selected read and releases its request`, async () => {
    const f = fixture({initialized: stage === 'mapping'}), r = f.renderer, source = target(), abort = new AbortController(), output = new Float32Array(12).fill(23);
    f.controls.mapping = deferred();
    const pending = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2, output, signal: abort.signal});
    const error = reason === 'caller' ? Error('caller stopped') : null;
    const refused = assert.rejects(pending, reason === 'caller' ? e => e === error : {code: reason === 'renderer' ? 'F3D_RENDERER_DISPOSED' : 'THREE_TARGET_STALE'});
    if (reason === 'caller') abort.abort(error); else if (reason === 'renderer') r.dispose(); else source.textures[2].dispose();
    await refused; await flush(); assert.ok(output.every(value => value === 23));
    assert.equal(f.controller.pendingRequests, 0);
    if (stage === 'queued' && reason !== 'renderer') f.ready();
    f.controls.mapping.resolve(); await flush();
    assert.ok(f.calls.buffers.every(buffer => buffer.destroyed === 1)); f.close();
  });

test('selected uploads and copies dirty only the primary sampling replica when attachment zero changes', async () => {
  const f = fixture({initialized: true}), r = f.renderer, a = target(), b = target();
  const from = f.owner.capture(a), to = f.owner.capture(b); f.owner.ensure(from); f.owner.ensure(to);
  to.dirty = to.depthDirty = false;
  await r.writeRenderTargetPixelsAsync(b, payload('rgba16float'), {colorIndex: 1});
  assert.equal(to.dirty, false); assert.equal(to.depthDirty, false);
  await r.copyRenderTargetPixelsAsync(a, b, {sourceColorIndex: 2, colorIndex: 2});
  assert.equal(to.dirty, false); assert.equal(to.depthDirty, false);
  await r.copyRenderTargetPixelsAsync(a, b); assert.equal(to.dirty, true); assert.equal(to.depthDirty, false);
  to.dirty = false; await r.writeRenderTargetPixelsAsync(b, payload('rgba8unorm')); assert.equal(to.dirty, true); f.close();
});

test('selected MSAA input reads and texture copies observe the resolved image', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(['rgba8unorm', 'rgba16float'], {samples: 4}), destination = target();
  const data = payload('rgba16float'); let resolved;
  f.owner.render(f.owner.capture(source), frame => {
    resolved = frame.resolveTargets[1].texture; resolved.planes[0][0].set(bytes(data));
    frame.colorViews[1].texture.planes[0][0].fill(255);
  });
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1})), bytes(data));
  await r.copyTextureToTextureAsync(source.textures[1], destination.textures[1]);
  assert.equal(f.copies[0].source.texture, resolved);
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 1})), bytes(data)); f.close();
});

test('source validation errors propagate through the selected copy and fire-and-forget wrapper', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(), destination = target();
  await Promise.all([r.initRenderTargetAsync(source), r.initRenderTargetAsync(destination)]);
  f.controls.scopeError = {message: 'MRT source upload invalid'};
  const write = r.writeRenderTargetPixelsAsync(source, payload('rgba16float'), {colorIndex: 1});
  const rejected = assert.rejects(write, /MRT source upload invalid/);
  r.copyTextureToTexture(source.textures[1], destination.textures[1]);
  await rejected; await flush(); assert.match(r._deferredError.message, /MRT source upload invalid/);
  await assert.rejects(r.readRenderTargetMipPixelsAsync(destination, 0, {colorIndex: 1}), /MRT source upload invalid/); f.close();
});

test('queued MRT mip reads retain independent attachment levels, precision and mip-local extents', async () => {
  const f = fixture(), r = f.renderer;
  const source = target(['rgba8unorm', 'r32float', 'rgba16float'], {width: 13, height: 9});
  source.textures[1].mipmaps = Array.from({length: 3}, () => ({}));
  source.textures[2].mipmaps = Array.from({length: 4}, () => ({}));
  const a = payload('r32float', 6), b = payload('rgba16float', 1);
  const expectedA = bytes(a).slice(), expectedB = bytes(b).slice();
  const writeA = r.writeRenderTargetPixelsAsync(source, a, {colorIndex: 1, destinationMipLevel: 2});
  const writeB = r.writeRenderTargetPixelsAsync(source, b, {colorIndex: 2, destinationMipLevel: 3});
  const optionsA = {colorIndex: 1}, optionsB = {colorIndex: 2};
  let levelA = 2, levelB = 3;
  const readA = r.readRenderTargetMipPixelsAsync(source, levelA, optionsA);
  const readB = r.readRenderTargetMipPixelsAsync(source, levelB, optionsB);
  optionsA.colorIndex = optionsB.colorIndex = 0; levelA = levelB = 0;
  a.fill(0); b.fill(0);
  const entry = f.owner.capture(source);
  assert.deepEqual(entry.shape.colorMipLevelCounts, [1, 3, 4]);
  assert.equal(entry.references, 4); assert.equal(f.controller.pendingRequests, 4);
  assert.equal(f.controller.allocatedBytes, 64); assert.equal(f.calls.textures.length, 0);
  f.ready();
  const [actualA, actualB] = await Promise.all([readA, readB]);
  await Promise.all([writeA, writeB]);
  assert.ok(actualA instanceof Float32Array); assert.ok(actualB instanceof Uint16Array);
  assert.deepEqual(bytes(actualA), expectedA); assert.deepEqual(bytes(actualB), expectedB);
  assert.deepEqual(f.reads.map(read => [read.source.texture.format, read.source.mipLevel,
    read.size.width, read.size.height, read.source.origin.x, read.source.origin.y]),
  [['r32float', 2, 3, 2, 0, 0], ['rgba16float', 3, 1, 1, 0, 0]]);
  assert.equal(entry.references, 0); assert.equal(f.controller.pendingRequests, 0);
  assert.equal(f.controller.allocatedBytes, 0); f.close();
});

test('shorter MRT mip chains reject before retention and native allocation, including empty reads', async () => {
  const f = fixture({initialized: true}), r = f.renderer;
  const source = target(['rgba8unorm', 'r32float'], {width: 8, height: 4});
  source.texture.mipmaps = Array.from({length: 4}, () => ({}));
  const entry = f.owner.capture(source);
  assert.deepEqual(entry.shape.colorMipLevelCounts, [4, 1]);
  for (const level of [1, 3]) {
    await assert.rejects(r.readRenderTargetMipPixelsAsync(source, level, {colorIndex: 1}),
      {code: 'F3D_RENDERER_REGION'});
    await assert.rejects(r.readRenderTargetMipPixelsAsync(source, level, {colorIndex: 1, width: 0, height: 0}),
      {code: 'F3D_RENDERER_REGION'});
  }
  assert.equal(entry.references, 0); assert.equal(f.controller.pendingRequests, 0);
  assert.equal(f.controller.allocatedBytes, 0); assert.equal(r._pending.length, 0);
  assert.equal(f.calls.textures.length, 0); assert.equal(f.calls.buffers.length, 0);
  assert.equal(f.reads.length, 0); f.close();
});

test('legacy single-color mip metadata and depth admission remain independent of color pyramids', async () => {
  const f = fixture({initialized: true}), r = f.renderer;
  const source = target(['rgba16float'], {width: 8, height: 4});
  source.texture.mipmaps = Array.from({length: 4}, () => ({}));
  const entry = f.owner.capture(source);
  // Legacy controller owners expose the primary count without an MRT vector.
  delete entry.shape.colorMipLevelCounts;
  await assert.rejects(r.readRenderTargetDepthPixelsAsync(source, {mipLevel: 1}),
    {code: 'F3D_RENDERER_OPTIONS'});
  await assert.rejects(r.readRenderTargetDepthPixelsAsync(source),
    {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(entry.references, 0); assert.equal(f.calls.textures.length, 0);
  const input = payload('rgba16float', 2), expected = bytes(input).slice();
  await r.writeRenderTargetPixelsAsync(source, input, {destinationMipLevel: 2});
  const actual = await r.readRenderTargetMipPixelsAsync(source, 2);
  assert.deepEqual(bytes(actual), expected);
  assert.equal(f.reads[0].source.mipLevel, 2);
  assert.deepEqual([f.reads[0].size.width, f.reads[0].size.height], [2, 1]);
  assert.equal(entry.references, 0); assert.equal(f.controller.pendingRequests, 0); f.close();
});

for (const format of formats) for (const gl of [false, true])
  test(`same MRT ${format}/${gl}: selected copies preserve FIFO bytes and fit one allocation`, async () => {
    const pixelBytes = payload(format, 1).byteLength;
    const f = fixture({gl, ownerBytes: 12 * (pixelBytes * 3 + 4)}), r = f.renderer;
    const source = target([format, format, format]), input = payload(format), later = payload(format, 12, 53);
    for (const texture of source.textures) texture.mipmaps = [];
    const initial = bytes(input).slice(), final = bytes(later).slice(), expected = new Uint8Array(input.byteLength);
    for (let y = 0; y < 2; y++) expected.set(initial.subarray((y * 4 + 1) * pixelBytes,
      (y * 4 + 3) * pixelBytes), (y + 1) * 4 * pixelBytes);
    const options = {sourceColorIndex: 1, colorIndex: 2, sourceX: 1, sourceY: 0, x: 0, y: 1, width: 2, height: 2};
    const write = r.writeRenderTargetPixelsAsync(source, input, {colorIndex: 1});
    const copy = r.copyRenderTargetPixelsAsync(source, source, options);
    const read = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2});
    const overwrite = r.writeRenderTargetPixelsAsync(source, later, {colorIndex: 2});
    options.sourceColorIndex = options.colorIndex = 0; options.width = 99; input.fill(0); later.fill(0);
    const entry = f.owner.capture(source);
    assert.equal(entry.references, 4); assert.equal(f.controller.pendingRequests, 4);
    assert.equal(f.calls.textures.length, 0);
    f.ready(); await Promise.all([write, copy, overwrite]);
    assert.deepEqual(bytes(await read), expected);
    assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1})), initial);
    assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2})), final);
    assert.ok((await r.readRenderTargetMipPixelsAsync(source)).every(value => value === 0));
    assert.notEqual(f.copies[0].source.texture, f.copies[0].destination.texture);
    assert.equal(f.copies[0].source.origin.y, gl ? 1 : 0);
    assert.equal(f.copies[0].destination.origin.y, gl ? 0 : 1);
    assert.deepEqual(f.events.slice(0, 4), ['upload', 'copy', 'read', 'upload']);
    assert.equal(f.owner.allocatedBytes, entry.shape.bytes); assert.equal(entry.references, 0);
    assert.equal(f.controller.allocatedBytes, 0); f.close();
  });

test('same-target texture-shaped copies preserve copy-compatible sRGB bytes', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(['rgba8unorm', 'rgba8unorm-srgb']);
  const input = payload('rgba8unorm'); await r.writeRenderTargetPixelsAsync(source, input);
  await r.copyTextureToTextureAsync(source.texture, source.textures[1]);
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1})), bytes(input));
  assert.equal(f.copies[0].source.texture.format, 'rgba8unorm');
  assert.equal(f.copies[0].destination.texture.format, 'rgba8unorm-srgb'); f.close();
});

test('source-shaped same-owner copies capture independent authored mip rectangles', async () => {
  const f = fixture({initialized: true}), r = f.renderer; r._device = f.device;
  const source = target(['rgba8unorm', 'rgba16float', 'rgba16float'], {width: 13, height: 9});
  source.textures[1].mipmaps = Array.from({length: 3}, () => ({}));
  source.textures[2].mipmaps = Array.from({length: 4}, () => ({}));
  const input = payload('rgba16float', 24), before = payload('rgba16float', 6, 31), expected = bytes(before).slice();
  await r.writeRenderTargetPixelsAsync(source, input, {colorIndex: 1, destinationMipLevel: 1});
  await r.writeRenderTargetPixelsAsync(source, before, {colorIndex: 2, destinationMipLevel: 2});
  expected.set(bytes(input).subarray(7 * 8, 9 * 8), 4 * 8);
  const region = {isBox2: true, min: {x: 1, y: 1}, max: {x: 3, y: 2}}, position = {isVector2: true, x: 1, y: 1};
  r._preparing = true;
  const request = captureTargetColorCopy(r, source.textures[1], source.textures[2], region, position, 1, 2);
  submitTextureCopy(r, request, error => { r._deferredError = error; });
  const read = r.readRenderTargetMipPixelsAsync(source, 2, {colorIndex: 2});
  region.min.x = position.x = 99; region.max.y = 99;
  r._preparing = null; f.drain();
  assert.deepEqual(bytes(await read), expected); await f.owner.whenIdle();
  assert.deepEqual([f.copies[0].source.mipLevel, f.copies[0].destination.mipLevel], [1, 2]);
  assert.deepEqual(f.copies[0].size, {width: 2, height: 1, depthOrArrayLayers: 1});
  assert.deepEqual(bytes(await r.readRenderTargetMipPixelsAsync(source, 1, {colorIndex: 1})), bytes(input));
  assert.ok((await r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 2})).every(value => value === 0));
  assert.equal(r._deferredError, null); f.close();
});

test('same-owner source copies retain current and previous physical color slots without validation cycles', async () => {
  const f = fixture({initialized: true}), r = f.renderer; r._device = f.device;
  const source = target(['rgba16float', 'rgba16float']), current = source.textures.slice();
  const previous = current.map(texture => Object.assign(new T.Texture(), {
    isRenderTargetTexture: true, renderTarget: source, type: texture.type, format: texture.format,
    colorSpace: texture.colorSpace, minFilter: texture.minFilter, magFilter: texture.magFilter,
  }));
  const pass = {renderTarget: source, _textures: {a: current[0], b: current[1]},
    _previousTextures: {a: previous[0], b: previous[1]}};
  f.owner.registerNativePass(pass);
  const first = payload('rgba16float', 12, 17), second = payload('rgba16float', 12, 43);
  await r.writeRenderTargetPixelsAsync(source, first);
  const entry = f.owner.capture(source); r._preparing = true;
  submitTextureCopy(r, captureTargetColorCopy(r, current[0], current[1]), error => { r._deferredError = error; });
  const oldRead = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  source.textures = previous.slice(); pass._textures = {a: previous[0], b: previous[1]};
  pass._previousTextures = {a: current[0], b: current[1]}; f.owner.registerNativePass(pass);
  const write = r.writeRenderTargetPixelsAsync(source, second);
  submitTextureCopy(r, captureTargetColorCopy(r, previous[0], previous[1]), error => { r._deferredError = error; });
  const newRead = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  submitTextureCopy(r, captureTargetColorCopy(r, current[0], previous[1]), error => { r._deferredError = error; });
  const previousRead = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  r._preparing = null; f.drain(); await write;
  assert.deepEqual(bytes(await oldRead), bytes(first)); assert.deepEqual(bytes(await newRead), bytes(second));
  assert.deepEqual(bytes(await previousRead), bytes(first)); await f.owner.whenIdle();
  assert.equal(f.copies[0].source.texture, f.copies[2].source.texture);
  assert.equal(f.copies[1].destination.texture, f.copies[2].destination.texture);
  assert.notEqual(f.copies[0].source.texture, f.copies[1].source.texture);
  assert.notEqual(f.copies[0].destination.texture, f.copies[1].destination.texture);
  const storage = entry.historyGroup.storage, a = storage.selectColorSlots([0, 0]), b = storage.selectColorSlots([0, 1]);
  assert.throws(() => b.copyFrom(a), {code: 'GPU_TARGET_FEEDBACK'});
  assert.equal(f.copies.length, 3); assert.equal(entry.references, 0);
  assert.ok([...entry.historyGroup.entries].every(member => member.references === 0 && !member.busy));
  assert.equal(entry.historyGroup.busy, false); assert.equal(r._deferredError, null); f.close();
});

test('same-owner source copies keep a queued generation alive across automatic resize', async () => {
  const f = fixture({initialized: true}), r = f.renderer; r._device = f.device;
  const source = target(['r32float', 'r32float']), input = payload('r32float');
  await r.writeRenderTargetPixelsAsync(source, input); const entry = f.owner.capture(source);
  r._preparing = true;
  submitTextureCopy(r, captureTargetColorCopy(r, source.texture, source.textures[1]), error => { r._deferredError = error; });
  const read = r.readRenderTargetMipPixelsAsync(source, 0, {colorIndex: 1});
  assert.equal(entry.references, 2);
  f.owner.withNativePassResize(source, 8, 6, () => source.setSize(8, 6));
  const replacement = f.owner.capture(source); f.owner.ensure(replacement);
  assert.notEqual(entry, replacement); assert.equal(entry.alive, true);
  r._preparing = null; f.drain();
  assert.deepEqual(bytes(await read), bytes(input)); await f.owner.whenIdle();
  assert.equal(f.copies[0].source.texture.width, 4); assert.equal(f.copies[0].destination.texture.width, 4);
  assert.equal(replacement.storage.width, 8); assert.equal(entry.alive, false);
  assert.equal(entry.references, 0); assert.equal(r._deferredError, null); f.close();
});

test('same-image feedback and invalid selected copies reject before retaining or allocating', async () => {
  const f = fixture({initialized: true}), r = f.renderer; r._device = f.device;
  const source = target(['rgba16float', 'rgba16float']), entry = f.owner.capture(source);
  await assert.rejects(r.copyRenderTargetPixelsAsync(source, source), {code: 'F3D_RENDERER_TRANSFER'});
  await assert.rejects(r.copyTextureToTextureAsync(source.texture, source.texture), {code: 'F3D_RENDERER_TRANSFER'});
  assert.throws(() => captureTargetColorCopy(r, source.texture, source.texture), {code: 'THREE_STORAGE_COPY_FEEDBACK'});
  await assert.rejects(r.copyRenderTargetPixelsAsync(source, source, {colorIndex: 2}), {code: 'GPU_TRANSFER_ATTACHMENT'});
  await assert.rejects(r.copyRenderTargetPixelsAsync(source, source, {colorIndex: 1, destinationMipLevel: 1}), {code: 'GPU_TRANSFER_REGION'});
  assert.throws(() => f.owner.copyColor(entry, entry), {code: 'THREE_TARGET_FEEDBACK'});
  assert.throws(() => f.owner.copyColor(entry, entry, {colorIndex: 1}, {generateMipmaps: 1}), {code: 'THREE_TARGET_MIP'});
  assert.equal(entry.references, 0); assert.equal(f.controller.pendingRequests, 0);
  assert.equal(f.calls.textures.length, 0); assert.equal(f.copies.length, 0); f.close();
});

test('cancelling a queued same-owner copy releases its single generation lease', async () => {
  const f = fixture(), r = f.renderer, source = target(['rgba16float', 'rgba16float']);
  const copy = r.copyRenderTargetPixelsAsync(source, source, {colorIndex: 1});
  const refused = assert.rejects(copy, {code: 'THREE_TARGET_STALE'}), entry = f.owner.capture(source);
  assert.equal(entry.references, 1); source.textures[1].dispose(); await refused;
  assert.equal(entry.references, 0); assert.equal(f.controller.pendingRequests, 0);
  f.ready(); assert.equal(f.calls.textures.length, 0); assert.equal(f.copies.length, 0); f.close();
});

test('same-owner copies propagate native validation failures after synchronous submission', async () => {
  const f = fixture({initialized: true}), r = f.renderer, source = target(['rgba16float', 'rgba16float']);
  await r.initRenderTargetAsync(source);
  f.controls.scopeError = {message: 'same-owner copy invalid'};
  const copying = r.copyRenderTargetPixelsAsync(source, source, {colorIndex: 1});
  assert.equal(f.copies.length, 1);
  await assert.rejects(copying, /same-owner copy invalid/);
  assert.equal(f.controller.pendingRequests, 0); assert.equal(f.controller.allocatedBytes, 0); f.close();
});

test('same-owner source copies capture destination mip generation independently of allocated history', async () => {
  const f = fixture({initialized: true}), r = f.renderer; r._device = f.device;
  const mip = targetDevice(), encode = f.device.createCommandEncoder;
  f.device.createSampler = mip.device.createSampler; f.device.createRenderPipeline = mip.device.createRenderPipeline;
  f.device.createCommandEncoder = () => {
    const encoder = encode(), recording = mip.device.createCommandEncoder(), finish = encoder.finish;
    encoder.beginRenderPass = recording.beginRenderPass;
    encoder.finish = () => ({...finish(), passes: recording.finish().passes});
    return encoder;
  };
  const source = target(['rgba8unorm', 'rgba8unorm'], {width: 4, height: 4});
  source.textures.forEach(texture => { texture.generateMipmaps = true; });
  await r.initRenderTargetAsync(source); const entry = f.owner.capture(source);
  r._preparing = true;
  submitTextureCopy(r, captureTargetColorCopy(r, source.texture, source.textures[1]), error => { r._deferredError = error; });
  source.textures[1].generateMipmaps = false;
  r._preparing = null; f.drain(); await f.owner.whenIdle();
  const passes = () => f.calls.submissions.flatMap(batch => batch.flatMap(command => command.passes ?? []));
  assert.equal(entry.storage.diagnostics.mipGenerations, 1); assert.equal(passes().length, 2);
  assert.ok(passes().every(pass => pass.descriptor.colorAttachments[0].view.texture === f.copies[0].destination.texture));
  assert.ok(passes().every(pass => pass.descriptor.colorAttachments[0].view.texture !== f.copies[0].source.texture));
  r._preparing = true;
  const region = {isBox2: true, min: {x: 0, y: 0}, max: {x: 2, y: 2}};
  submitTextureCopy(r, captureTargetColorCopy(r, source.texture, source.textures[1], region, null, 0, 1),
    error => { r._deferredError = error; });
  source.textures[1].generateMipmaps = true;
  r._preparing = null; f.drain(); await f.owner.whenIdle();
  assert.equal(f.copies.length, 2); assert.equal(f.copies[1].destination.mipLevel, 1);
  assert.equal(entry.storage.diagnostics.mipGenerations, 1); assert.equal(passes().length, 2);
  assert.equal(entry.references, 0); assert.equal(r._deferredError, null); f.close();
});
