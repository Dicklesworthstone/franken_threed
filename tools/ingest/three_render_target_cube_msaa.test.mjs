/** Pinned source decisions and recorded GPU ownership, not shader execution or
 * hardware pixel parity. Copy fixtures supply explicit resolved face bytes. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import * as GL from '../../upstream/three.js/build/three.module.js';
import Textures from '../../upstream/three.js/src/renderers/common/Textures.js';
import RenderContext from '../../upstream/three.js/src/renderers/common/RenderContext.js';
import {createGpuRenderTarget} from './gpu_render_target.mjs';
import {createThreeRenderTargets, inspectThreeRenderTarget} from './three_render_targets.mjs';
import {targetDevice} from './fixtures/target_residency_fixture.mjs';
import {mrtTransferDevice, deferred} from './fixtures/mrt_transfer_fixture.mjs';

function cube(options = {}) {
  const target = new T.CubeRenderTarget(4, {samples: 4, ...options});
  // r186's constructor replaces the base texture without assigning its owner.
  // WebGPUUtils reads this public pointer when choosing multisample storage.
  target.texture.renderTarget = target;
  return target;
}
function sourceState(target) {
  const backend = new T.WebGPUBackend();
  const textures = new Textures({}, backend, {memory: {renderTargets: 0}});
  textures.updateTexture = () => {};
  textures.updateRenderTarget(target);
  return {backend, textures, depth: textures.get(target).depthTexture};
}
function fixture(t, options = {}) {
  const f = targetDevice();
  Object.assign(f.device.limits, {maxTextureArrayLayers: 256, maxColorAttachments: 8,
    maxColorAttachmentBytesPerSample: 64});
  const owner = createThreeRenderTargets(T, {getDevice: () => f.device, flipY: false, ...options});
  t.after(() => owner.dispose());
  return {...f, owner};
}
const allDestroyed = textures => assert.ok(textures.every(texture => texture.destroyed === 1));
const viewShape = view => {
  const d = view.descriptor;
  return {dimension: d.dimension, baseArrayLayer: d.baseArrayLayer, arrayLayerCount: d.arrayLayerCount,
    baseMipLevel: d.baseMipLevel, mipLevelCount: d.mipLevelCount};
};

test('cube MSAA admission follows pinned color ownership and private depth policy', t => {
  for (const samples of [0, 4]) for (const useArrayDepthTexture of [false, true]) {
    const target = cube({samples, useArrayDepthTexture}), source = sourceState(cube({samples, useArrayDepthTexture}));
    const shape = inspectThreeRenderTarget(target, T);
    assert.equal(shape.sampleCount, source.backend.utils.getTextureSampleData(target.texture).samples);
    assert.equal(shape.depthArray, source.depth.isArrayTexture);
    assert.equal(shape.depthLayers, source.depth.image.depth);
    assert.equal(shape.bytes, 4 * 4 * (6 * 4 * (samples === 4 ? 5 : 1) + 4 * (samples || 1) * shape.depthLayers));
  }
  const unowned = new T.CubeRenderTarget(4, {samples: 4}), backend = new T.WebGPUBackend();
  assert.deepEqual(backend.utils.getTextureSampleData(unowned.texture), {samples: 1, primarySamples: 1, isMSAA: false});
  assert.throws(() => inspectThreeRenderTarget(unowned, T), {code: 'THREE_TARGET_UNSUPPORTED'});
  assert.equal(unowned.texture.renderTarget, null, 'admission never patches source ownership');
  const multiple = cube(); multiple.textures.push(multiple.texture.clone());
  multiple.textures[1].isRenderTargetTexture = true; multiple.textures[1].renderTarget = null;
  assert.throws(() => inspectThreeRenderTarget(multiple, T), {code: 'THREE_TARGET_UNSUPPORTED'});
  multiple.textures[1].renderTarget = multiple;
  assert.equal(inspectThreeRenderTarget(multiple, T).colorFormats.length, 2);
  const sampledDepth = cube(); sampledDepth.depthTexture = new T.CubeDepthTexture(4);
  assert.throws(() => inspectThreeRenderTarget(sampledDepth, T), {code: 'THREE_TARGET_UNSUPPORTED'});
  const f = fixture(t);
  assert.throws(() => createGpuRenderTarget(f.device, {width: 4, height: 4, cube: true, sampleCount: 4, sampleDepth: true}),
    {code: 'GPU_TARGET_UNSUPPORTED'});
  assert.throws(() => inspectThreeRenderTarget(cube({stencilBuffer: true}), T), {code: 'THREE_TARGET_UNSUPPORTED'});
  assert.throws(() => inspectThreeRenderTarget(new GL.WebGLCubeRenderTarget(4, {samples: 4}), GL), {code: 'THREE_TARGET_UNSUPPORTED'});
  assert.equal(f.calls.textures.length, 0);
});

for (const depthArray of [false, true]) test(`native 4x cube resolves every face with ${depthArray ? 'per-face' : 'shared'} private depth`, async t => {
  const f = fixture(t), target = cube({useArrayDepthTexture: depthArray}), entry = f.owner.capture(target);
  const sourceTarget = cube({useArrayDepthTexture: depthArray}), source = sourceState(sourceTarget);
  const backend = source.backend, context = new RenderContext();
  Object.assign(context, {renderTarget: sourceTarget, textures: sourceTarget.textures, depth: true, depthTexture: source.depth});
  const image = name => ({name, createView: (descriptor = {}) => ({texture: name, descriptor: {...descriptor}})});
  Object.assign(backend.get(sourceTarget.texture), {texture: image('resolved'), msaaTextures: Array.from({length: 6}, (_, face) => image('color/' + face))});
  Object.assign(backend.get(source.depth), {texture: image('depth'),
    ...(depthArray ? {msaaTextures: Array.from({length: 6}, (_, face) => image('depth/' + face))} : {})});
  const frames = [], colors = new Set(), depths = new Set(); let resolved;
  for (const face of [0, 5, 1, 4, 2, 3]) {
    context.activeCubeFace = face;
    const expected = backend._getRenderPassDescriptor(context);
    f.owner.render(entry, (frame, texture, depth) => {
      assert.equal(frame.colorView.texture.sampleCount, 4); assert.equal(frame.colorView.texture.size.depthOrArrayLayers, 1);
      assert.equal(frame.resolveTarget.texture.sampleCount, 1); assert.equal(frame.resolveTarget.texture.size.depthOrArrayLayers, 6);
      assert.deepEqual(viewShape(frame.resolveTarget), viewShape(expected.colorAttachments[0].resolveTarget));
      assert.equal(frame.depthView.texture.sampleCount, 4); assert.equal(frame.depthView.texture.size.depthOrArrayLayers, 1);
      assert.equal(depth, frame.depthView.texture);
      if (!depthArray && resolved) assert.equal(frame.depthView.texture.savedDepth, .375, 'loading another face keeps the shared depth image');
      frame.depthView.texture.savedDepth = .375;
      if (resolved) assert.equal(texture, resolved); resolved = texture;
      frames[face] = frame; colors.add(frame.colorView.texture); depths.add(frame.depthView.texture);
    }, {face});
  }
  assert.equal(colors.size, 6); assert.equal(depths.size, depthArray ? 6 : 1);
  for (let face = 0; face < 6; face++) f.owner.render(entry, frame => {
    assert.equal(frame.colorView, frames[face].colorView, 'load/store reuses the selected face MSAA surface');
    assert.equal(frame.depthView, frames[face].depthView);
  }, {face});
  const input = f.owner.captureNativeTexture(target.texture);
  assert.equal(input.viewDimension, 'cube');
  assert.deepEqual(input.sampleData, {samples: 4, primarySamples: 1, isMSAA: true});
  f.owner.withNativeTexture(input, texture => assert.equal(texture, resolved));
  assert.equal(f.owner.allocatedBytes, entry.shape.bytes);
  assert.throws(() => f.owner.render(entry, () => assert.fail('MSAA mip attachment'), {face: 2, mipLevel: 1}), {code: 'THREE_TARGET_MIP'});
  await f.owner.whenIdle();
});

test('4x cube history keeps six MSAA surfaces per slot and generates mips from resolved cubes', async t => {
  const f = fixture(t), target = createGpuRenderTarget(f.device, {width: 4, height: 4, cube: true,
    format: 'rgba8unorm', sampleCount: 4, generateMipmaps: true});
  t.after(() => target.dispose()); target.reserveColorHistory([0]);
  const resolved = [], multisamples = [], depth = [];
  for (const slot of [0, 1]) {
    const faces = [];
    for (let face = 0; face < 6; face++) target.withFrame(frame => {
      faces.push(frame.colorView.texture);
      if (slot === 0) depth[face] = frame.depthView.texture;
      else assert.equal(frame.depthView.texture, depth[face]);
      assert.equal(frame.resolveTarget.descriptor.baseArrayLayer, face);
    }, {face, colorSlots: [slot]});
    multisamples.push(...faces); assert.equal(new Set(faces).size, 6);
    target.withTexture(texture => resolved.push(texture), {colorSlots: [slot]});
    const passes = f.calls.submissions.at(-1).passes;
    assert.equal(passes.length, 12);
    assert.ok(passes.every(pass => pass.descriptor.colorAttachments[0].view.texture === resolved[slot]));
    assert.ok(passes.every(pass => pass.group.entries[0].resource.texture === resolved[slot]));
  }
  assert.notEqual(resolved[0], resolved[1]); assert.equal(new Set(multisamples).size, 12); assert.equal(new Set(depth).size, 6);
  const colorBytes = 6 * 4 * (16 + 4 + 1 + 16 * 4), depthBytes = 6 * 4 * 16 * 4;
  assert.equal(target.allocatedBytes, colorBytes * 2 + depthBytes);
  const old = f.calls.textures.slice(), fence = deferred(); f.device.queue.onSubmittedWorkDone = () => fence.promise;
  t.after(() => fence.resolve()); target.resize(8, 8);
  assert.ok(old.every(texture => texture.destroyed === 0));
  fence.resolve(); await target.whenIdle(); allDestroyed(old);
  target.dispose(); allDestroyed(f.calls.textures);
  const bounded = createGpuRenderTarget(f.device, {width: 4, height: 4, cube: true, format: 'rgba8unorm',
    sampleCount: 4, generateMipmaps: true, maxBytes: colorBytes * 2 + depthBytes - 1});
  t.after(() => bounded.dispose()); const count = f.calls.textures.length;
  assert.throws(() => bounded.reserveColorHistory([0]), {code: 'GPU_TARGET_BUDGET'});
  assert.equal(f.calls.textures.length, count); assert.equal(bounded.allocatedBytes, colorBytes + depthBytes);
});

test('native cube MSAA retains the pinned resolve policy independently for each face', async t => {
  const f = fixture(t), target = cube(), entry = f.owner.capture(target);
  const sourceTarget = cube(), {backend} = sourceState(sourceTarget);
  const context = new RenderContext(); Object.assign(context, {renderTarget: sourceTarget, textures: sourceTarget.textures, depth: false});
  const texture = {createView: () => ({})};
  Object.assign(backend.get(sourceTarget.texture), {texture, msaaTextures: Array(6).fill(texture)});
  for (const [face, resolve] of [[0, false], [1, true], [0, true], [1, false], [5, false]]) {
    target.resolveColorBuffer = sourceTarget.resolveColorBuffer = resolve; context.activeCubeFace = face;
    const expected = backend._getRenderPassDescriptor(context).colorAttachments[0].resolveTarget !== undefined;
    f.owner.render(entry, frame => assert.equal(frame.resolveTarget !== undefined, expected), {face});
  }
  await f.owner.whenIdle();
});

test('initialized private cube depth policy changes require the source disposal boundary', t => {
  for (const depthArray of [false, true]) {
    const f = fixture(t), target = cube({useArrayDepthTexture: depthArray});
    const first = f.owner.ensure(f.owner.capture(target)), count = f.calls.textures.length;
    target.useArrayDepthTexture = !depthArray;
    assert.throws(() => f.owner.capture(target), {code: 'THREE_TARGET_UNSUPPORTED'});
    assert.equal(f.calls.textures.length, count); assert.equal(first.storage.failed, false);
    target.dispose();
    const next = f.owner.ensure(f.owner.capture(target));
    assert.equal(next.shape.depthLayers, depthArray ? 1 : 6);
  }
});

test('native cube mip depth admission preserves the pinned first-use and revisit boundary', t => {
  for (const useArrayDepthTexture of [false, true]) {
    const sourceTarget = cube({samples: 0, useArrayDepthTexture}), {textures} = sourceState(sourceTarget);
    const trace = [0, 1, 0, 1].map(mip => {
      textures.updateRenderTarget(sourceTarget, mip);
      const depth = textures.get(sourceTarget).depthTexture;
      return [depth.image.width, depth.image.height, depth.image.depth, depth.isArrayTexture];
    });
    assert.deepEqual(trace, useArrayDepthTexture
      ? [[4, 4, 6, true], [2, 2, 6, true], [4, 4, 6, true], [2, 2, 6, true]]
      : [[4, 4, 1, false], [2, 2, 6, false], [4, 4, 1, false], [2, 2, 6, true]]);
    const f = fixture(t), target = cube({samples: 0, useArrayDepthTexture}); target.texture.mipmaps = [{}];
    const entry = f.owner.capture(target), image = target.texture.image;
    if (useArrayDepthTexture) f.owner.render(entry, frame => {
      assert.equal(frame.depthView.texture.size.depthOrArrayLayers, 6);
      assert.equal(frame.depthView.descriptor.baseArrayLayer, 5);
    }, {mipLevel: 1, face: 5});
    else {
      assert.throws(() => f.owner.render(entry, () => assert.fail('source-unstable mip depth'), {mipLevel: 1, face: 5}), {code: 'THREE_TARGET_MIP'});
      assert.equal(f.calls.textures.length, 0);
      f.owner.render(entry, frame => assert.equal(frame.depthView.texture.size.depthOrArrayLayers, 1), {face: 5});
    }
    assert.equal(target.texture.image, image); assert.equal(target.useArrayDepthTexture, useArrayDepthTexture);
  }
});

test('4x cube reads the selected resolved face while resize retires its complete old allocation', async t => {
  const f = mrtTransferDevice(), target = createGpuRenderTarget(f.device, {width: 4, height: 4, cube: true,
    format: 'rgba8unorm', sampleCount: 4, depthFormat: null});
  t.after(() => target.dispose());
  for (let face = 0; face < 6; face++) target.withFrame(frame => {
    frame.resolveTarget.texture.planes[0][face].fill(0x30 + face);
  }, {face});
  const old = f.calls.textures.slice(), mapping = deferred(), completion = deferred();
  f.controls.mapping = mapping; f.controls.completion = completion;
  t.after(() => { mapping.resolve(); completion.resolve(); });
  const result = target.readPixels({face: 4});
  assert.equal(f.reads[0].source.origin.z, 4); assert.equal(f.reads[0].source.texture.sampleCount, 1);
  target.resize(8, 8); assert.ok(old.every(texture => texture.destroyed === 0));
  mapping.resolve(); const readback = await result;
  assert.equal(readback.length, 4 * 4 * 4);
  assert.ok(readback.every(value => value === 0x34));
  completion.resolve(); await target.whenIdle(); allDestroyed(old);
  target.dispose(); allDestroyed(f.calls.textures);
});

test('cube version changes replace selected resolves and six MSAA images while preserving sibling color and depth', async t => {
  const f = mrtTransferDevice(), owner = createThreeRenderTargets(T, {getDevice: () => f.device, flipY: false});
  t.after(() => owner.dispose());
  const target = cube(), secondary = target.texture.clone(); secondary.isRenderTargetTexture = true;
  secondary.renderTarget = target; target.textures.push(secondary);
  const first = owner.ensure(owner.capture(target)), storage = first.storage, originals = [];
  for (let face = 0; face < 6; face++) owner.render(first, frame => {
    originals[face] = frame;
    for (const [index, view] of frame.colorViews.entries()) view.texture.planes[0][0].fill(0x20 + index + face);
  }, {face});
  const old = f.calls.textures.slice(), fence = deferred(); f.controls.completion = fence;
  t.after(() => fence.resolve());
  secondary.mipmaps = [{}]; secondary.needsUpdate = true;
  const next = owner.ensure(owner.capture(target));
  const added = next.shape.colors[1].colorBytes + next.shape.colors[1].baseColorBytes * 4;
  assert.equal(next.storage, storage); assert.equal(owner.allocatedBytes, first.shape.bytes + added);
  assert.equal(storage.allocatedBytes, owner.allocatedBytes); assert.equal(f.calls.textures.length, old.length + 7);
  const replacements = f.calls.textures.slice(old.length);
  for (let face = 0; face < 6; face++) owner.render(next, frame => {
    assert.equal(frame.colorViews[0], originals[face].colorViews[0]);
    assert.equal(frame.resolveTargets[0], originals[face].resolveTargets[0]);
    assert.equal(frame.depthView, originals[face].depthView);
    assert.notEqual(frame.colorViews[1].texture, originals[face].colorViews[1].texture);
    assert.notEqual(frame.resolveTargets[1].texture, originals[face].resolveTargets[1].texture);
    assert.ok(frame.colorViews[1].texture.planes[0][0].every(value => value === 0), 'version change resets stored MSAA samples');
    assert.equal(frame.resolveTargets[1].texture.mipLevelCount, 2);
  }, {face});
  assert.ok(old.every(texture => texture.destroyed === 0));
  secondary.needsUpdate = true;
  const final = owner.ensure(owner.capture(target)); assert.equal(final.storage, storage);
  assert.equal(owner.allocatedBytes, first.shape.bytes + added * 2);
  assert.equal(storage.allocatedBytes, owner.allocatedBytes);
  fence.resolve(); await owner.whenIdle();
  assert.equal(owner.allocatedBytes, final.shape.bytes); assert.equal(storage.allocatedBytes, final.shape.bytes);
  allDestroyed(replacements);
  allDestroyed([originals[0].resolveTargets[1].texture, ...originals.map(frame => frame.colorViews[1].texture)]);
  assert.equal(originals[0].colorViews[0].texture.destroyed, 0); assert.equal(originals[0].depthView.texture.destroyed, 0);
  owner.dispose(); allDestroyed(f.calls.textures);
});

test('cube version replacement budgets all new MSAA faces before allocation', t => {
  const initial = 4 * 4 * (6 * 4 * 5 + 4 * 4), replacement = 6 * 4 * (16 + 4 + 16 * 4);
  const f = fixture(t, {maxBytes: initial + replacement - 1}), target = cube();
  const entry = f.owner.ensure(f.owner.capture(target)), count = f.calls.textures.length;
  target.texture.mipmaps = [{}]; target.texture.needsUpdate = true;
  assert.throws(() => f.owner.capture(target), {code: 'THREE_TARGET_BUDGET'});
  assert.equal(f.calls.textures.length, count); assert.equal(f.owner.allocatedBytes, initial);
  assert.equal(entry.storage.allocatedBytes, initial);
});

test('partial cube MSAA replacement failure releases both old and completed new allocations once', async t => {
  const f = mrtTransferDevice(), owner = createThreeRenderTargets(T, {getDevice: () => f.device, flipY: false});
  t.after(() => owner.dispose());
  const target = cube(), entry = owner.ensure(owner.capture(target));
  owner.render(entry, () => {}, {face: 5});
  f.controls.textureFailure = f.calls.textures.length + 3;
  target.texture.needsUpdate = true;
  assert.throws(() => owner.capture(target), /injected texture allocation failure/);
  await assert.rejects(() => owner.whenIdle(), /injected texture allocation failure/);
  allDestroyed(f.calls.textures); owner.dispose(); allDestroyed(f.calls.textures);
});
