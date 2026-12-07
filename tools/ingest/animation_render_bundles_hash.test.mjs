import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createAnimationRenderBundleCache,
  tbdrAttachmentStoreOp,
  createTbdrColorAttachment,
  createTbdrDepthAttachment,
  createEarlyZDepthPrepassConfig,
} from './animation_render_bundles.mjs';

function makeMockBundleDevice() {
  const device = {encoders: [], calls: 0};
  function enc(target) {
    let pipeline, index = null;
    const groups = new Map(), vertices = new Map();
    function draw(indexed, args) {
      device.calls++;
      target.draws.push({pipeline, groups: new Map(groups), vertices: new Map(vertices), index, indexed, args});
    }
    return {
      setPipeline(v) { pipeline = v; },
      setBindGroup(slot, g, offs = []) { groups.set(slot, {group: g, offsets: [...offs]}); },
      setVertexBuffer(slot, b) { vertices.set(slot, b); },
      setIndexBuffer(b, f) { index = {buffer: b, format: f}; },
      draw(...args) { draw(false, args); },
      drawIndexed(...args) { draw(true, args); },
      executeBundles(bundles) {
        target.executions.push(bundles);
        for (const b of bundles) target.draws.push(...b.draws);
        pipeline = undefined; index = null; groups.clear(); vertices.clear();
      },
      finish() { return target; },
    };
  }
  device.createRenderBundleEncoder = descriptor => {
    const record = {descriptor, draws: []}; device.encoders.push(record); return enc(record);
  };
  device.pass = () => { const record = {draws: [], executions: []}; return {...enc(record), record}; };
  return device;
}

const makeDraw = (pipeline, count = 3) => ({
  pipeline,
  first: 0,
  count,
  vertexBuffers: [{}],
  indexBuffer: null,
  indexFormat: null,
  record: {surfaceBuffer: null, textureGroup: null, lit: false, alphaMode: 'OPAQUE'},
});

test('O(1) WeakMap-ID hash-bucketed render bundle cache handles 64 distinct bundles with exact LRU & zero false hits', () => {
  const device = makeMockBundleDevice();
  const cache = createAnimationRenderBundleCache(device, {
    format: 'rgba8unorm',
    depthFormat: 'depth32float',
    sampleCount: 1,
    bindGroup: {},
    stride: 256,
    maxBundles: 64,
    maxDraws: 1024,
  });
  const pass = device.pass();

  // Populate full 64-bundle cache
  const scenes = [];
  for (let i = 0; i < 64; i++) {
    const cmds = [makeDraw({id: i}, 3 + i), makeDraw({id: i + 1000}, 6)];
    scenes.push(cmds);
    cache.execute(pass, cmds, cmds.length);
  }
  assert.equal(cache.diagnostics.builds, 64);
  assert.equal(cache.diagnostics.cachedBundles, 64);
  assert.equal(cache.diagnostics.cachedDraws, 128);
  assert.equal(cache.diagnostics.evictions, 0);

  // Replay all 64 scenes 5 times -> 320 hits, 0 rebuilds!
  for (let round = 0; round < 5; round++) {
    for (let i = 0; i < 64; i++) {
      cache.execute(pass, scenes[i], scenes[i].length);
    }
  }
  assert.equal(cache.diagnostics.builds, 64);
  assert.equal(cache.diagnostics.reuses, 320);

  // Touch scene[0] so scene[1] becomes LRU, then insert 65th scene -> evicts scene[1], NOT scene[0]
  cache.execute(pass, scenes[0], scenes[0].length);
  const scene65 = [makeDraw({id: 9999}, 9)];
  cache.execute(pass, scene65, 1);
  assert.equal(cache.diagnostics.evictions, 1);
  assert.equal(cache.diagnostics.cachedBundles, 64);
  assert.equal(cache.diagnostics.cachedDraws, 127);

  // scene[0] must still be a cache hit; scene[1] must rebuild
  const buildsBefore0 = cache.diagnostics.builds;
  cache.execute(pass, scenes[0], scenes[0].length);
  assert.equal(cache.diagnostics.builds, buildsBefore0);
  cache.execute(pass, scenes[1], scenes[1].length);
  assert.equal(cache.diagnostics.builds, buildsBefore0 + 1);
});

test('TBDR attachment helpers select storeOp=discard on MSAA/transient targets and configure Early-Z prepass', () => {
  assert.equal(tbdrAttachmentStoreOp({hasResolveTarget: true}), 'discard');
  assert.equal(tbdrAttachmentStoreOp({hasResolveTarget: true, requiresReadback: true}), 'store');
  assert.equal(tbdrAttachmentStoreOp({isTransient: true}), 'discard');
  assert.equal(tbdrAttachmentStoreOp({isTransient: false}), 'store');

  const msaaColor = createTbdrColorAttachment({view: {tag: 'msaa'}, resolveTarget: {tag: 'canvas'}});
  assert.equal(msaaColor.storeOp, 'discard');
  assert.equal(msaaColor.resolveTarget.tag, 'canvas');

  const depthTransient = createTbdrDepthAttachment({view: {tag: 'depth'}, hasStencil: true});
  assert.equal(depthTransient.depthStoreOp, 'discard');
  assert.equal(depthTransient.stencilStoreOp, 'discard');

  const earlyZ = createEarlyZDepthPrepassConfig({depthView: {tag: 'ez'}, reversedZ: true});
  assert.deepEqual(earlyZ.prepassDescriptor.colorAttachments, []);
  assert.equal(earlyZ.prepassDescriptor.depthStencilAttachment.depthClearValue, 0.0);
  assert.equal(earlyZ.prepassDescriptor.depthStencilAttachment.depthStoreOp, 'store');
  assert.equal(earlyZ.mainOpaqueDepthState.depthWriteEnabled, false);
  assert.equal(earlyZ.mainOpaqueDepthState.depthCompare, 'greater-equal');
  assert.equal(earlyZ.mainPassDepthAttachment.depthLoadOp, 'load');
  assert.equal(earlyZ.mainPassDepthAttachment.depthStoreOp, 'discard');
});
