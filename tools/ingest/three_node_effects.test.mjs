/** Shared native pipeline ownership follows the complete source setup call. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createThreeNodeEffects} from './three_node_effects.mjs';

function fixture(t) {
  const renderer = {}, effects = createThreeNodeEffects(T, renderer, {
    fail(code, message) { throw Object.assign(new Error(message), {code}); },
  });
  class Producer extends T.Node {
    constructor() {
      super('vec4');
      this.updateBeforeType = T.NodeUpdateType.FRAME;
      this.target = new T.RenderTarget(4, 4);
    }
    updateBefore() {}
  }
  const producer = new Producer(), texture = T.TSL.passTexture(producer, producer.target.texture);
  const state = {viewOffsetOwner: null}, data = {renderPipelineState: state};
  const builder = {
    context: data,
    getSharedContext() { return data; },
    build() { return this.getSharedContext(); },
  };
  t.after(() => { effects.dispose(); producer.target.dispose(); });
  return {effects, producer, texture, state, data, builder};
}

test('a source producer can claim pipeline state after requesting its shared context', t => {
  const f = fixture(t), result = {};
  let context;
  f.builder.build = function () {
    context = new T.ContextNode(null, this.getSharedContext());
    f.state.viewOffsetOwner = f.producer;
    return result;
  };
  f.effects.installBuilder(f.builder);
  f.effects.inspectPipelineState(f.state);
  assert.equal(f.builder.build(), result, 'builder return and context identity stay source-owned');
  f.effects.inspectTexture(f.texture);
  f.effects.inspectPipelineState(f.state);
  assert.equal(context.value, f.data);
  const key = f.effects.contextKey(context);
  assert.match(key, /source-shared-context/);
  assert.equal(f.effects.contextKey(context), key);
  assert.notEqual(f.effects.contextKey(new T.ContextNode(null, f.data)), key);
  assert.equal(context._uuid, null, 'keying an effect must not consume application randomness');
});

test('source producers claiming state before shared-context creation retain their existing lifecycle', t => {
  const f = fixture(t);
  f.builder.build = function () {
    f.state.viewOffsetOwner = f.producer;
    return this.getSharedContext();
  };
  f.effects.installBuilder(f.builder);
  assert.equal(f.builder.build(), f.data);
  f.effects.inspectTexture(f.texture);
  f.effects.inspectPipelineState(f.state);
  assert.match(f.effects.contextKey(new T.ContextNode(null, f.data)), /source-shared-context/);
});

test('accepted producer identity cannot change at the end of another source build', t => {
  const f = fixture(t);
  f.builder.build = function () {
    const data = this.getSharedContext();
    f.state.viewOffsetOwner = f.producer;
    return data;
  };
  f.effects.installBuilder(f.builder); f.builder.build(); f.effects.inspectTexture(f.texture);
  const later = {
    context: f.data,
    getSharedContext() { return f.data; },
    build() { this.getSharedContext(); f.state.viewOffsetOwner = new T.Node(); },
  };
  f.effects.installBuilder(later);
  assert.throws(() => later.build(), {code: 'PASS'});
  assert.throws(() => f.effects.inspectPipelineState(f.state), {code: 'PASS'});
  f.state.viewOffsetOwner = null;
  assert.throws(() => f.effects.inspectPipelineState(f.state), {code: 'PASS'});
});

test('an unclaimed shared context cannot acquire a producer after source construction returns', t => {
  const f = fixture(t);
  f.effects.installBuilder(f.builder); f.builder.build(); f.effects.inspectTexture(f.texture);
  f.effects.inspectPipelineState(f.state);
  f.state.viewOffsetOwner = f.producer;
  assert.throws(() => f.effects.inspectPipelineState(f.state), {code: 'PASS'});
  assert.throws(() => f.builder.build(), {code: 'PASS'});
});

test('a later composed source material can make the first claim inside its own build', t => {
  const f = fixture(t);
  f.effects.installBuilder(f.builder); f.builder.build();
  const inner = {
    material: {contextNode: new T.ContextNode(null, f.data)},
    getSharedContext() { return f.data; },
    build() { f.state.viewOffsetOwner = f.producer; return this.getSharedContext(); },
  };
  f.effects.installBuilder(inner);
  assert.equal(inner.build(), f.data);
  f.effects.inspectTexture(f.texture); f.effects.inspectPipelineState(f.state);
});

test('failed source setup does not authorize a late producer claim', t => {
  const f = fixture(t), failure = new Error('source setup failure');
  f.builder.build = function () {
    this.getSharedContext();
    f.state.viewOffsetOwner = f.producer;
    throw failure;
  };
  f.effects.installBuilder(f.builder);
  assert.throws(() => f.builder.build(), error => error === failure);
  f.effects.inspectTexture(f.texture);
  assert.throws(() => f.effects.inspectPipelineState(f.state), {code: 'PASS'});
});

test('captured pipeline state still requires an inspected target-producing texture owner', t => {
  const f = fixture(t);
  f.builder.build = function () {
    this.getSharedContext(); f.state.viewOffsetOwner = f.producer;
  };
  f.effects.installBuilder(f.builder); f.builder.build();
  assert.throws(() => f.effects.inspectPipelineState(f.state), {code: 'PASS'});
  f.effects.inspectTexture(f.texture);
  f.effects.inspectPipelineState(f.state);
  assert.equal(f.effects.contextKey(new T.ContextNode(null, {...f.data})), null,
    'copied context data does not inherit source construction provenance');
});

