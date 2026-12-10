import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from '../../upstream/three.js/build/three.module.js';
import {createGpuBufferGeometry} from './gpu_buffer_geometry.mjs';
import {createGpuRenderTarget} from './gpu_render_target.mjs';
import {createGpuThreeTextures} from './three_textures.mjs';

function mockDevice(name = 'devA') {
  let workDoneCalls = 0;
  let nextId = 1;
  const device = {
    label: name,
    lost: new Promise(() => {}),
    limits: {
      maxTextureDimension2D: 8192,
      maxBufferSize: 1 << 24,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxStorageBufferBindingSize: 1 << 24,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(desc) {
      return {id: nextId++, size: desc.size, usage: desc.usage, destroy() {}};
    },
    createTexture(desc) {
      return {
        id: nextId++,
        ...desc,
        createView() { return {id: nextId++, texture: this}; },
        destroy() {},
      };
    },
    createSampler() { return {id: nextId++}; },
    createCommandEncoder() {
      return {
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToBuffer() {},
        copyTextureToTexture() {},
        finish() { return {id: nextId++}; },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone() {
        workDoneCalls++;
        return Promise.resolve();
      },
    },
  };
  return {device, get workDoneCalls() { return workDoneCalls; }};
}

test('shared lazy queue fence deduplicates onSubmittedWorkDone across owners on the same device while preserving standalone and cross-device isolation', async () => {
  const a = mockDevice('devA');
  const b = mockDevice('devB');

  const makeGeom = (arr) => ({
    attributes: {position: {array: arr, itemSize: 3, count: 3, version: 0, normalized: false, updateRanges: [], onUploadCallback() {}}},
    groups: [],
    drawRange: {start: 0, count: Infinity},
    addEventListener() {},
    removeEventListener() {},
  });
  const geom1 = createGpuBufferGeometry(a.device, makeGeom(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])));
  const geom2 = createGpuBufferGeometry(a.device, makeGeom(new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 1])));
  const textures = createGpuThreeTextures(a.device, {three: THREE});
  const target = createGpuRenderTarget(a.device, {width: 4, height: 4});

  try {
    // 1. Shared lazy fence on devA collapses 4 owner whenIdle() drains into 1 IPC.
    let cachedA;
    const sharedFenceA = {
      device: a.device,
      get done() {
        return (cachedA ??= a.device.queue.onSubmittedWorkDone());
      },
    };
    await Promise.all([
      geom1.whenIdle(sharedFenceA),
      geom2.whenIdle(sharedFenceA),
      textures.whenIdle(sharedFenceA),
      target.whenIdle(sharedFenceA),
    ]);
    assert.equal(a.workDoneCalls, 1, '4 owners sharing one lazy fence must issue exactly 1 onSubmittedWorkDone()');

    // 2. Standalone whenIdle() with no fence still issues its own onSubmittedWorkDone().
    await geom1.whenIdle();
    await textures.whenIdle();
    await target.whenIdle();
    assert.equal(a.workDoneCalls, 4, 'standalone whenIdle() calls must each issue their own fence');

    // 3. Passing a fence belonging to devB to owners on devA must NEVER reuse devB's fence.
    const foreignFenceB = {device: b.device, done: b.device.queue.onSubmittedWorkDone()};
    assert.equal(b.workDoneCalls, 1);
    await geom1.whenIdle(foreignFenceB);
    await textures.whenIdle(foreignFenceB);
    assert.equal(a.workDoneCalls, 6, 'owners on devA must ignore foreign fence from devB and call devA.queue.onSubmittedWorkDone()');
  } finally {
    geom1.dispose();
    geom2.dispose();
    textures.dispose();
    target.dispose();
  }
});
