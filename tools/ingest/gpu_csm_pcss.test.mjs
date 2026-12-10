import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.module.js';
import {computeAutoCsmCascades, createGpuThreeShadow} from './three_shadows.mjs';
import {projectedCsm3PcssWgsl, CSM3_SHADOW_UNIFORM_BYTES} from './animation_shadow_receiver.mjs';
import {resolveVisualPreset} from './visual_preset.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('Auto-fitted 3-cascade PSSM CSM produces monotonic texel-snapped cascades and non-overlapping 2x2 atlas tiles', () => {
  assert.equal(CSM3_SHADOW_UNIFORM_BYTES, 288);
  assert.equal(resolveVisualPreset('parity').shadows.cascades, 1);
  assert.equal(resolveVisualPreset('parity').shadows.staticCache, false);
  assert.equal(resolveVisualPreset('studio').shadows.cascades, 3);
  assert.equal(resolveVisualPreset('studio').shadows.texelSnapCascades, true);
  assert.equal(resolveVisualPreset('studio').shadows.staticCache, true);
  assert.equal(resolveVisualPreset('cinematic').shadows.cascades, 3);

  const light = new THREE.DirectionalLight(0xffffff, 2.0);
  light.position.set(12, 24, 15);
  light.target.position.set(0, 0, 0);
  light.updateMatrixWorld();

  const cam = new THREE.PerspectiveCamera(60, 16 / 9, 0.2, 200);
  cam.position.set(1.234, 3.456, 8.765);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);

  const cascades = computeAutoCsmCascades(light, cam, {
    cascades: 3,
    lambda: 0.72,
    mapWidth: 2048,
    mapHeight: 2048,
    maxDistance: 120,
    texelSnap: true,
    three: THREE,
  });
  assert.equal(cascades.length, 3);
  // Strictly monotonic depth splits from near (0.2) to maxDistance (120)
  assert.ok(Math.abs(cascades[0].cascade[0] - 0.2) < 1e-6);
  assert.ok(cascades[0].cascade[1] > cascades[0].cascade[0]);
  assert.ok(Math.abs(cascades[1].cascade[0] - cascades[0].cascade[1]) < 1e-6);
  assert.ok(cascades[1].cascade[1] > cascades[1].cascade[0]);
  assert.ok(Math.abs(cascades[2].cascade[0] - cascades[1].cascade[1]) < 1e-6);
  assert.ok(Math.abs(cascades[2].cascade[1] - 120) < 1e-5);

  // Each cascade's light origin in NDC must be snapped to exact integer shadow texels of its 1024x1024 tile
  for (const c of cascades) {
    const vp = c.viewProjection;
    const tx = vp[12] * (1024 * 0.5);
    const ty = vp[13] * (1024 * 0.5);
    assert.ok(Math.abs(tx - Math.round(tx)) < 1e-5, `cascade ${c.index} X not texel-snapped: ${tx}`);
    assert.ok(Math.abs(ty - Math.round(ty)) < 1e-5, `cascade ${c.index} Y not texel-snapped: ${ty}`);
    assert.equal(c.tile[2], 0.5);
    assert.equal(c.tile[3], 0.5);
  }
  // Distinct non-overlapping 2x2 atlas tiles
  assert.deepEqual(cascades.map(c => [c.tile[0], c.tile[1]]), [[0, 0], [0.5, 0], [0, 0.5]]);

  // Rotation invariance: rotating camera in place must NOT grow/shrink cascade radius (prevents texel swimming!)
  const r0 = cascades.map(c => c.cascade[3]);
  cam.rotation.y += 0.4;
  cam.updateMatrixWorld(true);
  const rotated = computeAutoCsmCascades(light, cam, {cascades: 3, mapWidth: 2048, mapHeight: 2048, maxDistance: 120, texelSnap: true, three: THREE});
  assert.deepEqual(rotated.map(c => c.cascade[3]), r0, 'cascade bounding sphere radius must stay rotation-invariant');
});

test('createGpuThreeShadow staticCache skips redundant depth passes on stationary frames and invalidates immediately on motion', async () => {
  let depthSubmits = 0;
  const mockDevice = {
    limits: {
      maxTextureDimension2D: 8192,
      minUniformBufferOffsetAlignment: 256,
      maxBufferSize: 268435456,
      maxUniformBufferBindingSize: 65536,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 8,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxBindGroups: 4,
      maxInterStageShaderVariables: 16,
      maxBindingsPerBindGroup: 16,
    },
    lost: new Promise(() => {}),
    queue: {
      writeBuffer() {},
      submit() { depthSubmits++; },
      onSubmittedWorkDone: async () => {},
    },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer: (d) => ({...d, destroy() {}}),
    createTexture: (d) => ({...d, dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, createView: () => ({}), destroy() {}}),
    createSampler: (d) => d,
    createShaderModule: (d) => d,
    createBindGroupLayout: (d) => d,
    createPipelineLayout: (d) => d,
    createRenderPipelineAsync: async (d) => d,
    createBindGroup: (d) => d,
    createCommandEncoder: () => ({
      beginRenderPass: () => ({setPipeline() {}, setBindGroup() {}, setViewport() {}, setScissorRect() {}, setVertexBuffer() {}, setIndexBuffer() {}, draw() {}, drawIndexed() {}, end() {}}),
      finish: () => ({}),
    }),
  };

  const light = new THREE.DirectionalLight(0xffffff, 1.5);
  light.position.set(5, 10, 5);
  light.shadow.mapSize.set(512, 512);
  light.updateMatrixWorld();
  light.target.updateMatrixWorld();

  const owner = await createGpuThreeShadow(mockDevice, light, {
    three: THREE,
    filter: 'pcss',
    texelSnap: true,
    staticCache: true,
  });

  // Frame 0: initial render -> MUST render depth pass
  const f0 = owner.capture();
  owner.render(f0, []);
  assert.equal(owner.renderCount, 1);
  assert.equal(owner.cachedHitCount, 0);
  const submitsAfter0 = depthSubmits;

  // Frame 1: stationary light & casters -> MUST hit static cache (0 new GPU depth submissions!)
  const f1 = owner.capture();
  owner.render(f1, []);
  assert.equal(owner.renderCount, 1);
  assert.equal(owner.cachedHitCount, 1);
  assert.equal(depthSubmits, submitsAfter0, 'stationary frame must not submit redundant shadow depth pass');

  // Frame 2: light moves -> MUST invalidate cache and re-render immediately!
  light.position.set(-8, 12, 3);
  light.updateMatrixWorld();
  const f2 = owner.capture();
  owner.render(f2, []);
  assert.equal(owner.renderCount, 2);
  assert.equal(owner.cachedHitCount, 1);
  assert.ok(depthSubmits > submitsAfter0, 'moving light must trigger shadow re-render');

  owner.dispose();
});

test('3-Cascade CSM + Temporally-Jittered IGN PCSS shader compiles cleanly on real Apple Metal-3 GPU', async () => {
  const wgsl = `
${projectedCsm3PcssWgsl(0)}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let s = csm3_projected_shadow(vec3<f32>(0.0, 0.0, -5.0), vec3<f32>(0.0, 1.0, 0.0), 5.0, pos.xy);
  return vec4<f32>(s, s, s, 1.0);
}
`;
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'csm3_temporal_pcss', code: wgsl, vertexEntryPoints: ['vs'], fragmentEntryPoints: ['fs']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result[0].ok, true, `CSM3 PCSS shader failed: ${JSON.stringify(val.result[0])}`);
  } finally {
    await session.close();
  }
});
