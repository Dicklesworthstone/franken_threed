import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import * as THREE from '../../upstream/three.js/build/three.module.js';
import {
  computeAutoCsmCascades,
  createGpuThreeShadow,
  detectUntouchedShadowDefaults,
  planAutoShadowStaging,
  classifyBimodalAlphaTexture,
  classifyHashedAlphaMaterial,
  resolveShadowCascadeHashedAlphaFrame,
} from './three_shadows.mjs';
import {
  HASHED_ALPHA_3D_WGSL,
  SOLAR_DISC_WGSL,
  SHADOW_TERMINATOR_OFFSET_WGSL,
  hashedAlphaEffectiveCoverage,
  computeShadowTerminatorOffset,
} from './animation_render.mjs';
import {projectedCsm3PcssWgsl, projectedShadowWgsl, packCsm3Shadow, CSM3_SHADOW_UNIFORM_BYTES} from './animation_shadow_receiver.mjs';
import {resolveVisualPreset, resolveVisualStaging} from './visual_preset.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';
import {createGpuBufferGeometry,createGpuInstanceAttributes} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function createMockShadowDevice() {
  let depthSubmits = 0;
  let copyCalls = 0;
  const createdTextures = [];
  const device = {
    limits: {
      maxTextureDimension2D: 8192,
      maxTextureArrayLayers: 256,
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
    createTexture: (d) => {
      const tex = {
        ...d,
        dimension: d.dimension ?? '2d',
        depthOrArrayLayers: d.size?.depthOrArrayLayers ?? 1,
        sampleCount: d.sampleCount ?? 1,
        createView: (vd = {}) => ({texture: tex, ...vd}),
        destroy() {},
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler: (d) => ({...d}),
    createShaderModule: (d) => d,
    createBindGroupLayout: (d) => d,
    createPipelineLayout: (d) => d,
    createRenderPipelineAsync: async (d) => d,
    createBindGroup: (d) => d,
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline() {}, setBindGroup() {}, setViewport() {}, setScissorRect() {},
        setVertexBuffer() {}, setIndexBuffer() {}, draw() {}, drawIndexed() {}, end() {},
      }),
      copyTextureToTexture() { copyCalls++; },
      finish: () => ({}),
    }),
  };
  return {
    device,
    get depthSubmits() { return depthSubmits; },
    get copyCalls() { return copyCalls; },
    createdTextures,
  };
}

function makeFakeDeformer(device, worldMatrix) {
  const vb = device.createBuffer({size: 120, usage: 32});
  return {
    vertexBuffer: vb,
    vertexCount: 3,
    vertexLayout: {arrayStride: 40, stepMode: 'vertex', attributes: [{shaderLocation: 0, offset: 0, format: 'float32x3'}]},
    worldMatrix,
    version: 1,
    poseVersion: 0,
    disposed: false,
    failed: false,
    whenIdle: async () => {},
  };
}

test('Auto-fitted 3-cascade texture_depth_2d_array CSM3: 320B layout, >=10% overlap, texel snapping, rotation invariance', () => {
  assert.equal(CSM3_SHADOW_UNIFORM_BYTES, 320);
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
  light.target.updateMatrixWorld();

  const cam = new THREE.PerspectiveCamera(60, 16 / 9, 0.2, 200);
  cam.position.set(1.234, 3.456, 8.765);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);

  const cascades = computeAutoCsmCascades(light, cam, {
    cascades: 3,
    lambda: 0.72,
    layerWidth: 1024,
    layerHeight: 1024,
    maxDistance: 120,
    texelSnap: true,
    three: THREE,
  });
  assert.equal(cascades.length, 3);

  // Exact +10% overlap between adjacent cascades: cascade[c].zFarEff > cascade[c+1].zNear === cascade[c].fadeStart
  assert.ok(Math.abs(cascades[0].cascade[0] - 0.2) < 1e-6);
  assert.ok(Math.abs(cascades[0].cascade[2] - cascades[1].cascade[0]) < 1e-6, 'cascade 0 fadeStart must equal cascade 1 zNear');
  const expectedOverlap0 = 0.10 * (cascades[1].cascade[0] - cascades[0].cascade[0]);
  assert.ok(Math.abs((cascades[0].cascade[1] - cascades[1].cascade[0]) - expectedOverlap0) < 1e-5, 'cascade 0 must extend by +10% overlap');

  assert.ok(Math.abs(cascades[1].cascade[2] - cascades[2].cascade[0]) < 1e-6, 'cascade 1 fadeStart must equal cascade 2 zNear');
  const expectedOverlap1 = 0.10 * (cascades[2].cascade[0] - cascades[1].cascade[0]);
  assert.ok(Math.abs((cascades[1].cascade[1] - cascades[2].cascade[0]) - expectedOverlap1) < 1e-5, 'cascade 1 must extend by +10% overlap');

  assert.ok(Math.abs(cascades[2].cascade[1] - 120) < 1e-5);
  assert.ok(cascades[2].cascade[2] < cascades[2].cascade[1], 'cascade 2 must fade out cleanly near maxDistance');

  // 3-layer array viewports, integer texel snapping, and proportional normalBias scaling
  for (let i = 0; i < 3; i++) {
    const c = cascades[i];
    assert.equal(c.layer, i);
    assert.deepEqual(c.viewport, [0, 0, 1024, 1024]);
    const vp = c.viewProjection;
    const tx = vp[12] * (1024 * 0.5);
    const ty = vp[13] * (1024 * 0.5);
    assert.ok(Math.abs(tx - Math.round(tx)) < 1e-5, `cascade ${i} X not texel-snapped: ${tx}`);
    assert.ok(Math.abs(ty - Math.round(ty)) < 1e-5, `cascade ${i} Y not texel-snapped: ${ty}`);
    assert.ok(c.meta[0] > 0 && c.meta[1] > 0 && c.meta[2] > 0, 'orthographic meta (zDepth, texelWorld, normalBias) must be positive');
  }
  assert.ok(cascades[1].meta[1] > cascades[0].meta[1], 'texelWorldSize must grow from cascade 0 to 1');
  assert.ok(cascades[2].meta[1] > cascades[1].meta[1], 'texelWorldSize must grow from cascade 1 to 2');
  assert.ok(cascades[2].meta[2] > cascades[1].meta[2] && cascades[1].meta[2] > cascades[0].meta[2], 'normalBias must scale proportionally to texelWorldSize');

  // Rotation invariance: rotating camera in place must NOT grow/shrink cascade radius (prevents texel swimming!)
  const r0 = cascades.map(c => c.cascade[3]);
  cam.rotation.y += 0.4;
  cam.updateMatrixWorld(true);
  const rotated = computeAutoCsmCascades(light, cam, {cascades: 3, layerWidth: 1024, layerHeight: 1024, maxDistance: 120, texelSnap: true, three: THREE});
  assert.deepEqual(rotated.map(c => c.cascade[3]), r0, 'cascade bounding sphere radius must stay rotation-invariant');
});

test('a focused sun resolves the caster footprint without clipping receivers below it', () => {
  const light = new THREE.DirectionalLight();
  light.position.set(0, 10, 0);
  light.updateMatrixWorld();
  const cam = new THREE.PerspectiveCamera(60, 1, .1, 100);
  const options = {cascades: 1, focusCasters: true, maxDistance: 30,
    casterBounds: {min: [-1, 8, -1], max: [1, 10, 1]}, guardBandStates: []};
  const fit = () => computeAutoCsmCascades(light, cam, options)[0];
  const first = fit();
  const project = (frame, y) => new THREE.Vector3(1, y, -1)
    .applyMatrix4(new THREE.Matrix4().fromArray(frame.viewProjection));
  const caster = project(first, 10);
  assert.ok(caster.z > 0 && caster.z < 1);
  assert.ok(project(first, -9).z < 1, 'shadows must reach a receiver well below a compact overhead caster');
  assert.ok(Math.abs(caster.x) > .5 && Math.abs(caster.x) < .68, 'use at least half the map without entering the edge fade');
  options.guardBandStates.push(first.nextGuardBandState);
  assert.equal(fit().cacheRebuilt, false);
  cam.position.y = -20;
  cam.updateMatrixWorld();
  const lower = fit();
  assert.equal(lower.cacheRebuilt, true, 'a receiver beyond the old depth range needs a new projection');
  assert.ok(project(lower, -34).z < 1);
  assert.equal(lower.texelWorldSize, first.texelWorldSize);
});

test('computeAutoCsmCascades supports parented lights, zoomed PerspectiveCamera, OrthographicCamera, and casterBounds pullback', () => {
  // 1. Parented light: local position is (0, 10, 0), parent rig rotates 90 deg around Z -> world position is (-10, 0, 0)
  const rig = new THREE.Group();
  rig.rotation.z = Math.PI / 2;
  const parentedLight = new THREE.DirectionalLight(0xffffff, 2.0);
  parentedLight.position.set(0, 10, 0);
  const parentedTarget = new THREE.Object3D();
  parentedTarget.position.set(0, 0, 0);
  parentedLight.target = parentedTarget;
  rig.add(parentedLight, parentedTarget);
  rig.updateMatrixWorld(true);

  const worldDirectLight = new THREE.DirectionalLight(0xffffff, 2.0);
  worldDirectLight.position.set(-10, 0, 0);
  worldDirectLight.target.position.set(0, 0, 0);
  worldDirectLight.updateMatrixWorld(true);
  worldDirectLight.target.updateMatrixWorld(true);

  const cam = new THREE.PerspectiveCamera(60, 16 / 9, 0.5, 100);
  cam.position.set(0, 2, 10);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);

  const cParented = computeAutoCsmCascades(parentedLight, cam, {layerWidth: 1024, maxDistance: 80, three: THREE});
  const cWorld = computeAutoCsmCascades(worldDirectLight, cam, {layerWidth: 1024, maxDistance: 80, three: THREE});
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(cParented[0].viewProjection[i] - cWorld[0].viewProjection[i]) < 1e-4,
      `parented light matrixWorld mismatch at element ${i}: ${cParented[0].viewProjection[i]} vs ${cWorld[0].viewProjection[i]}`);
  }

  // 2. Zoomed PerspectiveCamera: zoom=2.5 narrows effective FOV and shrinks cascade radius
  const camZoomed = cam.clone();
  camZoomed.zoom = 2.5;
  camZoomed.updateProjectionMatrix();
  camZoomed.updateMatrixWorld(true);
  const cUnzoomed = computeAutoCsmCascades(worldDirectLight, cam, {layerWidth: 1024, maxDistance: 80, three: THREE});
  const cZoomed = computeAutoCsmCascades(worldDirectLight, camZoomed, {layerWidth: 1024, maxDistance: 80, three: THREE});
  assert.ok(cZoomed[2].cascade[3] < cUnzoomed[2].cascade[3] * 0.8,
    `zoom=2.5 must shrink outer cascade radius (${cZoomed[2].cascade[3]} vs ${cUnzoomed[2].cascade[3]})`);

  // 3. OrthographicCamera support
  const orthoCam = new THREE.OrthographicCamera(-10, 10, 6, -6, 0.5, 90);
  orthoCam.zoom = 2.0;
  orthoCam.position.set(0, 5, 15);
  orthoCam.lookAt(0, 0, 0);
  orthoCam.updateMatrixWorld(true);
  const cOrtho = computeAutoCsmCascades(worldDirectLight, orthoCam, {layerWidth: 1024, maxDistance: 90, three: THREE});
  assert.equal(cOrtho.length, 3);
  for (const c of cOrtho) {
    assert.ok(c.viewProjection.every(Number.isFinite));
    assert.ok(c.cascade[3] > 0 && c.cascade[3] < 60, `unexpected ortho cascade radius: ${c.cascade[3]}`);
  }

  // 4. casterBounds pullback clamping: occluder 150m upstream along -lightDir expands zDepth
  const cDefaultBounds = computeAutoCsmCascades(worldDirectLight, cam, {layerWidth: 1024, maxDistance: 80, three: THREE});
  const cFarOccluder = computeAutoCsmCascades(worldDirectLight, cam, {
    layerWidth: 1024,
    maxDistance: 80,
    casterBounds: {min: [-160, -5, -5], max: [10, 20, 10]},
    three: THREE,
  });
  assert.ok(cFarOccluder[0].zDepth > cDefaultBounds[0].zDepth + 80,
    `upstream casterBounds must extend zDepth (${cFarOccluder[0].zDepth} vs ${cDefaultBounds[0].zDepth})`);
});

test('createGpuThreeShadow Auto-CSM3: 3-layer array, lazy workingAtlas, split static/dynamic cache & backoff', async () => {
  const mock = createMockShadowDevice();
  const light = new THREE.DirectionalLight(0xffffff, 1.5);
  light.position.set(10, 20, 10);
  light.shadow.mapSize.set(1024, 1024);
  light.updateMatrixWorld(true);
  light.target.updateMatrixWorld(true);

  const cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 100);
  cam.position.set(0, 5, 15);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);

  const owner = await createGpuThreeShadow(mock.device, light, {
    three: THREE,
    filter: 'pcss',
    texelSnap: true,
    staticCache: true,
    csm3: true,
    csm3Size: 1024,
  });

  assert.equal(owner.csm3Active, true);
  assert.equal(mock.createdTextures.length, 1, 'workingAtlas must NOT be allocated before dynamic casters exist');
  assert.equal(mock.createdTextures[0].depthOrArrayLayers, 3);
  assert.equal(owner.csm3Diagnostics.workingAtlasAllocated, false);

  const idMat = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  const boxGpu = makeFakeDeformer(mock.device, idMat);
  const sphereGpu = makeFakeDeformer(mock.device, [...idMat.slice(0, 12), 0, 2, 0, 1]);
  const boxCaster = await owner.addMesh(boxGpu, {});
  const sphereCaster = await owner.addMesh(sphereGpu, {});

  // Frame 0: both stationary -> populate static atlas only; ZERO workingAtlas allocation, ZERO copies!
  const f0 = owner.capture(cam, {frameIndex: 0});
  owner.render(f0, [
    {mesh: boxCaster, worldMatrix: idMat, worldSphere: [0, 0, 0, 1]},
    {mesh: sphereCaster, worldMatrix: [...idMat.slice(0, 12), 0, 2, 0, 1], worldSphere: [0, 2, 0, 0.5]},
  ]);
  assert.equal(owner.csm3Diagnostics.workingAtlasAllocated, false);
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds, 3);
  assert.equal(owner.csm3Diagnostics.staticCascadeHits, 0);
  assert.equal(mock.copyCalls, 0);

  // Verify 320B packing of CSM3 descriptor succeeds cleanly
  const lightWords = new Float32Array(200);
  lightWords[4] = 1; // 1 directional light (type 0)
  const csmWords = new Float32Array(CSM3_SHADOW_UNIFORM_BYTES / 4);
  const desc0 = owner.descriptor(f0, 0);
  const packed = packCsm3Shadow(mock.device, desc0, lightWords, csmWords, (code, msg) => { throw new Error(`${code}: ${msg}`); });
  assert.equal(packed.snapshot.arrayLayers, 3);
  assert.equal(packed.snapshot.viewDimension, '2d-array');
  assert.equal(csmWords[76], 1 / 1024);

  // Frame 1: stationary -> 0 static rebuilds, 3 static hits, 0 working atlas!
  const f1 = owner.capture(cam, {frameIndex: 1});
  owner.render(f1, [
    {mesh: boxCaster, worldMatrix: idMat, worldSphere: [0, 0, 0, 1]},
    {mesh: sphereCaster, worldMatrix: [...idMat.slice(0, 12), 0, 2, 0, 1], worldSphere: [0, 2, 0, 0.5]},
  ]);
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds, 3);
  assert.equal(owner.csm3Diagnostics.staticCascadeHits, 3);
  assert.equal(owner.csm3Diagnostics.workingAtlasAllocated, false);

  // Frame 2: sphere moves -> demoted to dynamic, static atlas rebuilt once to erase sphere, workingAtlas lazily allocated!
  const f2 = owner.capture(cam, {frameIndex: 2});
  owner.render(f2, [
    {mesh: boxCaster, worldMatrix: idMat, worldSphere: [0, 0, 0, 1]},
    {mesh: sphereCaster, worldMatrix: [...idMat.slice(0, 12), 1, 2, 0, 1], worldSphere: [1, 2, 0, 0.5]},
  ]);
  assert.equal(owner.csm3Diagnostics.workingAtlasAllocated, true);
  assert.equal(owner.csm3Diagnostics.dynamicCasterCount, 1);
  assert.equal(owner.csm3Diagnostics.staticCasterCount, 1);
  const rebuildsAfterDemotion = owner.csm3Diagnostics.staticCascadeRebuilds;

  // Frames 3..6: only dynamic sphere keeps moving -> ZERO static rebuilds, static hits increase every frame!
  for (let step = 3; step <= 6; step++) {
    const f = owner.capture(cam, {frameIndex: step});
    owner.render(f, [
      {mesh: boxCaster, worldMatrix: idMat, worldSphere: [0, 0, 0, 1]},
      {mesh: sphereCaster, worldMatrix: [...idMat.slice(0, 12), step, 2, 0, 1], worldSphere: [step, 2, 0, 0.5]},
    ]);
  }
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds, rebuildsAfterDemotion,
    'moving only dynamic sphere must cause ZERO static cascade rebuilds');
  assert.ok(owner.csm3Diagnostics.staticCascadeHits >= 15,
    `expected >= 15 static hits, got ${owner.csm3Diagnostics.staticCascadeHits}`);

  // Frame 7: static box moves -> immediate static rebuild on that exact frame!
  const f7 = owner.capture(cam, {frameIndex: 7});
  owner.render(f7, [
    {mesh: boxCaster, worldMatrix: [...idMat.slice(0, 12), 2, 0, 0, 1], worldSphere: [2, 0, 0, 1]},
    {mesh: sphereCaster, worldMatrix: [...idMat.slice(0, 12), 7, 2, 0, 1], worldSphere: [7, 2, 0, 0.5]},
  ]);
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds, rebuildsAfterDemotion + 3,
    'moving a static box must immediately invalidate and rebuild static cascades');

  // Unrendered capture() after camera jump must NOT poison guard-band state!
  cam.position.set(250, 5, 15);
  cam.updateMatrixWorld(true);
  const dropped = owner.capture(cam, {frameIndex: 8});
  assert.equal(dropped.cascades[0].cacheRebuilt, true);
  // Next capture at same jumped camera must STILL report cacheRebuilt === true because dropped was never rendered!
  const retried = owner.capture(cam, {frameIndex: 8});
  assert.equal(retried.cascades[0].cacheRebuilt, true, 'unrendered capture() must not commit guardBandStates early');

  // Queue the return view before submitting the jump. A distant caster
  // edit misses every returning layer, but all their projections changed.
  cam.position.set(0, 5, 15);
  cam.updateMatrixWorld(true);
  const returned = owner.capture(cam, {frameIndex: 9});
  assert.ok(returned.cascades.every(c => !c.cacheRebuilt));
  const box = {mesh: boxCaster, casterKey: {}, worldMatrix: idMat, worldSphere: [0,0,0,1]};
  owner.render(retried, [box]);
  const beforeReturn = owner.csm3Diagnostics.staticCascadeRebuilds;
  const draws = [box, {mesh: boxCaster, casterKey: {}, worldSphere: [1000,0,0,1],
    worldMatrix: new THREE.Matrix4().makeTranslation(1000,0,0).elements}];
  owner.render(returned, draws);
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds - beforeReturn, 3,
    'the cached projection must match the layer actually submitted');
  const steady = owner.capture(cam);
  light.shadow.needsUpdate = true;
  owner.render(steady, draws);
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds - beforeReturn, 3);
  assert.equal(light.shadow.needsUpdate, true, 'leave a later request pending');
  owner.render(owner.capture(cam), draws);
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds - beforeReturn, 6);
  assert.equal(light.shadow.needsUpdate, false);

  // A deformed caster can move back into view without updating its bind-pose sphere.
  const copies = mock.copyCalls;
  owner.render(owner.capture(cam), [...draws, {mesh: sphereCaster, worldMatrix: idMat,
    neverPromote: true, worldSphere: [1000,0,0,1]}]);
  assert.equal(mock.copyCalls - copies, 3, 'keep uncertain deformation in every dynamic overlay');
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds - beforeReturn, 6);

  owner.dispose();
});

test('Auto-CSM3 multi-group static mesh (shared casterKey, distinct casterSubKey) stays static without false demotion', async () => {
  const mock = createMockShadowDevice();
  const light = new THREE.DirectionalLight(0xffffff, 1.5);
  light.position.set(10, 20, 10);
  light.updateMatrixWorld(true);
  light.target.updateMatrixWorld(true);
  const cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 100);
  cam.position.set(0, 5, 15);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);

  const owner = await createGpuThreeShadow(mock.device, light, {three: THREE, staticCache: true, csm3: true, csm3Size: 512});
  const idMat = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  const gpu = makeFakeDeformer(mock.device, idMat);
  const caster = await owner.addMesh(gpu, {});
  const sharedObject = {id: 42};
  const draws = [
    {mesh: caster, casterKey: sharedObject, casterSubKey: '0:0:1', worldMatrix: idMat, first: 0, count: 1},
    {mesh: caster, casterKey: sharedObject, casterSubKey: '1:1:2', worldMatrix: idMat, first: 1, count: 2},
  ];
  for (let i = 0; i < 3; i++) {
    const f = owner.capture(cam, {frameIndex: i});
    owner.render(f, draws);
  }
  assert.equal(owner.csm3Diagnostics.workingAtlasAllocated, false, 'multi-group static mesh must not falsely demote');
  assert.equal(owner.csm3Diagnostics.staticCascadeRebuilds, 3);
  assert.equal(owner.csm3Diagnostics.staticCascadeHits, 6);
  owner.dispose();
});

test('a fitted map leaving the cached receiver area restores full coverage once',async t=>{
  const {device}=createMockShadowDevice();
  const light=new THREE.DirectionalLight();
  light.position.set(5,10,5);light.updateMatrixWorld();light.target.updateMatrixWorld();
  const owner=await createGpuThreeShadow(device,light,{three:THREE,filter:'pcss',texelSnap:true,
    synthesized:true,staticCache:true,overrideBias:0});
  const camera=new THREE.PerspectiveCamera(60,1,.1,32);
  const boxes=new THREE.InstancedMesh(new THREE.BoxGeometry(),new THREE.MeshBasicMaterial(),1024);
  const geo=createGpuBufferGeometry(device,boxes.geometry),instances=createGpuInstanceAttributes(device,boxes);
  t.after(()=>{owner.dispose();instances.dispose();geo.dispose();});
  const mesh=await owner.addMesh(geo,{instances});
  function render(scale){
    const frame=owner.capture(camera,{fitSunDistance:32,receiverClip:new THREE.Matrix4().makeScale(scale,scale,scale).elements});
    assert.ok(frame.receivers);
    owner.render(frame,[{mesh,trimInstances:true,first:0,count:36,worldMatrix:boxes.matrixWorld.elements}]);
    return owner.renderCount;
  }
  assert.deepEqual([render(2),render(2),render(.02),render(.01)],[1,1,2,2]);
});

test('static shadow cache compares both transforms before large translations cancel', async t => {
  for (const moveLight of [false, true]) for (const x of [0, 2 ** 24]) {
    const d = geometryDevice(), light = new THREE.DirectionalLight();
    d.limits.maxTextureDimension2D = 8192;
    d.createTexture = desc => ({...desc, createView: view => view, destroy() {}});
    d.createSampler = desc => desc;
    const owner = await createGpuThreeShadow(d, light, {three: THREE, staticCache: true,
      filter: 'pcss', texelSnap: true, maxDraws: 4});
    const gpu = createGpuBufferGeometry(d, new THREE.BoxGeometry());
    t.after(() => { owner.dispose(); gpu.dispose(); });
    const mesh = await owner.addMesh(gpu, {alphaMode: 'OPAQUE'});
    const world = new THREE.Matrix4();
    function render(delta, force = false) {
      const a = moveLight ? x + delta : x;
      light.position.set(a, 0, 5);
      light.target.position.set(a, 0, 0);
      light.updateMatrixWorld();
      light.target.updateMatrixWorld();
      light.shadow.needsUpdate = force;
      world.makeTranslation(moveLight ? x : x + delta, 0, 0);
      owner.render(owner.capture(), [{mesh, worldMatrix: world.elements, first: 0, count: 36}]);
      const draw = d.snapshots.at(-1)[0];
      const buffer = draw.groups.get(0).group.entries[0].resource.buffer;
      return new Float32Array(draw.contents.get(buffer).buffer).slice(0, 16);
    }
    let prior = render(0);
    for (const delta of [.5, -.5, 2]) {
      const renders = owner.renderCount, hits = owner.cachedHitCount;
      const moved = render(delta);
      const again = render(delta);
      const forced = render(delta, true);
      const label = `${moveLight ? 'light' : 'caster'} at ${x} + ${delta}`;
      assert.notEqual(forced[12], prior[12], label);
      assert.deepEqual(moved, forced, label);
      assert.deepEqual(again, forced, label);
      assert.equal(owner.renderCount, renders + 2, label);
      assert.equal(owner.cachedHitCount, hits + 1, label);
      prior = forced;
    }
    await owner.whenIdle();
  }
});

test('createGpuThreeShadow standard staticCache (non-CSM3) still skips redundant depth passes', async () => {
  const mock = createMockShadowDevice();
  const light = new THREE.DirectionalLight(0xffffff, 1.5);
  light.position.set(5, 10, 5);
  light.shadow.mapSize.set(512, 512);
  light.updateMatrixWorld();
  light.target.updateMatrixWorld();

  const owner = await createGpuThreeShadow(mock.device, light, {
    three: THREE,
    filter: 'pcss',
    texelSnap: true,
    staticCache: true,
  });

  const f0 = owner.capture();
  owner.render(f0, []);
  assert.equal(owner.renderCount, 1);
  assert.equal(owner.cachedHitCount, 0);
  const submitsAfter0 = mock.depthSubmits;

  const f1 = owner.capture();
  owner.render(f1, []);
  assert.equal(owner.renderCount, 1);
  assert.equal(owner.cachedHitCount, 1);
  assert.equal(mock.depthSubmits, submitsAfter0);

  light.position.set(-8, 12, 3);
  light.updateMatrixWorld();
  const f2 = owner.capture();
  owner.render(f2, []);
  assert.equal(owner.renderCount, 2);
  assert.ok(mock.depthSubmits > submitsAfter0);

  owner.dispose();
});

test('3-Layer texture_depth_2d_array Auto-CSM3 + Temporal IGN PCSS shader compiles cleanly on real Apple Metal-3 GPU', async () => {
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
      {name: 'csm3_temporal_pcss_array', code: wgsl, vertexEntryPoints: ['vs'], fragmentEntryPoints: ['fs']},
      {name: 'daylight_pcss', code: projectedShadowWgsl(0)},
      {name: 'spot_pcss_array', code: projectedShadowWgsl(0, false, false, true)},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result[0].ok, true, `CSM3 PCSS shader failed: ${JSON.stringify(val.result[0])}`);
    assert.equal(val.result.length, 3);
    for (const mod of val.result.slice(1)) assert.equal(mod.ok, true, JSON.stringify(mod));
  } finally {
    await session.close();
  }
});

test('Studio sun follows both axes of a uniformly sampled spherical emitter',async t=>{
  const session=await launchChromeWebGpuSession({requireHardware:true});
  try{
    const check=await session.runGpuScript(`async ({device},code)=>{
      const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{
        module:device.createShaderModule({code}),entryPoint:'evaluate'}});
      const out=device.createBuffer({size:128*4,usage:132}),read=device.createBuffer({size:128*4,usage:9});
      const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:[{binding:0,resource:{buffer:out}}]}));
      pass.dispatchWorkgroups(2);pass.end();enc.copyBufferToBuffer(out,0,read,0,128*4);
      device.queue.submit([enc.finish()]);await read.mapAsync(1);
      const values=Array.from(new Float32Array(read.getMappedRange()));
      read.unmap();read.destroy();out.destroy();return values;
    }`,SOLAR_DISC_WGSL+`
      @group(0) @binding(0) var<storage,read_write> out:array<f32>;
      @compute @workgroup_size(64) fn evaluate(@builtin(global_invocation_id) id:vec3u){
        let i=id.x;
        let z=array<f32,4>(0.1,0.25,0.5,1.0)[i/32u];
        let x=sqrt(1.0-z*z);
        let v=vec3f(x,0,z);
        let a2=pow(array<f32,4>(.0525,.08,.125,.15)[(i/8u)%4u],4.0);
        let angle=array<f32,4>(0,.0045,-.009,.45)[i%4u];
        let side=select(vec3f(z,0,x),vec3f(0,1,0),(i&4u)!=0);
        let h=normalize(v+cos(angle)*vec3f(-x,0,z)+sin(angle)*side);
        out[i]=f3d_sun_ggx(vec3f(0,0,1),v,h,dot(v,h),a2,.0045,-1);
      }`);
    assert.equal(check.ok,true,JSON.stringify(check));
    // Integrate directions on the sphere, independently of the shader's
    // projected ellipse. Compare in units of each central peak.
    const {cos,sin,sqrt,PI}=Math;
    let peak,maxError=0,skipped=0;
    for(const [i,value] of check.result.entries()){
      const z=[.1,.25,.5,1][i>>5], x=sqrt(1-z*z), a2=[.0525,.08,.125,.15][(i>>3)&3]**4;
      const angle=[0,.0045,-.009,.45][i%4], c=cos(angle),s=sin(angle);
      if(value===-1){assert.equal(angle,.45);skipped++;continue;}
      let sum=0;
      for(let j=0;j<32768;j++){
        const w=1-(1-cos(.0045))*(j+.5)/32768, r=sqrt(1-w*w), p=j*2.399963229728653;
        const u=w*c+r*sin(p)*s, v=w*s-r*sin(p)*c, b=r*cos(p);
        const hx=x-x*u+z*(i&4?b:v), hy=i&4?v:b, hz=z+z*u+x*(i&4?b:v);
        const d2=(hx*hx+hy*hy)/(hx*hx+hy*hy+hz*hz);
        sum+=a2/(PI*(a2+(1-a2)*d2)**2);
      }
      if(angle===0)peak=sum/32768;
      maxError=Math.max(maxError,Math.abs(sum/32768-value)/peak);
      assert.ok(value>=0 && maxError<.006,JSON.stringify({i,value,maxError}));
    }
    assert.ok(skipped>0);
    t.diagnostic(JSON.stringify({maxError,skipped}));
  }finally{await session.close();}
});

for(const tileSize of [64,128])
test(`reused Studio sun tiles (${tileSize}) agree with full PCSS across boundaries, slopes and depth redraws`,async()=>{
  const src=readFileSync(new URL('./animation_shadow_receiver.mjs',import.meta.url));
  const session=await launchChromeWebGpuSession({requireHardware:true});
  try{
    const check=await session.runGpuScript(`async ({device},url)=>{
      const {createShadowTiles,TILED_SHADOW_BYTES,projectedShadowWgsl}=await import(url);
      const summarize=createShadowTiles(device,${tileSize});
      const depth=device.createTexture({format:'depth32float',size:[1024,1024],usage:20});
      const view=depth.createView(),sampler=device.createSampler({compare:'less-equal',minFilter:'linear',magFilter:'linear'});
      const buffer=device.createBuffer({size:${tileSize}===64?TILED_SHADOW_BYTES:224,usage:200});
      const result=device.createBuffer({size:65536,usage:132}),read=device.createBuffer({size:65536,usage:9});
      const shader=device.createShaderModule({code:projectedShadowWgsl(0,true,false,false,${tileSize})+\`
        struct Light {view_z:vec4f}
        var<private> lighting:Light;
        @group(0) @binding(0) var<storage,read_write> values:array<f32>;
        @compute @workgroup_size(8,8)
        fn compare(@builtin(global_invocation_id) id:vec3u){
          f3d_frag_coord=vec2f(id.xy)+0.5;
          let xy=(f3d_frag_coord-64.0)/64.0;
          let n=normalize(vec3f(xy.y*2.0,0.03,1.0));
          values[id.x+128u*id.y]=projected_shadow(vec3f(xy,0.6),n);
        }
        @vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
          return vec4f(vec2f(f32(i&1u),f32(i>>1u))*4.0-1.0,0.2,1);
        }\`});
      const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'compare'}});
      const caster=await device.createRenderPipelineAsync({layout:'auto',vertex:{module:shader,entryPoint:'vs'},
        depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'always'}});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:result}},{binding:1,resource:{buffer}},
        {binding:2,resource:view},{binding:3,resource:sampler}]});
      const flags=[],changes=[],ranges=[];
      for(const edge of [513,769,575]){
        const snapshot=Object.freeze({view,width:1024,height:1024});
        let original;
        for(let iteration=0;iteration<3;iteration++){
          const enc=device.createCommandEncoder(),words=new Float32Array(56);
          if(!iteration){
            const p=enc.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view,
              depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'store'}});
            p.setPipeline(caster);p.setScissorRect(0,0,edge,1024);p.draw(3);p.end();
          }
          words.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,.0001,.002,.75,1/1024,1/1024,3,6]);
          if(edge===575)words[22]=5;
          const tiled=summarize(enc,buffer,snapshot,words);flags.push(Number(words[23]===10));
          device.queue.writeBuffer(buffer,0,words,0,tiled?24:words.length);
          const pass=enc.beginComputePass();
          pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(16,16);pass.end();
          enc.copyBufferToBuffer(result,0,read,0,65536);device.queue.submit([enc.finish()]);
          await read.mapAsync(1);
          const data=new Float32Array(read.getMappedRange());
          if(!iteration){original=data.slice();ranges.push([Math.min(...data),Math.max(...data),data[64*128+80]]);}
          else changes.push(data.reduce((n,x,i)=>n+Number(x!==original[i]),0));
          read.unmap();
        }
      }
      for(const item of [depth,buffer,result,read])item.destroy();
      return {flags,changes,ranges};
    }`,'data:text/javascript;base64,'+src.toString('base64'));
    assert.equal(check.ok,true,JSON.stringify(check));
    assert.deepEqual(check.result.flags,[0,1,1,0,1,1,0,1,1]);
    assert.deepEqual(check.result.ranges,[[.25,1,1],[.25,1,.25],[.25,1,1]]);
    assert.deepEqual(check.result.changes,[0,0,0,0,0,0]);
  }finally{await session.close();}
});

test('cached spot layers erase old bounds, add new casters and conservatively handle missing bounds', async () => {
  const mock = createMockShadowDevice();
  const spots = [-4, 0, 4].map((x, lightIndex) => {
    const source = new THREE.SpotLight(0xffffff, 1, 8, Math.PI / 8);
    source.position.set(x, 0, 3);
    source.target.position.set(x, 0, 0);
    source.updateMatrixWorld(); source.target.updateMatrixWorld();
    return {source, lightIndex};
  });
  const owner = await createGpuThreeShadow(mock.device, spots[0].source,
    {three: THREE, synthesized: true, staticCache: true, spotLayers: true});
  try {
    const matrix = new THREE.Matrix4().elements;
    const mesh = await owner.addMesh(makeFakeDeformer(mock.device, matrix), {});
    const submit = (draws, frame = owner.capture(null, {spots})) => {
      const before = mock.depthSubmits;
      owner.render(frame, draws);
      return mock.depthSubmits - before;
    };
    const sphere = [-4,0,0,.1];
    const left = {mesh, worldSphere:sphere, worldMatrix:new THREE.Matrix4().makeTranslation(-4,0,0).elements};
    assert.equal(submit([left]), 3);
    assert.equal(submit([left]), 0);
    const queued = owner.capture(null, {spots});
    spots[1].source.shadow.needsUpdate = true;
    assert.equal(submit([left], queued), 0, 'a later refresh cannot change an already captured frame');
    const refresh = owner.capture(null, {spots});
    spots[1].source.shadow.needsUpdate = false;
    assert.equal(submit([left], refresh), 1, 'honor the captured refresh on just that layer');
    assert.equal(submit([left]), 0);
    sphere[0] = 0; // callers may recycle a bounds array
    const center = {mesh, casterKey:{}, worldMatrix:matrix, worldSphere:sphere};
    assert.equal(submit([center]), 2, 'vacate left and fill center, leave right cached');
    assert.equal(submit([]), 1, 'erase center');
    assert.equal(submit([{mesh, casterKey:{}, worldMatrix:matrix}]), 3);
    assert.equal(submit([]), 3);
    assert.equal(submit([{mesh, casterKey:{}, worldMatrix:matrix, worldSphere:[,0,0,.1]}]), 3,
      'a missing coordinate is an unknown footprint');
  } finally { owner.dispose(); }
});

test('spotlight ranking follows visible receivers without changing the array owner or forward list', () => {
  const receiver = x => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial());
    mesh.position.x = x;
    mesh.updateMatrixWorld();
    return mesh;
  };
  const lamp = (x, power, z = 2) => {
    const s = new THREE.SpotLight(0xffffff, power, 4, Math.PI / 6);
    s.position.set(x, 0, z);
    s.target.position.x = x;
    s.updateMatrixWorld();
    s.target.updateMatrixWorld();
    return s;
  };
  const left = [lamp(-3, 6), lamp(-3, 5), lamp(-3, 4)];
  const right = [lamp(3, 3), lamp(3, 2), lamp(3, 1)];
  const away = lamp(3, 100);
  away.target.position.z = 5;
  away.target.updateMatrixWorld();
  const nodes = [...left, ...right, away, lamp(3, 200, 12), receiver(-3), receiver(3)];
  const order = nodes.slice();
  function select(camera, x) {
    camera.position.set(x, 0, 2);
    camera.updateMatrixWorld();
    const receiverFrustum = new THREE.Frustum().setFromProjectionMatrix(
      new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    const plan = planAutoShadowStaging(nodes, {stagingMode: 'full', spotLayers: true, camera, receiverFrustum, three: THREE});
    assert.equal(plan.spotOwner, left[0]);
    return plan.spots.map(s => s.id);
  }
  // Both groups are on screen. Projected area outweighs raw intensity.
  const wide = new THREE.PerspectiveCamera(160, 1, .1, 100);
  assert.deepEqual(select(wide, 3), right.map(s => s.id));
  assert.deepEqual(select(wide, -3), left.map(s => s.id));
  // Equal projected area in orthographic mode. Only the right group is visible.
  assert.deepEqual(select(new THREE.OrthographicCamera(-2, 2, 2, -2, .1, 100), 3), right.map(s => s.id));
  assert.deepEqual(nodes, order);
  const moving = nodes.at(-1);
  moving.position.x = -3;
  moving.updateMatrixWorld();
  assert.deepEqual(select(wide, 3), left.map(s => s.id));
  // A visible receiver after the first 64 meshes must still influence ranking.
  for (let i = 0; i < 64; i++) nodes.push(receiver(-3));
  nodes.push(receiver(3));
  assert.deepEqual(select(new THREE.OrthographicCamera(-2, 2, 2, -2, .1, 100), 3), right.map(s => s.id));
});

test('F3D-VQ2.7 unit: non-mutating Shadows-by-Default Auto-Stager policy matrix, exclusions, maxDraws cap & interior guard', () => {
  // 1. Visual staging resolution respects parity strictly
  assert.equal(resolveVisualStaging(undefined, 'parity'), 'none');
  assert.equal(resolveVisualStaging('full', 'parity'), 'none');
  assert.equal(resolveVisualStaging(undefined, 'studio'), 'full');
  assert.equal(resolveVisualStaging('none', 'studio'), 'none');
  assert.equal(resolveVisualStaging('shadows', 'cinematic'), 'shadows');
  assert.throws(() => resolveVisualStaging('bogus', 'studio'), RangeError);

  const cam = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 200);
  cam.position.set(0, 2, 10);
  cam.lookAt(0, 0, 0);
  cam.updateMatrixWorld(true);

  // 2. Zero-shadow bare scene: synthesizes CSM3 for brightest DirectionalLight without mutating JS
  const dimDir = new THREE.DirectionalLight(0x888888, 0.5);
  dimDir.position.set(-5, 10, 5);
  const brightDir = new THREE.DirectionalLight(0xffffff, 2.5);
  brightDir.name = 'PrimarySun';
  brightDir.position.set(10, 15, 10);
  const floor = new THREE.Mesh(new THREE.BoxGeometry(10, 0.2, 10), new THREE.MeshStandardMaterial({color: 0xcccccc}));
  const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 2, 1), new THREE.MeshStandardMaterial({color: 0xcc6644}));
  cube.position.set(0, 1, 0);
  const hidden = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
  hidden.visible = false;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial());
  const helper = new THREE.AxesHelper(2);
  const glass = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({transparent: true, opacity: 0.4}));
  const unlit = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({color: 0xff0000}));
  const skyDome = new THREE.Mesh(new THREE.SphereGeometry(500, 12, 8), new THREE.MeshStandardMaterial({side: THREE.BackSide}));
  for (const o of [dimDir, brightDir, floor, cube, hidden, sprite, helper, glass, unlit, skyDome]) o.updateMatrixWorld(true);

  const nodes = [dimDir, brightDir, floor, cube, hidden, sprite, helper, glass, unlit, skyDome];
  const nonePlan = planAutoShadowStaging(nodes, {stagingMode: 'none', rendererShadowMapEnabled: false, camera: cam, three: THREE});
  assert.equal(nonePlan.active, false);

  const synthPlan = planAutoShadowStaging(nodes, {stagingMode: 'full', rendererShadowMapEnabled: false, camera: cam, three: THREE});
  assert.equal(synthPlan.active, true);
  assert.equal(synthPlan.synthesized, true);
  assert.equal(synthPlan.light, brightDir);
  assert.equal(synthPlan.useCsm3, true);
  assert.equal(synthPlan.mapSize, 1024);
  assert.equal(synthPlan.provenance.shadows.light, 'PrimarySun');
  assert.equal(synthPlan.provenance.shadows.cascades, 3);
  assert.equal(synthPlan.provenance.shadows.detectionMode, 'heuristic-default-equality');
  assert.equal(synthPlan.casters.has(floor), true);
  assert.equal(synthPlan.casters.has(cube), true);
  assert.equal(synthPlan.casters.has(hidden), false);
  assert.equal(synthPlan.casters.has(glass), false);
  assert.equal(synthPlan.casters.has(unlit), false);
  assert.equal(synthPlan.casters.has(skyDome), false);
  assert.equal(synthPlan.provenance.excluded.byReason.hidden, 1);
  assert.equal(synthPlan.provenance.excluded.byReason['non-mesh'], 1);
  assert.equal(synthPlan.provenance.excluded.byReason.helper, 1);
  assert.equal(synthPlan.provenance.excluded.byReason.transparent, 1);
  assert.equal(synthPlan.provenance.excluded.byReason.unlit, 1);
  assert.equal(synthPlan.provenance.excluded.byReason['sky-shell'], 1);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(2000, 2000), new THREE.MeshPhongMaterial({depthWrite: false}));
  ground.rotation.x = -Math.PI / 2;
  ground.updateMatrixWorld(true);
  const single = planAutoShadowStaging([brightDir, cube, floor, ground, skyDome], {
    stagingMode: 'full', allowCsm3: false, camera: cam, three: THREE,
  });
  assert.equal(single.provenance.shadows.cascades, 1);
  assert.equal(single.receivers.has(ground), true);
  assert.equal(single.casters.has(ground), false);
  assert.equal(single.receivers.has(skyDome), false);
  assert.equal(single.casters.has(cube), true);
  // A small prop must not turn a full-size facade into a sky shell.
  const building = new THREE.Mesh(new THREE.BoxGeometry(160, 200, 80), new THREE.MeshStandardMaterial());
  building.position.set(0, 100, -160);
  building.updateMatrixWorld(true);
  const street = planAutoShadowStaging([brightDir, cube, hidden, building], {
    stagingMode: 'full', camera: cam, three: THREE,
  });
  assert.equal(street.receivers.has(building), true);
  assert.equal(street.casters.has(building), true);
  assert.equal(street.casters.has(cube), true);
  assert.equal(street.casters.has(hidden), false);
  // Strict JS immutability!
  assert.equal(brightDir.castShadow, false);
  assert.equal(brightDir.shadow.mapSize.x, 512);
  assert.equal(brightDir.shadow.bias, 0);
  assert.equal(cube.castShadow, false);
  assert.equal(floor.receiveShadow, false);

  // 3. App explicitly enabled shadows: untouched defaults upgraded, custom settings preserved
  const expDir = new THREE.DirectionalLight(0xffffff, 2.0);
  expDir.castShadow = true;
  const defUntouched = detectUntouchedShadowDefaults(expDir);
  assert.equal(defUntouched.mapSizeUntouched, true);
  assert.equal(defUntouched.cameraUntouched, true);
  assert.equal(defUntouched.biasUntouched, true);
  assert.equal(defUntouched.detectionMode, 'heuristic-default-equality');
  const explicitCaster = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
  explicitCaster.castShadow = true;
  const expPlan = planAutoShadowStaging([expDir, explicitCaster, floor], {
    stagingMode: 'full', rendererShadowMapEnabled: true, camera: cam, three: THREE,
  });
  assert.equal(expPlan.synthesized, false);
  assert.equal(expPlan.preserveExplicitCasters, true);
  assert.equal(expPlan.mapSize, 1024);

  // Customized mapSize=2048 & bias=-0.002 are preserved!
  expDir.shadow.mapSize.set(2048, 2048);
  expDir.shadow.bias = -0.002;
  const customPlan = planAutoShadowStaging([expDir, explicitCaster], {
    stagingMode: 'full', rendererShadowMapEnabled: true, camera: cam, three: THREE,
  });
  assert.equal(customPlan.mapSize, 2048);
  assert.equal(customPlan.overrideBias, null);

  // 4. SpotLight-only scene synthesizes top-1 SpotLight (single frustum, 1024)
  const spot1 = new THREE.SpotLight(0xffffff, 1.0);
  const spot2 = new THREE.SpotLight(0xffffff, 4.0);
  spot2.name = 'HeroSpot';
  const spotPlan = planAutoShadowStaging([spot1, spot2, cube, floor], {
    stagingMode: 'full', rendererShadowMapEnabled: false, camera: cam, three: THREE,
  });
  assert.equal(spotPlan.active, true);
  assert.equal(spotPlan.synthesized, true);
  assert.equal(spotPlan.light, spot2);
  assert.equal(spotPlan.useCsm3, false);
  assert.equal(spotPlan.mapSize, 1024);
  assert.equal(spotPlan.provenance.shadows.cascades, 1);

  // 5. Unlit-only scene -> do nothing
  const unlitPlan = planAutoShadowStaging([brightDir, unlit], {
    stagingMode: 'full', rendererShadowMapEnabled: false, camera: cam, three: THREE,
  });
  assert.equal(unlitPlan.active, false);

  // 6. maxDraws solid-angle cap prevents THREE_SHADOW_LIMIT overflow
  const manyMeshes = [];
  for (let i = 0; i < 12; i++) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(1 + (i === 0 ? 4 : 0), 1, 1), new THREE.MeshStandardMaterial());
    m.position.set(0, 0, i * 2); // closest/largest at i=0
    m.updateMatrixWorld(true);
    manyMeshes.push(m);
  }
  const cappedPlan = planAutoShadowStaging([brightDir, ...manyMeshes], {
    stagingMode: 'full', rendererShadowMapEnabled: false, maxDraws: 4, camera: cam, three: THREE,
  });
  assert.equal(cappedPlan.casters.size, 4);
  assert.equal(cappedPlan.provenance.excluded.byReason['max-draws-cap'], 8);
  assert.equal(cappedPlan.casters.has(manyMeshes[0]), true, 'largest solid-angle caster must survive cap');

  // 7. Interior-occlusion guard suppresses overhead ceiling slab while keeping furniture!
  const roomCam = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 50);
  roomCam.position.set(0, 1.5, 2.5);
  roomCam.updateMatrixWorld(true);
  const rFloor = new THREE.Mesh(new THREE.BoxGeometry(8, 0.2, 8), new THREE.MeshStandardMaterial());
  rFloor.position.set(0, 0, 0);
  const rCeil = new THREE.Mesh(new THREE.BoxGeometry(8, 0.2, 8), new THREE.MeshStandardMaterial());
  rCeil.position.set(0, 3.2, 0);
  const rTable = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.8, 1.5), new THREE.MeshStandardMaterial());
  rTable.position.set(0, 0.4, 0);
  for (const o of [rFloor, rCeil, rTable]) o.updateMatrixWorld(true);

  const preGuard = planAutoShadowStaging([brightDir, rFloor, rCeil, rTable], {
    stagingMode: 'full', rendererShadowMapEnabled: false, camera: roomCam, interiorGuardActive: false, three: THREE,
  });
  assert.equal(preGuard.cameraInsideCasterBounds, true);
  assert.equal(preGuard.casters.has(rCeil), true);

  const postGuard = planAutoShadowStaging([brightDir, rFloor, rCeil, rTable], {
    stagingMode: 'full', rendererShadowMapEnabled: false, camera: roomCam, interiorGuardActive: true, three: THREE,
  });
  assert.equal(postGuard.suppressed, 'interior-occlusion-guard');
  assert.equal(postGuard.provenance.shadows.suppressed, 'interior-occlusion-guard');
  assert.equal(postGuard.casters.has(rCeil), false, 'overhead ceiling slab must be suppressed');
  assert.equal(postGuard.casters.has(rTable), true, 'interior furniture must remain a shadow caster');
});

test('Automatic shadow bounds agree with transformed corners under shear and reflection', () => {
  const camera = new THREE.PerspectiveCamera();
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  const box = new THREE.BoxGeometry(2, 3, 5).translate(2, -1, 3);
  const mesh = new THREE.Mesh(box, new THREE.MeshStandardMaterial());
  mesh.matrixWorld.set(-2, .25, .5, 17, .3, 1.5, -.4, 6, .7, -.5, -1.25, -11, 0, 0, 0, 1);
  box.computeBoundingBox();
  const world = box.boundingBox.clone().applyMatrix4(mesh.matrixWorld);
  for (const axis of ['x', 'y', 'z']) for (const sign of [-1, 1]) {
    const face = (sign < 0 ? world.min : world.max)[axis];
    for (const offset of [.049, .051]) {
      world.getCenter(camera.position);
      camera.position[axis] = face + offset * sign;
      camera.updateMatrixWorld(true);
      const plan = planAutoShadowStaging([sun, mesh], {camera, three: THREE, stagingMode: 'full'});
      assert.equal(plan.cameraInsideCasterBounds, offset < .05, `${axis} face ${sign} at ${offset}`);
    }
  }
  box.dispose();
  mesh.material.dispose();
});

test('F3D-VQ2.8 unit: bimodal-alpha classifier, conservative admission, cascade static-vs-temporal hash & shadow-terminator offset', async () => {
  // 1. Bimodal foliage cutout texture (~45% transparent, ~45% opaque, ~10% soft edge) -> ADMIT
  const makeRgbaDataTex = (w, h, alphaFn) => {
    const data = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        data[i] = 64; data[i + 1] = 180; data[i + 2] = 64;
        data[i + 3] = Math.round(Math.max(0, Math.min(1, alphaFn(x / (w - 1), y / (h - 1)))) * 255);
      }
    }
    return new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  };

  const leafTex = makeRgbaDataTex(64, 64, (u, v) => {
    const r = Math.hypot(u - 0.5, v - 0.5);
    if (r < 0.34) return 1.0;
    if (r > 0.38) return 0.0;
    return 1.0 - (r - 0.34) / 0.04;
  });
  const leafHist = classifyBimodalAlphaTexture(leafTex);
  assert.equal(leafHist.admitted, true, `expected leaf cutout admitted, got ${JSON.stringify(leafHist)}`);
  assert.ok(leafHist.bimodalRatio >= 0.85, `bimodalRatio=${leafHist.bimodalRatio}`);

  // 2. Frosted 50% translucent glass texture -> REJECT (zero stipple!)
  const glassTex = makeRgbaDataTex(32, 32, () => 0.5);
  const glassHist = classifyBimodalAlphaTexture(glassTex);
  assert.equal(glassHist.admitted, false);
  assert.equal(glassHist.bimodalRatio, 0);

  // 3. Smooth smoke gradient texture (uniform ramp 0..1 -> only 20% <0.1 or >0.9) -> REJECT
  const smokeTex = makeRgbaDataTex(64, 64, (u) => u);
  const smokeHist = classifyBimodalAlphaTexture(smokeTex);
  assert.equal(smokeHist.admitted, false);
  assert.ok(smokeHist.bimodalRatio < 0.30, `smoke bimodalRatio=${smokeHist.bimodalRatio}`);

  // 4. Uniformly opaque RGBA texture -> REJECT (must have real cutout holes)
  const solidTex = makeRgbaDataTex(32, 32, () => 1.0);
  const solidHist = classifyBimodalAlphaTexture(solidTex);
  assert.equal(solidHist.admitted, false);
  assert.equal(solidHist.reason, 'uniformly-opaque');

  // 5. Conservative material admission (zero JS mutation!)
  const maskMat = new THREE.MeshStandardMaterial({ map: leafTex, alphaTest: 0.5, side: THREE.DoubleSide });
  const leafBlendMat = new THREE.MeshStandardMaterial({ map: leafTex, transparent: true, side: THREE.DoubleSide });
  const glassBlendMat = new THREE.MeshStandardMaterial({ map: glassTex, transparent: true, opacity: 0.45, side: THREE.DoubleSide });
  const smokeBlendMat = new THREE.MeshStandardMaterial({ map: smokeTex, transparent: true, side: THREE.DoubleSide });
  const additiveMat = new THREE.MeshStandardMaterial({ map: leafTex, transparent: true, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  const uiMat = new THREE.MeshStandardMaterial({ map: leafTex, transparent: true, depthTest: false, side: THREE.DoubleSide });
  const optOutMat = new THREE.MeshStandardMaterial({ map: leafTex, transparent: true, side: THREE.DoubleSide, userData: { f3dHashedAlpha: false } });
  const optInMat = new THREE.MeshStandardMaterial({ map: smokeTex, transparent: true, side: THREE.DoubleSide, userData: { f3dHashedAlpha: true } });

  assert.equal(classifyHashedAlphaMaterial(maskMat, THREE, { enabled: false, taaActive: true }).mode, 'none');
  assert.equal(classifyHashedAlphaMaterial(maskMat, THREE, { enabled: true, taaActive: true }).mode, 'mask');
  assert.equal(classifyHashedAlphaMaterial(leafBlendMat, THREE, { enabled: true, taaActive: true }).mode, 'bimodal-blend');
  assert.equal(classifyHashedAlphaMaterial(leafBlendMat, THREE, { enabled: true, taaActive: false }).mode, 'none', 'TAA-off must never admit BLEND to stippled hashed alpha');
  assert.equal(classifyHashedAlphaMaterial(glassBlendMat, THREE, { enabled: true, taaActive: true }).mode, 'none');
  assert.equal(classifyHashedAlphaMaterial(smokeBlendMat, THREE, { enabled: true, taaActive: true }).mode, 'none');
  assert.equal(classifyHashedAlphaMaterial(additiveMat, THREE, { enabled: true, taaActive: true }).mode, 'none');
  assert.equal(classifyHashedAlphaMaterial(uiMat, THREE, { enabled: true, taaActive: true }).mode, 'none');
  assert.equal(classifyHashedAlphaMaterial(optOutMat, THREE, { enabled: true, taaActive: true }).mode, 'none');
  assert.equal(classifyHashedAlphaMaterial(optInMat, THREE, { enabled: true, taaActive: true }).mode, 'bimodal-blend');

  // Verify zero mutation of JS properties
  assert.equal(leafBlendMat.transparent, true);
  assert.equal(leafBlendMat.alphaTest, 0);
  assert.equal(glassBlendMat.transparent, true);

  // 6. Static-vs-temporal shadow cascade flag check
  assert.equal(resolveShadowCascadeHashedAlphaFrame(0, { hashedAlpha: false, frameIndex: 7 }), null);
  assert.equal(resolveShadowCascadeHashedAlphaFrame(0, { hashedAlpha: true, csm3Temporal: true, taaEnabled: true, frameIndex: 7 }), 7);
  assert.equal(resolveShadowCascadeHashedAlphaFrame(1, { hashedAlpha: true, csm3Temporal: true, taaEnabled: true, frameIndex: 7 }), -1, 'cascade 1 must use static hash (-1)');
  assert.equal(resolveShadowCascadeHashedAlphaFrame(2, { hashedAlpha: true, csm3Temporal: true, taaEnabled: true, frameIndex: 7 }), -1, 'cascade 2 must use static hash (-1)');
  assert.equal(resolveShadowCascadeHashedAlphaFrame(0, { hashedAlpha: true, csm3Temporal: true, taaEnabled: false, frameIndex: 7 }), -1);
  assert.equal(resolveShadowCascadeHashedAlphaFrame(0, { hashedAlpha: true, csm3Temporal: true, taaEnabled: true, taaResetFrame: true, frameIndex: 7 }), -1);

  // 7. Effective coverage remapping preserves 50% contour for arbitrary alphaTest
  assert.equal(hashedAlphaEffectiveCoverage(0.5, 0.0), 0.5);
  assert.equal(hashedAlphaEffectiveCoverage(0.5, 0.5), 0.5);
  assert.ok(Math.abs(hashedAlphaEffectiveCoverage(0.2, 0.2) - 0.5) < 1e-6);
  assert.ok(Math.abs(hashedAlphaEffectiveCoverage(0.8, 0.8) - 0.5) < 1e-6);
  assert.equal(hashedAlphaEffectiveCoverage(0.0, 0.2), 0);
  assert.equal(hashedAlphaEffectiveCoverage(1.0, 0.8), 1);

  // 8. Chiang-Li-Burley smooth shadow-terminator offset sanity
  const flatOff = computeShadowTerminatorOffset([0, 1, 0], [0, 1, 0], 0.01, 0.01, 1.5);
  assert.deepEqual(flatOff, [0, 0, 0], 'offset must be exact 0 when N_geom == N_smooth');
  const zeroDnOff = computeShadowTerminatorOffset([0.2, 0.98, 0], [0, 1, 0], 0.01, 0.0, 1.5);
  assert.deepEqual(zeroDnOff, [0, 0, 0], 'offset must be 0 when dn_len == 0');
  const curvedOff = computeShadowTerminatorOffset([0.342, 0.9397, 0], [0, 1, 0], 0.01, 0.01, 1.5);
  assert.ok(curvedOff[0] > 0 && curvedOff[1] > 0, `expected outward + tangent lift, got ${curvedOff}`);
  assert.ok(Math.hypot(...curvedOff) > 0.01 && Math.hypot(...curvedOff) < 0.5, `bounded lift=${Math.hypot(...curvedOff)}`);

  // 9. Parity preset strictly disables both features
  const parityPreset = resolveVisualPreset('parity');
  const studioPreset = resolveVisualPreset('studio');
  assert.equal(parityPreset.material.hashedAlpha, false);
  assert.equal(parityPreset.material.shadowTerminatorOffset, 0);
  assert.equal(studioPreset.material.hashedAlpha, true);
  assert.ok(studioPreset.material.shadowTerminatorOffset > 0);

  // 10. Real Apple Metal-3 GPU compilation check for hashed alpha + terminator WGSL
  const wgsl = `
${HASHED_ALPHA_3D_WGSL}
${SHADOW_TERMINATOR_OFFSET_WGSL}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let h = f3d_hashed_alpha_3d(vec3<f32>(pos.xy * 0.01, 0.5), pos.xy, 0.01, 3.0);
  let a = f3d_hashed_alpha_effective(0.6, 0.5);
  let off = f3d_shadow_terminator_offset(normalize(vec3<f32>(0.3, 0.95, 0.0)), vec3<f32>(0.0, 1.0, 0.0), 0.01, 0.01, 1.5);
  return vec4<f32>(h, a, length(off), 1.0);
}
`;
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'hashed_alpha_and_terminator', code: wgsl, vertexEntryPoints: ['vs'], fragmentEntryPoints: ['fs']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result[0].ok, true, `Hashed alpha / terminator WGSL failed: ${JSON.stringify(val.result[0])}`);
  } finally {
    await session.close();
  }
});
