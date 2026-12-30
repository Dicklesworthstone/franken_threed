/** Authored material lighting through the retained builder and native owner.
 * Recording GPU checks cover source WGSL, bindings and FIFO capture, not pixels. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
function fixture(t, Material = T.MeshLambertNodeMaterial) {
  const device = geometryDevice(), captures = [], textures = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => {
    destination.texture.pixels = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice();
  };
  let configuration;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [64, 64], format: configuration.format, usage: 16}); }
  })};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const material = new Material(), object = new T.Mesh(new T.PlaneGeometry(), material);
  object.frustumCulled = false;
  const scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 5;
  const capture = renderer._captureNodeFrame;
  renderer._captureNodeFrame = function(request) {
    const frame = capture.call(this, request); if (frame) captures.push(frame); return frame;
  };
  t.after(() => { renderer.dispose(); material.dispose(); object.geometry.dispose(); });
  return {renderer, device, captures, textures, material, object, scene, camera};
}
const draws = f => f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const programs = f => f.captures.flatMap(frame => frame.draws ?? [])
  .filter(draw => draw.object === f.object || draw.binding?.object === f.object).map(draw => draw.binding.nodeProgram);
const entries = draw => [...draw.groups.values()].flatMap(({group}) => group.entries);
function uniformValues(draw) {
  return [...draw.groups.values()].flatMap(({group, offsets}) => {
    const bindings = group.layout.entries.filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding);
    return bindings.flatMap((binding, index) => {
      const resource = group.entries.find(entry => entry.binding === binding.binding).resource;
      const bytes = draw.contents.get(resource.buffer), offset = (resource.offset ?? 0) + (offsets[index] ?? 0);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)];
    });
  });
}
const contains = (haystack, needle) => haystack.some((_, index) => needle.every((value, offset) => haystack[index + offset] === value));
function assertSource(f, descriptor, sceneLights = []) {
  const builder = new T.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera;
  builder.lightsNode = N.lights(f.renderer.lighting.enabled ? sceneLights : []); builder.build();
  const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(descriptor.vertex), canonical(builder.vertexShader));
  assert.equal(canonical(descriptor.fragment), canonical(builder.fragmentShader));
}

for (const Material of [T.MeshLambertNodeMaterial, T.MeshLambertMaterial])
test(`${Material.name} selects explicit lights independently of scene membership, visibility and layers`, async t => {
  const f = fixture(t, Material), selected = new T.AmbientLight(new T.Color(.125, .25, .5), 2);
  const ignored = new T.Light(); f.scene.add(ignored);
  selected.visible = false; selected.layers.set(3);
  f.material.lightsNode = N.lights([selected]);
  await f.renderer.renderAsync(f.scene, f.camera);
  assertSource(f, programs(f)[0], [ignored]);
  assert.equal(draws(f).length, 1); assert.ok(contains(uniformValues(draws(f)[0]), [.25, .5, 1]));
  assert.equal(selected.parent, null, 'explicit light selection does not mutate scene ownership');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('authored irradiance, occlusion and environment contributors retain queued source uniforms and callbacks', async t => {
  const f = fixture(t, T.MeshStandardNodeMaterial), events = [];
  const irradiance = N.uniform(new T.Color(.125, .25, .5)).setName('authoredIrradiance').onObjectUpdate(frame => {
    assert.equal(frame.renderer, f.renderer); assert.equal(frame.scene, f.scene);
    assert.equal(frame.object, f.object); assert.equal(frame.material, f.material);
    events.push(irradiance.value.toArray()); return irradiance.value;
  });
  const occlusion = N.uniform(.375).setName('authoredOcclusion');
  const environment = N.uniform(new T.Color(.1875, .3125, .5625)).setName('authoredEnvironment');
  f.material.lightsNode = N.lights([new T.IrradianceNode(irradiance), new T.AONode(occlusion), new T.EnvironmentNode(environment)]);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const first = programs(f)[0]; assertSource(f, first);
  irradiance.value.setRGB(.625, .75, .875); occlusion.value = .8125;
  environment.value.setRGB(.4375, .6875, .9375); f.renderer.render(f.scene, f.camera);
  irradiance.value.setRGB(99, 99, 99); occlusion.value = 99; environment.value.setRGB(99, 99, 99);
  assert.deepEqual(events, [[.125, .25, .5], [.625, .75, .875]]);
  assert.equal(f.device.submissions.length, 0);
  await f.renderer.waitForGPU();
  const rendered = draws(f); assert.equal(rendered.length, 2); assert.equal(programs(f)[1], first);
  for (const [draw, color, ao, env] of [[rendered[0], [.125, .25, .5], .375, [.1875, .3125, .5625]],
    [rendered[1], [.625, .75, .875], .8125, [.4375, .6875, .9375]]]) {
    const values = uniformValues(draw); assert.ok(contains(values, color)); assert.ok(values.includes(ao));
    assert.ok(contains(values, env)); assert.ok(!values.includes(99));
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const Material of [T.MeshLambertNodeMaterial, T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
test(`${Material.name} light list edits and replacement graphs keep every previously accepted lighting packet`, async t => {
  const f = fixture(t, Material), first = new T.AmbientLight(new T.Color(.125, .25, .5));
  const second = new T.AmbientLight(new T.Color(.625, .75, .875)), list = [first];
  const root = f.material.lightsNode = N.lights(list);
  await f.renderer.init();
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  const key = f.material.customProgramCacheKey();
  list.splice(0, 1, second);
  draw();
  // LightsNode caches its key by node version. Invalidating only the
  // material leaves this RenderObject's original builder in place.
  f.material.needsUpdate = true;
  assert.equal(f.material.customProgramCacheKey(), key);
  draw();
  root.needsUpdate = true;
  f.material.needsUpdate = true;
  assert.notEqual(f.material.customProgramCacheKey(), key);
  draw();
  f.material.lightsNode = N.lights([new T.IrradianceNode(N.uniform(new T.Color(.1875, .3125, .5625)))]);
  draw();
  f.material.needsUpdate = true;
  draw();
  const selected = programs(f);
  first.color.setRGB(99, 99, 99); second.color.setRGB(99, 99, 99);
  await f.renderer.waitForGPU();
  assert.equal(draws(f).length, 6);
  assert.equal(selected[1], selected[0]); assert.equal(selected[2], selected[0]);
  assert.notEqual(selected[3], selected[0]); assert.equal(selected[4], selected[3]);
  assert.notEqual(selected[5], selected[3]);
  for (const [index, draw] of draws(f).entries()) {
    const color = index < 3 ? [.125, .25, .5] : index < 5 ? [.625, .75, .875] : [.1875, .3125, .5625];
    assert.ok(contains(uniformValues(draw), color), `light packet ${index}`);
  }
  assertSource(f, selected[5]); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('selected analytic lights keep updating after the slot is cleared until a scene change', async t => {
  const f = fixture(t), selected = new T.AmbientLight(new T.Color(.125, .25, .5));
  f.material.lightsNode = N.lights([selected]);
  f.scene.add(new T.DirectionalLight());
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  f.material.lightsNode = null;
  selected.color.setRGB(.625, .75, .875);
  f.renderer._nodes.nodeFrame.update();
  f.renderer.render(f.scene, f.camera);
  // A new user already sees the scene lights. Moving to a mixed render
  // list must leave the first object's selection and updates intact.
  const other = new T.Mesh(f.object.geometry, f.material);
  f.scene.add(other);
  f.renderer.render(f.scene, f.camera);
  f.scene.add(new T.AmbientLight(new T.Color(.1875, .3125, .5625)));
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const packets = draws(f);
  assert.equal(packets.length, 6);
  assert.ok(contains(uniformValues(packets[0]), [.125, .25, .5]));
  assert.ok(contains(uniformValues(packets[1]), [.625, .75, .875]));
  assert.ok(contains(uniformValues(packets[2]), [.625, .75, .875]));
  assert.ok(!contains(uniformValues(packets[3]), [.625, .75, .875]));
  for (const draw of packets.slice(4)) assert.ok(contains(uniformValues(draw), [.1875, .3125, .5625]));
});

for (const [sceneLighting, materialLighting] of [[false, true], [true, false], [false, false]])
test(`explicit lighting remains active with scene=${sceneLighting} and material=${materialLighting}`, async t => {
  const f = fixture(t), light = new T.AmbientLight(new T.Color(.125, .25, .5));
  f.material.lightsNode = N.lights([light]); f.material.lights = materialLighting;
  f.renderer.lighting.enabled = sceneLighting;
  await f.renderer.renderAsync(f.scene, f.camera);
  assertSource(f, programs(f)[0]); assert.ok(contains(uniformValues(draws(f)[0]), [.125, .25, .5]));
});

test('an explicit analytic light node retains its source shadow prerequisite outside the scene light list', async t => {
  const f = fixture(t), light = new T.DirectionalLight(0xffffff, 2);
  light.position.set(-2, 3, 4); light.updateMatrixWorld(); light.target.updateMatrixWorld();
  light.castShadow = true; light.shadow.mapSize.set(32, 16);
  f.material.colorNode = N.uniform(new T.Color(.5, .375, .25)).setName('selectedShadowReceiver');
  f.material.lightsNode = N.lights([new T.DirectionalLightNode(light)]);
  f.object.receiveShadow = f.object.castShadow = true;
  f.renderer.shadowMap.enabled = true; f.renderer.shadowMap.type = T.PCFShadowMap;
  t.after(() => light.dispose());
  await f.renderer.renderAsync(f.scene, f.camera);
  const passes = f.device.submissions.flat(2);
  const shadow = passes.find(pass => pass.desc.depthStencilAttachment?.view.texture.width === 32 && pass.draws.length);
  const receiver = passes.find(pass => pass !== shadow &&
    pass.draws.some(draw => draw.pipeline.fragment.module.code.includes('selectedShadowReceiver')));
  assert.ok(shadow); assert.ok(receiver); assert.ok(passes.indexOf(shadow) < passes.indexOf(receiver));
  const depth = shadow.desc.depthStencilAttachment.view.texture;
  assert.ok(receiver.draws.some(draw => entries(draw).some(entry => entry.resource?.texture === depth)));
  assert.equal(light.parent, null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('unsupported generated lighting resources fail before source updates or native GPU effects', async t => {
  const f = fixture(t), storage = N.storage(new T.StorageBufferAttribute(1, 1), 'float', 1);
  let updates = 0;
  f.material.colorNode = N.uniform(new T.Color()).onObjectUpdate(() => { updates++; });
  f.material.lightsNode = N.lights([new T.IrradianceNode(N.Fn(() => {
    storage.element(0).assign(.5); return N.vec3(1);
  })())]);
  await f.renderer.init();
  const allocations = f.textures.length;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(updates, 0); assert.equal(f.device.submissions.length, 0); assert.equal(f.device.writes.length, 0);
  assert.equal(f.textures.length, allocations); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('NodeMaterial and PointsNodeMaterial admit selective lights and ContextNode custom LightingModel graphs', async t => {
  class AddDiffuseModel extends T.LightingModel {
    direct({lightColor, reflectedLight}) { reflectedLight.directDiffuse.addAssign(lightColor); }
  }
  class ScaledDiffuseModel extends T.LightingModel {
    direct({lightColor, reflectedLight}) { reflectedLight.directDiffuse.addAssign(lightColor.mul(.5)); }
  }
  const f = fixture(t, T.NodeMaterial);
  const sphereMat = f.material;
  sphereMat.colorNode = N.color(0xffaa00);
  sphereMat.lightsNode = N.lights();
  const light = new T.PointLight(0x4080ff, 2, 10);
  light.position.set(0, 0, 2);
  f.scene.add(light);

  const ptsGeo = new T.BufferGeometry().setFromPoints([new T.Vector3(0, 0, 0), new T.Vector3(.5, 0, 0)]);
  const ptsMat = new T.PointsNodeMaterial();
  const lightingContext = N.lights([light]).context({lightingModel: new AddDiffuseModel()});
  ptsMat.lightsNode = lightingContext;
  const pts = new T.Points(ptsGeo, ptsMat);
  pts.frustumCulled = false;
  f.scene.add(pts);
  t.after(() => { ptsGeo.dispose(); ptsMat.dispose(); });

  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();

  const ptsProgram = f.captures.flatMap(frame => frame.draws ?? [])
    .find(draw => draw.object === pts)?.binding.nodeProgram;
  assert.ok(ptsProgram, 'PointsNodeMaterial with ContextNode lightingModel compiled natively');
  const refBuilder = new T.WGSLNodeBuilder(pts, f.renderer);
  refBuilder.scene = f.scene; refBuilder.camera = f.camera; refBuilder.build();
  const canonical = s => s.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(ptsProgram.vertex), canonical(refBuilder.vertexShader));
  assert.equal(canonical(ptsProgram.fragment), canonical(refBuilder.fragmentShader));

  // Replacing the LightingModel inside the ContextNode invalidates the cached program.
  lightingContext.value.lightingModel = new ScaledDiffuseModel();
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const ptsProgram2 = f.captures.at(-1).draws.find(draw => draw.object === pts)?.binding.nodeProgram;
  assert.notEqual(ptsProgram2, ptsProgram);

  // Mutating an explicit light's structural colorNode or swapping ContextNode.node invalidates retained draws.
  const offSceneLight = new T.PointLight(0x884422, 1, 10);
  const swappedLights = N.lights([offSceneLight]);
  lightingContext.node = swappedLights;
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const ptsProgram3 = f.captures.at(-1).draws.find(draw => draw.object === pts)?.binding.nodeProgram;
  assert.notEqual(ptsProgram3, ptsProgram2);
  offSceneLight.colorNode = N.color(0x00ff88);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const ptsProgram4 = f.captures.at(-1).draws.find(draw => draw.object === pts)?.binding.nodeProgram;
  assert.notEqual(ptsProgram4, ptsProgram3);

  // Invalid context values, non-LightingModel instances, and getter-backed contexts are refused.
  ptsMat.lightsNode = N.lights([light]).context({lightingModel: {direct() {}}});
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  ptsMat.lightsNode = N.lights([light]).context({unexpectedKey: true});
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  const getterCtx = {};
  Object.defineProperty(getterCtx, 'lightingModel', {enumerable: true, get() { assert.fail('getter must not run'); }});
  ptsMat.lightsNode = N.lights([light]).context(getterCtx);
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  const getterNode = N.lights([light]).context({lightingModel: new AddDiffuseModel()});
  Object.defineProperty(getterNode, 'value', {enumerable: true, get() { assert.fail('node.value getter must not run'); }});
  ptsMat.lightsNode = getterNode;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  ptsMat.lightsNode = N.lights([light]).context({[Symbol('extra')]: true});
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});

  // Storage writes inside a CustomLightingModel are still caught before GPU submission.
  const storage = N.storage(new T.StorageBufferAttribute(1, 1), 'float', 1);
  class BadWriteModel extends T.LightingModel {
    direct({lightColor, reflectedLight}) {
      storage.element(0).assign(.5);
      reflectedLight.directDiffuse.addAssign(lightColor);
    }
  }
  ptsMat.lightsNode = N.lights([light]).context({lightingModel: new BadWriteModel()});
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('async scene.add of a native transmissive mesh during queued preparation does not leak into coreDescription', async t => {
  const f = fixture(t, T.NodeMaterial);
  f.material.colorNode = N.color(0x224466);
  await f.renderer.init();
  // Queue a synchronous render of the all-native scene, then mutate scene.children before waitForGPU drains prepare().
  f.renderer.render(f.scene, f.camera);
  const lateGeo = new T.PlaneGeometry();
  const lateMat = new T.MeshPhysicalMaterial({transmission: .8, thickness: .2});
  const lateMesh = new T.Mesh(lateGeo, lateMat);
  lateMesh.frustumCulled = false;
  f.scene.add(lateMesh);
  t.after(() => { lateGeo.dispose(); lateMat.dispose(); });
  // First render completes cleanly using capturedHierarchy without feeding lateMesh to coreDescription.
  await f.renderer.waitForGPU();
  // Next render synchronously captures lateMesh on the native transmission route.
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.ok(f.captures.at(-1).draws.some(draw => draw.object === lateMesh),
    'the subsequent render captures the newly added transmissive mesh natively');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
