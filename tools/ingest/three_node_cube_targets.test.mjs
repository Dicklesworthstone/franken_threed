/** Exact r186 construction and recorded native submission contracts. The device
 * records resources and ordering; these assertions do not claim GPU pixel parity. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {createThreeNodePrograms} from './three_node_program.mjs';
import {createThreeRenderTargets} from './three_render_targets.mjs';
import {createThreeComputeTargets} from './three_compute_targets.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {targetDevice} from './fixtures/target_residency_fixture.mjs';

const N = THREE.TSL, Renderer = createWebGPURendererClass(THREE, {maxDraws: 64, maxBindings: 64});
const sampled = texture => ({texture, isSampledTexture: true});
const sampler = texture => ({texture, isSampler: true});
const views = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource).filter(resource => resource?.texture);
const cubeView = draw => views(draw).find(view => view.dimension === 'cube');
const tagged = (device, name) => device.snapshots.flat().filter(draw => draw.pipeline.fragment.module.code.includes(name));

function ownerFixture(t, options = {}) {
  const f = targetDevice(); f.device.limits.maxTextureArrayLayers = 256;
  const targets = createThreeRenderTargets(THREE, {getDevice: () => f.device, ...options});
  const inputs = createThreeComputeTargets({targets, device: f.device});
  t.after(() => { inputs.dispose(); targets.dispose(); });
  return {...f, targets, inputs};
}
function fixture(t) {
  const device = geometryDevice(); device.textures = []; device.textureWrites = []; device.events = [];
  device.features = new Set();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor});
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createComputePipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createComputePipelineAsync = async descriptor => device.createComputePipeline(descriptor);
  device.queue.writeTexture = (destination, data) => device.textureWrites.push({texture: destination.texture,
    bytes: new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice()});
  const createEncoder = device.createCommandEncoder, submit = device.queue.submit;
  device.createCommandEncoder = (...args) => {
    const encoder = createEncoder(...args), finish = encoder.finish, compute = [];
    return {...encoder, beginComputePass() {
      const pass = {compute: true, groups: new Map(), draws: []}; compute.push(pass);
      return {setPipeline(value) { pass.pipeline = value; }, setBindGroup(index, group) { pass.groups.set(index, {group}); },
        dispatchWorkgroups(...counts) { pass.counts = counts; }, end() {}};
    }, finish() { return [...finish(), ...compute]; }};
  };
  device.queue.submit = commands => {
    submit(commands);
    for (const command of commands) for (const pass of command) device.events.push(pass);
  };
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [16, 16], format: configuration.format, usage: 16}); }
  })};
  const renderer = new Renderer({canvas, device}); t.after(() => renderer.dispose());
  const material = new THREE.NodeMaterial(); material.lights = false;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(), material); scene.add(mesh);
  return {device, renderer, material, mesh, scene, camera};
}
function producer(target) {
  const camera = new THREE.CubeCamera(.1, 10, target), scene = new THREE.Scene();
  const material = new THREE.MeshBasicNodeMaterial({side: THREE.BackSide});
  material.colorNode = N.uniform(new THREE.Color(.25, .5, .75)).setName('cubeProducer');
  scene.add(new THREE.Mesh(new THREE.BoxGeometry(4, 4, 4), material));
  return {camera, scene, material};
}

test('native cube color registration preserves the public owner pointer and borrows all six faces', async t => {
  const f = ownerFixture(t), target = new THREE.CubeRenderTarget(8);
  assert.equal(target.texture.renderTarget, null);
  assert.throws(() => f.inputs.captureBinding(sampled(target.texture)), {code: 'THREE_TARGET_SOURCE'});
  const entry = f.targets.capture(target), source = f.inputs.captureBinding(sampled(target.texture));
  assert.deepEqual(f.inputs.layout(source), {texture: {sampleType: 'float', viewDimension: 'cube', multisampled: false}});
  assert.equal(f.calls.textures.length, 0, 'capture and layout do not allocate GPU storage');
  f.targets.render(entry, () => {}, {face: 5});
  f.inputs.withDispatch([source], () => {
    const view = f.inputs.resolve(source);
    assert.deepEqual(view.descriptor, {dimension: 'cube', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 6});
    assert.equal(view.texture, f.calls.textures[0]);
    assert.equal(view.texture.size.depthOrArrayLayers, 6);
    assert.equal(entry.busy, true);
  });
  assert.equal(f.calls.textures.length, 2); assert.equal(entry.sample, null);
  assert.equal(target.texture.renderTarget, null); assert.equal(target.depth, 1);
  f.inputs.release(source); await f.inputs.whenIdle();
});

test('cube color and depth bindings share one allocation and preserve captured sampler states', async t => {
  const f = ownerFixture(t), target = new THREE.CubeRenderTarget(4);
  target.depthTexture = new THREE.CubeDepthTexture(4); target.depthTexture.compareFunction = THREE.LessEqualCompare;
  const entry = f.targets.capture(target);
  const color = f.inputs.captureBinding(sampled(target.texture)), depth = f.inputs.captureBinding(sampled(target.depthTexture));
  target.texture.minFilter = target.texture.magFilter = THREE.NearestFilter;
  const first = f.inputs.captureBinding(sampler(target.texture));
  target.texture.minFilter = target.texture.magFilter = THREE.LinearFilter;
  const second = f.inputs.captureBinding(sampler(target.texture));
  f.inputs.withDispatch([color, depth, first, second], () => {
    assert.equal(f.inputs.resolve(color).texture, f.calls.textures[0]);
    assert.equal(f.inputs.resolve(depth).texture, f.calls.textures[1]);
    assert.equal(f.inputs.resolve(depth).descriptor.aspect, 'depth-only');
    assert.equal(f.inputs.resolve(first).minFilter, 'nearest');
    assert.equal(f.inputs.resolve(second).minFilter, 'linear');
    assert.equal(entry.sample, null); assert.equal(entry.depthSample, null);
  });
  assert.equal(f.targets.allocatedBytes, 4 * 4 * 6 * 8);
  for (const source of [color, depth, first, second]) f.inputs.release(source);
  await f.inputs.whenIdle();
});

test('cube source disposal and replacement invalidate pending readers before any GPU allocation', t => {
  for (const change of [target => target.dispose(), target => target.texture.dispose(),
    target => { target.texture = new THREE.CubeRenderTarget(4).texture; }]) {
    const f = ownerFixture(t), target = new THREE.CubeRenderTarget(4);
    f.targets.capture(target); const source = f.inputs.captureBinding(sampled(target.texture));
    change(target);
    assert.throws(() => f.inputs.withDispatch([source], () => assert.fail('stale cube read')), {code: 'THREE_TARGET_STALE'});
    assert.equal(f.calls.textures.length, 0); f.inputs.release(source);
  }
});

test('cube color feedback, aggregate budgets and ambiguous target ownership fail before sampling', t => {
  const f = ownerFixture(t), target = new THREE.CubeRenderTarget(4), entry = f.targets.capture(target);
  const source = f.inputs.captureBinding(sampled(target.texture));
  f.targets.render(entry, () => {
    assert.throws(() => f.inputs.withDispatch([source], () => assert.fail('feedback read')), {code: 'THREE_TARGET_REENTRANT'});
  });
  assert.throws(() => f.targets.bindingsFor(target).get(target.texture), {code: 'THREE_TARGET_FEEDBACK'});
  const alias = new THREE.CubeRenderTarget(4); alias.texture = target.texture;
  assert.throws(() => f.targets.capture(alias), {code: 'THREE_TARGET_SOURCE'});
  f.inputs.release(source);
  const limited = ownerFixture(t, {maxBytes: 4 * 4 * (6 * 4 + 4) - 1}), other = new THREE.CubeRenderTarget(4);
  limited.targets.capture(other); const lease = limited.inputs.captureBinding(sampled(other.texture));
  assert.throws(() => limited.inputs.withDispatch([lease], () => assert.fail('over budget')), {code: 'THREE_TARGET_BUDGET'});
  assert.equal(limited.calls.textures.length, 0); limited.inputs.release(lease);
});

test('CubeCamera output reaches exact native cube shaders without texture uploads or public descriptor edits', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(8), p = producer(target), faces = target.texture.image;
  p.camera.update(f.renderer, p.scene);
  f.material.colorNode = N.cubeTexture(target.texture, N.vec3(.25, .5, 1)).level(0)
    .mul(N.uniform(1).setName('targetCubeSurface'));
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.equal(f.renderer.info.f3d.offscreenRenders, 7, 'six cube faces and the canvas output scene');
  const consumers = tagged(f.device, 'targetCubeSurface'); assert.equal(consumers.length, 1);
  const view = cubeView(consumers[0]); assert.ok(view);
  assert.equal(view.texture.depthOrArrayLayers, 6); assert.equal(view.texture.format, 'rgba8unorm');
  const producerPasses = f.device.passes.filter(pass => pass.desc.colorAttachments[0].view.texture === view.texture);
  assert.equal(producerPasses.length, 6);
  assert.deepEqual(producerPasses.map(pass => pass.desc.colorAttachments[0].view.baseArrayLayer), [0, 1, 2, 3, 4, 5]);
  assert.ok(producerPasses.every(pass => f.device.events.indexOf(pass) < f.device.events.findIndex(event => event.draws?.some(draw => cubeView(draw)?.texture === view.texture))));
  assert.equal(f.device.textureWrites.filter(write => write.texture === view.texture).length, 0);
  assert.equal(target.texture.renderTarget, null); assert.equal(target.texture.image, faces);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  const context = {scene: f.scene, camera: f.camera, object: f.mesh, material: f.material};
  const programs = createThreeNodePrograms({three: THREE, renderer: f.renderer}); t.after(() => programs.dispose());
  const descriptor = programs.compile(f.material, f.mesh, context);
  const builder = new THREE.WGSLNodeBuilder(f.mesh, f.renderer); builder.scene = f.scene; builder.camera = f.camera; builder.build();
  assert.equal(descriptor.vertex, builder.vertexShader); assert.equal(descriptor.fragment, builder.fragmentShader);
});

test('4x CubeCamera resolves each persistent face before cube mip generation and native shader sampling', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(8, {samples: 4, type: THREE.HalfFloatType, generateMipmaps: true});
  // Exact source WebGPU allocation reads the color's public owner pointer.
  target.texture.renderTarget = target;
  target.texture.mipmaps = [{}, {}, {}];
  const p = producer(target), images = target.texture.image;
  f.material.colorNode = N.cubeTexture(target.texture, N.vec3(.25, .5, 1)).level(2)
    .mul(N.uniform(1).setName('targetCubeMSAASurface'));
  p.camera.update(f.renderer, p.scene); f.renderer.render(f.scene, f.camera);
  f.renderer.autoClear = false;
  p.camera.update(f.renderer, p.scene); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const consumers = tagged(f.device, 'targetCubeMSAASurface'); assert.equal(consumers.length, 2);
  const resolved = cubeView(consumers[0]).texture;
  assert.equal(cubeView(consumers[1]).texture, resolved);
  assert.equal(resolved.sampleCount, 1); assert.equal(resolved.depthOrArrayLayers, 6); assert.equal(resolved.mipLevelCount, 4);
  const producers = f.device.passes.filter(pass => pass.desc.colorAttachments[0].resolveTarget?.texture === resolved);
  assert.equal(producers.length, 12);
  assert.deepEqual(producers.map(pass => pass.desc.colorAttachments[0].resolveTarget.baseArrayLayer), [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]);
  assert.equal(new Set(producers.map(pass => pass.desc.colorAttachments[0].view.texture)).size, 6);
  assert.equal(new Set(producers.map(pass => pass.desc.depthStencilAttachment.view.texture)).size, 1);
  for (const [index, pass] of producers.entries()) {
    const color = pass.desc.colorAttachments[0];
    assert.equal(color.view.texture.sampleCount, 4); assert.equal(color.view.texture.depthOrArrayLayers, 1);
    assert.equal(color.loadOp, index < 6 ? 'clear' : 'load');
    assert.equal(pass.desc.depthStencilAttachment.depthLoadOp, index < 6 ? 'clear' : 'load');
    assert.ok(pass.draws.every(draw => draw.pipeline.multisample.count === 4));
  }
  const mips = f.device.passes.filter(pass => pass.desc.colorAttachments[0].view.texture === resolved);
  assert.equal(mips.length, 36, 'three resolved mip levels across six faces per CubeCamera update');
  assert.ok(mips.every(pass => pass.desc.colorAttachments[0].view.texture.sampleCount === 1));
  const consumerPasses = f.device.events.filter(event => event.draws?.some(draw =>
    draw.pipeline.fragment.module.code.includes('targetCubeMSAASurface')));
  for (let update = 0; update < 2; update++) {
    const end = f.device.events.indexOf(producers[update * 6 + 5]);
    assert.ok(mips.slice(update * 18, update * 18 + 18).every(pass => {
      const index = f.device.events.indexOf(pass);
      return index > end && index < f.device.events.indexOf(consumerPasses[update]);
    }));
  }
  assert.equal(f.renderer.info.f3d.offscreenRenders, 14, 'twelve cube faces and two canvas output scenes');
  assert.equal(f.device.textureWrites.length, 0);
  assert.equal(target.texture.renderTarget, target); assert.equal(target.texture.image, images);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued cube producers and consumers retain source submission order and reuse the native color image', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(8), p = producer(target);
  f.material.colorNode = N.cubeTexture(target.texture, N.vec3(1, 0, 0)).level(0)
    .mul(N.uniform(1).setName('orderedCubeConsumer'));
  p.camera.update(f.renderer, p.scene); f.renderer.render(f.scene, f.camera);
  p.material.colorNode.value.setRGB(.75, .5, .25);
  p.camera.update(f.renderer, p.scene); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const consumers = tagged(f.device, 'orderedCubeConsumer'); assert.equal(consumers.length, 2);
  assert.equal(cubeView(consumers[0]).texture, cubeView(consumers[1]).texture);
  const relevant = f.device.events.flatMap(pass => {
    if (pass.desc?.colorAttachments[0].view.texture === cubeView(consumers[0]).texture) return ['produce'];
    if (pass.draws?.some(draw => draw.pipeline.fragment.module.code.includes('orderedCubeConsumer'))) return ['consume'];
    return [];
  });
  assert.deepEqual(relevant, [...Array(6).fill('produce'), 'consume', ...Array(6).fill('produce'), 'consume']);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 14, 'twelve cube faces and two canvas output scenes');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native cube environments filter rendered faces through retained PMREM before their PBR consumer', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(16), p = producer(target);
  p.camera.update(f.renderer, p.scene);
  const material = new THREE.MeshStandardNodeMaterial({roughness: .4, metalness: .25});
  material.colorNode = N.uniform(new THREE.Color(.5, .25, .125)).setName('renderedCubeEnvironment');
  f.mesh.material = material; f.scene.environment = target.texture;
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const consumer = tagged(f.device, 'renderedCubeEnvironment'); assert.equal(consumer.length, 1);
  const conversions = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.module.code.includes('texture_cube<f32>'));
  assert.equal(conversions.length, 1);
  const source = cubeView(conversions[0]).texture;
  assert.equal(source.depthOrArrayLayers, 6); assert.equal(source.format, 'rgba8unorm');
  assert.ok(views(consumer[0]).some(view => view.texture.format === 'rgba16float' && view.texture.width === 336 && view.texture.height === 64));
  assert.equal(f.renderer.info.f3d.offscreenRenders, 20, 'cube faces, retained PMREM and the canvas output scene');
  assert.equal(f.device.textureWrites.filter(write => write.texture === source).length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('hidden reflectors wait for both CubeCamera captures before filtering their own faces', async t => {
  const f = fixture(t); await f.renderer.init();
  const probes = [0, 1].map(() => new THREE.CubeCamera(.1, 10, new THREE.CubeRenderTarget(16)));
  const reflectors = [f.mesh, new THREE.Mesh(f.mesh.geometry)];
  f.scene.add(reflectors[1]);
  for (const [i, mesh] of reflectors.entries()) {
    mesh.material = new THREE.MeshStandardNodeMaterial({envMap: probes[i].renderTarget.texture, visible: false});
    mesh.material.colorNode = N.uniform(new THREE.Color()).setName('reflector' + i);
  }
  probes[1].update(f.renderer, f.scene);
  probes[0].update(f.renderer, f.scene);
  await f.renderer.waitForGPU();
  assert.equal(f.renderer.info.f3d.offscreenRenders, 12, 'only the six faces per probe');
  assert.equal(tagged(f.device, 'texture_cube<f32>').length, 0);
  for (const mesh of reflectors) mesh.material.visible = true;
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const conversions = tagged(f.device, 'texture_cube<f32>');
  assert.equal(conversions.length, 2);
  assert.notEqual(cubeView(conversions[0]).texture, cubeView(conversions[1]).texture);
  for (const i of [0, 1]) assert.equal(tagged(f.device, 'reflector' + i).length, 1);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 39, 'two filters and a canvas scene after both captures');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued CubeCamera updates filter once per changed probe at its first consuming draw', async t => {
  const f = fixture(t); await f.renderer.init();
  const probes = [0, 1].map(() => producer(new THREE.CubeRenderTarget(16)));
  for (const [i, source] of [0, 1, 1].entries()) {
    const mesh = i ? new THREE.Mesh(f.mesh.geometry) : f.mesh;
    mesh.renderOrder = i;
    mesh.material = new THREE.MeshStandardNodeMaterial({envMap: probes[source].camera.renderTarget.texture});
    mesh.material.colorNode = N.uniform(new THREE.Color()).setName('probeConsumer' + i);
    if (i) f.scene.add(mesh);
  }
  for (const pending of [[0, 1], [1], [1, 0], []]) {
    for (const i of pending) probes[i].camera.update(f.renderer, probes[i].scene);
    f.renderer.render(f.scene, f.camera);
  }
  await f.renderer.waitForGPU();
  const sources = tagged(f.device, 'texture_cube<f32>').map(draw => cubeView(draw).texture);
  assert.equal(sources.length, 5); assert.notEqual(sources[0], sources[1]);
  assert.deepEqual(sources.map(source => sources.indexOf(source)), [0, 1, 1, 0, 1]);
  const atlases = [0, 1, 2].map(i => tagged(f.device, 'probeConsumer' + i).map(draw =>
    views(draw).find(view => view.texture.format === 'rgba16float' && view.texture.width === 336).texture));
  assert.notEqual(atlases[0][0], atlases[1][0]);
  for (const [i, frames] of atlases.entries()) {
    assert.equal(frames.length, 4);
    assert.ok(frames.every(texture => texture === atlases[i ? 1 : 0][0]));
  }
  assert.equal(f.renderer.info.f3d.offscreenRenders, 5 * (6 + 13) + 4);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const Material of [THREE.MeshStandardNodeMaterial, THREE.MeshPhysicalMaterial])
test(`${Material.name} shares the first sorted probe until the final matching builder is released`, async t => {
  const f = fixture(t); await f.renderer.init();
  const second = new THREE.Mesh(f.mesh.geometry);
  second.renderOrder = -1; f.scene.add(second);
  for (const mesh of [f.mesh, second]) {
    const target = new THREE.CubeRenderTarget(16), p = producer(target);
    p.camera.update(f.renderer, p.scene);
    mesh.material = new Material({envMap: target.texture, metalness: 1});
  }
  await f.renderer.waitForGPU();
  const faces = f.device.passes.filter(pass => pass.desc.colorAttachments[0].view.baseArrayLayer === 0)
    .map(pass => pass.desc.colorAttachments[0].view.texture);
  const draw = async () => {
    f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
    return tagged(f.device, 'iblIrradiance').slice(-2).map(draw =>
      views(draw).find(view => view.texture.format === 'rgba16float' && view.texture.width === 336).texture);
  };
  const [first, shared] = await draw();
  assert.ok(first); assert.equal(first, shared);
  const conversions = () => tagged(f.device, 'texture_cube<f32>').map(draw => cubeView(draw).texture);
  assert.equal(conversions().length, 1); assert.equal(conversions()[0], faces[1]);
  second.visible = false; second.material.dispose();
  assert.equal((await draw()).at(-1), shared, 'the surviving consumer retains the original PMREM node');
  f.mesh.material.dispose();
  const fresh = (await draw()).at(-1);
  assert.notEqual(fresh, shared);
  assert.equal(conversions().length, 2); assert.equal(conversions()[1], faces[0]);
  second.material.envMap.wrapS = THREE.RepeatWrapping; second.visible = true;
  const [separate, original] = await draw();
  assert.equal(separate, shared); assert.equal(original, fresh, 'a different sampler selects a separate builder');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('public native cube sampling rejects destination feedback before a consumer enters the queue', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(8); f.renderer.setRenderTarget(target, 0);
  f.material.colorNode = N.cubeTexture(target.texture, N.vec3(1, 0, 0)).level(0);
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_FEEDBACK'});
  assert.equal(f.device.textures.filter(texture => texture.depthOrArrayLayers === 6).length, 0);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('source color CubeTextureNode retains its render-context requirement in compute', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(8); f.renderer.setRenderTarget(target);
  f.renderer.setRenderTarget(null);
  const readCube = N.wgslFn('fn readRenderedCube(image: texture_cube<f32>, imageSampler: sampler) -> vec4<f32> { return textureSampleLevel(image, imageSampler, vec3<f32>(1.0, 0.0, 0.0), 0.0); }');
  const output = N.storage(new THREE.StorageBufferAttribute(1, 4), 'vec4', 1);
  const image = N.cubeTexture(target.texture, N.vec3(1, 0, 0));
  const kernel = N.Fn(() => { output.element(0).assign(readCube({image, imageSampler: N.sampler(image)})); })().compute(1);
  const builder = new THREE.WGSLNodeBuilder(null, f.renderer); builder.compute = kernel; builder.build();
  const frame = new THREE.NodeFrame(); frame.renderer = f.renderer;
  // r186 Nodes.getNodeFrameForCompute() clears scene/material. The color node's
  // materialEnvRotation callback requires those even when only a WGSL texture
  // reference is used. Do not hide that source limitation behind a 2D node.
  const expected = {name: 'TypeError', message: /reading 'environment'/};
  assert.throws(() => { for (const node of builder.updateNodes) frame.updateNode(node); }, expected);
  assert.throws(() => f.renderer.compute(kernel), expected);
  assert.equal(f.device.events.filter(event => event.compute).length, 0);
});

test('an app-authored source cube node feeds rendered faces into native compute with the exact source WGSL', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new THREE.CubeRenderTarget(8), p = producer(target);
  p.camera.update(f.renderer, p.scene);
  const readCube = N.wgslFn('fn readRenderedCube(image: texture_cube<f32>, imageSampler: sampler) -> vec4<f32> { return textureSampleLevel(image, imageSampler, vec3<f32>(1.0, 0.0, 0.0), 0.0); }');
  const output = N.storage(new THREE.StorageBufferAttribute(1, 4), 'vec4', 1);
  // Use the pinned source extension pattern from
  // examples/jsm/lighting/vxgi/VXGIVolume.js: PlainCubeTextureNode. Compute has
  // no scene/material for environment rotation. This is an application node,
  // passed unchanged to the source builder and the candidate renderer.
  class PlainCubeTextureNode extends THREE.CubeTextureNode {
    setupUV(builder, uvNode) {
      if (this.value.isDepthTexture === true) return N.vec3(uvNode.x, uvNode.y.negate(), uvNode.z);
      return N.vec3(uvNode.x.negate(), uvNode.yz);
    }
  }
  const image = N.nodeObject(new PlainCubeTextureNode(target.texture, N.vec3(1, 0, 0)));
  const kernel = N.Fn(() => { output.element(0).assign(readCube({image, imageSampler: N.sampler(image)})); })().compute(1);
  const builder = new THREE.WGSLNodeBuilder(null, f.renderer); builder.compute = kernel; builder.build();
  const frame = new THREE.NodeFrame(); frame.renderer = f.renderer;
  for (const node of builder.updateNodes) frame.updateNode(node);
  f.renderer.compute(kernel); await f.renderer.waitForGPU();
  const dispatches = f.device.events.filter(event => event.compute); assert.equal(dispatches.length, 1);
  const view = cubeView(dispatches[0]); assert.ok(view); assert.equal(view.texture.depthOrArrayLayers, 6);
  assert.equal(dispatches[0].pipeline.compute.module.code, builder.computeShader);
  assert.match(builder.computeShader, /var \w+\s*:\s*texture_cube<f32>/);
  assert.doesNotMatch(builder.computeShader, /texture_2d<f32>/);
  assert.equal(f.device.passes.filter(pass => pass.desc.colorAttachments[0].view.texture === view.texture).length, 6);
  assert.equal(f.device.textureWrites.filter(write => write.texture === view.texture).length, 0);
  assert.equal(target.texture.renderTarget, null);
});
