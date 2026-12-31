/** Real facade/capture/resource/scene integration with recorded WebGPU commands.
 * Copies, clears and uniform bytes are observed; WGSL is not rasterized here. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {RectAreaLightTexturesLib} from './fixtures/three_rect_area_light.mjs';
import SourceTextures from '../../upstream/three.js/src/renderers/common/Textures.js';
import SourceInfo from '../../upstream/three.js/src/renderers/common/Info.js';
const N = THREE.TSL;

async function fixture(t, options = {}, initialize = true) {
  const device = geometryDevice(), events = [], textures = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureDimension3D: 256, maxTextureArrayLayers: 256,
    maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  device.features = new Set(['core-features-and-limits', 'float32-filterable', 'float32-blendable']);
  device.createTexture = descriptor => {
    const width = descriptor.size.width ?? descriptor.size[0], height = descriptor.size.height ?? descriptor.size[1];
    const texture = {dimension: '2d', sampleCount: 1, mipLevelCount: 1, ...descriptor, width, height,
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(descriptor = {}) { return {texture: this, descriptor}; }, destroy() { this.destroyed = true; }};
    textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => {};
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  const createEncoder = device.createCommandEncoder;
  device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(), commands = [];
    return {...encoder,
      beginRenderPass(descriptor) {
        const pass = encoder.beginRenderPass(descriptor), record = device.passes.at(-1);
        commands.push(record);
        return {...pass, setViewport(...value) { record.viewport = value; pass.setViewport(...value); },
          setScissorRect(...value) { record.scissor = value; pass.setScissorRect(...value); }};
      },
      copyTextureToTexture(source, destination, size) {
        assert.ok(source.texture.usage & 1); assert.ok(destination.texture.usage & 2);
        assert.equal(source.texture.sampleCount, destination.texture.sampleCount);
        if (!source.texture.format.startsWith('depth')) assert.equal(source.texture.sampleCount, 1);
        assert.equal(source.texture.format, destination.texture.format);
        commands.push({copy: true, source, destination, size, draws: [], label: descriptor?.label});
      }, finish() { return commands; }};
  };
  const submit = device.queue.submit;
  device.queue.submit = commands => {
    for (const list of commands) for (const command of list) events.push(command);
    submit(commands);
  };
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { canvas.acquisitions = (canvas.acquisitions ?? 0) + 1; return device.createTexture({size: [canvas.width, canvas.height], format: configuration.format, usage: configuration.usage}); }
  })};
  const Renderer = createWebGPURendererClass(THREE), renderer = new Renderer({canvas, device, ...options});
  t.after(() => renderer.dispose()); if (initialize) await renderer.init();
  const scene = new THREE.Scene(); scene.add(new THREE.AmbientLight(0xffffff, .5));
  const camera = new THREE.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const mesh = material => {
    const object = new THREE.Mesh(new THREE.PlaneGeometry(), material); object.frustumCulled = false; scene.add(object); return object;
  };
  return {device, renderer, scene, camera, mesh, events, textures, canvas};
}
function physical(name, options = {}) {
  const material = new THREE.MeshPhysicalMaterial({transmission: .75, thickness: .375, roughness: .25, dispersion: .5, ...options});
  if (name) material.colorNode = N.uniform(new THREE.Color(.25, .5, .75)).setName(name);
  return material;
}
const code = draw => draw.pipeline.fragment?.module?.code ?? '';
const meshDraws = events => events.flatMap(event => event.draws).filter(draw => draw.indexed);
const copies = events => events.filter(event => event.copy);
const sampled = draw => [...draw.groups.values()].flatMap(({group}) => group.entries ?? [])
  .map(entry => entry.resource?.texture).filter(Boolean);
const uniformValues = draw => [...draw.contents.values()].flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);

test('an object callback saves the frame, draws a detached marker, samples it and restores the original pixels', async t => {
  const f = await fixture(t, {antialias: true}), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicNodeMaterial());
  const parent = f.mesh(new THREE.MeshBasicNodeMaterial({transparent: true}));
  const saved = new THREE.FramebufferTexture(8, 8), mask = new THREE.FramebufferTexture(8, 8);
  t.after(() => { saved.dispose(); mask.dispose(); });
  const material = color => {
    const result = new THREE.NodeMaterial();
    result.fog = false; result.depthWrite = false; result.colorNode = color;
    return result;
  };
  const pink = material(N.vec4(1, 0, 1, 1)), restore = material(N.texture(saved)), effect = material(N.vec4(1));
  effect.occlusionMap = mask;
  effect.vertexNode = N.Fn(({material}) =>
    N.vec4(N.positionGeometry.xy, N.textureLoad(material.occlusionMap, N.ivec2(2, 2)).r, 1))();
  const quad = new THREE.Mesh(parent.geometry, pink), lights = new THREE.Node(), hooks = [];
  quad.onBeforeRender = (r, s, c, g, m) => hooks.push(m);
  parent.onBeforeRender = () => {
    const draw = m => renderer.renderObject(quad, scene, camera, parent.geometry, m, null, lights);
    renderer.copyFramebufferToTexture(saved, new THREE.Vector4(2, 3, 8, 8));
    draw(pink);
    renderer.copyFramebufferToTexture(mask, new THREE.Vector4(2, 3, 8, 8));
    draw(restore);
    draw(effect);
  };
  renderer.render(scene, camera);
  assert.deepEqual(hooks, [pink, restore, effect]);
  await renderer.waitForGPU();
  const [first, second] = copies(f.events), draws = meshDraws(f.events);
  assert.equal(copies(f.events).length, 2);
  assert.equal(draws.length, 5);
  assert.equal(meshDraws(f.events.slice(0, f.events.indexOf(first))).length, 1);
  assert.equal(meshDraws(f.events.slice(0, f.events.indexOf(second))).length, 2);
  assert.ok(sampled(draws[2]).includes(first.destination.texture));
  assert.ok(sampled(draws[3]).includes(second.destination.texture));
  assert.match(draws[3].pipeline.vertex.module.code, /textureLoad\(/);
  assert.equal(renderer._nodeCaptureBytes, 0);
});

test('a rejected nested draw releases its pending copy and restores the ordinary after-render boundary', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const parent = f.mesh(new THREE.MeshBasicNodeMaterial()), other = new THREE.Mesh(new THREE.BoxGeometry());
  const target = new THREE.FramebufferTexture(4, 4);
  t.after(() => target.dispose());
  parent.onBeforeRender = () => {
    renderer.copyFramebufferToTexture(target);
    renderer.renderObject(other, scene, camera, other.geometry, other.material, null, new THREE.Node());
  };
  assert.throws(() => renderer.render(scene, camera), {code: 'THREE_NODE_PROGRAM_HOOK'});
  assert.equal(renderer._nodeCaptureBytes, 0);
  parent.onBeforeRender = THREE.Object3D.prototype.onBeforeRender;
  parent.onAfterRender = () => renderer.copyFramebufferToTexture(target);
  renderer.render(scene, camera);
  await renderer.waitForGPU();
  assert.equal(copies(f.events).length, 1);
  assert.equal(meshDraws(f.events.slice(0, f.events.indexOf(copies(f.events)[0]))).length, 1);
});

test('device loss releases GPU targets while r186 Info follows source disposal', async t => {
  const {renderer, device} = await fixture(t);
  const source = new SourceInfo(), {info} = renderer;
  const textures = new SourceTextures({}, {createTexture() {}, destroyTexture() {}, delete() {}}, source);
  const target = new THREE.RenderTarget(8, 8, {count: 2}), reference = target.clone();
  const state = (owner, rt) => [owner.memory.renderTargets, owner.memory.textures, owner.memory.texturesSize,
    ...rt.textures.map(texture => owner.memoryMap.get(texture))];
  const compare = () => assert.deepEqual(state(info, target), state(source, reference));
  textures.updateRenderTarget(reference);
  renderer.initRenderTarget(target);
  target.texture.addEventListener('dispose', compare);
  target.addEventListener('dispose', compare);
  await renderer.waitForGPU();
  compare();
  assert.ok(renderer._targets.allocatedBytes > 0);
  renderer.onDeviceLost = compare;
  device.lose();
  await device.lost;
  await assert.rejects(renderer.waitForGPU(), {code: 'THREE_TARGET_GPU'});
  assert.equal(renderer._targets.allocatedBytes, 0);
  assert.equal(renderer._targets.size, 0);
  compare();
  reference.texture.dispose(); target.texture.dispose();
  compare();
  reference.dispose(); target.dispose();
  compare();
  assert.equal(info.memory.renderTargets, 0);
  assert.equal(info.memory.textures, 0);
});

test('renderer disposal after loss detaches both preloaded and initialized target images', async t => {
  const {renderer, device} = await fixture(t);
  const target = new THREE.RenderTarget(8, 8), preload = new THREE.RenderTarget(4, 4);
  renderer.initRenderTarget(target);
  renderer.initTexture(preload.texture);
  await renderer.waitForGPU();
  renderer.onDeviceLost = () => {};
  const {memory} = renderer.info;
  device.lose();
  await device.lost;
  assert.equal(memory.textures, 3);
  await renderer.dispose();
  for (const image of [target, target.texture, preload.texture]) {
    assert.equal(image._listeners?.dispose?.length ?? 0, 0);
    image.dispose();
  }
  assert.equal(memory.textures, 0);
  assert.equal(memory.renderTargets, 0);
});

test('cold CubeCamera captures share one implicit depth image and one source color version across faces', async t => {
  const {renderer, scene} = await fixture(t);
  const source = new SourceInfo();
  const textures = new SourceTextures({}, {createTexture() {}, destroyTexture() {}, delete() {}}, source);
  const target = new THREE.CubeRenderTarget(8, {type: THREE.HalfFloatType, generateMipmaps: true});
  const reference = new THREE.CubeRenderTarget(8, {type: THREE.HalfFloatType});
  const camera = new THREE.CubeCamera(.1, 10, target);
  const state = (info, rt) => [rt.texture.version, rt.texture.source.version, info.memory.renderTargets,
    info.memory.textures, info.memory.texturesSize, info.memoryMap.get(rt.texture)];
  const compare = () => assert.deepEqual(state(renderer.info, target), state(source, reference));
  for (let round = 0; round < 2; round++) {
    for (let face = 0; face < 6; face++) {
      reference.texture.generateMipmaps = face === 5;
      textures.updateRenderTarget(reference);
    }
    camera.update(renderer, scene);
    compare();
    assert.equal(target.depthTexture, null);
    const entry = renderer._targets.capture(target);
    assert.ok(entry.sourceTextures.depth instanceof THREE.DepthTexture);
    assert.equal(entry.sourceTextures.depth.renderTarget, target);
    assert.equal(entry.shape.mipLevelCount, 1);
    await renderer.waitForGPU();
    compare();
    reference.dispose(); target.dispose();
    compare();
  }
});

test('ordinary target color versions and implicit depth follow pinned Inspector state at render boundaries', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const mesh = f.mesh(new THREE.MeshBasicNodeMaterial());
  const source = new SourceInfo();
  const textures = new SourceTextures({}, {createTexture() {}, destroyTexture() {}, delete() {}}, source);
  const snapshot = (info, target) => [target.texture.version, target.texture.source.version,
    info.memory.renderTargets, info.memory.textures, info.memory.texturesSize, info.memoryMap.get(target.texture)];
  const unused = new THREE.RenderTarget(8, 8);
  renderer.setRenderTarget(unused);
  t.after(() => unused.dispose());
  for (const options of [{type: THREE.HalfFloatType, samples: 4}, {stencilBuffer: true}, {depthBuffer: false}]) {
    const target = new THREE.RenderTarget(16, 16, options), reference = new THREE.RenderTarget(16, 16, options);
    renderer.setRenderTarget(target);
    let before, during;
    scene.onBeforeRender = () => { before = snapshot(renderer.info, target); };
    mesh.onBeforeRender = () => { during = snapshot(renderer.info, target); };
    for (const width of [16, 16, 9]) {
      for (const rt of [reference, target]) rt.setSize(width, 16);
      const expectedBefore = snapshot(source, reference);
      textures.updateRenderTarget(reference);
      renderer.render(scene, camera);
      assert.deepEqual(before, expectedBefore);
      assert.deepEqual(during, snapshot(source, reference));
      assert.equal(target.depthTexture, null);
      await renderer.waitForGPU();
      assert.deepEqual(snapshot(renderer.info, target), during);
    }
    renderer.setRenderTarget(null);
    reference.dispose(); target.dispose();
    assert.deepEqual(snapshot(renderer.info, target), snapshot(source, reference));
    for (let i = 0; i < 2; i++) {
      textures.updateRenderTarget(reference);
      renderer.initRenderTarget(target);
      assert.deepEqual(snapshot(renderer.info, target), snapshot(source, reference));
    }
    reference.dispose(); target.dispose();
    renderer.setRenderTarget(target);
    textures.updateRenderTarget(reference);
    await renderer.compileAsync(scene, camera);
    assert.deepEqual(snapshot(renderer.info, target), snapshot(source, reference));
    renderer.setRenderTarget(null);
    reference.dispose(); target.dispose();
  }
});

test('native color and owned depth follow r186 versions across sample changes, resize and reuse', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const mesh = f.mesh(new THREE.MeshBasicNodeMaterial());
  const info = new SourceInfo();
  const textures = new SourceTextures({}, {createTexture() {}, destroyTexture() {}, delete() {}}, info);
  const snapshot = (info, rt) => [
    info.memory.renderTargets, info.memory.textures, info.memory.texturesSize,
    ...[...rt.textures, rt.depthTexture].map(image => [image.version, image.source.version,
      image.image.width, image.image.height, image.image.depth, image.isArrayTexture, info.memoryMap.get(image)]),
  ];
  for (const kind of ['float', 'u16', 'stencil', 'disabled', 'mrt']) {
    const make = () => {
      const depthTexture = new THREE.DepthTexture(2, 3, kind === 'u16' ? THREE.UnsignedShortType
        : kind === 'stencil' ? THREE.UnsignedInt248Type : THREE.FloatType);
      if (kind === 'stencil') depthTexture.format = THREE.DepthStencilFormat;
      return new THREE.RenderTarget(8, 8, {depthTexture, stencilBuffer: kind === 'stencil',
        depthBuffer: kind !== 'disabled', count: kind === 'mrt' ? 2 : 1});
    };
    const reference = make(), target = make();
    t.after(() => { reference.dispose(); target.dispose(); });
    let before, during;
    scene.onBeforeRender = () => { before = snapshot(renderer.info, target); };
    mesh.onBeforeRender = () => { during = snapshot(renderer.info, target); };
    for (const samples of [0, 1, 2, 3, 4, 8, 8, 0]) {
      reference.samples = target.samples = samples;
      renderer.setRenderTarget(target);
      const initial = snapshot(info, reference);
      assert.deepEqual(snapshot(renderer.info, target), initial, `${kind} selection ${samples}`);
      textures.updateRenderTarget(reference);
      if (kind === 'float') {
        renderer.render(scene, camera);
        assert.deepEqual(before, initial);
        assert.deepEqual(during, snapshot(info, reference));
        await renderer.waitForGPU();
      } else renderer.initRenderTarget(target);
      assert.deepEqual(snapshot(renderer.info, target), snapshot(info, reference), `${kind} update ${samples}`);
    }
    renderer.setRenderTarget(null);
    for (const phase of ['resize', 'dispose', 'reuse', 'dispose']) {
      if (phase === 'resize') for (const rt of [reference, target]) rt.setSize(12, 8);
      if (phase === 'dispose') { reference.dispose(); target.dispose(); }
      else { textures.updateRenderTarget(reference); renderer.initRenderTarget(target); }
      assert.deepEqual(snapshot(renderer.info, target), snapshot(info, reference), `${kind} ${phase}`);
    }
  }
});

test('a native depth borrower only publishes and releases its own color', async t => {
  const {renderer} = await fixture(t);
  const depthTexture = new THREE.DepthTexture(8, 8, THREE.UnsignedShortType);
  const owner = new THREE.RenderTarget(8, 8, {depthTexture});
  const borrower = new THREE.RenderTarget(8, 8, {depthTexture});
  t.after(() => { borrower.dispose(); owner.dispose(); });
  const {memory, memoryMap} = renderer.info;
  renderer.initRenderTarget(owner);
  const state = () => [memory.renderTargets, memory.textures, memory.texturesSize, memoryMap.get(depthTexture), depthTexture.version];
  assert.deepEqual(state(), [1, 2, 384, 128, 2]);
  renderer.initRenderTarget(borrower);
  assert.deepEqual(state(), [2, 3, 640, 128, 2]);
  borrower.dispose();
  assert.deepEqual(state(), [1, 2, 384, 128, 2]);
  owner.dispose();
  assert.deepEqual(state(), [0, 0, 0, undefined, 2]);
});

test('cold public canvas copy stays between producer and sampled consumer', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial({color: 0x804020}));
  const image = new THREE.FramebufferTexture(8, 8);
  renderer.render(scene, camera);
  assert.equal(renderer.copyFramebufferToTexture(image, new THREE.Vector2(2.9, 1.9)), undefined);
  assert.equal(image.type, THREE.UnsignedByteType);
  const consumer = new THREE.Scene(), material = new THREE.MeshBasicNodeMaterial();
  material.colorNode = N.texture(image).rgb;
  const object = new THREE.Mesh(new THREE.PlaneGeometry(), material);
  object.frustumCulled = false; consumer.add(object);
  renderer.render(consumer, camera); await renderer.waitForGPU();
  assert.equal(image.type, THREE.UnsignedByteType, 'sampling preserves the initialized public type');
  const recorded = copies(f.events); assert.equal(recorded.length, 1);
  const copy = recorded[0], at = f.events.indexOf(copy);
  assert.equal(copy.source.texture.format, 'rgba16float');
  assert.deepEqual(copy.source.origin, {x: 2, y: 1, z: 0});
  assert.deepEqual(copy.size, {width: 8, height: 8, depthOrArrayLayers: 1});
  assert.equal(meshDraws(f.events.slice(0, at)).length, 1);
  const draws = meshDraws(f.events.slice(at + 1)); assert.equal(draws.length, 1);
  assert.ok(sampled(draws[0]).includes(copy.destination.texture));
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

for (const [type, format] of [[THREE.UnsignedByteType, 'rgba8unorm'], [THREE.HalfFloatType, 'rgba16float'], [THREE.FloatType, 'rgba32float']])
  test(`ordinary canvas retains ${format} scene color for a later public copy`, async t => {
    const f = await fixture(t, {outputBufferType: type}), {renderer, scene, camera} = f;
    f.mesh(new THREE.MeshBasicMaterial()); await renderer.renderAsync(scene, camera);
    const image = new THREE.FramebufferTexture(16, 16), calls = renderer.info.calls;
    assert.equal(renderer.copyFramebufferToTexture(image), undefined);
    const recorded = copies(f.events); assert.equal(recorded.length, 1, 'prepared copy submits synchronously');
    const copy = recorded[0], pass = f.events.find(event => event.draws.some(draw => draw.indexed));
    assert.equal(copy.source.texture.format, format); assert.equal(copy.destination.texture.format, format);
    assert.equal(copy.source.texture, pass.desc.colorAttachments[0].view.texture);
    assert.equal(renderer.info.calls, calls, 'copy does not render the scene again');
    await renderer.waitForGPU();
  });

test('queued canvas copies retain their working framebuffer generations across resize and output changes', async t => {
  const f = await fixture(t, {antialias: true}), {renderer, scene, camera, canvas} = f;
  f.mesh(new THREE.MeshBasicMaterial());
  const first = new THREE.FramebufferTexture(16, 16), second = new THREE.FramebufferTexture(8, 8);
  t.after(() => { first.dispose(); second.dispose(); });
  renderer.render(scene, camera); renderer.copyFramebufferToTexture(first);
  const firstTarget = renderer._frameBufferTargets.get(renderer.getCanvasTarget());
  const firstGeneration = renderer._targets.capture(firstTarget);
  renderer.setSize(8, 8); renderer.toneMapping = THREE.ReinhardToneMapping;
  renderer.render(scene, camera); renderer.copyFramebufferToTexture(second);
  const secondGeneration = renderer._targets.capture(firstTarget);
  assert.notEqual(firstGeneration, secondGeneration);
  await renderer.waitForGPU();
  const recorded = copies(f.events); assert.equal(recorded.length, 2);
  assert.deepEqual(recorded.map(copy => copy.source.texture.width), [16, 8]);
  assert.ok(recorded.every(copy => copy.source.texture.format === 'rgba16float' && copy.source.texture.sampleCount === 1));
  for (const copy of recorded) {
    const producer = f.events.slice(0, f.events.indexOf(copy)).findLast(event => event.draws.some(draw => draw.indexed));
    assert.equal(copy.source.texture, producer.desc.colorAttachments[0].resolveTarget.texture);
  }
  assert.equal(canvas.acquisitions, 2, 'copies of private scene history do not acquire presentation images');
  assert.equal(firstGeneration.references, 0); assert.equal(secondGeneration.references, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('public copies capture source target and source rectangle before later calls', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial());
  const first = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType});
  const second = new THREE.RenderTarget(8, 8, {type: THREE.HalfFloatType});
  t.after(() => { first.dispose(); second.dispose(); });
  const image = new THREE.FramebufferTexture(8, 8), rectangle = new THREE.Vector4(3.9, 2.9, 5.9, 4.9), reference = [];
  THREE.Renderer.prototype.copyFramebufferToTexture.call({
    _currentRenderContext: null, _renderTarget: first, _getFrameBufferTarget: () => null,
    _textures: {updateRenderTarget() {}, get: target => ({renderTarget: target}), updateTexture(texture, options) { reference.push(options.renderTarget); }},
    backend: {copyFramebufferToTexture(texture, context, rect) { reference.push([rect.x, rect.y, rect.z, rect.w]); }},
    _inspector: {copyFramebufferToTexture() {}},
  }, image, rectangle);
  renderer.setRenderTarget(first); renderer.render(scene, camera);
  renderer.copyFramebufferToTexture(image, rectangle); rectangle.set(0, 0, 1, 1);
  renderer.setRenderTarget(second); renderer.render(scene, camera); await renderer.waitForGPU();
  const recorded = copies(f.events); assert.equal(recorded.length, 1); const copy = recorded[0];
  assert.equal(reference[0], first);
  assert.deepEqual([copy.source.origin.x, copy.source.origin.y, copy.size.width, copy.size.height], reference[1]);
  assert.equal(copy.source.texture.width, 16); assert.equal(image.type, THREE.HalfFloatType);
  assert.equal(copy.source.mipLevel, 0); assert.equal(copy.source.origin.z, 0);
  const at = f.events.indexOf(copy);
  assert.equal(meshDraws(f.events.slice(0, at)).length, 1); assert.equal(meshDraws(f.events.slice(at + 1)).length, 1);
  assert.equal(renderer._targets.capture(first).references, 0);
});

test('public volume framebuffer copies preserve source layer-zero/mip-zero behavior despite the active render slice', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const volume = new THREE.RenderTarget3D(8, 8, 4, {type: THREE.HalfFloatType});
  volume.texture.mipmaps = [{}, {}, {}, {}];
  const image = new THREE.FramebufferTexture(5, 4), rectangle = new THREE.Vector4(2, 1, 5, 4);
  t.after(() => { volume.dispose(); image.dispose(); });
  f.mesh(new THREE.MeshBasicMaterial());
  renderer.setRenderTarget(volume, 1, 1); renderer.render(scene, camera);
  renderer.copyFramebufferToTexture(image, rectangle);
  renderer.setRenderTarget(volume, 3, 0); rectangle.set(0, 0, 1, 1);
  await renderer.waitForGPU();
  const [copy] = copies(f.events); assert.equal(copies(f.events).length, 1);
  const pass = f.events.find(event => event.draws.some(draw => draw.indexed));
  assert.equal(pass.desc.colorAttachments[0].depthSlice, 1);
  assert.equal(pass.desc.colorAttachments[0].view.descriptor.baseMipLevel, 1);
  assert.equal(copy.source.texture, pass.desc.colorAttachments[0].view.texture);
  assert.equal(copy.source.texture.dimension, '3d'); assert.equal(copy.destination.texture.dimension, '2d');
  assert.equal(renderer._targets.capture(volume).references, 0);

  // Exercise the retained copy implementation, not an inferred "current view"
  // policy. r186 copies the base image's first slice even though its preceding
  // render used slice 1/mip 1; this rectangle only fits that base image.
  const reference = [], backend = new THREE.WebGPUBackend();
  const command = (source, destination, size) => ({source: {mipLevel: source.mipLevel, origin: {...source.origin}},
    destination: {mipLevel: destination.mipLevel, origin: {...destination.origin}}, size: {...size}});
  backend.device = {queue: {submit() {}}, createCommandEncoder() { return {
    copyTextureToTexture(source, destination, size) { reference.push(command(source, destination, size)); }, finish() { return {}; },
  }; }};
  backend.get(volume.texture).texture = copy.source.texture;
  backend.get(image).texture = copy.destination.texture;
  const context = {renderTarget: volume, textures: volume.textures, depthTexture: null, camera,
    activeCubeFace: 1, activeMipmapLevel: 1};
  THREE.Renderer.prototype.copyFramebufferToTexture.call({
    _currentRenderContext: null, _renderTarget: volume, _activeCubeFace: 1, _activeMipmapLevel: 1,
    _textures: {updateRenderTarget() {}, get: () => context, updateTexture() {}},
    backend, _inspector: {copyFramebufferToTexture() {}},
  }, image, new THREE.Vector4(2, 1, 5, 4));
  assert.deepEqual(command(copy.source, copy.destination, copy.size), reference[0]);
  assert.equal(reference.length, 1);
  assert.deepEqual(reference[0].source, {mipLevel: 0, origin: {x: 2, y: 1, z: 0}});
});

test('queued public copies retain destination generations through framebuffer resize', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial()); const image = new THREE.FramebufferTexture(16, 16);
  renderer.render(scene, camera); renderer.copyFramebufferToTexture(image);
  image.image.width = 8; image.image.height = 8; image.needsUpdate = true;
  renderer.copyFramebufferToTexture(image); await renderer.waitForGPU();
  const recorded = copies(f.events); assert.equal(recorded.length, 2);
  assert.deepEqual(recorded.map(copy => copy.size.width), [16, 8]);
  assert.deepEqual(recorded.map(copy => copy.destination.texture.width), [16, 8]);
  assert.notEqual(recorded[0].destination.texture, recorded[1].destination.texture);
  assert.equal(recorded[0].source.texture, recorded[1].source.texture);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('native texture copies retain queued framebuffer generations, regions and Inspector calls', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const target = new THREE.RenderTarget(16, 16), image = new THREE.FramebufferTexture(16, 16);
  const other = new THREE.FramebufferTexture(16, 16), calls = [];
  renderer.inspector.copyTextureToTexture = (...args) => calls.push(args);
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(target); renderer.render(scene, camera);
  renderer.copyFramebufferToTexture(image); renderer.copyFramebufferToTexture(other);
  const box = new THREE.Box2(new THREE.Vector2(1, 2), new THREE.Vector2(7, 10)), offset = new THREE.Vector2(3, 4);
  assert.equal(renderer.copyTextureToTexture(image, other, box, offset), undefined);
  box.max.x = 400; offset.y = 400;
  renderer.copyTextureToTexture(other, target.texture);
  renderer.copyTextureToTexture(target.texture, image);
  assert.deepEqual(calls, [[image, other], [other, target.texture], [target.texture, image]]);
  image.image.width = image.image.height = 8; image.needsUpdate = true;
  renderer.copyFramebufferToTexture(image);
  assert.equal(copies(f.events).length, 0);
  await renderer.waitForGPU();
  const recorded = copies(f.events);
  assert.equal(recorded.length, 6);
  const [first, second, partial, out, back, resized] = recorded;
  assert.equal(partial.source.texture, first.destination.texture);
  assert.equal(partial.destination.texture, second.destination.texture);
  assert.deepEqual(partial.source.origin, [1, 2, 0]); assert.deepEqual(partial.destination.origin, [3, 4, 0]);
  assert.deepEqual(partial.size, [6, 8, 1]);
  assert.equal(out.source.texture, partial.destination.texture); assert.equal(out.destination.texture, first.source.texture);
  assert.equal(back.source.texture, out.destination.texture); assert.equal(back.destination.texture, partial.source.texture);
  assert.notEqual(resized.destination.texture, first.destination.texture);
  assert.equal(resized.destination.texture.width, 8);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

for (const storage of [false, true])
test(`framebuffer round trips through the same ${storage ? 'storage' : 'sampled'} allocation`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const image = new THREE.FramebufferTexture(16, 16), target = new THREE.RenderTarget(16, 16);
  const texture = storage ? new THREE.StorageTexture(16, 16) : new THREE.DataTexture(new Uint8Array(1024), 16, 16);
  if (!storage) texture.needsUpdate = true;
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(target);
  await renderer.renderAsync(scene, camera);
  renderer.copyFramebufferToTexture(image);
  renderer.copyTextureToTexture(image, texture);
  renderer.copyTextureToTexture(texture, image);
  await renderer.waitForGPU();
  const [seed, write, read] = copies(f.events);
  assert.equal(write.source.texture, seed.destination.texture);
  assert.equal(read.source.texture, write.destination.texture);
  assert.equal(read.destination.texture, seed.destination.texture);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('native framebuffer transfers preserve subresource hazards and generate only level-zero writes', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const image = new THREE.FramebufferTexture(16, 16); image.generateMipmaps = true;
  const target = new THREE.RenderTarget(16, 16);
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(target);
  await renderer.renderAsync(scene, camera); renderer.copyFramebufferToTexture(image);
  const box = new THREE.Box2(new THREE.Vector2(), new THREE.Vector2(8, 8));
  const before = f.device.submissions.length;
  assert.throws(() => renderer.copyTextureToTexture(image, image, box), {code: 'THREE_STORAGE_COPY_FEEDBACK'});
  assert.throws(() => renderer.copyTextureToTexture(image, image, box, null, 0, 2), {code: 'THREE_STORAGE_COPY_BOUNDS'});
  assert.equal(f.device.submissions.length, before);
  renderer.copyTextureToTexture(image, image, box, null, 0, 1);
  const [higher] = f.device.submissions.at(-1);
  assert.equal(higher.length, 1);
  assert.equal(higher[0].source.texture, higher[0].destination.texture);
  assert.equal(higher[0].destination.mipLevel, 1);
  renderer.copyTextureToTexture(target.texture, image);
  const [base] = f.device.submissions.at(-1);
  assert.equal(base.length, 5); assert.equal(base[0].copy, true);
  assert.equal(base[0].destination.texture, higher[0].destination.texture);
  await renderer.waitForGPU();
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

for (const endpoint of ['source', 'destination'])
test(`disposing a queued framebuffer ${endpoint} releases both texture copy leases`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const a = new THREE.FramebufferTexture(16, 16), b = new THREE.FramebufferTexture(16, 16);
  f.mesh(new THREE.MeshBasicMaterial()); renderer.render(scene, camera);
  renderer.copyTextureToTexture(a, b);
  const inputs = renderer._getSampledTextureInputs();
  assert.equal(inputs.diagnostics.framebuffers.bindings, 2);
  (endpoint === 'source' ? a : b).dispose();
  assert.equal(inputs.diagnostics.framebuffers.bindings, 0);
  await assert.rejects(renderer.waitForGPU(), {code: 'THREE_FRAMEBUFFER_TEXTURE_STALE'});
  assert.equal(copies(f.events).length, 0);
});

test('public copy and destination mip generation share one encoder', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial()); await renderer.renderAsync(scene, camera);
  const image = new THREE.FramebufferTexture(16, 16); image.generateMipmaps = true;
  const before = f.device.submissions.length; renderer.copyFramebufferToTexture(image);
  assert.equal(f.device.submissions.length, before + 1);
  const submission = f.device.submissions.at(-1); assert.equal(submission.length, 1);
  assert.equal(submission[0].length, 5); assert.equal(submission[0][0].copy, true);
  assert.equal(submission[0][0].destination.texture.mipLevelCount, 5);
  await renderer.waitForGPU();
});

test('disposed queued framebuffer copies reject and release destination leases', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial()); const image = new THREE.FramebufferTexture(16, 16);
  renderer.render(scene, camera); renderer.copyFramebufferToTexture(image);
  const textures = renderer._getSampledTextureInputs(); image.dispose();
  await assert.rejects(renderer.waitForGPU(), error => error.code === 'THREE_FRAMEBUFFER_TEXTURE_STALE');
  assert.equal(copies(f.events).length, 0);
  assert.equal(textures.diagnostics.framebuffers.bindings, 0);
});

test('invalid public source rectangles fail before queueing copy leases', async t => {
  const f = await fixture(t), {renderer} = f, image = new THREE.FramebufferTexture(8, 8);
  assert.throws(() => renderer.copyFramebufferToTexture(image, new THREE.Vector4(12, 0, 8, 8)), error => error.code === 'F3D_RENDERER_COPY');
  assert.equal(renderer._pending.length, 0); assert.equal(copies(f.events).length, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers?.bindings ?? 0, 0);
});

for (const preload of [false, true])
test(`${preload ? 'initTexture' : 'sampling'} uses the preferred format and a new version can copy a different attachment`, async t => {
  const f = await fixture(t, {outputType: THREE.UnsignedByteType}), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType});
  const image = new THREE.FramebufferTexture(16, 16);
  t.after(() => { target.dispose(); image.dispose(); });
  const previous = THREE.getConsoleFunction(), messages = [];
  THREE.setConsoleFunction((...args) => messages.push(args));
  t.after(() => THREE.setConsoleFunction(previous));
  renderer.setRenderTarget(target);
  if (preload) renderer.initTexture(image);
  const material = new THREE.MeshBasicNodeMaterial();
  material.colorNode = N.texture(image).rgb;
  f.mesh(material); renderer.render(scene, camera);
  assert.equal(image.type, THREE.HalfFloatType);
  renderer.copyFramebufferToTexture(image);
  assert.deepEqual(messages, [['error', 'THREE.WebGPUBackend: copyFramebufferToTexture: Source and destination formats do not match.',
    'rgba16float', 'bgra8unorm']]);
  image.needsUpdate = true;
  renderer.copyFramebufferToTexture(image);
  await renderer.waitForGPU();
  const recorded = copies(f.events);
  assert.equal(recorded.length, 1);
  assert.ok(sampled(meshDraws(f.events)[0]).some(texture => texture.format === 'bgra8unorm'));
  assert.equal(recorded[0].destination.texture.format, 'rgba16float');
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('same-version framebuffer copies preserve source type until reallocation', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial());
  const target = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType}); t.after(() => target.dispose());
  const image = new THREE.FramebufferTexture(16, 16);
  renderer.setRenderTarget(target); renderer.render(scene, camera); renderer.copyFramebufferToTexture(image);
  assert.equal(image.type, THREE.HalfFloatType);
  renderer.setRenderTarget(null); renderer.render(scene, camera); renderer.copyFramebufferToTexture(image);
  assert.equal(image.type, THREE.HalfFloatType, 'initialized same-version texture skips type reassignment');
  image.needsUpdate = true; renderer.copyFramebufferToTexture(image);
  assert.equal(image.type, THREE.UnsignedByteType, 'new version uses the public canvas target');
  await renderer.waitForGPU();
  const recorded = copies(f.events); assert.equal(recorded.length, 3);
  assert.equal(recorded[0].destination.texture, recorded[1].destination.texture);
  assert.notEqual(recorded[1].destination.texture, recorded[2].destination.texture);
  assert.ok(recorded.every(copy => copy.destination.texture.format === 'rgba16float'));
});

test('public direct linear canvas copies submit without an output draw', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  f.mesh(new THREE.MeshBasicMaterial()); await renderer.renderAsync(scene, camera);
  assert.equal(renderer._hdr, false);
  const before = f.events.length, calls = renderer.info.calls;
  renderer.copyFramebufferToTexture(new THREE.FramebufferTexture(16, 16));
  const recorded = copies(f.events.slice(before)); assert.equal(recorded.length, 1);
  assert.equal(recorded[0].source.texture.format, renderer._preferredFormat ?? 'bgra8unorm');
  assert.equal(recorded[0].source.texture.sampleCount, 1);
  assert.equal(f.events.slice(before).flatMap(event => event.draws).length, 0);
  assert.equal(renderer.info.calls, calls); await renderer.waitForGPU();
});

test('public MSAA target copies read resolved primary color', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType, samples: 4});
  t.after(() => target.dispose()); renderer.setRenderTarget(target);
  f.mesh(new THREE.MeshBasicMaterial()); renderer.render(scene, camera);
  renderer.copyFramebufferToTexture(new THREE.FramebufferTexture(16, 16));
  await renderer.waitForGPU();
  const pass = f.events.find(event => event.draws.some(draw => draw.indexed));
  const [copy] = copies(f.events); assert.ok(copy);
  assert.equal(copy.source.texture, pass.desc.colorAttachments[0].resolveTarget.texture);
  assert.equal(copy.source.texture.sampleCount, 1);
  assert.equal(pass.desc.colorAttachments[0].view.texture.sampleCount, 4);
  assert.equal(renderer._targets.capture(target).references, 0);
});

test('disposing a queued public source rejects before copy and releases both leases', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType});
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  renderer.copyFramebufferToTexture(new THREE.FramebufferTexture(16, 16));
  const source = renderer._targets.capture(target), textures = renderer._getSampledTextureInputs();
  assert.ok(source.references > 0); target.dispose();
  await assert.rejects(renderer.waitForGPU(), error => error.code === 'THREE_TARGET_STALE');
  assert.equal(copies(f.events).length, 0); assert.equal(source.references, 0);
  assert.equal(textures.diagnostics.framebuffers.bindings, 0);
});

test('invalid queued direct copies preserve the producer presentation', async t => {
  const f = await fixture(t), {renderer, scene, camera, canvas} = f;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  f.mesh(new THREE.MeshBasicMaterial()); renderer.render(scene, camera);
  const image = new THREE.FramebufferTexture(16, 16);
  renderer.copyFramebufferToTexture(image);
  const textures = renderer._getSampledTextureInputs(); image.dispose();
  await assert.rejects(renderer.waitForGPU(), error => error.code === 'THREE_FRAMEBUFFER_TEXTURE_STALE');
  assert.equal(canvas.acquisitions, 1, 'only the accepted producer acquires a presentation image');
  assert.equal(copies(f.events).length, 0);
  assert.equal(textures.diagnostics.framebuffers.bindings, 0);
});

for (const samples of [0, 4]) test(`public depth snapshots preserve private target storage and ${samples || 1} samples`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16, {samples}); t.after(() => target.dispose());
  renderer.setRenderTarget(target);
  f.mesh(new THREE.MeshBasicMaterial());
  renderer.render(scene, camera);
  const depth = new THREE.DepthTexture(16, 16);
  renderer.copyFramebufferToTexture(depth);
  const consumer = new THREE.Scene(), material = new THREE.MeshBasicNodeMaterial();
  material.colorNode = N.vec3(N.textureLoad(depth, N.ivec2(0, 0)).r);
  consumer.add(new THREE.Mesh(new THREE.PlaneGeometry(), material));
  renderer.setRenderTarget(null); renderer.render(consumer, camera); await renderer.waitForGPU();
  const recorded = copies(f.events); assert.equal(recorded.length, 1);
  const copy = recorded[0], at = f.events.indexOf(copy);
  const producer = f.events.slice(0, at).find(event => event.draws.some(draw => draw.indexed));
  assert.equal(target.depthTexture, null, 'copying private depth does not manufacture a public depth attachment');
  assert.equal(copy.source.texture, producer.desc.depthStencilAttachment.view.texture);
  assert.equal(copy.destination.texture.sampleCount, samples || 1);
  assert.equal(depth.type, THREE.UnsignedIntType, 'depth destination type remains authored');
  assert.ok(meshDraws(f.events.slice(at + 1)).some(draw => sampled(draw).includes(copy.destination.texture)));
  assert.equal(renderer._getSampledTextureInputs().diagnostics.depth.bindings, 0);
});

test('public mip depth snapshots retain each accepted source image and match the pinned framebuffer copy', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16); target.texture.generateMipmaps = true;
  t.after(() => target.dispose()); f.mesh(new THREE.MeshBasicMaterial());
  const depth = new THREE.DepthTexture(8, 8); t.after(() => depth.dispose());
  const levels = [1, 2, 0, 4];
  for (const mipLevel of levels) {
    renderer.setRenderTarget(target, 0, mipLevel); renderer.render(scene, camera);
    depth.image.width = depth.image.height = Math.max(1, 16 >> mipLevel);
    depth.needsUpdate = true; renderer.copyFramebufferToTexture(depth);
  }
  renderer.setRenderTarget(target, 0, 3); await renderer.waitForGPU();
  const recorded = copies(f.events); assert.equal(recorded.length, levels.length);
  assert.equal(renderer.getActiveMipmapLevel(), 3); assert.equal(target.depthTexture, null);
  const sourceTarget = new THREE.RenderTarget(16, 16), backend = new THREE.WebGPUBackend(), reference = [];
  const sourceTextures = new SourceTextures({}, backend, {memory: {renderTargets: 0}});
  sourceTextures.updateTexture = () => {};
  const command = (source, destination, size) => ({source: {mipLevel: source.mipLevel, origin: {...source.origin}},
    destination: {mipLevel: destination.mipLevel, origin: {...destination.origin}}, size: {...size}});
  backend.device = {queue: {submit() {}}, createCommandEncoder() { return {
    copyTextureToTexture(source, destination, size) { reference.push(command(source, destination, size)); }, finish() { return {}; },
  }; }};
  for (const [index, copy] of recorded.entries()) {
    const mipLevel = levels[index], before = f.events.slice(0, f.events.indexOf(copy));
    const producer = before.findLast(event => event.draws.some(draw => draw.indexed));
    assert.equal(producer.desc.colorAttachments[0].view.descriptor.baseMipLevel, mipLevel);
    assert.equal(copy.source.texture, producer.desc.depthStencilAttachment.view.texture);
    assert.equal(copy.source.texture.width, Math.max(1, 16 >> mipLevel));
    assert.equal(copy.source.texture.height, Math.max(1, 16 >> mipLevel));
    assert.equal(copy.destination.texture.width, copy.source.texture.width);
    assert.equal(copy.destination.texture.height, copy.source.texture.height);
    sourceTextures.updateRenderTarget(sourceTarget, mipLevel);
    const context = sourceTextures.get(sourceTarget);
    assert.equal(context.depthTexture, context.depthTextureMips[mipLevel]);
    assert.equal(Math.max(1, context.depthTexture.image.width), copy.source.texture.width);
    assert.equal(Math.max(1, context.depthTexture.image.height), copy.source.texture.height);
    backend.get(context.depthTexture).texture = copy.source.texture;
    backend.get(depth).texture = copy.destination.texture;
    backend.copyFramebufferToTexture(depth, context, new THREE.Vector4(0, 0, copy.size.width, copy.size.height));
    assert.deepEqual(command(copy.source, copy.destination, copy.size), reference[index]);
    assert.equal(copy.source.mipLevel, 0, 'the selected private image has its own mip zero');
  }
  assert.equal(new Set(recorded.map(copy => copy.source.texture)).size, levels.length);
  assert.equal(new Set(recorded.map(copy => copy.destination.texture)).size, levels.length);
  assert.equal(renderer._targets.capture(target).references, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.depth.bindings, 0);
});

test('mip depth snapshots reject base-sized destinations before capturing a copy', async t => {
  const f = await fixture(t), {renderer} = f;
  const target = new THREE.RenderTarget(16, 16); target.texture.generateMipmaps = true;
  t.after(() => target.dispose()); renderer.setRenderTarget(target, 0, 1);
  const depth = new THREE.DepthTexture(16, 16); t.after(() => depth.dispose());
  assert.throws(() => renderer.copyFramebufferToTexture(depth), {code: 'F3D_RENDERER_COPY'});
  assert.equal(copies(f.events).length, 0); assert.equal(f.canvas.acquisitions ?? 0, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.depth?.bindings ?? 0, 0);
});

for (const [samples, stencil, expected, core = true] of [[0, false, 1], [2, false, 1], [4, false, 4], [4, true, 4], [8, true, 4], [8, false, 1, false]])
test(`public converted canvas depth copies retain scene samples and aspects (${samples}, stencil=${stencil}, core=${core})`, async t => {
  const f = await fixture(t, {samples, stencil}, false), {renderer, scene, camera, canvas} = f;
  if (!core) f.device.features.delete('core-features-and-limits');
  await renderer.init();
  assert.equal(renderer.samples, core ? samples : 0);
  f.mesh(new THREE.MeshBasicMaterial()); await renderer.renderAsync(scene, camera);
  const depth = new THREE.DepthTexture(16, 16, stencil ? THREE.UnsignedInt248Type : THREE.UnsignedIntType);
  if (stencil) depth.format = THREE.DepthStencilFormat;
  t.after(() => depth.dispose());
  const acquired = canvas.acquisitions;
  assert.equal(renderer.getRenderTarget(), null);
  assert.equal(renderer.currentSamples, 0, 'the presentation uses one sample independently of scene MSAA');
  renderer.copyFramebufferToTexture(depth);
  assert.equal(renderer.getRenderTarget(), null);
  assert.equal(renderer._framebufferCopySamples, undefined);
  const [copy] = copies(f.events); assert.ok(copy, 'prepared copies submit synchronously');
  const producer = f.events.find(event => event.draws.some(draw => draw.indexed));
  assert.equal(copy.source.texture, producer.desc.depthStencilAttachment.view.texture);
  assert.equal(copy.source.texture.sampleCount, expected);
  assert.equal(copy.destination.texture.sampleCount, expected);
  assert.equal(copy.destination.texture.format, stencil ? 'depth24plus-stencil8' : 'depth24plus');
  assert.equal(depth.type, stencil ? THREE.UnsignedInt248Type : THREE.UnsignedIntType);
  assert.equal(canvas.acquisitions, acquired, 'scene depth copies never acquire the presentation texture');
  await renderer.waitForGPU();
  assert.equal(renderer._getSampledTextureInputs().diagnostics.depth.bindings, 0);
});

for (const options of [{}, {antialias: true}, {linear: true}])
  test(`viewport depth reads preceding draws and preserves later depth loads ${JSON.stringify(options)}`, async t => {
    const {linear, ...parameters} = options, f = await fixture(t, parameters), {renderer, scene, camera} = f;
    if (linear) renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    const prefix = f.mesh(new THREE.MeshBasicMaterial()); prefix.renderOrder = -1;
    const material = new THREE.MeshBasicNodeMaterial();
    material.colorNode = N.vec3(N.viewportDepthTexture().r); material.depthWrite = false;
    f.mesh(material);
    await renderer.compileAsync(scene, camera);
    assert.equal(copies(f.events).length, 0, 'compilation does not snapshot depth');
    await renderer.renderAsync(scene, camera);
    const recorded = copies(f.events); assert.equal(recorded.length, 1);
    const copy = recorded[0], at = f.events.indexOf(copy);
    assert.equal(copy.source.texture.format, 'depth24plus');
    assert.equal(copy.source.texture.sampleCount, options.antialias ? 4 : 1);
    assert.equal(meshDraws(f.events.slice(0, at)).length, 1);
    const after = f.events.slice(at + 1).find(event => event.draws.some(draw => draw.indexed));
    assert.equal(after.desc.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(after.desc.depthStencilAttachment.view.texture, copy.source.texture);
    assert.ok(sampled(after.draws.find(draw => draw.indexed)).includes(copy.destination.texture));
    assert.equal(renderer._getSampledTextureInputs().diagnostics.depth.bindings, 0);
  });

test('public depth snapshots preserve matching depth/stencil and float target formats', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f; f.mesh(new THREE.MeshBasicMaterial());
  for (const [type, format, stencilBuffer, native] of [[THREE.UnsignedInt248Type, THREE.DepthStencilFormat, true, 'depth24plus-stencil8'],
    [THREE.FloatType, THREE.DepthFormat, false, 'depth32float']]) {
    const attached = new THREE.DepthTexture(16, 16, type); attached.format = format;
    const target = new THREE.RenderTarget(16, 16, {depthTexture: attached, stencilBuffer}); t.after(() => target.dispose());
    renderer.setRenderTarget(target); renderer.render(scene, camera);
    const depth = new THREE.DepthTexture(16, 16, type); depth.format = format;
    renderer.copyFramebufferToTexture(depth); await renderer.waitForGPU();
    const copy = copies(f.events).at(-1);
    assert.equal(copy.source.texture.format, native); assert.equal(copy.destination.texture.format, native);
    assert.equal(copy.source.aspect, undefined); assert.equal(copy.destination.aspect, undefined);
    assert.equal(depth.type, type); assert.equal(depth.format, format);
  }
});

test('depth snapshots retain queued generations and reject disposed destinations', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f; f.mesh(new THREE.MeshBasicMaterial());
  const depth = new THREE.DepthTexture(8, 8);
  for (const size of [8, 16]) {
    const target = new THREE.RenderTarget(size, size); t.after(() => target.dispose());
    renderer.setRenderTarget(target); renderer.render(scene, camera);
    if (size === 16) { depth.image.width = depth.image.height = size; depth.needsUpdate = true; }
    renderer.copyFramebufferToTexture(depth);
  }
  await renderer.waitForGPU();
  const recorded = copies(f.events);
  assert.deepEqual(recorded.map(copy => copy.destination.texture.width), [8, 16]);
  assert.notEqual(recorded[0].destination.texture, recorded[1].destination.texture);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.depth.bindings, 0);
  const second = await fixture(t), target = new THREE.RenderTarget(16, 16), disposed = new THREE.DepthTexture(16, 16);
  t.after(() => target.dispose()); second.renderer.setRenderTarget(target);
  second.mesh(new THREE.MeshBasicMaterial()); second.renderer.render(second.scene, second.camera);
  second.renderer.copyFramebufferToTexture(disposed);
  const owner = second.renderer._getSampledTextureInputs(); disposed.dispose();
  await assert.rejects(second.renderer.waitForGPU(), {code: 'THREE_DEPTH_TEXTURE_STALE'});
  assert.equal(copies(second.events).length, 0);
  assert.equal(owner.diagnostics.depth.bindings, 0);
});

// Exercise the internal pre-init capture path directly. Public WebGPU
// renderAsync waits for initialization before accepting a target selection.
function deferredCapture(renderer, scene, camera) {
  renderer._renderCall(scene, camera);
  assert.ok(renderer._pending.some(request => request.nodeCaptureDeferred));
  return renderer._drain;
}

for (const acceptedMip of [0, 1]) test(`deferred depth capture retains accepted mip ${acceptedMip} and restores the public selector`, async t => {
  const f = await fixture(t, {}, false), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16); target.texture.generateMipmaps = true;
  t.after(() => target.dispose()); renderer.setRenderTarget(target, 0, acceptedMip);
  const material = new THREE.MeshBasicNodeMaterial(); material.colorNode = N.vec3(N.viewportDepthTexture().r);
  f.mesh(material);
  const pending = deferredCapture(renderer, scene, camera);
  renderer.setRenderTarget(target, 0, 1 - acceptedMip);
  if (acceptedMip === 0) {
    await pending; await renderer.waitForGPU();
    assert.equal(copies(f.events).length, 1);
  } else await assert.rejects(pending, {code: 'F3D_RENDERER_COPY'});
  assert.equal(renderer.getActiveMipmapLevel(), 1 - acceptedMip);
});

test('selecting a native cube mip is independent of private depth attachment admission', async t => {
  const {renderer, textures, events} = await fixture(t);
  const target = new THREE.CubeRenderTarget(16);
  target.texture.generateMipmaps = true;
  t.after(() => target.dispose());
  const before = [textures.length, events.length];
  renderer.setRenderTarget(target, 3, 1);
  assert.equal(renderer.getRenderTarget(), target);
  assert.equal(renderer.getActiveCubeFace(), 3);
  assert.equal(renderer.getActiveMipmapLevel(), 1);
  assert.throws(() => renderer.setRenderTarget(target, 6, 1), {code: 'THREE_TARGET_FACE'});
  assert.throws(() => renderer.setRenderTarget(target, 3, 5), {code: 'THREE_TARGET_MIP'});
  assert.throws(() => renderer.clear(), {code: 'THREE_TARGET_MIP'});
  assert.deepEqual([textures.length, events.length], before);
  renderer.setRenderTarget(target, 3, 0);
  renderer.clear();
  await renderer.waitForGPU();
  assert.equal(events.at(-1).desc.colorAttachments[0].view.descriptor.baseArrayLayer, 3);
});

for (const changed of ['target', 'face', 'mip']) test(`deferred scene capture preserves a later ${changed} selection after observing its accepted view`, async t => {
  const f = await fixture(t, {}, false), {renderer, scene, camera} = f;
  const target = new THREE.CubeRenderTarget(16), other = new THREE.RenderTarget(8, 8);
  target.texture.generateMipmaps = true; other.texture.generateMipmaps = true;
  t.after(() => { target.dispose(); other.dispose(); });
  const accepted = [target, 1, 0], later = changed === 'target' ? [other, 0, 0]
    : changed === 'face' ? [target, 4, 0] : [target, 1, 1];
  const selection = () => [renderer.getRenderTarget(), renderer.getActiveCubeFace(), renderer.getActiveMipmapLevel()];
  const observed = [];
  scene.onBeforeRender = () => observed.push(['before', ...selection()]);
  scene.onAfterRender = () => observed.push(['after', ...selection()]);
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(...accepted);
  const pending = deferredCapture(renderer, scene, camera);
  renderer.setRenderTarget(...later);
  assert.deepEqual(selection(), later);
  await pending; await renderer.waitForGPU();
  assert.deepEqual(observed, [['before', ...accepted], ['after', ...accepted]], 'capture never exposes a later selector to source hooks');
  assert.deepEqual(selection(), later, 'temporary capture selection must not replace application state');
  assert.equal(meshDraws(f.events).length, 1);
  const pass = f.events.find(event => event.draws.some(draw => draw.indexed));
  assert.equal(pass.desc.colorAttachments[0].view.texture.width, 16, 'the accepted render keeps its original destination');
});

for (const phase of ['onBeforeRender', 'onAfterRender']) for (const sameView of [false, true])
test(`deferred ${phase} preserves an explicit ${sameView ? 'same-view' : 'different-view'} selection`, async t => {
  const f = await fixture(t, {}, false), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16), later = new THREE.RenderTarget(8, 8), selected = new THREE.CubeRenderTarget(16);
  selected.texture.generateMipmaps = true;
  t.after(() => { target.dispose(); later.dispose(); selected.dispose(); });
  const desired = sameView ? [target, 0, 0] : [selected, 3, 1];
  let calls = 0;
  scene[phase] = () => {
    calls++;
    assert.equal(renderer.getRenderTarget(), target, 'the hook starts in the captured context');
    renderer.setRenderTarget(...desired);
  };
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(target);
  const pending = deferredCapture(renderer, scene, camera); renderer.setRenderTarget(later);
  await pending; await renderer.waitForGPU();
  assert.equal(calls, 1);
  assert.deepEqual([renderer.getRenderTarget(), renderer.getActiveCubeFace(), renderer.getActiveMipmapLevel()], desired);
  assert.equal(meshDraws(f.events).length, 1);
});

for (const phase of ['onBeforeRender', 'onAfterRender']) for (const select of [false, true])
test(`throwing deferred ${phase} ${select ? 'retains its explicit selection' : 'releases its borrowed selection'}`, async t => {
  const f = await fixture(t, {}, false), {renderer, scene, camera} = f;
  const target = new THREE.RenderTarget(16, 16), later = new THREE.RenderTarget(8, 8);
  t.after(() => { target.dispose(); later.dispose(); });
  const failure = new Error('authored hook failed'); let calls = 0;
  scene[phase] = () => {
    calls++;
    assert.equal(renderer.getRenderTarget(), target);
    if (select) renderer.setRenderTarget(target, 0, 0);
    throw failure;
  };
  f.mesh(new THREE.MeshBasicMaterial()); renderer.setRenderTarget(target);
  const pending = deferredCapture(renderer, scene, camera); renderer.setRenderTarget(later);
  await assert.rejects(pending, error => error === failure);
  assert.equal(calls, 1);
  assert.equal(renderer.getRenderTarget(), select ? target : later);
  assert.equal(renderer.getActiveCubeFace(), 0); assert.equal(renderer.getActiveMipmapLevel(), 0);
  assert.equal(meshDraws(f.events).length, phase === 'onAfterRender' ? 1 : 0, 'authored exceptions preserve source partial effects');
});
