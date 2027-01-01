/** Pinned mirror lifecycle through native recording-device draws and NodeFrame. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import NodeFrame from '../../upstream/three.js/src/nodes/core/NodeFrame.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {createThreeNodeEffects} from './three_node_effects.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const Renderer = createWebGPURendererClass(T);
const sampledTextures = draw => [...draw.groups.values()].flatMap(({group}) =>
  group.entries.map(entry => entry.resource?.texture).filter(Boolean));
const colorTexture = pass => (pass.desc.colorAttachments[0].resolveTarget ?? pass.desc.colorAttachments[0].view).texture;
const reflectionPasses = device => device.passes.filter(pass =>
  pass.draws.length && colorTexture(pass).format === 'rgba16float');

function fixture(t, options = {}) {
  const device = geometryDevice();
  device.limits.maxTextureDimension2D = 8192; device.limits.maxBindingsPerBindGroup = 1000;
  device.createTexture = desc => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      createView(view = {}) { return {texture, ...view}; }, destroy() { this.destroyed = true; }};
    return texture;
  };
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  let configured;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [canvas.width, canvas.height], format: configured.format, usage: 16}); },
  })};
  const renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const output = new T.RenderTarget(32, 32), scene = new T.Scene();
  const camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const mirror = T.TSL.reflector(options), material = new T.MeshBasicNodeMaterial();
  material.colorNode = mirror;
  const plane = new T.Mesh(new T.PlaneGeometry(4, 4), material);
  plane.add(mirror.target);
  const box = new T.Mesh(new T.BoxGeometry(), new T.MeshBasicMaterial({color: 0xff0000}));
  box.position.z = 1; scene.add(plane, box); renderer.setRenderTarget(output);
  const submit = device.queue.submit;
  device.queue.submit = commands => {
    for (const passes of commands) for (const pass of passes) {
      for (const attachment of pass.desc.colorAttachments)
        for (const view of [attachment.view, attachment.resolveTarget].filter(Boolean))
          assert.ok(!view.texture.destroyed, 'queued output generation is alive at submission');
      for (const draw of pass.draws) for (const texture of sampledTextures(draw))
        assert.ok(!texture.destroyed, 'queued sampled generation is alive at submission');
    }
    submit(commands);
  };
  t.after(() => {
    renderer.dispose(); mirror.dispose(); output.dispose();
    plane.geometry.dispose(); material.dispose(); box.geometry.dispose(); box.material.dispose();
  });
  return {renderer, device, output, scene, camera, mirror, material, plane, box};
}

for (const ArrayType of [Uint8Array, Uint16Array])
test(`reflecting a skinned mesh keeps both builders after ${ArrayType.name} joint upload`, async t => {
  const f = fixture(t, {depth: true, bounces: false});
  const light = new T.PointLight();
  light.colorNode = T.TSL.color(0xffffff);
  const geometry = f.box.geometry, count = geometry.attributes.position.count;
  const joints = new T.BufferAttribute(new ArrayType(count * 4), 4);
  geometry.setAttribute('skinIndex', joints);
  geometry.setAttribute('skinWeight', new T.Float32BufferAttribute(
    Array.from({length: count * 4}, (_, i) => i % 4 === 0 ? 1 : 0), 4));
  const mesh = new T.SkinnedMesh(geometry, new T.MeshPhysicalMaterial());
  const joint = new T.Bone();
  mesh.add(joint);
  mesh.bind(new T.Skeleton([joint]));
  mesh.position.copy(f.box.position);
  f.scene.remove(f.box);
  f.scene.add(mesh, light);
  t.after(() => { mesh.skeleton.dispose(); mesh.material.dispose(); });
  await f.renderer.init();
  const draw = async () => {
    f.renderer._nodes.nodeFrame.update();
    f.renderer.render(f.scene, f.camera);
    await f.renderer.waitForGPU();
  };
  await draw();
  assert.ok(joints.array instanceof Uint32Array);
  const next = new T.Material().id;
  joint.position.x = .2;
  await draw();
  assert.equal(new T.Material().id, next + 1, 'a warm draw must not repeat fromMaterial()');
  assert.equal(mesh.skeleton.boneMatrices[12], Math.fround(.2));
  assert.equal(reflectionPasses(f.device).length, 2);
});

test('a generated 2D target allocates private depth at the selected mip without republishing color', async t => {
  const {renderer} = fixture(t);
  await renderer.init();
  const {memory, memoryMap} = renderer.info;
  for (const level of [0, 1]) {
    const target = new T.RenderTarget(32, 16, {type: T.HalfFloatType, generateMipmaps: true});
    const entry = renderer._targets.capture(target), version = target.texture.version, before = memory.texturesSize;
    const select = mipLevel => {
      renderer._targets.captureResolvePolicy(entry, {mipLevel});
      assert.equal(renderer._targets.capture(target), entry);
      assert.equal(target.texture.version, version + 1);
      return entry.sourceTextures.depth;
    };
    const first = select(level);
    assert.equal(memoryMap.get(first), level ? 512 : 2048);
    assert.equal(memoryMap.get(target.texture), 5460);
    const other = select(1 - level);
    assert.notEqual(other, first);
    assert.equal(select(level), first);
    assert.equal(memory.texturesSize - before, 8020);
    target.dispose();
    // r186 only removes its currently selected depth image from Info.
    assert.equal(memory.texturesSize - before, level ? 2048 : 512);
    assert.ok(!memoryMap.has(first) && memoryMap.has(other));
  }
});

test('mipmapped reflectors publish private depth and color versions on each queued resize', async t => {
  const {renderer, mirror, camera, scene, device} = fixture(t, {generateMipmaps: true, bounces: false});
  device.createRenderPipeline = desc => ({...desc, getBindGroupLayout: () => ({})});
  await renderer.init();
  renderer.render(scene, camera);
  const base = mirror.reflector, target = base.renderTargets.get(base.virtualCameras.get(camera));
  const {texture} = target, {memoryMap} = renderer.info;
  const first = renderer._targets.capture(target), version = texture.version;
  assert.equal(memoryMap.get(texture), Math.round(32 * 32 * 8 * 1.333));
  assert.equal(target.depthTexture, null);
  const depth = first.sourceTextures.depth;
  assert.ok(depth.isDepthTexture && depth.renderTarget === target);
  assert.equal(memoryMap.get(depth), 32 * 32 * 4);
  renderer._nodes.nodeFrame.update();
  renderer.render(scene, camera);
  assert.equal(texture.version, version);
  assert.equal(renderer._targets.capture(target), first);
  renderer.setSize(48, 40, false);
  renderer._nodes.nodeFrame.update();
  renderer.render(scene, camera);
  assert.equal(texture.version, version + 1);
  assert.equal(memoryMap.has(depth), false);
  const second = renderer._targets.capture(target).sourceTextures.depth;
  assert.equal(memoryMap.get(second), 48 * 40 * 4);
  await renderer.waitForGPU();
  target.dispose();
  assert.ok(!memoryMap.has(texture) && !memoryMap.has(second));
});

for (const samples of [0, 4]) test('queued native reflectors retain resized and per-camera targets, samples=' + samples, async t => {
  const f = fixture(t, {samples});
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  const base = f.mirror.reflector, virtual = base.virtualCameras.get(f.camera), first = base.renderTargets.get(virtual);
  const color = first.texture;
  f.renderer.setSize(48, 40, false); base.resolutionScale = .5; f.camera.position.x = .5;
  f.renderer.render(f.scene, f.camera);
  assert.equal(base.virtualCameras.get(f.camera), virtual);
  assert.equal(base.renderTargets.get(virtual), first); assert.equal(first.texture, color);
  assert.deepEqual([first.width, first.height], [24, 20]);
  const otherCamera = f.camera.clone(); otherCamera.position.x = -.5;
  f.renderer.render(f.scene, otherCamera);
  const second = base.renderTargets.get(base.virtualCameras.get(otherCamera));
  assert.notEqual(second, first); assert.equal(base.renderTargets.size, 2);
  assert.equal(f.renderer.getRenderTarget(), f.output); assert.equal(f.material.visible, true);
  assert.equal(f.scene.name, '');
  await f.renderer.waitForGPU();
  const passes = reflectionPasses(f.device), outputs = passes.map(colorTexture);
  assert.equal(passes.length, 3);
  assert.deepEqual(outputs.map(texture => [texture.width, texture.height]), [[32, 32], [24, 20], [24, 20]]);
  assert.notEqual(outputs[0], outputs[1]); assert.notEqual(outputs[1], outputs[2]);
  assert.ok(passes.every(pass => pass.desc.colorAttachments[0].view.texture.sampleCount === (samples || 1)));
  const readers = f.device.snapshots.flat().map(sampledTextures).filter(textures => textures.some(texture => outputs.includes(texture)));
  assert.deepEqual(readers.map(textures => textures.find(texture => outputs.includes(texture))), outputs);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('reflected color and depth retain their matching generations through a queued resize', async t => {
  const f = fixture(t, {depth: true}), depth = f.mirror.getDepthNode();
  f.material.colorNode = f.mirror.mul(depth);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.renderer.setSize(48, 40, false); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const passes = reflectionPasses(f.device), colors = passes.map(colorTexture);
  const depths = passes.map(pass => pass.desc.depthStencilAttachment.view.texture);
  assert.equal(passes.length, 2);
  const readers = f.device.snapshots.flat().map(sampledTextures).filter(textures => textures.some(texture => colors.includes(texture)));
  assert.equal(readers.length, 2);
  for (let i = 0; i < readers.length; i++) {
    assert.ok(readers[i].includes(colors[i])); assert.ok(readers[i].includes(depths[i]));
    assert.deepEqual([colors[i].width, colors[i].height], i ? [48, 40] : [32, 32]);
  }
  assert.notEqual(colors[0], colors[1]); assert.notEqual(depths[0], depths[1]);
});

test('back-facing mirrors retain shared placeholders across generated shader builds', async t => {
  const f = fixture(t), placeholder = f.mirror.value;
  f.scene.remove(f.box); f.material.side = T.DoubleSide;
  f.camera.position.z = -4; f.camera.lookAt(0, 0, 0);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  assert.equal(f.mirror.value, placeholder); assert.equal(f.mirror.reflector.hasOutput, false);
  const scene = new T.Scene(), target = new T.Object3D(), material = new T.MeshBasicNodeMaterial({side: T.DoubleSide});
  let generated;
  material.colorNode = T.TSL.Fn(() => {
    generated ??= T.TSL.reflector({target, resolutionScale: .5});
    return generated;
  })();
  const plane = new T.Mesh(new T.PlaneGeometry(4, 4), material); plane.add(target); scene.add(plane);
  t.after(() => { generated?.dispose(); plane.geometry.dispose(); material.dispose(); });
  f.renderer.setSize(48, 40, false); f.renderer.render(scene, f.camera);
  assert.equal(generated.value, placeholder); assert.equal(generated.reflector.hasOutput, false);
  await f.renderer.waitForGPU();
  const readers = f.device.snapshots.flat().map(sampledTextures).filter(textures => textures.length);
  assert.equal(readers.length, 2);
  assert.deepEqual(readers.map(textures => [textures[0].width, textures[0].height]), [[32, 32], [24, 20]]);
  assert.notEqual(readers[0][0], readers[1][0]);
});

test('explicit reflection-target disposal continues to invalidate queued work', async t => {
  const f = fixture(t);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.mirror.reflector.renderTargets.values().next().value.dispose();
  await assert.rejects(f.renderer.waitForGPU(), {code: 'THREE_TARGET_STALE'});
  assert.equal(f.device.submissions.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function sourceFixture(t, options = {}) {
  const mirror = new T.ReflectorNode(options), base = mirror.reflector, scene = new T.Scene();
  const camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  camera.coordinateSystem = T.WebGPUCoordinateSystem; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  const material = new T.MeshBasicNodeMaterial(), outer = new T.RenderTarget(), calls = [], scopes = [], active = new Set();
  let selected = outer, mrt = {name: 'outer MRT'};
  const renderer = {
    coordinateSystem: T.WebGPUCoordinateSystem, autoClear: false,
    getDrawingBufferSize: size => size.set(32, 24),
    getRenderTarget: () => selected, setRenderTarget(value) { selected = value; },
    getMRT: () => mrt, setMRT(value) { mrt = value; },
    render(root, virtual) {
      calls.push({target: selected, camera: virtual, scopes: [...active], materialVisible: material.visible,
        autoClear: this.autoClear, name: root.name, mrt});
      this.onRender?.();
    },
    clear() {},
    _targets: {withNativeEffectTargets(targets, run) {
      assert.ok(targets.every(target => !active.has(target)));
      scopes.push([...targets]); for (const target of targets) active.add(target);
      try { return run(); } finally { for (const target of targets) active.delete(target); }
    }},
  };
  const effects = createThreeNodeEffects(T, renderer, {fail(code, message) { throw Object.assign(new Error(message), {code}); }});
  const frame = new NodeFrame(); Object.assign(frame, {renderer, scene, camera, material, frameId: 1, renderId: 1});
  effects.inspectReflector(mirror);
  t.after(() => { effects.dispose(); mirror.dispose(); outer.dispose(); material.dispose(); });
  return {mirror, base, scene, camera, material, renderer, effects, frame, calls, scopes, active, outer};
}

for (const bounces of [false, true]) test('source reflection frequency and camera isolation stay intact, bounces=' + bounces, t => {
  const f = sourceFixture(t, {bounces});
  assert.equal(f.base.renderTargets.size, 0, 'inspection must not create the source camera or target early');
  f.effects.updateReflector(f.base, f.frame);
  assert.equal(f.calls.length, 1); assert.deepEqual(f.calls[0].scopes, []);
  const scope = f.renderer._targets.withNativeEffectTargets;
  f.renderer._targets.withNativeEffectTargets = () => assert.fail('a skipped source update must not inspect targets');
  try { f.effects.updateReflector(f.base, f.frame); }
  finally { f.renderer._targets.withNativeEffectTargets = scope; }
  f.frame.renderId++; f.effects.updateReflector(f.base, f.frame);
  assert.equal(f.calls.length, bounces ? 2 : 1);
  f.frame.frameId++; f.frame.renderId++; f.effects.updateReflector(f.base, f.frame);
  const current = f.base.renderTargets.get(f.base.virtualCameras.get(f.camera));
  assert.deepEqual(f.calls.at(-1).scopes, [current]);
  f.frame.camera = f.camera.clone(); f.frame.frameId++; f.frame.renderId++;
  f.effects.updateReflector(f.base, f.frame);
  assert.equal(f.base.renderTargets.size, 2); assert.deepEqual(f.calls.at(-1).scopes, []);
  assert.equal(f.renderer.getRenderTarget(), f.outer); assert.equal(f.renderer.autoClear, false);
  assert.equal(f.material.visible, true); assert.equal(f.scene.name, '');
  assert.ok(f.calls.every(call => !call.materialVisible && call.autoClear && call.name.endsWith('[ Reflector ]') && call.mrt === null));
  assert.equal(f.active.size, 0);
});

test('a source no-bounce rejection leaves the same-frame update available', t => {
  const f = sourceFixture(t), inner = new T.ReflectorNode({bounces: false}), base = inner.reflector;
  t.after(() => inner.dispose()); f.effects.inspectReflector(inner);
  f.renderer.onRender = () => f.effects.updateReflector(base, f.frame);
  f.effects.updateReflector(f.base, f.frame);
  assert.equal(base.renderTargets.size, 0);
  assert.equal(f.frame.updateBeforeMap.get(base).frameId, 0, 'return false restores the source marker');
  f.renderer.onRender = null; f.effects.updateReflector(base, f.frame);
  assert.equal(base.renderTargets.size, 1); assert.equal(f.frame.updateBeforeMap.get(base).frameId, 1);
});

test('changed reflector methods and cache accessors do not acquire source resize scopes', t => {
  const f = sourceFixture(t); f.effects.updateReflector(f.base, f.frame);
  const prototype = Object.getPrototypeOf(f.base), source = prototype.updateBefore, scopes = f.scopes.length;
  let calls = 0;
  prototype.updateBefore = function () { calls++; assert.equal(f.active.size, 0); };
  try { f.frame.renderId++; f.effects.updateReflector(f.base, f.frame); }
  finally { prototype.updateBefore = source; }
  assert.equal(calls, 1); assert.equal(f.scopes.length, scopes);
  let reads = 0;
  const descriptor = Object.getOwnPropertyDescriptor(f.base, 'virtualCameras');
  Object.defineProperty(f.base, 'virtualCameras', {configurable: true, get() { reads++; return descriptor.value; }});
  f.effects.inspectReflector(f.mirror); assert.equal(reads, 0);
  Object.defineProperty(f.base, 'virtualCameras', descriptor);
});
