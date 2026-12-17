/** Native r186 material masks through the renderer facade and GPU command owner.
 * The recording device verifies source WGSL and submitted uniform bytes, not pixels. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/src/Three.WebGPU.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const nativeDraws = device => device.snapshots.flat().filter(draw => draw.streams.size && draw.pipeline.vertex.entryPoint === 'main');
const shader = draw => draw.pipeline.fragment.module.code;
// The pinned NodeManager refreshes custom groups only on version changes
// unless the group explicitly requests per-object updates.
const mask = (name, value) => N.uniform(value, 'bool').setName(name).setGroup(N.uniformGroup(name + 'Group', 1, 'object'));

function fixture(t) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => {};
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: index => ({index})});
  let configured;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [64, 64], format: configured.format, usage: configured.usage})})};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const material = new T.MeshBasicNodeMaterial(), geometry = new T.PlaneGeometry(), mesh = new T.Mesh(geometry, material);
  mesh.frustumCulled = false;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4; scene.add(mesh);
  t.after(() => { renderer.dispose(); material.dispose(); geometry.dispose(); });
  return {renderer, device, scene, camera, material, geometry, mesh};
}

// Every test mask owns a one-word source uniform group. Find the actual WGSL
// binding and decode the bytes selected by the submitted dynamic offset.
function maskValue(draw, name) {
  const declaration = shader(draw).match(new RegExp('@binding\\(\\s*(\\d+)\\s*\\)\\s*@group\\(\\s*(\\d+)\\s*\\)\\s*var<uniform>\\s+' + name + 'Group\\s*:'));
  assert.ok(declaration, 'source shader declares the mask uniform group');
  const binding = Number(declaration[1]), slot = Number(declaration[2]), {group, offsets} = draw.groups.get(slot);
  const resource = group.entries.find(entry => entry.binding === binding).resource;
  const dynamic = group.layout.entries.filter(entry => entry.buffer?.hasDynamicOffset).sort((a, b) => a.binding - b.binding);
  const index = dynamic.findIndex(entry => entry.binding === binding);
  const offset = (resource.offset ?? 0) + (index < 0 ? 0 : offsets[index]);
  const bytes = draw.contents.get(resource.buffer);
  assert.equal(resource.size, 16, 'source bool occupies a padded uniform group');
  return new DataView(bytes.buffer, bytes.byteOffset + offset, resource.size).getUint32(0, true);
}

test('native boolean masks retain accepted callback values while reusing the source program', async t => {
  const f = fixture(t), visible = mask('visibleMask', true); f.material.maskNode = visible;
  const accepted = [true, false, true], objects = []; let active = false;
  visible.onObjectUpdate(frame => {
    if (!active) return visible.value;
    objects.push(frame.object); return accepted[objects.length - 1];
  });
  await f.renderer.init(); await f.renderer.compileAsync(f.scene, f.camera); active = true;
  // Queue two accepted frames before either submits, then overwrite the live
  // uniform. Both packets must retain their respective bool value.
  f.renderer.render(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); visible.value = true; await drain(f.renderer);
  const first = nativeDraws(f.device); assert.equal(first.length, 2);
  assert.deepEqual(first.map(draw => maskValue(draw, 'visibleMask')), [1, 0]);
  const pipelines = f.device.pipelines.length;
  f.renderer.render(f.scene, f.camera); visible.value = false; await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.deepEqual(draws.map(draw => maskValue(draw, 'visibleMask')), [1, 0, 1]);
  assert.deepEqual(objects, [f.mesh, f.mesh, f.mesh], 'retained masks run each source object update exactly once');
  assert.equal(f.device.pipelines.length, pipelines, 'uniform-only changes do not compile another pipeline');
  assert.ok(draws.every(draw => draw.pipeline === draws[0].pipeline));
  assert.match(shader(draws[0]), /visibleMask\s*:\s*u32/);
  assert.match(shader(draws[0]), /bool\(\s*visibleMaskGroup\.visibleMask\s*\)/);
  assert.match(shader(draws[0]), /discard;/);
});

test('native source mask predicates can be added, replaced and removed without stale discard', async t => {
  const f = fixture(t); f.material.colorNode = N.vec4(.25, .5, .75, 1);
  const render = async () => { f.renderer.render(f.scene, f.camera); await drain(f.renderer); return nativeDraws(f.device).at(-1); };
  await f.renderer.init();
  const plain = await render(); assert.doesNotMatch(shader(plain), /discard;/);
  f.material.maskNode = N.positionLocal.x.greaterThan(0); f.material.needsUpdate = true;
  const first = await render(); assert.match(shader(first), /\.x\s*>\s*0\.0/); assert.match(shader(first), /discard;/);
  assert.match(shader(first), /positionLocal/); assert.match(first.pipeline.vertex.module.code, /positionLocal/);
  assert.notEqual(first.pipeline, plain.pipeline);
  f.material.maskNode = N.positionLocal.y.lessThan(0); f.material.needsUpdate = true;
  const replacement = await render(); assert.match(shader(replacement), /\.y\s*<\s*0\.0/);
  assert.doesNotMatch(shader(replacement), /\.x\s*>\s*0\.0/); assert.notEqual(replacement.pipeline, first.pipeline);
  f.material.maskNode = null; f.material.needsUpdate = true;
  const removed = await render(); assert.doesNotMatch(shader(removed), /discard;/);
  assert.notEqual(removed.pipeline, replacement.pipeline);
});

test('custom fragmentNode retains source precedence over maskNode and activates it when removed', async t => {
  const f = fixture(t), visible = mask('fragmentMask', false); let updates = 0;
  visible.onObjectUpdate(() => { updates++; return false; }); f.material.maskNode = visible;
  f.material.fragmentNode = N.vec4(.25, .5, .75, 1);
  const render = async () => { f.renderer.render(f.scene, f.camera); await drain(f.renderer); return nativeDraws(f.device).at(-1); };
  await f.renderer.init();
  const custom = await render(); assert.doesNotMatch(shader(custom), /fragmentMask|discard;/); assert.equal(updates, 0);
  f.material.fragmentNode = null; f.material.needsUpdate = true;
  const standard = await render(); assert.match(shader(standard), /discard;/);
  assert.equal(maskValue(standard, 'fragmentMask'), 0); assert.equal(updates, 1);
  f.material.fragmentNode = N.vec4(.75, .5, .25, 1); f.material.needsUpdate = true;
  const restored = await render(); assert.doesNotMatch(shader(restored), /fragmentMask|discard;/); assert.equal(updates, 1);
});

function withShadows(t, f) {
  f.renderer.shadowMap.enabled = true; f.renderer.shadowMap.type = T.PCFShadowMap;
  f.mesh.castShadow = true; f.mesh.position.set(.25, .25, .25);
  const material = new T.MeshStandardNodeMaterial(), geometry = new T.PlaneGeometry(4, 4);
  material.colorNode = N.uniform(new T.Color(.5, .375, .25)).setName('maskShadowReceiver');
  const receiver = new T.Mesh(geometry, material); receiver.position.z = -.5; receiver.receiveShadow = true; receiver.frustumCulled = false;
  const light = new T.DirectionalLight(0xffffff, 2); light.position.set(-3, 4, 5);
  light.castShadow = true; light.shadow.mapSize.set(32, 16);
  Object.assign(light.shadow.camera, {left: -4, right: 4, top: 4, bottom: -4, near: .1, far: 20});
  light.shadow.camera.updateProjectionMatrix(); f.scene.add(receiver, light, light.target);
  t.after(() => { material.dispose(); geometry.dispose(); });
  return light;
}

function shadowDraws(device) {
  const pipelines = new Set(device.passes.filter(pass => {
    const target = pass.desc.depthStencilAttachment?.view?.texture; return target?.width === 32 && target?.height === 16;
  }).flatMap(pass => pass.draws.map(draw => draw.pipeline)));
  return nativeDraws(device).filter(draw => pipelines.has(draw.pipeline));
}

test('native shadows inherit masks, honor maskShadowNode and restore inheritance on removal', async t => {
  const f = fixture(t), visible = mask('colorMask', false), shadow = mask('shadowMask', true);
  f.material.maskNode = visible; withShadows(t, f);
  // ShadowNode updates a given camera at most once per animation frame.
  const render = async () => {
    f.renderer._nodes.nodeFrame.update();
    f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  };
  await f.renderer.init(); await render();
  const inherited = shadowDraws(f.device); assert.equal(inherited.length, 1);
  assert.equal(maskValue(inherited[0], 'colorMask'), 0); assert.match(shader(inherited[0]), /discard;/);
  const color = nativeDraws(f.device).filter(draw => shader(draw).includes('colorMask') && !inherited.includes(draw));
  assert.equal(color.length, 1); assert.equal(maskValue(color[0], 'colorMask'), 0);
  visible.value = true; await render();
  const updated = shadowDraws(f.device); assert.equal(updated.length, 2);
  assert.deepEqual(updated.map(draw => maskValue(draw, 'colorMask')), [0, 1]);
  assert.equal(updated[0].pipeline, updated[1].pipeline, 'bool changes retain the shadow program');
  // Source Renderer._getShadowNodes invalidates on material.version.
  visible.value = false; f.material.maskShadowNode = shadow; f.material.needsUpdate = true; await render();
  const overridden = shadowDraws(f.device).at(-1);
  assert.equal(maskValue(overridden, 'shadowMask'), 1); assert.doesNotMatch(shader(overridden), /colorMask/);
  const shadowPackets = shadowDraws(f.device);
  const colorPacket = nativeDraws(f.device).filter(draw => shader(draw).includes('colorMask') && !shadowPackets.includes(draw)).at(-1);
  assert.equal(maskValue(colorPacket, 'colorMask'), 0); assert.doesNotMatch(shader(colorPacket), /shadowMask/);
  f.material.maskShadowNode = null; f.material.needsUpdate = true; await render();
  const restored = shadowDraws(f.device).at(-1); assert.match(shader(restored), /discard;/);
  assert.equal(maskValue(restored, 'colorMask'), 0); assert.doesNotMatch(shader(restored), /shadowMask/);
  assert.notEqual(restored.pipeline, overridden.pipeline);
});
