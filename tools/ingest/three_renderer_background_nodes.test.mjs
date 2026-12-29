/** Retained native PMREM generation through the actual facade and command
 * owner. The recording GPU proves resource/callback/FIFO behavior, not pixels. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import SourceNodeManager from '../../upstream/three.js/src/renderers/common/nodes/NodeManager.js';
import SourcePMREMNode from '../../upstream/three.js/src/nodes/pmrem/PMREMNode.js';
import {createThreeNodeBackgrounds} from './three_node_background.mjs';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {nativeTSLScenarios} from '../../tests/e2e/webgpu_renderer/scenarios_native_tsl.js';
const Renderer = createWebGPURendererClass(THREE, {maxDraws: 64, maxBindings: 64}), N = THREE.TSL;
function panorama(value = 0x3800) {
  const texture = new THREE.DataTexture(new Uint16Array(64 * 32 * 4).fill(value), 64, 32,
    THREE.RGBAFormat, THREE.HalfFloatType);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.colorSpace = THREE.LinearSRGBColorSpace; texture.needsUpdate = true;
  return texture;
}
function cube(value = 0x3800) {
  const faces = Array.from({length: 6}, (_, index) => {
    const data = new Uint16Array(16 * 16 * 4).fill(value + index);
    for (let i = 3; i < data.length; i += 4) data[i] = 0x3400;
    return new THREE.DataTexture(data, 16, 16, THREE.RGBAFormat, THREE.HalfFloatType);
  });
  const texture = new THREE.CubeTexture(faces); texture.type = THREE.HalfFloatType;
  texture.minFilter = texture.magFilter = THREE.LinearFilter; texture.generateMipmaps = false;
  texture.colorSpace = THREE.LinearSRGBColorSpace; texture.needsUpdate = true;
  return texture;
}
function fixture(t) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.textures = []; device.textureWrites = [];
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => {
    destination.texture.pixels = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice();
    device.textureWrites.push({texture: destination.texture, layer: destination.origin?.[2] ?? 0,
      bytes: destination.texture.pixels});
  };
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 32], format: configuration.format, usage: 16, presentation: true}); }
  })};
  const renderer = new Renderer({canvas, device}); t.after(() => renderer.dispose());
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const material = new THREE.MeshStandardNodeMaterial({metalness: .25, roughness: .5});
  material.colorNode = N.uniform(new THREE.Color(.5, .25, .125)).setName('environmentSurface');
  scene.add(new THREE.Mesh(new THREE.PlaneGeometry(), material)); scene.environment = panorama();
  return {renderer, device, scene, camera, material};
}
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
// The native output graph renders the scene into a linear attachment, then
// draws one conversion quad on the canvas. Count both destinations explicitly.
function checkCanvasFrames({renderer, device}, frames, otherTargets) {
  assert.equal(renderer.info.f3d.presentedRenders, frames);
  assert.equal(renderer.info.f3d.offscreenRenders, otherTargets + frames);
  const outputs = device.snapshots.filter(draws => draws.some(draw => draw.presentation));
  assert.equal(outputs.length, frames);
  assert.ok(outputs.every(draws => draws.length === 1));
  return device.snapshots.filter(draws => !draws.some(draw => draw.presentation));
}
const pbrDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.fragment?.module?.code?.includes('environmentSurface'));
const targetTextures = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource?.texture).filter(texture => texture?.format === 'rgba16float');
function uniformValues(draw) {
  return [...draw.groups.values()].flatMap(({group, offsets}) => group.entries.flatMap(({resource}) => {
    if (!resource.buffer) return [];
    const bytes = draw.contents.get(resource.buffer);
    const offset = (resource.offset ?? 0) + (offsets[0] ?? 0);
    return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)];
  }));
}

test('screen background accepts loading, transformed UVs and queued pixel versions', async t => {
  const f = fixture(t); await f.renderer.init();
  const scene = new THREE.Scene(), source = scene.background = new THREE.DataTexture(null, 0, 0);
  t.after(() => source.dispose());
  const draw = () => f.renderer.render(scene, f.camera);
  draw(); await f.renderer.waitForGPU();
  assert.equal(f.device.textureWrites.length, 0);
  source.image = {width: 8, height: 4, data: new Uint8Array(8 * 4 * 4).fill(81)};
  source.needsUpdate = true; draw();
  source.offset.set(.125, .25); source.repeat.set(.75, .5);
  scene.backgroundIntensity = .375;
  draw();
  source.image.data.fill(99); source.needsUpdate = true;
  source.offset.set(.5, .75); draw();
  source.image.data.fill(0);
  await f.renderer.waitForGPU();
  const frames = checkCanvasFrames(f, 4, 0);
  assert.equal(frames.length, 4);
  const textures = frames.map(([sky]) => [...sky.groups.values()].flatMap(({group}) => group.entries)
    .find(entry => entry.resource?.texture).resource.texture);
  assert.equal(textures[0].width, 1);
  assert.equal(textures[1].width, 8);
  assert.equal(textures[1], textures[2]);
  assert.notEqual(textures[2], textures[3]);
  assert.deepEqual(f.device.textureWrites.map(write => write.bytes[0]), [81, 99]);
  const transformed = uniformValues(frames[2][0]);
  assert.ok([.125, .25, .375, .75].every(value => transformed.includes(value)));
  assert.equal(source.matrix.elements[6], .5);
  assert.equal(scene.background, source); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('disposing and reusing a screen background releases its private program each time', async t => {
  const f = fixture(t); await f.renderer.init();
  f.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const scene = new THREE.Scene(), source = scene.background = new THREE.DataTexture(new Uint8Array(64), 4, 4);
  const disposals = [];
  source.addEventListener('dispose', event => disposals.push(event.target));
  for (const value of [37, 83, 129]) {
    source.image.data.fill(value); source.needsUpdate = true;
    f.renderer.render(scene, f.camera); await f.renderer.waitForGPU();
    assert.equal(f.renderer._nodeProgramSupport.diagnostics.programs, 1);
    source.dispose();
    assert.equal(f.renderer._nodeProgramSupport.diagnostics.programs, 0);
    assert.equal(scene.background, source);
  }
  assert.deepEqual(f.device.textureWrites.map(write => write.bytes[0]), [37, 83, 129]);
  assert.deepEqual(disposals, [source, source, source]);
});

test('blurred source background shares the PBR atlas and captures queued source controls', async t => {
  const f = fixture(t); await f.renderer.init();
  f.scene.background = f.scene.environment;
  f.scene.backgroundBlurriness = .25; f.scene.backgroundIntensity = .375; f.scene.backgroundRotation.y = .25;
  const children = f.scene.children.slice();
  f.renderer.render(f.scene, f.camera);
  f.scene.backgroundBlurriness = .625; f.scene.backgroundIntensity = .875; f.scene.backgroundRotation.y = .75;
  f.renderer.render(f.scene, f.camera);
  f.scene.backgroundIntensity = 3; f.scene.backgroundRotation.y = 1.5;
  await drain(f.renderer);
  assert.deepEqual(f.scene.children, children);
  checkCanvasFrames(f, 2, 13);
  const frames = f.device.snapshots.filter(draws => draws.some(draw => draw.pipeline.fragment?.module?.code?.includes('environmentSurface')));
  assert.equal(frames.length, 2);
  for (const draws of frames) {
    assert.equal(draws.length, 2);
    assert.equal(draws[0].pipeline.primitive.frontFace, 'cw');
    assert.equal(draws[0].pipeline.primitive.cullMode, 'back');
    assert.equal(draws[0].pipeline.depthStencil.depthWriteEnabled, false);
    assert.ok(draws[1].pipeline.fragment.module.code.includes('environmentSurface'));
  }
  assert.ok(uniformValues(frames[0][0]).includes(.25));
  assert.ok(uniformValues(frames[0][0]).includes(.375));
  assert.ok(uniformValues(frames[1][0]).includes(.625));
  assert.ok(uniformValues(frames[1][0]).includes(.875));
  assert.ok(uniformValues(frames[0][0]).some(value => Math.abs(value - Math.cos(.25)) < 1e-6));
  assert.ok(uniformValues(frames[1][0]).some(value => Math.abs(value - Math.cos(.75)) < 1e-6));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
test('blurred background draws before fixed materials with sorting disabled', async t => {
  const f = fixture(t); await f.renderer.init();
  f.scene.background = f.scene.environment; f.scene.environment = null;
  f.scene.backgroundBlurriness = .5;
  f.scene.children[0].material = new THREE.MeshBasicMaterial({color: 0xff0000});
  f.renderer.sortObjects = false;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const draws = checkCanvasFrames(f, 1, 13).at(-1);
  assert.equal(draws.length, 2);
  assert.equal(draws[0].pipeline.primitive.frontFace, 'cw');
  assert.equal(draws[0].pipeline.depthStencil.depthWriteEnabled, false);
  assert.equal(draws[1].pipeline.depthStencil.depthWriteEnabled, true);
  assert.equal(f.scene.children.length, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});
test('queued background swaps retain differently sized atlases and reuse earlier texture identities', async t => {
  const f = fixture(t); await f.renderer.init();
  const first = f.scene.environment, second = panorama(0x3400);
  second.image = {data: new Uint16Array(128 * 64 * 4).fill(0x3400), width: 128, height: 64};
  second.needsUpdate = true;
  f.scene.environment = null; f.scene.backgroundBlurriness = .5;
  f.scene.children[0].material = new THREE.MeshBasicMaterial({color: 0xff0000});
  for (const texture of [first, second, first]) {
    f.scene.background = texture; f.renderer.render(f.scene, f.camera);
  }
  await drain(f.renderer);
  const frames = f.device.snapshots.filter(draws => draws.length === 2 && draws[0].pipeline.primitive?.frontFace === 'cw');
  assert.equal(frames.length, 3);
  const atlases = frames.map(draws => targetTextures(draws[0])[0]);
  assert.ok(atlases.every(Boolean)); assert.notEqual(atlases[0], atlases[1]); assert.equal(atlases[0], atlases[2]);
  assert.notEqual(atlases[0].height, atlases[1].height);
  assert.equal(f.scene.children.length, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const mapping of [THREE.EquirectangularReflectionMapping, THREE.EquirectangularRefractionMapping])
test(`sharp panorama ${mapping} loads alongside PBR and reuses its converted cube after blur`, async t => {
  const f = fixture(t); await f.renderer.init();
  const source = f.scene.background = f.scene.environment = new THREE.DataTexture(null, 0, 0);
  source.mapping = mapping;
  const children = f.scene.children.slice(), filter = source.minFilter, mipmaps = source.generateMipmaps;
  t.after(() => source.dispose());
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  assert.equal(source.image.data, null);
  source.image = {width: 64, height: 32, data: new Uint8Array(64 * 32 * 4).fill(110)};
  source.needsUpdate = true;
  draw();
  assert.equal(source.minFilter, filter); assert.equal(source.generateMipmaps, mipmaps);
  f.scene.backgroundBlurriness = .5; draw();
  f.scene.backgroundBlurriness = 0; f.scene.backgroundRotation.y = .5; draw();
  await f.renderer.waitForGPU();
  const frames = f.device.snapshots.filter(draws => draws.some(draw =>
    draw.pipeline.fragment?.module?.code?.includes('environmentSurface')));
  assert.equal(frames.length, 4);
  const skyCube = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
    .map(entry => entry.resource).find(view => view?.dimension === 'cube')?.texture;
  const loading = skyCube(frames[0][0]), ready = skyCube(frames[1][0]);
  assert.equal(loading.width, 1); assert.equal(loading.depthOrArrayLayers, 6);
  assert.equal(loading.destroyed, true, 'the temporary cube retires after the pending draw completes');
  assert.equal(ready.width, 32); assert.equal(ready.depthOrArrayLayers, 6);
  assert.equal(skyCube(frames[3][0]), ready);
  const atlas = targetTextures(frames[2][0])[0];
  assert.equal(atlas.width, 336); assert.equal(targetTextures(frames[2][1])[0], atlas);
  assert.ok(uniformValues(frames[3][0]).some(value => Math.abs(value - Math.cos(.5)) < 1e-6));
  checkCanvasFrames(f, 4, 6 + 13);
  assert.deepEqual(f.scene.children, children); assert.equal(f.scene.background, source);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('ordinary cube skies use the source sphere with orthographic cameras and captured face uploads', async t => {
  const f = fixture(t); await f.renderer.init(); f.scene.environment = null;
  const target = new THREE.RenderTarget(32, 32); t.after(() => target.dispose());
  f.renderer.setRenderTarget(target);
  f.scene.children[0].material = new THREE.MeshBasicMaterial({color: 0xff0000});
  const source = cube(); f.scene.background = source;
  const camera = new THREE.OrthographicCamera(-2, 2, 1, -1, .1, 30); camera.position.z = 4;
  const children = f.scene.children.slice();
  f.renderer.render(f.scene, camera);
  source.image.forEach((face, index) => face.image.data.fill(0x3400 + index));
  source.needsUpdate = true;
  f.scene.backgroundIntensity = .375; f.scene.backgroundRotation.y = .5;
  camera.zoom = 2; camera.updateProjectionMatrix();
  f.renderer.render(f.scene, camera);
  source.image.forEach(face => face.image.data.fill(0));
  f.scene.backgroundIntensity = 9; camera.zoom = 7; camera.updateProjectionMatrix();
  await f.renderer.waitForGPU();
  const frames = f.device.snapshots.filter(draws => draws.length === 2);
  assert.equal(frames.length, 2);
  const cubes = frames.map(draws => {
    const sky = draws[0];
    assert.equal(sky.pipeline.primitive.frontFace, 'cw');
    assert.equal(sky.pipeline.depthStencil.depthWriteEnabled, false);
    assert.ok(sky.pipeline.fragment.module.code.includes('texture_cube<f32>'));
    return [...sky.groups.values()].flatMap(({group}) => group.entries)
      .map(entry => entry.resource).find(view => view?.dimension === 'cube')?.texture;
  });
  assert.ok(cubes.every(Boolean)); assert.notEqual(cubes[0], cubes[1]);
  for (let version = 0; version < 2; version++) {
    const writes = f.device.textureWrites.filter(write => write.texture === cubes[version]);
    assert.equal(writes.length, 6);
    for (const write of writes) {
      const values = new Uint16Array(write.bytes.buffer);
      assert.equal(values[0], (version === 0 ? 0x3800 : 0x3400) + write.layer);
    }
  }
  assert.ok(uniformValues(frames[1][0]).includes(.375));
  assert.ok(uniformValues(frames[1][0]).some(value => Math.abs(value - Math.cos(.5)) < 1e-6));
  assert.equal(f.renderer.info.f3d.offscreenRenders, 2, 'only the two source target renders; no PMREM conversion');
  assert.deepEqual(f.scene.children, children); assert.equal(f.scene.background, source);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('sharp cube backgrounds share the pinned CubeMapNode and its default texture until disposal', t => {
  const texture = cube(), backgrounds = createThreeNodeBackgrounds(THREE, {});
  t.after(() => { backgrounds.dispose(); texture.dispose(); });
  const scenes = [new THREE.Scene(), new THREE.Scene(), new THREE.Scene()];
  for (const scene of scenes) scene.background = texture;
  const read = scene => {
    let cubeNode;
    backgrounds.get(scene).material.colorNode.traverse(node => {
      if (node instanceof THREE.CubeMapNode) cubeNode = node;
    });
    assert.equal(cubeNode?.envNode.value, texture);
    assert.ok(cubeNode._defaultTexture.isCubeTexture);
    return cubeNode;
  };
  const random = t.mock.method(Math, 'random');
  const node = read(scenes[0]), cold = random.mock.callCount();
  assert.equal(read(scenes[1]), node);
  assert.equal(cold - (random.mock.callCount() - cold), 8, 'only the first selection creates the texture and source UUIDs');
  random.mock.restore();
  let disposals = 0;
  node.addEventListener('dispose', () => disposals++);
  texture.dispose();
  assert.equal(disposals, 1);
  assert.notEqual(read(scenes[2]), node);
});

test('cube backgrounds retain the r186 mode per scene and share the last texture selection', async t => {
  const f = fixture(t); await f.renderer.init();
  const a = new THREE.Scene(), b = new THREE.Scene(), first = cube(), second = cube(0x3000);
  const target = new THREE.RenderTarget(32, 32), source = new SourceNodeManager({}, {});
  t.after(() => { target.dispose(); first.dispose(); second.dispose(); });
  f.renderer.setRenderTarget(target);
  const check = async (scene, texture, blur) => {
    scene.background = texture; scene.backgroundBlurriness = blur;
    const expected = source.getBackgroundNode(scene) instanceof SourcePMREMNode;
    f.renderer.render(scene, f.camera); await f.renderer.waitForGPU();
    const sky = f.device.snapshots.at(-1)[0];
    assert.equal(sky.pipeline.fragment.module.code.includes('fn roughnessToMip'), expected);
  };
  await check(a, first, 0); await check(a, second, .5);
  await check(a, first, .5); // Same blur, so the first cube retains its raw node.
  await check(b, first, .5); await check(b, first, 0); await check(b, first, .5);
  await check(a, first, .5); // B's forced change cannot replace A's current graph.
  await check(a, second, .5); await check(a, first, .5);
  first.dispose();
  await check(new THREE.Scene(), first, 0);
  const c = new THREE.Scene();
  c.background = new THREE.Color(0x233b48);
  source.getBackgroundNode(c); f.renderer.render(c, f.camera); await f.renderer.waitForGPU();
  await check(c, first, .5); // Switching from a color crosses zero blur too.
  c.backgroundNode = N.uniform(new THREE.Color(.5, .25, .75));
  c.backgroundBlurriness = 0;
  source.getBackgroundNode(c); f.renderer.render(c, f.camera); await f.renderer.waitForGPU();
  await check(new THREE.Scene(), first, .5); // Authored nodes still update the texture cache.
  const hidden = cube();
  hidden.addEventListener('dispose', function again() {
    hidden.removeEventListener('dispose', again);
    hidden.dispose();
  });
  c.background = hidden;
  f.renderer.render(c, f.camera); await f.renderer.waitForGPU();
  hidden.dispose(); // The outer dispatch still has a snapshot of the original listeners.
});

test('cube backgrounds keep independent raw and PMREM programs across queued blur transitions', async t => {
  const f = fixture(t); await f.renderer.init(); f.scene.environment = null;
  const target = new THREE.RenderTarget(32, 32); t.after(() => target.dispose());
  f.renderer.setRenderTarget(target);
  f.scene.children[0].material = new THREE.MeshBasicMaterial({color: 0xff0000});
  const source = cube(); f.scene.background = source;
  for (const [blur, intensity] of [[0, .375], [.5, .625], [0, .875], [.75, .25]]) {
    f.scene.backgroundBlurriness = blur; f.scene.backgroundIntensity = intensity;
    f.renderer.render(f.scene, f.camera);
  }
  f.scene.backgroundBlurriness = 0; f.scene.backgroundIntensity = 9;
  await f.renderer.waitForGPU();
  const frames = f.device.snapshots.filter(draws => draws.length === 2 && draws[0].pipeline.primitive?.frontFace === 'cw');
  assert.equal(frames.length, 4);
  for (const [index, intensity] of [.375, .625, .875, .25].entries()) {
    assert.ok(uniformValues(frames[index][0]).includes(intensity));
    const shader = frames[index][0].pipeline.fragment.module.code;
    assert.equal(shader.includes('texture_cube<f32>'), index % 2 === 0);
    assert.equal(shader.includes('fn roughnessToMip'), index % 2 === 1);
  }
  assert.equal(frames[0][0].pipeline.fragment.module.code, frames[2][0].pipeline.fragment.module.code);
  assert.equal(frames[1][0].pipeline.fragment.module.code, frames[3][0].pipeline.fragment.module.code);
  assert.equal(targetTextures(frames[1][0])[0], targetTextures(frames[3][0])[0]);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 17, 'four source frames share one 13-pass PMREM atlas');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('authored H7 sky nodes take precedence and capture original render context and controls', async t => {
  const f = fixture(t); await f.renderer.init(); f.scene.environment = null;
  f.scene.children[0].material = new THREE.MeshBasicMaterial({color: 0xff0000});
  f.scene.background = new THREE.CubeTexture();
  const bottom = N.uniform(new THREE.Color(.125, .25, .5)).setName('authoredSky');
  let updates = 0, disposed = 0;
  bottom.onRenderUpdate(frame => {
    assert.equal(frame.scene, f.scene); assert.equal(frame.camera, f.camera);
    assert.equal(f.scene.children.includes(frame.object), false); updates++;
    return bottom.value;
  });
  const sky = N.screenUV.y.mix(bottom, N.color(0xe7eaeb));
  sky.addEventListener('dispose', () => { disposed++; });
  f.scene.backgroundNode = sky; f.scene.backgroundIntensity = .375;
  const children = f.scene.children.slice();
  f.renderer.render(f.scene, f.camera);
  bottom.value.setRGB(.75, .625, .25); f.scene.backgroundIntensity = .875;
  f.renderer.render(f.scene, f.camera);
  bottom.value.setRGB(0, 0, 0); f.scene.backgroundIntensity = 9;
  await drain(f.renderer);
  const frames = f.device.snapshots.filter(draws => draws[0]?.pipeline.fragment?.module?.code?.includes('authoredSky'));
  assert.equal(frames.length, 2); assert.ok(frames.every(draws => draws.length === 2));
  assert.equal(updates, 2);
  assert.ok(uniformValues(frames[0][0]).includes(.125)); assert.ok(uniformValues(frames[0][0]).includes(.375));
  assert.ok(uniformValues(frames[1][0]).includes(.75)); assert.ok(uniformValues(frames[1][0]).includes(.875));
  checkCanvasFrames(f, 2, 0);
  assert.deepEqual(f.scene.children, children); assert.equal(f.renderer._nodeCaptureBytes, 0);
  f.renderer.dispose(); assert.equal(disposed, 0, 'renderer does not own the authored background node');
});
test('authored sky replacement preserves queued graphs and overrides a color without forcing a clear', async t => {
  const f = fixture(t); await f.renderer.init(); f.scene.environment = null;
  f.scene.children[0].material = new THREE.MeshBasicMaterial({color: 0xff0000});
  f.scene.background = new THREE.Color(0xffffff); f.renderer.autoClear = false;
  f.scene.backgroundNode = N.uniform(new THREE.Color(.125, .25, .5)).setName('firstSky');
  f.renderer.render(f.scene, f.camera);
  f.scene.backgroundNode = N.uniform(new THREE.Color(.75, .625, .25)).setName('secondSky');
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const frames = checkCanvasFrames(f, 2, 0);
  assert.equal(frames.length, 2);
  assert.ok(frames[0][0].pipeline.fragment.module.code.includes('firstSky'));
  assert.ok(frames[1][0].pipeline.fragment.module.code.includes('secondSky'));
  assert.ok(f.device.passes.every(pass => pass.desc.colorAttachments[0].loadOp === 'load'));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
test('unsupported authored background resources fail before callbacks or submission', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  f.scene.environment = null;
  f.scene.backgroundNode = N.texture(new THREE.CubeTexture());
  f.material.colorNode.onObjectUpdate(() => { updates++; return new THREE.Color(.5, .25, .125); });
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  assert.equal(updates, 0); assert.equal(f.device.submissions.length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});


test('registered blurred-background scenario queues three independent target captures', async t => {
  const f = fixture(t); await f.renderer.init();
  const scenario = nativeTSLScenarios.native_tsl_background_blur(THREE, f.renderer);
  f.renderer.render(scenario.scene, scenario.camera); await drain(f.renderer);
  const frames = f.device.snapshots.filter(draws => draws.length === 2 && draws[0].pipeline.primitive?.frontFace === 'cw');
  assert.equal(frames.length, 3);
  for (const [index, blur] of [.08, .72, .32].entries())
    assert.ok(uniformValues(frames[index][0]).some(value => Math.abs(value - blur) < 1e-6));
  assert.ok(uniformValues(frames[2][0]).some(value => Math.abs(value - .42) < 1e-6));
  checkCanvasFrames(f, 1, 13 + 3);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
