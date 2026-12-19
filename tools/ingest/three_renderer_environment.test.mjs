/** Retained native PMREM generation through the actual facade and command
 * owner. The recording GPU proves resource/callback/FIFO behavior, not pixels. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
const Renderer = createWebGPURendererClass(THREE, {maxDraws: 64, maxBindings: 64}), N = THREE.TSL;
function panorama(value = 0x3800) {
  const texture = new THREE.DataTexture(new Uint16Array(64 * 32 * 4).fill(value), 64, 32,
    THREE.RGBAFormat, THREE.HalfFloatType);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.colorSpace = THREE.LinearSRGBColorSpace; texture.needsUpdate = true;
  return texture;
}
function fixture(t, {linear = true} = {}) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.textures = []; device.panoramaUploads = [];
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => {
    destination.texture.pixels = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice();
    if (destination.texture.width === 64 && destination.texture.height === 32)
      device.panoramaUploads.push({bytes: destination.texture.pixels.slice(),
        drawsBefore: device.snapshots.reduce((count, draws) => count + draws.length, 0)});
  };
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 32], format: configuration.format, usage: 16}); }
  })};
  const renderer = new Renderer({canvas, device}); t.after(() => renderer.dispose());
  // Isolate PMREM passes from the native canvas output conversion.
  if (linear) renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const material = new THREE.MeshStandardNodeMaterial({metalness: .25, roughness: .5});
  material.colorNode = N.uniform(new THREE.Color(.5, .25, .125)).setName('environmentSurface');
  scene.add(new THREE.Mesh(new THREE.PlaneGeometry(), material)); scene.environment = panorama();
  return {renderer, device, scene, camera, material};
}
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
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
for (const [Material, mapping] of [
  [THREE.MeshStandardMaterial, THREE.EquirectangularReflectionMapping],
  [THREE.MeshPhysicalMaterial, THREE.EquirectangularRefractionMapping],
]) test(`${Material.name} renders while a scene panorama loads and filters it once on arrival`, async t => {
  const f = fixture(t); await f.renderer.init();
  const mesh = f.scene.children[0], material = mesh.material = new Material();
  const source = f.scene.environment = new THREE.DataTexture(null, 0, 0);
  source.mapping = mapping; source.minFilter = source.magFilter = THREE.LinearFilter;
  t.after(() => { material.dispose(); source.dispose(); });
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw(); await f.renderer.waitForGPU();
  draw(); await f.renderer.waitForGPU();
  assert.equal(f.device.panoramaUploads.length, 0);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 0);
  source.image = {width: 64, height: 32, data: new Uint8Array(64 * 32 * 4).fill(80)};
  source.needsUpdate = true;
  draw();
  // The first ready frame runs PMREM, but only shared bindings refresh.
  // A scene intensity change makes the observer refresh object bindings.
  f.scene.environmentIntensity = .375;
  draw();
  draw();
  await f.renderer.waitForGPU();
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment?.module?.code?.includes('iblIrradiance'));
  assert.equal(draws.length, 5);
  for (const draw of draws.slice(0, 3)) assert.equal(targetTextures(draw).length, 0);
  const atlas = targetTextures(draws[3])[0];
  assert.equal(atlas.width, 336); assert.equal(targetTextures(draws[4])[0], atlas);
  assert.ok(uniformValues(draws[3]).includes(.375));
  assert.equal(f.device.panoramaUploads.length, 1);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13);
});

test('native PBR reuses its atlas and prepares requested refresh before draw callbacks', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  f.material.colorNode.onObjectUpdate(() => { updates++; return new THREE.Color(.5, .25, .125); });
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(pbrDraws(f.device).length, 1);
  const initialPasses = f.renderer.info.f3d.offscreenRenders;
  assert.equal(initialPasses, 13, 'the pinned 16px cube faces produce one conversion and twelve filter draws');
  const first = pbrDraws(f.device)[0], atlas = targetTextures(first)[0]; assert.ok(atlas);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.offscreenRenders, initialPasses);
  assert.equal(targetTextures(pbrDraws(f.device)[1])[0], atlas);
  assert.equal(updates, 2);
  const programs = f.renderer._nodeProgramSupport;
  const descriptor = programs.compile(f.material, f.scene.children[0], {scene: f.scene, camera: f.camera});
  f.scene.environment.needsPMREMUpdate = true;
  assert.throws(() => programs.captureDraw(descriptor), {code: 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH'});
  assert.equal(updates, 2, 'standalone draw capture requires the ordered preparation boundary');
  f.material.needsUpdate = true; // unchanged key keeps the existing graph for ordered refresh
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 3);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 2 * initialPasses);
  assert.equal(pbrDraws(f.device).length, 3);
  assert.equal(targetTextures(pbrDraws(f.device)[2])[0], atlas);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('equal PBR keys share the first projected panorama until a sampler change splits the builder', async t => {
  const f = fixture(t); await f.renderer.init();
  f.material.envMap = panorama(0x3400);
  const second = new THREE.Mesh(f.scene.children[0].geometry, f.material.clone());
  second.material.envMap = panorama(0x3000);
  second.renderOrder = -1; f.scene.add(second);
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  second.renderOrder = 1; draw();
  f.material.envMap.wrapS = THREE.RepeatWrapping; f.material.needsUpdate = true; draw();
  await f.renderer.waitForGPU();
  const atlases = pbrDraws(f.device).map(draw => targetTextures(draw)[0]);
  assert.equal(atlases.length, 6); assert.ok(atlases[0]);
  assert.ok([1, 2, 3, 5].every(index => atlases[index] === atlases[0]));
  assert.ok(atlases[4] && atlases[4] !== atlases[0]);
  assert.deepEqual(f.device.panoramaUploads.map(({bytes}) => new Uint16Array(bytes.buffer)[0]), [0x3000, 0x3400]);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 26); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('scene and material PBR inputs switch at source key changes across queued renders', async t => {
  const f = fixture(t); await f.renderer.init();
  const local = panorama(0x3400), draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  f.material.envMap = local; draw();
  f.material.needsUpdate = true; draw();
  f.material.envMap = null; draw();
  f.scene.environment = panorama(0x3000); draw();
  f.material.envMap = local; f.material.dispose(); draw();
  await f.renderer.waitForGPU();
  const atlases = pbrDraws(f.device).map(draw => targetTextures(draw)[0]);
  assert.equal(atlases.length, 6);
  assert.ok(atlases.every(Boolean));
  assert.deepEqual(atlases.map(value => atlases.indexOf(value)), [0, 0, 2, 2, 4, 2]);
  assert.deepEqual(f.device.panoramaUploads.map(({bytes}) => new Uint16Array(bytes.buffer)[0]), [0x3800, 0x3400, 0x3000]);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 39); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a pending PMREM refresh does not block another scene or its default output transform', async t => {
  const f = fixture(t, {linear: false}); await f.renderer.init();
  const draw = async scene => {
    f.renderer.render(scene, f.camera);
    await f.renderer.waitForGPU();
  };
  const info = f.renderer.info.f3d;
  await draw(f.scene);
  // Each presentation uses one private linear target before the output quad.
  assert.equal(info.offscreenRenders, 13 + 1);
  const atlas = targetTextures(pbrDraws(f.device)[0])[0];
  assert.ok(atlas);
  f.scene.environment.needsPMREMUpdate = true;
  const other = new THREE.Scene();
  const material = new THREE.MeshStandardNodeMaterial();
  material.colorNode = N.uniform(new THREE.Color(.125, .25, .375)).setName('otherEnvironment');
  other.add(new THREE.Mesh(new THREE.PlaneGeometry(), material));
  other.environment = panorama(0x3400);
  await draw(other);
  assert.equal(info.offscreenRenders, 26 + 2);
  const second = f.device.snapshots.flat().find(d => d.pipeline.fragment?.module?.code?.includes('otherEnvironment'));
  const otherAtlas = targetTextures(second)[0];
  assert.ok(otherAtlas && otherAtlas !== atlas);
  await draw(f.scene);
  assert.equal(info.offscreenRenders, 39 + 3);
  await draw(f.scene);
  assert.equal(info.offscreenRenders, 39 + 4);
  assert.equal(info.presentedRenders, 4);
  assert.deepEqual(pbrDraws(f.device).map(draw => targetTextures(draw)[0] === atlas), [true, true, true]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued source environment replacement keeps atlas identity and source uniform updates per call', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  f.material.colorNode.onObjectUpdate(() => { updates++; return new THREE.Color(.5, .25, .125); });
  f.scene.environmentIntensity = .375;
  f.renderer.render(f.scene, f.camera);
  f.scene.environment = panorama(0x3400); f.scene.environmentIntensity = .875;
  f.renderer.render(f.scene, f.camera);
  f.scene.environmentIntensity = 2;
  assert.equal(updates, 2); await drain(f.renderer); assert.equal(updates, 2);
  const draws = pbrDraws(f.device); assert.equal(draws.length, 2);
  assert.notEqual(targetTextures(draws[0])[0], targetTextures(draws[1])[0]);
  assert.ok(uniformValues(draws[0]).includes(.375)); assert.ok(uniformValues(draws[1]).includes(.875));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('authored equirectangular PMREM inputs prepare, replace and refresh the same atlas', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  const pmrem = N.pmremTexture(f.scene.environment, N.vec3(0, 0, 1), N.float(.375));
  const material = new THREE.NodeMaterial(); material.lights = false;
  material.colorNode = N.vec4(pmrem).mul(N.uniform(1).setName('environmentSurface').onObjectUpdate(() => { updates++; return 1; }));
  f.scene.children[0].material = material; f.scene.environment = null;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 1); assert.equal(f.renderer.info.f3d.offscreenRenders, 13);
  const first = pbrDraws(f.device)[0], firstAtlas = targetTextures(first)[0]; assert.ok(firstAtlas);
  pmrem.value = panorama(0x3400);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 2); assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  assert.notEqual(targetTextures(pbrDraws(f.device)[1])[0], firstAtlas);
  const secondAtlas = targetTextures(pbrDraws(f.device)[1])[0];
  pmrem.value.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 3);
  assert.equal(targetTextures(pbrDraws(f.device)[2])[0], secondAtlas);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 39); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('authored PMREM swaps retire only the old filter targets after queued draws finish', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  const first = f.scene.environment, pmrem = N.pmremTexture(first, N.vec3(0, 0, 1), N.float(.375));
  const material = new THREE.NodeMaterial(); material.lights = false;
  material.colorNode = N.vec4(pmrem).mul(N.uniform(1).setName('environmentSurface').onObjectUpdate(() => { updates++; return 1; }));
  f.scene.children[0].material = material; f.scene.environment = null;
  f.renderer.render(f.scene, f.camera);
  const oldScratch = pmrem._generator._pingPongRenderTarget;
  let disposed = 0, liveDisposed = 0;
  oldScratch.addEventListener('dispose', () => { disposed++; });
  const larger = panorama(0x3400);
  larger.image = {data: new Uint16Array(128 * 64 * 4).fill(0x3400), width: 128, height: 64};
  larger.needsUpdate = true; pmrem.value = larger;
  t.after(() => { first.dispose(); larger.dispose(); });
  f.renderer.render(f.scene, f.camera);
  const newScratch = pmrem._generator._pingPongRenderTarget;
  assert.notEqual(newScratch, oldScratch);
  newScratch.addEventListener('dispose', () => { liveDisposed++; });
  pmrem.value = first;
  f.renderer.render(f.scene, f.camera);
  assert.equal(updates, 3); assert.equal(disposed, 0);
  await f.renderer.waitForGPU();
  assert.equal(disposed, 1); assert.equal(liveDisposed, 0);
  const atlases = pbrDraws(f.device).map(draw => targetTextures(draw)[0]);
  assert.deepEqual(atlases.map(texture => texture.height), [64, 128, 64]);
  assert.equal(atlases[0], atlases[2]);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13 + 15);
  assert.equal(updates, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a replacement scene PMREM loads and filters before the next full PBR binding refresh', async t => {
  const f = fixture(t); await f.renderer.init();
  const material = f.scene.children[0].material = new THREE.MeshStandardMaterial();
  const first = f.scene.environment, second = new THREE.CubeTexture();
  const pmrem = f.scene.environmentNode = N.pmremTexture(first);
  f.scene.environment = null;
  t.after(() => { first.dispose(); second.dispose(); material.dispose(); });
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  pmrem.value = second; draw();
  second.image = Array.from({length: 6}, () => new THREE.DataTexture(new Uint8Array(32 * 32 * 4).fill(93), 32, 32));
  second.minFilter = THREE.LinearFilter; second.generateMipmaps = false; second.needsUpdate = true;
  draw();
  assert.equal(pmrem._pmrem.image.height, 128);
  material.roughness = .375; draw();
  pmrem.value = first; draw();
  material.roughness = .625; draw();
  await f.renderer.waitForGPU();
  const atlases = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment?.module?.code?.includes('iblIrradiance'))
    .map(draw => targetTextures(draw)[0]);
  assert.deepEqual(atlases.map(texture => texture.height), [64, 64, 64, 128, 128, 64]);
  assert.equal(atlases[0], atlases[5]);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13 + 15);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued in-place PMREM refresh stays between earlier and later draws with captured source uploads', async t => {
  const f = fixture(t); await f.renderer.init(); const contexts = [];
  f.material.colorNode.onObjectUpdate(frame => {
    contexts.push([frame.object, frame.material, frame.scene, frame.camera, frame.renderId]);
    return new THREE.Color(.5, .25, .125);
  });
  f.renderer.render(f.scene, f.camera);
  f.scene.environment.image.data.fill(0x3400);
  f.scene.environment.needsUpdate = true; f.scene.environment.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.equal(contexts.length, 2);
  assert.deepEqual(contexts.map(([object, material, scene, camera]) =>
    [object === f.scene.children[0], material === f.material, scene === f.scene, camera === f.camera]),
    [[true, true, true, true], [true, true, true, true]]);
  assert.notEqual(contexts[0][4], contexts[1][4]);
  await drain(f.renderer);
  assert.equal(contexts.length, 2, 'asynchronous preparation never repeats source updates');
  const all = f.device.snapshots.flat(), draws = pbrDraws(f.device);
  assert.equal(draws.length, 2); assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  const firstIndex = all.indexOf(draws[0]), secondIndex = all.indexOf(draws[1]);
  assert.ok(firstIndex >= 13); assert.ok(secondIndex - firstIndex > 13);
  assert.equal(targetTextures(draws[0])[0], targetTextures(draws[1])[0]);
  assert.deepEqual(f.device.panoramaUploads.map(({bytes}) =>
    new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2)[0]), [0x3800, 0x3400]);
  assert.ok(f.device.panoramaUploads[0].drawsBefore < firstIndex);
  assert.ok(f.device.panoramaUploads[1].drawsBefore > firstIndex);
  assert.ok(f.device.panoramaUploads[1].drawsBefore < secondIndex);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a sharp sky keeps its cube while a shared panorama refreshes PBR lighting in order', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = f.scene.background = f.scene.environment;
  t.after(() => source.dispose());
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  source.image.data.fill(0x3400);
  source.needsUpdate = true; source.needsPMREMUpdate = true; draw();
  source.image.data.fill(0); draw();
  await f.renderer.waitForGPU();
  const frames = f.device.snapshots.filter(draws => draws.length === 2 &&
    draws[1].pipeline.fragment.module.code.includes('environmentSurface'));
  assert.equal(frames.length, 3);
  const skies = frames.map(([sky]) => [...sky.groups.values()].flatMap(({group}) => group.entries)
    .find(entry => entry.resource?.dimension === 'cube').resource.texture);
  assert.equal(skies[0], skies[1]); assert.equal(skies[1], skies[2]);
  const atlas = targetTextures(frames[0][1])[0];
  assert.ok(atlas && frames.every(([, surface]) => targetTextures(surface)[0] === atlas));
  assert.equal(f.renderer.info.f3d.offscreenRenders, 6 + 2 * 13);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('independent blurred sky and lighting refresh once each and keep their own atlases', async t => {
  const f = fixture(t); await f.renderer.init();
  const sky = f.scene.background = panorama(0x3400), light = f.scene.environment;
  t.after(() => { sky.dispose(); light.dispose(); });
  f.scene.backgroundBlurriness = .5;
  f.renderer.render(f.scene, f.camera);
  sky.needsPMREMUpdate = light.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera);
  light.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const frames = f.device.snapshots.filter(draws => draws.length === 2 &&
    draws[1].pipeline.fragment.module.code.includes('environmentSurface'));
  assert.equal(frames.length, 3);
  const [background, surface] = frames[0].map(draw => targetTextures(draw)[0]);
  assert.ok(background && surface && background !== surface);
  for (const [a, b] of frames) {
    assert.equal(targetTextures(a)[0], background); assert.equal(targetTextures(b)[0], surface);
  }
  assert.equal(f.renderer.info.f3d.offscreenRenders, 5 * 13);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('sky and unlit updates precede the first filtered draw, including when sorted ahead of it', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = f.scene.environment, order = [];
  f.scene.backgroundNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { order.push('sky'); });
  const material = new THREE.MeshBasicNodeMaterial();
  const unlit = new THREE.Mesh(new THREE.PlaneGeometry(), material);
  t.after(() => { source.dispose(); material.dispose(); unlit.geometry.dispose(); });
  material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => {
    order.push('unlit'); source.image.data.fill(0x3400);
  });
  unlit.renderOrder = -1; f.scene.add(unlit);
  f.material.colorNode.onObjectUpdate(() => { order.push('lit'); });
  f.renderer.render(f.scene, f.camera);
  source.image.data.fill(0x3000); source.needsUpdate = true; source.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera);
  source.image.data.fill(0);
  await f.renderer.waitForGPU();
  assert.deepEqual(order, ['sky', 'unlit', 'lit', 'sky', 'unlit', 'lit']);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  const uploads = f.device.panoramaUploads;
  assert.equal(new Uint16Array(uploads.at(-1).bytes.buffer)[0], 0x3400);
  assert.equal(pbrDraws(f.device).length, 2); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('an earlier sky reading the atlas blocks refresh before the generator changes targets', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = f.scene.environment, pmrem = N.pmremTexture(source);
  f.scene.environmentNode = pmrem;
  t.after(() => source.dispose());
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw(); await f.renderer.waitForGPU();
  f.scene.backgroundNode = N.texture(pmrem._pmrem, N.screenUV);
  draw(); await f.renderer.waitForGPU();
  const target = f.renderer.getRenderTarget(), count = f.device.submissions.length;
  source.needsPMREMUpdate = true;
  pmrem.value = source; // Clears the node-local pointer, not the renderer's cached destination.
  assert.equal(pmrem._pmrem, null);
  assert.throws(draw, {code: 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH', message: /overwrite an atlas/});
  assert.equal(f.renderer.getRenderTarget(), target); assert.equal(f.device.submissions.length, count);
  f.scene.backgroundNode = null; draw(); await f.renderer.waitForGPU();
  assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  assert.equal(pbrDraws(f.device).length, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('refresh refuses before an authored before-update that precedes its source PMREM node', async t => {
  const f = fixture(t); await f.renderer.init(); let beforeCalls = 0;
  const before = N.uniform(1).setName('environmentSurface');
  before.updateBeforeType = 'object'; before.updateBefore = () => { beforeCalls++; };
  const pmrem = N.pmremTexture(f.scene.environment, N.vec3(0, 0, 1), N.float(.375));
  const material = new THREE.NodeMaterial(); material.lights = false;
  material.colorNode = N.vec4(before).mul(pmrem);
  f.scene.children[0].material = material; f.scene.environment = null;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(beforeCalls, 1);
  const submissions = f.device.submissions.length;
  pmrem.value.needsPMREMUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), error =>
    error.code === 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH' && /begin with/.test(error.message));
  assert.equal(beforeCalls, 1); assert.equal(f.device.submissions.length, submissions);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a callback cannot regenerate PMREM inside capture or invalidate an earlier accepted draw', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  f.material.colorNode.onObjectUpdate(() => {
    if (++updates === 2) f.scene.environment.needsPMREMUpdate = true;
    return new THREE.Color(.5, .25, .125);
  });
  f.renderer.render(f.scene, f.camera);
  const pending = f.renderer._pending.length;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH'});
  assert.equal(updates, 2); assert.equal(f.renderer._pending.length, pending);
  await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13); assert.equal(pbrDraws(f.device).length, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a later draw filters its independent source after the earlier draw changes its pixels', async t => {
  const f = fixture(t); await f.renderer.init(); f.renderer.sortObjects = false; const updates = [];
  const secondSource = panorama(0x3400);
  const makeMaterial = texture => {
    const material = new THREE.NodeMaterial(); material.lights = false;
    material.colorNode = N.vec4(N.pmremTexture(texture, N.vec3(0, 0, 1), N.float(.375))).mul(
      N.uniform(1).setName('environmentSurface').onObjectUpdate(() => {
        updates.push(texture === secondSource ? 'second' : 'first');
        if (updates.length === 3) {
          secondSource.image.data.fill(0x3000); secondSource.needsUpdate = true;
        }
        return 1;
      }));
    return material;
  };
  f.scene.children[0].material = makeMaterial(f.scene.environment);
  f.scene.add(new THREE.Mesh(new THREE.PlaneGeometry(), makeMaterial(secondSource))); f.scene.environment = null;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(updates, ['first', 'second']);
  secondSource.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(updates, ['first', 'second', 'first', 'second']);
  assert.deepEqual(f.device.panoramaUploads.map(({bytes}) => new Uint16Array(bytes.buffer)[0]), [0x3800, 0x3400, 0x3000]);
  const [first, second, nextFirst, nextSecond] = pbrDraws(f.device).map(draw => targetTextures(draw)[0]);
  assert.notEqual(first, second); assert.equal(first, nextFirst); assert.equal(second, nextSecond);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 39); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a stale PMREM graph recompile with authored lights refuses before source setup can enqueue filter draws', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  // Explicit lights keep a per-object graph. A shared PBR builder instead
  // survives a same-key version bump and refreshes at the consuming draw.
  f.material.lightsNode = N.lights([]);
  f.material.colorNode.onObjectUpdate(() => { updates++; return new THREE.Color(.5, .25, .125); });
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const submissions = f.device.submissions.length, programs = f.renderer._nodeProgramSupport.diagnostics.programs;
  f.scene.environment.needsPMREMUpdate = true; f.material.needsUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH'});
  assert.equal(updates, 1); assert.equal(f.device.submissions.length, submissions);
  assert.equal(f.renderer._nodeProgramSupport.diagnostics.programs, programs);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a new authored PMREM graph cannot regenerate a queued atlas during node setup', async t => {
  const f = fixture(t); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  const source = f.scene.environment, pending = f.renderer._pending.length;
  source.needsPMREMUpdate = true;
  const other = new THREE.Scene(), material = new THREE.NodeMaterial();
  material.lights = false;
  material.colorNode = N.vec4(N.pmremTexture(source, N.vec3(0, 0, 1), N.float(.375)));
  other.add(new THREE.Mesh(new THREE.PlaneGeometry(), material));
  assert.throws(() => f.renderer.render(other, f.camera), {code: 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH'});
  assert.equal(f.renderer._pending.length, pending);
  await f.renderer.waitForGPU();
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('accepted refresh filters survive a later outer callback failure and remain reusable', async t => {
  const f = fixture(t); await f.renderer.init(); let refuse = false, updates = 0;
  f.material.colorNode.onObjectUpdate(() => {
    updates++;
    if (refuse) throw new Error('authored draw refused');
    return new THREE.Color(.5, .25, .125);
  });
  f.renderer.render(f.scene, f.camera);
  f.scene.environment.image.data.fill(0x3400);
  f.scene.environment.needsUpdate = true; f.scene.environment.needsPMREMUpdate = true; refuse = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), /authored draw refused/);
  await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 26); assert.equal(pbrDraws(f.device).length, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  refuse = false; f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 3); assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  assert.equal(pbrDraws(f.device).length, 2); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('mixed fixed atlas readers keep their earlier queued draw when native refresh would precede them', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  const pmrem = N.pmremTexture(f.scene.environment, N.vec3(0, 0, 1), N.float(.375));
  const material = new THREE.NodeMaterial(); material.lights = false;
  material.colorNode = N.vec4(pmrem).mul(
    N.uniform(1).setName('environmentSurface').onObjectUpdate(() => { updates++; return 1; }));
  const object = f.scene.children[0]; object.material = material; f.scene.environment = null;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const atlas = targetTextures(pbrDraws(f.device)[0])[0];
  const fixed = new THREE.Mesh(new THREE.PlaneGeometry(), new THREE.MeshBasicMaterial({map: pmrem._pmrem}));
  fixed.position.z = 1; fixed.renderOrder = -1; f.scene.add(fixed);
  // Keep an accepted fixed atlas reader queued, then select both routes for
  // the refused refresh. Its earlier packet must retain the old atlas.
  object.visible = false; f.renderer.render(f.scene, f.camera);
  assert.equal(updates, 1);
  const pending = f.renderer._pending.length, submissions = f.device.submissions.length;
  object.visible = true; pmrem.value.needsPMREMUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), error =>
    error.code === 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH' && /fixed scene draws/.test(error.message));
  assert.equal(updates, 1); assert.equal(f.renderer._pending.length, pending);
  assert.equal(f.device.submissions.length, submissions);
  await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13); assert.equal(pbrDraws(f.device).length, 1);
  const accepted = f.device.snapshots.at(-1);
  assert.equal(accepted.length, 1);
  assert.ok(!accepted[0].pipeline.fragment.module.code.includes('environmentSurface'));
  const orientation = f.device.passes.findLast(pass =>
    pass.draws.some(draw => draw.pipeline.label === 'Source target UV orientation'));
  assert.ok(orientation);
  assert.equal(targetTextures(orientation.draws[0])[0], atlas);
  assert.equal(orientation.desc.colorAttachments[0].view.texture, targetTextures(accepted[0])[0]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a private native background keeps refresh before fixed and native scene draws', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  const source = f.scene.environment;
  f.scene.background = source; f.scene.backgroundBlurriness = .5; f.scene.environment = null;
  const material = new THREE.NodeMaterial(); material.lights = false;
  material.colorNode = N.vec4(N.pmremTexture(source, N.vec3(0, 0, 1), N.float(.375))).mul(
    N.uniform(1).setName('environmentSurface').onObjectUpdate(() => { updates++; return 1; }));
  f.scene.children[0].material = material;
  const fixed = new THREE.Mesh(new THREE.PlaneGeometry(), new THREE.MeshBasicMaterial({color: 0xabcdef}));
  fixed.position.z = 1; fixed.renderOrder = -1; f.scene.add(fixed);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 2); assert.equal(f.renderer.info.f3d.offscreenRenders, 13);
  source.image.data.fill(0x3400); source.needsUpdate = true; source.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(updates, 3); assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  assert.equal(pbrDraws(f.device).length, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});
