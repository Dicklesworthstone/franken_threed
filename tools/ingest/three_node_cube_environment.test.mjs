/** Native cube environments use the pinned PMREM generator and F3D command
 * owner. Recorded commands establish input versions and ordering, not pixels. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = THREE.TSL, Renderer = createWebGPURendererClass(THREE, {maxDraws: 64, maxBindings: 64});
function cube(size = 16, value = 0x3400, ready = true) {
  const faces = Array.from({length: 6}, (_, index) => new THREE.DataTexture(
    new Uint16Array(size * size * 4).fill(value + index), size, size, THREE.RGBAFormat, THREE.HalfFloatType));
  const texture = new THREE.CubeTexture(faces);
  texture.type = THREE.HalfFloatType; texture.colorSpace = THREE.LinearSRGBColorSpace;
  texture.generateMipmaps = false; texture.minFilter = texture.magFilter = THREE.LinearFilter;
  if (ready) texture.needsUpdate = true;
  return texture;
}
function fixture(t, Material = THREE.MeshStandardNodeMaterial) {
  const device = geometryDevice(); device.textures = []; device.textureWrites = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => device.textureWrites.push({
    texture: destination.texture, layer: destination.origin?.[2] ?? 0,
    bytes: new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice()});
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [16, 16], format: configuration.format, usage: 16}); }
  })};
  const renderer = new Renderer({canvas, device});
  // Inspect the linear scene passes independently of canvas color conversion.
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  t.after(() => renderer.dispose());
  const material = new Material({roughness: .5, metalness: .25});
  material.colorNode = N.uniform(new THREE.Color(.5, .25, .125)).setName('cubeEnvironmentSurface');
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(), material), scene = new THREE.Scene(); scene.add(mesh);
  const camera = new THREE.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  return {device, renderer, material, mesh, scene, camera};
}
const draws = device => device.snapshots.flat();
const surfaces = device => draws(device).filter(draw => draw.pipeline.fragment?.module?.code?.includes('cubeEnvironmentSurface'));
const conversions = device => draws(device).filter(draw => draw.pipeline.fragment?.module?.code?.includes('texture_cube<f32>'));
const views = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource).filter(resource => resource?.texture);
const atlas = draw => views(draw).find(view => view.texture.format === 'rgba16float' && view.texture.width >= 336)?.texture;
function assertCubeUpload(device, draw, size, value) {
  const view = views(draw).find(resource => resource.dimension === 'cube');
  assert.ok(view); assert.equal(view.texture.width, size); assert.equal(view.texture.depthOrArrayLayers, 6);
  const writes = device.textureWrites.filter(write => write.texture === view.texture);
  assert.equal(writes.length, 6);
  for (let layer = 0; layer < 6; layer++) {
    const write = writes.find(write => write.layer === layer);
    assert.ok(write); assert.equal(write.bytes.byteLength, size * size * 8);
    assert.ok([...new Uint16Array(write.bytes.buffer)].every(component => component === value + layer));
  }
}

for (const [Material, location, mapping] of [
  [THREE.MeshStandardNodeMaterial, 'scene', THREE.CubeReflectionMapping],
  [THREE.MeshPhysicalNodeMaterial, 'material', THREE.CubeRefractionMapping],
]) test(`${Material.name} automatically filters a ${location} cube environment through F3D`, async t => {
  const f = fixture(t, Material); await f.renderer.init();
  const source = cube(); source.mapping = mapping;
  if (location === 'material') {
    f.material.envMap = source;
    f.scene.environment = cube(32, 0x3800);
    f.material.clearcoat = .5; f.material.sheen = .25;
  } else f.scene.environment = source;
  const second = new THREE.Mesh(f.mesh.geometry, f.material.clone()); second.position.x = .25; f.scene.add(second);
  f.renderer.render(f.scene, f.camera);
  source.image.forEach(face => face.image.data.fill(0));
  await f.renderer.waitForGPU();
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13, 'both materials share one source-filtered atlas');
  assert.equal(conversions(f.device).length, 1);
  assertCubeUpload(f.device, conversions(f.device)[0], 16, 0x3400);
  const consumers = surfaces(f.device); assert.equal(consumers.length, 2);
  assert.ok(consumers.every(draw => draw.pipeline.fragment.module.code.includes('fn roughnessToMip')));
  assert.ok(atlas(consumers[0])); assert.equal(atlas(consumers[0]), atlas(consumers[1]));
  assert.equal(atlas(consumers[0]).height, 64);
  assert.ok(draws(f.device).indexOf(conversions(f.device)[0]) < draws(f.device).indexOf(consumers[0]));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('H2 shiny material renders during cube loading and switches to one filtered atlas when complete', async t => {
  const f = fixture(t, THREE.MeshStandardMaterial); await f.renderer.init();
  const source = cube(16, 0x3400, false), faces = source.image;
  source.image = [];
  t.after(() => source.dispose());
  Object.assign(f.material, {colorNode: null, envMap: source, roughness: .1, metalness: 1});
  f.material.color.setHex(0x9c0000);
  let calls = 0;
  f.mesh.onBeforeRender = () => calls++;
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  source.image[5] = faces[5];
  draw();
  source.image = faces; source.needsUpdate = true;
  draw(); draw();
  await f.renderer.waitForGPU();
  assert.equal(calls, 4);
  const all = draws(f.device), converted = conversions(f.device);
  const consumers = all.filter(draw => draw.pipeline.fragment?.module?.code?.includes('iblIrradiance'));
  assert.equal(consumers.length, 4);
  assert.equal(converted.length, 1);
  assertCubeUpload(f.device, converted[0], 16, 0x3400);
  assert.ok(all.indexOf(consumers[1]) < all.indexOf(converted[0]));
  assert.ok(all.indexOf(converted[0]) < all.indexOf(consumers[2]));
  for (const consumer of consumers.slice(0, 2)) {
    const pending = views(consumer).find(view => view.texture.width === 1 && view.texture.height === 1);
    assert.ok(pending);
    assert.equal(pending.texture.destroyed, true, 'the loading allocation retires after queued uses');
    assert.equal(atlas(consumer), undefined);
  }
  assert.equal(atlas(consumers[2]).height, 64);
  assert.equal(atlas(consumers[2]), atlas(consumers[3]));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('refresh requests during loading leave the first atlas and later refresh in draw order', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = f.scene.environment = cube(16, 0x3400, false), faces = source.image;
  t.after(() => source.dispose());
  source.image = [];
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  source.image[5] = faces[5]; source.needsPMREMUpdate = true;
  draw();
  source.image = faces; source.needsUpdate = true;
  draw();
  faces.forEach((face, index) => face.image.data.fill(0x3800 + index));
  source.needsUpdate = true; source.needsPMREMUpdate = true;
  draw();
  await f.renderer.waitForGPU();
  const converted = conversions(f.device), consumers = surfaces(f.device);
  assert.equal(consumers.length, 4); assert.equal(converted.length, 2);
  assert.deepEqual(draws(f.device).flatMap(draw => converted.includes(draw) ? ['filter'] : consumers.includes(draw) ? ['draw'] : []),
    ['draw', 'draw', 'filter', 'draw', 'filter', 'draw']);
  assertCubeUpload(f.device, converted[0], 16, 0x3400);
  assertCubeUpload(f.device, converted[1], 16, 0x3800);
  assert.ok(atlas(consumers[2])); assert.equal(atlas(consumers[2]), atlas(consumers[3]));
});

test('disposing a material before its environment loads releases the private image only', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = f.scene.environment = new THREE.CubeTexture();
  t.after(() => source.dispose());
  let disposals = 0;
  source.addEventListener('dispose', () => disposals++);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const loading = views(surfaces(f.device)[0]).find(view => view.texture.width === 1).texture;
  assert.notEqual(loading.destroyed, true);
  f.material.dispose();
  await f.renderer.waitForGPU();
  assert.equal(loading.destroyed, true);
  assert.equal(disposals, 0);
  assert.deepEqual(source.image, []);
  assert.equal(source.version, 0);
});

test('cube PMREM refresh keeps each accepted face version before its consumer draw', async t => {
  const f = fixture(t); await f.renderer.init();
  const source = cube(); f.scene.environment = source;
  f.renderer.render(f.scene, f.camera);
  source.image.forEach((face, index) => face.image.data.fill(0x3800 + index));
  source.needsUpdate = true; source.needsPMREMUpdate = true;
  f.renderer.render(f.scene, f.camera);
  source.image.forEach(face => face.image.data.fill(0));
  await f.renderer.waitForGPU();
  const converted = conversions(f.device), consumers = surfaces(f.device), all = draws(f.device);
  assert.equal(converted.length, 2); assert.equal(consumers.length, 2);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 26);
  assertCubeUpload(f.device, converted[0], 16, 0x3400);
  assertCubeUpload(f.device, converted[1], 16, 0x3800);
  assert.notEqual(views(converted[0]).find(view => view.dimension === 'cube').texture,
    views(converted[1]).find(view => view.dimension === 'cube').texture);
  assert.equal(atlas(consumers[0]), atlas(consumers[1]));
  assert.ok(all.indexOf(converted[0]) < all.indexOf(consumers[0]));
  assert.ok(all.indexOf(consumers[0]) < all.indexOf(converted[1]));
  assert.ok(all.indexOf(converted[1]) < all.indexOf(consumers[1]));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('same-key cube replacement retains the constructed atlas until disposal, including queued draws', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  const draw = () => f.renderer.render(f.scene, f.camera);
  f.material.colorNode.onObjectUpdate(() => { updates++; return new THREE.Color(.5, .25, .125); });
  f.material.envMap = cube(); draw();
  f.material.envMap = cube(32, 0x3800); draw();
  f.material.needsUpdate = true; draw();
  f.material.dispose(); draw();
  await f.renderer.waitForGPU();
  const converted = conversions(f.device), consumers = surfaces(f.device);
  assert.equal(converted.length, 2); assert.equal(consumers.length, 4); assert.equal(updates, 4);
  assertCubeUpload(f.device, converted[0], 16, 0x3400);
  assertCubeUpload(f.device, converted[1], 32, 0x3800);
  assert.equal(atlas(consumers[0]), atlas(consumers[1]));
  assert.equal(atlas(consumers[0]), atlas(consumers[2]));
  assert.notEqual(atlas(consumers[0]), atlas(consumers[3]));
  assert.equal(atlas(consumers[0]).height, 64); assert.equal(atlas(consumers[3]).height, 128);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 28);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const [Material, invalidate] of [
  [THREE.MeshStandardMaterial, (f, m) => { m.needsUpdate = true; }],
  [THREE.MeshPhysicalMaterial, (f, m) => m.dispose()],
  [THREE.MeshStandardNodeMaterial, f => f.scene.add(new THREE.AmbientLight())],
  [THREE.MeshPhysicalNodeMaterial, (f, m) => { m.needsUpdate = true; }],
]) test(`${Material.name} retains the first shader without an environment until source invalidation`, async t => {
  const f = fixture(t); await f.renderer.init();
  const material = f.mesh.material = new Material(), input = cube();
  if (Material === THREE.MeshPhysicalNodeMaterial) material.colorNode = f.material.colorNode;
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  material.envMap = input; draw();
  assert.equal(material.envMap, input, 'the public material keeps the assigned image');
  invalidate(f, material); draw();
  await f.renderer.waitForGPU();
  const converted = conversions(f.device);
  assert.equal(converted.length, 1);
  assert.equal(draws(f.device).indexOf(converted[0]), 2, 'both earlier draws precede the first conversion');
  assertCubeUpload(f.device, converted[0], 16, 0x3400);
  assert.ok(atlas(draws(f.device).at(-1)));
  assert.equal(f.renderer.info.f3d.offscreenRenders, 13);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const intervening of ['canvas', 'scene', 'format'])
  test(`PBR retains its render context across an intervening change of ${intervening}`, async t => {
    const f = fixture(t); await f.renderer.init();
    const material = f.mesh.material = new THREE.MeshStandardMaterial();
    const first = new THREE.RenderTarget(16, 16), sameLayout = new THREE.RenderTarget(8, 8);
    const other = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType});
    t.after(() => { first.dispose(); sameLayout.dispose(); other.dispose(); material.dispose(); });
    const draw = target => {
      f.renderer.setRenderTarget(target);
      f.renderer.render(f.mesh.parent, f.camera);
    };
    draw(first);
    if (intervening === 'scene') new THREE.Scene().add(f.mesh);
    draw(intervening === 'canvas' ? null : intervening === 'scene' ? first : other);
    if (intervening === 'scene') f.scene.add(f.mesh);
    f.mesh.position.x = .25;
    material.envMap = cube();
    draw(sameLayout);
    material.dispose();
    draw(first);
    await f.renderer.waitForGPU();
    const converted = conversions(f.device);
    assert.equal(converted.length, 1);
    assert.equal(draws(f.device).indexOf(converted[0]), 3);
    assert.ok(atlas(draws(f.device).at(-1)));
    assert.equal(f.renderer._nodeCaptureBytes, 0);
  });

for (const Light of [THREE.AmbientLight, THREE.HemisphereLight, THREE.DirectionalLight, THREE.PointLight, THREE.SpotLight])
  test(`${Light.name} selects the source PBR lookup before the first reflection map`, async t => {
    const f = fixture(t); await f.renderer.init();
    const light = new Light();
    f.scene.add(light);
    if (light.isPointLight) f.scene.add(new THREE.DirectionalLight(), new THREE.AmbientLight());
    const material = f.mesh.material = new THREE.MeshStandardMaterial({metalness: .37, roughness: .22});
    const render = () => f.renderer.render(f.scene, f.camera);
    render();
    material.envMap = cube();
    light.intensity = .5;
    render();
    material.needsUpdate = true;
    render();
    await f.renderer.waitForGPU();
    const [first, next] = draws(f.device);
    const lookup = draw => views(draw).find(view => view.texture.width === 16 && view.texture.height === 16 &&
      view.texture.format === 'rg16float')?.texture;
    assert.ok(lookup(first));
    assert.equal(lookup(next), lookup(first));
    assert.equal(draws(f.device).indexOf(conversions(f.device)[0]), 2);
    assert.ok(atlas(draws(f.device).at(-1)));
  });

test('direct lights with a custom LightsNode still draw without requiring the standard builder', async t => {
  class SceneLights extends THREE.LightsNode {}
  class SceneLighting extends THREE.Lighting {
    createNode(lights = []) { return new SceneLights().setLights(lights); }
  }
  const f = fixture(t);
  f.renderer.lighting = new SceneLighting();
  f.mesh.material = new THREE.MeshStandardMaterial();
  f.scene.add(new THREE.PointLight(), new THREE.AmbientLight());
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.ok(f.renderer.lighting.getNode(f.scene) instanceof SceneLights);
  assert.equal(draws(f.device).length, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const shared of [true, false]) test(`late PBR mesh keeps its own first environment with ${shared ? 'shared' : 'different'} materials`, async t => {
  const f = fixture(t); await f.renderer.init();
  const material = f.mesh.material = new THREE.MeshStandardMaterial();
  const second = new THREE.Mesh(f.mesh.geometry, shared ? material : material.clone());
  second.visible = false; f.scene.add(second);
  const render = () => f.renderer.render(f.scene, f.camera);
  render();
  const first = cube(), other = shared ? first : cube(16, 0x3800);
  material.envMap = first;
  second.material.envMap = other;
  second.visible = true;
  render();
  second.renderOrder = -1;
  render();
  material.needsUpdate = true;
  render();
  await f.renderer.waitForGPU();
  assert.equal(material.envMap, first);
  const converted = conversions(f.device);
  assert.equal(converted.length, 1);
  assertCubeUpload(f.device, converted[0], 16, shared ? 0x3400 : 0x3800);
  const consumers = draws(f.device).slice(-6).map(atlas);
  const filtered = consumers[1];
  assert.ok(filtered);
  assert.deepEqual(consumers.map(Boolean), [false, true, true, false, true, true]);
  for (const input of consumers.filter(Boolean)) assert.equal(input, filtered);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const [Material, dispose] of [[THREE.MeshStandardMaterial, false], [THREE.MeshPhysicalNodeMaterial, true]])
  test(`${Material.name} keeps the last environment after removal until ${dispose ? 'disposal' : 'needsUpdate'}`, async t => {
    const f = fixture(t); await f.renderer.init();
    const material = f.mesh.material = new Material({envMap: cube()});
    const render = () => f.renderer.render(f.scene, f.camera);
    render();
    material.envMap = null;
    render();
    if (dispose) material.dispose();
    else material.needsUpdate = true;
    render();
    await f.renderer.waitForGPU();
    assert.equal(material.envMap, null);
    assert.equal(conversions(f.device).length, 1);
    const [initial, retained, cleared] = draws(f.device).slice(-3).map(atlas);
    assert.ok(initial);
    assert.equal(retained, initial);
    assert.equal(cleared, undefined);
    assert.equal(f.renderer._nodeCaptureBytes, 0);
  });

test('resizing an existing cube PMREM source refuses before callbacks or queued resource retirement', async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0;
  f.material.colorNode.onObjectUpdate(() => { updates++; return new THREE.Color(.5, .25, .125); });
  const source = cube(); f.scene.environment = source; f.renderer.render(f.scene, f.camera);
  const pending = f.renderer._pending.length;
  source.image = cube(32).image; source.needsUpdate = true; source.needsPMREMUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_ENVIRONMENT_REFRESH'});
  assert.equal(updates, 1); assert.equal(f.renderer._pending.length, pending);
  await f.renderer.waitForGPU();
  assert.equal(surfaces(f.device).length, 1); assert.equal(atlas(surfaces(f.device)[0]).height, 64);
  assertCubeUpload(f.device, conversions(f.device)[0], 16, 0x3400);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
