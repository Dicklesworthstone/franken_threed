// Source WebGL points and wireframe casters through the public WebGPU facade.
// This recorder checks draw/buffer histories; the browser case checks pixels.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {SunLight} from './fixtures/three_sun_light.mjs';

async function fixture(t, object, pointLight = false, classOptions = {}, {light = new (pointLight ? T.PointLight : T.DirectionalLight)(), cold = false} = {}) {
  const device = geometryDevice(); device.textures = []; device.features = new Set(['float32-filterable']);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, mipLevelCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createSampler = value => ({...value}); device.queue.writeTexture = () => {};
  device.createRenderPipeline = value => ({...value, getBindGroupLayout: () => ({})});
  let configuration;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 24], format: configuration.format, usage: configuration.usage}); }
  })};
  const Renderer = createWebGLRendererClass(T, classOptions), renderer = new Renderer({canvas, device});
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.BasicShadowMap;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 4 / 3, .1, 20);
  camera.position.z = 4; object.castShadow = true; object.frustumCulled = false;
  light.position.set(1, 2, 3); light.castShadow = true; light.shadow.mapSize.set(16, 8);
  scene.add(object, light);
  if (!cold) await renderer.init();
  t.after(() => { renderer.dispose(); light.shadow.dispose(); object.geometry.dispose();
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) material.dispose();
    object.customDepthMaterial?.dispose(); object.customDistanceMaterial?.dispose(); });
  const render = async () => { renderer.render(scene, camera); await renderer.waitForGPU(); };
  const shadowDraws = () => device.submissions.flat(2).filter(pass => pass.desc.colorAttachments.length === 0).flatMap(pass => pass.draws);
  return {device, renderer, scene, camera, light, render, shadowDraws};
}

async function queuedSun(t, bulb = false) {
  const geometry = new T.PlaneGeometry(), bone = new T.Bone();
  geometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(16), 4));
  geometry.setAttribute('skinWeight', new T.Float32BufferAttribute([1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0], 4));
  const map = new T.DataTexture(new Uint8Array([255, 120, 0, 255]), 1, 1);
  map.needsUpdate = true;
  const mesh = new T.SkinnedMesh(geometry, new T.MeshStandardMaterial({map}));
  mesh.add(bone);
  mesh.bind(new T.Skeleton([bone]));
  t.after(() => { mesh.skeleton.dispose(); map.dispose(); });
  const {renderer, scene, camera, shadowDraws, light} = await fixture(t, mesh, false, {}, {light: new SunLight(), cold: true});
  light.shadow.mapSize.set(64, 64);
  const point = bulb && new T.PointLight(0xffee88, 2, 40);
  if (point) {
    point.position.set(1, 2, -3);
    point.castShadow = true;
    point.shadow.mapSize.set(16, 16);
    scene.add(point);
    const helper = new T.SkeletonHelper(mesh);
    helper.visible = false;
    scene.add(helper);
    t.after(() => { point.shadow.dispose(); helper.dispose(); });
  }
  const {render} = renderer.info;
  const counts = () => [render.frame, render.calls, render.triangles];
  const marker = new T.Texture();
  renderer.render(scene, camera);
  assert.deepEqual(counts(), bulb ? [1, 9, 18] : [1, 3, 6]);
  assert.equal(mesh.skeleton.boneTexture.id, marker.id + 4);
  const atlas = light.shadow.map;
  assert.deepEqual([atlas.width, atlas.height, atlas.depthTexture.id, atlas.depthTexture.compareFunction],
    [128, 64, marker.id + 3, null]);
  const cube = point && point.shadow.map;
  if (point) {
    assert.equal(cube.isWebGLCubeRenderTarget, true);
    assert.equal(cube.depthTexture.id, marker.id + 8);
    assert.deepEqual(point.shadow.camera.position.toArray(), [1, 2, -3]);
    assert.equal(point.shadow.camera.far, 40);
    point.position.set(5, 4, 3);
    point.shadow.autoUpdate = false;
  }
  // WebGL counts the sun color/depth pair and the cube color alone.
  assert.equal(renderer.info.memory.textures, bulb ? 6 : 5);
  mesh.visible = false;
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [2, 0, 0]);
  await renderer.waitForGPU();
  assert.deepEqual(counts(), [2, 0, 0]);
  assert.equal(light.shadow.map, atlas);
  if (point) {
    assert.equal(point.shadow.map, cube);
    assert.deepEqual(point.shadow.camera.position.toArray(), [1, 2, -3]);
    assert.equal(renderer.info.memory.textures, 6);
    point.shadow.dispose();
  }
  assert.equal(renderer.info.memory.textures, 5);
  light.shadow.dispose();
  assert.equal(renderer.info.memory.textures, 3);
  mesh.skeleton.dispose();
  assert.equal(renderer.info.memory.textures, 2);
  marker.dispose();
  assert.equal(shadowDraws().length, bulb ? 8 : 2);
}

test('H4 shadow target precedes morph and DFG textures without private cameras or backdrop UUIDs', async t => {
  const geometry = new T.BoxGeometry();
  geometry.morphAttributes.position = [geometry.attributes.position.clone()];
  const object = new T.Mesh(geometry, new T.MeshStandardMaterial());
  object.receiveShadow = true;
  let shadows = 0;
  object.onBeforeShadow = () => { shadows++; };
  const f = await fixture(t, object, false, {visualPreset:'parity', surfaceLighting:true, maxDraws:32, maxBindings:32});
  f.device.limits.maxBindingsPerBindGroup = 1000;
  f.renderer.shadowMap.type = T.PCFShadowMap;
  f.scene.background = new T.Color(0x59472b);
  f.scene.fog = new T.Fog(f.scene.background, 3, 20);
  const floor = new T.Mesh(new T.PlaneGeometry(10,10), new T.MeshPhongMaterial());
  floor.rotation.x = -Math.PI/2; floor.position.y = -1; floor.receiveShadow = true;
  f.scene.add(floor);
  t.after(() => { floor.geometry.dispose(); floor.material.dispose(); });
  const marker = new T.Texture(), previous = Math.random;
  let calls = 0, first;
  Math.random = () => { calls++; return previous(); };
  try {
    f.renderer.clear(); await f.render();
    first = calls;
    f.renderer.clear(); await f.render();
  } finally { Math.random = previous; }
  const map = f.light.shadow.map;
  // A target constructs one texture and retains a clone. Then depth,
  // morph atlas and DFG each consume a texture and source pair.
  assert.deepEqual([map.texture.id-marker.id, map.depthTexture.id-marker.id, first, calls], [2,3,40,40]);
  assert.equal(shadows, 2);
  assert.equal(f.shadowDraws().length, 2);
  assert.ok(f.device.snapshots.flat().some(draw => draw.pipeline.fragment?.module.code.includes('airNoise')));
});

test('queued SunLight cascades and the color pass keep the accepted skinned mesh', queuedSun);
test('queued SunLight and point cube share the accepted skinned mesh', t => queuedSun(t, true));

test('queued directional shadows retain each accepted target and orthographic frustum', async t => {
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshStandardMaterial());
  const {renderer, scene, light, camera, shadowDraws} = await fixture(t, mesh, false, {}, {cold: true});
  mesh.frustumCulled = true;
  scene.add(light.target);
  light.position.set(0, 0, 3);
  const {shadow} = light;
  Object.assign(shadow.camera, {left: -1, right: 1, top: 1, bottom: -1, near: 1, far: 4});
  const secondLight = light.clone();
  secondLight.position.x = secondLight.target.position.x = 8;
  scene.add(secondLight, secondLight.target);
  t.after(() => secondLight.shadow.dispose());
  const marker = new T.Texture();
  t.after(() => marker.dispose());
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 2);
  assert.equal(shadow.map.depthTexture.id, marker.id + 3);
  assert.equal(secondLight.shadow.map.depthTexture.id, marker.id + 6);
  assert.equal(renderer.info.memory.textures, 5);
  assert.deepEqual(shadow.camera.position.toArray(), [0, 0, 3]);
  const first = shadow.matrix.clone();
  light.target.position.x = 10;
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 1);
  const second = shadow.matrix.clone();
  assert.ok(!first.equals(second));
  light.target.position.x = 0;
  light.position.x = 4;
  await renderer.waitForGPU();
  assert.equal(shadowDraws().length, 1);
  assert.ok(shadow.matrix.equals(second));
  assert.deepEqual(shadow.camera.position.toArray(), [0, 0, 3]);
  shadow.dispose();
  assert.equal(renderer.info.memory.textures, 3);
  secondLight.shadow.dispose();
  assert.equal(renderer.info.memory.textures, 1);
});

test('queued spot shadows keep the accepted cone and distance alongside a directional light', async t => {
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshPhongMaterial());
  const {renderer, scene, light, camera, shadowDraws} = await fixture(t, mesh, false, {}, {light: new T.SpotLight(), cold: true});
  mesh.frustumCulled = true;
  light.position.set(0, 0, 3);
  light.angle = Math.PI / 4;
  light.distance = 5;
  const {shadow} = light;
  shadow.focus = .5;
  shadow.aspect = .75;
  const sun = new T.DirectionalLight();
  sun.position.set(0, 0, 3);
  sun.castShadow = true;
  scene.add(sun);
  t.after(() => sun.shadow.dispose());
  const marker = new T.Object3D();
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 3);
  assert.equal(new T.Object3D().id, marker.id + 1);
  assert.deepEqual([shadow.camera.fov, shadow.camera.aspect, shadow.camera.far], [45, 1.5, 5]);
  assert.equal(renderer.info.memory.textures, 4);
  light.angle = Math.PI / 8;
  light.distance = 1;
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 2);
  assert.deepEqual([shadow.camera.fov, shadow.camera.aspect, shadow.camera.far], [22.5, 1.5, 1]);
  const second = shadow.matrix.clone();
  light.distance = 5;
  light.position.x = 7;
  await renderer.waitForGPU();
  assert.equal(shadowDraws().length, 3);
  assert.ok(shadow.matrix.equals(second));
  assert.equal(shadow.camera.far, 1);
  shadow.dispose();
  assert.equal(renderer.info.memory.textures, 2);
});

test('queued clipping planes reach color and only the shadow draws that accepted them', async t => {
  const local = new T.Plane(new T.Vector3(0, 1, 0), .3125);
  const global = new T.Plane(new T.Vector3(1, 0, 0), .625);
  const material = new T.MeshPhongMaterial({clippingPlanes: [local], clipShadows: true, alphaToCoverage: true});
  const mesh = new T.Mesh(new T.PlaneGeometry(), material);
  const {renderer, scene, light, camera, device, shadowDraws} = await fixture(t, mesh, false, {}, {cold: true});
  const spot = new T.SpotLight();
  light.position.set(0, 0, 3);
  spot.position.copy(light.position);
  spot.castShadow = true;
  scene.add(spot);
  t.after(() => spot.shadow.dispose());
  renderer.localClippingEnabled = true;
  renderer.clippingPlanes = [global];
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 3);
  assert.equal(renderer.info.memory.textures, 4);
  assert.equal(material._listeners.dispose.length, 1);
  const [releaseVariant] = material._listeners.dispose;
  local.constant = .65625;
  global.constant = .875;
  material.clipShadows = false;
  material.alphaToCoverage = false;
  renderer.render(scene, camera);
  renderer.localClippingEnabled = false;
  renderer.clippingPlanes = [];
  local.constant = global.constant = .9375;
  await renderer.waitForGPU();
  assert.equal(shadowDraws().length, 4);
  // Both light cameras and the color camera look along -Z. These planes
  // retain their exact X/Y normals and constants in all three view spaces.
  const planes = shadows => device.snapshots.flat().flatMap(draw => {
    const {group, offsets} = draw.groups.get(0);
    const {buffer, offset = 0, size} = group.entries.find(entry => entry.binding === 0).resource;
    if (buffer.label.includes('program-shadows') !== shadows) return [];
    const bytes = draw.contents.get(buffer);
    const f = new Float32Array(bytes.buffer, bytes.byteOffset + offset + (offsets[0] ?? 0), size / 4), result = [];
    for (let i = 0; i < f.length; i += 4) {
      if (f[i] + f[i + 1] === 1 && f[i + 2] === 0 && [.3125, .625, .65625, .875, .9375].includes(f[i + 3])) result.push(f[i + 3]);
    }
    return [result];
  });
  assert.deepEqual(planes(true), [[.3125], [.3125], [], []]);
  assert.deepEqual(planes(false), [[.625, .3125], [.875, .65625]]);
  material.dispose();
  assert.equal(material.hasEventListener('dispose', releaseVariant), false);
  renderer.dispose();
  assert.equal(material._listeners.dispose.length, 0);
});

test('queued instanced casters share the accepted matrix ranges with both shadows and color', async t => {
  const mesh = new T.InstancedMesh(new T.BoxGeometry(), new T.MeshPhongMaterial(), 2);
  const {renderer, scene, light, camera, device, shadowDraws} = await fixture(t, mesh, false, {}, {cold: true});
  const spot = new T.SpotLight();
  light.position.set(0, 0, 3);
  spot.position.copy(light.position);
  spot.castShadow = true;
  scene.add(spot);
  t.after(() => { mesh.dispose(); spot.shadow.dispose(); });
  mesh.frustumCulled = true;
  const {instanceMatrix} = mesh;
  mesh.setMatrixAt(1, new T.Matrix4().makeTranslation(.25, 0, 0));
  renderer.render(scene, camera);
  assert.deepEqual([renderer.info.render.calls, renderer.info.render.triangles], [3, 72]);
  assert.equal(renderer.info.memory.textures, 4);
  instanceMatrix.array[12] = 90; // Outside the requested upload range.
  instanceMatrix.array[28] = .5;
  instanceMatrix.addUpdateRange(28, 1);
  instanceMatrix.needsUpdate = true;
  renderer.render(scene, camera);
  assert.equal(instanceMatrix.updateRanges.length, 0);
  mesh.count = 1;
  instanceMatrix.array[28] = 91;
  await renderer.waitForGPU();
  assert.equal(shadowDraws().length, 4);
  const submitted = device.snapshots.flat().map(draw => {
    const slot = draw.pipeline.vertex.buffers.findIndex(b => b.stepMode === 'instance' && b.arrayStride === 64);
    const bytes = draw.contents.get(draw.streams.get(slot));
    const matrices = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    return [draw.args[1], matrices[12], matrices[28]];
  });
  assert.deepEqual(submitted, [0.25, 0.5].flatMap(x => Array(3).fill([2, 0, x])));
  assert.equal(mesh.count, 1);
});

test('a queued point light culls each cube face at the accepted position and range', async t => {
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshStandardMaterial());
  const {renderer, scene, light, camera, shadowDraws} = await fixture(t, mesh, true, {}, {cold: true});
  const {render, memory} = renderer.info;
  const pose = light.shadow.camera;
  const rig = new T.Group();
  rig.add(light);
  scene.add(rig);
  mesh.frustumCulled = true;
  light.shadow.mapSize.set(16, 16);
  light.distance = 10;
  const sample = () => [render.calls, render.triangles, pose.position.x, pose.far];
  // First face -Z, then the -X/-Z seam, then beyond the bulb's reach.
  light.position.set(0, 0, 3);
  renderer.render(scene, camera);
  assert.deepEqual(sample(), [2, 4, 0, 10]);
  const target = light.shadow.map;
  assert.equal(target.isWebGLCubeRenderTarget, true);
  assert.equal(memory.textures, 2);
  rig.position.x = 3;
  renderer.render(scene, camera);
  assert.deepEqual(sample(), [3, 6, 3, 10]);
  light.distance = 1;
  renderer.render(scene, camera);
  assert.deepEqual(sample(), [1, 2, 3, 1]);
  rig.position.x = 0;
  light.position.set(0, 0, -5);
  light.distance = 50;
  await renderer.waitForGPU();
  assert.deepEqual(sample(), [1, 2, 3, 1]);
  assert.equal(light.shadow.map, target);
  assert.equal(shadowDraws().length, 3);
  assert.equal(memory.textures, 2);
  light.shadow.dispose();
  assert.equal(memory.textures, 1);
});

test('a queued cutout shares each accepted image between point shadows and color', async t => {
  const alphaMap = new T.DataTexture(new Uint8Array([0, 31, 0, 255]), 1, 1);
  alphaMap.needsUpdate = true;
  alphaMap.repeat.y = 4.5;
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshPhongMaterial({alphaMap, alphaTest: .5}));
  const {renderer, device, scene, camera, light, shadowDraws} = await fixture(t, mesh, true, {}, {cold: true});
  t.after(() => alphaMap.dispose());
  light.shadow.mapSize.set(16, 16);
  const writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.width === 1 && texture.height === 1) writes.push(bytes[1]);
  };
  const {render, memory} = renderer.info;
  const previous = Math.random;
  let calls = 0;
  Math.random = () => { calls++; return previous(); };
  try {
    renderer.render(scene, camera);
    assert.deepEqual([render.calls, render.triangles, memory.textures], [7, 14, 2]);
    assert.equal(alphaMap.matrix.elements[4], 4.5);
    const accepted = calls;
    alphaMap.image.data[1] = 191;
    alphaMap.needsUpdate = true;
    renderer.render(scene, camera);
    alphaMap.image.data[1] = 255;
    mesh.material.alphaTest = 0;
    mesh.material.dispose();
    assert.equal(mesh.material._listeners?.dispose?.length ?? 0, 0);
    await renderer.waitForGPU();
    assert.equal(calls, accepted, 'preparation must reuse the accepted distance material');
  } finally { Math.random = previous; }
  assert.deepEqual(writes, [31, 191]);
  assert.equal(shadowDraws().length, 12);
  assert.equal(memory.textures, 2);
  alphaMap.dispose();
  assert.equal(memory.textures, 1);
});

test('an off-camera cutout samples only the version visible to the point light', async t => {
  const alphaMap = new T.DataTexture(new Uint8Array([0, 23, 0, 255]), 1, 1);
  alphaMap.needsUpdate = true;
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshPhongMaterial({alphaMap, alphaTest: .5}));
  const {renderer, device, scene, camera, light, shadowDraws} = await fixture(t, mesh, true, {}, {cold: true});
  t.after(() => alphaMap.dispose());
  const writes = [];
  device.queue.writeTexture = ({texture}, bytes) => {
    if (texture.width === 1 && texture.height === 1) writes.push(bytes[1]);
  };
  mesh.frustumCulled = true;
  mesh.position.x = 8;
  light.position.set(8, 0, 3);
  light.distance = 10;
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 1);
  assert.equal(renderer.info.memory.textures, 2);
  mesh.position.x = 30;
  alphaMap.image.data[1] = 72;
  alphaMap.needsUpdate = true;
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.calls, 0);
  await renderer.waitForGPU();
  assert.deepEqual(writes, [23]);
  assert.equal(shadowDraws().length, 1);
});

for (const autoReset of [false, true])
test(`WebGL filters the environment after both sun cascades (autoReset=${autoReset})`, async t => {
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshStandardMaterial());
  const {renderer, scene, camera, shadowDraws} = await fixture(t, mesh, false, {}, {light: new SunLight(), cold: true});
  const sky = new T.DataTexture(new Uint16Array(64 * 32 * 4), 64, 32, T.RGBAFormat, T.HalfFloatType);
  sky.mapping = T.EquirectangularReflectionMapping;
  sky.needsUpdate = true;
  scene.environment = sky;
  t.after(() => sky.dispose());
  const {info} = renderer;
  info.autoReset = autoReset;
  const counts = () => [info.render.frame, info.render.calls, info.render.triangles];
  renderer.render(scene, camera);
  assert.deepEqual(counts(), autoReset ? [14, 2, 14] : [14, 16, 162]);
  renderer.render(scene, camera);
  assert.deepEqual(counts(), autoReset ? [15, 3, 6] : [15, 19, 168]);
  await renderer.waitForGPU();
  assert.deepEqual(counts(), autoReset ? [15, 3, 6] : [15, 19, 168]);
  assert.equal(shadowDraws().length, 4);
});

for (const Light of [T.DirectionalLight, T.SpotLight]) for (const type of [T.PCFShadowMap, T.BasicShadowMap])
test(`manual ${Light.name} before first update preserves r186 sampler behavior, type=${type}`, async t => {
  const subject = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  const f = await fixture(t, subject);
  f.scene.remove(f.light);
  const light = new Light(), marker = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  light.position.set(0, 0, 3); light.castShadow = true; light.shadow.mapSize.set(64, 64);
  f.scene.add(light, light.target, marker);
  t.after(() => { marker.geometry.dispose(); marker.material.dispose(); light.shadow.dispose(); });
  const settings = f.renderer.shadowMap;
  settings.type = type; settings.autoUpdate = false;
  const frame = async () => {
    const first = f.device.submissions.length;
    await f.render();
    const indices = f.device.submissions.slice(first).flat(2).filter(pass => pass.desc.colorAttachments.length)
      .flatMap(pass => pass.draws).filter(draw => draw.index && draw.args[0]).map(draw => draw.args[0]);
    return [f.renderer.info.render.calls, f.renderer.info.render.triangles, indices.sort((a, b) => a - b)];
  };
  const cold = [2, 14, type === T.PCFShadowMap ? [6] : [6, 36]];
  assert.deepEqual(await frame(), cold, 'renderer frozen, lit mesh has receiveShadow=false');
  settings.autoUpdate = true; light.shadow.autoUpdate = false;
  assert.deepEqual(await frame(), cold, 'light frozen');
  light.shadow.needsUpdate = true;
  assert.deepEqual(await frame(), [3, 26, [6, 36]], 'first publication');
  assert.deepEqual(await frame(), [2, 14, [6, 36]], 'reuse published map');
  settings.enabled = false;
  assert.deepEqual(await frame(), [2, 14, [6, 36]], 'disabled');
  settings.enabled = true;
  assert.deepEqual(await frame(), [2, 14, [6, 36]], 'frozen after rebuilding the scene bridge');
  settings.enabled = false;
  await frame();
  const published = light.shadow;
  light.shadow = published.clone(); light.shadow.autoUpdate = false;
  t.after(() => published.dispose());
  settings.enabled = true;
  assert.deepEqual(await frame(), cold, 'replacement shadow has no prior publication');
});

test('disabling shadow updates keeps only previously compiled fixed receivers on their published map', async t => {
  const subject = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  subject.receiveShadow = true;
  const f = await fixture(t, subject), settings = f.renderer.shadowMap;
  settings.type = T.PCFShadowMap;
  const frame = async () => {
    const before = f.device.snapshots.length;
    await f.render();
    const colors = f.device.snapshots.slice(before).flat().filter(d => d.pipeline.fragment?.targets.length);
    return [f.shadowDraws().length, f.renderer.info.render.calls,
      colors.filter(d => d.pipeline.fragment.module.code.includes('fn projected_shadow(')).length];
  };
  assert.deepEqual(await frame(), [1, 2, 1]);
  const depth = f.device.submissions.flat(2).find(p => !p.desc.colorAttachments.length).desc.depthStencilAttachment.view.texture;
  settings.enabled = false; settings.needsUpdate = true; f.light.shadow.needsUpdate = true;
  f.camera.position.x = .5; f.camera.lookAt(0, 0, 0);
  assert.deepEqual(await frame(), [1, 1, 1], 'camera change reuses the material program');
  assert.ok(!depth.destroyed && settings.needsUpdate && f.light.shadow.needsUpdate);
  const added = new T.Mesh(subject.geometry, new T.MeshStandardMaterial());
  added.receiveShadow = true; f.scene.add(added);
  t.after(() => added.material.dispose());
  assert.deepEqual(await frame(), [1, 2, 1], 'the new material compiled without shadows');
  subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [1, 2, 0], 'a material update replaces the old program');
  settings.enabled = true; subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [2, 3, 1], 'one requested update, only the recompiled material receives it');
  assert.ok(!settings.needsUpdate && !f.light.shadow.needsUpdate);
  settings.enabled = false;
  const other = new T.PointLight();
  other.castShadow = true; f.scene.add(other);
  t.after(() => other.shadow.dispose());
  assert.deepEqual(await frame(), [2, 2, 0], 'changing light counts replaces the program while both maps are dormant');
  assert.equal(other.shadow.map, null);
});

test('program receivers keep the last shadow variant across disabled updates until recompilation', async t => {
  const subject = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  subject.receiveShadow = true;
  const variants = [];
  subject.material.onBeforeCompile = p => variants.push([p.shadowMapEnabled, p.shadowMapType]);
  let callbacks = 0;
  subject.onBeforeShadow = () => { callbacks++; };
  const f = await fixture(t, subject), settings = f.renderer.shadowMap;
  settings.type = T.PCFShadowMap;
  let depth;
  const frame = async () => {
    const before = f.device.snapshots.length;
    await f.render();
    depth ??= f.device.submissions.flat(2).find(p => !p.desc.colorAttachments.length).desc.depthStencilAttachment.view.texture;
    const colors = f.device.snapshots.slice(before).flat().filter(d => d.pipeline.fragment?.targets.length);
    return [callbacks, f.renderer.info.render.calls, colors.filter(d => [...d.groups.values()].some(({group}) =>
      group.entries.some(e => e.resource?.texture === depth))).length];
  };
  assert.deepEqual(await frame(), [1, 2, 1]);
  settings.enabled = false; settings.needsUpdate = true; f.light.shadow.needsUpdate = true;
  assert.deepEqual(await frame(), [1, 1, 1], 'reuse the last map without drawing casters');
  assert.ok(!depth.destroyed && settings.needsUpdate && f.light.shadow.needsUpdate);
  settings.type = T.BasicShadowMap;
  assert.deepEqual(await frame(), [1, 1, 1], 'changing the filter cannot reinterpret the published map');
  assert.deepEqual(variants, [[true, T.PCFShadowMap]]);
  settings.type = T.PCFShadowMap;
  const added = new T.Mesh(subject.geometry, subject.material.clone());
  added.receiveShadow = true; f.scene.add(added);
  t.after(() => added.material.dispose());
  assert.deepEqual(await frame(), [1, 2, 1], 'new material starts without shadow sampling');
  subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [1, 2, 0]);
  settings.enabled = true;
  assert.deepEqual(await frame(), [2, 3, 0], 'refresh the map without recompiling the receivers');
  assert.ok(!settings.needsUpdate && !f.light.shadow.needsUpdate);
  subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [3, 3, 1]);
  settings.enabled = false;
  f.scene.add(new T.PointLight());
  assert.deepEqual(await frame(), [3, 2, 0], 'light layout invalidates the old shadow variant');
});

test('forward Studio fits a depthless shadow receiver and drops stale reflections on edits', async t => {
  const subject = new T.Mesh(new T.BoxGeometry(),new T.MeshStandardMaterial());
  const f = await fixture(t,subject,false,{visualPreset:'studio',forwardStudio:true});
  const floor = new T.Mesh(new T.PlaneGeometry(8,12),new T.MeshPhongMaterial({depthWrite:false}));
  floor.receiveShadow = true;
  floor.rotation.x = -Math.PI/2;
  floor.position.y = -1;
  f.scene.add(floor);
  t.after(()=>{floor.geometry.dispose();floor.material.dispose();});
  const draw = async () => {
    await f.render();
    return f.renderer._dispatcher.entry(f.scene).bridge.lastRenderMetadata.contactCatcher;
  };
  const active = await draw();
  assert.equal(active?.length,16);
  assert.equal(active[3],1);
  assert.equal(active[4],.25);
  assert.ok(f.device.snapshots.flat().some(d=>d.pipeline.fragment?.module.code.includes('let matte =')));
  floor.material.depthWrite = true;
  assert.equal(await draw(),null);
  floor.material.depthWrite = false;
  floor.position.y = -2;
  assert.equal((await draw())[3],2);
  floor.geometry.setDrawRange(0,3);
  assert.equal(await draw(),null);
});

test('program materials follow the current projection when a shadow light changes layers or stops casting', async t => {
  const object = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  object.receiveShadow = true;
  const variants = [];
  object.material.onBeforeCompile = p => variants.push([p.numDirLights, p.shadowMapEnabled]);
  const f = await fixture(t, object, false, {visualPreset:'studio', forwardStudio:true});
  const draws = async () => {
    const before = f.shadowDraws().length;
    await f.render();
    return f.shadowDraws().length - before;
  };
  assert.equal(await draws(), 1);
  assert.deepEqual(variants.at(-1), [1, true]);
  f.light.layers.set(1);
  assert.equal(await draws(), 0);
  assert.deepEqual(variants.at(-1), [0, false]);
  f.camera.layers.enable(1);
  f.light.castShadow = false;
  assert.equal(await draws(), 0);
  assert.deepEqual(variants.at(-1), [1, false]);
  let callbacks = 0;
  object.onBeforeShadow = () => { callbacks++; };
  assert.equal(await draws(), 0);
  assert.equal(callbacks, 0);
  f.light.castShadow = true;
  assert.equal(await draws(), 1);
  assert.equal(callbacks, 1);
});

for (const mode of ['fog', 'bump', 'receiver'])
test(`queued single program shadow publishes its first map and keeps it when frozen: ${mode}`, async t => {
  const material = mode === 'bump' ? new T.MeshPhongMaterial() : new T.MeshStandardMaterial();
  const mesh = new T.Mesh(new T.BoxGeometry(), material);
  mesh.receiveShadow = true;
  const light = mode === 'receiver' ? new T.DirectionalLight() : new T.SpotLight();
  const {renderer, scene, camera, shadowDraws, device} = await fixture(t, mesh, false, {}, {light, cold: true});
  renderer.shadowMap.type = T.PCFShadowMap;
  if (mode === 'fog') scene.fog = new T.Fog(0x443333, 1, 4);
  if (mode === 'bump') {
    const bump = new T.DataTexture(new Uint8Array(16), 2, 2);
    bump.needsUpdate = true;
    material.bumpMap = bump;
    t.after(() => bump.dispose());
  }
  if (mode === 'receiver') {
    const floor = new T.Mesh(new T.PlaneGeometry(), new T.ShadowMaterial());
    floor.receiveShadow = true;
    scene.add(floor);
    t.after(() => { floor.geometry.dispose(); floor.material.dispose(); });
  }
  const marker = new T.Object3D();
  renderer.render(scene, camera);
  const target = light.shadow.map;
  assert.equal(renderer.info.render.calls, mode === 'receiver' ? 3 : 2);
  assert.equal(renderer.info.memory.textures, 3);
  assert.deepEqual(light.shadow.camera.position.toArray(), [1, 2, 3]);
  assert.equal(target.depthTexture.compareFunction, T.LessEqualCompare);
  light.position.set(-3, 2, -1);
  light.shadow.autoUpdate = false;
  scene.fog = null;
  if (mode === 'bump') material.bumpMap = null;
  material.needsUpdate = true;
  renderer.render(scene, camera);
  await renderer.waitForGPU();
  assert.equal(new T.Object3D().id, marker.id + 1, 'no throwaway light during either scan');
  assert.equal(light.shadow.map, target);
  assert.deepEqual(light.shadow.camera.position.toArray(), [1, 2, 3]);
  assert.equal(shadowDraws().length, 1);
  const depth = device.submissions.flat(2).find(p => !p.desc.colorAttachments.length).desc.depthStencilAttachment.view.texture;
  const samplesDepth = draw => [...draw.groups.values()].some(({group}) =>
    group.entries.some(e => e.resource?.texture === depth));
  const colors = () => device.snapshots.flat().filter(d => d.pipeline.fragment?.targets.length);
  assert.ok(colors().every(samplesDepth), 'both color frames sample the one published depth map');
  await renderer.renderAsync(scene, camera);
  assert.ok(colors().at(-1) && samplesDepth(colors().at(-1)), 'the warm receiver still uses that map');
  assert.equal(shadowDraws().length, 1);
});

test('live ShadowMaterial receivers see the first allocated map and its resident attachments', async t => {
  const mesh = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  const {scene, light, renderer, render, shadowDraws} = await fixture(t, mesh);
  const floor = new T.Mesh(new T.PlaneGeometry(), new T.ShadowMaterial());
  floor.receiveShadow = true;
  scene.add(floor);
  t.after(() => { floor.geometry.dispose(); floor.material.dispose(); });
  const observations = [];
  floor.onAfterRender = r => observations.push([light.shadow.map, r.info.memory.textures]);
  const texture = new T.Texture(), marker = new T.Object3D();
  t.after(() => texture.dispose());
  await render();
  const target = light.shadow.map;
  assert.equal(target.depthTexture.id, texture.id + 3, 'the shadow precedes the color lookup texture');
  assert.equal(new T.Object3D().id, marker.id + 1, 'no trial light or camera');
  await render();
  assert.equal(shadowDraws().length, 2);
  assert.equal(observations.length, 2);
  for (const [map, count] of observations) {
    assert.equal(map, target);
    assert.equal(count, 3);
  }
  assert.equal(renderer.info.memory.textures, 3);
  light.shadow.dispose();
  assert.equal(renderer.info.memory.textures, 1);
});

test('queued VSM publishes each blur target before the next light and counts receiver-only geometry', async t => {
  const material = new T.MeshPhongMaterial();
  const mesh = new T.Mesh(new T.BoxGeometry(), material);
  const {scene, light, camera, renderer, device, shadowDraws} = await fixture(t, mesh, false, {}, {cold: true});
  const receiver = new T.Mesh(new T.PlaneGeometry(), material);
  receiver.receiveShadow = true;
  const spot = new T.SpotLight();
  spot.position.copy(light.position);
  spot.castShadow = true;
  scene.add(receiver, spot);
  t.after(() => { receiver.geometry.dispose(); spot.shadow.dispose(); });
  const marker = new T.Texture();
  t.after(() => marker.dispose());
  renderer.shadowMap.type = T.VSMShadowMap;
  const {render, memory} = renderer.info;
  renderer.render(scene, camera);
  // Two casters (including the receiver), one vertical and one horizontal
  // blur per light. All four filters share a single full-screen triangle.
  assert.deepEqual([render.calls, render.triangles, memory.geometries, memory.textures], [10, 46, 3, 6]);
  const ids = () => [light.shadow, spot.shadow].flatMap(s =>
    [s.map.texture, s.map.depthTexture, s.mapPass.texture].map(t => t.id - marker.id));
  assert.deepEqual(ids(), [2, 3, 5, 7, 8, 10]);
  assert.equal(material.version, 2, 'one invalidation per mesh using the shared material');
  spot.shadow.autoUpdate = false;
  light.shadow.blurSamples = 5;
  renderer.render(scene, camera);
  assert.deepEqual([render.calls, render.triangles], [6, 30]);
  light.shadow.blurSamples = 9;
  await renderer.waitForGPU();
  assert.equal(material.version, 2);
  assert.deepEqual(ids(), [2, 3, 5, 7, 8, 10]);
  assert.equal(shadowDraws().length, 6);
  const momentPasses = device.passes.filter(p => p.desc.colorAttachments[0]?.view.texture.format === 'rg16float');
  assert.equal(momentPasses.length, 6);
  light.shadow.dispose();
  assert.equal(memory.textures, 3);
  spot.shadow.dispose();
  assert.equal(memory.textures, 0);
});

test('queued VSM leaves an effectful material invalidation on the live path before map allocation', async t => {
  const seen = [];
  class Material extends T.MeshPhongMaterial {
    set needsUpdate(value) {
      seen.push([this, light.shadow.map]);
      light.shadow.mapSize.set(32, 16);
      super.needsUpdate = value;
    }
  }
  const mesh = new T.Mesh(new T.BoxGeometry(), new Material());
  const {light, renderer, render} = await fixture(t, mesh, false, {}, {cold: true});
  renderer.shadowMap.type = T.VSMShadowMap;
  await render();
  assert.deepEqual(seen, [[mesh.material, null]]);
  assert.deepEqual([light.shadow.map.width, light.shadow.mapPass.height], [32, 16]);
});

test('forward Studio uses both VSM moment filters for a single ordinary directional caster', async t => {
  const object = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  object.receiveShadow = true;
  const f = await fixture(t, object, false, {visualPreset:'studio', forwardStudio:true});
  f.renderer.shadowMap.type = T.VSMShadowMap;
  await f.render();
  assert.equal(f.light.shadow.map.texture.format, T.RGFormat);
  const moments = f.device.passes.filter(pass => pass.desc.colorAttachments[0]?.view.texture.format === 'rg16float');
  assert.equal(moments.length, 2);
  const samples = (draw, pass) => [...draw.groups.values()].some(({group}) =>
    group.entries.some(e => e.resource?.texture === pass.desc.colorAttachments[0].view.texture));
  assert.ok(samples(moments[1].draws[0], moments[0]));
  assert.ok(f.device.snapshots.flat().some(draw => samples(draw, moments[1])));
});

for (const pointLight of [false, true]) for (const indexed of [false, true])
test(`${pointLight ? 'point' : 'directional'} light retains ${indexed ? 'indexed' : 'nonindexed'} point shadow order and source hooks`, async t => {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  if (indexed) geometry.setIndex([3, 1, 2, 1]);
  geometry.setDrawRange(1, 3);
  const object = new T.Points(geometry, new T.PointsMaterial({size: 3}));
  const custom = new T.ShaderMaterial({vertexShader: 'void main(){ gl_PointSize=5.0; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
    fragmentShader: 'void main(){ if(gl_PointCoord.x<0.25) discard; gl_FragColor=vec4(1.0); }'});
  object[pointLight ? 'customDistanceMaterial' : 'customDepthMaterial'] = custom;
  const f = await fixture(t, object, pointLight), trace = [];
  object.onBeforeShadow = (renderer, caster, camera, shadowCamera, sourceGeometry, material) => {
    assert.equal(renderer, f.renderer); assert.equal(caster, object); assert.equal(camera, f.camera);
    assert.equal(sourceGeometry, geometry); assert.equal(material, custom); trace.push('before');
  };
  object.onAfterShadow = () => trace.push('after');
  await f.render();
  const faces = pointLight ? 6 : 1, perFace = indexed ? [[6, 2, 0, 1], [6, 1, 0, 1]] : [[6, 3, 0, 1]];
  const info = f.renderer.info.render;
  assert.deepEqual([info.calls, info.points, info.triangles], [faces + 1, (faces + 1) * 3, 0]);
  assert.deepEqual(f.shadowDraws().map(draw => draw.args), Array.from({length: faces}, () => perFace).flat());
  assert.deepEqual(trace, Array.from({length: faces}, () => ['before', 'after']).flat());
  for (const draw of f.shadowDraws()) {
    assert.equal(draw.pipeline.primitive.topology, 'triangle-list');
    assert.equal(draw.pipeline.primitive.cullMode, 'none');
    assert.match(draw.pipeline.vertex.module.code, /f3d_PointSize = 5\.0/);
    assert.match(draw.pipeline.fragment.module.code, /f3d_PointCoord/);
  }
});

for (const indexed of [false, true]) for (const instanced of [false, true])
test(`${indexed ? 'indexed' : 'nonindexed'} ${instanced ? 'instanced' : 'ordinary'} wireframe shadows retain edge ranges and source group callbacks`, async t => {
  const plane = new T.PlaneGeometry(), geometry = indexed ? plane : plane.toNonIndexed();
  if (!indexed) plane.dispose();
  geometry.clearGroups(); geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 0); geometry.setDrawRange(1, 4);
  const material = new T.MeshBasicMaterial({wireframe: true, side: T.DoubleSide});
  const object = instanced ? new T.InstancedMesh(geometry, [material], 2) : new T.Mesh(geometry, [material]);
  if (instanced) object.setMatrixAt(1, new T.Matrix4().makeTranslation(.5, 0, 0));
  const f = await fixture(t, object), groups = [];
  object.onBeforeShadow = (_, __, ___, ____, sourceGeometry, depth, group) => {
    assert.equal(sourceGeometry, geometry); assert.equal(depth.wireframe, material.wireframe); groups.push(group);
  };
  await f.render();
  const draws = f.shadowDraws();
  assert.deepEqual(draws.map(draw => [draw.pipeline.primitive.topology, ...draw.args.slice(0, 3)]),
    [['line-list', 4, instanced ? 2 : 1, 2], ['line-list', 4, instanced ? 2 : 1, 6]]);
  assert.deepEqual(groups, geometry.groups);
  assert.equal(f.renderer.info.render.calls, 4);
  assert.equal(f.renderer.info.render.lines, instanced ? 16 : 8);
  const first = draws[0], data = new Uint16Array(first.index.buffer.data);
  assert.deepEqual([...data].slice(0, 12), indexed ? [0, 2, 2, 1, 1, 0, 2, 3, 3, 1, 1, 2] : [0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3]);
  assert.equal(first.pipeline.primitive.cullMode, 'none');
  material.wireframe = false; material.needsUpdate = true;
  await f.render();
  assert.equal(f.shadowDraws().at(-1).pipeline.primitive.topology, 'triangle-list');
});

test('indexed point color and shadow passes retain original IDs and requested position uploads', async t => {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  geometry.setIndex([2, 0, 2, 1]);
  const object = new T.Points(geometry, new T.PointsMaterial({size: 3}));
  const f = await fixture(t, object), colorDraws = () => f.device.snapshots.flat().filter(draw =>
    draw.pipeline.fragment.targets.length === 1 && draw.pipeline.vertex.module.code.includes('f3d_PointSize'));
  await f.render();
  assert.deepEqual(colorDraws().map(draw => draw.args), [[6, 1, 0, 2], [6, 1, 0, 0], [6, 1, 0, 2], [6, 1, 0, 1]]);
  const initial = colorDraws()[0], original = [...geometry.attributes.position.array];
  const positions = draw => [...new Float32Array(draw.contents.get(draw.streams.get(0)).buffer)].slice(0, 12);
  assert.deepEqual(positions(initial), original);
  geometry.attributes.position.setX(1, .75); geometry.attributes.position.needsUpdate = true;
  await f.render();
  const updated = colorDraws().at(-1); assert.deepEqual(positions(updated), [...geometry.attributes.position.array]);
  assert.equal(updated.streams.get(0), initial.streams.get(0), 'position updates retain native storage');
  geometry.attributes.position.setX(1, -100); await f.render();
  assert.equal(positions(colorDraws().at(-1))[3], .75, 'unrequested CPU edits stay GPU-stale');
  assert.deepEqual(positions(initial), original, 'earlier submitted bytes remain independently observable');
});

for (const wireframe of [false, true]) test(`transmission and main draws read original groups after both hooks, wireframe=${wireframe}`, async t => {
  const geometry = new T.PlaneGeometry(), material = new T.MeshBasicMaterial({wireframe});
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, Infinity, 0);
  const mesh = new T.Mesh(geometry, [material]), glass = new T.Mesh(new T.PlaneGeometry(),
    new T.MeshPhysicalMaterial({transmission: .6, thickness: .2}));
  const f = await fixture(t, mesh);
  f.renderer.shadowMap.enabled = false;
  f.scene.add(glass);
  t.after(() => { glass.geometry.dispose(); glass.material.dispose(); });
  const trace = [], first = geometry.groups[0];
  const record = (hook, group) => trace.push([hook, !!f.renderer.getRenderTarget(),
    geometry.groups.indexOf(group), group.start, group.count]);
  mesh.onBeforeRender = (r, s, c, g, m, group) => {
    record('before', group);
    if (group === first && r.getRenderTarget()) group.count = 0;
  };
  material.onBeforeRender = (r, s, c, g, o, group) => {
    record('material', group);
    if (group === first && !r.getRenderTarget()) group.start = 3;
  };
  mesh.onAfterRender = (r, s, c, g, m, group) => {
    record('after', group);
    if (group === first) { group.start = 0; group.count = 3; }
  };
  await f.render();
  assert.deepEqual(trace, [true, false].flatMap(replay => [
    ['before', replay, 0, 0, 3], ['material', replay, 0, 0, replay ? 0 : 3],
    ['after', replay, 0, replay ? 0 : 3, replay ? 0 : 3],
    ...['before', 'material', 'after'].map(hook => [hook, replay, 1, 3, Infinity]),
  ]));
  const {calls, lines, triangles} = f.renderer.info.render;
  assert.deepEqual([calls, lines, triangles], wireframe ? [5, 9, 2] : [5, 0, 5]);
  const n = wireframe ? 6 : 3;
  const draws = f.device.submissions.flat(2).flatMap(p => p.draws).filter(d => d.index && d.args[2] > 0);
  assert.deepEqual(draws.map(d => d.args.slice(0, 3)), [[n, 1, n], [n, 1, n], [n, 1, n]]);
});

for (const wireframe of [false, true]) test(`each transmission and camera draw retains its callback range, wireframe=${wireframe}`, async t => {
  const geometry = new T.PlaneGeometry(), material = new T.MeshBasicMaterial({wireframe});
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, Infinity, 0);
  const mesh = new T.Mesh(geometry, [material]), glass = new T.Mesh(new T.PlaneGeometry(),
    new T.MeshPhysicalMaterial({transmission: .6, thickness: .2}));
  const f = await fixture(t, mesh);
  f.renderer.shadowMap.enabled = false; f.scene.add(glass);
  t.after(() => { glass.geometry.dispose(); glass.material.dispose(); });
  mesh.onBeforeRender = (r, s, c, g) => {
    if (r.getRenderTarget()) g.setDrawRange(3, 3);
  };
  material.onBeforeRender = (r, s, c, g, o, group) => {
    if (!r.getRenderTarget()) g.setDrawRange(group.start === 0 ? 9 : 0, 3);
  };
  for (const initial of [0, 9]) {
    geometry.setDrawRange(initial, Infinity);
    mesh.onAfterRender = (r, s, c, g) => g.setDrawRange(initial, Infinity);
    const before = f.device.submissions.length;
    await f.render();
    const {calls, lines, triangles} = f.renderer.info.render;
    // Two touching ranges count, one disjoint range does not. Only the
    // replay's second group and the final glass draw produce triangles.
    assert.deepEqual([calls, lines, triangles], wireframe ? [4, 3, 2] : [4, 0, 3]);
    const n = wireframe ? 6 : 3;
    const draws = f.device.submissions.slice(before).flat(2).flatMap(p => p.draws).filter(d => d.index && d.args[0]);
    assert.deepEqual(draws.map(d => d.args.slice(0, 3)), [[n, 1, n], [6, 1, 0]]);
    assert.deepEqual(geometry.drawRange, {start: initial, count: Infinity});
  }
});

test('point expansion reads the callback range before onAfterRender restores the index span', async t => {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  geometry.setIndex([3, 1, 2, 1]);
  const object = new T.Points(geometry, new T.PointsMaterial({size: 3}));
  const f = await fixture(t, object);
  f.renderer.shadowMap.enabled = false;
  object.onBeforeRender = () => geometry.setDrawRange(1, 2);
  object.onAfterRender = () => geometry.setDrawRange(0, Infinity);
  await f.render();
  assert.equal(f.renderer.info.render.points, 2);
  const draws = f.device.submissions.flat(2).flatMap(p => p.draws);
  assert.deepEqual(draws.map(d => d.args), [[6, 2, 0, 1]]);
});

test('shadow, VSM blur and transmission draws consume renderer-owned uniform allocations', async t => {
  const planners = [];
  const runtime = {WasmUniformPageAllocator: class {
    constructor(alignment) {
      this.alignment = Number(alignment); this.pages = []; this.freed = false; planners.push(this);
    }
    add_pages(capacities) { this.pages.push(...Array.from(capacities, size => ({size, used: this.alignment}))); }
    allocate(size) {
      assert.equal(this.freed, false);
      for (const [pageIndex, page] of this.pages.entries()) {
        const offset = Math.ceil(page.used / this.alignment) * this.alignment;
        if (offset + size > page.size) continue;
        page.used = offset + size; return Uint32Array.of(pageIndex, offset);
      }
      return new Uint32Array();
    }
    begin() { for (const page of this.pages) page.used = this.alignment; }
    free() { assert.equal(this.freed, false); this.freed = true; }
  }};
  const object = new T.Mesh(new T.PlaneGeometry(), new T.MeshPhysicalMaterial({transmission: .5, thickness: .1}));
  const f = await fixture(t, object, false, {maxDraws: 8, loadRustCore: async () => runtime});
  f.renderer.shadowMap.type = T.VSMShadowMap;
  const opaque = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  opaque.position.z = -1; opaque.frustumCulled = false; f.scene.add(opaque);
  t.after(() => { opaque.geometry.dispose(); opaque.material.dispose(); });
  await f.render();
  // Two scene planes, one shadow caster, two VSM triangles and the opaque replay.
  assert.deepEqual([f.renderer.info.render.calls, f.renderer.info.render.triangles], [6, 10]);
  const draws = f.device.snapshots.flat();
  for (const label of ['f3d-program-shadows/program-uniforms', 'f3d-program-shadows/vsm/program-uniforms',
    'f3d-program-transmission/program-uniforms']) {
    const allocated = draws.flatMap(draw => [...draw.groups.values()].filter(({group}) =>
      group.entries?.some(entry => entry.resource?.buffer?.label === label)));
    assert.ok(allocated.length > 0, `${label} must submit an auxiliary draw`);
    assert.ok(allocated.every(({offsets}) => offsets[0] >= f.device.limits.minUniformBufferOffsetAlignment),
      `${label} must use the external planner's selected slice`);
  }
  assert.ok(planners.length >= 4, 'main, shadow, VSM and transmission pools keep separate planners');
  await f.renderer.dispose();
  assert.ok(planners.every(planner => planner.freed), 'renderer disposal releases every auxiliary planner once');
});
