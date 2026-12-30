/** Ordinary native fixed draws retain their accepted scene inputs. Actual
 * source objects feed the renderer and the recording device inspects GPU bytes;
 * these assertions do not replace browser pixel comparisons. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import NodeManager from '../../upstream/three.js/src/renderers/common/nodes/NodeManager.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {createGpuThreeScene} from './three_scene.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {threeSpriteWorldMatrix} from './three_sprites.mjs';

const Renderer = createWebGPURendererClass(T);
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
function fixture(t, Material = T.MeshBasicMaterial, RendererClass = Renderer) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    return texture;
  };
  device.createSampler = value => ({...value}); device.queue.writeTexture = () => {};
  let configured;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [64, 64], format: configured.format, usage: 16}); },
  })};
  const renderer = new RendererClass({canvas, device});
  if (RendererClass === Renderer) renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 100);
  camera.position.z = 4;
  const geometry = new T.PlaneGeometry(), material = new Material({color: new T.Color(.125, .375, .625)});
  const mesh = new T.Mesh(geometry, material); scene.add(mesh);
  t.after(() => { renderer.dispose(); geometry.dispose(); material.dispose(); });
  return {renderer, device, scene, camera, mesh, geometry, material};
}
function fixedPackets(device) {
  return device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'vertex_main' && draw.streams.size)
    .flatMap(draw => {
      const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
      const layout = group.layout.entries.find(entry => entry.binding === 0).buffer;
      const storage = layout.type === 'read-only-storage', stride = layout.minBindingSize;
      const bytes = draw.contents.get(resource.buffer);
      const first = storage ? draw.args[draw.indexed ? 4 : 3] : 0;
      return Array.from({length: storage ? draw.args[1] : 1}, (_, index) => {
        const offset = (resource.offset ?? 0) + (storage ? (first + index) * stride : offsets[0] ?? 0);
        return {draw, words: [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, stride / 4)]};
      });
    });
}
function clip(camera, world) {
  return new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
    .multiply(world).elements.map(Math.fround);
}
function lightWords(draw) {
  const {group} = draw.groups.get(1), resource = group.entries.find(entry => entry.binding === 0).resource;
  const bytes = draw.contents.get(resource.buffer);
  return [...new Float32Array(bytes.buffer, bytes.byteOffset + (resource.offset ?? 0), resource.size / 4)];
}

for (const Material of [T.MeshBasicMaterial, T.MeshBasicNodeMaterial])
test(`WebGPU ${Material.name} sorts by geometry bounds even when the object supplies culling bounds`, async t => {
  const {renderer, scene, camera, mesh, material, geometry, device} = fixture(t, Material);
  if (material.isNodeMaterial) material.colorNode = T.TSL.vec3(.25);
  await renderer.init();
  const far = new T.Mesh(geometry.clone(), material);
  far.geometry.setDrawRange(0, 3);
  t.after(() => far.geometry.dispose());
  far.position.z = -.5;
  scene.add(far);
  // Projecting the object's sphere instead would put this draw behind far.
  mesh.boundingSphere = new T.Sphere(new T.Vector3(0, 0, -1), 1);
  far.frustumCulled = false;
  mesh.frustumCulled = false;
  const checkOrder = async expected => {
    const start = device.snapshots.length;
    renderer.render(scene, camera);
    await drain(renderer);
    const draws = device.snapshots.slice(start).flat().filter(draw => draw.streams.size);
    assert.deepEqual(draws.map(draw => draw.args[0]), expected);
  };
  await checkOrder([6, 3]);
  mesh.frustumCulled = true;
  mesh.boundingSphere.center.x = 100;
  await checkOrder([3]);
  mesh.frustumCulled = false;
  renderer.sortObjects = false;
  geometry.boundingSphere = null;
  await checkOrder([6, 3]);
  assert.equal(geometry.boundingSphere, null);
});

for (const Material of [T.MeshBasicMaterial, T.MeshPhongMaterial])
test(`queued ${Material.name} draws keep independent world/camera matrices and winding`, async t => {
  const f = fixture(t, Material), expected = [], worlds = [];
  await f.renderer.init();
  for (const [x, scale, cameraZ] of [[.125, [1, 1, 1], 4], [.625, [-1, 2, .5], 6]]) {
    f.mesh.position.x = x; f.mesh.scale.set(...scale); f.camera.position.z = cameraZ;
    f.renderer.render(f.scene, f.camera);
    expected.push(clip(f.camera, f.mesh.matrixWorld)); worlds.push(f.mesh.matrixWorld.elements.map(Math.fround));
    const request = f.renderer._pending.at(-1);
    assert.equal(request.nodeFrame.draws.length, 0, 'ordinary draws keep the fixed shader owner');
    assert.ok(request.nodeFrame.fixedGeometries.get(f.mesh));
  }
  f.mesh.position.x = 9; f.mesh.scale.set(3, 3, 3); f.mesh.updateMatrixWorld();
  f.camera.position.z = 20; f.camera.updateMatrixWorld();
  await drain(f.renderer);
  const packets = fixedPackets(f.device); assert.equal(packets.length, 2);
  assert.deepEqual(packets.map(({words}) => words.slice(0, 16)), expected);
  assert.deepEqual(packets.map(({draw}) => draw.pipeline.primitive.frontFace), ['ccw', 'cw']);
  if (Material === T.MeshPhongMaterial) assert.deepEqual(packets.map(({words}) => words.slice(32, 48)), worlds);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const family of ['Basic', 'Lambert', 'Phong', 'Toon', 'Matcap', 'Standard', 'Physical'])
for (const Material of [T['Mesh' + family + 'Material'], T['Mesh' + family + 'NodeMaterial']])
test(`fixed ${Material.name} keeps its color input until the source program changes`, async t => {
  const f = fixture(t, Material);
  f.geometry.setAttribute('color', new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3));
  await f.renderer.init();
  const counts = [];
  for (const [vertexColors, invalidate] of [[false, false], [true, false], [true, true],
    [false, false], [false, true], [false, true]]) {
    f.material.vertexColors = vertexColors;
    if (invalidate) f.material.needsUpdate = true;
    const before = new T.Material().id;
    f.renderer.render(f.scene, f.camera);
    counts.push(new T.Material().id - before - 1);
  }
  await drain(f.renderer);
  assert.deepEqual(fixedPackets(f.device).map(({draw}) => draw.pipeline.vertex.module.code.includes('@location(4) color:')),
    [false, false, true, true, false, false]);
  assert.deepEqual(counts, f.material.isNodeMaterial ? [0, 0, 0, 0, 0, 0] : [1, 0, 1, 0, 1, 0]);
});

const Studio = createWebGPURendererClass(T, {visualPreset: 'studio'});
for (const mode of ['studio', 'fog', 'override', 'mapped', 'group', 'line', 'points'])
test(`fixed ${mode} canvas first uploads the colors selected by its source program`, async t => {
  const Material = mode === 'points' ? T.PointsMaterial : mode === 'line' ? T.LineBasicMaterial : T.MeshBasicMaterial;
  const {renderer, scene, camera, geometry, material, mesh, device} = fixture(t, Material, Studio);
  if (mode === 'points' || mode === 'line') {
    const ObjectType = mode === 'points' ? T.Points : T.Line;
    scene.remove(mesh); scene.add(new ObjectType(geometry, material));
  }
  const color = new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3);
  geometry.setAttribute('color', color);
  if (mode === 'mapped') geometry.setAttribute('uv1', geometry.attributes.uv.clone());
  if (mode === 'group' || mode === 'override') {
    const other = new T.MeshBasicMaterial({vertexColors: true});
    t.after(() => other.dispose());
    if (mode === 'override') { mesh.material = other; scene.overrideMaterial = material; }
    else {
      mesh.material = [material, other]; other.visible = false;
      geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
    }
  }
  await renderer.init();
  const values = [];
  for (let i = 0; i < 5; i++) {
    if (i === 1) { color.array.fill(.75); material.vertexColors = true; }
    if (i === 1 && mode === 'mapped') {
      material.map = new T.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
      material.map.channel = 1; material.map.needsUpdate = true;
      t.after(() => material.map.dispose());
    }
    if (i === 2 && mode === 'fog') scene.fog = new T.Fog(0x303030, 3, 7);
    else if (i === 2) material.needsUpdate = true;
    if (i === 3) color.array.fill(.5);
    if (i === 3 && mode === 'mapped') material.map.channel = 0;
    if (i === 4) color.needsUpdate = true;
    renderer.render(scene, camera);
    await renderer.waitForGPU();
    if (mode === 'mapped') {
      assert.equal(renderer.info.memoryMap.has(geometry.attributes.uv1), i >= 2);
      assert.equal(renderer.info.memoryMap.has(geometry.attributes.uv), false);
    }
    const {draw} = fixedPackets(device).at(-1);
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === 4));
    const bytes = slot < 0 ? null : draw.contents.get(draw.streams.get(slot));
    values.push([renderer.info.memoryMap.has(color), bytes && new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0]]);
  }
  assert.deepEqual(values, [[false, null], [false, null], [true, .75], [true, .75], [true, .5]]);
});

test('Studio lines and points retain the UV chosen at first mapped draw', async t => {
  const {renderer, scene, camera} = fixture(t, T.MeshBasicMaterial, Studio);
  await renderer.init();
  scene.clear();
  for (const [Primitive, Material] of [[T.LineSegments, T.LineBasicMaterial], [T.Points, T.PointsMaterial]]) {
    const geometry = new T.PlaneGeometry(), material = new Material();
    const texture = new T.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    texture.needsUpdate = true;
    const {uv} = geometry.attributes, uv1 = uv.clone();
    geometry.setAttribute('uv1', uv1);
    scene.add(new Primitive(geometry, material));
    const draw = async () => {
      renderer.render(scene, camera); await renderer.waitForGPU();
      return [renderer.info.memoryMap.has(uv), renderer.info.memoryMap.has(uv1)];
    };
    assert.deepEqual(await draw(), [false, false]);
    material.map = texture;
    assert.deepEqual(await draw(), [false, false]);
    material.needsUpdate = true;
    assert.deepEqual(await draw(), [true, false]);
    texture.channel = 1; material.needsUpdate = true;
    assert.deepEqual(await draw(), [true, false]);
    material.map = null; material.needsUpdate = true;
    assert.deepEqual(await draw(), [true, false]);
    scene.clear(); geometry.dispose(); material.dispose(); texture.dispose();
  }
});

for (const afterLine of [false, true])
test(`a Studio map removed before invalidation still needs a UV matrix, after textured line=${afterLine}`, async t => {
  const {renderer, scene, camera, material} = fixture(t, T.MeshBasicMaterial, Studio);
  const map = new T.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  t.after(() => map.dispose());
  material.map = map; map.needsUpdate = true;
  await renderer.init();
  if (afterLine) {
    const line = new T.LineSegments(new T.PlaneGeometry(), new T.LineBasicMaterial({map}));
    scene.add(line); renderer.render(scene, camera); await renderer.waitForGPU();
    scene.remove(line); line.geometry.dispose(); line.material.dispose();
  }
  renderer.render(scene, camera); await renderer.waitForGPU();
  material.map = null;
  assert.throws(() => renderer.render(scene, camera), {name: 'TypeError', message: /matrix/});
});

test('Studio ambient normals do not acknowledge public edits before a direct light needs them', async t => {
  const {renderer, scene, camera, geometry, device} = fixture(t, T.MeshPhongMaterial, Studio);
  const normal = geometry.attributes.normal;
  scene.add(new T.AmbientLight());
  await renderer.init();
  const read = async () => {
    renderer.render(scene, camera); await renderer.waitForGPU();
    const {draw} = fixedPackets(device).at(-1);
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === 1));
    const bytes = draw.contents.get(draw.streams.get(slot));
    return [renderer.info.memoryMap.has(normal), new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0]];
  };
  assert.deepEqual(await read(), [false, 0]);
  normal.setX(0, .25); normal.addUpdateRange(0, 3); normal.needsUpdate = true;
  assert.deepEqual(await read(), [false, .25]);
  assert.deepEqual(normal.updateRanges, [{start: 0, count: 3}]);
  normal.setX(0, .75); scene.add(new T.DirectionalLight());
  assert.deepEqual(await read(), [true, .75]);
  normal.setX(0, .5); normal.needsUpdate = true;
  assert.deepEqual(await read(), [true, .5]);
  assert.deepEqual(normal.updateRanges, []);
});

test('Studio output uses the shared QuadMesh position history and leaves its UV untouched', async t => {
  const {renderer, scene, camera, material} = fixture(t, T.MeshBasicMaterial, Studio);
  const quad = new T.QuadMesh(material), {position, uv} = quad.geometry.attributes;
  scene.clear(); await renderer.init();
  const info = renderer.info, state = () => [info.memory.geometries, info.memory.attributes,
    info.memoryMap.get(position)?.size, info.memoryMap.has(uv)];
  for (let i = 0; i < 2; i++) {
    renderer.render(scene, camera); await renderer.waitForGPU();
    assert.deepEqual(state(), [1, 1, 36, false]);
  }
  quad.geometry.dispose();
  assert.deepEqual(state(), [0, 0, undefined, false]);
  renderer.render(scene, camera); await renderer.waitForGPU();
  assert.deepEqual(state(), [0, 1, 36, false]);
});

test('fixed Basic shares one source conversion until its last user releases it', async t => {
  const f = fixture(t), other = new T.Mesh(f.geometry, new T.MeshBasicMaterial());
  f.scene.add(other);
  await f.renderer.init();
  const conversions = () => {
    const before = new T.Material().id;
    f.renderer.render(f.scene, f.camera);
    return new T.Material().id - before - 1;
  };
  assert.equal(conversions(), 1);
  f.material.dispose();
  assert.equal(conversions(), 0, 'the other material still owns the program');
  f.material.dispose(); other.material.dispose();
  assert.equal(conversions(), 1);
  f.scene.add(new T.DirectionalLight());
  assert.equal(conversions(), 1);
  await drain(f.renderer);
  assert.equal(fixedPackets(f.device).length, 8);
});

test('late fixed Basic objects can select a different color input from the same material', async t => {
  const f = fixture(t), other = new T.Mesh(f.geometry, f.material);
  f.geometry.setAttribute('color', new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3));
  f.scene.add(other); other.visible = false;
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  f.geometry.attributes.color.array.fill(.75);
  f.material.vertexColors = true;
  other.visible = true;
  f.renderer.render(f.scene, f.camera);
  f.geometry.attributes.color.array.fill(.5);
  f.material.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const packets = fixedPackets(f.device);
  assert.deepEqual(packets.map(({draw}) => draw.pipeline.vertex.module.code.includes('@location(4) color:')),
    [false, false, true, true, true]);
  for (const {draw} of packets.slice(2)) {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === 4));
    const bytes = draw.contents.get(draw.streams.get(slot));
    assert.equal(new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0], .75, 'first color upload belongs to the late object');
  }
});

for (const mode of ['hidden group', 'unused material', 'visible group', 'double side'])
test(`fixed ${mode} selects colors only at the first requesting draw`, async t => {
  const {mesh, geometry, material, scene, camera, renderer, device} = fixture(t);
  const color = new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3);
  geometry.setAttribute('color', color);
  const grouped = mode !== 'double side';
  const other = grouped ? new T.MeshBasicMaterial() : material;
  if (grouped) {
    t.after(() => other.dispose());
    mesh.material = [material, other];
    geometry.addGroup(0, 3, 0);
    if (mode !== 'unused material') geometry.addGroup(3, 3, 1);
    other.visible = mode !== 'hidden group';
    other.vertexColors = mode !== 'visible group';
  } else Object.assign(other, {transparent: true, side: T.DoubleSide, forceSinglePass: false});
  await renderer.init();
  const snapshots = [];
  for (const i of [0, 1, 2, 3]) {
    if (i === 1) {
      color.array.fill(.75); other.visible = true; other.vertexColors = true;
      if (mode === 'unused material') geometry.addGroup(3, 3, 1);
    }
    if (i === 2) { color.array.fill(.5); other.needsUpdate = true; }
    if (i === 3) other.vertexColors = false;
    const start = fixedPackets(device).length;
    await renderer.renderAsync(scene, camera);
    snapshots.push(fixedPackets(device).slice(start).map(({draw}) => {
      if (!draw.pipeline.vertex.module.code.includes('@location(4) color:')) return null;
      const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === 4));
      assert.notEqual(slot, -1);
      const bytes = draw.contents.get(draw.streams.get(slot));
      return new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0];
    }));
  }
  const late = mode === 'hidden group' || mode === 'unused material';
  const value = late ? .75 : .5;
  assert.deepEqual(snapshots, grouped ? [late ? [null] : [null, null], [null, late ? value : null],
    [null, value], [null, value]] : [[null, null], [null, null], [value, value], [value, value]]);
  if (!grouped) assert.equal(material.side, T.DoubleSide);
});

for (const forceSinglePass of [false, true])
test(`transparent materials retain color selection with a node companion, single pass=${forceSinglePass}`, async t => {
  const {geometry, material, scene, camera, renderer} = fixture(t);
  const color = new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3);
  geometry.setAttribute('color', color);
  Object.assign(material, {transparent: true, side: T.DoubleSide, forceSinglePass});
  const shader = new T.MeshBasicNodeMaterial();
  shader.colorNode = T.TSL.vec3(.25);
  scene.add(new T.Mesh(geometry, shader));
  t.after(() => shader.dispose());
  await renderer.init();
  await renderer.renderAsync(scene, camera);
  material.vertexColors = true;
  await renderer.renderAsync(scene, camera);
  assert.equal(renderer.info.memoryMap.has(color), false);
  color.array.fill(.75);
  material.needsUpdate = true;
  await renderer.renderAsync(scene, camera);
  assert.equal(renderer.info.memoryMap.has(color), true);
  assert.equal(material.side, T.DoubleSide);
});

test('ordinary Mesh.count reaches the queued indexed draw without an instance buffer', async t => {
  const {renderer, mesh, material, scene, camera, device} = fixture(t);
  Object.assign(material, {transparent: true, opacity: .25, depthWrite: false});
  await renderer.init();
  for (const count of [1, 2, 4, 0, 1, 3]) {
    mesh.count = count;
    renderer.render(scene, camera);
  }
  mesh.count = 7;
  await drain(renderer);
  const draws = device.snapshots.flat().filter(draw => draw.indexed && draw.streams.size);
  assert.deepEqual(draws.map(draw => draw.args[1]), [1, 2, 4, 1, 3]);
  assert.ok(draws.every(draw => draw.pipeline.vertex.buffers.every(layout => layout.stepMode !== 'instance')));
});

test('repeating a fixed draw keeps its color selection through the native handoff', async t => {
  const {renderer, mesh, material, scene, camera, geometry} = fixture(t);
  const color = new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3);
  geometry.setAttribute('color', color);
  await renderer.init();
  await renderer.renderAsync(scene, camera);
  mesh.count = 3; material.vertexColors = true;
  await renderer.renderAsync(scene, camera);
  assert.equal(renderer.info.memoryMap.has(color), false);
  material.needsUpdate = true;
  await renderer.renderAsync(scene, camera);
  assert.equal(renderer.info.memoryMap.has(color), true);
});

test('queued fixed colors survive a later authored node on the same physical material', async t => {
  const {renderer, scene, camera, material, device} = fixture(t, T.MeshPhysicalMaterial);
  await renderer.init();
  material.color.setRGB(1, 0, 0); renderer.render(scene, camera);
  material.color.setRGB(0, 0, 1); renderer.render(scene, camera);
  material.colorNode = T.TSL.vec3(0, 1, 0);
  await drain(renderer);
  assert.deepEqual(fixedPackets(device).map(({words}) => words.slice(16, 19)), [[1, 0, 0], [0, 0, 1]]);
  assert.equal(nativePackets(device).length, 0);
  renderer.render(scene, camera); await drain(renderer);
  assert.equal(nativePackets(device).length, 1);
  assert.equal(fixedPackets(device).length, 2);
});

test('fixed draws reuse the private descriptor check without restricting source edits', async t => {
  const {renderer, scene, camera, material, device} = fixture(t, T.MeshPhysicalMaterial);
  await renderer.init();
  renderer.render(scene, camera);
  const copy = renderer._pending.at(-1).materialFrame.materials.get(material);
  assert.notEqual(copy, material);
  const descriptor = Object.getOwnPropertyDescriptor, fields = new Set();
  t.mock.method(Object, 'getOwnPropertyDescriptor', (object, key) => {
    if (object === copy) fields.add(key);
    return descriptor(object, key);
  });
  const original = descriptor(material, 'opacity');
  Object.defineProperty(material, 'opacity', {get() { assert.fail('live material reread'); }});
  await drain(renderer);
  Object.defineProperty(material, 'opacity', original);
  assert.equal(fixedPackets(device).length, 1);
  assert.deepEqual([...fields].filter(key => key !== 'reflectivity'), []);
  assert.equal(Reflect.defineProperty(copy, 'opacity', {get() { return 0; }}), false);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial,
  T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
test(`queued ${Type.name} draws never evaluate unrelated application getters while draining`, async t => {
  const {renderer, scene, camera, device, material, mesh} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  let reads = 0;
  for (const key of ['applicationOnly', 'specularMap', 'gradientMap', 'roughnessMap', 'shininessNode', 'clearcoatNode'])
    if (!(key in material)) Object.defineProperty(material, key, {enumerable: true, get() { reads++; return 7; }});
  // r186 has already selected these inputs for this RenderObject. Neither
  // projecting it again nor draining an earlier draw may replay setup.
  for (const key of ['colorNode', 'positionNode', 'normalNode', 'outputNode', 'vertexColors', 'flatShading',
    'normalMapType', 'dithering', 'toneMapped', 'precision', 'shadowSide', 'geometryNode', 'alphaHash',
    'lights', 'fragmentNode', 'envNode'])
    Object.defineProperty(material, key, {get() { assert.fail('warm shader input ' + key); }});
  const phases = [];
  let dynamicChecks = 0;
  Object.defineProperty(material, 'isShadowPassMaterial', {get() {
    assert.ok(this === material);
    dynamicChecks++;
    return false;
  }});
  for (const key of ['transmissionNode', 'backdropNode']) Object.defineProperty(material, key, {
    enumerable: true, get() { assert.equal(this, material); phases.push(key); return null; },
  });
  // r186's observer returns early for a changed world matrix. The stationary
  // draw compares the public material once, in refreshUniforms order.
  const observed = [], maps = ['alphaMap', 'aoMap', 'bumpMap', 'displacementMap', 'emissiveMap', 'lightMap', 'map', 'normalMap'];
  if ('envMap' in material) maps.splice(maps.indexOf('lightMap'), 0, 'envMap');
  for (const key of maps) Object.defineProperty(material, key, {
    get() { assert.equal(this, material); observed.push(key); return null; },
  });
  mesh.position.x = .125;
  material.color.setRGB(.625, .5, .375);
  renderer.render(scene, camera);
  assert.deepEqual(observed, []);
  material.color.setRGB(.25, .75, .125);
  renderer.render(scene, camera);
  assert.deepEqual(observed, maps);
  material.color.setRGB(0, 0, 0);
  await drain(renderer);
  assert.deepEqual(phases, ['transmissionNode', 'backdropNode', 'transmissionNode', 'backdropNode']);
  assert.equal(dynamicChecks, 2);
  assert.deepEqual(observed, maps);
  assert.equal(reads, 0);
  const colors = [[.125, .375, .625], [.625, .5, .375], [.25, .75, .125]];
  if (Type === T.MeshStandardNodeMaterial || Type === T.MeshPhysicalNodeMaterial) {
    const packets = nativePackets(device);
    assert.equal(packets.length, colors.length);
    colors.forEach((color, i) => assert.ok(colorIn(packets[i], color)));
  } else assert.deepEqual(fixedPackets(device).map(({words}) => words.slice(16, 19)), colors);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial,
  T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
test(`retained ${Type.name} keeps shader inputs selected while updating the live draw`, async t => {
  const {renderer, scene, camera, device, material, mesh} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  let calls = 0;
  mesh.onBeforeRender = () => { calls++; };
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  const reads = [];
  for (const key of ['alphaTest', 'alphaHash', 'lights', 'fog', 'fragmentNode', 'mrtNode', 'envNode', 'envMap',
    'geometryNode', 'clipShadows', 'clipIntersection', 'clippingPlanes', 'contextNode', 'forceSinglePass',
    'combine', 'shininessNode', 'specularNode', 'metalnessNode', 'roughnessNode']) {
    const value = material[key];
    Object.defineProperty(material, key, {configurable: true, get() { reads.push(key); return value; }});
  }
  mesh.rotation.y += .1;
  material.color.setRGB(.625, .5, .375);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(calls, 2);
  const packets = nativePackets(device);
  assert.equal(packets.length, 2);
  assert.ok(colorIn(packets[1], [.625, .5, .375]));
  assert.deepEqual(reads, []);
});

test('fixed draws project material phases once even when only one list is enabled', async t => {
  const {renderer, scene, camera, device, material} = fixture(t, T.MeshLambertNodeMaterial);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  const reads = [];
  for (const key of ['transmissionNode', 'backdropNode']) Object.defineProperty(material, key, {
    enumerable: true, get() { assert.equal(this, material); reads.push(key); return null; },
  });
  Object.defineProperty(material, 'forceSinglePass', {get() { assert.fail('opaque draw visited forceSinglePass'); }});
  for (const opaque of [true, false]) {
    renderer.opaque = opaque;
    renderer.transparent = !opaque;
    renderer.render(scene, camera);
  }
  await drain(renderer);
  assert.deepEqual(reads, ['transmissionNode', 'backdropNode', 'transmissionNode', 'backdropNode']);
  assert.equal(fixedPackets(device).length, 2);
});

test('an active fixed cutoff is read on the public material and captured once per moving draw', async t => {
  const {renderer, scene, camera, material, mesh, device} = fixture(t, T.MeshLambertNodeMaterial);
  scene.add(new T.DirectionalLight());
  material.alphaTest = .375;
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  let cutoff, reads = 0;
  Object.defineProperty(material, 'alphaTest', {get() {
    assert.ok(this === material);
    reads++;
    return cutoff;
  }});
  for (cutoff of [.625, .3125]) {
    mesh.rotation.y += .1;
    renderer.render(scene, camera);
  }
  cutoff = .875;
  await drain(renderer);
  assert.equal(reads, 2);
  assert.deepEqual(fixedPackets(device).map(({words}) => words[20]), [.375, .625, .3125]);
});

for (const getter of [false, true])
test(`a change to one transparent pass retains the first front shader (getter ${getter})`, async t => {
  const {renderer, scene, camera, material, device} = fixture(t, T.MeshPhongNodeMaterial);
  scene.add(new T.DirectionalLight());
  Object.assign(material, {transparent: true, opacity: .5, side: T.DoubleSide, forceSinglePass: false});
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  let reads = 0;
  if (getter) Object.defineProperty(material, 'forceSinglePass', {get() { assert.ok(this === material); reads++; return true; }});
  else material.forceSinglePass = true;
  renderer.render(scene, camera);
  assert.equal(reads, getter ? 1 : 0);
  material.needsUpdate = true;
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(material.side, T.DoubleSide);
  assert.deepEqual(nativePackets(device).map(draw => draw.pipeline.fragment.module.code.includes('@builtin( front_facing )')),
    [false, true]);
});

test('an object callback chooses transparent sides before the pass selector is read', async t => {
  const {renderer, scene, camera, material, mesh, device} = fixture(t, T.MeshStandardNodeMaterial);
  scene.add(new T.DirectionalLight());
  Object.assign(material, {transparent: true, opacity: .5, side: T.DoubleSide, forceSinglePass: false});
  mesh.onBeforeRender = () => {};
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  const events = [];
  let single = false;
  mesh.onBeforeRender = () => { events.push('before'); single = !single; };
  mesh.onAfterRender = () => { events.push('after'); };
  Object.defineProperty(material, 'forceSinglePass', {get() {
    assert.ok(this === material);
    assert.equal(events.at(-1), 'before');
    events.push('select');
    return single;
  }});
  renderer.render(scene, camera);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(events, ['before', 'select', 'after', 'before', 'select', 'after']);
  assert.equal(nativePackets(device).length, 5);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial,
  T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
for (const [key, initial, changedReads, feature] of [
  ['alphaHash', false, 7, /getAlphaHashThreshold/],
  ['fog', true, 6, /\bexp\(/],
  ['lights', false, 8, /\bdirectDiffuse\b/],
])
test(`${Type.name} reads the ${key} getter only at the source key and shader boundaries`, async t => {
  const {renderer, scene, camera, material, mesh, device} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  if (key === 'fog') scene.fog = new T.FogExp2(0x102030, .125);
  if (key === 'lights') material.lights = initial;
  await renderer.init();
  const draw = () => { mesh.rotation.y += .1; renderer.render(scene, camera); };
  draw(); await drain(renderer);
  const error = new Error(`${key} selection`);
  let enabled = initial, throwing = true, reads = 0;
  Object.defineProperty(material, key, {configurable: true, get() {
    assert.equal(this, material);
    reads++;
    if (throwing) throw error;
    return enabled;
  }});
  draw();
  assert.equal(reads, 0);
  material.needsUpdate = true;
  assert.throws(draw, value => value === error);
  assert.equal(reads, 1);
  throwing = false; reads = 0;
  draw();
  assert.equal(reads, 2, 'customProgramCacheKey and getMaterialCacheKey');
  enabled = !initial;
  draw();
  assert.equal(reads, 2);
  material.needsUpdate = true; reads = 0;
  draw();
  assert.equal(reads, changedReads, 'r186 compares, replaces and builds the new shader');
  throwing = true;
  draw(); await drain(renderer);
  const draws = device.snapshots.flat().filter(draw => draw.streams.size);
  assert.deepEqual(draws.map(draw => feature.test(draw.pipeline.fragment.module.code)),
    [initial, initial, initial, initial, !initial, !initial]);
  assert.equal(reads, changedReads);
});

for (const Type of [T.MeshLambertNodeMaterial, T.MeshStandardNodeMaterial])
test(`${Type.name} selects the scene environment independently of the retained lights switch`, async t => {
  const {renderer, scene, camera, material} = fixture(t, Type);
  const environment = T.TSL.vec3(.04, .42, .2);
  let selections = 0, reads = 0;
  Object.defineProperty(scene, 'environmentNode', {configurable: true, get() { selections++; return environment; }});
  scene.add(new T.DirectionalLight());
  await renderer.init();
  const draw = () => {
    selections = reads = 0;
    renderer.render(scene, camera);
    return [selections, reads];
  };
  assert.deepEqual(draw(), [6, 0]);
  Object.defineProperty(material, 'lights', {configurable: true, get() { reads++; return false; }});
  assert.deepEqual(draw(), [3, 0], 'only NodeManager selects the scene input');
  material.needsUpdate = true;
  assert.deepEqual(draw(), [6, 7], 'a new builder selects the environment again');
  assert.deepEqual(draw(), [3, 0]);
  await drain(renderer);
});

test('a new scene fog rekeys a fixed Lambert draw even without a material version change', async t => {
  const {renderer, scene, camera, material, device} = fixture(t, T.MeshLambertNodeMaterial);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  const draw = () => renderer.render(scene, camera);
  draw();
  let reads = 0;
  Object.defineProperty(material, 'fog', {configurable: true, get() { reads++; return true; }});
  draw();
  assert.equal(reads, 0);
  scene.fog = new T.FogExp2(0x102030, .125);
  draw();
  assert.equal(reads, 7, 'compare the fixed key before building the replacement');
  scene.fog.density *= 2;
  draw(); await drain(renderer);
  assert.equal(reads, 7, 'a uniform edit keeps the selected fog shader');
  assert.equal(fixedPackets(device).length, 2);
  const native = nativePackets(device);
  assert.equal(native.length, 2);
  for (const draw of native) assert.match(draw.pipeline.fragment.module.code, /\bexp\(/);
});

for (const [key, next] of [['alphaHash', true], ['lights', false]])
test(`fixed Lambert changes ${key} only at a source shader boundary`, async t => {
  const {renderer, scene, camera, material, mesh, device} = fixture(t, T.MeshLambertNodeMaterial);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  material[key] = next;
  mesh.rotation.y += .1;
  renderer.render(scene, camera);
  scene.add(new T.Mesh(mesh.geometry, material));
  renderer.render(scene, camera);
  material.needsUpdate = true;
  renderer.render(scene, camera);
  await drain(renderer);
  const fixed = fixedPackets(device);
  assert.equal(fixed.length, 2);
  assert.equal(fixed[0].draw.pipeline, fixed[1].draw.pipeline);
  const shaders = nativePackets(device).map(draw => draw.pipeline.fragment.module.code);
  assert.equal(shaders.length, 4);
  assert.notEqual(shaders[0], shaders[1]);
  assert.deepEqual(shaders.slice(2), [shaders[1], shaders[1]]);
  assert.equal(material[key], next);
});

for (const Type of [T.MeshLambertNodeMaterial, T.MeshStandardNodeMaterial])
test(`${Type.name} observes wireframe range edits before selecting draw bounds`, async t => {
  const {renderer, scene, camera, device, material, mesh, geometry} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  renderer.render(scene, camera);
  await drain(renderer);
  let reads = 0, narrow = 4;
  Object.defineProperty(material, 'wireframe', {get() {
    assert.ok(this === material);
    if (++reads === narrow) geometry.setDrawRange(0, 3);
    return false;
  }});
  mesh.rotation.y += .1;
  renderer.render(scene, camera);
  await drain(renderer);
  const draws = device.snapshots.flat().filter(draw => draw.streams.size);
  assert.deepEqual(draws.map(draw => draw.args[0]), [6, 6, 3]);
  assert.equal(reads, 5);
  // The key comparison and pipeline refresh precede getDrawParameters.
  // The final index binding sees the edit too late to shrink this draw.
  geometry.setDrawRange(0, 6);
  reads = 0; narrow = 8;
  material.needsUpdate = true;
  mesh.rotation.y += .1;
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(device.snapshots.flat().filter(draw => draw.streams.size).at(-1).args[0], 6);
  assert.equal(reads, 8);
  assert.equal(geometry.drawRange.count, 3);
});

test('a fixed index binding can edit the next use of the same geometry', async t => {
  const {renderer, scene, camera, device, material, mesh, geometry} = fixture(t, T.MeshLambertNodeMaterial);
  const other = new T.MeshLambertNodeMaterial();
  t.after(() => other.dispose());
  scene.add(new T.Mesh(geometry, other), new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  renderer.render(scene, camera);
  await drain(renderer);
  let reads = 0;
  Object.defineProperty(material, 'wireframe', {get() {
    if (++reads === 4) geometry.setDrawRange(0, 3);
    if (reads === 5) geometry.setDrawRange(3, 3);
    return false;
  }});
  mesh.rotation.y += .1;
  renderer.render(scene, camera);
  await drain(renderer);
  const draws = device.snapshots.flat().filter(draw => draw.streams.size).slice(-2);
  assert.deepEqual(draws.map(draw => [draw.args[2], draw.args[0]]), [[0, 3], [3, 3]]);
  assert.equal(reads, 5);
});

test('wireframe range selection runs on bundle recording and skips replay', async t => {
  const {renderer, scene, camera, device, material, mesh, geometry} = fixture(t, T.MeshStandardNodeMaterial);
  const group = new T.BundleGroup();
  scene.add(group); group.add(mesh); scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  let reads = 0;
  Object.defineProperty(material, 'wireframe', {get() {
    if (++reads === 5) geometry.setDrawRange(0, 3);
    return false;
  }});
  renderer.render(scene, camera);
  assert.equal(reads, 0);
  group.needsUpdate = true;
  mesh.rotation.y += .1;
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(device.snapshots.flat().filter(draw => draw.streams.size).at(-1).args[0], 3);
  assert.equal(reads, 6);
});

for (const Type of [T.MeshLambertNodeMaterial, T.MeshStandardNodeMaterial])
test(`${Type.name} accepts a live wireframe getter across key and topology changes`, async t => {
  const {renderer, scene, camera, device, material} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  const error = new Error('application wireframe getter');
  let wireframe = false, queued = false, throwing = false;
  Object.defineProperty(material, 'wireframe', {get() {
    assert.ok(this === material && !queued, 'wireframe must be read on the public material during render');
    if (throwing) throw error;
    return wireframe;
  }});
  // Exercise both unmarked directions before the first material rekey.
  const changes = [[true, false], [false, false], [false, true], [true, false], [false, true], [true, false], [true, true]];
  for (const [wire, update] of changes) {
    wireframe = wire;
    if (update) material.needsUpdate = true;
    renderer.render(scene, camera);
  }
  queued = true;
  await drain(renderer);
  const draws = device.snapshots.flat().filter(draw => draw.streams.size);
  assert.deepEqual(draws.map(draw => [draw.pipeline.primitive.topology, draw.args[0]]),
    [false, ...changes.map(([wire]) => wire)].map(wire => wire ? ['line-list', 12] : ['triangle-list', 6]));
  queued = false;
  throwing = true;
  assert.throws(() => renderer.render(scene, camera), reason => reason === error);
  throwing = false;
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(device.snapshots.flat().filter(draw => draw.streams.size).length, changes.length + 2);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial])
test(`fixed ${Type.name} keeps flat shading and normal input together until rekey`, async t => {
  const {renderer, scene, camera, material, mesh, device} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  for (const [flat, rekey] of [[false, false], [true, false], [true, true], [false, false], [false, true]]) {
    material.flatShading = flat;
    if (rekey) material.needsUpdate = true;
    mesh.rotation.y += .1;
    renderer.render(scene, camera);
  }
  await drain(renderer);
  const draws = fixedPackets(device).map(({draw}) => draw);
  const ordered = nativePackets(device);
  assert.deepEqual(draws.map(draw => draw.pipeline.fragment.module.code.includes('let flat_normal')), [false, false]);
  assert.deepEqual(ordered.map(draw => draw.pipeline.fragment.module.code.includes('normalFlat')), [true, true, false]);
  assert.deepEqual([...draws, ...ordered].map(draw => draw.pipeline.vertex.buffers.length), [2, 2, 1, 1, 2]);
});

test('an unmarked flat shading edit applies only to a new mesh sharing the material', async t => {
  const {renderer, scene, camera, material, geometry, device} = fixture(t, T.MeshPhongNodeMaterial);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  renderer.render(scene, camera);
  material.flatShading = true;
  scene.add(new T.Mesh(geometry, material));
  renderer.render(scene, camera);
  material.needsUpdate = true;
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(fixedPackets(device).length, 1);
  const ordered = nativePackets(device);
  assert.deepEqual(ordered.map(draw => draw.pipeline.fragment.module.code.includes('normalFlat')), [false, true, true, true]);
  // A pass can still have the previous mesh's vertex buffer bound at an
  // unused slot. Only the pipeline layout determines which inputs it reads.
  assert.deepEqual(ordered.map(draw => draw.pipeline.vertex.buffers.length), [2, 1, 1, 1]);
  for (const draw of ordered) draw.pipeline.vertex.buffers.forEach((_, slot) => assert.ok(draw.streams.has(slot)));
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshToonMaterial])
test(`directional ${Type.name} keeps grouped normals until the changed ramp reaches the GPU`, async t => {
  const {renderer, scene, camera, material, geometry, mesh, device} = fixture(t, Type);
  scene.add(new T.DirectionalLight(), new T.Mesh(geometry, material));
  const normal = geometry.attributes.normal;
  await renderer.init();
  renderer.render(scene, camera);
  mesh.rotation.y += .1;
  normal.setXYZ(1, .6, 0, .8);
  renderer.render(scene, camera);
  normal.addUpdateRange(3, 3);
  normal.needsUpdate = true;
  renderer.render(scene, camera);
  await drain(renderer);
  const fixed = fixedPackets(device);
  assert.equal(fixed.length, 4);
  assert.equal(fixed[0].draw, fixed[1].draw);
  assert.equal(fixed[2].draw, fixed[3].draw);
  const ordered = nativePackets(device);
  assert.equal(ordered.length, 2);
  for (const draw of ordered) {
    assert.match(draw.pipeline.fragment.module.code, /fwidth/);
    const bytes = draw.contents.get(draw.streams.get(0));
    assert.deepEqual([...new Float32Array(bytes.buffer, bytes.byteOffset + 12, 3)], [Math.fround(.6), 0, Math.fround(.8)]);
  }
  assert.deepEqual(normal.updateRanges, []);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshStandardNodeMaterial])
for (const ordered of [false, true])
test(`${Type.name} rechecks a shader flag on version changes (ordered ${ordered})`, async t => {
  const {renderer, scene, camera, material, mesh, geometry, device} = fixture(t, Type);
  geometry.setAttribute('color', new T.Float32BufferAttribute(new Float32Array(12).fill(.5), 3));
  scene.add(new T.DirectionalLight());
  let before = false, reads = 0, enabled = false, throwing = true;
  if (ordered) mesh.onBeforeRender = () => { before = true; };
  await renderer.init();
  const draw = () => { before = false; mesh.rotation.y += .1; renderer.render(scene, camera); };
  draw();
  await drain(renderer);
  const error = new Error('source shader getter');
  const side = material.shadowSide;
  let sideReads = 0;
  Object.defineProperty(material, 'shadowSide', {configurable: true, get() {
    assert.ok(this === material, 'private setup must not replay a public accessor');
    sideReads++;
    return side;
  }});
  Object.defineProperty(material, 'vertexColors', {configurable: true, get() {
    assert.equal(this, material);
    if (ordered) assert.ok(before);
    reads++;
    if (throwing) throw error;
    return enabled;
  }});
  material.needsUpdate = true;
  assert.throws(draw, value => value === error);
  assert.equal(reads, 1);
  throwing = false;
  draw();
  assert.equal(reads, 3, 'one comparison visits the material in both source key functions');
  enabled = true;
  draw();
  await drain(renderer);
  assert.equal(reads, 3, 'an unmarked edit keeps the selected vertex layout');
  assert.equal(sideReads, 2);
  material.needsUpdate = true;
  draw();
  const rebuilt = reads;
  draw();
  await drain(renderer);
  assert.equal(reads, rebuilt);
  const draws = [...fixedPackets(device).map(packet => packet.draw), ...nativePackets(device)];
  assert.deepEqual(draws.map(draw => draw.pipeline.vertex.buffers.length), [2, 2, 2, 3, 3]);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
for (const ordered of [false, true])
test(`${Type.name} rechecks an inactive map on version change (ordered ${ordered})`, async t => {
  const {renderer, scene, camera, material, mesh, device} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  let before = false;
  if (ordered) mesh.onBeforeRender = () => { before = true; };
  await renderer.init();
  const draw = () => { before = false; mesh.position.x += .0125; renderer.render(scene, camera); };
  draw();
  await drain(renderer);
  let reads = 0, throwing = true, map = null;
  const error = new Error('source map getter');
  Object.defineProperty(material, 'map', {configurable: true, get() {
    assert.equal(this, material);
    if (ordered) assert.ok(before, 'projection must not run the getter before onBeforeRender');
    reads++;
    if (throwing) throw error;
    return map;
  }});
  material.needsUpdate = true;
  assert.throws(draw, value => value === error);
  assert.equal(reads, 1);
  throwing = false;
  draw();
  // NodeMaterial.customProgramCacheKey and RenderObject.getMaterialCacheKey
  // each visit the map on the original material. The next draw stays warm.
  assert.equal(reads, 3);
  draw();
  await drain(renderer);
  assert.equal(reads, 3);
  const initialFixed = !ordered && Type === T.MeshToonNodeMaterial;
  assert.equal(fixedPackets(device).length, initialFixed ? 1 : 0);
  assert.equal(nativePackets(device).length, initialFixed ? 2 : 3);

  const uploads = new Map();
  device.queue.writeTexture = ({texture}, data) => uploads.set(texture, data[0]);
  const image = red => {
    const texture = new T.DataTexture(new Uint8Array([red, 55, 55, 255]), 1, 1);
    texture.needsUpdate = true;
    t.after(() => texture.dispose());
    return texture;
  };
  map = image(192);
  material.needsUpdate = true;
  draw();
  const activated = reads;
  map = image(64);
  draw();
  assert.equal(reads, activated + 1, 'NodeFrame alone reads the replacement image');
  map = null;
  material.needsUpdate = true;
  draw();
  const removed = reads;
  draw();
  await drain(renderer);
  assert.equal(reads, removed, 'neither the warm shader nor the queue can read a removed binding');
  const maps = nativePackets(device).slice(-4).map(draw =>
    [...draw.groups.values()].flatMap(({group}) => group.entries.map(({resource}) =>
      uploads.get(resource.texture))).filter(value => value !== undefined));
  assert.deepEqual(maps, [[192], [64], [], []]);
});

for (const Type of [T.MeshToonNodeMaterial, T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial])
test(`a fresh ${Type.name} user cannot change a prior fixed draw's shader`, async t => {
  const {renderer, scene, camera, geometry, device, material} = fixture(t, Type);
  scene.add(new T.DirectionalLight());
  await renderer.init();
  const frame = async () => { renderer.render(scene, camera); await drain(renderer); };
  await frame();
  assert.equal(fixedPackets(device).length, 1);

  // Adding a user moves both meshes to ordered node submission. Only the
  // new RenderObject constructs its shader with this unmarked assignment.
  material.colorNode = T.TSL.color(0x2222ff);
  scene.add(new T.Mesh(geometry, material));
  await frame();
  material.color.setRGB(.75, .5, .25);
  await frame();
  material.needsUpdate = true;
  await frame();
  const draws = nativePackets(device);
  assert.equal(draws.length, 6);
  assert.ok(colorIn(draws[0], [.125, .375, .625]));
  assert.ok(colorIn(draws[2], [.75, .5, .25]));
  const shaders = draws.map(draw => draw.pipeline.fragment.module.code);
  assert.notEqual(shaders[0], shaders[1]);
  assert.equal(shaders[2], shaders[0]);
  assert.deepEqual(shaders.slice(3), Array(3).fill(shaders[1]));
});

test('a rendered material getter cannot execute in the fixed queue', async t => {
  const {renderer, scene, camera, device, material} = fixture(t, T.MeshToonNodeMaterial);
  await renderer.init();
  let reads = 0;
  Object.defineProperty(material, 'opacity', {enumerable: true, get() { reads++; return .5; }});
  await assert.rejects(async () => {
    renderer.render(scene, camera);
    await drain(renderer);
  }, {code: 'THREE_MATERIAL_SNAPSHOT_HOOK'});
  assert.equal(reads, 0);
  assert.equal(fixedPackets(device).length, 0);
});

test('sealed source materials still check accessors and probe later symbol descriptors', async t => {
  for (const Type of [T.MeshBasicMaterial, T.MeshPhysicalMaterial]) {
    const {device, scene, mesh, material} = fixture(t, Type);
    const meta = Symbol('metadata');
    let probes = 0;
    if (Type === T.MeshPhysicalMaterial) material.isMeshPhysicalMaterial = false;
    else Object.defineProperty(material, 'hidden', {get() { assert.fail('accessor invoked'); }});
    material[meta] = 1;
    mesh.material = new Proxy(Object.seal(material), {
      getOwnPropertyDescriptor(target, key) {
        if (key === meta) probes++;
        return Reflect.getOwnPropertyDescriptor(target, key);
      },
    });
    await assert.rejects(createGpuThreeScene(device, scene, {three: T}), {code: 'THREE_SCENE_HOOK'});
    assert.ok(probes > 0);
    assert.equal(device.writes.length, 0);
  }
});

test('native preparation cannot revisit the environment accessor after render returns', async t => {
  const f = fixture(t);
  await f.renderer.init();
  let rendering = false, reads = 0;
  Object.defineProperty(f.scene, 'environment', {configurable: true, get() {
    assert.ok(rendering, 'environment read outside the accepted render');
    reads++;
    return null;
  }});
  for (const draws of [2, 1]) {
    for (let i = 0; i < draws; i++) {
      rendering = true;
      reads = 0;
      f.renderer.render(f.scene, f.camera);
      rendering = false;
      assert.ok(reads > 0);
    }
    await drain(f.renderer);
  }
  assert.equal(fixedPackets(f.device).length, 3);
});

for (const Material of [T.MeshStandardMaterial, T.MeshStandardNodeMaterial])
test(`${Material.name} skips inactive scene environment selectors across lighting switches`, async t => {
  const {renderer, material, scene, camera} = fixture(t, Material);
  if (material.isNodeMaterial) material.colorNode = T.TSL.color(0xff0000);
  await renderer.init();
  const reads = new Set();
  for (const name of ['environment', 'environmentNode']) {
    Object.defineProperty(scene, name, {configurable: true, get() {
      assert.ok(renderer.lighting.enabled, `inactive ${name} read`);
      reads.add(name);
      return null;
    }});
  }
  for (const enabled of [false, true, false]) {
    reads.clear();
    renderer.lighting.enabled = enabled;
    renderer.render(scene, camera);
    await drain(renderer);
    assert.equal(reads.size, enabled ? 2 : 0);
  }
  assert.equal(renderer.info.f3d.presentedRenders, 3);
});

for (const authored of [false, true])
test(`native shader validation does not replay scene environment accessors per internal check (authored=${authored})`, async t => {
  const {renderer, material, geometry, scene, camera} = fixture(t, T.MeshStandardNodeMaterial);
  material.colorNode = T.TSL.color(0xff0000);
  for (let i = 0; i < 2; i++) {
    const other = new T.MeshStandardNodeMaterial();
    other.colorNode = T.TSL.color(0x00ff00);
    scene.add(new T.Mesh(geometry, other));
    t.after(() => other.dispose());
  }
  await renderer.init();
  const manager = new NodeManager(renderer), expected = [], actual = [];
  const reference = {}, graph = authored ? T.TSL.uniform(new T.Color(.25, .5, .75)) : null;
  for (const field of ['environment', 'environmentNode']) {
    const value = field === 'environmentNode' ? graph : null;
    Object.defineProperty(reference, field, {get() { expected.push(field); return value; }});
    Object.defineProperty(scene, field, {configurable: true, get() {
      actual.push(field);
      assert.ok(actual.length <= expected.length, 'unrequested environment lookup');
      return value;
    }});
  }
  for (const [enabled, cold] of [[true, true], [true, false], [false, false], [true, true]]) {
    renderer.lighting.enabled = enabled;
    expected.length = actual.length = 0;
    manager.getEnvironmentNode(reference); // NodeManager.getCacheKey
    if (cold) scene.children.forEach(() => manager.getEnvironmentNode(reference)); // new builders
    renderer.render(scene, camera);
    await drain(renderer);
    assert.deepEqual(actual, expected);
  }
});

test('warm native material lookups share the scene selection until the next render', async t => {
  const {renderer, material, geometry, scene, camera, device} = fixture(t, T.MeshStandardNodeMaterial);
  material.colorNode = T.TSL.color(0xff0000);
  scene.add(new T.Mesh(geometry, material), new T.Mesh(geometry, material));
  await renderer.init();
  renderer.render(scene, camera);
  await drain(renderer);
  let reads = 0;
  Object.defineProperty(scene, 'environmentNode', {configurable: true, get() {
    assert.equal(++reads, 1, 'a warm scene selector cannot be replayed per material lookup');
    return null;
  }});
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(reads, 1);
  const next = T.TSL.uniform(new T.Color(.25, .5, .75)).setName('replacementEnvironment');
  Object.defineProperty(scene, 'environmentNode', {value: next, configurable: true});
  renderer.render(scene, camera);
  await drain(renderer);
  const draws = device.snapshots.flat().filter(draw => draw.pipeline.fragment?.module.code.includes('replacementEnvironment'));
  assert.equal(draws.length, 3);
});

test('fixed draws preserve manually authored matrixWorld values without updating source caches at submission', async t => {
  const f = fixture(t); f.mesh.matrixAutoUpdate = false; f.mesh.matrixWorldAutoUpdate = false;
  f.mesh.matrixWorld.makeTranslation(.75, 0, 0);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const expected = clip(f.camera, f.mesh.matrixWorld);
  f.mesh.matrixWorld.makeTranslation(12, 0, 0);
  f.mesh.modelViewMatrix.elements.fill(7); f.mesh.normalMatrix.elements.fill(9);
  await drain(f.renderer);
  assert.deepEqual(fixedPackets(f.device)[0].words.slice(0, 16), expected);
  assert.deepEqual(f.mesh.modelViewMatrix.elements, Array(16).fill(7));
  assert.deepEqual(f.mesh.normalMatrix.elements, Array(9).fill(9));
  assert.equal(f.mesh.matrixWorld.elements[12], 12);
});

for (const change of ['remove', 'add']) test(`accepted fixed scene membership survives a later ${change}`, async t => {
  const f = fixture(t), added = new T.Mesh(new T.PlaneGeometry(), new T.ShaderMaterial());
  t.after(() => { added.geometry.dispose(); added.material.dispose(); });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  if (change === 'remove') f.scene.remove(f.mesh); else f.scene.add(added);
  await drain(f.renderer);
  assert.equal(fixedPackets(f.device).length, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued fixed scenes preserve each hierarchy, material and transform across replacement', async t => {
  const f = fixture(t), secondMaterial = new T.MeshBasicMaterial({color: new T.Color(.75, .5, .25)});
  const replacement = new T.Mesh(f.geometry, secondMaterial); replacement.position.x = .5;
  t.after(() => secondMaterial.dispose());
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.scene.remove(f.mesh); f.scene.add(replacement); f.renderer.render(f.scene, f.camera);
  f.scene.clear();
  await drain(f.renderer);
  const packets = fixedPackets(f.device); assert.equal(packets.length, 2);
  assert.deepEqual(packets.map(({words}) => words.slice(16, 19)), [[.125, .375, .625], [.75, .5, .25]]);
  assert.deepEqual(packets.map(({words}) => words[12]), [0, Math.fround(.5 * f.camera.projectionMatrix.elements[0])]);
});

test('hidden siblings preserve synchronous fixed counters and queued layer choices', async t => {
  const {mesh, geometry, material, renderer, scene, camera, device} = fixture(t);
  const other = new T.Mesh(geometry, material);
  other.position.x = .5; other.visible = false; scene.add(other);
  await renderer.init();
  renderer.info.autoReset = false;
  const counts = () => [renderer.info.render.drawCalls, renderer.info.render.triangles];
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [1, 2]);
  mesh.visible = false; mesh.layers.disableAll(); other.visible = true;
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [2, 4]);
  other.layers.disableAll();
  await drain(renderer);
  assert.deepEqual(fixedPackets(device).map(({words}) => words[12]),
    [0, Math.fround(camera.projectionMatrix.elements[0] * .5)]);
  assert.deepEqual(counts(), [2, 4]);
});

test('fixed scene traversal retains parent layers, group order and per-object render order', async t => {
  const f = fixture(t), secondMaterial = new T.MeshBasicMaterial({color: new T.Color(.75, .5, .25), transparent: true});
  const second = new T.Mesh(f.geometry, secondMaterial), a = new T.Group(), b = new T.Group();
  f.material.transparent = true; a.add(f.mesh); b.add(second); f.scene.add(a, b);
  a.renderOrder = 1; b.renderOrder = 2; f.mesh.renderOrder = 20; second.renderOrder = 10;
  t.after(() => secondMaterial.dispose());
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  a.renderOrder = 2; b.renderOrder = 1; second.layers.disableAll();
  f.renderer.render(f.scene, f.camera);
  a.layers.disableAll(); b.layers.disableAll(); f.mesh.layers.disableAll();
  await drain(f.renderer);
  assert.deepEqual(fixedPackets(f.device).map(({words}) => words.slice(16, 19)),
    [[.125, .375, .625], [.75, .5, .25], [.125, .375, .625]]);
});

test('queued fixed draws retain the native lighting switch for ambient and punctual lights', async t => {
  const {renderer, scene, camera, device} = fixture(t, T.MeshStandardMaterial);
  const ambient = new T.AmbientLight(new T.Color(.25, .5, .75), 2);
  scene.add(ambient, new T.PointLight(), new T.DirectionalLight());
  await renderer.init();
  for (const enabled of [false, true, false]) {
    renderer.lighting.enabled = enabled;
    renderer.render(scene, camera);
  }
  renderer.lighting.enabled = true;
  ambient.intensity = 4;
  await drain(renderer);
  const lights = fixedPackets(device).map(({draw}) => lightWords(draw));
  assert.deepEqual(lights.map(words => words[4]), [0, 3, 0]);
  assert.deepEqual(lights[1].slice(12, 15), [.5, 1, 1.5]);
});

test('accepted fixed lighting keeps point radiance, world position and attenuation after edits and removal', async t => {
  const f = fixture(t, T.MeshPhongMaterial), light = new T.PointLight(new T.Color(.25, .5, .75), 2, 12, 1);
  light.position.set(1, 2, 3); f.scene.add(light);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  light.position.set(5, 6, 7); light.updateMatrixWorld(); light.color.setRGB(.75, .25, .5);
  light.intensity = 4; light.distance = 20; light.decay = 2; f.scene.remove(light);
  await drain(f.renderer);
  const packets = fixedPackets(f.device); assert.equal(packets.length, 1);
  const words = lightWords(packets[0].draw);
  assert.equal(words[4], 1); assert.deepEqual(words.slice(8, 11), [1, 2, 3]);
  assert.deepEqual(words.slice(12, 15), [.5, 1, 1.5]); assert.equal(words[19], 12); assert.equal(words[22], 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const Material of [T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial])
for (const mixed of [false, true])
test(`${Material.name} keeps the original directional light when a node material ${mixed ? 'joins' : 'replaces'} a fixed draw`, async t => {
  const {renderer, device, scene, mesh, camera} = fixture(t, Material);
  const light = new T.DirectionalLight(new T.Color(.25, .5, .75));
  const fresh = new T.DirectionalLight(), standard = new T.MeshStandardNodeMaterial();
  t.after(() => standard.dispose());
  const tint = T.TSL.uniform(new T.Color(.625, .375, .125)).setGroup(T.TSL.renderGroup);
  let updates = 0;
  tint.onRenderUpdate(() => { updates++; return tint.value; });
  const draw = async () => {
    renderer._nodes.nodeFrame.update();
    renderer.render(scene, camera);
    await drain(renderer);
  };
  scene.add(light);
  await renderer.init();
  await draw();
  light.colorNode = tint;
  light.intensity = 2;
  await draw();
  if (mixed) {
    mesh.material.needsUpdate = true;
    scene.add(new T.Mesh(mesh.geometry, standard));
  } else mesh.material = standard;
  await draw();
  assert.equal(updates, 0);
  assert.equal(fixedPackets(device).length, 2);
  const initial = nativePackets(device);
  assert.equal(initial.length, mixed ? 2 : 1);
  assert.ok(initial.every(packet => colorIn(packet, [.5, 1, 1.5])));

  fresh.colorNode = tint;
  scene.remove(light);
  scene.add(fresh);
  if (mixed) mesh.material.needsUpdate = true;
  await draw();
  assert.equal(updates, 1);
  const changed = nativePackets(device).slice(initial.length);
  assert.equal(changed.length, initial.length);
  assert.ok(changed.every(packet => colorIn(packet, [.625, .375, .125])));
});

test('fixed directional lights retain target matrices even when the target is outside the accepted tree', async t => {
  const f = fixture(t, T.MeshPhongMaterial), light = new T.DirectionalLight();
  light.position.set(0, 0, 3); light.target.position.set(0, 0, -2); light.target.updateMatrixWorld();
  f.scene.add(light);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  light.target.position.set(3, 0, 3); light.target.updateMatrixWorld();
  light.color.setRGB(0, 0, 0);
  await drain(f.renderer);
  const words = lightWords(fixedPackets(f.device)[0].draw);
  assert.deepEqual(words.slice(8, 11), [0, 0, -1]); assert.deepEqual(words.slice(12, 15), [1, 1, 1]);
});

test('fixed sprites retain their world transform, center, material rotation and repeated count', async t => {
  const f = fixture(t), material = new T.SpriteMaterial({color: new T.Color(.25, .5, .75)}), sprite = new T.Sprite(material);
  f.scene.remove(f.mesh); f.scene.add(sprite); sprite.count = 2; sprite.position.x = .5;
  sprite.scale.set(2, 3, 1); sprite.center.set(.25, .75); material.rotation = .25;
  t.after(() => material.dispose());
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const expected = clip(f.camera, new T.Matrix4().fromArray(threeSpriteWorldMatrix(T, sprite, material, f.camera)));
  sprite.position.x = 8; sprite.scale.set(4, 1, 1); sprite.updateMatrixWorld(); sprite.center.set(1, 0);
  material.rotation = 2; sprite.count = 0;
  await drain(f.renderer);
  const packets = fixedPackets(f.device); assert.equal(packets.length, 2);
  assert.deepEqual(packets.map(({words}) => words.slice(0, 16)), [expected, expected]);
});

test('fixed ArrayCamera views use accepted matrices and child layer selections', async t => {
  const f = fixture(t), left = new T.PerspectiveCamera(50, 1, .1, 100), right = left.clone();
  left.position.set(-.5, 0, 4); right.position.set(.5, 0, 4); right.layers.set(1);
  left.viewport = new T.Vector4(0, 0, 32, 64); right.viewport = new T.Vector4(32, 0, 32, 64);
  const camera = new T.ArrayCamera([left, right]); camera.layers.enable(1); f.mesh.layers.enable(1);
  f.mesh.position.x = .25;
  await f.renderer.init(); f.renderer.render(f.scene, camera);
  const expected = [left, right].map(view => clip(view, f.mesh.matrixWorld));
  f.mesh.layers.disableAll(); f.mesh.position.x = 9; f.mesh.updateMatrixWorld();
  right.layers.disableAll(); left.position.x = 9; left.updateMatrixWorld();
  await drain(f.renderer);
  assert.deepEqual(fixedPackets(f.device).map(({words}) => words.slice(0, 16)), expected);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function addNativeMesh(t, f, node = T.TSL.vec3(.25, .5, .75), parent = f.scene) {
  const material = new T.MeshBasicNodeMaterial(), geometry = new T.PlaneGeometry();
  material.colorNode = node;
  const mesh = new T.Mesh(geometry, material); mesh.frustumCulled = false; parent.add(mesh);
  t.after(() => { geometry.dispose(); material.dispose(); });
  return mesh;
}
const nativePackets = device => device.snapshots.flat().filter(draw => draw.streams.size && draw.pipeline.vertex.entryPoint === 'main');
function uniformBlocks(draw) {
  const blocks = [];
  for (const {group, offsets} of draw.groups.values()) {
    const layout = group.layout.entries.filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding);
    for (const [index, entry] of layout.entries()) {
      const resource = group.entries.find(value => value.binding === entry.binding).resource, bytes = draw.contents.get(resource.buffer);
      const offset = (resource.offset ?? 0) + (offsets[index] ?? 0);
      blocks.push([...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)]);
    }
  }
  return blocks;
}
const colorIn = (draw, color) => uniformBlocks(draw).some(words =>
  words.some((_, i) => color.every((value, j) => words[i + j] === value)));
const worldX = draw => uniformBlocks(draw).find(words => words.length === 20)[16];
const vertex = draw => {
  const bytes = draw.contents.get(draw.streams.get(0));
  return [...new Float32Array(bytes.buffer, bytes.byteOffset, 3)];
};

function ordinaryShadowFixture(t, Light = T.DirectionalLight, Material = T.MeshPhongMaterial) {
  const f = fixture(t, Material), light = new Light(), geometry = new T.PlaneGeometry();
  const material = new T.MeshBasicMaterial(), caster = new T.Mesh(geometry, material);
  f.renderer.shadowMap.enabled = true; f.renderer.shadowMap.type = T.PCFShadowMap;
  f.mesh.receiveShadow = true; caster.castShadow = true; caster.position.x = 3;
  light.castShadow = true; light.position.set(0, 0, 8); light.shadow.mapSize.set(16, 16);
  light.shadow.camera.near = .1; light.shadow.camera.far = 20; light.shadow.camera.updateProjectionMatrix();
  f.scene.add(caster, light, light.target);
  t.after(() => { geometry.dispose(); material.dispose(); });
  return {...f, light, caster};
}
const canvasNativePackets = device => nativePackets(device).filter(draw =>
  draw.pipeline.fragment.targets.some(target => target?.format === 'bgra8unorm'));
const shadowNativePackets = device => nativePackets(device).filter(draw =>
  !draw.pipeline.fragment.targets.some(target => target?.format === 'bgra8unorm'));
function nativePosition(draw) {
  const location = Number(draw.pipeline.vertex.module.code.match(/@location\(\s*(\d+)\s*\)\s+position\s*:/)[1]);
  const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === location));
  const attribute = draw.pipeline.vertex.buffers[slot].attributes.find(value => value.shaderLocation === location);
  const bytes = draw.contents.get(draw.streams.get(slot));
  return [...new Float32Array(bytes.buffer, bytes.byteOffset + attribute.offset, 3)];
}

test('ordinary shadow admission leaves inert material userData descriptor and prototype traps untouched', async t => {
  const f = ordinaryShadowFixture(t), events = [];
  f.material.userData = new Proxy({}, {
    getOwnPropertyDescriptor(target, key) { events.push(['descriptor', key]); return Reflect.getOwnPropertyDescriptor(target, key); },
    getPrototypeOf(target) { events.push(['prototype']); return Reflect.getPrototypeOf(target); },
  });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(events, []); assert.equal(canvasNativePackets(f.device).length, 1);
});

test('a refused ordinary shadow scene does not construct an extra source light witness', async t => {
  const f = ordinaryShadowFixture(t, T.SpotLight); f.material.onBeforeCompile = () => {};
  f.scene.clear(); f.scene.add(f.light, f.light.target, f.caster, f.mesh);
  const source = T.Color.prototype.set; let calls = 0;
  T.Color.prototype.set = function(...args) { calls++; return source.apply(this, args); };
  t.after(() => { T.Color.prototype.set = source; });
  await f.renderer.init();
  const captured = f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
    overrideMaterial: null, captureCameras: true, renderId: 1});
  assert.equal(captured.draws.length, 0); assert.equal(calls, 0);
});

test('ordinary shadow admission classifies one r186 environment selection per capture', async t => {
  const f = ordinaryShadowFixture(t);
  await f.renderer.init();
  const manager = new NodeManager(f.renderer);
  const cubeUV = new T.Texture(); cubeUV.mapping = T.CubeUVReflectionMapping;
  const pmrem = new T.Texture(); pmrem.isPMREMTexture = true;
  const cube = new T.CubeTexture();
  t.after(() => { cubeUV.dispose(); pmrem.dispose(); cube.dispose(); });
  const selections = [null, cubeUV, null, pmrem, cube, null];
  let reads = 0, referenceReads = 0;
  const reference = {get environment() { return selections[referenceReads++]; }};
  Object.defineProperty(f.scene, 'environment', {configurable: true, get() { return selections[reads++]; }});
  for (let i = 0; i < selections.length; i++) {
    const expected = manager.getEnvironmentNode(reference);
    const captured = f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
      overrideMaterial: null, captureCameras: true, renderId: i + 1});
    assert.equal(captured.draws.length, 0);
    assert.equal(captured.sceneEnvironmentNode, expected !== null, 'do not mix multiple accessor results');
    assert.equal(reads, referenceReads);
  }
});

// Counts were compared with the unchanged capture module from before this
// feature. Admission must not add observations to the retained fixed route.
for (const [owner, key, expectedReads] of [['scene', 'background', 1], ['geometry', 'morphAttributes', 2],
  ['light', 'map', 0], ['shadow', 'map', 0], ['camera', 'reversedDepth', 1], ['mesh', 'receiveShadow', 0]])
test(`ordinary shadow admission preserves the old-route ${owner}.${key} getter observations`, async t => {
  const f = ordinaryShadowFixture(t), object = owner === 'shadow' ? f.light.shadow : f[owner];
  const value = object[key]; let reads = 0;
  Object.defineProperty(object, key, {configurable: true, get() { reads++; return value; }});
  await f.renderer.init();
  const captured = f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
    overrideMaterial: null, captureCameras: true, renderId: 1});
  assert.equal(captured.draws.length, 0); assert.equal(reads, expectedReads);
});

for (const [owner, expectedCalls] of [['camera', 21], ['mesh', 4]]) test(`ordinary shadow admission preserves ${owner} layer-mask coercion count`, async t => {
  const f = ordinaryShadowFixture(t), mask = f[owner].layers.mask; let calls = 0;
  f[owner].layers.mask = {valueOf() { calls++; return mask; }};
  await f.renderer.init();
  const captured = f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
    overrideMaterial: null, captureCameras: true, renderId: 1});
  assert.equal(captured.draws.length, 0); assert.equal(calls, expectedCalls);
});

for (const [Light, Material, shadowType] of [[T.DirectionalLight, T.MeshPhongMaterial, T.BasicShadowMap],
  [T.SpotLight, T.MeshStandardMaterial, T.PCFShadowMap]])
test(`ordinary ${Light.name} shadows capture queued receivers and off-camera casters from their first upload`, async t => {
  const f = ordinaryShadowFixture(t, Light, Material), position = f.geometry.attributes.position;
  f.renderer.shadowMap.type = shadowType;
  await f.renderer.init();
  for (const [x, color] of [[.125, [.125, .375, .625]], [.625, [.75, .5, .25]]]) {
    f.mesh.position.x = x; f.caster.position.x = 3 + x;
    position.setX(0, x); position.needsUpdate = true; f.material.color.setRGB(...color);
    f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  }
  f.mesh.position.x = 9; f.caster.position.x = 9; f.scene.updateMatrixWorld();
  f.material.color.setRGB(1, 0, 0); position.setX(0, 99); f.scene.clear();
  await drain(f.renderer);
  const color = canvasNativePackets(f.device), shadow = shadowNativePackets(f.device);
  assert.equal(color.length, 2, 'the caster remains outside the accepted main-camera frustum');
  assert.equal(shadow.length, 2, 'each accepted shadow pass retains the off-camera caster');
  for (const [i, x] of [.125, .625].entries()) {
    assert.ok(colorIn(color[i], new T.Matrix4().makeTranslation(x, 0, 0).elements), 'accepted receiver world matrix');
    assert.ok(colorIn(shadow[i], new T.Matrix4().makeTranslation(3 + x, 0, 0).elements), 'accepted caster world matrix');
  }
  assert.deepEqual(color.map(draw => nativePosition(draw)[0]), [.125, .625]);
  assert.ok(colorIn(color[0], [.125, .375, .625])); assert.ok(colorIn(color[1], [.75, .5, .25]));
  assert.equal(fixedPackets(f.device).length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.info.f3d.presentedRenders, 2);
});

test('ordinary source shadows retain their upload owner through node companions and shadow toggles', async t => {
  const f = ordinaryShadowFixture(t), position = f.geometry.attributes.position;
  position.setX(0, .125); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  position.setX(0, 99);
  const native = addNativeMesh(t, f); f.mesh.position.x = .25;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  f.scene.remove(native); f.renderer.shadowMap.enabled = false; f.mesh.position.x = .5;
  f.renderer.render(f.scene, f.camera);
  f.renderer.shadowMap.enabled = true; f.mesh.position.x = .75;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  f.mesh.position.x = 9; f.mesh.updateMatrixWorld();
  await drain(f.renderer);
  const draws = canvasNativePackets(f.device).filter(draw => colorIn(draw, [.125, .375, .625]));
  assert.equal(draws.length, 4);
  for (const [i, x] of [0, .25, .5, .75].entries())
    assert.ok(colorIn(draws[i], new T.Matrix4().makeTranslation(x, 0, 0).elements), 'accepted receiver world matrix');
  assert.deepEqual(draws.map(draw => nativePosition(draw)[0]), [.125, .125, .125, .125]);
  assert.equal(fixedPackets(f.device).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const inactive of ['receiver', 'caster', 'light', 'light layer'])
test(`ordinary shadows retain upload history when the initial ${inactive} becomes active`, async t => {
  const f = ordinaryShadowFixture(t), position = f.geometry.attributes.position, events = [];
  f.mesh.frustumCulled = false; position.setX(0, .125);
  if (inactive === 'receiver') f.mesh.receiveShadow = false;
  if (inactive === 'caster') f.caster.castShadow = false;
  if (inactive === 'light') f.scene.remove(f.light);
  if (inactive === 'light layer') f.light.layers.set(1);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);

  f.mesh.receiveShadow = true; f.caster.castShadow = true; f.scene.add(f.light); f.light.layers.set(0);
  position.setX(0, 99); position.setY(0, 99);
  const companion = addNativeMesh(t, f);
  f.mesh.onBeforeRender = () => events.push('before');
  f.mesh.onAfterRender = () => events.push('after');
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  position.setX(0, .625); position.addUpdateRange(0, 1); position.needsUpdate = true;
  f.mesh.position.x = .5; f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  f.scene.remove(companion); f.mesh.position.x = 9; position.setX(0, 77);
  await drain(f.renderer);

  const color = canvasNativePackets(f.device).filter(draw => colorIn(draw, [.125, .375, .625]));
  assert.equal(color.length, 3);
  assert.deepEqual(color.map(draw => nativePosition(draw).slice(0, 2)), [[.125, .5], [.125, .5], [.625, .5]],
    'later native features preserve unmarked bytes and consume only the requested update range');
  assert.ok(colorIn(color[2], new T.Matrix4().makeTranslation(.5, 0, 0).elements));
  assert.deepEqual(events, ['before', 'after', 'before', 'after'], 'preparation cannot replay source hooks');
  assert.equal(fixedPackets(f.device).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);

  f.mesh.onBeforeRender = T.Object3D.prototype.onBeforeRender;
  f.mesh.onAfterRender = T.Object3D.prototype.onAfterRender;
  f.geometry.dispose(); f.renderer.shadowMap.enabled = false; f.mesh.position.x = 0;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const fresh = canvasNativePackets(f.device).filter(draw => colorIn(draw, [.125, .375, .625])).at(-1);
  assert.deepEqual(nativePosition(fresh).slice(0, 2), [77, 99], 'source disposal starts a fresh residency');
  assert.equal(f.mesh.geometry, f.geometry); assert.equal(f.mesh.material, f.material);
});

for (const legacy of ['material callback', 'material accessor', 'clipping planes', 'nonstandard attribute', 'proxied attribute'])
test(`automatic ordinary shadow capture preserves the existing ${legacy} route`, async t => {
  const f = ordinaryShadowFixture(t); let reads = 0;
  if (legacy === 'material callback') f.material.onBeforeCompile = () => {};
  if (legacy === 'material accessor') Object.defineProperty(f.material, 'applicationState', {get() { reads++; return 1; }});
  if (legacy === 'clipping planes') f.material.clippingPlanes = [new T.Plane(new T.Vector3(1, 0, 0), 0)];
  if (legacy === 'nonstandard attribute') f.geometry.setAttribute('position',
    new T.BufferAttribute(new Float64Array(f.geometry.attributes.position.array), 3));
  if (legacy === 'proxied attribute') f.geometry.attributes.position.array = new Proxy(f.geometry.attributes.position.array, {
    get(target, key) { if (key === 'buffer') reads++; return Reflect.get(target, key, target); },
  });
  await f.renderer.init();
  const captured = f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
    overrideMaterial: null, captureCameras: true, renderId: 1});
  assert.equal(captured.objects.has(f.mesh), false); assert.equal(captured.draws.length, 0);
  assert.equal(reads, 0); assert.equal(captured.bytes, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('mixed node and ordinary draws keep accepted pose, material, geometry and membership through preparation', async t => {
  const f = fixture(t); f.renderer.sortObjects = false; f.mesh.frustumCulled = false;
  addNativeMesh(t, f);
  const position = f.geometry.attributes.position;
  await f.renderer.init();
  f.mesh.position.x = .25; position.setX(0, .125);
  f.renderer.render(f.scene, f.camera);
  f.mesh.position.x = .75; position.setX(0, .625); position.needsUpdate = true;
  f.material.color.setRGB(.75, .5, .25);
  f.renderer.render(f.scene, f.camera);
  const replacement = new T.Mesh(new T.PlaneGeometry(), new T.ShaderMaterial());
  t.after(() => { replacement.geometry.dispose(); replacement.material.dispose(); });
  f.mesh.position.x = 9; f.mesh.updateMatrixWorld(); f.mesh.geometry = null;
  f.material.color.setRGB(1, 0, 0); position.setX(0, 99);
  f.scene.remove(f.mesh); f.scene.add(replacement);
  await drain(f.renderer);
  const packets = nativePackets(f.device); assert.equal(packets.length, 4);
  assert.deepEqual([worldX(packets[0]), worldX(packets[2])], [.25, .75]);
  assert.deepEqual([vertex(packets[0])[0], vertex(packets[2])[0]], [.125, .625]);
  assert.ok(colorIn(packets[0], [.125, .375, .625])); assert.ok(colorIn(packets[2], [.75, .5, .25]));
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer._pending.length, 0);
});

for (const transparent of [false, true]) test(`mixed captures keep NodeFrame effects between source draws (transparent=${transparent})`, async t => {
  const f = fixture(t); f.renderer.sortObjects = false; f.mesh.frustumCulled = false;
  f.material.transparent = transparent;
  const position = f.geometry.attributes.position; position.setX(0, .125);
  let updates = 0, after = 0;
  const node = T.TSL.uniform(.5).onObjectUpdate(() => {
    updates++; f.material.color.setRGB(.625, .375, .125);
    f.mesh.matrixWorld.elements[12] = 7; second.matrixWorld.elements[12] = .5;
    position.setX(0, .875); position.needsUpdate = true;
    return .5;
  });
  node.updateAfterType = 'object'; node.updateAfter = () => { after++; f.material.color.setRGB(.75, .5, .25); };
  const native = addNativeMesh(t, f, T.TSL.vec3(node)); native.material.transparent = transparent;
  const secondGeometry = new T.PlaneGeometry(); secondGeometry.setAttribute('position', position);
  const second = new T.Mesh(secondGeometry, f.material); second.frustumCulled = false; f.scene.add(second);
  t.after(() => secondGeometry.dispose());
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  assert.deepEqual([updates, after], [1, 1], 'source node lifecycle completes synchronously');
  f.mesh.matrixWorld.elements[12] = 9; second.matrixWorld.elements[12] = 9;
  f.material.color.setRGB(1, 0, 0); position.setX(0, 99);
  await drain(f.renderer);
  const packets = nativePackets(f.device); assert.equal(packets.length, 3);
  assert.deepEqual([worldX(packets[0]), worldX(packets[2])], [0, .5]);
  assert.ok(colorIn(packets[0], [.125, .375, .625])); assert.ok(colorIn(packets[2], [.75, .5, .25]));
  assert.deepEqual([vertex(packets[0])[0], vertex(packets[2])[0]], [.125, .125],
    'a shared attribute uploads once per source render, before the intervening node writes');
  assert.deepEqual([updates, after], [1, 1], 'deferred preparation never replays node effects');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('compileAsync selects native ranges before updates without consuming draw arguments', async t => {
  const {geometry, material, mesh, renderer, scene, camera, device} = fixture(t, T.MeshBasicNodeMaterial);
  mesh.material = [material];
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 0);
  const events = [];
  let limit = 6;
  const range = {get start() { events.push('start'); return 0; }, get count() { events.push('count'); return limit; }};
  Object.defineProperty(geometry, 'drawRange', {get() { events.push('range'); return range; }});
  material.colorNode = T.TSL.vec3(T.TSL.uniform(.5).onObjectUpdate(() => { events.push('node'); return .5; }));
  await renderer.init();
  await renderer.compileAsync(scene, camera);
  assert.deepEqual(events.splice(0), ['range', 'node', 'range', 'node']);
  assert.equal(nativePackets(device).length, 0);
  limit = 3;
  renderer.render(scene, camera);
  limit = 6;
  await drain(renderer);
  const order = ['range', 'node', 'start', 'start', 'count'];
  assert.deepEqual(events, [...order, ...order]);
  assert.deepEqual(nativePackets(device).map(draw => draw.args[0]), [3]);
});

for (const history of ['cold', 'fixed', 'edited'])
test(`ordinary WebGPU meshes select observable draw ranges per use (${history})`, async t => {
  const {geometry, material, renderer, scene, camera, device} = fixture(t);
  scene.add(new T.Mesh(geometry, material));
  await renderer.init();
  renderer.info.autoReset = false;
  if (history !== 'cold') {
    renderer.render(scene, camera);
    assert.equal(renderer._pending.at(-1).nodeFrame.draws.length, 0);
    if (history === 'edited') {
      geometry.setDrawRange(0, 3);
      renderer.render(scene, camera);
    }
  }
  const calls = [], ranges = [{start: 0, count: 3}, {start: 0, count: 6}];
  Object.defineProperty(geometry, 'drawRange', {configurable: true, get() {
    calls.push('range'); return ranges[(calls.length - 1) % 2];
  }});
  renderer.render(scene, camera);
  // r186 selects each range, and its observer reads start and count when
  // initializing the geometry or twice when replacing an earlier count.
  assert.deepEqual(calls.splice(0), Array(history === 'fixed' ? 6 : 4).fill('range'));
  let count = 0;
  Object.defineProperty(geometry, 'drawRange', {configurable: true, value: {
    get start() { calls.push('start'); return 0; },
    get count() { calls.push('count'); return ranges[count++ % 2].count; }
  }});
  renderer.render(scene, camera);
  assert.deepEqual(calls.splice(0), ['start', 'count', 'start', 'start', 'count', 'start', 'start', 'count']);
  Object.defineProperty(geometry, 'drawRange', {value: {start: 0, count: 0}});
  await drain(renderer);
  assert.deepEqual(calls, []);
  assert.deepEqual(nativePackets(device).map(draw => draw.args[0]), [3, 6, 6, 3]);
  const totals = {cold: [4, 6], fixed: [6, 10], edited: [8, 12]};
  assert.deepEqual([renderer.info.render.drawCalls, renderer.info.render.triangles], totals[history]);
});

test('observing a range does not freeze a render-group light uniform across queued ordinary draws', async t => {
  const {geometry, material, renderer, scene, camera, device} = fixture(t, T.MeshLambertMaterial);
  const light = new T.AmbientLight(), range = geometry.drawRange;
  const tint = T.TSL.uniform(new T.Color(.25, .375, .5)).setName('rangeLightTint').setGroup(T.TSL.renderGroup);
  let reads = 0, updates = 0;
  tint.onRenderUpdate(() => { updates++; return tint.value; });
  light.colorNode = tint;
  scene.add(light, new T.Mesh(geometry, material));
  Object.defineProperty(geometry, 'drawRange', {get() { reads++; return range; }});
  await renderer.init();
  renderer.render(scene, camera);
  tint.value.setRGB(.875, .625, .375);
  renderer.render(scene, camera);
  tint.value.setRGB(0, 0, 0);
  await drain(renderer);
  const packets = nativePackets(device);
  assert.equal(reads, 8);
  assert.equal(updates, 2);
  assert.equal(packets.length, 4);
  assert.ok(packets.slice(0, 2).every(draw => colorIn(draw, [.25, .375, .5])));
  assert.ok(packets.slice(2).every(draw => colorIn(draw, [.875, .625, .375])));
});

for (const node of [false, true]) for (const getter of [false, true])
test(`WebGPU selects group bounds only on actual draws (node=${node}, getter=${getter})`, async t => {
  const {mesh, geometry, material, renderer, scene, camera, device} = fixture(t, node ? T.MeshBasicNodeMaterial : T.MeshBasicMaterial);
  if (node) material.colorNode = T.TSL.color(0xff0000);
  mesh.material = [material];
  const calls = [], progress = [];
  let n = 0;
  const groups = [{get materialIndex() { calls.push('slot'); return 0; },
    get start() { calls.push('start'); return n++ % 2 * 3; }, get count() { calls.push('count'); return 3; }}];
  if (getter) Object.defineProperty(geometry, 'groups', {get() { calls.push('groups'); return groups; }});
  else geometry.groups = groups;
  const projected = getter ? ['groups', 'slot'] : ['slot'];
  await renderer.init();
  await renderer.compileAsync(scene, camera, null, event => progress.push([event.loaded, event.total]));
  assert.deepEqual(progress, [[1, 1]]);
  assert.deepEqual(calls.splice(0), projected);
  for (const count of [1, 0, 1]) {
    mesh.count = count;
    renderer.render(scene, camera);
    assert.deepEqual(calls.splice(0), count ? [...projected, 'start', 'start', 'count'] : projected);
  }
  await drain(renderer);
  assert.deepEqual(calls, []);
  assert.deepEqual(nativePackets(device).map(draw => draw.args[0]), [6, 6]);
});

test('compiling sparse fixed groups counts only visible material slots within the draw budget', async t => {
  const {mesh, geometry, material, renderer, scene, camera} = fixture(t, T.MeshBasicMaterial, createWebGPURendererClass(T, {maxDraws: 2}));
  const hidden = new T.MeshBasicMaterial({visible: false}), progress = [];
  t.after(() => hidden.dispose());
  mesh.material = [material, hidden];
  geometry.addGroup(0, 3, 1); geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
  await renderer.init();
  await renderer.compileAsync(scene, camera, null, event => progress.push([event.loaded, event.total]));
  assert.deepEqual(progress, [[1, 1]]);
});

for (const getter of [false, true])
test(`ordinary WebGPU draws project shared geometry groups once per material array (getter=${getter})`, async t => {
  const {mesh, geometry, material, renderer, scene, camera, device} = fixture(t);
  const a = new T.Mesh(geometry, [material]), b = new T.Mesh(geometry, [material]);
  let reads = 0;
  if (getter) Object.defineProperty(geometry, 'groups', {get() {
    return [{start: reads++ % 2 * 3, count: 3, materialIndex: 0}];
  }});
  else {
    geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
    b.material = [undefined, material];
  }
  await renderer.init();
  renderer.info.autoReset = false;
  renderer.render(scene, camera);
  assert.equal(reads, 0, 'a single material never selects groups');
  scene.add(a, b);
  renderer.render(scene, camera);
  assert.equal(reads, getter ? 2 : 0);
  const frame = renderer._pending.at(-1).nodeFrame;
  if (getter) assert.deepEqual(frame.draws.map(draw => draw.first), [0, 0, 3]);
  else {
    assert.equal(frame.draws.length, 0);
    assert.deepEqual([mesh, a, b].map(o => frame.fixedGeometries.get(o).groups.map(g => g.start)), [[], [0], [3]]);
    geometry.clearGroups();
  }
  assert.deepEqual([renderer.info.render.drawCalls, renderer.info.render.triangles], [4, 6]);
  await drain(renderer);
  assert.equal(reads, getter ? 2 : 0, 'queued preparation only sees the selected groups');
  const draws = [...fixedPackets(device).map(packet => packet.draw), ...nativePackets(device)];
  assert.deepEqual(draws.map(draw => [draw.args[2], draw.args[0]]), [[0, 6], [0, 6], [0, 3], [3, 3]]);
});

for (const Material of [T.MeshBasicNodeMaterial, T.MeshBasicMaterial])
test(`queued ${Material.name} groups do not invoke application array methods during preparation`, async t => {
  const {mesh, geometry, material, renderer, scene, camera, device} = fixture(t, Material);
  const calls = [];
  class Slots extends Array {
    static get [Symbol.species]() { calls.push('species'); return Array; }
    some(...args) { calls.push('some'); return super.some(...args); }
    [Symbol.iterator]() { calls.push('iterator'); return super[Symbol.iterator](); }
  }
  mesh.material = new Slots(material);
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 0);
  await renderer.init();
  await renderer.renderAsync(scene, camera);
  await renderer.renderAsync(scene, camera);
  assert.deepEqual(calls, []);
  assert.equal(fixedPackets(device).length, 4);
});

for (const retire of ['none', 'shader', 'material', 'simultaneous', 'different object'])
test(`detached colors on geometry disposal follow the initializing draw: ${retire}`, async t => {
  const f = fixture(t, T.MeshBasicNodeMaterial), {geometry, material, renderer, scene, camera, device} = f;
  const color = new T.Float32BufferAttribute(new Float32Array(12).fill(.25), 3);
  material.vertexColors = true; geometry.setAttribute('color', color);
  await renderer.init();
  await renderer.renderAsync(scene, camera);
  if (retire === 'material') material.dispose();
  if (retire === 'different object') {
    scene.remove(f.mesh);
    scene.add(new T.Mesh(geometry, material));
  }
  if (retire === 'shader' || retire === 'simultaneous') {
    material.vertexColors = false; material.needsUpdate = true;
    if (retire === 'shader') await renderer.renderAsync(scene, camera);
  }
  geometry.setAttribute('color', color.clone());
  await renderer.renderAsync(scene, camera);
  geometry.dispose();
  const fresh = retire === 'shader' || retire === 'material';
  assert.equal(renderer.info.memoryMap.has(color), !fresh);
  color.array.fill(.75);
  const next = new T.PlaneGeometry().setAttribute('color', color);
  const other = new T.MeshBasicNodeMaterial({vertexColors: true});
  t.after(() => { next.dispose(); other.dispose(); });
  scene.clear(); scene.add(new T.Mesh(next, other));
  await renderer.renderAsync(scene, camera);
  const {draw} = fixedPackets(device).at(-1);
  const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === 4));
  const bytes = draw.contents.get(draw.streams.get(slot));
  assert.equal(new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0], fresh ? .75 : .25);
});

test('fixed draws leave custom attributes fresh until the first TSL use', async t => {
  const f = fixture(t, T.MeshBasicNodeMaterial);
  const temperature = new T.Float32BufferAttribute([0, 0, 0, 0], 1);
  f.geometry.setAttribute('temperature', temperature);
  temperature.addUpdateRange(0, 1);
  await f.renderer.init();
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(fixedPackets(f.device).length, 1);
  assert.equal(f.geometry.getAttribute('temperature'), temperature);
  assert.deepEqual(temperature.updateRanges, [{start: 0, count: 1}]);

  // No needsUpdate. The first shader that reads this input must see all
  // four current values, even outside the pending update range.
  temperature.array.set([.125, .25, .5, .75]);
  f.material.colorNode = T.TSL.vec3(T.TSL.attribute('temperature', 'float'));
  f.material.needsUpdate = true;
  await f.renderer.renderAsync(f.scene, f.camera);
  const [draw] = nativePackets(f.device);
  const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.format === 'float32'));
  const bytes = draw.contents.get(draw.streams.get(slot));
  assert.deepEqual([...new Float32Array(bytes.buffer, bytes.byteOffset, 4)], [...temperature.array]);
});

test('fixed-to-mixed transition shares uploaded attribute generations and preserves partial ranges', async t => {
  const f = fixture(t); f.renderer.sortObjects = false; f.mesh.frustumCulled = false;
  const position = f.geometry.attributes.position; position.array.fill(.125);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  // The first fixed request is still queued. Changing CPU bytes alone cannot
  // initialize a second upload history when the next scene gains a node draw.
  position.array[0] = 99; position.array[1] = 77;
  const native = addNativeMesh(t, f); native.geometry = f.geometry;
  f.renderer.render(f.scene, f.camera);
  position.array[0] = .625; position.addUpdateRange(0, 1); position.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  f.scene.remove(native); f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const packets = f.device.snapshots.flat().filter(draw => draw.streams.size);
  assert.equal(packets.length, 6);
  assert.equal(packets[0].pipeline.vertex.entryPoint, 'vertex_main');
  assert.ok(packets.slice(1).every(draw => draw.pipeline.vertex.entryPoint === 'main'));
  assert.deepEqual(packets.map(vertex), [[.125, .125, .125], [.125, .125, .125], [.125, .125, .125],
    [.625, .125, .125], [.625, .125, .125], [.625, .125, .125]]);
  assert.equal(position.updateRanges.length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('mixed source updates can replace a later companion geometry before its physical draw', async t => {
  const f = fixture(t); f.renderer.sortObjects = false; f.mesh.frustumCulled = false;
  const original = new T.PlaneGeometry(), replacement = new T.PlaneGeometry();
  original.attributes.position.array.fill(.125); replacement.attributes.position.array.fill(.625);
  let calls = 0;
  addNativeMesh(t, f, T.TSL.vec3(T.TSL.uniform(.5).onObjectUpdate(() => {
    calls++; later.geometry = replacement; return .5;
  })));
  const later = new T.Mesh(original, f.material); later.frustumCulled = false; f.scene.add(later);
  t.after(() => { original.dispose(); replacement.dispose(); });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  assert.equal(calls, 1); later.geometry = null; replacement.attributes.position.array.fill(99);
  await drain(f.renderer);
  const packets = nativePackets(f.device); assert.equal(packets.length, 3);
  assert.deepEqual(vertex(packets[2]), [.625, .625, .625]);
  assert.equal(calls, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('mixed source precompilation retains restored DoubleSide normals across queued draws', async t => {
  const f = fixture(t); f.renderer.sortObjects = false;
  const native = addNativeMesh(t, f, T.TSL.normalView.mul(.25).add(.35));
  native.material.transparent = true; native.material.side = T.DoubleSide; native.scale.x = -1;
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const packets = nativePackets(f.device); assert.equal(packets.length, 6);
  const sides = [packets[1], packets[2], packets[4], packets[5]];
  assert.ok(sides.every(draw => draw.pipeline.fragment.module.code.includes('@builtin( front_facing )')));
  assert.deepEqual(sides.map(draw => draw.pipeline.primitive.frontFace), ['ccw', 'cw', 'ccw', 'cw']);
  assert.equal(sides[0].pipeline, sides[2].pipeline); assert.equal(sides[1].pipeline, sides[3].pipeline);
  native.material.needsUpdate = true; f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.ok(nativePackets(f.device).slice(-2).every(draw => !draw.pipeline.fragment.module.code.includes('@builtin( front_facing )')));
  assert.equal(native.material.side, T.DoubleSide); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('mixed capture retains cold and warm bundle update ordering before ordinary companions', async t => {
  const f = fixture(t); f.mesh.frustumCulled = false;
  const group = new T.BundleGroup(); group.static = false; f.scene.add(group);
  let calls = 0;
  addNativeMesh(t, f, T.TSL.vec3(T.TSL.uniform(.5).onObjectUpdate(() => {
    calls++; f.material.color.setRGB(calls / 4, .375, .625); f.mesh.matrixWorld.elements[12] = calls / 4; return .5;
  })), group);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  f.material.color.setRGB(1, 0, 0); f.mesh.matrixWorld.elements[12] = 9;
  await drain(f.renderer);
  const packets = nativePackets(f.device); assert.equal(packets.length, 4);
  // Bundle node updates precede ordinary draws; their recorded GPU commands
  // execute afterward. Preserve both orders on cold and warm calls.
  assert.deepEqual([worldX(packets[0]), worldX(packets[2])], [.25, .5]);
  assert.ok(colorIn(packets[0], [.25, .375, .625])); assert.ok(colorIn(packets[2], [.5, .375, .625]));
  assert.equal(calls, 2); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('application material fields on non-renderable groups do not become mixed scene draws', async t => {
  const f = fixture(t), group = new T.Group(); group.material = f.material; f.scene.add(group);
  addNativeMesh(t, f);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(nativePackets(f.device).length, 2);
  assert.equal(group.material, f.material); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const capacity of [3, 1025]) test(`ordinary instances retain upload history through queued mixed transitions (${capacity} matrices)`, async t => {
  const f = fixture(t), instance = new T.InstancedMesh(f.geometry, f.material, capacity);
  f.device.limits.maxUniformBufferBindingSize = 65536; f.renderer.sortObjects = false; instance.count = 2;
  instance.frustumCulled = false; f.scene.remove(f.mesh); f.scene.add(instance);
  instance.setMatrixAt(1, new T.Matrix4().makeTranslation(.5, 0, 0));
  instance.setColorAt(0, new T.Color(.125, .375, .625)); instance.setColorAt(1, new T.Color(.25, .5, .75));
  const position = f.geometry.attributes.position, matrices = instance.instanceMatrix, colors = instance.instanceColor;
  position.array.fill(.125); let before = 0, after = 0, updates = 0;
  for (const attribute of [position, matrices, colors]) Object.defineProperty(attribute, 'onUploadCallback', {
    get() { assert.fail('native instance capture must not observe WebGL upload callbacks'); },
  });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  position.array[0] = 99; colors.array[0] = 99; matrices.array[12] = 1.5;
  instance.onBeforeRender = () => { before++; }; instance.onAfterRender = () => { after++; };
  const native = addNativeMesh(t, f, T.TSL.vec3(T.TSL.uniform(.5).onObjectUpdate(() => { updates++; return .5; })));
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  position.array[0] = .625; position.array[1] = 99; position.addUpdateRange(0, 1); position.needsUpdate = true;
  colors.array[0] = .875; colors.array[1] = 99; colors.addUpdateRange(0, 1); colors.needsUpdate = true;
  matrices.array[12] = 2; matrices.array[28] = 99; matrices.addUpdateRange(12, 1); matrices.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  f.scene.remove(native); f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  assert.deepEqual([before, after, updates], [3, 3, 2], 'source callbacks complete once per selected draw');
  position.array.fill(99); colors.array.fill(99); matrices.array.fill(99);
  await drain(f.renderer);
  const packets = nativePackets(f.device); assert.equal(packets.length, 6);
  const draws = packets.filter(draw => draw.args[1] === 2); assert.equal(draws.length, 4);
  assert.deepEqual(draws.map(vertex), [[.125, .125, .125], [.125, .125, .125], [.625, .125, .125], [.625, .125, .125]]);
  const stream = (draw, stride) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.stepMode === 'instance' && layout.arrayStride === stride);
    if (slot < 0) return null;
    const bytes = draw.contents.get(draw.streams.get(slot)); return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  };
  assert.deepEqual(draws.map(draw => [...stream(draw, 12).slice(0, 4)]),
    [[.125, .375, .625, .25], [.125, .375, .625, .25], [.875, .375, .625, .25], [.875, .375, .625, .25]]);
  const matrixValues = draws.map(draw => stream(draw, 64) ?? uniformBlocks(draw).find(words => words.length === 48));
  assert.deepEqual(matrixValues.map(words => [words[12], words[28]]), capacity === 3
    ? [[0, .5], [0, .5], [2, 99], [2, 99]] : [[0, .5], [0, .5], [2, .5], [2, .5]]);
  assert.equal(position.updateRanges.length, 0); assert.equal(colors.updateRanges.length, 0);
  if (capacity > 3) assert.equal(matrices.updateRanges.length, 0);
  assert.deepEqual([before, after, updates], [3, 3, 2], 'deferred preparation never replays callbacks');
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer._pending.length, 0);
});

for (const instanceFirst of [false, true]) test(`ordinary shared instances observe aliased dynamic uploads (instance first=${instanceFirst})`, async t => {
  const f = fixture(t), instance = new T.InstancedMesh(f.geometry, f.material, 2);
  instance.frustumCulled = false; f.renderer.sortObjects = false; f.scene.remove(f.mesh);
  const native = addNativeMesh(t, f); native.geometry = f.geometry;
  f.scene.remove(native); f.scene.add(...(instanceFirst ? [instance, native] : [native, instance]));
  const position = f.geometry.attributes.position; position.setUsage(T.DynamicDrawUsage); position.array.fill(.125);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  position.array.fill(.625); f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  position.array.fill(99); await drain(f.renderer);
  const draws = nativePackets(f.device); assert.equal(draws.length, 4);
  assert.deepEqual(draws.map(vertex), [[.125, .125, .125], [.125, .125, .125], [.625, .625, .625], [.625, .625, .625]]);
  assert.equal(position.version, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const kind of ['morph', 'skin', 'morph and skin']) test(`ordinary ${kind} draws retain source deformation through queued mixed transitions`, async t => {
  const f = fixture(t), skinned = kind.includes('skin'), morphed = kind.includes('morph');
  const position = f.geometry.attributes.position; position.array.fill(.125);
  if (morphed) {
    f.geometry.morphAttributes.position = [position.clone()];
    f.geometry.morphTargetsRelative = true;
  }
  const mesh = skinned ? new T.SkinnedMesh(f.geometry, f.material) : new T.Mesh(f.geometry, f.material);
  mesh.frustumCulled = false; f.renderer.sortObjects = false; f.scene.remove(f.mesh); f.scene.add(mesh);
  let tip, updates = 0, before = 0, after = 0, nodes = 0;
  if (skinned) {
    f.geometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(Array.from({length: position.count * 4}, (_, i) => i % 4 === 0 ? 1 : 0), 4));
    f.geometry.setAttribute('skinWeight', new T.Uint8BufferAttribute(Array.from({length: position.count * 4}, (_, i) => i % 4 === 0 ? 255 : 0), 4, true));
    const root = new T.Bone(); tip = new T.Bone(); root.add(tip); mesh.add(root); mesh.bind(new T.Skeleton([root, tip]));
    const update = mesh.skeleton.update; mesh.skeleton.update = function () { updates++; return update.call(this); };
    tip.position.x = .25;
    if (!morphed) {
      const shared = new T.SkinnedMesh(f.geometry, f.material); shared.bind(mesh.skeleton, mesh.bindMatrix);
      shared.frustumCulled = false; shared.position.x = .5; f.scene.add(shared);
    }
  }
  if (morphed) mesh.morphTargetInfluences[0] = .25;
  for (const attribute of Object.values(f.geometry.attributes)) Object.defineProperty(attribute, 'onUploadCallback', {
    get() { assert.fail('native deformation must not observe WebGL upload callbacks'); },
  });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  position.array.fill(99); if (tip) tip.position.x = .5;
  if (morphed) mesh.morphTargetInfluences[0] = .5;
  mesh.onBeforeRender = () => { before++; }; mesh.onAfterRender = () => { after++; };
  const native = addNativeMesh(t, f, T.TSL.vec3(T.TSL.uniform(.5).onObjectUpdate(() => { nodes++; return .5; })));
  f.renderer.render(f.scene, f.camera);
  if (skinned) { f.scene.updateMatrixWorld(true); mesh.skeleton.update(); }
  position.array[0] = .625; position.addUpdateRange(0, 1); position.needsUpdate = true;
  if (morphed) {
    mesh.morphTargetInfluences = [.75];
    f.geometry.morphAttributes.position[0].array.fill(9); f.geometry.morphAttributes.position[0].needsUpdate = true;
  }
  f.renderer.render(f.scene, f.camera);
  f.scene.remove(native); mesh.static = true;
  if (tip) tip.position.x = .875; if (morphed) mesh.morphTargetInfluences[0] = .875;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  assert.deepEqual([before, after, nodes], [3, 3, 2]); if (skinned) assert.equal(updates, 3, 'shared skeleton updates once per frame plus the explicit update');
  position.array.fill(99); if (skinned) mesh.skeleton.boneMatrices.fill(99); if (morphed) mesh.morphTargetInfluences.fill(99);
  await drain(f.renderer);
  const draws = nativePackets(f.device).filter(draw => draw.pipeline.vertex.module.code.includes(skinned ? 'skinWeight' : 'texture_2d_array'));
  const repeated = values => values.flatMap(value => kind === 'skin' ? [value, value] : [value]);
  assert.equal(draws.length, kind === 'skin' ? 8 : 4);
  assert.deepEqual(draws.map(vertex), repeated([[.125, .125, .125], [.125, .125, .125], [.625, .125, .125], [.625, .125, .125]]));
  if (skinned) for (const [i, translation] of repeated([.25, .25, .5, .875]).entries())
    assert.ok(uniformBlocks(draws[i]).some(words => words.length === 32 && words[28] === translation), `source bone palette ${translation} survives deferred preparation`);
  if (morphed) for (const [i, influence] of [.25, .5, .75, skinned ? .875 : .75].entries())
    assert.ok(uniformBlocks(draws[i]).some(words => words.length === 4 && words[0] === influence && words.slice(1).every(value => value === 0)), `source influence ${influence} survives deferred preparation`);
  assert.deepEqual([before, after, nodes], [3, 3, 2]); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const legacy of ['normal-only morph', 'nonstandard palette']) test(`automatic skin capture preserves the existing ${legacy} route`, async t => {
  const f = fixture(t), count = f.geometry.attributes.position.count;
  f.geometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(count * 4), 4));
  f.geometry.setAttribute('skinWeight', new T.Float32BufferAttribute(Array.from({length: count * 4}, (_, i) => i % 4 === 0 ? 1 : 0), 4));
  if (legacy === 'normal-only morph') f.geometry.morphAttributes.normal = [f.geometry.attributes.normal.clone()];
  const mesh = new T.SkinnedMesh(f.geometry, f.material), bone = new T.Bone(); mesh.add(bone); mesh.bind(new T.Skeleton([bone]));
  if (legacy === 'nonstandard palette') mesh.skeleton.boneMatrices = new Float64Array(mesh.skeleton.boneMatrices);
  mesh.frustumCulled = false; f.scene.remove(f.mesh); f.scene.add(mesh); await f.renderer.init();
  const captured = f.renderer._captureNodeFrame({scene: f.scene, camera: f.camera, destination: f.renderer,
    overrideMaterial: null, captureCameras: true, renderId: 1});
  assert.equal(captured.objects.has(mesh), false); assert.equal(captured.draws.length, 0);
  assert.equal(captured.bytes, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('growing an empty-capacity instance retains its established fixed upload history', async t => {
  const f = fixture(t), instance = new T.InstancedMesh(f.geometry, f.material, 0);
  f.scene.remove(f.mesh); f.scene.add(instance); instance.frustumCulled = false;
  const position = f.geometry.attributes.position; position.array.fill(.125);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  instance.instanceMatrix = new T.InstancedBufferAttribute(new Float32Array(new T.Matrix4().elements), 16); instance.count = 1;
  position.array.fill(99); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const draws = f.device.snapshots.flat().filter(draw => draw.streams.size && draw.args[1] > 0);
  assert.equal(draws.length, 1); assert.deepEqual(vertex(draws[0]), [.125, .125, .125]);
  assert.equal(draws[0].pipeline.vertex.entryPoint, 'vertex_main'); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a refused legacy fixed-shadow transition preserves its prior route and GPU-stale bytes', async t => {
  // Physical materials retain their separate admission profile; this test
  // exercises a genuinely uncaptured legacy owner, not an inactive shadow.
  const f = fixture(t, T.MeshPhysicalMaterial);
  f.renderer.shadowMap.enabled = true; f.mesh.castShadow = true; f.mesh.frustumCulled = false;
  const position = f.geometry.attributes.position; position.array.fill(.125);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  position.array[0] = 99; f.renderer.shadowMap.enabled = false;
  const native = addNativeMesh(t, f);
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer._pending.length, 0);
  f.scene.remove(native); f.renderer.shadowMap.enabled = true; f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const packets = f.device.snapshots.flat().filter(draw => draw.streams.size);
  assert.equal(packets.length, 2); assert.deepEqual(packets.map(vertex), [[.125, .125, .125], [.125, .125, .125]]);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.info.f3d.presentedRenders, 2);
});

test('Studio CSM3 light scan tolerates scene nodes with missing children without throwing TypeError', async t => {
  const f = fixture(t, T.MeshStandardMaterial, Studio);
  f.renderer.shadowMap.enabled = true;
  const sun = new T.DirectionalLight(0xffffff, 2);
  sun.position.set(2, 4, 3); sun.castShadow = true;
  // Simulate a lightweight or partially-constructed object whose .children is undefined
  // (e.g. a non-Object3D child or post-pass node passed alongside real lights).
  const sparseChild = new T.Object3D();
  sparseChild.children = undefined;
  sparseChild.updateMatrixWorld = () => {};
  f.scene.children.push(sparseChild);
  f.scene.add(sun);
  await f.renderer.init();
  // usesCsm3Shadow and lightProfile must not throw a raw TypeError on undefined .children;
  // captureThreeNodeScene then rejects the malformed hierarchy with its typed GRAPH code.
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  // Removing the malformed child restores normal Studio CSM3 rendering on the same renderer.
  f.scene.children.splice(f.scene.children.indexOf(sparseChild), 1);
  assert.doesNotThrow(() => f.renderer.render(f.scene, f.camera));
  await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.presentedRenders, 1);
});
