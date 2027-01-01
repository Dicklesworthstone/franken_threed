/** Actual facade, scene bridge and instance GPU owners. Recording buffers prove
 * accepted bytes/counts and source upload history; they do not rasterize pixels. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {SSAARenderPass} from '../../upstream/three.js/examples/jsm/postprocessing/SSAARenderPass.js';
import {WebGLAttributes} from '../../upstream/three.js/src/renderers/webgl/WebGLAttributes.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {renderThreePassScene} from './three_pass_state.mjs';
import {createGpuInstanceAttributes, instanceAttributesSnapshot} from './gpu_buffer_geometry.mjs';
import {createWebGLInstanceHistory} from './webgl_instance_history.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const Renderer = createWebGLRendererClass(T, {maxDraws: 64, maxBindings: 64});
async function fixture(t, RendererType = Renderer) {
  const device = geometryDevice(); Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => {};
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [32, 32], format: configuration.format, usage: 16})})};
  const renderer = new RendererType({canvas, device}); await renderer.init();
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(60, 1, .1, 100); camera.position.z = 5;
  const mesh = new T.InstancedMesh(new T.PlaneGeometry(), new T.MeshBasicMaterial(), 3);
  mesh.setColorAt(0, new T.Color(1, .5, .25)); mesh.frustumCulled = false; scene.add(mesh);
  t.after(async () => { renderer.dispose(); await renderer._disposePromise; mesh.geometry.dispose(); mesh.material.dispose(); mesh.dispose(); });
  return {renderer, device, scene, camera, mesh};
}
const drain = async renderer => { await renderer.waitForGPU(); await Promise.resolve(); };

test('WebGL info follows render return and manual resets while groups and instances queue', async t => {
  const {renderer, scene, camera, mesh: original} = await fixture(t);
  const {info} = renderer, {render} = info;
  const read = () => [render.frame, render.calls, render.triangles, render.lines, render.points];
  assert.deepEqual(read(), [0, 0, 0, 0, 0]);
  const {geometry, material} = original;
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
  const mesh = new T.InstancedMesh(geometry, [material, material], 3);
  mesh.frustumCulled = false;
  scene.remove(original); scene.add(mesh);
  t.after(() => mesh.dispose());
  renderer.render(scene, camera);
  assert.deepEqual(read(), [1, 2, 6, 0, 0]);
  geometry.setDrawRange(3, 3); mesh.count = 2;
  material.transparent = true; material.side = T.DoubleSide;
  renderer.render(scene, camera);
  assert.deepEqual(read(), [2, 4, 4, 0, 0], 'both sides of a touching group count');
  info.reset();
  await drain(renderer);
  assert.deepEqual(read(), [2, 0, 0, 0, 0]);
  info.autoReset = false;
  material.forceSinglePass = true;
  renderer.render(scene, camera);
  assert.deepEqual(read(), [3, 2, 2, 0, 0]);
  mesh.count = 0;
  renderer.render(scene, camera);
  assert.deepEqual(read(), [4, 2, 2, 0, 0]);
  await drain(renderer);
  assert.deepEqual(read(), [4, 2, 2, 0, 0]);
  info.autoReset = true; mesh.visible = false;
  renderer.render(scene, camera);
  assert.deepEqual(read(), [5, 0, 0, 0, 0]);
  assert.equal(info.render, render);
});

for (const autoReset of [true, false])
test(`WebGL info includes automatic environment filtering once at render return (autoReset=${autoReset})`, async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t);
  const envMap = new T.DataTexture(new Uint16Array(64 * 32 * 4), 64, 32, T.RGBAFormat, T.HalfFloatType);
  envMap.mapping = T.EquirectangularReflectionMapping;
  envMap.needsUpdate = true;
  const material = new T.MeshStandardMaterial({envMap});
  t.after(() => { material.dispose(); envMap.dispose(); });
  scene.remove(mesh);
  scene.add(new T.Mesh(mesh.geometry, material));
  const {info} = renderer;
  info.autoReset = autoReset;
  const read = () => [info.render.frame, info.render.calls, info.render.triangles];
  // A 16px cube creates one conversion and six pairs of GGX draws.
  const memory = () => [info.memory.geometries, info.memory.textures];
  renderer.render(scene, camera);
  assert.deepEqual(read(), autoReset ? [14, 2, 14] : [14, 14, 158]);
  // The source plane, seven LOD meshes, input, output, ping-pong and DFG.
  assert.deepEqual(memory(), [8, 4]);
  renderer.render(scene, camera);
  const warm = autoReset ? [15, 1, 2] : [15, 15, 160];
  assert.deepEqual(read(), warm);
  await drain(renderer);
  assert.deepEqual(read(), warm);
  assert.equal(device.submissions.flat(2).filter(p => p.desc?.label === 'f3d-pmrem').length, 13);
  assert.deepEqual(memory(), [8, 4]);
  envMap.dispose();
  assert.deepEqual(memory(), [8, 2]);
  renderer.render(scene, camera);
  assert.deepEqual(read(), autoReset ? [29, 2, 14] : [29, 29, 318]);
  info.reset();
  await drain(renderer);
  assert.deepEqual(read(), [29, 0, 0]);
  assert.deepEqual(memory(), [8, 4]);
});

for (const transmission of [false, true])
test(`WebGL filters a shared blurred sky before the outer reset and reuses it for lighting (transmission=${transmission})`, async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t);
  const sky = new T.DataTexture(new Uint16Array(64 * 32 * 4), 64, 32, T.RGBAFormat, T.HalfFloatType);
  sky.mapping = T.EquirectangularReflectionMapping;
  sky.needsUpdate = true;
  const material = new T.MeshStandardMaterial();
  t.after(() => { material.dispose(); sky.dispose(); });
  scene.remove(mesh);
  scene.add(new T.Mesh(mesh.geometry, material));
  if (transmission) {
    const glass = new T.MeshPhysicalMaterial({transmission: 1});
    scene.add(new T.Mesh(mesh.geometry, glass));
    t.after(() => glass.dispose());
  }
  scene.background = scene.environment = sky;
  scene.backgroundBlurriness = .35;
  const {render} = renderer.info;
  const read = () => [render.frame, render.calls, render.triangles];
  // The transmission target repeats the sky and the opaque plane.
  const counts = transmission ? [5, 30] : [2, 14];
  const memory = () => [renderer.info.memory.geometries, renderer.info.memory.textures];
  const resident = [9, transmission ? 5 : 4];
  renderer.render(scene, camera);
  assert.deepEqual(read(), [14, ...counts]);
  assert.deepEqual(memory(), resident);
  await drain(renderer);
  assert.deepEqual(read(), [14, ...counts]);
  assert.deepEqual(memory(), resident);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 13);
  renderer.render(scene, camera);
  assert.deepEqual(read(), [15, ...counts]);
  await drain(renderer);
  assert.deepEqual(read(), [15, ...counts]);
  assert.deepEqual(memory(), resident);
});

test('WebGL keeps two queued environment generations distinct across disposal', async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const pixels = new Uint16Array(64 * 32 * 4).fill(0x3434), writes = [];
  const envMap = new T.DataTexture(pixels, 64, 32, T.RGBAFormat, T.HalfFloatType);
  device.queue.writeTexture = ({texture}, data) => {
    if (texture.width === 64 && texture.height === 32) writes.push(new Uint8Array(data.buffer, data.byteOffset, 1)[0]);
  };
  envMap.mapping = T.EquirectangularReflectionMapping;
  envMap.needsUpdate = true;
  const material = new T.MeshStandardMaterial({envMap});
  t.after(() => { material.dispose(); envMap.dispose(); });
  ordinaryMesh(f).material = material;
  renderer.render(scene, camera);
  envMap.dispose();
  pixels.fill(0x3636);
  assert.equal(renderer.info.memory.textures, 2);
  renderer.render(scene, camera);
  pixels.fill(0x3838);
  assert.equal(renderer.info.render.frame, 28);
  await drain(renderer);
  assert.equal(renderer.info.memory.textures, 4);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 26);
  assert.deepEqual(writes, [0x34, 0x36]);
});

for (const background of [false, true])
test(`WebGL PMREM only consumes the first cubemap upload until disposal (blurred sky=${background})`, async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const cube = directCube(t, T.CubeReflectionMapping), material = new T.MeshStandardMaterial();
  t.after(() => material.dispose());
  ordinaryMesh(f).material = material;
  scene.environment = cube;
  if (background) { scene.background = cube; scene.backgroundBlurriness = .4; }
  const writes = recordCubeFaces(device), calls = [];
  cube.onUpdate = texture => {
    calls.push(texture.id);
    texture.image[0].image.data.fill(77);
  };
  renderer.render(scene, camera);
  assert.deepEqual(calls, [cube.id]);
  cube.needsUpdate = true;
  renderer.render(scene, camera);
  assert.deepEqual(calls, [cube.id]);
  await drain(renderer);
  assert.equal(renderer._dataMapBytes, 0);
  assert.deepEqual(writes, Array.from({length: 6}, (_, i) => [i, i + 20]));
  cube.dispose();
  renderer.render(scene, camera);
  assert.deepEqual(calls, [cube.id, cube.id]);
  await drain(renderer);
  assert.deepEqual(writes.slice(6), Array.from({length: 6}, (_, i) => [i, i ? i + 20 : 77]));
});

for (const background of [false, true])
test(`WebGL PMREM survives releasing the CPU image on upload (blurred sky=${background})`, async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const source = new T.DataTexture(new Uint16Array(64 * 32 * 4).fill(0x3434), 64, 32, T.RGBAFormat, T.HalfFloatType);
  source.mapping = T.EquirectangularReflectionMapping;
  source.needsUpdate = true;
  source.offset.x = .75;
  const material = new T.MeshStandardMaterial({envMap: source});
  t.after(() => { material.dispose(); source.dispose(); });
  ordinaryMesh(f).material = material;
  if (background) { scene.background = source; scene.backgroundBlurriness = .35; }
  source.onUpdate = texture => { texture.image = null; };
  renderer.render(scene, camera);
  assert.equal(source.image, null);
  assert.equal(source.matrix.elements[6], 0);
  assert.equal(renderer.info.render.frame, 14);
  await drain(renderer);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 13);
  renderer.render(scene, camera);
  assert.equal(renderer.info.render.frame, 15);
  assert.equal(renderer.info.render.calls, background ? 2 : 1);
  await drain(renderer);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 13);
});

test('WebGL PMREM reuses a shared filtered environment in a second scene', async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const image = new T.DataTexture(new Uint16Array(64 * 32 * 4), 64, 32, T.RGBAFormat, T.HalfFloatType);
  image.mapping = T.EquirectangularReflectionMapping;
  image.needsUpdate = true;
  const cpu = image.image, uploads = [];
  image.onUpdate = source => { uploads.push(source.version); source.image = null; };
  const material = new T.MeshStandardMaterial({envMap: image});
  t.after(() => { material.dispose(); image.dispose(); });
  const mesh = ordinaryMesh(f), second = new T.Scene();
  mesh.material = material;
  second.add(new T.Mesh(mesh.geometry, material));
  const passes = () => device.passes.filter(p => p.desc.label === 'f3d-pmrem');
  const output = () => passes().at(-1).desc.colorAttachments[0].view.texture;
  for (const next of [scene, second, scene]) {
    const from = device.passes.length;
    renderer.render(next, camera);
    await drain(renderer);
    assert.equal(passes().length, 13);
    const draws = device.passes.slice(from).filter(p => p.desc.label !== 'f3d-pmrem').flatMap(p => p.draws);
    assert.ok(draws.some(d => [...d.groups.values()].some(({group}) =>
      group.entries.some(e => e.resource.texture === output()))), 'application draws sample the filtered target');
  }
  assert.deepEqual(uploads, [1]);
  const first = output();
  renderer.render(new T.Scene(), camera);
  renderer.render(second, camera);
  image.dispose();
  await drain(renderer);
  assert.equal(passes().length, 13, 'an accepted warm draw keeps its baked target through disposal');
  image.image = cpu;
  image.needsUpdate = true;
  renderer.render(second, camera);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(uploads, [1, 2]);
  assert.equal(passes().length, 26);
  assert.notEqual(output(), first);
  assert.equal(first.destroyed, true);
  assert.ok(!output().destroyed);
  renderer.dispose();
  await renderer._disposePromise;
  assert.equal(output().destroyed, true);
});

test('WebGL PMREM keeps filtered GPU textures local to each renderer', async t => {
  const a = await fixture(t), b = await fixture(t);
  const image = directCube(t, T.CubeReflectionMapping);
  const material = new T.MeshStandardMaterial({envMap: image});
  t.after(() => material.dispose());
  const outputs = [];
  for (const f of [a, b]) {
    ordinaryMesh(f).material = material;
    f.renderer.render(f.scene, f.camera);
    await drain(f.renderer);
    const pass = f.device.passes.find(p => p.desc.label === 'f3d-pmrem');
    outputs.push(pass.desc.colorAttachments[0].view.texture);
  }
  assert.notEqual(outputs[0], outputs[1]);
  a.renderer.dispose();
  await a.renderer._disposePromise;
  assert.equal(outputs[0].destroyed, true);
  assert.ok(!outputs[1].destroyed);
});

function directCube(t, mapping) {
  const faces = Array.from({length: 6}, (_, i) => new T.DataTexture(new Uint8Array(64).fill(i + 20), 4, 4));
  const cube = new T.CubeTexture(faces, mapping);
  cube.generateMipmaps = false;
  cube.minFilter = T.LinearFilter;
  cube.needsUpdate = true;
  t.after(() => { cube.dispose(); for (const face of faces) face.dispose(); });
  return cube;
}

function recordCubeFaces(device) {
  const writes = [];
  device.queue.writeTexture = ({texture, origin}, data) => {
    if (texture.size[2] === 6) writes.push([origin[2], data[0]]);
  };
  return writes;
}

for (const sky of [true, false])
test(`WebGL panorama converts six faces once per source lifetime (background=${sky})`, async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const pixels = new Uint8Array(32 * 16 * 4).fill(42);
  const map = new T.DataTexture(pixels, 32, 16);
  map.mapping = T.EquirectangularReflectionMapping;
  map.needsUpdate = true;
  const material = new T.MeshBasicMaterial({envMap: map});
  t.after(() => { material.dispose(); map.dispose(); });
  ordinaryMesh(f).material = material;
  if (sky) scene.background = map;
  const {render, memory} = renderer.info;
  const read = () => [render.frame, render.calls, render.triangles, memory.geometries, memory.textures];
  const writes = [];
  device.queue.writeTexture = ({texture}, data) => {
    if (texture.width === 32 && texture.height === 16) writes.push(data[0]);
  };
  renderer.render(scene, camera);
  const cold = [7, 2, 14, sky ? 2 : 1, 2];
  assert.deepEqual(read(), cold);
  pixels.fill(85);
  await drain(renderer);
  assert.deepEqual(read(), cold);
  assert.deepEqual(writes, [42]);
  map.mapping = T.EquirectangularRefractionMapping;
  material.needsUpdate = true;
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(read(), [8, sky ? 2 : 1, sky ? 14 : 2, sky ? 2 : 1, 2]);
  map.dispose();
  assert.equal(memory.textures, 0);
  renderer.render(scene, camera);
  assert.deepEqual(read(), [15, ...cold.slice(1)]);
  await drain(renderer);
  assert.deepEqual(writes, [42, 85]);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 12);
});

test('WebGL panorama raises onUpdate with the conversion sampler, before restoring the source filter', async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const source = new T.DataTexture(new Uint8Array(32 * 16 * 4).fill(88), 32, 16);
  source.mapping = T.EquirectangularReflectionMapping;
  source.minFilter = T.LinearMipmapLinearFilter;
  source.needsUpdate = true;
  t.after(() => source.dispose());
  scene.background = source;
  ordinaryMesh(f);
  const filters = [];
  source.onUpdate = texture => { filters.push(texture.minFilter); texture.image = null; };
  renderer.render(scene, camera);
  assert.deepEqual(filters, [T.LinearFilter]);
  assert.equal(source.minFilter, T.LinearMipmapLinearFilter);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(filters, [T.LinearFilter]);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 6);
});

test('WebGL panorama shares one upload between a sharp sky and separately filtered lighting', async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const source = new T.DataTexture(new Uint16Array(64 * 32 * 4).fill(0x3434), 64, 32, T.RGBAFormat, T.HalfFloatType);
  source.mapping = T.EquirectangularReflectionMapping;
  source.magFilter = T.LinearFilter;
  source.minFilter = T.LinearMipmapLinearFilter;
  source.generateMipmaps = true;
  source.needsUpdate = true;
  scene.environment = scene.background = source;
  const material = new T.MeshStandardMaterial();
  ordinaryMesh(f).material = material;
  t.after(() => { material.dispose(); source.dispose(); });
  const writes = [];
  device.queue.writeTexture = ({texture}, data) => {
    if (texture.width === 64 && texture.height === 32) writes.push(new Uint8Array(data.buffer, data.byteOffset, 1)[0]);
  };
  const {render, memory} = renderer.info;
  const read = () => [render.frame, render.calls, render.triangles, memory.geometries, memory.textures];
  renderer.render(scene, camera);
  assert.deepEqual(read(), [20, 2, 14, 9, 5]);
  source.dispose();
  assert.equal(memory.textures, 2);
  source.image.data.fill(0x3838);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(read(), [40, 2, 14, 9, 5]);
  assert.deepEqual(writes, [0x34, 0x38]);
  const base = device.passes.filter(p => p.desc.label === 'f3d-pmrem' && p.desc.colorAttachments[0].view.baseMipLevel === 0);
  assert.equal(base.length, 38);
  // Each baking sequence samples the original seven times, once to
  // begin GGX filtering and once per face. The cube itself retains mips.
  const sampled = base.flatMap(p => p.draws.flatMap(d => [...d.groups.values()].map(g => g.group.entries)))
    .filter(entries => entries.some(e => e.resource.texture?.width === 64 && e.resource.texture.height === 32));
  assert.equal(sampled.length, 14);
  for (const entries of sampled) assert.equal(entries.find(e => e.resource.minFilter)?.resource.lodMaxClamp, 0);
  assert.equal(source.minFilter, T.LinearMipmapLinearFilter);
});

for (const kind of [T.MeshBasicMaterial, T.MeshLambertMaterial, T.MeshPhongMaterial])
test(`WebGL cubemap keeps each accepted face version through deferred uploads (${kind.name})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {renderer, scene, camera} = f;
  const cube = directCube(t, T.CubeRefractionMapping), material = new kind({envMap: cube});
  t.after(() => material.dispose());
  mesh.material = material;
  const writes = recordCubeFaces(f.device);
  cube.offset.x = .5;
  renderer.render(scene, camera);
  cube.image[0].image.data.fill(90); cube.needsUpdate = true;
  renderer.render(scene, camera);
  cube.image[0].image.data.fill(210);
  await drain(renderer);
  assert.deepEqual(writes.filter(([face]) => face === 0), [[0, 20], [0, 90]]);
  assert.equal(writes.length, 12);
  assert.equal(cube.matrix.elements[6], 0, 'an environment bind does not update the UV transform');
  assert.equal(renderer._dataMapBytes, 0);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(writes.length, 12, 'the last CPU edit has no upload request');
});

for (const slot of ['envMap', 'map'])
test(`WebGL ${slot} acknowledges a shared upload before return without replaying its callback`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {renderer, scene, camera} = f;
  const cube = slot === 'envMap';
  const first = cube ? directCube(t, T.CubeReflectionMapping) : new T.DataTexture(new Uint8Array(64).fill(22), 4, 4);
  if (!cube) first.needsUpdate = true;
  const transient = first.clone(), peer = first.clone(), material = new T.MeshLambertMaterial({[slot]: first});
  t.after(() => { material.dispose(); transient.dispose(); peer.dispose(); if (!cube) first.dispose(); });
  mesh.material = material;
  const writes = [], calls = [];
  f.device.queue.writeTexture = ({texture, origin}, data) => {
    if (cube ? origin?.[2] === 2 : texture.width === 4) writes.push(data[0]);
  };
  first.onUpdate = transient.onUpdate = peer.onUpdate = function(value) {
    assert.equal(this, value);
    calls.push(value.id);
    (cube ? value.image[2] : value).image.data.fill(220);
  };
  renderer.render(scene, camera);
  assert.deepEqual(calls, [first.id]);
  material[slot] = transient;
  renderer.render(scene, camera);
  transient.dispose();
  material[slot] = peer;
  renderer.render(scene, camera);
  first.dispose();
  assert.equal(renderer.info.memory.textures, 1);
  await drain(renderer);
  assert.deepEqual(calls, [first.id]);
  assert.deepEqual(writes, [22]);
  peer.dispose();
  assert.equal(renderer.info.memory.textures, 0);
});

test('WebGL cubemap keeps the accepted faces when the upload callback throws', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const cube = directCube(t, T.CubeReflectionMapping), material = new T.MeshBasicMaterial({envMap: cube});
  t.after(() => material.dispose());
  ordinaryMesh(f).material = material;
  const writes = recordCubeFaces(f.device), error = new Error('abort after upload');
  let calls = 0;
  cube.onUpdate = () => { calls++; cube.image[0].image.data.fill(210); throw error; };
  assert.throws(() => renderer.render(scene, camera), e => e === error);
  assert.equal(renderer.info.render.calls, 0);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(calls, 1);
  assert.deepEqual(writes, Array.from({length: 6}, (_, i) => [i, i + 20]));
  assert.equal(renderer._dataMapBytes, 0);
});

for (const mapping of [T.CubeReflectionMapping, T.CubeRefractionMapping])
test(`WebGL cubemap stays resident across material switches (mapping=${mapping})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {renderer, scene, camera} = f;
  const cube = directCube(t, mapping), material = new T.MeshLambertMaterial({envMap: cube});
  t.after(() => material.dispose());
  let uploads = 0;
  f.device.queue.writeTexture = ({texture}) => { if (texture.size[2] === 6) uploads++; };
  const {memory} = renderer.info;
  for (const next of [material, f.mesh.material, material]) {
    mesh.material = next;
    renderer.render(scene, camera);
    assert.equal(memory.textures, 1);
    await drain(renderer);
    assert.equal(memory.textures, 1);
    assert.equal(uploads, 6);
  }
  cube.dispose();
  assert.equal(memory.textures, 0);
  renderer.render(scene, camera);
  assert.equal(memory.textures, 1);
  await drain(renderer);
  assert.equal(uploads, 12);
  assert.equal(memory.textures, 1);
});

for (const kind of [T.MeshLambertMaterial, T.MeshStandardMaterial])
test(`WebGL cubemap disposal before GPU upload survives drain (${kind.name})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {renderer, scene, camera} = f;
  const cube = directCube(t, T.CubeReflectionMapping), material = new kind({envMap: cube});
  t.after(() => material.dispose());
  mesh.material = material;
  const {memory} = renderer.info, remaining = material.isMeshStandardMaterial ? 2 : 0;
  renderer.render(scene, camera);
  assert.equal(memory.textures, remaining ? 4 : 1);
  cube.dispose();
  assert.equal(memory.textures, remaining);
  await drain(renderer);
  assert.equal(memory.textures, remaining);
});

test('WebGL cubemap residency is per renderer and per disposal, shared by compatible materials', async t => {
  const a = await fixture(t), b = await fixture(t), cube = directCube(t, T.CubeReflectionMapping);
  const basic = new T.MeshBasicMaterial({envMap: cube}), phong = new T.MeshPhongMaterial({envMap: cube});
  t.after(() => { basic.dispose(); phong.dispose(); });
  const counts = () => [a, b].map(f => f.renderer.info.memory.textures);
  for (const f of [a, b]) {
    const mesh = ordinaryMesh(f);
    mesh.material = basic;
    f.scene.add(new T.Mesh(mesh.geometry, phong));
    f.renderer.render(f.scene, f.camera);
  }
  assert.deepEqual(counts(), [1, 1]);
  cube.dispose();
  assert.deepEqual(counts(), [0, 0]);
  a.renderer.render(a.scene, a.camera);
  assert.deepEqual(counts(), [1, 0]);
  await Promise.all([drain(a.renderer), drain(b.renderer)]);
  assert.deepEqual(counts(), [1, 0]);
});

for (const sortObjects of [false, true])
test(`WebGL filters the opaque car before its transparent grid and glass (sort=${sortObjects})`, async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const env = new T.DataTexture(new Uint16Array(64 * 32 * 4), 64, 32, T.RGBAFormat, T.HalfFloatType);
  env.mapping = T.EquirectangularReflectionMapping;
  env.needsUpdate = true;
  scene.environment = env;
  const grid = new T.GridHelper(2, 2), body = new T.MeshStandardMaterial();
  const glass = new T.MeshPhysicalMaterial({transmission: 1});
  t.after(() => { env.dispose(); grid.dispose(); body.dispose(); glass.dispose(); });
  grid.material.transparent = true;
  grid.renderOrder = -1;
  f.mesh.material.transparent = true;
  renderer.sortObjects = sortObjects;
  const overlay = ordinaryMesh(f);
  scene.add(grid, new T.Mesh(overlay.geometry, glass), new T.Mesh(overlay.geometry, body));
  const {render, memory} = renderer.info;
  const read = () => [render.frame, render.calls, render.triangles, render.lines, memory.geometries, memory.textures];
  renderer.render(scene, camera);
  // The transmission prepass repeats only the body. The grid still has six lines.
  assert.deepEqual(read(), [14, 6, 20, 6, 9, 5]);
  await drain(renderer);
  assert.deepEqual(read(), [14, 6, 20, 6, 9, 5]);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(read(), [15, 5, 8, 6, 9, 5]);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 13);
});

for (const order of ['material', 'group', 'unsorted', 'accumulate'])
test(`WebGL filters the first lit draw in a mixed opaque list in ${order} order`, async t => {
  const f = await fixture(t), {renderer, scene, camera, device} = f;
  const envMap = new T.DataTexture(new Uint16Array(64 * 32 * 4), 64, 32, T.RGBAFormat, T.HalfFloatType);
  envMap.mapping = T.EquirectangularReflectionMapping;
  envMap.needsUpdate = true;
  const uploads = [];
  envMap.onUpdate = () => uploads.push(envMap.image.data[0]);
  envMap.image.data[0] = 42;
  const material = new T.MeshStandardMaterial({envMap});
  t.after(() => { material.dispose(); envMap.dispose(); });
  const unlit = ordinaryMesh(f);
  const group = new T.Group();
  group.add(new T.Mesh(unlit.geometry, material));
  if (order === 'group') group.renderOrder = -1;
  renderer.sortObjects = order !== 'unsorted';
  renderer.info.autoReset = order !== 'accumulate';
  // Traversal visits the lit mesh first. The lower unlit material ID
  // sorts first unless overridden by an earlier group or sorting is off.
  scene.remove(unlit);
  scene.add(group, unlit);
  const {render} = renderer.info;
  const read = () => [render.frame, render.calls, render.triangles];
  renderer.render(scene, camera);
  assert.deepEqual(read(), order === 'accumulate' ? [14, 15, 160] : order === 'material' ? [14, 2, 14] : [14, 3, 16]);
  assert.deepEqual(uploads, [42]);
  envMap.image.data[0] = 99;
  scene.remove(unlit);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 13);
  assert.deepEqual(read(), order === 'accumulate' ? [15, 16, 162] : [15, 1, 2]);
  assert.deepEqual(uploads, [42]);
  renderer.render(new T.Scene(), camera);
  scene.add(unlit);
  renderer.render(scene, camera);
  envMap.dispose();
  await drain(renderer);
  assert.equal(device.passes.filter(p => p.desc.label === 'f3d-pmrem').length, 13, 'queued warm draws retain the filtered map');
  assert.deepEqual(uploads, [42]);
});

test('WebGL transmission preflight and submission share one render target per camera', async t => {
  const created = [];
  class Target extends T.WebGLRenderTarget {
    constructor(...args) {
      super(...args);
      if (this.texture.generateMipmaps && this.texture.type === T.HalfFloatType) created.push(this);
    }
  }
  const f = await fixture(t, createWebGLRendererClass({...T, WebGLRenderTarget: Target}));
  const {scene, renderer, camera} = f;
  const glass = new T.MeshPhysicalMaterial({transmission: .8});
  t.after(() => glass.dispose());
  ordinaryMesh(f).material = glass;
  renderer.render(scene, camera);
  assert.equal(created.length, 1, 'the source allocates its target before returning');
  assert.equal(renderer.info.memory.textures, 2, 'transmission color and DFG');
  await drain(renderer);
  assert.equal(created.length, 1);
  assert.equal(renderer.info.memory.textures, 2);
  renderer.setSize(24, 24, false);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(created.length, 1);
  assert.equal(created[0].width, 24);
  assert.equal(renderer.info.memory.textures, 2);
  renderer.render(scene, camera.clone());
  assert.equal(renderer.info.memory.textures, 3);
  await drain(renderer);
  assert.equal(created.length, 2);
  assert.equal(renderer.info.memory.textures, 3);
  created[1].dispose();
  assert.equal(renderer.info.memory.textures, 2);
});

test('WebGL counts the opaque transmission pass, glass back faces and ordinary transparency at return', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const opaque = ordinaryMesh(f);
  const glass = new T.MeshPhysicalMaterial({transmission: .8, side: T.DoubleSide});
  const overlay = new T.MeshBasicMaterial({transparent: true, opacity: .5});
  t.after(() => { glass.dispose(); overlay.dispose(); });
  scene.add(new T.Mesh(opaque.geometry, glass), new T.Mesh(opaque.geometry, overlay));
  const {render} = renderer.info;
  const read = () => [render.frame, render.calls, render.triangles];
  renderer.render(scene, camera);
  // Opaque + glass back faces, then opaque + glass + overlay.
  assert.deepEqual(read(), [1, 5, 10]);
  await drain(renderer);
  assert.deepEqual(read(), [1, 5, 10]);
  renderer.info.autoReset = false;
  glass.side = T.FrontSide;
  glass.needsUpdate = true;
  renderer.render(scene, camera);
  assert.deepEqual(read(), [2, 9, 18]);
  await drain(renderer);
  assert.deepEqual(read(), [2, 9, 18]);
});

test('WebGL info survives a clear and the next animation tick until another render', async t => {
  const {renderer, scene, camera} = await fixture(t);
  const {info} = renderer;
  const read = () => [info.render.frame, info.render.calls, info.render.triangles, info.render.lines, info.render.points];
  renderer.render(scene, camera);
  renderer.clear();
  await drain(renderer);
  assert.deepEqual(read(), [1, 1, 6, 0, 0]);
  let tick, seen;
  renderer.domElement.ownerDocument = {defaultView: {requestAnimationFrame(callback) { tick = callback; return 1; }, cancelAnimationFrame() {}}};
  renderer.setAnimationLoop(() => { seen = read(); });
  tick(32); renderer.setAnimationLoop(null);
  assert.deepEqual(seen, read());
  assert.deepEqual(seen, [1, 1, 6, 0, 0]);
  const {reset, update} = info;
  reset();
  update(3, 0, 4); update(4, 1, 3); update(4, 2, 2); update(4, 3, 2); update(9, 4, 2);
  assert.deepEqual(read(), [1, 5, 6, 20, 12]);
});

test('queued fullscreen draws publish accepted ranges and visibility once before preparation', async t => {
  const {renderer, camera} = await fixture(t);
  const geometry = new T.PlaneGeometry(), material = new T.ShaderMaterial({
    vertexShader: 'void main(){ gl_Position = vec4(position,1.0); }',
    fragmentShader: 'void main(){ gl_FragColor = vec4(1.0); }'
  });
  const quad = new T.Mesh(geometry, material);
  t.after(() => { geometry.dispose(); material.dispose(); });
  const {info} = renderer;
  info.autoReset = false;
  const counts = () => [info.render.frame, info.render.calls, info.render.triangles];
  geometry.setDrawRange(3, Infinity);
  renderer.render(quad, camera);
  assert.deepEqual(counts(), [1, 1, 1]);
  assert.equal(info.memory.geometries, 1);
  geometry.dispose();
  assert.equal(info.memory.geometries, 0);
  geometry.setDrawRange(0, Infinity);
  quad.position.x = 500;
  renderer.render(quad, camera);
  assert.deepEqual(counts(), [2, 1, 1]);
  quad.position.x = 0;
  quad.layers.set(1);
  renderer.render(quad, camera);
  assert.deepEqual(counts(), [3, 1, 1]);
  assert.equal(info.memory.geometries, 0);
  quad.layers.set(0);
  material.visible = false;
  renderer.render(quad, camera);
  assert.deepEqual(counts(), [4, 1, 1]);
  assert.equal(info.memory.geometries, 1, 'geometry projects before material visibility');
  material.visible = true;
  material.transparent = true; material.side = T.DoubleSide; material.forceSinglePass = false;
  renderer.render(quad, camera);
  assert.deepEqual(counts(), [5, 3, 5]);
  geometry.dispose();
  await drain(renderer);
  assert.deepEqual(counts(), [5, 3, 5]);
  assert.equal(info.memory.geometries, 0, 'private replay must not revive a disposed public geometry');
  renderer.render(quad, camera);
  assert.equal(info.memory.geometries, 1, 'warm reuse re-establishes the same public source');
  info.reset();
  await drain(renderer);
  assert.deepEqual(counts(), [6, 0, 0]);
});

function instanceDraws(device) {
  return device.snapshots.flat().flatMap(draw => {
    const layouts = draw.pipeline.vertex.buffers ?? [];
    const matrix = layouts.findIndex(layout => layout.stepMode === 'instance' && layout.arrayStride === 64);
    const color = layouts.findIndex(layout => layout.stepMode === 'instance' && layout.arrayStride === 12);
    if (matrix === -1) return [];
    const values = slot => new Float32Array(draw.contents.get(draw.streams.get(slot)).buffer).slice();
    return [{count: draw.args[1], matrix: values(matrix), matrixBuffer: draw.streams.get(matrix),
      color: color === -1 ? null : values(color)}];
  });
}
function rigidPackets(device) {
  return device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'vertex_main' && draw.streams.size)
    .flatMap(draw => {
      const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
      const layout = group.layout.entries.find(entry => entry.binding === 0).buffer;
      const storage = layout.type === 'read-only-storage', stride = layout.minBindingSize;
      const bytes = draw.contents.get(resource.buffer), first = storage ? draw.args[draw.indexed ? 4 : 3] : 0;
      return Array.from({length: storage ? draw.args[1] : 1}, (_, index) => {
        const offset = (resource.offset ?? 0) + (storage ? (first + index) * stride : offsets[0] ?? 0);
        return {draw, words: [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, stride / 4)]};
      });
    });
}
function ordinaryMesh(f) {
  const mesh = new T.Mesh(f.mesh.geometry, f.mesh.material);
  mesh.frustumCulled = false; f.scene.remove(f.mesh); f.scene.add(mesh);
  return mesh;
}

test('WebGL info exposes each preceding draw to hooks and respects a reset between draws', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), second = new T.Mesh(first.geometry, first.material);
  second.renderOrder = 1;
  f.scene.add(second);
  const {renderer, scene, camera} = f, {info} = renderer;
  const counts = () => [info.render.frame, info.render.calls, info.render.triangles];
  const log = [];
  first.onBeforeRender = () => log.push(counts());
  first.onAfterRender = () => { log.push(counts()); info.reset(); };
  second.onBeforeRender = () => log.push(counts());
  second.onAfterRender = () => log.push(counts());
  for (const frame of [1, 2]) {
    renderer.render(scene, camera);
    await drain(renderer);
    assert.deepEqual(log.splice(0), [[frame, 0, 0], [frame, 1, 2], [frame, 0, 0], [frame, 1, 2]]);
    assert.deepEqual(counts(), [frame, 1, 2]);
  }
});

const clipMatrix = (camera, mesh) => {
  const projection = new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  for (let column = 0; column < 4; column++)
    projection.elements[column * 4 + 2] = .5 * (projection.elements[column * 4 + 2] + projection.elements[column * 4 + 3]);
  return projection.multiply(mesh.matrixWorld).elements.map(Math.fround);
};
const wireEdges = array => array.flatMap((value, i) => i % 3 ? [] : [value, array[i + 1], array[i + 1], array[i + 2], array[i + 2], value]);

for (const warm of [false, true])
test(`queued wireframe draws retain accepted CPU edge topology and ranges (warm=${warm})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), geometry = mesh.geometry, index = geometry.index;
  mesh.material.wireframe = true;
  const first = [...index.array];
  if (warm) {
    mesh.onBeforeRender = () => {};
    f.renderer.render(f.scene, f.camera); await drain(f.renderer); f.device.snapshots.length = 0;
    mesh.onBeforeRender = T.Object3D.prototype.onBeforeRender; mesh.material.side = T.BackSide;
    index.array[0] = 3; // Cached edges ignore versionless CPU index edits.
  }
  geometry.setDrawRange(0, 3); f.renderer.render(f.scene, f.camera);
  index.array[0] = 3; index.addUpdateRange(0, 1); index.needsUpdate = true;
  geometry.setDrawRange(3, 3); f.renderer.render(f.scene, f.camera); const second = [...index.array];
  index.array.fill(0); geometry.setDrawRange(0, 6);
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.deepEqual(packets.map(({draw}) => {
    const bytes = draw.contents.get(draw.index.buffer);
    return [...new Uint16Array(bytes.buffer, bytes.byteOffset, first.length * 2)];
  }), [wireEdges(first), wireEdges(second)]);
  assert.deepEqual(packets.map(({draw}) => [draw.args[0], draw.args[2], draw.pipeline.primitive.topology]),
    [[6, 0, 'line-list'], [6, 6, 'line-list']]);
  assert.deepEqual(index.updateRanges, [{start: 0, count: 1}], 'wireframe never uploads the original index');
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('mixed solid and wireframe groups retain distinct GPU index and CPU edge histories', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), geometry = mesh.geometry, index = geometry.index;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer); f.device.snapshots.length = 0;
  const solid = mesh.material, wire = new T.MeshBasicMaterial({wireframe: true}); t.after(() => wire.dispose());
  const uploaded = [...index.array]; index.array[0] = 3; index.array[3] = 0;
  index.addUpdateRange(3, 1); index.needsUpdate = true; const cpu = [...index.array]; uploaded[3] = 0;
  mesh.material = [solid, wire]; geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(index.updateRanges, [], 'the actual solid group consumes the original index upload');
  index.array.fill(0); geometry.clearGroups(); solid.wireframe = true; wire.wireframe = false;
  await drain(f.renderer);
  const draws = rigidPackets(f.device).map(packet => packet.draw);
  assert.deepEqual(draws.map(draw => [draw.pipeline.primitive.topology, draw.args[0], draw.args[2]]),
    [['triangle-list', 3, 0], ['line-list', 6, 6]]);
  assert.deepEqual(draws.map(draw => {
    const bytes = draw.contents.get(draw.index.buffer);
    return [...new Uint16Array(bytes.buffer, bytes.byteOffset, draw.pipeline.primitive.topology === 'line-list' ? 12 : 6)];
  }), [uploaded, wireEdges(cpu)]);
});

test('queued override material selection retains wireframe topology and original index upload boundaries', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), index = mesh.geometry.index;
  const wire = new T.MeshBasicMaterial({wireframe: true}); t.after(() => wire.dispose());
  index.addUpdateRange(0, 1); index.needsUpdate = true;
  const first = [...index.array]; f.scene.overrideMaterial = wire; f.renderer.render(f.scene, f.camera);
  index.array[0] = 3; const second = [...index.array];
  f.scene.overrideMaterial = mesh.material; f.renderer.render(f.scene, f.camera);
  f.scene.overrideMaterial = null; wire.wireframe = false; index.array.fill(0);
  await drain(f.renderer);
  const draws = rigidPackets(f.device).map(packet => packet.draw);
  assert.deepEqual(draws.map(draw => draw.pipeline.primitive.topology), ['line-list', 'triangle-list']);
  assert.deepEqual(draws.map(draw => {
    const bytes = draw.contents.get(draw.index.buffer);
    return [...new Uint16Array(bytes.buffer, bytes.byteOffset, draw.pipeline.primitive.topology === 'line-list' ? 12 : 6)];
  }), [wireEdges(first), second]);
  assert.deepEqual(index.updateRanges, [{start: 0, count: 1}], 'the first actual solid upload preserves its initial ranges');
});

test('queued wireframe generations survive public disposal and versionless reuse', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), index = mesh.geometry.index;
  mesh.material.wireframe = true; const first = [...index.array]; f.renderer.render(f.scene, f.camera);
  mesh.geometry.dispose(); index.array[0] = 3; const second = [...index.array]; f.renderer.render(f.scene, f.camera);
  index.array.fill(0); await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => {
    const bytes = draw.contents.get(draw.index.buffer); return [...new Uint16Array(bytes.buffer, bytes.byteOffset, 12)];
  }), [wireEdges(first), wireEdges(second)]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('wireframe compilation previews do not hide CPU topology edits before the first draw', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), index = mesh.geometry.index;
  mesh.material.wireframe = true; await f.renderer.compileAsync(f.scene, f.camera);
  index.array[0] = 3; const expected = wireEdges([...index.array]);
  f.renderer.render(f.scene, f.camera); index.array.fill(0); await drain(f.renderer);
  const {draw} = rigidPackets(f.device)[0], bytes = draw.contents.get(draw.index.buffer);
  assert.deepEqual([...new Uint16Array(bytes.buffer, bytes.byteOffset, 12)], expected);
});

test('program-only preparation retires fixed buffers after the last shared fixed draw', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), fixed = mesh.material;
  const shader = new T.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(1.0); }'});
  t.after(() => shader.dispose());
  const draw = async () => { f.renderer.render(f.scene, f.camera); await drain(f.renderer); };
  await draw();
  const first = f.device.snapshots.flat().find(draw => draw.streams.size);
  const fixedBuffers = [...first.streams.values(), first.index.buffer];
  const position = mesh.geometry.attributes.position, original = position.array[0];
  position.array[0] += 1; // No upload request while materials change.
  const other = new T.Mesh(mesh.geometry, shader); other.frustumCulled = false; f.scene.add(other);
  await draw();
  assert.ok(fixedBuffers.every(b => !b.destroyed), 'mixed draws still bind fixed buffers');
  // A new material requires preparation. A cached draw alone cannot evict
  // bindings that the next fixed draw can use without preparing again.
  const next = shader.clone(); t.after(() => next.dispose());
  f.scene.remove(other); mesh.material = next;
  await draw();
  assert.ok(fixedBuffers.every(b => b.destroyed), 'the shader has its own residency');
  mesh.material = fixed;
  await draw();
  const last = f.device.snapshots.flat().filter(draw => draw.streams.size).at(-1);
  const bytes = last.contents.get(last.streams.get(0));
  assert.equal(new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0], original);
});

test('warm wireframe callbacks preserve source identities and repeated rebuilds reuse index residency', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), material = new T.ShaderMaterial({wireframe: true,
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(1.0); }'});
  mesh.material = material; t.after(() => material.dispose());
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const buffer = f.device.snapshots.flat().find(draw => draw.streams.size).index.buffer;
  let calls = 0; mesh.onBeforeRender = function (renderer, scene, camera, geometry) {
    calls++; assert.equal(this, mesh); assert.equal(renderer, f.renderer); assert.equal(scene, f.scene);
    assert.equal(camera, f.camera); assert.equal(geometry, mesh.geometry);
  };
  f.renderer.render(f.scene, f.camera); assert.equal(calls, 1, 'the warm callback remains synchronous');
  mesh.onBeforeRender = T.Object3D.prototype.onBeforeRender;
  for (let i = 0; i < 140; i++) {
    mesh.geometry.index.array[0] = i % 4; mesh.geometry.index.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
  }
  await drain(f.renderer);
  const draws = f.device.snapshots.flat().filter(draw => draw.streams.size);
  assert.equal(draws.length, 142); assert.ok(draws.every(draw => draw.index.buffer === buffer));
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const warm of [false, true])
test(`queued ordinary geometry retains accepted vertex uploads and draw ranges (warm=${warm})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), position = mesh.geometry.attributes.position;
  const original = [...position.array];
  if (warm) {
    let callbacks = 0; mesh.onBeforeRender = () => { callbacks++; };
    f.renderer.render(f.scene, f.camera); await drain(f.renderer); f.device.snapshots.length = 0;
    assert.equal(callbacks, 1); mesh.onBeforeRender = T.Object3D.prototype.onBeforeRender;
    mesh.material.side = T.BackSide;
  }
  position.array[0] = .125; mesh.geometry.setDrawRange(0, 3); f.renderer.render(f.scene, f.camera);
  const first = warm ? original : [...position.array];
  position.array[0] = .75; position.array[1] = 99;
  position.addUpdateRange(0, 1); position.needsUpdate = true;
  mesh.geometry.setDrawRange(3, 3); f.renderer.render(f.scene, f.camera);
  const second = first.slice(); second[0] = .75;
  position.array.fill(90); mesh.geometry.setDrawRange(0, 6);
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  const arrays = packets.map(({draw}) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
    const bytes = draw.contents.get(draw.streams.get(slot));
    return [...new Float32Array(bytes.buffer, bytes.byteOffset, position.array.length)];
  });
  assert.deepEqual(arrays, [first, second]);
  assert.deepEqual(packets.map(({draw}) => [draw.args[0], draw.args[2]]), [[3, 0], [3, 3]]);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

for (const queued of [false, true])
test(`alternating WebGL targets share captured vertices and indices until one draw changes (queued=${queued})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {renderer, device} = f;
  mesh.material = new T.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(1.0); }'});
  const a = new T.WebGLRenderTarget(16, 16), b = a.clone();
  t.after(() => { a.dispose(); b.dispose(); mesh.material.dispose(); });
  const draws = () => device.snapshots.flat().filter(draw => draw.streams.size);
  const draw = target => { renderer.setRenderTarget(target); renderer.render(f.scene, f.camera); };
  const {index, attributes: {position}} = mesh.geometry;
  const before = [...position.array], indices = [...index.array];
  draw(a);
  position.array[1] = 99; index.array[1] = 3;
  draw(b);
  if (!queued) {
    await drain(renderer);
    draw(a); await drain(renderer);
  }
  position.array[0] = .75; position.addUpdateRange(0, 1); position.needsUpdate = true;
  index.array[0] = 2; index.addUpdateRange(0, 1); index.needsUpdate = true;
  draw(a);
  await drain(renderer);
  const packets = draws();
  assert.equal(packets.length, queued ? 3 : 4);
  const first = packets[0], changed = packets.at(-1);
  const vertices = first.streams.get(0), elements = first.index.buffer;
  for (const packet of packets.slice(1, -1)) {
    assert.equal(packet.streams.get(0), vertices);
    assert.equal(packet.index.buffer, elements);
  }
  for (const buffer of [vertices, elements, changed.streams.get(0), changed.index.buffer])
    assert.equal(device.writes.filter(w => w.buffer === buffer).length, 1);
  assert.deepEqual([...new Float32Array(changed.contents.get(changed.streams.get(0)).buffer)], [.75, ...before.slice(1)]);
  assert.deepEqual([...new Uint16Array(changed.contents.get(changed.index.buffer).buffer)], [2, ...indices.slice(1)]);
  assert.deepEqual([...new Float32Array(vertices.data)], before);
  assert.deepEqual([...new Uint16Array(elements.data)], indices);
  assert.equal(vertices.destroyed || elements.destroyed, false);
  mesh.geometry.dispose();
  assert.ok(vertices.destroyed && elements.destroyed);
  draw(b); await drain(renderer);
  const fresh = draws().at(-1);
  assert.equal(new Float32Array(fresh.contents.get(fresh.streams.get(0)).buffer)[1], 99);
});

test('queued geometry retains partial index uploads, attribute selection and material groups', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), geometry = mesh.geometry;
  const red = mesh.material, blue = new T.MeshBasicMaterial({color: new T.Color(.25, .5, .75), transparent: true});
  red.color.setRGB(.75, .5, .25); red.transparent = true; mesh.material = [red, blue];
  t.after(() => blue.dispose());
  geometry.clearGroups(); geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 1);
  const first = [...geometry.index.array], originalPosition = geometry.attributes.position;
  f.renderer.render(f.scene, f.camera);
  geometry.index.array[0] = 3; geometry.index.array[3] = 0;
  geometry.index.addUpdateRange(3, 1); geometry.index.needsUpdate = true;
  geometry.groups[0].materialIndex = 1; geometry.groups[1].materialIndex = 0;
  f.renderer.render(f.scene, f.camera);
  const second = first.slice(); second[3] = 0;
  geometry.setIndex(null); geometry.clearGroups();
  geometry.setAttribute('position', new T.BufferAttribute(new Float32Array(12).fill(90), 3));
  structuredClone(originalPosition.array.buffer, {transfer: [originalPosition.array.buffer]});
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.deepEqual(packets.map(({draw}) => {
    const bytes = draw.contents.get(draw.index.buffer);
    return [...new Uint16Array(bytes.buffer, bytes.byteOffset, first.length)];
  }), [first, first, second, second]);
  assert.deepEqual(packets.map(({words}) => words.slice(16, 19)),
    [[.75, .5, .25], [.25, .5, .75], [.25, .5, .75], [.75, .5, .25]]);
  assert.deepEqual(packets.map(({draw}) => [draw.args[0], draw.args[2]]), [[3, 0], [3, 3], [3, 0], [3, 3]]);
  assert.equal(geometry.index, null); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('queued interleaved geometry retains one accepted shared stream and source range effects', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), geometry = new T.BufferGeometry();
  const data = new T.InterleavedBuffer(new Float32Array([-1, -1, 0, .25, .5, .75, 1, -1, 0, .75, .5, .25, 0, 1, 0, 1, 1, 1]), 6);
  geometry.setAttribute('position', new T.InterleavedBufferAttribute(data, 3, 0));
  geometry.setAttribute('color', new T.InterleavedBufferAttribute(data, 3, 3));
  mesh.geometry = geometry; mesh.material.vertexColors = true; t.after(() => geometry.dispose());
  f.renderer.render(f.scene, f.camera); const first = [...data.array];
  data.array[1] = -.5; data.array[2] = .125; data.array[3] = .875; data.array[4] = 90;
  data.addUpdateRange(1, 1); data.addUpdateRange(3, 1); const retainedRange = data.updateRanges[0]; data.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  const second = first.slice(); second.splice(1, 3, -.5, .125, .875);
  assert.deepEqual(retainedRange, {start: 1, count: 3}); assert.deepEqual(data.updateRanges, []);
  data.array.fill(99); await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
    assert.deepEqual(draw.pipeline.vertex.buffers[slot].attributes.map(attribute => attribute.shaderLocation), [0, 4]);
    const bytes = draw.contents.get(draw.streams.get(slot));
    return [...new Float32Array(bytes.buffer, bytes.byteOffset, first.length)];
  }), [first, second]);
});

test('geometry disposal separates queued generations and admits fresh versionless CPU bytes on reuse', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), position = mesh.geometry.attributes.position;
  position.array[0] = .25; f.renderer.render(f.scene, f.camera);
  mesh.geometry.dispose(); position.array[0] = .75; f.renderer.render(f.scene, f.camera);
  mesh.geometry.dispose(); position.array[0] = 90;
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.deepEqual(packets.map(({draw}) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
    return new Float32Array(draw.contents.get(draw.streams.get(slot)).buffer)[0];
  }), [.25, .75]);
  assert.notEqual(packets[0].draw.streams.get(0), packets[1].draw.streams.get(0));
  assert.equal(f.renderer._passInstances.pendingBytes, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

for (const warm of [false, true]) for (const distinct of [true, false])
test(`WebGL revisits a shared attribute once per geometry after an upload callback (distinct=${distinct}, warm=${warm})`, async t => {
  const f = await fixture(t), first = ordinaryMesh(f), {position, uv} = first.geometry.attributes;
  const geometry = distinct ? first.geometry.clone().setAttribute('position', position) : first.geometry;
  if (distinct) t.after(() => geometry.dispose());
  const second = new T.Mesh(geometry, first.material), calls = [];
  second.frustumCulled = false; f.scene.add(second);
  const {info} = f.renderer, frame = warm ? 1 : 0;
  if (warm) { f.renderer.render(f.scene, f.camera); await drain(f.renderer); }
  position.onUpload(() => calls.push([position.version, info.memory.geometries, info.render.frame]));
  uv.onUpload(() => {
    assert.equal(info.render.frame, frame);
    assert.equal(info.render.calls, warm ? 2 : 0);
    position.array[0] = .25;
    position.array[1] = 99; // deliberately outside the requested range
    position.addUpdateRange(0, 1);
    position.needsUpdate = true;
  });
  if (warm) uv.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  const initialCalls = warm ? [] : [[0, 1, 0]];
  assert.deepEqual(calls, distinct ? [...initialCalls, [1, 2, frame]] : initialCalls);
  assert.equal(position.updateRanges.length, distinct ? 0 : 1);
  if (warm) await drain(f.renderer);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(calls, [...initialCalls, distinct ? [1, 2, frame] : [1, 1, frame + 1]]);
  position.array.fill(88);
  await drain(f.renderer);
  const initial = distinct ? .25 : -.5;
  assert.deepEqual(rigidPackets(f.device).slice(-4).map(({draw}) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(a => a.shaderLocation === 0));
    return [...new Float32Array(draw.contents.get(draw.streams.get(slot)).buffer, 0, 2)];
  }), [[initial, .5], [initial, .5], [.25, .5], [.25, .5]]);
});

for (const transfer of [false, true])
test(`queued WebGL vertex uploads release CPU arrays synchronously and preserve the accepted bytes (transfer=${transfer})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {position, normal} = mesh.geometry.attributes;
  const issued = [], source = position.array;
  source[0] = -.75;
  mesh.geometry.computeBoundingSphere();
  let moved;
  position.onUpload(function () {
    issued.push([this, f.renderer.info.memory.geometries]);
    if (transfer) moved = structuredClone(this.array, {transfer: [this.array.buffer]});
    else this.array = null;
  });
  normal.onUpload(function () { issued.push([this, f.renderer.info.memory.geometries]); this.array = null; });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(issued, [[position, 1], [normal, 1]]);
  assert.equal(position.array, transfer ? source : null);
  if (transfer) assert.equal(source.byteLength, 0);
  (moved ?? source).fill(7);
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(issued.length, 2);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
    return new Float32Array(draw.contents.get(draw.streams.get(slot)).buffer)[0];
  }), [-.75, -.75, -.75]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const warm of [false, true])
test(`a failed WebGL vertex upload preserves preceding callbacks and retries only the failed stream (warm=${warm})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {position, normal} = mesh.geometry.attributes;
  const error = new Error('normal upload'), issued = [];
  if (warm) {
    f.renderer.render(f.scene, f.camera); await drain(f.renderer);
    position.needsUpdate = normal.needsUpdate = true;
  }
  const {render} = f.renderer.info, prior = [render.frame, render.calls];
  position.onUpload(function () { issued.push('position'); });
  normal.onUpload(function () { issued.push('normal'); if (issued.length === 2) throw error; });
  assert.throws(() => f.renderer.render(f.scene, f.camera), e => e === error);
  assert.deepEqual(issued, ['position', 'normal']);
  assert.deepEqual([render.frame, render.calls], prior);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
  assert.equal(f.renderer._materialCaptureValues, 0);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(issued, ['position', 'normal', 'normal']);
  await drain(f.renderer);
  assert.equal(rigidPackets(f.device).length, warm ? 2 : 1);
});

test('shared interleaved WebGL upload callbacks follow projection and requested ranges', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), geometry = mesh.geometry;
  const values = new Float32Array(4 * 5), seen = [];
  for (let i = 0; i < 4; i++) values.set(geometry.attributes.position.array.subarray(i * 3, i * 3 + 3), i * 5);
  const owner = new T.InterleavedBuffer(values, 5);
  owner.onUpload(function () { assert.equal(this, owner); seen.push([this.version, this.updateRanges.length]); });
  geometry.setAttribute('position', new T.InterleavedBufferAttribute(owner, 3, 0));
  geometry.setAttribute('uv', new T.InterleavedBufferAttribute(owner, 2, 3));
  mesh.visible = false;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(seen, []);
  mesh.visible = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(seen, [[0, 0]]);
  values[0] = .75; owner.addUpdateRange(0, 1); owner.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(seen, [[0, 0], [1, 0]]);
  await drain(f.renderer);
  values[0] = -.25; owner.addUpdateRange(0, 1); owner.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(seen, [[0, 0], [1, 0], [2, 0]]);
  await drain(f.renderer);
  assert.equal(seen.length, 3);
});

for (const later of [false, true])
test(`WebGL uses the draw range after projection uploads, including index selection (later sibling=${later})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {geometry} = mesh;
  const source = later ? new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial()) : mesh;
  if (later) {
    source.material.visible = false; f.scene.add(source);
    t.after(() => { source.geometry.dispose(); source.material.dispose(); });
  }
  const trigger = source.geometry.attributes.position, index = geometry.index;
  const seen = [];
  let start = 3;
  trigger.onUpload(() => { seen.push(geometry.drawRange.start); geometry.setDrawRange(start, 3); });
  const render = (before, after, draws) => {
    start = after; geometry.setDrawRange(before, 3); trigger.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    assert.deepEqual([f.renderer.info.render.calls, f.renderer.info.render.triangles], [draws, draws]);
  };
  render(0, 3, 1);
  index.addUpdateRange(0, 1); index.needsUpdate = true;
  render(3, 9, 0);
  assert.deepEqual(index.updateRanges, [{start: 0, count: 1}]);
  render(9, 0, 1);
  assert.deepEqual(index.updateRanges, []);
  geometry.setDrawRange(0, 6);
  await drain(f.renderer);
  assert.deepEqual(seen, [0, 3, 9]);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => [draw.args[0], draw.args[2]]), [[3, 3], [3, 0]]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const mode of ['replace', 'shared slots', 'to groups', 'to scalar'])
test(`vertex uploads choose each object's material before final value capture: ${mode}`, async t => {
  const f = await fixture(t), first = ordinaryMesh(f), {geometry, material} = first;
  f.renderer.sortObjects = false;
  material.color.setHex(0xff0000);
  const slots = [material];
  if (mode === 'shared slots' || mode === 'to scalar') first.material = slots;
  geometry.addGroup(0, 6, 0);
  const marker = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({visible: false}));
  const later = new T.Mesh(geometry, first.material);
  marker.frustumCulled = later.frustumCulled = false;
  f.scene.add(marker, later);
  let chosen;
  t.after(() => { marker.geometry.dispose(); marker.material.dispose(); chosen?.dispose(); });
  geometry.attributes.position.onUpload(() => {
    chosen = new T.MeshBasicMaterial({color: 0x00ff00});
    if (mode === 'shared slots') slots[0] = chosen;
    else first.material = mode === 'to groups' ? [chosen] : chosen;
  });
  marker.geometry.attributes.position.onUpload(() => {
    // The selected identity survives reassignment, but shader values are
    // read at draw time and the later mesh sees the edited shared slot.
    slots[0] = material; first.material = material;
    chosen.color.setHex(0x0000ff);
  });
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.info.render.triangles, 4);
  chosen.color.setHex(0x00ff00);
  slots[0] = chosen; later.material = chosen;
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({words}) => words.slice(16, 19)), [[0, 0, 1], [1, 0, 0]]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('the last vertex upload selects the WebGL override and its index for all projected meshes', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), {scene, camera, renderer} = f;
  const last = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({color: 0x0000ff}));
  last.frustumCulled = false; last.material.allowOverride = false;
  first.material.color.setHex(0xff0000);
  scene.add(last); renderer.sortObjects = false;
  const wire = new T.MeshBasicMaterial({color: 0x00ff00, wireframe: true, visible: false});
  t.after(() => { last.geometry.dispose(); last.material.dispose(); wire.dispose(); });
  const trigger = last.geometry.attributes.position, index = first.geometry.index;
  let selected, allow;
  trigger.onUpload(() => { scene.overrideMaterial = selected; first.material.allowOverride = allow; });
  function render(before, after, enabled) {
    scene.overrideMaterial = before; selected = after; allow = enabled;
    first.material.allowOverride = !enabled; trigger.needsUpdate = true;
    renderer.render(scene, camera);
    const {calls, triangles, lines} = renderer.info.render;
    assert.deepEqual([calls, triangles, lines], after && enabled ? [2, 2, 6] : [2, 4, 0]);
  }
  render(null, null, true);
  index.addUpdateRange(0, 3); index.needsUpdate = true;
  render(null, wire, true);
  assert.equal(index.updateRanges.length, 1);
  render(wire, wire, false);
  assert.equal(index.updateRanges.length, 0);
  render(wire, null, true);
  scene.overrideMaterial = wire; wire.color.setHex(0xffffff); wire.wireframe = false;
  await drain(renderer);
  const red = [1, 0, 0], green = [0, 1, 0], blue = [0, 0, 1];
  assert.deepEqual(rigidPackets(f.device).map(({words}) => words.slice(16, 19)),
    [red, blue, green, blue, red, blue, red, blue]);
  assert.equal(renderer._passInstances.pendingBytes, 0);
  assert.equal(renderer._materialCaptureValues, 0);
});

test('queued WebGL overrides upload the selected map once and leave the original map pending', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {scene, camera, renderer} = f;
  const calls = [];
  function mapped(name) {
    const map = new T.DataTexture(new Uint8Array([0, 255, 0, 255]), 1, 1);
    map.onUpdate = () => calls.push(name); map.needsUpdate = true;
    t.after(() => map.dispose());
    return map;
  }
  mesh.material.map = mapped('original');
  const override = new T.MeshBasicMaterial({map: mapped('override'), visible: false});
  t.after(() => override.dispose());
  mesh.geometry.attributes.position.onUpload(() => { calls.push('vertex'); scene.overrideMaterial = override; });
  renderer.render(scene, camera);
  renderer.render(scene, camera);
  assert.deepEqual(calls, ['vertex', 'override']);
  scene.overrideMaterial = null;
  renderer.render(scene, camera);
  assert.deepEqual(calls, ['vertex', 'override', 'original']);
  await drain(renderer);
  assert.deepEqual(calls, ['vertex', 'override', 'original']);
  assert.equal(renderer._dataMapBytes, 0);
});

for (const later of [false, true])
test(`WebGL binds the index selected after vertex uploads (later sibling=${later})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {geometry} = mesh;
  const trigger = later ? new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({visible: false})) : mesh;
  if (later) {
    trigger.frustumCulled = false; f.scene.add(trigger);
    t.after(() => { trigger.geometry.dispose(); trigger.material.dispose(); });
  }
  const original = geometry.index, replacement = new T.Uint32BufferAttribute([2, 3, 1], 1);
  let selected;
  trigger.geometry.attributes.position.onUpload(() => geometry.setIndex(selected));
  function render(before, after, start = 0) {
    geometry.setIndex(before); selected = after;
    geometry.setDrawRange(start, 6);
    trigger.geometry.attributes.position.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    geometry.setIndex(original);
  }
  render(original, original);
  original.addUpdateRange(0, 1); original.needsUpdate = true;
  render(original, replacement);
  assert.equal(f.renderer.info.render.triangles, 1);
  assert.equal(original.updateRanges.length, 1);
  replacement.array[0] = 0; replacement.addUpdateRange(0, 1); replacement.needsUpdate = true;
  render(original, replacement, 4);
  assert.equal(f.renderer.info.render.calls, 0);
  assert.equal(replacement.updateRanges.length, 1);
  render(null, replacement);
  assert.equal(replacement.updateRanges.length, 0);
  render(original, null);
  assert.equal(original.updateRanges.length, 1);
  render(replacement, original);
  assert.equal(original.updateRanges.length, 0);
  replacement.array.fill(0);
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.deepEqual(packets.map(({draw}) => [draw.indexed, draw.args[0]]),
    [[true, 6], [true, 3], [true, 3], [false, 4], [true, 6]]);
  assert.deepEqual(packets.slice(1, 3).map(({draw}) => {
    const bytes = draw.contents.get(draw.index.buffer);
    return [...new Uint32Array(bytes.buffer, bytes.byteOffset, 3)];
  }), [[2, 3, 1], [0, 3, 1]]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const culled of [false, true])
test(`a preceding upload changes a later mesh's geometry before projection (culling=${culled})`, async t => {
  const f = await fixture(t), first = ordinaryMesh(f), original = new T.PlaneGeometry();
  const later = new T.Mesh(original, first.material), replacement = new T.PlaneGeometry(1, 1, 2);
  later.frustumCulled = culled;
  f.scene.add(later); f.renderer.sortObjects = false;
  t.after(() => { original.dispose(); replacement.dispose(); });
  const calls = [], start = first.geometry.attributes.position;
  let selected;
  start.onUpload(() => { calls.push('first'); later.geometry = selected; });
  original.attributes.position.onUpload(() => calls.push('old'));
  replacement.attributes.position.onUpload(() => {
    calls.push('new');
    // WebGLObjects already picked the geometry for this object.
    later.geometry = original;
  });
  function render(next, expected, triangles) {
    calls.length = 0; selected = next; later.geometry = original; start.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    assert.deepEqual(calls, expected);
    assert.equal(f.renderer.info.render.triangles, triangles);
  }
  render(original, ['first', 'old'], 4);
  for (const attr of [original.attributes.position, original.index]) {
    attr.addUpdateRange(0, 1); attr.needsUpdate = true;
  }
  render(replacement, ['first', 'new'], 6);
  render(first.geometry, ['first'], 4);
  assert.deepEqual([original.attributes.position.updateRanges.length, original.index.updateRanges.length], [1, 1]);
  render(original, ['first', 'old'], 4);
  assert.deepEqual([original.attributes.position.updateRanges.length, original.index.updateRanges.length], [0, 0]);
  later.geometry = replacement; replacement.setDrawRange(0, 0);
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => draw.args[0]), [6, 6, 6, 12, 6, 6, 6, 6]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const count of [1, 12])
test(`one WebGL material keeps independent core and ShaderLib layouts in both draw orders (extra streams=${count})`, async t => {
  const f = await fixture(t), first = ordinaryMesh(f);
  f.renderer.sortObjects = false;
  for (let i = 0; i < count; i++) {
    const geometry = new T.PlaneGeometry();
    geometry.setAttribute('extra', geometry.attributes.position.clone());
    const second = new T.Mesh(geometry, first.material);
    second.frustumCulled = false; f.scene.add(second);
    t.after(() => geometry.dispose());
  }
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  f.scene.remove(first); f.scene.add(first);
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const draws = f.device.snapshots.flat().filter(draw => draw.streams.size);
  assert.deepEqual(draws.map(draw => draw.pipeline.vertex.entryPoint === 'vertex_main'), [true, ...Array(2 * count).fill(false), true]);
  assert.deepEqual(draws.map(draw => draw.args[0]), Array(2 * (count + 1)).fill(6));
});

test('queued WebGL ShaderLib draws upload the accepted built-in color and opacity', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {material, geometry} = mesh;
  geometry.setAttribute('extra', geometry.attributes.position.clone());
  for (const color of [0x00ffff, 0xff00ff]) {
    material.color.setHex(color);
    material.opacity = color === 0x00ffff ? .25 : .75;
    f.renderer.render(f.scene, f.camera);
  }
  material.color.setHex(0xffffff); material.opacity = 1;
  await drain(f.renderer);
  const {reflection} = f.renderer._programSupport.compile(material, mesh).program;
  const field = name => reflection.uniforms.find(uniform => uniform.name === name).offset;
  const packets = f.device.snapshots.flat().filter(draw => draw.streams.size).map(draw => {
    const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
    const bytes = draw.contents.get(resource.buffer);
    const offset = bytes.byteOffset + (resource.offset ?? 0) + (offsets[0] ?? 0);
    return [...new Float32Array(bytes.buffer, offset + field('diffuse'), 3),
      ...new Float32Array(bytes.buffer, offset + field('opacity'), 1)];
  });
  assert.deepEqual(packets, [[0, 1, 1, .25], [1, 0, 1, .75]]);
  assert.deepEqual([...material.color, material.opacity], [1, 1, 1, 1]);
});

test('queued WebGL ShaderLib draws choose the accepted variant, textures and raster state', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {material, geometry} = mesh;
  geometry.setAttribute('extra', geometry.attributes.position.clone());
  geometry.setAttribute('color', geometry.attributes.normal.clone().setXYZ(0, .125, 1, .75));
  const map = new T.DataTexture(new Uint8Array([0, 255, 255, 255]), 1, 1);
  map.needsUpdate = true; t.after(() => map.dispose());
  for (const mapped of [true, false, true]) {
    material.map = mapped ? map : null; material.vertexColors = mapped;
    material.transparent = mapped; material.side = mapped ? T.FrontSide : T.BackSide;
    material.colorWrite = mapped; material.depthWrite = !mapped; material.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
  }
  material.map = null; material.vertexColors = false; material.transparent = false;
  material.side = T.DoubleSide; material.needsUpdate = true;
  await drain(f.renderer);
  const packets = f.device.snapshots.flat().filter(draw => draw.streams.size).map(draw => {
    const {primitive, fragment, depthStencil} = draw.pipeline, target = fragment.targets[0];
    const textures = [...draw.groups.values()].flatMap(({group}) => group.entries).filter(entry => entry.resource?.texture);
    const vertexColor = [...draw.streams.values()].some(buffer => {
      const bytes = draw.contents.get(buffer);
      return new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0] === .125;
    });
    return [primitive.frontFace, primitive.cullMode, !!target.blend, target.writeMask,
      depthStencil.depthWriteEnabled, textures.length, vertexColor];
  });
  const withMap = ['ccw', 'back', true, 15, false, 1, true];
  assert.deepEqual(packets, [withMap, ['cw', 'back', false, 0, true, 0, false], withMap]);
  assert.equal(material.side, T.DoubleSide);
  assert.equal(material.map, null);
});

test('WebGL projects the current vertex slots without acknowledging replaced or removed buffers', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), geometry = new T.PlaneGeometry();
  const later = new T.Mesh(geometry, first.material), start = first.geometry.attributes.position;
  later.frustumCulled = false; f.scene.add(later); f.renderer.sortObjects = false;
  t.after(() => geometry.dispose());
  const old = geometry.attributes.position, extra = old.clone(), added = old.clone(), calls = [];
  const owner = new T.InterleavedBuffer(new Float32Array(16), 4);
  const position = new T.InterleavedBufferAttribute(owner, 3, 1);
  for (let i = 0; i < 4; i++) position.setXYZ(i, old.getX(i) + .25, old.getY(i), 0);
  geometry.setAttribute('extra', extra);
  for (const [attribute, name] of [[old, 'old'], [extra, 'removed'], [owner, 'new'], [added, 'added']])
    attribute.onUpload(() => calls.push(name));
  let swap = false;
  start.onUpload(() => {
    if (swap) geometry.setAttribute('position', position).deleteAttribute('extra').setAttribute('added', added);
  });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(calls, ['old', 'removed']);
  for (const attribute of [old, extra]) { attribute.addUpdateRange(0, 1); attribute.needsUpdate = true; }
  swap = true; start.needsUpdate = true; calls.length = 0;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(calls, ['new', 'added']);
  assert.deepEqual([old.updateRanges.length, extra.updateRanges.length], [1, 1]);
  const expected = [...owner.array];
  geometry.setAttribute('position', old); owner.array.fill(99);
  await drain(f.renderer);
  const draws = f.device.snapshots.flat().filter(draw => draw.streams.size);
  assert.deepEqual(draws.map(draw => draw.args[0]), [6, 6, 6, 6]);
  const last = draws.at(-1), slot = last.pipeline.vertex.buffers.findIndex(layout => layout.arrayStride === 16);
  const bytes = last.contents.get(last.streams.get(slot));
  assert.deepEqual([...new Float32Array(bytes.buffer, bytes.byteOffset, expected.length)], expected);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('a WebGL position upload can replace the following normal in the same geometry', async t => {
  const f = await fixture(t), {geometry} = ordinaryMesh(f), calls = [];
  const {position, normal} = geometry.attributes, next = normal.clone();
  normal.onUpload(() => calls.push('old'));
  position.onUpload(() => {
    calls.push('position');
    geometry.setAttribute('normal', next.onUpload(() => calls.push('new')));
  });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(calls, ['position', 'new']);
  await drain(f.renderer);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('upload visibility changes still apply when the group range is unchanged', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {geometry, material} = mesh;
  mesh.material = [material];
  geometry.addGroup(0, 3, 0);
  const position = geometry.attributes.position;
  position.onUpload(() => { material.visible = !material.visible; });
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.info.render.calls, 0);
  position.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.info.render.calls, 1);
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => draw.args[0]), [3]);
});

test('each mesh selects its own groups after upload and retains their ranges until draw', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), {geometry} = first;
  f.renderer.sortObjects = false;
  const green = new T.MeshBasicMaterial({color: 0x00ff00});
  first.material.color.setHex(0xff0000);
  first.material = [first.material, green];
  const trigger = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({visible: false}));
  const later = new T.Mesh(geometry, first.material);
  later.frustumCulled = trigger.frustumCulled = false;
  f.scene.add(trigger, later);
  t.after(() => { green.dispose(); trigger.geometry.dispose(); trigger.material.dispose(); });
  geometry.addGroup(0, 3, 0);
  const visits = [];
  geometry.attributes.position.onUpload(() => {
    visits.push('first');
    geometry.groups[0].materialIndex = 1;
  });
  trigger.geometry.attributes.position.onUpload(() => {
    visits.push('trigger');
    // The first mesh already selected green. Its range still refers to
    // this group, even when the next mesh sees a completely new list.
    Object.assign(geometry.groups[0], {start: 3, materialIndex: 0});
    geometry.clearGroups();
    geometry.addGroup(0, 6, 0);
  });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(visits, ['first', 'trigger']);
  assert.deepEqual([f.renderer.info.render.calls, f.renderer.info.render.triangles], [2, 3]);
  geometry.clearGroups();
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw, words}) => [draw.args[2], draw.args[0], ...words.slice(16, 19)]),
    [[3, 3, 0, 1, 0], [0, 6, 1, 0, 0]]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('a later upload can move an earlier group beyond the index without consuming the update', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {geometry} = mesh;
  mesh.material = [mesh.material];
  geometry.addGroup(0, 3, 0);
  const trigger = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({visible: false}));
  trigger.frustumCulled = false;
  f.scene.add(trigger);
  t.after(() => { trigger.geometry.dispose(); trigger.material.dispose(); });
  const owner = trigger.geometry.attributes.position;
  let start;
  owner.onUpload(() => { geometry.groups[0].start = start; });
  for (start of [0, 9, 3]) {
    if (start === 9) { geometry.index.addUpdateRange(0, 1); geometry.index.needsUpdate = true; }
    owner.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    assert.equal(f.renderer.info.render.calls, start === 9 ? 0 : 1);
    assert.equal(geometry.index.updateRanges.length, start === 9 ? 1 : 0);
  }
  geometry.groups[0].start = 0;
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => draw.args[2]), [0, 3]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('an upload can switch grouped materials on all users of one index', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {geometry} = mesh;
  const green = new T.MeshBasicMaterial({color: 0x00ff00}); t.after(() => green.dispose());
  mesh.material = [mesh.material, green];
  geometry.setIndex([...geometry.index.array, 0, 2, 1]);
  geometry.addGroup(0, 3, 0); geometry.addGroup(6, 3, 1);
  geometry.setDrawRange(0, 3);
  f.scene.add(new T.Mesh(geometry, mesh.material));
  let calls = 0;
  geometry.attributes.position.onUpload(() => { calls++; geometry.drawRange = {start: 6, count: 3}; });
  f.renderer.render(f.scene, f.camera);
  geometry.setDrawRange(0, 3);
  await drain(f.renderer);
  assert.equal(calls, 1);
  assert.deepEqual(rigidPackets(f.device).map(({draw, words}) => [draw.args[2], ...words.slice(16, 19)]),
    [[6, 0, 1, 0], [6, 0, 1, 0]]);
});

for (const grouped of [false, true])
test(`shared material visibility is chosen after each WebGL upload (grouped=${grouped})`, async t => {
  const f = await fixture(t), a = ordinaryMesh(f), material = a.material;
  const b = new T.Mesh(new T.PlaneGeometry(), material);
  b.frustumCulled = false; b.position.x = 2; f.scene.add(b);
  t.after(() => b.geometry.dispose());
  const visits = [];
  let left;
  for (const mesh of [a, b]) {
    if (grouped) { mesh.material = [material]; mesh.geometry.addGroup(0, 6, 0); }
    mesh.geometry.attributes.position.onUpload(() => {
      visits.push(mesh.id); material.visible = mesh === a ? left : !left;
    });
  }
  for (left of [true, false, true]) {
    material.visible = !left;
    for (const mesh of [a, b]) mesh.geometry.attributes.position.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    assert.deepEqual([material.visible, f.renderer.info.render.calls, f.renderer.info.render.triangles], [!left, 1, 2]);
    if (left && visits.length === 2) {
      a.geometry.index.addUpdateRange(0, 1); a.geometry.index.needsUpdate = true;
    } else assert.equal(a.geometry.index.updateRanges.length, left ? 0 : 1);
  }
  material.visible = false;
  await drain(f.renderer);
  assert.deepEqual(visits, [a.id, b.id, a.id, b.id, a.id, b.id]);
  assert.deepEqual(rigidPackets(f.device).map(({words}) => words.slice(0, 16)), [a, b, a].map(m => clipMatrix(f.camera, m)));
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('material visibility chosen by upload controls the derived wireframe without consuming the solid index', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {material, geometry} = mesh;
  const position = geometry.attributes.position, index = geometry.index;
  material.visible = false; material.wireframe = true;
  index.addUpdateRange(0, 1); index.needsUpdate = true;
  position.onUpload(() => { material.visible = !material.visible; });
  for (const lines of [6, 0]) {
    position.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    assert.equal(f.renderer.info.render.lines, lines);
  }
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => [draw.pipeline.primitive.topology, draw.args[0]]),
    [['line-list', 12]]);
  assert.deepEqual(index.updateRanges, [{start: 0, count: 1}]);
});

test('WebGL uploads select the wireframe at draw time and consume index ranges only on solid draws', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {geometry, material} = mesh;
  const {position} = geometry.attributes, {index} = geometry;
  position.onUpload(() => { material.wireframe = !material.wireframe; });
  for (const wire of [false, true, false]) {
    material.wireframe = !wire;
    position.needsUpdate = true;
    if (wire) { index.addUpdateRange(0, 1); index.needsUpdate = true; }
    f.renderer.render(f.scene, f.camera);
    const {triangles, lines} = f.renderer.info.render;
    assert.deepEqual([triangles, lines, index.updateRanges.length], wire ? [0, 6, 1] : [2, 0, 0]);
  }
  material.wireframe = true;
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => [draw.pipeline.primitive.topology, draw.args[0]]),
    [['triangle-list', 6], ['line-list', 12], ['triangle-list', 6]]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const late of [false, true])
test(`wireframe rebuilds when an upload advances the cached index version before draw (late=${late})`, async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {index, attributes} = mesh.geometry;
  mesh.material.wireframe = true;
  const first = [...index.array];
  const change = () => {
    if (attributes.position.version > 0) { index.array[0] = 3; index.needsUpdate = true; }
  };
  if (!late) attributes.position.onUpload(change);
  f.renderer.render(f.scene, f.camera);
  if (late) attributes.position.onUpload(change);
  attributes.position.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  const second = [...index.array];
  index.array.fill(0);
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => {
    const bytes = draw.contents.get(draw.index.buffer);
    return [...new Uint16Array(bytes.buffer, bytes.byteOffset, first.length * 2)];
  }), [wireEdges(first), wireEdges(second)]);
});

for (const selector of ['mesh', 'group', 'layers', 'culling', 'sphere'])
test(`WebGL upload callbacks select later ${selector} visibility before touching its buffers`, async t => {
  const f = await fixture(t), first = ordinaryMesh(f), group = new T.Group();
  const later = new T.Mesh(new T.PlaneGeometry(), first.material);
  later.frustumCulled = false; later.position.x = 1; group.add(later); f.scene.add(group);
  t.after(() => later.geometry.dispose());
  let show;
  const visits = [], a = first.geometry.attributes.position, b = later.geometry.attributes.position;
  if (selector === 'culling' || selector === 'sphere') {
    later.frustumCulled = true;
    later.geometry.boundingSphere = new T.Sphere(new T.Vector3(100, 0, 0), 1);
  }
  const set = value => {
    if (selector === 'layers') later.layers.set(value ? 0 : 1);
    else if (selector === 'culling') later.frustumCulled = !value;
    else if (selector === 'sphere') later.geometry.boundingSphere.center.x = value ? 0 : 100;
    else (selector === 'group' ? group : later).visible = value;
  };
  a.onUpload(() => { visits.push('first'); set(show); });
  b.onUpload(() => visits.push('later'));
  for (show of [false, true, false, true]) {
    visits.length = 0;
    set(!show);
    if (!show && f.renderer.info.render.frame) {
      b.addUpdateRange(0, 1);
      later.geometry.index.addUpdateRange(0, 1); later.geometry.index.needsUpdate = true;
    }
    a.needsUpdate = true; b.needsUpdate = true;
    f.renderer.render(f.scene, f.camera);
    assert.deepEqual(visits, show ? ['first', 'later'] : ['first']);
    assert.equal(f.renderer.info.render.triangles, show ? 4 : 2);
    const expected = f.renderer.info.render.frame === 3 ? 1 : 0;
    assert.deepEqual([b.updateRanges.length, later.geometry.index.updateRanges.length], [expected, expected]);
  }
  set(false);
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({words}) => words.slice(0, 16)),
    [first, first, later, first, first, later].map(mesh => clipMatrix(f.camera, mesh)));
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const stream of ['position', 'interleaved', 'instanceMatrix', 'instanceColor'])
test(`later frustum bounds stay lazy until a preceding ${stream} upload has run`, async t => {
  const f = await fixture(t), first = stream.startsWith('instance') ? f.mesh : ordinaryMesh(f);
  const later = new T.Mesh(new T.PlaneGeometry(), first.material);
  f.scene.add(later);
  t.after(() => later.geometry.dispose());
  const observed = [];
  let owner = first.isInstancedMesh ? first[stream] : first.geometry.attributes.position;
  if (stream === 'interleaved') {
    owner = new T.InterleavedBuffer(owner.array, 3);
    first.geometry.setAttribute('position', new T.InterleavedBufferAttribute(owner, 3, 0));
  }
  owner.onUpload(() => {
    observed.push(later.geometry.boundingSphere);
    later.visible = observed.length > 1;
  });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(observed, [null]);
  assert.equal(later.geometry.boundingSphere, null);
  assert.equal(f.renderer.info.memory.geometries, 1);
  const instances = first.isInstancedMesh ? first.count : 1;
  assert.equal(f.renderer.info.render.triangles, 2 * instances);
  owner.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(observed, [null, null]);
  assert.ok(later.geometry.boundingSphere?.isSphere);
  assert.equal(f.renderer.info.render.triangles, 2 * instances + 2);
  await drain(f.renderer);
  const [initial, ...revealed] = rigidPackets(f.device).map(({draw}) => draw.args[1]);
  assert.equal(initial, instances);
  assert.deepEqual(revealed.sort((a, b) => a - b), [1, instances]);
});

test('a warm offscreen draw honors a group revealed during an earlier vertex upload', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), group = new T.Group();
  const target = new T.WebGLRenderTarget(32, 32, {depthBuffer: false});
  const later = new T.Mesh(new T.PlaneGeometry(), first.material);
  later.frustumCulled = false; group.add(later); f.scene.add(group);
  t.after(() => { target.dispose(); later.geometry.dispose(); });
  const a = first.geometry.attributes.position;
  a.onUpload(() => { group.visible = !group.visible; });
  f.renderer.setRenderTarget(target);
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(rigidPackets(f.device).length, 1);
  a.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.info.render.triangles, 4);
  group.visible = false;
  await drain(f.renderer);
  assert.equal(rigidPackets(f.device).length, 3);
});

test('WebGL upload cannot hide an already projected parent or mask the layers of its children', async t => {
  const f = await fixture(t), first = ordinaryMesh(f);
  const child = new T.Mesh(first.geometry, first.material);
  child.frustumCulled = false; first.add(child);
  first.geometry.attributes.position.onUpload(() => { first.visible = false; first.layers.set(1); });
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.info.render.triangles, 4);
  first.visible = true;
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.info.render.triangles, 2);
  await drain(f.renderer);
  assert.equal(rigidPackets(f.device).length, 3);
});

test('revealing a wireframe shares vertices with its hidden solid sibling without charging its index', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), shared = new T.PlaneGeometry();
  const material = new T.MeshBasicMaterial({wireframe: true});
  const solid = new T.Mesh(shared, first.material), wire = new T.Mesh(shared, material);
  t.after(() => { shared.dispose(); material.dispose(); });
  solid.frustumCulled = wire.frustumCulled = false; wire.visible = false;
  f.scene.add(solid, wire);
  let visits = 0;
  first.geometry.attributes.position.onUpload(() => { solid.visible = false; wire.visible = true; });
  shared.attributes.position.onUpload(() => visits++);
  shared.index.addUpdateRange(0, 1); shared.index.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.equal(visits, 1);
  const vertices = g => Object.values(g.attributes).reduce((sum, a) => sum + a.array.byteLength, 0);
  assert.equal(f.renderer._passInstances.pendingBytes,
    vertices(first.geometry) + first.geometry.index.array.byteLength + vertices(shared) + 2 * shared.index.array.byteLength);
  await drain(f.renderer);
  assert.deepEqual(shared.index.updateRanges, [{start: 0, count: 1}]);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => draw.pipeline.primitive.topology), ['triangle-list', 'line-list']);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('WebGL projection runs a nested upload draw before the outer scene and keeps per-source counts', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), nested = new T.Scene(), visits = [];
  const add = (scene, label, x) => {
    const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
    mesh.position.x = x;
    scene.add(mesh);
    t.after(() => { mesh.geometry.dispose(); mesh.material.dispose(); });
    mesh.geometry.attributes.position.onUpload(() => visits.push([label, f.renderer.info.memory.geometries]));
    return mesh;
  };
  const inside = add(nested, 'nested', -.5), next = add(f.scene, 'next', .5);
  first.geometry.attributes.position.onUpload(() => {
    visits.push(['first', f.renderer.info.memory.geometries]);
    f.renderer.render(nested, f.camera);
    assert.deepEqual([f.renderer.info.render.frame, f.renderer.info.render.triangles], [1, 2]);
    first.material.color.setRGB(.5, .25, .75);
  });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(visits, [['first', 1], ['nested', 2], ['next', 3]]);
  assert.deepEqual([f.renderer.info.render.frame, f.renderer.info.render.triangles], [2, 4]);
  first.material.color.setRGB(0, 0, 0);
  await drain(f.renderer);
  assert.equal(visits.length, 3);
  assert.deepEqual(rigidPackets(f.device).map(({words}) => words.slice(0, 16)),
    [inside, first, next].map(mesh => clipMatrix(f.camera, mesh)));
  assert.deepEqual(rigidPackets(f.device)[1].words.slice(16, 19), [.5, .25, .75]);
});

test('an upload hook installed after render returns only observes the next upload', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), position = mesh.geometry.attributes.position;
  const gl = oracle(), reference = position.clone(), expected = [], calls = [], observed = [];
  gl.update(reference, 0);
  f.renderer.render(f.scene, f.camera);
  for (const owner of [position, reference]) {
    owner.array[0] = .75; owner.needsUpdate = true;
    owner.onUpload(function () { (owner === position ? calls : observed).push(this === owner); });
  }
  for (let i = 0; i < 2; i++) {
    if (i) { gl.update(reference, 0); f.renderer.render(f.scene, f.camera); }
    expected.push(new Float32Array(gl.get(reference).buffer.bytes.buffer)[0]);
    await drain(f.renderer);
    assert.deepEqual(calls, observed);
  }
  assert.deepEqual(calls, [true]);
  assert.deepEqual(rigidPackets(f.device).map(({draw}) => {
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
    return new Float32Array(draw.contents.get(draw.streams.get(slot)).buffer)[0];
  }), expected);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const stream of ['instanceMatrix', 'instanceColor'])
test(`queued ${stream} images survive upload hook installation and replacement`, async t => {
  const f = await fixture(t), attribute = f.mesh[stream], calls = [];
  const offset = stream === 'instanceColor' ? 0 : 12;
  for (const x of [0, .25, .5]) {
    attribute.array[offset] = x; attribute.needsUpdate = true;
    if (x) attribute.onUpload(function () { calls.push([x, this === attribute]); });
    f.renderer.render(f.scene, f.camera);
  }
  await drain(f.renderer);
  assert.deepEqual(calls, [[.25, true], [.5, true]]);
  assert.deepEqual(instanceDraws(f.device).map(d => (stream === 'instanceColor' ? d.color : d.matrix)[offset]), [0, .25, .5]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('cold ordinary WebGL renders retain each accepted world matrix and geometry selector', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), replacement = new T.BoxGeometry();
  t.after(() => replacement.dispose());
  const expected = [];
  mesh.position.x = .25; f.renderer.render(f.scene, f.camera); expected.push(clipMatrix(f.camera, mesh));
  mesh.geometry = replacement; mesh.position.x = .75; mesh.scale.x = -1;
  f.renderer.render(f.scene, f.camera); expected.push(clipMatrix(f.camera, mesh));
  mesh.position.x = 90; mesh.scale.x = 3; mesh.updateMatrixWorld(); mesh.geometry = null;
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.equal(packets.length, 2);
  assert.deepEqual(packets.map(({words}) => words.slice(0, 16)), expected);
  assert.deepEqual(packets.map(({draw}) => draw.args[0]), [6, 36]);
  assert.deepEqual(packets.map(({draw}) => draw.pipeline.primitive.frontFace), ['ccw', 'cw']);
  assert.equal(mesh.geometry, null); assert.equal(mesh.matrixWorld.elements[12], 90);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('queued rigid scenes preserve membership and material selectors after removal and insertion', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), blue = new T.MeshBasicMaterial({color: new T.Color(.25, .5, .75)});
  f.mesh.material.color.setRGB(.75, .5, .25);
  const next = new T.Mesh(mesh.geometry, blue); next.frustumCulled = false;
  const unrelated = new T.Mesh(mesh.geometry, new T.ShaderMaterial());
  t.after(() => { blue.dispose(); unrelated.material.dispose(); });
  mesh.position.x = .25; f.renderer.render(f.scene, f.camera);
  f.scene.remove(mesh); next.position.x = .75; f.scene.add(next); f.renderer.render(f.scene, f.camera);
  f.scene.clear(); f.scene.add(unrelated); mesh.material = blue; next.position.x = 90; next.updateMatrixWorld();
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.equal(packets.length, 2);
  assert.deepEqual(packets.map(({words}) => words.slice(16, 19)), [[.75, .5, .25], [.25, .5, .75]]);
  assert.deepEqual(packets.map(({words}) => words[12]), [.25, .75].map(x => Math.fround(x * f.camera.projectionMatrix.elements[0])));
  assert.deepEqual(f.scene.children, [unrelated]); assert.equal(mesh.material, blue);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('rigid snapshots preserve parent visibility, layers and group sorting for each accepted call', async t => {
  const f = await fixture(t), first = ordinaryMesh(f), material = new T.MeshBasicMaterial({color: new T.Color(.25, .5, .75), transparent: true});
  first.material.color.setRGB(.75, .5, .25); first.material.transparent = true;
  const second = new T.Mesh(first.geometry, material); second.frustumCulled = false;
  const a = new T.Group(), b = new T.Group(); a.add(first); b.add(second); f.scene.add(a, b);
  a.renderOrder = 1; b.renderOrder = 2; first.renderOrder = 20; second.renderOrder = 10;
  t.after(() => material.dispose());
  f.renderer.render(f.scene, f.camera);
  a.renderOrder = 2; b.renderOrder = 1; second.layers.disableAll();
  f.renderer.render(f.scene, f.camera);
  a.visible = false; b.visible = false; first.layers.disableAll();
  await drain(f.renderer);
  assert.deepEqual(rigidPackets(f.device).map(({words}) => words.slice(16, 19)),
    [[.75, .5, .25], [.25, .5, .75], [.75, .5, .25]]);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('rigid frustum selection and manual matrixWorld values stay attached to the accepted draw', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f);
  mesh.matrixAutoUpdate = false; mesh.matrixWorldAutoUpdate = false; mesh.frustumCulled = true;
  mesh.matrixWorld.makeTranslation(.25, 0, 0); f.renderer.render(f.scene, f.camera);
  const expected = clipMatrix(f.camera, mesh);
  mesh.matrixWorld.makeTranslation(100, 0, 0); f.renderer.render(f.scene, f.camera);
  mesh.matrixWorld.identity(); mesh.geometry.boundingSphere.center.set(99, 99, 99);
  await drain(f.renderer);
  const packets = rigidPackets(f.device); assert.equal(packets.length, 1);
  assert.deepEqual(packets[0].words.slice(0, 16), expected);
  assert.equal(mesh.matrixWorld.elements[12], 0);
});

test('mixed ordinary and instanced draws retain their independent accepted transforms', async t => {
  const f = await fixture(t), ordinary = new T.Mesh(f.mesh.geometry, f.mesh.material);
  ordinary.frustumCulled = false; f.scene.add(ordinary);
  ordinary.position.x = .25; f.mesh.position.x = -.25;
  f.renderer.render(f.scene, f.camera);
  const expected = clipMatrix(f.camera, ordinary);
  ordinary.position.x = 90; f.mesh.position.x = 80; f.scene.updateMatrixWorld();
  await drain(f.renderer);
  const packets = rigidPackets(f.device);
  assert.ok(packets.some(({words}) => words.every((value, index) => index >= 16 || value === expected[index])));
  assert.equal(instanceDraws(f.device).length, 1);
});

test('hooks introduced after an ordinary capture run on original source objects and camera', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f); f.renderer.render(f.scene, f.camera);
  let calls = 0;
  mesh.onBeforeRender = function (renderer, scene, camera, geometry) {
    calls++; assert.equal(this, mesh); assert.equal(renderer, f.renderer);
    assert.equal(scene, f.scene); assert.equal(camera, f.camera); assert.equal(geometry, mesh.geometry);
  };
  await drain(f.renderer); assert.equal(calls, 1);
  assert.equal(f.renderer._passInstances.pendingBytes, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

test('queued WebGL publishes matrices for projected render items before testing draw ranges', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), geometry = mesh.geometry;
  const hidden = new T.MeshBasicMaterial({visible: false});
  t.after(() => hidden.dispose());
  geometry.addGroup(0, 3, 0); geometry.setDrawRange(9, 3);
  const culled = new T.Mesh(geometry, mesh.material), unused = new T.Mesh(geometry, [hidden, mesh.material]);
  culled.position.x = 100; f.scene.add(culled, unused);
  mesh.scale.y = 2;
  f.renderer.render(f.scene, f.camera);
  assert.equal(mesh.modelViewMatrix.elements[14], -5);
  assert.equal(mesh.normalMatrix.elements[4], .5);
  for (const other of [culled, unused]) assert.ok(other.modelViewMatrix.equals(new T.Matrix4()));
  await drain(f.renderer);
  assert.equal(rigidPackets(f.device).length, 0);
});

for (const Type of [T.Mesh, T.LineSegments, T.Points])
test(`queued ${Type.name} source programs consume the accepted model-view matrices`, async t => {
  const f = await fixture(t), material = new T.ShaderMaterial({
    vertexShader: 'void main() { gl_PointSize = 2.0; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(0.25, 0.5, 0.75, 1.0); }',
  });
  const object = new Type(f.mesh.geometry, material); object.frustumCulled = false;
  if (Type === T.Points) object.geometry.setIndex(null);
  f.scene.remove(f.mesh); f.scene.add(object); t.after(() => material.dispose());
  const expected = [], positions = [];
  for (const x of [.25, .75]) {
    object.geometry.attributes.position.array[0] = x; object.geometry.attributes.position.needsUpdate = true;
    object.position.x = x; object.scale.y = 1 + x; f.renderer.render(f.scene, f.camera);
    const mv = new T.Matrix4().multiplyMatrices(f.camera.matrixWorldInverse, object.matrixWorld);
    assert.deepEqual(object.modelViewMatrix.elements, mv.elements);
    assert.deepEqual(object.normalMatrix.elements, new T.Matrix3().getNormalMatrix(mv).elements);
    expected.push(mv.elements.map(Math.fround));
    positions.push([...object.geometry.attributes.position.array]);
  }
  object.modelViewMatrix.identity(); object.normalMatrix.identity();
  object.position.x = 90; object.updateMatrixWorld(); object.geometry.attributes.position.array.fill(90);
  await drain(f.renderer);
  assert.ok(object.modelViewMatrix.equals(new T.Matrix4()));
  assert.ok(object.normalMatrix.equals(new T.Matrix3()));
  const {reflection} = f.renderer._programSupport.compile(material, object).program;
  const offset = reflection.uniforms.find(uniform => uniform.name === 'modelViewMatrix').offset;
  const matrices = f.device.snapshots.flat().filter(draw => draw.streams.size)
    .map(draw => {
      const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
      const bytes = draw.contents.get(resource.buffer);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + (resource.offset ?? 0) + (offsets[0] ?? 0) + offset, 16)];
    });
  assert.deepEqual(matrices, expected);
  assert.deepEqual(f.device.snapshots.flat().filter(draw => draw.streams.size).map(draw => {
    const location = reflection.attributes.find(attribute => attribute.name === 'position').location;
    const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === location));
    const bytes = draw.contents.get(draw.streams.get(slot));
    return [...new Float32Array(bytes.buffer, bytes.byteOffset, positions[0].length)];
  }), positions);
  assert.equal(f.renderer._materialCaptureValues, 0);
});
function oracle() {
  let bound;
  return WebGLAttributes({createBuffer: () => ({}), bindBuffer(_target, buffer) { bound = buffer; },
    bufferData(_target, array) { bound.bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength).slice(); },
    bufferSubData(_target, offset, array, start = 0, count = 0) {
      bound.bytes.set(new Uint8Array(array.buffer, array.byteOffset + 4 * start, 4 * (count || array.length - start)), offset);
    }, deleteBuffer() {}});
}

test('queued Studio views keep original instance indices and the captured frustum policy',async t=>{
  const Studio=createWebGLRendererClass(T,{visualPreset:'studio',forwardStudio:true});
  const {renderer,scene,camera,mesh,device}=await fixture(t,Studio);
  scene.remove(mesh);
  const boxes=new T.InstancedMesh(new T.BoxGeometry(),new T.MeshStandardMaterial(),768);
  scene.add(boxes);
  t.after(()=>{boxes.geometry.dispose();boxes.material.dispose();boxes.dispose();});
  for(let i=0;i<boxes.count;i++){
    boxes.setMatrixAt(i,new T.Matrix4().makeTranslation(10*(Math.floor(i/128)-2),0,0));
    boxes.setColorAt(i,new T.Color(i/768,1,0));
  }
  renderer.toneMapping=T.NeutralToneMapping;
  renderer.render(scene,camera);
  camera.position.x=10;renderer.render(scene,camera);
  boxes.frustumCulled=false;
  await drain(renderer);
  renderer.render(scene,camera);await drain(renderer);
  const rows=()=>device.snapshots.flat().filter(d=>d.args[0]===36).map(d=>d.args);
  assert.deepEqual(rows(),[[36,128,0,0,256],[36,128,0,0,384],[36,768,0,0,0]]);
  // A custom vertex hook can move a source box across the frustum.
  boxes.frustumCulled=true;
  boxes.material.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','vec3 transformed = position + vec3(10.,0.,0.);');
  };
  boxes.material.needsUpdate=true;
  renderer.render(scene,camera);await drain(renderer);
  assert.deepEqual(rows().at(-1),[36,768,0,0,0]);
});

for (const warm of [false, true])
test(`WebGL projection accepts matrix then color between two meshes (warm=${warm})`, async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t);
  const next = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  scene.add(next);
  t.after(() => { next.geometry.dispose(); next.material.dispose(); });
  if (warm) { renderer.render(scene, camera); await drain(renderer); }
  const matrix = mesh.instanceMatrix, color = mesh.instanceColor, events = [];
  for (const [key, attribute] of [['vertex', mesh.geometry.attributes.position], ['matrix', matrix],
      ['color', color], ['next', next.geometry.attributes.position]]) {
    attribute.onUpload(function () {
      assert.equal(this, attribute);
      events.push([key, renderer.info.memory.geometries, this.updateRanges.length]);
      if (key === 'matrix') color.array[0] = .125;
    });
    attribute.needsUpdate = true;
  }
  matrix.array[12] = 2;
  renderer.render(scene, camera);
  assert.deepEqual(events, [['vertex', warm ? 2 : 1, 0], ['matrix', warm ? 2 : 1, 0],
    ['color', warm ? 2 : 1, 0], ['next', 2, 0]]);
  matrix.array[12] = 9; color.array[0] = .75;
  renderer.render(scene, camera);
  assert.equal(events.length, 4);
  await drain(renderer);
  assert.deepEqual(instanceDraws(device).slice(-2).map(d => [d.matrix[12], d.color[0]]), [[2, .125], [2, .125]]);
  matrix.array[13] = 3; matrix.addUpdateRange(13, 1); matrix.needsUpdate = true;
  color.array[1] = .25; color.addUpdateRange(1, 1); color.needsUpdate = true;
  renderer.render(scene, camera);
  assert.deepEqual(events.slice(4), [['matrix', 2, 0], ['color', 2, 0]]);
  await drain(renderer);
  const last = instanceDraws(device).at(-1);
  assert.deepEqual([last.matrix[12], last.matrix[13], last.color[0], last.color[1]], [2, 3, .125, .25]);
});

test('transferred WebGL instance arrays keep accepted bytes until a new upload request', async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t);
  const matrix = mesh.instanceMatrix, color = mesh.instanceColor;
  matrix.array[12] = .25; color.array[0] = .375; mesh.computeBoundingSphere();
  const moved = [];
  for (const attribute of [matrix, color]) attribute.onUpload(function () {
    moved.push(structuredClone(this.array, {transfer: [this.array.buffer]}));
  });
  renderer.render(scene, camera);
  assert.deepEqual([matrix.array.byteLength, color.array.byteLength], [0, 0]);
  moved[0][12] = .75; moved[1][0] = .875;
  renderer.render(scene, camera); await drain(renderer);
  renderer.render(scene, camera); await drain(renderer);
  assert.equal(moved.length, 2);
  matrix.array = moved[0]; color.array = moved[1];
  matrix.needsUpdate = color.needsUpdate = true;
  renderer.render(scene, camera); await drain(renderer);
  assert.equal(moved.length, 4);
  assert.deepEqual(instanceDraws(device).map(d => [d.matrix[12], d.color[0]]),
    [[.25, .375], [.25, .375], [.25, .375], [.75, .875]]);
});

for (const dispose of [false, true])
test(`WebGL instance upload retries after a color exception and CPU release (dispose=${dispose})`, async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t);
  const matrix = mesh.instanceMatrix, color = mesh.instanceColor;
  const a = matrix.array, b = color.array, events = [], error = new Error('color upload');
  a[12] = .25;
  mesh.computeBoundingSphere();
  matrix.onUpload(function () { events.push('matrix'); this.array = null; });
  color.onUpload(function () {
    events.push('color');
    if (events.length === 2) throw error;
    this.array = null;
  });
  assert.throws(() => renderer.render(scene, camera), e => e === error);
  assert.equal(renderer._passInstances.pendingBytes, 0);
  assert.equal(renderer._materialCaptureValues, 0);
  if (dispose) {
    mesh.dispose();
    matrix.array = a.slice();
    matrix.array[12] = .75;
  }
  a.fill(9); b[0] = .375;
  renderer.render(scene, camera);
  const expected = dispose ? ['matrix', 'color', 'matrix', 'color'] : ['matrix', 'color', 'color'];
  assert.deepEqual(events, expected);
  assert.equal(color.array, null);
  b.fill(7);
  renderer.render(scene, camera);
  await drain(renderer);
  renderer.render(scene, camera);
  await drain(renderer);
  assert.deepEqual(events, expected);
  assert.deepEqual(instanceDraws(device).map(d => [d.matrix[12], d.color[0]]),
    Array(3).fill([dispose ? .75 : .25, .375]));
});

test('WebGL instance upload precedes lazy sort bounds and selects color after the matrix callback', async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t), events = [];
  mesh.instanceColor.onUpload(() => events.push('abandoned'));
  mesh.instanceMatrix.onUpload(() => {
    events.push(mesh.boundingSphere);
    mesh.instanceColor = null;
    mesh.setColorAt(0, new T.Color(.25, .5, .75));
    mesh.instanceColor.onUpload(function () {
      events.push(this === mesh.instanceColor);
      this.array = null;
    });
  });
  renderer.render(scene, camera);
  assert.deepEqual(events, [null, true]);
  assert.equal(mesh.instanceColor.array, null);
  assert.ok(mesh.boundingSphere);
  await drain(renderer);
  renderer.render(scene, camera); await drain(renderer);
  assert.deepEqual(events, [null, true]);
  assert.deepEqual(instanceDraws(device).map(draw => draw.color[0]), [.25, .25]);
});

test('WebGL instance upload cannot hide a missing CPU matrix from the sort that follows it', async t => {
  const {renderer, scene, camera, mesh} = await fixture(t);
  mesh.instanceMatrix.onUpload(function () { this.array = null; });
  assert.throws(() => renderer.render(scene, camera), TypeError);
  assert.ok(mesh.boundingSphere.isEmpty());
  assert.equal(renderer._passInstances.pendingBytes, 0);
  assert.equal(renderer._materialCaptureValues, 0);
});

test('warm WebGL instances submit immediately across captured and live upload histories', async t => {
  const {renderer, mesh, scene, camera, device} = await fixture(t);
  renderer.render(scene, camera); await drain(renderer);
  const bridge = renderer._dispatcher.entry(scene).bridge, prepared = bridge.diagnostics.prepareVersion;
  const matrix = mesh.instanceMatrix, color = mesh.instanceColor;
  const resident = matrix.array.byteLength + color.array.byteLength;
  const original = instanceDraws(device).at(-1);
  assert.equal(bridge.diagnostics.instanceBytes, resident);
  const live = () => {
    const before = device.snapshots.length;
    renderer.render(scene, camera);
    assert.equal(device.snapshots.length, before + 1, 'a prepared instance must not defer to another prepare()');
    assert.equal(bridge.diagnostics.prepareVersion, prepared);
    assert.equal(bridge.diagnostics.instanceBytes, resident, 'reuse the accepted matrix and color buffers');
    const draw = instanceDraws(device).at(-1);
    assert.equal(draw.matrixBuffer, original.matrixBuffer);
    return draw;
  };
  mesh.count = 2; matrix.array[12] = 90; color.array[0] = .875;
  matrix.array[13] = .75; matrix.addUpdateRange(13, 1); matrix.needsUpdate = true;
  const first = live();
  assert.deepEqual([first.count, first.matrix[12], first.matrix[13], first.color[0]], [2, 0, .75, 1]);
  assert.equal(matrix.updateRanges.length, 0);
  assert.match(bridge.getShader(mesh, mesh.material)?.vertexShader ?? '', /@vertex/, 'inspect the prepared public mesh');
  color.array[1] = .125; color.addUpdateRange(1, 1); color.needsUpdate = true;
  renderThreePassScene(renderer, scene, camera);
  mesh.count = 1; color.array[1] = .625;
  await drain(renderer);
  const captured = instanceDraws(device).at(-1);
  assert.deepEqual([captured.count, captured.matrix[13], captured.color[0], captured.color[1]], [2, .75, 1, .125]);
  const next = live();
  assert.deepEqual([next.count, next.matrix[12], next.color[1]], [1, 0, .125]);
  assert.equal(mesh.instanceMatrix, matrix); assert.equal(mesh.instanceColor, color);
  mesh.dispose();
  renderer.render(scene, camera); await drain(renderer);
  const fresh = instanceDraws(device).at(-1);
  assert.deepEqual([fresh.matrix[12], fresh.color[1]], [90, .625], 'disposal starts a new residency');
});

test('a nested captured instance draw cannot overwrite an outer live buffer', async t => {
  const {renderer, mesh, scene, camera, device} = await fixture(t);
  renderer.render(scene, camera); await drain(renderer);
  renderer.render(scene, camera);
  const outer = instanceDraws(device).at(-1).matrixBuffer;
  const {history} = renderer._passInstances, finish = history.beginPrivateSubmission();
  try {
    mesh.instanceMatrix.array[12] = 2; mesh.instanceMatrix.needsUpdate = true;
    renderThreePassScene(renderer, scene, camera);
    const nested = instanceDraws(device).at(-1);
    assert.notEqual(nested.matrixBuffer, outer);
    assert.equal(nested.matrix[12], 2);
    assert.equal(new Float32Array(outer.data)[12], 0);
    assert.equal(outer.destroyed, false);
  } finally { finish(); }
  renderer.render(scene, camera); await drain(renderer);
  assert.equal(instanceDraws(device).at(-1).matrix[12], 2);
});

test('a second instance owner uploads the matrix requested by the first color callback', async t => {
  const {renderer, scene, camera, mesh, device} = await fixture(t), events = [];
  const other = new T.InstancedMesh(mesh.geometry, mesh.material, 3);
  const matrix = other.instanceMatrix = mesh.instanceMatrix;
  other.instanceColor = mesh.instanceColor;
  other.frustumCulled = false; scene.add(other);
  t.after(() => other.dispose());
  matrix.onUpload(() => events.push(matrix.version));
  mesh.instanceColor.onUpload(() => {
    events.push('color');
    matrix.array[12] = 2; matrix.addUpdateRange(12, 1); matrix.needsUpdate = true;
  });
  renderer.render(scene, camera);
  assert.deepEqual(events, [0, 'color', 1]);
  assert.deepEqual(matrix.updateRanges, []);
  matrix.array[12] = 7;
  await drain(renderer);
  assert.deepEqual(instanceDraws(device).map(d => d.matrix[12]), [2, 2]);
});

test('live instances sharing arrays can change selectors independently and invalidate the color layout', async t => {
  const {renderer, mesh, scene, camera, device} = await fixture(t);
  const other = new T.InstancedMesh(mesh.geometry, mesh.material, 3);
  other.instanceColor = mesh.instanceColor; other.instanceMatrix = mesh.instanceMatrix;
  other.frustumCulled = false; other.count = 1; other.renderOrder = 1; scene.add(other);
  t.after(() => other.dispose());
  renderer.render(scene, camera); await drain(renderer);
  const bridge = renderer._dispatcher.entry(scene).bridge, prepared = bridge.diagnostics.prepareVersion;
  mesh.instanceColor.array[0] = .375; mesh.instanceColor.needsUpdate = true;
  renderer.render(scene, camera);
  const colors = () => instanceDraws(device).slice(-2).map(d => [d.count, d.color?.[0]]);
  assert.deepEqual(colors(), [[3, .375], [1, .375]]);
  other.instanceColor = mesh.instanceColor.clone(); other.instanceColor.array[0] = .75;
  renderer.render(scene, camera);
  assert.deepEqual(colors(), [[3, .375], [1, .75]]);
  assert.equal(bridge.diagnostics.prepareVersion, prepared);
  other.instanceColor = null;
  renderer.render(scene, camera); await drain(renderer);
  assert.deepEqual(colors(), [[3, .375], [1, undefined]]);
  assert.ok(bridge.diagnostics.prepareVersion > prepared, 'removing a stream changes the layout');
});

test('ordinary and verified pass draws retain queued counts, colors and matrix upload history', async t => {
  const f = await fixture(t), {renderer, mesh, scene, camera} = f;
  renderer.render(scene, camera); await drain(renderer);
  mesh.count = 2; mesh.instanceMatrix.array[12] = 90; mesh.instanceColor.array[0] = .875;
  renderThreePassScene(renderer, scene, camera);
  mesh.count = 1; mesh.instanceMatrix.array[13] = .75;
  mesh.instanceMatrix.addUpdateRange(13, 1); mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.array[1] = .125; mesh.instanceColor.addUpdateRange(1, 1); mesh.instanceColor.needsUpdate = true;
  renderThreePassScene(renderer, scene, camera);
  mesh.count = 0; renderer.render(scene, camera);
  mesh.count = 3; mesh.instanceMatrix.array.fill(99); mesh.instanceColor.array.fill(99);
  await drain(renderer);
  const draws = instanceDraws(f.device);
  assert.deepEqual(draws.map(draw => draw.count), [3, 2, 1, 0]);
  assert.equal(draws[1].matrix[12], 0, 'versionless edits stay CPU-only after the ordinary upload');
  assert.equal(draws[1].color[0], 1);
  assert.equal(draws[2].matrix[12], 0); assert.equal(draws[2].matrix[13], .75);
  assert.equal(draws[2].color[0], 1); assert.equal(draws[2].color[1], .125);
  assert.equal(renderer._passInstances.pendingBytes, 0); assert.equal(renderer._materialCaptureValues, 0);
});

test('a cold ordinary draw keeps its inputs when a newer verified draw queues before preparation', async t => {
  const f = await fixture(t); f.renderer.render(f.scene, f.camera);
  f.mesh.count = 2; f.mesh.instanceMatrix.array[12] = 2; f.mesh.instanceMatrix.needsUpdate = true;
  f.mesh.instanceColor.array[0] = .5; f.mesh.instanceColor.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.mesh.count = 0; f.mesh.instanceMatrix.array.fill(99); f.mesh.instanceColor.array.fill(99);
  await drain(f.renderer);
  assert.deepEqual(instanceDraws(f.device).map(draw => [draw.count, draw.matrix[12], draw.color[0]]), [[3, 0, 1], [2, 2, .5]]);
});

test('shared raw and captured histories match pinned WebGLAttributes partial ranges and callback release', () => {
  const device = geometryDevice(), mesh = new T.InstancedMesh(new T.BufferGeometry(), new T.MeshBasicMaterial(), 3);
  const history = createWebGLInstanceHistory(), source = mesh.instanceMatrix;
  const reference = source.clone(), gl = oracle(); gl.update(reference, 0);
  const owner = createGpuInstanceAttributes(device, mesh, {instanceHistory: history});
  source.array[12] = reference.array[12] = 9;
  assert.deepEqual(history.capture(source), new Float32Array(gl.get(reference).buffer.bytes.buffer));
  for (const attribute of [source, reference]) {
    attribute.array[13] = 7; attribute.array[14] = 8; attribute.array[15] = 6;
    attribute.addUpdateRange(13, 1); attribute.addUpdateRange(15, 1); attribute.needsUpdate = true;
  }
  const sourceRange = source.updateRanges[0], referenceRange = reference.updateRanges[0];
  gl.update(reference, 0); const accepted = history.capture(source); owner.update();
  assert.deepEqual(sourceRange, referenceRange, 'retained range-object aliases observe the pinned in-place merge');
  assert.deepEqual(sourceRange, {start: 13, count: 3});
  assert.deepEqual(source.updateRanges, reference.updateRanges);
  assert.deepEqual(new Uint8Array(accepted.buffer), gl.get(reference).buffer.bytes);
  assert.deepEqual(new Uint8Array(owner.vertexBuffer.data), gl.get(reference).buffer.bytes);
  for (const attribute of [source, reference]) { attribute.array[20] = 11; attribute.addUpdateRange(20, 0); attribute.needsUpdate = true; }
  owner.update(); gl.update(reference, 0);
  assert.deepEqual(history.capture(source), new Float32Array(gl.get(reference).buffer.bytes.buffer));
  const nextOwner = createGpuInstanceAttributes(device, mesh, {instanceHistory: history});
  assert.deepEqual(new Uint8Array(nextOwner.vertexBuffer.data), gl.get(reference).buffer.bytes);
  source.onUpload(function () { this.array = null; }); source.needsUpdate = true; owner.update(); owner.update();
  assert.equal(instanceAttributesSnapshot(owner, device).instanceCount, 3);
  owner.dispose(); nextOwner.dispose(); history.dispose();
});

test('actual pinned SSAA submits every accepted instance sample after source changes and disposal', async t => {
  const f = await fixture(t), pass = new SSAARenderPass(f.scene, f.camera);
  const read = new T.WebGLRenderTarget(32, 32), write = read.clone();
  t.after(() => { pass.dispose(); read.dispose(); write.dispose(); }); pass.sampleLevel = 2;
  pass.render(f.renderer, write, read);
  f.mesh.count = 0; f.mesh.instanceMatrix.array.fill(99); f.mesh.instanceColor = null;
  f.mesh.dispose(); f.scene.clear();
  await drain(f.renderer);
  const draws = instanceDraws(f.device);
  assert.equal(draws.length, 4); assert.ok(draws.every(draw => draw.count === 3 && draw.matrix[0] === 1 && draw.color[0] === 1));
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('queued automatic LOD submits source-selected instance streams without replaying public updates', async t => {
  const lod = new T.LOD(), oracle = new T.LOD(), sourceUpdate = T.LOD.prototype.update; let updates = 0;
  T.LOD.prototype.update = function (camera) { if (Object.getPrototypeOf(this) === lod) updates++; return sourceUpdate.call(this, camera); };
  t.after(() => { T.LOD.prototype.update = sourceUpdate; });
  const f = await fixture(t, createWebGLRendererClass(T, {maxDraws: 64, maxBindings: 64}));
  const far = new T.InstancedMesh(f.mesh.geometry, f.mesh.material, 2); far.frustumCulled = false;
  f.scene.remove(f.mesh); lod.addLevel(f.mesh, 0); lod.addLevel(far, 10, .2); f.scene.add(lod);
  oracle.addLevel(new T.Object3D(), 0); oracle.addLevel(new T.Object3D(), 10, .2);
  t.after(() => far.dispose());
  const expected = [];
  for (const [index, distance] of [5, 12, 9, 7].entries()) {
    f.camera.position.z = distance; f.camera.updateMatrixWorld(); sourceUpdate.call(oracle, f.camera);
    f.mesh.setMatrixAt(0, new T.Matrix4().makeTranslation(index, 0, 0)); f.mesh.instanceMatrix.needsUpdate = true;
    far.setMatrixAt(0, new T.Matrix4().makeTranslation(index + 10, 0, 0)); far.instanceMatrix.needsUpdate = true;
    renderThreePassScene(f.renderer, f.scene, f.camera);
    const level = oracle.getCurrentLevel(); assert.equal(lod.getCurrentLevel(), level);
    assert.equal(updates, index + 1, 'source selection takes effect synchronously at acceptance');
    expected.push({count: level ? 2 : 3, translation: index + level * 10});
  }
  f.camera.position.z = 99; lod.position.x = 99; lod.levels.reverse(); lod._currentLevel = 77;
  f.mesh.visible = far.visible = true; f.mesh.count = far.count = 0;
  f.mesh.instanceMatrix.array.fill(99); far.instanceMatrix.array.fill(99); f.scene.clear();
  await drain(f.renderer);
  assert.deepEqual(instanceDraws(f.device).map(draw => ({count: draw.count, translation: draw.matrix[12]})), expected);
  assert.equal(updates, 4); assert.equal(lod.getCurrentLevel(), 77); assert.ok(f.mesh.visible && far.visible);
  assert.equal(f.renderer._passInstances.pendingBytes, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

test('a full render FIFO refuses the next LOD selection without publishing its visibility or current level', async t => {
  const f = await fixture(t, createWebGLRendererClass(T, {maxDraws: 64, maxBindings: 64, maxPendingRenders: 1}));
  const lod = new T.LOD(), far = new T.InstancedMesh(f.mesh.geometry, f.mesh.material, 2); far.frustumCulled = false;
  f.scene.remove(f.mesh); lod.addLevel(f.mesh, 0); lod.addLevel(far, 10, .2); f.scene.add(lod); t.after(() => far.dispose());
  renderThreePassScene(f.renderer, f.scene, f.camera);
  assert.equal(lod.getCurrentLevel(), 0); assert.equal(far.visible, false);
  f.camera.position.z = 12;
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), {code: 'F3D_RENDERER_LIMIT'});
  assert.equal(lod.getCurrentLevel(), 0); assert.equal(f.mesh.visible, true); assert.equal(far.visible, false);
  await drain(f.renderer);
  assert.deepEqual(instanceDraws(f.device).map(draw => draw.count), [3]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

test('global LOD prototype changes after facade creation are refused before capture and queued preparation', async t => {
  const f = await fixture(t), lod = new T.LOD(); f.scene.remove(f.mesh); lod.addLevel(f.mesh, 0); f.scene.add(lod);
  const sourceUpdate = T.LOD.prototype.update; let calls = 0;
  t.after(() => { T.LOD.prototype.update = sourceUpdate; });
  const callback = function () { calls++; };
  T.LOD.prototype.update = callback;
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(calls, 0); assert.equal(f.device.submissions.length, 0);
  T.LOD.prototype.update = sourceUpdate;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  T.LOD.prototype.update = callback;
  await assert.rejects(drain(f.renderer), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(calls, 0); assert.equal(instanceDraws(f.device).length, 0);
  assert.equal(f.renderer._passInstances.pendingBytes, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

test('verified shader overrides consume captured instances through the source-program path', async t => {
  const f = await fixture(t), material = new T.ShaderMaterial({
    vertexShader: 'varying vec3 instanceTint; void main() { instanceTint = instanceColor; gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0); }',
    fragmentShader: 'varying vec3 instanceTint; void main() { gl_FragColor = vec4(instanceTint, 1.0); }',
  });
  t.after(() => material.dispose()); f.scene.overrideMaterial = material;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.mesh.count = 1; f.mesh.instanceMatrix.array[12] = .5; f.mesh.instanceMatrix.needsUpdate = true;
  f.mesh.instanceColor.array[0] = .25; f.mesh.instanceColor.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.scene.overrideMaterial = null; f.mesh.count = 0; f.mesh.instanceMatrix.array.fill(99); f.mesh.instanceColor.array.fill(99);
  await drain(f.renderer);
  const draws = instanceDraws(f.device);
  assert.deepEqual(draws.map(draw => draw.count), [3, 1]);
  assert.deepEqual(draws.map(draw => [draw.matrix[12], draw.color[0]]), [[0, 1], [.5, .25]]);
  assert.ok(f.device.snapshots.flat().some(draw => draw.pipeline.fragment.module.code.includes('instanceTint')));
});

test('culled and hidden instances do not acknowledge uploads, and shared streams retain the selected bytes', async t => {
  const f = await fixture(t), second = new T.InstancedMesh(f.mesh.geometry, f.mesh.material, 3);
  second.instanceMatrix = f.mesh.instanceMatrix; second.instanceColor = f.mesh.instanceColor;
  second.visible = false; f.scene.add(second);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  f.mesh.visible = false; f.mesh.instanceMatrix.array[12] = 4; f.mesh.instanceMatrix.addUpdateRange(12, 1); f.mesh.instanceMatrix.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  assert.equal(f.mesh.instanceMatrix.updateRanges.length, 1);
  f.mesh.visible = true; renderThreePassScene(f.renderer, f.scene, f.camera);
  f.mesh.visible = false; second.visible = true; f.mesh.instanceMatrix.array[12] = 99;
  await drain(f.renderer);
  const draws = instanceDraws(f.device);
  assert.equal(draws.length, 2); assert.equal(draws[1].matrix[12], 4);
  assert.equal(f.mesh.instanceMatrix.updateRanges.length, 0); second.dispose();
});

test('verified instance capture refuses unsupported hooks and morphs without consuming source ranges', async t => {
  const f = await fixture(t); let calls = 0;
  const a = f.mesh.instanceMatrix; a.addUpdateRange(0, 1); a.needsUpdate = true;
  a.onUpload(() => { calls++; });
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(calls, 0); assert.equal(a.updateRanges.length, 1); assert.equal(f.device.submissions.length, 0);
  a.onUpload(T.BufferAttribute.prototype.onUploadCallback); f.mesh.morphTexture = new T.DataTexture(new Float32Array(4), 1, 1);
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(a.updateRanges.length, 1); f.mesh.morphTexture.dispose(); f.mesh.morphTexture = null;
});

test('automatic LOD capture preserves the optional path and late hook identities', async t => {
  const f = await fixture(t), lod = new T.LOD(); f.scene.remove(f.mesh); lod.addLevel(f.mesh, 0); f.scene.add(lod);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(instanceDraws(f.device).length, 1);
  // Warm swap from LOD to direct mesh executes synchronously (matching upstream WebGLRenderer).
  f.scene.remove(lod); f.scene.add(f.mesh);
  f.renderer.render(f.scene, f.camera);
  assert.equal(instanceDraws(f.device).length, 2);
  // An unprepared scene defers through optional capture and preserves late hook identities.
  const queuedScene = new T.Scene();
  queuedScene.add(f.mesh);
  f.renderer.render(queuedScene, f.camera);
  let calls = 0;
  f.mesh.onBeforeRender = function (_renderer, _scene, camera) { calls++; assert.equal(this, f.mesh); assert.equal(camera, f.camera); };
  await drain(f.renderer); assert.equal(calls, 1);
  f.mesh.onBeforeRender = T.Object3D.prototype.onBeforeRender; queuedScene.remove(f.mesh); lod.add(f.mesh); f.scene.add(lod);
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  assert.equal(instanceDraws(f.device).length, 4);
  assert.equal(f.renderer._passInstances.pendingBytes, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

test('optional shared history capacity preserves ordinary uploads and refuses unavailable capture history', () => {
  const device = geometryDevice(), history = createWebGLInstanceHistory({maxBytes: 64, maxAttributes: 1});
  const a = new T.InstancedMesh(new T.BufferGeometry(), new T.MeshBasicMaterial(), 1);
  const b = new T.InstancedMesh(a.geometry, a.material, 1);
  const first = createGpuInstanceAttributes(device, a, {instanceHistory: history});
  const second = createGpuInstanceAttributes(device, b, {instanceHistory: history});
  b.instanceMatrix.array[12] = 3; b.instanceMatrix.needsUpdate = true; second.update();
  assert.equal(new Float32Array(second.vertexBuffer.data)[12], 3);
  assert.equal(history.bytes, 64);
  assert.throws(() => history.capture(b.instanceMatrix), {code: 'GEOMETRY_GPU_HISTORY'});
  first.dispose(); second.dispose(); history.dispose();
});

test('version-0 InstancedMesh morphTexture captures empty zero descriptor without THREE_TEXTURE_NOT_READY', async t => {
  const f = await fixture(t);
  const pos = f.mesh.geometry.attributes.position;
  f.mesh.geometry.morphAttributes.position = [new T.BufferAttribute(new Float32Array(pos.count * 3), 3)];
  f.mesh.geometry.morphTargetsRelative = true;
  const dummy = new T.Mesh(f.mesh.geometry);
  dummy.morphTargetInfluences[0] = 0.5;
  f.mesh.setMorphAt(0, dummy);
  assert.equal(f.mesh.morphTexture.version, 0);
  t.after(() => f.mesh.morphTexture?.dispose());
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(f.mesh.morphTexture.version, 0, 'must not bump public texture version implicitly');
  renderThreePassScene(f.renderer, f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('ordinary queued rigid capture skips invisible indexed materials without failing geometry shape validation', async t => {
  const f = await fixture(t);
  ordinaryMesh(f);
  const hiddenGeo = new T.PlaneGeometry(4, 4), hiddenMat = new T.MeshBasicMaterial({visible: false});
  const hidden = new T.Mesh(hiddenGeo, hiddenMat);
  hidden.frustumCulled = false;
  f.scene.add(hidden);
  t.after(() => { hiddenGeo.dispose(); hiddenMat.dispose(); });

  // Cold ordinary render queues a non-required rigid geometry capture; the
  // invisible indexed plane must be gated out cleanly instead of throwing
  // GEOMETRY_GPU_SHAPE on its uncaptured index buffer.
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const firstDraws = f.device.snapshots.flat().length;
  assert.equal(firstDraws, 1, 'only the visible mesh should draw while hiddenMat.visible is false');

  // Revealing the material later captures and draws the indexed plane cleanly.
  hiddenMat.visible = true;
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const secondDraws = f.device.snapshots.flat().length - firstDraws;
  assert.equal(secondDraws, 2, 'both meshes should draw once hiddenMat.visible becomes true');

  // Unreferenced visible slots in a multi-material array (only invisible group 1 referenced)
  // and out-of-bounds empty drawRanges must also skip preparing uncaptured index buffers.
  const multiGeo = new T.PlaneGeometry(2, 2);
  multiGeo.clearGroups(); multiGeo.addGroup(0, 6, 1);
  const unrefMat = new T.MeshBasicMaterial({visible: true}), hiddenGroupMat = new T.MeshBasicMaterial({visible: false});
  const multiMesh = new T.Mesh(multiGeo, [unrefMat, hiddenGroupMat]);
  multiMesh.frustumCulled = false;
  const oobGeo = new T.PlaneGeometry(2, 2);
  oobGeo.setDrawRange(100, 6);
  const oobMat = new T.MeshBasicMaterial({visible: true});
  const oobMesh = new T.Mesh(oobGeo, oobMat);
  oobMesh.frustumCulled = false;
  f.scene.add(multiMesh, oobMesh);
  t.after(() => { multiGeo.dispose(); unrefMat.dispose(); hiddenGroupMat.dispose(); oobGeo.dispose(); oobMat.dispose(); });

  const beforeThird = f.device.snapshots.flat().length;
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(f.device.snapshots.flat().length - beforeThird, 2, 'unreferenced multi-material slot and empty OOB drawRange draw nothing without crashing');
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('wireframe meshes on geometries with custom attributes route cleanly to ShaderLib programs on retry without looping', async t => {
  const f = await fixture(t);
  ordinaryMesh(f);
  const geo = new T.PlaneGeometry(2, 2);
  const count = geo.attributes.position.count;
  geo.setAttribute('center', new T.Float32BufferAttribute(new Float32Array(count * 3), 3));
  const wireMat = new T.MeshBasicMaterial({color: 0xe0e0ff, wireframe: true});
  const wireMesh = new T.Mesh(geo, wireMat);
  wireMesh.frustumCulled = false;
  f.scene.add(wireMesh);
  t.after(() => { geo.dispose(); wireMat.dispose(); });

  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  const lineDraws = f.device.snapshots.flat().filter(draw => draw.pipeline.primitive.topology === 'line-list');
  assert.equal(lineDraws.length, 1, 'wireframe mesh with custom attribute must draw via ShaderLib line-list program');
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});
