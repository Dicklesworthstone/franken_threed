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
  const device = geometryDevice(); Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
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

test('queued WebGL vertex uploads release CPU arrays synchronously and preserve the accepted bytes', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {position, normal} = mesh.geometry.attributes;
  const issued = [], source = position.array;
  source[0] = -.75;
  mesh.geometry.computeBoundingSphere();
  position.onUpload(function () { issued.push([this, f.renderer.info.memory.geometries]); this.array = null; });
  normal.onUpload(function () { issued.push([this, f.renderer.info.memory.geometries]); this.array = null; });
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(issued, [[position, 1], [normal, 1]]);
  assert.equal(position.array, null);
  source.fill(7);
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

test('a failed first WebGL vertex upload preserves preceding callbacks and retries only the failed stream', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), {position, normal} = mesh.geometry.attributes;
  const error = new Error('normal upload'), issued = [];
  position.onUpload(function () { issued.push('position'); });
  normal.onUpload(function () { issued.push('normal'); if (issued.length === 2) throw error; });
  assert.throws(() => f.renderer.render(f.scene, f.camera), e => e === error);
  assert.deepEqual(issued, ['position', 'normal']);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
  assert.equal(f.renderer._materialCaptureValues, 0);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(issued, ['position', 'normal', 'normal']);
  await drain(f.renderer);
  assert.equal(rigidPackets(f.device).length, 1);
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

test('an upload hook introduced during preparation keeps its original receiver and updated source bytes', async t => {
  const f = await fixture(t), mesh = ordinaryMesh(f), position = mesh.geometry.attributes.position;
  f.renderer.render(f.scene, f.camera);
  let calls = 0; position.array[0] = .75; position.needsUpdate = true;
  position.onUpload(function () { calls++; assert.equal(this, position); });
  await drain(f.renderer); assert.equal(calls, 1);
  const {draw} = rigidPackets(f.device)[0];
  const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
  assert.equal(new Float32Array(draw.contents.get(draw.streams.get(slot)).buffer)[0], .75);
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
    object.position.x = x; f.renderer.render(f.scene, f.camera);
    expected.push(new T.Matrix4().multiplyMatrices(f.camera.matrixWorldInverse, object.matrixWorld).elements.map(Math.fround));
    positions.push([...object.geometry.attributes.position.array]);
  }
  object.position.x = 90; object.updateMatrixWorld(); object.geometry.attributes.position.array.fill(90);
  await drain(f.renderer);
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
