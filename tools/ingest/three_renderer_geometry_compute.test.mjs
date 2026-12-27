/** Source render-triggered compute through the native graphics/storage owners.
 * The device records dispatches and queue-visible bytes; it does not run WGSL. */
import assert from 'node:assert/strict';
import test from 'node:test';
// Use one source module graph: NodeManager's fog and the builder must share
// renderGroup and accessor singletons when comparing layouts and uniforms.
import * as T from '../../upstream/three.js/src/Three.WebGPU.js';
import SourceNodeManager from '../../upstream/three.js/src/renderers/common/nodes/NodeManager.js';
import SourceRenderObjects from '../../upstream/three.js/src/renderers/common/RenderObjects.js';
import SourceAttributeUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUAttributeUtils.js';
import SourceAttributes from '../../upstream/three.js/src/renderers/common/Attributes.js';
import SourceRenderer from '../../upstream/three.js/src/renderers/common/Renderer.js';
import SourceWebGPUBackend from '../../upstream/three.js/src/renderers/webgpu/WebGPUBackend.js';
import {AttributeType} from '../../upstream/three.js/src/renderers/common/Constants.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {createThreeNodePrograms} from './three_node_program.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const storage = pass => [...pass.groups.values()].flatMap(group => group.entries)
  .map(entry => entry.resource?.buffer).filter(buffer => buffer?.usage & 128);
const draws = f => f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main' && draw.streams.size);
const packets = f => f.captures.flatMap(frame => frame.draws ?? []).filter(draw => draw.object === f.object);
function fixture(t, {background = true} = {}) {
  const device = geometryDevice(), events = [], captured = [], computes = [], uploads = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureDimension3D: 256,
    maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
    width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
    depthOrArrayLayers: desc.size.depthOrArrayLayers ?? desc.size[2] ?? 1,
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = desc => ({...desc});
  device.queue.writeTexture = (destination, data) => uploads.push({texture: destination.texture,
    bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice()});
  device.createRenderPipeline = desc => ({...desc, getBindGroupLayout: index => ({index})});
  device.createComputePipeline = desc => ({...desc, getBindGroupLayout: index => ({index})});
  device.createComputePipelineAsync = desc => Promise.resolve(device.createComputePipeline(desc));
  const create = device.createCommandEncoder, submit = device.queue.submit;
  device.createCommandEncoder = () => {
    const encoder = create(), passes = [];
    return {...encoder, beginComputePass(desc) {
      const pass = {desc, draws: [], groups: new Map(), dispatches: []}; passes.push(pass);
      return {setPipeline(pipeline) { pass.pipeline = pipeline; }, setBindGroup(index, group) { pass.groups.set(index, group); },
        dispatchWorkgroups(...size) { pass.dispatches.push(size); }, end() {}};
    }, finish() { return [...encoder.finish(), ...passes]; }};
  };
  device.queue.submit = commands => {
    for (const list of commands) for (const pass of list) {
      if (pass.dispatches) {
        pass.bytes = [...pass.groups.values()].flatMap(group => group.entries).map(entry => entry.resource?.buffer)
          .filter(Boolean).map(buffer => new Uint8Array(buffer.data).slice());
        computes.push(pass); events.push(pass.pipeline.compute.module.label);
        device.onCompute?.(pass);
      } else if (pass.draws.length) events.push('render');
    }
    submit(commands);
  };
  let configured;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({configure(value) { configured = value; },
    unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [32, 32], format: configured.format, usage: configured.usage})})};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const material = new T.MeshBasicNodeMaterial(), object = new T.Mesh(new T.BoxGeometry(), material);
  object.frustumCulled = false; scene.add(object);
  if (background) scene.backgroundNode = N.vec3(.0625, .125, .25);
  const capture = renderer._captureNodeFrame;
  renderer._captureNodeFrame = function (request) { const frame = capture.call(this, request); if (frame) captured.push(frame); return frame; };
  t.after(() => { renderer.dispose(); object.geometry.dispose(); material.dispose(); });
  return {renderer, device, scene, camera, material, object, events, computes, uploads, captures: captured};
}
test('a prepared native pass can outgrow its first uniform pages without replaying callbacks', async t => {
  const f = fixture(t, {background: false});
  const {buffers} = f.device;
  const pages = () => buffers.filter(b => b.label?.includes('/node-group-'));
  const geometry = f.object.geometry;
  f.object.material = [f.material];
  geometry.clearGroups();
  geometry.addGroup(0, 3, 0);
  let calls = 0;
  f.object.onBeforeRender = () => calls++;
  await f.renderer.init();
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(calls, 1, 'compilation runs the source callback once without drawing');
  assert.equal(draws(f).length, 0);
  const render = async () => { f.renderer.render(f.scene, f.camera); await drain(f.renderer); };
  const first = pages();
  assert.ok(first.length && first.every(b => b.size <= 256 * 1024));
  await render();
  assert.equal(pages().length, first.length);
  for (let i = 1; i < 257; i++) geometry.addGroup(0, 3, 0);
  await render();
  assert.ok(pages().length > first.length);
  const grown = pages().length;
  await render();
  assert.equal(pages().length, grown);
  assert.equal(calls, 1 + 515);
  assert.equal(draws(f).length, 515);
});
function jelly(f) {
  const state = {builds: 0, initializations: 0, kernels: [], attributes: [], step: N.uniform(.125).setName('geometryStep')};
  f.material.geometryNode = N.Fn(({renderer, geometry}) => {
    state.builds++;
    const count = geometry.attributes.position.count, attribute = new T.StorageBufferAttribute(count, 3);
    geometry.setAttribute('storagePosition', attribute); state.attributes.push(attribute);
    const positions = N.storage(attribute, 'vec3', count), base = N.storage(geometry.attributes.position, 'vec3', count);
    const init = N.Fn(() => { positions.element(N.instanceIndex).assign(base.element(N.instanceIndex)); })().compute(count).setName('geometry-init');
    const update = N.Fn(() => { positions.element(N.instanceIndex).addAssign(N.vec3(state.step, 0, 0)); })().compute(count).setName('geometry-step');
    update.onInit(() => { state.initializations++; renderer.compute(init); }); state.kernels.push(update);
    return update;
  })();
  f.material.positionNode = N.attribute('storagePosition');
  return state;
}
function customGeneratedGeometry(f) {
  const count = f.object.geometry.attributes.position.count, attribute = new T.StorageBufferAttribute(count, 3);
  const values = N.storage(attribute, 'vec3', count), base = N.storage(f.object.geometry.attributes.position, 'vec3', count);
  const state = {builds: 0, initializations: 0, attributes: [attribute], kernels: []};
  const init = N.Fn(() => { values.element(N.instanceIndex).assign(base.element(N.instanceIndex)); })().compute(count).setName('geometry-init');
  class GeometryStep extends T.ComputeNode {
    setup(builder) {
      if (builder.object) { state.builds++; builder.geometry.setAttribute('storagePosition', attribute); }
      return super.setup(builder);
    }
  }
  const kernel = new GeometryStep(N.Fn(() => { values.element(N.instanceIndex).addAssign(N.vec3(.125, 0, 0)); })(), [64]);
  kernel.count = count; kernel.name = 'geometry-step';
  kernel.onInit(() => { state.initializations++; f.renderer.compute(init); }); state.kernels.push(kernel);
  f.material.geometryNode = kernel; f.material.positionNode = N.attribute('storagePosition');
  return state;
}
function deformingGeometryObject(f, kind) {
  const geometry = f.object.geometry;
  f.scene.remove(f.object);
  if (kind === 'InstancedMesh') {
    f.object = new T.InstancedMesh(geometry, f.material, 3);
    f.object.setMatrixAt(1, new T.Matrix4().makeTranslation(.5, 0, 0));
    f.object.setMatrixAt(2, new T.Matrix4().makeTranslation(1, 0, 0));
    f.object.count = 2;
  } else {
    const count = geometry.attributes.position.count;
    geometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(Array.from({length: count}, () => [0, 1, 0, 0]).flat(), 4));
    geometry.setAttribute('skinWeight', new T.Float32BufferAttribute(Array.from({length: count}, () => [.25, .75, 0, 0]).flat(), 4));
    f.object = new T.SkinnedMesh(geometry, f.material);
    const root = new T.Bone(), child = new T.Bone(); root.add(child); f.object.add(root);
    f.object.bind(new T.Skeleton([root, child]));
    child.position.y = .5;
  }
  f.object.name = kind; f.object.frustumCulled = false; f.scene.add(f.object);
  return f.object;
}

for (const kind of ['InstancedMesh', 'SkinnedMesh']) for (const custom of [false, true])
test(`${custom ? 'custom' : 'lazy'} geometry compute composes with ${kind} source deformation and queued updates`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  for (const f of [reference, candidate]) deformingGeometryObject(f, kind);
  const setup = custom ? customGeneratedGeometry : jelly, expected = setup(reference), actual = setup(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), graphics = source.use().state;
  const compute = source.nodes.getForCompute(expected.kernels[0]);
  let steps = 0;
  candidate.device.onCompute = pass => {
    if (pass.pipeline.compute.module.label === 'geometry-step') new Float32Array(storage(pass)[0].data).fill(++steps * .25);
  };
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const first = packets(candidate)[0].binding.nodeProgram;
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(first.vertex), canonical(graphics.vertexShader));
  assert.equal(canonical(first.fragment), canonical(graphics.fragmentShader));
  assert.equal(canonical(candidate.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step').pipeline.compute.module.code),
    canonical(compute.computeShader));
  const gpu = storage(candidate.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step'))[0];
  assert.ok(draws(candidate).every(draw => [...draw.streams.values()].includes(gpu)), 'generated vertices use the compute allocation');
  if (kind === 'InstancedMesh') {
    candidate.object.count = 1;
    candidate.object.setMatrixAt(0, new T.Matrix4().makeTranslation(.75, 0, 0));
    candidate.object.instanceMatrix.needsUpdate = true;
  } else candidate.object.skeleton.bones[1].position.y = .75;
  candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera);
  if (kind === 'InstancedMesh') candidate.object.count = 99;
  else candidate.object.skeleton.bones[1].position.y = 99;
  await drain(candidate.renderer);
  assert.equal(actual.builds, 1); assert.equal(actual.initializations, 1);
  assert.equal(packets(candidate)[1].binding.nodeProgram, first, 'pose/count updates retain source geometry construction');
  assert.deepEqual(draws(candidate).map(draw => draw.args[1]), kind === 'InstancedMesh' ? [2, 1] : [1, 1]);
  assert.deepEqual(draws(candidate).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .5]);
  const uniforms = draw => draw.nodeUniforms.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
  assert.ok(uniforms(packets(candidate)[0]).includes(.5));
  assert.ok(uniforms(packets(candidate)[1]).includes(.75));
  assert.ok(!uniforms(packets(candidate)[1]).includes(99), 'queued skin/instance uniforms retain the accepted pose');
  assert.deepEqual(candidate.events, ['geometry-init', 'geometry-step', 'render', 'geometry-step', 'render']);
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const interleaved of [false, true])
test(`geometry compute retains named ${interleaved ? 'interleaved' : 'separate'} instance streams and queued partial uploads`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const authored = [reference, candidate].map(f => {
    const original = f.object.geometry, geometry = new T.InstancedBufferGeometry().copy(original);
    f.object.geometry = geometry; geometry.instanceCount = 3; f.object.count = 19;
    const offsets = [-.5, 0, 0, 0, 0, 0, .5, 0, 0], colors = [.125, .25, .5, .25, .5, .75, .5, .75, 1];
    let owner, offset, color;
    if (interleaved) {
      const array = new Float32Array(18);
      for (let i = 0; i < 3; i++) { array.set(offsets.slice(i * 3, i * 3 + 3), i * 6); array.set(colors.slice(i * 3, i * 3 + 3), i * 6 + 3); }
      owner = new T.InstancedInterleavedBuffer(array, 6, 2);
      offset = new T.InterleavedBufferAttribute(owner, 3, 0); color = new T.InterleavedBufferAttribute(owner, 3, 3);
    } else {
      owner = offset = new T.InstancedBufferAttribute(new Float32Array(offsets), 3, false, 2);
      color = new T.InstancedBufferAttribute(new Float32Array(colors), 3, false, 2);
    }
    geometry.setAttribute('instanceOffset', offset); geometry.setAttribute('instanceTint', color);
    const state = customGeneratedGeometry(f);
    f.material.positionNode = N.attribute('storagePosition').add(N.attribute('instanceOffset'));
    f.material.colorNode = N.attribute('instanceTint');
    t.after(() => original.dispose());
    return {geometry, owner, state};
  });
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), expected = source.use();
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const program = packets(candidate)[0].binding.nodeProgram, canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(program.vertex), canonical(expected.state.vertexShader));
  assert.equal(canonical(program.fragment), canonical(expected.state.fragmentShader));
  assert.ok(expected.attributes.includes(authored[0].geometry.attributes.instanceOffset));
  const sourceLayouts = new SourceAttributeUtils({}).createShaderVertexBuffers(expected.owner).filter(layout => layout.stepMode === 'instance');
  assert.deepEqual(draws(candidate)[0].pipeline.vertex.buffers.filter(layout => layout.stepMode === 'instance'), sourceLayouts,
    'named shared streams use the exact pinned WebGPU step modes, strides, offsets and formats');
  const {geometry, owner, state} = authored[1];
  owner.array[0] = .875; owner.array[2] = 42; owner.addUpdateRange(0, 1); owner.needsUpdate = true;
  geometry.instanceCount = 2; candidate.object.count = 0;
  candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera);
  owner.array[0] = 99; geometry.instanceCount = 99; await drain(candidate.renderer);
  assert.equal(state.builds, 1); assert.equal(state.initializations, 1);
  assert.deepEqual(draws(candidate).map(draw => draw.args[1]), [3, 2], 'geometry count takes source precedence over Mesh.count');
  const values = draw => draw.pipeline.vertex.buffers.flatMap((layout, index) => {
    if (layout.stepMode !== 'instance') return [];
    const bytes = draw.contents.get(draw.streams.get(index));
    return [[...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]];
  });
  const first = values(draws(candidate)[0]), second = values(draws(candidate)[1]);
  assert.equal(first.length, interleaved ? 1 : 2);
  assert.ok(first.every(stream => stream.length === (interleaved ? 18 : 9)), 'source WebGPU ignores the WebGL divisor without expanding instance records');
  assert.ok(first.some(stream => stream[0] === -.5));
  assert.ok(second.some(stream => stream[0] === .875 && stream[2] === 0), 'partial uploads retain earlier bytes for unrequested CPU edits');
  assert.ok(second.every(stream => !stream.includes(99)), 'queued instance streams retain accepted partial upload bytes');
  assert.equal(owner.updateRanges.length, 0); assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});
function sourceCode(f) {
  const builder = new T.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera; builder.lightsNode = N.lights([]); builder.build(); return builder;
}

test('public storage reads validate and account before dispatching to the live backend', async t => {
  const {renderer: r} = fixture(t), b = r.backend;
  const handle = new T.ReadbackBuffer(16), data = new T.StorageBufferAttribute(4, 1);
  t.after(() => handle.dispose());
  const seen = [], read = b.getArrayBufferAsync;
  b.getArrayBufferAsync = function (...args) {
    assert.equal(this, b);
    assert.equal(r.info.memoryMap.has(handle), true);
    assert.equal(handle._mapped, false);
    seen.push(args); return read.apply(this, args);
  };
  b.attributeUtils.getArrayBufferAsync = function (...args) {
    assert.equal(this.backend, b);
    seen.push(args); return args[1] ?? data.array.buffer;
  };
  assert.equal(await r.getArrayBufferAsync(data, handle, 4, 8), handle);
  assert.equal(await read.call(b, data), data.array.buffer);
  await assert.rejects(r.getArrayBufferAsync(data, handle, 4, 3), /multiple of 4/);
  assert.deepEqual(seen, [[data, handle, 4, 8], [data, handle, 4, 8], [data, null, 0, -1]]);
});

test('readback Info tracks the public handle across failed reads, release and disposal per renderer', async t => {
  const a = fixture(t).renderer, b = fixture(t).renderer, handle = new T.ReadbackBuffer(32);
  t.after(() => handle.dispose());
  const read = renderer => assert.rejects(renderer.getArrayBufferAsync(null, handle, 1, 4),
    {name: 'Error', message: 'THREE.Renderer: "getArrayBufferAsync()" offset and count must be a multiple of 4.'});
  const usage = ({info}) => [info.memory.readbackBuffers, info.memory.readbackBuffersSize, info.memory.total];
  const first = read(a);
  assert.deepEqual(a.info.memoryMap.get(handle), {size: 32, type: 'readbackBuffers'});
  await first;
  handle.release();
  handle.maxByteLength = 16;
  await read(a);
  await read(b);
  assert.deepEqual(usage(a), [1, 32, 32]);
  assert.deepEqual(usage(b), [1, 16, 16]);
  a.info.dispose();
  await read(a);
  assert.deepEqual(usage(a), [1, 16, 16]);
  handle.dispose();
  for (const renderer of [a, b]) {
    assert.equal(renderer.info.memoryMap.has(handle), false);
    assert.deepEqual(usage(renderer), [0, 0, 0]);
  }
});

test('graphics compilation calls public init only before the first scene capture', async t => {
  const {renderer, scene, camera} = fixture(t), init = renderer.init, calls = [];
  renderer.init = function() {
    calls.push('init');
    if (this._initialized) throw new Error('unexpected second init');
    return init.call(this);
  };
  scene.onBeforeRender = () => calls.push('before');
  const cold = renderer.compileAsync(scene, camera);
  assert.deepEqual(calls, ['init']);
  await cold;
  const hot = renderer.compileAsync(scene, camera);
  assert.deepEqual(calls, ['init', 'before', 'before']);
  await hot;
  assert.equal(renderer._nodeCaptureBytes, 0);
});

test('each cold compute compilation observes its own init rejection before running a kernel', async t => {
  const {renderer} = fixture(t), init = renderer.init, calls = [], failure = new Error('second init');
  const first = N.Fn(() => {})().compute(1).onInit(() => calls.push('first'));
  const second = N.Fn(() => {})().compute(1).onInit(() => calls.push('second'));
  t.after(() => { first.dispose(); second.dispose(); });
  renderer.init = function() {
    calls.push('init');
    return calls.length === 2 ? Promise.reject(failure) : init.call(this);
  };
  const one = renderer.compileComputeAsync(first), two = renderer.compileComputeAsync(second);
  await Promise.all([one, assert.rejects(two, error => error === failure)]);
  assert.deepEqual(calls, ['init', 'init', 'first']);
  await renderer.compileComputeAsync(second);
  assert.deepEqual(calls, ['init', 'init', 'first', 'second']);
});

test('compileAsync reports each selected group after its node phases and stops on callback failure', async t => {
  const {scene, camera, renderer, object, material, device} = fixture(t, {background: false});
  const events = [], record = name => events.push([name, renderer._isPreCompiling]);
  const tint = N.uniform(new T.Color()).onObjectUpdate(() => { record('update'); return new T.Color(); });
  tint.updateBeforeType = tint.updateAfterType = 'object';
  tint.updateBefore = () => record('before'); tint.updateAfter = () => record('after');
  material.colorNode = tint;
  object.material = [material];
  object.geometry.clearGroups();
  object.geometry.addGroup(0, 3, 0); object.geometry.addGroup(3, 3, 0);
  const compile = stop => renderer.compileAsync(scene, camera, null, event => {
    record(`${event.loaded}/${event.total}`);
    if (stop) throw Error('stop here');
  });
  const item = progress => [['before', true], ['update', true], ['after', true], [progress, false]];
  await assert.rejects(compile(true), /stop here/);
  assert.deepEqual(events.splice(0), item('1/2'));
  assert.equal(renderer._nodeCaptureBytes, 0);
  await compile(false);
  assert.deepEqual(events.splice(0), [...item('1/2'), ...item('2/2')]);
  renderer.opaque = false; await compile(false); renderer.opaque = true;
  assert.deepEqual(events, []);
  material.transparent = true; material.side = T.DoubleSide; material.needsUpdate = true;
  await compile(false);
  assert.deepEqual(events.splice(0), [1, 2, 3, 4].flatMap(i => item(i + '/4')));
  object.layers.set(2); await compile(false);
  assert.deepEqual(events, []);
  assert.equal(device.snapshots.flat().length, 0);
});

function withScheduler(t, pause) {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'self');
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'self', original);
    else Reflect.deleteProperty(globalThis, 'self');
  });
  globalThis.self = {scheduler: {yield: pause}};
}

test('public compile yields after each graphics item and only between compute kernels', async t => {
  const {renderer, scene, camera, object, material} = fixture(t, {background: false});
  const log = [];
  let turn = 0;
  material.colorNode = N.uniform(new T.Color()).onObjectUpdate(() => {
    log.push(['update', turn]); return new T.Color(turn / 8, 0, 0);
  });
  scene.add(new T.Mesh(object.geometry, material));
  const kernels = [1, 2].map(() => N.Fn(() => {})().compute(1));
  await renderer.compileAsync(scene, camera);
  await renderer.compileComputeAsync(kernels);
  log.length = 0;
  withScheduler(t, async () => {
    assert.equal(renderer._isPreCompiling, false);
    await Promise.resolve(); log.push(['turn', ++turn]);
  });
  const progress = e => log.push([e.loaded, turn]);
  await renderer.compileAsync(scene, camera, null, progress);
  assert.deepEqual(log.splice(0), [['update', 0], [1, 0], ['turn', 1], ['update', 1], [2, 1], ['turn', 2]]);
  await renderer.compileComputeAsync(kernels, progress);
  assert.deepEqual(log.splice(0), [[1, 2], ['turn', 3], [2, 3]]);
  await renderer.compileAsync(scene, camera);
  assert.deepEqual(log.splice(0), [['update', 3], ['turn', 4], ['update', 4], ['turn', 5]]);
  await assert.rejects(renderer.compileAsync(scene, camera, null, () => { throw Error('stop'); }), /stop/);
  assert.deepEqual(log.splice(0), [['update', 5]]);
  renderer.render(scene, camera);
  renderer.compute(kernels);
  await drain(renderer);
  assert.deepEqual(log, [['update', 5], ['update', 5]]);
});

test('public graphics compilation selects the next graph after progress and uses the real builder stages', async t => {
  const {renderer, scene, camera, object, material} = fixture(t, {background: false});
  const log = [], other = new T.MeshBasicNodeMaterial();
  t.after(() => other.dispose());
  let turn = 0;
  withScheduler(t, async () => { turn++; });
  const graph = name => N.Fn(() => {
    log.push(['setup', name, turn]);
    return N.uniform(new T.Color()).onObjectUpdate(() => { log.push(['update', name, turn]); return new T.Color(); });
  })();
  material.colorNode = graph('a'); other.colorNode = graph('unused');
  scene.add(new T.Mesh(object.geometry, other));
  await renderer.compileAsync(scene, camera, null, e => {
    log.push(['progress', e.loaded, turn]);
    if (e.loaded === 1) { other.colorNode = graph('b'); other.needsUpdate = true; }
  });
  assert.deepEqual(log.splice(0), [['setup', 'a', 0], ['update', 'a', 9], ['progress', 1, 9],
    ['setup', 'b', 10], ['update', 'b', 19], ['progress', 2, 19]]);
  assert.equal(turn, 20);
  await renderer.compileAsync(scene, camera);
  assert.deepEqual(log.splice(0), [['update', 'a', 20], ['update', 'b', 21]]);
  renderer.render(scene, camera); await drain(renderer);
  assert.deepEqual(log, [['update', 'a', 22], ['update', 'b', 22]]);
});

test('a draw during cold compilation keeps its selected node callbacks when the build resumes', async t => {
  const {renderer, scene, camera, material} = fixture(t, {background: false});
  let builds = 0, first = true;
  const updates = [];
  material.colorNode = N.Fn(() => {
    const id = ++builds;
    return N.uniform(new T.Color()).onObjectUpdate(() => {
      updates.push([id, renderer._isPreCompiling]); return new T.Color(.125, .25, .5);
    });
  })();
  withScheduler(t, async () => {
    await Promise.resolve();
    if (first) { first = false; renderer.render(scene, camera); }
  });
  await renderer.compileAsync(scene, camera);
  renderer.render(scene, camera); await drain(renderer);
  assert.equal(builds, 2);
  assert.deepEqual(updates, [[2, false], [2, true], [2, false]]);
  assert.equal(renderer.info.memory.uniformBuffers, 2);
  material.dispose();
  assert.equal(renderer.info.memory.uniformBuffers, 0);
  assert.equal(renderer.info.memory.programs, 0);
});

test('disposing a material while the browser builds it cannot publish a stale graphics selection', async t => {
  const {renderer, scene, camera, material} = fixture(t, {background: false});
  let first = true;
  withScheduler(t, async () => {
    await Promise.resolve();
    if (first) { first = false; material.dispose(); }
  });
  material.colorNode = N.uniform(new T.Color());
  await assert.rejects(renderer.compileAsync(scene, camera), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(renderer.info.memory.programs, 0);
  assert.equal(renderer.info.memory.uniformBuffers, 0);
  assert.equal(renderer._nodeCaptureBytes, 0);
  await renderer.compileAsync(scene, camera);
  assert.equal(renderer.info.memory.programs, 2);
  material.dispose();
  assert.equal(renderer.info.memory.programs, 0);
});

test('cold compute uses r186 build stages, including setup after a rejected builder and retry', async t => {
  const {renderer} = fixture(t);
  const log = [];
  let turns = 0;
  withScheduler(t, async () => { turns++; });
  const kernel = N.Fn(() => { log.push(['setup', turns]); })().compute(1).onInit(() => log.push(['init', turns]));
  renderer.debug.onNodeBuilderCreated = function (builder, owner) {
    assert.equal(this, undefined);
    assert.equal(owner, kernel); assert.equal(builder.compute, kernel); assert.equal(builder.renderer, renderer);
    log.push(['builder', turns]);
    if (log.length === 2) throw Error('stop');
  };
  await assert.rejects(renderer.compileComputeAsync(kernel), /stop/);
  assert.equal(renderer.info.memory.programs, 0);
  await renderer.compileComputeAsync(kernel);
  await renderer.compileComputeAsync(kernel);
  assert.deepEqual(log, [['init', 0], ['builder', 0], ['init', 0], ['builder', 0], ['setup', 2]]);
  assert.equal(turns, 9);
  kernel.dispose();
  assert.deepEqual(log.slice(-2), [['builder', 9], ['setup', 9]]);
  assert.equal(renderer.info.memory.programs, 0);
});

test('a suspended compute builder cannot publish after disposal or replace a newer dispatch', async t => {
  const {renderer, computes} = fixture(t);
  await renderer.init();
  let next;
  withScheduler(t, async () => {
    await new Promise(resolve => setImmediate(resolve));
    const action = next; next = null; action?.();
  });
  const kernel = N.Fn(() => {})().compute(1);
  next = () => kernel.dispose();
  await assert.rejects(renderer.compileComputeAsync(kernel), {code: 'THREE_COMPUTE_STALE'});
  assert.equal(renderer.info.memory.programs, 0);
  next = () => { kernel.needsUpdate = true; renderer.compute(kernel); };
  await assert.rejects(renderer.compileComputeAsync(kernel), {code: 'THREE_COMPUTE_STALE'});
  await renderer.waitForGPU();
  assert.equal(computes.length, 1);
  assert.equal(renderer.info.memory.programs, 1);
  await renderer.compileComputeAsync(kernel);
  kernel.dispose();
  assert.equal(renderer.info.memory.programs, 0);
});

test('shared camera updates prepare one scene while selecting every native mesh', async t => {
  const f = fixture(t, {background: false}), {renderer, object, scene, camera, material} = f;
  material.colorNode = N.uniform(new T.Color(.2, .4, .6));
  for (let i = 1; i < 16; i++) scene.add(new T.Mesh(object.geometry, material));
  await renderer.init();
  const before = renderer.info.f3d.preparations;
  await renderer.compileAsync(scene, camera);
  assert.equal(renderer.info.f3d.preparations - before, 1);
  assert.equal(renderer.info.memory.uniformBuffers, 17, 'one camera and sixteen distinct object groups');
  renderer.render(scene, camera);
  assert.ok(!renderer._drain);
  assert.equal(draws(f).length, 16);
});

test('compileAsync counts visible fixed materials without reporting the private output quad', async t => {
  const {scene, camera, renderer, object} = fixture(t, {background: false});
  renderer.outputColorSpace = T.SRGBColorSpace;
  const visible = new T.MeshBasicMaterial(), hidden = new T.MeshBasicMaterial({visible: false});
  t.after(() => { visible.dispose(); hidden.dispose(); });
  object.material = [visible, hidden, visible, hidden, hidden, visible];
  const progress = [];
  const compile = () => renderer.compileAsync(scene, camera, null, e => progress.push([e.loaded, e.total]));
  await compile();
  assert.deepEqual(progress.splice(0), [[1, 3], [2, 3], [3, 3]]);
  object.visible = false; await compile();
  assert.deepEqual(progress, []);
});

test('preparing output leaves shared QuadMesh positions fresh until the first public draw', async t => {
  const f = fixture(t, {background: false}), {renderer, object, scene, camera} = f;
  object.visible = false;
  renderer.outputColorSpace = T.SRGBColorSpace;
  const {geometry} = new T.QuadMesh(f.material), position = geometry.attributes.position;
  const first = position.array[0], {memory, memoryMap} = renderer.info;
  t.after(() => { position.array[0] = first; geometry.dispose(); });
  for (let i = 0; i < 2; i++) {
    await renderer.compileAsync(scene, camera);
    assert.equal(memoryMap.has(position), false);
    assert.deepEqual([memory.geometries, memory.attributes, memory.attributesSize], [0, 0, 0]);
  }
  position.array[0] = .875;
  renderer.render(scene, camera);
  assert.ok(!renderer._drain, 'a first-use position edit reuses the prepared output pass');
  const [draw] = draws(f);
  assert.equal(new Float32Array(draw.contents.get(draw.streams.get(0)).buffer)[0], .875);
  assert.deepEqual([memory.geometries, memory.attributes, memory.attributesSize], [1, 1, 36]);
  assert.ok(memoryMap.has(position));
  geometry.dispose();
  assert.deepEqual([memory.geometries, memory.attributes, memory.attributesSize], [0, 0, 0]);
});

test('native graphics Info shares selected stages and retains material bindings across geometry disposal', async t => {
  const f = fixture(t, {background: false}), {renderer, object, scene, camera, material} = f;
  const {memory} = renderer.info;
  const counts = () => [memory.programs, memory.uniformBuffers, memory.uniformBuffersSize];
  material.colorNode = N.uniform(new T.Color(0xff0000));
  await renderer.init();
  await renderer.compileAsync(scene, camera);
  assert.deepEqual(counts(), [2, 2, 208]);
  const bytes = memory.programsSize;
  const shader = await renderer.debug.getShaderAsync(scene, camera, object);
  assert.equal(bytes, shader.vertexShader.length + shader.fragmentShader.length);
  const other = new T.Mesh(new T.BoxGeometry(), material);
  scene.add(other);
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [2, 3, 288]);
  assert.equal(memory.programsSize, bytes);
  const next = other.material = new T.MeshBasicNodeMaterial();
  next.colorNode = N.uniform(new T.Color(0x00ff00));
  renderer.render(scene, camera);
  assert.deepEqual(counts(), [2, 5, 496]);
  next.colorNode = N.vec3(.125, .25, .1);
  next.needsUpdate = true;
  renderer.render(scene, camera);
  await renderer.waitForGPU();
  assert.deepEqual(counts(), [4, 5, 496]);
  const target = new T.RenderTarget(16, 16);
  renderer.setRenderTarget(target); renderer.render(scene, camera);
  renderer.setRenderTarget(null); renderer.render(scene, camera);
  await renderer.waitForGPU();
  assert.deepEqual(counts(), [4, 8, 784]);
  target.dispose();
  other.geometry.dispose(); renderer.info.reset();
  assert.deepEqual(counts(), [4, 8, 784]);
  next.dispose(); next.dispose();
  assert.deepEqual(counts(), [2, 5, 496]);
  assert.equal(memory.programsSize, bytes);
  material.dispose();
  assert.deepEqual(counts(), [0, 0, 0]);
  assert.equal(memory.programsSize, 0);
});

test('compileAsync retains the call lighting and the next draw reselects each object in order', async t => {
  const {renderer, scene, camera, object, material} = fixture(t, {background: false});
  const lit = object.material = new T.MeshToonNodeMaterial(), observations = [];
  t.after(() => lit.dispose());
  const {memory} = renderer.info;
  const counts = () => [memory.programs, memory.uniformBuffers];
  const observe = name => N.uniform(new T.Color(0xff0000)).onObjectUpdate(() => {
    observations.push([name, ...counts()]);
  });
  lit.colorNode = observe('lit'); material.colorNode = observe('flat');
  scene.add(new T.AmbientLight(0xffffff, .5));
  const compile = () => renderer.compileAsync(scene, camera);
  const draw = async () => { renderer.render(scene, camera); await drain(renderer); };
  await compile(); await draw();
  const bytes = memory.programsSize;
  renderer.lighting.enabled = false;
  await compile();
  assert.equal(memory.programsSize, bytes, 'compilation reuses the current lighting key');
  await draw();
  assert.notEqual(memory.programsSize, bytes);
  scene.add(new T.Mesh(object.geometry, material));
  await compile(); await draw();
  assert.deepEqual(counts(), [4, 4]);
  observations.length = 0;
  renderer.lighting.enabled = true;
  await compile(); await draw();
  assert.deepEqual(observations, [['lit', 4, 4], ['flat', 4, 4], ['lit', 2, 2], ['flat', 2, 2]]);
  assert.deepEqual(counts(), [4, 3], 'the new render context shares its camera binding');
});

test('compute Info shares stages by source and keeps uniforms live through their last owner', async t => {
  const f = fixture(t, {background: false}), {renderer} = f, {info} = renderer;
  await renderer.init();
  const values = new T.StorageBufferAttribute(4, 1), data = N.storage(values, 'float', 4);
  const counts = () => [info.memory.programs, info.memory.uniformBuffers];
  const observed = [], gain = N.uniform(2).onObjectUpdate(() => { observed.push(counts()); return 2; });
  const make = n => N.Fn(() => {
    data.element(N.instanceIndex).assign(gain.mul(n).add(N.float(N.instanceIndex)));
  })().compute(4, [4]);
  const a = make(1), b = make(1), c = make(2);
  const progress = [];
  await renderer.compileComputeAsync(a, () => progress.push(counts()));
  assert.deepEqual(observed, [[0, 0]]);
  assert.deepEqual(progress, [[1, 1]]);
  renderer.compute([a, b, b]);
  renderer.compute(c);
  assert.deepEqual(counts(), [2, 3]);
  await renderer.waitForGPU();
  const code = new Set(f.computes.map(pass => pass.pipeline.compute.module.code));
  assert.equal(code.size, 2);
  const size = [...code].reduce((sum, shader) => sum + shader.length, 0);
  assert.equal(info.memory.programsSize, size);
  assert.equal(info.memory.uniformBuffersSize, 48);
  assert.equal(info.memory.total, size + 48 + values.array.byteLength);
  a.needsUpdate = true; renderer.compute(a);
  assert.deepEqual(observed.at(-1), [2, 3], 'the previous selection survives through update');
  info.reset(); assert.deepEqual(counts(), [2, 3]);
  a.dispose(); a.dispose(); assert.deepEqual(counts(), [2, 2]);
  b.dispose(); assert.deepEqual(counts(), [1, 1]);
  c.dispose(); assert.deepEqual(counts(), [0, 0]);
  assert.equal(info.memory.total, values.array.byteLength);
  renderer.compute(a); assert.deepEqual(counts(), [1, 1]);
  a.dispose(); await renderer.waitForGPU();
  assert.deepEqual(counts(), [0, 0]);
});

test('native Info tracks shared storage and indirect words from compile through draw and disposal', async t => {
  const f = fixture(t, {background: false}), {renderer, material, object} = f;
  const {info} = renderer, {memory} = info;
  const position = new T.StorageBufferAttribute(2, 3);
  const indirect = new T.IndirectStorageBufferAttribute(new Uint32Array([1, 1, 1]), 1);
  const positions = N.storage(position, 'vec3', 2), groups = N.storage(indirect, 'uint', 3);
  const move = N.Fn(() => { positions.element(0).assign(N.vec3(.25)); })().compute(1);
  const resize = N.Fn(() => { groups.element(0).assign(N.uint(1)); })().compute(1);
  t.after(() => { move.dispose(); resize.dispose(); });
  await renderer.init();
  const initial = memory.total;
  await renderer.compileComputeAsync(move);
  assert.deepEqual(info.memoryMap.get(position), {type: 'storageAttributes', size: 32}, 'padded vec3');
  assert.equal(memory.total, initial + 32 + memory.uniformBuffersSize + memory.programsSize);
  renderer.compute(resize);
  assert.deepEqual(info.memoryMap.get(indirect), {type: 'indirectStorageAttributes', size: 12});
  assert.equal(memory.total, initial + 44 + memory.uniformBuffersSize + memory.programsSize);
  position.needsUpdate = true;
  renderer.compute([move, resize]);
  material.colorNode = positions.element(0);
  renderer.render(f.scene, f.camera); await renderer.waitForGPU();
  info.reset(); move.dispose();
  assert.deepEqual([memory.storageAttributes, memory.storageAttributesSize,
    memory.indirectStorageAttributes, memory.indirectStorageAttributesSize], [1, 32, 1, 12]);
  assert.deepEqual(info.memoryMap.get(object.geometry.attributes.position), {type: 'attributes', size: 288});
  assert.deepEqual(info.memoryMap.get(object.geometry.index), {type: 'indexAttributes', size: 144});
  assert.equal(memory.total, 288 + 144 + 44 + memory.uniformBuffersSize + memory.programsSize);
  object.geometry.setAttribute('simulation', position);
  object.geometry.dispose();
  assert.equal(info.memoryMap.has(position), false);
  assert.equal(memory.storageAttributesSize, 0);
  assert.equal(memory.indirectStorageAttributesSize, 12);
  assert.equal(memory.total, 12 + memory.uniformBuffersSize + memory.programsSize);
  await renderer.dispose();
  assert.equal(info.memoryMap.has(indirect), false);
  assert.equal(memory.total, 0);
});

test('before-render compute produces the current draw storage at the source callback boundary', async t => {
  const f = fixture(t, {background: false}), attribute = new T.StorageBufferAttribute(1, 4);
  const values = N.storage(attribute, 'vec4', 1), callbacks = [];
  const kernel = N.Fn(() => { values.element(0).addAssign(N.vec4(.25, 0, 0, 0)); })().compute(1).setName('callback-step');
  t.after(() => kernel.dispose()); f.material.colorNode = values.element(0).xyz;
  f.device.onCompute = pass => { new Float32Array(storage(pass)[0].data)[0] += .25; };
  f.object.onBeforeRender = (renderer, scene, camera, geometry, material) => {
    assert.equal(renderer, f.renderer); assert.equal(scene, f.scene); assert.equal(camera, f.camera);
    assert.equal(geometry, f.object.geometry); assert.equal(material, f.material);
    callbacks.push('before'); renderer.compute(kernel); callbacks.push('computed');
  };
  f.object.onAfterRender = () => callbacks.push('after');
  await f.renderer.init();
  for (let i = 0; i < 2; i++) { f.renderer.render(f.scene, f.camera); await drain(f.renderer); }
  const gpu = storage(f.computes[0])[0];
  assert.deepEqual(draws(f).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .5]);
  assert.deepEqual(f.events, ['callback-step', 'render', 'callback-step', 'render']);
  assert.deepEqual(callbacks, ['before', 'computed', 'after', 'before', 'computed', 'after']);
  assert.ok(attribute.array.every(value => value === 0), 'GPU results never overwrite the public CPU array');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const selected of [false, true])
test(`callback compute distinguishes a ${selected ? 'selected' : 'dormant'} storage attribute on the same geometry`, async t => {
  const f = fixture(t, {background: false}), geometry = f.object.geometry;
  const source = geometry.attributes.position, attribute = new T.StorageBufferAttribute(source.count, 3);
  attribute.array.set(source.array);
  geometry.setAttribute(selected ? 'position' : 'simulation', attribute);
  const values = N.storage(attribute, 'vec3', source.count);
  const kernel = N.Fn(() => { values.element(0).assign(N.vec3(.25)); })().compute(1).setName('simulate');
  t.after(() => kernel.dispose());
  f.material.colorNode = N.vec3(.5);
  f.object.onAfterRender = () => f.renderer.compute(kernel);
  await f.renderer.init();
  if (selected) {
    assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_REENTRY'});
    assert.deepEqual(f.events, []);
  } else {
    for (let i = 0; i < 2; i++) { f.renderer.render(f.scene, f.camera); await drain(f.renderer); }
    assert.deepEqual(f.events, ['simulate', 'render', 'simulate', 'render']);
    assert.equal(draws(f).length, 2);
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const hook of ['onBeforeRender', 'onAfterRender'])
test(`disjoint ${hook} compute follows earlier compute and precedes the pending parent render`, async t => {
  const f = fixture(t, {background: false}), first = N.instancedArray(1, 'vec4'), second = N.instancedArray(1, 'vec4');
  const initial = N.Fn(() => { first.element(0).assign(N.vec4(.25)); })().compute(1).setName('earlier-callback');
  const later = N.Fn(() => { second.element(0).assign(N.vec4(.75)); })().compute(1).setName('later-callback');
  const material = new T.MeshBasicNodeMaterial(), reader = new T.Mesh(f.object.geometry, material);
  reader.frustumCulled = false; reader.renderOrder = -1; material.colorNode = first.element(0).xyz;
  reader.onBeforeRender = () => f.renderer.compute(initial); f.scene.add(reader);
  // A later callback can run after the first draw has consumed another storage
  // allocation. Its compute still submits before both pending parent draws.
  f.material.colorNode = N.vec3(.125); f.object[hook] = () => f.renderer.compute(later);
  t.after(() => { initial.dispose(); later.dispose(); material.dispose(); });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(f.events, ['earlier-callback', 'later-callback', 'render']);
  assert.equal(draws(f).length, 2); assert.notEqual(storage(f.computes[0])[0], storage(f.computes[1])[0]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('compute keeps unchanged uniforms and uploads only the source ranges around an unrequested edit', async t => {
  const f = fixture(t), out = N.instancedArray(1, 'vec4');
  const a = N.uniform(.125), b = N.uniform(.375), c = N.uniform(.625);
  let builder;
  const kernel = N.Fn(current => {
    builder = current;
    out.element(0).assign(N.vec4(a, b, c, 1));
  })().compute(1);
  t.after(() => kernel.dispose());
  await f.renderer.init();
  f.renderer.compute(kernel);
  const group = builder.getBindings().flatMap(g => g.bindings).find(v => v.isUniformBuffer);
  const slot = group.buffer.indexOf(.375);
  assert.equal(slot, 1);
  const buffer = f.device.writes.find(w => w.buffer.usage & 64).buffer;
  const writes = () => f.device.writes.filter(w => w.buffer === buffer);
  const initial = writes().length;
  // Only the cached CPU backing changes. r186's update() leaves this word
  // untouched, including when either of its neighbours has a new range.
  group.buffer[slot] = 99;
  f.renderer.compute(kernel);
  assert.equal(writes().length, initial);
  a.value = .25; c.value = .875;
  f.renderer.compute(kernel);
  assert.deepEqual(writes().slice(initial).map(w => [w.offset, w.input.length]), [[0, 4], [8, 4]]);
  assert.deepEqual([...new Float32Array(buffer.data).slice(0, 3)], [.25, .375, .875]);
  assert.equal(group.updateRanges.length, 0);
  assert.equal(f.computes.length, 3);
});

test('compute starts partial raw uniforms at zero and consumes adjacent ranges from the captured view', async t => {
  const f = fixture(t), out = N.instancedArray(1, 'vec4');
  const values = N.buffer(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]), 'vec4', 2);
  const kernel = N.Fn(() => { out.element(0).assign(values.element(0).add(values.element(1))); })().compute(1);
  t.after(() => kernel.dispose());
  await f.renderer.init();
  values.addUpdateRange(1, 2);
  f.renderer.compute(kernel);
  const uniform = f.device.writes.find(w => w.buffer.usage & 64).buffer;
  const words = () => [...new Float32Array(uniform.data)];
  assert.deepEqual(words(), [0, 2, 3, 0, 0, 0, 0, 0]);
  f.material.colorNode = N.vec3(.25);
  f.renderer.render(f.scene, f.camera);
  values.value.fill(9); values.addUpdateRange(4, 2); values.addUpdateRange(6, 2);
  f.renderer.compute(kernel);
  assert.deepEqual(values.updateRanges, []);
  values.value.fill(42); values.addUpdateRange(0, 1);
  await drain(f.renderer);
  assert.deepEqual(words(), [0, 2, 3, 0, 9, 9, 9, 9]);
  assert.deepEqual(f.device.writes.filter(w => w.buffer === uniform).map(w => [w.offset, w.input.length]), [[4, 8], [16, 16]]);
  f.renderer.compute(kernel);
  assert.deepEqual(words(), [42, 2, 3, 0, 9, 9, 9, 9]);
});

for (const shared of [false, true]) test(`compute keeps manual uniform groups GPU-stale until their version changes, shared=${shared}`, async t => {
  const f = fixture(t), out = N.instancedArray(1, 'vec4');
  const group = (shared ? N.sharedUniformGroup : N.uniformGroup)('manual');
  const a = N.uniform(.125).setGroup(group);
  const b = N.buffer(Float32Array.of(1, 2, 3, 4), 'vec4', 1).setGroup(group);
  const kernel = N.Fn(() => { out.element(0).assign(b.element(0).mul(a)); })().compute([1], [1]);
  t.after(() => kernel.dispose());
  await f.renderer.init();
  await f.renderer.compileComputeAsync(kernel);
  const initial = f.device.writes.filter(w => w.buffer.usage & 64).length;
  a.value = b.value[1] = .375; b.addUpdateRange(1, 1);
  f.renderer.compute(kernel);
  assert.equal(f.device.writes.filter(w => w.buffer.usage & 64).length, initial);
  assert.deepEqual(b.updateRanges, [{start: 1, count: 1}]);
  f.material.colorNode = N.vec3(.25);
  f.renderer.render(f.scene, f.camera);
  b.value[2] = 99; a.value = b.value[1] = .625;
  group.needsUpdate = true;
  f.renderer.compute(kernel);
  assert.deepEqual(b.updateRanges, []);
  a.value = b.value[1] = .875; b.addUpdateRange(1, 1);
  f.renderer.compute(kernel);
  assert.equal(b.updateRanges.length, 1);
  group.needsUpdate = true;
  f.renderer.compute(kernel);
  assert.deepEqual(b.updateRanges, []);
  await drain(f.renderer);
  const scalar = f.computes[0].bytes.findIndex(bytes => new Float32Array(bytes.buffer)[0] === .125);
  const raw = f.computes[0].bytes.findIndex(bytes => new Float32Array(bytes.buffer)[0] === 1);
  const words = pass => [new Float32Array(pass.bytes[scalar].buffer)[0], ...new Float32Array(pass.bytes[raw].buffer)];
  assert.deepEqual(f.computes.map(words), [
    [.125, 1, 2, 3, 4], [.625, 1, .625, 3, 4], [.625, 1, .625, 3, 4], [.875, 1, .875, 3, 4],
  ]);
  kernel.dispose();
  f.renderer.compute(kernel);
  // r186's shared binding survives, including its group version, but its
  // native allocation was released. Non-shared binding objects are new.
  assert.deepEqual(words(f.computes.at(-1)), shared ? [0, 0, 0, 0, 0] : [.875, 1, .875, 99, 4]);
  group.needsUpdate = true;
  f.renderer.compute(kernel);
  assert.deepEqual(words(f.computes.at(-1)), [.875, 1, .875, 99, 4]);
});

test('shared compute uniforms remain live for another kernel and separate queued generations', async t => {
  const f = fixture(t), group = N.sharedUniformGroup('sharedAmount'), value = N.uniform(.125).setGroup(group);
  const out = N.instancedArray(1, 'vec4');
  const make = () => N.Fn(() => { out.element(0).assign(N.vec4(value)); })().compute([1], [1]);
  const a = make(), b = make();
  t.after(() => { a.dispose(); b.dispose(); });
  await f.renderer.init();
  const {info} = f.renderer, events = [];
  for (const method of ['createUniformBuffer', 'destroyUniformBuffer', 'createProgram', 'destroyProgram']) {
    const invoke = info[method];
    info[method] = function (resource) {
      invoke.call(this, resource);
      if (resource.stage === 'compute' || resource.name === 'sharedAmount')
        events.push([method, this.memoryMap.get(resource), this.memory.storageAttributes]);
    };
  }
  f.renderer.compute(a); f.renderer.compute(b);
  assert.deepEqual(events, [
    ['createUniformBuffer', {type: 'uniformBuffers', size: 16}, 0],
    ['createProgram', f.computes[0].pipeline.compute.module.code.length, 1],
  ]);
  const uniform = pass => [...pass.groups.values()].flatMap(group => group.entries)
    .map(entry => entry.resource.buffer).find(buffer => buffer.usage & 64);
  const first = uniform(f.computes[0]);
  assert.equal(uniform(f.computes[1]), first);
  a.dispose();
  assert.equal(events.length, 2);
  assert.equal(first.destroyed, false);
  f.renderer.compute(b);
  assert.equal(uniform(f.computes[2]), first);
  f.material.colorNode = N.vec3(.25);
  f.renderer.render(f.scene, f.camera);
  value.value = .5; group.needsUpdate = true;
  f.renderer.compute(b);
  b.dispose();
  assert.deepEqual(events.slice(2), [['destroyProgram', undefined, 1], ['destroyUniformBuffer', undefined, 1]]);
  assert.equal(first.destroyed, false, 'queued work still needs the retired allocation');
  f.renderer.compute(a);
  assert.deepEqual(events.slice(4).map(event => event[0]), ['createUniformBuffer', 'createProgram']);
  await drain(f.renderer);
  assert.equal(uniform(f.computes[3]), first);
  assert.ok(f.computes[3].bytes.some(bytes => new Float32Array(bytes.buffer)[0] === .5));
  assert.ok(f.computes[4].bytes.every(bytes => bytes.every(byte => byte === 0)));
  assert.equal(first.destroyed, true);
  assert.notEqual(uniform(f.computes[4]), first);
  assert.equal(uniform(f.computes[4]).destroyed, false);
});

test('a failed compute uniform write retries its dirty words without exposing the CPU gap', async t => {
  const f = fixture(t), out = N.instancedArray(1, 'vec4'), a = N.uniform(.125), b = N.uniform(.375), c = N.uniform(.625);
  let builder;
  const kernel = N.Fn(current => {
    builder = current;
    out.element(0).assign(N.vec4(a, b, c, 1));
  })().compute(1);
  t.after(() => kernel.dispose());
  await f.renderer.init(); f.renderer.compute(kernel);
  const group = builder.getBindings().flatMap(g => g.bindings).find(v => v.isUniformBuffer);
  const uniform = f.device.writes.find(w => w.buffer.usage & 64).buffer;
  group.buffer[1] = 99; a.value = .25;
  f.device.writeError = new Error('uniform write');
  assert.throws(() => f.renderer.compute(kernel), /uniform write/);
  f.device.writeError = null; c.value = .875;
  f.renderer.compute(kernel);
  assert.deepEqual([...new Float32Array(uniform.data).slice(0, 3)], [.25, .375, .875]);
  a.value = .5;
  assert.throws(() => f.renderer.compute(kernel, [-1]), {code: 'THREE_COMPUTE_DISPATCH'});
  c.value = 1;
  f.renderer.compute(kernel);
  assert.deepEqual([...new Float32Array(uniform.data).slice(0, 3)], [.5, .375, 1]);
  const write = f.device.queue.writeBuffer;
  let fail = true;
  f.device.queue.writeBuffer = (buffer, ...args) => {
    if (buffer === uniform && fail) { fail = false; throw new Error('queued uniform'); }
    write(buffer, ...args);
  };
  f.material.colorNode = N.vec3(.25);
  f.renderer.render(f.scene, f.camera);
  a.value = .75;
  const failed = assert.rejects(f.renderer.computeAsync(kernel), /queued uniform/);
  c.value = .125;
  await Promise.all([failed, f.renderer.computeAsync(kernel)]);
  assert.deepEqual([...new Float32Array(uniform.data).slice(0, 3)], [.75, .375, .125]);
});

test('device loss reports submitted compute storage before the source handler, without replay', async t => {
  const f = fixture(t);
  const src = N.instancedArray(2, 'vec4').toReadOnly(), dst = N.instancedArray(2, 'vec4');
  const reset = N.instancedArray(2, 'vec4'), pending = N.instancedArray(2, 'vec4');
  const kernel = N.Fn(() => {
    dst.element(0).assign(src.element(0));
    reset.element(0).assign(N.vec4(.75));
  })().compute([1], [1]);
  const later = N.Fn(() => { pending.element(0).assign(N.vec4(.25)); })().compute([1], [1]);
  t.after(() => { kernel.dispose(); later.dispose(); });
  await f.renderer.init();
  await f.renderer.compileComputeAsync(later);
  f.renderer.compute(kernel);
  // Only reset is fully CPU-authoritative again. A ranged upload cannot
  // replace the other words in dst that may have been written by the GPU.
  dst.value.addUpdateRange(4, 4); dst.value.needsUpdate = true; reset.value.needsUpdate = true;
  await f.renderer.compileComputeAsync(kernel);
  f.renderer.compute(later, [0]);
  const rejected = N.Fn(() => {})().compute(1).onInit(() => { throw new Error('abandon'); });
  t.after(() => rejected.dispose());
  assert.throws(() => f.renderer.compute([later, rejected]), /abandon/);
  assert.equal(f.renderer.info.f3d.computeLoss, null);
  const events = [];
  f.renderer.onDeviceLost = info => events.push({info, state: f.renderer.info.f3d.computeLoss});
  const before = f.computes.length;
  f.device.lose();
  const loss = await f.device.lost;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(events.length, 1);
  assert.deepEqual(events[0].info, {api: 'WebGPU', message: 'removed', reason: null, originalEvent: loss});
  assert.deepEqual(events[0].state, {recoveryClass: 'ReportLoss', state: 'stateful_compute_simulation_buffers',
    buffers: [{attributeId: dst.value.id, byteLength: 32}]});
  assert.equal(f.renderer.info.f3d.computeLoss, events[0].state);
  assert.equal(f.computes.length, before);
  assert.ok(f.device.buffers.filter(b => b.label === 'f3d-compute-buffer').every(b => b.destroyed));
});

test('compute accepts live kernel and dispatch changes up to each queued use', async t => {
  const f = fixture(t), {renderer} = f;
  await renderer.init();
  const size = [1, 1, 1], seen = [];
  const kernel = (name, run) => {
    const node = N.Fn(() => {})().compute([1], [1]).onInit(() => { seen.push(name); run?.(); });
    t.after(() => node.dispose());
    return node;
  };
  const first = kernel('first', () => {
    size[0] = 2; size[1] = 0; list[1] = replacement; list.push(last);
  });
  const replacement = kernel('replacement', () => { size[0] = 3; size[1] = 1; size[2] = 0; });
  const last = kernel('last', () => { size[0] = 4; size[2] = 1; });
  const list = [first, null]; // The second slot becomes valid during the first onInit.
  renderer.render(f.scene, f.camera);
  renderer.compute(list, size);
  size[0] = 99; list.length = 0;
  assert.deepEqual(seen, ['first', 'replacement', 'last']);
  assert.equal(f.computes.length, 0);
  await drain(renderer);
  assert.deepEqual(f.computes.map(pass => pass.dispatches), [[[2, 1, 1], [3, 1, 1], [4, 1, 1]]]);
  renderer.compute([first], [0, 0, 0]);
  assert.deepEqual(f.computes.at(-1).dispatches, [[0, 1, 1]]);
});

test('compileComputeAsync starts the first live item synchronously and freezes only the progress total', async t => {
  const {renderer} = fixture(t);
  await renderer.init();
  const trace = [];
  const [first, old, next, last] = ['first', 'old', 'next', 'last'].map(name => {
    const node = N.Fn(() => {})().compute(1).onInit(() => trace.push(name));
    t.after(() => node.dispose());
    return node;
  });
  const list = [first, old];
  const pending = renderer.compileComputeAsync(list, ({loaded, total}) => {
    trace.push([loaded, total]);
    if (loaded === 1) list.push(last);
  });
  trace.push('returned'); list[0] = old; list[1] = next;
  await pending;
  assert.deepEqual(trace.splice(0), ['first', 'returned', [1, 2], 'next', [2, 2], 'last', [3, 2]]);
  list[0] = first;
  await renderer.compileComputeAsync(list, ({loaded, total}) => {
    trace.push([loaded, total]);
    if (loaded === 1) list.pop();
  });
  assert.deepEqual(trace.splice(0), [[1, 3], [2, 3]]);
  list[Symbol.iterator] = function* () { trace.push('enter'); yield old; };
  await renderer.compileComputeAsync(list, ({loaded, total}) => trace.push([loaded, total]));
  renderer.compute(list);
  assert.deepEqual(trace, ['enter', 'old', [1, 2], 'enter']);
  await assert.rejects(renderer.compileComputeAsync([first, null]), {code: 'THREE_COMPUTE_SOURCE'});
  assert.throws(() => renderer.compute([]), {code: 'THREE_COMPUTE_SOURCE'});
});

test('a pending compile starts onInit but never binds a disposed kernel behind earlier work', async t => {
  const {renderer, device} = fixture(t);
  await renderer.init();
  const trace = [], held = Promise.withResolvers(), entered = Promise.withResolvers();
  const create = device.createComputePipelineAsync;
  device.createComputePipelineAsync = descriptor => {
    entered.resolve();
    return held.promise.then(() => create(descriptor));
  };
  t.after(held.resolve);
  const first = N.Fn(() => {})().compute(1), second = N.Fn(() => {})().compute(2).onInit(() => trace.push('init'));
  t.after(() => { first.dispose(); second.dispose(); });
  const active = renderer.compileComputeAsync(first);
  await entered.promise;
  const pending = renderer.compileComputeAsync(second, () => trace.push('bound'));
  assert.deepEqual(trace, ['init']);
  second.dispose(); held.resolve();
  await active;
  await assert.rejects(pending, {code: 'THREE_COMPUTE_STALE'});
  assert.deepEqual(trace, ['init']);
  await renderer.compileComputeAsync(second, () => trace.push('bound'));
  assert.deepEqual(trace, ['init', 'init', 'bound']);
});

test('queued compute shares only the latest accepted uniform payload and retains its dispatch order', async t => {
  const f = fixture(t), out = N.instancedArray(1, 'vec4'), amount = N.uniform(.125);
  // Explicit workgroups leave amount as the only uniform, including at zero.
  const kernel = N.Fn(() => { out.element(0).assign(N.vec4(amount)); })().compute([1], [1]);
  t.after(() => kernel.dispose());
  await f.renderer.init();
  f.material.colorNode = N.vec3(.25);
  f.renderer.render(f.scene, f.camera);
  for (const value of [0, .125, .125, .625, .625, .125]) {
    amount.value = value;
    f.renderer.compute(kernel);
  }
  amount.value = 99;
  assert.equal(f.computes.length, 0);
  await drain(f.renderer);
  const buffers = [...f.computes[0].groups.values()].flatMap(group => group.entries)
    .map(entry => entry.resource.buffer);
  const slot = buffers.findIndex(buffer => buffer.usage & 64);
  const uniform = buffers[slot];
  assert.deepEqual(f.computes.map(pass => new Float32Array(pass.bytes[slot].buffer)[0]), [0, .125, .125, .625, .625, .125]);
  assert.equal(f.device.writes.filter(w => w.buffer === uniform).length, 3);
});

test('queued callback kernels retain per-call uniforms and storage consumers in the renderer FIFO', async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4');
  const step = N.uniform(.125).setName('callbackStep'); let dispatch = 0;
  const kernel = N.Fn(() => { values.element(0).assign(N.vec4(step)); })().compute(1).setName('queued-callback');
  f.material.colorNode = values.element(0).xyz; f.object.onBeforeRender = () => f.renderer.compute(kernel);
  f.device.onCompute = pass => { new Float32Array(storage(pass)[0].data).fill(++dispatch * .25); };
  t.after(() => kernel.dispose()); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); step.value = .625; f.renderer.render(f.scene, f.camera);
  step.value = 99; await drain(f.renderer);
  const uniforms = pass => pass.bytes.flatMap(bytes => [...new Float32Array(bytes.buffer)]);
  assert.equal(f.computes.length, 2);
  assert.ok(uniforms(f.computes[0]).includes(.125)); assert.ok(uniforms(f.computes[1]).includes(.625));
  assert.ok(!uniforms(f.computes[1]).includes(99));
  const gpu = storage(f.computes[0])[0];
  assert.deepEqual(draws(f).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .5]);
  assert.deepEqual(f.events, ['queued-callback', 'render', 'queued-callback', 'render']);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('initialized callback compute keeps the source undefined return value while submission is queued', async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4'), results = [];
  const kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1).setName('sync-callback-result');
  f.material.colorNode = values.element(0).xyz;
  f.object.onBeforeRender = () => results.push(f.renderer.compute(kernel));
  t.after(() => kernel.dispose()); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.deepEqual(results, [undefined, undefined], 'internal preparation cannot change source callback control flow');
  assert.equal(f.computes.length, 2); assert.equal(draws(f).length, 2);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('computeAsync keeps public overrides and waits for its submission without joining later rendering', async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4');
  const kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1).setName('async-call');
  f.material.colorNode = N.vec3(.5);
  const laterScene = new T.Scene(), laterMaterial = new T.MeshBasicNodeMaterial();
  laterMaterial.colorNode = N.vec3(.25, .5, .75);
  const laterObject = new T.Mesh(f.object.geometry, laterMaterial); laterObject.frustumCulled = false; laterScene.add(laterObject);
  let releaseEarlier, enteredEarlier, release, entered, completed = false, calls = 0;
  const earlierHeld = new Promise(resolve => { releaseEarlier = resolve; });
  const earlierPreparing = new Promise(resolve => { enteredEarlier = resolve; });
  const held = new Promise(resolve => { release = resolve; }), preparing = new Promise(resolve => { entered = resolve; });
  t.after(() => { releaseEarlier(); release(); kernel.dispose(); laterMaterial.dispose(); });
  await f.renderer.init();
  const prepare = f.renderer._prepare;
  f.renderer._prepare = function(destination, request) {
    if (request?.scene === f.scene) {
      enteredEarlier(); return earlierHeld.then(() => prepare.call(this, destination, request));
    }
    if (request?.scene === laterScene) {
      entered(); return held.then(() => prepare.call(this, destination, request));
    }
    return prepare.call(this, destination, request);
  };
  const compute = f.renderer.compute;
  f.renderer.compute = function(node, size) {
    calls++; assert.equal(this, f.renderer); assert.equal(node, kernel);
    const result = compute.call(this, node, size);
    assert.equal(result, undefined); return result;
  };
  f.renderer.render(f.scene, f.camera);
  const task = f.renderer.computeAsync(kernel); task.then(() => { completed = true; });
  f.renderer.render(laterScene, f.camera);
  await earlierPreparing; await new Promise(resolve => setImmediate(resolve));
  assert.equal(completed, false, 'computeAsync must wait for its own queued submission');
  assert.equal(f.computes.length, 0); releaseEarlier();
  await preparing; await new Promise(resolve => setImmediate(resolve));
  assert.equal(completed, true, 'later rendering preparation cannot extend this compute call');
  await task; assert.equal(calls, 1); assert.equal(f.computes.length, 1);
  assert.deepEqual(f.events, ['render', 'async-call']);
  release(); await drain(f.renderer);
  assert.deepEqual(f.events, ['render', 'async-call', 'render']);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('disposing initialized kernels after compute retains source dispatch order across a pending render', async t => {
  const f = fixture(t, {background: false}), reference = fixture(t, {background: false});
  const values = N.instancedArray(1, 'vec4'), amount = N.uniform(.125).setName('retiredAmount');
  const kernel = N.Fn(() => { values.element(0).addAssign(N.vec4(amount)); })().compute(1).setName('first-generation');
  let initializations = 0; kernel.onInit(() => initializations++);

  // The pinned public method and backend submit both generations before each
  // initialized compute() returns. Cache disposal cannot retract that work.
  const backend = new SourceWebGPUBackend(); backend.device = reference.device;
  const compiled = new Map(), sourceKernel = N.Fn(() => {})().compute(1).setName('first-generation');
  let sourceInitializations = 0; sourceKernel.onInit(() => sourceInitializations++);
  const source = {_initialized: true, _isDeviceLost: false, backend, info: reference.renderer.info,
    inspector: {beginCompute() {}, finishCompute() {}},
    _nodes: {nodeFrame: {renderId: 0}, updateBeforeForCompute() {}, updateForCompute() {}, updateAfterForCompute() {}, delete() {}},
    _bindings: {updateForCompute() {}, getForCompute: () => [], deleteForCompute() {}},
    _pipelines: {has: node => compiled.has(node), delete: node => compiled.delete(node), getForCompute(node) {
      if (!compiled.has(node)) {
        const pipeline = {}; compiled.set(node, pipeline);
        backend.get(pipeline).pipeline = {compute: {module: {label: node.name}}};
      }
      return compiled.get(node);
    }}};
  backend.renderer = source;
  assert.equal(SourceRenderer.prototype.compute.call(source, sourceKernel), undefined);
  assert.deepEqual(reference.events, ['first-generation']);
  sourceKernel.dispose(); sourceKernel.setName('second-generation');
  assert.equal(SourceRenderer.prototype.compute.call(source, sourceKernel, [3]), undefined);
  sourceKernel.dispose();

  let release, entered;
  const held = new Promise(resolve => { release = resolve; }), preparing = new Promise(resolve => { entered = resolve; });
  t.after(() => { release(); kernel.dispose(); sourceKernel.dispose(); });
  await f.renderer.init();
  const prepare = f.renderer._prepare;
  f.renderer._prepare = function(destination, request) {
    entered(); return held.then(() => prepare.call(this, destination, request));
  };
  f.renderer.render(f.scene, f.camera); await preparing;
  assert.equal(f.renderer.compute(kernel), undefined);
  kernel.dispose(); amount.value = .625; kernel.setName('second-generation');
  const second = f.renderer.computeAsync(kernel, [3]);
  second.catch(() => {});
  kernel.dispose(); amount.value = 99; kernel.setName('future-generation');
  assert.equal(f.computes.length, 0, 'accepted compute waits behind render preparation');
  release(); await second; await drain(f.renderer);
  assert.deepEqual(f.events, ['render', ...reference.events]);
  assert.deepEqual(f.computes.map(pass => pass.dispatches), reference.computes.map(pass => pass.dispatches));
  assert.equal(initializations, sourceInitializations); assert.equal(initializations, 2);
  const uniforms = pass => [...pass.groups.values()].flatMap(group => group.entries)
    .map(entry => entry.resource?.buffer).filter(buffer => buffer?.usage & 64);
  const capturedWords = pass => pass.bytes.flatMap(bytes => [...new Float32Array(bytes.buffer)]);
  assert.ok(capturedWords(f.computes[0]).includes(.125));
  assert.ok(capturedWords(f.computes[1]).includes(.625));
  assert.ok(f.computes.every(pass => !capturedWords(pass).includes(99)));
  assert.notEqual(uniforms(f.computes[0])[0], uniforms(f.computes[1])[0]);
  assert.ok(f.computes.flatMap(uniforms).every(buffer => buffer.destroyed), 'retired uniform generations release after submission');
  const buffer = storage(f.computes[0])[0];
  assert.equal(storage(f.computes[1])[0], buffer); assert.equal(buffer.destroyed, false);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  f.renderer.dispose(); assert.equal(buffer.destroyed, true);
});

test('pre-init compute forwards the original request to the public async override without dispatching', t => {
  const {renderer, events} = fixture(t, {background: false}), nodes = [], result = {};
  const previous = T.getConsoleFunction(), warnings = [];
  T.setConsoleFunction((level, message) => warnings.push([level, message]));
  renderer.computeAsync = function(input, size) {
    assert.equal(this, renderer); assert.equal(input, nodes); assert.equal(size, null);
    assert.equal(warnings.length, 1);
    return result;
  };
  try { assert.equal(renderer.compute(nodes), result); }
  finally { T.setConsoleFunction(previous); }
  assert.deepEqual(warnings, [['warn', 'THREE.Renderer: ".compute()" called before the backend is initialized. Try using ".computeAsync()" instead.']]);
  assert.equal(renderer._initialized, false);
  assert.deepEqual(events, []);
});

test('pre-init computeAsync selects the public compute method after init in the accepted queue position', async t => {
  const {renderer, events} = fixture(t, {background: false});
  const nodes = [], size = [1], calls = [];
  renderer.compute = () => calls.push('early');
  const request = renderer.computeAsync(nodes, size);
  assert.deepEqual(calls, []);
  renderer.compute = function(input, dispatch) {
    assert.equal(this, renderer); assert.equal(this._initialized, true);
    assert.equal(input, nodes); assert.equal(dispatch, size);
    calls.push('ready');
    throw new Error('override failed');
  };
  const later = new Promise((resolve, reject) => renderer._enqueue({transfer: true, resolve, reject,
    issue: () => calls.push('later')}));
  await assert.rejects(request, /override failed/);
  await later; await drain(renderer);
  assert.deepEqual(calls, ['ready', 'later']);
  assert.deepEqual(events, []);
});

test('concurrent computeAsync calls follow the source init and microtask order, ignoring override return values', async t => {
  const {renderer} = fixture(t, {background: false});
  async function observe(r) {
    const calls = [], init = r.init;
    let ready;
    r.init = function() { calls.push('init'); return ready = init.call(this); };
    r.compute = function(input) {
      calls.push(input);
      return {get then() { assert.fail('the source ignores the override return value'); }};
    };
    const one = r.computeAsync(1).then(() => calls.push('one'));
    const two = r.computeAsync(2).then(() => calls.push('two'));
    calls.push('returned');
    await ready; calls.push('ready');
    await Promise.all([one, two]);
    const three = r.computeAsync(3).then(() => calls.push('three'));
    queueMicrotask(() => calls.push('microtask'));
    await three;
    return calls;
  }
  const source = {_initialized: false, computeAsync: SourceRenderer.prototype.computeAsync,
    init() { return this.pending ??= Promise.resolve().then(() => { this._initialized = true; }); }};
  assert.deepEqual(await observe(renderer), await observe(source));
});

test('pre-init compute retains its source Promise and completes its accepted dispatch', async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4');
  const kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1).setName('before-init');
  t.after(() => kernel.dispose());
  const pending = f.renderer.compute(kernel);
  assert.ok(pending instanceof Promise); assert.equal(f.computes.length, 0);
  await pending; await drain(f.renderer);
  assert.equal(f.renderer._initialized, true); assert.deepEqual(f.events, ['before-init']);
});

for (const order of [['render', 'compute'], ['compute', 'render'], ['render', 'compute', 'render']])
test(`cold renderAsync and computeAsync submit shared storage in source order: ${order.join(' ')}`, async t => {
  const f = fixture(t, {background: false}), color = N.instancedArray(1, 'vec4');
  color.value.array.set([1, 0, 0, 1]);
  f.material.colorNode = color.element(0).xyz;
  const kernel = N.Fn(() => { color.element(0).assign(N.vec4(0, 1, 0, 1)); })().compute(1).setName('compute');
  t.after(() => kernel.dispose());
  const calls = order.map(method => method === 'render'
    ? f.renderer.renderAsync(f.scene, f.camera) : f.renderer.computeAsync(kernel));
  assert.deepEqual(f.events, []);
  await Promise.all(calls);
  assert.deepEqual(f.events, order);
});

test('nested async compute and a caught capture failure retain the outer submission completion', async t => {
  const f = fixture(t, {background: false}); f.material.colorNode = N.vec3(.5);
  const create = name => {
    const values = N.instancedArray(1, 'vec4');
    return N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1).setName(name);
  };
  const child = create('nested-child'), invalid = create('nested-invalid'), outer = create('nested-outer');
  let childTask, failedTask;
  outer.onInit(() => {
    failedTask = f.renderer.computeAsync(invalid, -1); failedTask.catch(() => {});
    childTask = f.renderer.computeAsync(child);
  });
  t.after(() => { child.dispose(); invalid.dispose(); outer.dispose(); }); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  await f.renderer.computeAsync(outer);
  assert.deepEqual(f.events, ['render', 'nested-child', 'nested-outer']);
  await childTask; await assert.rejects(failedTask, {code: 'THREE_COMPUTE_DISPATCH'});
  assert.equal(f.renderer.compute(child), undefined); await drain(f.renderer);
  assert.equal(f.events.at(-1), 'nested-child'); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('accepted callback compute remains submitted when a later object callback throws', async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4');
  const kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1).setName('accepted-callback');
  f.material.colorNode = values.element(0).xyz;
  f.object.onBeforeRender = () => { f.renderer.compute(kernel); throw Error('application callback failed'); };
  t.after(() => kernel.dispose()); await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), /application callback failed/); await drain(f.renderer);
  assert.deepEqual(f.events, ['accepted-callback']); assert.equal(draws(f).length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const resource of ['storage', 'indirect', 'attachment'])
test(`callback compute refuses a pending parent ${resource} alias before uploading or dispatching`, async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4');
  let kernel, indirect = null;
  if (resource === 'attachment') {
    const target = new T.RenderTarget(16, 16); f.renderer.setRenderTarget(target);
    kernel = N.Fn(() => { values.element(0).assign(N.textureLoad(target.texture, N.ivec2(0))); })().compute(1);
    t.after(() => target.dispose()); f.material.colorNode = N.vec3(.5);
  } else if (resource === 'indirect') {
    indirect = new T.IndirectStorageBufferAttribute(new Uint32Array([1, 1, 1]), 1);
    f.material.colorNode = N.vec3(N.storage(indirect, 'uint', 3).element(0).toFloat());
    kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1);
  } else {
    f.material.colorNode = values.element(0).xyz;
    kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1);
  }
  f.object.onAfterRender = () => f.renderer.compute(kernel, indirect);
  t.after(() => kernel.dispose()); await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0);
  assert.equal(f.device.writes.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('compute compilation from an object callback keeps its deferred resource boundary', async t => {
  const f = fixture(t, {background: false}), values = N.instancedArray(1, 'vec4');
  const kernel = N.Fn(() => { values.element(0).assign(N.vec4(.25)); })().compute(1);
  f.material.colorNode = N.vec3(.5);
  let attempt;
  f.object.onBeforeRender = () => { attempt = f.renderer.compileComputeAsync(kernel); attempt.catch(() => {}); };
  t.after(() => kernel.dispose()); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  await assert.rejects(attempt, {code: 'THREE_NODE_PROGRAM_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('geometry constructors run once, public compilation computes, and named storage retains native residency', async t => {
  const f = fixture(t), state = jelly(f);
  const companionMaterial = new T.MeshBasicMaterial({color: 0x336699}), companion = new T.Mesh(new T.PlaneGeometry(), companionMaterial);
  companion.renderOrder = -1; companion.frustumCulled = false; f.scene.add(companion);
  t.after(() => { companion.geometry.dispose(); companionMaterial.dispose(); });
  await f.renderer.init();
  const raw = f.renderer._makeOutputRequests(f.scene, f.camera, null, false);
  assert.equal(state.builds, 0, 'capturing compilation selections does not construct later geometry graphs');
  assert.equal(state.initializations, 0); assert.equal(f.computes.length, 0);
  for (const request of raw) f.renderer._releaseRequest(request);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(state.builds, 1); assert.equal(state.initializations, 1); assert.equal(f.computes.length, 2);
  assert.equal(draws(f).length, 0, 'compilation prepares resources without drawing');
  for (let frame = 0; frame < 3; frame++) {
    f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  }
  assert.equal(state.builds, 1); assert.equal(state.initializations, 1);
  assert.equal(state.kernels.length, 1); assert.equal(state.attributes.length, 1);
  assert.deepEqual(f.events.filter(event => event !== 'render'), ['geometry-init', 'geometry-step', 'geometry-step', 'geometry-step', 'geometry-step']);
  assert.ok(f.events.indexOf('geometry-step') < f.events.indexOf('render'));
  assert.equal(state.attributes[0].itemSize, 4); assert.equal(state.attributes[0].array.length, state.attributes[0].count * 4);
  const gpu = storage(f.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step'))[0];
  assert.ok(draws(f).some(draw => [...draw.streams.values()].includes(gpu)));
  assert.ok(packets(f).every(packet => packet.binding.nodeProgram === packets(f)[0].binding.nodeProgram));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('geometry compute emits the exact source graphics output and kernel WGSL', async t => {
  const reference = fixture(t, {background: false}), oracle = jelly(reference); await reference.renderer.init();
  const expected = sourceCode(reference), kernel = new T.WGSLNodeBuilder(null, reference.renderer);
  kernel.compute = oracle.kernels[0]; kernel.build();
  const f = fixture(t, {background: false}); jelly(f); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(packets(f)[0].binding.nodeProgram.vertex), canonical(expected.vertexShader));
  assert.equal(canonical(packets(f)[0].binding.nodeProgram.fragment), canonical(expected.fragmentShader));
  const update = f.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step');
  assert.equal(canonical(update.pipeline.compute.module.code), canonical(kernel.computeShader));
});

function sharedKernel(f, name = 'shared-geometry') {
  const attribute = new T.StorageBufferAttribute(1, 4), values = N.storage(attribute, 'vec4', 1);
  const kernel = N.Fn(() => { values.element(0).addAssign(N.vec4(.125, 0, 0, 0)); })().compute(1).setName(name);
  f.material.geometryNode = kernel; f.material.positionNode = N.positionLocal.add(values.element(0).xyz);
  return {attribute, values, kernel};
}

function inheritedKernel(f, frequency = 'frame') {
  const attribute = new T.StorageBufferAttribute(1, 4), values = N.storage(attribute, 'vec4', 1);
  const state = {attribute, values, step: N.uniform(.125), nextStep: .125, initializations: 0, observe: () => {}};
  class SimulationStep extends T.ComputeNode {
    constructor() {
      super(N.Fn(() => { values.element(0).addAssign(N.vec4(state.step, 0, 0, 0)); })(), [1]);
      this.count = 1; this.name = 'inherited-geometry-step';
      this.updateBeforeType = this.updateType = this.updateAfterType = frequency;
      this.onInit(() => { state.initializations++; });
    }
    updateBefore(frame) {
      state.observe('before', frame);
      if (state.retryBefore) { state.retryBefore = false; return false; }
      return super.updateBefore(frame);
    }
    update(frame) { state.observe('current', frame); state.step.value = state.nextStep; }
    updateAfter(frame) { state.observe('after', frame); }
  }
  class ApplicationStep extends SimulationStep {}
  state.kernel = new ApplicationStep();
  f.material.geometryNode = state.kernel; f.material.positionNode = N.positionLocal.add(values.element(0).xyz);
  return state;
}

function customSetupKernel(f, setup = () => {}) {
  const state = inheritedKernel(f); state.setups = [];
  state.kernel.setup = function (builder) {
    state.setups.push(builder.compute === this ? 'compute' : builder.object.name);
    setup(builder, state);
    return T.ComputeNode.prototype.setup.call(this, builder);
  };
  return state;
}
function sourceGeometryPrograms(t, f) {
  f.renderer.debug.onNodeBuilderCreated = null;
  const nodes = new SourceNodeManager(f.renderer,
    {createNodeBuilder: object => new T.WGSLNodeBuilder(object, f.renderer)});
  const objects = new SourceRenderObjects(f.renderer, nodes, {}, {delete() {}}, {deleteForRender() {}}, {});
  const lights = N.lights([]), context = {id: 0};
  t.after(() => objects.dispose());
  return {nodes, use(object = f.object, selectAttributes = true, passId = null) {
    lights.setLights(f.sourceLights ?? []);
    nodes.updateFog(f.scene); nodes.updateEnvironment(f.scene);
    const owner = objects.get(object, object.material, f.scene, f.camera, lights, context, null, passId);
    return {owner, state: owner.getNodeBuilderState(), attributes: selectAttributes ? owner.getAttributes() : null};
  }, passes(run, compilation = false) {
    const {renderer, object, scene, camera} = f;
    const previous = [renderer._handleObjectFunction, renderer._compilationPromises, renderer._currentRenderContext];
    const result = [], queue = [];
    renderer._currentRenderContext = context;
    renderer._compilationPromises = compilation ? queue : null;
    renderer._handleObjectFunction = compilation ? SourceRenderer.prototype._createObjectPipeline :
      (object, material, scene, camera, lights, group, clipping, passId) => result.push(run(object, passId));
    try {
      // compileAsync queues these work items while renderObject temporarily
      // selects each side, then builds with the restored material side.
      SourceRenderer.prototype.renderObject.call(renderer, object, scene, camera, object.geometry, object.material, null, lights);
      if (compilation) for (const work of queue) result.push(run(work.object, work.passId));
      return result;
    } finally {
      [renderer._handleObjectFunction, renderer._compilationPromises, renderer._currentRenderContext] = previous;
    }
  }};
}
function compileGeometry(f, object = f.object) {
  f.scene.updateMatrixWorld(); f.camera.updateMatrixWorld();
  const programs = f.renderer._nodeProgramSupport ??= createThreeNodePrograms({three: T, renderer: f.renderer});
  return programs.compile(object.material, object,
    {object, material: object.material, scene: f.scene, camera: f.camera, lights: f.sourceLights ?? [],
      frameId: f.renderer._nodes.nodeFrame.frameId, renderId: f.renderer.info.calls});
}

for (const custom of [false, true]) for (const precompile of [false, true]) for (const frequency of ['frame', 'object'])
test(`${custom ? 'custom' : 'lazy'} transparent geometry keeps source side construction and ${frequency} callbacks with precompile=${precompile}`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const states = [reference, candidate].map(f => {
    const state = inheritedKernel(f, frequency); state.setups = []; state.trace = [];
    Object.assign(f.material, {transparent: true, side: T.DoubleSide, opacity: .375});
    if (custom) state.kernel.setup = function (builder) {
      if (builder.object) state.setups.push(builder.material.side);
      return T.ComputeNode.prototype.setup.call(this, builder);
    };
    else f.material.geometryNode = N.Fn(({material}) => { state.setups.push(material.side); return state.kernel; })();
    state.observe = (stage, frame) => state.trace.push([stage, frame.object === null ? 'compute' : frame.material.side]);
    return state;
  });
  const [expected, actual] = states;
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), sourceDispatches = [], initialized = new WeakSet();
  source.nodes.nodeFrame = reference.renderer._nodes.nodeFrame;
  reference.renderer.compute = node => {
    const frame = source.nodes.nodeFrame, previous = frame.renderId; frame.renderId = ++reference.renderer.info.calls;
    try {
      if (!initialized.has(node)) { initialized.add(node); node.onInitFunction?.call(node, {renderer: reference.renderer}); }
      source.nodes.updateBeforeForCompute(node); source.nodes.updateForCompute(node);
      sourceDispatches.push(node); source.nodes.updateAfterForCompute(node);
    } finally { frame.renderId = previous; }
  };
  const sourcePhase = compilation => {
    source.nodes.nodeFrame.renderId = ++reference.renderer.info.calls;
    return source.passes((object, passId) => {
      const current = source.use(object, true, passId);
      source.nodes.updateBefore(current.owner); source.nodes.updateForRender(current.owner);
      source.nodes.updateAfter(current.owner);
      return current;
    }, compilation);
  };
  let steps = 0;
  candidate.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(++steps * .125);
  if (precompile) {
    sourcePhase(true); await candidate.renderer.compileAsync(candidate.scene, candidate.camera);
    assert.equal(draws(candidate).length, 0, 'precompilation preserves compute effects without submitting color draws');
  }
  const firstSource = sourcePhase(false);
  candidate.renderer.render(candidate.scene, candidate.camera);
  const firstPackets = packets(candidate).slice();
  for (const [f, state] of [[reference, expected], [candidate, actual]]) {
    f.material.opacity = .8125; state.nextStep = .625; f.renderer._nodes.nodeFrame.update();
  }
  const warmSource = sourcePhase(false);
  candidate.renderer.render(candidate.scene, candidate.camera);
  candidate.material.opacity = 99; actual.nextStep = 99;
  await drain(candidate.renderer);
  assert.deepEqual(actual.setups, expected.setups);
  assert.deepEqual(expected.setups, precompile ? [T.DoubleSide] : [T.BackSide, T.FrontSide]);
  assert.equal(firstSource[0].state === firstSource[1].state, precompile);
  assert.notEqual(firstSource[0].owner, firstSource[1].owner, 'source pass keys retain separate render objects');
  assert.equal(firstPackets.length, 2);
  assert.notEqual(firstPackets[0].binding.nodeProgram, firstPackets[1].binding.nodeProgram, 'each side retains its own binding owner');
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  const accepted = packets(candidate), submitted = draws(candidate);
  assert.equal(accepted.length, 4); assert.equal(submitted.length, 4);
  for (let index = 0; index < 4; index++) {
    const program = accepted[index].binding.nodeProgram, sourceState = (index < 2 ? firstSource : warmSource)[index % 2].state;
    assert.equal(canonical(program.vertex), canonical(sourceState.vertexShader));
    assert.equal(canonical(program.fragment), canonical(sourceState.fragmentShader));
    assert.equal(program, firstPackets[index % 2].binding.nodeProgram, 'warm side passes retain source construction');
    const uniforms = [...submitted[index].contents].filter(([buffer]) => buffer.usage & 64)
      .flatMap(([, bytes]) => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
    assert.ok(uniforms.includes(index < 2 ? .375 : .8125), 'submitted opacity belongs to the accepted draw');
    assert.ok(!uniforms.includes(99));
  }
  assert.deepEqual(submitted.map(draw => [draw.pipeline.primitive.frontFace, draw.pipeline.primitive.cullMode]),
    [['cw', 'back'], ['ccw', 'back'], ['cw', 'back'], ['ccw', 'back']]);
  assert.deepEqual(actual.trace, expected.trace, 'source side passes own callback order and update-frequency deduplication');
  assert.equal(candidate.computes.length, sourceDispatches.length);
  assert.equal(candidate.computes.length, frequency === 'frame' ? 2 : precompile ? 6 : 4);
  assert.equal(actual.initializations, expected.initializations); assert.equal(actual.initializations, 1);
  const compute = source.nodes.getForCompute(expected.kernel), gpu = storage(candidate.computes[0])[0];
  assert.ok(candidate.computes.every(pass => storage(pass)[0] === gpu));
  assert.ok(submitted.every(draw => draw.contents.has(gpu)), 'transparent graphics and compute share one resident storage allocation');
  assert.equal(canonical(candidate.computes[0].pipeline.compute.module.code), canonical(compute.computeShader));
  assert.ok(actual.attribute.array.every(value => value === 0), 'GPU writes do not mutate the public CPU attribute');
  assert.equal(candidate.material.side, T.DoubleSide); assert.equal(reference.material.side, T.DoubleSide);
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const custom of [false, true]) for (const precompile of [false, true])
test(`${custom ? 'custom' : 'lazy'} transparent generated vertices retain source storage selections with precompile=${precompile}`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  for (const f of [reference, candidate]) Object.assign(f.material, {transparent: true, side: T.DoubleSide, opacity: .5});
  const setup = custom ? customGeneratedGeometry : jelly, expected = setup(reference), actual = setup(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), records = new WeakMap(), initialized = new WeakSet(), dispatches = [];
  source.nodes.nodeFrame = reference.renderer._nodes.nodeFrame;
  const upload = new SourceAttributeUtils({device: reference.device, get(attribute) {
    let record = records.get(attribute); if (!record) records.set(attribute, record = {}); return record;
  }});
  reference.renderer.compute = node => {
    const frame = source.nodes.nodeFrame, previous = frame.renderId; frame.renderId = ++reference.renderer.info.calls;
    try {
      if (!initialized.has(node)) { initialized.add(node); node.onInitFunction?.call(node, {renderer: reference.renderer}); }
      source.nodes.updateBeforeForCompute(node); source.nodes.updateForCompute(node);
      for (const group of source.nodes.getForCompute(node).bindings) for (const binding of group.bindings)
        if (binding.isStorageBuffer) upload.createAttribute(binding.attribute, 160);
      dispatches.push(node.name); source.nodes.updateAfterForCompute(node);
    } finally { frame.renderId = previous; }
  };
  const sourcePhase = compilation => {
    source.nodes.nodeFrame.renderId = ++reference.renderer.info.calls;
    return source.passes((object, passId) => {
      const current = source.use(object, false, passId); source.nodes.updateBefore(current.owner);
      const attributes = current.owner.getAttributes();
      source.nodes.updateForRender(current.owner); source.nodes.updateAfter(current.owner);
      return {...current, selected: expected.attributes.findIndex(attribute => attributes.includes(attribute))};
    }, compilation);
  };
  let steps = 0;
  candidate.device.onCompute = pass => {
    if (pass.pipeline.compute.module.label === 'geometry-step') new Float32Array(storage(pass)[0].data).fill(++steps * .125);
  };
  if (precompile) { sourcePhase(true); await candidate.renderer.compileAsync(candidate.scene, candidate.camera); }
  const selected = [];
  for (let turn = 0; turn < 2; turn++) {
    if (turn) { reference.renderer._nodes.nodeFrame.update(); candidate.renderer._nodes.nodeFrame.update(); }
    selected.push(...sourcePhase(false)); candidate.renderer.render(candidate.scene, candidate.camera);
  }
  for (const attribute of actual.attributes) attribute.array.fill(99);
  await drain(candidate.renderer);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.initializations, expected.initializations);
  assert.deepEqual(candidate.computes.map(pass => pass.pipeline.compute.module.label), dispatches);
  const accepted = packets(candidate), submitted = draws(candidate);
  assert.equal(accepted.length, 4); assert.equal(submitted.length, 4);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  const computed = new Set(candidate.computes.filter(pass => pass.pipeline.compute.module.label === 'geometry-step').map(pass => storage(pass)[0]));
  for (let index = 0; index < 4; index++) {
    const packet = accepted[index], program = packet.binding.nodeProgram, draw = submitted[index], expectedUse = selected[index];
    assert.ok(expectedUse.selected >= 0);
    assert.equal(packet.binding.programGeometry.attributes.storagePosition.id, actual.attributes[expectedUse.selected].id);
    assert.equal(canonical(program.vertex), canonical(expectedUse.state.vertexShader));
    assert.equal(canonical(program.fragment), canonical(expectedUse.state.fragmentShader));
    const location = program.attributes.find(attribute => attribute.name === 'storagePosition').location;
    const gpu = draw.streams.get(draw.pipeline.vertex.buffers.findIndex(layout =>
      layout.attributes.some(attribute => attribute.shaderLocation === location)));
    assert.ok(computed.has(gpu), 'each side draws from the source-selected compute allocation');
    assert.notEqual(new Float32Array(draw.contents.get(gpu).buffer)[0], 99, 'queued draws do not upload later CPU edits over generated vertices');
  }
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

function shadedGeometry(t, f, feature = 'combined', Material = T.MeshStandardNodeMaterial) {
  f.material = new Material({color: 0x804020}); f.object.material = f.material;
  t.after(() => f.material.dispose());
  if (feature === 'light' || feature === 'combined') {
    const light = new T.DirectionalLight(new T.Color(.125, .25, .5), .75);
    light.position.set(2, 3, 4); f.sourceLights = [light, new T.HemisphereLight(0xffffff, 0x223344, .25)];
    f.scene.add(...f.sourceLights);
  }
  if (feature === 'map' || feature === 'combined') {
    const map = new T.DataTexture(new Uint8Array([63, 127, 191, 255]), 1, 1);
    map.needsUpdate = true; f.material.map = map; t.after(() => map.dispose());
  }
  if (feature === 'fog' || feature === 'combined') f.scene.fog = new T.FogExp2(0x102030, .0625);
  if (feature === 'environment' || feature === 'combined') {
    const map = new T.DataTexture(new Uint16Array(336 * 64 * 4).fill(0x3800), 336, 64, T.RGBAFormat, T.HalfFloatType);
    map.mapping = T.CubeUVReflectionMapping; map.minFilter = map.magFilter = T.LinearFilter;
    map.colorSpace = T.LinearSRGBColorSpace; map.needsUpdate = true;
    f.scene.environment = map; f.scene.environmentIntensity = .375; t.after(() => map.dispose());
  }
  return f;
}

for (const custom of [false, true]) for (const feature of ['light', 'map', 'fog', 'environment', 'combined'])
test(`${custom ? 'custom' : 'lazy'} geometry compute retains source ${feature} shading and construction keys`, async t => {
  const reference = shadedGeometry(t, fixture(t, {background: false}), feature);
  const candidate = shadedGeometry(t, fixture(t, {background: false}), feature);
  const setup = custom ? customGeneratedGeometry : jelly, expected = setup(reference), actual = setup(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), first = source.use().state, program = compileGeometry(candidate);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(program.vertex), canonical(first.vertexShader));
  assert.equal(canonical(program.fragment), canonical(first.fragmentShader));
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
  for (const f of [reference, candidate]) {
    if (f.sourceLights) f.sourceLights[0].intensity = 1.25;
    if (f.material.map) { f.material.map.image.data[0] = 239; f.material.map.needsUpdate = true; }
    if (f.scene.fog) f.scene.fog.density = .09375;
    f.scene.environmentIntensity = .625;
    f.material.geometryNode.needsUpdate = true; f.renderer.info.calls++;
  }
  assert.equal(source.use().state, first); assert.equal(compileGeometry(candidate), program);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1,
    'live shading and compute versions do not replay graphics construction');
  if (feature === 'light' || feature === 'fog' || feature === 'environment' || feature === 'combined') {
    for (const f of [reference, candidate]) {
      if (feature === 'light') { const light = new T.AmbientLight(0xffffff, .5); f.sourceLights.push(light); f.scene.add(light); }
      else if (feature === 'fog') f.scene.fog = new T.Fog(0x304050, 1, 9);
      else f.scene.environmentNode = N.uniform(new T.Color(.1875, .3125, .4375)).setName('geometryEnvironment');
      f.renderer.info.calls++;
    }
    const changed = source.use().state, rebuilt = compileGeometry(candidate);
    assert.notEqual(changed, first); assert.notEqual(rebuilt, program);
    assert.equal(actual.builds, expected.builds, 'dynamic source scene keys own geometry setup invalidation');
    assert.equal(canonical(rebuilt.vertex), canonical(changed.vertexShader));
    assert.equal(canonical(rebuilt.fragment), canonical(changed.fragmentShader));
  }
});

for (const Material of [T.MeshBasicNodeMaterial, T.MeshPhysicalNodeMaterial])
for (const kind of ['InstancedMesh', 'SkinnedMesh'])
test(`textured ${Material.name} geometry compute composes with ${kind} source construction`, async t => {
  const reference = shadedGeometry(t, fixture(t, {background: false}), 'combined', Material);
  const candidate = shadedGeometry(t, fixture(t, {background: false}), 'combined', Material);
  for (const f of [reference, candidate]) deformingGeometryObject(f, kind);
  const expected = customGeneratedGeometry(reference), actual = customGeneratedGeometry(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), state = source.use().state, program = compileGeometry(candidate);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(program.vertex), canonical(state.vertexShader));
  assert.equal(canonical(program.fragment), canonical(state.fragmentShader));
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
});

test('shared shaded geometry constructors retain each material map and uniform bindings', async t => {
  const reference = shadedGeometry(t, fixture(t, {background: false}));
  const candidate = shadedGeometry(t, fixture(t, {background: false}));
  const groups = [reference, candidate].map(f => {
    f.object.name = 'A'; f.material.color.setRGB(.1875, .3125, .4375); f.material.roughness = .125;
    const state = customSetupKernel(f), material = f.material.clone();
    const map = new T.DataTexture(new Uint8Array([211, 127, 191, 255]), 1, 1);
    map.needsUpdate = true; material.map = map; material.color.setRGB(.5625, .6875, .8125); material.roughness = .625;
    const other = new T.Mesh(f.object.geometry, material); other.name = 'B'; other.frustumCulled = false; other.renderOrder = 1;
    f.scene.add(other); t.after(() => { material.dispose(); map.dispose(); });
    return {f, state, objects: [f.object, other]};
  });
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), states = groups[0].objects.map(object => source.use(object).state);
  const programs = groups[1].objects.map(object => compileGeometry(candidate, object));
  assert.equal(states[0], states[1], 'same-layout maps and live material values share the pinned source builder');
  assert.notEqual(programs[0], programs[1], 'each render object retains its own bindings');
  assert.deepEqual(groups[1].state.setups, groups[0].state.setups); assert.deepEqual(groups[1].state.setups, ['A']);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  for (const program of programs) {
    assert.equal(canonical(program.vertex), canonical(states[0].vertexShader));
    assert.equal(canonical(program.fragment), canonical(states[0].fragmentShader));
  }
  candidate.renderer.render(candidate.scene, candidate.camera);
  candidate.material.color.setRGB(.21875, .34375, .46875);
  groups[1].objects[1].material.color.setRGB(.59375, .71875, .84375);
  candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera);
  await drain(candidate.renderer); await candidate.renderer.waitForGPU();
  const accepted = candidate.captures.flatMap(frame => frame.draws ?? []), submitted = draws(candidate);
  assert.equal(accepted.length, 4); assert.equal(submitted.length, 4);
  const values = packet => packet.nodeUniforms.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
  for (const [index, color] of [.1875, .5625, .21875, .59375].entries()) assert.ok(values(accepted[index]).includes(color));
  for (const [index, value] of [63, 211, 63, 211].entries()) {
    const sampled = [...submitted[index].groups.values()].flatMap(({group}) => group.entries)
      .map(entry => entry.resource?.texture).filter(Boolean);
    const map = candidate.uploads.find(upload => upload.bytes.length === 4 && upload.bytes[0] === value).texture;
    assert.ok(sampled.includes(map), `draw ${index} samples its own material map`);
    assert.equal(accepted[index].binding.nodeProgram, programs[index % 2]);
  }
  assert.deepEqual(groups[1].state.setups.filter(name => name !== 'compute'), ['A']);
  assert.equal(groups[1].state.initializations, 1); assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const custom of [false, true])
test(`${custom ? 'custom' : 'lazy'} lit geometry compute captures queued map, fog and environment values`, async t => {
  const f = shadedGeometry(t, fixture(t, {background: false})), state = (custom ? customGeneratedGeometry : jelly)(f);
  await f.renderer.init(); let steps = 0;
  f.device.onCompute = pass => {
    if (pass.pipeline.compute.module.label === 'geometry-step') new Float32Array(storage(pass)[0].data).fill(++steps * .25);
  };
  f.renderer.render(f.scene, f.camera);
  f.material.map.image.data[0] = 239; f.material.map.needsUpdate = true;
  f.scene.fog.density = .09375; f.scene.environmentIntensity = .625; f.sourceLights[0].intensity = 1.25;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  f.material.map.image.data[0] = 17; f.scene.fog.density = 99; f.scene.environmentIntensity = 99;
  f.sourceLights[0].intensity = 99;
  await drain(f.renderer); await f.renderer.waitForGPU();
  const accepted = packets(f), submitted = draws(f), first = accepted[0].binding.nodeProgram;
  assert.equal(accepted.length, 2); assert.equal(submitted.length, 2);
  assert.equal(accepted[1].binding.nodeProgram, first); assert.equal(state.builds, 1); assert.equal(state.initializations, 1);
  assert.match(first.fragment, /directDiffuse/); assert.match(first.fragment, /roughnessToMip/);
  const values = packet => packet.nodeUniforms.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
  assert.ok(values(accepted[0]).includes(.0625)); assert.ok(values(accepted[0]).includes(.375));
  assert.ok(values(accepted[1]).includes(.09375)); assert.ok(values(accepted[1]).includes(.625));
  assert.ok(values(accepted[0]).includes(.1875)); assert.ok(values(accepted[1]).includes(.15625));
  assert.ok(accepted.every(packet => !values(packet).includes(12.375)), 'light colors retain the accepted intensity');
  assert.ok(accepted.every(packet => !values(packet).includes(99)));
  assert.deepEqual(f.uploads.filter(upload => upload.bytes.length === 4).map(upload => upload.bytes[0]), [63, 239]);
  const gpu = storage(f.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step'))[0];
  assert.ok(submitted.every(draw => [...draw.streams.values()].includes(gpu)));
  assert.deepEqual(submitted.map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .5]);
  assert.deepEqual(f.events, ['geometry-init', 'geometry-step', 'render', 'geometry-step', 'render']);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function morphGeometry(f, kind = 'Mesh') {
  if (kind !== 'Mesh') deformingGeometryObject(f, kind);
  const geometry = f.object.geometry;
  geometry.morphAttributes.position = [.25, .75].map(offset => {
    const attribute = geometry.attributes.position.clone();
    for (let index = 0; index < attribute.count; index++) attribute.setZ(index, attribute.getZ(index) + offset);
    return attribute;
  });
  geometry.morphAttributes.normal = [.125, .375].map(offset => {
    const attribute = geometry.attributes.normal.clone();
    for (let index = 0; index < attribute.count; index++) attribute.setY(index, attribute.getY(index) + offset);
    return attribute;
  });
  geometry.morphTargetsRelative = kind === 'InstancedMesh';
  f.object.updateMorphTargets(); f.object.morphTargetInfluences = [.125, .375];
  if (kind === 'InstancedMesh') {
    f.object.setMorphAt(0, {morphTargetInfluences: [.125, .375]});
    f.object.setMorphAt(1, {morphTargetInfluences: [.25, .5]});
    f.object.morphTexture.needsUpdate = true;
    f.object.morphTargetInfluences = undefined;
  }
}

for (const kind of ['Mesh', 'SkinnedMesh', 'InstancedMesh']) for (const custom of [false, true])
test(`${custom ? 'custom' : 'lazy'} geometry compute composes with ${kind} morphs and queued weights`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const setup = custom ? customGeneratedGeometry : jelly;
  for (const f of [reference, candidate]) morphGeometry(f, kind);
  const expected = setup(reference), actual = setup(candidate);
  for (const f of [reference, candidate]) {
    // Consume the source-deformed position: replacing it with the generated
    // attribute alone would erase the morph/skinning effect under test.
    f.material.positionNode = N.positionLocal.add(N.attribute('storagePosition').mul(.125));
    t.after(() => f.object.morphTexture?.dispose());
  }
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), graphics = source.use().state;
  const compute = source.nodes.getForCompute(expected.kernels[0]);
  let steps = 0;
  candidate.device.onCompute = pass => {
    if (pass.pipeline.compute.module.label === 'geometry-step') new Float32Array(storage(pass)[0].data).fill(++steps * .25);
  };
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const first = packets(candidate)[0], descriptor = first.binding.nodeProgram;
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(descriptor.vertex), canonical(graphics.vertexShader));
  assert.equal(canonical(descriptor.fragment), canonical(graphics.fragmentShader));
  assert.match(descriptor.vertex, /textureLoad/);
  assert.equal(canonical(candidate.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step').pipeline.compute.module.code),
    canonical(compute.computeShader));
  const saved = first.nodeUniforms.map(bytes => bytes.slice());
  if (kind === 'InstancedMesh') {
    candidate.object.setMorphAt(0, {morphTargetInfluences: [.625, .125]});
    candidate.object.setMorphAt(1, {morphTargetInfluences: [.75, .25]});
    candidate.object.morphTexture.needsUpdate = true;
  } else candidate.object.morphTargetInfluences = [.625, .125];
  candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera);
  candidate.object.morphTargetInfluences?.fill(99);
  if (kind === 'InstancedMesh') candidate.object.morphTexture.image.data.fill(99);
  await drain(candidate.renderer); await candidate.renderer.waitForGPU();
  const second = packets(candidate)[1];
  assert.equal(second.binding.nodeProgram, descriptor, 'live weights retain source geometry construction');
  assert.equal(actual.builds, 1); assert.equal(actual.initializations, 1);
  assert.deepEqual(first.nodeUniforms, saved, 'later weights cannot mutate accepted uniforms');
  const values = packet => packet.nodeUniforms.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
  assert.ok(!values(second).includes(99), 'deferred submission keeps the accepted source weights');
  if (kind === 'InstancedMesh') {
    const weights = candidate.uploads.filter(upload => upload.texture.width === 3 && upload.texture.height === 2);
    assert.deepEqual(weights.map(upload => [...new Float32Array(upload.bytes.buffer)]),
      [[1, .125, .375, 1, .25, .5], [1, .625, .125, 1, .75, .25]]);
  } else {
    assert.ok(values(first).includes(.375)); assert.ok(values(second).includes(.625));
    assert.notDeepEqual(second.nodeUniforms, saved);
  }
  const gpu = storage(candidate.computes.find(pass => pass.pipeline.compute.module.label === 'geometry-step'))[0];
  assert.ok(draws(candidate).every(draw => [...draw.streams.values()].includes(gpu)));
  assert.deepEqual(draws(candidate).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .5]);
  assert.deepEqual(candidate.events, ['geometry-init', 'geometry-step', 'render', 'geometry-step', 'render']);
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const custom of [false, true])
test(`${custom ? 'custom' : 'lazy'} geometry morph construction follows source target keys and disposal`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  for (const f of [reference, candidate]) morphGeometry(f);
  const setup = custom ? customGeneratedGeometry : jelly, expected = setup(reference), actual = setup(candidate);
  for (const f of [reference, candidate]) f.material.positionNode = N.positionLocal.add(N.attribute('storagePosition').mul(.125));
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference);
  const compare = () => {
    const state = source.use().state, descriptor = compileGeometry(candidate);
    assert.equal(actual.builds, expected.builds, 'source construction boundaries govern geometry setup');
    const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
    assert.equal(canonical(descriptor.vertex), canonical(state.vertexShader));
    assert.equal(canonical(descriptor.fragment), canonical(state.fragmentShader));
    return {state, descriptor};
  };
  const first = compare();
  for (const f of [reference, candidate]) {
    f.object.morphTargetInfluences = [.625, .125]; f.object.geometry.morphTargetsRelative = true;
    f.renderer.info.calls++;
  }
  assert.equal(compare().state, first.state, 'weight and relative-mode changes keep source construction');
  // The first invalidation sees the attribute added by geometry setup in the
  // source material key. Compare that real reconstruction before testing a
  // version-only update of the resulting stable layout.
  for (const f of [reference, candidate]) { f.material.needsUpdate = true; f.renderer.info.calls++; }
  const versioned = compare();
  for (const f of [reference, candidate]) { f.material.needsUpdate = true; f.renderer.info.calls++; }
  assert.equal(compare().state, versioned.state);
  for (const f of [reference, candidate]) {
    f.object.geometry.morphAttributes.position[0] = f.object.geometry.morphAttributes.position[0].clone();
    f.renderer.info.calls++;
  }
  assert.equal(compare().state, versioned.state, 'target identity changes wait for source material invalidation');
  for (const f of [reference, candidate]) { f.material.needsUpdate = true; f.renderer.info.calls++; }
  const replaced = compare();
  assert.notEqual(replaced.state, versioned.state); assert.notEqual(replaced.descriptor, versioned.descriptor);
  for (const f of [reference, candidate]) { f.object.geometry.dispose(); f.renderer.info.calls++; }
  assert.equal(compare().state, replaced.state, 'geometry residency disposal retains the source morph graph');
  for (const f of [reference, candidate]) { f.material.dispose(); f.renderer.info.calls++; }
  assert.notEqual(compare().state, replaced.state, 'material disposal releases the source construction');
  assert.equal(actual.initializations, 0); assert.equal(candidate.computes.length, 0);
});

test('shaded geometry compute rejects malformed material contexts and overridden light setup before construction', async t => {
  for (const feature of ['material context', 'authored lights']) {
    const f = shadedGeometry(t, fixture(t, {background: false}), 'combined', T.MeshPhysicalNodeMaterial);
    const state = customGeneratedGeometry(f);
    if (feature === 'material context') f.material.contextNode = N.context({getAO: 1});
    else { f.material.lightsNode = N.lights([]); f.material.lightsNode.setup = () => { throw new Error('unexpected light setup'); }; }
    await f.renderer.init();
    assert.throws(() => compileGeometry(f), {code: feature === 'material context' ? 'THREE_NODE_PROGRAM_PASS' : 'THREE_NODE_PROGRAM_GRAPH'}, feature);
    assert.equal(state.builds, 0); assert.equal(state.initializations, 0); assert.equal(f.computes.length, 0);
  }
});

for (const custom of [false, true]) for (const precompile of [false, true])
test(`${custom ? 'custom' : 'lazy'} authored lighting and material contexts preserve queued compute draws with precompile=${precompile}`, async t => {
  const reference = shadedGeometry(t, fixture(t, {background: false}), 'none');
  const candidate = shadedGeometry(t, fixture(t, {background: false}), 'none');
  const states = [reference, candidate].map(f => {
    const state = inheritedKernel(f, 'frame'); state.setups = 0; state.trace = [];
    if (custom) state.kernel.setup = function (builder) {
      if (builder.object) state.setups++;
      return T.ComputeNode.prototype.setup.call(this, builder);
    };
    else f.material.geometryNode = N.Fn(() => { state.setups++; return state.kernel; })();
    const ao = N.uniform(.375).setName('geometryMaterialOcclusion');
    const gi = N.uniform(new T.Vector3(.1875, .3125, .5625)).setName('geometryMaterialIrradiance');
    const gain = N.uniform(.625).setName('geometryMaterialOutput').onObjectUpdate(frame => {
      assert.equal(frame.renderer, f.renderer); assert.equal(frame.material, f.material); assert.equal(frame.object, f.object);
      state.trace.push(['output', gain.value]); return gain.value;
    });
    f.renderer.contextNode = N.builtinAOContext(N.uniform(.125).setName('ignoredGeometryRendererAO'));
    f.material.contextNode = N.context({getAO: () => ao, getOutput: output => N.vec4(output.rgb.mul(gain), output.a)});
    f.material.lightsNode = N.lights([new T.IrradianceNode(gi)]);
    f.renderer.lighting.enabled = false; f.material.lights = false;
    state.observe = (stage, frame) => state.trace.push([stage, frame.object === null ? 'compute' : 'draw']);
    return Object.assign(state, {ao, gi, gain});
  });
  const [expected, actual] = states;
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), initialized = new WeakSet(), sourceDispatches = [];
  source.nodes.nodeFrame = reference.renderer._nodes.nodeFrame;
  reference.renderer.compute = node => {
    const frame = source.nodes.nodeFrame, previous = frame.renderId; frame.renderId = ++reference.renderer.info.calls;
    try {
      if (!initialized.has(node)) { initialized.add(node); node.onInitFunction?.call(node, {renderer: reference.renderer}); }
      source.nodes.updateBeforeForCompute(node); source.nodes.updateForCompute(node);
      sourceDispatches.push(node); source.nodes.updateAfterForCompute(node);
    } finally { frame.renderId = previous; }
  };
  const sourcePhase = compilation => {
    source.nodes.nodeFrame.renderId = ++reference.renderer.info.calls;
    return source.passes(object => {
      const selected = source.use(object);
      source.nodes.updateBefore(selected.owner); source.nodes.updateForRender(selected.owner); source.nodes.updateAfter(selected.owner);
      return selected;
    }, compilation)[0];
  };
  let steps = 0;
  candidate.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(++steps * .25);
  if (precompile) {
    sourcePhase(true); await candidate.renderer.compileAsync(candidate.scene, candidate.camera);
    assert.equal(draws(candidate).length, 0);
  }
  const firstSource = sourcePhase(false); candidate.renderer.render(candidate.scene, candidate.camera);
  for (const [f, state] of [[reference, expected], [candidate, actual]]) {
    state.ao.value = .8125; state.gi.value.set(.21875, .46875, .71875); state.gain.value = .875;
    f.material.contextNode = N.builtinAOContext(N.uniform(.9375).setName('pendingGeometryAO'));
    f.material.lightsNode = N.lights([new T.IrradianceNode(N.vec3(.9375))]);
    state.nextStep = .5; f.renderer._nodes.nodeFrame.update();
  }
  const warmSource = sourcePhase(false); candidate.renderer.render(candidate.scene, candidate.camera);
  actual.ao.value = actual.gain.value = actual.nextStep = 99; actual.gi.value.setScalar(99);
  await drain(candidate.renderer); await candidate.renderer.waitForGPU();
  const accepted = packets(candidate), submitted = draws(candidate), canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(accepted.length, 2); assert.equal(submitted.length, 2);
  assert.equal(actual.setups, expected.setups); assert.equal(actual.setups, 1);
  assert.equal(firstSource.state, warmSource.state);
  assert.equal(accepted[0].binding.nodeProgram, accepted[1].binding.nodeProgram);
  assert.deepEqual(actual.trace, expected.trace, 'source NodeFrame preserves compute and authored lighting update order');
  assert.equal(candidate.computes.length, sourceDispatches.length); assert.equal(candidate.computes.length, 2);
  assert.equal(actual.initializations, 1); assert.equal(actual.initializations, expected.initializations);
  for (const [index, sourceState] of [firstSource.state, warmSource.state].entries()) {
    const program = accepted[index].binding.nodeProgram;
    assert.equal(canonical(program.vertex), canonical(sourceState.vertexShader));
    assert.equal(canonical(program.fragment), canonical(sourceState.fragmentShader));
    assert.doesNotMatch(program.fragment, /ignoredGeometryRendererAO/);
    assert.doesNotMatch(program.fragment, /pendingGeometryAO/, 'unversioned replacements retain the selected source graph');
    const uniforms = accepted[index].nodeUniforms.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
    assert.ok(uniforms.includes(index ? .8125 : .375)); assert.ok(uniforms.includes(index ? .875 : .625));
    assert.ok(uniforms.includes(index ? .21875 : .1875)); assert.ok(!uniforms.includes(99));
  }
  const compute = source.nodes.getForCompute(expected.kernel), gpu = storage(candidate.computes[0])[0];
  assert.equal(canonical(candidate.computes[0].pipeline.compute.module.code), canonical(compute.computeShader));
  assert.ok(candidate.computes.every(pass => storage(pass)[0] === gpu));
  assert.deepEqual(submitted.map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .5]);
  assert.ok(actual.attribute.array.every(value => value === 0));
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const kind of ['InstancedMesh', 'SkinnedMesh'])
test(`custom geometry constructors retain source ${kind} sharing and later geometry selection`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const groups = [reference, candidate].map(f => {
    const a = deformingGeometryObject(f, kind); a.name = 'A';
    const state = customSetupKernel(f), b = deformingGeometryObject({...f}, kind); b.name = 'B';
    f.scene.add(a); if (kind === 'SkinnedMesh') b.skeleton.bones[1].position.y = .875;
    else b.setMatrixAt(1, new T.Matrix4().makeTranslation(.875, 0, 0));
    return {f, a, b, state};
  });
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  const compare = name => {
    const expected = source.use(groups[0][name]), program = compileGeometry(candidate, groups[1][name]);
    assert.equal(canonical(program.vertex), canonical(expected.state.vertexShader));
    assert.equal(canonical(program.fragment), canonical(expected.state.fragmentShader));
    assert.deepEqual(groups[1].state.setups, groups[0].state.setups);
    return {expected, program};
  };
  const first = compare('a'), second = compare('b');
  assert.equal(first.expected.state === second.expected.state, kind === 'SkinnedMesh',
    'skin builders share by bone count while Instance.js retains the source object UUID');
  assert.notEqual(first.program, second.program, 'each render object owns its binding wrappers');
  assert.deepEqual(groups[1].state.setups, kind === 'SkinnedMesh' ? ['A'] : ['A', 'B']);
  for (const {f, a} of groups) {
    const geometry = a.geometry.clone(); a.geometry = geometry;
    geometry.attributes.position.setX(0, .875); f.renderer.info.calls++;
    t.after(() => geometry.dispose());
  }
  const changed = compare('a');
  assert.equal(changed.expected.state, first.expected.state, 'source geometry replacement retains its constructed graph');
  assert.equal(changed.program.vertex, first.program.vertex);
  for (const {f} of groups) { f.material.needsUpdate = true; f.renderer.info.calls++; }
  const invalidated = compare('a');
  assert.equal(invalidated.expected.state, first.expected.state, 'equal geometry layout retains the source material key');
  assert.equal(invalidated.program.vertex, first.program.vertex);
  assert.deepEqual(groups[1].state.setups, kind === 'SkinnedMesh' ? ['A'] : ['A', 'B']);
});

test('custom geometry setup follows source shared keys, final-owner release and geometry disposal', async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const expected = customSetupKernel(reference), actual = customSetupKernel(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference);
  const groups = [reference, candidate].map(f => {
    f.object.name = 'A';
    const other = new T.Mesh(f.object.geometry, f.material); other.name = 'B'; f.scene.add(other);
    return {f, a: f.object, b: other};
  });
  const first = source.use(groups[0].a), next = source.use(groups[0].b);
  const firstCandidate = compileGeometry(candidate, groups[1].a), secondCandidate = compileGeometry(candidate, groups[1].b);
  assert.equal(first.state, next.state); assert.notEqual(firstCandidate, secondCandidate);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  for (const program of [firstCandidate, secondCandidate]) {
    assert.equal(canonical(program.vertex), canonical(first.state.vertexShader));
    assert.equal(canonical(program.fragment), canonical(first.state.fragmentShader));
  }
  assert.deepEqual(actual.setups, expected.setups); assert.deepEqual(actual.setups, ['A']);
  for (const {f} of groups) { f.material.needsUpdate = true; f.object.geometry.dispose(); f.renderer.info.calls++; }
  assert.equal(source.use().state, first.state);
  assert.equal(compileGeometry(candidate).vertex, firstCandidate.vertex);
  for (const group of groups) {
    group.a.dispatchEvent({type: 'dispose'});
    group.c = new T.Mesh(group.a.geometry, group.f.material); group.c.name = 'C'; group.f.scene.add(group.c);
  }
  assert.equal(source.use(groups[0].c).state, first.state); compileGeometry(candidate, groups[1].c);
  assert.deepEqual(actual.setups, ['A']);
  for (const group of groups) {
    group.b.dispatchEvent({type: 'dispose'}); group.c.dispatchEvent({type: 'dispose'});
    group.d = new T.Mesh(group.a.geometry, group.f.material); group.d.name = 'D'; group.f.scene.add(group.d);
  }
  const finalSource = source.use(groups[0].d).state, finalCandidate = compileGeometry(candidate, groups[1].d);
  assert.notEqual(finalSource, first.state);
  assert.equal(canonical(finalCandidate.vertex), canonical(finalSource.vertexShader));
  assert.equal(canonical(finalCandidate.fragment), canonical(finalSource.fragmentShader));
  assert.deepEqual(actual.setups, expected.setups); assert.deepEqual(actual.setups, ['A', 'D']);
});

test('lazy float attributes retain pre-setup keys and refresh source geometry without setup replay', async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const setup = builder => {
    if (builder.object && !builder.geometry.hasAttribute('setupOffset')) builder.geometry.setAttribute('setupOffset',
      new T.Float32BufferAttribute(new Float32Array(builder.geometry.attributes.position.count * 3), 3));
  };
  const expected = customSetupKernel(reference, setup), actual = customSetupKernel(candidate, setup);
  for (const [f, state] of [[reference, expected], [candidate, actual]]) {
    f.object.name = 'A'; f.material.positionNode = N.attribute('setupOffset').add(state.values.element(0).xyz);
    await f.renderer.init();
  }
  const source = sourceGeometryPrograms(t, reference), first = source.use(), firstCandidate = compileGeometry(candidate);
  const others = [reference, candidate].map(f => ['B', 'C'].map(name => {
    const object = new T.Mesh(f.object.geometry, f.material); object.name = name; f.scene.add(object); return object;
  }));
  const second = source.use(others[0][0]), third = source.use(others[0][1]);
  const secondCandidate = compileGeometry(candidate, others[1][0]), thirdCandidate = compileGeometry(candidate, others[1][1]);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  for (const [actual, expected] of [[firstCandidate, first], [secondCandidate, second], [thirdCandidate, third]]) {
    assert.equal(canonical(actual.vertex), canonical(expected.state.vertexShader));
    assert.equal(canonical(actual.fragment), canonical(expected.state.fragmentShader));
  }
  assert.notEqual(first.owner.initialCacheKey, second.owner.initialCacheKey);
  assert.notEqual(first.state, second.state); assert.equal(second.state, third.state);
  assert.deepEqual(actual.setups, expected.setups); assert.deepEqual(actual.setups, ['A', 'B']);
  for (const f of [reference, candidate]) { f.material.needsUpdate = true; f.renderer.info.calls++; }
  assert.equal(source.use().state, second.state);
  const moved = compileGeometry(candidate); assert.notEqual(moved, firstCandidate);
  for (const f of [reference, candidate]) {
    f.object.geometry.setAttribute('setupOffset', new T.Float32BufferAttribute(
      new Float32Array(f.object.geometry.attributes.position.count * 3).fill(.125), 3));
    const geometry = f.object.geometry.clone(); t.after(() => geometry.dispose()); f.object.geometry = geometry;
  }
  const changed = source.use(), changedCandidate = compileGeometry(candidate);
  assert.equal(changed.state, second.state);
  assert.ok(changed.attributes.includes(reference.object.geometry.attributes.setupOffset));
  assert.equal(candidate.renderer._nodeProgramSupport.geometry(changedCandidate).attributes.setupOffset,
    candidate.object.geometry.attributes.setupOffset);
  assert.equal(canonical(changedCandidate.vertex), canonical(changed.state.vertexShader));
  assert.equal(canonical(changedCandidate.fragment), canonical(changed.state.fragmentShader));
  assert.deepEqual(actual.setups, expected.setups); assert.deepEqual(actual.setups, ['A', 'B']);
});

test('custom setup separates source graphics and compute versions through public compilation and queued draws', async t => {
  const f = fixture(t, {background: false}), state = customSetupKernel(f);
  const reference = fixture(t, {background: false}), expected = customSetupKernel(reference);
  reference.object.name = 'A'; await reference.renderer.init();
  const source = sourceGeometryPrograms(t, reference), sourceGraphics = source.use().state,
    sourceCompute = source.nodes.getForCompute(expected.kernel);
  f.object.name = 'A';
  const other = new T.Mesh(f.object.geometry, f.material); other.name = 'B'; other.frustumCulled = false; f.scene.add(other);
  let dispatches = 0;
  f.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(++dispatches * .25);
  await f.renderer.init(); await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(state.setups, expected.setups); assert.deepEqual(state.setups, ['A', 'compute']);
  assert.equal(state.initializations, 1);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const first = packets(f)[0].binding.nodeProgram;
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(first.vertex), canonical(sourceGraphics.vertexShader));
  assert.equal(canonical(first.fragment), canonical(sourceGraphics.fragmentShader));
  assert.equal(canonical(f.computes[0].pipeline.compute.module.code), canonical(sourceCompute.computeShader));
  state.kernel.needsUpdate = true; state.nextStep = .625;
  expected.kernel.needsUpdate = true; reference.renderer.info.calls++;
  assert.equal(source.use().state, sourceGraphics);
  assert.notEqual(source.nodes.getForCompute(expected.kernel), sourceCompute);
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  state.nextStep = 99; await drain(f.renderer);
  assert.deepEqual(state.setups, expected.setups); assert.deepEqual(state.setups, ['A', 'compute', 'compute']);
  assert.equal(packets(f)[1].binding.nodeProgram, first, 'kernel invalidation retains the graphics builder');
  assert.equal(state.initializations, 1); assert.equal(f.computes.length, 2);
  const values = pass => pass.bytes.flatMap(bytes => [...new Float32Array(bytes.buffer)]);
  assert.ok(values(f.computes[1]).includes(.625)); assert.ok(!values(f.computes[1]).includes(99));
  const gpu = storage(f.computes[0])[0];
  assert.deepEqual(draws(f).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .25, .5, .5]);
  reference.material.needsUpdate = true; reference.renderer.info.calls++;
  assert.notEqual(source.use().state, sourceGraphics);
  f.material.needsUpdate = true; f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(state.setups, expected.setups); assert.deepEqual(state.setups, ['A', 'compute', 'compute', 'A']);
  assert.notEqual(packets(f)[2].binding.nodeProgram, first); assert.equal(state.initializations, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('custom ComputeNode subclasses add source named storage attributes and dispatch once across owners', async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const authored = [reference, candidate].map(f => {
    const count = f.object.geometry.attributes.position.count, attribute = new T.StorageBufferAttribute(count, 3);
    const values = N.storage(attribute, 'vec3', count), setups = [];
    class GeometryStep extends T.ComputeNode {
      setup(builder) {
        if (builder.object) { setups.push(builder.object.name); builder.geometry.setAttribute('storagePosition', attribute); }
        return super.setup(builder);
      }
    }
    const kernel = new GeometryStep(N.Fn(() => { values.element(N.instanceIndex).addAssign(N.vec3(.125, 0, 0)); })(), [64]);
    kernel.count = count; kernel.name = 'class-geometry-step';
    f.object.name = 'A'; f.material.geometryNode = kernel; f.material.positionNode = N.attribute('storagePosition');
    const other = new T.Mesh(f.object.geometry, f.material); other.name = 'B'; other.frustumCulled = false; f.scene.add(other);
    return {kernel, attribute, setups, other};
  });
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), first = source.use().state;
  const compute = source.nodes.getForCompute(authored[0].kernel), records = new WeakMap();
  new SourceAttributeUtils({device: reference.device, get(attribute) {
    let record = records.get(attribute); if (!record) records.set(attribute, record = {}); return record;
  }}).createAttribute(authored[0].attribute, 160);
  const second = source.use(authored[0].other).state;
  candidate.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(.375);
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  assert.deepEqual(authored[1].setups, authored[0].setups); assert.deepEqual(authored[1].setups, ['A', 'B']);
  assert.equal(candidate.computes.length, 1);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  const programs = candidate.captures.flatMap(frame => frame.draws).map(draw => draw.binding.nodeProgram);
  for (const [program, expected] of [[programs[0], first], [programs[1], second]]) {
    assert.equal(canonical(program.vertex), canonical(expected.vertexShader));
    assert.equal(canonical(program.fragment), canonical(expected.fragmentShader));
  }
  assert.equal(canonical(candidate.computes[0].pipeline.compute.module.code), canonical(compute.computeShader));
  const gpu = storage(candidate.computes[0])[0];
  assert.ok(draws(candidate).every(draw => [...draw.streams.values()].includes(gpu)));
  assert.deepEqual(draws(candidate).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.375, .375]);
});

test('adding custom setup to an existing per-object graph waits for source material disposal', async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const expected = inheritedKernel(reference), actual = inheritedKernel(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), first = source.use().state;
  compileGeometry(candidate);
  for (const [f, state] of [[reference, expected], [candidate, actual]]) {
    f.object.name = 'A'; state.setups = [];
    state.kernel.setup = function (builder) {
      state.setups.push(builder.object.name); return T.ComputeNode.prototype.setup.call(this, builder);
    };
  }
  assert.equal(source.use().state, first);
  assert.throws(() => compileGeometry(candidate), {code: 'THREE_NODE_PROGRAM_MATERIAL_CACHE'});
  assert.deepEqual(actual.setups, expected.setups); assert.deepEqual(actual.setups, []);
  for (const f of [reference, candidate]) f.material.dispose();
  const rebuilt = source.use().state, program = compileGeometry(candidate);
  assert.notEqual(rebuilt, first);
  assert.deepEqual(actual.setups, expected.setups); assert.deepEqual(actual.setups, ['A']);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(program.vertex), canonical(rebuilt.vertexShader));
  assert.equal(canonical(program.fragment), canonical(rebuilt.fragmentShader));
});

test('lazy jelly constructors share post-padding source keys and refresh named attributes without setup replay', async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const expected = jelly(reference), actual = jelly(candidate);
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), records = new WeakMap();
  const upload = new SourceAttributeUtils({device: reference.device, get(attribute) {
    let record = records.get(attribute); if (!record) records.set(attribute, record = {}); return record;
  }});
  const owners = [reference, candidate].map(f => [f.object, ...['B', 'C'].map(name => {
    const object = new T.Mesh(f.object.geometry, f.material); object.name = name; f.scene.add(object); return object;
  })]);
  const states = [], programs = [];
  for (let index = 0; index < 3; index++) {
    states.push(source.use(owners[0][index]));
    upload.createAttribute(reference.object.geometry.attributes.storagePosition, 160);
    programs.push(compileGeometry(candidate, owners[1][index]));
    // Use the same pinned upload operation between owners: source vec3 storage
    // padding changes the next RenderObject key without rebuilding the first.
    upload.createAttribute(candidate.object.geometry.attributes.storagePosition, 160);
  }
  assert.notEqual(states[0].owner.initialCacheKey, states[1].owner.initialCacheKey);
  assert.equal(states[1].owner.initialCacheKey, states[2].owner.initialCacheKey);
  assert.notEqual(states[0].state, states[1].state); assert.equal(states[1].state, states[2].state);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 2);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  for (let index = 0; index < 3; index++) {
    assert.equal(canonical(programs[index].vertex), canonical(states[index].state.vertexShader));
    assert.equal(canonical(programs[index].fragment), canonical(states[index].state.fragmentShader));
  }
  const oldView = candidate.renderer._nodeProgramSupport.geometry(programs[0]);
  assert.equal(oldView.attributes.storagePosition.id, actual.attributes[0].id);
  for (const f of [reference, candidate]) f.renderer.info.calls++;
  const changed = source.use(), changedProgram = compileGeometry(candidate);
  assert.equal(changed.state, states[0].state); assert.notEqual(changedProgram, programs[0]);
  assert.ok(changed.attributes.includes(expected.attributes[1]));
  assert.equal(candidate.renderer._nodeProgramSupport.geometry(changedProgram).attributes.storagePosition.id,
    actual.attributes[1].id);
  assert.equal(oldView.attributes.storagePosition.id, actual.attributes[0].id, 'accepted metadata keeps the original named buffer');
  for (const f of [reference, candidate]) { f.object.geometry.dispose(); f.renderer.info.calls++; }
  assert.equal(source.use().state, states[0].state); compileGeometry(candidate);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 2);
});

test('shared lazy jelly draws retain queued named-storage selections through later owner refresh', async t => {
  const f = fixture(t, {background: false}), state = jelly(f);
  const others = ['B', 'C'].map(name => {
    const object = new T.Mesh(f.object.geometry, f.material); object.name = name; object.frustumCulled = false;
    f.scene.add(object); return object;
  });
  let steps = 0;
  f.device.onCompute = pass => {
    if (pass.pipeline.compute.module.label === 'geometry-step') new Float32Array(storage(pass)[0].data).fill(++steps * .25);
  };
  await f.renderer.init(); await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera);
  for (const object of others) object.visible = false;
  const replacement = new T.StorageBufferAttribute(f.object.geometry.attributes.position.count, 3);
  replacement.array.fill(.875); f.object.geometry.setAttribute('storagePosition', replacement);
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  replacement.array.fill(99); await drain(f.renderer);
  assert.equal(state.builds, 2); assert.equal(state.initializations, 2);
  assert.equal(steps, 3); assert.equal(f.computes.length, 5);
  const first = packets(f)[0].binding.nodeProgram, next = packets(f)[1].binding.nodeProgram;
  assert.notEqual(first, next); assert.equal(first.vertex, next.vertex);
  const gpu = f.computes.filter(pass => pass.pipeline.compute.module.label === 'geometry-step').map(pass => storage(pass)[0]);
  const location = next.attributes.find(attribute => attribute.name === 'storagePosition').location;
  const selected = draws(f).map(draw => draw.streams.get(draw.pipeline.vertex.buffers.findIndex(layout =>
    layout.attributes.some(attribute => attribute.shaderLocation === location))));
  assert.deepEqual(selected.slice(0, 3), [gpu[1], gpu[1], gpu[1]]);
  assert.notEqual(selected[3], gpu[0]); assert.notEqual(selected[3], gpu[1]);
  assert.deepEqual(draws(f).map((draw, index) => new Float32Array(draw.contents.get(selected[index]).buffer)[0]),
    [.5, .5, .5, .875]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const gpu of [false, true])
test(`shared ${gpu ? 'storage' : 'Float32'} geometry selects named inputs at source cold, warm and disposal before-update boundaries`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const cases = [reference, candidate].map(f => {
    const kernel = inheritedKernel(f, 'object'), geometry = f.object.geometry, count = geometry.attributes.position.count;
    const named = Array.from({length: 8}, (_, index) => {
      const attribute = gpu ? new T.StorageBufferAttribute(count, 3) : new T.Float32BufferAttribute(new Float32Array(count * 3), 3);
      attribute.array.fill((index + 1) * .125); return attribute;
    });
    const pinned = new T.StorageBufferAttribute(count, 3); pinned.array.fill(.0625);
    geometry.setAttribute('selectedPosition', named[0]);
    f.material.geometryNode = N.Fn(() => kernel.kernel)();
    f.material.positionNode = N.attribute('selectedPosition', 'vec3').add(N.bufferAttribute(pinned, 'vec3'));
    const replacement = new T.BoxGeometry(); replacement.setAttribute('selectedPosition', named[5]);
    t.after(() => replacement.dispose());
    const state = {f, geometry, replacement, named, pinned, before: () => {}};
    kernel.observe = stage => { if (stage === 'before') state.before(); };
    return state;
  });
  await reference.renderer.init(); await candidate.renderer.init();
  reference.renderer.compute = () => {};
  const source = sourceGeometryPrograms(t, reference), selected = [], states = [], pinnedSelections = [];
  const actions = [
    item => () => item.geometry.setAttribute('selectedPosition', item.named[1]),
    item => () => item.geometry.setAttribute('selectedPosition', item.named[2]),
    item => () => item.geometry.setAttribute('selectedPosition', item.named[3]),
    item => () => item.geometry.setAttribute('selectedPosition', item.named[4]),
    item => () => { item.f.object.geometry = item.replacement; },
    () => () => {},
    item => () => item.replacement.setAttribute('selectedPosition', item.named[6]),
    () => () => {},
  ];
  for (let index = 0; index < actions.length; index++) {
    for (const item of cases) {
      if (index === 3) item.geometry.dispose();
      if (index === 6) item.replacement.dispose();
      item.before = actions[index](item);
    }
    reference.renderer.info.calls++;
    const current = source.use(reference.object, false); states.push(current.state);
    source.nodes.updateBefore(current.owner);
    const attributes = current.owner.getAttributes();
    selected.push(cases[0].named.findIndex(attribute => attributes.includes(attribute)));
    assert.ok(attributes.includes(cases[0].pinned));
    candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera);
    await drain(candidate.renderer);
    const packet = packets(candidate).at(-1), view = packet.binding.programGeometry;
    assert.equal(candidate.renderer._nodeProgramSupport.geometry(packet.binding.nodeProgram).attributes.selectedPosition.id,
      cases[1].named[selected.at(-1)].id);
    assert.equal(view.attributes.selectedPosition.array[0], cases[1].named[selected.at(-1)].array[0]);
    const namedNode = packet.binding.nodeProgram.attributes.find(attribute => attribute.name !== 'position' && attribute.name !== 'selectedPosition');
    pinnedSelections.push(view.attributes[namedNode.name].id);
    const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
    assert.equal(canonical(packet.binding.nodeProgram.vertex), canonical(current.state.vertexShader));
    assert.equal(canonical(packet.binding.nodeProgram.fragment), canonical(current.state.fragmentShader));
  }
  assert.deepEqual(selected, [1, 1, 3, 4, 4, 5, 5, 6]);
  assert.ok(states.every(state => state === states[0]));
  assert.ok(pinnedSelections.every(id => id === cases[1].pinned.id));
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

test('a cold before update can promote a named Float32 input to native storage', async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const attributes = [reference, candidate].map(f => {
    const geometry = f.object.geometry, count = geometry.attributes.position.count;
    geometry.setAttribute('selectedPosition', new T.Float32BufferAttribute(new Float32Array(count * 3), 3));
    const attribute = new T.StorageBufferAttribute(count, 3); attribute.array.fill(.375);
    const kernel = N.Fn(() => {})().compute(1);
    kernel.updateBeforeType = 'object'; kernel.updateBefore = () => geometry.setAttribute('selectedPosition', attribute);
    f.material.geometryNode = N.Fn(() => kernel)(); f.material.positionNode = N.attribute('selectedPosition');
    return attribute;
  });
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference); reference.renderer.info.calls++;
  const expected = source.use(reference.object, false); source.nodes.updateBefore(expected.owner);
  assert.ok(expected.owner.getAttributes().includes(attributes[0]));
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const program = packets(candidate)[0].binding.nodeProgram;
  assert.equal(program.vertex, expected.state.vertexShader); assert.equal(program.fragment, expected.state.fragmentShader);
  const draw = draws(candidate)[0], location = program.attributes.find(attribute => attribute.name === 'selectedPosition').location;
  const gpu = draw.streams.get(draw.pipeline.vertex.buffers.findIndex(layout =>
    layout.attributes.some(attribute => attribute.shaderLocation === location)));
  assert.ok(gpu.usage & 128); assert.equal(new Float32Array(draw.contents.get(gpu).buffer)[0], .375);
  assert.equal(candidate.computes.length, 0); assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

test('inherited compute callbacks compile, share dispatches, and retain source shaders and native storage', async t => {
  const reference = fixture(t, {background: false}), expectedState = inheritedKernel(reference);
  await reference.renderer.init();
  const graphics = sourceCode(reference), compute = new T.WGSLNodeBuilder(null, reference.renderer);
  compute.compute = expectedState.kernel; compute.build();
  const f = fixture(t, {background: false}), state = inheritedKernel(f), other = new T.Mesh(f.object.geometry, f.material);
  other.frustumCulled = false; other.position.x = 1; f.scene.add(other);
  let dispatches = 0;
  f.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(++dispatches * .25);
  await f.renderer.init(); await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.computes.length, 1); assert.equal(state.initializations, 1); assert.equal(draws(f).length, 0);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(f.computes[0].pipeline.compute.module.code), canonical(compute.computeShader));
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  state.nextStep = .625; f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  state.nextStep = 99; await drain(f.renderer);
  assert.equal(canonical(packets(f)[0].binding.nodeProgram.vertex), canonical(graphics.vertexShader));
  assert.equal(canonical(packets(f)[0].binding.nodeProgram.fragment), canonical(graphics.fragmentShader));
  assert.equal(f.computes.length, 2, 'one shared kernel runs once per source frame across objects and renders');
  assert.equal(state.initializations, 1);
  const uniforms = pass => pass.bytes.flatMap(bytes => [...new Float32Array(bytes.buffer)]);
  assert.ok(uniforms(f.computes[0]).includes(.125)); assert.ok(uniforms(f.computes[1]).includes(.625));
  assert.ok(!uniforms(f.computes[1]).includes(99));
  const gpu = storage(f.computes[0])[0], submitted = draws(f);
  assert.equal(submitted.length, 6);
  assert.deepEqual(submitted.map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .25, .25, .25, .5, .5]);
  assert.ok(state.attribute.array.every(value => value === 0));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const frequency of ['frame', 'render', 'object'])
test(`inherited compute ${frequency} callbacks match source NodeManager contexts and update markers`, async t => {
  const candidate = fixture(t, {background: false}), reference = fixture(t, {background: false});
  const actual = inheritedKernel(candidate, frequency), expected = inheritedKernel(reference, frequency);
  await candidate.renderer.init(); await reference.renderer.init();
  const traces = [[], []];
  for (const [index, f, state] of [[0, candidate, actual], [1, reference, expected]]) state.observe = (stage, frame) => {
    assert.equal(frame.renderer, f.renderer);
    if (frame.object !== null) {
      assert.equal(frame.object, f.object); assert.equal(frame.scene, f.scene);
      assert.equal(frame.camera, f.camera); assert.equal(frame.material, f.material); assert.equal(frame.compute, null);
    } else {
      assert.equal(frame.scene, null); assert.equal(frame.camera, null); assert.equal(frame.material, null);
      assert.equal(frame.compute, stage === 'current' ? null : state.kernel);
    }
    traces[index].push([stage, frame.object === null ? 'compute' : 'draw']);
  };
  reference.renderer.debug.onNodeBuilderCreated = null;
  const nodes = new SourceNodeManager(reference.renderer,
    {createNodeBuilder: object => new T.WGSLNodeBuilder(object, reference.renderer)});
  nodes.nodeFrame = reference.renderer._nodes.nodeFrame;
  const graphics = sourceCode(reference), renderObject = {...reference, getNodeBuilderState: () => graphics};
  // Use the pinned NodeManager for all callback ordering and frame contexts;
  // this source side needs no command submission to observe its node lifecycle.
  reference.renderer.compute = node => {
    const frame = nodes.nodeFrame, previous = frame.renderId;
    frame.renderId = ++reference.renderer.info.calls;
    try { nodes.updateBeforeForCompute(node); nodes.updateForCompute(node); nodes.updateAfterForCompute(node); }
    finally { frame.renderId = previous; }
  };
  for (const nextFrame of [false, false, true]) {
    if (nextFrame) { candidate.renderer._nodes.nodeFrame.update(); nodes.nodeFrame.update(); }
    candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
    nodes.nodeFrame.renderId = ++reference.renderer.info.calls;
    nodes.updateBefore(renderObject); nodes.updateForRender(renderObject); nodes.updateAfter(renderObject);
  }
  assert.deepEqual(traces[0], traces[1]);
  assert.equal(candidate.computes.length, frequency === 'frame' ? 2 : 3);
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

test('inherited compute false before callbacks retry within the same source frame', async t => {
  const f = fixture(t, {background: false}), state = inheritedKernel(f), stages = [];
  state.retryBefore = true; state.observe = stage => stages.push(stage);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.computes.length, 0); assert.equal(state.initializations, 0);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.computes.length, 1); assert.equal(state.initializations, 1);
  assert.deepEqual(stages, ['before', 'current', 'after', 'before']);
});

for (const method of ['setup', 'generate'])
test(`render-triggered compute retains its ${method === 'setup' ? 'shared setup profile' : 'pinned generate'} boundary`, async t => {
  const f = fixture(t, {background: false}), state = inheritedKernel(f);
  state.kernel[method] = function (...args) { return T.ComputeNode.prototype[method].apply(this, args); };
  if (method === 'setup') f.material.wireframe = true;
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0);
});

test('compute lifecycle accessor rejection does not invoke application getters', async t => {
  const f = fixture(t, {background: false}), state = inheritedKernel(f); let reads = 0;
  Object.defineProperty(Object.getPrototypeOf(state.kernel), 'update', {
    get() { reads++; return () => {}; },
  });
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(reads, 0); assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0);
});

for (const attachment of [false, true])
test(`inherited compute refuses ${attachment ? 'the pending parent attachment' : 'a changed earlier draw storage upload'}`, async t => {
  const f = fixture(t, {background: false}), state = inheritedKernel(f);
  if (attachment) {
    const target = new T.RenderTarget(16, 16); t.after(() => target.dispose());
    state.kernel.computeNode = N.Fn(() => { state.values.element(0).assign(N.textureLoad(target.texture, N.ivec2(0))); })();
    f.renderer.setRenderTarget(target);
  } else {
    const material = new T.MeshBasicNodeMaterial(), reader = new T.Mesh(f.object.geometry, material);
    material.colorNode = state.values.element(0).xyz; reader.renderOrder = -1; reader.frustumCulled = false; f.scene.add(reader);
    reader.onAfterRender = () => { state.attribute.needsUpdate = true; };
    t.after(() => material.dispose());
  }
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const inherited of [false, true])
test(`${inherited ? 'inherited' : 'ordinary'} geometry compute updates unchanged storage already read by a parent draw`, async t => {
  const f = fixture(t, {background: false}), state = inherited ? inheritedKernel(f) : sharedKernel(f);
  const material = new T.MeshBasicNodeMaterial(), reader = new T.Mesh(f.object.geometry, material);
  material.colorNode = state.values.element(0).xyz; reader.renderOrder = -1; reader.frustumCulled = false; f.scene.add(reader);
  t.after(() => material.dispose());
  let dispatches = 0;
  f.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(++dispatches * .25);
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  state.attribute.array.fill(99);
  await drain(f.renderer);
  assert.equal(f.computes.length, 2);
  assert.deepEqual(f.events, [state.kernel.name, 'render', state.kernel.name, 'render']);
  const gpu = storage(f.computes[0])[0];
  assert.equal(storage(f.computes[1])[0], gpu);
  assert.deepEqual(draws(f).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), [.25, .25, .5, .5]);
  assert.equal(f.device.writes.filter(write => write.buffer === gpu).length, 1,
    'earlier captured draws must not replay their CPU payload over the computed allocation');
  assert.ok(state.attribute.array.every(value => value === 99), 'compute never publishes GPU bytes into the public array');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('overlapping geometry compute matches pinned source upload, callback and submit boundaries', async t => {
  const candidate = fixture(t, {background: false}), reference = fixture(t, {background: false});
  const states = [candidate, reference].map(f => {
    const state = sharedKernel(f), material = new T.MeshBasicNodeMaterial();
    const reader = new T.Mesh(f.object.geometry, material);
    material.colorNode = state.values.element(0).xyz; reader.renderOrder = -1; reader.frustumCulled = false; f.scene.add(reader);
    t.after(() => material.dispose());
    // The recording device models the same deterministic write on each side.
    // The source renderer/NodeFrame/backend below decide when it executes;
    // this checks queue-visible bytes, not WGSL arithmetic or driver validity.
    f.device.onCompute = pass => {
      const words = new Float32Array(storage(pass)[0].data); words[0] += .125;
    };
    return {...state, reader};
  });
  await candidate.renderer.init(); await reference.renderer.init();
  const actual = states[0], expected = states[1], source = sourceGeometryPrograms(t, reference);
  const backend = new SourceWebGPUBackend(); backend.device = reference.device;
  const attributes = new SourceAttributes({
    createStorageAttribute: attribute => backend.attributeUtils.createAttribute(attribute, 128 | 32 | 8 | 4),
    updateAttribute: attribute => backend.attributeUtils.updateAttribute(attribute),
  }, {createStorageAttribute() {}});
  const upload = () => attributes.update(expected.attribute, AttributeType.STORAGE);
  const resourceGroup = {}, compiled = new Set(), renderContext = {camera: reference.camera,
    textures: null, depthTexture: null, occlusionQueryCount: 0};
  source.nodes.nodeFrame = reference.renderer._nodes.nodeFrame;
  source.nodes.needsRefresh = () => T.RenderObjectRefreshType.FULL;
  const renderer = {_initialized: true, _isDeviceLost: false, _currentRenderBundle: null,
    _currentRenderContext: renderContext, backend, info: reference.renderer.info, inspector: {beginCompute() {}, finishCompute() {}},
    _nodes: source.nodes, _objects: {get: object => source.use(object).owner}, _geometries: {updateForRender() {}},
    _bindings: {updateForRender: upload, updateForCompute() {
      upload(); backend.get(resourceGroup).group = {entries: [{binding: 0, resource: {buffer: backend.get(expected.attribute).buffer}}]};
    }, getForCompute: () => [resourceGroup], deleteForCompute() {}},
    _pipelines: {has: node => compiled.has(node), delete: node => compiled.delete(node), updateForRender() {}, isReady: () => true,
      getForCompute(node) {
        const state = source.nodes.getForCompute(node); compiled.add(node);
        backend.get(state).pipeline = {compute: {module: {label: node.name, code: state.computeShader}}};
        return state;
      }}};
  backend.renderer = renderer;
  reference.renderer.compute = (...args) => SourceRenderer.prototype.compute.apply(renderer, args);
  const sourceDrawValues = [], sourceShaders = [];
  for (let turn = 0; turn < 2; turn++) {
    candidate.renderer._nodes.nodeFrame.update(); reference.renderer._nodes.nodeFrame.update();
    candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
    reference.renderer.info.calls++;
    const encoder = reference.device.createCommandEncoder(), pass = encoder.beginRenderPass({label: 'source-parent'});
    Object.assign(backend.get(renderContext), {encoder, currentPass: pass, renderBundles: []});
    backend.draw = () => {
      pass.setPipeline({vertex: {entryPoint: 'main', buffers: []}});
      pass.setBindGroup(0, {entries: [{binding: 0, resource: {buffer: backend.get(expected.attribute).buffer}}]});
      pass.draw(3);
    };
    for (const object of [expected.reader, reference.object]) {
      SourceRenderer.prototype._renderObjectDirect.call(renderer, object, object.material, reference.scene,
        reference.camera, N.lights([]), null, null, null);
      sourceShaders.push(source.use(object).state);
    }
    backend.finishRender(renderContext);
    const gpu = backend.get(expected.attribute).buffer;
    sourceDrawValues.push(...reference.device.snapshots.at(-1).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]));
  }
  const gpu = storage(candidate.computes[0])[0], canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.deepEqual(draws(candidate).map(draw => new Float32Array(draw.contents.get(gpu).buffer)[0]), sourceDrawValues);
  assert.deepEqual(sourceDrawValues, [.125, .125, .25, .25]);
  assert.deepEqual(candidate.events, reference.events);
  assert.equal(canonical(candidate.computes[0].pipeline.compute.module.code), canonical(reference.computes[0].pipeline.compute.module.code));
  const programs = candidate.captures.flatMap(frame => frame.draws).map(draw => draw.binding.nodeProgram);
  for (let i = 0; i < programs.length; i++) {
    assert.equal(canonical(programs[i].vertex), canonical(sourceShaders[i].vertexShader));
    assert.equal(canonical(programs[i].fragment), canonical(sourceShaders[i].fragmentShader));
  }
  assert.deepEqual(actual.attribute.array, expected.attribute.array);
  assert.ok(actual.attribute.array.every(value => value === 0));
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const mutation of ['dynamic', 'layout', 'multiple-versions'])
test(`geometry compute retains its overlap refusal for ${mutation} storage histories`, async t => {
  const f = fixture(t, {background: false}), state = sharedKernel(f), material = new T.MeshBasicNodeMaterial();
  const reader = new T.Mesh(f.object.geometry, material);
  material.colorNode = state.values.element(0).xyz; reader.renderOrder = -2; reader.frustumCulled = false; f.scene.add(reader);
  t.after(() => material.dispose());
  if (mutation === 'dynamic') state.attribute.setUsage(T.DynamicDrawUsage);
  else if (mutation === 'layout') reader.onAfterRender = () => { state.attribute.array = new Float32Array(8); state.attribute.count = 2; };
  else {
    reader.onAfterRender = () => { state.attribute.needsUpdate = true; };
    const later = new T.Mesh(f.object.geometry, material); later.renderOrder = -1; later.frustumCulled = false; f.scene.add(later);
  }
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.device.writes.length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('geometry compute rechecks the storage identity selected by a late uniform getter', async t => {
  const f = fixture(t, {background: false}), earlier = new T.StorageBufferAttribute(1, 4);
  const original = new T.StorageBufferAttribute(1, 4), values = N.storage(original, 'vec4', 1);
  const step = N.uniform(.125).setGroup(N.uniformGroup('lateResourceSelection', -1));
  const material = new T.MeshBasicNodeMaterial(), reader = new T.Mesh(f.object.geometry, material);
  material.colorNode = N.storage(earlier, 'vec4', 1).element(0).xyz;
  reader.renderOrder = -1; reader.frustumCulled = false; f.scene.add(reader);
  let computeBuilder;
  const kernel = N.Fn(builder => {
    computeBuilder = builder;
    const amount = step.toVar();
    values.element(0).addAssign(N.vec4(amount, 0, 0, 0));
  })().compute(1);
  f.material.geometryNode = kernel;
  t.after(() => material.dispose());
  await f.renderer.init(); await f.renderer.compileComputeAsync(kernel);
  const writes = f.device.writes.length;
  const uniforms = computeBuilder.getBindings().flatMap(group => group.bindings).find(binding => binding.isUniformBuffer);
  const update = uniforms.update;
  let changes = 0, readingBinding = false;
  uniforms.update = function () {
    readingBinding = true;
    try { return update.call(this); } finally { readingBinding = false; }
  };
  Object.defineProperty(step, 'value', {configurable: true, get() {
    if (readingBinding && changes === 0) {
      changes++; values.value = earlier; earlier.needsUpdate = true;
    }
    return .125;
  }});
  // The warmed graph enumerates the original storage before binding.update()
  // reads the uniform; the actual captured storage now names the earlier draw.
  step.groupNode.needsUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(changes, 1); assert.equal(values.value, earlier);
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0);
  assert.equal(f.device.writes.length, writes, 'late binding changes are refused before any queue write');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a shared ComputeNode updates once per source frame across objects and repeated renders', async t => {
  const f = fixture(t), {kernel} = sharedKernel(f); let initializations = 0;
  kernel.onInit(() => { initializations++; });
  const other = new T.Mesh(f.object.geometry, f.material); other.frustumCulled = false; other.position.x = 1; f.scene.add(other);
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.computes.length, 1); assert.equal(initializations, 1);
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.computes.length, 2); assert.equal(initializations, 1);
  assert.ok(f.captures.every(frame => frame.draws.filter(draw => draw.object === f.object || draw.object === other).length === 2));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued geometry kernels retain uniforms and draw the shared buffer at each FIFO boundary', async t => {
  const f = fixture(t, {background: false}), state = jelly(f); let dispatch = 0;
  f.device.onCompute = pass => {
    if (pass.pipeline.compute.module.label === 'geometry-step') new Float32Array(storage(pass)[0].data).fill(++dispatch * .25);
  };
  await f.renderer.init(); f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  state.step.value = .625; f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  state.step.value = 99; await drain(f.renderer);
  const kernels = f.computes.filter(pass => pass.pipeline.compute.module.label === 'geometry-step');
  assert.equal(kernels.length, 2);
  const uniforms = pass => pass.bytes.flatMap(bytes => [...new Float32Array(bytes.buffer)]);
  assert.ok(uniforms(kernels[0]).includes(.125)); assert.ok(uniforms(kernels[1]).includes(.625));
  assert.ok(!uniforms(kernels[1]).includes(99));
  const gpu = storage(kernels[0])[0], meshDraws = draws(f);
  assert.equal(meshDraws.length, 2);
  assert.equal(new Float32Array(meshDraws[0].contents.get(gpu).buffer)[0], .25);
  assert.equal(new Float32Array(meshDraws[1].contents.get(gpu).buffer)[0], .5);
  assert.ok(state.attributes[0].array.every(value => value === 0), 'GPU writes do not publish into CPU storage');
  assert.deepEqual(f.events, ['geometry-init', 'geometry-step', 'render', 'geometry-step', 'render']);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const vertex of [false, true])
test(`geometry compute refuses changed history of an earlier ${vertex ? 'vertex stream' : 'shader storage'} before compute uploads`, async t => {
  const f = fixture(t, {background: false}), {attribute, values} = sharedKernel(f);
  const material = new T.MeshBasicNodeMaterial(), geometry = new T.PlaneGeometry(), reader = new T.Mesh(geometry, material);
  reader.frustumCulled = false; reader.renderOrder = -1; f.scene.add(reader);
  t.after(() => { geometry.dispose(); material.dispose(); });
  if (vertex) {
    const position = new T.StorageBufferAttribute(geometry.attributes.position.count, 3), positions = N.storage(position, 'vec3', position.count);
    geometry.setAttribute('position', position);
    f.material.geometryNode = N.Fn(() => { positions.element(N.instanceIndex).assign(N.vec3(0)); })().compute(position.count);
    reader.onAfterRender = () => { position.needsUpdate = true; };
  } else {
    material.colorNode = values.element(0).xyz;
    reader.onAfterRender = () => { attribute.needsUpdate = true; };
  }
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.device.writes.length, 0);
  assert.ok(attribute.array.every(value => value === 0)); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('geometry compute shares an earlier generated vertex allocation without replaying its upload', async t => {
  const f = fixture(t, {background: false}), geometry = new T.PlaneGeometry(), material = new T.MeshBasicNodeMaterial();
  const attribute = new T.StorageBufferAttribute(geometry.attributes.position.count, 3);
  const values = N.storage(attribute, 'vec3', attribute.count);
  geometry.setAttribute('position', attribute);
  const reader = new T.Mesh(geometry, material); reader.frustumCulled = false; reader.renderOrder = -1; f.scene.add(reader);
  f.material.geometryNode = N.Fn(() => { values.element(N.instanceIndex).assign(N.vec3(.25)); })().compute(attribute.count).setName('shared-vertices');
  t.after(() => { geometry.dispose(); material.dispose(); });
  f.device.onCompute = pass => new Float32Array(storage(pass)[0].data).fill(.25);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const gpu = storage(f.computes[0])[0];
  const first = draws(f).find(draw => [...draw.streams.values()].includes(gpu));
  assert.ok(first, 'the earlier draw borrows the exact compute-written vertex buffer');
  assert.equal(new Float32Array(first.contents.get(gpu).buffer)[0], .25);
  assert.deepEqual(f.events, ['shared-vertices', 'render']);
  assert.equal(f.device.writes.filter(write => write.buffer === gpu).length, 1);
  assert.equal(attribute.itemSize, 4); assert.ok(attribute.array.every(value => value === 0));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('geometry compute checks final sampled texture identities against earlier draw reads', async t => {
  const f = fixture(t, {background: false});
  const image = new T.DataTexture(new Uint8Array([128, 64, 32, 255]), 1, 1); image.needsUpdate = true;
  const material = new T.MeshBasicNodeMaterial(), geometry = new T.PlaneGeometry(), reader = new T.Mesh(geometry, material);
  material.colorNode = N.texture(image).rgb; reader.renderOrder = -1; reader.frustumCulled = false; f.scene.add(reader);
  const output = N.instancedArray(1, 'vec4');
  f.material.geometryNode = N.Fn(() => { output.element(0).assign(N.textureLoad(image, N.ivec2(0))); })().compute(1);
  t.after(() => { image.dispose(); geometry.dispose(); material.dispose(); });
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function sharedTextureKernel(t, f, {dimension = '2d', mipmaps = false} = {}) {
  const texture = dimension === '3d' ? new T.Storage3DTexture(4, 4, 2)
    : dimension === '2d-array' ? new T.StorageArrayTexture(4, 4, 2) : new T.StorageTexture(4, 4);
  Object.assign(texture, {generateMipmaps: mipmaps, minFilter: T.NearestFilter, magFilter: T.NearestFilter});
  const sample = dimension === '3d' ? N.texture3D(texture, N.vec3(.5)) : N.texture(texture, N.vec2(.5));
  const output = N.storageTexture(texture).toWriteOnly();
  if (dimension === '2d-array') { sample.depthNode = N.int(1); output.depthNode = N.int(1); }
  const step = N.uniform(.25).setName('sharedTextureStep');
  const kernel = N.Fn(() => {
    N.textureStore(output, dimension === '3d' ? N.uvec3(0, 0, 1) : N.uvec2(0), N.vec4(step, 0, .5, 1));
  })().compute(1).setName('shared-storage-texture');
  f.material.geometryNode = kernel; f.material.colorNode = sample.rgb;
  const material = new T.MeshBasicNodeMaterial(), reader = new T.Mesh(f.object.geometry, material);
  material.colorNode = sample.rgb; reader.frustumCulled = false; reader.renderOrder = -1; f.scene.add(reader);
  t.after(() => { kernel.dispose(); texture.dispose(); material.dispose(); });
  return {texture, sample, output, step, kernel, reader};
}
const drawTexture = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .find(entry => entry.resource?.texture)?.resource.texture;
const computeTexture = pass => [...pass.groups.values()].flatMap(group => group.entries)
  .find(entry => entry.resource?.texture)?.resource.texture;

function pendingFence(t) {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  t.after(() => resolve());
  return {promise, resolve};
}
test('waitForGPU captures draw, compute and shared storage at the same queue position', async t => {
  const f = fixture(t, {background: false}), state = sharedTextureKernel(t, f);
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.deepEqual(f.events, ['shared-storage-texture', 'render']);
  const first = pendingFence(t), second = pendingFence(t), positions = [];
  f.device.queue.onSubmittedWorkDone = () => {
    positions.push(f.computes.length);
    return (f.computes.length === 1 ? first : second).promise;
  };
  const completed = [];
  const earlier = f.renderer.waitForGPU().then(() => completed.push(1));
  state.step.value = .75;
  f.renderer.compute(state.kernel);
  const later = f.renderer.waitForGPU().then(() => completed.push(2));
  const both = Promise.all([earlier, later]);
  both.catch(() => {});
  assert.deepEqual(positions, [1, 2]);
  first.resolve();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(completed, [1], 'the later dispatch must not delay the earlier frame');
  second.resolve();
  await both;
  assert.deepEqual(positions, [1, 2], 'no owner re-fences the queue after yielding');
  assert.deepEqual(completed, [1, 2]);
});

for (const synchronous of [false, true])
test(`waitForGPU observes a compute fence ${synchronous ? 'throw' : 'rejection'} once without a canvas submission`, async t => {
  const f = fixture(t), {kernel} = sharedTextureKernel(t, f);
  await f.renderer.init();
  let calls = 0;
  const failure = new Error('compute fence rejected');
  f.device.queue.onSubmittedWorkDone = () => {
    calls++;
    if (synchronous) throw failure;
    return Promise.reject(failure);
  };
  await f.renderer.waitForGPU();
  assert.equal(calls, 0);
  f.renderer.compute(kernel);
  const pending = assert.rejects(f.renderer.waitForGPU(), error => error === failure);
  assert.equal(calls, 1);
  await pending;
  assert.equal(calls, 1);
});

test('waitForGPU between a cold draw and queued compute captures the earlier submission', async t => {
  const f = fixture(t, {background: false}), {kernel} = sharedTextureKernel(t, f);
  await f.renderer.init();
  const last = pendingFence(t);
  f.device.queue.onSubmittedWorkDone = () => f.computes.length > 1 ? last.promise : Promise.resolve();
  f.renderer.render(f.scene, f.camera);
  assert.ok(f.renderer._drain);
  const completed = [];
  const first = f.renderer.waitForGPU().then(() => completed.push('draw'));
  f.renderer.compute(kernel);
  const second = f.renderer.waitForGPU().then(() => completed.push('compute'));
  const both = Promise.all([first, second]);
  both.catch(() => {});
  await drain(f.renderer);
  assert.deepEqual(f.events, ['shared-storage-texture', 'render', 'shared-storage-texture']);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(completed, ['draw']);
  last.resolve();
  await both;
  assert.deepEqual(completed, ['draw', 'compute']);
});

test('dispose rejects both waitForGPU callers before their queued frame can submit', async t => {
  const f = fixture(t, {background: false});
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  const first = f.renderer.waitForGPU(), second = f.renderer.waitForGPU();
  const results = Promise.allSettled([first, second]);
  await f.renderer.dispose();
  for (const result of await results) {
    assert.equal(result.status, 'rejected');
    assert.match(result.reason.message, /disposed/i);
  }
  assert.equal(f.renderer._gpuWaiters, 0);
  assert.deepEqual(f.events, []);
});

for (const dimension of ['2d', '2d-array', '3d'])
test(`geometry compute shares one ${dimension} storage texture with earlier pending sampled draws`, async t => {
  const f = fixture(t, {background: false}), state = sharedTextureKernel(t, f, {dimension}), observed = [];
  let updates = 0;
  f.device.queue.writeTexture = () => { throw Error('GPU-authored storage cannot acquire a CPU upload'); };
  f.device.onCompute = pass => { computeTexture(pass).recordedValue = ++updates * .25; };
  const submit = f.device.queue.submit;
  f.device.queue.submit = commands => {
    submit(commands);
    for (const passes of commands) for (const pass of passes) for (const draw of pass.draws)
      if (draw.pipeline.vertex.entryPoint === 'main') observed.push(drawTexture(draw).recordedValue);
  };
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera); f.renderer._nodes.nodeFrame.update();
  state.step.value = .5; f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(f.events, ['shared-storage-texture', 'render', 'shared-storage-texture', 'render']);
  assert.deepEqual(observed, [.25, .25, .5, .5], 'both pending draws see compute before their parent submission');
  const native = computeTexture(f.computes[0]);
  assert.equal(computeTexture(f.computes[1]), native);
  assert.ok(draws(f).every(draw => drawTexture(draw) === native));
  assert.equal(native.dimension, dimension === '3d' ? '3d' : '2d');
  assert.equal(native.depthOrArrayLayers, dimension === '2d' ? 1 : 2);
  assert.equal(native.mipLevelCount, 1);
  const source = sourceCode(f), compute = new T.WGSLNodeBuilder(null, f.renderer);
  compute.compute = state.kernel; compute.build();
  const program = packets(f)[0].binding.nodeProgram;
  assert.equal(program.vertex, source.vertexShader); assert.equal(program.fragment, source.fragmentShader);
  assert.equal(f.computes[0].pipeline.compute.module.code, compute.computeShader);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('warm native bundles retain the sampled storage residency after their material map is replaced', async t => {
  const f = fixture(t, {background: false}), state = sharedTextureKernel(t, f);
  const replacement = new T.StorageTexture(4, 4), bundle = new T.BundleGroup();
  Object.assign(replacement, {generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter});
  state.reader.material.colorNode = null; state.reader.material.map = state.texture;
  bundle.renderOrder = -1; bundle.add(state.reader); f.scene.add(bundle);
  t.after(() => replacement.dispose());
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const native = computeTexture(f.computes[0]);
  assert.ok(draws(f).every(draw => drawTexture(draw) === native));
  state.reader.material.map = replacement; state.step.value = .5; f.renderer._nodes.nodeFrame.update();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.captures.at(-1).draws[0].bundleWarm, true);
  assert.ok(draws(f).every(draw => drawTexture(draw) === native), 'warm texture bindings keep their captured allocation');
  assert.equal(computeTexture(f.computes[1]), native);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const mutation of ['mip-chain', 'resize', 'version', 'source', 'dispose', 'recreate'])
test(`shared geometry texture compute refuses ${mutation} before writing a pending parent residency`, async t => {
  const f = fixture(t, {background: false}), state = sharedTextureKernel(t, f, {mipmaps: mutation === 'mip-chain'});
  let identity, retained;
  state.reader.onAfterRender = () => {
    const owner = f.renderer._getSampledTextureInputs();
    identity = owner.storageIdentityOf(state.texture);
    retained = owner.captureBinding({texture: state.texture, isSampledTexture: true});
    if (mutation === 'resize') state.texture.image.width = 8;
    else if (mutation === 'version') state.texture.needsUpdate = true;
    else if (mutation === 'source') state.texture.source = new T.TextureSource({...state.texture.image});
    else if (mutation === 'dispose' || mutation === 'recreate') {
      state.texture.dispose();
      if (mutation === 'recreate') {
        const owner = f.renderer._getSampledTextureInputs();
        const lease = owner.captureBinding({texture: state.texture, isSampledTexture: true});
        assert.notEqual(owner.capturedStorageIdentity(lease)?.identity, identity);
        owner.release(lease);
      }
    }
  };
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.device.writes.length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  if (mutation !== 'dispose' && mutation !== 'recreate')
    assert.equal(retained.entry.alive, true, 'rejected preparation cannot retire the earlier reader residency');
  f.renderer._getSampledTextureInputs().release(retained);
  if (mutation === 'mip-chain') assert.equal(identity, null, 'mip generation retains its source binding-order boundary');
});

test('shared storage texture permission does not allow compute from arbitrary object callbacks', async t => {
  const f = fixture(t, {background: false}), state = sharedTextureKernel(t, f);
  state.reader.onAfterRender = () => f.renderer.compute(state.kernel);
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('shared texture compute rechecks late binding selection before retiring an earlier draw residency', async t => {
  const f = fixture(t, {background: false}), state = sharedTextureKernel(t, f);
  const other = new T.StorageTexture(4, 4); t.after(() => other.dispose());
  state.output.value = other;
  const step = N.uniform(.125).setGroup(N.uniformGroup('lateTextureSelection', -1));
  let computeBuilder;
  const kernel = N.Fn(builder => {
    computeBuilder = builder;
    const value = step.toVar();
    N.textureStore(state.output, N.uvec2(0), N.vec4(value));
  })().compute(1);
  f.material.geometryNode = kernel; t.after(() => kernel.dispose());
  await f.renderer.init(); await f.renderer.compileComputeAsync(kernel);
  const group = computeBuilder.getBindings().flatMap(group => group.bindings).find(binding => binding.isUniformBuffer);
  const update = group.update;
  let reading = false, changes = 0;
  group.update = function() { reading = true; try { return update.call(this); } finally { reading = false; } };
  Object.defineProperty(step, 'value', {configurable: true, get() {
    if (reading && changes === 0) {
      changes++; state.output.value = state.texture; state.texture.image.width = 8;
    }
    return .125;
  }});
  const writes = f.device.writes.length;
  step.groupNode.needsUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(changes, 1); assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0);
  assert.equal(f.device.writes.length, writes); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('geometry compute conservatively refuses sampling its pending parent attachment', async t => {
  const f = fixture(t, {background: false}), target = new T.RenderTarget(16, 16), output = N.instancedArray(1, 'vec4');
  f.material.geometryNode = N.Fn(() => { output.element(0).assign(N.textureLoad(target.texture, N.ivec2(0))); })().compute(1);
  t.after(() => target.dispose()); await f.renderer.init(); f.renderer.setRenderTarget(target);
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_COMPUTE_REENTRY'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('accepted geometry initialization survives a later draw callback failure', async t => {
  const f = fixture(t, {background: false}), state = jelly(f);
  f.material.colorNode = N.uniform(new T.Color(.5, .25, .125)).onObjectUpdate(() => { throw Error('late color update'); });
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), /late color update/); await drain(f.renderer);
  assert.equal(state.initializations, 1); assert.deepEqual(f.events, ['geometry-init', 'geometry-step']);
  assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('nonshared geometry graph replacement rejects stale descriptors before dispatch', async t => {
  const f = fixture(t, {background: false}); f.material.wireframe = true; jelly(f); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const before = packets(f)[0].binding.nodeProgram, count = f.computes.length;
  f.material.geometryNode = N.Fn(() => {})();
  assert.throws(() => f.renderer._nodeProgramSupport.captureDraw(before,
    {scene: f.scene, camera: f.camera, object: f.object, material: f.material, renderId: 2, frameId: 2}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(f.computes.length, count);
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.notEqual(packets(f)[1].binding.nodeProgram, before); assert.equal(f.computes.length, count);
});

for (const removal of [false, true])
test(`shared geometry graph ${removal ? 'removal' : 'replacement'} waits for source material invalidation`, async t => {
  const reference = fixture(t, {background: false}), candidate = fixture(t, {background: false});
  const expected = jelly(reference); jelly(candidate); await reference.renderer.init(); await candidate.renderer.init();
  const source = sourceGeometryPrograms(t, reference), first = source.use().state, records = new WeakMap();
  const upload = new SourceAttributeUtils({device: reference.device, get(attribute) {
    let record = records.get(attribute); if (!record) records.set(attribute, record = {}); return record;
  }});
  reference.renderer.compute = kernel => {
    for (const group of source.nodes.getForCompute(kernel).bindings) for (const binding of group.bindings)
      if (binding.isStorageBuffer) upload.createAttribute(binding.attribute, 160);
  };
  expected.kernels[0].onInitFunction();
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const before = packets(candidate)[0].binding.nodeProgram, count = candidate.computes.length;
  const originalGraphs = [reference.material.geometryNode, candidate.material.geometryNode];
  for (const f of [reference, candidate]) f.material.geometryNode = removal ? null : N.Fn(() => {})();
  reference.renderer.info.calls++; assert.equal(source.use().state, first);
  candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  assert.equal(packets(candidate)[1].binding.nodeProgram, before); assert.equal(candidate.computes.length, count + 1);
  for (const f of [reference, candidate]) f.material.needsUpdate = true;
  reference.renderer.info.calls++; const changed = source.use().state; assert.notEqual(changed, first);
  candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const next = packets(candidate)[2].binding.nodeProgram;
  assert.notEqual(next, before); assert.equal(candidate.computes.length, count + 1);
  assert.equal(next.vertex, changed.vertexShader); assert.equal(next.fragment, changed.fragmentShader);
  if (removal) {
    reference.material.geometryNode = originalGraphs[0]; candidate.material.geometryNode = originalGraphs[1];
    reference.renderer.info.calls++; assert.equal(source.use().state, changed);
    candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
    assert.equal(packets(candidate).at(-1).binding.nodeProgram, next); assert.equal(candidate.computes.length, count + 1);
    for (const f of [reference, candidate]) f.material.needsUpdate = true;
    reference.renderer.info.calls++; const restored = source.use().state; assert.notEqual(restored, changed);
    candidate.renderer._nodes.nodeFrame.update(); candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
    const program = packets(candidate).at(-1).binding.nodeProgram;
    assert.notEqual(program, next); assert.equal(candidate.computes.length, count + 3);
    assert.equal(program.vertex, restored.vertexShader); assert.equal(program.fragment, restored.fragmentShader);
  }
});

test('hidden geometry constructors stay inert until selected for a source render', async t => {
  const f = fixture(t), state = jelly(f); f.object.visible = false; await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(state.builds, 0); assert.equal(state.initializations, 0); assert.equal(f.computes.length, 0);
  f.object.visible = true; f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(state.builds, 1); assert.equal(state.initializations, 1); assert.equal(f.computes.length, 2);
});

for (const inherited of [false, true])
test(`${inherited ? 'inherited' : 'ordinary'} compute cannot admit a generated graphics storage write`, async t => {
  const f = fixture(t, {background: false}), output = N.instancedArray(1, 'float');
  f.material.geometryNode = N.Fn(() => { output.element(0).assign(1); })().compute(1);
  let updates = 0;
  if (inherited) {
    class CustomStep extends T.ComputeNode { update() { updates++; } }
    f.material.geometryNode = new CustomStep(f.material.geometryNode.computeNode, [1]);
    f.material.geometryNode.count = 1; f.material.geometryNode.updateType = 'object';
  }
  f.material.colorNode = N.Fn(() => { output.element(0).assign(2); return N.vec3(output.element(0)); })();
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(f.computes.length, 0); assert.equal(draws(f).length, 0); assert.equal(updates, 0);
});


test('geometry compute uses source compute callback contexts and restores its parent draw', async t => {
  const f = fixture(t, {background: false}), calls = [], output = N.instancedArray(1, 'float');
  const observe = (stage, frame) => calls.push({stage, renderer: frame.renderer, scene: frame.scene,
    object: frame.object, camera: frame.camera, material: frame.material, compute: frame.compute});
  const gain = N.uniform(.5).onObjectUpdate(frame => { observe('current', frame); return .5; });
  gain.updateBeforeType = gain.updateAfterType = 'object';
  gain.updateBefore = frame => observe('before', frame); gain.updateAfter = frame => observe('after', frame);
  const kernel = N.Fn(() => { output.element(0).assign(gain); })().compute(1);
  f.material.geometryNode = kernel; f.material.colorNode = N.vec3(gain);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  for (const stage of ['before', 'current', 'after']) {
    const compute = calls.filter(call => call.stage === stage && call.object === null);
    assert.equal(compute.length, 1);
    assert.deepEqual(compute[0], {stage, renderer: f.renderer, scene: null, object: null,
      camera: null, material: null, compute: stage === 'current' ? null : kernel});
    assert.ok(calls.some(call => call.stage === stage && call.scene === f.scene && call.object === f.object &&
      call.camera === f.camera && call.material === f.material && call.compute === null));
  }
  assert.equal(f.renderer._nodes.nodeFrame.object, null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('public geometry compile preserves sequential pipeline callbacks, live frame, and restored render ID', async t => {
  const f = fixture(t, {background: false}), order = [], contexts = [], constructed = [];
  let stage = 0, prepared = false;
  const make = (object, name) => {
    const values = N.instancedArray(1, 'float');
    object.material.geometryNode = N.Fn(() => {
      order.push(name + ':construct'); constructed.push([name, stage, prepared]);
      const kernel = N.Fn(() => { values.element(0).addAssign(.125); })().compute(1).setName(name);
      kernel.updateBeforeType = 'render'; return kernel;
    })();
    const gain = N.uniform(.5).onObjectUpdate(frame => {
      order.push(name + ':current'); contexts.push([frame.renderId, frame.frameId]);
      if (name === 'first') stage = 2; return .5;
    });
    gain.updateBeforeType = gain.updateAfterType = 'object';
    gain.updateBefore = frame => {
      assert.equal(frame.renderer._isPreCompiling, true); order.push(name + ':before');
      if (name === 'first') stage = 1;
    };
    gain.updateAfter = frame => {
      assert.equal(frame.renderer._isPreCompiling, true); order.push(name + ':after');
      if (name === 'first') stage = 3;
    };
    object.material.colorNode = N.vec3(gain);
  };
  make(f.object, 'first'); f.object.renderOrder = -1;
  const material = new T.MeshBasicNodeMaterial(), other = new T.Mesh(new T.PlaneGeometry(), material);
  other.frustumCulled = false; f.scene.add(other); make(other, 'second');
  t.after(() => { material.dispose(); other.geometry.dispose(); });
  const pipeline = f.device.createRenderPipelineAsync;
  f.device.createRenderPipelineAsync = async descriptor => {
    assert.notEqual(f.renderer._isPreCompiling, true, 'precompilation state does not escape across awaits');
    order.push('pipeline'); const result = await pipeline(descriptor); prepared = true; return result;
  };
  await f.renderer.init();
  f.renderer.info.calls = 91; f.renderer._nodes.nodeFrame.renderId = 7;
  const initialFrame = f.renderer._nodes.nodeFrame.frameId;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(order.filter(value => value !== 'pipeline'),
    ['first:construct', 'first:before', 'first:current', 'first:after',
      'second:construct', 'second:before', 'second:current', 'second:after']);
  assert.deepEqual(constructed, [['first', 0, false], ['second', 3, true]],
    'the later lazy constructor observes the earlier current/after and completed pipeline effects');
  assert.ok(order.indexOf('pipeline') > order.indexOf('first:current'));
  assert.ok(order.indexOf('pipeline') < order.indexOf('first:after'));
  assert.ok(contexts.every(([renderId, frameId]) => renderId === 7 && frameId > initialFrame));
  assert.equal(f.computes.length, 2); assert.equal(f.renderer._nodes.nodeFrame.renderId, 7);
  assert.notEqual(f.renderer._isPreCompiling, true); assert.equal(draws(f).length, 0);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.computes.length, 2, 'RENDER kernels retain the source restored render epoch across compiles');
  assert.equal(constructed.length, 2, 'cached graphs do not repeat their lazy constructors');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('later geometry constructor failure retains completed compile effects and accepted kernels', async t => {
  const f = fixture(t, {background: false}), state = jelly(f), seen = [];
  const gain = N.uniform(.5); gain.updateAfterType = 'object';
  gain.updateAfter = () => { seen.push('first:after'); };
  f.material.colorNode = N.vec3(gain);
  const material = new T.MeshBasicNodeMaterial(), other = new T.Mesh(new T.PlaneGeometry(), material);
  other.frustumCulled = false; f.scene.add(other);
  t.after(() => { material.dispose(); other.geometry.dispose(); });
  material.geometryNode = N.Fn(() => {
    seen.push('second:construct'); assert.deepEqual(seen, ['first:after', 'second:construct']);
    throw Error('later geometry constructor');
  })();
  await f.renderer.init();
  await assert.rejects(f.renderer.compileAsync(f.scene, f.camera), /later geometry constructor/);
  assert.deepEqual(seen, ['first:after', 'second:construct']);
  assert.equal(state.builds, 1); assert.equal(state.initializations, 1);
  assert.deepEqual(f.events, ['geometry-init', 'geometry-step']);
  assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.notEqual(f.renderer._isPreCompiling, true);
});

test('failed geometry pipeline leaves later lazy constructors inactive', async t => {
  const f = fixture(t, {background: false}), state = jelly(f); let laterBuilds = 0, after = 0;
  const gain = N.uniform(.5); gain.updateAfterType = 'object'; gain.updateAfter = () => { after++; };
  f.material.colorNode = N.vec3(gain);
  const material = new T.MeshBasicNodeMaterial(), other = new T.Mesh(new T.PlaneGeometry(), material);
  other.frustumCulled = false; f.scene.add(other);
  t.after(() => { material.dispose(); other.geometry.dispose(); });
  material.geometryNode = N.Fn(() => { laterBuilds++; return N.Fn(() => {})().compute(1); })();
  await f.renderer.init();
  f.device.createRenderPipelineAsync = async () => { throw Error('geometry pipeline rejected'); };
  await assert.rejects(f.renderer.compileAsync(f.scene, f.camera), /geometry pipeline rejected/);
  assert.equal(state.builds, 1); assert.equal(state.initializations, 1);
  assert.equal(laterBuilds, 0); assert.equal(after, 0);
  assert.deepEqual(f.events, ['geometry-init', 'geometry-step']);
  assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.notEqual(f.renderer._isPreCompiling, true);
});

test('public geometry compile drains accepted kernels after a later source callback rejects', async t => {
  const f = fixture(t, {background: false}), state = jelly(f);
  f.material.colorNode = N.uniform(new T.Color(.5, .25, .125)).onObjectUpdate(() => { throw Error('late compile update'); });
  await f.renderer.init();
  await assert.rejects(f.renderer.compileAsync(f.scene, f.camera), /late compile update/);
  assert.equal(state.initializations, 1); assert.deepEqual(f.events, ['geometry-init', 'geometry-step']);
  assert.equal(draws(f).length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.notEqual(f.renderer._isPreCompiling, true);
});


test('pre-init geometry compilation advances the source frame once across scene and output requests', async t => {
  const f = fixture(t, {background: false}), state = jelly(f), target = new T.RenderTarget(16, 16);
  f.renderer.setOutputRenderTarget(target); f.renderer.toneMapping = T.ReinhardToneMapping;
  t.after(() => target.dispose());
  const frame = f.renderer._nodes.nodeFrame, seen = [];
  state.step.onFrameUpdate(value => { seen.push(value.frameId); return .125; });
  const init = f.renderer.init; let initializedFrame = null;
  f.renderer.init = async function (...args) {
    const result = await init.apply(this, args); initializedFrame ??= frame.frameId; return result;
  };
  assert.equal(f.renderer.initialized, false);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(frame.frameId, initializedFrame + 1);
  assert.deepEqual(seen, [frame.frameId]); assert.equal(state.builds, 1); assert.equal(state.initializations, 1);
  assert.deepEqual(f.events, ['geometry-init', 'geometry-step']);
  assert.equal(f.captures.length, 2, 'scene and conversion output retain one compilation clock');
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(draws(f).length, 0);
  assert.notEqual(f.renderer._isPreCompiling, true);
});
