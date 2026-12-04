import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {createAnimationPlayer} from './animation_runtime.mjs';
import {createAnimationController} from './animation_controller.mjs';
import {createRecoverableGpuAnimationCanvas, createRecoverableGpuAnimationHdrCanvas} from './animation_canvas_recovery.mjs';
import {recoveryFixture, deferred, turns} from './gpu_canvas_recovery_test_fixture.mjs';

const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const definition = {format: 'f3d-animation-v1', nodes: [{}], skins: [], instances: [], clips: [
  {channels: [{node: 0, path: 'translation', times: [0, 2], values: [0, 0, 0, 0.5, 0, 0]}]},
]};
const drawables = () => [{geometry: {node: 0, positions: [-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0]},
  baseColor: [1, 0, 0, 1]}];

// Extend the existing native recording boundary with compute and vertex input.
// Player, controller, GPU deformer, draw renderer and recovery all run unchanged.
function fixture() {
  const f = recoveryFixture(), createDevice = f.device;
  f.device = (name, options) => {
    const d = createDevice(name, options);
    Object.assign(d.limits, {maxStorageBuffersPerShaderStage: 8, maxUniformBuffersPerShaderStage: 12,
      maxBindingsPerBindGroup: 1000, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupsPerDimension: 65535, maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 1048576, maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxBindGroups: 4, maxVertexBuffers: 8, maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048});
    const createBuffer = d.createBuffer.bind(d), createEncoder = d.createCommandEncoder.bind(d);
    d.createBuffer = descriptor => {
      const buffer = createBuffer(descriptor);
      buffer.getMappedRange = () => buffer.bytes.buffer; buffer.unmap = () => {};
      return buffer;
    };
    d.createComputePipelineAsync = async descriptor => {
      if (d.pipelineWait) await d.pipelineWait;
      const pipeline = {device: d, descriptor, getBindGroupLayout: () => ({device: d})};
      d.pipelines.push(pipeline); return pipeline;
    };
    d.computes = [];
    d.createCommandEncoder = descriptor => {
      const encoder = createEncoder(descriptor), begin = encoder.beginRenderPass.bind(encoder);
      encoder.beginRenderPass = descriptor => Object.assign(begin(descriptor), {
        setVertexBuffer(index, buffer) { assert.equal(buffer.device, d); assert.equal(buffer.destroyed, 0); },
        setIndexBuffer() {}, setViewport() {}, setScissorRect() {},
        drawIndexed(...args) { this.drawCall = args; },
      });
      encoder.beginComputePass = descriptor => {
        const pass = {descriptor, setPipeline(pipeline) { assert.equal(pipeline.device, d); },
          setBindGroup(index, group) { assert.equal(group.device, d); },
          dispatchWorkgroups(...groups) { this.groups = groups; }, end() { this.ended = true; }};
        d.computes.push(pass); return pass;
      };
      return encoder;
    };
    d.queue.writeBuffer = (buffer, offset, input, start = 0, size) => {
      assert.equal(buffer.device, d); assert.equal(buffer.destroyed, 0);
      const unit = input.BYTES_PER_ELEMENT ?? 1, begin = (input.byteOffset ?? 0) + start * unit;
      const bytes = new Uint8Array(input.buffer ?? input, begin, size === undefined ? input.byteLength - start * unit : size * unit).slice();
      buffer.bytes.set(bytes, offset); d.writes.push({buffer, offset, bytes});
    };
    return d;
  };
  return f;
}
const frame = () => identity.slice();
const state = controller => ({time: controller.time, version: controller.pose.version,
  world: [...controller.pose.worldMatrices], events: controller.events, markers: controller.markerEvents});

for (const hdr of [false, true]) test(`real animated ${hdr ? 'HDR' : 'direct'} canvas preserves playback and reconstructs current CPU data`, async () => {
  const f = fixture(), first = f.enqueue(f.device('first')), pose = createAnimationPlayer(definition);
  const controller = createAnimationController(pose), action = controller.createAction(0, {weight: 0}).play().fadeTo(1, 2).warp(1, 2, 2);
  controller.update(0.5);
  const items = drawables(), settings = {gpu: f.gpu, scene: {renderer: {maxDraws: 2}},
    ...(hdr ? {output: {toneMapping: 'agx'}, renderTarget: {sampleCount: 4}} : {target: {sampleCount: 4}})};
  const create = hdr ? createRecoverableGpuAnimationHdrCanvas : createRecoverableGpuAnimationCanvas;
  const app = await create(f.canvas, controller, items, settings);
  const before = state(controller), motion = {time: action.time, speed: action.timeScale, weight: action.weight};
  app.render(frame()); await app.whenIdle();
  assert.deepEqual(state(controller), before); assert.equal(first.computes.length, 1);
  first.lose(); await app.whenLost();
  assert.equal(controller.disposed, false); assert.equal(action.disposed, false); assert.equal(pose.disposed, false);
  items[0].geometry.positions[0] = -0.25; settings.scene.renderer.maxDraws = 0;
  const next = f.enqueue(f.device('next')); await app.recover();
  assert.equal(app.generation, 2); assert.deepEqual(state(controller), before);
  assert.deepEqual({time: action.time, speed: action.timeScale, weight: action.weight}, motion);
  assert.equal(next.passes.length, 0, 'reconstruction must not replay a displayed frame');
  const vertices = next.buffers.find(buffer => buffer.descriptor.label === 'f3d-animation/0');
  assert.equal(new Float32Array(vertices.bytes.buffer)[0], -0.25);
  app.render(frame()); await app.whenIdle();
  assert.deepEqual(state(controller), before); assert.equal(next.computes.length, 1);
  controller.update(0.25); const advanced = state(controller);
  await app.prepare(); assert.equal(next.computes.length, 2);
  app.render(frame()); await app.whenIdle(); assert.equal(next.computes.length, 2);
  assert.deepEqual(state(controller), advanced); assert.equal(controller.time, 0.75);
  app.dispose(); assert.equal(controller.disposed, false); assert.equal(action.disposed, false); assert.equal(pose.disposed, false);
  for (const d of [first, next]) {
    assert.equal(d.destroyCount, 1); assert.ok(d.buffers.every(buffer => buffer.destroyed === 1));
    assert.equal(d.scopes.length, 0);
  }
  controller.dispose(); pose.dispose();
});

test('borrowed devices survive animation recovery and caller disposal', async () => {
  const f = fixture(), first = f.device('borrowed'), next = f.device('replacement');
  const pose = createAnimationPlayer(definition), controller = createAnimationController(pose);
  const app = await createRecoverableGpuAnimationCanvas(f.canvas, controller, drawables(), {device: first});
  first.lose(); await app.whenLost();
  await assert.rejects(app.recover(), {code: 'GPU_CANVAS_RECOVERY_DEVICE_REQUIRED'});
  await app.recover({device: next}); app.render(frame()); await app.whenIdle(); app.dispose();
  assert.equal(first.destroyCount, 0); assert.equal(next.destroyCount, 0);
  assert.equal(controller.disposed, false); controller.dispose(); pose.dispose();
});

test('renderer, deformation and nested LOD options are captured before asynchronous acquisition', async () => {
  const f = fixture(), first = f.enqueue(f.device('first')), pose = createAnimationPlayer(definition), controller = createAnimationController(pose);
  const items = [...drawables(), ...drawables()], options = {gpu: f.gpu, scene: {
    renderer: {maxDraws: 2, colorFormats: ['bgra8unorm-srgb']}, deformer: {maxComponents: 256},
    lod: {groups: [{node: 0, levels: [{distance: 0, drawIndices: [0]}, {distance: 4, drawIndices: [1]}]}]},
  }};
  const pending = createRecoverableGpuAnimationCanvas(f.canvas, controller, items, options);
  options.scene.renderer.colorFormats[0] = 'r8unorm'; options.scene.deformer.maxComponents = 1;
  options.scene.lod.groups[0].levels[0].distance = 9; options.scene.lod.groups[0].levels[1].drawIndices[0] = 99;
  const app = await pending;
  app.render(frame(), {lodCamera: {position: [0, 0, 5], key: 'main'}}); await app.whenIdle();
  first.lose(); await app.whenLost(); f.enqueue(f.device('next')); await app.recover();
  app.render(frame(), {lodCamera: {position: [0, 0, 5], key: 'main'}}); await app.whenIdle();
  app.dispose(); controller.dispose(); pose.dispose();
});

test('view-projection elements are snapshotted before current-pose GPU uploads', async () => {
  const f = fixture(), d = f.enqueue(f.device('first')), pose = createAnimationPlayer(definition), controller = createAnimationController(pose);
  const app = await createRecoverableGpuAnimationCanvas(f.canvas, controller, drawables(), {gpu: f.gpu});
  controller.createAction(0).play(); controller.update(0.5);
  const projection = Float64Array.from(identity), write = d.queue.writeBuffer;
  d.queue.writeBuffer = (...args) => { projection[12] = 5; return write(...args); };
  app.render(projection); await app.whenIdle();
  const uniforms = d.writes.findLast(entry => entry.buffer.descriptor.label === 'f3d-animation-draw');
  assert.equal(new Float32Array(uniforms.bytes.buffer)[12], Math.fround(pose.worldMatrices[12]));
  assert.equal(projection[12], 5); app.dispose(); controller.dispose(); pose.dispose();
});

test('native bindings introduced while lost reject reconstruction without damaging playback', async () => {
  const f = fixture(), first = f.enqueue(f.device('first')), pose = createAnimationPlayer(definition), controller = createAnimationController(pose);
  const action = controller.createAction(0).play(), items = drawables();
  const app = await createRecoverableGpuAnimationCanvas(f.canvas, controller, items, {gpu: f.gpu});
  first.lose(); await app.whenLost(); items[0].baseColorTexture = {view: {}, sampler: {}};
  const rejected = f.enqueue(f.device('rejected'));
  await assert.rejects(app.recover(), {code: 'GPU_CANVAS_RECOVERY_BINDINGS'});
  assert.equal(rejected.destroyCount, 1); assert.equal(controller.disposed, false); assert.equal(action.disposed, false);
  assert.equal(app.state, 'lost'); items[0].baseColorTexture = null;
  f.enqueue(f.device('next')); await app.recover(); controller.update(0.5);
  app.render(frame()); await app.whenIdle(); assert.equal(action.time, 0.5);
  app.dispose(); controller.dispose(); pose.dispose();
});

test('invalid borrowed state, native material bindings and attachment overrides fail explicitly', async () => {
  const f = fixture(), pose = createAnimationPlayer(definition), controller = createAnimationController(pose);
  for (const create of [createRecoverableGpuAnimationCanvas, createRecoverableGpuAnimationHdrCanvas]) {
    assert.throws(() => create(f.canvas, {}, drawables(), {gpu: f.gpu}), {code: 'GPU_CANVAS_RECOVERY_CONTROLLER'});
    assert.throws(() => create(f.canvas, controller, [{...drawables()[0], baseColorTexture: {view: {}, sampler: {}}}],
      {gpu: f.gpu}), {code: 'GPU_CANVAS_RECOVERY_BINDINGS'});
    assert.throws(() => create(f.canvas, controller, drawables(), {gpu: f.gpu, scene: {controller}}), {code: 'GPU_CANVAS_OPTIONS'});
  }
  assert.equal(f.gpu.requests.length, 0);
  const first = f.enqueue(f.device('first')), app = await createRecoverableGpuAnimationCanvas(f.canvas, controller, drawables(), {gpu: f.gpu});
  const version = pose.version, submissions = first.submits.length;
  for (const packet of [{colorView: {}}, {colorViews: [{}]}, {resolveTargets: [{}]}, {depthSlice: 0}, {viewProjection: identity}, {draws: [{}]}])
    assert.throws(() => app.render(frame(), packet), {code: 'GPU_CANVAS_FRAME'});
  for (const input of [null, {}, {viewProjection: identity}, new DataView(new ArrayBuffer(64)), identity.slice(1), identity.map((n, i) => i ? n : NaN)])
    assert.throws(() => app.render(input), {code: 'GPU_CANVAS_FRAME'});
  assert.equal(first.submits.length, submissions); assert.equal(pose.version, version);
  app.render(frame()); app.dispose(); controller.dispose(); pose.dispose();
});

test('late cancelled reconstruction frees GPU resources without disposing retained actions', async () => {
  const f = fixture(), first = f.enqueue(f.device('first')), pose = createAnimationPlayer(definition);
  const controller = createAnimationController(pose), action = controller.createAction(0).play();
  const app = await createRecoverableGpuAnimationCanvas(f.canvas, controller, drawables(), {gpu: f.gpu});
  first.lose(); await app.whenLost();
  const next = f.enqueue(f.device('next')), pending = deferred(); next.pipelineWait = pending.promise;
  const recovery = app.recover(); recovery.catch(() => {}); await turns(50);
  app.dispose(); await assert.rejects(recovery, {code: 'GPU_CANVAS_DISPOSED'});
  pending.resolve(); await turns(150);
  assert.equal(next.destroyCount, 1); assert.ok(next.buffers.every(buffer => buffer.destroyed === 1));
  assert.equal(controller.disposed, false); assert.equal(action.disposed, false); assert.equal(pose.disposed, false);
  controller.update(0.5); assert.equal(action.time, 0.5); controller.dispose(); pose.dispose();
});

test('a real relocated animation package reconstructs playback and charges its complete runtime', async () => {
  const {buildAnimation} = await import('./build_animation.mjs');
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-animation-recovery-')), entry = path.join(root, 'actor.gltf');
  const bytes = Buffer.from(new Float32Array([0, 2, 0, 0, 0, 0.5, 0, 0]).buffer);
  fs.writeFileSync(entry, JSON.stringify({asset: {version: '2.0'}, nodes: [{}], buffers: [{byteLength: bytes.length,
    uri: 'data:application/octet-stream;base64,' + bytes.toString('base64')}],
    bufferViews: [{buffer: 0, byteOffset: 0, byteLength: 8}, {buffer: 0, byteOffset: 8, byteLength: 24}],
    accessors: [{bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [2]}, {bufferView: 1, componentType: 5126, count: 2, type: 'VEC3'}],
    animations: [{samplers: [{input: 0, output: 1}], channels: [{sampler: 0, target: {node: 0, path: 'translation'}}]}]}));
  const out = path.join(root, 'built'), options = {webgpu: true, canvasRecovery: true};
  const result = buildAnimation(entry, out, options);
  for (const artifact of result.artifacts) {
    const bytes = fs.readFileSync(path.join(out, artifact.file));
    assert.equal(bytes.length, artifact.bytes); assert.equal(createHash('sha256').update(bytes).digest('hex'), artifact.sha256);
  }
  assert.ok(result.emittedFiles.includes('animation_canvas_recovery.mjs'));
  const disabled = buildAnimation(entry, path.join(root, 'disabled'), {webgpu: true});
  assert.ok(!disabled.emittedFiles.includes('animation_canvas_recovery.mjs'));
  assert.doesNotMatch(fs.readFileSync(path.join(root, 'disabled/gpu_playback.mjs'), 'utf8'), /createRecoverableGpuAnimation/);
  assert.throws(() => buildAnimation(entry, path.join(root, 'small'), {...options, maxBytes: result.outputBytes - 1}), {code: 'GLTF_ANIMATION_LIMIT'});
  assert.equal(fs.existsSync(path.join(root, 'small')), false);
  const deployment = path.join(root, 'deployment'); fs.renameSync(out, deployment); fs.renameSync(entry, entry + '.unavailable');
  const api = await import(pathToFileURL(path.join(deployment, 'gpu_playback.mjs')));
  const f = fixture(), first = f.enqueue(f.device('first')), pose = api.createPlayer(), controller = api.createAnimationController(pose);
  const action = controller.createAction(0).play(); controller.update(0.5);
  assert.equal(typeof api.createRecoverableGpuAnimationHdrCanvas, 'function');
  const app = await api.createRecoverableGpuAnimationCanvas(f.canvas, controller, drawables(), {gpu: f.gpu});
  app.render(frame()); await app.whenIdle(); first.lose(); await app.whenLost(); f.enqueue(f.device('next')); await app.recover();
  app.render(frame()); await app.whenIdle(); assert.equal(action.time, 0.5); assert.equal(app.generation, 2);
  app.dispose(); assert.equal(controller.disposed, false); controller.dispose(); pose.dispose();
});
