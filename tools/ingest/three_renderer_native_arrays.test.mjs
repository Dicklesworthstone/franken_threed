/** Native ArrayCamera views through source WGSL, NodeFrame and actual commands.
 * The recording device checks bytes/order; it is not a rasterization oracle. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import WebGPUBackend from '../../upstream/three.js/src/renderers/webgpu/WebGPUBackend.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
const Renderer = createWebGPURendererClass(T), N = T.TSL;
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
function fixture(t, parameters = {}) {
  const device = geometryDevice(), events = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => ({dimension: '2d', depthOrArrayLayers: desc.size.depthOrArrayLayers ?? desc.size[2] ?? 1,
    sampleCount: 1, ...desc,
    width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  const encode = device.createCommandEncoder, submit = device.queue.submit;
  device.createCommandEncoder = () => {
    const encoder = encode();
    return {...encoder, beginRenderPass(desc) {
      const pass = encoder.beginRenderPass(desc), record = device.passes.at(-1);
      return {...pass, setViewport(...value) { record.viewport = value; }, setScissorRect(...value) { record.scissor = value; }};
    }, copyTextureToTexture(...args) { events.push({copy: args}); }};
  };
  device.queue.submit = commands => { submit(commands); for (const draw of device.snapshots.at(-1)) events.push({draw}); };
  let configured, acquired = 0;
  const canvas = {width: 60, height: 40, style: {}, getContext: () => ({configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { acquired++; return device.createTexture({size: [canvas.width, canvas.height], format: configured.format, usage: 16}); }})};
  const renderer = new Renderer({canvas, device, ...parameters}); renderer.setSize(60, 40, false);
  renderer.outputColorSpace = T.LinearSRGBColorSpace; t.after(() => renderer.dispose());
  const scene = new T.Scene(), camera = new T.ArrayCamera([-1, 1].map((x, index) => {
    const child = new T.PerspectiveCamera(50 + 10 * index, .75, .1, 50);
    child.position.set(x, 0, 4); child.lookAt(0, 0, 0); child.updateMatrixWorld();
    child.viewport = new T.Vector4(index * 30, 0, 30, 40); return child;
  }));
  const mesh = (name = 'mesh', material = null) => {
    if (!material) { material = new T.MeshBasicNodeMaterial(); material.colorNode = N.vec3(.25, .5, .75); }
    const object = new T.Mesh(new T.PlaneGeometry(), material); object.name = name; scene.add(object);
    t.after(() => { object.geometry.dispose(); material.dispose(); }); return object;
  };
  return {renderer, device, scene, camera, mesh, events, acquired: () => acquired};
}
const draws = device => device.snapshots.flat().filter(draw => draw.streams.has(0));
const native = device => draws(device).filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const arrayDraws = device => native(device).filter(draw => draw.pipeline.vertex.module.code.includes('u_cameraIndex'));
const viewports = device => draws(device).map(draw => draw.viewport);
function block(draw, name, Type = Float32Array) {
  const code = draw.pipeline.vertex.module.code + '\n' + draw.pipeline.fragment.module.code;
  const match = new RegExp('@binding\\(\\s*(\\d+)\\s*\\)\\s*@group\\(\\s*(\\d+)\\s*\\)\\s*var<uniform>\\s+' + name + '\\s*:').exec(code);
  assert.ok(match, 'expected source uniform ' + name);
  const binding = Number(match[1]), {group, offsets} = draw.groups.get(Number(match[2]));
  const position = group.layout.entries.filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding)
    .findIndex(entry => entry.binding === binding);
  const resource = group.entries.find(entry => entry.binding === binding).resource;
  const bytes = draw.contents.get(resource.buffer), offset = (resource.offset ?? 0) + offsets[position];
  return new Type(bytes.buffer, bytes.byteOffset + offset, resource.size / Type.BYTES_PER_ELEMENT);
}
const indices = device => arrayDraws(device).map(draw => block(draw, 'cameraIndex', Uint32Array)[0]);

// Exercise the pinned renderObject side split and WebGPUBackend's child loop.
// GPU submission is replaced only in this independent source ordering oracle.
function sourceOrder(object, scene, camera) {
  const trace = [], data = new WeakMap(), context = {renderTarget: null, viewportValue: {minDepth: 0, maxDepth: 1}}, pipeline = {}, group = {};
  let index = 0, viewport = null;
  const pass = {setViewport(...value) { viewport = value; }, setBindGroup(_slot, value) { index = value[0]; }};
  data.set(context, {currentPass: pass, currentSets: {bindingGroups: []}}); data.set(pipeline, {pipeline: {}});
  data.set(group, {layout: {layoutGPU: {}}});
  const backend = {get(key) { if (!data.has(key)) data.set(key, {}); return data.get(key); },
    renderer: {getPixelRatio: () => 1}, bindingUtils: {createBindGroupIndex: value => [...value]},
    _draw(renderObject) { trace.push({side: renderObject.material.side, index, viewport}); }};
  const source = {_handleObjectFunction(object, material) {
    WebGPUBackend.prototype.draw.call(backend, {object, material, camera, context, pipeline,
      getDrawParameters: () => ({}), getBindings: () => [group], getVertexBuffers: () => [], getBindingGroup: () => group}, {});
  }};
  T.Renderer.prototype.renderObject.call(source, object, scene, camera, object.geometry, object.material, null, null, null);
  return trace;
}

test('native views preserve source side-major order and parent callback/NodeFrame frequencies', async t => {
  const f = fixture(t), material = new T.MeshBasicNodeMaterial({transparent: true, opacity: .5, side: T.DoubleSide, forceSinglePass: false});
  const counts = {frame: 0, render: 0, object: 0, after: 0, beforeHook: 0, afterHook: 0}, cameras = [];
  const value = N.uniform(.25).onObjectUpdate(frame => { cameras.push(frame.camera); counts.object++; return .25; });
  value.updateAfterType = 'object'; value.updateAfter = frame => { cameras.push(frame.camera); counts.after++; };
  material.colorNode = N.vec3(value, N.uniform(.5).onFrameUpdate(() => { counts.frame++; return .5; }),
    N.uniform(.75).onRenderUpdate(() => { counts.render++; return .75; }));
  const object = f.mesh('alpha', material);
  object.onBeforeRender = (_r, _s, camera) => { cameras.push(camera); counts.beforeHook++; };
  object.onAfterRender = (_r, _s, camera) => { cameras.push(camera); counts.afterHook++; };
  const reference = object.clone(); reference.onBeforeRender = reference.onAfterRender = T.Object3D.prototype.onBeforeRender;
  const expected = sourceOrder(reference, f.scene, f.camera);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(counts, {frame: 1, render: 0, object: 2, after: 2, beforeHook: 1, afterHook: 1});
  assert.ok(cameras.every(camera => camera === f.camera));
  cameras.length = 0;
  object.modelViewMatrix.elements[12] = 123; object.normalMatrix.elements[0] = 456;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(indices(f.device), expected.map(item => item.index));
  assert.ok(native(f.device).every(draw => draw.pipeline.primitive.cullMode === 'back'));
  assert.deepEqual(native(f.device).map(draw => draw.pipeline.primitive.frontFace), expected.map(item => item.side === T.BackSide ? 'cw' : 'ccw'));
  assert.deepEqual(viewports(f.device), expected.map(item => item.viewport));
  assert.deepEqual(counts, {frame: 1, render: 1, object: 4, after: 4, beforeHook: 2, afterHook: 2});
  assert.ok(cameras.every(camera => camera === f.camera));
  assert.equal(object.modelViewMatrix.elements[12], 123); assert.equal(object.normalMatrix.elements[0], 456);
  assert.equal(f.device.passes.filter(pass => pass.desc.colorAttachments[0].loadOp === 'clear').length, 1);
  assert.equal(f.renderer.info.render.drawCalls, 4); assert.equal(f.acquired(), 1);
  f.renderer._nodes.nodeFrame.update();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(counts, {frame: 2, render: 2, object: 6, after: 6, beforeHook: 3, afterHook: 3});
});

test('node and built-in materials share parent-layer sorting and union culling before child filtering', async t => {
  const f = fixture(t); f.camera.position.x = 1000; f.camera.layers.enable(1); f.camera.layers.enable(2);
  for (const [index, child] of f.camera.cameras.entries()) {
    child.position.set(index ? 8 : -8, 0, 4); child.lookAt(index ? 8 : -8, 0, 0); child.updateMatrixWorld(); child.layers.set(1);
  }
  f.camera.cameras[1].layers.enable(2); f.camera.cameras[1].layers.enable(3);
  const left = f.mesh('left'); left.position.x = -8; left.layers.set(1); left.renderOrder = 1;
  const right = f.mesh('fixed', new T.MeshBasicMaterial({color: 0xff0000})); right.position.x = 8; right.layers.set(2); right.renderOrder = 2;
  const excluded = f.mesh('parent excluded'); excluded.position.x = 8; excluded.layers.set(3);
  f.mesh('culled').position.x = 100;
  // Ordinary built-in materials now use the pinned node-library conversion.
  assert.equal(f.renderer.library.getMaterialNodeClass(right.material.type), T.MeshBasicNodeMaterial);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(indices(f.device), [0, 1, 1]);
  assert.deepEqual(draws(f.device).map(draw => draw.pipeline.vertex.entryPoint), ['main', 'main', 'main']);
  assert.deepEqual(viewports(f.device), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1]]);
});

test('queued native arrays retain camera matrices, child layer masks, viewports and uniforms', async t => {
  const f = fixture(t), tint = N.uniform(new T.Color(.125, .375, .625)), material = new T.MeshBasicNodeMaterial();
  material.colorNode = tint; f.mesh('queued', material).frustumCulled = false;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const first = f.renderer._pending[0].camera, projection = first.cameras.flatMap(child => child.projectionMatrix.elements);
  f.camera.cameras[0].fov = 35; f.camera.cameras[0].updateProjectionMatrix();
  f.camera.cameras[0].position.z = 9; f.camera.cameras[0].updateMatrixWorld(); f.camera.cameras[0].viewport.set(2, 3, 25, 30);
  f.camera.cameras[1].layers.set(7); tint.value.setRGB(.875, .625, .375);
  f.renderer.render(f.scene, f.camera);
  const second = f.renderer._pending[1].camera, secondProjection = second.cameras.flatMap(child => child.projectionMatrix.elements);
  f.camera.cameras[0].projectionMatrix.elements.fill(99); f.camera.cameras[0].viewport.set(0, 0, 0, 0); f.camera.cameras = [];
  tint.value.setRGB(0, 0, 0); await drain(f.renderer);
  const submitted = arrayDraws(f.device);
  assert.deepEqual(indices(f.device), [0, 1, 0]);
  assert.deepEqual([...block(submitted[0], 'cameraProjectionMatrices')], [...new Float32Array(projection)]);
  assert.deepEqual([...block(submitted[1], 'cameraProjectionMatrices')], [...new Float32Array(projection)]);
  assert.deepEqual([...block(submitted[2], 'cameraProjectionMatrices')], [...new Float32Array(secondProjection)]);
  assert.deepEqual(viewports(f.device), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1], [2, 3, 25, 30, 0, 1]]);
  assert.notEqual(first, f.camera); assert.notEqual(first.cameras[0], second.cameras[0]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('per-draw child selection is captured before updateAfter and object after callbacks', async t => {
  const f = fixture(t), first = f.mesh('first'), second = f.mesh('second');
  first.renderOrder = 1; second.renderOrder = 2;
  first.onAfterRender = () => { f.camera.cameras[0].viewport.set(5, 6, 20, 25); f.camera.cameras[1].layers.set(7); };
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(indices(f.device), [0, 1, 0]);
  assert.deepEqual(viewports(f.device), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1], [5, 6, 20, 25, 0, 1]]);
});

test('empty arrays and fully filtered views retain source clear and callback behavior', async t => {
  const f = fixture(t), object = f.mesh(); let updates = 0;
  object.material.colorNode = N.uniform(.5).onObjectUpdate(() => { updates++; return .5; });
  f.camera.cameras = []; f.camera.position.z = 4;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(native(f.device).length, 0); assert.equal(updates, 0);
  object.frustumCulled = false; f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(native(f.device).length, 1); assert.equal(updates, 1);
  const child = new T.PerspectiveCamera(); child.layers.set(7); f.camera.cameras = [child];
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(native(f.device).length, 1); assert.equal(updates, 2);
  assert.equal(f.renderer.info.f3d.presentedRenders, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const samples of [0, 4])
test(`native depth arrays render each accepted camera into its own layer (samples=${samples})`, async t => {
  const f = fixture(t), target = new T.RenderTarget(60, 40, {depth: 3, useArrayDepthTexture: true, samples});
  t.after(() => target.dispose());
  const first = f.mesh('both'), second = f.mesh('right');
  first.renderOrder = 1; second.renderOrder = 2;
  f.camera.layers.enable(1); f.camera.cameras[1].layers.enable(1); second.layers.set(1);
  const order = [];
  for (const obj of [first, second]) obj.onBeforeRender = () => order.push(obj.name);
  await f.renderer.init();
  f.renderer.setRenderTarget(target, 2);
  f.renderer.render(f.scene, f.camera);
  f.camera.cameras[0].layers.set(7);
  f.renderer.render(f.scene, f.camera);
  f.camera.cameras.length = 0;
  await f.renderer.waitForGPU();
  assert.deepEqual(order, ['both', 'right', 'both', 'right']);
  const passes = f.device.passes.filter(p => p.desc.depthStencilAttachment?.view.texture.width === 60);
  const color = p => p.desc.colorAttachments[0], depth = p => p.desc.depthStencilAttachment;
  const layer = p => (color(p).resolveTarget ?? color(p).view).baseArrayLayer;
  assert.equal(passes.length, 4, 'one pass per camera including a fully filtered layer');
  assert.deepEqual(passes.filter(p => color(p).loadOp === 'clear').map(layer), [0, 1, 0, 1]);
  assert.deepEqual(passes.flatMap(p => p.draws.map(() => layer(p))), [0, 1, 1, 1, 1]);
  assert.deepEqual(indices(f.device), [0, 1, 1, 1, 1]);
  if (samples) {
    assert.equal(new Set(passes.map(p => depth(p).view.texture)).size, 2);
    assert.equal(new Set(passes.map(p => color(p).view.texture)).size, 2);
  } else for (const pass of passes) assert.equal(depth(pass).view.baseArrayLayer, layer(pass));
});

test('layered ArrayCamera copies each color layer between its captured prefix and consumer', async t => {
  const f = fixture(t), target = new T.RenderTarget(60, 40, {depth: 2, useArrayDepthTexture: true});
  const texture = new T.FramebufferTexture(60, 40);
  t.after(() => { target.dispose(); texture.dispose(); });
  const prefix = f.mesh('prefix'), consumer = f.mesh('copy');
  prefix.renderOrder = 1; consumer.renderOrder = 2;
  consumer.material.colorNode = N.uniform(.5).onObjectUpdate(({renderer}) => {
    renderer.copyFramebufferToTexture(texture);
    return .5;
  });
  await f.renderer.init();
  f.renderer.setRenderTarget(target);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(f.events.filter(e => e.copy || e.draw.streams.has(0)).map(e => e.copy ? e.copy[0].origin.z : 'draw'),
    ['draw', 0, 'draw', 'draw', 1, 'draw']);
});

test('native viewport inheritance, DPR and target depth ranges follow the source backend', async t => {
  const f = fixture(t); f.mesh(); f.renderer.setPixelRatio(2);
  f.camera.cameras[0].viewport.set(1.4, 2.4, 20.6, 15.6); f.camera.cameras[1].viewport = undefined;
  f.renderer.setViewport(0, 0, 60, 40, .2, .8);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const target = new T.RenderTarget(100, 70); t.after(() => target.dispose()); f.renderer.setRenderTarget(target);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(viewports(f.device), [[2, 4, 41, 31, .2, .8], [2, 4, 41, 31, .2, .8],
    [1, 2, 20, 15, 0, 1], [1, 2, 20, 15, 0, 1]]);
});

test('queued target depths are captured before scene callbacks, including inherited child viewports', async t => {
  const f = fixture(t); f.mesh(); await f.renderer.init();
  const target = new T.RenderTarget(60, 40); t.after(() => target.dispose());
  f.renderer.setRenderTarget(target);
  f.camera.cameras[1].viewport = undefined;
  target.viewport.minDepth = .25;
  f.scene.onBeforeRender = () => {
    target.viewport.minDepth = 0;
    target.viewport.maxDepth = .75;
  };
  f.renderer.render(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera);
  target.viewport.maxDepth = 1;
  await drain(f.renderer);
  assert.deepEqual(viewports(f.device), [
    [0, 0, 30, 40, .25, 1], [0, 0, 30, 40, .25, 1],
    [0, 0, 30, 40, 0, .75], [0, 0, 30, 40, 0, .75],
  ]);
});

test('preparing a new mesh keeps a changing neighbor’s retired vertex and index buffers', async t => {
  const f = fixture(t), moving = f.mesh('moving');
  moving.frustumCulled = false;
  await f.renderer.renderAsync(f.scene, f.camera);
  const first = arrayDraws(f.device)[0], position = moving.geometry.attributes.position;
  position.setX(0, -.25); position.needsUpdate = true;
  f.mesh('new').renderOrder = 1;
  await f.renderer.renderAsync(f.scene, f.camera);
  const submitted = arrayDraws(f.device), second = submitted[2];
  assert.equal(submitted.length, 6);
  const x = draw => new Float32Array(draw.contents.get(draw.streams.get(0)).buffer)[0];
  assert.deepEqual(submitted.slice(0, 4).map(x), [-.5, -.5, -.25, -.25]);
  assert.equal(first.streams.get(0), second.streams.get(0));
  assert.equal(first.index.buffer, second.index.buffer);
  assert.notEqual(first.streams.get(0), submitted[4].streams.get(0));
});

test('an upload with a new draw range keeps the buffers and renders each captured interval', async t => {
  const f = fixture(t), mesh = f.mesh(), geometry = mesh.geometry;
  mesh.frustumCulled = false;
  geometry.setDrawRange(3, 3);
  await f.renderer.renderAsync(f.scene, f.camera);
  geometry.attributes.position.setX(0, -.25);
  geometry.attributes.position.needsUpdate = true;
  geometry.setDrawRange(0, 6);
  await f.renderer.renderAsync(f.scene, f.camera);
  const submitted = arrayDraws(f.device);
  assert.deepEqual(submitted.map(draw => draw.args.slice(0, 3)), [[3, 1, 3], [3, 1, 3], [6, 1, 0], [6, 1, 0]]);
  const buffer = submitted[0].streams.get(0);
  assert.equal(submitted[2].streams.get(0), buffer);
  assert.equal(submitted[2].index.buffer, submitted[0].index.buffer);
  assert.deepEqual(submitted.map(draw => new Float32Array(draw.contents.get(buffer).buffer)[0]), [-.5, -.5, -.25, -.25]);
});

test('multiple materials sharing a native vertex allocation follow every replacement', async t => {
  const f = fixture(t), first = f.mesh(), second = f.mesh();
  first.frustumCulled = second.frustumCulled = false;
  second.geometry.dispose();
  second.geometry = first.geometry;
  const position = first.geometry.attributes.position;
  for (let i = 0; i < 4; i++) {
    position.setX(0, i);
    position.needsUpdate = true;
    await f.renderer.renderAsync(f.scene, f.camera);
  }
  const submitted = arrayDraws(f.device);
  assert.equal(submitted.length, 16);
  const buffer = submitted[0].streams.get(0);
  assert.equal(new Set(submitted.map(draw => draw.streams.get(0))).size, 1);
  assert.equal(f.device.writes.filter(write => write.buffer === buffer).length, 4);
  assert.deepEqual(submitted.map(draw => new Float32Array(draw.contents.get(buffer).buffer)[0]),
    [0, 1, 2, 3].flatMap(value => Array(4).fill(value)));
});

test('an expanded native pass can grow beyond the initial 256 uniform slots', async t => {
  const f = fixture(t);
  for (let i = 2; i < 8; i++) {
    const child = f.camera.cameras[0].clone();
    child.viewport = new T.Vector4(i, 0, 30, 40);
    f.camera.cameras.push(child);
  }
  const mesh = f.mesh();
  mesh.frustumCulled = false;
  for (let i = 1; i < 33; i++) f.scene.add(mesh.clone());
  await f.renderer.compileAsync(f.scene, f.camera);
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(f.device.passes.length, 1);
  assert.deepEqual(indices(f.device), Array.from({length: 264}, (_, i) => i % 8));
  assert.equal(f.renderer.info.f3d.nativeDrawCalls, 264);
});

test('camera count changes rebuild source array layouts without invalidating queued packets', async t => {
  const f = fixture(t); f.mesh().frustumCulled = false;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.camera.cameras = [f.camera.cameras[1]]; f.renderer.render(f.scene, f.camera);
  f.camera.cameras = []; f.camera.position.z = 4; f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(native(f.device).length, 4); assert.deepEqual(indices(f.device), [0, 1, 0]);
  assert.equal(new Set(native(f.device).map(draw => draw.pipeline)).size, 3);
});

test('source PassNode renders native ArrayCamera children before its sampled output quad', async t => {
  const f = fixture(t); f.mesh(); let updates = 0;
  f.scene.children[0].material.colorNode = N.uniform(.5).onObjectUpdate(frame => { assert.equal(frame.camera, f.camera); updates++; return .5; });
  const pass = N.pass(f.scene, f.camera), pipeline = new T.RenderPipeline(f.renderer, pass.getTextureNode());
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  await f.renderer.init(); pipeline.render(); await drain(f.renderer);
  assert.deepEqual(indices(f.device), [0, 1]); assert.equal(updates, 1);
  assert.equal(native(f.device).length, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native instanced sprites draw each child once with source instance counts', async t => {
  const f = fixture(t), material = new T.SpriteNodeMaterial();
  material.rotationNode = N.float(.25); material.colorNode = N.vec3(.25, .5, .75);
  const sprite = new T.Sprite(material); sprite.count = 2; f.scene.add(sprite); t.after(() => material.dispose());
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(indices(f.device), [0, 1]); assert.deepEqual(native(f.device).map(draw => draw.args[1]), [2, 2]);
});

test('framebuffer copies stay between source draws rather than between their camera views', async t => {
  const f = fixture(t), first = f.mesh('prefix'), second = f.mesh('copy consumer');
  first.renderOrder = 1; second.renderOrder = 2;
  const texture = new T.FramebufferTexture(60, 40); t.after(() => texture.dispose());
  second.material.colorNode = N.uniform(.5).onObjectUpdate(({renderer}) => { renderer.copyFramebufferToTexture(texture); return .5; });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(f.events.filter(event => event.copy || event.draw.streams.has(0)).map(event => event.copy ? 'copy' : 'draw'),
    ['draw', 'draw', 'copy', 'draw', 'draw']);
  assert.deepEqual(indices(f.device), [0, 1, 0, 1]);
});

test('XR, multiview, nested arrays and cold bundle child viewports keep explicit boundaries', async t => {
  for (const kind of ['xr', 'multiview', 'nested', 'bundle']) {
    const f = fixture(t), object = f.mesh(); let updates = 0;
    object.material.colorNode = N.uniform(.5).onObjectUpdate(() => { updates++; return .5; });
    if (kind === 'multiview') f.camera.isMultiViewCamera = true;
    if (kind === 'nested') f.camera.cameras = [new T.ArrayCamera()];
    if (kind === 'bundle') { const group = new T.BundleGroup(); group.add(object); f.scene.add(group); }
    await f.renderer.init(); if (kind === 'xr') f.renderer.xr.isPresenting = true;
    assert.throws(() => f.renderer.render(f.scene, f.camera), error => /CAMERA|UNSUPPORTED/.test(error.code));
    // Bundle viewports are selected after node updates, which may change
    // layers or viewport definitions before the source backend draws.
    assert.equal(updates, kind === 'bundle' ? 1 : 0);
    assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  }
});

for (const observed of [false, true]) test(`native array multisample stores with ${observed ? 'observed' : 'direct'} passes`, async t => {
  const f = fixture(t), target = new T.RenderTarget(60, 40, {samples: 4, stencilBuffer: true});
  t.after(() => target.dispose());
  target.storeMultisampledColorBuffer = target.storeMultisampledDepthBuffer = target.storeMultisampledStencilBuffer = false;
  f.renderer.setRenderTarget(target); f.renderer.autoClear = false;
  f.renderer.setClearDepth(.25); f.renderer.setClearStencil(5);
  f.scene.background = new T.Color(.125, .25, .5); f.mesh();
  const backend = f.renderer.backend, begin = backend.beginRender;
  let calls = 0;
  if (observed) backend.beginRender = function (...args) { calls++; return begin.apply(this, args); };
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const passes = f.device.passes;
  assert.equal(passes.length, observed ? 4 : 1);
  assert.equal(calls, observed ? 4 : 0);
  assert.deepEqual(passes.map(pass => pass.draws.filter(draw => draw.streams.has(0)).length), observed ? [0, 1, 1, 0] : [2]);
  const stores = pass => [pass.desc.colorAttachments[0].storeOp,
    pass.desc.depthStencilAttachment.depthStoreOp, pass.desc.depthStencilAttachment.stencilStoreOp];
  assert.deepEqual(passes.map(stores), observed ? [
    ['store', 'store', 'store'], ['store', 'store', 'store'], ['store', 'store', 'store'],
    ['discard', 'discard', 'discard'],
  ] : [['discard', 'discard', 'discard']]);
  const first = passes[0].desc;
  assert.equal(first.colorAttachments[0].loadOp, 'clear');
  assert.deepEqual(first.colorAttachments[0].clearValue, {r: .125, g: .25, b: .5, a: 1});
  assert.equal(first.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(first.depthStencilAttachment.depthClearValue, .25);
  assert.equal(first.depthStencilAttachment.stencilLoadOp, 'clear');
  assert.equal(first.depthStencilAttachment.stencilClearValue, 5);
  for (const pass of passes.slice(1)) {
    assert.equal(pass.desc.colorAttachments[0].loadOp, 'load');
    assert.equal(pass.desc.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(pass.desc.depthStencilAttachment.stencilLoadOp, 'load');
  }
  assert.ok(first.colorAttachments[0].resolveTarget);
  assert.ok(passes.every(pass => pass.desc.colorAttachments[0].resolveTarget === first.colorAttachments[0].resolveTarget));
  assert.deepEqual(indices(f.device), [0, 1]);
  assert.equal(f.renderer.info.render.drawCalls, 2);
});

test('fully filtered native arrays discard once and default stores add no final pass', async t => {
  const f = fixture(t), target = new T.RenderTarget(60, 40, {samples: 4, stencilBuffer: true});
  t.after(() => target.dispose());
  target.storeMultisampledColorBuffer = false;
  f.renderer.setRenderTarget(target); f.renderer.autoClear = false;
  f.mesh().frustumCulled = false;
  for (const child of f.camera.cameras) child.layers.set(7);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.device.passes.length, 2);
  assert.deepEqual(f.device.passes.map(pass => pass.desc.colorAttachments[0].storeOp), ['store', 'discard']);
  assert.ok(f.device.passes.every(pass => pass.desc.depthStencilAttachment.depthStoreOp === 'store' &&
    pass.desc.depthStencilAttachment.stencilStoreOp === 'store'));
  assert.equal(native(f.device).length, 0);
  target.storeMultisampledColorBuffer = true;
  const before = f.device.passes.length;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const resumed = f.device.passes.slice(before);
  assert.equal(resumed.length, 1, 'default-store empty views retain the existing single clear/load pass');
  assert.equal(resumed[0].desc.colorAttachments[0].loadOp, 'load');
  assert.equal(resumed[0].desc.colorAttachments[0].storeOp, 'store');
  assert.equal(f.renderer.info.render.drawCalls, 0);
});

test('array view retention respects every ordinary source framebuffer-copy discard boundary', async t => {
  const f = fixture(t), target = new T.RenderTarget(60, 40, {samples: 4, stencilBuffer: true});
  t.after(() => target.dispose());
  target.storeMultisampledColorBuffer = target.storeMultisampledDepthBuffer = target.storeMultisampledStencilBuffer = false;
  f.renderer.setRenderTarget(target); f.renderer.autoClear = false;
  const first = f.mesh('prefix'), second = f.mesh('copy consumer');
  first.renderOrder = 1; second.renderOrder = 2;
  const textures = [new T.FramebufferTexture(60, 40), new T.FramebufferTexture(60, 40)];
  t.after(() => { for (const texture of textures) texture.dispose(); });
  second.material.colorNode = N.uniform(.5).onObjectUpdate(({renderer}) => {
    for (const texture of textures) renderer.copyFramebufferToTexture(texture);
    return .5;
  });
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(f.events.filter(event => event.copy || event.draw.streams.has(0)).map(event => event.copy ? 'copy' : 'draw'),
    ['draw', 'draw', 'copy', 'copy', 'draw', 'draw']);
  assert.deepEqual(indices(f.device), [0, 1, 0, 1]);
  assert.equal(f.device.passes.length, 8);
  assert.deepEqual(f.device.passes.map(pass => pass.desc.colorAttachments[0].storeOp),
    ['store', 'store', 'store', 'discard', 'discard', 'store', 'store', 'discard']);
  for (const pass of f.device.passes) {
    assert.equal(pass.desc.depthStencilAttachment.depthStoreOp, pass.desc.colorAttachments[0].storeOp);
    assert.equal(pass.desc.depthStencilAttachment.stencilStoreOp, pass.desc.colorAttachments[0].storeOp);
  }
  assert.ok(f.device.passes.slice(1).every(pass => pass.desc.colorAttachments[0].loadOp === 'load' &&
    pass.desc.depthStencilAttachment.depthLoadOp === 'load' && pass.desc.depthStencilAttachment.stencilLoadOp === 'load'));
  target.storeMultisampledColorBuffer = target.storeMultisampledDepthBuffer = target.storeMultisampledStencilBuffer = true;
  const before = f.device.passes.length;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const resumed = f.device.passes.slice(before);
  assert.equal(resumed.length, 5, 'default-store source copies add no closing passes between views');
  assert.ok(resumed.every(pass => pass.desc.colorAttachments[0].storeOp === 'store' &&
    pass.desc.depthStencilAttachment.depthStoreOp === 'store' && pass.desc.depthStencilAttachment.stencilStoreOp === 'store'));
});

for (const registered of [false, true])
for (const moving of [false, true])
test(`${registered ? 'registered' : 'inherited'} ArrayCamera extensions preserve queued camera and material histories across view counts on ${moving ? 'moving' : 'stationary'} meshes`, async t => {
  const f = fixture(t), setups = [], keys = [];
  class Extension extends T.MeshBasicNodeMaterial {
    setupOutput(builder, output) {
      setups.push(builder.camera.cameras.length);
      return super.setupOutput(builder, N.vec4(output.rgb.mul(N.materialReference('applicationGain', 'float')), output.a));
    }
  }
  class Application extends T.MeshBasicMaterial {
    constructor() { super(); this.type = 'QueuedArrayExtension'; }
  }
  if (registered) f.renderer.library.addMaterial(Extension, 'QueuedArrayExtension');
  const material = new (registered ? Application : Extension)();
  material.applicationGain = .375;
  const key = material.customProgramCacheKey;
  material.customProgramCacheKey = function() { keys.push('key'); return key.call(this) + ':array'; };
  const object = f.mesh('queued extension', material);
  object.frustumCulled = false;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const first = f.renderer._pending[0].camera.cameras.flatMap(child => child.projectionMatrix.elements);
  f.camera.cameras[0].fov = 35; f.camera.cameras[0].updateProjectionMatrix();
  f.camera.cameras[0].position.z = 9; f.camera.cameras[0].updateMatrixWorld();
  f.camera.cameras[0].viewport.set(2, 3, 25, 30); f.camera.cameras[1].layers.set(7);
  if (moving) object.position.x = .125;
  material.applicationGain = .875; f.renderer.render(f.scene, f.camera);
  const second = f.renderer._pending[1].camera.cameras.flatMap(child => child.projectionMatrix.elements);
  const replacement = new T.ArrayCamera(f.camera.cameras.map(child => child.clone()));
  replacement.cameras[0].layers.set(7); replacement.cameras[1].layers.set(0);
  replacement.cameras[1].fov = 25; replacement.cameras[1].updateProjectionMatrix();
  replacement.cameras[1].viewport = new T.Vector4(9, 8, 19, 18);
  if (moving) object.position.x = .25;
  material.applicationGain = .625; f.renderer.render(f.scene, replacement);
  assert.deepEqual(setups, [2], 'same-count camera identity switches reuse source construction');
  assert.equal(keys.length, 1);
  replacement.cameras = [replacement.cameras[1]];
  material.applicationGain = .5; f.renderer.render(f.scene, replacement);
  const single = f.renderer._pending[3].camera.cameras.flatMap(child => child.projectionMatrix.elements);
  replacement.cameras = []; replacement.position.z = 4;
  material.applicationGain = .25; f.renderer.render(f.scene, replacement);
  assert.deepEqual(setups, [2, 1, 0]);
  for (const child of f.camera.cameras) { child.projectionMatrix.elements.fill(99); child.viewport.set(0, 0, 0, 0); }
  material.applicationGain = 0; material.dispose();
  await drain(f.renderer);
  const submitted = native(f.device), views = arrayDraws(f.device);
  assert.equal(submitted.length, 6); assert.deepEqual(indices(f.device), [0, 1, 0, 1, 0]);
  assert.equal(new Set(submitted.map(draw => draw.pipeline)).size, 3);
  assert.deepEqual(views.map(draw => [...block(draw, 'cameraProjectionMatrices')]),
    [first, first, second, second, single].map(value => [...new Float32Array(value)]));
  assert.deepEqual(viewports(f.device).slice(0, 5),
    [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1], [2, 3, 25, 30, 0, 1],
      [9, 8, 19, 18, 0, 1], [9, 8, 19, 18, 0, 1]]);
  // A new camera with the same view count updates the shared projection
  // matrices. The object group sees custom fields on a full refresh only.
  const gains = moving ? [.375, .375, .875, .625, .5, .25] : [.375, .375, .375, .375, .5, .25];
  for (const [index, gain] of gains.entries())
    assert.ok([...block(submitted[index], 'object')].includes(gain), 'submitted custom material bytes retain their accepted value');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const registered of [false, true])
test(`${registered ? 'registered' : 'inherited'} ArrayCamera extensions retain source side order and parent node callbacks`, async t => {
  const f = fixture(t), counts = {frame: 0, render: 0, object: 0, after: 0, beforeHook: 0, afterHook: 0}, cameras = [];
  class Extension extends T.MeshBasicNodeMaterial {
    setupOutput(builder, output) {
      return super.setupOutput(builder, N.vec4(output.rgb.mul(this.applicationColor), output.a));
    }
  }
  class Application extends T.MeshBasicMaterial {
    constructor() { super(); this.type = 'SideArrayExtension'; }
  }
  if (registered) f.renderer.library.addMaterial(Extension, 'SideArrayExtension');
  const material = new (registered ? Application : Extension)();
  Object.assign(material, {transparent: true, opacity: .5, side: T.DoubleSide, forceSinglePass: false});
  const value = N.uniform(.25).onObjectUpdate(frame => { cameras.push(frame.camera); counts.object++; return .25; });
  value.updateAfterType = 'object'; value.updateAfter = frame => { cameras.push(frame.camera); counts.after++; };
  material.applicationColor = N.vec3(value,
    N.uniform(.5).onFrameUpdate(() => { counts.frame++; return .5; }),
    N.uniform(.75).onRenderUpdate(() => { counts.render++; return .75; }));
  const object = f.mesh('transparent extension', material);
  object.onBeforeRender = (_r, _s, camera) => { cameras.push(camera); counts.beforeHook++; };
  object.onAfterRender = (_r, _s, camera) => { cameras.push(camera); counts.afterHook++; };
  const reference = object.clone(); reference.onBeforeRender = reference.onAfterRender = T.Object3D.prototype.onBeforeRender;
  const expected = sourceOrder(reference, f.scene, f.camera);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(indices(f.device), expected.map(item => item.index));
  assert.deepEqual(native(f.device).map(draw => draw.pipeline.primitive.frontFace), expected.map(item => item.side === T.BackSide ? 'cw' : 'ccw'));
  assert.deepEqual(viewports(f.device), expected.map(item => item.viewport));
  assert.deepEqual(counts, {frame: 1, render: 1, object: 2, after: 2, beforeHook: 1, afterHook: 1});
  assert.ok(cameras.every(camera => camera === f.camera));
  assert.equal(f.renderer.info.render.drawCalls, 4); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('internal isPostProcessingRenderTarget scales ArrayCamera child viewports by pixelRatio', async t => {
  const f = fixture(t); f.mesh(); f.renderer.setPixelRatio(2);
  f.camera.cameras[0].viewport.set(4, 6, 30, 20);
  f.camera.cameras[1].viewport.set(40, 10, 20, 15);
  await f.renderer.init();
  const ppTarget = new T.RenderTarget(160, 120);
  ppTarget.isPostProcessingRenderTarget = true;
  t.after(() => ppTarget.dispose());
  f.renderer.setRenderTarget(ppTarget);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(viewports(f.device), [[8, 12, 60, 40, 0, 1], [80, 20, 40, 30, 0, 1]]);
});
