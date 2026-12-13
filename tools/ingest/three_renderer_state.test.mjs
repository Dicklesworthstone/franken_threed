/** Pinned public renderer state behavior on the owned WebGPU route. The
 * recording device verifies accepted work and captured bytes, not GPU pixels. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass, createWebGLRendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const Renderer = createWebGPURendererClass(T);
function fixture(t, options = {}) {
  const device = geometryDevice(), configurations = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = descriptor => ({...descriptor});
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configuration = value; configurations.push(value); }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [32, 32], format: configuration.format, usage: 16}),
  })};
  const renderer = new Renderer({canvas, device, ...options});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  t.after(() => renderer.dispose());
  return {renderer, device, canvas, configurations};
}
const deferred = () => {
  let resolve;
  const promise = new Promise(yes => { resolve = yes; });
  return {promise, resolve};
};

test('construction retains the r186 XR cameras and the next seeded application object', () => {
  const random = Math.random;
  function build(RendererClass) {
    let seed = 12345;
    Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
    try {
      const {xr} = new RendererClass({canvas: {width: 32, height: 32, style: {}}, antialias: true});
      const scene = new T.Scene();
      const material = new T.MeshToonNodeMaterial({color: new T.Color(Math.random() * 0xffffff)});
      return {xr, scene, material};
    } finally { Math.random = random; }
  }
  const source = build(T.WebGPURenderer), candidate = build(Renderer);
  assert.equal(candidate.scene.uuid, source.scene.uuid);
  assert.equal(candidate.material.color.getHex(), source.material.color.getHex());
  const xr = candidate.xr;
  assert.equal(xr.cameraAutoUpdate, source.xr.cameraAutoUpdate);
  assert.equal(xr.getCamera(), xr.getCamera());
  assert.ok(xr.getCamera() instanceof T.ArrayCamera);
  assert.equal(xr.getCamera().uuid, source.xr.getCamera().uuid);
  assert.equal(xr.getCamera().cameras.length, source.xr.getCamera().cameras.length);
  assert.deepEqual(xr._cameras.map(c => [c.uuid, c.viewport.toArray(), c.matrixWorldAutoUpdate]),
    source.xr._cameras.map(c => [c.uuid, c.viewport.toArray(), c.matrixWorldAutoUpdate]));
});

test('native resetState preserves the source initialization error and synchronous backend hook', async t => {
  const {renderer, device, canvas} = fixture(t);
  const source = new T.WebGPURenderer({canvas, device});
  let sourceError;
  try { source.resetState(); } catch (error) { sourceError = error; }
  assert.ok(sourceError instanceof Error);
  assert.throws(() => renderer.resetState(), {name: sourceError.name, message: sourceError.message});
  assert.equal(renderer.initialized, false);
  assert.equal(device.submissions.length, 0);
  await renderer.init();
  assert.equal(renderer.resetState(), undefined);
  assert.equal(device.submissions.length, 0);

  // Both source and native backends expose the reset hook. Calling it retains
  // its receiver, synchronous exceptions and the public method's void result.
  for (const method of [T.Renderer.prototype.resetState, renderer.resetState]) {
    const calls = [], backend = {resetState(...args) { calls.push([this, args]); return 17; }};
    const receiver = {_initialized: true, backend};
    assert.equal(method.call(receiver, 'unused'), undefined);
    assert.deepEqual(calls, [[backend, []]]);
    const error = new Error('backend reset hook failed');
    backend.resetState = () => { throw error; };
    assert.throws(() => method.call(receiver), thrown => thrown === error);
  }
});

test('deprecated color buffer getter shares source warn-once behavior and live getter overrides', t => {
  const {renderer, canvas, device} = fixture(t, {outputBufferType: T.FloatType});
  const source = new T.WebGPURenderer({canvas, device, outputBufferType: T.FloatType});
  const warnings = [], warn = console.warn;
  console.warn = (...args) => warnings.push(args);
  try {
    assert.equal(source.getColorBufferType(), T.FloatType);
    assert.equal(renderer.getColorBufferType(), T.FloatType);
    assert.equal(renderer.getColorBufferType(), source.getColorBufferType());
    assert.equal(warnings.length, 1, 'both routes use the same retained source warning identity');
    assert.match(warnings[0].join(' '), /\.getColorBufferType\(\).*\.getOutputBufferType\(\)/);

    for (const instance of [source, renderer]) {
      let calls = 0;
      instance.getOutputBufferType = function (...args) {
        assert.equal(this, instance); assert.deepEqual(args, []); calls++; return T.UnsignedByteType;
      };
      assert.equal(instance.getColorBufferType('unused'), T.UnsignedByteType);
      assert.equal(calls, 1);
      const error = new Error('output getter failed');
      instance.getOutputBufferType = () => { throw error; };
      assert.throws(() => instance.getColorBufferType(), thrown => thrown === error);
    }
    assert.equal(warnings.length, 1);
  } finally { console.warn = warn; }
});

test('native resetState preserves queued draws, captured uniforms, public state and warm pipelines', {timeout: 15000}, async t => {
  const f = fixture(t), {renderer, device} = f;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 20);
  camera.position.z = 4;
  const material = new T.MeshBasicNodeMaterial();
  material.colorNode = T.TSL.uniform(new T.Color(.125, .25, .75)).setName('resetStateColor');
  const mesh = new T.Mesh(new T.PlaneGeometry(), material); mesh.frustumCulled = false; scene.add(mesh);
  const target = new T.RenderTarget(32, 32);
  t.after(() => { target.dispose(); material.dispose(); mesh.geometry.dispose(); });
  await renderer.init();
  renderer.setRenderTarget(target);
  renderer.setClearColor(0x123456, .5); renderer.setClearDepth(.75); renderer.setClearStencil(3);
  renderer.setViewport(1, 2, 20, 21); renderer.setScissor(3, 4, 10, 11); renderer.setScissorTest(true);
  const gate = deferred(), requested = deferred(), create = device.createRenderPipelineAsync;
  device.createRenderPipelineAsync = descriptor => { requested.resolve(); return gate.promise.then(() => create(descriptor)); };
  t.after(() => gate.resolve());
  renderer.render(scene, camera);
  await requested.promise;
  material.colorNode.value.setRGB(.75, .25, .125);
  renderer.render(scene, camera);
  const before = {pending: [...renderer._pending], drain: renderer._drain, preparing: renderer._preparing,
    captureBytes: renderer._nodeCaptureBytes, calls: renderer.info.calls, configurations: f.configurations.length};
  assert.equal(device.submissions.length, 0);
  assert.equal(renderer.resetState(), undefined);
  assert.deepEqual(renderer._pending, before.pending);
  assert.equal(renderer._drain, before.drain); assert.equal(renderer._preparing, before.preparing);
  assert.equal(renderer._nodeCaptureBytes, before.captureBytes); assert.equal(renderer.info.calls, before.calls);
  assert.equal(renderer.getRenderTarget(), target);
  assert.equal(renderer.getClearColor(new T.Color()).getHex(), 0x123456);
  assert.equal(renderer.getClearAlpha(), .5); assert.equal(renderer.getClearDepth(), .75); assert.equal(renderer.getClearStencil(), 3);
  assert.deepEqual(renderer.getViewport(new T.Vector4()).toArray(), [1, 2, 20, 21]);
  assert.deepEqual(renderer.getScissor(new T.Vector4()).toArray(), [3, 4, 10, 11]);
  assert.equal(renderer.getScissorTest(), true);
  assert.equal(f.configurations.length, before.configurations);
  gate.resolve();
  await renderer.waitForGPU();
  const draws = () => device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
  assert.equal(draws().length, 2);
  const containsColor = (draw, color) => [...draw.contents.values()].some(bytes => {
    const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    return values.some((value, i) => value === color[0] && values[i + 1] === color[1] && values[i + 2] === color[2]);
  });
  assert.ok(containsColor(draws()[0], [.125, .25, .75]), 'first accepted draw retains its original uniform');
  assert.ok(containsColor(draws()[1], [.75, .25, .125]), 'second accepted draw retains its changed uniform');
  const programs = device.pipelines.length, pipeline = draws()[1].pipeline;
  renderer.resetState(); renderer.render(scene, camera); await renderer.waitForGPU();
  assert.equal(draws().length, 3); assert.equal(draws()[2].pipeline, pipeline);
  assert.equal(device.pipelines.length, programs, 'native reset does not invalidate warm pipelines');
  assert.equal(renderer.info.f3d.route, 'general-webgpu');
});

test('WebGL-authored native rendering does not inherit a fake GL state reset', t => {
  const {canvas, device} = fixture(t);
  const WebGLRenderer = createWebGLRendererClass(T), renderer = new WebGLRenderer({canvas, device});
  t.after(() => renderer.dispose());
  assert.throws(() => renderer.resetState(), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(renderer.initialized, false); assert.equal(device.submissions.length, 0);
});
