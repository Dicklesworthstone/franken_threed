/** Native depth conventions through actual source cameras, WGSL and commands. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import WebGPUPipelineUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUPipelineUtils.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {createThreeSceneRaster, threeSceneRasterKey} from './three_scene_raster.mjs';
import {captureThreeCamera, captureThreeArrayCamera, updateThreeCameraProjection} from './three_pass_snapshot.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {threeBackgroundFrame} from './three_background.mjs';

const Renderer = createWebGPURendererClass(T);
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
function fixture(t, parameters) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
    width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  let configured;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({configure(value) { configured = value; },
    unconfigure() {}, getCurrentTexture() { return device.createTexture({size: [64, 64], format: configured.format, usage: 16}); }})};
  const renderer = new Renderer({canvas, device, ...parameters});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  t.after(() => renderer.dispose());
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(45, 1, .125, 1024);
  camera.position.z = 3;
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({color: 0x6699cc})); scene.add(mesh);
  t.after(() => { mesh.geometry.dispose(); mesh.material.dispose(); });
  return {renderer, device, scene, camera, mesh};
}
const nativeDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');

test('projection transitions and captured camera views match pinned Renderer._updateCamera', () => {
  for (const reversedDepthBuffer of [false, true]) for (const kind of ['perspective', 'orthographic', 'array']) {
    const make = () => kind === 'orthographic' ? new T.OrthographicCamera(-2, 2, 1, -1, .25, 4096)
      : kind === 'array' ? new T.ArrayCamera([new T.PerspectiveCamera(39, 2, .125, 1024),
        new T.OrthographicCamera(-2, 2, 1, -1, .25, 4096)]) : new T.PerspectiveCamera(39, 2, .125, 1024);
    const actual = make(), expected = make();
    const context = {reversedDepthBuffer, coordinateSystem: T.WebGPUCoordinateSystem, xr: {isPresenting: false}};
    updateThreeCameraProjection(T, context, actual);
    T.Renderer.prototype._updateCamera.call(context, expected, false);
    const views = camera => [camera, ...(camera.cameras ?? [])];
    const state = camera => views(camera).map(value => ({reversed: value.reversedDepth,
      coordinateSystem: value.coordinateSystem, projection: value.projectionMatrix.toArray(), inverse: value.projectionMatrixInverse.toArray()}));
    assert.deepEqual(state(actual), state(expected), `${kind}: reversed=${reversedDepthBuffer}`);
    const copy = kind === 'array' ? captureThreeArrayCamera(T, actual) : captureThreeCamera(T, actual);
    assert.deepEqual(state(copy), state(actual));
    actual.near = 10; actual.far = 20; actual.updateProjectionMatrix();
    assert.deepEqual(state(copy), state(expected), 'accepted projection must survive later source edits');
    context.reversedDepthBuffer = false;
    updateThreeCameraProjection(T, context, actual);
    assert.equal(actual.reversedDepth, reversedDepthBuffer, 'source reversal persists after disabling the renderer flag');
  }
});

test('native raster sharing preserves each material selection and queued values', t => {
  const a = new T.MeshToonNodeMaterial(), b = new T.MeshBasicMaterial();
  t.after(() => { a.dispose(); b.dispose(); });
  const raster = createThreeSceneRaster(T, {fail(code, message) { throw Error(`${code}: ${message}`); }}).program;
  const solid = raster(a), initial = JSON.stringify(solid);
  assert.equal(threeSceneRasterKey(solid), initial);
  assert.equal(raster(b), solid);
  assert.ok(Object.isFrozen(solid));
  for (const [key, value] of Object.entries({side: T.BackSide, depthWrite: false, colorWrite: false,
    depthTest: false, depthFunc: T.GreaterDepth, alphaToCoverage: true, polygonOffset: true, premultipliedAlpha: true})) {
    const old = b[key]; b[key] = value;
    assert.notDeepEqual(raster(b), solid, key);
    b[key] = old;
    assert.deepEqual(raster(b), solid, key);
  }
  a.transparent = true; b.transparent = true;
  const alpha = raster(a);
  assert.equal(raster(b), alpha);
  assert.ok(Object.isFrozen(alpha.blend.color) && Object.isFrozen(alpha.blend.alpha));
  a.blending = b.blending = T.AdditiveBlending;
  const additive = raster(a);
  assert.equal(raster(b), additive);
  assert.equal(additive.blend.color.dstFactor, 'one');
  assert.equal(alpha.blend.color.dstFactor, 'one-minus-src-alpha');
  assert.ok(Object.isFrozen(additive.blend.color) && Object.isFrozen(additive.blend.alpha));
  assert.equal(threeSceneRasterKey(additive), JSON.stringify(additive));
  b.blending = T.NormalBlending;
  assert.equal(raster(b), alpha);
  b.blending = T.CustomBlending; b.blendSrc = T.ConstantColorFactor;
  b.blendColor.setRGB(1, 0, 0);
  const custom = raster(b);
  b.blendColor.setRGB(0, 0, 1);
  assert.deepEqual(raster(b).blendConstant, [0, 0, 1, 0]);
  assert.deepEqual(custom.blendConstant, [1, 0, 0, 0]);
  assert.notEqual(threeSceneRasterKey(custom), threeSceneRasterKey(raster(b)));
  assert.equal(JSON.stringify(solid), initial);
});

test('repeated native preparation keeps queued depth selections through disposal and reuse', async t => {
  const {renderer, scene, camera, mesh, device} = fixture(t, {reversedDepthBuffer: true});
  await renderer.init();
  const material = mesh.material;
  for (const func of [T.LessEqualDepth, T.LessEqualDepth, T.GreaterDepth, T.LessEqualDepth]) {
    material.depthFunc = func;
    renderer.render(scene, camera);
  }
  await drain(renderer);
  material.dispose();
  renderer.render(scene, camera);
  material.depthWrite = false;
  renderer.render(scene, camera);
  await drain(renderer);
  const depth = nativeDraws(device).map(({pipeline}) => pipeline.depthStencil);
  assert.deepEqual(depth.map(state => state.depthCompare),
    ['greater-equal', 'greater-equal', 'less', 'greater-equal', 'greater-equal', 'greater-equal']);
  assert.deepEqual(depth.map(state => state.depthWriteEnabled), [true, true, true, true, true, false]);
});

test('all native depth comparisons retain the pinned reversed mapping and disabled-depth behavior', () => {
  const material = new T.MeshBasicMaterial(), raster = createThreeSceneRaster(T, {fail(code, message) { throw Error(`${code}: ${message}`); }}).program;
  for (const reversedDepthBuffer of [false, true]) {
    const reference = new WebGPUPipelineUtils({parameters: {reversedDepthBuffer}});
    for (const depthTest of [false, true]) for (let depthFunc = 0; depthFunc < 8; depthFunc++) {
      material.depthTest = depthTest; material.depthFunc = depthFunc;
      assert.equal(raster(material, {reversedDepthBuffer}).depthCompare, reference._getDepthCompare(material));
    }
  }
  material.dispose();
});

for (const logarithmicDepthBuffer of [false, true]) for (const reversedDepthBuffer of [false, true]) {
  if (!logarithmicDepthBuffer && !reversedDepthBuffer) continue;
  test(`native meshes execute source depth mode log=${logarithmicDepthBuffer}, reversed=${reversedDepthBuffer}`, async t => {
    const f = fixture(t, {logarithmicDepthBuffer, reversedDepthBuffer}), r = f.renderer;
    await r.init();
    r.render(f.scene, f.camera);
    r.setClearDepth(.25); f.camera.near = .5; f.camera.far = 8192; f.camera.updateProjectionMatrix();
    r.render(f.scene, f.camera);
    r.setClearDepth(.875); await drain(r);
    const draws = nativeDraws(f.device);
    assert.equal(draws.length, 2);
    assert.ok(draws.every(draw => draw.pipeline.depthStencil.depthCompare === (reversedDepthBuffer ? 'greater-equal' : 'less-equal')));
    const fragment = draws[0].pipeline.fragment.module.code;
    assert.equal(/@builtin\(\s*frag_depth\s*\)/.test(fragment), logarithmicDepthBuffer);
    assert.equal(f.camera.reversedDepth, reversedDepthBuffer);
    assert.equal(f.camera.coordinateSystem, T.WebGPUCoordinateSystem);
    assert.deepEqual(f.device.passes.filter(pass => pass.draws.length).map(pass => pass.desc.depthStencilAttachment.depthClearValue),
      reversedDepthBuffer ? [0, .75] : [1, .25]);
    assert.equal(r.getClearDepth(), T.Renderer.prototype.getClearDepth.call(r));
    assert.equal(r._nodeCaptureBytes, 0);
    assert.equal(r._pending.length, 0);
  });
}

test('extreme perspective keeps the source projection across split views without enabling fragment depth', async t => {
  const {renderer, device, scene, camera, mesh} = fixture(t);
  const phong = new T.MeshPhongMaterial();
  t.after(() => phong.dispose());
  const companion = new T.Mesh(mesh.geometry, phong);
  scene.add(companion, new T.DirectionalLight());
  await renderer.init();
  camera.near = 1e-6; camera.far = 1e27;
  camera.setViewOffset(128, 64, 0, 0, 64, 64);
  renderer.render(scene, camera);
  assert.equal(Math.fround(camera.projectionMatrix.elements[10]), -1);
  camera.near = .1; camera.far = 100;
  camera.setViewOffset(128, 64, 64, 0, 64, 64);
  renderer.render(scene, camera); await drain(renderer);
  const draws = nativeDraws(device);
  assert.equal(draws.length, 4);
  for (const {pipeline} of draws) {
    assert.equal(pipeline.depthStencil.depthCompare, 'less-equal');
    assert.doesNotMatch(pipeline.fragment.module.code, /@builtin\(\s*frag_depth\s*\)/);
  }
});

test('a later extreme perspective does not reseed shared fixed geometry from unrequested CPU edits', async t => {
  const {renderer, device, scene, camera, mesh} = fixture(t);
  await renderer.init();
  renderer.render(scene, camera); await drain(renderer);
  const position = mesh.geometry.attributes.position, old = position.getX(0);
  position.setX(0, .375);
  const other = new T.Scene();
  other.add(new T.Mesh(mesh.geometry, mesh.material));
  camera.near = 1e-6; camera.far = 1e27; camera.updateProjectionMatrix();
  renderer.render(other, camera); await drain(renderer);
  renderer.render(scene, camera); await drain(renderer);
  position.needsUpdate = true;
  renderer.render(other, camera); await drain(renderer);
  const x = draw => new DataView(draw.contents.get(draw.streams.get(0)).buffer).getFloat32(0, true);
  assert.deepEqual(nativeDraws(device).map(x), [old, old, .375]);
});

test('logarithmic orthographic draws use source fragment depth and respect material depthNode overrides', async t => {
  const f = fixture(t, {logarithmicDepthBuffer: true});
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .25, 100); camera.position.z = 3;
  await f.renderer.init(); f.renderer.render(f.scene, camera); await drain(f.renderer);
  const first = nativeDraws(f.device)[0].pipeline.fragment.module.code;
  assert.match(first, /@builtin\(\s*frag_depth\s*\)/);
  assert.doesNotMatch(first, /log2\(/);
  const material = new T.MeshBasicNodeMaterial(); material.depthNode = T.TSL.float(.375); f.mesh.material = material;
  t.after(() => material.dispose());
  f.renderer.render(f.scene, camera); await drain(f.renderer);
  const second = nativeDraws(f.device).at(-1).pipeline.fragment.module.code;
  assert.match(second, /frag_depth/); assert.match(second, /0\.375/);
});

test('native ArrayCamera views preserve reversed projections, culling and depth comparisons', async t => {
  const f = fixture(t, {reversedDepthBuffer: true}), a = f.camera;
  a.viewport = new T.Vector4(0, 0, 32, 64);
  const b = new T.PerspectiveCamera(45, .5, .25, 2048); b.position.z = 3; b.viewport = new T.Vector4(32, 0, 32, 64);
  a.updateMatrixWorld(); b.updateMatrixWorld();
  const camera = new T.ArrayCamera([a, b]);
  await f.renderer.init(); f.renderer.render(f.scene, camera); await drain(f.renderer);
  assert.ok([camera, a, b].every(value => value.reversedDepth && value.coordinateSystem === T.WebGPUCoordinateSystem));
  const draws = nativeDraws(f.device); assert.equal(draws.length, 2);
  assert.ok(draws.every(draw => draw.pipeline.depthStencil.depthCompare === 'greater-equal'));
  assert.ok(draws.every(draw => draw.pipeline.vertex.module.code.includes('cameraProjectionMatrices')));
  assert.equal(f.device.passes[0].desc.depthStencilAttachment.depthClearValue, 0);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('source scene passes sample reversed depth through the native output graph', async t => {
  const f = fixture(t, {reversedDepthBuffer: true});
  const pass = T.TSL.pass(f.scene, f.camera), pipeline = new T.RenderPipeline(f.renderer, pass.getLinearDepthNode());
  await f.renderer.init(); pipeline.render(); await drain(f.renderer);
  assert.equal(f.camera.reversedDepth, true);
  assert.ok(nativeDraws(f.device).length >= 2);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  pipeline.dispose(); pass.dispose();
});

test('reversed projection retains normalized panorama rays and renders an existing directional background', async t => {
  const f = fixture(t, {reversedDepthBuffer: true});
  const pixels = new Float32Array(8 * 4 * 4).fill(.25);
  for (let i = 3; i < pixels.length; i += 4) pixels[i] = 1;
  const panorama = new T.DataTexture(pixels, 8, 4, T.RGBAFormat, T.FloatType);
  panorama.mapping = T.EquirectangularReflectionMapping; panorama.needsUpdate = true;
  f.scene.background = panorama; f.scene.backgroundRotation.set(.25, -.5, .375);
  t.after(() => panorama.dispose());
  f.camera.rotation.set(.125, .25, 0); f.camera.updateMatrixWorld();
  const ordinary = threeBackgroundFrame(f.scene, f.camera, T);
  updateThreeCameraProjection(T, f.renderer, f.camera);
  const reversed = threeBackgroundFrame(f.scene, f.camera, T);
  const ray = (frame, x, y) => new T.Vector4(x, y, .5, 1)
    .applyMatrix4(new T.Matrix4().fromArray(frame.directionFromClip));
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) {
    const a = ray(ordinary, x, y), b = ray(reversed, x, y);
    const av = new T.Vector3(a.x, a.y, a.z).normalize(), bv = new T.Vector3(b.x, b.y, b.z).normalize();
    assert.ok(av.distanceTo(bv) < 1e-12);
  }
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 1);
  assert.ok(f.device.snapshots.flat().length > 1, 'the directional background has its own draw');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});
