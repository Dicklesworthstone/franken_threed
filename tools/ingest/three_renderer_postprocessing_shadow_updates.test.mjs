/** Manual shadow updates through the production captured-pass path.
 * Public effects use the unchanged pinned WebGLShadowMap as their oracle;
 * the recording GPU checks accepted draws and retained receiver matrices. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {WebGLShadowMap} from '../../upstream/three.js/src/renderers/webgl/WebGLShadowMap.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {renderThreePassScene} from './three_pass_state.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function sceneState(Light) {
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30);
  camera.position.z = 5;
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshPhongMaterial());
  mesh.castShadow = mesh.receiveShadow = true;
  const light = new Light(); light.castShadow = true;
  light.position.set(1, 2, 4); light.shadow.mapSize.set(16, 16);
  scene.add(mesh, light, new T.AmbientLight(0xffffff, .2));
  if (light.target) scene.add(light.target);
  return {scene, camera, mesh, light};
}
async function fixture(t, Light = T.DirectionalLight, type = T.BasicShadowMap) {
  const device = geometryDevice(); device.features = new Set(['float32-filterable']);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', sampleCount: 1, mipLevelCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => {};
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [32, 32], format: configuration.format, usage: 16})})};
  const Renderer = createWebGLRendererClass(T, {maxDraws: 64, maxBindings: 64, maxPendingRenders: 128});
  const renderer = new Renderer({canvas, device}); await renderer.init();
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = type;
  const target = new T.WebGLRenderTarget(32, 32, {type: T.HalfFloatType}); renderer.setRenderTarget(target);
  const reference = sceneState(Light); reference.draws = [];
  const shadowOwner = new WebGLShadowMap({
    getRenderTarget: () => null, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0,
    setRenderTarget() {}, clear() {}, properties: {get: () => ({})},
    state: {setBlending() {}, setScissorTest() {}, viewport() {}, buffers: {
      color: {setClear() {}}, depth: {getReversed: () => renderer.reversedDepthBuffer === true, setTest() {}}}},
    renderBufferDirect(camera, _scene, _geometry, material, object) {
      if (material.isMeshDepthMaterial || material.isMeshDistanceMaterial)
        reference.draws.push(new T.Matrix4().multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld).elements.map(Math.fround));
    },
  }, {update: object => object.geometry}, {maxTextureSize: 8192});
  shadowOwner.enabled = true; shadowOwner.type = type;
  reference.renderer = {shadowMap: shadowOwner};
  const f = {...sceneState(Light), renderer, device, target, reference};
  t.after(async () => {
    renderer.dispose(); await renderer._disposePromise; target.dispose();
    for (const state of [f, reference]) { state.mesh.geometry.dispose(); state.mesh.material.dispose(); state.light.shadow.dispose(); }
  });
  return f;
}
const drain = renderer => renderer.waitForGPU();
const shadowDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 0);
const colorDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 1 &&
  /directionalShadowMatrix|spotLightMatrix|pointShadowMatrix/.test(draw.pipeline.vertex.module.code));
function stateOf(f) {
  const shadow = f.light.shadow, camera = shadow.camera;
  return {global: f.renderer.shadowMap.needsUpdate, light: shadow.needsUpdate,
    matrix: shadow.matrix.elements.slice(), size: shadow.mapSize.toArray(),
    position: camera.position.toArray(), quaternion: camera.quaternion.toArray(), up: camera.up.toArray(),
    world: camera.matrixWorld.elements.slice(), inverse: camera.matrixWorldInverse.elements.slice(),
    projection: camera.projectionMatrix.elements.slice(), reversed: camera.reversedDepth};
}
function accept(f, mutate = () => {}) {
  mutate(f); mutate(f.reference);
  const source = f.reference; source.scene.updateMatrixWorld(); source.camera.updateMatrixWorld();
  source.renderer.shadowMap.render([source.light], source.scene, source.camera);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  assert.deepEqual(stateOf(f), stateOf(source), 'accepted source-visible camera and update effects');
  return f.light.shadow.matrix.elements.map(Math.fround);
}
function containsMatrix(draw, matrix) {
  const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
  const bytes = draw.contents.get(resource.buffer), offset = bytes.byteOffset + (resource.offset ?? 0) + (offsets[0] ?? 0);
  const values = new Float32Array(bytes.buffer, offset, resource.size / 4);
  return values.some((_, index) => matrix.every((value, component) => values[index + component] === value));
}

for (const scope of ['renderer', 'light'])
test(`queued ${scope} manual shadows consume one-shot updates and retain frozen receiver matrices`, async t => {
  const f = await fixture(t), controls = state => scope === 'renderer' ? state.renderer.shadowMap : state.light.shadow;
  const first = accept(f, state => { controls(state).autoUpdate = false; controls(state).needsUpdate = true; });
  assert.equal(controls(f).needsUpdate, false, 'consume the request before a subsequent synchronous pass call');
  const frozen = accept(f, state => state.light.position.x = -2);
  assert.deepEqual(frozen, first);
  const second = accept(f, state => controls(state).needsUpdate = true);
  assert.notDeepEqual(second, first);
  accept(f, state => state.light.position.x = 100);
  await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 2); assert.equal(f.reference.draws.length, 2);
  const colors = colorDraws(f.device); assert.equal(colors.length, 4);
  colors.forEach((draw, index) => assert.ok(containsMatrix(draw, index < 2 ? first : second), `receiver matrix for frame ${index}`));
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('global and per-light frozen gates preserve independently pending update requests', async t => {
  const f = await fixture(t);
  accept(f, state => { state.renderer.shadowMap.autoUpdate = false; state.light.shadow.autoUpdate = false; });
  accept(f, state => state.renderer.shadowMap.needsUpdate = true);
  assert.equal(f.renderer.shadowMap.needsUpdate, false); assert.equal(f.light.shadow.map, null);
  accept(f, state => state.light.shadow.needsUpdate = true);
  assert.equal(f.light.shadow.needsUpdate, true, 'the global frozen gate leaves a light request pending');
  accept(f, state => state.renderer.shadowMap.needsUpdate = true);
  await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 1); assert.equal(f.reference.draws.length, 1);
  assert.equal(f.light.shadow.needsUpdate, false); assert.equal(f.renderer.shadowMap.needsUpdate, false);
});

for (const scope of ['renderer', 'light']) for (const requested of [1, undefined])
test(`manual ${scope} shadows use the source strict-false update gate for ${requested}`, async t => {
  const f = await fixture(t), controls = state => scope === 'renderer' ? state.renderer.shadowMap : state.light.shadow;
  accept(f, state => { controls(state).autoUpdate = false; controls(state).needsUpdate = requested; });
  assert.equal(controls(f).needsUpdate, false);
  await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 1); assert.equal(f.reference.draws.length, 1);
  accept(f); await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 1); assert.equal(f.reference.draws.length, 1);
});

for (const scope of ['renderer', 'light'])
test(`frozen ${scope} off-camera shadow-only geometry keeps pending upload ranges until an update is requested`, async t => {
  const f = await fixture(t), geometry = new T.PlaneGeometry(), material = new T.MeshBasicMaterial();
  const caster = new T.Mesh(geometry, material); caster.position.x = 4; caster.castShadow = true; f.scene.add(caster);
  t.after(() => { geometry.dispose(); material.dispose(); });
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  const controls = scope === 'renderer' ? f.renderer.shadowMap : f.light.shadow;
  controls.autoUpdate = false;
  const position = geometry.attributes.position; position.array[0] += .25; position.addUpdateRange(0, 1); position.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(position.updateRanges, [{start: 0, count: 1}], 'a frozen shadow must not acknowledge this upload');
  controls.needsUpdate = true; renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(position.updateRanges, []); assert.equal(shadowDraws(f.device).length, 4);
});

for (const exclusion of ['hidden ancestor', 'light layer', 'automatic LOD'])
test(`an updating light excluded by ${exclusion} cannot consume frozen off-camera caster uploads`, async t => {
  const f = await fixture(t), geometry = new T.PlaneGeometry(), material = new T.MeshBasicMaterial();
  const caster = new T.Mesh(geometry, material); caster.position.x = 4; caster.castShadow = true; f.scene.add(caster);
  t.after(() => { geometry.dispose(); material.dispose(); });
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  f.light.shadow.autoUpdate = false;
  const excluded = new T.DirectionalLight(); excluded.castShadow = true;
  t.after(() => excluded.shadow.dispose());
  if (exclusion === 'hidden ancestor') {
    const parent = new T.Group(); parent.visible = false; parent.add(excluded); f.scene.add(parent);
  } else if (exclusion === 'light layer') {
    excluded.layers.set(1); f.scene.add(excluded);
  } else {
    const lod = new T.LOD(), near = new T.Group(); near.add(excluded);
    lod.addLevel(near, 0); lod.addLevel(new T.Group(), 3); f.scene.add(lod);
  }
  const position = geometry.attributes.position;
  position.array[0] += .25; position.addUpdateRange(0, 1); position.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(position.updateRanges, [{start: 0, count: 1}]);
  assert.equal(excluded.shadow.map, null); assert.equal(shadowDraws(f.device).length, 2);
  f.light.shadow.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(position.updateRanges, []); assert.equal(shadowDraws(f.device).length, 4);
});

for (const type of [T.BasicShadowMap, T.PCFShadowMap, T.VSMShadowMap])
test(`frozen shadow maps retain physical contents across targets and producer-target disposal (${type})`, async t => {
  const f = await fixture(t, T.DirectionalLight, type);
  accept(f); await drain(f.renderer);
  const physical = type === T.VSMShadowMap
    ? f.device.passes.filter(pass => pass.desc.colorAttachments[0]?.view.texture.format === 'rg16float').at(-1).desc.colorAttachments[0].view.texture
    : f.device.passes.find(pass => pass.desc.colorAttachments.length === 0).desc.depthStencilAttachment.view.texture;
  const next = new T.WebGLRenderTarget(32, 32, {type: T.HalfFloatType}); t.after(() => next.dispose());
  f.renderer.setRenderTarget(next);
  accept(f, state => { state.renderer.shadowMap.autoUpdate = false; state.light.position.x = 100; });
  f.target.dispose(); await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 1, 'the frozen map is reused without another shadow draw');
  assert.equal(physical.destroyed, undefined, 'disposing the producer target must not destroy a queued shadow input');
  const receiver = colorDraws(f.device).at(-1);
  assert.ok(receiver.groups.get(1).group.entries.some(entry => entry.resource?.texture === physical),
    'the second target samples the first target shadow generation');
  f.renderer.dispose(); await f.renderer._disposePromise;
  assert.equal(physical.destroyed, true, 'the renderer releases shared shadow images after its consumers finish');
});

test('a later scene samples the existing public shadow depth texture without shadow rendering', async t => {
  const f = await fixture(t);
  accept(f); await drain(f.renderer);
  const physical = f.device.passes.find(pass => pass.desc.colorAttachments.length === 0).desc.depthStencilAttachment.view.texture;
  const next = new T.WebGLRenderTarget(32, 32, {type: T.HalfFloatType}), scene = new T.Scene();
  const geometry = new T.PlaneGeometry(), material = new T.ShaderMaterial({
    uniforms: {depth: {value: f.light.shadow.map.depthTexture}},
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D depth; void main() { float d = texture2D(depth, vec2(0.5)).r; gl_FragColor = vec4(d, d, d, 1.0); }',
  });
  t.after(() => { next.dispose(); geometry.dispose(); material.dispose(); });
  scene.add(new T.Mesh(geometry, material)); f.renderer.shadowMap.enabled = false; f.renderer.setRenderTarget(next);
  renderThreePassScene(f.renderer, scene, f.camera); await drain(f.renderer);
  const draw = f.device.snapshots.flat().at(-1);
  assert.ok(draw.groups.get(1).group.entries.some(entry => entry.resource?.texture === physical),
    'public shadow sampling must reuse its GPU image instead of uploading an empty DepthTexture');
  assert.equal(shadowDraws(f.device).length, 1);
});

test('cold frozen shadow cameras and authored map sizes remain unchanged until requested', async t => {
  const f = await fixture(t);
  accept(f, state => {
    state.renderer.shadowMap.autoUpdate = false; state.light.shadow.mapSize.set(9000, 9000);
    state.light.shadow.camera.position.set(4, 5, 6); state.light.shadow.camera.updateMatrixWorld();
  });
  assert.deepEqual(f.light.shadow.mapSize.toArray(), [9000, 9000]); assert.equal(f.light.shadow.map, null);
  accept(f, state => state.renderer.shadowMap.needsUpdate = true);
  assert.deepEqual(f.light.shadow.mapSize.toArray(), [8192, 8192]);
  await drain(f.renderer); assert.equal(shadowDraws(f.device).length, 1);
});

for (const Light of [T.DirectionalLight, T.SpotLight, T.PointLight])
test(`cold frozen ${Light.name} waits for its first map update`, async t => {
  const f = await fixture(t, Light);
  accept(f, state => state.light.shadow.autoUpdate = false);
  await drain(f.renderer); assert.equal(f.light.shadow.map, null); assert.equal(shadowDraws(f.device).length, 0);
  accept(f, state => state.light.shadow.needsUpdate = true);
  await drain(f.renderer); assert.ok(f.light.shadow.map); assert.ok(shadowDraws(f.device).length > 0);
  assert.equal(shadowDraws(f.device).length, f.reference.draws.length); assert.equal(f.light.shadow.needsUpdate, false);
});
