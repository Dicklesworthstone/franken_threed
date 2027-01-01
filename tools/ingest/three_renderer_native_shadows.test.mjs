/** Native source shadow nodes through the facade and its GPU command owner.
 * The recording device verifies resource identity, callbacks and pass ordering;
 * the browser differential scenarios separately execute the resulting WGSL. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass, createWebGLRendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {captureComputeStorage} from './gpu_compute_attributes.mjs';
import {SunLight, SunLightNode, SkyscraperGenerator, createSkyscraperMaterial} from './fixtures/three_sun_light.mjs';
import {CSMShadowNode, TileShadowNode} from './fixtures/three_csm_shadow.mjs';

const Renderer = createWebGPURendererClass(T), N = T.TSL;
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const entries = draw => [...draw.groups.values()].flatMap(({group}) => group.entries);
const textureResources = draw => entries(draw).map(entry => entry.resource).filter(resource => resource?.texture);
const storageResources = draw => entries(draw).map(entry => entry.resource)
  .filter(resource => resource?.buffer && (resource.buffer.usage & 128));
const nativeDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const shader = draw => draw.pipeline.fragment.module.code;
const receiverDraws = device => nativeDraws(device).filter(draw => shader(draw).includes('nativeShadowReceiver'));
const targetPasses = (device, width = 32, height = 16) => device.passes.filter(pass => {
  const texture = pass.desc.depthStencilAttachment?.view?.texture;
  return texture?.width === width && texture?.height === height;
});
function uniformValues(draw) {
  return [...draw.groups.values()].flatMap(({group, offsets}) => {
    const bindings = group.layout.entries.filter(entry => entry.buffer?.type === 'uniform')
      .sort((a, b) => a.binding - b.binding);
    return bindings.flatMap((binding, index) => {
      const resource = group.entries.find(entry => entry.binding === binding.binding).resource;
      const bytes = draw.contents.get(resource.buffer), offset = (resource.offset ?? 0) + (offsets[index] ?? 0);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)];
    });
  });
}

function fixture(t, RendererClass = Renderer) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.textures = []; device.textureWrites = [];
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => {
    const bytes = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice();
    destination.texture.pixels = bytes; device.textureWrites.push({destination, bytes});
  };
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(descriptor), begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = description => {
      const result = begin(description), pass = device.passes.at(-1), viewport = result.setViewport.bind(result);
      result.setViewport = (...values) => { pass.viewport = values; viewport(...values); };
      return result;
    };
    return encoder;
  };
  let configuration, acquired = 0;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { acquired++; return device.createTexture({size: [64, 64], format: configuration.format, usage: 16}); }
  })};
  const renderer = new RendererClass({canvas, device}); t.after(() => renderer.dispose());
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30);
  camera.position.set(0, 2, 6); camera.lookAt(0, 0, 0);
  const material = new T.MeshStandardNodeMaterial();
  material.colorNode = N.uniform(new T.Color(.5, .375, .25)).setName('nativeShadowReceiver');
  const receiver = new T.Mesh(new T.PlaneGeometry(4, 4), material);
  receiver.position.z = -.5; receiver.receiveShadow = true; scene.add(receiver);
  const deformation = N.uniform(.125).setName('nativeShadowDeformation');
  const casterMaterial = new T.MeshBasicNodeMaterial({color: 0xd58142});
  casterMaterial.positionNode = N.positionLocal.add(N.vec3(deformation, 0, 0));
  const caster = new T.Mesh(new T.PlaneGeometry(), casterMaterial);
  caster.position.set(.25, .25, .25); caster.castShadow = true; caster.frustumCulled = false; scene.add(caster);
  const noncaster = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial({color: 0x4b8abe}));
  noncaster.position.x = -1; scene.add(noncaster);
  const light = new T.DirectionalLight(0xffe6cc, 2);
  light.position.set(-3, 4, 5); light.castShadow = true; light.shadow.mapSize.set(32, 16);
  Object.assign(light.shadow.camera, {left: -4, right: 4, top: 4, bottom: -4, near: .1, far: 20});
  light.shadow.camera.updateProjectionMatrix(); scene.add(light, light.target, new T.AmbientLight(0xffffff, .2));
  return {renderer, device, scene, camera, receiver, caster, noncaster, material, casterMaterial,
    light, deformation, acquired: () => acquired};
}

function instanceStreams(device, stride) {
  const streams = [];
  for (const {pipeline, contents, streams: slots} of nativeDraws(device)) {
    const {buffers} = pipeline.vertex;
    const slot = buffers.findIndex(v => v.stepMode === 'instance' && v.arrayStride === stride);
    if (slot < 0) continue;
    const packet = contents.get(slots.get(slot));
    streams.push(new Float32Array(packet.buffer, packet.byteOffset, packet.byteLength / 4));
  }
  return streams;
}

test('native shadow and camera draws share each uploaded instance matrix generation', async t => {
  const f = fixture(t), mesh = new T.InstancedMesh(f.caster.geometry, f.casterMaterial, 2048);
  mesh.castShadow = true; mesh.frustumCulled = false;
  f.scene.remove(f.caster); f.scene.add(mesh);
  const matrices = mesh.instanceMatrix, bytes = matrices.array.byteLength;
  matrices.array[12] = .25; matrices.array[28] = .5;
  await f.renderer.init();
  const render = () => { f.renderer._advanceAnimationFrame(); f.renderer.render(f.scene, f.camera); };
  render();
  const first = f.renderer._nodeCaptureBytes;
  matrices.array[12] = 99; matrices.array[28] = .75;
  matrices.addUpdateRange(28, 1); matrices.needsUpdate = true;
  render();
  matrices.array.fill(77);
  await drain(f.renderer);
  const seen = instanceStreams(f.device, 64).map(values => [values[12], values[28]]);
  assert.deepEqual(seen, [[.25, .5], [.25, .5], [.25, .75], [.25, .75]]);
  assert.ok(first >= bytes && first < 2 * bytes, `one matrix stream plus uniforms and geometry: ${first}`);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native instance colors share one upload per owner and keep partial edits local to that owner', async t => {
  const f = fixture(t), mesh = new T.InstancedMesh(f.caster.geometry, f.casterMaterial, 2048);
  mesh.castShadow = true;
  mesh.setColorAt(0, new T.Color(.25, .5, .625));
  const colors = mesh.instanceColor, bytes = colors.array.byteLength;
  const second = new T.InstancedMesh(mesh.geometry, new T.MeshStandardNodeMaterial(), mesh.count);
  const alias = new T.InstancedMesh(mesh.geometry, new T.MeshStandardNodeMaterial(), mesh.count);
  second.instanceColor = colors;
  alias.instanceColor = new T.InstancedBufferAttribute(colors.array, 3);
  f.scene.remove(f.caster);
  for (const object of [mesh, second, alias]) {
    object.instanceMatrix = mesh.instanceMatrix;
    object.frustumCulled = false;
    f.scene.add(object);
  }
  await f.renderer.init();
  const render = () => { f.renderer._advanceAnimationFrame(); f.renderer.render(f.scene, f.camera); };
  render();
  const first = f.renderer._nodeCaptureBytes;
  colors.array[0] = .875; colors.array[1] = .75;
  colors.addUpdateRange(1, 1); colors.needsUpdate = true;
  render();
  const next = f.renderer._nodeCaptureBytes - first;
  colors.array.fill(77);
  await drain(f.renderer);
  const seen = instanceStreams(f.device, 12).map(values => Array.from(values.subarray(0, 3)));
  const before = [.25, .5, .625], after = [.25, .75, .625];
  assert.deepEqual(seen, [before, before, before, before, after, after, after, before]);
  const {instanceMatrix} = mesh;
  const initial = first - instanceMatrix.array.byteLength;
  assert.ok(initial >= 2 * bytes && initial < 3 * bytes, `two distinct color uploads plus uniforms and geometry: ${initial}`);
  assert.ok(next >= bytes && next < 2 * bytes, `one changed color upload plus uniforms: ${next}`);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const scope of ['renderer', 'material'])
test(`native ${scope} shadow contexts retain real caster passes and queued shadow uniforms`, async t => {
  const f = fixture(t), updates = [];
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const first = N.uniform(.375).setName('firstShadowContext'), next = N.uniform(.625).setName('nextShadowContext');
  for (const node of [first, next]) node.onObjectUpdate(frame => { updates.push(frame.object); return node.value; });
  f[scope].contextNode = N.builtinShadowContext(first, f.light);
  await f.renderer.init();
  let release; const pending = new Promise(resolve => { release = resolve; }), create = f.device.createRenderPipelineAsync;
  f.device.createRenderPipelineAsync = async descriptor => { await pending; return create(descriptor); };
  const render = () => { f.renderer._advanceAnimationFrame(); f.renderer.render(f.scene, f.camera); };
  try {
    render(); first.value = .875; render();
    f[scope].contextNode = N.builtinShadowContext(next, f.light);
    if (scope === 'material') f.material.needsUpdate = true;
    render(); first.value = next.value = 99;
  } finally { release(); }
  await drain(f.renderer);
  const receivers = receiverDraws(f.device), shadows = targetPasses(f.device).filter(pass => pass.draws.length);
  assert.equal(receivers.length, 3); assert.equal(shadows.length, 3);
  const depths = new Set(shadows.map(pass => pass.desc.depthStencilAttachment.view.texture));
  for (const [index, value] of [.375, .875, .625].entries()) {
    assert.match(shader(receivers[index]), /textureSampleCompare/);
    assert.ok(uniformValues(receivers[index]).includes(value)); assert.ok(!uniformValues(receivers[index]).includes(99));
    assert.ok(textureResources(receivers[index]).some(resource => depths.has(resource.texture)));
  }
  assert.match(shader(receivers[0]), /firstShadowContext/); assert.match(shader(receivers[2]), /nextShadowContext/);
  assert.deepEqual(updates, [f.receiver, f.receiver, f.receiver]); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

const softShadowWarning = 'THREE.WebGPURenderer: PCFSoftShadowMap has been removed. Using PCFShadowMap instead.';
function warningLog(t, observe = () => {}) {
  const previous = T.getConsoleFunction(), messages = [];
  T.setConsoleFunction((...args) => { messages.push(args); observe(...args); });
  t.after(() => T.setConsoleFunction(previous));
  return messages;
}

for (const kind of ['DirectionalLight', 'SpotLight'])
test(`${kind}: deprecated PCFSoft selection warns once per reset and executes native PCF shadows`, async t => {
  const f = fixture(t), warnings = warningLog(t), observed = [];
  if (kind === 'SpotLight') {
    f.scene.remove(f.light, f.light.target);
    f.light = new T.SpotLight(0xffe6cc, 2); f.light.position.set(-3, 4, 5);
    f.light.castShadow = true; f.light.shadow.mapSize.set(32, 16); f.scene.add(f.light, f.light.target);
  }
  f.scene.onBeforeRender = renderer => observed.push(renderer.shadowMap.type);
  f.renderer.shadowMap.type = T.PCFSoftShadowMap;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(warnings, [['warn', softShadowWarning]]);
  assert.equal(f.renderer.shadowMap.type, T.PCFShadowMap);
  assert.ok(observed.length > 0 && observed.every(type => type === T.PCFShadowMap));
  assert.equal(f.device.submissions.length, 0, 'compilation does not render a shadow map');
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera);
  f.renderer.shadowMap.type = T.PCFSoftShadowMap;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.shadowMap.type, T.PCFShadowMap);
  assert.deepEqual(warnings, [['warn', softShadowWarning], ['warn', softShadowWarning]]);
  // A later application write is not consumed by preparation of accepted draws.
  f.renderer.shadowMap.type = T.PCFSoftShadowMap;
  await drain(f.renderer);
  assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap);
  assert.equal(warnings.length, 2);
  assert.equal(f.renderer.info.f3d.presentedRenders, 2);
  const receivers = receiverDraws(f.device);
  assert.equal(receivers.length, 2);
  for (const draw of receivers) assert.match(shader(draw), /textureSampleCompare/);
  const shadows = targetPasses(f.device).filter(pass => pass.draws.length);
  assert.equal(shadows.length, 2, 'both accepted frames contain real caster passes');
  const depths = new Set(shadows.map(pass => pass.desc.depthStencilAttachment.view.texture));
  assert.ok(receivers.every(draw => textureResources(draw).some(resource => depths.has(resource.texture))));
});

for (const method of ['compileAsync', 'renderAsync'])
test(`${method} normalizes the current source shadow setting only after initialization`, async t => {
  const warnings = warningLog(t);
  for (const reset of [false, true]) {
    const f = fixture(t), init = f.renderer.init.bind(f.renderer);
    let resume;
    const gate = new Promise(resolve => { resume = resolve; });
    f.renderer.init = async () => { await gate; return init(); };
    f.renderer.shadowMap.type = T.PCFSoftShadowMap;
    const before = warnings.length, pending = f.renderer[method](f.scene, f.camera);
    const deprecated = method === 'renderAsync' && !reset;
    if (deprecated) {
      assert.equal(warnings[0]?.[0], 'warn');
      assert.match(warnings[0][1], /"renderAsync\(\)" has been deprecated/);
    }
    const previousWarnings = before + Number(deprecated);
    assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap);
    assert.equal(warnings.length, previousWarnings);
    if (reset) f.renderer.shadowMap.type = T.BasicShadowMap;
    resume(); await pending;
    assert.equal(f.renderer.shadowMap.type, reset ? T.BasicShadowMap : T.PCFShadowMap);
    assert.equal(warnings.length, previousWarnings + Number(!reset));
    if (!reset) assert.deepEqual(warnings.at(-1), ['warn', softShadowWarning]);
  }
});

test('native shadow normalization preserves warning effects and entry ordering', async t => {
  const f = fixture(t), events = [], failure = new Error('application warning handler');
  let throwWarning = false;
  const warnings = warningLog(t, () => {
    events.push(['warning', f.renderer.shadowMap.type, f.renderer.info.calls]);
    if (throwWarning) throw failure;
  });
  f.renderer.shadowMap.type = T.PCFSoftShadowMap;
  assert.throws(() => f.renderer.render(f.scene, f.camera), /before the backend is initialized/);
  assert.equal(warnings.length, 0); assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap);
  await f.renderer.init();
  throwWarning = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), error => error === failure);
  assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap);
  assert.equal(f.renderer.info.calls, 0); assert.equal(f.device.submissions.length, 0);
  await assert.rejects(f.renderer.compileAsync(f.scene, f.camera), error => error === failure);
  assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap);
  throwWarning = false;
  f.scene.onBeforeRender = renderer => events.push(['scene', renderer.shadowMap.type]);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(events.slice(0, 4), [
    ['warning', T.PCFSoftShadowMap, 0], ['warning', T.PCFSoftShadowMap, 0],
    ['warning', T.PCFSoftShadowMap, 0], ['scene', T.PCFShadowMap],
  ]);
  const count = warnings.length;
  f.renderer._isDeviceLost = true; f.renderer.shadowMap.type = T.PCFSoftShadowMap;
  f.renderer.render(f.scene, f.camera); await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(warnings.length, count); assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap);
});

test('native output renders normalize a callback reset while direct clears and WebGL selection retain their boundary', async t => {
  const f = fixture(t), warnings = warningLog(t);
  await f.renderer.init(); f.renderer.shadowMap.enabled = false;
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  f.renderer.shadowMap.type = T.PCFSoftShadowMap; f.renderer.clear();
  assert.equal(f.renderer.shadowMap.type, T.PCFSoftShadowMap); assert.equal(warnings.length, 0);
  await drain(f.renderer);
  // The source converts output through a nested QuadMesh render. A reset by an
  // object callback is normalized at that render, before Scene.onAfterRender.
  f.renderer.outputColorSpace = T.SRGBColorSpace;
  f.caster.onAfterRender = renderer => { renderer.shadowMap.type = T.PCFSoftShadowMap; };
  let after;
  f.scene.onAfterRender = renderer => { after = renderer.shadowMap.type; };
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(after, T.PCFShadowMap); assert.equal(f.renderer.shadowMap.type, T.PCFShadowMap);
  assert.equal(warnings.length, 2);
  f.renderer.shadowMap.type = T.PCFSoftShadowMap; f.renderer.clear(); await drain(f.renderer);
  assert.equal(f.renderer.shadowMap.type, T.PCFShadowMap); assert.equal(warnings.length, 3);
  const WebGL = createWebGLRendererClass(T);
  const legacy = new WebGL({canvas: {...f.renderer.domElement, style: {}}, device: f.device});
  t.after(() => legacy.dispose()); await legacy.init();
  legacy.shadowMap.type = T.PCFSoftShadowMap;
  const empty = new T.Scene();
  await legacy.compileAsync(empty, f.camera); legacy.render(empty, f.camera); await drain(legacy);
  assert.equal(legacy.shadowMap.type, T.PCFSoftShadowMap, 'the WebGL shadow owner still owns its normalization');
  assert.equal(warnings.length, 3);
});

function recordCompute(device) {
  device.computePasses = [];
  device.createComputePipeline = descriptor => ({...descriptor, getBindGroupLayout: index => ({index})});
  device.createComputePipelineAsync = descriptor => Promise.resolve(device.createComputePipeline(descriptor));
  const create = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = descriptor => {
    const encoder = create(descriptor), passes = [];
    return {...encoder, beginComputePass(desc) {
      const pass = {desc, draws: [], groups: new Map(), dispatches: []};
      passes.push(pass); device.computePasses.push(pass);
      return {setPipeline(pipeline) { pass.pipeline = pipeline; },
        setBindGroup(index, group) { pass.groups.set(index, group); },
        dispatchWorkgroups(...size) { pass.dispatches.push(size); }, end() {}};
    }, finish() { return [...encoder.finish(), ...passes]; }};
  };
}

function materialExtension(t, f, family, registered) {
  let setups = 0;
  class NativeMaterial extends T[`Mesh${family}NodeMaterial`] {
    setupDiffuseColor(builder) { setups++; super.setupDiffuseColor(builder); N.diffuseColor.rgb.mulAssign(.5); }
  }
  class SourceMaterial extends T[`Mesh${family}Material`] {
    constructor() { super(); this.type = `RegisteredShadow${family}`; }
  }
  const material = registered ? new SourceMaterial() : new NativeMaterial();
  if (registered) f.renderer.library.addMaterial(NativeMaterial, material.type);
  material.colorNode = f.material.colorNode; f.receiver.material = material;
  f.receiver.frustumCulled = false; f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  t.after(() => material.dispose());
  return {material, setups: () => setups};
}

for (const family of ['Standard', 'Physical']) for (const registered of [false, true])
test(`${family} shadow receiver extension keeps queued generations and caster identity (registered=${registered})`, async t => {
  const f = fixture(t), extension = materialExtension(t, f, family, registered), events = [];
  f.receiver.castShadow = true;
  for (const kind of ['before', 'after']) f.receiver[kind === 'before' ? 'onBeforeShadow' : 'onAfterShadow'] = function(...args) {
    assert.equal(this, f.receiver); assert.equal(args[0], f.renderer); assert.equal(args[1], f.receiver);
    assert.equal(args[2], f.light.shadow.camera); assert.equal(args[3], f.light.shadow.camera);
    assert.equal(args[4], f.receiver.geometry); assert.equal(args[5].isShadowPassMaterial, true);
    events.push(kind);
  };
  await f.renderer.init();
  f.camera.coordinateSystem = T.WebGPUCoordinateSystem; f.camera.updateProjectionMatrix();
  f.camera.updateMatrixWorld(); f.scene.updateMatrixWorld();
  const reference = () => {
    const builder = new T.WGSLNodeBuilder(f.receiver, f.renderer);
    builder.scene = f.scene; builder.camera = f.camera; builder.lightsNode = N.lights(f.scene.children.filter(object => object.isLight));
    builder.build(); return builder;
  };
  // Source ShadowNode retains its expression after the first construction.
  // Compare fresh builders that both consume that same retained graph.
  reference(); const source = reference(); assert.match(source.fragmentShader, /texture_depth_2d/);
  const sourceSetups = extension.setups(), colors = [[.5, .375, .25], [.625, .5, .375], [.75, .625, .5], [.875, .75, .625]];
  for (let index = 0; index < 4; index++) {
    f.light.shadow.mapSize.set(index === 0 ? 32 : 64, 16);
    f.receiver.receiveShadow = index !== 2; extension.material.colorNode.value.setRGB(...colors[index]);
    f.renderer._nodes.nodeFrame.frameId++; f.renderer.render(f.scene, f.camera);
  }
  extension.material.colorNode.value.setRGB(1, 0, 0); f.light.shadow.mapSize.set(128, 32);
  await drain(f.renderer);
  // The same custom material also participates in the depth pass. Its PBR
  // shader distinguishes visible receivers from that source shadow override.
  const receivers = receiverDraws(f.device).filter(draw => /fn D_GGX/.test(shader(draw)));
  assert.equal(receivers.length, 4);
  assert.equal(receivers[0].pipeline.vertex.module.code, source.vertexShader);
  assert.equal(shader(receivers[0]), source.fragmentShader);
  assert.deepEqual(receivers.map(draw => textureResources(draw).filter(view => view.texture.format?.startsWith('depth'))
    .map(view => view.texture.width)), [[32], [64], [], [64]]);
  assert.deepEqual(receivers.map(draw => /texture_depth_2d/.test(shader(draw))), [true, true, false, true]);
  for (const [index, draw] of receivers.entries()) {
    const values = uniformValues(draw);
    assert.ok(values.some((_value, offset) => colors[index].every((value, component) => values[offset + component] === value)));
  }
  const shadows = [...targetPasses(f.device), ...targetPasses(f.device, 64, 16)].filter(pass => pass.draws.length);
  assert.equal(shadows.length, 3); assert.ok(shadows.every(pass => pass.draws.length === 2),
    'the custom receiver and its ordinary companion each cast into the shared source shadow map');
  assert.deepEqual(events, ['before', 'after', 'before', 'after', 'before', 'after']);
  assert.equal(extension.setups(), sourceSetups + 3, 'resizing keeps the graph; receiver-flag transitions reconstruct it');
  assert.equal(f.receiver.material, extension.material); assert.equal(f.scene.overrideMaterial, null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const registered of [false, true])
test(`shadow extension compilation runs node callbacks without rendering shadow maps (registered=${registered})`, async t => {
  const f = fixture(t), extension = materialExtension(t, f, 'Physical', registered), updates = [];
  let casters = 0;
  extension.material.colorNode.onObjectUpdate(frame => {
    assert.equal(frame.renderer, f.renderer); assert.equal(frame.object, f.receiver);
    assert.equal(frame.material, extension.material); assert.equal(frame.camera, f.camera);
    updates.push(frame.renderer._isPreCompiling === true);
  });
  f.caster.onBeforeShadow = () => casters++;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(updates, [true]); assert.equal(casters, 0); assert.equal(targetPasses(f.device).length, 0);
  assert.equal(f.device.submissions.length, 0); assert.equal(extension.setups(), 1);
  f.renderer._nodes.nodeFrame.frameId++; f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(updates, [true, false]); assert.equal(casters, 1);
  assert.equal(targetPasses(f.device).filter(pass => pass.draws.length).length, 1);
  assert.equal(receiverDraws(f.device).length, 1); assert.equal(extension.setups(), 1);
  assert.notEqual(f.renderer._isPreCompiling, true); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const Light of [T.DirectionalLight, T.SpotLight, T.PointLight])
test(`${Light.name}: authored shadow multipliers preserve source WGSL without allocating a shadow map`, async t => {
  const f = fixture(t), reference = fixture(t);
  for (const entry of [f, reference]) {
    entry.scene.remove(entry.light, entry.light.target);
    const light = entry.light = new Light(0xffe6cc, 2); light.position.set(-3, 4, 5); light.castShadow = true;
    const factor = N.uniform(.375).setName('authoredShadowFactor');
    light.shadow.shadowNode = N.Fn(() => N.vec3(factor, factor.mul(.5), factor.mul(.25)))();
    entry.scene.add(light); if (light.target) entry.scene.add(light.target);
  }
  await reference.renderer.init();
  const source = new T.WGSLNodeBuilder(reference.receiver, reference.renderer);
  source.scene = reference.scene; source.camera = reference.camera;
  source.lightsNode = N.lights(reference.scene.children.filter(object => object.isLight)); source.build();
  await f.renderer.renderAsync(f.scene, f.camera);
  const receiver = receiverDraws(f.device).at(-1);
  assert.ok(receiver); assert.match(shader(receiver), /authoredShadowFactor/);
  assert.equal(shader(receiver), source.fragmentShader);
  assert.equal(receiver.pipeline.vertex.module.code, source.vertexShader);
  assert.equal(f.light.shadow.map, null); assert.equal(targetPasses(f.device).length, 0);
  assert.ok(uniformValues(receiver).includes(.375));
  assert.equal(f.renderer.info.f3d.route, 'general-webgpu');
});

test('queued replacement shadow updates capture each accepted uniform value and original callback identities', async t => {
  const f = fixture(t), calls = [], factor = N.uniform(.125).setName('queuedShadowFactor');
  factor.onObjectUpdate(frame => {
    calls.push([frame.renderer, frame.object, frame.material, frame.scene, frame.camera]);
    return factor.value;
  });
  f.light.shadow.shadowNode = factor;
  await f.renderer.init();
  for (const value of [.125, .375, .625]) {
    factor.value = value; f.renderer.render(f.scene, f.camera);
  }
  factor.value = .875; await drain(f.renderer);
  const receivers = receiverDraws(f.device); assert.equal(receivers.length, 3);
  for (const [index, value] of [.125, .375, .625].entries()) assert.ok(uniformValues(receivers[index]).includes(value));
  assert.equal(calls.length, 3);
  assert.ok(calls.every(([renderer, object, material, scene, camera]) => renderer === f.renderer &&
    object === f.receiver && material === f.material && scene === f.scene && camera === f.camera));
  assert.equal(f.light.shadow.map, null); assert.equal(targetPasses(f.device).length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('replacement shadow precompilation retains source before/current/after callbacks without rendering', async t => {
  const f = fixture(t), calls = [];
  class ShadowFactor extends T.Node {
    constructor() {
      super('float'); this.updateBeforeType = this.updateType = this.updateAfterType = 'object';
      this.factor = N.uniform(.625).setName('precompiledShadowFactor');
    }
    setup() { return this.factor; }
    updateBefore(frame) { calls.push(['before', frame.renderer._isPreCompiling === true, frame.object]); }
    update(frame) { calls.push(['current', frame.renderer._isPreCompiling === true, frame.object]); }
    updateAfter(frame) { calls.push(['after', frame.renderer._isPreCompiling === true, frame.object]); }
  }
  f.light.shadow.shadowNode = new ShadowFactor();
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.deepEqual(calls, ['before', 'current', 'after'].map(phase => [phase, true, f.receiver]));
  assert.equal(f.device.submissions.length, 0); assert.equal(f.acquired(), 0);
  calls.length = 0;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.deepEqual(calls, ['before', 'current', 'after'].map(phase => [phase, false, f.receiver]));
  assert.equal(receiverDraws(f.device).length, 1); assert.equal(f.light.shadow.map, null);
  assert.notEqual(f.renderer._isPreCompiling, true);
});

test('replacement shadows retain baked texture inputs and source light-node cache selection', async t => {
  const f = fixture(t), map = new T.DataTexture(new Uint8Array([48, 96, 144, 255]), 1, 1);
  map.needsUpdate = true; t.after(() => map.dispose());
  const original = N.texture(map, N.uv()).rgb; f.light.shadow.shadowNode = original;
  await f.renderer.renderAsync(f.scene, f.camera);
  const first = receiverDraws(f.device).at(-1);
  assert.equal(textureResources(first).some(view => view.texture.pixels?.[0] === 48), true);
  f.light.shadow.shadowNode = N.uniform(.875).setName('unusedReplacementShadow');
  f.material.needsUpdate = true;
  await f.renderer.renderAsync(f.scene, f.camera);
  const second = receiverDraws(f.device).at(-1);
  assert.doesNotMatch(shader(second), /unusedReplacementShadow/);
  const firstMap = textureResources(first).find(view => view.texture.pixels?.[0] === 48);
  const secondMap = textureResources(second).find(view => view.texture.pixels?.[0] === 48);
  assert.equal(secondMap.texture, firstMap.texture, 'the pinned analytic node retains its constructed shadow until disposal');
  assert.equal(f.light.shadow.map, null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('replacement shadow graphs still reject generated graphics writes before updates or submission', async t => {
  const f = fixture(t); let updates = 0;
  const storage = N.storage(new T.StorageBufferAttribute(1, 4), 'vec4', 1);
  f.light.shadow.shadowNode = N.Fn(() => {
    storage.element(0).assign(N.vec4(1)); return N.float(.5);
  })();
  f.material.colorNode.onObjectUpdate(() => { updates++; });
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(updates, 0); assert.equal(f.acquired(), 0); assert.equal(f.device.submissions.length, 0);
  assert.equal(f.light.shadow.map, null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('pinned TileShadowNode renders one directional shadow array before its native receiver', async t => {
  const f = fixture(t), tiles = new TileShadowNode(f.light, {tilesX: 2, tilesY: 2});
  f.renderer.shadowMap.type = T.BasicShadowMap;
  f.light.shadow.shadowNode = tiles;
  t.after(() => tiles.dispose());
  const events = [];
  f.caster.onBeforeShadow = (_renderer, _object, camera, shadowCamera) => events.push([camera, shadowCamera]);
  await f.renderer.init();
  f.renderer._advanceAnimationFrame();
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.equal(events.length, 1);
  assert.equal(events[0][0], tiles.cameraArray);
  assert.equal(events[0][1], tiles.lights.at(-1).shadow.camera);
  const layers = targetPasses(f.device).filter(pass => pass.draws.length)
    .map(pass => pass.desc.depthStencilAttachment.view);
  assert.deepEqual(layers.map(view => view.baseArrayLayer), [0, 1, 2, 3]);
  assert.equal(new Set(layers.map(view => view.texture)).size, 1);
  const [receiver] = receiverDraws(f.device);
  assert.match(shader(receiver), /texture_depth_2d_array/);
  assert.ok(textureResources(receiver).some(view => view.texture === layers[0].texture));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  tiles._shadowNodes[1].depthLayer = 0;
  f.renderer._advanceAnimationFrame();
  assert.throws(() => f.renderer.render(f.scene, f.camera), /THREE_NODE_PROGRAM_SHADOW/);
  assert.equal(events.length, 1, 'a changed layer cannot dispatch the captured selector');
});

test('pinned CSM renders source virtual cascade casters before their native receiver', async t => {
  const f = fixture(t), csm = new CSMShadowNode(f.light, {cascades: 3, maxFar: 20, lightMargin: 2});
  f.light.shadow.shadowNode = csm;
  const events = [];
  f.caster.onBeforeShadow = (_renderer, _object, _camera, shadowCamera) => events.push(shadowCamera);
  t.after(() => csm.dispose());
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(csm.lights.length, 3); assert.equal(csm._shadowNodes.length, 3);
  assert.ok(csm.lights.every(light => !light.isLight && light.parent === f.scene && light.target.parent === f.scene));
  assert.ok(csm.lights.every(light => events.includes(light.shadow.camera)), 'source cascades preserve per-caster callbacks');
  const receiver = receiverDraws(f.device).at(-1); assert.ok(receiver);
  const maps = csm._shadowNodes.map(node => node.shadowMap.depthTexture);
  assert.equal(new Set(maps).size, 3);
  const depthViews = textureResources(receiver).filter(view => view.texture.format?.startsWith('depth'));
  assert.equal(new Set(depthViews.map(view => view.texture)).size, 3);
  const passes = targetPasses(f.device); assert.equal(passes.length, 3);
  const receiverPass = f.device.passes.findIndex(pass => pass.draws?.some(draw => shader(draw).includes('nativeShadowReceiver')));
  assert.ok(receiverPass >= 0 && passes.every(pass => f.device.passes.indexOf(pass) < receiverPass));
  assert.match(shader(receiver), /cascades/); assert.match(shader(receiver), /linearDepth/);
  assert.equal(f.renderer.info.f3d.route, 'general-webgpu');
});

test('ordinary source materials select native CSM without an unrelated authored material slot', async t => {
  const f = fixture(t), csm = new CSMShadowNode(f.light, {cascades: 2, maxFar: 20, lightMargin: 2});
  f.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  f.receiver.material = new T.MeshStandardMaterial({color: 0x806040});
  f.caster.material = new T.MeshBasicMaterial({color: 0xd58142});
  f.noncaster.material = new T.MeshBasicMaterial({color: 0x4b8abe});
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(targetPasses(f.device).length, 2);
  const receiver = nativeDraws(f.device).find(draw => shader(draw).includes('cascades'));
  assert.ok(receiver); assert.equal(f.renderer.info.f3d.route, 'general-webgpu');
  assert.equal(new Set(textureResources(receiver).filter(view => view.texture.format?.startsWith('depth'))
    .map(view => view.texture)).size, 2);
});

test('ordinary CSM receivers keep their virtual casters across a camera switch and castShadow off/on', async t => {
  const f = fixture(t), csm = new CSMShadowNode(f.light, {cascades: 2, maxFar: 20, lightMargin: 2});
  f.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  f.receiver.material = new T.MeshPhongMaterial();
  f.caster.material = new T.MeshPhongMaterial();
  f.caster.receiveShadow = true;
  f.noncaster.material = f.caster.material;
  f.noncaster.receiveShadow = true;
  const ortho = new T.OrthographicCamera(-4, 4, 4, -4, .1, 20);
  ortho.position.copy(f.camera.position);
  const draw = async (camera, enabled) => {
    f.light.castShadow = enabled;
    f.renderer._nodes.nodeFrame.frameId++;
    const passes = targetPasses(f.device).length;
    await f.renderer.renderAsync(f.scene, camera);
    assert.equal(targetPasses(f.device).length - passes, enabled ? 2 : 0);
  };
  await draw(f.camera, true);
  // This receiver keeps the original builder alive while the others
  // compile without shadows, clearing the analytic light's shadowNode.
  f.noncaster.visible = false;
  csm.camera = ortho; csm.updateFrustums();
  await draw(ortho, true);
  await draw(ortho, false);
  await draw(ortho, true);
  f.noncaster.visible = true;
  await draw(f.camera, true);
  csm._shadowNodes[0].light = new T.Object3D();
  await assert.rejects(draw(ortho, true), {code: 'THREE_NODE_PROGRAM_SHADOW'});
});

for (const [mode, type, fade] of [['uniform', T.BasicShadowMap, false], ['logarithmic', T.PCFShadowMap, true],
  ['practical', T.VSMShadowMap, false], ['custom', T.PCFShadowMap, true]])
test(`pinned CSM ${mode} splits retain ${fade ? 'faded' : 'standard'} source graphs and shadow type ${type}`, async t => {
  const f = fixture(t), calls = [];
  f.renderer.shadowMap.type = type;
  const csm = new CSMShadowNode(f.light, {cascades: 2, maxFar: 20, lightMargin: 2, mode,
    customSplitsCallback(count, near, far, breaks) { calls.push([count, near, far]); breaks.push(.4, 1); }});
  csm.fade = fade; f.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  await f.renderer.renderAsync(f.scene, f.camera);
  const receiver = receiverDraws(f.device).at(-1); assert.ok(receiver);
  assert.equal(csm.breaks.length, 2); assert.equal(csm.breaks[1], 1);
  if (mode === 'custom') assert.deepEqual(calls, [[2, .1, 20]]);
  assert.equal(shader(receiver).includes('csmX'), fade);
  assert.equal(csm._shadowNodes.every(node => node.vsmShadowMapHorizontal !== null), type === T.VSMShadowMap);
  const sampled = textureResources(receiver).map(view => view.texture).filter(texture => texture.width === 32 && texture.height === 16);
  assert.equal(new Set(sampled).size, 2, 'each selected cascade keeps its own sampled map');
  const old = csm.breaks.slice(); f.camera.far = 12; csm.updateFrustums();
  if (mode !== 'custom') assert.notDeepEqual(csm.breaks, old);
  f.renderer._nodes.nodeFrame.frameId++;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(receiverDraws(f.device).filter(draw => shader(draw).includes('cascades')).length, 2);
});

test('CSM compilation and repeated receivers keep source sequential update and freeze semantics', async t => {
  const f = fixture(t), csm = new CSMShadowNode(f.light, {cascades: 2, maxFar: 20, lightMargin: 2}), events = [];
  f.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  const before = csm.updateBefore;
  csm.updateBefore = function(frame) { events.push(['fit', frame.renderId]); return before.call(this, frame); };
  const second = new T.Mesh(f.receiver.geometry, f.material); second.receiveShadow = true;
  second.position.x = .25; f.scene.add(second);
  f.caster.onBeforeShadow = (_renderer, _object, _camera, camera) => events.push(['caster', camera]);
  // The pinned compile restores the previous renderId before node updates.
  // Its initial zero equals NodeFrame's default marker and skips RENDER nodes.
  f.renderer._nodes.nodeFrame.renderId = 9;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(targetPasses(f.device).length, 0, 'precompilation fits cascades but skips shadow drawing');
  assert.ok(csm.lights.every(light => light.parent === f.scene));
  events.length = 0; f.renderer._nodes.nodeFrame.frameId++;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(events.filter(([kind]) => kind === 'fit').length, 1);
  assert.equal(events[0][0], 'fit'); assert.equal(events.filter(([kind]) => kind === 'caster').length, 2);
  const passes = targetPasses(f.device).length;
  for (const light of csm.lights) { light.shadow.autoUpdate = false; light.shadow.needsUpdate = false; }
  f.caster.position.x += .5; f.renderer._nodes.nodeFrame.frameId++;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(targetPasses(f.device).length, passes, 'CSM fitting does not bypass per-cascade source update flags');
  csm.lights[1].shadow.needsUpdate = true; f.renderer._nodes.nodeFrame.frameId++;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(targetPasses(f.device).length, passes + 1);
  csm.dispose(); assert.ok(csm.lights.every(light => light.parent === null && light.target.parent === null));
});

test('queued CSM resizes retain each cascade generation sampled by its own receiver', async t => {
  const f = fixture(t), csm = new CSMShadowNode(f.light, {cascades: 2, maxFar: 20, lightMargin: 2});
  f.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  await f.renderer.compileAsync(f.scene, f.camera);
  for (const width of [32, 64, 16]) {
    for (const light of csm.lights) light.shadow.mapSize.set(width, 16);
    f.renderer._nodes.nodeFrame.frameId++;
    f.renderer.render(f.scene, f.camera);
  }
  await drain(f.renderer);
  const receivers = receiverDraws(f.device); assert.equal(receivers.length, 3);
  assert.deepEqual(receivers.map(draw => textureResources(draw).filter(view => view.texture.format?.startsWith('depth'))
    .map(view => view.texture.width)), [[32, 32], [64, 64], [16, 16]]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('virtual source shadow nodes need actual authored-graph ancestry and stable caster identities', async t => {
  const f = fixture(t), fake = new T.Object3D(); fake.target = new T.Object3D(); fake.shadow = f.light.shadow.clone();
  f.material.colorNode = N.shadow(fake, fake.shadow);
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_LIGHTS'});
  assert.equal(nativeDraws(f.device).length, 0);
  const g = fixture(t), csm = new CSMShadowNode(g.light, {cascades: 2, maxFar: 20, lightMargin: 2});
  g.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  await g.renderer.compileAsync(g.scene, g.camera);
  csm._shadowNodes[0].light = new T.Object3D();
  g.renderer._nodes.nodeFrame.frameId++;
  await assert.rejects(g.renderer.renderAsync(g.scene, g.camera), {code: 'THREE_NODE_PROGRAM_SHADOW'});
  assert.equal(nativeDraws(g.device).length, 0);
});

test('CSM graphs cannot replace native caster selectors or the source directional camera lifecycle', async t => {
  const f = fixture(t), csm = new CSMShadowNode(f.light, {cascades: 2});
  f.light.shadow.shadowNode = csm; t.after(() => csm.dispose());
  csm.getShadowRenderObjectFunction = () => () => {};
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_SHADOW'});
  assert.equal(nativeDraws(f.device).length, 0);
  const g = fixture(t), csm2 = new CSMShadowNode(g.light, {cascades: 2, maxFar: 20, lightMargin: 2});
  g.light.shadow.shadowNode = csm2; t.after(() => csm2.dispose());
  await g.renderer.compileAsync(g.scene, g.camera);
  csm2.lights[0].shadow.updateMatrices = () => {};
  g.renderer._nodes.nodeFrame.frameId++;
  await assert.rejects(g.renderer.renderAsync(g.scene, g.camera), {code: 'THREE_NODE_PROGRAM_SHADOW'});
  assert.equal(nativeDraws(g.device).length, 0);
});

test('authored sprite casters retain the pinned modern shadow selector and material override', async t => {
  const f = fixture(t), material = new T.SpriteNodeMaterial(), events = [];
  const position = N.uniform(new T.Vector3(.125, .25, .375)).setName('sourceSpriteShadowPosition');
  material.positionNode = position; material.colorNode = N.vec3(.25, .5, .75);
  material.rotationNode = N.uniform(.5); material.scaleNode = N.uniform(.75);
  const sprite = new T.Sprite(material); sprite.castShadow = true; sprite.frustumCulled = false; sprite.count = 2;
  sprite.scale.x = -1; f.scene.add(sprite);
  sprite.onBeforeShadow = (...args) => events.push(['before', ...args]);
  sprite.onAfterShadow = (...args) => events.push(['after', ...args]);
  await f.renderer.renderAsync(f.scene, f.camera);
  const passes = targetPasses(f.device).filter(pass => pass.draws.length);
  const shadow = passes.flatMap(pass => pass.draws).filter(draw => draw.pipeline.vertex.module.code.includes('sourceSpriteShadowPosition'));
  assert.equal(shadow.length, 1); assert.deepEqual(shadow[0].args.slice(0, 2), [6, 2]);
  assert.equal(shadow[0].pipeline.primitive.frontFace, 'cw',
    'the BackSide shadow override flips winding; sprite negative scale does not flip it a second time');
  assert.deepEqual(events.map(event => event[0]), ['before', 'after']);
  assert.ok(events.every(event => event[1] === f.renderer && event[2] === sprite && event[5] === sprite.geometry));
  assert.equal(sprite.material, material); assert.equal(f.scene.overrideMaterial, null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function animationHost(renderer) {
  const callbacks = new Map(); let serial = 0;
  renderer.domElement.ownerDocument = {defaultView: {
    requestAnimationFrame(callback) { const id = ++serial; callbacks.set(id, callback); return id; },
    cancelAnimationFrame(id) { callbacks.delete(id); },
  }};
  return {get pending() { return callbacks.size; }, tick(time) {
    assert.equal(callbacks.size, 1, 'the source clock owns exactly one scheduled host callback');
    const [id, callback] = callbacks.entries().next().value;
    callbacks.delete(id); callback(time);
  }};
}

function pointFixture(t) {
  const f = fixture(t);
  f.scene.remove(f.light);
  const light = new T.PointLight(0xffe6cc, 30, 15);
  light.position.set(1, 2, 3); light.castShadow = true; light.shadow.mapSize.set(16, 16);
  light.shadow.camera.near = .1; light.shadow.camera.far = 15;
  light.shadow.camera.updateProjectionMatrix(); f.scene.add(light);
  return {...f, light};
}

test('unlit point shadow backdrops share one conversion and keep their individual transforms', async t => {
  const f = pointFixture(t);
  const material = new T.MeshBasicMaterial({color: new T.Color(.8125, .25, .5), side: T.DoubleSide});
  t.after(() => material.dispose());
  const addWall = x => {
    const mesh = new T.Mesh(f.receiver.geometry, material);
    mesh.receiveShadow = true;
    mesh.position.x = x;
    f.scene.add(mesh);
  };
  addWall(-.875);
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  addWall(.625);
  addWall(1.125);
  const start = f.device.snapshots.length, before = new T.Material().id;
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(new T.Material().id - before - 1, 0, 'matching walls reuse the first NodeMaterial conversion');
  const walls = f.device.snapshots.slice(start).flat().map(uniformValues).filter(values => values.at(-20) === .8125);
  assert.deepEqual(walls.map(values => values.slice(-16)),
    [-.875, .625, 1.125].map(x => new T.Matrix4().makeTranslation(x, 0, 0).elements));
});

for (const Type of [T.MeshStandardMaterial, T.MeshPhysicalMaterial])
for (const receive of [true, false])
test(`point shadow ${receive ? 'receivers' : 'nonreceivers'} share a ${Type.name} conversion while keeping per-draw colors`, async t => {
  const f = pointFixture(t), reds = [.125, .625, .875];
  const map = new T.DataTexture(new Uint8Array([48, 96, 144, 255]), 1, 1);
  map.needsUpdate = true;
  t.after(() => map.dispose());
  const materials = reds.map(red => {
    const material = new Type();
    if (!receive) material.map = map;
    material.color.setRGB(red, .25, .5);
    t.after(() => material.dispose());
    return material;
  });
  f.receiver.material = materials[0];
  f.receiver.receiveShadow = receive;
  f.receiver.castShadow = !receive;
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  for (const material of materials.slice(1)) {
    const mesh = new T.Mesh(f.receiver.geometry, material);
    mesh.receiveShadow = receive;
    mesh.castShadow = !receive && material === materials[1];
    f.scene.add(mesh);
  }
  const check = async conversions => {
    const start = f.device.snapshots.length, before = new T.Material().id;
    f.renderer.render(f.scene, f.camera); await drain(f.renderer);
    assert.equal(new T.Material().id - before - 1, conversions);
    const receivers = f.device.snapshots.slice(start).flat().filter(draw => shader(draw).includes('directSpecular'));
    assert.equal(receivers.length, 3);
    const colors = receivers.map(uniformValues);
    for (const red of reds) assert.ok(colors.some(values => values.some((value, i) =>
      value === red && values[i + 1] === .25 && values[i + 2] === .5)));
  };
  await check(0);
  materials[1].color.r = reds[1] = .8125;
  materials[1].flatShading = true; materials[1].needsUpdate = true;
  await check(1);
});

for (const point of [false, true]) {
  test(`first renderAsync submits ${point ? 'all six point faces' : 'directional shadow'} before its parent and already queued later work`, async t => {
    const f = point ? pointFixture(t) : fixture(t), faces = [];
    f.caster.onBeforeShadow = () => faces.push(f.renderer.getActiveCubeFace());
    const later = new T.Scene(), laterMaterial = new T.MeshBasicNodeMaterial();
    laterMaterial.colorNode = N.uniform(new T.Color(.2, .4, .6)).setName('laterNativeReceiver');
    later.add(new T.Mesh(new T.PlaneGeometry(), laterMaterial));
    assert.equal(f.renderer._initialized, false);
    const first = f.renderer.renderAsync(f.scene, f.camera);
    const second = f.renderer.renderAsync(later, f.camera);
    await Promise.all([first, second]);
    const passes = point ? targetPasses(f.device, 16, 16) : targetPasses(f.device);
    const casters = passes.filter(pass => pass.draws.length), commands = f.device.submissions.flat(2);
    const parent = commands.find(pass => pass.draws?.some(draw => shader(draw).includes('nativeShadowReceiver')));
    const following = commands.find(pass => pass.draws?.some(draw => shader(draw).includes('laterNativeReceiver')));
    assert.equal(casters.length, point ? 6 : 1);
    assert.ok(passes.every(pass => commands.indexOf(pass) < commands.indexOf(parent)),
      'deferred capture moves its accepted prerequisites before the parent depth sampling pass');
    assert.ok(commands.indexOf(parent) < commands.indexOf(following), 'preexisting later FIFO requests stay after their parent');
    assert.deepEqual(faces, point ? [0, 1, 2, 3, 4, 5] : [0], 'resuming parent preparation never replays source callbacks');
    const depth = casters[0].desc.depthStencilAttachment.view.texture;
    assert.ok(textureResources(receiverDraws(f.device)[0]).some(view => view.texture === depth));
    assert.equal(f.renderer.info.f3d.presentedRenders, 2); assert.equal(f.renderer._nodeCaptureBytes, 0);
    assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getActiveCubeFace(), 0);
  });
}

test('failed first renderAsync preserves accepted point faces and leaves the next render independent', async t => {
  const f = pointFixture(t), failure = new Error('deferred point face failed'), faces = [];
  f.receiver.renderOrder = -1;
  f.caster.onBeforeShadow = () => {
    const face = f.renderer.getActiveCubeFace(); faces.push(face);
    if (face === 2) throw failure;
  };
  const first = f.renderer.renderAsync(f.scene, f.camera);
  const later = f.renderer.renderAsync(new T.Scene(), f.camera);
  await Promise.all([assert.rejects(first, error => error === failure), later]);
  const accepted = targetPasses(f.device, 16, 16).filter(pass => pass.draws.length);
  assert.deepEqual(accepted.map(pass => pass.desc.depthStencilAttachment.view.baseArrayLayer), [0, 1]);
  assert.deepEqual(faces, [0, 1, 2]);
  assert.equal(receiverDraws(f.device).length, 0); assert.equal(f.renderer.info.f3d.presentedRenders, 1);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getActiveCubeFace(), 0);
  assert.equal(f.scene.overrideMaterial, null); assert.equal(f.renderer.getRenderObjectFunction(), null);
});

test('a manual point bake retains the first update for the next cube camera exactly once', async t => {
  const f = pointFixture(t), shadow = f.light.shadow, faces = [];
  f.caster.onBeforeShadow = () => faces.push(f.renderer.getActiveCubeFace());
  shadow.autoUpdate = false; shadow.needsUpdate = true;
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  const {texture, depthTexture} = shadow.map;
  assert.deepEqual([texture.version, depthTexture.version, shadow.needsUpdate], [1, 2, true]);
  assert.equal(depthTexture.isArrayTexture, false);
  assert.deepEqual([depthTexture.image.width, depthTexture.image.height, depthTexture.image.depth], [16, 16, 1]);
  assert.equal(f.renderer.info.memoryMap.get(depthTexture), 16 * 16 * 6 * 4);
  f.renderer.render(f.scene, f.camera);
  assert.equal(faces.length, 6, 'same camera, same frame');
  f.renderer.render(f.scene, f.camera.clone());
  f.renderer.render(f.scene, f.camera.clone());
  await drain(f.renderer);
  assert.deepEqual(faces, [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]);
  assert.deepEqual([texture.version, depthTexture.version, shadow.needsUpdate], [1, 2, false]);
});

test('point mapSize edits stay dormant on source update skips and resize at the next requested refresh', async t => {
  const f = pointFixture(t), faces = [];
  f.caster.onBeforeShadow = () => faces.push(f.renderer.getActiveCubeFace());
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const map = f.light.shadow.map;
  f.light.shadow.mapSize.set(32, 32);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(faces.length, 6, 'the source same-camera/frame marker skips a dormant desired-size edit');
  f.light.shadow.autoUpdate = false; f.light.shadow.needsUpdate = false;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(faces.length, 6, 'frozen shadows retain the original six faces after the frame advances');
  assert.equal(map.width, 16); assert.equal(map.height, 16);
  assert.equal(f.renderer.info.f3d.presentedRenders, 3);
  f.light.shadow.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(map.width, 32); assert.equal(faces.length, 12);
  assert.equal(map.texture.image[0].width, 16, 'r186 changes the viewport but retains its original cube face allocation extent');
  assert.ok(targetPasses(f.device, 16, 16).slice(-6).every(pass => pass.viewport?.[2] === 32));
  assert.deepEqual([map.texture.version, map.depthTexture.version, f.light.shadow.needsUpdate], [2, 4, true]);
  assert.equal(map.depthTexture.image.width, 16);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  f.light.shadow.mapSize.set(16, 16);
  f.light.shadow.needsUpdate = true; f.renderer._nodes.nodeFrame.update();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(faces.length, 18);
  assert.deepEqual([map.texture.version, map.depthTexture.version, f.light.shadow.needsUpdate], [3, 6, true]);
  f.renderer._nodes.nodeFrame.update();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(faces.length, 24);
  assert.equal(f.light.shadow.needsUpdate, false);
});

test('queued point-shadow resizes preserve the six-face generation sampled by each parent draw', async t => {
  const f = pointFixture(t); await f.renderer.compileAsync(f.scene, f.camera);
  for (const size of [16, 32, 8]) {
    f.light.shadow.mapSize.set(size, size); f.renderer._nodes.nodeFrame.update();
    f.renderer.render(f.scene, f.camera);
  }
  await drain(f.renderer);
  const parents = receiverDraws(f.device), passes = targetPasses(f.device, 16, 16).filter(pass => pass.draws.length);
  assert.equal(parents.length, 3); assert.equal(passes.length, 18);
  const depths = [0, 6, 12].map(index => passes[index].desc.depthStencilAttachment.view.texture);
  assert.equal(new Set(depths).size, 3);
  for (let frame = 0; frame < 3; frame++) {
    const owned = passes.slice(frame * 6, frame * 6 + 6);
    assert.ok(owned.every(pass => pass.desc.depthStencilAttachment.view.texture === depths[frame]));
    assert.ok(textureResources(parents[frame]).some(view => view.texture === depths[frame]));
    assert.ok(owned.every(pass => (pass.viewport?.[2] ?? depths[frame].width) === [16, 32, 8][frame]));
  }
  assert.equal(f.light.shadow.map.width, 8); assert.equal(f.light.shadow.map.texture.image[0].width, 16);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const type of [T.BasicShadowMap, T.PCFShadowMap]) {
  test(`native point shadows submit six captured cube faces before their depth comparison (type ${type})`, async t => {
    const f = pointFixture(t), faces = [];
    f.renderer.shadowMap.type = type;
    f.caster.onBeforeShadow = () => faces.push(f.renderer.getActiveCubeFace());
    await f.renderer.compileAsync(f.scene, f.camera);
    assert.equal(f.device.submissions.length, 0);
    f.renderer.render(f.scene, f.camera);
    assert.deepEqual(faces, [0, 1, 2, 3, 4, 5], 'each source callback sees its current cube face synchronously');
    assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getActiveCubeFace(), 0);
    await drain(f.renderer);
    const passes = targetPasses(f.device, 16, 16), casters = passes.filter(pass => pass.draws.length);
    assert.equal(casters.length, 6);
    assert.equal(passes.filter(pass => pass.desc.depthStencilAttachment.depthLoadOp === 'clear').length, 6);
    assert.deepEqual(casters.map(pass => pass.desc.depthStencilAttachment.view.baseArrayLayer), [0, 1, 2, 3, 4, 5]);
    assert.ok(passes.every(pass => pass.desc.depthStencilAttachment.view.dimension === '2d' &&
      pass.desc.depthStencilAttachment.view.arrayLayerCount === 1));
    const depth = casters[0].desc.depthStencilAttachment.view.texture;
    assert.equal(depth.depthOrArrayLayers, 6);
    assert.ok(casters.every(pass => pass.desc.depthStencilAttachment.view.texture === depth));
    const capturedCasters = nativeDraws(f.device).filter(draw =>
      draw.pipeline.vertex.module.code.includes('nativeShadowDeformation')).slice(0, 6);
    assert.equal(new Set(capturedCasters.map(draw => JSON.stringify(uniformValues(draw)))).size, 6,
      'the shared source camera contributes six separately captured face transforms');
    assert.ok(casters.every(pass => pass.draws[0].pipeline.vertex.module.code.includes('nativeShadowDeformation')));
    const receiver = receiverDraws(f.device)[0];
    assert.match(shader(receiver), /texture_depth_cube/); assert.match(shader(receiver), /textureSampleCompare/);
    assert.ok(textureResources(receiver).some(view => view.texture === depth && view.dimension === 'cube' &&
      view.aspect === 'depth-only'));
    assert.ok([...receiver.groups.values()].some(({group}) => group.layout.entries.some(entry =>
      entry.texture?.sampleType === 'depth' && entry.texture.viewDimension === 'cube')));
    const commands = f.device.submissions.flat(2);
    const receiverPass = commands.find(pass => pass.draws?.some(draw => shader(draw).includes('nativeShadowReceiver')));
    assert.ok(casters.every(pass => commands.indexOf(pass) < commands.indexOf(receiverPass)));
    assert.equal(f.light.shadow.map.texture.renderTarget, null, 'native admission does not rewrite source cube ownership');
    f.light.shadow.autoUpdate = false;
    f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
    assert.equal(targetPasses(f.device, 16, 16).filter(pass => pass.draws.length).length, 6, 'frozen point shadows retain all six faces');
    f.light.shadow.needsUpdate = true;
    f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
    assert.equal(targetPasses(f.device, 16, 16).filter(pass => pass.draws.length).length, 12);
    assert.equal(f.renderer._nodeCaptureBytes, 0); await f.renderer.waitForGPU();
  });
}

test('ordinary point-light materials use one native shadow owner and queued target faces retain their selection', async t => {
  const f = pointFixture(t);
  f.receiver.material = new T.MeshStandardMaterial({color: 0x706050});
  f.caster.material = new T.MeshBasicMaterial({color: 0xc07040});
  f.noncaster.material = new T.MeshBasicMaterial({color: 0x4070c0});
  const target = new T.CubeRenderTarget(16);
  target.depthTexture = new T.CubeDepthTexture(16);
  await f.renderer.init();
  for (const face of [4, 1, 5]) {
    f.renderer.setRenderTarget(target, face); f.renderer.render(f.scene, f.camera);
  }
  f.renderer.setRenderTarget(null); await drain(f.renderer);
  const sampled = nativeDraws(f.device).filter(draw => shader(draw).includes('texture_depth_cube'));
  assert.equal(sampled.length, 3, 'ordinary Standard materials compile into native cube-depth receivers');
  const parents = f.device.passes.filter(pass => pass.draws.some(draw => shader(draw).includes('texture_depth_cube')));
  assert.deepEqual(parents.map(pass => pass.desc.depthStencilAttachment.view.baseArrayLayer), [4, 1, 5]);
  assert.ok(parents.every(pass => pass.desc.colorAttachments[0].view.baseArrayLayer ===
    pass.desc.depthStencilAttachment.view.baseArrayLayer));
  assert.equal(f.renderer.getActiveCubeFace(), 0);
  for (const face of [-1, .5, 6]) assert.throws(() => f.renderer.setRenderTarget(target, face));
  assert.throws(() => f.renderer.setRenderTarget(new T.RenderTarget(16, 16), 1));
  assert.throws(() => f.renderer.setRenderTarget(null, 1));
  assert.throws(() => f.renderer.setRenderTarget(target, 0, 1));
});

test('throwing point-shadow callbacks restore the parent cube face and preserve earlier accepted faces', async t => {
  const f = pointFixture(t), target = new T.CubeRenderTarget(16);
  target.depthTexture = new T.CubeDepthTexture(16);
  await f.renderer.init(); f.renderer.setRenderTarget(target, 4);
  f.receiver.renderOrder = -1;
  f.scene.name = 'Point shadow parent';
  const before = {autoClear: f.renderer.autoClear, color: f.renderer.getClearColor(new T.Color()).clone(),
    alpha: f.renderer.getClearAlpha(), layers: f.light.shadow.camera.layers.mask};
  const failure = new Error('point face callback failed');
  const faces = [];
  f.caster.onBeforeShadow = () => {
    const face = f.renderer.getActiveCubeFace(); faces.push(face);
    if (face === 2) throw failure;
  };
  assert.throws(() => f.renderer.render(f.scene, f.camera), error => error === failure);
  assert.deepEqual(faces, [0, 1, 2]);
  assert.equal(f.renderer.getRenderTarget(), target); assert.equal(f.renderer.getActiveCubeFace(), 4);
  assert.equal(f.renderer.autoClear, before.autoClear); assert.equal(f.renderer.getClearAlpha(), before.alpha);
  assert.deepEqual(f.renderer.getClearColor(new T.Color()), before.color);
  assert.equal(f.scene.name, 'Point shadow parent'); assert.equal(f.scene.overrideMaterial, null);
  assert.equal(f.light.shadow.camera.layers.mask, before.layers);
  assert.equal(f.renderer.getRenderObjectFunction(), null);
  await drain(f.renderer);
  const accepted = targetPasses(f.device, 16, 16).filter(pass => pass.draws.length);
  assert.deepEqual(accepted.map(pass => pass.desc.depthStencilAttachment.view.baseArrayLayer), [0, 1],
    'source face draws accepted before the throw remain ordered; the parent was never accepted');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native directional PCF submits only visible casters before sampling their depth attachment', async t => {
  const f = fixture(t);
  const hidden = new T.Mesh(f.caster.geometry, f.casterMaterial);
  hidden.castShadow = true; hidden.visible = false; f.scene.add(hidden);
  const otherLayer = new T.Mesh(f.caster.geometry, f.casterMaterial);
  otherLayer.castShadow = true; otherLayer.layers.set(1); f.scene.add(otherLayer);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.device.submissions.length, 0, 'compilation does not render shadow maps');
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const passes = targetPasses(f.device), shadowDraws = passes.flatMap(pass => pass.draws);
  assert.equal(shadowDraws.length, 1, 'noncasters, receivers, invisible objects and unmatched layers do not cast');
  assert.match(shadowDraws[0].pipeline.vertex.module.code, /nativeShadowDeformation/);
  const {frontFace, cullMode} = shadowDraws[0].pipeline.primitive;
  assert.ok(frontFace === 'cw' && cullMode === 'back' || frontFace === 'ccw' && cullMode === 'front',
    'default source caster side is inverted for PCF');
  const receiver = receiverDraws(f.device)[0]; assert.ok(receiver);
  const depth = passes.find(pass => pass.draws.length).desc.depthStencilAttachment.view.texture;
  assert.ok(textureResources(receiver).some(resource => resource.texture === depth), 'receiver borrows the actual shadow depth allocation');
  assert.ok(entries(receiver).some(entry => entry.resource?.compare === 'less-equal'));
  assert.match(shader(receiver), /textureSampleCompare/);
  const commands = f.device.submissions.flat(2);
  assert.ok(commands.indexOf(passes[0]) < commands.findIndex(pass => pass.draws?.some(draw => shader(draw).includes('nativeShadowReceiver'))));
  assert.equal(f.renderer.info.f3d.presentedRenders, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native shadow and visible deformation borrow each queued compute allocation without stale graphics uploads', async t => {
  const f = fixture(t); recordCompute(f.device);
  const count = f.caster.geometry.attributes.position.count, attribute = new T.StorageBufferAttribute(count * 2, 4);
  const storage = N.storage(attribute, 'vec4', attribute.count);
  const index = N.instanceIndex.mul(N.uint(count)).add(N.vertexIndex);
  f.casterMaterial.positionNode = storage.element(index).xyz;
  f.caster.count = 2;
  const kernel = N.Fn(() => { storage.element(N.instanceIndex).addAssign(N.vec4(0)); })().compute(attribute.count);
  attribute.array.fill(.125); await f.renderer.init();
  const first = f.renderer.compute(kernel); f.renderer.render(f.scene, f.camera);
  attribute.array.fill(.625); attribute.needsUpdate = true; f.caster.count = 1;
  f.renderer._nodes.nodeFrame.update();
  const second = f.renderer.compute(kernel); f.renderer.render(f.scene, f.camera);
  attribute.array.fill(99); f.caster.count = 99;
  await Promise.all([first, second, drain(f.renderer)]);
  const buffer = captureComputeStorage(f.device, attribute).resolve().buffer;
  const draws = nativeDraws(f.device).filter(draw => storageResources(draw).some(resource => resource.buffer === buffer));
  assert.equal(draws.length, 4, 'each queued frame has a shadow draw and its visible draw');
  assert.deepEqual(draws.map(draw => draw.args[1]), [2, 2, 1, 1]);
  assert.deepEqual(draws.map(draw => new Float32Array(draw.contents.get(buffer).buffer)[0]), [.125, .125, .625, .625]);
  assert.equal(targetPasses(f.device).flatMap(pass => pass.draws).length, 2);
  assert.equal(f.device.writes.filter(write => write.buffer === buffer).length, 2, 'only captured compute versions upload');
  assert.ok(f.device.computePasses.every(pass => [...pass.groups.values()].some(group =>
    group.entries.some(entry => entry.resource?.buffer === buffer))));
  const commands = f.device.submissions.flat(2), shadowPasses = targetPasses(f.device).filter(pass => pass.draws.length);
  for (let index = 0; index < 2; index++) assert.ok(commands.indexOf(f.device.computePasses[index]) < commands.indexOf(shadowPasses[index]));
  assert.equal(f.device.buffers.some(candidate => candidate.usage & 1), false, 'shadow deformation requires no readback allocation');
  assert.equal(f.renderer._nodeCaptureBytes, 0); await f.renderer.waitForGPU();
});

test('native shadow refresh preserves source callback identity, alpha cutoff and frozen autoUpdate', async t => {
  const f = fixture(t), events = [], pixels = new Uint8Array([220, 90, 30, 255, 220, 90, 30, 0]);
  // Source before-updates occur at each draw, so put the receiver before the
  // visible caster to observe its after-shadow mutation in that later capture.
  f.receiver.renderOrder = -1;
  const map = new T.DataTexture(pixels, 2, 1);
  map.minFilter = map.magFilter = T.NearestFilter; map.needsUpdate = true;
  f.casterMaterial.map = map; f.casterMaterial.alphaTest = .5;
  const callback = kind => function (...args) {
    events.push({kind, object: this, args, cutoff: args[5].alphaTest, version: args[5].version});
    f.deformation.value = kind === 'before' ? .3125 : .8125;
  };
  f.caster.onBeforeShadow = callback('before'); f.caster.onAfterShadow = callback('after');
  f.light.shadow.autoUpdate = false; f.light.shadow.needsUpdate = true;
  await f.renderer.compileAsync(f.scene, f.camera); assert.equal(events.length, 0);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(events.map(event => event.kind), ['before', 'after'], 'source callbacks run synchronously once around capture');
  // r186 ShadowNode only clears needsUpdate when the depth version stays
  // unchanged across updateShadow. The first draw initializes the depth image.
  assert.equal(f.light.shadow.map.depthTexture.version, 2);
  assert.equal(f.light.shadow.needsUpdate, true);
  for (const event of events) {
    assert.equal(event.object, f.caster);
    assert.equal(event.args[0], f.renderer); assert.equal(event.args[1], f.caster);
    assert.equal(event.args[2], f.light.shadow.camera); assert.equal(event.args[3], f.light.shadow.camera);
    assert.equal(event.args[4], f.caster.geometry); assert.equal(event.args[5].isShadowPassMaterial, true);
    assert.notEqual(event.args[5], f.casterMaterial); assert.equal(event.args[6], null);
  }
  assert.equal(events[0].args[5], events[1].args[5], 'both callbacks receive the same source shadow material');
  await drain(f.renderer);
  const originalMap = f.light.shadow.map;
  const first = targetPasses(f.device).flatMap(pass => pass.draws)[0];
  assert.match(shader(first), /discard/);
  assert.ok(textureResources(first).some(resource => resource.texture.pixels?.every((value, index) => value === pixels[index])));
  const deformed = nativeDraws(f.device).filter(draw => draw.pipeline.vertex.module.code.includes('nativeShadowDeformation'));
  assert.equal(deformed.length, 2);
  assert.ok(uniformValues(deformed[0]).includes(.3125), 'before-shadow mutation reaches the shadow capture');
  assert.ok(uniformValues(deformed[1]).includes(.8125), 'after-shadow mutation reaches the later visible capture');
  f.deformation.value = .75; f.caster.position.x = 1;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(targetPasses(f.device).flatMap(pass => pass.draws).length, 2);
  assert.equal(f.light.shadow.needsUpdate, false);
  assert.equal(f.light.shadow.map.depthTexture.version, 2);
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(targetPasses(f.device).flatMap(pass => pass.draws).length, 2, 'autoUpdate=false preserves the previous map');
  assert.equal(events.length, 4); assert.equal(f.light.shadow.map, originalMap);
  f.light.shadow.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(targetPasses(f.device).flatMap(pass => pass.draws).length, 3);
  assert.deepEqual(events.map(event => event.kind), ['before', 'after', 'before', 'after', 'before', 'after']);
  assert.deepEqual(events.map(e => [e.cutoff, e.version]), [[0, 0], [.5, 1], [.5, 1], [.5, 1], [.5, 1], [.5, 1]],
    'only the source renderObject cutoff transition advances the shared shadow material version');
  assert.equal(f.light.shadow.needsUpdate, false); assert.equal(f.caster.material, f.casterMaterial);
  assert.equal(receiverDraws(f.device).length, 4); assert.equal(f.renderer._nodeCaptureBytes, 0);
  f.casterMaterial.alphaTest = 0; f.light.shadow.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(events.slice(6).map(e => [e.cutoff, e.version]), [[.5, 1], [0, 2]]);
  assert.doesNotMatch(shader(targetPasses(f.device).flatMap(pass => pass.draws).at(-1)), /discard/);
});

for (const tiled of [false, true])
test(`throwing source shadow callbacks restore the parent renderer, scene and camera state (tiled=${tiled})`, async t => {
  const f = fixture(t), background = new T.Color(.1, .2, .3), target = new T.RenderTarget(48, 24);
  if (tiled) {
    const tiles = new TileShadowNode(f.light);
    f.light.shadow.shadowNode = tiles;
    t.after(() => tiles.dispose());
  }
  f.scene.name = 'Original parent scene'; f.scene.background = background;
  f.receiver.renderOrder = -1; f.camera.layers.enable(2);
  f.renderer.setRenderTarget(target); f.renderer.setClearColor(0x285a8e, .375);
  f.renderer.toneMapping = T.NeutralToneMapping; f.renderer.toneMappingExposure = .75;
  f.renderer.setScissorTest(true);
  const original = {target: f.renderer.getRenderTarget(), renderObject: f.renderer.getRenderObjectFunction(),
    override: f.scene.overrideMaterial, name: f.scene.name, layers: f.light.shadow.camera.layers.mask,
    clearColor: f.renderer.getClearColor(new T.Color()).clone(), clearAlpha: f.renderer.getClearAlpha(),
    autoClear: f.renderer.autoClear, toneMapping: f.renderer.toneMapping,
    exposure: f.renderer.toneMappingExposure, scissorTest: f.renderer.getScissorTest()};
  const failure = new Error('source before-shadow failed'); let before = 0, after = 0;
  f.caster.onBeforeShadow = (_renderer, _object, _camera, shadowCamera) => {
    before++; assert.notEqual(f.renderer.getRenderTarget(), target);
    assert.equal(f.scene.overrideMaterial.isShadowPassMaterial, true);
    assert.equal(shadowCamera.layers.mask, f.camera.layers.mask); throw failure;
  };
  f.caster.onAfterShadow = () => { after++; };
  await f.renderer.init();
  assert.throws(() => f.renderer.render(f.scene, f.camera), error => error === failure);
  await drain(f.renderer);
  assert.equal(before, 1); assert.equal(after, 0);
  assert.equal(f.renderer.getRenderTarget(), original.target);
  assert.equal(f.renderer.getRenderObjectFunction(), original.renderObject);
  assert.equal(f.scene.overrideMaterial, original.override); assert.equal(f.scene.name, original.name);
  assert.equal(f.scene.background, background); assert.equal(f.light.shadow.camera.layers.mask, original.layers);
  if (tiled) for (const view of f.light.shadow.shadowNode.cameraArray.cameras) assert.equal(view.layers.mask, original.layers);
  assert.deepEqual(f.renderer.getClearColor(new T.Color()), original.clearColor);
  assert.equal(f.renderer.getClearAlpha(), original.clearAlpha); assert.equal(f.renderer.autoClear, original.autoClear);
  assert.equal(f.renderer.toneMapping, original.toneMapping); assert.equal(f.renderer.toneMappingExposure, original.exposure);
  assert.equal(f.renderer.getScissorTest(), original.scissorTest);
  assert.equal(f.device.submissions.length, 0); assert.equal(f.acquired(), 0);
  assert.equal(f.renderer.info.f3d.presentedRenders, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('source shadow callbacks cannot overwrite a target already sampled by the pending parent', async t => {
  const f = fixture(t), target = new T.RenderTarget(2, 2, {depthBuffer: false});
  const initial = new Uint8Array([220, 30, 70, 255, 30, 180, 220, 255, 40, 200, 80, 255, 220, 180, 30, 255]);
  f.noncaster.material.colorNode = N.texture(target.texture).rgb.mul(N.uniform(1).setName('earlierShadowTargetRead'));
  f.noncaster.renderOrder = -2; f.noncaster.frustumCulled = false; f.receiver.renderOrder = -1;
  await f.renderer.init(); await f.renderer.writeRenderTargetPixelsAsync(target, initial);
  const uploaded = f.device.textureWrites.at(-1).destination.texture;
  const writes = f.device.textureWrites.filter(write => write.destination.texture === uploaded).length;
  let rejection, callbacks = 0;
  f.caster.onBeforeShadow = () => {
    callbacks++;
    const pending = f.renderer._pending.length;
    rejection = f.renderer.writeRenderTargetPixelsAsync(target, new Uint8Array(16).fill(99))
      .then(() => null, error => error);
    assert.equal(f.renderer._pending.length, pending, 'rejected transfer adds no FIFO request');
    assert.equal(f.device.textureWrites.filter(write => write.destination.texture === uploaded).length, writes);
  };
  f.renderer.render(f.scene, f.camera);
  assert.equal(callbacks, 1); assert.equal((await rejection)?.code, 'THREE_NODE_PROGRAM_SHADOW');
  await drain(f.renderer);
  const earlier = nativeDraws(f.device).find(draw => shader(draw).includes('earlierShadowTargetRead'));
  assert.ok(earlier);
  assert.ok(textureResources(earlier).some(resource => resource.texture === uploaded));
  assert.deepEqual(uploaded.pixels, initial, 'earlier draw keeps the preseeded target contents');
  assert.equal(f.device.textureWrites.filter(write => write.destination.texture === uploaded).length, writes);
  assert.equal(targetPasses(f.device).flatMap(pass => pass.draws).length, 1);
  assert.equal(f.renderer.info.f3d.presentedRenders, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a generated skyscraper keeps its procedural facade, environment and SunLight shadow graph', async t => {
  const {scene, renderer, camera, device} = fixture(t);
  scene.clear();
  camera.position.set(120, 95, 155); camera.lookAt(0, 58, 0);
  camera.far = 20000; camera.updateProjectionMatrix();
  const sun = new SunLight(0xffffff, 2); sun.position.set(-4, 10, 8); sun.castShadow = true;
  sun.shadow.mapSize.set(64, 64); sun.shadow.camera.far = 1000;
  renderer.library.addLight(SunLightNode, SunLight);
  renderer.toneMapping = T.ACESFilmicToneMapping;
  const environment = new T.DataTexture(new Uint16Array(336 * 64 * 4), 336, 64, T.RGBAFormat, T.HalfFloatType);
  environment.mapping = T.CubeUVReflectionMapping;
  environment.colorSpace = T.LinearSRGBColorSpace;
  environment.minFilter = environment.magFilter = T.LinearFilter;
  environment.needsUpdate = true;
  scene.environment = environment;
  const material = createSkyscraperMaterial(N.uniform(new T.Color(0xc6c0b2)));
  const tower = new SkyscraperGenerator({seed: 7, totalHeight: 100, footprint: {width: 34, depth: 28}}, material).build();
  tower.castShadow = tower.receiveShadow = true;
  scene.add(sun, tower);
  await renderer.init();
  renderer.render(scene, camera); await drain(renderer);
  const draw = nativeDraws(device).find(draw => shader(draw).includes('textureSampleCompare'));
  assert.ok(draw);
  assert.ok(textureResources(draw).some(resource => resource.texture.width === 336));
  assert.equal(renderer.info.f3d.presentedRenders, 1);

  const bounded = fixture(t, createWebGPURendererClass(T, {nodePrograms: {maxNodes: 8192}}));
  bounded.renderer.library.addLight(SunLightNode, SunLight);
  bounded.renderer.toneMapping = renderer.toneMapping;
  await bounded.renderer.init();
  assert.throws(() => bounded.renderer.render(scene, camera), {code: 'THREE_NODE_PROGRAM_LIMIT'});
  assert.equal(bounded.renderer._nodeCaptureBytes, 0);
});

test('real SunLight cascades share one atlas and ordinary ShadowMaterial receives both source shadows', async t => {
  const f = fixture(t); f.scene.remove(f.light, f.light.target, f.noncaster);
  const sun = new SunLight(0xffffff, 2); sun.position.set(-4, 10, 8); sun.castShadow = true;
  sun.shadow.mapSize.set(64, 32); sun.shadow.camera.far = 20; f.scene.add(sun);
  f.renderer.library.addLight(SunLightNode, SunLight);
  const shadowMaterial = new T.ShadowMaterial({color: 0x5d6568, opacity: .3});
  f.receiver.material = shadowMaterial; f.receiver.rotation.x = -Math.PI / 2; f.receiver.position.set(0, -.5, 0);
  f.caster.count = 2;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.device.submissions.length, 0);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const passes = targetPasses(f.device, 128, 32), drawn = passes.filter(pass => pass.draws.length);
  assert.equal(drawn.length, 2, 'both source cascades produce native passes');
  assert.deepEqual(drawn.map(pass => pass.draws.length), [1, 1]);
  assert.deepEqual(drawn.map(pass => pass.draws[0].args[1]), [2, 2], 'ordinary Mesh.count is retained in both cascades');
  const depth = drawn[0].desc.depthStencilAttachment.view.texture;
  assert.equal(drawn[1].desc.depthStencilAttachment.view.texture, depth);
  for (let index = 0; index < 2; index++) {
    const tile = sun.shadow.getViewport(index);
    const expected = [64 * tile.x, 32 - 32 * (tile.y + tile.w), 64 * tile.z, 32 * tile.w];
    assert.deepEqual(drawn[index].viewport.slice(0, 4), expected);
    assert.equal(drawn[index].desc.depthStencilAttachment.depthLoadOp, 'load', 'a cascade preserves the other tile');
  }
  assert.equal(passes.filter(pass => pass.desc.depthStencilAttachment.depthLoadOp === 'clear').length, 1, 'source atlas is cleared once');
  const receivers = nativeDraws(f.device).filter(draw => textureResources(draw).some(resource => resource.texture === depth));
  assert.equal(receivers.length, 1); assert.match(shader(receivers[0]), /textureSampleCompare/);
  assert.ok(receivers[0].pipeline.fragment.targets[0].blend, 'ShadowMaterial keeps its transparent receiver blending');
  assert.equal(f.receiver.material, shadowMaterial); assert.equal(sun.shadow.map.width, 128); assert.equal(sun.shadow.map.height, 32);
  assert.equal(f.renderer.info.f3d.presentedRenders, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const cascades of [false, true]) test(`queued ${cascades ? 'SunLight atlas' : 'directional shadow'} resizes retain each accepted depth generation`, async t => {
  const f = fixture(t);
  let light = f.light;
  if (cascades) {
    f.scene.remove(light, light.target);
    light = new SunLight(0xffffff, 2); light.position.set(-4, 10, 8); light.castShadow = true;
    light.shadow.mapSize.set(32, 16); light.shadow.camera.far = 20;
    f.scene.add(light); f.renderer.library.addLight(SunLightNode, SunLight);
  }
  await f.renderer.compileAsync(f.scene, f.camera);
  const map = light.shadow.map, depthTexture = map.depthTexture;
  const sizes = [[32, 16], [64, 32], [32, 16]];
  for (const [width, height] of sizes) {
    light.shadow.mapSize.set(width, height);
    f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
    assert.equal(light.shadow.map, map); assert.equal(map.depthTexture, depthTexture);
  }
  assert.equal(f.renderer._targets.size, 3, 'all accepted map generations remain live before the FIFO drains');
  await drain(f.renderer); await f.renderer.waitForGPU();
  const receivers = receiverDraws(f.device);
  assert.equal(receivers.length, 3);
  const depths = receivers.map(draw => textureResources(draw).find(resource => resource.texture.format.startsWith('depth')).texture);
  assert.deepEqual(depths.map(texture => [texture.width, texture.height]), sizes.map(([width, height]) => [width * (cascades ? 2 : 1), height]));
  assert.equal(new Set(depths).size, 3, 'returning to an earlier size does not alias its queued contents');
  const commands = f.device.submissions.flat(2);
  for (const depth of depths) {
    const writers = f.device.passes.filter(pass => pass.desc.depthStencilAttachment?.view?.texture === depth && pass.draws.length);
    assert.equal(writers.length, cascades ? 2 : 1);
    const reader = commands.findIndex(pass => pass.draws?.some(draw => textureResources(draw).some(resource => resource.texture === depth)));
    assert.ok(writers.every(pass => commands.indexOf(pass) < reader));
  }
  assert.ok(depths.slice(0, 2).every(texture => texture.destroyed)); assert.notEqual(depths[2].destroyed, true);
  assert.equal(f.renderer._targets.size, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer.info.f3d.presentedRenders, 3);
});

test('explicit shadow target resize or disposal still invalidates every queued generation', async t => {
  for (const change of [map => map.dispose(), map => map.setSize(128, 64)]) {
    const f = fixture(t);
    await f.renderer.compileAsync(f.scene, f.camera);
    f.renderer.render(f.scene, f.camera);
    f.light.shadow.mapSize.set(64, 32); f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
    assert.equal(f.renderer._targets.size, 2);
    change(f.light.shadow.map);
    await assert.rejects(drain(f.renderer), {code: 'THREE_TARGET_STALE'});
    assert.equal(f.renderer.info.f3d.presentedRenders, 0);
    assert.equal(f.renderer._targets.size, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  }
});

test('hidden H7 source skins do not poison their captured visible computed sibling', async t => {
  const f = fixture(t), character = new T.Group(); character.name = 'Character';
  f.scene.remove(f.caster); character.add(f.caster); f.scene.add(character);
  const originalMaterial = new T.MeshPhysicalMaterial(), originalGeometry = new T.BufferGeometry();
  const source = new T.SkinnedMesh(originalGeometry, originalMaterial);
  source.name = 'Original source skin'; source.visible = false; source.castShadow = true;
  const hiddenAccess = () => { throw new Error('hidden source render state was inspected'); };
  source.onBeforeRender = source.onAfterRender = source.onBeforeShadow = source.onAfterShadow = hiddenAccess;
  Object.defineProperty(source, 'geometry', {configurable: true, get: hiddenAccess});
  Object.defineProperty(source, 'material', {configurable: true, get: hiddenAccess});
  character.add(source);
  let updates = 0;
  f.material.colorNode = f.material.colorNode.mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  assert.equal(updates, 1); assert.equal(f.acquired(), 0);
  source.visible = true;
  await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.presentedRenders, 1, 'later visibility cannot change an accepted parent or shadow pass');
  assert.equal(targetPasses(f.device).flatMap(pass => pass.draws).length, 1);
  assert.equal(receiverDraws(f.device).length, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
  Object.defineProperty(source, 'geometry', {configurable: true, writable: true, value: f.caster.geometry});
  Object.defineProperty(source, 'material', {configurable: true, writable: true, value: originalMaterial});
  source.onBeforeRender = T.Object3D.prototype.onBeforeRender; source.onAfterRender = T.Object3D.prototype.onAfterRender;
  source.onBeforeShadow = T.Object3D.prototype.onBeforeShadow; source.onAfterShadow = T.Object3D.prototype.onAfterShadow;
  const submissions = f.device.submissions.length;
  f.renderer._nodes.nodeFrame.update();
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_OBJECT'});
  assert.equal(updates, 1, 'new visible unsupported source is rejected before application draw updates');
  assert.equal(f.device.submissions.length, submissions); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('pre-init computeAsync advances source frame one before its first frame-updated uniform', async t => {
  const f = fixture(t), clock = animationHost(f.renderer), updates = [];
  recordCompute(f.device);
  const attribute = new T.StorageBufferAttribute(1, 1), output = N.storage(attribute, 'float', 1);
  let kernel;
  const value = N.uniform(0).onFrameUpdate(frame => {
    assert.equal(frame.renderer, f.renderer);
    // Pinned NodeManager.updateForCompute uses getNodeFrame() defaults for
    // ordinary updates; only before/after updates receive the compute node.
    for (const key of ['compute', 'scene', 'object', 'camera', 'material']) assert.equal(frame[key], null);
    updates.push(frame.frameId); return frame.frameId + .125;
  });
  kernel = N.Fn(() => { output.element(0).assign(value); })().compute(1);
  t.after(() => kernel.dispose());
  assert.equal(f.renderer.initialized, false);
  await f.renderer.computeAsync(kernel); await drain(f.renderer);
  assert.equal(f.renderer.initialized, true);
  assert.equal(f.renderer.info.frame, 1); assert.equal(f.renderer._nodes.nodeFrame.frameId, 1);
  assert.deepEqual(updates, [1]); assert.equal(value.value, 1.125);
  assert.equal(f.device.computePasses.length, 1);
  const uniforms = [...f.device.computePasses[0].groups.values()].flatMap(group => group.entries)
    .filter(entry => entry.resource.buffer?.usage & 64)
    .flatMap(entry => [...new Float32Array(entry.resource.buffer.data)]);
  assert.ok(uniforms.includes(1.125), 'the first submitted kernel receives the updated source uniform');
  assert.equal(clock.pending, 1); assert.equal(f.renderer.getAnimationLoop(), null);
  f.renderer.compute(kernel);
  assert.deepEqual(updates, [1], 'another compute in the same frame does not repeat a frame update');
  clock.tick(16); f.renderer.compute(kernel);
  assert.equal(f.renderer.info.frame, 2); assert.deepEqual(updates, [1, 2]);
  assert.equal(f.device.computePasses.length, 3);
  f.renderer.dispose(); assert.equal(clock.pending, 0);
});

test('explicit compileComputeAsync keeps the source clock and replacement animation callbacks running', async t => {
  const f = fixture(t), clock = animationHost(f.renderer), callbacks = [], updates = [];
  recordCompute(f.device);
  let release, entered;
  const held = new Promise(resolve => { release = resolve; });
  const compiling = new Promise(resolve => { entered = resolve; });
  t.after(release);
  const createPipeline = f.device.createComputePipelineAsync;
  f.device.createComputePipelineAsync = async descriptor => {
    entered(); await held; return createPipeline(descriptor);
  };
  const attribute = new T.StorageBufferAttribute(1, 1), output = N.storage(attribute, 'float', 1);
  const value = N.uniform(0).onFrameUpdate(frame => { updates.push(frame.frameId); return frame.frameId; });
  const kernel = N.Fn(() => { output.element(0).assign(value); })().compute(1);
  t.after(() => kernel.dispose());
  await f.renderer.init();
  const compilation = f.renderer.compileComputeAsync(kernel); compilation.catch(() => {});
  await compiling;
  assert.ok(f.renderer._drain); assert.equal(f.device.computePasses.length, 0);
  clock.tick(16); assert.equal(f.renderer.info.frame, 2);
  await f.renderer.setAnimationLoop(time => { callbacks.push(['first', time]); });
  clock.tick(32);
  await f.renderer.setAnimationLoop(time => { callbacks.push(['replacement', time]); });
  clock.tick(48);
  await f.renderer.setAnimationLoop(null); clock.tick(64);
  assert.deepEqual(callbacks, [['first', 32], ['replacement', 48]]);
  assert.equal(f.renderer.info.frame, 5); assert.equal(clock.pending, 1);
  assert.deepEqual(updates, [1], 'host frames do not rerun the captured compilation updates');
  release(); await compilation; await drain(f.renderer);
  assert.equal(f.device.computePasses.length, 0, 'asynchronous compilation never dispatches the kernel');
  f.renderer.compute(kernel);
  assert.deepEqual(updates, [1, 5]); assert.equal(f.device.computePasses.length, 1);
  assert.equal(clock.pending, 1, 'settling compilation does not install a second host callback');
  f.renderer.dispose(); assert.equal(clock.pending, 0);
});


for (const kind of ['directional', 'spot']) test(`native VSM ${kind} shadows render source casters and both moment blur passes`, async t => {
  const f = fixture(t);
  f.renderer.shadowMap.type = T.VSMShadowMap;
  if (kind === 'spot') {
    f.scene.remove(f.light);
    f.light = new T.SpotLight(0xffffff, 30);
    f.light.position.set(-3, 4, 5); f.light.castShadow = true;
    f.light.shadow.mapSize.set(32, 16); f.light.shadow.camera.far = 30;
    f.scene.add(f.light, f.light.target);
  }
  f.light.shadow.radius = 2; f.light.shadow.blurSamples = 6;
  f.receiver.frustumCulled = false;
  const callbacks = [];
  f.receiver.onBeforeShadow = () => callbacks.push('receiver');
  f.caster.onBeforeShadow = () => callbacks.push('caster');
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.device.submissions.length, 0, 'compilation prepares but never runs the source shadow passes');
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(callbacks.sort(), ['caster', 'receiver'], 'VSM includes receive-only objects in the source shadow pass');
  const shadows = targetPasses(f.device).filter(pass => pass.draws.length);
  assert.equal(shadows.length, 1); assert.equal(shadows[0].draws.length, 2);
  assert.ok(shadows[0].draws.every(draw => draw.pipeline.primitive.cullMode === 'back'),
    'VSM preserves original FrontSide instead of flipping it like depth comparison shadows');
  assert.equal(f.light.shadow.map.depthTexture.compareFunction, null);
  const draws = nativeDraws(f.device);
  const vertical = draws.find(draw => shader(draw).includes('meanVertical'));
  const horizontal = draws.find(draw => shader(draw).includes('meanHorizontal'));
  assert.ok(vertical); assert.ok(horizontal);
  assert.equal(vertical.pipeline.fragment.targets[0].format, 'rg16float');
  assert.equal(horizontal.pipeline.fragment.targets[0].format, 'rg16float');
  const depth = shadows[0].desc.depthStencilAttachment.view.texture;
  assert.ok(textureResources(vertical).some(resource => resource.texture === depth));
  const verticalPass = f.device.passes.find(pass => pass.draws.some(draw => shader(draw).includes('meanVertical')));
  const horizontalPass = f.device.passes.find(pass => pass.draws.some(draw => shader(draw).includes('meanHorizontal')));
  assert.ok(textureResources(horizontal).some(resource => resource.texture === verticalPass.desc.colorAttachments[0].view.texture));
  const receiver = receiverDraws(f.device).at(-1);
  assert.ok(textureResources(receiver).some(resource => resource.texture === horizontalPass.desc.colorAttachments[0].view.texture));
  assert.ok(f.device.passes.indexOf(shadows[0]) < f.device.passes.indexOf(verticalPass));
  assert.ok(f.device.passes.indexOf(verticalPass) < f.device.passes.indexOf(horizontalPass));
  assert.ok(uniformValues(vertical).includes(6)); assert.ok(uniformValues(vertical).includes(2));
  f.light.shadow.autoUpdate = false;
  f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).filter(draw => shader(draw).includes('meanVertical')).length, 1,
    'frozen shadows keep their previous moment maps without replaying blur passes');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});


test('queued VSM resizes retain each depth and moment generation with independent blur parameters', async t => {
  const f = fixture(t); f.renderer.shadowMap.type = T.VSMShadowMap; f.receiver.frustumCulled = false;
  await f.renderer.compileAsync(f.scene, f.camera);
  const sizes = [[32, 16], [64, 32], [32, 16]], radii = [.375, 1.625, 2.875], samples = [3, 5, 7];
  for (let index = 0; index < sizes.length; index++) {
    f.light.shadow.mapSize.set(...sizes[index]); f.light.shadow.radius = radii[index];
    f.light.shadow.blurSamples = samples[index]; f.renderer._nodes.nodeFrame.update();
    f.renderer.render(f.scene, f.camera);
  }
  assert.equal(f.renderer._targets.size, 10, 'nine shadow generations plus the retained presentation target');
  f.light.shadow.mapSize.set(128, 64); f.light.shadow.radius = 99; f.light.shadow.blurSamples = 99;
  await drain(f.renderer); await f.renderer.waitForGPU();
  const vertical = nativeDraws(f.device).filter(draw => shader(draw).includes('meanVertical'));
  const horizontal = nativeDraws(f.device).filter(draw => shader(draw).includes('meanHorizontal'));
  const receivers = receiverDraws(f.device).filter(draw =>
    textureResources(draw).some(resource => resource.texture.format === 'rg16float'));
  const verticalPasses = f.device.passes.filter(pass => pass.draws.some(draw => shader(draw).includes('meanVertical')));
  const horizontalPasses = f.device.passes.filter(pass => pass.draws.some(draw => shader(draw).includes('meanHorizontal')));
  assert.equal(vertical.length, 3); assert.equal(horizontal.length, 3); assert.equal(receivers.length, 3);
  const depths = vertical.map(draw => textureResources(draw).find(resource => resource.texture.format.startsWith('depth')).texture);
  const verticalMaps = verticalPasses.map(pass => pass.desc.colorAttachments[0].view.texture);
  const horizontalMaps = horizontalPasses.map(pass => pass.desc.colorAttachments[0].view.texture);
  const commands = f.device.submissions.flat(2);
  for (const generations of [depths, verticalMaps, horizontalMaps]) {
    assert.deepEqual(generations.map(texture => [texture.width, texture.height]), sizes);
    assert.equal(new Set(generations).size, 3, 'returning to an earlier size does not reuse its queued allocation');
    assert.ok(generations.slice(0, 2).every(texture => texture.destroyed));
    assert.notEqual(generations[2].destroyed, true);
  }
  for (let index = 0; index < sizes.length; index++) {
    assert.ok(textureResources(horizontal[index]).some(resource => resource.texture === verticalMaps[index]));
    assert.ok(textureResources(receivers[index]).some(resource => resource.texture === horizontalMaps[index]));
    for (const draw of [vertical[index], horizontal[index]]) {
      const values = uniformValues(draw);
      assert.ok(values.includes(radii[index])); assert.ok(values.includes(samples[index]));
      assert.ok(sizes[index].every(size => values.includes(size)));
      assert.equal(values.includes(99), false, 'later edits cannot replace accepted blur uniforms');
    }
    const depthPass = commands.find(pass => pass.desc.depthStencilAttachment?.view?.texture === depths[index] && pass.draws.length);
    const receiverPass = commands.find(pass => pass.draws?.some(draw =>
      textureResources(draw).some(resource => resource.texture === horizontalMaps[index])));
    assert.ok(commands.indexOf(depthPass) < commands.indexOf(verticalPasses[index]));
    assert.ok(commands.indexOf(verticalPasses[index]) < commands.indexOf(horizontalPasses[index]));
    assert.ok(commands.indexOf(horizontalPasses[index]) < commands.indexOf(receiverPass));
  }
  assert.equal(f.renderer._targets.size, 4, 'only current shadow maps and the presentation target remain');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer.info.f3d.presentedRenders, 3);
});

test('explicit VSM moment disposal invalidates queued readers outside the source resize scope', async t => {
  const f = fixture(t); f.renderer.shadowMap.type = T.VSMShadowMap;
  const moments = new Set(), setTarget = f.renderer.setRenderTarget;
  f.renderer.setRenderTarget = function (target, ...args) {
    if (target?.texture.format === T.RGFormat) moments.add(target);
    return setTarget.call(this, target, ...args);
  };
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera);
  f.light.shadow.mapSize.set(64, 32); f.renderer._nodes.nodeFrame.update(); f.renderer.render(f.scene, f.camera);
  assert.equal(moments.size, 2);
  [...moments][1].dispose();
  await assert.rejects(drain(f.renderer), {code: 'THREE_TARGET_STALE'});
  assert.equal(f.renderer.info.f3d.presentedRenders, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native point shadows under VSM retain source cube comparison without moment passes', async t => {
  const f = pointFixture(t); f.renderer.shadowMap.type = T.VSMShadowMap; f.receiver.frustumCulled = false;
  const faces = []; f.receiver.onBeforeShadow = () => faces.push(f.renderer.getActiveCubeFace());
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(faces, [0, 1, 2, 3, 4, 5], 'global VSM includes receive-only objects on all six source faces');
  const passes = targetPasses(f.device, 16, 16).filter(pass => pass.draws.length);
  assert.equal(passes.length, 6); assert.ok(passes.every(pass => pass.draws.length === 2));
  assert.deepEqual(passes.map(pass => pass.desc.depthStencilAttachment.view.baseArrayLayer), faces);
  const depth = passes[0].desc.depthStencilAttachment.view.texture;
  assert.ok(passes.every(pass => pass.desc.depthStencilAttachment.view.texture === depth));
  const receiver = receiverDraws(f.device).at(-1);
  assert.match(shader(receiver), /texture_depth_cube/); assert.match(shader(receiver), /textureSampleCompare/);
  assert.ok(textureResources(receiver).some(resource => resource.texture === depth && resource.dimension === 'cube'));
  assert.equal(nativeDraws(f.device).some(draw => /meanVertical|meanHorizontal/.test(shader(draw))), false);
  assert.equal(f.device.passes.some(pass => pass.desc.colorAttachments?.some(attachment =>
    attachment.view?.texture.format === 'rg16float')), false, 'the DFG lookup is sampled but no moment target is rendered');
  assert.equal(f.renderer.shadowMap.type, T.VSMShadowMap); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native SunLight under VSM retains the source PCF cascade fallback without blurring the atlas', async t => {
  const f = fixture(t); f.scene.remove(f.light, f.light.target);
  f.renderer.shadowMap.type = T.VSMShadowMap; f.receiver.frustumCulled = false;
  const sun = new SunLight(0xffffff, 2); sun.position.set(-4, 10, 8); sun.castShadow = true;
  sun.shadow.mapSize.set(32, 16); sun.shadow.camera.far = 20;
  f.scene.add(sun); f.renderer.library.addLight(SunLightNode, SunLight);
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const passes = targetPasses(f.device, 64, 16), cascades = passes.filter(pass => pass.draws.length);
  assert.equal(cascades.length, 2); assert.ok(cascades.every(pass => pass.draws.length === 2));
  assert.equal(passes.filter(pass => pass.desc.depthStencilAttachment.depthLoadOp === 'clear').length, 1);
  const depth = cascades[0].desc.depthStencilAttachment.view.texture;
  assert.equal(cascades[1].desc.depthStencilAttachment.view.texture, depth);
  const receiver = receiverDraws(f.device).at(-1);
  assert.match(shader(receiver), /textureSampleCompare/);
  assert.ok(textureResources(receiver).some(resource => resource.texture === depth));
  assert.equal(nativeDraws(f.device).some(draw => /meanVertical|meanHorizontal/.test(shader(draw))), false);
  assert.equal(f.device.passes.some(pass => pass.desc.colorAttachments?.some(attachment =>
    attachment.view?.texture.format === 'rg16float')), false, 'the DFG lookup is sampled but no moment target is rendered');
  assert.equal(f.renderer.shadowMap.type, T.VSMShadowMap); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('ordinary material arrays cast each visible geometry group into the native shadow map', async t => {
  const f = fixture(t);
  f.receiver.material = new T.MeshStandardMaterial();
  f.noncaster.material = new T.MeshBasicMaterial();
  const materials = [0xe4002b, 0xff7f11].map(color => new T.MeshStandardMaterial({color, side: T.DoubleSide}));
  f.caster.material = materials;
  const box = f.caster.geometry = new T.BoxGeometry();
  for (const group of box.groups) group.materialIndex %= 2;
  materials.length = 3;
  box.addGroup(0, 6, 2); // The projected slot is empty and must not cast.
  f.scene.add(new T.HemisphereLight());
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  materials[1].visible = false;
  f.renderer._nodes.nodeFrame.frameId++;
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.ok(f.light.shadow.map);
  const passes = targetPasses(f.device).filter(pass => pass.draws.length);
  assert.deepEqual(passes.map(pass => pass.draws.map(draw => draw.args[2]).sort((a, b) => a - b)),
    [[0, 6, 12, 18, 24, 30], [0, 12, 24]]);
  const maps = new Set(passes.map(pass => pass.desc.depthStencilAttachment.view.texture));
  assert.equal(nativeDraws(f.device).filter(draw => textureResources(draw).some(r => maps.has(r.texture))).length, 2);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('ordinary VSM materials select one native shadow owner and preserve explicit shadowSide', async t => {
  const f = fixture(t); f.renderer.shadowMap.type = T.VSMShadowMap; f.receiver.frustumCulled = false;
  f.receiver.material = new T.MeshStandardMaterial({color: 0x706050});
  f.caster.material = new T.MeshBasicMaterial({color: 0xc07040, shadowSide: T.BackSide});
  f.noncaster.material = new T.MeshBasicMaterial({color: 0x4070c0});
  await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const shadow = targetPasses(f.device).find(pass => pass.draws.length);
  assert.equal(shadow.draws.length, 2);
  assert.equal(shadow.draws.filter(draw => {
    const {frontFace, cullMode} = draw.pipeline.primitive;
    return frontFace === 'cw' && cullMode === 'back' || frontFace === 'ccw' && cullMode === 'front';
  }).length, 1, 'explicit BackSide casts from the opposite side of the default FrontSide receiver');
  const horizontal = f.device.passes.find(pass => pass.draws.some(draw => shader(draw).includes('meanHorizontal')));
  assert.ok(horizontal);
  const moments = horizontal.desc.colorAttachments[0].view.texture;
  const receivers = nativeDraws(f.device).filter(draw => textureResources(draw).some(resource => resource.texture === moments));
  assert.equal(receivers.length, 1, 'the ordinary Standard material samples the same native moment allocation');
  const visible = f.device.passes.find(pass => pass.draws.some(draw =>
    textureResources(draw).some(resource => resource.texture === moments)));
  assert.equal(visible.draws.length, 3);
  assert.ok(visible.draws.every(draw => draw.pipeline.vertex.entryPoint === 'main'),
    'all ordinary objects share the native shadow owner without a second fixed shadow pass');
  assert.equal(f.renderer.info.f3d.presentedRenders, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
});
