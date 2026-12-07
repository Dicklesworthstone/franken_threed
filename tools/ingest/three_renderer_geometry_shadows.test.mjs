/** Geometry compute and source shadow composition. The recording device models
 * deterministic storage writes to check command ordering and residency; it does
 * not execute WGSL or establish driver/pixel equivalence. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/src/Three.WebGPU.js';
import SourceNodeManager from '../../upstream/three.js/src/renderers/common/nodes/NodeManager.js';
import SourceRenderObjects from '../../upstream/three.js/src/renderers/common/RenderObjects.js';
import SourceRenderer from '../../upstream/three.js/src/renderers/common/Renderer.js';
import SourceWebGPUBackend from '../../upstream/three.js/src/renderers/webgpu/WebGPUBackend.js';
import SourceAttributes from '../../upstream/three.js/src/renderers/common/Attributes.js';
import SourceGeometries from '../../upstream/three.js/src/renderers/common/Geometries.js';
import {AttributeType} from '../../upstream/three.js/src/renderers/common/Constants.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const storage = pass => [...pass.groups.values()].flatMap(group => group.entries)
  .map(entry => entry.resource?.buffer).filter(buffer => buffer?.usage & 128);
const uniforms = pass => [...pass.groups.values()].flatMap(group => group.entries)
  .filter(entry => entry.resource?.buffer?.usage & 64).flatMap(({resource}) =>
    [...new Float32Array(resource.buffer.data, resource.offset ?? 0,
      (resource.size ?? resource.buffer.size - (resource.offset ?? 0)) / 4)]);
const draws = f => f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const generatedDraws = (f, gpu) => draws(f).filter(draw => draw.pipeline.vertex.buffers
  .some((layout, index) => layout && draw.streams.get(index) === gpu));
const firstX = (draw, gpu) => new Float32Array(draw.contents.get(gpu).buffer)[0];
const packets = f => f.captures.flatMap(frame => frame.draws ?? [])
  .filter(draw => draw.object === f.object);
const fragment = draw => draw.pipeline.fragment.module.code;
const textureViews = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource).filter(resource => resource?.texture);

function fixture(t, filter = 'PCFShadowMap') {
  const device = geometryDevice(), computes = [], events = [], captures = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.textures = [];
  device.createTexture = desc => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createSampler = desc => ({...desc});
  device.queue.writeTexture = () => {};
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
        computes.push(pass); events.push(pass.pipeline.compute.module.label);
        const [output, input] = storage(pass);
        if (pass.pipeline.compute.module.label === 'shadow-geometry-init') {
          new Uint8Array(output.data).set(new Uint8Array(input.data));
        } else {
          const words = new Float32Array(output.data), step = Math.max(...uniforms(pass));
          for (let offset = 0; offset < words.length; offset += 4) words[offset] += step;
        }
      } else if (pass.draws.length) {
        const code = fragment(pass.draws[0]);
        events.push(code.includes('meanVertical') ? 'vertical' : code.includes('meanHorizontal') ? 'horizontal'
          : pass.desc.depthStencilAttachment?.view?.texture.height === 16 ? 'shadow' : 'color');
      }
    }
    submit(commands);
  };
  let configuration;
  const canvas = {width: 96, height: 64, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [96, 64], format: configuration.format, usage: configuration.usage})
  })};
  const renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T[filter];
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1.5, .1, 30);
  camera.position.set(0, 1, 6); camera.lookAt(0, 0, 0);
  const material = new T.MeshStandardNodeMaterial();
  material.colorNode = N.uniform(new T.Color(.5, .375, .25)).setName('generatedShadowReceiver');
  const object = new T.Mesh(new T.PlaneGeometry(4, 4), material);
  object.receiveShadow = true; object.frustumCulled = false; object.renderOrder = -1;
  const caster = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial());
  caster.position.set(.25, .25, 1); caster.castShadow = true; caster.frustumCulled = false;
  const light = new T.DirectionalLight(0xffffff, 2); light.position.set(-3, 4, 5);
  light.castShadow = true; light.shadow.mapSize.set(32, 16);
  Object.assign(light.shadow.camera, {left: -4, right: 4, top: 4, bottom: -4, near: .1, far: 20});
  light.shadow.camera.updateProjectionMatrix(); scene.add(object, caster, light, light.target);
  const capture = renderer._captureNodeFrame;
  renderer._captureNodeFrame = function(request) {
    const frame = capture.call(this, request); if (frame) captures.push(frame); return frame;
  };
  t.after(() => { renderer.dispose(); object.geometry.dispose(); material.dispose(); caster.geometry.dispose(); caster.material.dispose(); });
  return {renderer, device, computes, events, captures, scene, camera, material, object, caster, light};
}

function generatedGeometry(f, custom) {
  const state = {builds: 0, initializations: 0, attributes: [], kernels: [], init: [],
    step: N.uniform(.125).setName('shadowGeometryStep')};
  const create = (geometry, renderer) => {
    const count = geometry.attributes.position.count, attribute = new T.StorageBufferAttribute(count, 3);
    const values = N.storage(attribute, 'vec3', count), base = N.storage(geometry.attributes.position, 'vec3', count);
    const init = N.Fn(() => { values.element(N.instanceIndex).assign(base.element(N.instanceIndex)); })()
      .compute(count).setName('shadow-geometry-init');
    const body = N.Fn(() => { values.element(N.instanceIndex).addAssign(N.vec3(state.step, 0, 0)); })();
    class GeneratedPositions extends T.ComputeNode {
      setup(builder) {
        if (builder.object) { state.builds++; builder.geometry.setAttribute('storagePosition', attribute); }
        return super.setup(builder);
      }
    }
    const kernel = custom ? new GeneratedPositions(body, [64, 1, 1]) : body.compute(count);
    kernel.count = count; kernel.name = 'shadow-geometry-step';
    kernel.onInit(() => { state.initializations++; renderer.compute(init); });
    state.attributes.push(attribute); state.kernels.push(kernel); state.init.push(init);
    if (!custom) { state.builds++; geometry.setAttribute('storagePosition', attribute); }
    return kernel;
  };
  f.material.geometryNode = custom ? create(f.object.geometry, f.renderer)
    : N.Fn(({geometry, renderer}) => create(geometry, renderer))();
  f.material.positionNode = N.attribute('storagePosition');
  return state;
}

/** Source RenderObjects/NodeManager and Renderer.compute own construction,
 * callbacks and initialization. Only GPU submission and nested scene projection
 * are recorded here. Separate fixtures prevent source shadow contexts from
 * leaking into the candidate's private effect-context owner. */
function sourcePrograms(t, f) {
  const previousUsage = globalThis.GPUBufferUsage;
  globalThis.GPUBufferUsage ??= {INDEX: 16};
  t.after(() => { if (previousUsage === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage = previousUsage; });
  const nodes = new SourceNodeManager(f.renderer, {createNodeBuilder: object => new T.WGSLNodeBuilder(object, f.renderer)});
  const lights = N.lights([f.light]), colorContext = {id: 1}, shadowContext = {id: 2}, blurContext = {id: 3};
  const shadows = [], blurs = [], dispatches = [], trace = [], initialized = new Set();
  nodes.nodeFrame = f.renderer._nodes.nodeFrame;
  const backend = new SourceWebGPUBackend(); backend.device = f.device;
  const geometryInfo = {memory: {geometries: 0}, render: {calls: 0},
    createAttribute() {}, createIndexAttribute() {}, createStorageAttribute() {}, destroyAttribute() {}};
  const attributes = new SourceAttributes({
    createAttribute: attribute => backend.attributeUtils.createAttribute(attribute, 32 | 8 | 4),
    createIndexAttribute: attribute => backend.attributeUtils.createAttribute(attribute, 16 | 8 | 4),
    createStorageAttribute: attribute => backend.attributeUtils.createAttribute(attribute, 128 | 32 | 8 | 4),
    updateAttribute: attribute => backend.attributeUtils.updateAttribute(attribute),
    destroyAttribute: attribute => backend.attributeUtils.destroyAttribute(attribute)
  }, geometryInfo);
  const geometries = new SourceGeometries(attributes, geometryInfo);
  const objects = new SourceRenderObjects(f.renderer, nodes, geometries, {delete() {}}, {deleteForRender() {}}, {});
  const use = (object = f.object, material = object.material, camera = f.camera, scene = f.scene, context = colorContext) => {
    object.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
    object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
    nodes.updateFog(scene); nodes.updateEnvironment(scene);
    const owner = objects.get(object, material, scene, camera, lights, context, null);
    return {object, owner, state: owner.getNodeBuilderState()};
  };
  const driver = {_initialized: true, _isDeviceLost: false, info: f.renderer.info, _nodes: nodes,
    inspector: {beginCompute() {}, finishCompute() {}},
    backend: {updateTimeStampUID() {}, getTimestampUID() { return 0; }, beginCompute() {}, finishCompute() {},
      compute(_nodes, node) { trace.push(node.name); dispatches.push({node, state: nodes.getForCompute(node)}); }},
    _pipelines: {has: node => initialized.has(node), delete: node => initialized.delete(node),
      getForCompute(node) { initialized.add(node); return nodes.getForCompute(node); }},
    _bindings: {deleteForCompute() {}, getForCompute: () => [],
      updateForCompute(node) {
        for (const group of nodes.getForCompute(node).bindings) for (const binding of group.bindings)
          if (binding.isStorageBuffer) attributes.update(binding.attribute, AttributeType.STORAGE);
      }}
  };
  driver.compute = (...args) => SourceRenderer.prototype.compute.apply(driver, args);
  f.renderer.compute = driver.compute;
  f.renderer.renderObject = (...args) => SourceRenderer.prototype.renderObject.apply(f.renderer, args);
  f.renderer.render = (scene, camera) => {
    const frame = nodes.nodeFrame, previous = frame.renderId; frame.renderId = ++f.renderer.info.calls;
    geometryInfo.render.calls++;
    try {
      if (scene !== f.scene) {
        trace.push(scene.material.name === 'VSMVertical' ? 'vertical' : 'horizontal');
        const current = use(scene, scene.material, camera, scene, blurContext);
        geometries.updateForRender(current.owner); blurs.push(current);
        return;
      }
      trace.push('shadow');
      const previousHandle = f.renderer._handleObjectFunction;
      f.renderer._handleObjectFunction = (object, material, scene, camera) => {
        assert.equal(material.geometryNode, null, 'source shadow overrides inherit positions without inheriting geometry compute');
        const current = use(object, material, camera, scene, shadowContext);
        geometries.updateForRender(current.owner); current.attributes = current.owner.getAttributes(); shadows.push(current);
      };
      try {
        for (const object of [f.object, f.caster].sort((a, b) => a.renderOrder - b.renderOrder))
          f.renderer.getRenderObjectFunction()(object, scene, camera, object.geometry, object.material, null, lights, null, null);
      } finally { f.renderer._handleObjectFunction = previousHandle; }
    } finally { frame.renderId = previous; }
  };
  t.after(() => { objects.dispose(); geometries.dispose(); });
  return {nodes, use, shadows, blurs, dispatches, trace,
    phase(compilation = false, selected = [f.object, f.caster]) {
      f.scene.updateMatrixWorld(); f.camera.updateMatrixWorld();
      nodes.nodeFrame.renderId = ++f.renderer.info.calls;
      geometryInfo.render.calls++;
      f.renderer._isPreCompiling = compilation;
      try {
        return selected.map(object => {
          const current = use(object);
          nodes.updateBefore(current.owner); geometries.updateForRender(current.owner); current.attributes = current.owner.getAttributes();
          nodes.updateForRender(current.owner); nodes.updateAfter(current.owner);
          return current;
        });
      } finally { f.renderer._isPreCompiling = false; }
    }
  };
}

function compareProgram(program, source) {
  assert.equal(canonical(program.vertex), canonical(source.vertexShader));
  assert.equal(canonical(program.fragment), canonical(source.fragmentShader));
}

for (const filter of ['BasicShadowMap', 'PCFShadowMap', 'VSMShadowMap'])
for (const custom of [false, true]) for (const cast of [false, true])
test((custom ? 'custom' : 'lazy') + ' geometry receives ' + filter + ' with source casting=' + cast, async t => {
  const reference = fixture(t, filter), candidate = fixture(t, filter);
  const expected = generatedGeometry(reference, custom), actual = generatedGeometry(candidate, custom);
  reference.object.castShadow = candidate.object.castShadow = cast;
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourcePrograms(t, reference), main = source.phase()[0];
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  assert.deepEqual(main.state.updateBeforeNodes.map(node => node.isComputeNode ? 'compute' : node.constructor.name),
    ['compute', 'ShadowNode']);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
  assert.equal(actual.initializations, expected.initializations); assert.equal(actual.initializations, 1);
  assert.equal(candidate.computes.length, source.dispatches.length); assert.equal(candidate.computes.length, 2);
  for (let i = 0; i < candidate.computes.length; i++)
    assert.equal(canonical(candidate.computes[i].pipeline.compute.module.code), canonical(source.dispatches[i].state.computeShader));
  const accepted = packets(candidate), color = accepted.find(draw => !draw.material.isShadowPassMaterial);
  compareProgram(color.binding.nodeProgram, main.state);
  const shadow = accepted.find(draw => draw.material.isShadowPassMaterial);
  assert.equal(!!shadow, cast || filter === 'VSMShadowMap');
  if (shadow) compareProgram(shadow.binding.nodeProgram, source.shadows.find(record => record.object === reference.object).state);
  const gpu = storage(candidate.computes[0])[0], generated = generatedDraws(candidate, gpu);
  assert.equal(generated.length, shadow ? 2 : 1);
  assert.deepEqual(generated.map(draw => firstX(draw, gpu)), generated.map(() => -1.875));
  assert.deepEqual(candidate.events, [...source.trace, 'color']);
  if (filter === 'VSMShadowMap') {
    const blurDraws = draws(candidate).filter(draw => /meanVertical|meanHorizontal/.test(fragment(draw)));
    assert.equal(blurDraws.length, 2);
    for (let i = 0; i < 2; i++) {
      assert.equal(canonical(blurDraws[i].pipeline.vertex.module.code), canonical(source.blurs[i].state.vertexShader));
      assert.equal(canonical(fragment(blurDraws[i])), canonical(source.blurs[i].state.fragmentShader));
    }
  }
  assert.ok(actual.attributes[0].array.every(value => value === 0), 'GPU deformation never overwrites the CPU attribute');
  assert.equal(candidate.scene.overrideMaterial, null); assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const filter of ['PCFShadowMap', 'VSMShadowMap']) for (const custom of [false, true])
test((custom ? 'custom' : 'lazy') + ' geometry retains queued ' + filter + ' storage and resize generations', async t => {
  const reference = fixture(t, filter), candidate = fixture(t, filter);
  const expected = generatedGeometry(reference, custom), actual = generatedGeometry(candidate, custom);
  reference.object.castShadow = candidate.object.castShadow = true;
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourcePrograms(t, reference), main = [];
  let release; const pending = new Promise(resolve => { release = resolve; });
  const create = candidate.device.createRenderPipelineAsync;
  candidate.device.createRenderPipelineAsync = async descriptor => { await pending; return create(descriptor); };
  t.after(release);
  for (const [width, step] of [[32, .125], [64, .375]]) {
    for (const [f, state] of [[reference, expected], [candidate, actual]]) {
      f.light.shadow.mapSize.set(width, 16); state.step.value = step; f.renderer._nodes.nodeFrame.update();
    }
    main.push(source.phase()[0]);
    candidate.renderer.render(candidate.scene, candidate.camera);
  }
  actual.step.value = 99; actual.attributes[0].array.fill(99);
  candidate.light.shadow.mapSize.set(128, 32);
  assert.ok(candidate.renderer._nodeCaptureBytes > 0, 'accepted packets retain leases while pipeline preparation waits');
  release(); await drain(candidate.renderer);
  const gpu = storage(candidate.computes[0])[0], generated = generatedDraws(candidate, gpu);
  assert.deepEqual(generated.map(draw => firstX(draw, gpu)), [-1.875, -1.875, -1.5, -1.5]);
  assert.ok(candidate.computes.every(pass => storage(pass)[0] === gpu));
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
  assert.equal(actual.initializations, expected.initializations); assert.equal(actual.initializations, 1);
  const colorPackets = packets(candidate).filter(draw => !draw.material.isShadowPassMaterial);
  colorPackets.forEach((packet, index) => compareProgram(packet.binding.nodeProgram, main[index].state));
  const receivers = generated.filter(draw => /fn D_GGX/.test(fragment(draw)));
  const shadowTextures = new Set(candidate.device.passes.filter(pass => pass.draws.length &&
    (filter === 'VSMShadowMap' ? fragment(pass.draws[0]).includes('meanHorizontal')
      : pass.desc.depthStencilAttachment?.view?.texture.height === 16))
    .map(pass => filter === 'VSMShadowMap' ? pass.desc.colorAttachments[0].view.texture
      : pass.desc.depthStencilAttachment.view.texture));
  assert.deepEqual(receivers.map(draw => textureViews(draw)
    .filter(view => shadowTextures.has(view.texture))
    .map(view => view.texture.width)), [[32], [64]]);
  assert.ok(actual.attributes[0].array.every(value => value === 99), 'unpublished CPU edits stay private to the application');
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
  // Source geometry disposal releases residency without replaying construction;
  // material disposal releases that construction. The shadow override must then
  // select the same replacement storage that the visible material selected.
  actual.attributes[0].array.fill(0);
  for (const f of [reference, candidate]) { f.object.geometry.dispose(); f.renderer._nodes.nodeFrame.update(); }
  expected.step.value = actual.step.value = .25;
  source.phase(); candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
  assert.equal(actual.initializations, 1);
  for (const f of [reference, candidate]) { f.material.dispose(); f.renderer._nodes.nodeFrame.update(); }
  const rebuilt = source.phase()[0];
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 2);
  assert.equal(actual.initializations, expected.initializations); assert.equal(actual.initializations, custom ? 1 : 2);
  const last = packets(candidate).slice(-2);
  compareProgram(last.find(draw => !draw.material.isShadowPassMaterial).binding.nodeProgram, rebuilt.state);
  const currentGPU = storage(candidate.computes.at(-1))[0];
  const latestDraws = generatedDraws(candidate, currentGPU).slice(-2);
  assert.equal(latestDraws.length, 2, 'rebuilt visible and shadow draws select the current generated allocation');
  assert.equal(/fn D_GGX/.test(fragment(latestDraws[0])), false);
  assert.equal(/fn D_GGX/.test(fragment(latestDraws[1])), true);
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const filter of ['PCFShadowMap', 'VSMShadowMap']) for (const custom of [false, true])
test((custom ? 'custom' : 'lazy') + ' compiled geometry preserves earlier ' + filter + ' caster ordering', async t => {
  const reference = fixture(t, filter), candidate = fixture(t, filter);
  const expected = generatedGeometry(reference, custom), actual = generatedGeometry(candidate, custom);
  for (const f of [reference, candidate]) {
    f.object.castShadow = true; f.object.renderOrder = 1;
    f.caster.material.dispose(); f.caster.material = new T.MeshStandardNodeMaterial();
    f.caster.receiveShadow = true; f.caster.renderOrder = -1;
  }
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourcePrograms(t, reference);
  // Source compileAsync preserves projection order; only render sorts the
  // earlier receiver ahead of the generated object.
  source.phase(true);
  await candidate.renderer.compileAsync(candidate.scene, candidate.camera);
  assert.equal(candidate.computes.length, 2); assert.equal(draws(candidate).length, 0);
  assert.equal(source.shadows.length, 0, 'source compilation skips shadows while preserving compute side effects');
  assert.equal(actual.initializations, expected.initializations); assert.equal(actual.initializations, 1);
  for (const [f, state] of [[reference, expected], [candidate, actual]]) {
    state.step.value = .375; f.renderer._nodes.nodeFrame.update();
  }
  source.trace.length = 0;
  const sourceDraws = source.phase(false, [reference.caster, reference.object]);
  candidate.events.length = 0;
  candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
  const gpu = storage(candidate.computes[0])[0];
  assert.deepEqual(generatedDraws(candidate, gpu).map(draw => firstX(draw, gpu)), [-1.875, -1.5],
    'an earlier receiver submits the previous generated positions to the shadow before the later color draw advances compute');
  assert.deepEqual(candidate.events, [...source.trace, 'color']);
  assert.ok(source.trace.indexOf('shadow') < source.trace.indexOf('shadow-geometry-step'));
  const accepted = packets(candidate);
  compareProgram(accepted.find(draw => !draw.material.isShadowPassMaterial).binding.nodeProgram, sourceDraws[1].state);
  compareProgram(accepted.find(draw => draw.material.isShadowPassMaterial).binding.nodeProgram,
    source.shadows.find(record => record.object === reference.object).state);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
  assert.equal(actual.initializations, 1); assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const [filter, custom, morph] of [
  ...['PCFShadowMap', 'VSMShadowMap'].flatMap(filter => [false, true].map(custom => [filter, custom, false])),
  ['PCFShadowMap', true, true]
])
test((custom ? 'custom' : 'lazy') + ' cold earlier ' + filter + ' caster keeps source missing-attribute behavior' + (morph ? ' with morphs' : ''), async t => {
  const reference = fixture(t, filter), candidate = fixture(t, filter);
  const expected = generatedGeometry(reference, custom), actual = generatedGeometry(candidate, custom);
  for (const f of [reference, candidate]) {
    // The base must enter source storage ownership before the earlier shadow
    // allocates it. Promoting a VERTEX-only source allocation later would make
    // its compute binding invalid independently of the missing output attribute.
    N.storage(f.object.geometry.attributes.position, 'vec3', f.object.geometry.attributes.position.count);
    if (morph) {
      const target = f.object.geometry.attributes.position.clone();
      for (let i = 0; i < target.count; i++) target.setX(i, target.getX(i) + .5);
      f.object.geometry.morphAttributes.position = [target]; f.object.updateMorphTargets();
      f.object.morphTargetInfluences[0] = .25;
      f.material.positionNode = N.positionLocal.add(N.attribute('storagePosition').mul(.125));
    }
    f.object.castShadow = true; f.object.renderOrder = 1;
    f.caster.material.dispose(); f.caster.material = new T.MeshStandardNodeMaterial();
    f.caster.receiveShadow = true; f.caster.renderOrder = -1;
  }
  await reference.renderer.init(); await candidate.renderer.init();
  const source = sourcePrograms(t, reference), sourceWarnings = [], candidateWarnings = [];
  const previousConsole = T.getConsoleFunction();
  t.after(() => T.setConsoleFunction(previousConsole));
  const replacements = new Map();
  for (let turn = 0; turn < 3; turn++) {
    const firstPacket = packets(candidate).length, firstShadow = source.shadows.length;
    if (turn) for (const [f, state] of [[reference, expected], [candidate, actual]]) {
      state.step.value = .375; f.renderer._nodes.nodeFrame.update();
    }
    if (turn === 2) {
      for (const f of [reference, candidate]) {
        const position = f.object.geometry.attributes.position;
        const replacement = new T.StorageBufferAttribute(new Float32Array(position.array), position.itemSize);
        replacement.array[0] -= .5; f.object.geometry.setAttribute('position', replacement);
        replacements.set(f, replacement);
      }
      source.shadows.find(record => record.object === reference.object).owner.material.needsUpdate = true;
      packets(candidate).find(draw => draw.material.isShadowPassMaterial).material.needsUpdate = true;
    }
    try {
      T.setConsoleFunction((...args) => sourceWarnings.push(args));
      const selected = source.phase(false, [reference.caster, reference.object]);
      T.setConsoleFunction((...args) => candidateWarnings.push(args));
      candidate.renderer.render(candidate.scene, candidate.camera); await drain(candidate.renderer);
      const accepted = packets(candidate).slice(firstPacket);
      const expectedShadow = source.shadows.slice(firstShadow).find(record => record.object === reference.object);
      compareProgram(accepted.find(draw => draw.material.isShadowPassMaterial).binding.nodeProgram, expectedShadow.state);
      compareProgram(accepted.find(draw => !draw.material.isShadowPassMaterial).binding.nodeProgram, selected[1].state);
      if (turn === 0) {
        assert.ok(!expectedShadow.state.vertexShader.includes('storagePosition'),
          'source AttributeNode warns and uses a constant before the later geometry constructor installs its attribute');
        assert.ok(candidate.events.indexOf('shadow') < candidate.events.indexOf('shadow-geometry-init'));
      } else if (turn === 2) {
        assert.ok(expectedShadow.state.vertexShader.includes('storagePosition'),
          'invalidating the actual source override reconstructs its shader with the generated attribute');
        assert.ok(expectedShadow.attributes.includes(replacements.get(reference)));
        assert.equal(accepted.find(draw => draw.material.isShadowPassMaterial).binding.programGeometry.attributes.position.id,
          replacements.get(candidate).id, 'the invalidated shadow selects the replacement existing attribute owner');
      }
    } finally { T.setConsoleFunction(previousConsole); }
  }
  assert.deepEqual(candidateWarnings, sourceWarnings);
  assert.deepEqual(sourceWarnings[0], ['warn', 'THREE.AttributeNode: Vertex attribute "storagePosition" not found on geometry.']);
  assert.equal(actual.builds, expected.builds); assert.equal(actual.builds, 1);
  assert.equal(actual.initializations, expected.initializations); assert.equal(actual.initializations, 1);
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});
