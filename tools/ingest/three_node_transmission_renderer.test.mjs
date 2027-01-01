/** Real facade/capture/resource/scene integration with recorded WebGPU commands.
 * Copies, clears and uniform bytes are observed; WGSL is not rasterized here. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {registerHooks} from 'node:module';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import SourceAttributeUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUAttributeUtils.js';
import SourceNodeManager from '../../upstream/three.js/src/renderers/common/nodes/NodeManager.js';
import SourceRenderObjects from '../../upstream/three.js/src/renderers/common/RenderObjects.js';
import SourceRenderer from '../../upstream/three.js/src/renderers/common/Renderer.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {captureComputeStorage} from './gpu_compute_attributes.mjs';
import {RectAreaLightTexturesLib} from './fixtures/three_rect_area_light.mjs';
const N = THREE.TSL;
const upstream = new URL('../../upstream/three.js/', import.meta.url);
const addonHook = registerHooks({resolve(specifier, context, next) {
  return next(specifier === 'three/tsl' && context.parentURL?.startsWith(upstream.href)
    ? new URL('build/three.tsl.js', upstream).href : specifier, context);
}});
let hashBlur;
try { ({hashBlur} = await import(new URL('examples/jsm/tsl/display/hashBlur.js', upstream))); }
finally { addonHook.deregister(); }

async function fixture(t, options = {}) {
  const device = geometryDevice(), events = [], textures = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256,
    maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  device.features = new Set(['float32-filterable', 'float32-blendable']);
  device.createTexture = descriptor => {
    const width = descriptor.size.width ?? descriptor.size[0], height = descriptor.size.height ?? descriptor.size[1];
    const texture = {dimension: '2d', sampleCount: 1, mipLevelCount: 1, ...descriptor, width, height,
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(descriptor = {}) { return {texture: this, descriptor}; }, destroy() { this.destroyed = true; }};
    textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => {};
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createComputePipeline = descriptor => ({...descriptor, getBindGroupLayout: index => ({index})});
  device.createComputePipelineAsync = descriptor => Promise.resolve(device.createComputePipeline(descriptor));
  const createEncoder = device.createCommandEncoder;
  device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(), commands = [];
    return {...encoder,
      beginComputePass(descriptor) {
        const command = {compute: true, descriptor, draws: [], groups: new Map(), dispatches: []};
        commands.push(command);
        return {setPipeline(pipeline) { command.pipeline = pipeline; },
          setBindGroup(index, group) { command.groups.set(index, group); },
          dispatchWorkgroups(...size) { command.dispatches.push(size); }, end() {}};
      },
      beginRenderPass(descriptor) {
        const pass = encoder.beginRenderPass(descriptor), record = device.passes.at(-1);
        commands.push(record);
        return {...pass, setViewport(...value) { record.viewport = value; pass.setViewport(...value); },
          setScissorRect(...value) { record.scissor = value; pass.setScissorRect(...value); }};
      },
      copyTextureToTexture(source, destination, size) {
        assert.ok(source.texture.usage & 1); assert.ok(destination.texture.usage & 2);
        assert.equal(source.texture.sampleCount, source.texture.format.startsWith('depth') ? destination.texture.sampleCount : 1);
        assert.equal(source.texture.format, destination.texture.format);
        commands.push({copy: true, source, destination, size, draws: [], label: descriptor?.label});
      }, finish() { return commands; }};
  };
  const submit = device.queue.submit;
  device.queue.submit = commands => {
    for (const list of commands) for (const command of list) {
      if (command.compute) {
        command.buffers = [...command.groups.values()].flatMap(group => group.entries)
          .map(entry => entry.resource?.buffer).filter(Boolean);
        command.bytes = command.buffers.map(buffer => new Uint8Array(buffer.data).slice());
        device.onCompute?.(command);
      }
      events.push(command);
    }
    submit(commands);
  };
  let configuration;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [canvas.width, canvas.height], format: configuration.format, usage: configuration.usage}); }
  })};
  const Renderer = createWebGPURendererClass(THREE), renderer = new Renderer({canvas, device, ...options});
  t.after(() => renderer.dispose()); await renderer.init();
  const scene = new THREE.Scene(); scene.add(new THREE.AmbientLight(0xffffff, .5));
  const camera = new THREE.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const mesh = material => {
    const object = new THREE.Mesh(new THREE.PlaneGeometry(), material); object.frustumCulled = false; scene.add(object); return object;
  };
  return {device, renderer, scene, camera, mesh, events, textures, canvas};
}
function physical(name, options = {}) {
  const material = new THREE.MeshPhysicalMaterial({transmission: .75, thickness: .375, roughness: .25, dispersion: .5, ...options});
  if (name) material.colorNode = N.uniform(new THREE.Color(.25, .5, .75)).setName(name);
  return material;
}
const code = draw => draw.pipeline.fragment?.module?.code ?? '';
const meshDraws = events => events.flatMap(event => event.draws).filter(draw => draw.indexed);
const copies = events => events.filter(event => event.copy);
const sampled = draw => [...draw.groups.values()].flatMap(({group}) => group.entries ?? [])
  .map(entry => entry.resource?.texture).filter(Boolean);
// Draws within one submission can share an allocation. Inspect only the
// selected uniform slices, in the API's dynamic binding order.
const uniformValues = draw => [...draw.groups.values()].flatMap(({group, offsets}) => {
  let dynamic = 0;
  return group.layout.entries.filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding)
    .flatMap(({binding, buffer}) => {
      const resource = group.entries.find(entry => entry.binding === binding).resource;
      const bytes = draw.contents.get(resource.buffer);
      const offset = (resource.offset ?? 0) + (buffer.hasDynamicOffset ? offsets[dynamic++] : 0);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)];
    });
});

function generatedTransmission(t, f, lazy) {
  const material = new THREE.MeshPhysicalNodeMaterial({transmission: .75, thickness: .0625,
    roughness: .25, dispersion: .5, side: THREE.DoubleSide});
  material.colorNode = N.uniform(new THREE.Color(.1875, .3125, .4375)).setName('generatedTransmission');
  material.positionNode = N.attribute('generatedPosition');
  const object = f.mesh(material), count = object.geometry.attributes.position.count;
  const attribute = new THREE.StorageBufferAttribute(count, 3), step = N.uniform(.125).setName('generatedShift');
  const input = N.storage(object.geometry.attributes.position, 'vec3', count).toReadOnly();
  const output = N.storage(attribute, 'vec3', count);
  const state = {material, object, attribute, step, builds: 0, initializations: 0};
  const install = geometry => { state.builds++; geometry.setAttribute('generatedPosition', attribute); };
  class GeneratedStep extends THREE.ComputeNode {
    setup(builder) {
      if (builder.object) install(builder.geometry);
      return super.setup(builder);
    }
  }
  const body = N.Fn(() => {
    output.element(N.instanceIndex).assign(input.element(N.instanceIndex).add(N.vec3(step, 0, 0)));
  })();
  const kernel = lazy ? body.compute(count) : new GeneratedStep(body, [64]);
  kernel.count = count; kernel.name = 'transmission-geometry';
  kernel.onInit(() => { state.initializations++; });
  material.geometryNode = lazy ? N.Fn(({geometry}) => { install(geometry); return kernel; })() : kernel;
  state.kernel = kernel;
  t.after(() => { kernel.dispose(); object.geometry.dispose(); material.dispose(); });
  return state;
}

function sourceTransmission(t, f, object) {
  const {renderer, scene, camera} = f;
  renderer.debug.onNodeBuilderCreated = null;
  // r186 sorts shared uniforms by node creation ID. Initialize the lazy global
  // camera accessor before either renderer constructs its own light uniforms.
  const cameraBuilder = new THREE.WGSLNodeBuilder(null, renderer); cameraBuilder.camera = camera;
  N.cameraPosition.getNodeType(cameraBuilder);
  const nodes = new SourceNodeManager(renderer, {createNodeBuilder: object => new THREE.WGSLNodeBuilder(object, renderer)});
  nodes.nodeFrame = renderer._nodes.nodeFrame;
  const objects = new SourceRenderObjects(renderer, nodes, {}, {delete() {}}, {deleteForRender() {}}, {});
  const lights = N.lights(scene.children.filter(child => child.isLight)), context = {id: 0};
  const records = new WeakMap(), initialized = new WeakSet(), copied = [], dispatched = [];
  const upload = new SourceAttributeUtils({device: f.device, get(attribute) {
    let record = records.get(attribute); if (!record) records.set(attribute, record = {}); return record;
  }});
  renderer.copyFramebufferToTexture = texture => {
    if (!renderer._isPreCompiling) copied.push({texture, width: texture.image.width, height: texture.image.height});
  };
  renderer.compute = node => {
    const previous = nodes.nodeFrame.renderId; nodes.nodeFrame.renderId = ++renderer.info.calls;
    try {
      if (!initialized.has(node)) { initialized.add(node); node.onInitFunction?.call(node, {renderer}); }
      nodes.updateBeforeForCompute(node); nodes.updateForCompute(node);
      // The actual source upload pads vec3 storage before later side builders.
      for (const group of nodes.getForCompute(node).bindings) for (const binding of group.bindings)
        if (binding.isStorageBuffer) upload.createAttribute(binding.attribute, 160);
      dispatched.push(node); nodes.updateAfterForCompute(node);
    } finally { nodes.nodeFrame.renderId = previous; }
  };
  t.after(() => objects.dispose());
  return {copied, dispatched, phase(compilation = false) {
    scene.updateMatrixWorld(); camera.updateMatrixWorld();
    nodes.updateFog(scene); nodes.updateEnvironment(scene);
    if (compilation) nodes.nodeFrame.update();
    else nodes.nodeFrame.renderId = ++renderer.info.calls;
    const previous = [renderer._handleObjectFunction, renderer._compilationPromises, renderer._currentRenderContext,
      renderer._currentRenderObjectFunction, renderer._renderObjects, renderer._isPreCompiling];
    const queue = [], result = [];
    const use = (object, material, scene, camera, lights, group, clipping, passId) => {
      const owner = objects.get(object, material, scene, camera, lights, context, clipping, passId);
      const state = owner.getNodeBuilderState();
      renderer._isPreCompiling = compilation;
      nodes.updateBefore(owner); owner.getAttributes(); nodes.updateForRender(owner);
      const textures = owner.getBindings().flatMap(group => group.bindings)
        .filter(binding => binding.isSampledTexture).map(binding => binding.textureNode.value);
      nodes.updateAfter(owner); result.push({owner, state, textures});
    };
    renderer._currentRenderContext = context; renderer._compilationPromises = compilation ? queue : null;
    renderer._handleObjectFunction = compilation ? SourceRenderer.prototype._createObjectPipeline : use;
    renderer._currentRenderObjectFunction = SourceRenderer.prototype.renderObject;
    renderer._renderObjects = SourceRenderer.prototype._renderObjects;
    const item = {object, geometry: object.geometry, material: object.material, group: null, clippingContext: null};
    try {
      SourceRenderer.prototype._renderTransparents.call(renderer, [item], [item], camera, scene, lights);
      for (const work of queue) use(work.object, work.material, work.scene, work.camera, work.lightsNode,
        work.group, work.clippingContext, work.passId);
      return result;
    } finally {
      [renderer._handleObjectFunction, renderer._compilationPromises, renderer._currentRenderContext,
        renderer._currentRenderObjectFunction, renderer._renderObjects, renderer._isPreCompiling] = previous;
    }
  }};
}

for (const lazy of [false, true]) for (const precompile of [false, true])
test(`${lazy ? 'lazy' : 'custom'} geometry transmission preserves source shaders, copies and queued storage, precompile=${precompile}`, async t => {
  // The source oracle records public copy calls. Match the preferred format
  // to both half-float targets so every such call also issues a GPU copy.
  const options = {outputType: THREE.HalfFloatType};
  const f = await fixture(t, options), reference = await fixture(t, options), state = generatedTransmission(t, f, lazy);
  const source = generatedTransmission(t, reference, lazy);
  const {renderer, scene, camera} = f, {material, object, attribute, step} = state;
  f.mesh(new THREE.MeshBasicMaterial({color: 0x804020}));
  const expected = [], oracle = sourceTransmission(t, reference, source.object);
  const first = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType});
  const second = new THREE.RenderTarget(8, 8, {type: THREE.HalfFloatType});
  const sourceFirst = first.clone(), sourceSecond = second.clone();
  t.after(() => { first.dispose(); second.dispose(); sourceFirst.dispose(); sourceSecond.dispose(); });
  renderer.setRenderTarget(first); reference.renderer.setRenderTarget(sourceFirst);
  if (precompile) {
    oracle.phase(true); await renderer.compileAsync(scene, camera);
    assert.equal(copies(f.events).length, 0, 'precompilation must not copy unfinished scene color');
    assert.equal(oracle.copied.length, 0);
  }
  let dispatch = 0;
  // The recording device does not execute WGSL. Give each dispatched storage
  // generation a distinct value to check which allocation the real draws read.
  f.device.onCompute = command => {
    if (command.pipeline.compute.module.label !== 'transmission-geometry') return;
    const buffer = captureComputeStorage(f.device, attribute).resolve().buffer;
    assert.ok(command.buffers.includes(buffer), 'the kernel must bind its generated storage allocation');
    new Float32Array(buffer.data).fill(++dispatch * .25);
  };
  // Viewport clones share their Source.image. Let the actual renderer see
  // the resize before the in-process shader oracle mutates those dimensions.
  renderer._nodes.nodeFrame.update(); renderer.render(scene, camera);
  reference.renderer._nodes.nodeFrame.update(); expected.push(...oracle.phase());
  material.thickness = .5625; material.dispersion = .75; step.value = .625;
  material.colorNode.value.setRGB(.6875, .8125, .9375);
  renderer.setRenderTarget(second); renderer._nodes.nodeFrame.update(); renderer.render(scene, camera);
  reference.renderer.setRenderTarget(sourceSecond); reference.renderer._nodes.nodeFrame.update(); expected.push(...oracle.phase());
  material.thickness = 99; step.value = 99; material.colorNode.value.setRGB(99, 99, 99);
  renderer.setRenderTarget(null); await renderer.waitForGPU();
  const computed = f.events.filter(event => event.compute && event.pipeline.compute.module.label === 'transmission-geometry');
  const copied = copies(f.events), draws = f.device.snapshots.flat().filter(draw => code(draw).includes('generatedTransmission'));
  assert.equal(computed.length, 2 + (precompile ? 1 : 0));
  assert.equal(computed.length, oracle.dispatched.length);
  assert.equal(state.initializations, source.initializations); assert.equal(state.initializations, 1);
  assert.equal(state.builds, source.builds);
  assert.equal(draws.length, 4); assert.equal(copied.length, oracle.copied.length);
  assert.deepEqual(copied.map(copy => [copy.size.width, copy.size.height]), oracle.copied.map(copy => [copy.width, copy.height]));
  const order = [];
  for (const event of f.events) {
    if (event.compute) order.push('compute');
    else if (event.copy) order.push('copy');
    else for (const draw of event.draws.filter(draw => draw.indexed))
      order.push(code(draw).includes('generatedTransmission') ? draw.pipeline.primitive.frontFace : 'opaque');
  }
  const phase = ['compute', 'opaque', 'copy', 'cw', ...(precompile ? [] : ['copy']), 'ccw'];
  assert.deepEqual(order, [...(precompile ? ['compute'] : []), ...phase, ...phase]);
  const canonical = code => code.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  for (const [index, draw] of draws.entries()) {
    const {state: builder, textures} = expected[index];
    const compute = builder.updateBeforeNodes.indexOf(source.kernel);
    assert.ok(compute !== -1);
    assert.ok(builder.updateBeforeNodes.some((node, index) => index > compute && node.isOutputTextureNode),
      'source schedules generated vertices before its transmission framebuffer copy');
    assert.equal(canonical(draw.pipeline.vertex.module.code), canonical(builder.vertexShader));
    assert.equal(canonical(draw.pipeline.fragment.module.code), canonical(builder.fragmentShader));
    const copy = oracle.copied.findIndex(copy => textures.includes(copy.texture));
    assert.ok(copy >= 0); assert.ok(sampled(draw).includes(copied[copy].destination.texture));
    const values = uniformValues(draw);
    assert.ok(values.includes(index < 2 ? .0625 : .5625)); assert.ok(!values.includes(99));
  }
  const uniforms = command => command.bytes.flatMap(bytes => [...new Float32Array(bytes.buffer)]);
  assert.ok(uniforms(computed.at(-2)).includes(.125)); assert.ok(uniforms(computed.at(-1)).includes(.625));
  assert.ok(!uniforms(computed.at(-1)).includes(99));
  const generated = captureComputeStorage(f.device, attribute).resolve().buffer;
  assert.ok(draws.every(draw => [...draw.streams.values()].includes(generated)));
  assert.deepEqual(draws.map(draw => new Float32Array(draw.contents.get(generated).buffer)[0]), [.25, .25, .5, .5]);
  assert.ok(attribute.array.every(value => value === 0)); assert.equal(material.side, THREE.DoubleSide);
  assert.equal(object.material, material); assert.equal(renderer._nodeCaptureBytes, 0);
  assert.equal(renderer._materialCaptureValues, 0);
  assert.equal(renderer._targets.capture(first).references, 0); assert.equal(renderer._targets.capture(second).references, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

for (const Material of [THREE.MeshPhysicalMaterial, THREE.MeshPhysicalNodeMaterial])
test(`precompiled ${Material.name} transmission retains source side graphs until material invalidation`, async t => {
  const candidate = await fixture(t), reference = await fixture(t);
  const materials = [candidate, reference].map(f => {
    const material = new Material({transmission: .75, dispersion: .5, thickness: .375, side: THREE.DoubleSide});
    material.colorNode = N.uniform(new THREE.Color(.25, .5, .75)).setName('precompiledTransmission');
    const object = f.mesh(material); t.after(() => { object.geometry.dispose(); material.dispose(); });
    return {material, object};
  });
  const oracle = sourceTransmission(t, reference, materials[1].object), compiled = oracle.phase(true);
  assert.equal(compiled[0].state, compiled[1].state, 'source compilation constructs one restored DoubleSide graph');
  await candidate.renderer.compileAsync(candidate.scene, candidate.camera);
  assert.equal(copies(candidate.events).length, 0); assert.equal(oracle.copied.length, 0);
  const expected = [];
  for (const invalidate of [false, true]) {
    if (invalidate) for (const {material} of materials) material.needsUpdate = true;
    const selected = oracle.phase(); expected.push(...selected);
    if (!invalidate) assert.ok(selected.every((use, index) => use.state === compiled[index].state),
      'temporary BackSide and FrontSide draws retain their source precompiled graph');
    candidate.renderer.render(candidate.scene, candidate.camera); await candidate.renderer.waitForGPU();
  }
  const draws = candidate.device.snapshots.flat().filter(draw => code(draw).includes('precompiledTransmission'));
  assert.equal(draws.length, expected.length);
  for (const [index, draw] of draws.entries()) {
    assert.equal(draw.pipeline.vertex.module.code, expected[index].state.vertexShader);
    assert.equal(draw.pipeline.fragment.module.code, expected[index].state.fragmentShader);
  }
  assert.equal(copies(candidate.events).length, oracle.copied.length);
  assert.deepEqual(draws.map(draw => draw.pipeline.primitive.frontFace), ['cw', 'ccw', 'cw', 'ccw']);
  assert.ok(materials.every(({material}) => material.side === THREE.DoubleSide));
  assert.equal(candidate.renderer._nodeCaptureBytes, 0);
});

for (const sharedNode of [false, true]) test(`backdrops copy the preceding draw prefix and keep source transparent ordering, sharedNode=${sharedNode}`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const firstViewport = N.viewportSharedTexture(), secondViewport = sharedNode ? firstViewport : N.viewportSharedTexture();
  assert.equal(firstViewport.value, secondViewport.value, 'source nodes share their public framebuffer image');
  const first = new THREE.MeshBasicNodeMaterial();
  first.backdropNode = firstViewport.rgb.oneMinus().mul(N.uniform(.625).setName('portalA'));
  first.backdropAlphaNode = N.uniform(.375).setName('portalMix');
  f.mesh(first).renderOrder = 1;
  const second = new THREE.MeshBasicNodeMaterial({transparent: true, side: THREE.DoubleSide, opacity: .75});
  second.backdropNode = secondViewport.rgb.mul(N.uniform(.875).setName('portalB'));
  f.mesh(second).renderOrder = 3;
  const alpha = new THREE.MeshBasicNodeMaterial({transparent: true, opacity: .5});
  alpha.colorNode = N.uniform(new THREE.Color(.25, .5, .75)).setName('middleAlpha');
  f.mesh(alpha).renderOrder = 2;
  f.mesh(new THREE.MeshBasicMaterial({color: 0x804020}));
  renderer.render(scene, camera); await renderer.waitForGPU();
  const order = [];
  for (const event of f.events) {
    if (event.copy) order.push('copy');
    else for (const draw of event.draws.filter(draw => draw.indexed)) {
      const name = ['portalA', 'portalB', 'middleAlpha'].find(name => code(draw).includes(name)) ?? 'opaque';
      order.push(name === 'portalB' ? name + ':' + draw.pipeline.primitive.frontFace : name);
    }
  }
  assert.deepEqual(order, ['opaque', 'copy', 'portalA', 'middleAlpha', ...(sharedNode ? [] : ['copy']), 'portalB:cw', 'portalB:ccw']);
  const recorded = copies(f.events), draws = meshDraws(f.events);
  assert.ok(sampled(draws[1]).includes(recorded[0].destination.texture));
  for (const draw of draws.slice(3)) assert.ok(sampled(draw).includes(recorded.at(-1).destination.texture));
  assert.equal(first.transparent, false); assert.equal(second.side, THREE.DoubleSide);
  assert.equal(renderer._nodeCaptureBytes, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('queued backdrop frames retain framebuffer extents, alpha uniforms and target ownership across destinations', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const viewport = N.viewportSharedTexture(), alpha = N.uniform(.1875).setName('backdropAlpha');
  const material = new THREE.MeshStandardNodeMaterial({transparent: true});
  material.backdropNode = viewport.rgb.oneMinus(); material.backdropAlphaNode = alpha;
  f.mesh(material); const target = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType});
  const second = new THREE.RenderTarget(8, 8, {type: THREE.HalfFloatType});
  t.after(() => { target.dispose(); second.dispose(); }); renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  alpha.value = .8125; renderer.setRenderTarget(second); renderer.render(scene, camera);
  renderer.setRenderTarget(null); await renderer.waitForGPU();
  const recorded = copies(f.events), draws = f.device.snapshots.flat().filter(draw => code(draw).includes('backdropAlpha'));
  assert.deepEqual(recorded.map(copy => [copy.size.width, copy.size.height]), [[16, 16], [8, 8]]);
  assert.equal(draws.length, 2); assert.notEqual(recorded[0].destination.texture, recorded[1].destination.texture);
  for (const [index, draw] of draws.entries()) {
    assert.ok(sampled(draw).includes(recorded[index].destination.texture));
    assert.ok(uniformValues(draw).includes(index ? .8125 : .1875));
    assert.ok(!uniformValues(draw).includes(index ? .1875 : .8125));
  }
  assert.equal(renderer._targets.capture(target).references, 0);
  assert.equal(renderer._targets.capture(second).references, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

for (const samples of [0, 4]) test(`depth-based backdrop blur retains color and depth copy boundaries across canvas resize, samples=${samples}`, async t => {
  const f = await fixture(t, {samples}), {renderer, scene, camera} = f;
  const distance = N.viewportLinearDepth.distance(N.linearDepth());
  const material = new THREE.MeshBasicNodeMaterial({transparent: true});
  material.backdropNode = hashBlur(N.viewportSharedTexture(), distance.smoothstep(0, .6).mul(.1));
  material.backdropAlphaNode = N.checker(N.uv().mul(3)); material.opacityNode = material.backdropAlphaNode;
  f.mesh(new THREE.MeshBasicMaterial({color: 0x804020})); f.mesh(material).renderOrder = 1;
  await renderer.compileAsync(scene, camera); assert.equal(copies(f.events).length, 0);
  for (const size of [16, 8]) {
    renderer.setSize(size, size); const begin = f.events.length;
    renderer.render(scene, camera); await renderer.waitForGPU();
    const events = f.events.slice(begin), copied = copies(events);
    // The pinned addon registers the original shared-color node and its sample
    // clone separately; NodeFrame updates color, depth, then color again.
    assert.deepEqual(copied.map(copy => copy.source.texture.format.startsWith('depth') ? 'depth' : 'color'),
      ['color', 'depth', 'color']);
    const [color, depth, sampledColor] = copied;
    assert.equal(color.destination.texture, sampledColor.destination.texture);
    assert.ok(color); assert.ok(depth); assert.equal(depth.source.texture.sampleCount, samples || 1);
    for (const copy of copied) {
      assert.deepEqual([copy.size.width, copy.size.height], [size, size]);
      assert.equal(meshDraws(events.slice(0, events.indexOf(copy))).length, 1);
    }
    const blur = meshDraws(events).at(-1);
    assert.ok(sampled(blur).includes(color.destination.texture));
    assert.ok(sampled(blur).includes(depth.destination.texture));
    assert.match(code(blur), samples ? /texture_depth_multisampled_2d/ : /texture_depth_2d/);
    assert.ok((code(blur).match(/textureLoad\(/g) ?? []).length >= 2);
    assert.equal(renderer._nodeCaptureBytes, 0);
    const diagnostics = renderer._getSampledTextureInputs().diagnostics;
    assert.equal(diagnostics.framebuffers.bindings, 0); assert.equal(diagnostics.depth.bindings, 0);
  }
});

for (const [cancelRenderer, direct] of [[false, false], [true, false], [true, true]])
test(`backdrop preparation releases copy leases on ${cancelRenderer ? 'renderer' : 'texture'} disposal without late submission, direct=${direct}`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  if (direct) renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const viewport = N.viewportSharedTexture(), material = new THREE.MeshBasicNodeMaterial();
  material.backdropNode = viewport.rgb.mul(N.uniform(.625).setName('heldBackdrop')); f.mesh(material);
  let release, issued;
  const gate = new Promise(resolve => { release = resolve; }), ready = new Promise(resolve => { issued = resolve; });
  const compile = f.device.createRenderPipelineAsync;
  f.device.createRenderPipelineAsync = descriptor => {
    if (descriptor.fragment?.module.code.includes('heldBackdrop')) { issued(); return gate.then(() => compile(descriptor)); }
    return compile(descriptor);
  };
  t.after(() => release());
  const pending = renderer.renderAsync(scene, camera); pending.catch(() => {});
  await Promise.race([ready, pending.then(() => assert.fail('Backdrop compilation did not use its native pipeline'))]);
  const inputs = renderer._getSampledTextureInputs();
  assert.ok(inputs.diagnostics.framebuffers.bindings > 0); assert.equal(copies(f.events).length, 0);
  if (cancelRenderer) {
    await renderer.dispose();
    await assert.rejects(pending, {code: direct ? 'GPU_CANVAS_ABORTED' : 'THREE_SCENE_ABORTED'});
  } else {
    viewport.value.dispose(); release();
    await assert.rejects(pending, {code: 'THREE_FRAMEBUFFER_TEXTURE_STALE'});
  }
  assert.equal(inputs.diagnostics.framebuffers.bindings, 0); assert.equal(renderer._nodeCaptureBytes, 0);
  release(); await new Promise(resolve => setImmediate(resolve));
  assert.equal(copies(f.events).length, 0); assert.equal(meshDraws(f.events).length, 0);
});

test('dynamic bundle transmission refreshes once when the current target changes size', async t => {
  const {renderer, scene, camera, mesh} = await fixture(t);
  scene.clear(); // No lights, as in the native bundle browser case.
  const object = mesh(physical(null, {emissive: 0xfc3421})), group = new THREE.BundleGroup();
  group.static = false; group.add(object); scene.add(group);
  const render = async () => { renderer.render(scene, camera); await renderer.waitForGPU(); };
  await render();
  const programs = renderer._nodeProgramSupport, observed = [];
  renderer._nodeProgramSupport = {...programs, refresh(descriptor, context) {
    const kind = programs.refresh(descriptor, context);
    if (context.object === object) observed.push([context.renderContext.width, context.renderContext.height, kind]);
    return kind;
  }};
  await render();
  renderer.setSize(28, 16, false); await render(); await render();
  renderer.setSize(28, 24, false); await render(); await render();
  group.static = true; renderer.setSize(20, 12, false); await render();
  group.static = false; await render(); await render();
  const {SHARED, FULL} = THREE.RenderObjectRefreshType;
  assert.deepEqual(observed, [
    [16, 16, SHARED], [28, 16, FULL], [28, 16, SHARED], [28, 24, FULL], [28, 24, SHARED],
    [20, 12, SHARED], [20, 12, FULL], [20, 12, SHARED],
  ]);
});

test('ordinary Physical transmission submits opaque color, one copy and mips, then native glass', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial({color: 0x804020})); f.mesh(physical(null));
  renderer.render(scene, camera); await renderer.waitForGPU();
  const copied = copies(f.events); assert.equal(copied.length, 1);
  const at = f.events.indexOf(copied[0]);
  assert.equal(meshDraws(f.events.slice(0, at)).length, 1);
  assert.equal(meshDraws(f.events.slice(at + 1)).length, 1);
  const glass = meshDraws(f.events.slice(at + 1))[0];
  assert.ok(code(glass).includes('Transmission =')); assert.ok(sampled(glass).includes(copied[0].destination.texture));
  assert.equal(copied[0].source.texture.format, 'rgba16float');
  assert.equal(copied[0].destination.texture.mipLevelCount, 5);
  const copySubmission = f.device.submissions.find(list => list.some(commands => commands.includes(copied[0])));
  assert.equal(copySubmission[0].length, 5, 'base copy and four mip passes use one command encoder');
  assert.equal(renderer._nodeCaptureBytes, 0); assert.equal(renderer._materialCaptureValues, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

for (const side of [THREE.FrontSide, THREE.DoubleSide])
test(`ordinary glass reuses matching front and back builders after dispersion changes, side=${side}`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const first = physical(null, {side, dispersion: 0});
  f.mesh(first);
  const second = f.mesh(first.clone());
  const faces = side === THREE.DoubleSide ? 2 : 1;
  second.visible = false;
  renderer.render(scene, camera); await renderer.waitForGPU();
  second.visible = true;
  for (const dispersion of [0, .5, 0]) {
    second.material.dispersion = dispersion;
    const before = new THREE.Material().id, start = f.events.length;
    renderer.render(scene, camera); await renderer.waitForGPU();
    assert.equal(new THREE.Material().id - before - 1, dispersion ? faces : 0);
    assert.equal(copies(f.events.slice(start)).length, faces);
    assert.equal(second.material.side, side);
  }
});

test('ordinary Physical receivers share the transmission builder and keep per-caster tint and attenuation', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  Object.assign(renderer.shadowMap, {enabled: true, transmitted: true});
  const light = new THREE.DirectionalLight();
  light.castShadow = true; light.position.set(1, 2, 3); light.shadow.mapSize.set(32, 32);
  scene.add(light, light.target);
  const first = physical(null), second = first.clone();
  const receiver = (material, tint, red) => {
    material.attenuationColor.setRGB(red, .125, .25);
    material.castShadowNode = N.uniform(new THREE.Vector4(tint, .5, .75, 1)).setName('perCasterShadowTint');
    const mesh = f.mesh(material);
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  };
  receiver(first, .15625, .21875);
  const hidden = receiver(second, .84375, .71875);
  hidden.visible = false;
  renderer.render(scene, camera); await renderer.waitForGPU();
  const before = new THREE.Material().id, start = f.events.length, submitted = f.device.snapshots.length;
  hidden.visible = true;
  renderer._nodes.nodeFrame.frameId++;
  renderer.render(scene, camera); await renderer.waitForGPU();
  assert.equal(new THREE.Material().id - before, 1, 'the shared source program consumes no further material UUID');
  const frame = f.events.slice(start), [copy] = copies(frame);
  assert.equal(copies(frame).length, 1);
  const draws = f.device.snapshots.slice(submitted).flat();
  const casters = draws.filter(draw => code(draw).includes('perCasterShadowTint'));
  const glass = draws.filter(draw => code(draw).includes('Transmission ='));
  assert.equal(casters.length, 2);
  assert.equal(glass.length, 2);
  assert.ok(glass.every(draw => sampled(draw).includes(copy.destination.texture)));
  for (const [draws, values] of [[casters, [.15625, .84375]], [glass, [.21875, .71875]]])
    for (const value of values) assert.equal(draws.filter(draw => uniformValues(draw).includes(value)).length, 1);
});

for (const registered of [false, true])
test(`custom Physical transmission retains queued front/back copies and live material callbacks (registered=${registered})`, async t => {
  const f = await fixture(t), {renderer, scene, camera} = f, updates = [];
  let setups = 0;
  const pulse = N.uniform(1).setName('customTransmissionPulse').onObjectUpdate(frame => {
    updates.push([frame.renderer, frame.object, frame.material, frame.renderer.getRenderTarget(), frame.material.side]); return 1;
  });
  class Extension extends THREE.MeshPhysicalNodeMaterial {
    constructor() { super(); this.applicationGain = .15625; this.applicationPulse = pulse; }
    setupOutput(builder, output) {
      setups++;
      return super.setupOutput(builder, N.vec4(output.rgb.mul(N.materialReference('applicationGain', 'float')).mul(this.applicationPulse), output.a));
    }
  }
  class Application extends THREE.MeshPhysicalMaterial {
    constructor() { super(); this.type = 'QueuedTransmissionApplication'; this.applicationGain = .15625; this.applicationPulse = pulse; }
  }
  if (registered) renderer.library.addMaterial(Extension, 'QueuedTransmissionApplication');
  const material = new (registered ? Application : Extension)();
  material.transmission = .75; material.thickness = .0625; material.dispersion = .5;
  material.side = THREE.DoubleSide; material.color.setRGB(.1875, .3125, .4375);
  const object = f.mesh(material); object.renderOrder = 1;
  f.mesh(new THREE.MeshBasicMaterial({color: 0x804020}));
  const first = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType}), second = new THREE.RenderTarget(8, 8, {type: THREE.HalfFloatType});
  t.after(() => { first.dispose(); second.dispose(); material.dispose(); });
  renderer.setRenderTarget(first); renderer.render(scene, camera);
  material.applicationGain = .90625; material.thickness = .5625; material.dispersion = .75;
  material.color.setRGB(.6875, .8125, .9375);
  renderer.setRenderTarget(second); renderer.render(scene, camera);
  assert.deepEqual(updates, [first, first, second, second].map((target, index) =>
    [renderer, object, material, target, index % 2 === 0 ? THREE.BackSide : THREE.FrontSide]));
  assert.equal(setups, 2, 'matching target layouts retain one source builder for each side');
  assert.equal(material.side, THREE.DoubleSide);
  material.applicationGain = 99; material.thickness = 99; material.color.setRGB(99, 99, 99);
  renderer.setRenderTarget(null); await renderer.waitForGPU();
  const recorded = copies(f.events), draws = f.device.snapshots.flat().filter(draw => code(draw).includes('customTransmissionPulse'));
  assert.equal(draws.length, 4); assert.equal(recorded.length, 4);
  assert.deepEqual(recorded.map(copy => [copy.size.width, copy.size.height]), [[16, 16], [16, 16], [8, 8], [8, 8]]);
  assert.equal(new Set(recorded.map(copy => copy.destination.texture)).size, 4);
  assert.deepEqual(recorded.map(copy => copy.destination.texture.mipLevelCount), [5, 5, 4, 4]);
  const order = [];
  for (const event of f.events) {
    if (event.copy) order.push('copy');
    else for (const draw of event.draws.filter(draw => draw.indexed))
      order.push(code(draw).includes('customTransmissionPulse') ? draw.pipeline.primitive.frontFace : 'opaque');
  }
  assert.deepEqual(order, ['opaque', 'copy', 'cw', 'copy', 'ccw', 'opaque', 'copy', 'cw', 'copy', 'ccw']);
  for (const [index, draw] of draws.entries()) {
    assert.ok(sampled(draw).includes(recorded[index].destination.texture));
    const values = uniformValues(draw), later = index >= 2;
    for (const value of later ? [.90625, .5625, .6875] : [.15625, .0625, .1875]) assert.ok(values.includes(value));
    assert.ok(!values.includes(99)); assert.match(code(draw), /getVolumeTransmissionRay/);
  }
  assert.equal(setups, 2); assert.equal(updates.length, 4); assert.equal(object.material, material);
  assert.equal(renderer._nodeCaptureBytes, 0); assert.equal(renderer._materialCaptureValues, 0);
  assert.equal(renderer._targets.capture(first).references, 0); assert.equal(renderer._targets.capture(second).references, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('transmission backfaces precede alpha and fronts, with each snapshot at its source boundary', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(new THREE.MeshBasicMaterial());
  const first = f.mesh(physical('glassA', {side: THREE.DoubleSide})); first.renderOrder = 2;
  const second = f.mesh(physical('glassB', {side: THREE.DoubleSide})); second.renderOrder = 3;
  const alpha = new THREE.MeshBasicNodeMaterial({transparent: true, opacity: .5});
  alpha.colorNode = N.viewportOpaqueMipTexture().rgb.mul(N.uniform(.5).setName('alphaSample'));
  f.mesh(alpha).renderOrder = 1;
  renderer.render(scene, camera); await renderer.waitForGPU();
  const order = [];
  for (const event of f.events) {
    if (event.copy) order.push('copy');
    else for (const draw of event.draws.filter(draw => draw.indexed)) {
      const name = ['glassA', 'glassB', 'alphaSample'].find(name => code(draw).includes(name)) ?? 'opaque';
      order.push(name.startsWith('glass') ? name + ':' + draw.pipeline.primitive.frontFace : name);
    }
  }
  assert.deepEqual(order, ['opaque', 'copy', 'glassA:cw', 'glassB:cw', 'copy', 'alphaSample', 'glassA:ccw', 'glassB:ccw']);
  const [back, front] = copies(f.events), draws = meshDraws(f.events);
  assert.ok(sampled(draws[1]).includes(back.destination.texture)); assert.ok(sampled(draws[2]).includes(back.destination.texture));
  for (const draw of draws.slice(3)) assert.ok(sampled(draw).includes(front.destination.texture));
  assert.notEqual(back.destination.texture, front.destination.texture);
  assert.equal(first.material.side, THREE.DoubleSide); assert.equal(second.material.side, THREE.DoubleSide);
});

test('disabled sorting preserves mixed fixed/native insertion order around transmission copies', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f; renderer.sortObjects = false;
  f.mesh(physical('glassA')); f.mesh(new THREE.MeshBasicMaterial({transparent: true, opacity: .5}));
  f.mesh(physical('glassB'));
  renderer.render(scene, camera); await renderer.waitForGPU();
  const names = meshDraws(f.events).map(draw => ['glassA', 'glassB'].find(name => code(draw).includes(name)) ?? 'fixed alpha');
  assert.deepEqual(names, ['glassA', 'fixed alpha', 'glassB']); assert.equal(copies(f.events).length, 1);
});

test('queued transmission captures retain target extents, context identities and distinct uniform values', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const material = physical('queuedGlass'), object = f.mesh(material), observed = [];
  material.colorNode.onObjectUpdate(({renderer}) => {
    observed.push(renderer.getRenderTarget()); return material.color;
  });
  const first = new THREE.RenderTarget(16, 16, {type: THREE.HalfFloatType}), second = new THREE.RenderTarget(8, 8, {type: THREE.HalfFloatType});
  t.after(() => { first.dispose(); second.dispose(); });
  material.color.setRGB(.1875, .3125, .4375); material.thickness = .0625;
  renderer.setRenderTarget(first); renderer.render(scene, camera);
  material.color.setRGB(.6875, .8125, .9375); material.thickness = .5625;
  renderer.setRenderTarget(second); renderer.render(scene, camera);
  assert.deepEqual(observed, [first, second]);
  await renderer.waitForGPU();
  const snapshots = f.device.snapshots.flat().filter(draw => code(draw).includes('queuedGlass'));
  assert.equal(snapshots.length, 2);
  assert.ok(uniformValues(snapshots[0]).includes(.1875)); assert.ok(!uniformValues(snapshots[0]).includes(.6875));
  assert.ok(uniformValues(snapshots[1]).includes(.6875)); assert.ok(!uniformValues(snapshots[1]).includes(.1875));
  const recorded = copies(f.events); assert.deepEqual(recorded.map(copy => copy.size.width), [16, 8]);
  assert.deepEqual(recorded.map(copy => copy.destination.texture.width), [16, 8]);
  assert.notEqual(recorded[0].destination.texture, recorded[1].destination.texture);
  assert.ok(sampled(snapshots[0]).includes(recorded[0].destination.texture));
  assert.ok(sampled(snapshots[1]).includes(recorded[1].destination.texture));
  assert.equal(renderer._nodeCaptureBytes, 0); assert.equal(object.material, material);
});

for (const samples of [0, 4]) test(`framebuffer boundaries preserve ${samples || 1} samples, viewport, scissor, depth and stencil`, async t => {
  const f = await fixture(t, {samples, stencil: true}), {renderer, scene, camera} = f;
  renderer.setViewport(2, 1, 12, 13); renderer.setScissor(3, 2, 9, 10); renderer.setScissorTest(true);
  f.mesh(new THREE.MeshBasicMaterial()); f.mesh(physical('stateGlass', {side: THREE.DoubleSide}));
  renderer.render(scene, camera); await renderer.waitForGPU();
  const color = f.events.filter(event => event.desc?.depthStencilAttachment && event.draws.some(draw => draw.indexed));
  assert.equal(color.length, 3);
  for (const [index, pass] of color.entries()) {
    assert.deepEqual(pass.viewport, [2, 1, 12, 13, 0, 1]); assert.deepEqual(pass.scissor, [3, 2, 9, 10]);
    const loadOp = index === 0 ? 'clear' : 'load';
    assert.equal(pass.desc.colorAttachments[0].loadOp, loadOp);
    assert.equal(pass.desc.depthStencilAttachment.depthLoadOp, loadOp);
    assert.equal(pass.desc.depthStencilAttachment.stencilLoadOp, loadOp);
    assert.equal(pass.desc.depthStencilAttachment.view, color[0].desc.depthStencilAttachment.view);
    assert.equal(pass.desc.colorAttachments[0].view.texture.sampleCount, samples || 1);
    if (samples) assert.ok(pass.desc.colorAttachments[0].resolveTarget);
  }
  assert.equal(f.events.filter(event => event.desc?.label?.includes('/scissor-clear')).length, 0,
    'r186 clears whole attachments before setting the draw scissor');
  assert.ok(copies(f.events).every(copy => copy.source.texture.sampleCount === 1));
});

for (const [type, format] of [[THREE.UnsignedByteType, 'rgba8unorm'], [THREE.HalfFloatType, 'rgba16float'], [THREE.FloatType, 'rgba32float']])
  test(`canvas transmission uses a real ${format} linear source context before output conversion`, async t => {
    const f = await fixture(t, {outputBufferType: type}), {renderer, scene, camera} = f; let context;
    const material = physical('canvasGlass'); material.colorNode.onObjectUpdate(frame => {
      context = frame.renderer.getRenderTarget(); return new THREE.Color(.25, .5, .75);
    });
    f.mesh(material); renderer.render(scene, camera); await renderer.waitForGPU();
    assert.ok(context instanceof THREE.RenderTarget); assert.equal(context.texture.type, type);
    assert.equal(context.texture.colorSpace, THREE.LinearSRGBColorSpace);
    assert.equal(context.isPostProcessingRenderTarget, true); assert.equal(renderer.getRenderTarget(), null);
    const [copy] = copies(f.events);
    assert.equal(copies(f.events).length, 1);
    assert.equal(copy.source.texture.format, format); assert.equal(copy.destination.texture.format, format);
    // The output quad reads the private linear attachment. The final canvas
    // session itself no longer owns the intermediate.
    const output = f.events.at(-1);
    assert.ok(sampled(output.draws[0]).includes(copy.source.texture));
    assert.equal(output.desc.colorAttachments[0].view.texture.format, 'bgra8unorm');
    assert.equal(renderer.toneMapping, THREE.NoToneMapping);
  });

for (const [type, format] of [[THREE.UnsignedByteType, 'rgba8unorm'], [THREE.HalfFloatType, 'rgba16float']])
  test(`direct output transmission copies the active ${format} attachment with a null public selector`, async t => {
    const f = await fixture(t), {renderer, scene, camera} = f;
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    const target = new THREE.RenderTarget(16, 16, {type});
    renderer.setOutputRenderTarget(target);
    const glass = f.mesh(physical('directGlass', {side: THREE.DoubleSide}));
    const selectors = [];
    glass.onBeforeRender = r => selectors.push(r.getRenderTarget());
    renderer.render(scene, camera);
    assert.equal(renderer.getRenderTarget(), null);
    renderer.setOutputRenderTarget(null);
    await renderer.waitForGPU();
    assert.deepEqual(selectors, [null, null]);
    const recorded = copies(f.events), draws = meshDraws(f.events);
    assert.equal(recorded.length, 2); assert.equal(draws.length, 2);
    const attachment = f.events.find(event => event.desc?.colorAttachments).desc.colorAttachments[0].view.texture;
    assert.equal(attachment.format, format);
    for (const [index, copy] of recorded.entries()) {
      assert.equal(copy.source.texture, attachment);
      assert.equal(copy.destination.texture.format, format);
      assert.ok(sampled(draws[index]).includes(copy.destination.texture));
    }
    assert.equal(renderer.getRenderTarget(), null); assert.equal(renderer.getOutputRenderTarget(), null);
  });

test('linear canvas output samples its direct framebuffer without a second output conversion', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace; f.mesh(physical('linearGlass'));
  renderer.render(scene, camera); await renderer.waitForGPU();
  assert.equal(renderer._hdr, false); assert.equal(copies(f.events)[0].source.texture.format, 'bgra8unorm');
  assert.equal(meshDraws(f.events).length, 1);
});

test('precompiled viewport keeps its original format until resize advances the texture version', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const target = new THREE.RenderTarget(16, 16);
  renderer.setRenderTarget(target);
  const view = N.viewportTexture(N.screenUV, null, new THREE.FramebufferTexture(16, 16));
  const material = new THREE.MeshBasicNodeMaterial();
  material.colorNode = view.rgb; f.mesh(material);
  const previous = THREE.getConsoleFunction(), messages = [];
  THREE.setConsoleFunction((...args) => messages.push(args));
  t.after(() => THREE.setConsoleFunction(previous));
  await renderer.compileAsync(scene, camera);
  assert.equal(copies(f.events).length, 0);
  renderer.render(scene, camera); await renderer.waitForGPU();
  assert.deepEqual(messages, [['error', 'THREE.WebGPUBackend: copyFramebufferToTexture: Source and destination formats do not match.',
    'rgba8unorm', 'bgra8unorm']]);
  assert.equal(copies(f.events).length, 0);
  assert.ok(sampled(meshDraws(f.events)[0]).some(texture => texture.format === 'bgra8unorm'));
  target.setSize(8, 8);
  renderer.render(scene, camera); await renderer.waitForGPU();
  assert.equal(messages.length, 1);
  const recorded = copies(f.events);
  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].destination.texture.format, 'rgba8unorm');
  assert.equal(recorded[0].size.width, 8);
  assert.ok(sampled(meshDraws(f.events).at(-1)).includes(recorded[0].destination.texture));
});

test('compileAsync prepares viewport programs without copies and later renders preserve linear loads', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  f.mesh(physical('compiledGlass'));
  await renderer.compileAsync(scene, camera); assert.equal(copies(f.events).length, 0);
  renderer.render(scene, camera); await renderer.waitForGPU();
  const first = copies(f.events)[0]; assert.ok(first);
  const boundary = f.events.length;
  renderer.autoClear = false; renderer.render(scene, camera); await renderer.waitForGPU();
  const second = copies(f.events)[1]; assert.equal(second.source.texture, first.source.texture);
  assert.equal(second.destination.texture, first.destination.texture);
  const passes = f.events.slice(boundary).filter(event => event.desc?.depthStencilAttachment);
  assert.ok(passes.length > 0); assert.ok(passes.every(pass => pass.desc.colorAttachments[0].loadOp === 'load' &&
    pass.desc.depthStencilAttachment.depthLoadOp === 'load'));
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('empty native draws still execute framebuffer copies before and after their source updates', async t => {
  const f = await fixture(t), {renderer, scene, camera} = f;
  const image = new THREE.FramebufferTexture(16, 16), material = new THREE.MeshBasicNodeMaterial();
  const value = N.uniform(.5).setName('emptyCopy');
  value.updateBeforeType = 'object'; value.updateBefore = frame => frame.renderer.copyFramebufferToTexture(image);
  value.updateAfterType = 'object'; value.updateAfter = frame => frame.renderer.copyFramebufferToTexture(image);
  material.colorNode = N.vec3(value); const object = f.mesh(material); object.geometry.setDrawRange(0, 0);
  renderer.render(scene, camera); await renderer.waitForGPU();
  assert.equal(copies(f.events).length, 2); assert.equal(meshDraws(f.events).length, 0);
  assert.equal(renderer._getSampledTextureInputs().diagnostics.framebuffers.bindings, 0);
});

test('ordinary Physical transmission composes with source rectangular area lighting', async t => {
  THREE.RectAreaLightNode.setLTC(RectAreaLightTexturesLib.init());
  const f = await fixture(t), {renderer, scene, camera} = f;
  const light = new THREE.RectAreaLight(0xffffff, 2, 3, 2); light.position.z = 2; scene.add(light);
  f.mesh(physical(null)); renderer.render(scene, camera); await renderer.waitForGPU();
  const draws = meshDraws(f.events); assert.equal(draws.length, 1);
  assert.ok(code(draws[0]).includes('Transmission =') && code(draws[0]).includes('LTC_Evaluate'));
  assert.equal(sampled(draws[0]).filter(texture => texture.width === 64 && texture.height === 64).length, 2);
  assert.equal(copies(f.events).length, 1);
  assert.ok(sampled(draws[0]).includes(copies(f.events)[0].destination.texture));
});
