/** Public output routing through source TSL and the owned native command path.
 * Recording-device assertions cover selection, retained graphs and FIFO state;
 * actual shader pixels are checked by the browser source comparisons. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {LinearDisplayP3ColorSpace, LinearDisplayP3ColorSpaceImpl} from '../../upstream/three.js/examples/jsm/math/ColorSpaces.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const Renderer = createWebGPURendererClass(T);
function fixture(t, options = {}, RendererClass = Renderer) {
  const device = geometryDevice(); device.limits.maxTextureDimension2D = 8192; device.limits.maxBindingsPerBindGroup = 1000;
  device.limits.maxTextureArrayLayers = 256; device.limits.maxTextureDimension3D = 256;
  device.limits.maxColorAttachments = 8; device.limits.maxColorAttachmentBytesPerSample = 32;
  device.textures = [];
  device.createTexture = desc => {
    const texture = {dimension: '2d', sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      depthOrArrayLayers: desc.size.depthOrArrayLayers ?? desc.size[2] ?? 1,
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createRenderPipeline = desc => {
    const pipeline = {...desc, getBindGroupLayout: () => ({})}; device.pipelines.push(pipeline); return pipeline;
  };
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  let configured, acquired = 0;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { acquired++; return device.createTexture({size: [canvas.width, canvas.height], format: configured.format, usage: 16}); },
  })};
  const renderer = new RendererClass({canvas, device, ...options}); t.after(() => renderer.dispose());
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const material = new T.MeshBasicNodeMaterial(); material.colorNode = T.TSL.vec3(.125, .375, .625);
  scene.add(new T.Mesh(new T.PlaneGeometry(), material));
  const target = new T.RenderTarget(16, 12); t.after(() => target.dispose());
  return {renderer, device, scene, camera, target, acquired: () => acquired};
}
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const drawPasses = device => device.passes.filter(pass => pass.draws.length);
const nativeDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const code = draw => draw.pipeline.fragment.module.code;
function uniformWords(draw) {
  return [...draw.groups.values()].flatMap(({group, offsets}) => group.layout.entries
    .filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding)
    .flatMap((entry, index) => {
      const resource = group.entries.find(value => value.binding === entry.binding).resource;
      const bytes = draw.contents.get(resource.buffer), offset = (resource.offset ?? 0) + (offsets[index] ?? 0);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)];
    }));
}

function registeredToneMapping(renderer, mapping, name = 'registeredToneMapping', gain = null) {
  const fn = T.TSL.Fn(([color, exposure]) => {
    const exposed = color.mul(exposure);
    const output = exposed.div(exposed.add(.875));
    return gain ? output.mul(gain) : output;
  }).setLayout({name, type: 'vec3', inputs: [{name: 'color', type: 'vec3'}, {name: 'exposure', type: 'float'}]});
  renderer.library.addToneMapping(fn, mapping);
  return fn;
}

function useDisplayP3WorkingSpace(t) {
  const management = T.ColorManagement, previous = management.spaces[LinearDisplayP3ColorSpace];
  const working = management.workingColorSpace, enabled = management.enabled;
  management.define({[LinearDisplayP3ColorSpace]: LinearDisplayP3ColorSpaceImpl});
  management.workingColorSpace = LinearDisplayP3ColorSpace; management.enabled = true;
  t.after(() => {
    management.workingColorSpace = working; management.enabled = enabled;
    if (previous === undefined) delete management.spaces[LinearDisplayP3ColorSpace];
    else management.spaces[LinearDisplayP3ColorSpace] = previous;
  });
}

function sourceOutputBuilder(t, renderer, texture) {
  // The pinned NodeManager.getOutputNode constructs this graph independently
  // of the candidate's output-quad cache. Build it at the accepted call state.
  const material = new T.NodeMaterial(), quad = new T.QuadMesh(material);
  material.fragmentNode = T.TSL.texture(texture, T.TSL.screenUV).renderOutput(renderer.toneMapping, renderer.currentColorSpace);
  t.after(() => material.dispose());
  const builder = new T.WGSLNodeBuilder(quad, renderer);
  builder.scene = quad; builder.camera = quad.camera; builder.build();
  return builder;
}

for (const mapping of [T.CustomToneMapping, 42])
test(`registered native tone operator ${mapping} compiles the pinned source graph into an output target`, async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target); f.renderer.toneMapping = mapping;
  registeredToneMapping(f.renderer, mapping);
  await f.renderer.init();
  f.renderer._frameBufferTargets ??= new Map();
  const internal = T.Renderer.prototype._getFrameBufferTarget.call(f.renderer);
  const quad = f.renderer._outputQuad(internal);
  // RendererReferenceNode resolves its renderer-owned uniform on first setup.
  // Warm that source inference on both sides before comparing complete WGSL;
  // the queued cold tests below separately assert its captured exposure bytes.
  const warmup = new T.WGSLNodeBuilder(quad, f.renderer);
  warmup.scene = quad; warmup.camera = quad.camera; warmup.build();
  await f.renderer.compileAsync(f.scene, f.camera);
  const source = new T.WGSLNodeBuilder(quad, f.renderer);
  source.scene = quad; source.camera = quad.camera; source.build();
  assert.equal(f.device.submissions.length, 0); assert.equal(f.acquired(), 0);
  assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.equal(draws.length, 2); assert.match(code(draws[1]), /registeredToneMapping/);
  assert.equal(draws[1].pipeline.vertex.module.code, source.vertexShader);
  assert.equal(code(draws[1]), source.fragmentShader);
  assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('registered output operators capture queued exposure and graph uniforms with their own targets', async t => {
  const f = fixture(t), second = new T.RenderTarget(9, 7); t.after(() => second.dispose());
  const gain = T.TSL.uniform(.25).setName('registeredGain');
  registeredToneMapping(f.renderer, T.CustomToneMapping, 'registeredFirst', gain);
  registeredToneMapping(f.renderer, 42, 'registeredSecond', gain);
  f.renderer.setOutputRenderTarget(f.target); f.renderer.toneMapping = T.CustomToneMapping;
  f.renderer.toneMappingExposure = .625; await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.renderer.setRenderTarget(null); f.renderer.setOutputRenderTarget(second);
  gain.value = .75; f.renderer.toneMapping = 42; f.renderer.toneMappingExposure = 1.375;
  f.renderer.render(f.scene, f.camera); gain.value = .9375; f.renderer.toneMappingExposure = 3.25;
  await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 4); assert.equal(f.acquired(), 0);
  assert.match(code(draws[1]), /registeredFirst/); assert.match(code(draws[3]), /registeredSecond/);
  assert.ok(uniformWords(draws[1]).includes(.625)); assert.ok(uniformWords(draws[1]).includes(.25));
  assert.ok(uniformWords(draws[3]).includes(1.375)); assert.ok(uniformWords(draws[3]).includes(.75));
  assert.equal(passes[1].desc.colorAttachments[0].view.texture.width, 16);
  assert.equal(passes[3].desc.colorAttachments[0].view.texture.width, 9);
  assert.equal(f.renderer.toneMappingExposure, 3.25); assert.equal(gain.value, .9375);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('registered output mapping keeps accepted exposures and clear selection semantics', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.setOutputRenderTarget(f.target); f.renderer.toneMapping = T.CustomToneMapping;
  f.renderer.toneMappingExposure = .375; const first = f.renderer.renderAsync(f.scene, f.camera);
  await f.renderer.init();
  f.renderer.setRenderTarget(null); f.renderer.toneMappingExposure = 1.875;
  f.renderer.render(f.scene, f.camera); f.renderer.toneMappingExposure = 3.5;
  await first; await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 4);
  assert.ok(uniformWords(draws[1]).includes(.375)); assert.ok(uniformWords(draws[3]).includes(1.875));
  f.renderer.setRenderTarget(null); f.renderer.clear(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 5, 'a default clear runs the registered output transform');
  assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.setRenderTarget(f.target); f.renderer.clear(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 5, 'explicit target clears do not run output conversion');
  assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('tone mapping changes keep the same output quad and material while queued draws retain their operators', async t => {
  const {renderer, scene, camera, device} = fixture(t);
  const calls = [];
  renderer.setRenderObjectFunction(function (object, root, view, geometry, material) {
    if (object.isQuadMesh) calls.push({object, material, version: material.version, node: material.fragmentNode});
    this.renderObject(...arguments);
  });
  await renderer.init();
  renderer.toneMapping = T.ReinhardToneMapping;
  renderer.render(scene, camera);
  const random = t.mock.method(Math, 'random');
  for (const mapping of [T.ReinhardToneMapping, T.ACESFilmicToneMapping, T.ReinhardToneMapping]) {
    renderer.toneMapping = mapping;
    renderer.render(scene, camera);
  }
  random.mock.restore();
  assert.equal(random.mock.callCount(), 0, 'the original output objects already own their UUIDs');
  assert.equal(calls.length, 4);
  for (const call of calls) {
    assert.equal(call.object, calls[0].object);
    assert.equal(call.material, calls[0].material);
  }
  assert.deepEqual(calls.map(c => c.version), [0, 0, 1, 2]);
  assert.equal(calls[0].node, calls[1].node);
  assert.notEqual(calls[1].node, calls[2].node);
  assert.notEqual(calls[0].node, calls[3].node);
  await drain(renderer);
  const draws = nativeDraws(device);
  assert.equal(draws.length, 8);
  assert.match(code(draws[1]), /reinhardToneMapping/);
  assert.match(code(draws[5]), /acesFilmicToneMapping/i);
  assert.match(code(draws[7]), /reinhardToneMapping/);
});

test('an Inspector render inside output setup can replace the public tone graph before capture', async t => {
  const {renderer, scene, camera, device} = fixture(t);
  await renderer.init();
  renderer.toneMapping = T.ReinhardToneMapping;
  let outer;
  const observed = [];
  renderer.inspector.beginRender = (uid, root) => {
    if (!root.isQuadMesh) return;
    observed.push(root);
    if (outer) return;
    outer = root;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.render(scene, camera);
  };
  renderer.render(scene, camera);
  await drain(renderer);
  assert.equal(observed.length, 2);
  assert.equal(observed[1], outer);
  const draws = nativeDraws(device);
  assert.equal(draws.length, 4);
  for (const i of [1, 3]) assert.match(code(draws[i]), /acesFilmicToneMapping/i);
  assert.equal(renderer._nodeCaptureBytes, 0);
});

test('registered output graph transitions preserve the source cache and retire accepted older graphs after submission', async t => {
  const f = fixture(t), builds = [];
  const operator = (name, bias) => T.TSL.Fn(([color, exposure]) => {
    builds.push(name); return color.mul(exposure).add(bias);
  }).setLayout({name, type: 'vec3', inputs: [{name: 'color', type: 'vec3'}, {name: 'exposure', type: 'float'}]});
  f.renderer.library.addToneMapping(operator('registeredOriginal', .125), T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const internal = f.renderer._frameBufferTargets.get(f.target), cache = f.renderer._outputQuads.get(internal);
  // The pinned output key excludes the library entry. An unchanged current
  // graph keeps its first construction; switching the key builds anew.
  f.renderer.library.toneMappingNodes.set(T.CustomToneMapping, operator('registeredReplacement', .875));
  f.renderer.render(f.scene, f.camera);
  f.renderer.toneMapping = T.ReinhardToneMapping; f.renderer.render(f.scene, f.camera);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.render(f.scene, f.camera);
  assert.equal(cache.records.size, 3, 'all still-queued graph generations retain their materials');
  await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 8);
  assert.match(code(draws[1]), /registeredOriginal/); assert.match(code(draws[3]), /registeredOriginal/);
  assert.match(code(draws[5]), /reinhardToneMapping/); assert.match(code(draws[7]), /registeredReplacement/);
  assert.deepEqual(builds, ['registeredOriginal', 'registeredReplacement']);
  assert.equal(cache.records.size, 1); assert.equal(cache.quads.size, 1);
  const destination = f.renderer._targets.capture(f.target);
  assert.equal(destination._dispatcher.diagnostics.scenes, 1); assert.equal(destination._wanted.size, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.acquired(), 0);
});

test('accepted registered output graphs survive removal of their live library entry', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.toneMappingExposure = .625;
  f.renderer.setOutputRenderTarget(f.target); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer._pending.length, 2);
  f.renderer.library.toneMappingNodes.delete(T.CustomToneMapping);
  f.renderer.toneMappingExposure = 1.875;
  await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 2);
  assert.match(code(draws[1]), /registeredToneMapping/);
  assert.ok(uniformWords(draws[1]).includes(.625));
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.acquired(), 0);
});

test('a registered graph error uses the r186 fallback and retires when a valid operator replaces it', async t => {
  const f = fixture(t), previous = T.getConsoleFunction(), diagnostics = [];
  T.setConsoleFunction((level, message) => { if (level === 'error') diagnostics.push(message); });
  t.after(() => T.setConsoleFunction(previous));
  f.renderer.library.addToneMapping(T.TSL.Fn(() => { throw new Error('registered graph failed'); }), T.CustomToneMapping);
  registeredToneMapping(f.renderer, 42);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init();
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(diagnostics.length, 1);
  assert.match(diagnostics[0], /^THREE\.TSL: Error: registered graph failed/);
  const internal = f.renderer._frameBufferTargets.get(f.target), cache = f.renderer._outputQuads.get(internal);
  const failed = [...cache.records][0];
  assert.equal(failed.references, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer._pending.length, 0); assert.equal(nativeDraws(f.device).length, 2);
  f.renderer.toneMapping = 42; await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(cache.records.has(failed), false); assert.equal(cache.records.size, 1);
  assert.equal(f.renderer._outputQuadLeases.has(failed.quad), false);
  assert.equal(nativeDraws(f.device).length, 4); assert.equal(f.acquired(), 0);
  assert.match(code(nativeDraws(f.device).at(-1)), /registeredToneMapping/);
  assert.equal(diagnostics.length, 1);
});

test('disposing queued registered output releases every retained graph and request', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const internal = f.renderer._frameBufferTargets.get(f.target), cache = f.renderer._outputQuads.get(internal);
  const record = [...cache.records][0]; assert.equal(record.references, 1);
  f.target.dispose(); await assert.rejects(drain(f.renderer), /disposed|replaced|stale/i);
  assert.equal(record.references, 0); assert.equal(cache.records.size, 0); assert.equal(cache.quads.size, 0);
  assert.equal(f.renderer._outputQuadLeases.has(record.quad), false);
  assert.equal(f.renderer._outputQuads.size, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.acquired(), 0);
});

test('RenderPipeline applies a registered operator to canvas after registration before initialization', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.toneMappingExposure = .625;
  const pipeline = new T.RenderPipeline(f.renderer, T.TSL.vec4(.125, .375, .625, 1));
  t.after(() => pipeline.dispose());
  await f.renderer.init(); pipeline.render(); await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 1);
  assert.match(code(draws[0]), /registeredToneMapping/); assert.match(code(draws[0]), /sRGBTransferOETF/);
  assert.ok(uniformWords(draws[0]).includes(.625)); assert.equal(f.acquired(), 1);
  assert.equal(f.renderer.toneMapping, T.CustomToneMapping); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const mapping of [T.CustomToneMapping, 42])
test(`registered native canvas operator ${mapping} compiles and submits the unchanged source output graph`, async t => {
  const depth = mapping === T.CustomToneMapping;
  const f = fixture(t, {antialias: true, depth}); registeredToneMapping(f.renderer, mapping);
  f.renderer.toneMapping = mapping; await f.renderer.init();
  f.renderer._frameBufferTargets ??= new Map();
  const internal = T.Renderer.prototype._getFrameBufferTarget.call(f.renderer);
  const quad = f.renderer._outputQuad(internal);
  const warmup = new T.WGSLNodeBuilder(quad, f.renderer);
  warmup.scene = quad; warmup.camera = quad.camera; warmup.build();
  await f.renderer.compileAsync(f.scene, f.camera);
  const source = new T.WGSLNodeBuilder(quad, f.renderer);
  source.scene = quad; source.camera = quad.camera; source.build();
  assert.equal(f.device.submissions.length, 0); assert.equal(f.acquired(), 0);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getOutputRenderTarget(), null);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 2); assert.equal(f.acquired(), 1);
  assert.equal(draws[1].pipeline.vertex.module.code, source.vertexShader);
  assert.equal(code(draws[1]), source.fragmentShader);
  assert.match(code(draws[1]), /registeredToneMapping/); assert.match(code(draws[1]), /sRGBTransferOETF/);
  assert.equal(draws[1].pipeline.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(draws[1].pipeline.multisample.count, 1);
  // Source output is single-sample but retains the optional canvas depth
  // attachment and NodeMaterial's default depth test/write with autoClear=false.
  if (depth) {
    assert.equal(passes[1].desc.depthStencilAttachment.view.texture.sampleCount, 1);
    assert.equal(passes[1].desc.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(draws[1].pipeline.depthStencil.depthWriteEnabled, true);
    assert.equal(draws[1].pipeline.depthStencil.depthCompare, 'less-equal');
  } else {
    assert.equal(passes[1].desc.depthStencilAttachment, undefined);
    assert.equal(draws[1].pipeline.depthStencil, undefined);
  }
  const resolved = passes[0].desc.colorAttachments[0].resolveTarget ?? passes[0].desc.colorAttachments[0].view;
  assert.ok([...draws[1].groups.values()].some(({group}) => group.entries.some(entry => entry.resource?.texture === resolved.texture)));
  assert.equal(f.renderer.toneMapping, mapping); assert.equal(f.renderer.outputColorSpace, T.SRGBColorSpace);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued native canvas operators retain their accepted exposures and graph uniforms', async t => {
  const f = fixture(t), gain = T.TSL.uniform(.25).setName('canvasGain');
  registeredToneMapping(f.renderer, T.CustomToneMapping, 'canvasFirst', gain);
  registeredToneMapping(f.renderer, 42, 'canvasSecond', gain);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.toneMappingExposure = .625;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  gain.value = .75; f.renderer.toneMapping = 42; f.renderer.toneMappingExposure = 1.375;
  f.renderer.render(f.scene, f.camera); gain.value = .9375; f.renderer.toneMappingExposure = 3.25;
  await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.equal(draws.length, 4); assert.equal(f.acquired(), 2);
  assert.match(code(draws[1]), /canvasFirst/); assert.match(code(draws[3]), /canvasSecond/);
  assert.ok(uniformWords(draws[1]).includes(.625)); assert.ok(uniformWords(draws[1]).includes(.25));
  assert.ok(uniformWords(draws[3]).includes(1.375)); assert.ok(uniformWords(draws[3]).includes(.75));
  assert.equal(f.renderer.toneMappingExposure, 3.25); assert.equal(gain.value, .9375);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native canvas output reads exposure after init and retains it through asynchronous preparation', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.toneMappingExposure = .125;
  const first = f.renderer.renderAsync(f.scene, f.camera);
  f.renderer.toneMappingExposure = .375; await f.renderer.init();
  f.renderer.toneMappingExposure = 1.875; f.renderer.render(f.scene, f.camera);
  f.renderer.toneMappingExposure = 3.5; await first; await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.equal(draws.length, 4); assert.equal(f.acquired(), 2);
  assert.ok(uniformWords(draws[1]).includes(.375)); assert.ok(uniformWords(draws[3]).includes(1.875));
  assert.equal(f.renderer.toneMappingExposure, 3.5); assert.equal(f.renderer.getRenderTarget(), null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native canvas transform changes preserve linear color, depth and stencil history plus source graph identity', async t => {
  const f = fixture(t, {antialias: true, stencil: true}), builds = [];
  const operator = (name, bias) => T.TSL.Fn(([color, exposure]) => {
    builds.push(name); return color.mul(exposure).add(bias);
  }).setLayout({name, type: 'vec3', inputs: [{name: 'color', type: 'vec3'}, {name: 'exposure', type: 'float'}]});
  f.renderer.library.addToneMapping(operator('canvasOriginal', .125), T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  const internal = f.renderer._frameBufferTargets.get(f.renderer.getCanvasTarget());
  const cache = f.renderer._outputQuads.get(internal);
  f.renderer.autoClear = false;
  f.renderer.library.toneMappingNodes.set(T.CustomToneMapping, operator('canvasReplacement', .875));
  f.renderer.render(f.scene, f.camera);
  f.renderer.toneMapping = T.ReinhardToneMapping; f.renderer.render(f.scene, f.camera);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.render(f.scene, f.camera);
  assert.equal(cache.records.size, 3, 'queued graph generations keep independent leases');
  await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 8); assert.equal(f.acquired(), 4);
  assert.match(code(draws[1]), /canvasOriginal/); assert.match(code(draws[3]), /canvasOriginal/);
  assert.match(code(draws[5]), /reinhardToneMapping/); assert.match(code(draws[7]), /canvasReplacement/);
  assert.deepEqual(builds, ['canvasOriginal', 'canvasReplacement']);
  const history = passes[0].desc.colorAttachments[0], depth = passes[0].desc.depthStencilAttachment.view.texture;
  for (const index of [2, 4, 6]) {
    const pass = passes[index].desc, color = pass.colorAttachments[0];
    assert.equal(color.view.texture, history.view.texture);
    assert.equal(color.resolveTarget.texture, history.resolveTarget.texture);
    assert.equal(pass.depthStencilAttachment.view.texture, depth);
    assert.equal(color.loadOp, 'load');
    assert.equal(pass.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(pass.depthStencilAttachment.stencilLoadOp, 'load');
  }
  assert.equal(cache.records.size, 1); assert.equal(cache.quads.size, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.getRenderTarget(), null);
});

test('temporarily disabling native canvas conversion retains the private target for later accumulated frames', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; await f.renderer.init();
  await f.renderer.renderAsync(f.scene, f.camera);
  const first = drawPasses(f.device)[0].desc, internal = f.renderer._frameBufferTargets.get(f.renderer.getCanvasTarget());
  f.renderer.autoClear = false; f.renderer.toneMapping = T.NoToneMapping; f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.notEqual(first.colorAttachments[0].view.texture.destroyed, true);
  assert.notEqual(first.depthStencilAttachment.view.texture.destroyed, true);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.outputColorSpace = T.SRGBColorSpace;
  await f.renderer.renderAsync(f.scene, f.camera);
  const passes = drawPasses(f.device), resumed = passes[3].desc;
  assert.equal(passes.length, 5); assert.equal(f.acquired(), 3);
  assert.equal(f.renderer._frameBufferTargets.get(f.renderer.getCanvasTarget()), internal);
  assert.equal(resumed.colorAttachments[0].view.texture, first.colorAttachments[0].view.texture);
  assert.equal(resumed.depthStencilAttachment.view.texture, first.depthStencilAttachment.view.texture);
  assert.equal(resumed.colorAttachments[0].loadOp, 'load');
  assert.equal(resumed.depthStencilAttachment.depthLoadOp, 'load');
});

test('changing a native output graph retires its owning canvas bridge while another canvas is active', async t => {
  const f = fixture(t), mainTarget = f.renderer.getCanvasTarget();
  registeredToneMapping(f.renderer, T.CustomToneMapping, 'canvasOriginal');
  registeredToneMapping(f.renderer, 42, 'canvasReplacement');
  f.renderer.toneMapping = T.CustomToneMapping;
  await f.renderer.renderAsync(f.scene, f.camera);
  const mainDispatcher = f.renderer._dispatcher, mainSession = f.renderer._session;
  const mainCache = f.renderer._outputQuads.get(f.renderer._frameBufferTargets.get(mainTarget));
  const original = [...mainCache.records][0];
  assert.ok(mainDispatcher.entry(original.quad));
  let configured;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture() { return f.device.createTexture({size: [canvas.width, canvas.height], format: configured.format, usage: 16}); },
  })};
  const preview = new T.CanvasTarget(canvas); t.after(() => preview.dispose());
  f.renderer.setCanvasTarget(preview); await f.renderer.renderAsync(f.scene, f.camera);
  const previewDispatcher = f.renderer._dispatcher;
  const previewCache = f.renderer._outputQuads.get(f.renderer._frameBufferTargets.get(preview));
  const previewRecord = [...previewCache.records][0];
  assert.notEqual(previewDispatcher, mainDispatcher); assert.ok(previewDispatcher.entry(previewRecord.quad));
  f.renderer.setCanvasTarget(mainTarget);
  assert.equal(f.renderer._dispatcher, previewDispatcher, 'public canvas selection does not activate a native session');
  f.renderer.toneMapping = 42; f.renderer.render(f.scene, f.camera);
  assert.equal(mainDispatcher.entry(original.quad), null, 'capture retires the bridge from its actual owning canvas');
  assert.ok(previewDispatcher.entry(previewRecord.quad), 'the other canvas keeps its current graph');
  assert.equal(f.renderer._outputQuadLeases.has(original.quad), false);
  await drain(f.renderer);
  assert.equal(f.renderer._dispatcher, mainDispatcher); assert.equal(f.renderer._session, mainSession);
  assert.equal(mainDispatcher.diagnostics.scenes, 1); assert.equal(previewDispatcher.diagnostics.scenes, 1);
  assert.equal(mainCache.records.size, 1); assert.equal(previewCache.records.size, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const alpha of [false, true])
test(`native canvas clear transforms signed linear colors with source alpha semantics (alpha=${alpha})`, async t => {
  const f = fixture(t, {alpha, stencil: true}); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.setClearColor(new T.Color(-.25, .5, 2), .25);
  await f.renderer.init(); await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.acquired(), 0); assert.equal(f.device.submissions.length, 0);
  f.renderer.clear(); await drain(f.renderer);
  const clear = f.device.passes[0].desc;
  assert.deepEqual(clear.colorAttachments[0].clearValue,
    alpha ? {r: -.0625, g: .125, b: .5, a: .25} : {r: -.25, g: .5, b: 2, a: .25});
  assert.equal(nativeDraws(f.device).length, 1); assert.equal(f.acquired(), 1);
  f.renderer.clearDepth(); await drain(f.renderer);
  const depthOnly = f.device.passes.at(-2).desc;
  assert.equal(depthOnly.colorAttachments[0].loadOp, 'load');
  assert.equal(depthOnly.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(depthOnly.depthStencilAttachment.stencilLoadOp, 'load');
  assert.equal(nativeDraws(f.device).length, 2); assert.equal(f.acquired(), 2);
  f.renderer.setClearColor(0x13579b, .25);
  f.renderer.setRenderTarget(f.target); f.renderer.clear(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 2); assert.equal(f.acquired(), 2);
  assert.equal(f.renderer.getRenderTarget(), f.target); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native canvas source graph and scene callbacks observe truthful output and private target state', async t => {
  const f = fixture(t, {antialias: true}), graphs = [], callbacks = [];
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.toneMappingExposure = .625;
  const state = () => ({target: f.renderer.getRenderTarget(), output: f.renderer.getOutputRenderTarget(),
    tone: f.renderer.toneMapping, currentTone: f.renderer.currentToneMapping, exposure: f.renderer.toneMappingExposure,
    space: f.renderer.outputColorSpace, currentSpace: f.renderer.currentColorSpace, samples: f.renderer.currentSamples});
  f.renderer.library.addToneMapping(T.TSL.Fn(([color, exposure]) => {
    graphs.push(state()); return color.mul(exposure);
  }).setLayout({name: 'canvasTruthfulState', type: 'vec3', inputs: [{name: 'color', type: 'vec3'}, {name: 'exposure', type: 'float'}]}), T.CustomToneMapping);
  f.scene.onBeforeRender = (renderer, scene, camera, target) => callbacks.push({phase: 'before', argument: target, ...state()});
  f.scene.onAfterRender = (renderer, scene, camera, target) => callbacks.push({phase: 'after', argument: target, ...state()});
  await f.renderer.init(); await f.renderer.compileAsync(f.scene, f.camera);
  const internal = f.renderer._frameBufferTargets.get(f.renderer.getCanvasTarget());
  assert.deepEqual(graphs, [], 'r186 compileAsync prepares the scene without running the application output graph');
  assert.equal(callbacks.length, 1); assert.equal(callbacks[0].phase, 'before');
  assert.equal(callbacks[0].target, null); assert.equal(callbacks[0].argument, internal);
  callbacks.length = 0;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.deepEqual(graphs, [{target: null, output: null, tone: T.CustomToneMapping,
    currentTone: T.CustomToneMapping, exposure: .625, space: T.SRGBColorSpace, currentSpace: T.SRGBColorSpace, samples: 0}]);
  assert.deepEqual(callbacks.map(value => value.phase), ['before', 'after']);
  assert.equal(callbacks[0].target, internal); assert.equal(callbacks[0].argument, internal);
  assert.equal(callbacks[0].tone, T.CustomToneMapping); assert.equal(callbacks[0].currentTone, T.NoToneMapping);
  assert.equal(callbacks[0].space, T.SRGBColorSpace); assert.equal(callbacks[0].currentSpace, T.LinearSRGBColorSpace);
  assert.equal(callbacks[1].target, null); assert.equal(callbacks[1].argument, internal);
  assert.equal(callbacks[1].currentTone, T.CustomToneMapping); assert.equal(callbacks[1].currentSpace, T.SRGBColorSpace);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.toneMappingExposure, .625);
});

test('accepted native canvas output survives removal of its live registered operator', async t => {
  const f = fixture(t); registeredToneMapping(f.renderer, T.CustomToneMapping);
  f.renderer.toneMapping = T.CustomToneMapping; f.renderer.toneMappingExposure = .625;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.renderer.library.toneMappingNodes.delete(T.CustomToneMapping); f.renderer.toneMappingExposure = 1.875;
  await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.equal(draws.length, 2); assert.equal(f.acquired(), 1);
  assert.match(code(draws[1]), /registeredToneMapping/); assert.ok(uniformWords(draws[1]).includes(.625));
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('unregistered native tone operators retain the r186 diagnostic and input color graph', async t => {
  const f = fixture(t), previous = T.getConsoleFunction(), diagnostics = [];
  T.setConsoleFunction((level, message, value) => {
    if (level === 'error') diagnostics.push([message, value]);
  });
  t.after(() => T.setConsoleFunction(previous));
  f.renderer.setOutputRenderTarget(f.target); f.renderer.toneMapping = T.CustomToneMapping;
  await f.renderer.init();
  assert.deepEqual(diagnostics, []);
  for (const mapping of [T.CustomToneMapping, T.CustomToneMapping, T.LinearToneMapping, 42]) {
    f.renderer.toneMapping = mapping; f.renderer.render(f.scene, f.camera);
    await drain(f.renderer);
  }
  const output = nativeDraws(f.device).filter((_, i) => i % 2);
  assert.equal(output.length, 4);
  assert.doesNotMatch(code(output[0]), /linearToneMapping/);
  assert.equal(code(output[0]), code(output[1]));
  assert.match(code(output[2]), /linearToneMapping/);
  assert.equal(code(output[3]), code(output[0]));
  assert.deepEqual(diagnostics, [T.CustomToneMapping, 42].map(mapping =>
    ['THREE.ToneMappingNode: Unsupported Tone Mapping configuration.', mapping]));
  assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native output consults the application tone lookup only during source graph construction', async t => {
  const f = fixture(t), r = f.renderer, library = r.library, calls = [];
  const operator = registeredToneMapping(r, 99, 'applicationTone');
  Object.defineProperty(library, 'getToneMappingFunction', {get() {
    calls.push(['get', this === library]);
    return function (mapping) { calls.push([mapping, this === library]); return operator; };
  }});
  r.toneMapping = T.CustomToneMapping;
  await r.init();
  assert.deepEqual(calls, []);
  r.setOutputRenderTarget(f.target);
  for (const mapping of [T.CustomToneMapping, T.CustomToneMapping, T.LinearToneMapping, 42, 42]) {
    r.toneMapping = mapping;
    r.toneMappingExposure += .125;
    await r.renderAsync(f.scene, f.camera);
    const output = nativeDraws(f.device).at(-1);
    assert.match(code(output), /applicationTone/);
    assert.ok(uniformWords(output).includes(r.toneMappingExposure));
  }
  assert.deepEqual(calls, [T.CustomToneMapping, T.LinearToneMapping, 42].flatMap(op => [['get', true], [op, true]]));
  assert.equal(f.acquired(), 0); assert.equal(r._nodeCaptureBytes, 0);
});

test('a throwing tone lookup on the first clear keeps the source fallback until the operator changes', async t => {
  const f = fixture(t), r = f.renderer, error = new Error('lookup failed');
  const previous = T.getConsoleFunction(), diagnostics = [];
  T.setConsoleFunction((level, message) => { if (level === 'error') diagnostics.push(message); });
  t.after(() => T.setConsoleFunction(previous));
  const operator = registeredToneMapping(r, 99, 'retriedTone');
  let calls = 0;
  r.library.getToneMappingFunction = () => {
    if (++calls === 1) throw error;
    return operator;
  };
  r.toneMapping = T.CustomToneMapping;
  r.setOutputRenderTarget(f.target);
  await r.compileAsync(f.scene, f.camera);
  assert.equal(calls, 0);
  r.clear();
  await drain(r);
  assert.equal(calls, 1);
  assert.equal(diagnostics.length, 1);
  assert.match(diagnostics[0], /^THREE\.TSL: Error: lookup failed/);
  assert.equal(r.getRenderTarget(), null);
  assert.equal(r._nodeCaptureBytes, 0);
  assert.equal(r._pending.length, 0);
  const fallback = code(nativeDraws(f.device).at(-1));
  await r.renderAsync(f.scene, f.camera);
  assert.equal(calls, 1);
  assert.equal(code(nativeDraws(f.device).at(-1)), fallback);
  r.toneMapping = 42;
  r.setRenderTarget(null);
  await r.renderAsync(f.scene, f.camera);
  assert.equal(calls, 2);
  assert.equal(diagnostics.length, 1);
  assert.match(code(nativeDraws(f.device).at(-1)), /retriedTone/);
  assert.equal(r._nodeCaptureBytes, 0);
});

test('Studio canvas keeps the source graph for an overridden built-in tone lookup', async t => {
  const Studio = createWebGPURendererClass(T, {visualPreset: 'studio', forwardStudio: true});
  const f = fixture(t, {}, Studio), r = f.renderer;
  const operator = registeredToneMapping(r, 99, 'overriddenLinear');
  r.toneMapping = T.LinearToneMapping;
  r.library.getToneMappingFunction = () => operator;
  await r.init();
  await r.renderAsync(f.scene, f.camera);
  assert.match(code(nativeDraws(f.device).at(-1)), /overriddenLinear/);
  assert.equal(f.acquired(), 1);
});

test('working-linear default output renders directly to its physical target without canvas acquisition', async t => {
  const f = fixture(t); f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  assert.equal(f.renderer.setOutputRenderTarget(f.target), undefined);
  assert.equal(f.renderer.getOutputRenderTarget(), f.target); assert.equal(f.renderer.getRenderTarget(), null);
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(f.acquired(), 0); assert.equal(nativeDraws(f.device).length, 1);
  assert.equal(f.renderer.getRenderTarget(), null);
  const pass = drawPasses(f.device)[0];
  assert.equal(pass.desc.colorAttachments[0].view.texture.width, 16);
  assert.equal(pass.desc.colorAttachments[0].view.texture.height, 12);
  assert.equal(f.renderer._outputQuads.size, 0);
});

test('linear Display-P3 working output matches source direct and ordinary target selection without a transfer', async t => {
  useDisplayP3WorkingSpace(t);
  const f = fixture(t), explicit = new T.RenderTarget(5, 3); t.after(() => explicit.dispose());
  const currentSpace = Object.getOwnPropertyDescriptor(T.Renderer.prototype, 'currentColorSpace').get;
  const needsTarget = Object.getOwnPropertyDescriptor(T.Renderer.prototype, 'needsFrameBufferTarget').get;
  f.renderer.outputColorSpace = LinearDisplayP3ColorSpace; f.renderer.setOutputRenderTarget(f.target);
  assert.equal(f.renderer.currentColorSpace, currentSpace.call(f.renderer));
  assert.equal(f.renderer.needsFrameBufferTarget, needsTarget.call(f.renderer));
  assert.equal(f.renderer.needsFrameBufferTarget, false);
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.outputColorSpace = T.SRGBColorSpace; f.renderer.setRenderTarget(explicit);
  assert.equal(f.renderer.currentColorSpace, currentSpace.call(f.renderer));
  assert.equal(f.renderer.currentColorSpace, LinearDisplayP3ColorSpace);
  assert.equal(f.renderer.needsFrameBufferTarget, needsTarget.call(f.renderer));
  assert.equal(f.renderer.needsFrameBufferTarget, false);
  await f.renderer.renderAsync(f.scene, f.camera);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 2);
  assert.deepEqual(passes.map(pass => pass.desc.colorAttachments[0].view.texture.width), [16, 5]);
  for (const draw of draws) assert.doesNotMatch(code(draw), /sRGBTransfer(?:EOTF|OETF)/);
  assert.equal(f.renderer._outputQuads.size, 0); assert.equal(f.acquired(), 0);
  assert.equal(f.renderer.getRenderTarget(), explicit); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('linear Display-P3 working intermediate and sRGB output retain the pinned source WGSL', async t => {
  useDisplayP3WorkingSpace(t);
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const internal = f.renderer._frameBufferTargets.get(f.target);
  assert.equal(internal.texture.colorSpace, LinearDisplayP3ColorSpace);
  const source = sourceOutputBuilder(t, f.renderer, internal.texture);
  await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 2); assert.equal(passes.length, 2);
  assert.equal(draws[1].pipeline.vertex.module.code, source.vertexShader);
  assert.equal(code(draws[1]), source.fragmentShader);
  assert.match(code(draws[1]), /mat3x3<f32>\(/);
  assert.match(code(draws[1]), /sRGBTransferOETF/);
  assert.doesNotMatch(code(draws[1]), /sRGBTransferEOTF/);
  assert.deepEqual(passes.map(pass => pass.desc.colorAttachments[0].view.texture.format), ['rgba16float', 'rgba8unorm']);
  assert.equal(f.renderer.getRenderTarget(), f.target); assert.equal(f.acquired(), 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued working-space output changes retain the source intermediate tag and accepted conversion graphs', async t => {
  useDisplayP3WorkingSpace(t);
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  const internal = f.renderer._frameBufferTargets.get(f.target);
  const first = sourceOutputBuilder(t, f.renderer, internal.texture);
  T.ColorManagement.workingColorSpace = T.LinearSRGBColorSpace;
  f.renderer.outputColorSpace = LinearDisplayP3ColorSpace;
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer._frameBufferTargets.get(f.target), internal);
  // Source tags the private image at creation, even when a later output graph
  // samples it under another working space. Both conversions belong to TSL.
  assert.equal(internal.texture.colorSpace, LinearDisplayP3ColorSpace);
  const second = sourceOutputBuilder(t, f.renderer, internal.texture);
  assert.equal(f.renderer._pending.length, 4, 'both accepted scene/output pairs are still awaiting preparation');
  T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 4);
  assert.equal(code(draws[1]), first.fragmentShader); assert.equal(code(draws[3]), second.fragmentShader);
  assert.match(code(draws[1]), /sRGBTransferOETF/); assert.doesNotMatch(code(draws[3]), /sRGBTransferOETF/);
  assert.equal(passes[0].desc.colorAttachments[0].view.texture, passes[2].desc.colorAttachments[0].view.texture);
  assert.equal(passes[1].desc.colorAttachments[0].view.texture, passes[3].desc.colorAttachments[0].view.texture);
  assert.equal(T.ColorManagement.workingColorSpace, LinearDisplayP3ColorSpace);
  assert.equal(f.renderer.outputColorSpace, T.LinearSRGBColorSpace);
  assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('Studio depth-only clears preserve the accepted value under the next native node inset', async t => {
  const Studio = createWebGPURendererClass(T, {visualPreset: 'studio', forwardStudio: true});
  const {renderer: r, device, scene, camera} = fixture(t, {antialias: true}, Studio);
  await r.init();
  r.render(scene, camera);
  r.setClearDepth(.75);
  r.clearDepth();
  r.setClearDepth(.125);
  r.setViewport(4, 4, 16, 16);
  r.setScissor(4, 4, 16, 16);
  r.setScissorTest(true);
  r.autoClear = false;
  r.render(scene, camera);
  r.render(scene, camera);
  await drain(r);
  const passes = device.passes.filter(pass => pass.desc.depthStencilAttachment);
  assert.equal(passes.length, 4);
  assert.equal(passes[1].desc.depthStencilAttachment.depthClearValue, .25, 'fixed clear uses reversed depth');
  assert.equal(passes[2].draws[0].pipeline.depthStencil.depthCompare, 'less-equal');
  const depth = passes[2].desc.depthStencilAttachment;
  assert.equal(depth.depthLoadOp, 'clear');
  assert.equal(depth.depthClearValue, .75, 'the native draw uses the captured clear in its own convention');
  assert.equal(passes[2].desc.colorAttachments[0].loadOp, 'load');
  assert.equal(passes[3].desc.depthStencilAttachment.depthLoadOp, 'load', 'never overwrite depth from a draw');
  assert.equal(r.getClearDepth(), .125);
});

test('Studio canvas preserves source target and quad lifetime without a second scene submission', async t => {
  const Studio = createWebGPURendererClass(T, {visualPreset: 'studio', forwardStudio: true});
  const {renderer: r, scene, camera, acquired} = fixture(t, {}, Studio);
  const {memory, render} = r.info, before = [], after = [];
  scene.onBeforeRender = (renderer, root, view, target) => before.push([target, target.texture.version, memory.textures]);
  scene.onAfterRender = () => after.push([r.getRenderTarget(), render.calls, render.drawCalls]);
  await r.init();
  await r.compileAsync(scene, camera);
  const target = r._frameBufferTargets.get(r.getCanvasTarget());
  assert.equal(memory.renderTargets, 1);
  assert.equal(memory.textures, 2);
  assert.equal(r.info.memoryMap.get(target.texture), 64 * 64 * 8);
  assert.equal(target.texture.version, before[0][1] + 1);
  assert.equal(r._outputQuads.size, 0);
  assert.equal(acquired(), 0);
  const cache = () => r._outputQuads.get(target)?.quads.values().next().value;
  await r.renderAsync(scene, camera);
  const quad = cache();
  assert.ok(quad?.isQuadMesh);
  assert.equal(quad.name, 'Output Color Transform');
  assert.equal(acquired(), 1);
  await r.renderAsync(scene, camera);
  assert.equal(cache(), quad);
  assert.deepEqual(before.map(([t,, n]) => [t === target, n]), [[true, 0], [true, 2], [true, 2]]);
  assert.deepEqual(after, [[null, 2, 2], [null, 4, 4]]);
  assert.equal(render.triangles, 6);
  r.setSize(48, 24);
  await r.renderAsync(scene, camera);
  assert.equal(cache(), quad);
  assert.equal(r.info.memoryMap.get(target.texture), 48 * 24 * 8);
  assert.equal(memory.textures, 2);
  assert.equal(acquired(), 3);
  await r.dispose();
  assert.equal(r._outputQuads.size, 0);
  assert.equal(memory.textures, 0);
});

test('Studio canvas reuses the same output objects for clear and a direct mesh', async t => {
  const Studio = createWebGPURendererClass(T, {visualPreset: 'studio', forwardStudio: true});
  const {renderer: r, scene, camera, acquired} = fixture(t, {depth: false}, Studio);
  await r.init();
  await r.clearAsync();
  const target = r._frameBufferTargets?.get(r.getCanvasTarget());
  assert.equal(r.info.memory.textures, 1);
  assert.equal(r.info.render.calls, 1);
  const cache = r._outputQuads.get(target);
  assert.equal(cache.quads.size, 1);
  await r.renderAsync(scene.children[0], camera);
  assert.equal(r._outputQuads.get(target), cache);
  assert.equal(r.info.render.calls, 3);
  assert.equal(acquired(), 2);
});

test('Studio canvas keeps the source output draw when a custom dispatcher can skip it', async t => {
  const Studio = createWebGPURendererClass(T, {visualPreset: 'studio', forwardStudio: true});
  const {renderer: r, scene, camera, device} = fixture(t, {}, Studio);
  const calls = [];
  r.setRenderObjectFunction(function (...args) {
    const object = args[0];
    calls.push([object.isQuadMesh === true, this.getRenderTarget(), this.autoClear]);
    if (!object.isQuadMesh) this.renderObject(...args);
  });
  await r.init();
  await r.renderAsync(scene, camera);
  const privateTarget = r._frameBufferTargets.get(r.getCanvasTarget());
  assert.deepEqual(calls, [[false, privateTarget, true], [true, null, false]]);
  assert.equal(r.info.render.drawCalls, 1);
  assert.equal(nativeDraws(device).length, 1);
});

test('sRGB default output runs a linear scene then the retained output graph into the selected target', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(f.acquired(), 0); assert.equal(f.renderer.getRenderTarget(), f.target);
  assert.equal(f.renderer.info.render.calls, 2);
  const passes = drawPasses(f.device), draws = nativeDraws(f.device);
  assert.equal(passes.length, 2); assert.equal(draws.length, 2);
  assert.equal(passes[0].desc.colorAttachments[0].view.texture.format, 'rgba16float');
  assert.equal(passes[1].desc.colorAttachments[0].view.texture.format, 'rgba8unorm');
  assert.equal(passes[1].desc.colorAttachments[0].loadOp, 'load');
  assert.match(code(draws[1]), /sRGBTransferOETF/);
  assert.ok([...draws[1].groups.values()].some(({group}) => group.entries.some(entry =>
    entry.resource?.texture === passes[0].desc.colorAttachments[0].view.texture)));
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued output passes preserve each tone operator, exposure, source texture and destination', async t => {
  const f = fixture(t), second = new T.RenderTarget(9, 7); t.after(() => second.dispose());
  f.renderer.setOutputRenderTarget(f.target); f.renderer.toneMapping = T.ReinhardToneMapping; f.renderer.toneMappingExposure = .625;
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  f.renderer.setRenderTarget(null); f.renderer.setOutputRenderTarget(second);
  f.renderer.toneMapping = T.LinearToneMapping; f.renderer.toneMappingExposure = 1.375;
  f.renderer.render(f.scene, f.camera); f.renderer.toneMappingExposure = 3.25;
  await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = drawPasses(f.device);
  assert.equal(draws.length, 4); assert.equal(f.acquired(), 0);
  assert.match(code(draws[1]), /reinhardToneMapping/); assert.match(code(draws[3]), /linearToneMapping/);
  assert.ok(uniformWords(draws[1]).includes(.625)); assert.ok(uniformWords(draws[3]).includes(1.375));
  assert.equal(passes[1].desc.colorAttachments[0].view.texture.width, 16);
  assert.equal(passes[3].desc.colorAttachments[0].view.texture.width, 9);
  assert.equal(f.renderer.toneMappingExposure, 3.25); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('an explicit ordinary render target takes precedence over the default output', async t => {
  const f = fixture(t), explicit = new T.RenderTarget(5, 3); t.after(() => explicit.dispose());
  f.renderer.setOutputRenderTarget(f.target); f.renderer.setRenderTarget(explicit);
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(nativeDraws(f.device).length, 1); assert.equal(f.renderer._outputQuads.size, 0);
  assert.equal(drawPasses(f.device)[0].desc.colorAttachments[0].view.texture.width, 5);
  assert.equal(f.renderer.getRenderTarget(), explicit); assert.equal(f.acquired(), 0);
});

test('output conversion initializes target depth once while loading destination color on each pass', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target); f.renderer.autoClear = false;
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  await f.renderer.renderAsync(f.scene, f.camera);
  const passes = drawPasses(f.device);
  assert.equal(passes.length, 4);
  assert.equal(passes[0].desc.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(passes[1].desc.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(passes[2].desc.depthStencilAttachment.depthLoadOp, 'load');
  assert.equal(passes[3].desc.depthStencilAttachment.depthLoadOp, 'load');
  assert.ok(passes.every(pass => pass.desc.colorAttachments[0].loadOp === 'load'));
});

test('clear retains the pinned default-output selection asymmetry', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target); f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  await f.renderer.init(); f.renderer.clear(); await drain(f.renderer);
  assert.equal(f.acquired(), 1); assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.outputColorSpace = T.SRGBColorSpace; f.renderer.clear(); await drain(f.renderer);
  assert.equal(f.acquired(), 1); assert.equal(f.renderer.getRenderTarget(), null);
  assert.equal(nativeDraws(f.device).length, 1, 'the converted clear draws one retained output quad');
  f.renderer.setRenderTarget(f.target); f.renderer.clear(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 1, 'an explicit output-target clear does not tone map');
});

test('compile prepares both native passes without presenting or changing the output selection', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.acquired(), 0);
  assert.equal(f.device.submissions.length, 0); const preparations = f.renderer.info.f3d.preparations;
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer._drain, null); assert.equal(f.renderer.info.f3d.preparations, preparations);
  assert.equal(nativeDraws(f.device).length, 2);
});

test('disposing a queued default output rejects the pair and releases captured resources', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera); f.target.dispose();
  await assert.rejects(drain(f.renderer), /disposed|replaced|stale/i);
  assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer._outputQuads.size, 0); assert.equal(f.renderer._frameBufferTargets.size, 0);
});

test('queued output requests retain their accepted transform uniforms through asynchronous preparation', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target); f.renderer.toneMapping = T.ReinhardToneMapping;
  await f.renderer.init();
  f.renderer.toneMappingExposure = .375; f.renderer.render(f.scene, f.camera);
  f.renderer.toneMappingExposure = 1.875; f.renderer.render(f.scene, f.camera);
  f.renderer.toneMappingExposure = 3.5; await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 4);
  assert.ok(uniformWords(draws[1]).includes(.375)); assert.ok(uniformWords(draws[3]).includes(1.875));
  assert.equal(f.renderer.toneMappingExposure, 3.5); assert.equal(f.acquired(), 0);
});

test('deferred canvas output keeps the main view across clearDepth and a scissored inset in one tick', async t => {
  const {renderer, device, scene, camera, acquired} = fixture(t, {antialias: true});
  let step;
  renderer.domElement.ownerDocument = {defaultView: {
    requestAnimationFrame(callback) { step = callback; return 1; }, cancelAnimationFrame() {},
  }};
  const inset = camera.clone(), added = new T.Scene();
  added.add(scene.children[0].clone());
  await renderer.setAnimationLoop(time => {
    renderer.autoClear = true;
    renderer.setViewport(0, 0, 64, 64);
    renderer.render(scene, camera);
    if (time === 32) return;
    renderer.clearDepth();
    renderer.setScissorTest(true);
    renderer.setScissor(4, 4, 16, 16);
    renderer.setViewport(4, 4, 16, 16);
    renderer.autoClear = false;
    renderer.render(time === 48 ? added : scene, inset);
    renderer.setScissorTest(false);
  });
  step(16);
  assert.equal(acquired(), 0);
  await drain(renderer);
  assert.equal(acquired(), 1, 'only present the completed image after cold pipeline preparation');
  const passes = drawPasses(device), color = pass => pass.desc.colorAttachments[0].view.texture;
  const history = color(passes[1]);
  assert.equal(history.label, 'f3d-canvas-preserved');
  assert.equal(passes.filter(pass => color(pass) === history).length, 3);
  assert.equal(passes.at(-1).draws[0].pipeline.label, 'f3d-canvas-output');
  assert.equal(nativeDraws(device).length, 5, 'both scene draws and all three conversion draws still run');
  step(32);
  await drain(renderer);
  assert.equal(acquired(), 2);
  assert.notEqual(color(drawPasses(device).at(-1)), history, 'the next single draw goes straight to the canvas');
  assert.equal(drawPasses(device).length, passes.length + 2);

  const encode = device.createCommandEncoder.bind(device), copies = [];
  device.createCommandEncoder = (...args) => Object.assign(encode(...args), {
    copyTextureToTexture(source, target, size) { copies.push([source.texture, target.texture, size]); },
  });
  step(48);
  assert.equal(copies.length, 1, 'a ready main view is saved before preparation of a new inset can yield');
  assert.notEqual(copies[0][0], history);
  assert.equal(copies[0][1], history);
  assert.deepEqual(copies[0][2], [64, 64, 1]);
  await drain(renderer);
  assert.equal(color(drawPasses(device).at(-2)), history);
});

test('both output passes capture physical viewport and scissor independent of canvas pixel ratio', async t => {
  const f = fixture(t); f.renderer.setPixelRatio(2); f.renderer.setOutputRenderTarget(f.target);
  f.target.viewport.set(2, 1, 10, 8); f.target.scissor.set(3, 2, 6, 4); f.target.scissorTest = true;
  f.renderer.setScissorTest(true);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer._pending.length, 2);
  for (const request of f.renderer._pending) {
    assert.deepEqual(request.frame.viewport, [2, 1, 10, 8, 0, 1]);
    assert.deepEqual(request.frame.scissor, [3, 2, 6, 4]);
  }
  f.target.viewport.set(0, 0, 16, 12); f.target.scissor.set(0, 0, 16, 12);
  await drain(f.renderer); assert.equal(f.acquired(), 0); assert.equal(nativeDraws(f.device).length, 2);
});

for (const [name, options, format] of [
  ['half-float', {type: T.HalfFloatType}, 'rgba16float'],
  ['float32', {type: T.FloatType}, 'rgba32float'],
  ['sRGB-tagged', {colorSpace: T.SRGBColorSpace}, 'rgba8unorm-srgb'],
  ['four-sample', {samples: 4}, 'rgba8unorm'],
]) test(`the output quad uses the selected ${name} attachment format and sample count`, async t => {
  const f = fixture(t), target = new T.RenderTarget(11, 6, options); t.after(() => target.dispose());
  f.renderer.setOutputRenderTarget(target); await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  const output = nativeDraws(f.device).at(-1);
  assert.equal(output.pipeline.fragment.targets[0].format, format);
  assert.equal(output.pipeline.multisample.count, options.samples ?? 1);
  // The source output graph uses renderer.currentColorSpace independently of
  // the destination's storage tag. Neither the graph nor the view is rewritten.
  assert.match(code(output), /sRGBTransferOETF/); assert.equal(f.acquired(), 0);
});

test('conversion failure restores temporary state and releases the already captured scene', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer._outputQuad = () => { throw new Error('output construction failed'); };
  assert.throws(() => f.renderer.render(f.scene, f.camera), /output construction failed/);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getOutputRenderTarget(), f.target);
  assert.equal(f.renderer.autoClear, true); assert.equal(f.renderer.xr.enabled, false);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer._pending.length, 0);
});

test('direct default output retains source ScreenNode canvas observations until explicitly selected', async t => {
  const f = fixture(t); f.renderer.outputColorSpace = T.LinearSRGBColorSpace; f.renderer.setOutputRenderTarget(f.target);
  f.scene.children[0].material.colorNode = T.TSL.vec3(T.TSL.screenUV, 0);
  await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  let words = uniformWords(nativeDraws(f.device).at(-1));
  assert.ok(words.some((word, index) => word === 64 && words[index + 1] === 64));
  f.renderer.setRenderTarget(f.target); await f.renderer.renderAsync(f.scene, f.camera);
  words = uniformWords(nativeDraws(f.device).at(-1));
  assert.ok(words.some((word, index) => word === 16 && words[index + 1] === 12));
  assert.equal(f.acquired(), 0);
});

test('a converted default clear keeps the null source selector for its output ScreenNode', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target);
  await f.renderer.init(); f.renderer.clear(); await drain(f.renderer);
  const words = uniformWords(nativeDraws(f.device).at(-1));
  assert.ok(words.some((word, index) => word === 64 && words[index + 1] === 64));
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.acquired(), 0);
});

test('a color-only clear initializes the pinned target flag without clearing depth', async t => {
  const f = fixture(t); f.renderer.setOutputRenderTarget(f.target); f.renderer.setRenderTarget(f.target);
  f.renderer.autoClear = false; await f.renderer.init();
  f.renderer.clearColor(); await drain(f.renderer); await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(drawPasses(f.device).at(-1).desc.depthStencilAttachment.depthLoadOp, 'load');
});

test('output depth initialization retains the pinned target-level flag across mip selection', async t => {
  const f = fixture(t); f.target.texture.mipmaps = [{}, {}]; f.renderer.setOutputRenderTarget(f.target);
  f.renderer.autoClear = false; await f.renderer.init(); await f.renderer.renderAsync(f.scene, f.camera);
  f.renderer.setRenderTarget(f.target, 0, 1); await f.renderer.renderAsync(f.scene, f.camera);
  await f.renderer.renderAsync(f.scene, f.camera);
  const passes = drawPasses(f.device);
  assert.deepEqual([passes[1], passes[3], passes[5]].map(pass => pass.desc.depthStencilAttachment.depthLoadOp),
    ['clear', 'load', 'load']);
});

test('an earlier GPU depth copy remains authoritative when a target becomes default output', async t => {
  const f = fixture(t), source = new T.RenderTarget(16, 12, {depthTexture: new T.DepthTexture(16, 12, T.FloatType)});
  t.after(() => source.dispose()); f.target.depthTexture = new T.DepthTexture(16, 12, T.FloatType);
  await f.renderer.init(); f.renderer.setRenderTarget(source); f.renderer.clearDepth(); await drain(f.renderer);
  await f.renderer.copyRenderTargetDepthPixelsAsync(source, f.target);
  f.renderer.setRenderTarget(null); f.renderer.setOutputRenderTarget(f.target); f.renderer.autoClear = false;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(drawPasses(f.device).at(-1).desc.depthStencilAttachment.depthLoadOp, 'load');
  assert.equal(f.renderer._targets.capture(f.target).storage.diagnostics.depthCopies, 1);
});

for (const disable of ['autoClear', 'autoClearDepth']) test(`direct default output with disabled ${disable} initializes source canvas depth once in FIFO order`, async t => {
  const f = fixture(t); f.renderer.outputColorSpace = T.LinearSRGBColorSpace; f.renderer.setOutputRenderTarget(f.target);
  f.renderer[disable] = false; f.renderer.setClearDepth(.375); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); f.renderer.setClearDepth(.875); f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.equal(f.acquired(), 1, 'only the first accepted output generation clears canvas depth');
  const canvasClear = f.device.passes.find(pass => pass.desc.colorAttachments[0]?.view.texture.width === 64);
  assert.equal(canvasClear.desc.colorAttachments[0].loadOp, 'load');
  assert.equal(canvasClear.desc.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(canvasClear.desc.depthStencilAttachment.depthClearValue, .375);
  assert.ok(drawPasses(f.device).every(pass => pass.desc.depthStencilAttachment.depthLoadOp === 'load'));
  assert.equal(nativeDraws(f.device).length, 2); assert.equal(f.renderer.getRenderTarget(), null);
});

test('disposing a queued direct output prevents its conditional canvas-depth side effect', async t => {
  const f = fixture(t); f.renderer.outputColorSpace = T.LinearSRGBColorSpace; f.renderer.autoClear = false;
  f.renderer.setOutputRenderTarget(f.target); await f.renderer.init(); f.renderer.render(f.scene, f.camera); f.target.dispose();
  await assert.rejects(drain(f.renderer), /disposed|replaced|stale/i); assert.equal(f.acquired(), 0);
});

const layeredTargets = [
  ['cube', () => new T.CubeRenderTarget(8), 6],
  ['array', () => new T.RenderTarget(8, 6, {depth: 3}), 3],
  ['volume', () => new T.RenderTarget3D(8, 6, 3), 3],
];
const attachmentSlice = attachment => attachment.depthSlice ?? attachment.view.baseArrayLayer ?? 0;
for (const [kind, create, layers] of layeredTargets) for (const convert of [false, true])
test(`${kind} default output preserves source selection and queued direct/converted output (${convert})`, async t => {
  const f = fixture(t), target = create(); target.texture.generateMipmaps = false;
  t.after(() => target.dispose()); f.renderer.setOutputRenderTarget(target);
  f.renderer.outputColorSpace = convert ? T.SRGBColorSpace : T.LinearSRGBColorSpace;
  f.renderer.toneMapping = convert ? T.ReinhardToneMapping : T.NoToneMapping;
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.renderer.getRenderTarget(), convert ? target : null);
  const slices = convert && kind === 'cube' ? [0, 0, 0] : [0, layers - 1, 1];
  f.renderer.setRenderTarget(target, slices[1]); f.renderer.render(f.scene, f.camera);
  f.renderer.setRenderTarget(target, slices[2]); f.renderer.render(f.scene, f.camera);
  f.renderer.setRenderTarget(null);
  await drain(f.renderer);
  const convertedLayers = kind === 'cube' ? 1 : layers;
  const passes = drawPasses(f.device), outputs = passes.filter((_, i) => !convert || i % (convertedLayers + 1) !== 0);
  assert.equal(passes.length, convert ? 3 * (convertedLayers + 1) : 3);
  const attachments = outputs.map(pass => pass.desc.colorAttachments[0]);
  const outputSlices = convert ? Array.from({length: 3}, () => Array.from({length: convertedLayers}, (_, i) => i)).flat() : slices;
  assert.deepEqual(attachments.map(attachmentSlice), outputSlices);
  assert.equal(new Set(attachments.map(attachment => attachment.view.texture)).size, 1);
  assert.equal(attachments[0].view.texture.depthOrArrayLayers, layers);
  assert.equal(attachments[0].view.texture.dimension, kind === 'volume' ? '3d' : '2d');
  if (convert) {
    assert.deepEqual(passes.filter((_, i) => i % (convertedLayers + 1) === 0)
      .map(pass => attachmentSlice(pass.desc.colorAttachments[0])), slices);
    for (const pass of outputs) assert.equal(pass.desc.colorAttachments[0].loadOp, 'load');
    for (const draw of nativeDraws(f.device).filter((_, i) => i % (convertedLayers + 1) !== 0)) assert.match(code(draw), /reinhardToneMapping/);
  }
  assert.equal(f.acquired(), 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getActiveCubeFace(), 0);
});

for (const [kind, create, layers] of layeredTargets)
test(`${kind} output compilation, explicit clears and disposal retain the selected subresource`, async t => {
  const f = fixture(t), target = create(); target.texture.generateMipmaps = false;
  t.after(() => target.dispose()); f.renderer.setOutputRenderTarget(target);
  f.renderer.setRenderTarget(target, layers - 1);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.device.submissions.length, 0); assert.equal(f.renderer.getActiveCubeFace(), layers - 1);
  f.renderer.setClearColor(0x13579b); f.renderer.clearColor(); await drain(f.renderer);
  assert.equal(attachmentSlice(f.device.passes.at(-1).desc.colorAttachments[0]), layers - 1);
  assert.equal(nativeDraws(f.device).length, 0, 'explicit clears do not execute output conversion');
  f.renderer.setRenderTarget(target);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, kind === 'cube' ? 2 : layers + 1); assert.equal(f.acquired(), 0);
  target.dispose(); await Promise.resolve();
  assert.equal(f.renderer._outputQuads.size, 0); assert.equal(f.renderer._frameBufferTargets.size, 0);
});

for (const [kind, create] of layeredTargets)
test(`${kind} converted selections outside the source private image fail before allocation or queued work`, async t => {
  const f = fixture(t), target = create(); target.texture.generateMipmaps = false;
  target.texture.mipmaps = [{}, {}]; t.after(() => target.dispose());
  f.renderer.setOutputRenderTarget(target); await f.renderer.init();
  const textureCount = f.device.textures.length;
  if (kind === 'cube') {
    // A shared private depth image rejects the mip at selection time.
    // Give each face its own depth so render() reaches the output check.
    assert.throws(() => f.renderer.setRenderTarget(target, 0, 1), {code: 'THREE_TARGET_MIP'});
    assert.equal(f.renderer.getRenderTarget(), null);
    target.useArrayDepthTexture = true;
  }
  for (const [slice, mip] of kind === 'cube' ? [[1, 0], [0, 1]] : [[0, 1]]) {
    f.renderer.setRenderTarget(target, slice, mip);
    assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
    assert.equal(f.renderer.getRenderTarget(), target); assert.equal(f.renderer.getActiveCubeFace(), slice);
    assert.equal(f.renderer.getActiveMipmapLevel(), mip);
  }
  assert.equal(f.device.textures.length, textureCount); assert.equal(f.renderer._pending.length, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const initialized of [false, true])
test(`converted array scene observes source face zero while writing its selected layer (initialized=${initialized})`, async t => {
  const f = fixture(t), target = new T.RenderTarget(8, 6, {depth: 3}), observed = [];
  t.after(() => target.dispose());
  const color = new T.Color(.125, .375, .625);
  f.scene.children[0].material.colorNode = T.TSL.uniform(color).onRenderUpdate(({renderer}) => {
    observed.push(renderer.getActiveCubeFace()); return color;
  });
  f.renderer.setOutputRenderTarget(target); f.renderer.setRenderTarget(target, 2);
  if (initialized) await f.renderer.init();
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.deepEqual(observed, [0]);
  const passes = drawPasses(f.device);
  assert.equal(attachmentSlice(passes[0].desc.colorAttachments[0]), 2);
  assert.deepEqual(passes.slice(1).map(pass => attachmentSlice(pass.desc.colorAttachments[0])), [0, 1, 2]);
  assert.equal(f.renderer.getActiveCubeFace(), 2);
});

for (const [name, create, lastLayer, samples] of [
  ['mixed precision', () => new T.RenderTarget(8, 6, {count: 2}), 0, 1],
  ['multisampled', () => new T.RenderTarget(8, 6, {count: 2, samples: 4}), 0, 4],
  ['array', () => new T.RenderTarget(8, 6, {count: 2, depth: 3}), 2, 1],
  ['volume', () => new T.RenderTarget3D(8, 6, 3, {count: 2}), 2, 1],
]) test(`${name} MRT default output preserves ordered attachments and queued values`, async t => {
  const f = fixture(t), target = create(), gain = T.TSL.uniform(.25);
  target.textures[1].type = T.HalfFloatType; t.after(() => target.dispose());
  const material = new T.NodeMaterial(); material.depthTest = material.depthWrite = false;
  material.fragmentNode = T.TSL.outputStruct(T.TSL.vec4(gain, 0, .5, 1), T.TSL.vec4(0, gain.mul(4), .75, 1));
  f.scene.children[0].material = material; t.after(() => material.dispose());
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  assert.equal(f.renderer.setOutputRenderTarget(target), undefined);
  assert.equal(f.device.textures.length, 0);
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.device.submissions.length, 0); assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.render(f.scene, f.camera); assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.setRenderTarget(target, lastLayer); gain.value = .75; f.renderer.render(f.scene, f.camera);
  f.renderer.setRenderTarget(null); await drain(f.renderer);
  const passes = drawPasses(f.device), draws = nativeDraws(f.device);
  assert.equal(passes.length, 2); assert.equal(draws.length, 2);
  for (const [i, pass] of passes.entries()) {
    const colors = pass.desc.colorAttachments;
    assert.deepEqual(colors.map(color => color.view.texture.format), ['rgba8unorm', 'rgba16float']);
    assert.ok(colors.every(color => color.view.texture.sampleCount === samples));
    assert.deepEqual(colors.map(color => attachmentSlice(samples === 4 ? {view: color.resolveTarget} : color)), [i ? lastLayer : 0, i ? lastLayer : 0]);
    assert.equal(draws[i].pipeline.fragment.targets.length, 2);
  }
  assert.ok(uniformWords(draws[0]).includes(.25)); assert.ok(uniformWords(draws[1]).includes(.75));
  assert.equal(f.renderer._outputQuads.size, 0); assert.equal(f.acquired(), 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('explicitly selected MRT output retains renderer-level named output graphs', async t => {
  const f = fixture(t), target = new T.RenderTarget(8, 6, {count: 2}); t.after(() => target.dispose());
  target.texture.name = 'output'; target.textures[1].name = 'aux';
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace; f.renderer.setOutputRenderTarget(target);
  f.renderer.setMRT(T.TSL.mrt({output: T.TSL.output, aux: T.TSL.vec4(.2, .4, .6, 1)}));
  f.renderer.setRenderTarget(target); await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(nativeDraws(f.device)[0].pipeline.fragment.targets.length, 2);
  assert.equal(f.renderer.getRenderTarget(), target); assert.equal(f.acquired(), 0);
});

test('deferred MRT output captures physical attachment count and invalidates a mismatched cached program', async t => {
  const f = fixture(t), target = new T.RenderTarget(8, 6, {count: 2}); t.after(() => target.dispose());
  const material = new T.NodeMaterial();
  material.fragmentNode = T.TSL.outputStruct(T.TSL.vec4(.2, .4, .6, 1), T.TSL.vec4(.7, .5, .3, 1));
  f.scene.children[0].material = material; t.after(() => material.dispose());
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace; f.renderer.setOutputRenderTarget(target);
  const accepted = f.renderer.renderAsync(f.scene, f.camera);
  await f.renderer.init();
  f.renderer.setOutputRenderTarget(f.target); await accepted;
  assert.equal(drawPasses(f.device)[0].desc.colorAttachments.length, 2);
  assert.equal(f.renderer.getOutputRenderTarget(), f.target); assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  f.renderer.setOutputRenderTarget(target);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.deepEqual(drawPasses(f.device).map(pass => pass.desc.colorAttachments.length), [2, 1, 2]);
  const draws = nativeDraws(f.device);
  assert.deepEqual(draws.map(draw => draw.pipeline.fragment.targets.length), [2, 1, 2]);
  assert.notEqual(draws[0].pipeline, draws[1].pipeline);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('MRT output conversion fails at use while explicit clears retain every attachment', async t => {
  const f = fixture(t), target = new T.RenderTarget(8, 6, {count: 2}); t.after(() => target.dispose());
  f.renderer.setOutputRenderTarget(target); await f.renderer.init();
  const textureCount = f.device.textures.length;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.throws(() => f.renderer.clear(), {code: 'F3D_RENDERER_UNSUPPORTED'});
  await assert.rejects(f.renderer.compileAsync(f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(f.device.textures.length, textureCount); assert.equal(f.renderer._pending.length, 0);
  assert.equal(f.renderer.getOutputRenderTarget(), target); assert.equal(f.renderer.getRenderTarget(), null);
  f.renderer.setRenderTarget(target); f.renderer.setClearColor(new T.Color(.125, .25, .5), 1);
  f.renderer.clear(); await drain(f.renderer);
  const colors = f.device.passes.at(-1).desc.colorAttachments;
  assert.equal(colors.length, 2);
  assert.deepEqual(colors.map(color => color.clearValue), [{r: .125, g: .25, b: .5, a: 1}, {r: 0, g: 0, b: 0, a: 1}]);
  assert.equal(nativeDraws(f.device).length, 0); assert.equal(f.acquired(), 0);
});
