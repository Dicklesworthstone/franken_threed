/** Retained r186 RenderPipeline/PassNode construction with native submission.
 * Queue recordings test lifetime and call ordering; browser differentials test
 * the resulting WGSL and presentation transfer functions on an actual GPU.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {bloom} from '../../upstream/three.js/examples/jsm/tsl/display/BloomNode.js';
import {gaussianBlur} from '../../upstream/three.js/examples/jsm/tsl/display/GaussianBlurNode.js';
import {ssgi} from '../../upstream/three.js/examples/jsm/tsl/display/SSGINode.js';
import {sss} from '../../upstream/three.js/examples/jsm/tsl/display/SSSNode.js';
import {traa} from '../../upstream/three.js/examples/jsm/tsl/display/TRAANode.js';
import {ssr} from '../../upstream/three.js/examples/jsm/tsl/display/SSRNode.js';
import {temporalReproject} from '../../upstream/three.js/examples/jsm/tsl/display/TemporalReprojectNode.js';
import {recurrentDenoise} from '../../upstream/three.js/examples/jsm/tsl/display/RecurrentDenoiseNode.js';
import {oitPass} from '../../upstream/three.js/examples/jsm/tsl/display/OITPassNode.js';

const Renderer = createWebGPURendererClass(T), N = T.TSL;
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const commands = device => device.submissions.flat(2);
const nativeDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const shader = draw => draw.pipeline.fragment.module.code;
const textures = draw => [...draw.groups.values()].flatMap(({group}) => group.entries)
  .map(entry => entry.resource).filter(resource => resource?.texture);
function uniformWords(draw) {
  return [...draw.groups.values()].flatMap(({group, offsets}) => group.layout.entries
    .filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding)
    .flatMap((entry, index) => {
      const resource = group.entries.find(value => value.binding === entry.binding).resource;
      const bytes = draw.contents.get(resource.buffer), offset = (resource.offset ?? 0) + (offsets[index] ?? 0);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, resource.size / 4)];
    }));
}

function fixture(t, options = {}) {
  const device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000,
    maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  device.textures = []; device.textureWrites = [];
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => { device.textureWrites.push({destination, data}); };
  device.createRenderPipeline = descriptor => {
    device.pipelines.push(descriptor); return {...descriptor, getBindGroupLayout: () => ({})};
  };
  device.textureCopies = [];
  const createEncoder = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = createEncoder();
    encoder.copyTextureToTexture = (source, destination, size) => {
      device.textureCopies.push({source, destination, size});
    };
    return encoder;
  };
  let configuration;
  const configurations = [], canvas = {width: 64, height: 48, style: {}, getContext: () => ({
    configure(value) { configurations.push(value); configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [canvas.width, canvas.height], format: configuration.format, usage: 16}); },
  })};
  const renderer = new Renderer({canvas, device, ...options}); t.after(() => renderer.dispose());
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 4 / 3, .1, 20);
  camera.position.z = 4;
  const material = new T.MeshBasicNodeMaterial();
  material.colorNode = N.uniform(new T.Color(.25, .5, .75)).setName('pipelineSceneColor');
  const mesh = new T.Mesh(new T.PlaneGeometry(2, 2), material); scene.add(mesh);
  return {renderer, device, canvas, configurations, scene, camera, material, mesh};
}

test('OIT shares standard conversions across matching draws and keeps independent material uniforms', async t => {
  const {renderer, device, scene, camera, mesh} = fixture(t);
  await renderer.init();
  mesh.material = new T.MeshStandardMaterial();
  scene.add(new T.HemisphereLight());
  const layers = [.25, .625, .875].map((opacity, index) => {
    const material = new T.MeshStandardMaterial({transparent: true, opacity});
    const layer = new T.Mesh(mesh.geometry, material);
    layer.position.z = (index + 1) * .1; scene.add(layer);
    return material;
  });
  const oit = oitPass(scene, camera), ordinary = N.pass(scene, camera);
  const pipeline = new T.RenderPipeline(renderer, oit);
  const render = async node => {
    pipeline.outputNode = node; pipeline.needsUpdate = true;
    renderer._nodes.nodeFrame.update();
    const before = new T.Material().id;
    pipeline.render(); await drain(renderer);
    return new T.Material().id - before - 1;
  };
  assert.equal(await render(oit), 2, 'one opaque conversion and one for all transparent draws');
  const passes = commands(device).filter(p => p.draws?.length);
  const transparent = passes.find(p => p.desc.colorAttachments.length === 2);
  const depth = transparent.desc.depthStencilAttachment.view.texture;
  assert.equal(passes[0].desc.depthStencilAttachment.view.texture, depth);
  const draws = nativeDraws(device).filter(draw => draw.pipeline.fragment.targets.length === 2);
  assert.equal(draws.length, layers.length);
  for (const draw of draws) assert.equal(draw.pipeline.depthStencil.depthWriteEnabled, false);
  const uniforms = draws.map(uniformWords);
  for (const layer of layers) assert.equal(uniforms.filter(words => words.includes(layer.opacity)).length, 1);
  assert.ok(layers.every(m => m.depthWrite));
  assert.equal(renderer.getRenderObjectFunction(), null);
  assert.equal(renderer.getMRT(), null);
  assert.equal(await render(ordinary), 1, 'ordinary transparency needs its own output');
  assert.equal(await render(oit), 0, 'returning to the original MRT reuses both conversions');
});

test('native PassNode renders a parented mesh alone with the accepted world transform', async t => {
  const {renderer, scene, mesh, material, camera, device} = fixture(t);
  await renderer.init();
  mesh.name = 'foreground';
  mesh.position.x = .625;
  scene.add(new T.Mesh(mesh.geometry, material));
  const pass = N.pass(mesh, camera), pipeline = new T.RenderPipeline(renderer, pass.getTextureNode());
  pass.name = 'isolated';
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  for (const x of [.15625, -.25]) {
    scene.position.x = x;
    scene.updateMatrixWorld();
    renderer._advanceAnimationFrame();
    pipeline.render();
    assert.equal(mesh.name, 'foreground');
    assert.equal(mesh.parent, scene);
    assert.equal(renderer.getRenderTarget(), null);
  }
  mesh.position.x = 99; scene.updateMatrixWorld();
  await drain(renderer);
  const draws = nativeDraws(device);
  assert.deepEqual(draws.map(draw => shader(draw).includes('pipelineSceneColor')), [true, false, true, false]);
  assert.ok(uniformWords(draws[0]).includes(.78125));
  assert.ok(uniformWords(draws[2]).includes(.375));
});

function traaPipeline(t, f, Pipeline = T.RenderPipeline) {
  const pass = N.pass(f.scene, f.camera);
  pass.setMRT(N.mrt({output: N.output, velocity: N.velocity}));
  const effect = traa(pass.getTextureNode(), pass.getTextureNode('depth'), pass.getTextureNode('velocity'), f.camera);
  const pipeline = new Pipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  return {pass, effect, pipeline};
}

function traaCopies(device) {
  // r186 copies complete depth images natively, without a depth-only draw.
  assert.ok(commands(device).every(pass => pass.desc.colorAttachments.length > 0));
  return device.textureCopies.map(({source, destination, size}) => {
    const {format, width, height} = destination.texture;
    assert.equal(source.texture.format, format);
    assert.notEqual(source.texture, destination.texture);
    assert.deepEqual(size, [width, height, 1]);
    return [format, width, height];
  });
}

// Initial resolve, restart plus resolve, then a warm resolve. Depth history
// follows a resolve only when the history and drawing buffer sizes agree.
const initialTraaCopies = [
  ['rgba16float', 1, 1],
  ['rgba16float', 64, 48], ['rgba16float', 64, 48], ['depth24plus', 64, 48],
  ['rgba16float', 64, 48], ['depth24plus', 64, 48],
];

function temporalPipeline(t, f, feedback = false) {
  const pass = N.pass(f.scene, f.camera);
  pass.setMRT(N.mrt({output: N.output, normal: N.vec4(N.packNormalToRGB(N.normalView).rgb, N.float(.45)), velocity: N.velocity}));
  const color = pass.getTextureNode(), depth = pass.getTextureNode('depth'), normal = pass.getTextureNode('normal');
  const effect = temporalReproject(color, depth, normal, pass.getTextureNode('velocity'), f.camera,
    {mode: feedback ? 'specular' : 'diffuse', accumulate: !feedback});
  const denoise = feedback ? recurrentDenoise(effect, f.camera,
    {depth, normal, raw: color, mode: 'specular', accumulate: true}) : null;
  if (denoise) effect.setHistoryTexture(denoise);
  // The retained SSR denoise example composes its scene color with denoised
  // output, ensuring the scene inputs update before the temporal feedback.
  const pipeline = new T.RenderPipeline(f.renderer, denoise ? N.vec4(color.rgb.add(denoise.rgb), 1) : effect);
  t.after(() => { pipeline.dispose(); denoise?.dispose(); effect.dispose(); pass.dispose(); });
  return {pass, effect, denoise, pipeline};
}

test('compatibility MRT uses material blending on all outputs without inspecting ignored blend modes', async t => {
  const f = fixture(t);
  f.device.features = new Set();
  await f.renderer.init();
  assert.equal(f.renderer.backend.compatibilityMode, true);
  const previous = T.getConsoleFunction(), warnings = [];
  T.setConsoleFunction((level, message) => { if (level === 'warn' && message.includes('MRT')) warnings.push(message); });
  t.after(() => T.setConsoleFunction(previous));
  f.material.transparent = true; f.material.opacity = .5;
  const pass = N.pass(f.scene, f.camera), normal = pass.getTextureNode('normal');
  const mrt = N.mrt({output: N.output, normal: N.normalView});
  mrt.getBlendMode = () => { throw Error('r186 does not consult MRT blend modes in compatibility mode'); };
  pass.setMRT(mrt);
  const pipeline = new T.RenderPipeline(f.renderer, N.vec4(pass.getTextureNode().rgb.add(normal.rgb), 1));
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  for (let frame = 0; frame < 2; frame++) {
    f.renderer._nodes.nodeFrame.update();
    pipeline.render();
    await f.renderer.waitForGPU();
  }
  const draws = nativeDraws(f.device).filter(draw => draw.pipeline.fragment.targets.length === 2);
  assert.equal(draws.length, 2);
  for (const draw of draws) {
    const [primary, auxiliary] = draw.pipeline.fragment.targets;
    assert.equal(primary.blend.color.srcFactor, 'src-alpha');
    assert.deepEqual(auxiliary.blend, primary.blend);
  }
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /material blending will be used for all render targets/);
});

test('resizing a scene pass keeps uploaded vertex and index buffers until their last draw', async t => {
  const {renderer, scene, mesh, camera, device} = fixture(t);
  await renderer.init();
  const pass = N.pass(scene, camera), pipeline = new T.RenderPipeline(renderer, pass.getTextureNode());
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  const render = async scale => {
    pass.setResolutionScale(scale);
    renderer._nodes.nodeFrame.update(); pipeline.render();
    await drain(renderer); await renderer.waitForGPU();
    const draw = nativeDraws(device).findLast(draw => shader(draw).includes('pipelineSceneColor'));
    return {position: draw.streams.get(0), index: draw.index.buffer};
  };
  const first = await render(1), {position} = mesh.geometry.attributes;
  position.setX(0, -.25);
  const second = await render(.5);
  assert.equal(second.position, first.position, 'a CPU edit alone must not replace the uploaded view');
  assert.equal(second.index, first.index);
  assert.equal(new Float32Array(second.position.data)[0], -1);
  assert.ok(!first.position.destroyed && !first.index.destroyed);

  position.needsUpdate = true;
  const third = await render(.75);
  assert.equal(new Float32Array(third.position.data)[0], -.25);
  assert.equal(third.index, first.index, 'independent index bytes remain resident');
  assert.ok(!third.position.destroyed && !third.index.destroyed);
  const submissions = device.submissions.length;
  pass.setResolutionScale(.25);
  renderer._nodes.nodeFrame.update(); pipeline.render();
  await renderer.dispose();
  assert.equal(device.submissions.length, submissions, 'the cancelled resize cannot submit');
  assert.ok(first.position.destroyed && first.index.destroyed && third.position.destroyed);
});

test('queued RTT automatic size and resolution changes retain source output generations', async t => {
  const f = fixture(t); await f.renderer.init();
  const value = N.uniform(.125).setName('queuedRttValue'), node = N.rtt(N.vec4(value, value, value, 1));
  node.setUpdateMatrix(true);
  const pipeline = new T.RenderPipeline(f.renderer, node), texture = node.value;
  t.after(() => { pipeline.dispose(); node.dispose(); });
  const frames = [[64, 48, 1, .125], [96, 64, .5, .375], [96, 64, .25, .625]];
  for (const [width, height, scale, color] of frames) {
    f.renderer.setSize(width, height, false); node.setResolutionScale(scale); value.value = color;
    texture.offset.x = color;
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
    assert.equal(node.value, texture, 'automatic resize retains the public output texture');
    assert.equal(node.updateType, T.NodeUpdateType.OBJECT, 'the retained texture matrix update stays enabled');
    assert.equal(f.renderer._nodes.nodeFrame.updateBeforeMap.get(texture).frameId, f.renderer._nodes.nodeFrame.frameId);
    assert.equal(f.renderer._nodes.nodeFrame.updateBeforeMap.has(node), false);
  }
  assert.equal(f.device.submissions.length, 0);
  await drain(f.renderer);
  const draws = nativeDraws(f.device), outputs = draws.filter(draw => !shader(draw).includes('queuedRttValue'));
  const producers = draws.filter(draw => shader(draw).includes('queuedRttValue'));
  assert.equal(producers.length, 3); assert.equal(outputs.length, 3);
  assert.ok(producers.every((draw, index) => uniformWords(draw).includes(frames[index][3])),
    'each source render retains its accepted uniform value');
  const images = outputs.map(draw => textures(draw).find(view => view.texture.format === 'rgba16float').texture);
  assert.deepEqual(images.map(image => [image.width, image.height]), [[64, 48], [48, 32], [24, 16]]);
  assert.equal(new Set(images).size, 3);
  assert.equal(texture.matrix.elements[6], .625);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('RTT retains source autoUpdate, textureNeedsUpdate and output-texture frame deduplication', async t => {
  const f = fixture(t); await f.renderer.init();
  const value = N.uniform(.25).setName('manualRttValue');
  const node = N.rtt(N.vec4(value, value, value, 1), null, null, {autoUpdate: false});
  const pipeline = new T.RenderPipeline(f.renderer, node);
  t.after(() => { pipeline.dispose(); node.dispose(); });
  const renderFrame = () => { f.renderer._nodes.nodeFrame.update(); pipeline.render(); };
  renderFrame(); pipeline.render();
  assert.equal(node.textureNeedsUpdate, true, 'the initial source resize requests another update');
  renderFrame();
  assert.equal(node.textureNeedsUpdate, false);
  node.setResolutionScale(.5); renderFrame();
  assert.deepEqual([node.renderTarget.width, node.renderTarget.height], [64, 48],
    'source autoUpdate=false skips before the automatic resize check');
  node.textureNeedsUpdate = true; renderFrame();
  assert.deepEqual([node.renderTarget.width, node.renderTarget.height], [32, 24]);
  await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.equal(draws.filter(draw => shader(draw).includes('manualRttValue')).length, 3,
    'two output renders in one frame share one RTT update and an unrequested frame adds none');
  assert.equal(draws.filter(draw => !shader(draw).includes('manualRttValue')).length, 5);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('application disposal of queued RTT output still invalidates accepted renders', async t => {
  const f = fixture(t); await f.renderer.init();
  const node = N.rtt(N.vec4(.25, .5, .75, 1)), pipeline = new T.RenderPipeline(f.renderer, node);
  t.after(() => pipeline.dispose());
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); node.dispose();
  await assert.rejects(drain(f.renderer), /disposed|replaced|stale/i);
  assert.equal(f.renderer.info.f3d.presentedRenders, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued TemporalReproject preserves private normal history through source resize', async t => {
  const f = fixture(t); await f.renderer.init();
  const {pass, effect, pipeline} = temporalPipeline(t, f), histories = [];
  const updateBefore = f.renderer._nodes.nodeFrame.updateBeforeNode;
  for (let frame = 0; frame < 4; frame++) {
    if (frame === 2) f.renderer.setSize(32, 24, false);
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
    const history = effect._previousNormalTexture;
    histories.push(history);
    assert.equal(history.isRenderTargetTexture, true);
    assert.equal(history.renderTarget, pass.renderTarget);
    assert.equal(history.source, pass.getTexture('normal').source);
    assert.ok(!pass.renderTarget.textures.includes(history));
    assert.equal(f.renderer._nodes.nodeFrame.updateBeforeNode, updateBefore);
  }
  await drain(f.renderer); await f.renderer.waitForGPU();
  assert.equal(histories[0], histories[1]); assert.equal(histories[2], histories[3]);
  assert.notEqual(histories[0], histories[2]);
  const normalCopies = f.device.textureCopies.filter(copy => copy.destination.texture.label === 'f3d-three-textures');
  assert.equal(normalCopies.length, 4);
  assert.deepEqual(normalCopies.map(copy => [copy.destination.texture.width, copy.destination.texture.height]),
    [[64, 48], [64, 48], [32, 24], [32, 24]]);
  assert.equal(normalCopies[0].destination.texture, normalCopies[1].destination.texture);
  assert.notEqual(normalCopies[0].destination.texture, normalCopies[2].destination.texture);
  assert.ok(normalCopies.every(copy => copy.source.texture !== copy.destination.texture));
  const reads = nativeDraws(f.device).flatMap(textures);
  assert.ok(normalCopies.every(copy => reads.some(view => view.texture === copy.destination.texture)),
    'resolves sample the same private GPU normal history written by source copies');
  assert.equal(pipeline._contextData.renderPipelineState.viewOffsetOwner, effect);
  assert.equal(pipeline._contextData.onBeforePipelineCallbacks.length, 1);
  assert.equal(pipeline._contextData.onAfterPipelineCallbacks.length, 1);
  assert.equal(f.device.textureWrites.length, 0); assert.equal(f.renderer._deferredError, null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('recurrent denoising retains external temporal history and nested source updates across queued resize', async t => {
  const f = fixture(t); await f.renderer.init();
  const {effect, denoise, pipeline} = temporalPipeline(t, f, true);
  const updateBefore = f.renderer._nodes.nodeFrame.updateBeforeNode;
  for (let frame = 0; frame < 4; frame++) {
    if (frame === 2) f.renderer.setSize(32, 24, false);
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
    assert.equal(effect._historyTextureNode.value, denoise.getRenderTarget().texture);
    assert.equal(f.renderer._nodes.nodeFrame.updateBeforeNode, updateBefore);
    assert.equal(f.renderer._nodes.nodeFrame.updateBeforeMap.get(effect).frameId, f.renderer._nodes.nodeFrame.frameId);
  }
  await drain(f.renderer); await f.renderer.waitForGPU();
  const normalCopies = f.device.textureCopies.filter(copy => copy.destination.texture.label === 'f3d-three-textures');
  assert.deepEqual(normalCopies.map(copy => [copy.destination.texture.width, copy.destination.texture.height]),
    [[64, 48], [64, 48], [32, 24], [32, 24]]);
  assert.equal(new Set(normalCopies.map(copy => copy.destination.texture)).size, 2);
  assert.equal(effect._externalHistoryTexture, denoise.getRenderTarget().texture);
  const history = new Set(normalCopies.map(copy => copy.destination.texture));
  const resolves = nativeDraws(f.device).filter(draw => textures(draw).some(view => history.has(view.texture)));
  assert.deepEqual(resolves.map(draw => uniformWords(draw).slice(0, 2)), [[64, 48], [32, 24], [32, 24]],
    'each history resolve reads its own accepted resolution across resize');
  for (const draw of resolves) {
    const uniforms = [...draw.groups.values()].flatMap(({group}) => group.layout.entries)
      .filter(entry => entry.buffer?.type === 'uniform');
    assert.deepEqual(uniforms.map(entry => entry.buffer.hasDynamicOffset), [false],
      'temporal reprojection binds the packet range at group creation, as in r186');
  }
  assert.equal(pipeline._contextData.renderPipelineState.viewOffsetOwner, effect);
  assert.equal(pipeline._contextData.onBeforePipelineCallbacks.length, 1);
  assert.equal(pipeline._contextData.onAfterPipelineCallbacks.length, 1);
  assert.equal(f.device.textureWrites.length, 0); assert.equal(f.renderer._deferredError, null);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('composed blur permits the first temporal owner claim during its later source material build', async t => {
  for (const makePipeline of [traaPipeline, temporalPipeline]) {
    const f = fixture(t); await f.renderer.init();
    const {effect, pipeline} = makePipeline(t, f), blur = gaussianBlur(effect);
    t.after(() => blur.dispose()); pipeline.outputNode = blur;
    for (let frame = 0; frame < 3; frame++) {
      if (frame === 1) f.renderer.setSize(32, 24, false);
      f.renderer._nodes.nodeFrame.update(); pipeline.render();
      assert.equal(pipeline._contextData.renderPipelineState.viewOffsetOwner, effect);
      assert.equal(pipeline._contextData.onBeforePipelineCallbacks.length, 1);
      assert.equal(pipeline._contextData.onAfterPipelineCallbacks.length, 1);
    }
    assert.equal(f.device.submissions.length, 0);
    await drain(f.renderer);
    assert.ok(blur.textureNode instanceof T.RTTNode, 'source conversion renders the temporal expression to a texture');
    assert.deepEqual([blur.textureNode.renderTarget.width, blur.textureNode.renderTarget.height], [32, 24]);
    assert.ok(nativeDraws(f.device).length > 0);
    assert.equal(f.renderer._deferredError, null); assert.equal(f.renderer._nodeCaptureBytes, 0);
  }
});

for (const stochastic of [false, true]) test(`native SSR starts from its cold authored mip target (stochastic ${stochastic})`, async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera);
  pass.setMRT(N.mrt({output: N.output, normal: N.normalView, metalness: N.float(1), roughness: N.float(.45)}));
  const effect = ssr(pass.getTextureNode(), pass.getTextureNode('depth'), pass.getTextureNode('normal'),
    {camera: f.camera, metalnessNode: pass.getTextureNode('metalness'),
      roughnessNode: pass.getTextureNode('roughness'), stochastic});
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  assert.deepEqual([effect._blurRenderTarget.width, effect._blurRenderTarget.height], [1, 1]);
  assert.equal(effect._blurRenderTarget.texture.mipmaps.length, 5);
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  const draws = nativeDraws(f.device);
  assert.equal(draws.length, stochastic ? 3 : 8, 'scene, original SSR, optional five blur levels, output');
  const blur = f.device.passes.filter(pass => pass.desc.colorAttachments[0]?.view.texture.mipLevelCount === 5);
  assert.equal(blur.length, stochastic ? 0 : 5, 'unused private blur target has no GPU work');
  if (!stochastic) {
    assert.deepEqual(blur.map(pass => pass.desc.colorAttachments[0].view.baseMipLevel), [0, 1, 2, 3, 4]);
    assert.equal(new Set(blur.map(pass => pass.desc.colorAttachments[0].view.texture)).size, 1);
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.getRenderTarget(), null);
});

test('queued SSR roughness passes retain every authored mip generation and per-frame uniforms across resize', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera);
  pass.setMRT(N.mrt({output: N.output, normal: N.normalView, metalness: N.float(1), roughness: N.float(.45)}));
  const effect = ssr(pass.getTextureNode(), pass.getTextureNode('depth'), pass.getTextureNode('normal'),
    {camera: f.camera, metalnessNode: pass.getTextureNode('metalness'), roughnessNode: pass.getTextureNode('roughness')});
  effect.maxDistance.setName('ssrFrameDistance');
  const pipeline = new T.RenderPipeline(f.renderer, effect), sizes = [[64, 48], [96, 60], [32, 24]], distances = [3.25, 7.5, 11.75];
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  for (let i = 0; i < sizes.length; i++) {
    f.renderer.setSize(...sizes[i], false); effect.maxDistance.value = distances[i];
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
  }
  assert.equal(f.device.submissions.length, 0);
  effect.maxDistance.value = 99; await drain(f.renderer);
  const blur = f.device.passes.filter(pass => pass.desc.colorAttachments[0]?.view.texture.mipLevelCount === 5);
  assert.equal(blur.length, 15);
  for (let frame = 0; frame < sizes.length; frame++) {
    const levels = blur.slice(frame * 5, frame * 5 + 5), images = levels.map(pass => pass.desc.colorAttachments[0].view.texture);
    assert.equal(new Set(images).size, 1);
    assert.deepEqual([images[0].width, images[0].height], sizes[frame]);
    assert.deepEqual(levels.map(pass => pass.desc.colorAttachments[0].view.baseMipLevel), [0, 1, 2, 3, 4]);
  }
  assert.equal(new Set(blur.map(pass => pass.desc.colorAttachments[0].view.texture)).size, 3);
  const reflections = nativeDraws(f.device).filter(draw => shader(draw).includes('ssrFrameDistance'));
  assert.equal(reflections.length, 3);
  for (let frame = 0; frame < reflections.length; frame++) {
    assert.ok(uniformWords(reflections[frame]).includes(distances[frame]));
    assert.ok(!uniformWords(reflections[frame]).includes(99));
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.getRenderTarget(), null);
});

for (const Class of [T.MeshStandardMaterial, T.MeshBasicMaterial]) test(`pass lighting contexts route ordinary ${Class.name} through source lighting and retain queued inputs`, async t => {
  const f = fixture(t); f.mesh.material = new Class(); await f.renderer.init();
  const ao = N.uniform(.125).setName('passContextAO'), gi = N.uniform(new T.Vector3(.25, .5, .75)).setName('passContextGI');
  const originalContext = N.builtinAOContext(N.uniform(.625).setName('rendererContextAO'));
  f.renderer.contextNode = originalContext;
  const pass = N.pass(f.scene, f.camera); pass.contextNode = N.builtinGIContext(ao, gi);
  const pipeline = new T.RenderPipeline(f.renderer, pass);
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  for (const value of [.125, .375, .875]) {
    ao.value = value; f.renderer._nodes.nodeFrame.update(); pipeline.render();
    assert.equal(f.renderer.contextNode, originalContext, 'source pass restores the outer context immediately');
  }
  ao.value = .0625; await drain(f.renderer);
  const draws = nativeDraws(f.device).filter(draw => shader(draw).includes('passContextAO'));
  assert.equal(draws.length, 3, 'ordinary materials select the native source graph without authored slots');
  for (const [index, value] of [.125, .375, .875].entries()) {
    assert.ok(uniformWords(draws[index]).includes(value));
    assert.doesNotMatch(shader(draws[index]), /rendererContextAO/);
  }
  assert.equal(draws[0].pipeline, draws[2].pipeline);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.getRenderTarget(), null);
});

test('pass lighting contexts preserve the source versioned merge cache', async t => {
  const f = fixture(t); f.mesh.material = new T.MeshStandardMaterial(); await f.renderer.init();
  const original = f.renderer.contextNode, pass = N.pass(f.scene, f.camera);
  pass.contextNode = N.builtinAOContext(N.uniform(.125).setName('firstPassAO'));
  const pipeline = new T.RenderPipeline(f.renderer, pass);
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  const cached = pass._contextNodeCache.context;
  pass.contextNode = N.builtinAOContext(N.uniform(.875).setName('nextPassAO'));
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  assert.equal(pass._contextNodeCache.context, cached, 'source reuses the merged context until pass version advances');
  pass.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  assert.notEqual(pass._contextNodeCache.context, cached);
  const draws = nativeDraws(f.device).filter(draw => /firstPassAO|nextPassAO/.test(shader(draw)));
  assert.equal(draws.length, 3);
  assert.deepEqual(draws.map(draw => shader(draw).includes('nextPassAO')), [false, false, true]);
  assert.equal(f.renderer.contextNode, original); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native TRAA retains source first-frame depth, jitter, velocity and GPU history copies', async t => {
  const f = fixture(t); await f.renderer.init();
  const {pass, effect, pipeline} = traaPipeline(t, f), initialDepth = effect._previousDepthNode.value;
  const jitter = [];
  f.material.colorNode.onRenderUpdate(() => {
    assert.equal(f.camera.view.enabled, true);
    jitter.push([f.camera.view.offsetX, f.camera.view.offsetY]);
    return new T.Color(.25, .5, .75);
  });
  const sizes = [], previousDepth = [];
  for (let frame = 0; frame < 3; frame++) {
    f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
    sizes.push([effect._historyRenderTarget.width, effect._historyRenderTarget.height]);
    previousDepth.push(effect._previousDepthNode.value);
    assert.equal(f.camera.view.enabled, false); assert.equal(effect._jitterIndex, frame + 1);
    assert.equal(f.renderer.getRenderTarget(), null);
  }
  assert.deepEqual(sizes, [[1, 1], [64, 48], [64, 48]]);
  assert.equal(previousDepth[0], initialDepth);
  assert.ok(previousDepth.slice(1).every(depth => depth === effect._historyRenderTarget.depthTexture));
  assert.equal(initialDepth.renderTarget, null); assert.equal(initialDepth.version, 0);
  assert.equal(new Set(jitter.map(JSON.stringify)).size, 3);
  assert.equal(pipeline._contextData.renderPipelineState.viewOffsetOwner, effect);
  assert.equal(pipeline._contextData.onBeforePipelineCallbacks.length, 1);
  assert.equal(pipeline._contextData.onAfterPipelineCallbacks.length, 1);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 9);
  const sceneDraws = draws.filter(draw => draw.pipeline.fragment.targets.length === 2);
  assert.equal(sceneDraws.length, 3);
  assert.deepEqual(pass.renderTarget.textures.map(texture => texture.name), ['output', 'velocity']);
  const resolve = draws.filter(draw => textures(draw).some(view => view.texture.format === 'depth24plus'));
  assert.equal(resolve.length, 3);
  assert.ok(textures(resolve[0]).some(view => view.texture.label === 'f3d-detached-depth'));
  assert.ok(textures(resolve[1]).some(view => view.texture.label === 'f3d-detached-depth'));
  assert.ok(!textures(resolve[2]).some(view => view.texture.label === 'f3d-detached-depth'));
  assert.ok(resolve.every(draw => draw.pipeline.depthStencil === undefined));
  assert.deepEqual(traaCopies(f.device), initialTraaCopies);
  assert.equal(effect._historyRenderTarget.depthBuffer, false);
  assert.equal(f.renderer._targets.capture(effect._historyRenderTarget).shape.depthAttachment, false);
  assert.equal(f.device.textureWrites.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('direct pipeline samples a TRAA producer inline and retains its source jitter lifecycle', async t => {
  const f = fixture(t); await f.renderer.init();
  const {effect, pipeline} = traaPipeline(t, f, T.DirectRenderPipeline);
  const context = f.renderer.contextNode, generations = [], jitter = [];
  f.material.colorNode.onRenderUpdate(() => {
    if (f.renderer.getMRT() !== null) jitter.push([f.camera.view.offsetX, f.camera.view.offsetY]);
    return new T.Color(.25, .5, .75);
  });
  for (let frame = 0; frame < 3; frame++) {
    if (frame === 2) pipeline.needsUpdate = true;
    f.renderer._advanceAnimationFrame();
    pipeline.render(f.scene, f.camera);
    generations.push(pipeline._contextData);
    assert.equal(f.camera.view.enabled, false);
    assert.equal(f.renderer.contextNode, context);
    assert.equal(effect._jitterIndex, frame + 1);
  }
  await drain(f.renderer);
  assert.equal(generations[1], generations[0]);
  assert.notEqual(generations[2], generations[0]);
  for (const data of generations) {
    assert.equal(data.renderPipelineState.viewOffsetOwner, effect);
    assert.equal(data.onBeforePipelineCallbacks.length, 1);
    assert.equal(data.onAfterPipelineCallbacks.length, 1);
  }
  assert.equal(new Set(jitter.map(JSON.stringify)).size, 3);
  const draws = nativeDraws(f.device);
  assert.equal(draws.length, 9, 'one scene producer, temporal resolve, and inline mesh per frame');
  assert.equal(draws.filter(draw => draw.pipeline.fragment.targets.length === 2).length, 3);
  assert.deepEqual(traaCopies(f.device), initialTraaCopies);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('an accepted direct temporal pipeline rejects a replaced or cleared producer before further submission', async t => {
  const f = fixture(t); await f.renderer.init();
  const {pipeline} = traaPipeline(t, f, T.DirectRenderPipeline);
  f.renderer._advanceAnimationFrame(); pipeline.render(f.scene, f.camera); await drain(f.renderer);
  const state = pipeline._contextData.renderPipelineState, count = f.device.submissions.length;
  for (const owner of [new T.Node(), null]) {
    state.viewOffsetOwner = owner;
    f.renderer._advanceAnimationFrame();
    assert.throws(() => pipeline.render(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_GRAPH'});
    assert.equal(f.camera.view.enabled, false);
    assert.equal(f.device.submissions.length, count);
  }
});

test('returning to a retained TRAA resolve keeps scene pass samples until the resolve material is invalidated', async t => {
  const f = fixture(t); await f.renderer.init();
  const pre = N.pass(f.scene, f.camera), scene = N.pass(f.scene, f.camera);
  pre.setMRT(N.mrt({output: N.velocity}));
  const effect = traa(scene, pre.getTextureNode('depth'), pre.getTextureNode('output'), f.camera);
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); scene.dispose(); pre.dispose(); });
  const draw = async (output, samples) => {
    scene.options.samples = samples;
    scene.needsUpdate = true;
    pipeline.outputNode = output; pipeline.needsUpdate = true;
    f.renderer._nodes.nodeFrame.update();
    pipeline.render(); await drain(f.renderer);
    return scene.renderTarget.samples;
  };
  assert.equal(await draw(effect, 0), 0);
  const material = effect._resolveMaterial, context = material.contextNode, version = material.version;
  assert.equal(await draw(scene, 4), 4);
  // TRAANode.setup replaces the resolve context and color graph but does
  // not set material.needsUpdate. r186 reuses the already built pass.
  assert.equal(await draw(effect, 0), 4);
  assert.notEqual(material.contextNode, context);
  assert.equal(material.version, version);
  material.needsUpdate = true;
  assert.equal(await draw(effect, 0), 0);
  // Copying the current state into an application-created context cannot
  // make the retained producer accept it.
  material.contextNode = N.context({...material.contextNode.value});
  f.renderer._nodes.nodeFrame.update();
  assert.throws(() => pipeline.render(), /Native material contexts require/);
  await drain(f.renderer);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued TRAA preserves source history lag and accepted images across resize', async t => {
  const f = fixture(t); await f.renderer.init();
  const output = new T.RenderTarget(80, 60, {type: T.HalfFloatType, depthBuffer: false});
  t.after(() => output.dispose()); f.renderer.setOutputRenderTarget(output);
  const {effect, pipeline} = traaPipeline(t, f), sizes = [];
  for (let frame = 0; frame < 4; frame++) {
    if (frame === 2) f.renderer.setSize(32, 24, false);
    f.mesh.position.x = frame * .125;
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
    sizes.push([effect._historyRenderTarget.width, effect._historyRenderTarget.height]);
  }
  await drain(f.renderer);
  await f.renderer.waitForGPU();
  assert.equal(f.renderer._deferredError, null);
  assert.deepEqual(sizes, [[1, 1], [64, 48], [64, 48], [32, 24]]);
  const draws = nativeDraws(f.device), resolve = draws.filter(draw =>
    textures(draw).some(view => view.texture.format === 'depth24plus'));
  assert.equal(draws.length, 12); assert.equal(resolve.length, 4);
  const resolvePasses = commands(f.device).filter(pass => pass.draws.some(draw => resolve.some(value => value.pipeline === draw.pipeline)));
  assert.deepEqual(resolvePasses.map(pass => {
    const texture = pass.desc.colorAttachments[0].view.texture; return [texture.width, texture.height];
  }), sizes);
  assert.deepEqual(traaCopies(f.device), [
    ['rgba16float', 1, 1],
    ['rgba16float', 64, 48], ['rgba16float', 64, 48], ['depth24plus', 64, 48],
    ['rgba16float', 64, 48], // resize: the old resolve cannot seed new depth
    ['rgba16float', 32, 24], ['rgba16float', 32, 24], ['depth24plus', 32, 24],
  ]);
  assert.equal(effect._jitterIndex, 4); assert.equal(f.camera.view.enabled, false);
  assert.equal(f.renderer.getOutputRenderTarget(), output); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native TRAA rebuilds its source pipeline context without duplicating jitter callbacks', async t => {
  const f = fixture(t); await f.renderer.init();
  const {effect, pipeline} = traaPipeline(t, f);
  pipeline.render(); await drain(f.renderer);
  const first = pipeline._contextData;
  pipeline.needsUpdate = true; f.renderer._nodes.nodeFrame.update();
  pipeline.render(); await drain(f.renderer);
  assert.notEqual(pipeline._contextData, first);
  assert.equal(pipeline._contextData.renderPipelineState.viewOffsetOwner, effect);
  assert.equal(pipeline._contextData.onBeforePipelineCallbacks.length, 1);
  assert.equal(pipeline._contextData.onAfterPipelineCallbacks.length, 1);
  assert.equal(effect._jitterIndex, 2); assert.equal(f.camera.view.enabled, false);
  assert.equal(nativeDraws(f.device).length, 6); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

async function shadowPipeline(t) {
  const f = fixture(t), light = new T.DirectionalLight();
  light.castShadow = true; light.shadow.mapSize.set(32, 32);
  f.scene.add(light);
  f.mesh.material = new T.MeshPhongMaterial();
  f.mesh.receiveShadow = true;
  f.renderer.shadowMap.enabled = true;
  await f.renderer.init();
  const pre = N.pass(f.scene, f.camera), scene = N.pass(f.scene, f.camera);
  pre.setMRT(N.mrt({output: N.velocity}));
  const effect = sss(pre.getTextureNode('depth'), f.camera, light);
  scene.contextNode = N.builtinShadowContext(effect.getTextureNode().sample(N.screenUV).r, light);
  const isolated = N.vec4(N.vec3(effect.r), 1);
  const pipeline = new T.RenderPipeline(f.renderer, isolated);
  t.after(() => {
    pipeline.dispose(); effect.dispose(); pre.dispose(); scene.dispose();
    light.dispose(); f.mesh.material.dispose();
  });
  return {f, scene, effect, pipeline, isolated, pre};
}

test('shared screen-space shadows draw before setup of the next receiver changes the temporal shader', async t => {
  const {f, scene, effect, pipeline, pre} = await shadowPipeline(t);
  const second = new T.Mesh(f.mesh.geometry, new T.MeshStandardMaterial());
  second.material.map = new T.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  second.material.map.needsUpdate = true;
  second.receiveShadow = true;
  f.scene.add(second);
  effect.useTemporalFiltering = true;
  const resolve = traa(scene, pre.getTextureNode('depth'), pre.getTextureNode('output'), f.camera);
  pipeline.outputNode = resolve;
  t.after(() => { resolve.dispose(); second.material.map.dispose(); second.material.dispose(); });
  const offsets = [];
  for (let i = 0; i < 3; i++) {
    const start = f.device.snapshots.length;
    f.renderer._nodes.nodeFrame.update();
    pipeline.render(); await drain(f.renderer);
    const shadows = f.device.snapshots.slice(start).flat().filter(draw => draw.pipeline.fragment.targets[0]?.format === 'r8unorm');
    assert.equal(shadows.length, 1);
    offsets.push(shader(shadows[0]).split('\n').find(line => line.includes('let offset =')));
  }
  // r186 sets up the shared material again for the second receiver. Its
  // new frame-dependent shader first takes effect at the next draw.
  assert.ok(offsets.every(Boolean));
  assert.notEqual(offsets[0], offsets[1]);
  assert.equal(offsets[1], offsets[2]);
});

test('screen-space shadows can return from an isolated effect to a scene using its shared context', async t => {
  const {f, scene, effect, pipeline, isolated} = await shadowPipeline(t);
  let earlier;
  for (const output of [isolated, scene, isolated, scene]) {
    const start = f.device.snapshots.length;
    pipeline.outputNode = output; pipeline.needsUpdate = true;
    f.renderer._nodes.nodeFrame.update();
    pipeline.render(); await drain(f.renderer);
    assert.ok(f.device.snapshots.slice(start).flat().some(draw => draw.pipeline.fragment.targets[0]?.format === 'r8unorm'));
    assert.equal(f.renderer.getRenderTarget(), null);
    assert.equal(f.renderer._nodeCaptureBytes, 0);
    earlier ??= effect._material.contextNode;
  }
  // Even a genuine earlier context cannot be substituted by a scene hook.
  pipeline.outputNode = isolated; pipeline.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update();
  f.scene.onBeforeRender = () => {
    effect._material.contextNode = earlier;
    effect._material.needsUpdate = true;
  };
  assert.throws(() => pipeline.render(), /render-pipeline context changed/);
  await drain(f.renderer);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

function ssgiPipeline(t, f, {normal = true, compose = true} = {}) {
  const pass = N.pass(f.scene, f.camera);
  if (normal) pass.setMRT(N.mrt({output: N.output, normal: N.normalView}));
  const color = pass.getTextureNode(), effect = ssgi(color, pass.getTextureNode('depth'),
    normal ? pass.getTextureNode('normal') : null, f.camera);
  const pipeline = new T.RenderPipeline(f.renderer, compose
    ? N.vec4(color.rgb.mul(effect.r).add(effect.getGINode().rgb), 1) : effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  return {pass, effect, pipeline};
}

for (const normal of [true, false]) test(`source SSGI renders native compact MRT outputs with ${normal ? 'MRT' : 'depth-derived'} normals`, async t => {
  const f = fixture(t); f.device.features = new Set(['rg11b10ufloat-renderable']); await f.renderer.init();
  let updates = 0; f.material.colorNode.onRenderUpdate(() => { updates++; return new T.Color(.25, .5, .75); });
  const {effect, pipeline} = ssgiPipeline(t, f, {normal});
  pipeline.render(); await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 3); assert.equal(updates, 1);
  const gi = draws.find(draw => draw.pipeline.fragment.targets[0].format === 'r8unorm');
  assert.deepEqual(gi.pipeline.fragment.targets.map(target => target.format), ['r8unorm', 'rg11b10ufloat']);
  const entry = f.renderer._targets.capture(effect._ssgiRenderTarget);
  assert.equal(entry.shape.bytes, 64 * 48 * 5, 'storage uses one AO byte and one packed HDR word per pixel');
  assert.equal(entry.shape.depthFormat, null);
  assert.ok(textures(gi).some(view => view.texture.format === 'depth24plus'));
  assert.ok(textures(draws.at(-1)).some(view => view.texture.format === 'rg11b10ufloat'));
  assert.equal(f.device.textureWrites.length, 0, 'scene, AO and GI images stay on GPU');
  pipeline.render(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 4); assert.equal(updates, 1);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued native SSGI preserves changing uniforms and source temporal sample phases', async t => {
  const f = fixture(t); f.device.features = new Set(['rg11b10ufloat-renderable']); await f.renderer.init();
  const {effect, pipeline} = ssgiPipeline(t, f);
  effect.radius.setName('ssgiRadius'); effect.giIntensity.setName('ssgiGI');
  effect._temporalDirection.setName('ssgiDirection'); effect._temporalOffset.setName('ssgiOffset');
  const captured = [];
  for (const [radius, intensity, temporal] of [[2.125, 3.375, true], [4.625, 5.875, true], [7.125, 8.375, false]]) {
    effect.radius.value = radius; effect.giIntensity.value = intensity; effect.useTemporalFiltering = temporal;
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
    captured.push([radius, intensity, effect._temporalDirection.value, effect._temporalOffset.value]);
  }
  await drain(f.renderer);
  const effects = nativeDraws(f.device).filter(draw => draw.pipeline.fragment.targets[0].format === 'r8unorm');
  assert.equal(effects.length, 3); assert.equal(nativeDraws(f.device).length, 9);
  for (let i = 0; i < effects.length; i++) {
    const words = uniformWords(effects[i]);
    for (const value of captured[i]) assert.ok(words.includes(Math.fround(value)));
    for (const other of captured.filter((_, index) => index !== i)) assert.ok(!words.includes(other[0]) && !words.includes(other[1]));
  }
  assert.notDeepEqual(captured[0].slice(2), captured[1].slice(2));
  assert.deepEqual(captured[2].slice(2), [1, 1]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued native SSGI keeps accepted AO and GI generations across source resize', async t => {
  const f = fixture(t); f.device.features = new Set(['rg11b10ufloat-renderable']); await f.renderer.init();
  const output = new T.RenderTarget(80, 60, {type: T.HalfFloatType, depthBuffer: false});
  t.after(() => output.dispose()); f.renderer.setOutputRenderTarget(output);
  const {effect, pipeline} = ssgiPipeline(t, f);
  pipeline.render(); f.renderer.setSize(40, 24, false); f.renderer._nodes.nodeFrame.update(); pipeline.render();
  await drain(f.renderer);
  const consumers = nativeDraws(f.device).filter(draw => textures(draw).some(view => view.texture.format === 'rg11b10ufloat'));
  assert.equal(consumers.length, 2);
  assert.deepEqual(consumers.map(draw => textures(draw).filter(view => ['r8unorm', 'rg11b10ufloat'].includes(view.texture.format))
    .map(view => [view.texture.width, view.texture.height])), [[[64, 48], [64, 48]], [[40, 24], [40, 24]]]);
  assert.deepEqual([effect._ssgiRenderTarget.width, effect._ssgiRenderTarget.height], [40, 24]);
  assert.equal(f.renderer.getOutputRenderTarget(), output); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native SSGI requires the real packed HDR renderable feature before any scene update', async t => {
  const f = fixture(t); f.device.features = new Set(); await f.renderer.init();
  let updates = 0; f.material.colorNode.onRenderUpdate(() => { updates++; return new T.Color(1, 0, 0); });
  const {pipeline} = ssgiPipeline(t, f); t.mock.method(console, 'error', () => {});
  assert.throws(() => pipeline.render(), {code: 'GPU_TARGET_FEATURE'});
  assert.equal(updates, 0); assert.equal(f.device.submissions.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.ok(f.device.textures.every(texture => texture.format !== 'rg11b10ufloat'));
});

for (const [name, makeEffect, count] of [['bloom', bloom, 14], ['Gaussian blur', gaussianBlur, 4]])
  test(`retained native ${name} executes its real source passes and shares their native textures`, async t => {
    const f = fixture(t); await f.renderer.init();
    let updates = 0; f.material.colorNode.onRenderUpdate(() => { updates++; return new T.Color(.25, .5, .75); });
    const pass = N.pass(f.scene, f.camera), effect = makeEffect(pass.getTextureNode());
    const pipeline = new T.RenderPipeline(f.renderer, effect);
    t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
    pipeline.render(); await drain(f.renderer);
    const draws = nativeDraws(f.device); assert.equal(draws.length, count); assert.equal(updates, 1);
    assert.equal(pipeline._quadMesh.material.contextNode._uuid, null, 'pipeline admission leaves the source UUID lazy');
    const output = effect.getTextureNode().value.renderTarget;
    const entry = f.renderer._targets.capture(output);
    assert.ok(entry.storage); assert.equal(f.device.textureWrites.length, 0);
    assert.ok(textures(draws.at(-1)).some(view => view.texture.width === output.width && view.texture.height === output.height));
    assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
    pipeline.render(); await drain(f.renderer);
    assert.equal(nativeDraws(f.device).length, count + 1, 'FRAME producers are not replayed by a second render in the same frame');
    assert.equal(updates, 1);
    const compiled = f.device.pipelines.length;
    f.renderer.setSize(128, 96, false);
    f.renderer._nodes.nodeFrame.update(); pipeline.render(); await f.renderer.waitForGPU();
    const resized = nativeDraws(f.device).slice(count + 1);
    assert.equal(resized.length, count);
    assert.equal(updates, 2);
    assert.notEqual(f.renderer._targets.capture(output), entry);
    assert.ok(textures(resized.at(-1)).some(view => view.texture.width === output.width && view.texture.height === output.height));
    assert.equal(f.device.pipelines.length, compiled, 'a target resize does not change the source pipelines');
    assert.deepEqual(resized.map((draw, i) => draw.pipeline === draws[i].pipeline), Array(count).fill(true));
  });

for (const [name, makeEffect, count] of [['bloom', bloom, 14], ['Gaussian blur', gaussianBlur, 4]])
  test(`queued ${name} resize preserves both accepted source effect generations`, async t => {
    const f = fixture(t), destination = new T.RenderTarget(128, 96, {type: T.HalfFloatType});
    t.after(() => destination.dispose()); f.renderer.setRenderTarget(destination); await f.renderer.init();
    const pass = N.pass(f.scene, f.camera), effect = makeEffect(pass.getTextureNode());
    const pipeline = new T.RenderPipeline(f.renderer, effect);
    t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
    pipeline.render(); const firstWidth = effect.getTextureNode().value.image.width;
    f.renderer.setSize(128, 96, false); f.renderer._nodes.nodeFrame.update(); pipeline.render();
    const secondWidth = effect.getTextureNode().value.image.width;
    assert.notEqual(firstWidth, secondWidth); await drain(f.renderer);
    const draws = nativeDraws(f.device); assert.equal(draws.length, count * 2);
    assert.deepEqual([draws[count - 1], draws[count * 2 - 1]].map(draw =>
      textures(draw).find(view => view.texture.format === 'rgba16float').texture.width), [firstWidth, secondWidth]);
    assert.equal(f.renderer.getRenderTarget(), destination); assert.equal(f.renderer._nodeCaptureBytes, 0);
  });

test('retained Gaussian blur and bloom compose through a native default output target', async t => {
  const f = fixture(t), destination = new T.RenderTarget(64, 48); t.after(() => destination.dispose());
  f.renderer.setOutputRenderTarget(destination); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), blur = gaussianBlur(pass.getTextureNode()), glow = bloom(blur);
  const pipeline = new T.RenderPipeline(f.renderer, glow.add(blur));
  t.after(() => { pipeline.dispose(); glow.dispose(); blur.dispose(); pass.dispose(); });
  pipeline.render(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 16);
  assert.equal(f.renderer.info.f3d.presentedRenders, 0);
  assert.equal(f.renderer.getOutputRenderTarget(), destination); assert.equal(f.renderer.getRenderTarget(), null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('small native bloom retains the source zero-viewport mip with a one-pixel backing texture', async t => {
  const f = fixture(t); f.renderer.setSize(16, 16, false); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), effect = bloom(pass.getTextureNode());
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  pipeline.render(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 14);
  for (const target of [effect._renderTargetsHorizontal.at(-1), effect._renderTargetsVertical.at(-1)]) {
    assert.deepEqual([target.width, target.height], [0, 0]);
    assert.deepEqual(target.viewport.toArray(), [0, 0, 0, 0]);
    const entry = f.renderer._targets.capture(target);
    assert.deepEqual([entry.storage.diagnostics.width, entry.storage.diagnostics.height], [1, 1]);
    assert.equal(entry.shape.bytes, 8);
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued bloom retains live controls and each horizontal/vertical uniform snapshot', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), effect = bloom(pass.getTextureNode());
  effect.strength.setName('queuedBloomStrength'); effect.radius.setName('queuedBloomRadius');
  effect.threshold.setName('queuedBloomThreshold');
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  const settings = [[.21875, .34375, .90625], [.46875, .71875, .03125]];
  for (const [strength, radius, threshold] of settings) {
    effect.strength.value = strength; effect.radius.value = radius; effect.threshold.value = threshold;
    f.renderer._nodes.nodeFrame.update(); pipeline.render();
  }
  await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 28);
  const highPass = draws.filter(draw => shader(draw).includes('queuedBloomThreshold'));
  const composite = draws.filter(draw => shader(draw).includes('queuedBloomStrength'));
  assert.equal(highPass.length, 2); assert.equal(composite.length, 2);
  for (let frame = 0; frame < 2; frame++) {
    const [strength, radius, threshold] = settings[frame], other = settings[1 - frame];
    const high = uniformWords(highPass[frame]), mix = uniformWords(composite[frame]);
    assert.ok(high.includes(threshold)); assert.ok(!high.includes(other[2]));
    assert.ok(mix.includes(strength) && mix.includes(radius));
    assert.ok(!mix.includes(other[0]) && !mix.includes(other[1]));
    for (let mip = 0; mip < 5; mip++) {
      const horizontal = uniformWords(draws[frame * 14 + 2 + mip * 2]);
      const vertical = uniformWords(draws[frame * 14 + 3 + mip * 2]);
      const changed = horizontal.flatMap((value, index) => value === vertical[index] ? [] : [[value, vertical[index]]]);
      assert.deepEqual(changed, [[1, 0], [0, 1]], 'shared source blur material captures its direction independently for each draw');
    }
  }
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('ordinary native material graphs can consume a retained Gaussian blur without a RenderPipeline', async t => {
  const f = fixture(t), input = new T.DataTexture(new Uint8Array(4 * 4 * 4).fill(128), 4, 4);
  input.needsUpdate = true;
  const effect = gaussianBlur(N.texture(input), N.vec2(2, .5), 2, {premultipliedAlpha: true, resolutionScale: .5});
  t.after(() => { effect.dispose(); input.dispose(); });
  f.material.fragmentNode = effect;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(nativeDraws(f.device).length, 3);
  assert.deepEqual([effect._horizontalRT.width, effect._verticalRT.height], [2, 2]);
  assert.equal(f.device.textureWrites.length, 1, 'only the source CPU image uploads; intermediate images stay on GPU');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native Gaussian blur preserves Float32 intermediates and queued resized parameter snapshots', async t => {
  const f = fixture(t); f.device.features = new Set(['float32-filterable']);
  const destination = new T.RenderTarget(64, 48, {type: T.FloatType, depthBuffer: false});
  const input = new T.DataTexture(new Float32Array(8 * 4 * 4).fill(.12345679), 8, 4, T.RGBAFormat, T.FloatType);
  input.minFilter = input.magFilter = T.LinearFilter; input.needsUpdate = true;
  const direction = N.uniform(new T.Vector2(2, .5)).setName('floatBlurDirection');
  const effect = gaussianBlur(N.texture(input), direction, 2, {premultipliedAlpha: true, resolutionScale: .5});
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); input.dispose(); destination.dispose(); });
  f.renderer.setOutputRenderTarget(destination); await f.renderer.init();
  pipeline.render();
  direction.value.set(.25, 1.5); effect.resolutionScale = 1;
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  const draws = nativeDraws(f.device); assert.equal(draws.length, 6);
  assert.deepEqual(draws.map(draw => draw.pipeline.fragment.targets[0].format), Array(6).fill('rgba32float'));
  assert.deepEqual([draws[2], draws[5]].map(draw => textures(draw)[0].texture.width), [4, 8]);
  for (const target of [effect._horizontalRT, effect._verticalRT]) {
    assert.equal(target.texture.type, T.FloatType);
    assert.equal(f.renderer._targets.capture(target).shape.format, 'rgba32float');
  }
  for (const [index, expected] of [[0, [2, .5]], [1, [2, .5]], [3, [.25, 1.5]], [4, [.25, 1.5]]]) {
    const words = uniformWords(draws[index]);
    assert.ok(expected.every(value => words.includes(value)), 'each source blur pass keeps its queued direction');
  }
  assert.equal(f.device.textureWrites.length, 1);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('native Float32 Gaussian blur refuses missing float filtering without lowering its precision', async t => {
  const f = fixture(t); f.device.features = new Set(); await f.renderer.init();
  const input = new T.DataTexture(new Float32Array(4 * 4 * 4), 4, 4, T.RGBAFormat, T.FloatType);
  input.minFilter = input.magFilter = T.LinearFilter; input.needsUpdate = true;
  const effect = gaussianBlur(N.texture(input)), pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); input.dispose(); });
  assert.throws(() => pipeline.render(), /float32-filterable/);
  assert.equal(nativeDraws(f.device).length, 0); assert.equal(f.device.textureWrites.length, 0);
  assert.equal(input.type, T.FloatType); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('compileAsync executes the two retained blur passes without drawing the parent scene', async t => {
  const f = fixture(t), input = new T.DataTexture(new Uint8Array(4 * 4 * 4), 4, 4);
  input.needsUpdate = true; const effect = gaussianBlur(N.texture(input));
  t.after(() => { effect.dispose(); input.dispose(); });
  f.material.fragmentNode = effect;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.ok(effect._hMaterial?.fragmentNode && effect._vMaterial?.fragmentNode);
  assert.deepEqual([effect._horizontalRT.width, effect._verticalRT.height], [4, 4]);
  await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 2);
  assert.equal(f.renderer.info.f3d.presentedRenders, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('disposing a queued source effect invalidates its dependent output and releases captured resources', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), effect = gaussianBlur(pass.getTextureNode());
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); pass.dispose(); });
  pipeline.render(); effect.dispose();
  await assert.rejects(drain(f.renderer), /disposed|replaced|stale/i);
  assert.equal(f.renderer.info.f3d.presentedRenders, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('an effect update failure restores its temporary renderer controls and retains accepted producer work', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), effect = gaussianBlur(pass.getTextureNode());
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  pipeline.render(); await drain(f.renderer);
  f.renderer.autoClear = false; f.renderer.autoClearColor = false; f.renderer.autoClearStencil = false;
  effect._hMaterial.onBeforeCompile = () => {}; f.renderer._nodes.nodeFrame.update();
  assert.throws(() => pipeline.render(), /Custom material shader\/render hooks/);
  assert.equal(f.renderer.autoClear, false); assert.equal(f.renderer.autoClearColor, false);
  assert.equal(f.renderer.autoClearStencil, false); assert.equal(f.renderer.getRenderTarget(), null);
  await drain(f.renderer); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('shared effect contexts require construction by the retained builder and reject later substitutions', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), effect = gaussianBlur(pass.getTextureNode());
  const pipeline = new T.RenderPipeline(f.renderer, effect);
  t.after(() => { pipeline.dispose(); effect.dispose(); pass.dispose(); });
  pipeline.render(); await drain(f.renderer);
  effect._hMaterial.contextNode = N.context({...effect._hMaterial.contextNode.value});
  f.renderer._nodes.nodeFrame.update();
  assert.throws(() => pipeline.render(), /Native material contexts require/);
  await drain(f.renderer); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued native canvas color spaces retain their own attachment transfer mode', async t => {
  const f = fixture(t); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace; f.renderer.render(f.scene, f.camera);
  f.renderer.outputColorSpace = T.SRGBColorSpace; f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.deepEqual(nativeDraws(f.device).map(draw => draw.pipeline.fragment.targets[0].format),
    ['rgba16float', 'bgra8unorm', 'rgba16float']);
  const conversions = f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint !== 'main');
  assert.deepEqual(conversions.map(draw => draw.pipeline.fragment.targets[0].format), ['bgra8unorm-srgb', 'bgra8unorm-srgb']);
  assert.equal(f.renderer.info.f3d.presentedRenders, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('linear canvas output retains tone mapping without an additional sRGB transfer', async t => {
  const f = fixture(t); f.renderer.toneMapping = T.ACESFilmicToneMapping;
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  await f.renderer.renderAsync(f.scene, f.camera);
  const output = f.device.snapshots.flat().find(draw => draw.pipeline.vertex.entryPoint !== 'main');
  assert.ok(output); assert.equal(output.pipeline.fragment.targets[0].format, 'bgra8unorm');
  assert.doesNotMatch(shader(output), /color=linear_to_srgb\(color\);/);
  assert.equal(nativeDraws(f.device)[0].pipeline.fragment.targets[0].format, 'rgba16float');
});

test('source RenderPipeline preserves its context and performs output conversion in its native graph', async t => {
  const f = fixture(t); await f.renderer.init();
  f.renderer.toneMapping = T.ACESFilmicToneMapping; f.renderer.toneMappingExposure = .8;
  const color = N.uniform(new T.Color(2, .5, .125)).setName('pipelineOutputColor');
  const pipeline = new T.RenderPipeline(f.renderer, N.vec4(color, .75));
  pipeline.render(); await drain(f.renderer);
  const first = nativeDraws(f.device)[0];
  assert.equal(first.pipeline.fragment.targets[0].format, 'bgra8unorm');
  assert.match(shader(first), /pipelineOutputColor/); assert.match(shader(first), /acesFilmicToneMapping/);
  assert.equal(pipeline._quadMesh.material.vertexNode, null);
  assert.equal(f.renderer.outputColorSpace, T.SRGBColorSpace); assert.equal(f.renderer.toneMapping, T.ACESFilmicToneMapping);
  pipeline.outputColorTransform = false; pipeline.outputNode = N.renderOutput(N.vec4(color, .75)); pipeline.needsUpdate = true;
  color.value.setRGB(.125, 1, 3); f.renderer.toneMappingExposure = 1.2;
  pipeline.render(); await drain(f.renderer);
  assert.equal(nativeDraws(f.device).length, 2); assert.equal(f.renderer.info.f3d.offscreenRenders, 0);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('source scene passes render color and depth dependencies once before each chained consumer', async t => {
  const f = fixture(t); await f.renderer.init();
  let updates = 0;
  f.material.colorNode.onRenderUpdate(() => { updates++; return new T.Color(.2, .4, .8); });
  const pass = N.pass(f.scene, f.camera), intermediate = new T.Scene();
  const effect = new T.MeshBasicNodeMaterial();
  effect.fragmentNode = N.vec4(pass.getTextureNode().rgb.mul(pass.getLinearDepthNode().oneMinus()), 1);
  intermediate.add(new T.Mesh(new T.PlaneGeometry(2, 2), effect));
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 2); camera.position.z = 1;
  const second = N.pass(intermediate, camera), pipeline = new T.RenderPipeline(f.renderer, second);
  pipeline.render(); await drain(f.renderer);
  const draws = nativeDraws(f.device), passes = commands(f.device);
  assert.equal(draws.length, 3); assert.equal(updates, 1);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 2); assert.equal(f.renderer.info.f3d.presentedRenders, 1);
  const attachments = passes.filter(p => p.draws?.length).map(p => p.desc);
  const firstColor = attachments[0].colorAttachments[0].view.texture;
  const firstDepth = attachments[0].depthStencilAttachment.view.texture;
  assert.ok(textures(draws[1]).some(view => view.texture === firstColor));
  assert.ok(textures(draws[1]).some(view => view.texture === firstDepth));
  assert.ok(textures(draws[2]).some(view => view.texture === attachments[1].colorAttachments[0].view.texture));
  assert.equal(firstColor.format, 'rgba16float'); assert.equal(firstColor.width, 64); assert.equal(firstColor.height, 48);
  pipeline.render(); await drain(f.renderer);
  assert.equal(updates, 1, 'a repeated pipeline draw in one source frame reuses PassNode output');
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  assert.equal(updates, 2); assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('automatic PassNode resizing preserves earlier queued target generations and captured depths', async t => {
  const f = fixture(t); await f.renderer.init();
  const destination = new T.RenderTarget(64, 48, {type: T.HalfFloatType});
  f.renderer.setRenderTarget(destination);
  const pass = N.pass(f.scene, f.camera), pipeline = new T.RenderPipeline(f.renderer,
    N.vec4(pass.getTextureNode().rgb.mul(pass.getLinearDepthNode().oneMinus()), 1));
  pipeline.render();
  f.renderer.setSize(40, 24, false); pass.setResolutionScale(.5);
  f.renderer._nodes.nodeFrame.update(); pipeline.render();
  await drain(f.renderer);
  const draws = nativeDraws(f.device), sceneDraws = draws.filter(draw => shader(draw).includes('pipelineSceneColor'));
  assert.equal(sceneDraws.length, 2);
  const consumers = draws.filter(draw => !shader(draw).includes('pipelineSceneColor'));
  assert.deepEqual(consumers.map(draw => textures(draw).find(view => view.texture.format === 'rgba16float').texture.width), [64, 20]);
  assert.deepEqual(consumers.map(draw => textures(draw).find(view => view.texture.format.startsWith('depth')).texture.height), [48, 12]);
  assert.equal(pass.renderTarget.width, 20); assert.equal(pass.renderTarget.height, 12);
  assert.equal(f.renderer.getRenderTarget(), destination); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('automatic PassNode resizing waits for submitted GPU observers after capture leases end', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), pipeline = new T.RenderPipeline(f.renderer, pass);
  pipeline.render(); await drain(f.renderer);
  const previous = f.renderer._targets.capture(pass.renderTarget);
  assert.equal(previous.references, 0);
  let finish;
  const pending = new Promise(resolve => { finish = resolve; }), submitted = f.device.queue.onSubmittedWorkDone;
  f.device.queue.onSubmittedWorkDone = () => pending;
  const observing = previous.storage.whenIdle(); observing.catch(() => {});
  f.renderer.setSize(40, 24, false); f.renderer._nodes.nodeFrame.update(); pipeline.render();
  assert.equal(previous.alive, true, 'submitted observers keep the resized generation alive');
  f.device.queue.onSubmittedWorkDone = submitted; finish();
  await observing; await drain(f.renderer); await f.renderer.waitForGPU();
  assert.equal(previous.released, true);
  assert.equal(f.renderer._targets.capture(pass.renderTarget).shape.width, 40);
});

test('antialiasing is inherited by source color-only passes without silently reducing samples', async t => {
  const f = fixture(t, {antialias: true}); await f.renderer.init();
  assert.equal(f.renderer.samples, 4); assert.equal(f.renderer.getOutputBufferType(), T.HalfFloatType);
  const pass = N.pass(f.scene, f.camera, {depthBuffer: false}), pipeline = new T.RenderPipeline(f.renderer, pass);
  pipeline.render(); await drain(f.renderer);
  assert.equal(pass.renderTarget.samples, 4);
  const source = commands(f.device).find(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')));
  assert.equal(source.desc.colorAttachments[0].view.texture.sampleCount, 4);
  assert.equal(source.desc.colorAttachments[0].resolveTarget.texture.sampleCount, 1);
  const output = nativeDraws(f.device).at(-1);
  assert.ok(textures(output).some(view => view.texture === source.desc.colorAttachments[0].resolveTarget.texture));
  assert.equal(output.pipeline.multisample.count, 1);
});

test('fullscreen canvas samples are local to the quad and respect explicit targets', async t => {
  const f = fixture(t, {antialias: true}); await f.renderer.init();
  f.renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const material = new T.NodeMaterial(), target = new T.RenderTarget(64, 48, {samples: 4});
  const quad = new T.QuadMesh(material), seen = [];
  t.after(() => { target.dispose(); material.dispose(); });
  let stop = false;
  material.fragmentNode = N.vec4(N.uniform(1).onObjectUpdate(({renderer}) => {
    if (stop) throw new Error('quad stopped');
    seen.push(renderer.currentSamples);
    if (renderer.getRenderTarget() === null) {
      renderer.render(f.scene, f.camera);
      seen.push(renderer.currentSamples);
    }
    return 1;
  }));
  f.material.colorNode.onRenderUpdate(({renderer}) => {
    seen.push(renderer.currentSamples);
    return f.material.colorNode.value;
  });
  f.renderer.setRenderTarget(target);
  quad.render(f.renderer); await drain(f.renderer);
  f.renderer.setRenderTarget(null);
  quad.render(f.renderer); await drain(f.renderer);
  assert.deepEqual(seen, [4, 0, 4, 0]);
  assert.deepEqual(nativeDraws(f.device).map(draw => draw.pipeline.multisample.count), [4, 4, 1]);
  assert.equal(f.renderer.currentSamples, 4);
  stop = true;
  assert.throws(() => quad.render(f.renderer), /quad stopped/);
  assert.equal(f.renderer.currentSamples, 4);
});

test('default antialiased scene passes retain four depth samples and source depth-load shaders', async t => {
  const f = fixture(t, {antialias: true}); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), pipeline = new T.RenderPipeline(f.renderer,
    N.vec4(pass.getTextureNode().rgb.mul(pass.getLinearDepthNode().oneMinus()), 1));
  pipeline.render(); await drain(f.renderer); await f.renderer.waitForGPU();
  const source = commands(f.device).find(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')));
  const depth = source.desc.depthStencilAttachment.view.texture, output = nativeDraws(f.device).at(-1);
  assert.equal(pass.renderTarget.samples, 4); assert.equal(depth.sampleCount, 4);
  assert.equal(source.desc.colorAttachments[0].resolveTarget.texture.sampleCount, 1);
  assert.ok(textures(output).some(view => view.texture === depth && view.aspect === 'depth-only'));
  const layouts = [...output.groups.values()].flatMap(({group}) => group.layout.entries);
  assert.ok(layouts.some(entry => entry.texture?.sampleType === 'depth' && entry.texture.multisampled === true));
  assert.match(shader(output), /texture_depth_multisampled_2d/);
  assert.match(shader(output), /textureLoad\(/); assert.doesNotMatch(shader(output), /textureSampleCompare|textureGather/);
  const entry = f.renderer._targets.capture(pass.renderTarget);
  assert.equal(entry.depthSample, null); assert.equal(entry.depthCopies, 0);
  assert.deepEqual(f.renderer.backend.utils.getTextureSampleData(pass.renderTarget.depthTexture),
    {samples: 4, primarySamples: 4, isMSAA: false});
  assert.deepEqual(f.renderer.backend.utils.getTextureSampleData(pass.renderTarget.texture),
    {samples: 4, primarySamples: 1, isMSAA: true});
});

for (const core of [true, false])
test(`depth texture replacements recompile the source graph when the primary sample count changes (core=${core})`, async t => {
  const f = fixture(t);
  f.device.features = new Set(core ? ['core-features-and-limits'] : []);
  await f.renderer.init();
  const targets = [0, 4].map(samples => new T.RenderTarget(64, 48,
    {samples, depthTexture: new T.DepthTexture(64, 48, T.FloatType)}));
  for (const target of targets) {
    f.renderer.setRenderTarget(target); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  }
  f.renderer.setRenderTarget(null);
  const depth = N.texture(targets[0].depthTexture), material = new T.NodeMaterial();
  material.fragmentNode = N.vec4(depth, depth, depth, 1);
  const quad = new T.QuadMesh(material);
  quad.render(f.renderer); await drain(f.renderer);
  depth.value = targets[1].depthTexture;
  quad.render(f.renderer); await drain(f.renderer);
  const outputs = nativeDraws(f.device).filter(draw => textures(draw).some(view => view.texture.format.startsWith('depth')));
  assert.equal(outputs.length, 2);
  assert.match(shader(outputs[0]), core ? /texture_depth_2d/ : /texture_2d<f32>/);
  assert.match(shader(outputs[1]), core ? /texture_depth_multisampled_2d/ : /texture_multisampled_2d<f32>/);
  for (const [i, output] of outputs.entries()) {
    const entries = [...output.groups.values()].flatMap(({group}) => group.layout.entries);
    const views = entries.filter(e => e.texture).map(e => e.texture);
    assert.deepEqual(views, [{sampleType: core ? 'depth' : 'unfilterable-float', viewDimension: '2d', multisampled: i === 1}]);
  }
  assert.deepEqual(outputs.map(draw => textures(draw).find(view => view.texture.format.startsWith('depth')).texture.sampleCount), [1, 4]);
});

test('multisampled depth refuses filtered operations before child updates or GPU work', async t => {
  const operations = [node => node.compare(.5), node => node.gather(0), node => node.bias(1),
    node => node.grad(N.vec2(1, 0), N.vec2(0, 1)), node => {
      node.value.minFilter = T.LinearFilter; return node.level(0);
    }];
  for (const operation of operations) {
    const f = fixture(t, {antialias: true}); await f.renderer.init(); let updates = 0;
    f.material.colorNode.onRenderUpdate(() => { updates++; return new T.Color(1, 0, 0); });
    const pass = N.pass(f.scene, f.camera, {samples: 4}), depth = pass.getTextureNode('depth');
    depth.value.compareFunction = T.LessEqualCompare;
    const pipeline = new T.RenderPipeline(f.renderer, N.vec4(operation(depth)));
    assert.throws(() => pipeline.render(), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
    assert.equal(updates, 0); assert.equal(f.device.submissions.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  }
});

test('throwing pass capture restores source scene, camera and renderer state', async t => {
  const f = fixture(t); await f.renderer.init();
  const failure = new Error('pass update failed'), target = new T.RenderTarget(32, 24);
  f.renderer.setRenderTarget(target); f.renderer.autoClear = false; f.renderer.autoClearDepth = false;
  f.scene.name = 'original scene'; f.camera.layers.mask = 2;
  const pass = N.pass(f.scene, f.camera); pass.name = 'nested pass'; pass.setLayers(new T.Layers());
  f.material.colorNode.onRenderUpdate(() => { throw failure; });
  const material = new T.NodeMaterial(); material.fragmentNode = pass;
  const quad = new T.QuadMesh(material), lighting = f.renderer.lighting, context = f.renderer.contextNode;
  assert.throws(() => quad.render(f.renderer), error => error === failure);
  assert.equal(f.renderer.getRenderTarget(), target); assert.equal(f.renderer.getMRT(), null);
  assert.equal(f.renderer.autoClear, false); assert.equal(f.renderer.autoClearDepth, false);
  assert.equal(f.renderer.lighting, lighting); assert.equal(f.renderer.contextNode, context);
  assert.equal(f.scene.name, 'original scene'); assert.equal(f.scene.overrideMaterial, null); assert.equal(f.camera.layers.mask, 2);
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.device.submissions.length, 0);
});

for (const antialias of [false, true]) test(`named MRT passes preserve attachment sampling, clears and blend state (${antialias ? 4 : 1} samples)`, async t => {
  const f = fixture(t, {antialias}); await f.renderer.init();
  f.material.transparent = true; f.material.opacity = .5; f.material.premultipliedAlpha = true;
  f.material.mrtNode = N.mrt({normal: N.vec4(.2, .4, .6, 1)});
  const pass = N.pass(f.scene, f.camera), normal = pass.getTextureNode('normal');
  const mrt = N.mrt({normal: N.normalView, output: N.output, unused: N.vec4(100)});
  mrt.setClearColor('normal', new T.Color(.25, .5, .75), .5);
  // An explicit BlendMode has its own alpha convention; it must not inherit
  // the material's premultiplication from the primary attachment.
  mrt.setBlendMode('normal', new T.BlendMode(T.NormalBlending)); pass.setMRT(mrt);
  const pipeline = new T.RenderPipeline(f.renderer, N.vec4(pass.getTextureNode().rgb.add(normal.rgb), 1));
  pipeline.render();
  assert.equal(mrt._uuid, null, 'keying the pass MRT leaves the source UUID lazy');
  assert.equal(f.material.mrtNode._uuid, null, 'keying a material MRT leaves the source UUID lazy');
  mrt.setClearColor('normal', new T.Color(.75, .25, .5), .25);
  f.renderer._nodes.nodeFrame.update(); pipeline.render();
  await drain(f.renderer); await f.renderer.waitForGPU();
  const scenes = commands(f.device).filter(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')));
  assert.equal(scenes.length, 2);
  assert.deepEqual(scenes.map(p => p.desc.colorAttachments[1].clearValue),
    [{r: .25, g: .5, b: .75, a: .5}, {r: .75, g: .25, b: .5, a: .25}]);
  for (const p of scenes) {
    const draw = p.draws.find(draw => shader(draw).includes('pipelineSceneColor'));
    assert.equal(p.desc.colorAttachments.length, 2);
    assert.equal(draw.pipeline.fragment.targets.length, 2);
    assert.equal(draw.pipeline.fragment.targets[0].blend.color.srcFactor, 'one');
    assert.equal(draw.pipeline.fragment.targets[1].blend.color.srcFactor, 'src-alpha');
    for (const attachment of p.desc.colorAttachments) {
      assert.equal(attachment.view.texture.sampleCount, antialias ? 4 : 1);
      if (antialias) assert.equal(attachment.resolveTarget.texture.sampleCount, 1);
    }
  }
  const sampled = textures(nativeDraws(f.device).at(-1)).map(view => view.texture);
  for (const attachment of scenes.at(-1).desc.colorAttachments)
    assert.ok(sampled.includes((attachment.resolveTarget ?? attachment.view).texture));
  assert.equal(f.renderer.getMRT(), null); assert.equal(f.renderer.getRenderTarget(), null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('MRT auxiliary constant factors preserve source pass state across materials', async t => {
  const f = fixture(t); await f.renderer.init();
  const second = f.mesh.clone(); second.material = f.material.clone();
  second.material.colorNode = N.uniform(new T.Color(.5, .25, .125)).setName('secondMRTColor');
  second.renderOrder = 1; f.scene.add(second);
  f.material.blending = T.CustomBlending; f.material.blendColor.setRGB(.25, .5, .75); f.material.blendAlpha = .5;
  second.material.blendColor.setRGB(.75, .25, .5); second.material.blendAlpha = .25;
  const auxiliary = new T.BlendMode(T.CustomBlending);
  auxiliary.blendSrc = T.ConstantColorFactor; auxiliary.blendDst = T.OneMinusConstantColorFactor;
  auxiliary.blendSrcAlpha = T.ConstantAlphaFactor; auxiliary.blendDstAlpha = T.OneMinusConstantAlphaFactor;
  const pass = N.pass(f.scene, f.camera), normal = pass.getTextureNode('normal');
  pass.setMRT(N.mrt({output: N.output, normal: N.normalView}).setBlendMode('normal', auxiliary));
  const pipeline = new T.RenderPipeline(f.renderer, N.vec4(pass.getTextureNode().rgb.add(normal.rgb), 1));
  pipeline.render(); await drain(f.renderer);
  const draws = nativeDraws(f.device).filter(draw => draw.pipeline.fragment.targets.length === 2);
  assert.equal(draws.length, 2);
  assert.deepEqual(draws.map(draw => draw.blendConstant), [[.25, .5, .75, .5], [.25, .5, .75, .5]]);
  assert.equal(draws[1].pipeline.fragment.targets[1].blend.color.srcFactor, 'constant');
});

test('deferred MRT capture retains its target and output context after public state restoration', async t => {
  const f = fixture(t), target = new T.RenderTarget(64, 48, {count: 2, type: T.HalfFloatType});
  target.textures[0].name = 'output'; target.textures[1].name = 'normal';
  const mrt = N.mrt({output: N.output, normal: N.normalView});
  f.renderer.setRenderTarget(target); f.renderer.setMRT(mrt);
  const accepted = f.renderer.renderAsync(f.scene, f.camera);
  await f.renderer.init();
  f.renderer.setRenderTarget(null); f.renderer.setMRT(null);
  await accepted; await f.renderer.waitForGPU();
  const draw = nativeDraws(f.device).find(draw => shader(draw).includes('pipelineSceneColor'));
  assert.equal(draw.pipeline.fragment.targets.length, 2); assert.match(shader(draw), /output\.m1/);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.getMRT(), null);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const samples of [0, 4]) test(`native color history retains alternating images, shared MRT outputs and ${samples || 1} samples`, async t => {
  const f = fixture(t); await f.renderer.init(); let updates = 0, builds = 0;
  const color = f.material.colorNode;
  color.onRenderUpdate(() => { updates++; return new T.Color(updates / 4, .5, .2); });
  f.material.colorNode = N.Fn(() => { builds++; return color; })();
  const pass = N.pass(f.scene, f.camera, {samples});
  const current = pass.getTextureNode(), previous = pass.getPreviousTextureNode(), auxiliary = pass.getTextureNode('auxiliary');
  pass.setMRT(N.mrt({output: N.output, auxiliary: N.vec4(N.normalView.mul(.5).add(.5), 1)}));
  const pipeline = new T.RenderPipeline(f.renderer,
    N.vec4(current.rgb.mul(.5).add(previous.rgb.mul(.25)).add(auxiliary.rgb.mul(.25)), 1));
  const sourceImages = [];
  for (let frame = 0; frame < 3; frame++) {
    if (frame) f.renderer._nodes.nodeFrame.update();
    pipeline.render(); sourceImages.push([current.value, previous.value]);
  }
  await drain(f.renderer); await f.renderer.waitForGPU();
  assert.equal(updates, 3);
  assert.equal(builds, 1, 'attachment swaps do not repeat authored graph construction');
  assert.equal(sourceImages[0][0], sourceImages[1][1]); assert.equal(sourceImages[0][0], sourceImages[2][0]);
  const scenes = commands(f.device).filter(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')));
  assert.equal(scenes.length, 3);
  const colors = scenes.map(p => p.desc.colorAttachments.map(a => (a.resolveTarget ?? a.view).texture));
  const writes = scenes.map(p => p.desc.colorAttachments[0].view.texture);
  assert.notEqual(colors[0][0], colors[1][0]); assert.equal(colors[0][0], colors[2][0]);
  assert.equal(colors[0][1], colors[1][1]); assert.equal(colors[0][1], colors[2][1]);
  assert.notEqual(writes[0], writes[1]); assert.equal(writes[0], writes[2]);
  assert.equal(writes[0].sampleCount, samples || 1);
  assert.equal(scenes[0].desc.depthStencilAttachment.view.texture, scenes[2].desc.depthStencilAttachment.view.texture);
  const consumers = nativeDraws(f.device).filter(draw => !shader(draw).includes('pipelineSceneColor'));
  assert.equal(consumers.length, 3);
  for (let i = 0; i < 3; i++) {
    const inputs = textures(consumers[i]).map(view => view.texture);
    assert.ok(inputs.includes(colors[i][0])); assert.ok(inputs.includes(colors[i][1]));
    assert.ok(inputs.includes(colors[(i + 1) % 2][0]), 'each consumer reads the other persistent image');
  }
  const count = f.device.textures.length;
  pipeline.render(); await drain(f.renderer);
  assert.equal(updates, 3, 'repeated consumers in one source frame do not advance history');
  assert.equal(commands(f.device).filter(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor'))).length, 3);
  assert.ok(f.device.textures.slice(count).every(texture => texture.format.startsWith('bgra')),
    'only canvas images are acquired again; offscreen history residency stays bounded');
  assert.equal(f.renderer._nodeCaptureBytes, 0); assert.equal(f.renderer.getRenderTarget(), null);
});

test('late source color history retains the already rendered current image', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), pipeline = new T.RenderPipeline(f.renderer, pass);
  pipeline.render(); await drain(f.renderer);
  const first = commands(f.device).find(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')))
    .desc.colorAttachments[0].view.texture;
  const previous = pass.getPreviousTextureNode();
  pipeline.outputNode = N.vec4(pass.getTextureNode().rgb.mul(.5).add(previous.rgb.mul(.5)), 1); pipeline.needsUpdate = true;
  f.renderer._nodes.nodeFrame.update(); pipeline.render(); await drain(f.renderer);
  assert.ok(textures(nativeDraws(f.device).at(-1)).some(view => view.texture === first),
    'previous frame is the pre-history allocation');
  assert.notEqual(commands(f.device).filter(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')))
    .at(-1).desc.colorAttachments[0].view.texture, first);
  assert.equal(first.destroyed, undefined); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

for (const antialias of [false, true]) test(`native scene color accumulates from its own previous frame with ${antialias ? 4 : 1} inherited samples`, async t => {
  const f = fixture(t, {antialias}); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), previous = pass.getPreviousTextureNode();
  f.material.fragmentNode = N.vec4(previous.rgb.mul(.75).add(f.material.colorNode.mul(.25)), 1);
  const pipeline = new T.RenderPipeline(f.renderer, pass);
  for (let frame = 0; frame < 3; frame++) {
    if (frame) f.renderer._nodes.nodeFrame.update();
    f.material.colorNode.value.setRGB(frame / 3, .2, .8); pipeline.render();
  }
  await drain(f.renderer); await f.renderer.waitForGPU();
  assert.equal(pass.renderTarget.samples, antialias ? 4 : 0, 'PassNode.setup inherits constructor samples without explicit pass options');
  const scenes = commands(f.device).filter(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')));
  assert.equal(scenes.length, 3, 'the source FRAME marker prevents recursive pass updates');
  for (let i = 0; i < scenes.length; i++) {
    const draw = scenes[i].draws.find(draw => shader(draw).includes('pipelineSceneColor'));
    const attachment = scenes[i].desc.colorAttachments[0];
    const destination = (attachment.resolveTarget ?? attachment.view).texture;
    const inputs = textures(draw).map(view => view.texture);
    assert.equal(inputs.includes(destination), false);
    assert.equal(inputs.includes(attachment.view.texture), false);
    assert.equal(attachment.view.texture.sampleCount, antialias ? 4 : 1);
    if (i) {
      const previous = scenes[i - 1].desc.colorAttachments[0];
      assert.ok(inputs.includes((previous.resolveTarget ?? previous.view).texture));
    }
  }
  assert.equal(f.renderer.info.f3d.offscreenRenders, 3); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued color history captures survive automatic resize with their accepted image extents', async t => {
  const f = fixture(t); await f.renderer.init();
  const target = new T.RenderTarget(64, 48, {type: T.HalfFloatType}); f.renderer.setRenderTarget(target);
  const pass = N.pass(f.scene, f.camera), previous = pass.getPreviousTextureNode();
  const pipeline = new T.RenderPipeline(f.renderer, N.vec4(pass.getTextureNode().rgb.add(previous.rgb), 1));
  pipeline.render();
  f.renderer.setSize(40, 24, false); pass.setResolutionScale(.5);
  f.renderer._nodes.nodeFrame.update(); pipeline.render();
  await drain(f.renderer); await f.renderer.waitForGPU();
  const consumers = nativeDraws(f.device).filter(draw => !shader(draw).includes('pipelineSceneColor'));
  assert.equal(consumers.length, 2);
  assert.deepEqual(textures(consumers[0]).map(view => [view.texture.width, view.texture.height]), [[64, 48], [64, 48]]);
  assert.deepEqual(textures(consumers[1]).map(view => [view.texture.width, view.texture.height]), [[20, 12], [20, 12]]);
  assert.equal(f.renderer.getRenderTarget(), target); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('MRT default primary clears capture scene backgrounds while explicit output clears remain authoritative', async t => {
  const f = fixture(t); await f.renderer.init();
  const pass = N.pass(f.scene, f.camera), auxiliary = pass.getTextureNode('auxiliary');
  const mrt = N.mrt({output: N.output, auxiliary: N.vec4(.2, .4, .6, 1)}); pass.setMRT(mrt);
  const pipeline = new T.RenderPipeline(f.renderer, N.vec4(pass.getTextureNode().rgb.add(auxiliary.rgb), 1));
  f.scene.background = new T.Color(.7, .2, .1); pipeline.render();
  f.scene.background.setRGB(.1, .3, .8); f.renderer._nodes.nodeFrame.update(); pipeline.render();
  mrt.setClearColor('output', new T.Color(.3, .6, .2), .4);
  f.scene.background.setRGB(.9, .9, .9); f.renderer._nodes.nodeFrame.update(); pipeline.render();
  await drain(f.renderer);
  const scenes = commands(f.device).filter(p => p.draws?.some(draw => shader(draw).includes('pipelineSceneColor')));
  assert.deepEqual(scenes.map(p => p.desc.colorAttachments[0].clearValue),
    [{r: .7, g: .2, b: .1, a: 1}, {r: .1, g: .3, b: .8, a: 1}, {r: .3, g: .6, b: .2, a: .4}]);
  for (const p of scenes) assert.deepEqual(p.desc.colorAttachments[1].clearValue, {r: 0, g: 0, b: 0, a: 1});
});

test('incomplete or depth history and custom pass contexts fail before child updates', async t => {
  for (const configure of [pass => pass.getPreviousTexture('output'), pass => pass.getPreviousTextureNode('depth'),
    pass => { pass.contextNode = N.context({getUV: () => N.uv()}); }]) {
    const f = fixture(t); await f.renderer.init(); let updates = 0;
    f.material.colorNode.onRenderUpdate(() => { updates++; return new T.Color(1, 0, 0); });
    const pass = N.pass(f.scene, f.camera); configure(pass);
    const pipeline = new T.RenderPipeline(f.renderer, pass);
    assert.throws(() => pipeline.render(), {code: 'THREE_NODE_PROGRAM_PASS'});
    assert.equal(updates, 0); assert.equal(f.device.submissions.length, 0); assert.equal(f.renderer._nodeCaptureBytes, 0);
  }
});
