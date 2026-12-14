/** Floating-point WebGL-authored output, executed by the native program owner.
 * Recorded command/data boundaries complement the real browser pixel oracle. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.module.js';
import {WebGLOutput} from '../../upstream/three.js/src/renderers/webgl/WebGLOutput.js';
import {RenderPass} from '../../upstream/three.js/examples/jsm/postprocessing/RenderPass.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {createThreeWebGLOutput} from './three_webgl_output.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function fixture(t, parameters = {}, classOptions = {}) {
  const device = geometryDevice(), textures = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.features = new Set(['float32-filterable']);
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, depthOrArrayLayers: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      createView(view = {}) { return {texture: this, ...view}; }, destroy() { this.destroyed = true; }};
    textures.push(texture); return texture;
  };
  device.createSampler = descriptor => descriptor; device.queue.writeTexture = () => {};
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => ({...encode(), copyTextureToTexture() {}});
  let configuration;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return Object.assign(device.createTexture({size: [canvas.width, canvas.height],
      format: configuration.format, usage: configuration.usage}), {swapchain: true}); },
  })};
  const Renderer = createWebGLRendererClass(T, classOptions);
  const renderer = new Renderer({canvas, device, outputBufferType: T.HalfFloatType, ...parameters});
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(45, 32 / 24, .1, 30);
  const material = new T.MeshBasicMaterial({color: new T.Color(2, .5, .125)});
  const mesh = new T.Mesh(new T.PlaneGeometry(2, 2), material); mesh.position.z = -3; scene.add(mesh);
  renderer.toneMapping = T.ReinhardToneMapping;
  t.after(() => { renderer.dispose(); mesh.geometry.dispose(); material.dispose(); });
  return {device, textures, renderer, scene, camera, material, mesh};
}
const sceneDraw = draw => draw.pipeline.vertex.entryPoint !== 'vs';
const draws = f => f.device.snapshots.flat().filter(sceneDraw);
const passes = f => f.device.passes.filter(pass => pass.draws.some(sceneDraw));
const uniforms = draw => [...draw.groups.values()].flatMap(({group, offsets}) => group.layout.entries
  .filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding).flatMap((entry, index) => {
    const binding = group.entries.find(value => value.binding === entry.binding).resource;
    const bytes = draw.contents.get(binding.buffer), offset = (binding.offset ?? 0) + (offsets[index] ?? 0);
    return [...new Float32Array(bytes.buffer, bytes.byteOffset + offset, binding.size / 4)];
  }));
function effect(t, renderer) {
  const geometry = new T.PlaneGeometry(2, 2);
  const material = new T.ShaderMaterial({uniforms: {tDiffuse: {value: null}, gain: {value: .25}},
    vertexShader: 'varying vec2 vUv; void main(){vUv=uv;gl_Position=vec4(position,1.0);}',
    fragmentShader: 'uniform sampler2D tDiffuse; uniform float gain; varying vec2 vUv; void main(){gl_FragColor=texture2D(tDiffuse,vUv)*gain;}',
    depthTest: false, depthWrite: false});
  const mesh = new T.Mesh(geometry, material), camera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const sizes = [], calls = [];
  const pass = {enabled: true, needsSwap: true, material,
    setSize(width, height) { sizes.push([width, height]); },
    render(r, write, read, delta) {
      assert.equal(r, renderer); calls.push({write, read, delta});
      material.uniforms.tDiffuse.value = read.texture;
      r.setRenderTarget(write); r.render(mesh, camera);
    },
  };
  t.after(() => { geometry.dispose(); material.dispose(); });
  return {pass, material, calls, sizes};
}

for (const [type, format] of [[T.HalfFloatType, 'rgba16float'], [T.FloatType, 'rgba32float']])
test(`WebGL output type ${type} renders a linear scene followed by the source tone shader`, async t => {
  const f = fixture(t, {outputBufferType: type});
  f.renderer.toneMappingExposure = .625;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 2);
  assert.equal(passes(f)[0].desc.colorAttachments[0].view.texture.format, format);
  assert.equal(passes(f)[1].desc.colorAttachments[0].view.texture.format, 'bgra8unorm');
  assert.match(draws(f)[1].pipeline.fragment.module.code, /ReinhardToneMapping/);
  assert.ok(uniforms(draws(f)[1]).includes(.625), 'output shader receives the accepted exposure');
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.toneMapping, T.ReinhardToneMapping);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 1); assert.equal(f.renderer.info.f3d.presentedRenders, 1);
});

test('tone-disabled empty effect chains and explicit targets bypass output composition', async t => {
  const f = fixture(t); f.renderer.toneMapping = T.NoToneMapping;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 1); assert.equal(passes(f)[0].desc.colorAttachments[0].view.texture.swapchain, true);
  const target = new T.WebGLRenderTarget(12, 9); t.after(() => target.dispose());
  f.renderer.toneMapping = T.ACESFilmicToneMapping; f.renderer.setRenderTarget(target);
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 2); assert.equal(passes(f)[1].desc.colorAttachments[0].view.texture.width, 12);
  assert.equal(f.renderer.getRenderTarget(), target);
});

test('queued effect uniforms, disabled effects, output transforms and resize retain their accepted images', async t => {
  const f = fixture(t), e = effect(t, f.renderer);
  f.renderer.setEffects([e.pass]); f.renderer.toneMappingExposure = .625;
  f.renderer.render(f.scene, f.camera);
  e.material.uniforms.gain.value = .875; f.renderer.toneMappingExposure = 1.375;
  f.renderer.toneMapping = T.ACESFilmicToneMapping; f.renderer.setSize(20, 16, false);
  f.renderer.render(f.scene, f.camera);
  e.pass.enabled = false; f.renderer.toneMapping = T.LinearToneMapping;
  f.renderer.render(f.scene, f.camera);
  e.material.uniforms.gain.value = .125; f.renderer.toneMappingExposure = 3;
  await f.renderer.waitForGPU();
  assert.equal(draws(f).length, 8); assert.equal(e.calls.length, 2);
  assert.deepEqual(e.sizes, [[32, 24], [20, 16]]);
  assert.equal(e.calls[0].delta, undefined);
  assert.deepEqual(passes(f).map(pass => pass.desc.colorAttachments[0].view.texture.width), [32, 32, 32, 20, 20, 20, 20, 20]);
  assert.ok(uniforms(draws(f)[1]).includes(.25)); assert.ok(uniforms(draws(f)[4]).includes(.875));
  assert.ok(uniforms(draws(f)[2]).includes(.625)); assert.ok(uniforms(draws(f)[5]).includes(1.375));
  assert.match(draws(f)[2].pipeline.fragment.module.code, /ReinhardToneMapping/);
  assert.match(draws(f)[5].pipeline.fragment.module.code, /ACESFilmicToneMapping/);
  assert.match(draws(f)[7].pipeline.fragment.module.code, /LinearToneMapping/);
  assert.equal(f.renderer.toneMappingExposure, 3); assert.equal(f.renderer.getRenderTarget(), null);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('a first RenderPass draws the scene once, including needsSwap:false and disabled behavior', async t => {
  const f = fixture(t), e = effect(t, f.renderer), calls = [];
  const renderPass = {isRenderPass: true, enabled: true, needsSwap: false,
    render(renderer, write, read, delta) {
      calls.push({write, read, delta}); renderer.setRenderTarget(read); renderer.render(f.scene, f.camera);
    }};
  f.renderer.setEffects([renderPass, e.pass]); await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 3); assert.equal(calls.length, 1);
  assert.equal(calls[0].read, e.calls[0].read); assert.equal(calls[0].delta, undefined);
  assert.equal(f.renderer.info.f3d.offscreenRenders, 2);
  renderPass.enabled = false; await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 5, 'disabled first RenderPass still suppresses the outer scene, as in the source');
});

for (const enabled of [true, false])
test(`leading RenderPass enabled=${enabled} consumes the outer shadow update before composing`, async t => {
  const f = fixture(t), {renderer, scene, camera} = f, e = effect(t, renderer);
  const light = new T.DirectionalLight(); light.position.set(0, 0, 4); light.castShadow = true;
  light.shadow.mapSize.set(16, 16); light.shadow.autoUpdate = false; light.shadow.needsUpdate = true;
  scene.add(light, light.target); f.mesh.castShadow = true;
  // The outer scene projects casters but never compiles a color shader or
  // acquires a canvas attachment. The nested RenderPass owns a different scene.
  const skipped = new T.ShaderMaterial({fragmentShader: 'invalid skipped color shader'});
  f.mesh.material = skipped;
  const inner = new T.Scene(); inner.add(new T.Mesh(f.mesh.geometry, f.material));
  const renderPass = new RenderPass(inner, camera); renderPass.enabled = enabled;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.BasicShadowMap;
  renderer.shadowMap.autoUpdate = false; renderer.shadowMap.needsUpdate = true;
  renderer.setEffects([renderPass, e.pass]);
  renderer.render(scene, camera);
  assert.equal(renderer.shadowMap.needsUpdate, false); assert.equal(light.shadow.needsUpdate, false);
  f.mesh.position.x = 99;
  await renderer.waitForGPU();
  assert.ok(light.shadow.map); const original = light.shadow.map;
  renderer.render(scene, camera); await renderer.waitForGPU();
  const commands = f.device.snapshots.flat().filter(sceneDraw);
  assert.equal(commands.filter(draw => draw.pipeline.fragment.targets.length === 0).length, 1);
  assert.equal(commands[0].pipeline.fragment.targets.length, 0);
  assert.equal(commands.filter(draw => draw.pipeline.fragment.targets.length > 0).length, enabled ? 6 : 4);
  assert.equal(light.shadow.map, original); assert.equal(renderer.info.f3d.presentedRenders, 2);
  assert.equal(renderer._materialCaptureValues, 0);
  t.after(() => { skipped.dispose(); light.shadow.dispose(); renderPass.dispose(); });
});

test('a rejected HDR shadow capture restores the output state before another frame', async t => {
  const f = fixture(t), renderPass = new RenderPass(f.scene, f.camera);
  f.renderer.setEffects([renderPass]); f.renderer.shadowMap.enabled = true;
  f.mesh.castShadow = true; f.mesh.customDepthMaterial = new T.MeshDepthMaterial();
  assert.throws(() => f.renderer.render(f.scene, f.camera), /Captured pass shadows/);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.toneMapping, T.ReinhardToneMapping);
  f.mesh.customDepthMaterial.dispose(); f.mesh.customDepthMaterial = undefined;
  await f.renderer.renderAsync(f.scene, f.camera); assert.equal(f.renderer.info.f3d.presentedRenders, 1);
  renderPass.dispose();
});

test('resizing an effect preserves its own intermediate targets until accepted reads finish', async t => {
  const f = fixture(t), e = effect(t, f.renderer);
  const intermediate = new T.WebGLRenderTarget(32, 24, {type: T.HalfFloatType});
  t.after(() => intermediate.dispose());
  const render = e.pass.render;
  e.pass.intermediate = intermediate;
  e.pass.setSize = (width, height) => intermediate.setSize(width, height);
  e.pass.render = function(renderer, write, read, delta) {
    render.call(this, renderer, intermediate, read, delta);
    render.call(this, renderer, write, intermediate, delta);
  };
  f.renderer.setEffects([e.pass]); f.renderer.render(f.scene, f.camera);
  f.renderer.setSize(20, 16, false); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.equal(draws(f).length, 8);
  assert.deepEqual(passes(f).map(pass => pass.desc.colorAttachments[0].view.texture.width), [32, 32, 32, 32, 20, 20, 20, 20]);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('background-only HDR output keeps signed floating-point color and source state', async t => {
  const f = fixture(t); f.scene.remove(f.mesh); f.scene.background = new T.Color(-.25, .5, 2);
  await f.renderer.renderAsync(f.scene, f.camera);
  const scenePass = f.device.passes.find(pass => pass.desc.colorAttachments[0]?.view.texture.format === 'rgba16float');
  assert.deepEqual(scenePass.desc.colorAttachments[0].clearValue, {r: -.25, g: .5, b: 2, a: 1});
  assert.equal(draws(f).length, 1); assert.equal(f.renderer.getRenderTarget(), null);
});

test('a model arriving after an empty HDR frame first appears in the next accepted frame', async t => {
  const f = fixture(t);
  f.scene.remove(f.mesh);
  f.scene.background = new T.Color(.125, .25, .5);
  f.renderer.render(f.scene, f.camera);
  f.scene.add(f.mesh);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(passes(f).map(pass => pass.desc.colorAttachments[0].view.texture.format),
    ['bgra8unorm', 'rgba16float', 'bgra8unorm']);
  assert.equal(f.renderer.info.f3d.presentedRenders, 2);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('multisampled HDR scene storage resolves before single-sampled effect buffers', async t => {
  const f = fixture(t, {antialias: true}), e = effect(t, f.renderer);
  f.renderer.toneMapping = T.NoToneMapping; f.renderer.setEffects([e.pass]);
  await f.renderer.renderAsync(f.scene, f.camera);
  const [scene, effectPass] = passes(f);
  assert.equal(scene.desc.colorAttachments[0].view.texture.sampleCount, 4);
  assert.equal(scene.desc.colorAttachments[0].resolveTarget.texture.sampleCount, 1);
  assert.equal(effectPass.desc.colorAttachments[0].view.texture.sampleCount, 1);
  assert.equal(e.calls[0].read.samples, 4); assert.equal(e.calls[0].write.samples, 0);
  assert.equal(e.calls[0].read.resolveDepthBuffer, false); assert.equal(e.calls[0].read.resolveStencilBuffer, false);
  const owned = f.textures.filter(texture => !texture.swapchain);
  f.renderer.dispose(); await f.renderer._disposePromise;
  assert.ok(owned.length > 0 && owned.every(texture => texture.destroyed));
});

test('setEffects retains source byte-output errors, OutputPass warnings and removal', async t => {
  const byte = fixture(t, {outputBufferType: T.UnsignedByteType}), f = fixture(t), e = effect(t, f.renderer);
  const events = [], previous = T.getConsoleFunction();
  T.setConsoleFunction((level, message) => events.push([level, message]));
  try {
    byte.renderer.setEffects([e.pass]);
    e.pass.isOutputPass = true; f.renderer.setEffects([e.pass, e.pass]);
  } finally { T.setConsoleFunction(previous); }
  assert.equal(events.length, 2);
  assert.equal(events[0][0], 'error'); assert.match(events[0][1], /requires outputBufferType set to HalfFloatType or FloatType/);
  assert.equal(events[1][0], 'warn'); assert.match(events[1][1], /OutputPass is not needed/);
  f.renderer.setEffects(null); f.renderer.toneMapping = T.NoToneMapping;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 1); assert.equal(e.calls.length, 0);
});

test('a shader hook installed after HDR acceptance fails before any accepted draw submits', async t => {
  const f = fixture(t); f.renderer.render(f.scene, f.camera);
  f.material.onBeforeCompile = () => assert.fail('must not reorder a late callback after effects');
  await assert.rejects(f.renderer.waitForGPU(), /gained callbacks before preparation/);
  assert.equal(draws(f).length, 0); assert.equal(f.renderer._materialCaptureValues, 0);
});

for (const hook of ['scene', 'object', 'material', 'compile'])
test(`HDR rejects ${hook} hooks before output selection or effect callbacks change`, async t => {
  const f = fixture(t), e = effect(t, f.renderer); f.renderer.setEffects([e.pass]);
  let called = 0;
  if (hook === 'scene') f.scene.onBeforeRender = () => called++;
  if (hook === 'object') f.mesh.onAfterRender = () => called++;
  if (hook === 'material') f.material.onBeforeRender = () => called++;
  if (hook === 'compile') f.material.onBeforeCompile = () => called++;
  assert.throws(() => f.renderer.render(f.scene, f.camera), /HDR output requires ordinary callback-free/);
  assert.equal(called, 0); assert.equal(e.calls.length, 0); assert.equal(f.renderer._pending.length, 0);
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(f.renderer.toneMapping, T.ReinhardToneMapping);
});

test('output owner follows pinned pass order, swapping, resizing and final shader selection', () => {
  function record(create) {
    const events = [], ids = new Map();
    const id = target => { if (!ids.has(target)) ids.set(target, ids.size); return ids.get(target); };
    const renderer = {toneMapping: T.ReinhardToneMapping, outputColorSpace: T.SRGBColorSpace,
      setRenderTarget(target) { events.push(['target', target === null ? null : id(target)]); },
      render(mesh) { events.push(['output', id(mesh.material.uniforms.tDiffuse.value.renderTarget),
        mesh.material.defines, mesh.material.fragmentShader.replace(/\s+/g, '')]); },
    };
    const output = create();
    const effect = (name, flags = {}) => ({...flags, setSize(w, h) { events.push(['size', name, w, h]); },
      render(r, write, read, dt) { events.push(['effect', name, id(write), id(read), dt, r.toneMapping]); }});
    output.setEffects([effect('first', {needsSwap: false}), effect('disabled', {enabled: false}), effect('last')]);
    output.setSize(18, 12); assert.equal(output.begin(renderer, null), true); output.end(renderer);
    assert.equal(output.isCompositing(), false); output.dispose();
    return events;
  }
  const source = record(() => new WebGLOutput(T.HalfFloatType, 32, 24, false, true, false));
  const candidate = record(() => createThreeWebGLOutput(T, {type: T.HalfFloatType, width: 32, height: 24,
    antialias: false, depth: true, stencil: false, resize: (target, w, h) => target.setSize(w, h)}));
  assert.deepEqual(candidate, source);
});

test('undefined scene.background, scene.fog, and scene.environment normalize to null', async t => {
  const f = fixture(t);
  f.renderer.toneMapping = T.NoToneMapping;
  f.scene.background = undefined;
  f.scene.fog = undefined;
  f.scene.environment = undefined;
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 1);
});

test('WebGLRenderer default geometry capacity follows maxBindings (>256 distinct geometries) and respects explicit scene.maxGeometries', async t => {
  const f = fixture(t);
  f.renderer.toneMapping = T.NoToneMapping;
  const mat = new T.MeshBasicMaterial({color: 0xffffff});
  for (let i = 0; i < 270; i++) f.scene.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), mat));
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(draws(f).length, 271);

  const limited = fixture(t, {}, {scene: {maxGeometries: 2}});
  limited.renderer.toneMapping = T.NoToneMapping;
  for (let i = 0; i < 3; i++) limited.scene.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), mat));
  await assert.rejects(() => limited.renderer.renderAsync(limited.scene, limited.camera), {code: 'THREE_SCENE_LIMIT'});
});

test('lit triangle meshes without a normal attribute implicitly use flat shading even when sharing a material with normal-bearing meshes', async t => {
  const f = fixture(t);
  f.renderer.toneMapping = T.NoToneMapping;
  f.scene.remove(f.mesh);
  const light = new T.DirectionalLight(0xffffff, 1);
  light.position.set(1, 2, 3);
  f.scene.add(light);
  const sharedMat = new T.MeshPhongMaterial({color: 0xccaa88});
  const noNormGeom = new T.BoxGeometry(1, 1, 1);
  noNormGeom.deleteAttribute('normal');
  const normGeom = new T.BoxGeometry(1, 1, 1);
  const meshNoNorm = new T.Mesh(noNormGeom, sharedMat);
  meshNoNorm.position.set(-1, 0, -4);
  const meshWithNorm = new T.Mesh(normGeom, sharedMat);
  meshWithNorm.position.set(1, 0, -4);
  f.scene.add(meshNoNorm, meshWithNorm);
  t.after(() => { sharedMat.dispose(); noNormGeom.dispose(); normGeom.dispose(); });
  await f.renderer.renderAsync(f.scene, f.camera);
  const rendered = draws(f);
  assert.equal(rendered.length, 2);
  const pipelines = new Set(rendered.map(d => d.pipeline));
  assert.equal(pipelines.size, 2, 'normal-less and normal-bearing meshes sharing one lit material select distinct flat vs smooth pipelines');
});
