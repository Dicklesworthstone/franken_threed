/** Actual pinned source passes, production facade, compiler and shadow owner.
 * The recording device checks accepted depth/color commands and uploaded bytes;
 * these assertions make no rasterization or performance claim. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import * as T from '../../upstream/three.js/build/three.module.js';
import {WebGLShadowMap} from '../../upstream/three.js/src/renderers/webgl/WebGLShadowMap.js';
import {WebGLState} from '../../upstream/three.js/src/renderers/webgl/WebGLState.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {createThreeProgramSupport} from './three_program.mjs';
import {transformThreePostProcessing} from './postprocessing_contracts.mjs';
import {renderThreePassScene} from './three_pass_state.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const passURLs = new Map();
async function pinnedPass(name, exported = name) {
  const url = new URL(`../../upstream/three.js/examples/jsm/postprocessing/${name}.js`, import.meta.url);
  const source = await readFile(url, 'utf8');
  const code = transformThreePostProcessing(source, {name: `${name}.js`, transform: true,
    sourceHash: 'sha256:' + createHash('sha256').update(source).digest('hex')});
  const resolved = code.replace(/from '([^']+)'/g, (_, specifier) => `from ${JSON.stringify(specifier === 'three'
    ? new URL('../../upstream/three.js/build/three.module.js', import.meta.url).href
    : passURLs.get(new URL(specifier, url).href) ?? new URL(specifier, url).href)}`);
  const moduleURL = 'data:text/javascript;base64,' + Buffer.from(resolved).toString('base64');
  passURLs.set(url.href, moduleURL); return (await import(moduleURL))[exported];
}
const SSAARenderPass = await pinnedPass('SSAARenderPass');
const TAARenderPass = await pinnedPass('TAARenderPass');
const MaskPass = await pinnedPass('MaskPass');
const ClearMaskPass = await pinnedPass('MaskPass', 'ClearMaskPass');

function maskedSequence(renderer, scene, camera, write, read) {
  new MaskPass(scene, camera).render(renderer, write, read);
  renderThreePassScene(renderer, scene, camera);
  new ClearMaskPass().render(renderer);
  renderThreePassScene(renderer, scene, camera);
}

function sourceMaskedShadows(f) {
  // Execute the pinned state machine and ShadowMap, with only the framebuffer
  // and renderBufferDirect seams recorded. The mask passes are the same verified
  // source modules that the production facade executes below.
  const light = f.light.clone(), mesh = f.mesh.clone(), scene = new T.Scene();
  scene.add(light, mesh); if (light.target) scene.add(light.target);
  scene.updateMatrixWorld(); f.camera.updateMatrixWorld();
  const values = {color: true, depth: true, depthTest: true, stencilTest: false}, constants = new Map();
  const gl = new Proxy({
    ALWAYS: T.AlwaysStencilFunc, EQUAL: T.EqualStencilFunc, REPLACE: T.ReplaceStencilOp, KEEP: T.KeepStencilOp,
    colorMask(value) { values.color = value; }, depthMask(value) { values.depth = value; },
    stencilFunc(func, ref) { values.stencilFunc = func; values.stencilRef = ref; },
    enable(cap) { if (cap === gl.STENCIL_TEST) values.stencilTest = true; if (cap === gl.DEPTH_TEST) values.depthTest = true; },
    disable(cap) { if (cap === gl.STENCIL_TEST) values.stencilTest = false; if (cap === gl.DEPTH_TEST) values.depthTest = false; },
    createTexture: () => ({}),
    getParameter(name) { return name === gl.VERSION ? 'WebGL 2.0' : name === gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS ? 16 : [0, 0, 32, 32]; },
  }, {get(object, key) {
    if (key in object) return object[key];
    if (/^[A-Z_0-9]+$/.test(key)) { if (!constants.has(key)) constants.set(key, 0x10000 + constants.size); return constants.get(key); }
    return () => {};
  }});
  const state = WebGLState(gl, {get: () => null}), passes = [], main = [];
  let target = null, shadowPass = null, inShadows = false;
  const renderer = {
    state, getContext: () => gl, properties: {get: () => ({})},
    getRenderTarget: () => target, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0,
    setRenderTarget(value) { target = value; },
    clear() {
      // WebGLRenderer.clear requests both write masks before gl.clear. The
      // unchanged WebGLState decides whether the source locks admit them.
      state.buffers.depth.setMask(true); state.buffers.stencil.setMask(0xffffffff);
      if (inShadows) { shadowPass = {colorClear: values.color, depthClear: values.depth, draws: []}; passes.push(shadowPass); }
    },
    renderBufferDirect(_camera, _scene, _geometry, material) {
      state.setMaterial(material, false);
      const blur = material.isShaderMaterial === true;
      shadowPass.blur = blur;
      shadowPass.draws.push({depthWrite: values.depth && values.depthTest,
        ...(blur ? {colorWrite: values.color} : {}), stencil: false});
      assert.equal(target.stencilBuffer, false, 'source shadow targets have no stencil attachment');
    },
    render(root, camera) {
      inShadows = true; shadows.render([light], root, camera); inShadows = false;
      state.setMaterial(mesh.material, false);
      main.push({colorWrite: values.color, depthWrite: values.depth && values.depthTest,
        stencil: values.stencilTest ? {compare: values.stencilFunc === gl.EQUAL ? 'equal' : 'always', reference: values.stencilRef} : null});
      state.buffers.depth.setTest(true); state.buffers.depth.setMask(true); state.buffers.color.setMask(true);
    },
  };
  const shadows = new WebGLShadowMap(renderer, {update: object => object.geometry}, {maxTextureSize: 8192});
  shadows.enabled = true; shadows.type = f.renderer.shadowMap.type;
  maskedSequence(renderer, scene, f.camera, f.write, f.read);
  light.shadow.dispose();
  return {passes: passes.map(({colorClear, blur, ...pass}) => ({...pass, ...(blur ? {colorClear} : {})})), main};
}

for (const [Light, type] of [[T.DirectionalLight, T.PCFShadowMap], [T.DirectionalLight, T.BasicShadowMap],
  [T.DirectionalLight, T.VSMShadowMap], [T.PointLight, T.PCFShadowMap]])
  test(`queued MaskPass shadow prepasses preserve pinned buffer locks and main stencil, ${Light.name}/${type}`, async t => {
    const f = await fixture(t, Light, type);
    f.read.stencilBuffer = f.write.stencilBuffer = true;
    const source = sourceMaskedShadows(f);
    maskedSequence(f.renderer, f.scene, f.camera, f.write, f.read);
    await drain(f.renderer);
    const passes = f.device.passes.filter(pass => pass.desc.label === 'f3d-program-shadows').map(pass => {
      const blur = pass.desc.colorAttachments.length > 0, depth = pass.desc.depthStencilAttachment;
      assert.equal(depth.stencilLoadOp, undefined, 'stencil masks have no attachment in a shadow map');
      return {depthClear: depth.depthLoadOp === 'clear', draws: pass.draws.map(draw => ({
        depthWrite: draw.pipeline.depthStencil.depthWriteEnabled,
        ...(blur ? {colorWrite: draw.pipeline.fragment.targets[0].writeMask !== 0} : {}),
        stencil: draw.pipeline.depthStencil.stencilFront !== undefined,
      })), ...(blur ? {colorClear: pass.desc.colorAttachments[0].loadOp === 'clear'} : {})};
    });
    assert.deepEqual(passes, source.passes, 'all source shadow clears and caster/blur draws, including locked mask construction');
    const main = colorDraws(f.device).map(draw => ({
      colorWrite: draw.pipeline.fragment.targets[0].writeMask !== 0,
      depthWrite: draw.pipeline.depthStencil.depthWriteEnabled,
      stencil: draw.pipeline.depthStencil.stencilFront ? {compare: draw.pipeline.depthStencil.stencilFront.compare, reference: draw.stencilReference} : null,
    }));
    assert.equal(main.length, 4);
    assert.deepEqual(main, source.main, 'two mask writes, the masked draw and ClearMaskPass retain their own accepted states');
  });

test('MaskPass shadow raster validation failures reject renderer completion', async t => {
  const f = await fixture(t);
  f.read.stencilBuffer = f.write.stencilBuffer = true;
  const createPipeline = f.device.createRenderPipeline, pop = f.device.popErrorScope;
  let rejected = false, report = false;
  f.device.createRenderPipeline = descriptor => {
    if (!rejected && descriptor.label === 'f3d-program-shadows' && descriptor.depthStencil.depthWriteEnabled === false) {
      rejected = report = true;
    }
    return createPipeline(descriptor);
  };
  f.device.popErrorScope = () => {
    const pending = pop();
    if (!report) return pending;
    report = false; return Promise.resolve({message: 'masked shadow pipeline rejected'});
  };
  new MaskPass(f.scene, f.camera).render(f.renderer, f.write, f.read);
  await assert.rejects(drain(f.renderer), {code: 'THREE_PROGRAM_SHADOW_DEVICE', message: /masked shadow pipeline rejected/});
  assert.equal(rejected, true, 'the failure came from a dynamically selected shadow raster variant');
});

async function fixture(t, Light = T.DirectionalLight, type = T.PCFShadowMap, options = {}) {
  const device = geometryDevice(); device.features = new Set(['float32-filterable']);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', sampleCount: 1, mipLevelCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data) => {
    destination.texture.pixels = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice();
  };
  const submit = device.queue.submit;
  device.queue.submit = commands => {
    submit(commands);
    for (const draw of device.snapshots.at(-1)) {
      draw.textureContents = new Map();
      for (const {group} of draw.groups.values()) for (const {resource} of group.entries ?? [])
        if (resource?.texture?.pixels) draw.textureContents.set(resource.texture, resource.texture.pixels.slice());
    }
  };
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [32, 32], format: configuration.format, usage: 16})})};
  const Renderer = createWebGLRendererClass(T, {maxDraws: 64, maxBindings: 64, maxPendingRenders: 256, ...options});
  const renderer = new Renderer({canvas, device}); await renderer.init();
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = type;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 5;
  const material = new T.MeshPhongMaterial({color: 0x80a0ff}), geometry = new T.PlaneGeometry();
  const mesh = new T.Mesh(geometry, material); mesh.castShadow = mesh.receiveShadow = true;
  const light = new Light(); light.castShadow = true; light.position.set(1, 2, 4); light.shadow.mapSize.set(16, 16);
  const ambient = new T.AmbientLight(0xffffff, .2); scene.add(mesh, light, ambient);
  if (light.target) scene.add(light.target);
  const read = new T.WebGLRenderTarget(32, 32, {type: T.HalfFloatType}), write = read.clone();
  const programs = createThreeProgramSupport({three: T, state: () => ({toneMapping: T.NoToneMapping, outputColorSpace: T.LinearSRGBColorSpace})});
  t.after(async () => { renderer.dispose(); await renderer._disposePromise; light.shadow.dispose(); geometry.dispose(); material.dispose();
    read.dispose(); write.dispose(); programs.dispose(); });
  return {device, renderer, scene, camera, mesh, light, ambient, read, write, programs};
}
const drain = async renderer => { await renderer.waitForGPU(); await Promise.resolve(); };
function uniform(draw, reflection, name, count = 16) {
  const offset = reflection.uniforms.find(value => value.name === name)?.offset;
  assert.notEqual(offset, undefined, `compiled source uniform ${name}`);
  const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
  const bytes = draw.contents.get(resource.buffer);
  return [...new Float32Array(bytes.buffer, bytes.byteOffset + (resource.offset ?? 0) + (offsets[0] ?? 0) + offset, count)];
}
function field(draw, reflection, name, member) {
  const entry = reflection.uniforms.find(value => value.name === name);
  const node = entry.node.elem.fields.find(value => value.name === member).node;
  return uniform(draw, reflection, name, entry.size / 4).slice(node.offset / 4, node.offset / 4 + node.n);
}
const shadowDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 0);
const colorDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 1 &&
  /directionalShadowMatrix|spotLightMatrix|pointShadowMatrix/.test(draw.pipeline.vertex.module.code));
function instanceStream(draw, width = 16) {
  const slot = draw.pipeline.vertex.buffers.findIndex(layout => layout.stepMode === 'instance' && layout.arrayStride === width * 4);
  if (slot < 0) return null;
  const bytes = draw.contents.get(draw.streams.get(slot));
  return [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)];
}
function positionStream(draw) {
  const match = draw.pipeline.vertex.module.code.match(/@location\((\d+)\)\s+position:/);
  assert.ok(match, 'source position vertex input');
  const slot = draw.pipeline.vertex.buffers.findIndex(layout =>
    layout.attributes.some(attribute => attribute.shaderLocation === Number(match[1])));
  const bytes = draw.contents.get(draw.streams.get(slot));
  return [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)];
}
function mappedTexture(t, values) {
  const texture = new T.DataTexture(new Uint8Array(values), 1, 1, T.RGBAFormat);
  texture.needsUpdate = true; t.after(() => texture.dispose()); return texture;
}
function sampledBytes(draw, reflection, name) {
  const binding = reflection.textures.find(value => value.name === name)?.textureBinding;
  assert.notEqual(binding, undefined, `compiled source sampler ${name}`);
  const view = draw.groups.get(1).group.entries.find(entry => entry.binding === binding).resource;
  return [...draw.textureContents.get(view.texture).subarray(0, 4)];
}
function sourceShadowInputs(f) {
  const light = f.light.clone(), mesh = f.mesh.clone(), scene = new T.Scene(), draws = [];
  mesh.material = f.mesh.material.clone(); scene.add(light, mesh);
  if (light.target) scene.add(light.target);
  scene.updateMatrixWorld();
  const renderer = {
    getRenderTarget: () => null, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0,
    setRenderTarget() {}, clear() {},
    state: {setBlending() {}, setScissorTest() {}, viewport() {}, buffers: {
      color: {setClear() {}}, depth: {getReversed: () => false, setTest() {}}}},
    properties: {get: () => ({})},
    renderBufferDirect(camera, _scene, _geometry, material, object) {
      if (!material.isMeshDepthMaterial && !material.isMeshDistanceMaterial) return;
      const program = f.programs.compile(material, object, {renderTarget: true}).program;
      const uniforms = f.programs.refresh(material, {distanceLight: light});
      const bytes = new Uint8Array(program.reflection.uniformBufferSize);
      f.programs.pack(program.reflection, uniforms, object, camera, bytes, {
        targetSize: [light.shadow.map.width, light.shadow.map.height, light.shadow.mapSize.x, light.shadow.mapSize.y],
      });
      draws.push({program, bytes});
    },
  };
  const owner = new WebGLShadowMap(renderer, {update: object => object.geometry}, {maxTextureSize: 8192});
  owner.enabled = true; owner.type = f.renderer.shadowMap.type; owner.render([light], scene, f.camera);
  light.shadow.dispose(); mesh.material.dispose(); return draws;
}
function assertShadowProgram(draw, expected) {
  assert.equal(draw.pipeline.vertex.module.code, expected.program.vertex);
  assert.equal(draw.pipeline.fragment.module.code, expected.program.fragment);
  const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
  const bytes = draw.contents.get(resource.buffer), start = (resource.offset ?? 0) + (offsets[0] ?? 0);
  assert.deepEqual(bytes.subarray(start, start + expected.bytes.byteLength), expected.bytes,
    'all accepted caster uniforms match the unchanged source shadow material');
}
function instanceMesh(t, f, count = 3) {
  const mesh = new T.InstancedMesh(f.mesh.geometry, f.mesh.material, count);
  mesh.castShadow = mesh.receiveShadow = true; mesh.frustumCulled = false;
  for (let i = 0; i < count; i++) mesh.setMatrixAt(i, new T.Matrix4().makeTranslation(i * .25, 0, 0));
  f.scene.remove(f.mesh); f.scene.add(mesh); f.mesh = mesh;
  t.after(() => mesh.dispose()); return mesh;
}

function pointCameraState(shadow) {
  const camera = shadow.camera;
  return {position: camera.position.toArray(), up: camera.up.toArray(), quaternion: camera.quaternion.toArray(),
    view: camera.matrixWorldInverse.elements.slice(), projection: camera.projectionMatrix.elements.slice(),
    matrix: shadow.matrix.elements.slice(), near: camera.near, far: camera.far,
    planes: shadow.getFrustum().planes.map(plane => [...plane.normal.toArray(), plane.constant])};
}
function sourcePointFrame(f) {
  // Execute the unchanged pinned source's six-face traversal. Only its renderer
  // seam records draws; expected transforms are not reimplemented in this test.
  const light = f.light.clone(), mesh = f.mesh.clone(), scene = new T.Scene(), draws = [];
  mesh.material = mesh.material.clone(); scene.add(light, mesh); scene.updateMatrixWorld();
  let face = 0;
  const renderer = {
    getRenderTarget: () => null, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0,
    setRenderTarget(target, value) { if (target) face = value; }, clear() {},
    state: {setBlending() {}, setScissorTest() {}, viewport() {}, buffers: {
      color: {setClear() {}}, depth: {getReversed: () => f.renderer.reversedDepthBuffer === true, setTest() {}}}},
    properties: {get: () => ({})},
    renderBufferDirect(camera, _scene, _geometry, _material, object) {
      draws.push({face, modelView: object.modelViewMatrix.elements.map(Math.fround),
        projection: camera.projectionMatrix.elements.map(Math.fround), near: Math.fround(camera.near), far: Math.fround(camera.far)});
    },
  };
  const owner = new WebGLShadowMap(renderer, {update: object => object.geometry}, {maxTextureSize: 8192});
  owner.enabled = true; owner.type = f.renderer.shadowMap.type; owner.render([light], scene, f.camera);
  const state = pointCameraState(light.shadow); light.shadow.dispose(); mesh.material.dispose();
  return {draws, state};
}

function sourceVsmFrame(f) {
  // The unchanged source selects receivers, caster sides and both blur shaders.
  // Capture its actual commands at the renderer seam, without a second shadow
  // implementation in the expected-value code.
  const light = f.light.clone(), scene = new T.Scene(), depths = [], blurs = [];
  const meshes = f.scene.children.filter(object => object.isMesh).map(object => {
    const clone = object.clone(); clone.material = object.material.clone(); return clone;
  });
  scene.add(light, light.target, ...meshes); scene.updateMatrixWorld();
  const renderer = {
    getRenderTarget: () => null, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0,
    setRenderTarget() {}, clear() {},
    state: {setBlending() {}, setScissorTest() {}, viewport() {}, buffers: {
      color: {setClear() {}}, depth: {getReversed: () => f.renderer.reversedDepthBuffer === true, setTest() {}}}},
    properties: {get: () => ({})},
    renderBufferDirect(camera, _scene, _geometry, material, object) {
      if (material.isMeshDepthMaterial) depths.push({side: material.side,
        modelView: object.modelViewMatrix.elements.map(Math.fround),
        projection: camera.projectionMatrix.elements.map(Math.fround)});
      else blurs.push({program: f.programs.compile(material, object, {renderTarget: true}).program,
        radius: Math.fround(material.uniforms.radius.value), resolution: material.uniforms.resolution.value.toArray()});
    },
  };
  const owner = new WebGLShadowMap(renderer, {update: object => object.geometry}, {maxTextureSize: 8192});
  owner.enabled = true; owner.type = T.VSMShadowMap; owner.render([light], scene, f.camera);
  const state = pointCameraState(light.shadow);
  light.shadow.dispose(); for (const mesh of meshes) mesh.material.dispose();
  return {depths, blurs, state};
}

const vsmDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.label === 'f3d-program-shadows/vsm');

test('pinned SSAA captures alpha-cutout shadow shader variants, UV transforms and requested map versions', async t => {
  const f = await fixture(t), pass = new SSAARenderPass(f.scene, f.camera);
  t.after(() => pass.dispose()); pass.sampleLevel = 1; f.mesh.frustumCulled = false;
  const map = mappedTexture(t, [160, 80, 40, 224]), alpha = mappedTexture(t, [20, 180, 30, 255]);
  Object.assign(f.mesh.material, {map, alphaMap: alpha, alphaTest: .25});
  map.offset.set(.1, .2); alpha.repeat.set(2, 3);
  const expected = [], render = f.renderer.render.bind(f.renderer);
  f.renderer.render = (scene, camera) => {
    const result = render(scene, camera);
    if (scene === f.scene) expected.push(...sourceShadowInputs(f));
    return result;
  };
  pass.render(f.renderer, f.write, f.read);
  assert.deepEqual(map.matrix.elements, new T.Matrix3().setUvTransform(.1, .2, 1, 1, 0, 0, 0).elements,
    'accepted shadow refresh publishes the source UV-matrix effect');
  map.image.data.set([40, 120, 240, 96]); map.needsUpdate = true;
  alpha.image.data.fill(99); // No upload request: preserve its accepted GPU bytes.
  map.offset.set(.4, .6); alpha.repeat.set(4, 5); f.mesh.material.alphaTest = .75;
  pass.render(f.renderer, f.write, f.read);
  map.image.data.fill(17); map.offset.set(9, 9); alpha.repeat.set(9, 9); f.mesh.material.alphaTest = .9;
  await drain(f.renderer);
  const shadows = shadowDraws(f.device); assert.equal(shadows.length, 4);
  shadows.forEach((draw, i) => assertShadowProgram(draw, expected[i]));
  assert.deepEqual(shadows.map((draw, i) => sampledBytes(draw, expected[i].program.reflection, 'map')),
    [[160, 80, 40, 224], [160, 80, 40, 224], [40, 120, 240, 96], [40, 120, 240, 96]]);
  assert.deepEqual(shadows.map((draw, i) => sampledBytes(draw, expected[i].program.reflection, 'alphaMap')),
    Array.from({length: 4}, () => [20, 180, 30, 255]));
  assert.equal(f.mesh.material.alphaTest, .9); assert.deepEqual(map.offset.toArray(), [9, 9]);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const [Light, type] of [[T.SpotLight, T.VSMShadowMap], [T.PointLight, T.PCFShadowMap]])
test(`captured ${Light.name} shadows preserve source displacement and alpha-to-coverage depth inputs`, async t => {
  const f = await fixture(t, Light, type); f.mesh.frustumCulled = false;
  const map = mappedTexture(t, [80, 160, 40, 224]), displacement = mappedTexture(t, [64, 0, 0, 255]);
  Object.assign(f.mesh.material, {map, alphaToCoverage: true, alphaTest: .1,
    displacementMap: displacement, displacementScale: .25, displacementBias: -.1});
  displacement.offset.set(.2, .3);
  const expected = sourceShadowInputs(f); renderThreePassScene(f.renderer, f.scene, f.camera);
  displacement.image.data.set([192, 0, 0, 255]); displacement.needsUpdate = true;
  displacement.offset.set(.6, .7); f.mesh.material.displacementScale = 1.5; f.mesh.material.displacementBias = .4;
  expected.push(...sourceShadowInputs(f)); renderThreePassScene(f.renderer, f.scene, f.camera);
  // The original color material stays on its established live-input route.
  // Sharing that Source with a later color upload must not replace an earlier
  // captured shadow's detached pixels or transform/scalar uniforms.
  map.image.data.set([24, 48, 96, 255]); map.needsUpdate = true;
  displacement.image.data.set([240, 0, 0, 255]); displacement.needsUpdate = true;
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), faces = Light === T.PointLight ? 6 : 1;
  assert.equal(shadows.length, 2 * faces);
  shadows.forEach((draw, i) => assertShadowProgram(draw, expected[i]));
  assert.deepEqual(shadows.map((draw, i) => sampledBytes(draw, expected[i].program.reflection, 'displacementMap')),
    [...Array.from({length: faces}, () => [64, 0, 0, 255]), ...Array.from({length: faces}, () => [192, 0, 0, 255])]);
  assert.deepEqual(shadows.map((draw, i) => sampledBytes(draw, expected[i].program.reflection, 'map')),
    Array.from({length: 2 * faces}, () => [80, 160, 40, 224]));
  f.programs.setLights([f.light, f.ambient]);
  const reflection = f.programs.compile(f.mesh.material, f.mesh, {shadows: true}).program.reflection;
  const colors = colorDraws(f.device); assert.equal(colors.length, 2);
  assert.deepEqual(colors.map(draw => sampledBytes(draw, reflection, 'map')), [[24, 48, 96, 255], [24, 48, 96, 255]]);
  assert.deepEqual(colors.map(draw => sampledBytes(draw, reflection, 'displacementMap')), [[240, 0, 0, 255], [240, 0, 0, 255]]);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const Type of [T.MeshPhongMaterial, T.MeshPhysicalMaterial])
test(`pinned TAA accumulates ${Type.name} alpha-cutout and displaced shadow inputs after source disposal`, async t => {
  const f = await fixture(t), pass = new TAARenderPass(f.scene, f.camera); pass.sampleLevel = 1;
  f.mesh.material = new Type();
  t.after(() => pass.dispose()); f.mesh.frustumCulled = false;
  const map = mappedTexture(t, [48, 96, 192, 224]);
  Object.assign(f.mesh.material, {map, alphaTest: .4, displacementMap: map, displacementScale: .2});
  const expected = [], render = f.renderer.render.bind(f.renderer);
  f.renderer.render = (scene, camera) => {
    const result = render(scene, camera);
    if (scene === f.scene) expected.push(...sourceShadowInputs(f));
    return result;
  };
  pass.render(f.renderer, f.write, f.read, .016); pass.accumulate = true;
  pass.render(f.renderer, f.write, f.read, .016);
  assert.equal(pass.accumulateIndex, 2);
  map.dispose(); f.mesh.material.dispose(); f.mesh.geometry.dispose(); f.scene.clear();
  await drain(f.renderer);
  const shadows = shadowDraws(f.device); assert.equal(shadows.length, 6);
  shadows.forEach((draw, i) => assertShadowProgram(draw, expected[i]));
  assert.deepEqual(shadows.map((draw, i) => sampledBytes(draw, expected[i].program.reflection, 'map')),
    Array.from({length: 6}, () => [48, 96, 192, 224]));
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
  f.renderer.dispose(); await f.renderer._disposePromise;
  assert.deepEqual(f.renderer._sampledTextureInputs.diagnostics, {textures: 0, versions: 0, snapshotBytes: 0});
});

test('rejected mapped-shadow FIFO captures release leases and do not publish UV transforms', async t => {
  const f = await fixture(t, T.DirectionalLight, T.PCFShadowMap, {maxPendingRenders: 1});
  const map = mappedTexture(t, [48, 96, 192, 224]); f.mesh.material.map = map; f.mesh.material.alphaTest = .4;
  map.offset.set(.1, .2); renderThreePassScene(f.renderer, f.scene, f.camera);
  const matrix = map.matrix.elements.slice(), budget = {...f.renderer._sampledTextureInputs.diagnostics};
  const values = f.renderer._materialCaptureValues, bytes = f.renderer._passInstances.pendingBytes;
  map.offset.set(.7, .8); map.image.data.fill(77); map.needsUpdate = true;
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), {code: 'F3D_RENDERER_LIMIT'});
  assert.deepEqual(map.matrix.elements, matrix);
  assert.deepEqual(f.renderer._sampledTextureInputs.diagnostics, budget);
  assert.equal(f.renderer._materialCaptureValues, values); assert.equal(f.renderer._passInstances.pendingBytes, bytes);
  f.renderer.dispose(); await f.renderer._disposePromise;
  assert.equal(shadowDraws(f.device).length, 0);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
  assert.deepEqual(f.renderer._sampledTextureInputs.diagnostics, {textures: 0, versions: 0, snapshotBytes: 0});
});

test('hidden shadow material maps do not acknowledge a requested image before their first selected draw', async t => {
  const f = await fixture(t), map = mappedTexture(t, [48, 96, 192, 224]);
  f.mesh.material.map = map; f.mesh.material.alphaTest = .4; f.mesh.material.visible = false;
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 0);
  assert.equal(f.renderer._sampledTextureInputs?.diagnostics.snapshotBytes ?? 0, 0);
  map.image.data.set([80, 160, 20, 192]); f.mesh.material.visible = true;
  const expected = sourceShadowInputs(f); renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  const shadows = shadowDraws(f.device); assert.equal(shadows.length, 1);
  assertShadowProgram(shadows[0], expected[0]);
  assert.deepEqual(sampledBytes(shadows[0], expected[0].program.reflection, 'map'), [80, 160, 20, 192]);
});

test('shadow caster uniforms grow in traversal order across page boundaries without repeating hooks', async t => {
  const f = await fixture(t, T.DirectionalLight, T.PCFShadowMap, {maxDraws: 512});
  const pages = () => f.device.buffers.filter(b => b.label === 'f3d-program-shadows/program-uniforms');
  const started = [], finished = [], matrices = [];
  function caster(mesh, i) {
    mesh.frustumCulled = false;
    mesh.position.x = i / 512;
    mesh.onBeforeShadow = () => started.push(i);
    mesh.onAfterShadow = () => {
      finished.push(i);
      matrices.push(Array.from(new Float32Array(mesh.modelViewMatrix.elements)));
    };
  }
  caster(f.mesh, 0);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.deepEqual(pages().map(b => b.size), [65536]);
  for (let i = 1; i < 280; i++) {
    const mesh = f.mesh.clone();
    caster(mesh, i); f.scene.add(mesh);
  }
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const depth = new T.MeshDepthMaterial(); t.after(() => depth.dispose());
  const reflection = f.programs.compile(depth, f.mesh, {renderTarget: true}).program.reflection;
  assert.deepEqual(started, [0, ...Array.from({length: 280}, (_, i) => i)]);
  assert.deepEqual(finished, started);
  assert.ok(pages().length > 1);
  assert.deepEqual(shadowDraws(f.device).map(d => uniform(d, reflection, 'modelViewMatrix')), matrices);
});

test('mapped shadows reject simultaneous Source aliases before retaining destination or geometry state', async t => {
  const f = await fixture(t), map = mappedTexture(t, [48, 96, 192, 224]), alpha = map.clone();
  t.after(() => alpha.dispose()); Object.assign(f.mesh.material, {map, alphaMap: alpha, alphaTest: .4});
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), /Captured shadow Source aliases/);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._targets.size, 0);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('mapped shadow capture refuses prior independent texture residency without promoting CPU edits', async t => {
  const f = await fixture(t), map = mappedTexture(t, [48, 96, 192, 224]);
  Object.assign(f.mesh.material, {map, alphaTest: .4});
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  map.image.data.fill(99);
  assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), /already resident in a separate scene texture owner/);
  assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._materialCaptureValues, 0);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const Light of [T.DirectionalLight, T.SpotLight])
test(`pinned SSAA captures ${Light.name} VSM blur programs, uniforms and source camera effects`, async t => {
  const f = await fixture(t, Light, T.VSMShadowMap), pass = new SSAARenderPass(f.scene, f.camera);
  t.after(() => pass.dispose()); pass.sampleLevel = 1; f.mesh.frustumCulled = false;
  f.light.shadow.radius = 1.25; f.light.shadow.blurSamples = 3;
  const expected = [], render = f.renderer.render.bind(f.renderer);
  f.renderer.render = (scene, camera) => {
    const result = render(scene, camera);
    if (scene === f.scene) {
      const reference = sourceVsmFrame(f);
      assert.deepEqual(pointCameraState(f.light.shadow), reference.state);
      expected.push(reference);
    }
    return result;
  };
  pass.render(f.renderer, f.write, f.read);
  f.light.position.x = -2; f.light.target.position.y = .5;
  f.light.shadow.radius = 2.75; f.light.shadow.blurSamples = 5; f.light.shadow.mapSize.set(32, 16);
  f.mesh.position.x = .25; f.camera.position.x = .5;
  pass.render(f.renderer, f.write, f.read);
  assert.equal(expected.length, 4);
  f.light.shadow.radius = 99; f.light.shadow.blurSamples = 99; f.light.shadow.mapSize.set(64, 64);
  f.light.shadow.needsUpdate = true; f.light.position.x = 99; f.scene.clear();
  await drain(f.renderer);
  const depth = new T.MeshDepthMaterial(); t.after(() => depth.dispose());
  const reflection = f.programs.compile(depth, f.mesh, {renderTarget: true}).program.reflection;
  const shadows = shadowDraws(f.device), sourceDepths = expected.flatMap(value => value.depths);
  assert.equal(shadows.length, sourceDepths.length);
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'modelViewMatrix')), sourceDepths.map(value => value.modelView));
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'projectionMatrix')), sourceDepths.map(value => value.projection));
  assert.ok(shadows.every(draw => draw.pipeline.primitive.cullMode === 'back'), 'VSM keeps the source front side');
  const blurs = vsmDraws(f.device), sourceBlurs = expected.flatMap(value => value.blurs);
  assert.equal(blurs.length, 8);
  for (let i = 0; i < blurs.length; i++) {
    const draw = blurs[i], source = sourceBlurs[i];
    assert.equal(draw.pipeline.fragment.module.code, source.program.fragment);
    assert.deepEqual(uniform(draw, source.program.reflection, 'radius', 1), [source.radius]);
    assert.deepEqual(uniform(draw, source.program.reflection, 'resolution', 2), source.resolution);
  }
  const passes = f.device.passes.filter(pass => pass.desc.label === 'f3d-program-shadows');
  assert.equal(passes.length, 12);
  for (let i = 0; i < passes.length; i += 3) {
    const [depthPass, vertical, horizontal] = passes.slice(i, i + 3);
    assert.equal(vertical.draws[0].groups.get(1).group.entries[0].resource.texture, depthPass.desc.depthStencilAttachment.view.texture);
    assert.equal(horizontal.draws[0].groups.get(1).group.entries[0].resource.texture, vertical.desc.colorAttachments[0].view.texture);
    assert.equal(horizontal.desc.depthStencilAttachment.view.texture, depthPass.desc.depthStencilAttachment.view.texture);
  }
  assert.ok(f.light.shadow.mapPass, 'the original LightShadow owns its blur target');
  assert.deepEqual([f.light.shadow.mapPass.width, f.light.shadow.mapPass.height], [32, 16]);
  assert.equal(f.light.shadow.mapPass.texture.format, T.RGFormat); assert.equal(f.light.shadow.mapPass.texture.type, T.HalfFloatType);
  assert.equal(f.light.shadow.radius, 99); assert.equal(f.light.shadow.blurSamples, 99); assert.equal(f.light.shadow.needsUpdate, true);
  assert.deepEqual(f.light.shadow.mapSize.toArray(), [64, 64]);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('captured VSM retains off-camera receiver-only geometry, source sides and partial instance uploads', async t => {
  const f = await fixture(t, T.DirectionalLight, T.VSMShadowMap), mesh = instanceMesh(t, f, 2);
  mesh.castShadow = false; mesh.receiveShadow = true; mesh.position.x = 4; mesh.frustumCulled = true;
  const first = [...mesh.instanceMatrix.array], position = mesh.geometry.attributes.position, firstPosition = [...position.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  mesh.instanceMatrix.array[12] = 90;
  mesh.instanceMatrix.array[28] = .75; mesh.instanceMatrix.addUpdateRange(28, 1); mesh.instanceMatrix.needsUpdate = true;
  position.array[0] += .125; position.array[1] = 90; position.addUpdateRange(0, 1); position.needsUpdate = true;
  mesh.count = 1; mesh.material.shadowSide = T.BackSide;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const second = first.slice(); second[28] = .75;
  const secondPosition = firstPosition.slice(); secondPosition[0] += .125;
  mesh.instanceMatrix.array.fill(99); position.array.fill(99); mesh.receiveShadow = false; mesh.count = 0;
  await drain(f.renderer);
  const shadows = shadowDraws(f.device);
  assert.equal(shadows.length, 2); assert.equal(colorDraws(f.device).length, 0);
  assert.deepEqual(shadows.map(draw => draw.args[1]), [2, 1]);
  assert.deepEqual(shadows.map(draw => instanceStream(draw)), [first, second]);
  assert.deepEqual(shadows.map(positionStream), [firstPosition, secondPosition]);
  assert.deepEqual(shadows.map(draw => draw.pipeline.primitive.frontFace), ['cw', 'ccw']);
  assert.equal(vsmDraws(f.device).length, 4); assert.equal(mesh.count, 0);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('queued VSM shadow replacements retain their original map and blur target owners', async t => {
  const f = await fixture(t, T.SpotLight, T.VSMShadowMap), first = f.light.shadow;
  f.mesh.frustumCulled = false; f.renderer.reversedDepthBuffer = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.light.shadow = new T.SpotLight().shadow; const second = f.light.shadow;
  second.mapSize.set(32, 8); second.blurSamples = 4; second.radius = 2; f.light.position.x = -3;
  renderThreePassScene(f.renderer, f.scene, f.camera); t.after(() => first.dispose());
  f.renderer.reversedDepthBuffer = false;
  await drain(f.renderer);
  assert.ok(first.mapPass); assert.ok(second.mapPass); assert.notEqual(first.mapPass, second.mapPass);
  assert.notEqual(first.map, second.map);
  assert.deepEqual([first.mapPass.width, first.mapPass.height, second.mapPass.width, second.mapPass.height], [16, 16, 32, 8]);
  assert.ok(shadowDraws(f.device).every(draw => draw.pipeline.depthStencil.depthCompare === 'greater-equal'));
  assert.equal(vsmDraws(f.device).length, 4);
  const attachments = f.device.passes.flatMap(pass => [pass.desc.depthStencilAttachment?.view?.texture,
    ...pass.desc.colorAttachments.map(attachment => attachment.view.texture)]).filter(texture => texture?.label?.startsWith('f3d-program-shadows/'));
  f.renderer.dispose(); await f.renderer._disposePromise;
  assert.ok(attachments.length); assert.ok(attachments.every(texture => texture.destroyed));
});

test('queued VSM and PCF transitions retain each accepted caster rule and blur program', async t => {
  const f = await fixture(t, T.DirectionalLight, T.VSMShadowMap);
  const receiver = new T.Mesh(f.mesh.geometry, f.mesh.material); receiver.receiveShadow = true;
  receiver.position.x = .5; receiver.frustumCulled = f.mesh.frustumCulled = false; f.scene.add(receiver);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.renderer.shadowMap.type = T.PCFShadowMap; renderThreePassScene(f.renderer, f.scene, f.camera);
  f.renderer.shadowMap.type = T.VSMShadowMap; f.light.shadow.blurSamples = 4;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.renderer.shadowMap.type = T.BasicShadowMap; receiver.receiveShadow = false;
  await drain(f.renderer);
  const depthPasses = f.device.passes.filter(pass => pass.desc.colorAttachments.length === 0);
  assert.deepEqual(depthPasses.map(pass => pass.draws.length), [2, 1, 2]);
  assert.deepEqual(shadowDraws(f.device).map(draw => draw.pipeline.primitive.frontFace), ['cw', 'cw', 'ccw', 'cw', 'cw']);
  assert.equal(vsmDraws(f.device).length, 4);
  assert.equal(f.light.shadow.map.texture.format, T.RGFormat); assert.ok(f.light.shadow.mapPass);
  assert.equal(f.renderer.shadowMap.type, T.BasicShadowMap); assert.equal(receiver.receiveShadow, false);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('captured VSM point lights retain the source skip, warning and untouched shadow camera', async t => {
  const f = await fixture(t, T.PointLight, T.VSMShadowMap), warnings = [];
  const before = pointCameraState(f.light.shadow); f.light.shadow.needsUpdate = true;
  const warn = console.warn; console.warn = (...values) => warnings.push(values.join(' '));
  t.after(() => { console.warn = warn; });
  renderThreePassScene(f.renderer, f.scene, f.camera);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  assert.deepEqual(pointCameraState(f.light.shadow), before); assert.equal(f.light.shadow.needsUpdate, true);
  await drain(f.renderer);
  assert.equal(f.light.shadow.map, null); assert.equal(f.light.shadow.mapPass, null);
  assert.equal(shadowDraws(f.device).length, 0); assert.equal(vsmDraws(f.device).length, 0);
  assert.ok(warnings.some(message => message.includes('VSM shadow maps are not supported for PointLights')));
});

test('captured point PCF-to-VSM transitions refuse existing maps before retaining work or changing public state', async t => {
  const f = await fixture(t, T.PointLight, T.PCFShadowMap);
  f.mesh.frustumCulled = false;
  renderThreePassScene(f.renderer, f.scene, f.camera); await drain(f.renderer);
  const shadow = f.light.shadow, map = shadow.map, depth = map.depthTexture;
  const state = pointCameraState(shadow), draws = shadowDraws(f.device).length, targets = f.renderer._targets.size;
  f.renderer.shadowMap.type = T.VSMShadowMap; f.light.position.x = 3; shadow.needsUpdate = true;
  let disposals = 0; map.addEventListener('dispose', () => { disposals++; });
  for (let attempt = 0; attempt < 2; attempt++) {
    assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), /Captured VSM point lights require an unallocated shadow map/);
    assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._targets.size, targets);
    assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
    assert.deepEqual(pointCameraState(shadow), state); assert.equal(shadow.needsUpdate, true);
    assert.equal(shadow.map, map); assert.equal(map.depthTexture, depth); assert.equal(disposals, 0);
    assert.equal(shadowDraws(f.device).length, draws);
  }
});

for (const type of [T.BasicShadowMap, T.PCFShadowMap])
test(`pinned SSAA retains all six point-shadow faces and queued distance values (${type})`, async t => {
  const f = await fixture(t, T.PointLight, type), pass = new SSAARenderPass(f.scene, f.camera);
  t.after(() => pass.dispose()); pass.sampleLevel = 1; f.mesh.frustumCulled = false;
  f.light.shadow.camera.scale.set(1.2, .8, 1.1);
  const expected = [], render = f.renderer.render.bind(f.renderer);
  f.renderer.render = (scene, camera) => {
    const result = render(scene, camera);
    if (scene === f.scene) {
      const source = sourcePointFrame(f);
      assert.deepEqual(pointCameraState(f.light.shadow), source.state, 'publish the source final cube-face camera before returning');
      expected.push({...source, position: new T.Vector3().setFromMatrixPosition(f.light.matrixWorld).toArray().map(Math.fround),
        matrix: f.light.shadow.matrix.elements.map(Math.fround), bias: Math.fround(f.light.shadow.bias),
        color: f.light.color.toArray().map(value => Math.fround(value * f.light.intensity))});
    }
    return result;
  };
  f.light.distance = 12; pass.render(f.renderer, f.write, f.read);
  f.light.position.set(-2, 1, 3); f.light.distance = 20; f.light.shadow.camera.near = .2;
  f.light.shadow.camera.updateProjectionMatrix(); f.mesh.position.x = .3; f.camera.position.x = .4;
  f.light.shadow.bias = .002; f.light.color.setRGB(.2, .4, .6);
  pass.render(f.renderer, f.write, f.read);
  f.light.distance = 0; pass.render(f.renderer, f.write, f.read);
  assert.equal(expected.length, 6); assert.equal(f.light.shadow.camera.far, 20, 'zero distance keeps the previous source far plane');
  f.light.position.set(99, 99, 99); f.light.distance = 99; f.light.shadow.camera.near = 99; f.light.shadow.camera.far = 999;
  f.light.shadow.needsUpdate = true; f.mesh.position.x = 99; f.scene.clear(); f.renderer.shadowMap.enabled = false;
  await drain(f.renderer);
  const distance = new T.MeshDistanceMaterial(); t.after(() => distance.dispose());
  const reflection = f.programs.compile(distance, f.mesh, {renderTarget: true}).program.reflection;
  const shadows = shadowDraws(f.device), faces = expected.flatMap(value => value.draws);
  assert.equal(shadows.length, 36);
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'modelViewMatrix')), faces.map(value => value.modelView));
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'projectionMatrix')), faces.map(value => value.projection));
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'nearDistance', 1)[0]), faces.map(value => value.near));
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'farDistance', 1)[0]), faces.map(value => value.far));
  assert.deepEqual(shadows.map(draw => uniform(draw, reflection, 'referencePosition', 3)), expected.flatMap(value => Array(6).fill(value.position)));
  const depthPasses = f.device.passes.map(value => value.desc).filter(value => value.colorAttachments.length === 0);
  assert.deepEqual(depthPasses.map(value => value.depthStencilAttachment.view.baseArrayLayer), faces.map(value => value.face));
  assert.ok(depthPasses.every(value => value.depthStencilAttachment.view.texture.depthOrArrayLayers === 6 &&
    value.depthStencilAttachment.depthLoadOp === 'clear'));
  f.programs.setLights([f.light, f.ambient]);
  const colorReflection = f.programs.compile(f.mesh.material, f.mesh, {shadows: true}).program.reflection;
  const colors = colorDraws(f.device); assert.equal(colors.length, 6);
  assert.deepEqual(colors.map(draw => uniform(draw, colorReflection, 'pointShadowMatrix')), expected.map(value => value.matrix));
  assert.deepEqual(colors.map(draw => field(draw, colorReflection, 'pointLights', 'color')), expected.map(value => value.color));
  assert.deepEqual(colors.map(draw => field(draw, colorReflection, 'pointLightShadows', 'shadowBias')[0]), expected.map(value => value.bias));
  assert.equal(f.light.shadow.camera.near, 99); assert.equal(f.light.shadow.camera.far, 999); assert.equal(f.light.shadow.needsUpdate, true);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('queued point-shadow replacements retain square cube maps and reversed-depth cameras', async t => {
  const f = await fixture(t, T.PointLight), first = f.light.shadow;
  f.mesh.frustumCulled = false; f.renderer.reversedDepthBuffer = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const firstState = pointCameraState(first); assert.deepEqual(firstState, sourcePointFrame(f).state);
  f.light.shadow = new T.PointLight().shadow; const second = f.light.shadow;
  second.mapSize.set(32, 8); f.light.position.x = -3; f.light.distance = 15;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const secondState = pointCameraState(second); assert.deepEqual(secondState, sourcePointFrame(f).state);
  t.after(() => first.dispose()); f.renderer.reversedDepthBuffer = false; f.light.position.x = 99;
  await drain(f.renderer);
  assert.ok(first.map); assert.ok(second.map); assert.notEqual(first.map, second.map);
  assert.deepEqual([first.map.width, first.map.height, second.map.width, second.map.height], [16, 16, 32, 32]);
  const passes = f.device.passes.map(value => value.desc).filter(value => value.colorAttachments.length === 0);
  assert.equal(passes.length, 12);
  assert.deepEqual(passes.map(value => value.depthStencilAttachment.view.texture.width), [...Array(6).fill(16), ...Array(6).fill(32)]);
  assert.ok(passes.every(value => value.depthStencilAttachment.depthClearValue === 0));
  assert.ok(shadowDraws(f.device).every(draw => draw.pipeline.depthStencil.depthCompare === 'greater-equal'));
  assert.deepEqual(pointCameraState(first), firstState); assert.deepEqual(pointCameraState(second), secondState);
});

test('captured point shadows share accepted instance uploads across every cube face', async t => {
  const f = await fixture(t, T.PointLight), mesh = instanceMesh(t, f, 2), first = [...mesh.instanceMatrix.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  mesh.instanceMatrix.array[12] = 90;
  mesh.instanceMatrix.array[28] = .75; mesh.instanceMatrix.addUpdateRange(28, 1); mesh.instanceMatrix.needsUpdate = true; mesh.count = 1;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const second = first.slice(); second[28] = .75;
  mesh.instanceMatrix.array.fill(99); mesh.count = 0; mesh.castShadow = false;
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), colors = colorDraws(f.device);
  assert.deepEqual(shadows.map(draw => draw.args[1]), [...Array(6).fill(2), ...Array(6).fill(1)]);
  assert.deepEqual(shadows.map(draw => instanceStream(draw)), [...Array(6).fill(first), ...Array(6).fill(second)]);
  assert.deepEqual(colors.map(draw => instanceStream(draw)), [first, second]);
  assert.equal(mesh.count, 0); assert.ok(mesh.instanceMatrix.array.every(value => value === 99));
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const [Light, type] of [[T.DirectionalLight, T.BasicShadowMap], [T.SpotLight, T.PCFShadowMap]])
test(`pinned SSAA keeps CPU instance streams and counts aligned with ${Light.name} shadows`, async t => {
  const f = await fixture(t, Light, type), mesh = instanceMesh(t, f), pass = new SSAARenderPass(f.scene, f.camera);
  t.after(() => pass.dispose()); pass.sampleLevel = 1;
  mesh.setColorAt(0, new T.Color(.25, .5, .75));
  mesh.setColorAt(1, new T.Color(.75, .5, .25));
  mesh.setColorAt(2, new T.Color(.5, .25, .75));
  const first = [...mesh.instanceMatrix.array], firstColors = [...mesh.instanceColor.array];
  pass.render(f.renderer, f.write, f.read);
  mesh.instanceMatrix.array[12] = 90; // Source CPU edit without an upload range.
  mesh.instanceMatrix.array[28] = .75; mesh.instanceMatrix.addUpdateRange(28, 1); mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.array[0] = 90;
  mesh.instanceColor.array[3] = .125; mesh.instanceColor.addUpdateRange(3, 1); mesh.instanceColor.needsUpdate = true;
  mesh.count = 2;
  pass.render(f.renderer, f.write, f.read);
  const second = first.slice(); second[28] = .75;
  const secondColors = firstColors.slice(); secondColors[3] = .125;
  assert.deepEqual(mesh.instanceMatrix.updateRanges, []); assert.deepEqual(mesh.instanceColor.updateRanges, []);
  mesh.count = 1; mesh.instanceMatrix.array.fill(99); mesh.instanceColor.array.fill(99);
  mesh.castShadow = mesh.receiveShadow = false;
  let callbacks = 0;
  mesh.onBeforeShadow = mesh.onAfterShadow = () => { callbacks++; };
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), colors = colorDraws(f.device);
  assert.equal(shadows.length, 4); assert.equal(colors.length, 4);
  for (const draws of [shadows, colors]) {
    assert.deepEqual(draws.map(draw => draw.args[1]), [3, 3, 2, 2]);
    assert.deepEqual(draws.map(draw => instanceStream(draw)), [first, first, second, second]);
  }
  assert.deepEqual(colors.map(draw => instanceStream(draw, 3)), [firstColors, firstColors, secondColors, secondColors]);
  assert.equal(callbacks, 0, 'accepted default shadow hooks never invoke later application callbacks');
  assert.equal(mesh.count, 1); assert.ok(mesh.instanceMatrix.array.every(value => value === 99));
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('captured instanced shadows retain off-camera casters and their shared geometry uploads', async t => {
  const f = await fixture(t), mesh = instanceMesh(t, f, 2), caster = new T.InstancedMesh(mesh.geometry, mesh.material, 2);
  caster.castShadow = true; caster.position.x = 4; f.scene.add(caster); t.after(() => caster.dispose());
  const position = mesh.geometry.attributes.position, first = [...position.array], matrices = [...caster.instanceMatrix.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  position.array[0] += .125; position.array[1] = 90;
  position.addUpdateRange(0, 1); position.needsUpdate = true;
  caster.instanceMatrix.array[28] = .5; caster.instanceMatrix.addUpdateRange(28, 1); caster.instanceMatrix.needsUpdate = true;
  caster.count = 1;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const second = first.slice(); second[0] += .125;
  const nextMatrices = matrices.slice(); nextMatrices[28] = .5;
  position.array.fill(99); caster.instanceMatrix.array.fill(99); caster.position.x = 99; f.scene.remove(caster);
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), colors = colorDraws(f.device);
  assert.equal(shadows.length, 4, 'both light-visible casters retain one draw per accepted frame');
  assert.equal(colors.length, 2, 'the off-camera caster remains absent from the color pass');
  assert.deepEqual(shadows.map(positionStream), [first, first, second, second]);
  assert.deepEqual(colors.map(positionStream), [first, second]);
  assert.deepEqual(shadows.filter((_, index) => index % 2).map(draw => instanceStream(draw)), [matrices, nextMatrices]);
  assert.deepEqual(shadows.map(draw => draw.args[1]), [2, 2, 2, 1]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('captured instance shadows reuse live GPU-visible history instead of later unrequested CPU edits', async t => {
  const f = await fixture(t), mesh = instanceMesh(t, f), position = mesh.geometry.attributes.position;
  const original = [...mesh.instanceMatrix.array], originalPosition = [...position.array];
  f.renderer.render(f.scene, f.camera); await drain(f.renderer); f.device.snapshots.length = 0;
  mesh.instanceMatrix.array[12] = 90; position.array[0] = 90;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  mesh.instanceMatrix.array[28] = .75; mesh.instanceMatrix.addUpdateRange(28, 1); mesh.instanceMatrix.needsUpdate = true;
  position.array[1] = .125; position.addUpdateRange(1, 1); position.needsUpdate = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const updated = original.slice(); updated[28] = .75;
  const updatedPosition = originalPosition.slice(); updatedPosition[1] = .125;
  await drain(f.renderer);
  for (const draws of [shadowDraws(f.device), colorDraws(f.device)]) {
    assert.equal(draws.length, 2);
    assert.deepEqual(draws.map(draw => instanceStream(draw)), [original, updated]);
    assert.deepEqual(draws.map(positionStream), [originalPosition, updatedPosition]);
  }
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('a first shadow-only upload seeds the same instance history used by later captured passes', async t => {
  const f = await fixture(t), mesh = instanceMesh(t, f), position = mesh.geometry.attributes.position;
  mesh.frustumCulled = true; mesh.position.x = 4;
  const original = [...mesh.instanceMatrix.array], originalPosition = [...position.array];
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 1); assert.equal(colorDraws(f.device).length, 0);
  f.device.snapshots.length = 0;
  mesh.instanceMatrix.array[12] = 90; position.array[0] = 90;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  mesh.position.x = 0; mesh.frustumCulled = false;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), colors = colorDraws(f.device);
  assert.equal(shadows.length, 2); assert.equal(colors.length, 1);
  for (const draw of [...shadows, ...colors]) {
    assert.deepEqual(instanceStream(draw), original);
    assert.deepEqual(positionStream(draw), originalPosition);
  }
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('queued instance shadow generations survive public disposal and reuse', async t => {
  const f = await fixture(t), mesh = instanceMesh(t, f), first = [...mesh.instanceMatrix.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  mesh.dispose(); mesh.geometry.dispose();
  mesh.instanceMatrix.array[12] = .75; mesh.geometry.attributes.position.array[0] = .25;
  const second = [...mesh.instanceMatrix.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  mesh.instanceMatrix.array.fill(99); mesh.geometry.attributes.position.array.fill(99);
  await drain(f.renderer);
  for (const draws of [shadowDraws(f.device), colorDraws(f.device)])
    assert.deepEqual(draws.map(draw => instanceStream(draw)), [first, second]);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const Light of [T.DirectionalLight, T.SpotLight]) for (const type of [T.BasicShadowMap, T.PCFShadowMap])
test(`pinned SSAA retains queued camera, caster and ${Light.name} shadow values (${type})`, async t => {
  const f = await fixture(t, Light, type), pass = new SSAARenderPass(f.scene, f.camera);
  t.after(() => pass.dispose()); pass.sampleLevel = 1;
  const expected = [], render = f.renderer.render.bind(f.renderer);
  f.renderer.render = (scene, camera) => {
    const result = render(scene, camera);
    if (scene === f.scene) {
      // Compute the independent source shadow matrix after acceptance, exactly
      // as r186 WebGLShadowMap does, while the public state still has this pose.
      const published = f.light.shadow.matrix.elements.slice();
      f.light.shadow.updateMatrices(f.light);
      assert.deepEqual(f.light.shadow.matrix.elements, published, 'accepted source camera/matrix effects occur before render returns');
      expected.push({projection: camera.projectionMatrix.elements.map(Math.fround),
        modelView: new T.Matrix4().multiplyMatrices(camera.matrixWorldInverse, f.mesh.matrixWorld).elements.map(Math.fround),
        shadowView: new T.Matrix4().multiplyMatrices(f.light.shadow.camera.matrixWorldInverse, f.mesh.matrixWorld).elements.map(Math.fround),
        shadowProjection: f.light.shadow.camera.projectionMatrix.elements.map(Math.fround),
        shadowMatrix: f.light.shadow.matrix.elements.map(Math.fround),
        direction: new T.Vector3().setFromMatrixPosition(f.light.matrixWorld)
          .sub(new T.Vector3().setFromMatrixPosition(f.light.target.matrixWorld)).transformDirection(camera.matrixWorldInverse).toArray().map(Math.fround),
        color: f.light.color.toArray().map(value => Math.fround(value * f.light.intensity)),
        bias: Math.fround(f.light.shadow.bias), mapSize: f.light.shadow.mapSize.toArray()});
    }
    return result;
  };
  pass.render(f.renderer, f.write, f.read);
  f.camera.position.x = .4; f.mesh.position.x = .3; f.light.position.x = -2; f.light.target.position.y = .5;
  f.light.shadow.bias = .002; f.light.shadow.mapSize.set(32, 16); f.light.color.setRGB(.2, .4, .6);
  pass.render(f.renderer, f.write, f.read);
  assert.equal(expected.length, 4); assert.ok(f.renderer._drain, 'both source renders are accepted before draining');
  f.camera.position.x = 99; f.mesh.position.x = 99; f.light.position.x = 99; f.light.target.position.y = 99;
  f.light.color.setRGB(9, 9, 9); f.light.shadow.bias = 99; f.light.shadow.mapSize.set(64, 64);
  f.light.shadow.needsUpdate = true; f.renderer.shadowMap.needsUpdate = true;
  f.scene.clear(); f.renderer.shadowMap.enabled = false;
  await drain(f.renderer);
  const depthMaterial = new T.MeshDepthMaterial(); t.after(() => depthMaterial.dispose());
  const depthReflection = f.programs.compile(depthMaterial, f.mesh, {renderTarget: true}).program.reflection;
  const shadows = shadowDraws(f.device); assert.equal(shadows.length, expected.length);
  assert.deepEqual(shadows.map(draw => uniform(draw, depthReflection, 'modelViewMatrix')), expected.map(value => value.shadowView));
  assert.deepEqual(shadows.map(draw => uniform(draw, depthReflection, 'projectionMatrix')), expected.map(value => value.shadowProjection));
  const colors = colorDraws(f.device); assert.equal(colors.length, expected.length);
  f.programs.setLights([f.light, f.ambient]);
  const colorReflection = f.programs.compile(f.mesh.material, f.mesh, {shadows: true}).program.reflection;
  const prefix = Light === T.DirectionalLight ? 'directional' : 'spot';
  assert.deepEqual(colors.map(draw => uniform(draw, colorReflection, 'modelViewMatrix')), expected.map(value => value.modelView));
  assert.deepEqual(colors.map(draw => uniform(draw, colorReflection, 'projectionMatrix')), expected.map(value => value.projection));
  assert.deepEqual(colors.map(draw => uniform(draw, colorReflection, prefix === 'directional' ? 'directionalShadowMatrix' : 'spotLightMatrix')),
    expected.map(value => value.shadowMatrix));
  assert.deepEqual(colors.map(draw => field(draw, colorReflection, `${prefix}Lights`, 'direction')), expected.map(value => value.direction));
  assert.deepEqual(colors.map(draw => field(draw, colorReflection, `${prefix}Lights`, 'color')), expected.map(value => value.color));
  assert.deepEqual(colors.map(draw => field(draw, colorReflection, `${prefix}LightShadows`, 'shadowBias')[0]), expected.map(value => value.bias));
  assert.deepEqual(colors.map(draw => field(draw, colorReflection, `${prefix}LightShadows`, 'shadowMapSize')), expected.map(value => value.mapSize));
  assert.equal(f.light.shadow.needsUpdate, true); assert.equal(f.renderer.shadowMap.needsUpdate, true);
  assert.deepEqual(f.light.shadow.mapSize.toArray(), [64, 64], 'submission leaves newer public settings intact');
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('captured shadows retain off-camera caster geometry and original material through a depth override', async t => {
  const f = await fixture(t), offscreen = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial({side: T.DoubleSide}));
  offscreen.position.x = 4; offscreen.castShadow = true; f.scene.add(offscreen);
  const depth = new T.MeshDepthMaterial({side: T.FrontSide}); f.scene.overrideMaterial = depth;
  t.after(() => { offscreen.geometry.dispose(); offscreen.material.dispose(); depth.dispose(); });
  const position = offscreen.geometry.attributes.position, first = [...position.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  position.array[0] += .25; position.needsUpdate = true; const second = [...position.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  offscreen.position.x = 100; offscreen.material.side = T.FrontSide; position.array.fill(99); f.scene.remove(offscreen);
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), offscreenDraws = shadows.filter(draw => draw.pipeline.primitive.cullMode === 'none');
  assert.equal(shadows.length, 4); assert.equal(offscreenDraws.length, 2);
  assert.deepEqual(offscreenDraws.map(draw => [...new Float32Array(draw.contents.get(draw.streams.get(0)).buffer)].slice(0, first.length)), [first, second]);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

for (const [Light, type] of [[T.DirectionalLight, T.PCFShadowMap], [T.PointLight, T.PCFShadowMap],
  [T.DirectionalLight, T.VSMShadowMap], [T.SpotLight, T.VSMShadowMap]])
test(`pinned TAA composes its hold and accumulation draws with updating ${Light.name} shadows (${type})`, async t => {
  const f = await fixture(t, Light, type), pass = new TAARenderPass(f.scene, f.camera); pass.sampleLevel = 1;
  if (Light === T.PointLight) f.mesh.frustumCulled = false;
  t.after(() => pass.dispose());
  pass.render(f.renderer, f.write, f.read, .016); pass.accumulate = true;
  f.light.position.x = -1; pass.render(f.renderer, f.write, f.read, .016);
  assert.equal(pass.accumulateIndex, 2);
  f.light.castShadow = false; f.mesh.castShadow = false;
  await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, Light === T.PointLight ? 36 : 6);
  assert.equal(vsmDraws(f.device).length, type === T.VSMShadowMap ? 12 : 0);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('queued replacement shadows retain each accepted public map owner and light camera', async t => {
  const f = await fixture(t), first = f.light.shadow;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const firstView = new T.Matrix4().multiplyMatrices(first.camera.matrixWorldInverse, f.mesh.matrixWorld).elements.map(Math.fround);
  f.light.shadow = new T.DirectionalLight().shadow; const second = f.light.shadow;
  second.mapSize.set(32, 8); f.light.position.x = -3;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  const secondView = new T.Matrix4().multiplyMatrices(second.camera.matrixWorldInverse, f.mesh.matrixWorld).elements.map(Math.fround);
  t.after(() => first.dispose()); f.light.position.x = 99;
  await drain(f.renderer);
  assert.ok(first.map); assert.ok(second.map); assert.notEqual(first.map, second.map);
  assert.deepEqual([first.map.width, first.map.height], [16, 16]);
  assert.deepEqual([second.map.width, second.map.height], [32, 8]);
  const depth = new T.MeshDepthMaterial(); t.after(() => depth.dispose());
  const reflection = f.programs.compile(depth, f.mesh, {renderTarget: true}).program.reflection;
  assert.deepEqual(shadowDraws(f.device).map(draw => uniform(draw, reflection, 'modelViewMatrix')), [firstView, secondView]);
});

test('wireframe source overrides retain triangle-index uploads for the original solid shadow material', async t => {
  const f = await fixture(t), override = new T.MeshBasicMaterial({wireframe: true});
  t.after(() => override.dispose()); f.scene.overrideMaterial = override;
  const index = f.mesh.geometry.index, first = [...index.array];
  renderThreePassScene(f.renderer, f.scene, f.camera);
  index.array.set([0, 1, 2, 1, 2, 3]); index.needsUpdate = true; const second = [...index.array];
  renderThreePassScene(f.renderer, f.scene, f.camera); index.array.fill(0);
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), colors = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 1);
  assert.equal(shadows.length, 2); assert.equal(colors.length, 2);
  assert.ok(shadows.every(draw => draw.pipeline.primitive.topology === 'triangle-list'));
  assert.ok(colors.every(draw => draw.pipeline.primitive.topology === 'line-list'));
  assert.deepEqual(shadows.map(draw => [...new Uint16Array(draw.contents.get(draw.index.buffer).buffer)].slice(0, 6)), [first, second]);
  assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const Type of [T.Line, T.LineSegments, T.LineLoop, T.Points])
for (const Light of [T.DirectionalLight, T.PointLight])
test(`pinned SSAA preserves queued ${Type.name} ${Light.name} shadow inputs`, async t => {
  const f = await fixture(t, Light), geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, .5, 0, 0, 1, 0, 0], 3));
  geometry.setDrawRange(1, 2);
  const material = Type === T.Points ? new T.PointsMaterial({sizeAttenuation: false}) : new T.LineBasicMaterial();
  const object = new Type(geometry, material); object.castShadow = true; object.frustumCulled = false;
  f.scene.remove(f.mesh); f.scene.add(object); f.mesh = object;
  const pass = new SSAARenderPass(f.scene, f.camera); pass.sampleLevel = 1;
  t.after(() => { pass.dispose(); geometry.dispose(); material.dispose(); });
  const expected = [], render = f.renderer.render.bind(f.renderer);
  f.renderer.render = (scene, camera) => {
    const result = render(scene, camera);
    if (scene === f.scene) expected.push(...sourceShadowInputs(f));
    return result;
  };
  const position = geometry.attributes.position, first = [...position.array];
  pass.render(f.renderer, f.write, f.read);
  position.array[0] = -.75; position.array[1] = 900; position.addUpdateRange(0, 1); position.needsUpdate = true;
  object.position.x = .25; pass.render(f.renderer, f.write, f.read);
  const second = first.slice(); second[0] = -.75;
  position.array.fill(99); geometry.index?.array.fill(0); object.position.set(99, 99, 99); geometry.setDrawRange(0, 0); f.scene.clear();
  geometry.dispose(); material.dispose();
  await drain(f.renderer);
  const shadows = shadowDraws(f.device), faces = Light === T.PointLight ? 6 : 1;
  assert.equal(shadows.length, 4 * faces); assert.equal(expected.length, shadows.length);
  shadows.forEach((draw, index) => assertShadowProgram(draw, expected[index]));
  assert.deepEqual(shadows.map(positionStream), [first, second].flatMap(value => Array.from({length: 2 * faces}, () => value)));
  const topology = Type === T.Points ? 'triangle-list' : Type === T.LineSegments ? 'line-list' : 'line-strip';
  assert.ok(shadows.every(draw => draw.pipeline.primitive.topology === topology));
  const args = Type === T.Points ? [6, 2, 0, 1] : Type === T.LineLoop ? [3, 1, 0, 0, 0] : [2, 1, 1, 0];
  assert.ok(shadows.every(draw => JSON.stringify(draw.args) === JSON.stringify(args)));
  if (Type === T.LineLoop) for (const draw of shadows)
    assert.deepEqual([...new Uint16Array(draw.contents.get(draw.index.buffer).buffer)].slice(0, 3), [1, 2, 1]);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

for (const override of [false, true])
test(`queued wireframe casters preserve source edge versions${override ? ' under a solid scene override' : ''}`, async t => {
  const f = await fixture(t), material = f.mesh.material; material.wireframe = true; f.mesh.frustumCulled = false;
  if (override) { f.scene.overrideMaterial = new T.MeshBasicMaterial(); t.after(() => f.scene.overrideMaterial?.dispose()); }
  const geometry = f.mesh.geometry, index = geometry.index;
  geometry.clearGroups(); geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 0); geometry.setDrawRange(1, 4);
  f.mesh.material = [material];
  const expected = [], capture = () => {
    expected.push([...index.array]); renderThreePassScene(f.renderer, f.scene, f.camera);
  };
  capture(); index.array.set([0, 1, 2, 1, 2, 3]); index.needsUpdate = true; capture();
  // Wireframe indices are cached by index.version, independently of the raw
  // triangle-index upload history and later unrequested CPU mutations.
  index.array.fill(0); renderThreePassScene(f.renderer, f.scene, f.camera); expected.push(expected.at(-1));
  material.wireframe = false; geometry.setDrawRange(0, 0); f.scene.clear(); geometry.dispose();
  await drain(f.renderer);
  const shadows = shadowDraws(f.device);
  assert.equal(shadows.length, 6); assert.ok(shadows.every(draw => draw.pipeline.primitive.topology === 'line-list'));
  const edges = values => values.flatMap((value, i) => i % 3 ? [] :
    [value, values[i + 1], values[i + 1], values[i + 2], values[i + 2], value]);
  assert.deepEqual(shadows.map(draw => [...new Uint16Array(draw.contents.get(draw.index.buffer).buffer)].slice(0, 12)),
    expected.flatMap(value => [edges(value), edges(value)]));
  assert.deepEqual(shadows.map(draw => draw.args.slice(0, 3)), Array.from({length: 3}, () => [[4, 1, 2], [4, 1, 6]]).flat());
  const colors = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 1);
  assert.ok(colors.every(draw => draw.pipeline.primitive.topology === (override ? 'triangle-list' : 'line-list')));
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('VSM captures the accepted index order of receiver-only points', async t => {
  const f = await fixture(t, T.DirectionalLight, T.VSMShadowMap);
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  geometry.setIndex([2, 0, 1]);
  const points = new T.Points(geometry, new T.PointsMaterial({sizeAttenuation: false}));
  points.receiveShadow = true;
  f.scene.remove(f.mesh); f.scene.add(points);
  t.after(() => { geometry.dispose(); points.material.dispose(); });
  renderThreePassScene(f.renderer, f.scene, f.camera);
  points.receiveShadow = false;
  geometry.index.array.fill(0); geometry.index.needsUpdate = true;
  await drain(f.renderer);
  assert.deepEqual(shadowDraws(f.device).map(draw => draw.args), [[6, 1, 0, 2], [6, 2, 0, 0]]);
  assert.equal(vsmDraws(f.device).length, 2);
});

test('VSM captured passes retain receiver-only wireframes and ignore sprite shadow flags', async t => {
  const f = await fixture(t, T.DirectionalLight, T.VSMShadowMap);
  f.mesh.castShadow = false; f.mesh.receiveShadow = true; f.mesh.material.wireframe = true;
  const sprite = new T.Sprite(new T.SpriteMaterial()); sprite.castShadow = sprite.receiveShadow = true; sprite.visible = false;
  const group = new T.Group(); group.castShadow = group.receiveShadow = true;
  f.scene.add(sprite, group); t.after(() => sprite.material.dispose());
  const pass = new TAARenderPass(f.scene, f.camera); pass.sampleLevel = 0; t.after(() => pass.dispose());
  pass.render(f.renderer, f.write, f.read, .016); await drain(f.renderer);
  const shadows = shadowDraws(f.device); assert.ok(shadows.length > 0);
  assert.ok(shadows.every(draw => draw.pipeline.primitive.topology === 'line-list'));
  assert.equal(vsmDraws(f.device).length, shadows.length * 2);
  assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
});

test('queued shadow-frustum tests retain the accepted geometry bounding spheres', async t => {
  const f = await fixture(t);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.mesh.geometry.boundingSphere.center.set(1000, 0, 0);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  f.mesh.geometry.boundingSphere.center.set(-1000, 0, 0);
  await drain(f.renderer);
  assert.equal(shadowDraws(f.device).length, 1, 'only the first accepted sphere intersects the light frustum');
  assert.equal(colorDraws(f.device).length, 1);
});

test('accepted reversed-depth shadows publish the source camera convention and keep the queued depth pipeline', async t => {
  const f = await fixture(t); f.renderer.reversedDepthBuffer = true;
  renderThreePassScene(f.renderer, f.scene, f.camera);
  assert.equal(f.light.shadow.camera.reversedDepth, true);
  const expected = f.light.shadow.matrix.elements.slice();
  f.renderer.reversedDepthBuffer = false;
  await drain(f.renderer);
  assert.ok(shadowDraws(f.device).every(draw => draw.pipeline.depthStencil.depthCompare === 'greater-equal'));
  assert.deepEqual(f.light.shadow.matrix.elements, expected);
});

test('point shadows refuse ambiguous sizes before retaining samples', async t => {
  const f = await fixture(t);
  const points = new T.Points(f.mesh.geometry, new T.PointsMaterial());
  const wide = new T.Points(f.mesh.geometry, new T.PointsMaterial({size: 3, sizeAttenuation: false}));
  points.castShadow = true; f.scene.add(points);
  t.after(() => { points.material.dispose(); wide.material.dispose(); });
  const refused = () => {
    assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), /one-pixel point materials/);
    assert.equal(f.renderer._pending.length, 0);
    assert.equal(f.renderer._passInstances.pendingBytes, 0);
  };
  refused(); // perspective attenuation
  points.material.sizeAttenuation = false;
  f.renderer.setPixelRatio(2); refused();
  f.renderer.setPixelRatio(1); points.material.size = 3; refused();
  points.material.size = 1; f.scene.add(wide); refused();
});

for (const queued of [false, true])
test(`point shadows account for a previous wide draw after removal (queued=${queued})`, async t => {
  const f = await fixture(t);
  const wide = new T.Points(f.mesh.geometry, new T.PointsMaterial({size: 3, sizeAttenuation: false}));
  const unit = new T.Points(f.mesh.geometry, new T.PointsMaterial({sizeAttenuation: false}));
  t.after(() => { wide.material.dispose(); unit.material.dispose(); });
  f.scene.remove(f.mesh); f.scene.add(wide);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  if (!queued) await drain(f.renderer);
  f.scene.remove(wide); f.scene.add(unit); unit.castShadow = true;
  if (queued) {
    renderThreePassScene(f.renderer, f.scene, f.camera);
    await assert.rejects(drain(f.renderer), /previous point draw/);
  } else assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), /previous point draw/);
  assert.equal(f.renderer._pending.length, 0);
  assert.equal(f.renderer._materialCaptureValues, 0);
});

test('required shadow capture refuses unproven histories and hooks before resource retention', async t => {
  for (const mutate of [f => { f.mesh.material.clippingPlanes = [new T.Plane(new T.Vector3(1, 0, 0), 0)]; },
    f => { f.mesh.onBeforeShadow = () => {}; },
    f => {
      const points = new T.Points(f.mesh.geometry, new T.PointsMaterial()); points.castShadow = true;
      points.onAfterShadow = () => {};
      f.scene.add(points); t.after(() => points.material.dispose());
    },
    f => {
      f.renderer.shadowMap.type = T.VSMShadowMap;
      const points = new T.Points(f.mesh.geometry, new T.PointsMaterial()); points.receiveShadow = true;
      points.onBeforeShadow = () => {};
      f.scene.add(points); t.after(() => points.material.dispose());
    },
    f => { f.mesh.customDepthMaterial = new T.MeshDepthMaterial(); t.after(() => f.mesh.customDepthMaterial.dispose()); },
    f => { f.mesh.material.map = mappedTexture(t, [255, 255, 255, 255]); f.mesh.material.map.onUpdate = () => {}; }]) {
    const f = await fixture(t); mutate(f);
    assert.throws(() => renderThreePassScene(f.renderer, f.scene, f.camera), {code: 'F3D_RENDERER_UNSUPPORTED'});
    assert.equal(f.renderer._pending.length, 0); assert.equal(f.renderer._targets.size, 0);
    assert.equal(f.renderer._materialCaptureValues, 0); assert.equal(f.renderer._passInstances.pendingBytes, 0);
  }
});

test('non-shadowFrame overrideMaterial pass scans and prepares textured shadow-caster maps before shadow preparation', async t => {
  const f = await fixture(t);
  const tex = mappedTexture(t, [255, 255, 255, 255]);
  f.mesh.material.map = tex;
  f.mesh.material.alphaTest = 0.5;
  const normalOverride = new T.MeshNormalMaterial();
  t.after(() => normalOverride.dispose());
  f.scene.overrideMaterial = normalOverride;
  f.renderer.setRenderTarget(f.write);
  f.renderer.render(f.scene, f.camera);
  await drain(f.renderer);
  assert.ok(shadowDraws(f.device).length >= 1, 'shadow caster must submit depth draw');
  const targetDraws = f.device.snapshots.flat().filter(draw => draw.pipeline.fragment.targets.length === 1);
  assert.ok(targetDraws.length >= 1, 'overrideMaterial color pass must submit draw');
});
