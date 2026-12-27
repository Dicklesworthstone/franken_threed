/** Source WebGL ArrayCamera ordering, public callbacks and physical viewports
 * through the real scene bridge. Browser coverage verifies rendered pixels. */
import assert from 'node:assert/strict';
import test from 'node:test';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {parse} from 'acorn';
import {simple} from 'acorn-walk';
import * as T from '../../upstream/three.js/build/three.module.js';
import {WebGLRenderList} from '../../upstream/three.js/src/renderers/webgl/WebGLRenderLists.js';
import {WebGLState} from '../../upstream/three.js/src/renderers/webgl/WebGLState.js';
import {WebGLBackground} from '../../upstream/three.js/src/renderers/webgl/WebGLBackground.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {createThreeProgramTransmission} from './three_program_transmission.mjs';
import {transformThreePostProcessing} from './postprocessing_contracts.mjs';
import {captureThreePassState, finishThreePassState, getThreePassState, renderThreePassScene} from './three_pass_state.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function fixture(t, parameters = {}) {
  const device = geometryDevice(); device.features = new Set();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    return texture;
  };
  device.createSampler = desc => ({...desc});
  device.createRenderPipeline = desc => ({...desc, getBindGroupLayout: () => ({})});
  device.queue.writeTexture = () => {};
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = encode();
    return {...encoder, beginRenderPass(desc) {
      const pass = encoder.beginRenderPass(desc), record = device.passes.at(-1);
      return {...pass, setViewport(...viewport) { record.viewport = viewport; },
        setScissorRect(...scissor) { record.scissor = scissor; }};
    }};
  };
  let configured, acquisitions = 0;
  const canvas = {width: 60, height: 40, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {}, getCurrentTexture() {
      acquisitions++; return device.createTexture({size: [canvas.width, canvas.height], format: configured.format, usage: 16});
    },
  })};
  const Renderer = createWebGLRendererClass(T), renderer = new Renderer({canvas, device, ...parameters});
  renderer.setSize(60, 40, false); t.after(() => renderer.dispose());
  const children = [-1, 1].map((x, i) => {
    const camera = new T.PerspectiveCamera(50, .75, .1, 50);
    camera.name = String(i); camera.position.set(x, 0, 4); camera.lookAt(0, 0, 0); camera.updateMatrixWorld();
    camera.viewport = new T.Vector4(i * 30, 0, 30, 40); return camera;
  });
  const camera = new T.ArrayCamera(children); camera.position.z = 4;
  return {renderer, device, camera, scene: new T.Scene(), acquired: () => acquisitions};
}
function mesh(scene, color, order, material = null) {
  const object = new T.Mesh(new T.BoxGeometry(.6, .6, .6), material ?? new T.MeshBasicMaterial({color}));
  object.name = String(order); object.renderOrder = order; scene.add(object); return object;
}
const snapshots = d => d.snapshots.flat().filter(s => s.streams.has(0));
const drawPasses = d => d.passes.filter(p => p.draws.some(s => s.streams.has(0)));
function packet(draw) {
  const group = draw.groups.get(0), buffer = group.group.entries[0].resource.buffer;
  const layout = group.group.layout.entries[0].buffer;
  const bytes = draw.contents.get(buffer), offset = group.offsets[0] ??
    (layout.type === 'read-only-storage' ? draw.args.at(-1) * layout.minBindingSize : 0);
  return new Float32Array(bytes.buffer, bytes.byteOffset + offset);
}
const color = draw => Array.from(packet(draw).slice(16, 19));
const render = async f => { f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU(); };

test('WebGL ArrayCamera draws camera-major with one clear and final child public matrices', async t => {
  const f = fixture(t), red = mesh(f.scene, 0xff0000, 1), blue = mesh(f.scene, 0x0000ff, 2);
  await f.renderer.compileAsync(f.scene, f.camera); await render(f);
  assert.deepEqual(snapshots(f.device).map(color), [[1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]]);
  assert.deepEqual(drawPasses(f.device).map(p => p.viewport), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1]]);
  assert.equal(f.device.passes.filter(p => p.desc.colorAttachments[0].loadOp === 'clear').length, 1);
  assert.equal(f.acquired(), 1); assert.equal(f.renderer.info.f3d.nativeDrawCalls, 4);
  for (const object of [red, blue]) assert.deepEqual(object.modelViewMatrix.elements,
    new T.Matrix4().multiplyMatrices(f.camera.cameras[1].matrixWorldInverse, object.matrixWorld).elements);
});

test('WebGL parent frustum and layers build one list; child layers filter without reculling', async t => {
  const f = fixture(t); f.camera.layers.enable(1); f.camera.layers.enable(2);
  f.camera.cameras[0].layers.set(1); f.camera.cameras[1].layers.set(2);
  f.camera.cameras[1].position.x = 20; f.camera.cameras[1].updateMatrixWorld();
  const red = mesh(f.scene, 0xff0000, 1); red.layers.set(1);
  const blue = mesh(f.scene, 0x0000ff, 2); blue.layers.set(2);
  const outside = mesh(f.scene, 0x00ff00, 3); outside.position.x = 20; outside.layers.set(2);
  const excluded = mesh(f.scene, 0xffff00, 4); excluded.layers.set(3);
  await render(f);
  assert.deepEqual(snapshots(f.device).map(color), [[1, 0, 0], [0, 0, 1]]);
});

test('WebGL physical child viewports ignore canvas DPR and retain target/scissor coordinates', async t => {
  const f = fixture(t); mesh(f.scene, 0xff0000, 1); f.renderer.setPixelRatio(2);
  f.camera.cameras[0].viewport.set(1.4, 2.4, 20.6, 15.6); f.camera.cameras[1].viewport.set(30, 10, 25, 25);
  await render(f);
  assert.deepEqual(drawPasses(f.device).map(p => p.viewport), [[1, 63, 20, 15, 0, 1], [30, 45, 25, 25, 0, 1]]);
  const target = new T.WebGLRenderTarget(80, 50); t.after(() => target.dispose());
  target.scissor.set(3, 4, 60, 30); target.scissorTest = true; f.renderer.setRenderTarget(target);
  const offset = f.device.passes.length; await render(f);
  const passes = drawPasses({passes: f.device.passes.slice(offset)});
  assert.deepEqual(passes.map(p => p.viewport), [[1, 33, 20, 15, 0, 1], [30, 15, 25, 25, 0, 1]]);
  assert.ok(passes.every(p => p.scissor.join(',') === '3,16,60,30'));
  assert.deepEqual(f.renderer.getViewport(new T.Vector4()).toArray(), [0, 0, 60, 40]);
});

test('owned WebGL rows preserve child rectangles, clipped scissor and mirrored shader winding', async t => {
  const f = fixture(t, {preserveDrawingBuffer: true});
  const material = new T.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'void main() { gl_FragColor = vec4(gl_FragCoord.y / 40.0, 0.0, 0.0, 1.0); }',
  });
  const object = mesh(f.scene, 0, 1, material);
  t.after(() => { material.dispose(); object.geometry.dispose(); });
  object.scale.x = -1;
  f.camera.cameras[0].viewport.set(1, 2, 20, 15);
  f.camera.cameras[1].viewport.set(30, 10, 25, 25);
  f.renderer.setScissor(3, -2, 51, 32); f.renderer.setScissorTest(true);
  await render(f);
  const passes = drawPasses(f.device);
  assert.deepEqual(passes.map(p => p.viewport), [[1, 2, 20, 15, 0, 1], [30, 10, 25, 25, 0, 1]]);
  for (const pass of passes) {
    assert.deepEqual(pass.scissor, [3, 0, 51, 30]);
    const {primitive, vertex, fragment} = pass.draws[0].pipeline;
    assert.equal(primitive.frontFace, 'ccw', 'reflected storage and negative determinant cancel');
    assert.match(vertex.module.code, /out\.f3d_position\.y = -out\.f3d_position\.y/);
    assert.match(fragment.module.code, /f3d_FragCoord = input\.f3d_frag_position;/);
  }
});

test('empty WebGL arrays clear without native parent fallback or source object cache updates', async t => {
  const f = fixture(t), object = mesh(f.scene, 0xff0000, 1); object.frustumCulled = false;
  object.modelViewMatrix.elements[12] = 123; f.camera.cameras = []; await render(f);
  assert.equal(snapshots(f.device).length, 0); assert.equal(f.device.passes.length, 1);
  assert.equal(object.modelViewMatrix.elements[12], 123);
});

test('overlapping WebGL views retain view-major double-sided passes and source version increments', async t => {
  const f = fixture(t), material = new T.MeshBasicMaterial({color: 0xff0000, transparent: true, opacity: .5,
    side: T.DoubleSide, forceSinglePass: false});
  mesh(f.scene, 0, 1, material); f.camera.cameras[1].viewport.copy(f.camera.cameras[0].viewport);
  await f.renderer.compileAsync(f.scene, f.camera); const version = material.version; await render(f);
  assert.deepEqual(snapshots(f.device).map(d => d.pipeline.primitive.cullMode), ['front', 'back', 'front', 'back']);
  assert.equal(material.version - version, 4); assert.equal(material.side, T.DoubleSide);
});

test('program callbacks receive original children in camera-major order after matrix updates', async t => {
  const f = fixture(t), trace = [];
  const material = new T.ShaderMaterial({uniforms: {tint: {value: new T.Vector3(1, 0, 0)}},
    vertexShader: 'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader: 'uniform vec3 tint;void main(){gl_FragColor=vec4(tint,1.0);}'});
  for (let i = 1; i <= 2; i++) {
    const object = mesh(f.scene, 0, i, material);
    object.onBeforeRender = (renderer, scene, camera) => {
      assert.equal(renderer, f.renderer); assert.equal(scene, f.scene);
      assert.equal(camera, f.camera.cameras[Number(camera.name)]); trace.push(`before:${camera.name}:${object.name}`);
      material.uniforms.tint.value.set(Number(camera.name), i / 2, 0);
      material.uniformsNeedUpdate = true;
    };
    object.onAfterRender = (_, __, camera) => {
      assert.equal(material.uniformsNeedUpdate, false); trace.push(`after:${camera.name}:${object.name}`);
    };
  }
  material.onBeforeRender = (_, __, camera, ___, object) => {
    assert.deepEqual(object.modelViewMatrix.elements, new T.Matrix4().multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld).elements);
    trace.push(`material:${camera.name}:${object.name}`);
  };
  await render(f);
  assert.deepEqual(trace, ['0', '1'].flatMap(camera => ['1', '2'].flatMap(object =>
    ['before', 'material', 'after'].map(event => `${event}:${camera}:${object}`))));
  assert.equal(snapshots(f.device).length, 4);
  assert.equal(f.renderer.info.f3d.nativeDrawCalls, 4);
});

test('callbacks change later object and child layer decisions at their source draw boundaries', async t => {
  const f = fixture(t), trace = [];
  f.camera.layers.enable(1);
  const material = new T.ShaderMaterial({
    vertexShader: 'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader: 'void main(){gl_FragColor=vec4(1.0,0.0,0.0,1.0);}',
  });
  const trigger = mesh(f.scene, 0, 1, material), revealed = mesh(f.scene, 0, 2, material), hidden = mesh(f.scene, 0, 3, material);
  trigger.layers.enable(1); revealed.layers.set(1);
  for (const object of [trigger, revealed, hidden]) object.onBeforeRender = (_, __, camera) => {
    trace.push(`${camera.name}:${object.name}`);
    if (object !== trigger) return;
    revealed.layers.set(Number(camera.name)); hidden.layers.set(camera.name === '0' ? 1 : 0);
    f.camera.cameras[1].layers.set(1);
  };
  await render(f);
  assert.deepEqual(trace, ['0:1', '0:2', '1:1', '1:2']);
  assert.equal(snapshots(f.device).length, 4);
  assert.equal(f.renderer.info.f3d.nativeDrawCalls, 4);
});

test('later child identity, viewport and projection are read after previous view callbacks', async t => {
  const f = fixture(t), cameras = f.camera.cameras, first = cameras[0], trace = [];
  const replacement = new T.PerspectiveCamera(67, 17 / 11, .2, 70);
  replacement.name = 'replacement'; replacement.position.set(-.4, .7, 6); replacement.lookAt(0, 0, 0); replacement.updateMatrixWorld();
  replacement.viewport = new T.Vector4(7, 5, 17, 11);
  const appended = new T.PerspectiveCamera(); appended.name = 'not-this-render';
  const material = new T.ShaderMaterial({
    vertexShader: 'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader: 'void main(){gl_FragColor=vec4(1.0,0.0,0.0,1.0);}',
  });
  const trigger = mesh(f.scene, 0, 1, material), solid = mesh(f.scene, 0x00ff00, 2);
  trigger.onBeforeRender = (_, __, child) => trace.push(child.name);
  trigger.onAfterRender = (_, __, child) => {
    if (child !== first) return;
    cameras[1] = replacement; cameras.push(appended);
    // Upstream retains the original array and initial length for this loop.
    f.camera.cameras = [appended];
  };
  await render(f);
  assert.deepEqual(trace, ['0', 'replacement']);
  assert.deepEqual(drawPasses(f.device).map(p => p.viewport), [[0, 0, 30, 40, 0, 1], [7, 24, 17, 11, 0, 1]]);
  assert.equal(snapshots(f.device).length, 4);
  const expected = new T.Matrix4().multiplyMatrices(replacement.projectionMatrix, replacement.matrixWorldInverse);
  for (let column = 0; column < 4; column++) expected.elements[column * 4 + 2] =
    .5 * (expected.elements[column * 4 + 2] + expected.elements[column * 4 + 3]);
  expected.multiply(solid.matrixWorld);
  assert.deepEqual(packet(snapshots(f.device)[3]).slice(0, 16), new Float32Array(expected.elements));
  assert.deepEqual(solid.modelViewMatrix.elements,
    new T.Matrix4().multiplyMatrices(replacement.matrixWorldInverse, solid.matrixWorld).elements);
});

test('viewport-less children inherit the same point-sprite dimensions used for submission', async t => {
  for (const firstDraws of [true, false]) {
    const f = fixture(t), geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute([0, 0, 0], 3));
    const points = new T.Points(geometry, new T.PointsMaterial({size: 7, sizeAttenuation: false}));
    points.frustumCulled = false; f.scene.add(points);
    f.camera.cameras[0].viewport.set(3, 4, 20, 12); delete f.camera.cameras[1].viewport;
    if (!firstDraws) f.camera.cameras[0].layers.set(1);
    await render(f);
    const draws = snapshots(f.device);
    assert.equal(draws.length, firstDraws ? 2 : 1);
    assert.deepEqual(drawPasses(f.device).map(p => p.viewport), draws.map(() => [3, 24, 20, 12, 0, 1]));
    for (const draw of draws) {
      // The compiler's internal target vec4 is the last field of its reflected
      // uniform block; the public packet records the actual bytes submitted.
      const size = draw.groups.get(0).group.layout.entries[0].buffer.minBindingSize;
      assert.deepEqual(Array.from(packet(draw).slice(size / 4 - 4, size / 4)), [60, 40, 20, 12]);
    }
  }
});

test('later view callbacks cannot rewrite fixed draws captured for an earlier view', async t => {
  const f = fixture(t), captured = [];
  const material = new T.ShaderMaterial({
    vertexShader: 'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader: 'void main(){gl_FragColor=vec4(1.0,0.0,0.0,1.0);}',
  });
  const trigger = mesh(f.scene, 0, 1, material), solid = mesh(f.scene, 0x00ff00, 2);
  trigger.onBeforeRender = (_, __, child) => {
    solid.position.x = child.name === '0' ? -.4 : .7; solid.updateMatrixWorld();
    const expected = new T.Matrix4().multiplyMatrices(child.projectionMatrix, child.matrixWorldInverse);
    for (let column = 0; column < 4; column++) expected.elements[column * 4 + 2] =
      .5 * (expected.elements[column * 4 + 2] + expected.elements[column * 4 + 3]);
    captured.push(new Float32Array(expected.multiply(solid.matrixWorld).elements));
  };
  await render(f);
  const draws = snapshots(f.device);
  assert.equal(draws.length, 4); assert.equal(captured.length, 2);
  assert.deepEqual(packet(draws[1]).slice(0, 16), captured[0]);
  assert.deepEqual(packet(draws[3]).slice(0, 16), captured[1]);
  assert.equal(solid.matrixWorld.elements[12], .7);
});

const transmissionPasses = device => drawPasses(device).filter(pass => pass.desc.label === 'f3d-program-transmission');
const sampledTextures = draw => [...draw.groups.values()].flatMap(({group}) => group.entries ?? [])
  .map(entry => entry.resource?.texture).filter(Boolean);

let maskPasses, transmissionSource;
async function sourceMaskPasses() {
  if (maskPasses) return maskPasses;
  const url = new URL('../../upstream/three.js/examples/jsm/postprocessing/MaskPass.js', import.meta.url);
  const source = await readFile(url, 'utf8');
  const code = transformThreePostProcessing(source, {name: 'MaskPass.js', transform: true,
    sourceHash: 'sha256:' + createHash('sha256').update(source).digest('hex')});
  const resolved = code.replace(/from '([^']+)'/g, (_, specifier) => `from ${JSON.stringify(specifier === 'three'
    ? new URL('../../upstream/three.js/build/three.module.js', import.meta.url).href : new URL(specifier, url).href)}`);
  return maskPasses = import('data:text/javascript;base64,' + Buffer.from(resolved).toString('base64'));
}
function traceTransmissionCallbacks(scene, read, write, events) {
  for (const object of scene.children.filter(object => object.isMesh)) object.onBeforeRender = (renderer, _scene, camera) => {
    const target = renderer.getRenderTarget(), transmission = target !== read && target !== write;
    events.push([transmission, object.name, object.material.side, camera.viewport === undefined, target?.stencilBuffer]);
  };
}
function maskedTransmissionFixture(t, stencil) {
  const f = fixture(t, {stencil}); f.camera = f.camera.cameras[0];
  mesh(f.scene, 0xff0000, 0); mesh(f.scene, 0, 1, new T.MeshPhysicalMaterial({transmission: .5, side: T.DoubleSide}));
  f.read = new T.WebGLRenderTarget(60, 40, {stencilBuffer: true});
  f.read.scissor.set(3, 4, 8, 9); f.read.scissorTest = true; f.write = f.read.clone();
  t.after(() => { f.read.dispose(); f.write.dispose(); });
  f.callbacks = []; return f;
}
async function sourceTransmissionOracle(f, stencil) {
  // Extract the pinned functions unchanged: their actual target options, clear,
  // object callbacks and side changes execute against the actual WebGLState.
  // Only native framebuffer/draw calls are recorded; no second pass algorithm.
  if (!transmissionSource) {
    const source = await readFile(new URL('../../upstream/three.js/src/renderers/WebGLRenderer.js', import.meta.url), 'utf8');
    const names = new Set(['renderTransmissionPass', 'renderObjects', 'renderObject']), functions = [];
    simple(parse(source, {ecmaVersion: 'latest', sourceType: 'module'}), {FunctionDeclaration(node) {
      if (names.has(node.id?.name)) functions.push(source.slice(node.start, node.end));
    }});
    assert.equal(functions.length, 3);
    transmissionSource = new Function('scope', `let {_this, currentRenderState, extensions, capabilities, stencil,
      WebGLRenderTarget, HalfFloatType, UnsignedByteType, LinearMipmapLinearFilter, ColorManagement,
      NoToneMapping, DoubleSide, BackSide, FrontSide, _currentViewport, _currentClearColor, _currentClearAlpha,
      _renderBackground, background, _clippingEnabled, clipping, textures, _nodesHandler} = scope;
      ${functions.join('\n')}\nreturn {renderTransmissionPass, renderObjects};`);
  }
  const scene = f.scene.clone(true), camera = f.camera.clone(), callbacks = [], draws = [], clears = [], main = [];
  camera.viewport = f.camera.viewport?.clone(); camera.updateMatrixWorld(); scene.updateMatrixWorld();
  for (const object of scene.children.filter(object => object.isMesh)) object.material = object.material.clone();
  traceTransmissionCallbacks(scene, f.read, f.write, callbacks);
  const items = scene.children.filter(object => object.isMesh).map(object => ({object, geometry: object.geometry, material: object.material, group: null}));
  const opaque = items.filter(item => !item.material.transmission), transmissive = items.filter(item => item.material.transmission);
  const values = {color: true, depth: true, depthTest: true, stencilTest: false, stencilMask: 0xffffffff}, constants = new Map();
  const gl = new Proxy({
    ALWAYS: T.AlwaysStencilFunc, EQUAL: T.EqualStencilFunc, NEVER: T.NeverStencilFunc, KEEP: T.KeepStencilOp, REPLACE: T.ReplaceStencilOp,
    colorMask(value) { values.color = value; }, depthMask(value) { values.depth = value; },
    clearColor(...value) { values.clearColor = value; },
    stencilMask(value) { values.stencilMask = value; }, clearStencil(value) { values.stencilClear = value; },
    stencilFunc(func, reference, mask) { Object.assign(values, {func, reference, mask}); },
    enable(cap) { if (cap === gl.STENCIL_TEST) values.stencilTest = true; if (cap === gl.DEPTH_TEST) values.depthTest = true; },
    disable(cap) { if (cap === gl.STENCIL_TEST) values.stencilTest = false; if (cap === gl.DEPTH_TEST) values.depthTest = false; },
    createTexture: () => ({}),
    getParameter(name) { return name === gl.VERSION ? 'WebGL 2.0' : name === gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS ? 16 : [0, 0, 60, 40]; },
  }, {get(object, key) {
    if (key in object) return object[key];
    if (/^[A-Z_0-9]+$/.test(key)) { if (!constants.has(key)) constants.set(key, 0x10000 + constants.size); return constants.get(key); }
    return () => {};
  }});
  const state = WebGLState(gl, {get: () => null});
  let target = null, inTransmission = false, currentClear = null;
  const raster = () => ({colorWrite: values.color, depthWrite: values.depth && values.depthTest,
    stencil: target?.stencilBuffer && values.stencilTest ? {
      compare: new Map([[gl.ALWAYS, 'always'], [gl.EQUAL, 'equal'], [gl.NEVER, 'never']]).get(values.func),
      reference: values.reference, readMask: values.mask & 0xff, writeMask: values.stencilMask & 0xff,
    } : null});
  const renderer = {
    state, getContext: () => gl, transmissionResolutionScale: 1, toneMapping: T.NoToneMapping,
    outputColorSpace: T.SRGBColorSpace, xr: {getEnvironmentBlendMode: () => null},
    autoClear: f.renderer.autoClear, autoClearColor: f.renderer.autoClearColor,
    autoClearDepth: f.renderer.autoClearDepth, autoClearStencil: f.renderer.autoClearStencil,
    getRenderTarget: () => target, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0,
    setRenderTarget(value) { target = value; },
    getClearColor(value) { return value.copy(background.getClearColor()); }, getClearAlpha: () => background.getClearAlpha(),
    setClearColor(value, opacity) { background.setClearColor(value, opacity); },
    clear(color = true, depth = true, stencil = true) {
      if (depth) state.buffers.depth.setMask(true);
      if (stencil) state.buffers.stencil.setMask(0xffffffff);
      if (inTransmission) {
        // Normalize successive native clears with no intervening draw. The
        // source itself decides masks, colors and whether each clear happens.
        if (!currentClear) clears.push(currentClear = {colorClear: false, colorValue: null, depthClear: false,
          stencil: target.stencilBuffer ? {value: values.stencilClear & 0xff, mask: 0} : null, scissor: target.scissorTest});
        if (color && values.color) { currentClear.colorClear = true; currentClear.colorValue = [...values.clearColor]; }
        if (depth && values.depth) currentClear.depthClear = true;
        if (stencil && target.stencilBuffer) currentClear.stencil.mask |= values.stencilMask & 0xff;
      }
    },
    renderBufferDirect(_camera, _scene, _geometry, material) {
      state.setMaterial(material, false); (inTransmission ? draws : main).push(raster());
    },
    render(root, activeCamera) {
      currentClear = null; inTransmission = true; source.renderTransmissionPass(opaque, transmissive, root, activeCamera); inTransmission = false;
      background.render(root);
      source.renderObjects(opaque, root, activeCamera); source.renderObjects(transmissive, root, activeCamera);
      state.buffers.depth.setTest(true); state.buffers.depth.setMask(true); state.buffers.color.setMask(true);
    },
  };
  const background = WebGLBackground(renderer, {get: texture => texture}, state, {}, false, true);
  renderer.setClearColor(f.renderer.getClearColor(new T.Color()), f.renderer.getClearAlpha());
  const source = transmissionSource({...T, _this: renderer, stencil, currentRenderState: {state: {transmissionRenderTarget: {}}, setupLightsView() {}},
    extensions: {has: name => name === 'EXT_color_buffer_float'}, capabilities: {samples: 0},
    _currentViewport: new T.Vector4(0, 0, 60, 40), _currentClearColor: new T.Color(), _currentClearAlpha: 1,
    _renderBackground: true, background, _clippingEnabled: false, _nodesHandler: null,
    textures: {updateMultisampleRenderTarget() {}, updateRenderTargetMipmap() {}}});
  return {renderer, scene, camera, callbacks, draws, clears, main};
}
function acceptedTransmissionRaster(draw) {
  const depth = draw.pipeline.depthStencil;
  return {colorWrite: draw.pipeline.fragment.targets[0].writeMask !== 0, depthWrite: depth.depthWriteEnabled,
    stencil: depth.stencilFront ? {compare: depth.stencilFront.compare, reference: draw.stencilReference,
      readMask: depth.stencilReadMask & 0xff, writeMask: depth.stencilWriteMask & 0xff} : null};
}
function acceptedTransmissionClear(pass) {
  const depth = pass.desc.depthStencilAttachment, clear = pass.draws.find(draw => draw.pipeline.label.endsWith('/stencil-clear'));
  const color = pass.desc.colorAttachments[0];
  return {colorClear: color.loadOp === 'clear', colorValue: color.loadOp === 'clear' ? color.clearValue : null, depthClear: depth.depthLoadOp === 'clear',
    stencil: depth.stencilLoadOp === undefined ? null : {value: depth.stencilClearValue,
      mask: depth.stencilLoadOp === 'clear' ? 0xff : clear?.pipeline.depthStencil.stencilWriteMask ?? 0}, scissor: !!pass.scissor};
}
async function maskTransmissionSequence(renderer, scene, camera, write, read) {
  const {MaskPass, ClearMaskPass} = await sourceMaskPasses();
  new MaskPass(scene, camera).render(renderer, write, read); renderThreePassScene(renderer, scene, camera);
  new ClearMaskPass().render(renderer); renderThreePassScene(renderer, scene, camera);
}
for (const stencil of [false, true]) test(`MaskPass transmission preserves pinned native clear/draw states with constructor stencil ${stencil}`, async t => {
  const f = maskedTransmissionFixture(t, stencil); f.renderer.stencil = !stencil;
  const source = await sourceTransmissionOracle(f, stencil);
  await maskTransmissionSequence(source.renderer, source.scene, source.camera, f.write, f.read);
  await maskTransmissionSequence(f.renderer, f.scene, f.camera, f.write, f.read); await f.renderer.waitForGPU();
  const passes = transmissionPasses(f.device);
  assert.equal(passes.length, 8, 'each of the four accepted renders has opaque and back-face transmission draws');
  assert.deepEqual(passes.filter(pass => pass.desc.colorAttachments[0].resolveTarget).map(acceptedTransmissionClear), source.clears);
  assert.deepEqual(passes.flatMap(pass => pass.draws).map(acceptedTransmissionRaster), source.draws);
  assert.deepEqual(drawPasses(f.device).filter(pass => !passes.includes(pass)).flatMap(pass => pass.draws).map(acceptedTransmissionRaster), source.main);
  for (const pass of passes) {
    assert.equal(pass.desc.depthStencilAttachment.view.texture.format, stencil ? 'depth24plus-stencil8' : 'depth24plus');
    assert.equal(pass.scissor, undefined, 'the transmission target does not inherit the destination scissor');
    assert.deepEqual(pass.viewport, [0, 0, 30, 40, 0, 1]);
  }
});

function lockedTransmissionState(state, mask) {
  state.buffers.color.setMask(false); state.buffers.color.setLocked(true);
  state.buffers.depth.setMask(false); state.buffers.depth.setLocked(true);
  state.buffers.stencil.setTest(true); state.buffers.stencil.setMask(mask);
  state.buffers.stencil.setFunc(T.NeverStencilFunc, 7, 0xff);
  state.buffers.stencil.setOp(T.KeepStencilOp, T.KeepStencilOp, T.KeepStencilOp);
  state.buffers.stencil.setClear(0xa5); state.buffers.stencil.setLocked(true);
}
test('transmission partial locked stencil clear ignores comparison and preserves color/depth and destination scissor', async t => {
  const f = maskedTransmissionFixture(t, true), source = await sourceTransmissionOracle(f, true);
  traceTransmissionCallbacks(f.scene, f.read, f.write, f.callbacks);
  lockedTransmissionState(source.renderer.state, 0x0f); source.renderer.setRenderTarget(f.read); source.renderer.render(source.scene, source.camera);
  lockedTransmissionState(getThreePassState(f.renderer), 0x0f); f.renderer.setRenderTarget(f.read);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const passes = transmissionPasses(f.device), first = passes[0], clear = first.draws[0];
  assert.deepEqual(acceptedTransmissionClear(first), source.clears[0]);
  assert.deepEqual(passes.flatMap(pass => pass.draws).filter(draw => draw.streams.has(0)).map(acceptedTransmissionRaster), source.draws);
  assert.equal(first.desc.depthStencilAttachment.stencilLoadOp, 'load');
  assert.equal(clear.pipeline.label, 'f3d-program-transmission/stencil-clear');
  assert.equal(clear.pipeline.fragment.targets[0].writeMask, 0); assert.equal(clear.pipeline.depthStencil.depthWriteEnabled, false);
  assert.equal(clear.pipeline.depthStencil.depthCompare, 'always'); assert.equal(clear.pipeline.depthStencil.stencilWriteMask, 0x0f);
  for (const face of ['stencilFront', 'stencilBack']) assert.deepEqual(clear.pipeline.depthStencil[face], {compare: 'always', passOp: 'replace'});
  assert.equal(clear.stencilReference, 0xa5); assert.equal(clear.pipeline.multisample.count, 4);
  assert.equal(first.scissor, undefined); assert.deepEqual(first.viewport, [0, 0, 30, 40, 0, 1]);
  assert.deepEqual(f.callbacks, source.callbacks);
});

test('transmission partial stencil failures reject completion while mesh validation remains pending', async t => {
  const f = maskedTransmissionFixture(t, true), create = f.device.createRenderPipeline, pop = f.device.popErrorScope;
  const held = []; let report = false, rejected = false, hold = 0, timer;
  f.device.createRenderPipeline = descriptor => {
    if (descriptor.label === 'f3d-program-transmission' && descriptor.fragment.targets[0].writeMask === 0 &&
        descriptor.depthStencil.depthWriteEnabled === false) hold = 2;
    if (descriptor.label === 'f3d-program-transmission/stencil-clear') report = rejected = true;
    return create(descriptor);
  };
  f.device.popErrorScope = () => {
    const pending = pop();
    if (hold) { hold--; return new Promise(resolve => held.push(resolve)); }
    if (!report) return pending;
    // The clear's other scope also stalls. Its known failure must win alone.
    report = false; hold = 1; return Promise.resolve({message: 'transmission stencil pipeline rejected'});
  };
  lockedTransmissionState(getThreePassState(f.renderer), 0x0f); f.renderer.setRenderTarget(f.read);
  renderThreePassScene(f.renderer, f.scene, f.camera);
  try {
    await assert.rejects(Promise.race([f.renderer.waitForGPU(), new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('clear failure was hidden behind pending mesh validation')), 2000);
    })]), {code: 'THREE_PROGRAM_TRANSMISSION_DEVICE', message: /transmission stencil pipeline rejected/});
    assert.equal(rejected, true); assert.ok(held.length >= 3, 'mesh and sibling clear scopes were still pending');
  } finally { clearTimeout(timer); for (const resolve of held) resolve(null); }
});

test('transmission rejects later preparation and draws after a cached partial-clear pipeline fails', async t => {
  const f = fixture(t, {stencil: true}), camera = f.camera.cameras[0], create = f.device.createRenderPipeline, pop = f.device.popErrorScope;
  let report = false, created = 0;
  f.device.createRenderPipeline = descriptor => {
    if (descriptor.label === 'f3d-program-transmission/stencil-clear') { created++; report = true; }
    return create(descriptor);
  };
  f.device.popErrorScope = () => {
    const pending = pop(); if (!report) return pending;
    report = false; return Promise.resolve({message: 'cached stencil clear rejected'});
  };
  const owner = createThreeProgramTransmission({three: T, device: f.device, support: {state: () => ({renderer: f.renderer})},
    bindingOf() { throw new Error('empty transmission list has no sampler'); }, scene: f.scene});
  t.after(() => owner.dispose()); lockedTransmissionState(getThreePassState(f.renderer), 0x0f);
  const passState = captureThreePassState(f.renderer), options = {width: 4, height: 4, background: null,
    renderer: f.renderer, sourceScene: f.scene, passState};
  const prepared = owner.preflight([], [], camera, options);
  owner.render([], [], camera, {...options, prepared})(); finishThreePassState(passState);
  let failure;
  await assert.rejects(owner.whenIdle(), error => { failure = error; return error.code === 'THREE_PROGRAM_TRANSMISSION_DEVICE' && /cached stencil clear rejected/.test(error.message); });
  assert.throws(() => owner.preflight([], [], camera, options), error => error === failure);
  assert.throws(() => owner.render([], [], camera, {...options, prepared}), error => error === failure);
  await assert.rejects(owner.prepare(), error => error === failure);
  assert.equal(created, 1, 'the failed owner cannot recreate or reuse the cached clear pipeline');
});

test('transmission background clears restore unlocked writes and retain queued flags, colors and backgrounds', async t => {
  const f = maskedTransmissionFixture(t, true), source = await sourceTransmissionOracle(f, true);
  f.renderer.setRenderTarget(f.read); source.renderer.setRenderTarget(f.read);
  const states = [
    {color: 0x204080, alpha: 1, background: null, autoClear: true, autoClearColor: true, mask: false},
    {color: 0x804020, alpha: 1, background: new T.Color(0xff0000), autoClear: false, autoClearColor: false, mask: true},
    {color: 0x408020, alpha: 1, background: null, autoClear: false, autoClearColor: true, mask: false},
    {color: 0x208040, alpha: .25, background: null, autoClear: true, autoClearColor: true, mask: true},
  ];
  for (const state of states) {
    for (const [renderer, scene, camera] of [[source.renderer, source.scene, source.camera], [f.renderer, f.scene, f.camera]]) {
      renderer.autoClear = state.autoClear; renderer.autoClearColor = state.autoClearColor;
      renderer.setClearColor(state.color, state.alpha); scene.background = state.background;
      getThreePassState(renderer).buffers.color.setMask(state.mask);
      renderThreePassScene(renderer, scene, camera);
    }
  }
  f.renderer.autoClear = f.renderer.autoClearColor = true;
  f.renderer.setClearColor(0xffff00, 1); f.scene.background = new T.Color(0x0000ff);
  await f.renderer.waitForGPU();
  const clears = transmissionPasses(f.device).filter(pass => pass.desc.colorAttachments[0].resolveTarget).map(acceptedTransmissionClear);
  assert.deepEqual(source.clears.map(clear => clear.colorClear), [true, true, false, true]);
  assert.deepEqual(clears, source.clears, 'actual background clear resets and per-aspect writes match every accepted source render');
  assert.deepEqual(clears.at(-1).colorValue, [.5, .5, .5, .5], 'temporary transmission white uses the accepted alpha');
  assert.equal(f.renderer.getClearColor(new T.Color()).getHex(), 0xffff00); assert.equal(f.renderer.getClearAlpha(), 1);
});

test('WebGL ArrayCamera transmission prepares every child before source callbacks and binds each child target', async t => {
  const f = fixture(t), events = [], targets = new Map();
  f.renderer.transmissionResolutionScale = .5; f.renderer.toneMapping = T.LinearToneMapping;
  f.renderer.setClearColor(0x204080, .25);
  f.camera.cameras[1].viewport.set(35, 0, 20, 24);
  const solid = mesh(f.scene, 0xff0000, 0);
  const material = new T.MeshPhysicalMaterial({transmission: .75, thickness: .25, side: T.DoubleSide});
  const glass = mesh(f.scene, 0, 1, material);
  f.scene.add(new T.AmbientLight(0xffffff, .5));
  const version = material.version;
  for (const object of [solid, glass]) object.onBeforeRender = (renderer, _scene, camera) => {
    assert.ok(f.camera.cameras.includes(camera), 'callbacks receive the original child camera');
    const target = renderer.getRenderTarget(), transmission = target !== null;
    events.push([transmission ? 'transmission' : 'main', camera.name, object.name, object.material.side]);
    if (transmission) {
      assert.equal(camera.viewport, undefined); assert.equal(renderer.toneMapping, T.NoToneMapping);
      assert.equal(renderer.getClearAlpha(), .5);
      assert.equal(renderer.getActiveMipmapLevel(), 0); assert.equal(renderer.getActiveCubeFace(), 0);
      assert.ok(target.isWebGLRenderTarget);
      if (targets.has(camera)) assert.equal(target, targets.get(camera)); else targets.set(camera, target);
    } else {
      assert.ok(camera.viewport); assert.equal(renderer.toneMapping, T.LinearToneMapping);
      assert.equal(renderer.getClearAlpha(), .25);
    }
  };
  await render(f);
  assert.deepEqual(events, [
    ['transmission', '0', '0', T.FrontSide], ['transmission', '0', '1', T.BackSide],
    ['transmission', '1', '0', T.FrontSide], ['transmission', '1', '1', T.BackSide],
    ['main', '0', '0', T.FrontSide], ['main', '0', '1', T.DoubleSide],
    ['main', '1', '0', T.FrontSide], ['main', '1', '1', T.DoubleSide],
  ]);
  assert.equal(material.version, version + 4);
  assert.deepEqual([...targets.values()].map(target => [target.width, target.height]), [[15, 20], [10, 12]]);
  const passes = transmissionPasses(f.device), main = drawPasses(f.device).filter(pass => !passes.includes(pass));
  assert.equal(passes.length, 4); assert.equal(main.length, 2);
  const resolved = [passes[0], passes[2]].map(pass => pass.desc.colorAttachments[0].resolveTarget.texture);
  assert.notEqual(resolved[0], resolved[1]);
  for (let view = 0; view < 2; view++) {
    assert.ok(sampledTextures(passes[view * 2 + 1].draws[0]).includes(resolved[view]));
    assert.ok(sampledTextures(main[view].draws.at(-1)).includes(resolved[view]));
    assert.ok(!sampledTextures(main[view].draws.at(-1)).includes(resolved[1 - view]));
  }
  assert.equal(f.renderer.getRenderTarget(), null); assert.equal(material.side, T.DoubleSide);
});

test('WebGL transmission child layers are tested at each opaque and back-face draw', async t => {
  const f = fixture(t), events = [];
  f.camera.layers.enable(1); f.camera.layers.enable(2);
  f.camera.cameras[0].layers.set(1); f.camera.cameras[1].layers.set(2);
  const first = mesh(f.scene, 0xff0000, 0), later = mesh(f.scene, 0x0000ff, 1);
  first.layers.set(1); later.layers.set(2);
  const glass = mesh(f.scene, 0, 2, new T.MeshPhysicalMaterial({transmission: .5, side: T.DoubleSide}));
  glass.layers.enable(1); glass.layers.enable(2);
  for (const object of [first, later, glass]) object.onBeforeRender = (renderer, _scene, camera) => {
    if (!renderer.getRenderTarget()) return;
    events.push([camera.name, object.name]);
    if (object === first) later.layers.enable(1);
  };
  await render(f);
  assert.deepEqual(events, [['0', '0'], ['0', '1'], ['0', '2'], ['1', '1'], ['1', '2']]);
  assert.deepEqual(transmissionPasses(f.device).map(pass => pass.draws.length), [2, 1, 1, 1]);
});

test('WebGL transmission custom sort callbacks run once before every child pass despite asynchronous preparation', async t => {
  const f = fixture(t), expected = [], observed = [], events = [];
  const objects = [mesh(f.scene, 0xff0000, 0), mesh(f.scene, 0x0000ff, 1),
    mesh(f.scene, 0, 2, new T.MeshPhysicalMaterial({transmission: .5, side: T.DoubleSide})),
    mesh(f.scene, 0, 3, new T.MeshPhysicalMaterial({transmission: .5, side: T.DoubleSide}))];
  const compare = (trace, label) => (a, b) => {
    trace.push([label, a.object.name, b.object.name]);
    return b.renderOrder - a.renderOrder;
  };
  const reference = WebGLRenderList(); reference.init();
  for (const object of objects) reference.push(object, object.geometry, object.material, 0, 0, null, f.camera);
  reference.finish(); reference.sort(compare(expected, 'opaque'), compare(expected, 'transmissive'));
  for (const object of objects) object.onBeforeRender = (renderer, _scene, camera) => {
    events.push([renderer.getRenderTarget() ? 'transmission' : 'main', camera.name, object.name]);
    assert.deepEqual(observed, expected, 'every comparator completed before the first source draw callback');
  };
  f.renderer.setOpaqueSort(compare(observed, 'opaque'));
  f.renderer.setTransparentSort(compare(observed, 'transmissive'));
  await render(f);
  assert.deepEqual(observed, expected);
  const names = [...reference.opaque, ...reference.transmissive].map(item => item.object.name);
  assert.deepEqual(events, ['transmission', 'main'].flatMap(phase => ['0', '1'].flatMap(camera =>
    names.map(name => [phase, camera, name]))));
});

test('WebGL transmission preflight does not invoke shader hooks for unused BackSide variants', async t => {
  const f = fixture(t), sides = [], material = new T.MeshPhysicalMaterial({transmission: .5});
  material.onBeforeCompile = parameters => sides.push([parameters.doubleSided, parameters.flipSided]);
  mesh(f.scene, 0xff0000, 0); mesh(f.scene, 0, 1, material);
  await render(f);
  assert.deepEqual(sides, [[false, false]]);
  assert.equal(transmissionPasses(f.device).length, 2);
});

test('WebGL single-camera transmission retains its source pass order through shared preflight', async t => {
  const f = fixture(t), events = []; f.camera = f.camera.cameras[0];
  const solid = mesh(f.scene, 0xff0000, 0), glass = mesh(f.scene, 0, 1,
    new T.MeshPhysicalMaterial({transmission: .5, side: T.DoubleSide}));
  for (const object of [solid, glass]) object.onBeforeRender = (renderer, _scene, camera) => {
    assert.equal(camera, f.camera);
    events.push([renderer.getRenderTarget() ? 'transmission' : 'main', object.name, object.material.side]);
  };
  await render(f);
  assert.deepEqual(events, [['transmission', '0', T.FrontSide], ['transmission', '1', T.BackSide],
    ['main', '0', T.FrontSide], ['main', '1', T.DoubleSide]]);
});

test('WebGL transmission child targets resize between frames and remain distinct on an explicit target', async t => {
  const f = fixture(t), sizes = [], targets = new Map();
  const solid = mesh(f.scene, 0xff0000, 0);
  mesh(f.scene, 0, 1, new T.MeshPhysicalMaterial({transmission: .5}));
  solid.onBeforeRender = (renderer, _scene, camera) => {
    const target = renderer.getRenderTarget();
    if (!target || target === destination) return;
    sizes.push([camera.name, target.width, target.height]);
    if (targets.has(camera)) assert.equal(target, targets.get(camera)); else targets.set(camera, target);
  };
  const destination = new T.WebGLRenderTarget(64, 32); t.after(() => destination.dispose());
  await render(f);
  const old = transmissionPasses(f.device).map(pass => pass.desc.colorAttachments[0].resolveTarget.texture);
  f.camera.cameras[0].viewport.set(0, 0, 12, 16); f.camera.cameras[1].viewport.set(12, 0, 20, 10);
  f.renderer.setRenderTarget(destination); await render(f);
  assert.deepEqual(sizes, [['0', 30, 40], ['1', 30, 40], ['0', 12, 16], ['1', 20, 10]]);
  assert.ok(old.every(texture => texture.destroyed)); assert.equal(f.renderer.getRenderTarget(), destination);
  const passes = transmissionPasses(f.device).slice(-2), main = drawPasses(f.device).filter(pass => pass.desc.label !== 'f3d-program-transmission').slice(-2);
  for (let view = 0; view < 2; view++) assert.ok(sampledTextures(main[view].draws.at(-1)).includes(passes[view].desc.colorAttachments[0].resolveTarget.texture));
  // Pinned WebGLRenderStates selects a separate camera-target map per scene.
  // Changing the destination preserves it; rendering another scene does not.
  const otherScene = new T.Scene(), otherTargets = new Map();
  const other = mesh(otherScene, 0x0000ff, 0);
  mesh(otherScene, 0, 1, new T.MeshPhysicalMaterial({transmission: .5}));
  other.onBeforeRender = (renderer, _scene, camera) => {
    const target = renderer.getRenderTarget();
    if (target !== destination) otherTargets.set(camera, target);
  };
  f.renderer.render(otherScene, f.camera); await f.renderer.waitForGPU();
  assert.equal(otherTargets.size, 2);
  for (const child of f.camera.cameras) assert.notEqual(otherTargets.get(child), targets.get(child));
  await render(f);
});

test('WebGL transmission skips empty arrays and scene overrides without parent-camera fallback', async t => {
  for (const empty of [true, false]) {
    const f = fixture(t), object = mesh(f.scene, 0, 1, new T.MeshPhysicalMaterial({transmission: .5}));
    let callbacks = 0; object.onBeforeRender = () => callbacks++;
    if (empty) f.camera.cameras.length = 0;
    else f.scene.overrideMaterial = new T.MeshBasicMaterial();
    await render(f);
    assert.equal(transmissionPasses(f.device).length, 0); assert.equal(callbacks, empty ? 0 : 2);
    assert.equal(snapshots(f.device).length, empty ? 0 : 2);
  }
});

test('WebGL transmission callback errors restore child and renderer state without replaying earlier views', async t => {
  const f = fixture(t), events = [], failure = new Error('second transmission view failed');
  const solid = mesh(f.scene, 0xff0000, 0), material = new T.MeshPhysicalMaterial({transmission: .5});
  mesh(f.scene, 0, 1, material);
  const viewports = f.camera.cameras.map(camera => camera.viewport);
  solid.onBeforeRender = (renderer, _scene, camera) => {
    assert.ok(renderer.getRenderTarget()); events.push(camera.name);
    if (camera === f.camera.cameras[1]) throw failure;
  };
  f.renderer.render(f.scene, f.camera);
  await assert.rejects(f.renderer.waitForGPU(), error => error === failure);
  assert.deepEqual(events, ['0', '1']); assert.equal(f.renderer.getRenderTarget(), null);
  assert.deepEqual(f.camera.cameras.map(camera => camera.viewport), viewports);
  assert.equal(transmissionPasses(f.device).length, 1);
});

test('WebGL batched multiview refuses unsnapshotted per-camera indirect textures', async t => {
  const f = fixture(t), object = new T.BatchedMesh(2, 48, 72, new T.MeshBasicMaterial());
  object.addInstance(object.addGeometry(new T.BoxGeometry())); object.frustumCulled = false; f.scene.add(object);
  f.renderer.render(f.scene, f.camera);
  await assert.rejects(f.renderer.waitForGPU(), /per-view indirect texture histories/);
  assert.equal(snapshots(f.device).length, 0);
});
