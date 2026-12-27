/** Real pinned source cameras, facade, scene bridge and native draw packer.
 * The byte-accurate recording device verifies ordering and per-use uniforms;
 * it is not a rasterization or performance oracle.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createWebGPURendererClass, createWebGLRendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
const root = process.env.F3D_THREE_ROOT ?? path.resolve('upstream/three.js');
const T = await import(pathToFileURL(path.join(root, 'build/three.webgpu.js')));
const Renderer = createWebGPURendererClass(T);

function deviceFixture() {
  const d = geometryDevice();
  Object.assign(d.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  d.createTexture = desc => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    return texture;
  };
  d.createSampler = desc => ({...desc});
  d.createRenderPipeline = desc => ({...desc, getBindGroupLayout: () => ({})});
  d.queue.writeTexture = () => {};
  const encode = d.createCommandEncoder;
  d.createCommandEncoder = () => {
    const encoder = encode();
    return {...encoder, beginRenderPass(desc) {
      const pass = encoder.beginRenderPass(desc), record = d.passes.at(-1);
      return {...pass, setViewport(...viewport) { record.viewport = viewport; },
        setScissorRect(...scissor) { record.scissor = scissor; }};
    }};
  };
  return d;
}
function fixture(options = {}, Class = Renderer, converted = false) {
  const device = deviceFixture(); let configured, acquisitions = 0;
  const canvas = {width: 60, height: 40, style: {}, getContext: () => ({
    configure(d) { configured = d; }, unconfigure() {}, getCurrentTexture() {
      acquisitions++;
      return device.createTexture({size: [canvas.width, canvas.height], format: configured.format, usage: 16, swapchain: true});
    },
  })};
  const renderer = new Class({canvas, device, ...options});
  renderer.setSize(60, 40, false);
  // Isolate the scene draws. The default sRGB path also submits an output quad.
  if (Class === Renderer && !converted) renderer.outputColorSpace = T.LinearSRGBColorSpace;
  return {renderer, device, canvas, acquired: () => acquisitions};
}
function cameras() {
  const children = [-1, 1].map((x, i) => {
    const camera = new T.PerspectiveCamera(50, .75, .1, 50);
    camera.position.set(x, 0, 4); camera.lookAt(0, 0, 0); camera.updateMatrixWorld();
    camera.viewport = new T.Vector4(i * 30, 0, 30, 40);
    return camera;
  });
  return new T.ArrayCamera(children);
}
function mesh(scene, color, order, material = null) {
  const result = new T.Mesh(new T.BoxGeometry(.5, .5, .5), material ?? new T.MeshBasicMaterial({color}));
  result.renderOrder = order; scene.add(result); return result;
}
const flush = async r => { while (r._drain) await r._drain; };
const snapshots = d => d.snapshots.flat().filter(s => s.streams.has(0));
function packet(draw) {
  const group = draw.groups.get(0), buffer = group.group.entries[0].resource.buffer;
  const bytes = draw.contents.get(buffer), layout = group.group.layout.entries[0].buffer;
  const offset = layout.type === 'read-only-storage' ?
    draw.args[draw.indexed ? 4 : 3] * layout.minBindingSize : group.offsets[0] ?? 0;
  return new Float32Array(bytes.buffer, bytes.byteOffset + offset);
}
const color = draw => Array.from(packet(draw).slice(16, 19));
const matrix = (camera, object) => new Float32Array(new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
  .multiply(object.matrixWorld).elements);
const drawPasses = d => d.passes.filter(p => p.draws.some(s => s.streams.has(0)));

test('ArrayCamera submits objects then views, with one clear and immutable child matrices', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  const red = mesh(scene, 0xff0000, 1), blue = mesh(scene, 0x0000ff, 2);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  const draws = snapshots(h.device);
  assert.deepEqual(draws.map(color), [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]]);
  for (let i = 0; i < draws.length; i++)
    assert.deepEqual(packet(draws[i]).slice(0, 16), matrix(camera.cameras[i % 2], i < 2 ? red : blue));
  assert.deepEqual(draws.map(draw => draw.viewport), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1],
    [0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1]]);
  assert.equal(h.device.passes.filter(p => p.desc.colorAttachments[0].loadOp === 'clear').length, 1);
  assert.equal(h.device.passes.filter(p => p.desc.depthStencilAttachment.depthLoadOp === 'clear').length, 1);
  assert.equal(h.device.passes.length, 1);
  assert.equal(h.acquired(), 1); assert.equal(h.renderer.info.f3d.presentedRenders, 1);
  assert.equal(h.renderer.info.render.drawCalls, 4); assert.equal(h.renderer.info.f3d.nativeDrawCalls, 4);
});

test('observing bundle execution retains the individual fixed camera passes', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras();
  t.after(() => h.renderer.dispose());
  mesh(scene, 0xff0000, 1);
  await h.renderer.compileAsync(scene, camera);
  const backend = h.renderer.backend, original = backend.addBundle;
  let calls = 0;
  backend.addBundle = function (...args) { calls++; return original.apply(this, args); };
  await h.renderer.renderAsync(scene, camera);
  assert.equal(calls, 2);
  assert.deepEqual(snapshots(h.device).map(draw => draw.viewport[0]), [0, 30]);
});

test('one native pass preserves layer-selected bytes in source order and opt-in disjoint order', async t => {
  const scene = new T.Scene(), camera = cameras();
  camera.layers.enable(1); camera.cameras[1].layers.enable(1);
  for (const [i, color] of [0xff0000, 0x00ff00, 0x0000ff].entries()) {
    const object = mesh(scene, 0, i, new T.MeshBasicMaterial({color, alphaHash: true}));
    object.position.x = i * .125;
    if (i === 1) object.layers.set(1);
  }
  const render = async batchDisjointViews => {
    const h = fixture({}, createWebGPURendererClass(T, {scene: {batchDisjointViews}}));
    t.after(() => h.renderer.dispose());
    h.renderer.outputColorSpace = T.LinearSRGBColorSpace;
    h.renderer.setPixelRatio(2);
    await h.renderer.init(); h.renderer.render(scene, camera); await flush(h.renderer);
    assert.equal(h.renderer.info.render.drawCalls, 5);
    assert.equal(h.renderer.info.f3d.nativeDrawCalls, 5);
    assert.equal(h.device.passes.filter(p => p.desc.colorAttachments[0].loadOp === 'clear').length, 1);
    return h.device;
  };
  const bytes = draw => {
    assert.equal(draw.pipeline.vertex.entryPoint, 'main');
    const blocks = [];
    for (const {group, offsets} of draw.groups.values()) {
      let dynamic = 0;
      for (const entry of group.layout.entries) if (entry.buffer?.type === 'uniform') {
        const {buffer, offset = 0, size} = group.entries.find(e => e.binding === entry.binding).resource;
        const start = offset + (entry.buffer.hasDynamicOffset ? offsets[dynamic++] : 0);
        blocks.push(draw.contents.get(buffer).slice(start, start + size));
      }
    }
    assert.ok(blocks.length);
    return blocks;
  };
  const separate = await render(false), reference = snapshots(separate).map(bytes);
  const ordered = await render(), grouped = await render(true);
  const left = [0, 0, 60, 80, 0, 1], right = [60, 0, 60, 80, 0, 1];
  assert.equal(separate.passes.length, 6);
  assert.equal(ordered.passes.length, 1);
  assert.equal(grouped.passes.length, 1);
  assert.deepEqual(snapshots(ordered).map(draw => draw.viewport), [left, right, right, left, right]);
  assert.deepEqual(snapshots(ordered).map(bytes), reference);
  assert.deepEqual(snapshots(grouped).map(draw => draw.viewport), [left, left, right, right, right]);
  assert.deepEqual(snapshots(grouped).map(bytes), [0, 3, 1, 2, 4].map(i => reference[i]));
  camera.cameras[1].viewport.x = 29.5; // A single physical pixel overlaps.
  const overlap = await render(true);
  assert.equal(overlap.passes.length, 1);
  assert.deepEqual(snapshots(overlap).map(bytes), reference);
  assert.deepEqual(snapshots(overlap).map(draw => draw.viewport[0]), [0, 59, 59, 0, 59]);
  camera.cameras[1].viewport = undefined;
  assert.equal(drawPasses(await render(true)).length, 5);
});

test('default sRGB output converts the two child views once after resolving their shared target', async t => {
  const h = fixture({antialias: true}, Renderer, true), scene = new T.Scene(), camera = cameras();
  t.after(() => h.renderer.dispose());
  h.renderer.setPixelRatio(2); h.renderer.setViewport(0, 0, 60, 40, .2, .8);
  const red = mesh(scene, 0xff0000, 1), blue = mesh(scene, 0x0000ff, 2);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera); await flush(h.renderer);
  const draws = snapshots(h.device), passes = drawPasses(h.device);
  assert.equal(draws.length, 5);
  assert.deepEqual(draws.slice(0, 4).map(color), [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]]);
  for (let i = 0; i < 4; i++)
    assert.deepEqual(packet(draws[i]).slice(0, 16), matrix(camera.cameras[i % 2], i < 2 ? red : blue));
  // The r186 working target copies xyzw from the canvas. The canvas keeps
  // its own depth range for the final output quad.
  assert.deepEqual(draws.map(draw => draw.viewport), [
    [0, 0, 60, 80, 0, 1], [60, 0, 60, 80, 0, 1],
    [0, 0, 60, 80, 0, 1], [60, 0, 60, 80, 0, 1], [0, 0, 120, 80, .2, .8],
  ]);
  const attachments = passes.map(p => p.desc.colorAttachments[0]);
  assert.equal(attachments.length, 2);
  assert.equal(attachments[0].view.texture.sampleCount, 4);
  assert.ok(!attachments[0].view.texture.swapchain);
  const resolved = h.device.passes.at(-2).desc.colorAttachments[0].resolveTarget.texture;
  assert.equal(resolved.sampleCount, 1);
  const sampled = [...draws.at(-1).groups.values()].flatMap(({group}) => group.entries)
    .map(entry => entry.resource?.texture).filter(Boolean);
  assert.equal(sampled.length, 1); assert.equal(sampled[0], resolved);
  assert.equal(attachments.at(-1).view.texture.swapchain, true);
  assert.equal(h.acquired(), 1); assert.equal(h.renderer.info.render.drawCalls, 5);
});

test('the parent filters layers and sorts one union-frustum list; children only filter its draws', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  camera.position.x = 1000; camera.layers.enable(1); camera.layers.enable(2);
  camera.cameras.forEach((c, i) => { c.position.set(i ? 8 : -8, 0, 4); c.lookAt(i ? 8 : -8, 0, 0); c.updateMatrixWorld(); c.layers.set(1); });
  camera.cameras[1].layers.enable(2); camera.cameras[1].layers.enable(3);
  const left = mesh(scene, 0xff0000, 1); left.position.x = -8; left.layers.set(1);
  const right = mesh(scene, 0x0000ff, 2); right.position.x = 8; right.layers.set(2);
  const parentExcluded = mesh(scene, 0x00ff00, 3); parentExcluded.position.x = 8; parentExcluded.layers.set(3);
  const culled = mesh(scene, 0xffff00, 4); culled.position.x = 100;
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  // Left is submitted to both layer-compatible children after union culling,
  // even though its geometry only appears inside the first child's frustum.
  assert.deepEqual(snapshots(h.device).map(color), [[1, 0, 0], [1, 0, 0], [0, 0, 1]]);
});

test('overlapping double-sided transparency preserves side-major child draw order', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  camera.cameras[1].viewport.copy(camera.cameras[0].viewport);
  const material = new T.MeshBasicMaterial({color: 0xff0000, transparent: true, opacity: .5, side: T.DoubleSide, forceSinglePass: false});
  mesh(scene, 0, 1, material);
  await h.renderer.compileAsync(scene, camera); const version = material.version; h.renderer.render(scene, camera);
  const draws = snapshots(h.device);
  assert.equal(draws.length, 4);
  assert.deepEqual(draws.map(d => d.pipeline.primitive.cullMode), ['front', 'front', 'back', 'back']);
  assert.equal(material.side, T.DoubleSide); assert.equal(material.version, version);
});

test('modern opaque sorting uses parent depth before object id and ignores material id', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  camera.position.z = 10;
  const blueMaterial = new T.MeshBasicMaterial({color: 0x0000ff}), redMaterial = new T.MeshBasicMaterial({color: 0xff0000});
  const red = mesh(scene, 0, 0, redMaterial); red.position.z = 1;
  mesh(scene, 0, 0, blueMaterial);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  assert.deepEqual(snapshots(h.device).map(color), [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]]);
});

test('canvas child viewports use DPR and depth range; render-target viewports remain physical pixels', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  mesh(scene, 0xff0000, 0); h.renderer.setPixelRatio(2);
  camera.cameras[0].viewport.set(1.4, 2.4, 20.6, 15.6); camera.cameras[1].viewport.set(30, 10, 25, 25);
  h.renderer.setViewport(0, 0, 60, 40, .2, .8);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  assert.deepEqual(snapshots(h.device).map(draw => draw.viewport), [[2, 4, 41, 31, .2, .8], [60, 20, 50, 50, .2, .8]]);
  const target = new T.RenderTarget(100, 70); h.renderer.setRenderTarget(target);
  t.after(() => target.dispose());
  await h.renderer.compileAsync(scene, camera); const offset = h.device.passes.length; h.renderer.render(scene, camera);
  assert.deepEqual(h.device.passes.slice(offset).flatMap(p => p.draws.map(draw => draw.viewport)),
    [[1, 2, 20, 15, 0, 1], [30, 10, 25, 25, 0, 1]]);
  assert.deepEqual(h.renderer.getViewport(new T.Vector4()).toArray(), [0, 0, 60, 40]);
  target.viewport.minDepth = .125; target.viewport.maxDepth = .875;
  const next = h.device.passes.length; h.renderer.render(scene, camera);
  assert.deepEqual(h.device.passes.slice(next).flatMap(p => p.draws.map(draw => draw.viewport)),
    [[1, 2, 20, 15, .125, .875], [30, 10, 25, 25, .125, .875]]);
});

test('deferred renders retain call-time child identities, matrices, layers, and viewports', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  const object = mesh(scene, 0xff0000, 0); object.frustumCulled = false; await h.renderer.init();
  h.renderer.render(scene, camera);
  const first = h.renderer._pending[0].camera, firstMatrices = first.cameras.map(c => matrix(c, object));
  assert.notEqual(first, camera); assert.notEqual(first.cameras[0], camera.cameras[0]);
  camera.cameras[0].position.z = 9; camera.cameras[0].updateMatrixWorld(); camera.cameras[0].viewport.set(2, 3, 25, 30);
  camera.cameras[1].layers.set(7); camera.cameras.reverse();
  h.renderer.render(scene, camera);
  const second = h.renderer._pending[1].camera;
  assert.equal(first.cameras[0].viewport.x, 0); assert.equal(first.cameras[1].layers.mask, 1);
  assert.notDeepEqual(first.cameras[0].matrixWorld.elements, second.cameras[1].matrixWorld.elements);
  assert.equal(h.acquired(), 0); await flush(h.renderer);
  const draws = snapshots(h.device); assert.equal(draws.length, 3);
  for (let i = 0; i < 2; i++) assert.deepEqual(packet(draws[i]).slice(0, 16), firstMatrices[i]);
  assert.deepEqual(packet(draws[2]).slice(0, 16), matrix(second.cameras[1], object));
  assert.deepEqual(draws.map(draw => draw.viewport), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1], [2, 3, 25, 30, 0, 1]]);
  assert.equal(h.renderer.info.f3d.presentedRenders, 2);
});

test('public camera updates match pinned Renderer; child world transforms and object caches are not rewritten', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  const object = mesh(scene, 0xff0000, 0), expected = new T.ArrayCamera(camera.cameras.map(c => c.clone()));
  expected.copy(camera, false); expected.cameras = camera.cameras.map(c => c.clone());
  T.Renderer.prototype._updateCamera.call({xr: {isPresenting: false, enabled: false}, coordinateSystem: T.WebGPUCoordinateSystem,
    reversedDepthBuffer: false}, expected, false);
  let sceneUpdates = 0, parentUpdates = 0, childUpdates = 0;
  const updateScene = scene.updateMatrixWorld, updateParent = camera.updateMatrixWorld;
  scene.updateMatrixWorld = function(...args) { sceneUpdates++; return updateScene.apply(this, args); };
  camera.updateMatrixWorld = function(...args) { parentUpdates++; return updateParent.apply(this, args); };
  for (const c of camera.cameras) { const original = c.updateMatrixWorld; c.updateMatrixWorld = function(...args) { childUpdates++; return original.apply(this, args); }; }
  object.modelViewMatrix.elements[12] = 123; object.normalMatrix.elements[0] = 456;
  // Both Renderer.compileAsync and render update the scene and parent camera.
  await h.renderer.compileAsync(scene, camera);
  assert.deepEqual([sceneUpdates, parentUpdates, childUpdates], [1, 1, 0]);
  h.renderer.render(scene, camera);
  assert.deepEqual([sceneUpdates, parentUpdates, childUpdates], [2, 2, 0]);
  for (const [a, b] of [[camera, expected], ...camera.cameras.map((c, i) => [c, expected.cameras[i]])]) {
    assert.equal(a.coordinateSystem, b.coordinateSystem); assert.deepEqual(a.projectionMatrix.elements, b.projectionMatrix.elements);
    assert.deepEqual(a.matrixWorldInverse.elements, b.matrixWorldInverse.elements);
  }
  assert.equal(object.modelViewMatrix.elements[12], 123); assert.equal(object.normalMatrix.elements[0], 456);
});

test('inserting a camera after parent initialization preserves the pinned raw-projection behavior', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  const object = mesh(scene, 0xff0000, 0);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  const child = new T.PerspectiveCamera(40, 1, .3, 20); child.position.z = 5; child.updateMatrixWorld();
  child.viewport = new T.Vector4(2, 3, 25, 30); camera.cameras = [child];
  const projection = child.projectionMatrix.elements.slice();
  h.renderer.render(scene, camera);
  assert.equal(child.coordinateSystem, T.WebGLCoordinateSystem);
  assert.deepEqual(child.projectionMatrix.elements, projection);
  assert.deepEqual(packet(snapshots(h.device).at(-1)).slice(0, 16), matrix(child, object));
});

test('per-view fog and lighting camera packets preserve parent-selected lights', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  const object = mesh(scene, 0, 0, new T.MeshPhongMaterial({color: 0xffffff})); object.layers.set(1);
  camera.layers.enable(1); for (const c of camera.cameras) c.layers.set(1);
  for (const c of [camera, ...camera.cameras]) { c.coordinateSystem = T.WebGPUCoordinateSystem; c.updateProjectionMatrix(); }
  // A valid custom projection with a different homogeneous W needs its own
  // fog-depth reconstruction; ordinary perspective near/far changes do not.
  camera.cameras[1].projectionMatrix.elements[11] = -2;
  scene.add(new T.AmbientLight(0xffffff, 1)); scene.fog = new T.Fog(0x222222, 1, 20);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  const draws = snapshots(h.device); assert.equal(draws.length, 2);
  const words = (draw, suffix) => { const [buffer, bytes] = [...draw.contents].find(([b]) => b.label.endsWith(suffix));
    assert.ok(buffer); return new Float32Array(bytes.buffer, bytes.byteOffset); };
  for (let i = 0; i < draws.length; i++) {
    const lights = words(draws[i], '/lights');
    assert.deepEqual(Array.from(lights.slice(0, 3)), camera.cameras[i].position.toArray());
    assert.equal(lights[4], 1, 'child layers do not remove parent-selected lighting');
  }
  assert.notDeepEqual(words(draws[0], '/fog').slice(0, 4), words(draws[1], '/fog').slice(0, 4));
});

test('texture backgrounds use scissored child viewports after one full attachment clear', async t => {
  const h = fixture({stencil: true}), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  scene.background = new T.DataTexture(new Uint8Array([255, 0, 0, 255, 0, 0, 255, 255]), 2, 1); scene.background.needsUpdate = true;
  h.renderer.setScissor(5, 4, 45, 30); h.renderer.setScissorTest(true);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  const backgrounds = drawPasses(h.device);
  assert.equal(backgrounds.length, 1);
  assert.deepEqual(snapshots(h.device).map(draw => draw.viewport), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1]]);
  const pass = backgrounds[0].desc;
  assert.equal(pass.colorAttachments[0].loadOp, 'clear');
  assert.equal(pass.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(pass.depthStencilAttachment.stencilLoadOp, 'clear');
  assert.ok(h.device.passes.every(p => p.scissor?.join(',') === '5,4,45,30'));
  assert.equal(h.device.passes.length, 1);
  // The source background node normalizes absolute fragment coordinates by
  // the whole target size. Each child must see the same screen dimensions.
  const draws = snapshots(h.device);
  assert.equal(draws.length, 2);
  for (const draw of draws) {
    assert.equal(draw.pipeline.depthStencil.depthWriteEnabled, false);
    assert.match(draw.pipeline.fragment.module.code, /fragCoord\.xy \/ render\./);
    assert.deepEqual(Array.from(packet(draw).slice(2, 4)), [60, 40]);
  }
  camera.cameras[0].layers.set(2); h.renderer.render(scene, camera); await flush(h.renderer);
  const filtered = drawPasses(h.device).slice(backgrounds.length);
  assert.deepEqual(filtered.map(p => p.viewport), [[30, 0, 30, 40, 0, 1]], 'the source background mesh stays on layer zero');
});

test('background-only multisample arrays resolve the final child image to canvas and targets', async t => {
  for (const offscreen of [false, true]) {
    const h = fixture({antialias: true}), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
    if (offscreen) h.renderer.setRenderTarget(new T.RenderTarget(60, 40, {samples: 4}));
    scene.background = new T.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1); scene.background.needsUpdate = true;
    await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
    const passes = h.device.passes, final = passes.at(-1), color = final.desc.colorAttachments[0];
    const backgrounds = drawPasses(h.device);
    assert.deepEqual(snapshots(h.device).map(draw => draw.viewport), [[0, 0, 30, 40, 0, 1], [30, 0, 30, 40, 0, 1]]);
    assert.equal(color.view.texture.sampleCount, 4); assert.equal(color.resolveTarget.texture.sampleCount, 1);
    assert.equal(color.resolveTarget, passes[0].desc.colorAttachments[0].resolveTarget);
    assert.equal(final, backgrounds[0], 'the single pass resolves both views');
    assert.equal(backgrounds[0].desc.colorAttachments[0].view.texture, color.view.texture);
    assert.equal(color.loadOp, 'clear'); assert.equal(final.desc.depthStencilAttachment.depthLoadOp, 'clear');
    assert.equal(passes.filter(p => p.desc.colorAttachments[0].loadOp === 'clear').length, 1);
  }
});

test('empty arrays honor clears and the pinned non-culled parent-camera fallback', async t => {
  const h = fixture(), scene = new T.Scene(), camera = new T.ArrayCamera(); t.after(() => h.renderer.dispose());
  camera.position.z = 4; const object = mesh(scene, 0xff0000, 0);
  await h.renderer.compileAsync(scene, camera); h.renderer.render(scene, camera);
  assert.equal(snapshots(h.device).length, 0); assert.equal(h.device.passes.length, 1);
  object.frustumCulled = false; h.renderer.render(scene, camera); await flush(h.renderer);
  assert.equal(snapshots(h.device).length, 1);
  assert.deepEqual(packet(snapshots(h.device)[0]).slice(0, 16), matrix(camera, object));
});

test('native callbacks see the parent once per object and empty WebGL ArrayCamera can clear', async t => {
  const h = fixture(), scene = new T.Scene(), camera = cameras(); t.after(() => h.renderer.dispose());
  const callbacks = [], object = mesh(scene, 0xff0000, 0);
  object.onBeforeRender = (_r, _s, view) => callbacks.push(view);
  await h.renderer.compileAsync(scene, camera);
  assert.deepEqual(callbacks, [camera]); assert.equal(h.device.submissions.length, 0);
  h.renderer.render(scene, camera); await flush(h.renderer);
  assert.deepEqual(callbacks, [camera, camera]); assert.equal(snapshots(h.device).length, 2);
  const gl = fixture({}, createWebGLRendererClass(T)); t.after(() => gl.renderer.dispose()); await gl.renderer.init();
  gl.renderer.render(new T.Scene(), cameras()); await gl.renderer.waitForGPU();
  assert.equal(snapshots(gl.device).length, 0); assert.equal(gl.acquired(), 1);
});

test('queued fixed material snapshots preserve ArrayCamera views and fog admission',async t=>{
  const h=fixture(),scene=new T.Scene(),camera=cameras();t.after(()=>h.renderer.dispose());
  const material=new T.MeshPhongMaterial({color:new T.Color(.125,.375,.625)});
  mesh(scene,0,0,material);scene.add(new T.AmbientLight(0xffffff,1));scene.fog=new T.Fog(0x222222,1,20);
  await h.renderer.init();h.renderer.render(scene,camera);
  material.color.setRGB(.875,.625,.375);material.fog=false;h.renderer.render(scene,camera);
  material.color.setRGB(0,0,0);material.fog=true;
  await flush(h.renderer);
  const draws=snapshots(h.device);assert.equal(draws.length,4);
  assert.deepEqual(draws.map(color),[[.125,.375,.625],[.125,.375,.625],[.875,.625,.375],[.875,.625,.375]]);
  assert.ok(draws.every(draw=>draw.pipeline.vertex.entryPoint==='vertex_main'));
  assert.equal(h.renderer.info.f3d.presentedRenders,2);assert.equal(h.renderer.info.render.drawCalls,4);
  assert.deepEqual(material.color.toArray(),[0,0,0]);assert.equal(material.fog,true);
  assert.equal(h.renderer._materialCaptureValues,0);
});
