import test from 'node:test';
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createThreeNodePrograms, usesThreeSourceGeometryAndUniforms} from './three_node_program.mjs';
import {createThreeNodeBundles} from './three_node_bundles.mjs';
import {isRetiredBundleGeometry} from './three_node_bundle_geometry.mjs';
import {captureThreeNodeScene} from './three_node_scene_capture.mjs';
import {assertThreeNativeComputeOutsideCapture, withThreeNativeComputePrerequisites} from './three_node_shadows.mjs';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function fixture(t, {camera: selectedCamera, maxBundleEntries} = {}) {
  const renderer = {library: new T.StandardNodeLibrary(), contextNode: T.TSL.context(),
    debug: {diagnostics: {keywords: false}}, depth: true, lighting: {enabled: true},
    backend: {hasFeature: () => false, capabilities: {getUniformBufferLimit: () => 65536}},
    hasFeature: () => false, getRenderTarget: () => null, getMRT: () => null,
    currentSamples: 1, sortObjects: true, opaque: true, transparent: true,
    _nodes: {nodeFrame: new T.NodeFrame()}, info: {calls: 1}};
  const programs = createThreeNodePrograms({three: T, renderer}), bundles = createThreeNodeBundles(T, {maxEntries: maxBundleEntries});
  const scene = new T.Scene(), group = new T.BundleGroup(), camera = selectedCamera ?? new T.PerspectiveCamera(50, 1, .1, 100);
  camera.position.z = 5; scene.add(group);
  const frames = [], released = new Set(), release = frame => {
    if (released.has(frame)) return;
    released.add(frame);
    for (const lease of frame.textureUses) frame.textureOwner.release(lease);
    for (const lease of frame.storageUses) frame.storageOwner.release(lease);
    for (const lease of frame.bundleGeometries ?? []) lease.release();
  };
  t.after(() => { for (const frame of frames) release(frame); bundles.dispose(); programs.dispose(); });
  const capture = (options = {}) => {
    const frame = captureThreeNodeScene(T, scene, camera, {renderer, bundles, renderLists: renderer,
      getPrograms: () => programs, raster: material => Object.freeze({side: material.side}),
      ...options});
    frames.push(frame); renderer.info.calls++; return frame;
  };
  const mesh = (material = new T.MeshBasicMaterial(), parent = group, geometry = new T.PlaneGeometry()) => {
    const object = new T.Mesh(geometry, material); parent.add(object); return object;
  };
  return {renderer, programs, bundles, scene, group, camera, capture, mesh, release};
}
const uniform = (draw, name) => draw.nodeUniforms[draw.binding.nodeProgram.groups.findIndex(group => group.name === name)];

function arrayCamera() {
  const children = [-.3, .4].map(x => {
    const child = new T.PerspectiveCamera(50, 1, .1, 100);
    child.position.set(x, 0, 5); child.lookAt(0, 0, 0); child.updateMatrixWorld();
    return child;
  });
  return new T.ArrayCamera(children);
}

test('ArrayCamera bundle records retain child selection and refresh matrices without replaying object callbacks', t => {
  const f = fixture(t, {camera: arrayCamera()});
  let updates = 0, before = 0, after = 0;
  const material = new T.MeshBasicNodeMaterial();
  material.colorNode = T.TSL.uniform(.5).onObjectUpdate(({camera}) => {
    assert.equal(camera, f.camera); updates++; return .5;
  });
  const object = f.mesh(material); object.frustumCulled = false;
  object.onBeforeRender = () => { before++; }; object.onAfterRender = () => { after++; };
  const cold = f.capture().draws[0], old = uniform(cold, 'render').slice();
  assert.deepEqual(cold.nodeViews.map(view => view.index), [0, 1]);
  assert.deepEqual([updates, before, after], [1, 1, 1]);
  f.camera.cameras[0].position.z = 8; f.camera.cameras[0].updateMatrixWorld();
  f.camera.cameras[1].layers.set(7); object.layers.set(9);
  // These viewport definitions are never read by a warm source bundle.
  for (const child of f.camera.cameras) child.viewport = new T.Vector4(3, 5, 16, 20);
  const warm = f.capture().draws[0];
  assert.deepEqual(warm.nodeViews.map(view => view.index), [0, 1]);
  assert.ok(warm.nodeViews.every(view => view.viewport === null));
  assert.notDeepEqual(uniform(warm, 'render'), old);
  assert.deepEqual(uniform(cold, 'render'), old);
  assert.deepEqual([updates, before, after], [2, 1, 1]);
  f.group.needsUpdate = true; object.layers.set(0);
  assert.throws(() => f.capture(), {code: 'THREE_NODE_PROGRAM_CAMERA'});
  for (const child of f.camera.cameras) child.viewport = undefined;
  const rebuilt = f.capture().draws[0];
  assert.deepEqual(rebuilt.nodeViews.map(view => view.index), [0]);
});

test('ArrayCamera static bundle camera updates retain object values and cold empty view selections', t => {
  const f = fixture(t, {camera: arrayCamera()}), object = f.mesh(); object.frustumCulled = false;
  object.layers.set(2); f.camera.layers.enable(2);
  const cold = f.capture().draws[0];
  assert.deepEqual(cold.nodeViews, []);
  f.camera.cameras[0].layers.enable(2); object.position.x = 3; object.material.color.setRGB(.2, .4, .6);
  const warm = f.capture().draws[0];
  assert.deepEqual(warm.nodeViews, []);
  assert.deepEqual(uniform(warm, 'object'), uniform(cold, 'object'));
  f.group.needsUpdate = true;
  const rebuilt = f.capture().draws[0];
  assert.deepEqual(rebuilt.nodeViews.map(view => view.index), [0]);
  assert.notDeepEqual(uniform(rebuilt, 'object'), uniform(cold, 'object'));
});

test('source bundle capture reads child indices without calling application array helpers', t => {
  const f = fixture(t), first = f.mesh(), second = f.mesh();
  const calls = [];
  for (const object of [f.scene, f.group, first, second]) {
    Object.defineProperty(object.children, 'slice', {get() { throw Error('observed slice'); }});
  }
  first.onBeforeRender = () => calls.push('first');
  second.onBeforeRender = () => calls.push('second');
  const cold = f.capture();
  assert.deepEqual(calls, ['first', 'second']);
  assert.deepEqual(cold.capturedHierarchy.get(f.group), [first, second]);
  const empty = cold.capturedHierarchy.get(first);
  assert.equal(empty.length, 0);
  assert.ok(Object.isFrozen(empty));
  assert.equal(cold.capturedHierarchy.get(second), empty);
  f.group.remove(second);
  first.add(second);
  f.group.static = false;
  const warm = f.capture();
  assert.equal(warm.draws.length, 2);
  assert.deepEqual(calls, ['first', 'second']);
  assert.deepEqual(warm.capturedHierarchy.get(first), [second]);
  assert.deepEqual(cold.capturedHierarchy.get(f.group), [first, second]);
  assert.equal(empty.length, 0);
  f.group.needsUpdate = true;
  assert.equal(f.capture().draws.length, 2);
  assert.deepEqual(calls, ['first', 'second', 'first', 'second']);
});

test('bundle draws reuse frozen empty resource lists across cold, static and dynamic capture', t => {
  const f = fixture(t);
  f.mesh(); f.mesh();
  const cold = f.capture(), warm = f.capture();
  f.group.static = false;
  const empty = cold.draws[0].nodeTextures;
  assert.deepEqual(empty, []);
  assert.ok(Object.isFrozen(empty));
  for (const frame of [cold, warm, f.capture()]) {
    assert.equal(frame.draws.length, 2);
    for (const draw of frame.draws) for (const key of [
      'nodeTextures', 'nodeStorage', 'nodeVertexStorage', 'nodeFramebufferCopies', 'nodeFramebufferAfterCopies'
    ]) assert.equal(draw[key], empty, key);
  }
});

test('source bundles keep recorded selection, ranges and geometry through warm source edits', t => {
  const f = fixture(t), object = f.mesh(), geometry = object.geometry, material = object.material;
  const first = f.capture(), initial = first.draws[0], positions = initial.bundleGeometry.geometry.attributes.position.array.slice();
  geometry.attributes.position.array.fill(9); geometry.attributes.position.needsUpdate = true;
  geometry.setDrawRange(0, 0); object.visible = false; object.count = 0;
  object.geometry = new T.BoxGeometry(); object.material = new T.ShaderMaterial();
  f.group.remove(object); const ignored = f.mesh(new T.ShaderMaterial());
  f.renderer.opaque = false; f.renderer.transparent = false;
  const warm = f.capture();
  assert.equal(warm.draws.length, 1); assert.equal(warm.draws[0].object, object);
  assert.equal(warm.draws[0].material, material); assert.equal(warm.draws[0].geometry, geometry);
  assert.equal(warm.draws[0].count, initial.count); assert.equal(warm.draws[0].instanceCount, 1);
  assert.deepEqual(warm.draws[0].bundleGeometry.geometry.attributes.position.array, positions);
  assert.ok(warm.bundleObjects.has(ignored)); assert.ok(warm.bundleObjects.has(object));
  f.group.needsUpdate = true;
  assert.equal(f.capture().draws.length, 0, 'new records observe disabled list controls');
  f.renderer.opaque = true; f.group.needsUpdate = true;
  assert.throws(() => f.capture(), {code: 'THREE_NODE_PROGRAM_MATERIAL'});
});

test('bundle raster snapshots follow recorded bindings through replay and rebuild', t => {
  const f = fixture(t), object = f.mesh();
  const cold = f.capture().draws[0].binding;
  assert.equal(cold.bundleRasterKey, JSON.stringify({side: T.FrontSide}));
  object.material.side = T.BackSide;
  object.material.needsUpdate = true;
  const warm = f.capture().draws[0].binding;
  assert.equal(warm, cold);
  f.group.needsUpdate = true;
  const rebuilt = f.capture().draws[0].binding;
  assert.notEqual(rebuilt, cold);
  assert.equal(rebuilt.bundleRasterKey, JSON.stringify({side: T.BackSide}));
  assert.equal(cold.bundleRasterKey, JSON.stringify({side: T.FrontSide}));
});

for (const [flag, expression] of [['alphaHash', /getAlphaHashThreshold/], ['alphaToCoverage', /fwidth/]])
test(`moving bundles keep recorded alpha state until re-recording (${flag})`, t => {
  const f = fixture(t), material = new T.MeshLambertNodeMaterial({alphaTest: .375, opacity: .5});
  const mesh = f.mesh(material);
  f.renderer.currentSamples = 4;
  f.group.static = false;
  f.scene.add(new T.DirectionalLight());
  const draw = () => { mesh.position.x += .125; return f.capture().draws[0]; };
  const first = draw(), saved = uniform(first, 'object').slice();
  assert.doesNotMatch(first.binding.nodeProgram.fragment, expression);
  material[flag] = true;
  assert.equal(draw().binding, first.binding);
  material.needsUpdate = true;
  const warm = draw();
  assert.equal(warm.binding, first.binding);
  assert.notDeepEqual(uniform(warm, 'object'), saved, 'FULL still updates the moving object');
  f.group.needsUpdate = true;
  const next = draw();
  assert.match(next.binding.nodeProgram.fragment, expression);
  material[flag] = false;
  material.needsUpdate = true;
  assert.equal(draw().binding, next.binding);
  f.group.needsUpdate = true;
  assert.doesNotMatch(draw().binding.nodeProgram.fragment, expression);
  assert.deepEqual(uniform(first, 'object'), saved);
});

test('static source bundles retain local uniforms while shared camera state advances', t => {
  const f = fixture(t), object = f.mesh();
  const first = f.capture().draws[0], local = uniform(first, 'object').slice(), camera = uniform(first, 'render').slice();
  const still = f.capture().draws[0];
  assert.equal(uniform(still, 'object'), uniform(first, 'object'));
  assert.equal(uniform(still, 'render'), uniform(first, 'render'));
  object.position.x = 2; object.material.color.setRGB(.25, .5, .75); f.camera.position.x = 1;
  const shared = f.capture().draws[0];
  assert.equal(uniform(shared, 'object'), uniform(first, 'object'));
  assert.deepEqual(uniform(first, 'render'), camera, 'moving the camera preserves queued draws');
  assert.deepEqual(uniform(shared, 'object'), local); assert.notDeepEqual(uniform(shared, 'render'), camera);
  f.group.static = false;
  const full = f.capture().draws[0];
  assert.notDeepEqual(uniform(full, 'object'), local);
  assert.deepEqual(uniform(first, 'object'), local, 'earlier accepted frames retain their bytes');
});

test('each warm replay protects shared vertex and index reads without inspecting replacements', t => {
  const f = fixture(t), mesh = f.mesh(new T.MeshToonNodeMaterial()), geometry = mesh.geometry;
  f.mesh(new T.MeshToonNodeMaterial(), f.group, geometry);
  const position = geometry.attributes.position, index = geometry.index;
  const replacement = position.clone(), material = new T.MeshBasicNodeMaterial();
  let check = false, checks = 0;
  material.colorNode = T.TSL.uniform(.5).onObjectUpdate(() => {
    if (check) withThreeNativeComputePrerequisites(f.renderer, () => {
      const compute = buffer => assertThreeNativeComputeOutsideCapture(f.renderer, [buffer]);
      assert.throws(() => compute(position), {code: 'THREE_COMPUTE_REENTRY'});
      assert.throws(() => compute(index), {code: 'THREE_COMPUTE_REENTRY'});
      assert.doesNotThrow(() => compute(replacement));
      checks++;
    }, true);
    return .5;
  });
  f.mesh(material, f.scene);
  f.capture();
  geometry.setAttribute('position', replacement);
  geometry.setIndex(index.clone());
  const reads = [];
  for (const [owner, name] of [[geometry, 'attributes'], [geometry, 'index'], [geometry, 'indirect'], [mesh, 'occlusionTest']]) {
    const value = owner[name];
    Object.defineProperty(owner, name, {configurable: true, get() { reads.push(name); return value; }});
  }
  check = true;
  for (let i = 0; i < 2; i++) {
    const {draws} = f.capture();
    assert.equal(draws[0].bundleGeometry.geometry, draws[1].bundleGeometry.geometry);
  }
  assert.equal(checks, 2);
  assert.deepEqual(reads, []);
});

for (const custom of [false, true]) test(custom
  ? 'application-keyed Toon materials still inspect resource aliases per object'
  : 'ordinary Toon objects share one resource alias walk until the source builder retires', t => {
  const f = fixture(t), geometry = new T.BoxGeometry();
  f.scene.add(new T.DirectionalLight());
  const add = color => {
    const material = new T.MeshToonNodeMaterial({color});
    if (custom) material.customProgramCacheKey = () => 'application';
    return f.mesh(material, f.group, geometry);
  };
  const children = T.Node.prototype.getChildren;
  let walks = 0;
  t.mock.method(T.Node.prototype, 'getChildren', function (...args) {
    if (this instanceof T.LightingContextNode) walks++;
    return children.apply(this, args);
  });
  const red = add(0xff0000);
  f.capture();
  assert.ok(walks > 0);
  const cold = walks, green = add(0x00ff00);
  f.group.needsUpdate = true;
  const draws = f.capture().draws;
  if (custom) assert.ok(walks > cold);
  else assert.equal(walks, cold);
  assert.equal(draws.length, 2);
  assert.notDeepEqual(uniform(draws[0], 'object'), uniform(draws[1], 'object'));
  red.material.dispose(); green.material.dispose();
  assert.equal(f.programs.diagnostics.programs, 0);
  const beforeRebuild = walks;
  f.group.needsUpdate = true;
  f.capture();
  assert.ok(walks > beforeRebuild);
});

for (const rerecord of [false, true])
test(`Toon bundles keep the selected renderer context through node updates (re-recorded ${rerecord})`, t => {
  const f = fixture(t), frame = f.renderer._nodes.nodeFrame;
  f.scene.add(new T.DirectionalLight());
  const objects = [0xff0000, 0x00ff00].map(color => f.mesh(new T.MeshToonNodeMaterial({color})));
  const cold = f.capture().draws;
  f.group.static = false;
  for (const object of objects) object.rotation.y += .25;
  let reads = 0, context = f.renderer.contextNode;
  Object.defineProperty(f.renderer, 'contextNode', {get() { reads++; return context; }});
  const live = f.capture().draws;
  assert.equal(live.length, objects.length);
  for (let i = 0; i < live.length; i++) assert.notDeepEqual(uniform(live[i], 'object'), uniform(cold[i], 'object'));
  assert.equal(reads, 0);

  if (rerecord) {
    f.group.needsUpdate = true;
    assert.deepEqual(f.capture().draws.map(draw => draw.binding.retained), [true, true]);
    assert.ok(reads > 0);
    reads = 0;
  }
  objects[1].rotation.y += .25; // Force a FULL update on the second draw.
  const update = frame.updateNode;
  let changed = false;
  frame.updateNode = function(node) {
    if (this.object === objects[1] && !changed) {
      changed = true;
      context = T.TSL.builtinAOContext(T.TSL.float(.5));
    }
    return update.call(this, node);
  };
  const updated = f.capture().draws;
  assert.equal(changed, true);
  assert.notDeepEqual(uniform(updated[1], 'object'), uniform(live[1], 'object'));
  objects[0].position.x += .25;
  assert.equal(f.capture().draws.length, 2);
  assert.equal(reads, 0);
  f.group.needsUpdate = true;
  assert.equal(f.capture().draws.length, 2);
  assert.ok(reads > 0, 'a new recording selects the changed renderer context');
  reads = 0;
  context = T.TSL.context();
  objects[0].position.x += .25;
  assert.equal(f.capture().draws.length, 2);
  assert.equal(reads, 0, 'the selected lighting nodes survive clearing the public context');
});

test('full bundle draws share plain material checks but read again after node updates', t => {
  const f = fixture(t), material = new T.MeshToonMaterial(), object = f.mesh(material);
  f.group.static = false;
  f.capture();
  object.position.x++;
  // Each complete admission-view walk compares the same userData identity.
  const is = Object.is, marker = material.userData;
  let copies = 0;
  try {
    Object.is = (a, b) => {
      if (a === marker && b === marker) copies++;
      return is(a, b);
    };
    f.capture();
  } finally { Object.is = is; }
  assert.ok(copies > 0 && copies <= 8, `unexpected material walks: ${copies}`);

  object.position.x++;
  const frame = f.renderer._nodes.nodeFrame, update = frame.updateNode;
  frame.updateNode = function(node) {
    if (this.object === object) material.backdropNode ??= T.TSL.color(0xff0000);
    return update.call(this, node);
  };
  assert.throws(() => f.capture(), /Native backdrop or alpha graph changed/);
});

for (const rerecord of [false, true])
test(rerecord ? 're-recorded Toon bundles keep their unshadowed node when an update turns on casting' :
  'warm Toon draws keep their selected lighting graph and refresh live light values', t => {
  const f = fixture(t), frame = f.renderer._nodes.nodeFrame, light = new T.DirectionalLight();
  f.scene.add(light);
  const mesh = f.mesh(new T.MeshToonNodeMaterial()), cold = f.capture().draws[0];
  f.group.static = false;
  mesh.rotation.y += .25;
  light.intensity = 3;
  frame.frameId++;
  const stringify = JSON.stringify, lightKey = stringify([[light.id, false, null, false, null, false, null, null, null, null, null]]);
  const keys = new Set(['[]', '[true,null,null,null]', lightKey, stringify([lightKey, null])]);
  const repeated = [];
  let live;
  try {
    JSON.stringify = function(...args) {
      const result = stringify(...args);
      if (keys.has(result)) repeated.push(result);
      return result;
    };
    live = f.capture().draws[0];
  } finally { JSON.stringify = stringify; }
  assert.notDeepEqual(uniform(live, 'render'), uniform(cold, 'render'));
  assert.deepEqual(repeated, []);

  if (rerecord) {
    f.group.needsUpdate = true;
    assert.equal(f.capture().draws[0].binding.retained, true);
  }
  mesh.rotation.y += .25;
  const update = frame.updateNode;
  frame.updateNode = function(node) {
    if (this.object === mesh) light.castShadow = true;
    return update.call(this, node);
  };
  const replay = f.capture().draws[0];
  assert.equal(light.castShadow, true);
  light.colorNode = T.TSL.color(0x2244ff);
  light.intensity = 0.25;
  frame.frameId++;
  mesh.rotation.y += .25;
  const changed = f.capture().draws[0];
  assert.equal(changed.binding, replay.binding);
  assert.notDeepEqual(uniform(changed, 'render'), uniform(replay, 'render'));
});

test('moving Toon bundles keep ordered version reads and validate instanced neighbors after node updates', t => {
  const f = fixture(t), mesh = f.mesh(new T.MeshToonNodeMaterial()), frame = f.renderer._nodes.nodeFrame;
  const neighbor = new T.InstancedMesh(mesh.geometry, new T.MeshToonNodeMaterial(), 2);
  f.group.static = false;
  f.scene.add(new T.DirectionalLight());
  f.group.add(neighbor);
  const cold = f.capture(), original = uniform(cold.draws.find(d => d.object === mesh), 'object').slice();
  const version = mesh.material.version, update = frame.updateNode, order = [];
  Object.defineProperty(mesh.material, 'version', {get() { order.push('version'); return version; }});
  let replace = false;
  frame.updateNode = function(node) {
    if (this.object === mesh && order.at(-1) !== 'update') order.push('update');
    if (this.object === neighbor && replace) {
      replace = false;
      neighbor.instanceMatrix = neighbor.instanceMatrix.clone();
    }
    return update.call(this, node);
  };
  mesh.rotation.y += .25;
  const moved = f.capture();
  assert.deepEqual(order, ['version', 'update', 'version']);
  assert.notDeepEqual(uniform(moved.draws.find(d => d.object === mesh), 'object'), original);
  assert.deepEqual(uniform(cold.draws.find(d => d.object === mesh), 'object'), original);
  neighbor.rotation.x += .25;
  replace = true;
  assert.throws(() => f.capture(), /instance matrix\/color identity/);
});

test('moving bundles update selected analytic lights without consulting the registry again', t => {
  const f = fixture(t), light = new T.DirectionalLight(), mesh = f.mesh(new T.MeshToonNodeMaterial());
  f.scene.add(light); f.group.static = false;
  const draw = () => {
    f.renderer._nodes.nodeFrame.frameId++;
    mesh.rotation.y += .1;
    return f.capture().draws[0];
  };
  const first = draw(), before = uniform(first, 'render').slice();
  const library = f.renderer.library, lookup = library.getLightNodeClass;
  let reads = 0;
  Object.defineProperty(library, 'getLightNodeClass', {get() { reads++; return lookup; }});
  light.intensity = .375;
  const second = draw();
  assert.equal(reads, 0);
  assert.notDeepEqual(uniform(second, 'render'), before);
  assert.deepEqual(uniform(first, 'render'), before);
  library.lightNodes.delete(T.DirectionalLight);
  assert.equal(draw().binding, first.binding);
  library.lightNodes.set(T.DirectionalLight, T.DirectionalLightNode);
  f.group.needsUpdate = true;
  draw();
  assert.equal(reads, 0);
  f.scene.add(new T.AmbientLight());
  f.group.needsUpdate = true;
  draw();
  assert.equal(reads, 2, 'one lookup per analytic light in the new builder');
});

test('direct PBR inspection keeps a built light after deregistration but still admits new identities separately', t => {
  const f = fixture(t), light = new T.DirectionalLight();
  f.renderer.backend.utils = {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})};
  const mesh = f.mesh(new T.MeshStandardNodeMaterial(), f.scene);
  f.scene.add(light);
  const context = {scene: f.scene, camera: f.camera, lights: [light], scenePMREM: null, sourceRenderContext: 'default'};
  const draw = () => {
    f.renderer.info.calls++;
    f.programs.inspect(mesh.material, mesh, context);
    return f.programs.compile(mesh.material, mesh, context);
  };
  const first = draw();
  f.renderer.library.lightNodes.delete(T.DirectionalLight);
  mesh.rotation.x += .1;
  assert.equal(draw(), first);
  const fresh = new T.DirectionalLight(), created = [];
  f.renderer.library.lightNodes.set(T.DirectionalLight, class extends T.DirectionalLightNode {
    constructor(light) { super(light); created.push(light); }
  });
  f.scene.add(fresh); context.lights.push(fresh);
  assert.notEqual(draw(), first);
  assert.deepEqual(created, [fresh]);
});

test('moving bundles keep live references to their recorded fog until re-recording', t => {
  const f = fixture(t), mesh = f.mesh(new T.MeshBasicNodeMaterial());
  f.group.static = false;
  const draw = () => { mesh.rotation.x += .1; return f.capture().draws[0]; };
  const values = draw => {
    const bytes = uniform(draw, 'render');
    return [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)].slice(32, 37);
  };
  const bare = draw(), fog = f.scene.fog = new T.Fog(new T.Color(.125, .25, .5), 1, 9);
  assert.equal(draw().binding, bare.binding);
  f.group.needsUpdate = true;
  const linear = draw();
  assert.notEqual(linear.binding.nodeProgram.fragment, bare.binding.nodeProgram.fragment);
  f.scene.fog = new T.FogExp2(0xff0000, .375);
  let reads = 0;
  Object.defineProperty(f.scene, 'fogNode', {configurable: true, get() { reads++; return null; }});
  fog.color.setRGB(.75, .5, .25); fog.near = 2;
  const replay = draw();
  assert.equal(reads, 0);
  assert.equal(replay.binding, linear.binding);
  assert.deepEqual(values(replay), [.75, .5, .25, 2, 9]);
  assert.deepEqual(values(linear), [.125, .25, .5, 1, 9]);
  f.group.needsUpdate = true;
  const exponential = draw();
  assert.equal(reads, 2, 'one scene key and one new builder select the fog node');
  assert.deepEqual(values(exponential).slice(0, 4), [1, 0, 0, .375]);
  f.scene.fog = null;
  assert.equal(draw().binding, exponential.binding);
  assert.equal(reads, 2);
  f.group.needsUpdate = true;
  assert.equal(draw().binding.nodeProgram.fragment, bare.binding.nodeProgram.fragment);
});

test('re-recording a bundle keeps the material fog switch until the source render object invalidates', t => {
  const f = fixture(t), material = new T.MeshToonNodeMaterial(), mesh = f.mesh(material);
  f.scene.fog = new T.Fog(0x22bbe0, .2, 5);
  f.scene.add(new T.DirectionalLight());
  const record = () => {
    f.group.needsUpdate = true;
    mesh.rotation.y += .1;
    return f.capture().draws[0].binding.nodeProgram.fragment;
  };
  const enabled = record();
  material.fog = false;
  assert.equal(record(), enabled);
  material.needsUpdate = true;
  const disabled = record();
  assert.notEqual(disabled, enabled);
  material.fog = true;
  assert.equal(record(), disabled);
  f.scene.add(new T.AmbientLight());
  assert.notEqual(record(), disabled);
});

test('unchanged bundle draws borrow one context without leaking into later updates or queued frames', t => {
  const f = fixture(t), geometry = new T.BoxGeometry();
  f.renderer.domElement = {width: 720, height: 480};
  f.scene.add(new T.DirectionalLight());
  for (let i = 0; i < 5; i++) f.mesh(new T.MeshToonNodeMaterial({color: i + 1}), f.group, geometry);
  const first = f.capture().draws;
  const {NONE, SHARED, FULL} = T.RenderObjectRefreshType;
  const capture = () => {
    const contexts = [], kinds = [], sizes = [], indirect = new Set();
    const observe = {...f.programs, captureDraw(descriptor, context) {
      if (context.captureIndirect) indirect.add(context.captureIndirect);
      return f.programs.captureDraw(descriptor, context);
    }, refresh(descriptor, context) {
      const draw = first[contexts.length];
      assert.equal(context.object, draw.object);
      assert.equal(context.material, draw.material);
      assert.equal(context.bundleToken, draw.binding.bundleToken);
      assert.equal(context.refreshType, undefined);
      assert.equal(context.beforeDone, undefined);
      assert.equal(context.indirectSource, undefined);
      assert.equal(context.captureIndirect, undefined);
      contexts.push(context); sizes.push(context.renderContext);
      const kind = f.programs.refresh(descriptor, context);
      kinds.push(kind); return kind;
    }};
    Object.freeze(observe);
    const draws = f.capture({getPrograms: () => observe}).draws;
    assert.equal(new Set(sizes).size, draws.length);
    assert.equal(indirect.size, 1, 'one indirect upload callback per capture, including dynamic bundles');
    return {contexts, draws, kinds, sizes};
  };
  f.camera.position.y++;
  const warm = capture();
  assert.deepEqual(warm.kinds, [SHARED, NONE, NONE, NONE, NONE]);
  assert.equal(new Set(warm.contexts).size, 2);
  assert.equal(warm.contexts[0].object, first[0].object);
  const prior = uniform(warm.draws[3], 'object').slice();
  f.group.static = false;
  for (const object of f.group.children) object.position.x++;
  const moving = capture();
  assert.deepEqual(moving.kinds, Array(5).fill(FULL));
  assert.equal(new Set([...warm.contexts, ...moving.contexts]).size, 7);
  for (const [i, context] of moving.contexts.entries()) {
    assert.equal(context.indirectSource, moving.draws[i], 'a wrapper can keep a completed update');
    assert.equal(context.refreshType, FULL);
  }
  assert.ok(moving.sizes.every((size, i) => size === warm.sizes[i]));
  f.renderer.domElement.width = 320;
  const resized = capture();
  assert.ok(resized.sizes.every((size, i) => size.width === 320 && moving.sizes[i].width === 720));
  f.renderer.domElement.height = 240;
  const shorter = capture(), stable = capture();
  assert.ok(shorter.sizes.every((size, i) => size.height === 240 && resized.sizes[i].height === 480 &&
    size === stable.sizes[i]));
  assert.notDeepEqual(uniform(moving.draws[3], 'object'), prior);
  assert.deepEqual(uniform(warm.draws[3], 'object'), prior);
});

function directToonScene(f) {
  const geometry = new T.BoxGeometry();
  f.scene.add(new T.DirectionalLight());
  for (const color of [0xff0000, 0x00ff00]) {
    const mesh = new T.Mesh(geometry, new T.MeshToonNodeMaterial({color, side: T.DoubleSide}));
    mesh.onBeforeRender = () => {};
    mesh.frustumCulled = false; f.scene.add(mesh);
  }
}

test('direct renderer draws share accepted camera bytes and keep queued camera generations separate', async t => {
  const f = await gpuFixture(t); directToonScene(f);
  const render = () => f.renderer.render(f.scene, f.camera);
  render(); await f.renderer.waitForGPU();
  const entry = f.renderer._dispatcher.entry(f.scene), {bridge} = entry, frames = [];
  entry.bridge = Object.create(bridge, {render: {value(camera, frame, options, ...rest) {
    frames.push(options.nodeFrame.draws);
    return bridge.render(camera, frame, options, ...rest);
  }}});
  try {
    render(); f.camera.position.y = 1; render(); await f.renderer.waitForGPU();
    frames[0][0].object.position.x = 2;
    render(); await f.renderer.waitForGPU();
  } finally { entry.bridge = bridge; }
  assert.equal(frames.length, 3);
  for (const [a, b] of frames) {
    assert.ok(!a.nodeBundle && !b.nodeBundle);
    assert.ok(uniform(a, 'render') instanceof Uint8Array);
    assert.equal(uniform(a, 'render'), uniform(b, 'render'));
    assert.notDeepEqual(uniform(a, 'object'), uniform(b, 'object'));
  }
  assert.notDeepEqual(uniform(frames[0][0], 'render'), uniform(frames[1][0], 'render'));
  const first = frames[0][0].object;
  const objectBytes = frames.map(draws => uniform(draws.find(draw => draw.object === first), 'object'));
  assert.equal(objectBytes[0], objectBytes[1], 'unchanged object keeps its private packet on camera motion');
  assert.notDeepEqual(objectBytes[1], objectBytes[2]);
});

test('direct scene capture callers still own independent uniform arrays', t => {
  const f = fixture(t); directToonScene(f);
  const [a, b] = f.capture().draws;
  const original = uniform(b, 'render').slice();
  uniform(a, 'render').fill(0xff);
  assert.deepEqual(uniform(b, 'render'), original);
  assert.deepEqual(uniform(f.capture().draws[0], 'render'), original);
});

test('camera-only direct draws have no pending refresh for an empty set of bindings', t => {
  const f = fixture(t), retained = [];
  f.renderer.isWebGPURenderer = true;
  directToonScene(f);
  const programs = {...f.programs, retainFogResources(descriptor, context, resources) {
    retained.push([context.object, resources]);
    return f.programs.retainFogResources(descriptor, context, resources);
  }};
  const capture = () => f.capture({shareUniformSnapshots: true, getPrograms: () => programs}).draws;
  const cold = capture(), prior = uniform(cold[0], 'render').slice();
  assert.equal(retained.length, 2);
  const empty = retained[0][1];
  assert.ok(Object.isFrozen(empty) && Object.isFrozen(empty.textures));
  retained.length = 0;
  f.camera.position.y++;
  const warm = capture();
  assert.equal(retained.length, 0);
  assert.notDeepEqual(uniform(warm[0], 'render'), prior);
  assert.deepEqual(uniform(cold[0], 'render'), prior);
  const moved = cold[1].object;
  moved.position.x++;
  capture();
  assert.equal(retained.length, 1);
  assert.equal(retained[0][0], moved);
  assert.equal(retained[0][1], empty);
});

test('retained input selection belongs to one program and geometry, and expires on disposal or a new map', t => {
  const f = fixture(t), calls = [];
  f.renderer.isWebGPURenderer = true;
  f.renderer.backend.utils = {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})};
  const mesh = f.mesh(new T.MeshToonNodeMaterial(), f.scene);
  mesh.onBeforeRender = () => {};
  f.scene.add(new T.DirectionalLight());
  const capture = options => f.capture({shareUniformSnapshots: true, ...options});
  const cold = capture(), warm = capture(), program = cold.draws[0].binding.nodeProgram;
  assert.equal(warm.draws[0].binding.nodeProgram, program);
  assert.equal(warm.draws[0].binding.retained, true);
  assert.equal(usesThreeSourceGeometryAndUniforms(f.programs, program, mesh.geometry), true);
  assert.equal(usesThreeSourceGeometryAndUniforms(f.programs, program, new T.BoxGeometry()), false);
  assert.equal(warm.bytes, program.uniformBytes);
  assert.throws(() => capture({maxUniformBytes: warm.bytes - 1}), {code: 'THREE_NODE_PROGRAM_LIMIT'});
  const wrapped = {...f.programs, get retainedHit() { return f.programs.retainedHit; }};
  for (const key of ['geometry', 'sampledBindings', 'storage', 'vertexStorage', 'attributeBytes']) {
    wrapped[key] = d => { calls.push(key); return f.programs[key](d); };
  }
  assert.equal(usesThreeSourceGeometryAndUniforms(wrapped, program, mesh.geometry), false);
  capture({getPrograms: () => wrapped});
  assert.deepEqual(calls, ['geometry', 'sampledBindings', 'storage', 'vertexStorage', 'attributeBytes']);
  mesh.material.dispose();
  assert.equal(usesThreeSourceGeometryAndUniforms(f.programs, program, mesh.geometry), false);
  mesh.material.map = new T.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1);
  mesh.material.needsUpdate = true;
  const owner = {captureDispatch: run => run(), captureBinding: b => ({texture: b.texture}), release() {}};
  for (let i = 0; i < 2; i++) {
    const [mapped] = capture({getTextures: () => owner}).draws;
    assert.equal(usesThreeSourceGeometryAndUniforms(f.programs, mapped.binding.nodeProgram, mesh.geometry), false);
    assert.equal(mapped.nodeTextures[0].lease.texture, mesh.material.map);
  }
});

test('idle direct observers keep private uniform lists across uploads but detach for camera changes and public captures', t => {
  const f = fixture(t);
  f.renderer.isWebGPURenderer = true;
  directToonScene(f);
  const capture = (shareUniformSnapshots = true) => f.capture({shareUniformSnapshots}).draws;
  const [first, second] = capture();
  second.object.static = true;
  const idle = capture()[1];
  assert.ok(Object.isFrozen(idle.nodeUniforms));
  assert.equal(idle.nodeUniforms, second.nodeUniforms);
  assert.equal(capture()[1].nodeUniforms, idle.nodeUniforms);

  const position = first.object.geometry.attributes.position;
  position.setX(0, 17); position.needsUpdate = true;
  const uploaded = capture()[1];
  assert.equal(uploaded.nodeUniforms, idle.nodeUniforms);
  assert.equal(uploaded.bundleGeometry.geometry.attributes.position.getX(0), 17);
  assert.notEqual(idle.bundleGeometry.geometry.attributes.position.getX(0), 17);

  const camera = uniform(idle, 'render').slice();
  f.camera.position.y++;
  const moved = capture()[1];
  assert.notEqual(moved.nodeUniforms, idle.nodeUniforms);
  assert.notDeepEqual(uniform(moved, 'render'), camera);
  assert.deepEqual(uniform(idle, 'render'), camera);
  assert.equal(uniform(moved, 'object'), uniform(idle, 'object'));
  const external = capture(false)[1], resumed = capture()[1];
  for (const draw of [moved, resumed]) {
    assert.notEqual(draw.nodeUniforms, external.nodeUniforms);
    assert.notEqual(uniform(draw, 'object'), uniform(external, 'object'));
  }
  assert.equal(capture()[1].nodeUniforms, resumed.nodeUniforms);
});

test('idle direct observers skip empty node phases without skipping object hooks or program wrappers', t => {
  const f = fixture(t), phases = [], hooks = [];
  f.renderer.isWebGPURenderer = true;
  directToonScene(f);
  const capture = (programs = f.programs) =>
    f.capture({shareUniformSnapshots: true, getPrograms: () => programs}).draws;
  const second = capture()[1].object;
  second.onBeforeRender = () => hooks.push('before');
  second.onAfterRender = () => hooks.push('after');
  const {needsRefresh} = T.NodeMaterialObserver.prototype;
  let idle = 0, writes = 0;
  t.mock.method(T.NodeMaterialObserver.prototype, 'needsRefresh', function (object, frame) {
    const kind = needsRefresh.call(this, object, frame);
    if (object.object !== second || kind !== T.RenderObjectRefreshType.NONE) return kind;
    idle++;
    if (idle === 1) {
      // Each node phase used to rebind the same render context after refresh.
      let context = object.context;
      Object.defineProperty(object, 'context', {get: () => context, set(value) { context = value; writes++; }});
    }
    return kind;
  });
  f.camera.position.y++;
  const [shared, unchanged] = capture();
  assert.equal(idle, 1);
  assert.ok(writes <= 1, 'only packet capture may rebind the idle context');
  assert.equal(uniform(shared, 'render'), uniform(unchanged, 'render'));
  capture({...f.programs,
    before(d, c) { if (c.object === second) phases.push('before'); return f.programs.before(d, c); },
    after(d, c) { if (c.object === second) phases.push('after'); return f.programs.after(d, c); }});
  assert.equal(idle, 2);
  assert.deepEqual(phases, ['before', 'after']);
  assert.deepEqual(hooks, ['before', 'after', 'before', 'after']);
});

test('moving retained direct draws enter the before frame only for actual node work', t => {
  const f = fixture(t), calls = [], entered = [];
  f.renderer.isWebGPURenderer = true;
  directToonScene(f);
  const live = f.mesh(new T.MeshToonNodeMaterial(), f.scene);
  const color = live.material.colorNode = T.TSL.uniform(.5);
  color.updateBeforeType = 'object';
  color.updateBefore = frame => { calls.push(['before', frame.object]); };
  color.onObjectUpdate(frame => { calls.push(['update', frame.object]); return .25; });
  const draws = f.capture({shareUniformSnapshots: true}).draws;
  for (const draw of draws) draw.object.position.x += .1;
  calls.length = 0;
  const frame = f.renderer._nodes.nodeFrame;
  let object = frame.object, before = false;
  Object.defineProperty(frame, 'object', {get: () => object, set(value) {
    if (before && value?.isMesh) entered.push(value);
    object = value;
  }});
  const programs = {...f.programs,
    get retainedHit() { return f.programs.retainedHit; },
    before(descriptor, context) {
      before = true;
      try { return f.programs.before(descriptor, context); } finally { before = false; }
    }};
  const moved = f.capture({shareUniformSnapshots: true, getPrograms: () => programs}).draws;
  assert.deepEqual(calls, [['before', live], ['update', live]]);
  assert.deepEqual(entered.map(mesh => mesh.id), [live.id]);
  assert.notDeepEqual(uniform(moved[0], 'object'), uniform(draws[0], 'object'));
});

test('private direct observers share live dimensions until a resize, excluding custom observers and wrappers', t => {
  const f = fixture(t), sizes = [];
  f.renderer.isWebGPURenderer = true;
  const canvas = f.renderer.domElement = {width: 512, height: 320};
  directToonScene(f);
  const {needsRefresh} = T.NodeMaterialObserver.prototype;
  let resize = false;
  t.mock.method(T.NodeMaterialObserver.prototype, 'needsRefresh', function (object, frame) {
    sizes.push(object.context);
    if (resize) canvas.height = 480;
    return needsRefresh.call(this, object, frame);
  });
  const capture = (programs = f.programs) => {
    sizes.length = 0;
    f.capture({shareUniformSnapshots: true, getPrograms: () => programs});
    return sizes.slice();
  };
  const [a, b] = capture();
  assert.equal(a, b);
  assert.ok(Object.isFrozen(a));
  resize = true;
  const [before, after] = capture();
  assert.deepEqual(before, {width: 512, height: 320});
  assert.deepEqual(after, {width: 512, height: 480});
  const [one, two] = capture({...f.programs});
  one.width = 1;
  assert.equal(two.width, 512);
  class Custom extends T.MeshToonNodeMaterial {
    setupObserver(builder) {
      const observer = super.setupObserver(builder), refresh = observer.needsRefresh;
      observer.needsRefresh = function (object, frame) {
        object.context.width = 7;
        return refresh.call(this, object, frame);
      };
      return observer;
    }
  }
  f.mesh(new Custom(), f.scene);
  assert.deepEqual(capture().map(size => size.width).sort((x, y) => x - y), [7, 512, 512]);
});

test('direct draws isolate observer state, live node updates and contexts kept by a program wrapper', t => {
  const f = fixture(t), geometry = new T.BoxGeometry(), updates = [];
  const canvas = {width: 512, height: 320};
  f.renderer.isWebGPURenderer = true;
  f.renderer.domElement = canvas;
  f.renderer.sortObjects = false;
  f.scene.add(new T.DirectionalLight());
  const a = f.mesh(new T.MeshToonNodeMaterial({color: 0xff0000}), f.scene, geometry);
  const live = f.mesh(new T.MeshToonNodeMaterial(), f.scene, geometry);
  live.material.colorNode = T.TSL.uniform(.25).onObjectUpdate(({object}) => {
    updates.push(object); canvas.width += 10; return .5;
  });
  const b = f.mesh(new T.MeshToonNodeMaterial({color: 0x00ff00}), f.scene, geometry);
  const capture = getPrograms => f.capture({shareUniformSnapshots: true, ...(getPrograms ? {getPrograms} : {})}).draws;
  const cold = capture(), prior = cold.map(draw => uniform(draw, 'object').slice());
  assert.deepEqual(cold.map(draw => draw.object), [a, live, b]);
  b.position.x = 1;
  const moved = capture();
  assert.deepEqual(uniform(moved[0], 'object'), prior[0]);
  assert.notDeepEqual(uniform(moved[2], 'object'), prior[2]);
  const contexts = [];
  const observe = Object.freeze({...f.programs, captureDraw(descriptor, context) {
    contexts.push(context);
    return f.programs.captureDraw(descriptor, context);
  }});
  const wrapped = capture(() => observe);
  assert.equal(new Set(contexts).size, 3);
  assert.deepEqual(contexts.map(context => context.object), [a, live, b]);
  assert.deepEqual(contexts.map(context => context.renderContext?.width), [532, undefined, 542]);
  assert.equal(contexts[1].primitiveRefresh, undefined);
  assert.equal(contexts[1].fogRenderContext, undefined);
  for (const [i, context] of contexts.entries()) {
    assert.equal(context.indirectSource, wrapped[i]);
    assert.deepEqual(uniform(cold[i], 'object'), prior[i]);
  }
  assert.deepEqual(updates, [live, live, live]);
});

test('shared Toon camera packets follow the binding, independently of local object refresh', t => {
  const f = fixture(t), geometry = new T.BoxGeometry();
  const light = new T.DirectionalLight();
  f.scene.add(light);
  for (const color of [0xff0000, 0x00ff00]) f.mesh(new T.MeshToonNodeMaterial({color}), f.group, geometry);
  const first = f.capture().draws, camera = uniform(first[0], 'render').slice();
  const entry = f.bundles.select(f.group, f.camera, null, null).entry, recorded = entry.draws;
  assert.equal(uniform(first[0], 'render'), uniform(first[1], 'render'));
  assert.notDeepEqual(uniform(first[0], 'object'), uniform(first[1], 'object'));
  f.camera.position.y = 1;
  const refreshes = [], phases = [];
  const observe = {...f.programs,
    before(...args) { phases.push('before'); return f.programs.before(...args); },
    after(...args) { phases.push('after'); return f.programs.after(...args); },
    refresh(...args) {
      const kind = f.programs.refresh(...args);
      refreshes.push(kind);
      return kind;
    }};
  const moved = f.capture({getPrograms: () => observe}).draws;
  const {SHARED, NONE} = T.RenderObjectRefreshType;
  assert.deepEqual(refreshes, [SHARED, NONE], 'r186 updates one shared node builder per render');
  assert.deepEqual(phases, ['before', 'after']);
  assert.ok(entry.draws === recorded, 'camera motion does not replace the recorded draw list');
  assert.notEqual(moved[0].bundleGeometry, recorded[0].bundleGeometry, 'the frame still owns a lease');
  const budget = moved.flatMap(d => d.nodeUniforms).reduce((sum, bytes) => sum + bytes.byteLength, 0);
  const same = f.capture({maxUniformBytes: budget});
  assert.equal(same.bytes, budget);
  assert.ok(Object.isFrozen(moved[1].nodeUniforms));
  assert.equal(same.draws[1].nodeUniforms, moved[1].nodeUniforms);
  assert.notEqual(same.draws[1].bundleGeometry, moved[1].bundleGeometry);
  assert.equal(uniform(moved[0], 'render'), uniform(moved[1], 'render'));
  assert.notDeepEqual(uniform(moved[0], 'render'), camera);
  assert.deepEqual(uniform(first[1], 'render'), camera);
  light.intensity = 3;
  f.renderer._nodes.nodeFrame.frameId++;
  const brighter = f.capture().draws;
  assert.notEqual(brighter[1].nodeUniforms, moved[1].nodeUniforms);
  assert.equal(uniform(brighter[0], 'render'), uniform(brighter[1], 'render'));
  assert.notDeepEqual(uniform(brighter[0], 'render'), uniform(moved[0], 'render'));
  assert.deepEqual(uniform(brighter[1], 'object'), uniform(first[1], 'object'));
  f.group.static = false; f.group.children[0].position.x = 2;
  const dynamic = f.capture().draws;
  assert.ok(entry.draws === recorded, 'local uniform updates do not replace geometry leases');
  assert.notDeepEqual(uniform(dynamic[0], 'object'), uniform(first[0], 'object'));
  assert.deepEqual(uniform(dynamic[1], 'object'), uniform(first[1], 'object'));
  geometry.attributes.position.setX(0, 7);
  geometry.attributes.position.needsUpdate = true;
  const uploaded = f.capture().draws;
  assert.ok(entry.draws !== recorded);
  assert.equal(entry.draws[0].bundleGeometry.geometry, uploaded[0].bundleGeometry.geometry);
  assert.notEqual(uploaded[0].bundleGeometry.geometry, first[0].bundleGeometry.geometry);
  const replaced = entry.draws;
  f.group.needsUpdate = true;
  f.capture();
  assert.ok(entry.draws !== replaced, 'version changes rerecord unchanged geometry');
  assert.throws(() => f.capture({maxUniformBytes: budget - 1}), /pending uniform and attribute byte budget/);
});

for (const Light of [T.DirectionalLight, T.AmbientLight, T.HemisphereLight, T.PointLight])
test(`ordinary ${Light.name} bundles reselect changed lights and retain independent material owners`, t => {
  const f = fixture(t), geometry = new T.BoxGeometry(), light = new Light(0xff0000);
  f.scene.add(light);
  const a = f.mesh(new T.MeshPhongNodeMaterial(), f.group, geometry);
  f.mesh(new T.MeshPhongNodeMaterial(), f.group, geometry);
  const cold = f.capture().draws, original = uniform(cold[0], 'render').slice();
  const rerecord = () => {
    f.renderer._nodes.nodeFrame.frameId++;
    f.group.needsUpdate = true;
    return f.capture().draws;
  };
  assert.deepEqual(rerecord().map(draw => draw.binding.retained), [true, true]);
  f.scene.remove(light);
  f.scene.add(new Light(0x00ff00));
  const relit = rerecord();
  assert.deepEqual(relit.map(draw => draw.binding.retained), [false, false]);
  assert.notDeepEqual(uniform(relit[0], 'render'), original);
  assert.equal(uniform(relit[0], 'render'), uniform(relit[1], 'render'));
  assert.deepEqual(uniform(cold[0], 'render'), original);
  a.material.flatShading = true;
  a.material.needsUpdate = true;
  const changed = rerecord();
  assert.deepEqual(changed.map(draw => draw.binding.retained), [false, true]);
  assert.notEqual(changed[0].binding.nodeProgram, relit[0].binding.nodeProgram);
  assert.equal(changed[1].binding.nodeProgram, relit[1].binding.nodeProgram);
});

for (const direct of [false, true]) test(`moving ${direct ? 'private direct' : 'bundle'} objects pack contiguous matrix ranges without publishing edits in the preceding uniforms`, t => {
  const f = fixture(t), mesh = f.mesh(new T.MeshToonNodeMaterial(), direct ? f.scene : f.group);
  if (direct) mesh.material.colorNode = T.TSL.uniform(mesh.material.color);
  f.scene.add(new T.DirectionalLight()); f.group.static = false;
  let object;
  Object.assign(f.renderer.info, {memoryMap: new Map(), createProgram() {}, createUniformBuffer(binding) {
    if (binding.groupNode.name === 'object') object = binding;
  }});
  const capture = () => uniform(f.capture({shareUniformSnapshots: direct}).draws[0], 'object');
  const first = capture(), saved = first.slice();
  assert.equal(capture(), first, 'an unchanged renderer-owned block retains the first packet');
  mesh.material.color.setRGB(.75, .25, .5);
  const colorOnly = capture(), savedColor = colorOnly.slice();
  assert.equal(new Float32Array(colorOnly.buffer)[0], .75);
  assert.equal(capture(), colorOnly);
  assert.deepEqual(first, saved);
  const words = new Uint32Array(object.buffer.buffer);
  const set = Uint8Array.prototype.set, copies = [];
  t.mock.method(Uint8Array.prototype, 'set', function (bytes, ...args) {
    if (this.byteLength === first.length) copies.push(bytes.byteLength);
    return Reflect.apply(set, this, [bytes, ...args]);
  });
  words[0] = 0x7fc01234; // no update requested for the material
  mesh.rotation.x = .25;
  const moving = capture(), prior = moving.slice();
  assert.deepEqual(moving.slice(0, 32), savedColor.slice(0, 32));
  assert.notDeepEqual(moving, savedColor);
  assert.deepEqual(copies, [32, first.length - 32]);
  mesh.rotation.y = .5;
  const next = capture();
  assert.notDeepEqual(next, moving);
  mesh.material.color.setRGB(.25, .5, .75); mesh.rotation.z = 1;
  const recolored = capture();
  assert.equal(new Float32Array(recolored.buffer)[0], .25);
  mesh.rotation.x = 1;
  const last = capture();
  assert.deepEqual(last.slice(0, 32), recolored.slice(0, 32));
  if (direct) {
    const publicBytes = uniform(f.capture().draws[0], 'object');
    assert.deepEqual(publicBytes, last);
    assert.notEqual(publicBytes.buffer, last.buffer);
    publicBytes.fill(0);
    assert.deepEqual(capture(), last);
    assert.notDeepEqual(last, publicBytes);
  }
  assert.deepEqual(first, saved); assert.deepEqual(colorOnly, savedColor); assert.deepEqual(moving, prior);
});

test('unchanged generated object uniforms do not publish unrequested CPU words on a full refresh', t => {
  const f = fixture(t), mesh = f.mesh(new T.MeshBasicNodeMaterial());
  mesh.material.colorNode = T.TSL.uniform(new T.Color(.25, .5, .75));
  let object;
  Object.assign(f.renderer.info, {memoryMap: new Map(), createProgram() {}, createUniformBuffer(binding) {
    if (binding.groupNode.name === 'object') object = binding;
  }});
  const capture = () => uniform(f.capture().draws[0], 'object');
  const first = capture(), saved = first.slice();
  const update = t.mock.method(object, 'update');
  const words = new Uint32Array(object.buffer.buffer);
  words[0] = 0x7fc01234;
  const unchanged = capture();
  assert.equal(update.mock.calls.length, 1);
  assert.equal(update.mock.calls[0].result, false);
  assert.deepEqual(unchanged, saved);
  assert.deepEqual(first, saved);
});

test('a shared group version change checks its uniforms without uploading unchanged CPU words', t => {
  const f = fixture(t), material = new T.MeshBasicNodeMaterial();
  const group = T.TSL.sharedUniformGroup('palette');
  const color = T.TSL.uniform(new T.Vector4(1, 2, 3, 4)).setGroup(group);
  material.fragmentNode = color;
  f.mesh(material);
  let binding;
  Object.assign(f.renderer.info, {memoryMap: new Map(), createProgram() {}, createUniformBuffer(value) {
    if (value.groupNode === group) binding = value;
  }});
  const capture = () => uniform(f.capture().draws[0], 'palette');
  const first = capture(), saved = first.slice();
  const update = t.mock.method(binding, 'update');
  binding.buffer[0] = 15;
  binding.addUpdateRange(0, 1);
  group.needsUpdate = true;
  const unchanged = capture();
  assert.equal(update.mock.calls[0].result, false);
  assert.deepEqual(unchanged, saved);
  assert.deepEqual(binding.updateRanges, []);
  color.value.x = 7; group.needsUpdate = true;
  // A shared source builder can evaluate the changed uniform first.
  assert.equal(binding.update(), true);
  assert.equal(new Float32Array(capture().buffer)[0], 7);
  assert.equal(update.mock.calls.at(-1).result, false);
  assert.deepEqual(first, saved);
});

test('a versioned shared bundle uniform publishes only requested words and leaves earlier frames intact', t => {
  const f = fixture(t), material = new T.MeshBasicNodeMaterial();
  const group = T.TSL.sharedUniformGroup('palette');
  const data = new Float32Array(8).fill(1);
  const values = T.TSL.buffer(data, 'vec4', 2).setGroup(group);
  material.fragmentNode = values.element(0);
  f.mesh(material);
  const capture = () => uniform(f.capture().draws[0], 'palette');
  const first = capture();
  data.fill(9); values.addUpdateRange(2, 1);
  assert.equal(capture(), first);
  assert.equal(values.updateRanges.length, 1);
  group.needsUpdate = true;
  const next = capture();
  assert.deepEqual([...new Float32Array(next.buffer)], [1, 1, 9, 1, 1, 1, 1, 1]);
  assert.deepEqual([...new Float32Array(first.buffer)], Array(8).fill(1));
  assert.equal(values.updateRanges.length, 0);
});

test('shared immutable geometry is retained once per queued frame and separately per source bundle', t => {
  const f = fixture(t), geometry = new T.PlaneGeometry(), other = new T.BundleGroup();
  f.scene.add(other);
  for (const parent of [f.group, other]) {
    f.mesh(undefined, parent, geometry);
    f.mesh(undefined, parent, geometry);
  }
  const retained = group => f.bundles.select(group, f.camera, null, null, 0, false).entry.draws;
  const cold = f.capture(), first = cold.bundleGeometries[0];
  assert.equal(cold.draws.length, 4);
  assert.equal(cold.bundleGeometries.length, 1);
  for (const draw of cold.draws) assert.equal(draw.bundleGeometry, first);
  for (const group of [f.group, other]) {
    const [a, b] = retained(group);
    assert.equal(a.bundleGeometry, b.bundleGeometry);
    assert.notEqual(a.bundleGeometry, first);
  }
  assert.notEqual(retained(f.group)[0].bundleGeometry, retained(other)[0].bundleGeometry);
  const warm = f.capture();
  assert.equal(warm.bundleGeometries.length, 1);
  assert.notEqual(warm.bundleGeometries[0], first);
  assert.equal(warm.bundleGeometries[0].geometry, first.geometry);
  f.group.static = other.static = false;
  geometry.attributes.position.setX(0, 7);
  geometry.attributes.position.needsUpdate = true;
  const changed = f.capture();
  assert.equal(changed.bundleGeometries.length, 1);
  const latest = changed.bundleGeometries[0].geometry;
  assert.equal(latest.attributes.position.getX(0), 7);
  assert.equal(first.geometry.attributes.position.getX(0), -.5);
  // Retire both source owners while two generations are still in flight.
  f.bundles.dispose(); f.programs.dispose();
  f.release(warm);
  assert.equal(isRetiredBundleGeometry(first.geometry), false);
  f.release(cold);
  assert.equal(isRetiredBundleGeometry(first.geometry), true);
  assert.equal(isRetiredBundleGeometry(latest), false);
  f.release(changed);
  assert.equal(isRetiredBundleGeometry(latest), true);
});

test('dynamic observers keep independent holds on unchanged geometry across failed and queued captures', t => {
  const f = fixture(t), geometry = new T.PlaneGeometry(), holds = [];
  const material = new T.MeshBasicNodeMaterial();
  let interrupt;
  material.colorNode = T.TSL.uniform(.5).onObjectUpdate(() => {
    interrupt?.(); return .5;
  });
  const left = f.mesh(material, f.group, geometry);
  const right = f.mesh(new T.MeshBasicMaterial(), f.group, geometry);
  const programs = {...f.programs, captureDraw(...args) {
    const packet = f.programs.captureDraw(...args);
    holds.push(packet.bundleGeometry);
    return packet;
  }};
  const capture = () => {
    left.position.x++; right.position.y++;
    return f.capture({getPrograms: () => programs});
  };
  f.group.static = false;
  const first = capture(), [a, b] = holds, old = a.geometry;
  assert.equal(b.geometry, old);
  assert.notEqual(a, b);
  assert.notEqual(a, first.draws[0].bundleGeometry);
  interrupt = () => { throw new Error('after geometry capture'); };
  assert.throws(capture, /after geometry capture/);
  interrupt = null;
  const next = capture();
  assert.equal(holds[2], a); assert.equal(holds[3], b);
  assert.notEqual(first.draws[0].bundleGeometry, next.draws[0].bundleGeometry);
  assert.notDeepEqual(uniform(first.draws[0], 'object'), uniform(next.draws[0], 'object'));
  const position = geometry.attributes.position;
  position.setX(0, 9); position.needsUpdate = true;
  const changed = capture();
  assert.notEqual(holds[4], a); assert.notEqual(holds[5], b);
  assert.equal(changed.bytes, next.bytes + position.array.byteLength);
  assert.equal(holds[4].geometry.attributes.position.getX(0), 9);
  assert.equal(old.attributes.position.getX(0), -.5);
  f.bundles.dispose(); f.programs.dispose();
  f.release(first); assert.equal(isRetiredBundleGeometry(old), false);
  f.release(next); assert.equal(isRetiredBundleGeometry(old), true);
  f.release(changed); assert.equal(isRetiredBundleGeometry(holds[4].geometry), true);
});

test('direct Toon observers share one frame hold per immutable view but keep separate refresh holds', t => {
  const f = fixture(t), holds = [];
  f.renderer.isWebGPURenderer = true;
  directToonScene(f);
  const [left, right] = f.scene.children.filter(object => object.isMesh);
  const programs = {...f.programs, captureDraw(...args) {
    const packet = f.programs.captureDraw(...args);
    holds.push(packet.bundleGeometry);
    return packet;
  }};
  const capture = (shareUniformSnapshots = true) => {
    left.position.x += .1; right.position.y += .1;
    return f.capture({shareUniformSnapshots, getPrograms: () => programs});
  };
  const cold = capture(), moved = capture(), [a, b] = holds;
  for (const frame of [cold, moved]) {
    assert.equal(frame.bundleGeometries.length, 1);
    assert.equal(frame.draws.length, 2);
    for (const draw of frame.draws) assert.equal(draw.bundleGeometry, frame.bundleGeometries[0]);
    assert.notEqual(frame.bundleGeometries[0], a); assert.notEqual(frame.bundleGeometries[0], b);
  }
  assert.notEqual(a, b); assert.equal(holds[2], a); assert.equal(holds[3], b);
  assert.notEqual(cold.bundleGeometries[0], moved.bundleGeometries[0]);
  assert.notDeepEqual(uniform(cold.draws[0], 'object'), uniform(moved.draws[0], 'object'));
  const position = left.geometry.attributes.position, original = position.getX(0);
  position.setX(0, 9); position.needsUpdate = true;
  const changed = capture(), latest = holds[4].geometry;
  assert.equal(changed.bundleGeometries.length, 1);
  assert.equal(changed.bytes, moved.bytes + position.array.byteLength);
  assert.equal(a.geometry.attributes.position.getX(0), original);
  assert.equal(latest.attributes.position.getX(0), 9);
  const external = capture(false);
  left.static = true;
  f.camera.position.y++;
  const cameraOnly = f.capture({shareUniformSnapshots: true, getPrograms: () => programs});
  left.static = false;
  const resumed = capture();
  assert.notEqual(holds[6], holds[4]);
  assert.equal(holds[8], holds[6], 'camera refresh keeps the last geometry');
  assert.notEqual(holds[10], holds[6], 'a uniform refresh cannot make an exposed geometry hold private');
  f.release(cameraOnly);
  f.bundles.dispose(); f.programs.dispose(); f.release(moved); f.release(external); f.release(resumed);
  assert.equal(isRetiredBundleGeometry(a.geometry), false);
  f.release(cold); assert.equal(isRetiredBundleGeometry(a.geometry), true);
  assert.equal(isRetiredBundleGeometry(latest), false);
  f.release(changed); assert.equal(isRetiredBundleGeometry(latest), true);
});

for (const direct of [false, true]) test('a failed outer capture keeps the geometry selected by a reentrant refresh' +
  (direct ? ' on direct draws' : ''), t => {
  const f = fixture(t), material = direct ? new T.MeshToonNodeMaterial() : new T.MeshBasicNodeMaterial(), holds = [];
  let interrupt, nested;
  if (!direct) material.colorNode = T.TSL.uniform(.5).onObjectUpdate(() => { interrupt?.(); return .5; });
  const mesh = f.mesh(material, direct ? f.scene : f.group);
  if (direct) {
    f.renderer.isWebGPURenderer = true;
    f.scene.add(new T.DirectionalLight());
    mesh.onBeforeRender = () => {};
    mesh.frustumCulled = false;
    const frame = f.renderer._nodes.nodeFrame, update = frame.updateNode;
    frame.updateNode = function(node) {
      if (this.object === mesh) interrupt?.();
      return update.call(this, node);
    };
  }
  f.group.static = false;
  const programs = {...f.programs, captureDraw(...args) {
    const packet = f.programs.captureDraw(...args);
    holds.push(packet.bundleGeometry);
    return packet;
  }};
  const capture = () => {
    mesh.position.x++;
    return f.capture({getPrograms: () => programs, shareUniformSnapshots: direct});
  };
  const first = capture();
  interrupt = () => {
    interrupt = null;
    const position = mesh.geometry.attributes.position;
    position.setX(0, 7); position.needsUpdate = true;
    f.renderer.info.calls++;
    nested = capture();
    throw new Error('outer failure');
  };
  assert.throws(capture, /outer failure/);
  const latest = capture();
  assert.equal(holds.length, 3);
  assert.equal(holds[0].geometry.attributes.position.getX(0), -.5);
  assert.equal(holds[1].geometry.attributes.position.getX(0), 7);
  assert.equal(holds[2], holds[1]);
  f.release(first);
  assert.equal(isRetiredBundleGeometry(holds[0].geometry), true);
  f.bundles.dispose(); f.programs.dispose(); f.release(nested);
  assert.equal(isRetiredBundleGeometry(holds[1].geometry), false);
  f.release(latest);
  assert.equal(isRetiredBundleGeometry(holds[1].geometry), true);
});

test('static bundle draws see shared vertex and index uploads without reading private CPU edits', t => {
  const f = fixture(t), geometry = new T.PlaneGeometry(), position = geometry.attributes.position;
  const a = f.mesh(new T.MeshBasicNodeMaterial(), f.group, geometry);
  const b = f.mesh(new T.MeshBasicNodeMaterial(), f.group, geometry);
  const alias = new T.BufferGeometry().setAttribute('position', position).setIndex(geometry.index);
  const other = f.mesh(new T.MeshBasicNodeMaterial(), f.scene, alias);
  other.visible = false;
  let callbacks = 0;
  a.onBeforeRender = b.onBeforeRender = () => callbacks++;
  const sample = draw => {
    const view = draw.binding.programGeometry;
    assert.equal(view, draw.bundleGeometry.geometry);
    return [view.attributes.position.array[0], view.attributes.position.array[1], view.index.array[0], draw.count];
  };
  const original = f.capture(), old = sample(original.draws[0]);
  position.array[0] = 3; position.array[1] = 7;
  position.addUpdateRange(0, 1); position.needsUpdate = true;
  geometry.index.array[0] = 2; geometry.index.needsUpdate = true;
  geometry.setDrawRange(0, 3);
  assert.deepEqual(f.capture().draws.map(sample), [old, old]);
  other.visible = true;
  const upload = f.capture(), expected = [3, old[1], 2, 6];
  assert.deepEqual(upload.draws.map(sample), [expected, expected, expected]);
  assert.equal(upload.draws[0].bundleGeometry, upload.draws[1].bundleGeometry);
  other.visible = false;
  position.array[0] = 9; geometry.index.array[0] = 1;
  assert.deepEqual(f.capture().draws.map(sample), [expected, expected]);
  assert.deepEqual(original.draws.map(sample), [old, old]);
  assert.equal(callbacks, 2);
});

test('moving bundle draws check a shared vertex and index once per render', t => {
  const f = fixture(t), material = new T.MeshToonNodeMaterial(), geometry = new T.PlaneGeometry();
  geometry.setAttribute('normal', geometry.attributes.position);
  f.scene.add(new T.DirectionalLight());
  for (let i = 0; i < 8; i++) f.mesh(material, f.group, geometry);
  f.group.static = false;
  const capture = () => { f.group.rotation.y += .05; return f.capture().draws; };
  const first = capture(), reads = [];
  for (const [name, attribute] of [['position', geometry.attributes.position], ['index', geometry.index]]) {
    for (const key of ['version', 'usage', 'array', 'updateRanges', 'count', 'itemSize']) {
      let value = attribute[key];
      Object.defineProperty(attribute, key, {
        configurable: true, get() { reads.push(name + '.' + key); return value; }, set(next) { value = next; },
      });
    }
  }
  const expected = ['position.version', 'position.usage', 'index.version', 'index.usage'];
  for (let i = 0; i < 2; i++) {
    const draws = capture();
    assert.equal(draws.length, 8);
    assert.deepEqual(reads.splice(0), expected);
  }
  const position = geometry.attributes.position;
  position.setX(0, 2); position.addUpdateRange(0, 1); position.needsUpdate = true;
  reads.length = 0;
  for (const draw of capture()) {
    const attributes = draw.bundleGeometry.geometry.attributes;
    assert.equal(attributes.position.getX(0), 2);
    assert.equal(attributes.normal.getX(0), 2);
  }
  assert.deepEqual(reads.filter(name => name.startsWith('position.')), [
    'position.version', 'position.array', 'position.updateRanges', 'position.updateRanges', 'position.version',
  ]);
  assert.deepEqual(reads.filter(name => name.startsWith('index.')), ['index.version', 'index.usage']);
  assert.equal(first[0].bundleGeometry.geometry.attributes.position.getX(0), -.5);
});

test('dynamic bundles upload cached vertices and the current index while replaying the recorded bindings', t => {
  const f = fixture(t), object = f.mesh(new T.MeshBasicNodeMaterial());
  const {geometry} = object, position = geometry.attributes.position;
  f.group.static = false;
  const capture = () => {
    const draw = f.capture().draws[0];
    assert.equal(draw.binding.programGeometry, draw.bundleGeometry.geometry);
    return draw.binding.programGeometry;
  };
  const first = capture(), replacement = position.clone();
  replacement.setX(0, 8);
  const index = new T.Uint16BufferAttribute(geometry.index.array, 1);
  index.setX(0, 2);
  geometry.setAttribute('position', replacement);
  geometry.setIndex(index);
  object.rotation.z = .01;
  const replay = capture();
  assert.ok(index.array instanceof Uint32Array, 'the live index is uploaded even before re-recording');
  assert.equal(replay.attributes.position.getX(0), -.5);
  assert.equal(replay.index.getX(0), 0);
  position.setX(0, 3); position.needsUpdate = true;
  object.rotation.z = .02;
  const changed = capture();
  assert.equal(changed.attributes.position.getX(0), 3);
  assert.equal(changed.index.getX(0), 0);
  assert.equal(first.attributes.position.getX(0), -.5);
  assert.equal(replay.attributes.position.getX(0), -.5);
  f.group.needsUpdate = true;
  object.rotation.z = .03;
  const rebuilt = capture();
  assert.equal(rebuilt.attributes.position.getX(0), 8);
  assert.equal(rebuilt.index.getX(0), 2);
});

test('wireframe uploads follow the live material while a dynamic bundle keeps its recorded index', t => {
  const f = fixture(t), mesh = f.mesh(new T.MeshBasicNodeMaterial());
  f.group.static = false;
  const draw = () => { mesh.rotation.y += .1; return f.capture().draws[0]; };
  const indices = draw => [...draw.binding.programGeometry.index.array];
  const position = mesh.geometry.attributes.position;
  const fill = draw(), first = indices(fill);
  const index = new T.Uint16BufferAttribute([1, 3, 0, 0, 2, 1], 1);
  mesh.geometry.setIndex(index);
  mesh.material.wireframe = true;
  mesh.material.needsUpdate = true;
  position.setX(0, 2); position.needsUpdate = true;
  const replay = draw();
  assert.equal(replay.binding.nodeProgram, fill.binding.nodeProgram);
  assert.deepEqual(indices(replay), first);
  assert.equal(replay.binding.programGeometry.attributes.position.getX(0), 2);
  assert.equal(fill.binding.programGeometry.attributes.position.getX(0), -.5);
  assert.ok(index.array instanceof Uint16Array, 'only the generated edges were uploaded');
  index.setX(0, 3); // The already generated edges must not see this unmarked edit.
  f.group.needsUpdate = true;
  const edges = draw();
  assert.equal(edges.binding.nodeProgram.topology, 'lines');
  assert.equal(edges.count, 12);
  assert.deepEqual(indices(edges), [1, 3, 3, 0, 0, 1, 0, 2, 2, 1, 1, 0]);
  mesh.material.wireframe = false;
  mesh.material.needsUpdate = true;
  const lines = draw();
  assert.ok(index.array instanceof Uint32Array, 'the live fill index was uploaded');
  assert.deepEqual(indices(lines), indices(edges));
  assert.equal(lines.count, 12);
  f.group.needsUpdate = true;
  const rebuilt = draw();
  assert.equal(rebuilt.binding.nodeProgram.topology, 'triangles');
  assert.equal(rebuilt.count, 6);
  assert.deepEqual(indices(rebuilt), [3, 3, 0, 0, 2, 1]);
  assert.deepEqual(indices(fill), first);
});

test('dynamic source bundles refresh vertex bytes while recorded commands remain fixed', t => {
  const f = fixture(t), object = f.mesh(); f.group.static = false;
  const first = f.capture().draws[0], old = first.bundleGeometry.geometry.attributes.position.array.slice();
  object.geometry.attributes.position.array[0] = 7; object.geometry.attributes.position.needsUpdate = true;
  object.geometry.setDrawRange(0, 0); object.count = 0;
  const warm = f.capture().draws[0];
  assert.equal(warm.count, first.count); assert.equal(warm.instanceCount, 1);
  assert.equal(warm.bundleGeometry.geometry.attributes.position.array[0], 7);
  assert.deepEqual(first.bundleGeometry.geometry.attributes.position.array, old);
  f.group.needsUpdate = true;
  const rebuilt = f.capture().draws[0];
  assert.equal(rebuilt.count, 0); assert.equal(rebuilt.instanceCount, 0);
});

test('bundle capture follows insertion order before ordinary updates and preserves invalidation timing', t => {
  const f = fixture(t), seen = [];
  const watched = (name, parent, update = () => {}) => {
    const material = new T.MeshBasicNodeMaterial();
    material.colorNode = T.TSL.uniform(.5).onObjectUpdate(() => { seen.push(name); update(); return .5; });
    return f.mesh(material, parent);
  };
  const a = watched('bundle-a', f.group), b = watched('bundle-b', f.group);
  a.renderOrder = 10; b.renderOrder = -10;
  const ordinary = watched('ordinary', f.scene, () => { f.group.needsUpdate = true; });
  const first = f.capture();
  assert.deepEqual(seen, ['bundle-a', 'bundle-b', 'ordinary']);
  assert.deepEqual(first.draws.map(draw => draw.object), [a, b, ordinary]);
  assert.equal(f.bundles.select(f.group, f.camera, null, null).warm, false,
    'an ordinary callback after cold recording must invalidate the next bundle');
  ordinary.visible = false; seen.length = 0; f.capture();
  assert.equal(f.bundles.select(f.group, f.camera, null, null).warm, true);
  a.material.colorNode.update = () => { seen.push('warm'); f.group.needsUpdate = true; };
  f.capture();
  assert.equal(f.bundles.select(f.group, f.camera, null, null).warm, false,
    'warm callbacks cannot silently advance the recorded bundle version');
});

test('compileAsync does not record bundles and nested bundles do not execute', t => {
  const f = fixture(t), outer = f.mesh(), nested = new T.BundleGroup(); f.group.add(nested);
  f.mesh(new T.ShaderMaterial(), nested);
  const prepared = f.capture({uniforms: false, getPrograms() { assert.fail('compile-only bundle cannot construct a shader'); }});
  assert.equal(prepared.draws.length, 0); assert.equal(prepared.bindings.length, 0);
  assert.equal(f.bundles.select(f.group, f.camera, null, null).warm, false);
  const rendered = f.capture();
  assert.deepEqual(rendered.draws.map(draw => draw.object), [outer]);
  f.group.visible = false;
  assert.equal(f.capture().draws.length, 0);
});

test('compile-only inspection of other groups does not displace a live recorded bundle', t => {
  const f = fixture(t, {maxBundleEntries: 1}), original = f.mesh();
  f.capture();
  f.scene.remove(f.group);
  const preview = new T.BundleGroup(); f.scene.add(preview);
  f.mesh(new T.MeshBasicMaterial(), preview);
  f.capture({uniforms: false});
  assert.throws(() => f.capture(), /bundle records exceed their capacity/);
  f.group.remove(original); f.scene.remove(preview); f.scene.add(f.group);
  assert.equal(f.capture().draws[0].object, original, 'a live record keeps its selected object until needsUpdate');
});

test('unreachable source bundle groups or cameras release residency while queued frames retain their leases', () => {
  // Use a child process to enable explicit V8 collection without altering
  // process-wide test flags. Keep the opposite key and a second group live.
  execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import {setImmediate} from 'node:timers/promises';
    import {createThreeNodeBundles} from ${JSON.stringify(new URL('./three_node_bundles.mjs', import.meta.url).href)};
    for (const droppedKey of ['group', 'camera']) {
      const bundles = createThreeNodeBundles({}, {maxEntries: 2});
      const shared = {version: 0}, stableCamera = {}, stableGroup = {version: 0};
      const sharedRef = new WeakRef(shared);
      const stable = bundles.select(stableGroup, stableCamera, null, null);
      bundles.commit(stable, []);
      const released = [], owner = bundles.resources({capture: () => ({}), release: token => released.push(token)});
      const queued = owner.capture();
      const weak = (() => {
        const temporary = {version: 0};
        const group = droppedKey === 'group' ? temporary : shared;
        const camera = droppedKey === 'camera' ? temporary : shared;
        const selection = bundles.select(group, camera, null, null);
        // Recorded draws point back to both keys, just like real bindings.
        bundles.commit(selection, [{object: {parent: group}, camera, nodeStorage: [],
          nodeTextures: [{lease: queued}], bundleTextureOwner: owner}]);
        return new WeakRef(temporary);
      })();
      for (let i = 0; i < 40; i++) {
        await setImmediate(); globalThis.gc();
        if (!weak.deref()) break;
      }
      assert.equal(weak.deref(), undefined, droppedKey + ' retained by source bundle registry');
      bundles.select({version: 0}, {}, null, null);
      assert.equal(sharedRef.deref(), shared, 'the other key remains live');
      assert.equal(bundles.select(stableGroup, stableCamera, null, null).entry, stable.entry);
      assert.equal(released.length, 0, 'the pending frame still owns its upload');
      owner.release(queued);
      assert.deepEqual(released, [queued], 'the reclaimed record releases its own reference');
      bundles.dispose();
      assert.deepEqual(released, [queued]);
    }
  `], {timeout: 15000});
});

test('bundle records partition by source camera and attachment context rather than target identity', t => {
  const f = fixture(t); f.mesh(); f.capture();
  const otherCamera = f.camera.clone();
  assert.equal(f.bundles.select(f.group, otherCamera, null, null).warm, false);
  const first = new T.RenderTarget(16, 16), second = new T.RenderTarget(32, 32);
  f.renderer.getRenderTarget = () => first; f.capture();
  assert.equal(f.bundles.select(f.group, f.camera, second, null).warm, true);
  second.samples = 1;
  assert.equal(f.bundles.select(f.group, f.camera, second, null).warm, false, 'raw sample counts distinguish contexts');
  assert.equal(f.bundles.select(f.group, f.camera, first, null, 1).warm, false);
  assert.equal(f.bundles.select(f.group, f.camera, first, {id: 9}).warm, false);
});

test('warm DoubleSide node updates observe the public material side without replaying draw callbacks', t => {
  const f = fixture(t), seen = [], material = new T.MeshBasicNodeMaterial({transparent: true, side: T.DoubleSide});
  material.colorNode = T.TSL.uniform(.5).onObjectUpdate(frame => { seen.push(frame.material.side); return .5; });
  f.mesh(material);
  const cold = f.capture(); assert.equal(cold.draws.length, 2);
  assert.deepEqual(seen, [T.BackSide, T.FrontSide]); seen.length = 0;
  const warm = f.capture(); assert.equal(warm.draws.length, 2);
  assert.deepEqual(seen, [T.DoubleSide, T.DoubleSide]);
  assert.deepEqual(warm.draws.map(draw => draw.binding.raster.side), [T.BackSide, T.FrontSide]);
});

test('retained bundle texture leases survive frame release and warm target feedback is refused', t => {
  const f = fixture(t), target = new T.RenderTarget(8, 8), other = new T.RenderTarget(8, 8);
  const material = new T.MeshBasicMaterial({map: target.texture}); f.mesh(material);
  let captures = 0, releases = 0;
  const owner = Object.freeze({
    captureDispatch: run => run(),
    captureBinding: binding => ({texture: binding.texture, capture: ++captures}),
    release: () => { releases++; }
  });
  f.renderer.backend.utils = {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})};
  f.renderer.getRenderTarget = () => other;
  const options = {getTextures: () => owner, destination: other};
  const cold = f.capture(options); assert.ok(captures > 0);
  const count = captures;
  f.release(cold);
  const warm = f.capture(options);
  assert.equal(captures, count); assert.equal(releases, 0);
  assert.equal(warm.draws[0].nodeTextures[0].lease, cold.draws[0].nodeTextures[0].lease);
  f.renderer.getRenderTarget = () => target;
  assert.throws(() => f.capture({...options, destination: target}), {code: 'THREE_NODE_PROGRAM_FEEDBACK'});
});

test('failed bundle replacement retains the previous cache and unwinds new resource leases', t => {
  const f = fixture(t), selection = f.bundles.select(f.group, f.camera, null, null);
  let refs = 0, released = 0;
  const owner = {retain() { refs++; }, release() { refs--; released++; }};
  const first = {nodeTextures: [{lease: {}}], nodeStorage: [], bundleTextureOwner: owner};
  f.bundles.commit(selection, [first]);
  assert.equal(refs, 1);
  const failure = new Error('retired geometry'), next = {...first, bundleGeometry: {retain() { throw failure; }}};
  assert.throws(() => f.bundles.commit(selection, [first, next]), error => error === failure);
  assert.equal(refs, 1); assert.equal(released, 1); assert.equal(selection.entry.draws.length, 1);
});

async function gpuFixture(t, {camera: selectedCamera, classOptions} = {}) {
  const device = geometryDevice(); device.limits.maxTextureDimension2D = 8192;
  device.limits.maxBindingsPerBindGroup = 1000;
  device.createTexture = desc => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
    width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  let configured;
  const canvas = {width: 64, height: 64, style: {}, getContext: () => ({
    configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [64, 64], format: configured.format, usage: 16})})};
  const Renderer = createWebGPURendererClass(T, classOptions), renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const scene = new T.Scene(), group = new T.BundleGroup(), camera = selectedCamera ?? new T.PerspectiveCamera(50, 1, .1, 100);
  camera.position.z = 5; scene.add(group);
  t.after(() => renderer.dispose()); await renderer.init();
  return {renderer, device, scene, group, camera};
}
const gpuDraws = device => device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');

test('material variants share normalized geometry buffers until a new vertex upload', async t => {
  const {renderer, device, scene, camera} = await gpuFixture(t);
  const geometry = new T.PlaneGeometry();
  const position = new T.Int16BufferAttribute(
    Array.from(geometry.attributes.position.array, value => value * 32766), 3, true);
  geometry.setAttribute('position', position);
  t.after(() => geometry.dispose());
  scene.add(new T.AmbientLight());
  for (let i = 0; i < 6; i++) {
    const material = new T.MeshPhysicalNodeMaterial();
    material.roughnessNode = T.TSL.float((i + 1) / 8);
    t.after(() => material.dispose());
    scene.add(new T.Mesh(geometry, material));
  }
  renderer.render(scene, camera);
  position.setX(0, -.25); position.needsUpdate = true;
  renderer.render(scene, camera);
  await renderer.waitForGPU();
  const draws = gpuDraws(device); assert.equal(draws.length, 12);
  for (const start of [0, 6]) {
    for (const draw of draws.slice(start + 1, start + 6)) {
      for (const [slot, buffer] of draws[start].streams) assert.equal(draw.streams.get(slot), buffer);
    }
  }
  const contents = draw => [...draw.streams.values()].map(buffer => draw.contents.get(buffer));
  assert.notDeepEqual(contents(draws[0]), contents(draws[6]));
});

for (const Material of [T.MeshToonNodeMaterial, T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
test(`${Material.name} bundles select a material context on recording and keep its live uniforms`, async t => {
  const {renderer, device, scene, group, camera} = await gpuFixture(t);
  const material = new Material(), mesh = new T.Mesh(new T.BoxGeometry(), material);
  t.after(() => { mesh.geometry.dispose(); material.dispose(); });
  scene.add(new T.AmbientLight());
  group.add(mesh);
  group.static = false;
  const draw = () => { mesh.rotation.y += .25; renderer.render(scene, camera); };
  draw();
  let reads = 0, updates = 0;
  const ao = T.TSL.uniform(.75).onObjectUpdate(() => { updates++; return ao.value; });
  let context = T.TSL.builtinAOContext(ao);
  Object.defineProperty(material, 'contextNode', {enumerable: true, configurable: true, get() { reads++; return context; }});
  material.needsUpdate = true;
  draw();
  assert.equal(reads, 0);
  assert.equal(updates, 0);
  group.needsUpdate = true;
  draw();
  assert.ok(reads > 0);
  assert.equal(updates, 1);
  reads = 0;
  context = null;
  Object.defineProperty(material, 'fragmentNode', {configurable: true, get() { reads++; return null; }});
  ao.value = .25;
  draw();
  assert.equal(reads, 0);
  assert.equal(updates, 2);
  while (renderer._drain) await renderer._drain;
  const shaders = gpuDraws(device).map(draw => draw.pipeline.fragment.module.code);
  assert.equal(shaders.length, 4);
  assert.equal(shaders[0], shaders[1]);
  assert.notEqual(shaders[1], shaders[2]);
  assert.equal(shaders[2], shaders[3]);
});

for (const Material of [T.MeshToonNodeMaterial, T.MeshLambertNodeMaterial, T.MeshPhongNodeMaterial,
  T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
test(`moving ${Material.name} bundles update the recorded lit graph until re-recording`, async t => {
  const {renderer, device, scene, group, camera} = await gpuFixture(t);
  const material = new Material(), mesh = new T.Mesh(new T.BoxGeometry(), material);
  t.after(() => { mesh.geometry.dispose(); material.dispose(); });
  const light = new T.DirectionalLight();
  scene.add(light);
  group.static = false;
  group.add(mesh);
  const draw = () => { mesh.rotation.y += .125; renderer.render(scene, camera); };
  draw();
  while (renderer._drain) await renderer._drain;
  const fields = Object.getOwnPropertyDescriptors(material), reads = [];
  const slots = ['wireframe', 'geometryNode', 'lightsNode', 'envNode', 'side', 'backdropNode', 'backdropAlphaNode',
    'contextNode', 'mrtNode', 'fragmentNode'];
  for (const key of slots) Object.defineProperty(material, key, {
    configurable: true, get() { reads.push(key); return fields[key]?.value; },
  });
  const position = mesh.geometry.attributes.position;
  const watched = [[renderer, 'contextNode'], [light, 'isLight'], [light, 'map'], [light, 'colorNode'], [light, 'castShadow'],
    [mesh, 'isMesh'], [mesh, 'isSkinnedMesh'], [mesh, 'isBatchedMesh'], [mesh, 'isInstancedMesh'],
    [mesh, 'geometry'], [mesh.geometry, 'morphAttributes'], [mesh.geometry, 'index'], [mesh.geometry, 'attributes']];
  for (const [owner, key] of watched) {
    const value = owner[key];
    Object.defineProperty(owner, key, {configurable: true, get() { reads.push(key); return value; }});
  }
  for (const upload of [false, true]) {
    if (upload) position.needsUpdate = true;
    draw();
    while (renderer._drain) await renderer._drain;
    assert.deepEqual(reads.splice(0), ['isLight', 'isInstancedMesh', 'castShadow', 'index', 'wireframe'],
      'only projection, the refresh observer and Geometries.getIndex inspect these slots on replay');
  }
  for (const [owner, key] of watched) Object.defineProperty(owner, key, {value: owner[key], writable: true});
  for (const key of slots) if (fields[key]) Object.defineProperty(material, key, fields[key]);
  // LightsNode keys a spot light's color graph, but a directional light
  // keeps the analytic node it selected at construction.
  light.colorNode = T.TSL.color(0xffdd99);
  material.needsUpdate = true;
  group.needsUpdate = true;
  draw();
  material.backdropNode = T.TSL.color(0xff8844);
  material.backdropAlphaNode = T.TSL.float(.5);
  material.needsUpdate = true;
  draw();
  group.needsUpdate = true;
  draw();
  while (renderer._drain) await renderer._drain;
  const shaders = gpuDraws(device).map(draw => draw.pipeline.fragment.module.code);
  assert.equal(shaders.length, 6);
  assert.equal(shaders[1], shaders[0]);
  assert.equal(shaders[2], shaders[0]);
  assert.equal(shaders[3], shaders[0]);
  assert.equal(shaders[4], shaders[0]);
  assert.notEqual(shaders[5], shaders[0]);
});

for (const Material of [T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial])
for (const bundled of [false, true])
test(`${Material.name} selects authored lights after the source rekeys (bundled ${bundled})`, async t => {
  const {renderer, device, scene, group, camera} = await gpuFixture(t);
  const material = new Material(), mesh = new T.Mesh(new T.BoxGeometry(), material);
  t.after(() => { mesh.geometry.dispose(); material.dispose(); });
  scene.add(new T.DirectionalLight());
  group.static = false;
  (bundled ? group : scene).add(mesh);
  const draw = () => { mesh.rotation.y += .1; renderer.render(scene, camera); };
  const rebuild = () => {
    material.needsUpdate = true;
    if (bundled) group.needsUpdate = true;
    draw();
  };
  draw();
  material.lightsNode = T.TSL.lights([new T.AmbientLight(0xff88cc, 4)]);
  draw();
  rebuild();
  draw();
  material.lightsNode = null;
  draw();
  rebuild();
  while (renderer._drain) await renderer._drain;
  const shaders = gpuDraws(device).map(draw => draw.pipeline.fragment.module.code);
  assert.equal(shaders.length, 6);
  assert.equal(shaders[1], shaders[0]);
  assert.notEqual(shaders[2], shaders[0]);
  assert.equal(shaders[3], shaders[2]);
  assert.equal(shaders[4], shaders[2]);
  assert.equal(shaders[5], shaders[0]);
});

for (const textured of [false, true])
test(`completed Toon frames retire their waits before shutdown (textured=${textured})`, async t => {
  const {renderer, device, scene, group, camera} = await gpuFixture(t);
  const geometry = new T.BoxGeometry();
  const map = textured ? new T.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1) : null;
  if (map) map.needsUpdate = true;
  group.static = false;
  scene.add(new T.DirectionalLight());
  const pending = new Map(), then = Promise.prototype.then;
  // Count native reactions on promises still unsettled after a completed frame.
  // Observing a settlement uses the original method, outside the count.
  Promise.prototype.then = function (...args) {
    const result = then.apply(this, args);
    if (!pending.has(this)) {
      pending.set(this, 0);
      const retire = () => pending.delete(this);
      then.call(this, retire, retire);
    }
    pending.set(this, pending.get(this) + 1);
    return result;
  };
  try {
    const draw = async () => {
      group.rotation.y += .03;
      renderer.render(scene, camera);
      await renderer.waitForGPU();
      await new Promise(resolve => setImmediate(resolve));
      return [...pending.values()].reduce((n, count) => n + count, 0);
    };
    const add = () => group.add(new T.Mesh(geometry, new T.MeshToonNodeMaterial({map})));
    add();
    await draw();
    const baseline = await draw();
    for (let i = 0; i < 8; i++) add();
    group.needsUpdate = true;
    for (let i = 0; i < 6; i++) await draw();
    const final = await draw();
    assert.equal(gpuDraws(device).length, 65);
    assert.equal(final, baseline, 'completed frames left new pending reactions');
    t.diagnostic(JSON.stringify({baseline, final}));
  } finally {
    Promise.prototype.then = then;
  }
});

test('ArrayCamera bundled BatchedMesh refreshes once per side and replays retained view-first subdraws', async t => {
  const f = await gpuFixture(t, {camera: arrayCamera()});
  let updates = 0, selections = 0;
  const material = new T.MeshBasicNodeMaterial({transparent: true, side: T.DoubleSide, opacity: .5});
  material.colorNode = T.TSL.uniform(.5).onObjectUpdate(() => { updates++; return .5; });
  const batch = new T.BatchedMesh(4, 32, 48, material), geometry = new T.PlaneGeometry();
  const id = batch.addGeometry(geometry);
  for (const x of [-.5, .5]) batch.setMatrixAt(batch.addInstance(id), new T.Matrix4().makeTranslation(x, 0, 0));
  batch.frustumCulled = false; batch.perObjectFrustumCulled = false;
  batch.setCustomSort(list => { selections++; list.sort((a, b) => a.index - b.index); });
  f.group.add(batch); t.after(() => { batch.dispose(); geometry.dispose(); material.dispose(); });
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.deepEqual([updates, selections], [2, 1]);
  const location = f.renderer._nodeBundles.select(f.group, f.camera, null, null).entry.draws[0].binding.nodeProgram.cameraIndex;
  const indexOf = draw => {
    const {group, offsets} = draw.groups.get(location.group), resource = group.entries[0].resource;
    const bytes = draw.contents.get(resource.buffer);
    return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32((resource.offset ?? 0) + offsets[0] + location.offset, true);
  };
  const before = gpuDraws(f.device), ordinals = list => list.map(draw => draw.args[4]);
  assert.deepEqual(ordinals(before), [0, 1, 0, 1, 0, 1, 0, 1]);
  assert.deepEqual(before.map(indexOf), [0, 0, 1, 1, 0, 0, 1, 1]);
  const entry = f.renderer._nodeBundles.select(f.group, f.camera, null, null).entry;
  assert.equal(entry.draws.length, 2, 'two logical source render objects, not eight expanded commands');
  batch.setVisibleAt(0, false); batch.layers.set(7); f.camera.cameras[1].layers.set(6);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const warm = gpuDraws(f.device).slice(before.length);
  assert.deepEqual(ordinals(warm), ordinals(before)); assert.deepEqual(warm.map(indexOf), before.map(indexOf));
  assert.deepEqual([updates, selections], [4, 1]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('ArrayCamera bundled draws inherit the last ordinary viewport and retain queued child layers', async t => {
  const f = await gpuFixture(t, {camera: arrayCamera()});
  const create = f.device.createCommandEncoder;
  f.device.createCommandEncoder = () => {
    const encoder = create();
    return {...encoder, beginRenderPass(descriptor) {
      const pass = encoder.beginRenderPass(descriptor), record = f.device.passes.at(-1);
      return {...pass, setViewport(...value) { record.viewport = value; }};
    }};
  };
  let callbacks = 0;
  const bundled = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial()); bundled.frustumCulled = false;
  bundled.onBeforeRender = () => { callbacks++; }; f.group.add(bundled);
  const ordinary = new T.Mesh(new T.BoxGeometry(), new T.MeshBasicNodeMaterial()); ordinary.frustumCulled = false;
  ordinary.material.colorNode = T.TSL.color(0xffffff);
  ordinary.onBeforeRender = () => {
    f.camera.cameras[0].viewport = new T.Vector4(0, 0, 32, 32);
    f.camera.cameras[1].viewport = new T.Vector4(16, 8, 40, 48);
  };
  f.scene.add(ordinary);
  f.renderer.render(f.scene, f.camera);
  bundled.layers.set(7); f.camera.cameras[1].layers.set(7);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const passes = f.device.passes.filter(pass => pass.draws.some(draw => draw.pipeline.vertex.entryPoint === 'main'));
  assert.deepEqual(passes.map(pass => pass.draws[0].args[0]), [36, 36, 6, 6, 36, 6, 6]);
  assert.deepEqual(passes.map(pass => pass.viewport), [[0, 0, 32, 32, 0, 1], [16, 8, 40, 48, 0, 1],
    [16, 8, 40, 48, 0, 1], [16, 8, 40, 48, 0, 1],
    [0, 0, 32, 32, 0, 1], [0, 0, 32, 32, 0, 1], [0, 0, 32, 32, 0, 1]]);
  assert.equal(callbacks, 1); assert.equal(f.renderer._nodeCaptureBytes, 0);
  assert.ok(f.renderer._dispatcher.entry(f.scene).bridge.diagnostics.bundles.builds > 0);
});

test('alternating cameras keep each other\'s native draws resident between passes', async t => {
  const f = await gpuFixture(t), aim = x => {
    const camera = new T.PerspectiveCamera(50, 1, .1, 100); camera.position.set(x, 0, 5); camera.lookAt(x, 0, 0); return camera;
  };
  const native = () => { const material = new T.MeshBasicNodeMaterial(); material.colorNode = T.TSL.color(0xffffff); return material; };
  const left = new T.Mesh(new T.BoxGeometry(), native()), right = new T.Mesh(new T.PlaneGeometry(), native());
  left.position.x = -20; right.position.x = 20; f.scene.add(left, right);
  const toLeft = aim(-20), toRight = aim(20);
  let vertexBuffers = 0;
  const create = f.device.createBuffer.bind(f.device);
  f.device.createBuffer = descriptor => { if (descriptor.usage & 32) vertexBuffers++; return create(descriptor); };
  f.renderer.render(f.scene, toLeft); f.renderer.render(f.scene, toRight);
  await f.renderer.waitForGPU();
  const warm = vertexBuffers, drawn = gpuDraws(f.device).length;
  for (let i = 0; i < 3; i++) { f.renderer.render(f.scene, toLeft); f.renderer.render(f.scene, toRight); }
  await f.renderer.waitForGPU();
  // Each camera draws its own mesh through its own source views: the box (36) or the plane (6).
  assert.deepEqual(gpuDraws(f.device).slice(drawn).map(draw => draw.args[0]), [36, 6, 36, 6, 36, 6]);
  assert.ok(warm > 0);
  assert.equal(vertexBuffers, warm, 'no geometry residency is rebuilt when the other camera renders');
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued captures charge a resident mesh\'s vertex bytes once, to the capture that uploaded them', async t => {
  const f = await gpuFixture(t), material = new T.MeshBasicNodeMaterial(); material.colorNode = T.TSL.color(0xffffff);
  const geometry = new T.SphereGeometry(1, 96, 48); f.scene.add(new T.Mesh(geometry, material));
  const positionBytes = geometry.attributes.position.array.byteLength;
  f.renderer.render(f.scene, f.camera);
  const first = f.renderer._nodeCaptureBytes;
  f.renderer.render(f.scene, f.camera);
  const second = f.renderer._nodeCaptureBytes - first;
  assert.ok(first >= positionBytes, `the first capture holds its upload: ${first} B`);
  assert.ok(second < positionBytes / 8, `the second capture does not charge the resident mesh again: ${second} B`);
  await f.renderer.waitForGPU();
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('a capture after unfinished captures exhausted the byte budget fails with a plain LIMIT', async t => {
  const f = await gpuFixture(t), material = new T.MeshBasicNodeMaterial(); material.colorNode = T.TSL.color(0xffffff);
  f.scene.add(new T.Mesh(new T.PlaneGeometry(), material));
  // As when a nested shadow capture is admitted after its enclosing camera's
  // capture and others are still unfinished.
  f.renderer._nodeCaptureBytes = 64 * 1024 * 1024 + 1;
  assert.throws(() => f.renderer.render(f.scene, f.camera),
    error => error.code?.endsWith('LIMIT') && /Unfinished native captures already hold/.test(error.message));
  f.renderer._nodeCaptureBytes = 0;
});

test('pending captures honor a larger explicit scene geometry budget and release only their own bytes', async t => {
  const maxGeometryBytes = 128 * 1024 * 1024;
  const f = await gpuFixture(t, {classOptions: {scene: {maxGeometryBytes}}});
  f.group.add(new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial()));
  const held = 70 * 1024 * 1024;
  f.renderer._nodeCaptureBytes = held;
  f.renderer.render(f.scene, f.camera);
  assert.ok(f.renderer._nodeCaptureBytes > held);
  await f.renderer.waitForGPU();
  assert.equal(f.renderer._nodeCaptureBytes, held);
  assert.equal(gpuDraws(f.device).length, 1);
  f.renderer._nodeCaptureBytes = maxGeometryBytes + 1;
  assert.throws(() => f.renderer.render(f.scene, f.camera), /Unfinished native captures already hold/);
  f.renderer._nodeCaptureBytes = 0;
});

test('a residency that needs the geometry budget displaces retained draws of other cameras', async t => {
  const native = () => { const material = new T.MeshBasicNodeMaterial(); material.colorNode = T.TSL.color(0xffffff); return material; };
  const aim = x => { const camera = new T.PerspectiveCamera(50, 1, .1, 100); camera.position.set(x, 0, 5); camera.lookAt(x, 0, 0); return camera; };
  const plane = (segments, x) => { const mesh = new T.Mesh(new T.PlaneGeometry(1, 1, segments, segments), native()); mesh.position.x = x; return mesh; };
  const bytesOf = async segments => {
    const f = await gpuFixture(t); f.scene.add(plane(segments, 0));
    f.renderer.render(f.scene, aim(0)); await f.renderer.waitForGPU();
    return f.renderer._dispatcher.entry(f.scene).bridge.diagnostics.geometryBytes;
  };
  const small = await bytesOf(8), large = await bytesOf(32);
  assert.ok(small > 0 && large > 2 * small);
  // Each mesh holds two residencies here (its scene and its camera passes). The budget lets the large one be
  // retained (all four within the 3/4 retained share) and has room for every residency the scene needs at once,
  // but not for its replacement beside the retired one.
  const budget = Math.ceil((2 * small + 2 * large) / .75) + small;
  assert.ok(budget < 2 * small + 3 * large);
  const f = await gpuFixture(t, {classOptions: {scene: {maxGeometryBytes: budget}}});
  const a = plane(8, -40), x = plane(32, 40), y = plane(32, 40);
  f.scene.add(a, x);
  const pass = async camera => {
    const before = gpuDraws(f.device).length; f.renderer.render(f.scene, camera); await f.renderer.waitForGPU();
    return gpuDraws(f.device).slice(before).map(draw => draw.args[0]);
  };
  assert.deepEqual(await pass(aim(40)), [6144]);
  assert.deepEqual(await pass(aim(-40)), [384]);
  // X leaves while retired; its replacement Y needs the bytes X still holds.
  f.scene.remove(x); f.scene.add(y);
  assert.deepEqual(await pass(aim(40)), [6144]);
  assert.deepEqual(await pass(aim(-40)), [384]);
  assert.ok(f.renderer._dispatcher.entry(f.scene).bridge.diagnostics.geometryBytes <= budget);
});

test('native projection inspects geometry groups only for a material array', t => {
  const f = fixture(t), geometry = new T.BoxGeometry(), groups = geometry.groups;
  const material = new T.MeshBasicNodeMaterial(), mesh = f.mesh(material, f.scene, geometry);
  material.colorNode = T.TSL.color(0x4488cc);
  let reads = 0;
  Object.defineProperty(geometry, 'groups', {get() { reads++; return groups; }});
  assert.equal(f.capture({maxDraws: 1}).draws.length, 1);
  assert.equal(reads, 0);
  mesh.material = groups.map(() => material);
  assert.throws(() => f.capture({maxDraws: 1}), {code: 'THREE_NODE_PROGRAM_GEOMETRY'});
  assert.equal(reads, 1);
  assert.deepEqual(f.capture({maxDraws: 6}).draws.map(draw => draw.first), [0, 6, 12, 18, 24, 30]);
  assert.equal(reads, 2);
});

test('native renderer executes ordinary draws before retained bundle commands without replaying updates', async t => {
  // A native packet uses one prepared binding, including at exact capacity.
  const f = await gpuFixture(t, {classOptions: {maxDraws: 3}}), seen = [];
  const add = (name, geometry, parent) => {
    const material = new T.MeshBasicNodeMaterial();
    material.colorNode = T.TSL.uniform(.5).setName(name).onObjectUpdate(() => { seen.push(name); return .5; });
    const object = new T.Mesh(geometry, material); parent.add(object); return object;
  };
  const first = add('bundleA', new T.PlaneGeometry(), f.group);
  const second = add('bundleB', new T.BoxGeometry(), f.group);
  first.renderOrder = 100; second.renderOrder = -100;
  const ordinary = add('ordinary', new T.PlaneGeometry(), f.scene); ordinary.geometry.setDrawRange(0, 3);
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(seen, ['bundleA', 'bundleB', 'ordinary']);
  await f.renderer.waitForGPU();
  assert.deepEqual(gpuDraws(f.device).map(draw => draw.args[0]), [3, 6, 36]);
  assert.deepEqual(seen, ['bundleA', 'bundleB', 'ordinary']);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(gpuDraws(f.device).map(draw => draw.args[0]), [3, 6, 36, 3, 6, 36]);
  assert.deepEqual(seen, ['bundleA', 'bundleB', 'ordinary', 'bundleA', 'bundleB', 'ordinary']);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued bundle uploads preserve each accepted vertex generation and recorded command count', async t => {
  const f = await gpuFixture(t), geometry = new T.PlaneGeometry();
  const object = new T.Mesh(geometry, new T.MeshBasicMaterial()); f.group.add(object); f.group.static = false;
  const initial = geometry.attributes.position.array[0];
  f.renderer.render(f.scene, f.camera);
  geometry.attributes.position.array[0] = 3; geometry.attributes.position.needsUpdate = true;
  geometry.setDrawRange(0, 0); object.count = 0;
  f.renderer.render(f.scene, f.camera);
  geometry.attributes.position.array[0] = 9; geometry.attributes.position.needsUpdate = true;
  await f.renderer.waitForGPU();
  const draws = gpuDraws(f.device); assert.equal(draws.length, 2);
  assert.deepEqual(draws.map(draw => draw.args.slice(0, 2)), [[6, 1], [6, 1]]);
  const firstPosition = draw => {
    const stream = draw.pipeline.vertex.buffers.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === 0));
    const buffer = draw.streams.get(stream), bytes = draw.contents.get(buffer);
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)[0];
  };
  assert.deepEqual(draws.map(firstPosition), [initial, 3]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('queued bundle preparation ignores newly added invalid children and live replacement geometry', async t => {
  const f = await gpuFixture(t), object = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  f.group.add(object);
  f.renderer.render(f.scene, f.camera);
  object.geometry = null; object.material = new T.ShaderMaterial();
  object.onBeforeRender = () => { throw new Error('warm object callback must not run'); };
  const ignored = new T.Mesh(new T.PlaneGeometry(), new T.ShaderMaterial());
  ignored.material.clippingPlanes = [new T.Plane()]; f.group.add(ignored);
  for (const [owner, key] of [[ignored.children, 'slice'], [ignored, 'isBundleGroup'], [ignored, 'isLightProbe']])
    Object.defineProperty(owner, key, {get() { throw Error('warm bundle read ' + key); }});
  const ignoredLight = new T.RectAreaLight(); ignoredLight.width = NaN; f.group.add(ignoredLight);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(gpuDraws(f.device).map(draw => draw.args[0]), [6, 6]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('warm native preflight still checks draw owners, material disposal and re-recorded geometry', async t => {
  const f = await gpuFixture(t), material = new T.MeshBasicNodeMaterial();
  material.colorNode = T.TSL.color(0x4488cc);
  const mesh = new T.Mesh(new T.PlaneGeometry(), material);
  f.group.add(mesh);
  const render = async () => {
    f.renderer.render(f.scene, f.camera);
    await f.renderer.waitForGPU();
    return f.renderer._dispatcher.entry(f.scene).bridge;
  };
  const bridge = await render(), version = bridge.diagnostics.prepareVersion;
  // Observe the actual warm handoff. The scene already owns a frozen packet
  // with this frame's resource leases and need not clone all of its fields.
  const entry = f.renderer._dispatcher.entry(f.scene);
  let observed = 0, enumerations = 0;
  entry.bridge = Object.create(bridge, {render: {value(camera, frame, options, ...rest) {
    const draws = options.nodeFrame.draws.map(draw => {
      assert.ok(draw.bundleWarm && Object.isFrozen(draw)); observed++;
      return new Proxy(draw, {ownKeys(target) { enumerations++; return Reflect.ownKeys(target); }});
    });
    return bridge.render(camera, frame, {...options, nodeFrame: {...options.nodeFrame, draws}}, ...rest);
  }}});
  try { await render(); } finally { entry.bridge = bridge; }
  assert.equal(observed, 1);
  assert.equal(enumerations, 0);
  assert.equal(bridge.diagnostics.prepareVersion, version);
  const packet = f.renderer._nodeBundles.select(f.group, f.camera, null, null, 0, false).entry.draws[0];
  const preflight = draw => bridge.assertNativePrepared({draws: [draw]});
  preflight(packet);
  for (const change of [{object: new T.Object3D()}, {material: new T.MeshBasicMaterial()}])
    assert.throws(() => preflight({...packet, ...change}), error => error.code?.endsWith('_PREPARE'));
  material.dispose();
  assert.throws(() => preflight(packet), error => error.code?.endsWith('_PREPARE'));
  mesh.geometry = new T.BoxGeometry();
  f.group.needsUpdate = true;
  await render(); await render();
  assert.ok(bridge.diagnostics.prepareVersion > version);
  assert.deepEqual(gpuDraws(f.device).map(draw => draw.args[0]), [6, 6, 36, 36]);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('4000 Toon bundle objects render through shared native pipelines across static and dynamic frames', async t => {
  const f = await gpuFixture(t), geometries = [new T.BoxGeometry(), new T.PlaneGeometry(), new T.SphereGeometry(1, 8, 6)];
  const light = new T.DirectionalLight(0xffffff, 3); light.position.set(1, 2, 3); f.scene.add(light);
  const objects = [];
  for (let i = 0; i < 4000; i++) {
    const material = new T.MeshToonNodeMaterial({color: new T.Color(i / 4000, .25, 1 - i / 4000)});
    const object = new T.Mesh(geometries[i % geometries.length], material);
    object.frustumCulled = false; objects.push(object); f.group.add(object);
  }
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.equal(gpuDraws(f.device).length, 4000);
  const pipelines = f.device.pipelines.filter(pipeline => pipeline.vertex.entryPoint === 'main');
  assert.equal(pipelines.length, 2);
  const {programs, shaderBytes, maxShaderBytes} = f.renderer._nodeProgramSupport.diagnostics;
  assert.equal(programs, 4000); assert.equal(maxShaderBytes, 16 * 1024 * 1024);
  assert.ok(shaderBytes < 64 * 1024, 'the complete draw path retains one WGSL pair');
  const objectBytes = draw => [...draw.groups.values()].flatMap(({group, offsets}) => {
    const uniforms = group.layout.entries.filter(entry => entry.buffer?.type === 'uniform').sort((a, b) => a.binding - b.binding);
    return uniforms.flatMap((entry, index) => {
      const resource = group.entries.find(member => member.binding === entry.binding).resource;
      const bytes = draw.contents.get(resource.buffer);
      return [...new Float32Array(bytes.buffer, bytes.byteOffset + (resource.offset ?? 0) + (offsets[index] ?? 0), resource.size / 4)];
    });
  });
  const cold = gpuDraws(f.device), original = objectBytes(cold[0]);
  assert.notDeepEqual(original, objectBytes(cold.at(-1)), 'shared pipelines retain all source material colors');
  for (const object of objects) object.position.x = 2;
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const warm = gpuDraws(f.device);
  assert.equal(warm.length, 8000); assert.deepEqual(objectBytes(warm[4000]), original);
  f.group.static = false;
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const dynamic = gpuDraws(f.device);
  assert.equal(dynamic.length, 12000); assert.notDeepEqual(objectBytes(dynamic[8000]), original);
  assert.equal(f.device.pipelines.filter(pipeline => pipeline.vertex.entryPoint === 'main').length, 2);
  assert.equal(f.renderer._nodeCaptureBytes, 0);
  t.diagnostic(JSON.stringify({objects: 4000, submittedDraws: 12000, nativePipelines: 2, shaderBytes, maxShaderBytes}));
});

test('renderer class node program budgets reach the native program owner', async t => {
  for (const nodePrograms of [null, [], {maxShaderBytes: 0}, {maxShaderBytes: 1.5}, {maxShaderBytes: Infinity}, {shaderBytes: 1024}])
    assert.throws(() => createWebGPURendererClass(T, {nodePrograms}), {code: 'F3D_RENDERER_OPTIONS'});
  const roomy = await gpuFixture(t, {classOptions: {nodePrograms: {maxShaderBytes: 32 * 1024 * 1024}}});
  roomy.group.add(new T.Mesh(new T.BoxGeometry(), new T.MeshToonNodeMaterial()));
  roomy.renderer.render(roomy.scene, roomy.camera); await roomy.renderer.waitForGPU();
  const {programs, shaderBytes, maxShaderBytes, maxPrograms} = roomy.renderer._nodeProgramSupport.diagnostics;
  assert.deepEqual({programs, maxShaderBytes, maxPrograms}, {programs: 1, maxShaderBytes: 32 * 1024 * 1024, maxPrograms: 16384});
  // One byte short of the same program's shader pair: the configured budget is the one enforced.
  const tight = await gpuFixture(t, {classOptions: {nodePrograms: {maxShaderBytes: shaderBytes - 1}}});
  tight.group.add(new T.Mesh(new T.BoxGeometry(), new T.MeshToonNodeMaterial()));
  assert.throws(() => tight.renderer.render(tight.scene, tight.camera), /shader byte budget/);
});

test('explicit scene texture limits reach native sampled residency and leave capture limits separate', async t => {
  const MiB = 1024 * 1024;
  // Native r186 allocates full GPU storage with no uploaded CPU pixels for a non-ready source.
  const allocate = (width, height) => {
    const map = new T.DataTexture(null, width, height);
    map.source.dataReady = false; map.needsUpdate = true;
    return map;
  };
  for (const [texture, admitsExtra] of [[undefined, false], [{maxTextures: 8}, false], [{maxTextureBytes: 128 * MiB + 4}, true]]) {
    const {renderer} = await gpuFixture(t, {classOptions: {scene: {texture}}});
    renderer.initTexture(allocate(4096, 4096)); renderer.initTexture(allocate(4096, 4096));
    if (admitsExtra) renderer.initTexture(allocate(1, 1));
    assert.throws(() => renderer.initTexture(allocate(1, 1)), /Aggregate texture residency budget exceeded/);
  }
  const {renderer} = await gpuFixture(t, {classOptions: {scene: {texture: {maxTextures: 1, maxPixels: 4}}}});
  const owner = renderer._getSampledTextureInputs();
  const lease = map => owner.captureBinding({texture: map, isSampledTexture: true});
  const a = lease(allocate(2, 2)), b = lease(allocate(2, 2));
  try {
    assert.equal(owner.diagnostics.versions, 2, 'capturing versions has its own count budget');
    owner.resolve(a);
    assert.throws(() => owner.resolve(b), /Aggregate texture residency budget exceeded/);
    assert.throws(() => renderer.initTexture(allocate(3, 2)), /pixel budget/);
  } finally {owner.release(a); owner.release(b);}
});

test('explicit scene geometry bytes bound native bundle histories independently of the draw bridge', async t => {
  for (const maxGeometryBytes of [undefined, 4096, 1]) {
    const f = await gpuFixture(t, {classOptions: {scene: {maxGeometryBytes}}});
    f.group.add(new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicNodeMaterial()));
    if (maxGeometryBytes === 1) {
      assert.throws(() => f.renderer.render(f.scene, f.camera),
        error => error.code === 'F3D_RENDERER_LIMIT' && /Bundle geometry histories exceed their byte budget/.test(error.message));
      assert.equal(gpuDraws(f.device).length, 0);
    } else {
      f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
      assert.equal(gpuDraws(f.device).length, 1);
    }
  }
  // A sparse draw range still retains its full attribute upload. The default
  // bundle owner refuses the first whole position vertex beyond 64 MiB.
  const f = await gpuFixture(t), geometry = new T.BufferGeometry();
  const vertices = Math.floor(64 * 1024 * 1024 / 12) + 1;
  geometry.setAttribute('position', new T.BufferAttribute(new Float32Array(vertices * 3), 3));
  geometry.setDrawRange(0, 3); geometry.boundingSphere = new T.Sphere(new T.Vector3(), 1);
  const mesh = new T.Mesh(geometry, new T.MeshBasicNodeMaterial());
  mesh.frustumCulled = false; f.group.add(mesh);
  assert.throws(() => f.renderer.render(f.scene, f.camera), /Bundle geometry histories exceed their byte budget/);
});
