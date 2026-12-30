import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import * as SourceThree from '../../upstream/three.js/src/Three.WebGPU.js';
import SourceRenderObject from '../../upstream/three.js/src/renderers/common/RenderObject.js';
import SourceRenderObjects from '../../upstream/three.js/src/renderers/common/RenderObjects.js';
import SourceNodeManager from '../../upstream/three.js/src/renderers/common/nodes/NodeManager.js';
import {threeNodeBuilderMaterialKey} from './three_node_builder_cache.mjs';
import {createThreeNodePrograms} from './three_node_program.mjs';

function environment(value) {
  const texture = new T.DataTexture(new Uint16Array(336 * 64 * 4).fill(value), 336, 64, T.RGBAFormat, T.HalfFloatType);
  texture.mapping = T.CubeUVReflectionMapping; texture.minFilter = texture.magFilter = T.LinearFilter;
  texture.colorSpace = T.LinearSRGBColorSpace; texture.needsUpdate = true;
  return texture;
}
function fixture(t, Material = T.MeshStandardNodeMaterial, Three = T) {
  const T = Three;
  const renderer = {library: new T.StandardNodeLibrary(), contextNode: T.TSL.context(),
    debug: {diagnostics: {keywords: false}, onNodeBuilderCreated: null}, depth: true, lighting: {enabled: true},
    shadowMap: {enabled: false, type: T.PCFShadowMap}, _currentSourceMaterial: null,
    backend: {isWebGPUBackend: true, hasFeature: () => false,
      utils: {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})}},
    hasFeature: () => false, getRenderTarget: () => null, getOutputRenderTarget: () => null,
    getMRT: () => null, currentSamples: 1, _nodes: {nodeFrame: new T.NodeFrame()}, info: {calls: 1},
    getPixelRatio: () => 1, getSize: value => value.set(64, 48), getViewport: value => value.set(0, 0, 64, 48),
    getDrawingBufferSize: value => value.set(64, 48)};
  renderer.backend.createNodeBuilder = object => new T.WGSLNodeBuilder(object, renderer);
  const programs = createThreeNodePrograms({three: T, renderer});
  const nodes = new SourceNodeManager(renderer, renderer.backend);
  const source = new SourceRenderObjects(renderer, nodes, {}, {delete() {}}, {deleteForRender() {}}, {});
  t.after(() => { programs.dispose(); source.dispose(); });
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30);
  camera.position.z = 4; camera.coordinateSystem = T.WebGPUCoordinateSystem;
  camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  const lights = T.TSL.lights([]), renderContext = {id: 0};
  const add = (value, roughness = .5) => {
    const material = new Material({envMap: environment(value), roughness, metalness: .5});
    const object = new T.Mesh(new T.SphereGeometry(1, 8, 6), material); scene.add(object); scene.updateMatrixWorld();
    object.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
    object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
    return {object, material};
  };
  const context = item => ({...item, scene, camera, lights: lights.getLights(), sourceLightsNode: lights,
    renderId: renderer.info.calls, frameId: renderer.info.calls});
  const compile = item => programs.compile(item.material, item.object, context(item));
  const capture = (item, descriptor = compile(item)) => programs.captureDraw(descriptor, context(item));
  const reference = item => {
    const object = source.get(item.object, item.material, scene, camera, lights, renderContext, null);
    return {object, state: object.getNodeBuilderState(), bindings: object.getBindings()};
  };
  return {renderer, programs, nodes, source, scene, camera, lights, renderContext, add, context, compile, capture, reference};
}
const sampled = packet => packet.textures.filter(binding => binding.isSampledTexture).map(binding => binding.texture);
const referenceTextures = reference => reference.bindings.flatMap(group => group.bindings)
  .filter(binding => binding.isSampledTexture).map(binding => binding.textureNode.value);
const values = packet => packet.uniforms.flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);

function keyedItem(f, material, ObjectType = T.Mesh, Three = T) {
  const geometry = new Three.PlaneGeometry();
  geometry.setAttribute('lineDistance', new Three.Float32BufferAttribute([0, .25, .5, .75], 1));
  const object = ObjectType === Three.Sprite ? new ObjectType(material) : new ObjectType(geometry, material);
  f.scene.add(object); f.scene.updateMatrixWorld();
  object.modelViewMatrix.multiplyMatrices(f.camera.matrixWorldInverse, object.matrixWorld);
  object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
  return {object, material};
}

// Conversion consumes the same public ID space and RNG as application code.
// Compare deltas since both builders run in this module instance.
function materialSequence(build) {
  const random = Math.random, before = new T.Material().id;
  let seed = 12345;
  Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  try {
    const result = build(), next = new T.Material();
    return [result, {created: next.id - before - 1, uuid: next.uuid}];
  } finally { Math.random = random; }
}

test('projection reads physical defaults before conversion without constructing or patching a material', t => {
  const f = fixture(t), item = keyedItem(f, new T.MeshPhysicalMaterial({clearcoat: 1}));
  const inspect = () => f.programs.inspect(item.material, item.object, f.context(item));
  const prototype = T.MeshPhysicalNodeMaterial.prototype;
  const before = Object.getOwnPropertyDescriptors(prototype);
  const [, untouched] = materialSequence(() => {});
  const [, inspected] = materialSequence(() => {
    assert.equal(inspect().useClearcoat, true);
    item.material.clearcoat = 0;
    assert.equal(inspect().useClearcoat, false);
    item.material.transmissionNode = T.TSL.float(1);
    assert.throws(inspect, {code: 'THREE_NODE_PROGRAM_TRANSMISSION'});
    delete item.material.transmissionNode;
    assert.equal(inspect().useTransmission, false);
  });
  assert.deepEqual(inspected, untouched);
  assert.deepEqual(Object.getOwnPropertyDescriptors(prototype), before);
});

for (const [family, ObjectType] of [
  ...['Basic', 'Normal', 'Matcap', 'Toon', 'Lambert', 'Phong', 'Standard', 'Physical'].map(name => ['Mesh' + name, T.Mesh]),
  ['Shadow', T.Mesh], ['Sprite', T.Sprite], ['Points', T.Points], ['LineBasic', T.Line], ['LineDashed', T.LineSegments],
]) for (const node of [false, true])
test(`${family}${node ? 'Node' : ''}Material custom keys preserve source construction, replacement and removal`, t => {
  const f = fixture(t), Material = T[family + (node ? 'Node' : '') + 'Material'];
  const source = keyedItem(f, new Material(), ObjectType), candidate = keyedItem(f, new Material(), ObjectType);
  const key = function () { this.userData.calls++; return this.userData.variant; };
  for (const item of [source, candidate]) {
    item.material.userData = {calls: 0, variant: 'first'}; item.material.customProgramCacheKey = key;
  }
  let reference, descriptor;
  for (const [label, change, calls, rebuilt] of [
    ['cold', () => {}, 1, true], ['warm', () => {}, 0, false],
    ['same key', material => { material.needsUpdate = true; }, 1, false],
    ['changed key', material => { material.userData.variant = 'second'; material.needsUpdate = true; }, 2, true],
    ['unmarked key', material => { material.userData.variant = 'unmarked'; }, 0, false],
    ['removed key', material => { delete material.customProgramCacheKey; }, 0, false],
    ['invalidated removal', material => { material.needsUpdate = true; }, 0, true],
  ]) {
    for (const item of [source, candidate]) { item.material.userData.calls = 0; change(item.material); }
    f.renderer.info.calls++;
    const [nextReference, expected] = materialSequence(() => f.reference(source));
    const [nextDescriptor, actual] = materialSequence(() => f.compile(candidate));
    assert.deepEqual(actual, expected, label + ': next application material');
    assert.equal(source.material.userData.calls, calls, label + ': source hook calls');
    assert.equal(candidate.material.userData.calls, calls, label + ': original candidate receiver');
    assert.equal(nextReference.object !== reference?.object, rebuilt, label + ': source lifetime');
    assert.equal(nextDescriptor !== descriptor, rebuilt, label + ': candidate lifetime');
    assert.equal(nextDescriptor.vertex, nextReference.state.vertexShader, label + ': complete vertex shader');
    assert.equal(nextDescriptor.fragment, nextReference.state.fragmentShader, label + ': complete fragment shader');
    reference = nextReference; descriptor = nextDescriptor;
  }
});

test('ordinary Basic draws share the source builder under a changing scene light key', t => {
  const f = fixture(t);
  const a = keyedItem(f, new T.MeshBasicMaterial()), b = keyedItem(f, new T.MeshBasicMaterial());
  a.material.color.setRGB(.125, .25, .5); b.material.color.setRGB(.875, .75, .5);
  const light = new T.DirectionalLight(), ambient = new T.AmbientLight();
  f.scene.add(light, light.target, ambient); f.scene.updateMatrixWorld();
  let previous;
  for (const lights of [[light], [light, ambient], []]) {
    f.lights.setLights(lights); f.renderer.info.calls++;
    const [[first, second], expected] = materialSequence(() => [f.reference(a), f.reference(b)]);
    assert.equal(first.state, second.state);
    assert.notEqual(first.state, previous);
    previous = first.state;
    const [[left, right], actual] = materialSequence(() => [f.compile(a), f.compile(b)]);
    assert.deepEqual(actual, expected);
    assert.equal(left.vertex, first.state.vertexShader);
    assert.equal(right.fragment, second.state.fragmentShader);
    const packet = f.capture(a, left), saved = packet.uniforms.map(bytes => bytes.slice());
    assert.ok(values(packet).includes(.125));
    assert.ok(values(f.capture(b, right)).includes(.875));
    assert.deepEqual(packet.uniforms, saved);
  }
});

for (const Material of [T.MeshLambertMaterial, T.MeshPhongMaterial, T.MeshToonMaterial])
test(`${Material.name} shadow receivers share the source conversion and retain their own colors`, t => {
  const f = fixture(t);
  f.lights.setLights([new T.AmbientLight()]);
  const items = [.125, .375, .625].map(red => {
    const item = keyedItem(f, new Material());
    item.object.receiveShadow = true;
    item.material.color.setRGB(red, .25, .5);
    return item;
  });
  const draw = item => {
    const context = {...f.context(item), sourceRenderContext: 'main'};
    const descriptor = f.programs.compile(item.material, item.object, context);
    return f.programs.captureDraw(descriptor, context);
  };
  const [source, expected] = materialSequence(() => items.map(f.reference));
  assert.equal(expected.created, 1);
  assert.ok(source.every(item => item.state === source[0].state));
  const [packets, actual] = materialSequence(() => items.map(draw));
  assert.deepEqual(actual, expected);
  for (const [i, packet] of packets.entries()) assert.ok(values(packet).includes(items[i].material.color.r));
  items[0].material.dispose();
  items[1].material.color.r = .6875;
  items[2].object.receiveShadow = false;
  f.renderer.info.calls++;
  const [, changed] = materialSequence(() => items.slice(1).map(f.reference));
  const [[updated], rebuilt] = materialSequence(() => items.slice(1).map(draw));
  assert.deepEqual(rebuilt, changed);
  assert.ok(values(updated).includes(.6875));
  assert.ok(values(packets[1]).includes(.375));
});

test('spotlight helper cones share one LineBasic builder and keep their own live colors', t => {
  const f = fixture(t);
  const items = [.125, .375, .625, .875].map(red => {
    const light = new T.SpotLight();
    light.color.setRGB(red, .25, .5);
    const helper = new T.SpotLightHelper(light);
    f.scene.add(helper);
    t.after(() => helper.dispose());
    return {object: helper.cone, material: helper.cone.material};
  });
  f.scene.updateMatrixWorld();
  const draw = item => {
    const context = {...f.context(item), sourceRenderContext: 'main'};
    const descriptor = f.programs.compile(item.material, item.object, context);
    return f.programs.captureDraw(descriptor, context);
  };
  const [source, expected] = materialSequence(() => items.map(f.reference));
  assert.equal(expected.created, 1);
  assert.ok(source.every(item => item.state === source[0].state));
  const [packets, actual] = materialSequence(() => items.map(draw));
  assert.deepEqual(actual, expected);
  for (const [i, packet] of packets.entries()) assert.ok(values(packet).includes(items[i].material.color.r));
  items[0].material.dispose();
  items[1].material.color.r = .6875;
  f.renderer.info.calls++;
  const [updated, reused] = materialSequence(() => draw(items[1]));
  assert.equal(reused.created, 0);
  assert.ok(values(updated).includes(.6875));
  assert.ok(values(packets[1]).includes(.375));
});

test('an unlit Basic draw never acquires an unused area light table', t => {
  const f = fixture(t), item = keyedItem(f, new T.MeshBasicMaterial());
  f.lights.setLights([new T.RectAreaLight()]);
  const descriptor = f.compile(item);
  assert.deepEqual(sampled(f.capture(item, descriptor)), []);
});

for (const family of ['Basic', 'Toon', 'Lambert', 'Phong', 'Standard', 'Physical'])
test(`mapped and lit ${family} custom keys share source programs and retain independent draw inputs`, t => {
  // Use a single source module graph for NodeManager's fog factory and builder.
  const T = SourceThree, f = fixture(t, T.MeshStandardNodeMaterial, T);
  const ambient = new T.AmbientLight(0xffffff, .125), light = new T.DirectionalLight(0xffffff, 2);
  light.position.set(1, 2, 3); f.scene.add(ambient, light, light.target); f.lights.setLights([light, ambient]);
  f.scene.fog = new T.Fog(new T.Color(.125, .25, .5), 1.5, 8.5);
  const key = function () { this.userData.calls++; return 'mapped:' + this.userData.variant; };
  const items = [.25, .75].map(value => {
    const material = new T['Mesh' + family + 'Material']();
    material.map = new T.DataTexture(new Uint8Array([64, 128, 192, 255]), 1, 1);
    material.map.needsUpdate = true; material.color.setRGB(value, .5, .625);
    material.customProgramCacheKey = key; material.userData = {calls: 0, variant: 'shared'};
    return keyedItem(f, material, T.Mesh, T);
  });
  let firstReference, firstDescriptor, firstPacket, saved;
  for (const [index, item] of items.entries()) {
    const reference = f.reference(item), expectedCalls = item.material.userData.calls;
    item.material.userData.calls = 0;
    const descriptor = f.compile(item), packet = f.capture(item, descriptor);
    assert.equal(item.material.userData.calls, expectedCalls);
    assert.equal(descriptor.vertex, reference.state.vertexShader); assert.equal(descriptor.fragment, reference.state.fragmentShader);
    assert.ok(sampled(packet).includes(item.material.map)); assert.ok(values(packet).includes(index ? .75 : .25));
    if (index === 0) {
      firstReference = reference; firstDescriptor = descriptor; firstPacket = packet; saved = packet.uniforms.map(bytes => bytes.slice());
    } else {
      assert.equal(reference.state, firstReference.state, 'actual source builder sharing');
      assert.equal(descriptor.vertex, firstDescriptor.vertex); assert.equal(descriptor.fragment, firstDescriptor.fragment);
      assert.notEqual(descriptor, firstDescriptor, 'bindings remain per render object');
    }
  }
  items[1].material.color.setRGB(.875, .375, .125); light.intensity = .75; f.scene.fog.near = 2.5;
  f.renderer.info.calls++; const changed = f.capture(items[1]);
  assert.ok(values(changed).includes(.875)); assert.deepEqual(firstPacket.uniforms, saved);
  items[1].material.userData.variant = 'separate'; items[1].material.needsUpdate = true; f.renderer.info.calls++;
  const replacement = f.compile(items[1]), sourceReplacement = f.reference(items[1]);
  assert.notEqual(sourceReplacement.state, firstReference.state); assert.notEqual(replacement, firstDescriptor);
  assert.equal(replacement.fragment, sourceReplacement.state.fragmentShader);
  assert.equal(f.compile(items[0]), firstDescriptor, 'another owner retains the old source construction');
});

test('a custom key may remove itself during source construction without losing its retained owner', t => {
  const f = fixture(t), source = keyedItem(f, new T.MeshToonNodeMaterial()), candidate = keyedItem(f, new T.MeshToonNodeMaterial());
  const key = function () { this.userData.calls++; delete this.customProgramCacheKey; return 'initial'; };
  for (const item of [source, candidate]) { item.material.userData.calls = 0; item.material.customProgramCacheKey = key; }
  const reference = f.reference(source), descriptor = f.compile(candidate);
  assert.equal(source.material.userData.calls, 1); assert.equal(candidate.material.userData.calls, 1);
  assert.equal(descriptor.vertex, reference.state.vertexShader); assert.equal(descriptor.fragment, reference.state.fragmentShader);
  f.renderer.info.calls++;
  assert.equal(f.reference(source).object, reference.object); assert.equal(f.compile(candidate), descriptor);
});

for (const lazy of [false, true])
test(`custom keys preserve ${lazy ? 'lazy' : 'ComputeNode'} geometry construction and source invalidation`, t => {
  const f = fixture(t), source = keyedItem(f, new T.MeshBasicNodeMaterial()), candidate = keyedItem(f, new T.MeshBasicNodeMaterial());
  const setups = new Map([[source.object, 0], [candidate.object, 0]]);
  const note = object => setups.set(object, setups.get(object) + 1);
  class GeometryStep extends T.ComputeNode {
    setup(builder) { if (builder.object) note(builder.object); return super.setup(builder); }
  }
  for (const item of [source, candidate]) {
    item.material.userData = {calls: 0, variant: 'first'};
    item.material.customProgramCacheKey = function () { this.userData.calls++; return this.userData.variant; };
    item.material.geometryNode = lazy
      ? T.TSL.Fn(({object}) => { note(object); return T.TSL.Fn(() => {})().compute(1); })()
      : new GeometryStep(T.TSL.Fn(() => {})(), [64]);
    if (!lazy) item.material.geometryNode.count = 1;
  }
  let previous;
  for (const [variant, calls, rebuilt] of [['first', 1, true], ['first', 1, false], ['second', 2, true]]) {
    for (const item of [source, candidate]) {
      item.material.userData.calls = 0; item.material.userData.variant = variant; item.material.needsUpdate = true;
    }
    f.renderer.info.calls++;
    const reference = f.reference(source), descriptor = f.compile(candidate);
    assert.equal(source.material.userData.calls, calls); assert.equal(candidate.material.userData.calls, calls);
    assert.equal(setups.get(candidate.object), setups.get(source.object), 'geometry setup follows source builder lifetime');
    assert.equal(descriptor.vertex, reference.state.vertexShader); assert.equal(descriptor.fragment, reference.state.fragmentShader);
    assert.equal(descriptor !== previous, rebuilt); previous = descriptor;
  }
  assert.equal(setups.get(candidate.object), 2);
});

for (const Material of [T.MeshStandardMaterial, T.MeshPhysicalMaterial, T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial]) {
  test(`${Material.name} source cache identity and shared PMREM nodes retain per-material uniforms`, t => {
    const f = fixture(t, Material), a = f.add(0x3800, .25), b = f.add(0x3400, .75);
    a.material.envMapIntensity = .375; b.material.envMapIntensity = .875;
    a.material.color.setRGB(.25, .5, .75); b.material.color.setRGB(.75, .5, .25);
    const sourceA = f.reference(a), sourceB = f.reference(b);
    for (const item of [a, b]) assert.equal(
      threeNodeBuilderMaterialKey(T, f.renderer, item.object, item.material, f.renderContext.id),
      SourceRenderObject.prototype.getMaterialCacheKey.call({object: item.object, geometry: item.object.geometry,
        material: item.material, renderer: f.renderer, context: f.renderContext, clippingContextCacheKey: '',
        getGeometryCacheKey: SourceRenderObject.prototype.getGeometryCacheKey}));
    assert.ok(sourceA.state === sourceB.state, 'the actual source NodeManager shares its builder state');
    assert.ok(referenceTextures(sourceB).includes(a.material.envMap));
    const descriptorA = f.compile(a), descriptorB = f.compile(b);
    assert.equal(descriptorA.vertex, sourceA.state.vertexShader); assert.equal(descriptorB.fragment, sourceB.state.fragmentShader);
    const first = f.capture(a, descriptorA), saved = first.uniforms.map(bytes => bytes.slice()), second = f.capture(b, descriptorB);
    assert.deepEqual(sampled(first).map(texture => texture.id), referenceTextures(sourceA).map(texture => texture.id));
    assert.deepEqual(sampled(second).map(texture => texture.id), referenceTextures(sourceB).map(texture => texture.id));
    assert.ok(values(first).includes(.375)); assert.ok(values(second).includes(.875));
    assert.ok(first.textures.find(binding => binding.isSampler)?.samplerIdentity !==
      second.textures.find(binding => binding.isSampler)?.samplerIdentity, 'binding wrappers are per source render object');
    b.material.envMapIntensity = .625; f.renderer.info.calls++;
    assert.equal(f.compile(b), descriptorB); assert.ok(values(f.capture(b, descriptorB)).includes(.625));
    assert.deepEqual(first.uniforms, saved, 'shared nodes do not rewrite accepted draw bytes');
  });
}

for (const Material of [T.MeshStandardMaterial, T.MeshPhysicalMaterial])
test(`${Material.name} shares scene CubeUV conversions by source key and retains local bindings`, t => {
  // Initialize the module-wide DFG lookup, then give each renderer its own
  // cold PMREM cache. Both otherwise affect the next public UUID.
  const warm = fixture(t);
  warm.reference(warm.add(0x3c00));
  const setup = f => {
    f.scene.environment = environment(0x3800);
    const items = [.25, .75, .375, .625].map(roughness => keyedItem(f, new Material({roughness})));
    items[2].object.receiveShadow = items[3].object.receiveShadow = true;
    return items;
  };
  const ref = fixture(t), f = fixture(t), original = setup(ref), items = setup(f);
  const atlas = f.scene.environment;
  const draw = item => {
    const context = {...f.context(item), sourceRenderContext: 'main', scenePMREM: f.scene.environment};
    const descriptor = f.programs.compile(item.material, item.object, context);
    return f.programs.captureDraw(descriptor, context);
  };
  const [source, expected] = materialSequence(() => original.map(ref.reference));
  assert.equal(expected.created, 2);
  assert.equal(source[0].state, source[1].state);
  assert.notEqual(source[0].state, source[2].state);
  const [packets, actual] = materialSequence(() => items.map(draw));
  assert.deepEqual(actual, expected);
  for (const [i, packet] of packets.entries()) {
    assert.ok(values(packet).includes(items[i].material.roughness));
    assert.ok(sampled(packet).includes(atlas));
  }
  for (const current of [ref, f]) {
    current.scene.environment = environment(0x3400);
    current.renderer.info.calls++;
  }
  const [next, changed] = materialSequence(() => original.map(ref.reference));
  assert.notEqual(next[0].state, source[0].state);
  const [updated, rebuilt] = materialSequence(() => items.map(draw));
  assert.deepEqual(rebuilt, changed);
  assert.ok(updated.every(packet => sampled(packet).includes(f.scene.environment)));
  assert.ok(packets.every(packet => sampled(packet).includes(atlas)));
});

test('version-only invalidation and unmarked environment replacement retain the source builder', t => {
  const f = fixture(t), a = f.add(0x3800), b = f.add(0x3400), firstMap = a.material.envMap;
  const sourceA = f.reference(a), sourceB = f.reference(b), dA = f.compile(a), dB = f.compile(b);
  for (const mark of [false, true]) {
    b.material.envMap = environment(0x3000); if (mark) b.material.needsUpdate = true;
    f.renderer.info.calls++;
    assert.equal(f.reference(b).state, sourceB.state);
    assert.equal(f.compile(b), dB);
    assert.ok(sampled(f.capture(b, dB)).includes(firstMap));
  }
  b.material.roughness = 0; b.material.needsUpdate = true; f.renderer.info.calls++;
  const nextSource = f.reference(b), next = f.compile(b);
  assert.notEqual(nextSource.state, sourceA.state); assert.notEqual(next, dB);
  assert.deepEqual(sampled(f.capture(b, next)), referenceTextures(nextSource));
  assert.ok(sampled(f.capture(a, dA)).includes(firstMap));
});

test('shared source builders survive one material disposal and retire at their final user', t => {
  const f = fixture(t), a = f.add(0x3800), b = f.add(0x3400), firstMap = a.material.envMap;
  const firstSource = f.reference(a); f.reference(b); f.compile(a); const dB = f.compile(b);
  a.material.dispose(); f.renderer.info.calls++;
  const c = f.add(0x3000), sourceC = f.reference(c), dC = f.compile(c);
  assert.equal(sourceC.state, firstSource.state);
  assert.ok(sampled(f.capture(c, dC)).includes(firstMap));
  assert.ok(sampled(f.capture(b, dB)).includes(firstMap));
  b.material.dispose(); c.material.dispose(); f.renderer.info.calls++;
  const d = f.add(0x3a00), sourceD = f.reference(d), dD = f.compile(d);
  assert.notEqual(sourceD.state, firstSource.state);
  assert.ok(sampled(f.capture(d, dD)).includes(d.material.envMap));
  assert.equal(f.programs.diagnostics.programs, 1);
});

test('geometry disposal preserves builder state while object disposal releases its source reference', t => {
  const f = fixture(t), a = f.add(0x3800), firstMap = a.material.envMap;
  const source = f.reference(a), descriptor = f.compile(a);
  a.object.geometry.dispose(); a.material.envMap = environment(0x3000); a.material.needsUpdate = true; f.renderer.info.calls++;
  assert.equal(f.reference(a).state, source.state); assert.equal(f.compile(a), descriptor);
  assert.ok(sampled(f.capture(a, descriptor)).includes(firstMap));
  a.object.dispatchEvent({type: 'dispose'}); f.renderer.info.calls++;
  const nextSource = f.reference(a), next = f.compile(a);
  assert.notEqual(nextSource.state, source.state); assert.notEqual(next, descriptor);
  assert.ok(sampled(f.capture(a, next)).includes(a.material.envMap));
});

test('renderer context invalidation releases only its prior source graph generation', t => {
  const f = fixture(t), a = f.add(0x3800), b = f.add(0x3400);
  f.reference(a); f.reference(b); f.compile(a); const previous = f.compile(b);
  f.renderer.contextNode.needsUpdate = true; f.renderer.info.calls++;
  const source = f.reference(b), descriptor = f.compile(b);
  assert.notEqual(descriptor, previous);
  assert.deepEqual(sampled(f.capture(b, descriptor)), referenceTextures(source));
  assert.ok(sampled(f.capture(b, descriptor)).includes(b.material.envMap));
});

test('attachment contexts retain independent render objects and source builder lifetimes', t => {
  const f = fixture(t), a = f.add(0x3800), b = f.add(0x3400);
  const compile = (item, sourceRenderContext) => f.programs.compile(item.material, item.object,
    {...f.context(item), sourceRenderContext});
  const first = compile(a, 'default-default-0'), shared = compile(b, 'default-default-0');
  const other = compile(b, '1:1023:1016:0:true:false-default-0');
  assert.ok(sampled(f.capture(b, shared)).includes(a.material.envMap));
  assert.ok(sampled(f.capture(b, other)).includes(b.material.envMap));
  assert.equal(compile(a, 'default-default-0'), first);
  assert.equal(compile(b, 'default-default-0'), shared);
  assert.equal(f.programs.diagnostics.programs, 3);
});

test('leaving and reentering the shared profile retires its former source builder reference', t => {
  const f = fixture(t), a = f.add(0x3800), firstMap = a.material.envMap;
  const firstSource = f.reference(a), initial = f.compile(a);
  a.material.colorNode = T.TSL.vec3(.25, .5, .75); a.material.needsUpdate = true; f.renderer.info.calls++;
  const authoredSource = f.reference(a), authored = f.compile(a);
  assert.ok(authoredSource.state !== firstSource.state); assert.notEqual(authored.key, initial.key);
  assert.equal(f.programs.diagnostics.programs, 1);
  a.material.colorNode = null; a.material.envMap = environment(0x3000);
  a.material.needsUpdate = true; f.renderer.info.calls++;
  const nextSource = f.reference(a), next = f.compile(a);
  assert.ok(nextSource.state !== firstSource.state); assert.notEqual(next.key, authored.key);
  const textures = sampled(f.capture(a, next));
  assert.ok(!textures.includes(firstMap)); assert.ok(textures.includes(a.material.envMap));
  assert.deepEqual(textures.map(texture => texture.id), referenceTextures(nextSource).map(texture => texture.id));
  assert.equal(f.programs.diagnostics.programs, 1);
});

for (const Material of [T.MeshStandardMaterial, T.MeshPhysicalMaterial, T.MeshStandardNodeMaterial, T.MeshPhysicalNodeMaterial]) {
  test(`${Material.name} custom keys match source construction and invalidation calls`, t => {
    const f = fixture(t, Material), source = f.add(0x3800), candidate = f.add(0x3800);
    const key = function () { this.userData.calls++; return this.userData.variant; };
    for (const item of [source, candidate]) {
      item.material.userData = {calls: 0, variant: 'first'};
      item.material.customProgramCacheKey = key;
    }
    let reference, descriptor;
    for (const [change, calls, rebuilt] of [
      [() => {}, 1, true], [() => {}, 0, false],
      [material => { material.needsUpdate = true; }, 1, false],
      [material => { material.userData.variant = 'second'; material.needsUpdate = true; }, 2, true],
      [material => { material.userData.variant = 'unmarked'; }, 0, false],
    ]) {
      for (const item of [source, candidate]) { item.material.userData.calls = 0; change(item.material); }
      f.renderer.info.calls++;
      const nextReference = f.reference(source), nextDescriptor = f.compile(candidate);
      assert.equal(source.material.userData.calls, calls);
      assert.equal(candidate.material.userData.calls, calls);
      assert.equal(nextReference.object !== reference?.object, rebuilt);
      assert.equal(nextDescriptor !== descriptor, rebuilt);
      reference = nextReference; descriptor = nextDescriptor;
    }
  });
}

test('custom key comparison errors retain the old source owner and reconstruction errors retire it', t => {
  const f = fixture(t), source = f.add(0x3800), candidate = f.add(0x3800), error = new Error('key failure');
  const key = function () {
    if (++this.userData.calls === this.userData.throwAt) throw error;
    return this.userData.variant;
  };
  for (const item of [source, candidate]) {
    item.material.userData = {calls: 0, variant: 'first', throwAt: -1};
    item.material.customProgramCacheKey = key;
  }
  const initial = f.reference(source); f.compile(candidate);
  for (const [throwAt, alive] of [[1, true], [2, false]]) {
    for (const item of [source, candidate]) {
      Object.assign(item.material.userData, {calls: 0, variant: 'replacement', throwAt});
      item.material.needsUpdate = true;
    }
    f.renderer.info.calls++;
    assert.throws(() => f.reference(source), value => value === error);
    assert.throws(() => f.compile(candidate), value => value === error);
    assert.equal(source.material.userData.calls, throwAt); assert.equal(candidate.material.userData.calls, throwAt);
    assert.equal(f.source._renderObjects.has(initial.object), alive);
    assert.equal(f.programs.diagnostics.programs, alive ? 1 : 0);
  }
  for (const item of [source, candidate]) Object.assign(item.material.userData, {calls: 0, throwAt: -1});
  f.renderer.info.calls++;
  f.reference(source); f.compile(candidate);
  assert.equal(source.material.userData.calls, 1); assert.equal(candidate.material.userData.calls, 1);
});

test('custom keys choose shared environment builders and isolate newly invalidated variants', t => {
  const f = fixture(t), a = f.add(0x3800), b = f.add(0x3400);
  const key = function () { return this.userData.variant; };
  for (const item of [a, b]) { item.material.customProgramCacheKey = key; item.material.userData.variant = 'shared'; }
  const sourceA = f.reference(a), sourceB = f.reference(b), first = f.compile(a), second = f.compile(b);
  assert.equal(sourceA.state, sourceB.state);
  assert.deepEqual(sampled(f.capture(b, second)), referenceTextures(sourceB));
  b.material.userData.variant = 'separate'; b.material.needsUpdate = true; f.renderer.info.calls++;
  const sourceNext = f.reference(b), next = f.compile(b);
  assert.notEqual(sourceNext.state, sourceA.state); assert.notEqual(next, second);
  assert.deepEqual(sampled(f.capture(b, next)), referenceTextures(sourceNext));
  assert.ok(sampled(f.capture(a, first)).includes(a.material.envMap));
  assert.ok(sampled(f.capture(b, next)).includes(b.material.envMap));
});

test('custom key callback mutations preserve constructor version and selected environment', t => {
  const f = fixture(t), source = f.add(0x3800), candidate = f.add(0x3800), selected = environment(0x3400);
  const key = function () {
    if (++this.userData.calls === 1) { this.needsUpdate = true; this.envMap = this.userData.selected; }
    return 'selected';
  };
  for (const item of [source, candidate]) {
    item.material.userData = {calls: 0, selected}; item.material.customProgramCacheKey = key;
  }
  const first = f.reference(source), descriptor = f.compile(candidate);
  assert.deepEqual(sampled(f.capture(candidate, descriptor)), referenceTextures(first));
  assert.ok(sampled(f.capture(candidate, descriptor)).includes(selected));
  for (const expected of [2, 2]) {
    f.renderer.info.calls++;
    assert.equal(f.reference(source).object, first.object); assert.equal(f.compile(candidate), descriptor);
    assert.equal(source.material.userData.calls, expected); assert.equal(candidate.material.userData.calls, expected);
  }
});

test('installing a custom key without invalidation retains the accepted source cache', t => {
  const f = fixture(t), source = f.add(0x3800), candidate = f.add(0x3800);
  const initial = f.reference(source), descriptor = f.compile(candidate);
  const key = function () { this.userData.calls++; return 'changed'; };
  for (const item of [source, candidate]) { item.material.userData.calls = 0; item.material.customProgramCacheKey = key; }
  f.renderer.info.calls++;
  assert.equal(f.reference(source).object, initial.object); assert.equal(f.compile(candidate), descriptor);
  assert.equal(source.material.userData.calls, 0); assert.equal(candidate.material.userData.calls, 0);
  for (const item of [source, candidate]) item.material.needsUpdate = true;
  f.renderer.info.calls++;
  assert.notEqual(f.reference(source).object, initial.object); assert.notEqual(f.compile(candidate), descriptor);
  assert.equal(source.material.userData.calls, 2); assert.equal(candidate.material.userData.calls, 2);
});

test('custom key effects construct authored graphs at the same source boundary', t => {
  const f = fixture(t), source = f.add(0x3800), candidate = f.add(0x3800);
  const key = function () { this.userData.calls++; this.colorNode = T.TSL.vec3(1, 0, 0); return 'authored'; };
  for (const item of [source, candidate]) { item.material.userData.calls = 0; item.material.customProgramCacheKey = key; }
  const reference = f.reference(source), descriptor = f.compile(candidate);
  assert.equal(source.material.userData.calls, 1); assert.equal(candidate.material.userData.calls, 1);
  assert.equal(descriptor.vertex, reference.state.vertexShader); assert.equal(descriptor.fragment, reference.state.fragmentShader);
  assert.ok(candidate.material.colorNode); assert.equal(f.programs.diagnostics.programs, 1);
});

test('custom key effects cannot enter an unsupported geometry setup profile', t => {
  const f = fixture(t), item = f.add(0x3800); let calls = 0;
  item.material.customProgramCacheKey = function () { calls++; this.geometryNode = T.TSL.Fn(() => {})().compute(1); return 'geometry'; };
  assert.throws(() => f.compile(item), {code: 'THREE_NODE_PROGRAM_HOOK'});
  assert.equal(calls, 1); assert.ok(item.material.geometryNode, 'completed callback effects remain visible');
  assert.equal(f.programs.diagnostics.programs, 0);
});


for (const family of ['Basic', 'Toon', 'Lambert', 'Phong']) for (const node of [false, true])
test('ordinary ' + family + (node ? 'Node' : '') + ' materials retain source ownership when custom keys are installed after rendering', t => {
  const f = fixture(t), Material = T['Mesh' + family + (node ? 'Node' : '') + 'Material'];
  const source = keyedItem(f, new Material()), candidate = keyedItem(f, new Material());
  const key = function () { this.userData.calls++; return this.userData.variant; };
  const replacement = function () { this.userData.calls++; return 'replacement:' + this.userData.variant; };
  for (const item of [source, candidate]) item.material.userData = {calls: 0, variant: 'first'};
  let reference, descriptor;
  for (const [label, change, calls, rebuilt] of [
    ['initial default', () => {}, 0, true],
    ['install unmarked', material => { material.customProgramCacheKey = key; }, 0, false],
    ['invalidate installed key', material => { material.needsUpdate = true; }, 2, true],
    ['unchanged key', material => { material.needsUpdate = true; }, 1, false],
    ['unmarked value', material => { material.userData.variant = 'second'; }, 0, false],
    ['invalidate value', material => { material.needsUpdate = true; }, 2, true],
    ['replace unmarked', material => { material.customProgramCacheKey = replacement; }, 0, false],
    ['invalidate replacement', material => { material.needsUpdate = true; }, 2, true],
    ['remove unmarked', material => { delete material.customProgramCacheKey; }, 0, false],
    ['invalidate removal', material => { material.needsUpdate = true; }, 0, true],
    ['warm default', () => {}, 0, false],
  ]) {
    for (const item of [source, candidate]) { item.material.userData.calls = 0; change(item.material); }
    f.renderer.info.calls++;
    const nextReference = f.reference(source), nextDescriptor = f.compile(candidate);
    assert.equal(source.material.userData.calls, calls, label + ': original source callback count');
    assert.equal(candidate.material.userData.calls, calls, label + ': candidate callback count');
    assert.equal(nextReference.object !== reference?.object, rebuilt, label + ': source render-object lifetime');
    assert.equal(nextDescriptor !== descriptor, rebuilt, label + ': candidate descriptor lifetime');
    assert.equal(nextDescriptor.vertex, nextReference.state.vertexShader, label + ': source vertex program');
    assert.equal(nextDescriptor.fragment, nextReference.state.fragmentShader, label + ': source fragment program');
    assert.equal(f.programs.diagnostics.programs, 1, label + ': previous owner retired');
    reference = nextReference; descriptor = nextDescriptor;
  }
});

for (const family of ['Basic', 'Toon', 'Lambert', 'Phong'])
test('ordinary ' + family + ' source builders retain independent uniforms and their original disposal boundaries', t => {
  const f = fixture(t), Material = T['Mesh' + family + 'NodeMaterial'];
  const a = keyedItem(f, new Material()), b = keyedItem(f, new Material());
  a.material.color.setRGB(.25, .375, .5); b.material.color.setRGB(.75, .625, .875);
  const sourceA = f.reference(a), sourceB = f.reference(b), dA = f.compile(a), dB = f.compile(b);
  assert.equal(sourceA.state, sourceB.state, 'the actual source shares its constructed builder');
  assert.notEqual(dA, dB, 'each render object owns its draw descriptor');
  assert.equal(dA.vertex, sourceA.state.vertexShader); assert.equal(dB.fragment, sourceB.state.fragmentShader);
  const first = f.capture(a, dA), saved = first.uniforms.map(bytes => bytes.slice());
  assert.ok(values(first).includes(.25)); assert.ok(values(f.capture(b, dB)).includes(.75));
  b.material.color.setRGB(.875, .25, .625); b.material.needsUpdate = true; f.renderer.info.calls++;
  assert.equal(f.reference(b).state, sourceB.state, 'uniform edits preserve source construction');
  assert.equal(f.compile(b), dB); assert.ok(values(f.capture(b, dB)).includes(.875));
  assert.deepEqual(first.uniforms, saved, 'later owners do not mutate accepted uniform snapshots');
  b.object.geometry.dispose(); f.renderer.info.calls++;
  assert.equal(f.reference(b).state, sourceB.state, 'geometry disposal does not dispose the source material builder');
  assert.equal(f.compile(b), dB);
  a.material.dispose(); f.renderer.info.calls++;
  assert.equal(f.reference(b).state, sourceB.state); assert.equal(f.compile(b), dB);
  b.object.dispatchEvent({type: 'dispose'}); f.renderer.info.calls++;
  const nextSource = f.reference(b), next = f.compile(b);
  assert.notEqual(nextSource.state, sourceB.state); assert.notEqual(next, dB);
  assert.equal(next.vertex, nextSource.state.vertexShader); assert.equal(next.fragment, nextSource.state.fragmentShader);
  assert.equal(f.programs.diagnostics.programs, 1, 'only the reconstructed owner remains');
});

test('late keys on an unshared material require a fresh source construction instead of replaying setup', t => {
  const f = fixture(t), item = keyedItem(f, new T.MeshBasicNodeMaterial());
  item.material.colorNode = T.TSL.vec3(.25, .5, .75); f.compile(item);
  let calls = 0; item.material.customProgramCacheKey = () => { calls++; return 'late'; };
  assert.throws(() => f.compile(item), {code: 'THREE_NODE_PROGRAM_MATERIAL_CACHE'}); assert.equal(calls, 0);
  item.material.dispose(); f.renderer.info.calls++; f.compile(item); assert.equal(calls, 1);
});

for (const field of ['context', 'shadows']) test(`custom key ${field} mutations use the source dynamic-cache boundary`, t => {
  const sourceFixture = fixture(t), candidateFixture = fixture(t);
  const source = sourceFixture.add(0x3800), candidate = candidateFixture.add(0x3800);
  const key = function () {
    if (++this.userData.calls === 1) {
      if (this.userData.field === 'context') this.userData.renderer.contextNode.needsUpdate = true;
      else this.userData.renderer.shadowMap.enabled = true;
    }
    return 'dynamic';
  };
  for (const [f, item] of [[sourceFixture, source], [candidateFixture, candidate]]) {
    item.material.userData = {calls: 0, field, renderer: f.renderer}; item.material.customProgramCacheKey = key;
  }
  let previousSource, previousCandidate;
  for (let turn = 0; turn < 3; turn++) {
    sourceFixture.renderer.info.calls++; candidateFixture.renderer.info.calls++;
    const reference = sourceFixture.reference(source), descriptor = candidateFixture.compile(candidate);
    assert.equal(candidate.material.userData.calls, source.material.userData.calls);
    assert.equal(descriptor !== previousCandidate, reference.object !== previousSource);
    previousSource = reference.object; previousCandidate = descriptor;
  }
});

test('source key callbacks precede material-key getters and return-value coercion', t => {
  const f = fixture(t), source = f.add(0x3800), candidate = f.add(0x3800);
  const key = function () {
    this.userData.events.push('key'); this.addedByKey = 1;
    return { [Symbol.toPrimitive]: hint => { this.userData.events.push(`coerce-${hint}`); return 'value'; } };
  };
  for (const item of [source, candidate]) {
    const events = []; item.material.userData.events = events; item.material.customProgramCacheKey = key;
    Object.defineProperty(item.material, 'constructor', {get() { events.push('constructor'); return T.MeshStandardNodeMaterial; }});
  }
  const reference = SourceRenderObject.prototype.getMaterialCacheKey.call({object: source.object, geometry: source.object.geometry,
    material: source.material, renderer: f.renderer, context: f.renderContext, clippingContextCacheKey: '',
    getGeometryCacheKey: SourceRenderObject.prototype.getGeometryCacheKey});
  const actual = threeNodeBuilderMaterialKey(T, f.renderer, candidate.object, candidate.material, f.renderContext.id);
  assert.equal(actual, reference); assert.deepEqual(candidate.material.userData.events, source.material.userData.events);
  assert.equal(candidate.material.userData.events[0], 'key');
});

test('an override custom-key owner retires when its original source material is disposed', t => {
  const f = fixture(t), item = f.add(0x3800), original = new T.MeshStandardMaterial(); let calls = 0;
  item.material.customProgramCacheKey = () => { calls++; return 'override'; };
  f.renderer._currentSourceMaterial = original;
  const source = f.reference(item), descriptor = f.compile(item);
  original.dispose();
  assert.equal(f.source._renderObjects.has(source.object), false);
  assert.equal(f.programs.diagnostics.programs, 0);
  calls = 0; f.renderer.info.calls++;
  assert.notEqual(f.reference(item).object, source.object); assert.notEqual(f.compile(item), descriptor);
  assert.equal(calls, 2, 'each replacement source/candidate render object constructs its key once');
});

for (const owner of ['material', 'object', 'override']) test(`disposing ${owner} during key comparison keeps only the current source draw`, t => {
  const f = fixture(t), source = f.add(0x3800), candidate = f.add(0x3800), selected = environment(0x3400);
  const originals = [new T.MeshStandardMaterial(), new T.MeshStandardMaterial()];
  candidate.material.envMap = source.material.envMap;
  const key = function () {
    this.userData.calls++;
    if (this.userData.disposeNow) {
      this.userData.disposeNow = false; this.envMap = selected;
      this.userData.owner.dispatchEvent({type: 'dispose'});
    }
    return 'unchanged';
  };
  for (const [index, item] of [source, candidate].entries()) {
    item.material.userData = {calls: 0, disposeNow: false,
      owner: owner === 'material' ? item.material : owner === 'object' ? item.object : originals[index]};
    item.material.customProgramCacheKey = key;
  }
  const reference = () => {
    f.renderer._currentSourceMaterial = owner === 'override' ? originals[0] : null;
    return f.reference(source);
  };
  const compile = () => {
    f.renderer._currentSourceMaterial = owner === 'override' ? originals[1] : null;
    return f.compile(candidate);
  };
  const initialSource = reference(), initial = compile(), firstEnvironment = source.material.envMap;
  for (const item of [source, candidate]) { item.material.userData.disposeNow = true; item.material.needsUpdate = true; }
  f.renderer.info.calls++;
  const sourceDraw = reference(), draw = compile();
  assert.equal(sourceDraw.object, initialSource.object); assert.equal(draw, initial);
  assert.equal(f.source._renderObjects.size, 0); assert.equal(f.programs.diagnostics.programs, 0);
  assert.deepEqual([source.material.userData.calls, candidate.material.userData.calls], [2, 2]);
  assert.deepEqual(sampled(f.capture(candidate, draw)), referenceTextures(sourceDraw));
  assert.ok(referenceTextures(sourceDraw).includes(firstEnvironment));
  f.renderer.info.calls++;
  const nextSource = reference(), next = compile();
  assert.notEqual(nextSource.object, initialSource.object); assert.notEqual(next, initial);
  assert.deepEqual([source.material.userData.calls, candidate.material.userData.calls], [3, 3]);
  assert.deepEqual(sampled(f.capture(candidate, next)), referenceTextures(nextSource));
  assert.ok(sampled(f.capture(candidate, next)).includes(selected));
});
